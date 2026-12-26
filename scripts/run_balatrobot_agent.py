#!/usr/bin/env python3
"""Drive live Balatro on Windows 11 via the coder/balatrobot JSON-RPC 2.0 API.

Usage examples:
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --url \
        http://127.0.0.1:12346 --device auto --mode step
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> \
        --dump-gamestate gamestate.json
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    ActionTranslator,
    BalatroBotProtocolError,
    BalatroBotRPCClient,
    BalatroBotRPCError,
    BalatroBotTransportError,
    RPCCommand,
    StateTranslator,
)
from balatro_fsd.schema import ActionDecision, OperationMode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BalatroBot JSON-RPC 2.0 live adapter for Balatro FSD checkpoints."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a token-transformer checkpoint (e.g. entity_token_v36a_seg6.pt).",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:12346",
        help="BalatroBot JSON-RPC endpoint URL (default: http://127.0.0.1:12346).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Inference device (auto prefers CUDA, then MPS, then CPU).",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer EMA weights when present in the checkpoint (default: enabled).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "step"],
        default="step",
        help="Execution pacing: 'step' waits for Enter per action; 'auto' runs continuously.",
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=300.0,
        help="Delay between auto-mode steps in milliseconds (default: 300).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=2.0,
        help="JSON-RPC connection/read timeout in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum steps to execute (0 = unlimited).",
    )
    parser.add_argument(
        "--dump-gamestate",
        default=None,
        metavar="JSON_PATH",
        help="Fetch the raw gamestate JSON once, write it to JSON_PATH, and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run inference and print the chosen action/latency without sending action RPCs.",
    )
    parser.add_argument(
        "--log-jsonl",
        default=None,
        metavar="PATH",
        help="Append one JSON line per step (timestamp, state summary, action, timings).",
    )
    return parser


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _append_jsonl(path: str | None, record: dict[str, Any]) -> None:
    if not path:
        return
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _state_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": snapshot.get("phase"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "dollars": snapshot.get("dollars"),
        "hands_left": snapshot.get("hands_left"),
        "discards_left": snapshot.get("discards_left"),
        "hand_size": len(snapshot.get("hand") or []),
        "jokers": len(snapshot.get("jokers") or []),
        "consumables": len(snapshot.get("consumables") or []),
        "shop_items": len(snapshot.get("shop_items") or []),
        "pack_cards": len(snapshot.get("pack_cards") or []),
    }


def select_safe_plan(
    decision: ActionDecision,
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    translator: ActionTranslator,
) -> tuple[list[Any] | None, list[RPCCommand] | None, bool, str | None]:
    """Pick the model action if valid, else a validated proposal/fallback action.

    Returns ``(action, commands, used_fallback, note)``. The translator validates every
    candidate before any RPC command can be returned; illegal candidates are never sent.
    """
    notes: list[str] = []
    candidates: list[list[Any]] = []
    if decision.action is not None:
        candidates.append(list(decision.action))
    for proposal in decision.proposals:
        act = list(proposal.action)
        if act not in candidates:
            candidates.append(act)
    for idx, candidate in enumerate(candidates):
        try:
            commands = translator.translate(candidate, snapshot=snapshot, mask=mask)
        except Exception as exc:  # ActionTranslationError subclasses
            notes.append(f"candidate[{idx}] refused: {type(exc).__name__}: {exc}")
            continue
        used_fallback = candidate != decision.action
        note = "; ".join(notes) if notes else None
        return candidate, commands, used_fallback, note
    fallback = translator.fallback_action(snapshot, mask)
    if fallback is not None:
        try:
            commands = translator.translate(fallback, snapshot=snapshot, mask=mask)
            notes.append("using deterministic mask fallback")
            return fallback, commands, True, "; ".join(notes)
        except Exception as exc:
            notes.append(f"fallback refused: {type(exc).__name__}: {exc}")
    return None, None, False, "; ".join(notes) if notes else "no legal action available"


def _format_commands(commands: list[RPCCommand]) -> str:
    return ", ".join(
        f"{cmd.method}({json.dumps(cmd.params, ensure_ascii=False, separators=(',', ':'))})"
        for cmd in commands
    )


def _dump_gamestate(client: BalatroBotRPCClient, out_path: str) -> int:
    try:
        gamestate = client.gamestate()
    except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
        print(f"[balatrobot] gamestate dump failed: {exc}", file=sys.stderr)
        return 1
    path = Path(out_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gamestate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[balatrobot] saved raw gamestate to {path}")
    return 0


def run_agent(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_steps < 0:
        parser.error("--max-steps must be >= 0")
    if args.delay_ms < 0:
        parser.error("--delay-ms must be >= 0")
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be > 0")

    client = BalatroBotRPCClient(base_url=args.url, timeout=args.timeout_s)

    if args.dump_gamestate:
        return _dump_gamestate(client, args.dump_gamestate)

    try:
        client.check_health()
    except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
        print(f"[balatrobot] health check failed: {exc}", file=sys.stderr)
        return 1

    resolved_device = resolve_device(args.device)
    try:
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(
            Path(args.checkpoint),
            device=resolved_device,
            use_ema=bool(args.use_ema),
        )
    except Exception as exc:
        print(
            f"[balatrobot] failed to load checkpoint: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 1
    ema_note = "ema" if getattr(policy, "used_ema", False) else "weights"
    print(
        f"[balatrobot] connected url={args.url} device={resolved_device} "
        f"obs_version={policy.obs_version} weights={ema_note}"
    )

    state_translator = StateTranslator()
    action_translator = ActionTranslator()
    step = 0
    exit_code = 0
    try:
        while args.max_steps == 0 or step < args.max_steps:
            step += 1
            t_gs0 = time.perf_counter()
            try:
                gamestate = client.gamestate()
            except (BalatroBotRPCError, BalatroBotTransportError, BalatroBotProtocolError) as exc:
                print(f"[balatrobot] gamestate failed: {exc}", file=sys.stderr)
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                return 1
            gamestate_rpc_ms = (time.perf_counter() - t_gs0) * 1000.0
            try:
                snapshot, mask = state_translator.translate(gamestate)
            except Exception as exc:
                print(
                    f"[balatrobot] state translation failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "error": f"state_translation: {type(exc).__name__}: {exc}",
                    },
                )
                return 1

            summary = _state_summary(snapshot)
            if snapshot.get("phase") == "game_over":
                print(f"[balatrobot] game_over/menu detected (step={step}); stopping safely.")
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "action": None,
                        "inference_ms": 0.0,
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "dry_run": bool(args.dry_run),
                        "terminal": True,
                    },
                )
                break

            try:
                t_inf0 = time.perf_counter()
                decision = policy.decide(
                    snapshot,
                    mask,
                    mode=OperationMode.FSD,
                    combat=None,
                )
                inference_ms = (time.perf_counter() - t_inf0) * 1000.0
            except Exception as exc:
                print(
                    f"[balatrobot] inference failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "error": f"inference: {type(exc).__name__}: {exc}",
                    },
                )
                return 1

            chosen_action, commands, used_fallback, note = select_safe_plan(
                decision, snapshot, mask, action_translator
            )
            if chosen_action is None or commands is None:
                print(
                    f"[balatrobot] no safe action available (step={step}): {note}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "model_action": decision.action,
                        "action": None,
                        "inference_ms": round(inference_ms, 3),
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "dry_run": bool(args.dry_run),
                        "error": note,
                    },
                )
                return 1

            action_desc = _format_commands(commands)
            line = (
                f"[step {step}] {summary['phase']} ante={summary['ante']} "
                f"round={summary['round']} $={summary['dollars']} "
                f"hand={summary['hand_size']} action={json.dumps(chosen_action)} "
                f"rpc={action_desc} infer={inference_ms:.1f}ms "
                f"gamestate_rpc={gamestate_rpc_ms:.1f}ms"
            )
            if used_fallback:
                line += f" fallback=({note})"
            print(line, flush=True)

            if args.dry_run:
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "state": summary,
                        "model_action": decision.action,
                        "action": chosen_action,
                        "method": commands[0].method,
                        "params": commands[0].params,
                        "commands": [{"method": c.method, "params": c.params} for c in commands],
                        "p_win": decision.p_win,
                        "inference_ms": round(inference_ms, 3),
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "gamestate_rpc_ms": round(gamestate_rpc_ms, 3),
                        "action_rpc_ms": 0.0,
                        "dry_run": True,
                        "fallback": used_fallback,
                        "fallback_note": note,
                    },
                )
                print("[balatrobot] dry-run complete; no action RPC sent.")
                break

            if args.mode == "step":
                try:
                    answer = input("Press Enter to execute (q + Enter to quit): ")
                except EOFError, KeyboardInterrupt:
                    print("\n[balatrobot] step aborted; exiting safely.")
                    break
                if answer.strip().lower() in ("q", "quit", "exit"):
                    print("[balatrobot] quit requested; exiting safely.")
                    break

            t_act0 = time.perf_counter()
            action_rpc_ms = 0.0
            rpc_error: str | None = None
            for cmd in commands:
                try:
                    client.call(cmd.method, cmd.params)
                except (
                    BalatroBotRPCError,
                    BalatroBotTransportError,
                    BalatroBotProtocolError,
                ) as exc:
                    rpc_error = f"{type(exc).__name__}: {exc}"
                    print(f"[balatrobot] action RPC failed: {rpc_error}", file=sys.stderr)
                    break
            action_rpc_ms = (time.perf_counter() - t_act0) * 1000.0
            total_rpc_ms = gamestate_rpc_ms + action_rpc_ms
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "state": summary,
                    "model_action": decision.action,
                    "action": chosen_action,
                    "method": commands[0].method,
                    "params": commands[0].params,
                    "commands": [{"method": c.method, "params": c.params} for c in commands],
                    "p_win": decision.p_win,
                    "inference_ms": round(inference_ms, 3),
                    "rpc_ms": round(total_rpc_ms, 3),
                    "gamestate_rpc_ms": round(gamestate_rpc_ms, 3),
                    "action_rpc_ms": round(action_rpc_ms, 3),
                    "dry_run": False,
                    "fallback": used_fallback,
                    "fallback_note": note,
                    "error": rpc_error,
                },
            )
            if rpc_error is not None:
                exit_code = 1
                break
            if args.mode == "auto" and args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
    except KeyboardInterrupt:
        print("\n[balatrobot] interrupted; exiting safely.")
        return 130
    return exit_code


def main() -> None:
    raise SystemExit(run_agent())


if __name__ == "__main__":
    main()
