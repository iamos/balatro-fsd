#!/usr/bin/env python3
"""Drive live Balatro on Windows 11 via the coder/balatrobot JSON-RPC 2.0 API.

Usage examples:
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --url \
        http://127.0.0.1:12346 --device auto --mode step
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> \
        --dump-gamestate gamestate.json
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --dry-run
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --mode auto \
        --auto-restart --deck RED --stake WHITE
"""

from __future__ import annotations

import argparse
import json
import os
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

HUD_STATE_FILENAME = "fsd_hud_state.json"
HUD_CONTROL_FILENAME = "fsd_hud_control.json"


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
        default=30.0,
        help="JSON-RPC connection/read timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum steps to execute (0 = unlimited).",
    )
    parser.add_argument(
        "--auto-restart",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Automatically start a new run via balatrobot 'start' RPC on game_over/win.",
    )
    parser.add_argument(
        "--restart-delay-s",
        type=float,
        default=2.0,
        help="Delay in seconds before calling 'start' RPC on auto-restart (default: 2.0).",
    )
    parser.add_argument(
        "--deck",
        default="RED",
        help="Deck name for --auto-restart 'start' RPC (default: RED).",
    )
    parser.add_argument(
        "--stake",
        default="WHITE",
        help="Stake name for --auto-restart 'start' RPC (default: WHITE).",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Optional fixed seed for --auto-restart 'start' RPC (default: random).",
    )
    parser.add_argument(
        "--hud-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory for BalatroFSD_HUD state/control JSON files "
            "(auto-detects %%APPDATA%%\\Balatro\\Mods\\BalatroFSD_HUD on Windows)."
        ),
    )
    parser.add_argument(
        "--hud-state-path",
        default=None,
        metavar="JSON_PATH",
        help="Explicit path for fsd_hud_state.json (control file defaults to sibling).",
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


def resolve_hud_paths(
    hud_dir: str | None = None,
    hud_state_path: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve ``(state_path, control_path)`` for BalatroFSD_HUD integration."""
    if hud_state_path:
        state_path = Path(hud_state_path)
        control_path = state_path.parent / HUD_CONTROL_FILENAME
        return state_path, control_path
    if hud_dir:
        d = Path(hud_dir)
        return d / HUD_STATE_FILENAME, d / HUD_CONTROL_FILENAME
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidate = Path(appdata) / "Balatro" / "Mods" / "BalatroFSD_HUD"
        if candidate.is_dir():
            return candidate / HUD_STATE_FILENAME, candidate / HUD_CONTROL_FILENAME
    return None, None


def write_hud_state(path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write HUD state JSON; never crashes the agent loop on I/O errors."""
    if path is None:
        return
    try:
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        tmp_path.write_text(data, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        return


def read_hud_control(path: Path | None) -> dict[str, Any] | None:
    """Safely read HUD control JSON written by F8/F9 hotkeys inside Balatro."""
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return None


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


def _action_label(action: list[Any] | None) -> str:
    if not action:
        return "-"
    op = str(action[0])
    if len(action) == 1:
        return op
    if op in ("PlayHand", "Discard") and isinstance(action[1], list):
        return f"{op} {action[1]}"
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def _restart_run(
    client: BalatroBotRPCClient,
    *,
    deck: str,
    stake: str,
    seed: str | None = None,
) -> None:
    """Start a fresh Balatro run via RPC, falling back through ``menu`` on INVALID_STATE."""
    try:
        client.start(deck=deck, stake=stake, seed=seed)
        return
    except BalatroBotRPCError as exc:
        err_name = (exc.error_name or "").upper()
        if "INVALID_STATE" in err_name or exc.code == -32002:
            client.menu()
            client.start(deck=deck, stake=stake, seed=seed)
            return
        raise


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
    if args.restart_delay_s < 0:
        parser.error("--restart-delay-s must be >= 0")

    client = BalatroBotRPCClient(base_url=args.url, timeout=args.timeout_s)

    if args.dump_gamestate:
        return _dump_gamestate(client, args.dump_gamestate)

    hud_state_path, hud_control_path = resolve_hud_paths(
        hud_dir=args.hud_dir, hud_state_path=args.hud_state_path
    )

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
        f"obs_version={policy.obs_version} weights={ema_note} "
        f"timeout_s={args.timeout_s} auto_restart={bool(args.auto_restart)}"
    )
    if hud_state_path is not None:
        print(f"[balatrobot] hud state={hud_state_path} control={hud_control_path}")

    state_translator = StateTranslator()
    action_translator = ActionTranslator()
    step = 0
    wins = 0
    losses = 0
    auto_restart = bool(args.auto_restart)
    paused = False
    last_control_token: Any = None
    last_p_win: float | None = None
    last_action = "-"
    last_inference_ms = 0.0
    last_phase = "-"
    last_ante = 1
    last_round = 0
    run_active = False
    exit_code = 0

    def _emit_hud(status: str) -> None:
        write_hud_state(
            hud_state_path,
            {
                "status": status,
                "p_win": round(float(last_p_win), 4) if last_p_win is not None else None,
                "last_action": last_action,
                "phase": last_phase,
                "ante": last_ante,
                "round": last_round,
                "wins": wins,
                "losses": losses,
                "auto_restart": auto_restart,
                "paused": paused,
                "inference_ms": round(float(last_inference_ms), 2),
                "deck": str(args.deck),
                "stake": str(args.stake),
                "updated_at": time.time(),
            },
        )

    def _sync_hud_control() -> None:
        nonlocal paused, auto_restart, last_control_token
        ctrl = read_hud_control(hud_control_path)
        if not ctrl:
            return
        token = ctrl.get("seq", ctrl.get("updated_at"))
        if "paused" in ctrl and isinstance(ctrl["paused"], bool):
            paused = bool(ctrl["paused"])
        if token != last_control_token:
            last_control_token = token
            if "auto_restart" in ctrl and isinstance(ctrl["auto_restart"], bool):
                auto_restart = bool(ctrl["auto_restart"])

    _emit_hud("RUNNING")
    try:
        while args.max_steps == 0 or step < args.max_steps:
            _sync_hud_control()
            while paused:
                _emit_hud("PAUSED")
                time.sleep(0.2)
                _sync_hud_control()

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
                exit_code = 1
                break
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
                exit_code = 1
                break

            summary = _state_summary(snapshot)
            last_phase = str(summary.get("phase") or "-")
            last_ante = int(summary.get("ante") or 1)
            last_round = int(summary.get("round") or 0)
            raw_state = str(gamestate.get("state") or gamestate.get("phase") or "").upper()
            is_won = bool(snapshot.get("won")) or raw_state == "GAME_WON"
            is_terminal = snapshot.get("phase") == "game_over" or is_won

            if is_terminal:
                if is_won:
                    wins += 1
                    run_outcome = "win"
                elif raw_state == "GAME_OVER" or run_active:
                    losses += 1
                    run_outcome = "loss"
                else:
                    run_outcome = "menu"
                run_active = False
                last_action = f"RUN_{run_outcome.upper()}"
                print(
                    f"[balatrobot] {run_outcome} detected (phase={last_phase}, "
                    f"state={raw_state or 'UNKNOWN'}, step={step}, W={wins}/L={losses}).",
                    flush=True,
                )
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
                        "outcome": run_outcome,
                        "wins": wins,
                        "losses": losses,
                    },
                )
                _emit_hud("RUNNING" if auto_restart else "DISCONNECTED")
                if auto_restart and not args.dry_run:
                    if args.restart_delay_s > 0:
                        time.sleep(args.restart_delay_s)
                    try:
                        _restart_run(
                            client,
                            deck=str(args.deck),
                            stake=str(args.stake),
                            seed=args.seed,
                        )
                        print(
                            f"[balatrobot] auto-restarted run deck={args.deck} "
                            f"stake={args.stake} (W={wins}/L={losses}).",
                            flush=True,
                        )
                    except (
                        BalatroBotRPCError,
                        BalatroBotTransportError,
                        BalatroBotProtocolError,
                    ) as exc:
                        print(f"[balatrobot] auto-restart failed: {exc}", file=sys.stderr)
                        exit_code = 1
                        break
                    continue
                break

            run_active = True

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
                exit_code = 1
                break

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
                exit_code = 1
                break

            last_p_win = decision.p_win
            last_action = _action_label(chosen_action)
            last_inference_ms = inference_ms
            _emit_hud("PAUSED" if paused else "RUNNING")

            action_desc = _format_commands(commands)
            p_win_pct = (decision.p_win * 100.0) if decision.p_win is not None else 0.0
            line = (
                f"[step {step}] {summary['phase']} ante={summary['ante']} "
                f"round={summary['round']} $={summary['dollars']} "
                f"hand={summary['hand_size']} p_win={p_win_pct:.1f}% "
                f"action={json.dumps(chosen_action)} rpc={action_desc} "
                f"infer={inference_ms:.1f}ms gamestate_rpc={gamestate_rpc_ms:.1f}ms"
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
                except (EOFError, KeyboardInterrupt):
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
                    "wins": wins,
                    "losses": losses,
                },
            )
            if rpc_error is not None:
                exit_code = 1
                break
            if args.mode == "auto" and args.delay_ms > 0:
                time.sleep(args.delay_ms / 1000.0)
    except KeyboardInterrupt:
        print("\n[balatrobot] interrupted; exiting safely.")
        exit_code = 130
    finally:
        _emit_hud("DISCONNECTED")
    return exit_code


def main() -> None:
    raise SystemExit(run_agent())


if __name__ == "__main__":
    main()
