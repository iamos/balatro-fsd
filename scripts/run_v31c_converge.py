#!/usr/bin/env python3
"""Stage B v31c convergence driver built on the shared `segment_runner` module.

Defaults match Stage B pure-win convergence:
  - reward_mode=pure_win, stake_mix=8:0.75,7:0.15,6:0.05,1:0.05
  - lookahead/order-optimization OFF (pass --optimize-order to opt in)
  - obs_version=v8_physics (v9_all_deck + --deck/--back supported)

LR convergence state machine:
  2.5e-5 --(3 consecutive non-improving Gold-500 segments)--> 1.25e-5
  --(3 non-improving)--> 6.25e-6 --(3 non-improving)--> converged_stop

White-100 < 82.0% blocks BEST promotion and records warning/recovery flags.
Crash-safe partial resume: a segment checkpoint without summary is resumed or
re-evaluated instead of refusing to start.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from balatro_fsd.training.obs_versions import (  # noqa: E402
    OBS_VERSION_CHOICES,
    OBS_VERSION_V8,
)
from balatro_fsd.training.segment_runner import (  # noqa: E402
    CommandTimeoutError,
    ConvergenceSpec,
    SegmentSpec,
    advance_convergence,
    atomic_write_json,
    build_eval_cmd,
    build_train_cmd,
    ensure_eval,
    initial_convergence_state,
    rel_path,
    run_train_segment,
    update_best_checkpoint,
    write_markdown_report,
)

DEFAULT_REWARD_MODE = "pure_win"
DEFAULT_STAKE_MIX = "8:0.75,7:0.15,6:0.05,1:0.05"
DEFAULT_OBS_VERSION = OBS_VERSION_V8
DEFAULT_LR_LADDER = (2.5e-5, 1.25e-5, 6.25e-6)
DEFAULT_PATIENCE = 3
DEFAULT_WHITE_GUARD_PCT = 82.0
DEFAULT_ARTIFACT_PREFIX = "entity_token_v31c"


def parse_lr_ladder(value: str | None) -> tuple[float, ...]:
    """Parse comma-separated positive finite learning rates for `--lr-ladder`."""
    if value is None or not str(value).strip():
        return DEFAULT_LR_LADDER
    items: list[float] = []
    for raw in str(value).split(","):
        token = raw.strip()
        if not token:
            raise ValueError(f"empty entry in --lr-ladder: {value!r}")
        lr = float(token)
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError(f"invalid learning rate in --lr-ladder: {token!r}")
        items.append(lr)
    if not items:
        raise ValueError(f"--lr-ladder must contain at least one LR: {value!r}")
    return tuple(items)


def parse_cutoff_time(value: str | None, *, now: float | None = None) -> float | None:
    """Parse `--cutoff-time` (ISO datetime, HH:MM, unix epoch, or seconds from now)."""
    if not value:
        return None
    text = str(value).strip()
    current = time.time() if now is None else float(now)
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        hour_s, minute_s = text.split(":")
        hour, minute = int(hour_s), int(minute_s)
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise ValueError(f"invalid cutoff time: {value!r}")
        dt_now = datetime.fromtimestamp(current)
        candidate = dt_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate.timestamp() <= current:
            candidate = candidate + timedelta(days=1)
        return candidate.timestamp()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        num = float(text)
        return num if num > 1_000_000_000 else current + num
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.timestamp()
        return dt.timestamp()
    except ValueError as exc:
        raise ValueError(f"invalid --cutoff-time value: {value!r}") from exc


def _checkpoint_global_cycle(path: Path | None) -> int:
    if path is None or not Path(path).exists():
        return 0
    try:
        import torch  # lazy: only reads checkpoint metadata

        payload = torch.load(path, map_location="cpu", weights_only=True)
        online = payload.get("online_state") or {}
        if online.get("ppo_cycle") is not None:
            return int(online["ppo_cycle"])
        if payload.get("global_cycle") is not None:
            return int(payload["global_cycle"])
        if payload.get("cycle") is not None:
            return int(payload["cycle"])
    except Exception:
        return 0
    return 0


def _args_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "reward_mode": str(args.reward_mode),
        "stake_mix": str(args.stake_mix),
        "obs_version": str(args.obs_version),
        "deck": str(args.deck),
        "back": args.back,
        "policy_head_mode": str(args.policy_head_mode),
        "enable_subset_scorer": bool(args.enable_subset_scorer),
        "optimize_order": bool(args.optimize_order),
        "async_ring_buffer": bool(args.async_ring_buffer),
        "auto_hw": bool(args.auto_hw),
        "device": args.device,
        "eval_device": str(args.eval_device),
        "lr_ladder": list(DEFAULT_LR_LADDER),
        "no_improve_patience": int(args.patience),
        "white_guard_pct": float(args.white_guard_pct),
    }


def _new_progress(args: argparse.Namespace, spec: ConvergenceSpec) -> dict[str, Any]:
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "schema_version": 2,
        "experiment": str(args.experiment),
        "status": "running",
        "created": now,
        "updated": now,
        "next_segment": 1,
        "segments": {},
        "convergence": initial_convergence_state(spec),
        "best_checkpoint": {},
        "warnings": [],
        "recovery_required": False,
        "config": _args_config(args),
    }


def _load_or_init_progress(
    args: argparse.Namespace,
    progress_path: Path,
    spec: ConvergenceSpec,
) -> dict[str, Any]:
    if progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except Exception:
            progress = _new_progress(args, spec)
        progress.setdefault("schema_version", 2)
        progress.setdefault("segments", {})
        if not isinstance(progress.get("convergence"), dict) or not progress["convergence"].get("lr_ladder"):
            progress["convergence"] = initial_convergence_state(spec)
        progress.setdefault("best_checkpoint", {})
        progress.setdefault("warnings", [])
        progress.setdefault("recovery_required", False)
        progress["config"] = _args_config(args)
        return progress
    progress = _new_progress(args, spec)
    atomic_write_json(progress_path, progress)
    return progress


def build_segment_spec(
    args: argparse.Namespace,
    progress: dict[str, Any],
    *,
    segments_dir: Path,
    prefix: str,
) -> SegmentSpec:
    seg_num = int(progress.get("next_segment", 1))
    conv = progress.get("convergence") or {}
    lr = float(conv.get("lr", DEFAULT_LR_LADDER[0]))
    seg_dir = segments_dir
    seg_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_out = seg_dir / f"{prefix}_seg{seg_num}.pt"
    summary_out = seg_dir / f"{prefix}_seg{seg_num}.summary.json"
    steering_out = seg_dir / f"{prefix}_seg{seg_num}.steering.jsonl"
    train_log = seg_dir / f"{prefix}_seg{seg_num}.log"
    eval_stem = f"eval_{prefix}_seg{seg_num}"
    eval_white_out = seg_dir / f"{eval_stem}_white100.json"
    eval_white_log = seg_dir / f"{eval_stem}_white100.log"
    eval_gold_out = seg_dir / f"{eval_stem}_gold500.json"
    eval_gold_log = seg_dir / f"{eval_stem}_gold500.log"
    if seg_num == 1:
        checkpoint_in = Path(args.checkpoint_in) if args.checkpoint_in else None
        if checkpoint_in is not None and not checkpoint_in.is_absolute():
            checkpoint_in = ROOT / checkpoint_in
    else:
        checkpoint_in = seg_dir / f"{prefix}_seg{seg_num - 1}.pt"
    existing = (progress.get("segments") or {}).get(f"seg{seg_num}") or {}
    start_global = existing.get("segment_start_global_cycle")
    if start_global is None:
        start_global = _checkpoint_global_cycle(checkpoint_in)
    return SegmentSpec(
        segment_index=seg_num,
        checkpoint_in=checkpoint_in,
        checkpoint_out=checkpoint_out,
        summary_out=summary_out,
        steering_out=steering_out,
        train_log=train_log,
        eval_white_out=eval_white_out,
        eval_white_log=eval_white_log,
        eval_gold_out=eval_gold_out,
        eval_gold_log=eval_gold_log,
        cycles=int(args.cycles_per_segment),
        ppo_total_cycles=int(args.ppo_total_cycles),
        lr=lr,
        reward_mode=str(args.reward_mode),
        stake_mix=str(args.stake_mix),
        obs_version=str(args.obs_version),
        deck=str(args.deck),
        back=args.back,
        policy_head_mode=str(args.policy_head_mode),
        enable_subset_scorer=bool(args.enable_subset_scorer),
        optimize_order=bool(args.optimize_order),
        async_ring_buffer=bool(args.async_ring_buffer),
        auto_hw=bool(args.auto_hw),
        seed_prefix=str(args.seed_prefix),
        reward_config=str(args.reward_config),
        n_envs=int(args.n_envs),
        n_threads=args.n_threads,
        rollout_steps=int(args.rollout_steps),
        minibatch_size=int(args.minibatch_size),
        n_epochs=int(args.n_epochs),
        target_kl=float(args.target_kl),
        shop_ent_mult=float(args.shop_ent_mult),
        kl_beta0=float(args.kl_beta0),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        reset_online_state=bool(args.reset_online_state and seg_num == 1),
        play_score_prior_init=args.play_score_prior_init,
        resume_partial=False,
        allow_v8_to_v9_warmstart=bool(args.allow_v8_to_v9_warmstart),
        allow_v9_to_v10_warmstart=bool(getattr(args, "allow_v9_to_v10_warmstart", False)),
        allow_v9_to_v11_warmstart=bool(getattr(args, "allow_v9_to_v11_warmstart", False)),
        allow_v10_to_v11_warmstart=bool(getattr(args, "allow_v10_to_v11_warmstart", False)),
        device=args.device,
        torch_threads=args.torch_threads,
        eval_device=str(args.eval_device),
        eval_n_slots=int(args.eval_n_slots),
        eval_n_threads=int(args.eval_n_threads),
        eval_torch_threads=int(args.eval_torch_threads),
        segment_start_global_cycle=int(start_global or 0),
        extra_train_flags=list(args.extra_train_flag or []),
    )


def _log(msg: str) -> None:
    print(f"[v31c {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_driver(
    args: argparse.Namespace,
    *,
    progress_path: Path,
    report_path: Path,
    segments_dir: Path,
    spec: ConvergenceSpec,
    train_fn: Callable[..., dict[str, Any]] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    log = log_fn or _log
    train_fn = train_fn or run_train_segment
    eval_fn = eval_fn or ensure_eval
    progress = _load_or_init_progress(args, progress_path, spec)
    deadline = parse_cutoff_time(getattr(args, "cutoff_time", None))
    processed_this_run = 0
    max_segments = int(getattr(args, "max_segments", 0) or 0)
    t_driver = time.monotonic()

    while True:
        conv = progress["convergence"]
        if conv.get("status") == "converged_stop":
            progress["status"] = "converged_stop"
            break
        if deadline is not None and time.time() >= deadline:
            progress["status"] = "stopped_cutoff"
            break
        if max_segments > 0 and processed_this_run >= max_segments:
            progress["status"] = "stopped_max_segments"
            break

        seg_spec = build_segment_spec(
            args,
            progress,
            segments_dir=segments_dir,
            prefix=str(args.artifact_prefix),
        )
        seg_num = seg_spec.segment_index
        seg_key = f"seg{seg_num}"
        existing = (progress.get("segments") or {}).get(seg_key) or {}
        if seg_num > 1 and seg_spec.checkpoint_in is not None and not seg_spec.checkpoint_in.exists():
            raise FileNotFoundError(
                f"missing checkpoint for seg{seg_num}: {rel_path(seg_spec.checkpoint_in, ROOT)}"
            )
        placeholder = dict(existing)
        placeholder.update(
            {
                "label": f"v31c Seg {seg_num}",
                "segment": seg_num,
                "lr": float(seg_spec.lr),
                "lr_level": int(conv.get("lr_level", 0)),
                "reward_mode": seg_spec.reward_mode,
                "stake_mix": seg_spec.stake_mix,
                "obs_version": seg_spec.obs_version,
                "deck": seg_spec.deck,
                "back": seg_spec.back,
                "checkpoint_in": (
                    rel_path(seg_spec.checkpoint_in, ROOT)
                    if seg_spec.checkpoint_in is not None
                    else "fresh_random_init"
                ),
                "checkpoint": rel_path(seg_spec.checkpoint_out, ROOT),
                "summary_json": rel_path(seg_spec.summary_out, ROOT),
                "steering_log": rel_path(seg_spec.steering_out, ROOT),
                "train_log": rel_path(seg_spec.train_log, ROOT),
                "segment_start_global_cycle": int(seg_spec.segment_start_global_cycle),
                "status": "running",
                "complete": False,
            }
        )
        progress.setdefault("segments", {})[seg_key] = placeholder
        progress["status"] = "running"
        progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(progress_path, progress)
        log(
            f"=== seg{seg_num} lr={seg_spec.lr} obs={seg_spec.obs_version} "
            f"mix={seg_spec.stake_mix} from="
            f"{rel_path(seg_spec.checkpoint_in, ROOT) if seg_spec.checkpoint_in else 'fresh_random_init'} ==="
        )

        last_hb = [0.0]

        def _heartbeat(
            line: str,
            _seg_num: int = int(seg_num),
            _last_hb: list[float] = last_hb,
        ) -> None:
            now = time.monotonic()
            text = line.strip()
            if not text:
                return
            if "cycle=" in text or now - _last_hb[0] >= 5.0:
                _last_hb[0] = now
                progress["heartbeat"] = {
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "segment": _seg_num,
                    "line": text[:300],
                }
                atomic_write_json(progress_path, progress)

        remaining = None
        if deadline is not None:
            remaining = max(1.0, deadline - time.time())
        try:
            train_info = train_fn(
                seg_spec,
                root=ROOT,
                log=log,
                heartbeat_cb=_heartbeat,
                timeout=remaining,
            )
        except CommandTimeoutError as exc:
            progress["status"] = "stopped_cutoff"
            progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            progress["heartbeat"] = {
                "time": progress["updated"],
                "segment": seg_num,
                "line": f"cutoff_timeout: {exc}",
            }
            atomic_write_json(progress_path, progress)
            write_markdown_report(report_path, progress)
            break
        progress["heartbeat"] = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "segment": seg_num,
            "line": "training_complete",
        }
        atomic_write_json(progress_path, progress)

        try:
            white = eval_fn(seg_spec, which="white", root=ROOT, log=log, timeout=remaining)
        except CommandTimeoutError:
            progress["status"] = "stopped_cutoff"
            progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(progress_path, progress)
            write_markdown_report(report_path, progress)
            break
        seg_record = dict(progress["segments"][seg_key])
        seg_record["train"] = train_info
        seg_record["white_100"] = white
        progress["segments"][seg_key] = seg_record
        atomic_write_json(progress_path, progress)

        try:
            gold = eval_fn(seg_spec, which="gold", root=ROOT, log=log, timeout=remaining)
        except CommandTimeoutError:
            progress["status"] = "stopped_cutoff"
            progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(progress_path, progress)
            write_markdown_report(report_path, progress)
            break
        seg_record = dict(progress["segments"][seg_key])
        seg_record["gold_bench_500"] = gold
        white_pct = float(white.get("win_rate_pct", 0.0) or 0.0)
        gold_pct = float(gold.get("win_rate_pct", 0.0) or 0.0)
        gold_ante = float(gold.get("mean_ante", 0.0) or 0.0)
        new_conv = advance_convergence(
            progress["convergence"],
            spec,
            gold_win_pct=gold_pct,
            gold_mean_ante=gold_ante,
            white_win_pct=white_pct,
            segment_label=seg_key,
        )
        progress["convergence"] = new_conv
        best_decision = update_best_checkpoint(
            progress,
            label=f"v31c Seg {seg_num}",
            segment=seg_record,
            spec=spec,
        )
        seg_record["best_decision"] = best_decision
        seg_record["complete"] = True
        seg_record["status"] = "completed"
        progress["segments"][seg_key] = seg_record
        progress["next_segment"] = seg_num + 1
        processed_this_run += 1
        progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        progress["total_wall_s"] = round(
            float(progress.get("total_wall_s", 0.0) or 0.0)
            + (time.monotonic() - t_driver),
            2,
        )
        if new_conv.get("status") == "converged_stop":
            progress["status"] = "converged_stop"
        log(
            f"seg{seg_num} result: lr={seg_spec.lr} White100={white_pct:.2f}% "
            f"Gold500={gold_pct:.2f}%/ante={gold_ante:.3f} "
            f"best_promoted={best_decision.get('promoted')} "
            f"lr_next={new_conv.get('lr')} status={new_conv.get('status')}"
        )
        atomic_write_json(progress_path, progress)
        write_markdown_report(report_path, progress)
        if new_conv.get("status") == "converged_stop":
            break
    progress["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(progress_path, progress)
    write_markdown_report(report_path, progress)
    return progress


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-in", type=Path, default=None)
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
    )
    parser.add_argument("--deck", default="b_red")
    parser.add_argument("--back", default=None)
    parser.add_argument("--reward-mode", default=DEFAULT_REWARD_MODE)
    parser.add_argument("--stake-mix", "--stake-mixture", dest="stake_mix", default=DEFAULT_STAKE_MIX)
    parser.add_argument("--policy-head-mode", choices=["phase_multi", "pointer_v1"], default="pointer_v1")
    parser.add_argument("--reward-config", default="configs/v15_transformer.json")
    parser.add_argument("--experiment", default="v31c_pointer_v1_convergence")
    parser.add_argument("--artifact-prefix", default=DEFAULT_ARTIFACT_PREFIX)
    parser.add_argument("--artifacts-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--progress-path", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--cycles-per-segment", "--cycles", dest="cycles_per_segment", type=int, default=382)
    parser.add_argument("--ppo-total-cycles", type=int, default=3056)
    parser.add_argument("--seed-prefix", default="TOKEN_TRAIN_V31C_")
    parser.add_argument("--n-envs", type=int, default=512)
    parser.add_argument("--n-threads", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=32768)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--shop-ent-mult", type=float, default=1.0)
    parser.add_argument("--kl-beta0", type=float, default=0.0)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--play-score-prior-init", type=float, default=None)
    parser.add_argument("--reset-online-state", action="store_true")
    parser.add_argument("--allow-v8-to-v9-warmstart", action="store_true")
    parser.add_argument("--allow-v9-to-v10-warmstart", action="store_true")
    parser.add_argument("--allow-v9-to-v11-warmstart", action="store_true")
    parser.add_argument("--allow-v10-to-v11-warmstart", action="store_true")
    parser.add_argument("--enable-subset-scorer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--optimize-order", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--async-ring-buffer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--auto-hw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--eval-device", default="cpu")
    parser.add_argument("--eval-n-slots", type=int, default=64)
    parser.add_argument("--eval-n-threads", type=int, default=16)
    parser.add_argument("--eval-torch-threads", type=int, default=2)
    parser.add_argument(
        "--lr-ladder",
        default=",".join(f"{x:g}" for x in DEFAULT_LR_LADDER),
        help="Comma-separated positive LR ladder (default: 2.5e-5,1.25e-5,6.25e-6)",
    )
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--white-guard-pct", type=float, default=DEFAULT_WHITE_GUARD_PCT)
    parser.add_argument("--max-segments", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--cutoff-time", default=None, help="HH:MM, ISO datetime, epoch, or seconds")
    parser.add_argument("--dry-run", "--plan-only", dest="dry_run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Compatibility flag; partial resume is automatic")
    parser.add_argument("--extra-train-flag", action="append", default=[])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    spec = ConvergenceSpec(
        lr_ladder=parse_lr_ladder(args.lr_ladder),
        no_improve_patience=int(args.patience),
        white_guard_pct=float(args.white_guard_pct),
    )
    artifacts_dir = Path(args.artifacts_dir)
    if not artifacts_dir.is_absolute():
        artifacts_dir = ROOT / artifacts_dir
    progress_path = (
        Path(args.progress_path)
        if args.progress_path is not None
        else artifacts_dir / "v31c_converge_progress.json"
    )
    if not progress_path.is_absolute():
        progress_path = ROOT / progress_path
    report_path = (
        Path(args.report_path)
        if args.report_path is not None
        else artifacts_dir / "v31c_converge_report.md"
    )
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    if args.dry_run:
        progress = _load_or_init_progress(args, progress_path, spec) if progress_path.exists() else _new_progress(args, spec)
        seg_spec = build_segment_spec(
            args,
            progress,
            segments_dir=artifacts_dir,
            prefix=str(args.artifact_prefix),
        )
        plan = {
            "dry_run": True,
            "next_segment": seg_spec.segment_index,
            "lr": seg_spec.lr,
            "obs_version": seg_spec.obs_version,
            "deck": seg_spec.deck,
            "stake_mix": seg_spec.stake_mix,
            "reward_mode": seg_spec.reward_mode,
            "optimize_order": seg_spec.optimize_order,
            "train_cmd": build_train_cmd(seg_spec, root=ROOT),
            "eval_white_cmd": build_eval_cmd(seg_spec, which="white", root=ROOT),
            "eval_gold_cmd": build_eval_cmd(seg_spec, which="gold", root=ROOT),
            "convergence": progress.get("convergence"),
        }
        print(json.dumps(plan, indent=2), flush=True)
        return 0
    final = run_driver(
        args,
        progress_path=progress_path,
        report_path=report_path,
        segments_dir=artifacts_dir,
        spec=spec,
    )
    print(
        json.dumps(
            {
                "status": final.get("status"),
                "next_segment": final.get("next_segment"),
                "convergence": final.get("convergence"),
                "best_checkpoint": final.get("best_checkpoint"),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
