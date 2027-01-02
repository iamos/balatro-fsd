#!/usr/bin/env python3
"""Section-level benchmark for the closed-loop review pool (offline, opt-in).

Run only when no live training/evaluation segment is active for GPU/MPS runs.
The script is read-only with respect to repo artifacts unless --out-json is given;
review outputs are written into a temporary directory.

Sections reported (seconds, and % of wall when wall_s > 0):
  phase1_eval_s, replay_extract_s, pool_driver_s, rust_step_s,
  h2d_s, forward_s, sample_s, d2h_s, decode_s, phase2_total_s
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

# Keep CUDA hidden unless explicitly requested (same policy as review_lost_games.py).
if "cuda" not in " ".join(sys.argv).lower():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.review.postgame_review import (  # noqa: E402
    ReviewConfig,
    run_postgame_review,
)

TIMING_KEYS = (
    "phase1_eval_s",
    "replay_extract_s",
    "pool_driver_s",
    "rust_step_s",
    "h2d_s",
    "forward_s",
    "sample_s",
    "d2h_s",
    "decode_s",
    "phase2_total_s",
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark public-state-only closed-loop review pool sections."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--smoke", action="store_true", help="tiny 2-seed wiring check")
    p.add_argument("--seeds-start", type=int, default=0)
    p.add_argument("--num-seeds", type=int, default=50)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--max-inflections", type=int, default=32)
    p.add_argument("--max-inflections-per-seed", type=int, default=8)
    p.add_argument("--candidates-m", type=int, default=4)
    p.add_argument("--rollouts-k", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--rollout-engine", choices=("pool", "legacy"), default="pool")
    p.add_argument("--n-slots", type=int, default=64)
    p.add_argument("--n-threads", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--replay-slots", type=int, default=64)
    p.add_argument("--pool-slots", type=int, default=1024)
    p.add_argument("--pool-subpools", type=int, default=1)
    p.add_argument("--cuda-copy-stream", action="store_true")
    p.add_argument("--rayon-threads", type=int, default=4)
    p.add_argument("--no-pool-finite-check", action="store_true")
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--horizon-play-actions", type=int, default=8)
    p.add_argument("--horizon-steps", type=int, default=96)
    p.add_argument("--budget-ms", type=float, default=60000.0)
    p.add_argument("--deck", default="b_red")
    p.add_argument("--out-json", default=None)
    return p


def _build_config(args: argparse.Namespace) -> ReviewConfig:
    seeds_start = int(args.seeds_start)
    num_seeds = int(args.num_seeds)
    max_inflections = int(args.max_inflections)
    max_inflections_per_seed = int(args.max_inflections_per_seed)
    rollouts_k = int(args.rollouts_k)
    n_slots = int(args.n_slots)
    n_threads = int(args.n_threads)
    replay_slots = int(args.replay_slots)
    pool_slots = int(args.pool_slots)
    pool_subpools = int(args.pool_subpools)
    if args.smoke:
        num_seeds = min(num_seeds, 2)
        max_inflections = min(max_inflections, 2)
        max_inflections_per_seed = min(max_inflections_per_seed, 2)
        rollouts_k = min(rollouts_k, 4)
        n_slots = min(n_slots, 2)
        n_threads = min(n_threads, 1)
        replay_slots = min(replay_slots, 2)
        pool_slots = min(pool_slots, 64)
        pool_subpools = min(pool_subpools, 2)
        args.horizon_steps = min(int(args.horizon_steps), 4)
        args.horizon_play_actions = min(int(args.horizon_play_actions), 1)
        args.max_steps = min(int(args.max_steps), 160)
    return ReviewConfig(
        seeds_start=seeds_start,
        num_seeds=num_seeds,
        stake=int(args.stake),
        max_inflections=max_inflections,
        max_inflections_per_seed=max_inflections_per_seed,
        candidates_m=int(args.candidates_m),
        rollouts_k=rollouts_k,
        device=str(args.device),
        rollout_engine=str(args.rollout_engine),
        replay_slots=replay_slots,
        pool_slots=pool_slots,
        pool_subpools=pool_subpools,
        cuda_copy_stream=bool(args.cuda_copy_stream),
        rayon_threads=int(args.rayon_threads),
        pool_obs_check_finite=not bool(args.no_pool_finite_check),
        use_ema=bool(args.use_ema),
        n_slots=n_slots,
        n_threads=n_threads,
        torch_threads=int(args.torch_threads),
        max_steps=int(args.max_steps),
        horizon_play_actions=int(args.horizon_play_actions),
        horizon_steps=int(args.horizon_steps),
        budget_ms=float(args.budget_ms),
        deck=str(args.deck),
    )


def _peak_rss_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def _reset_device_peak_stats(device_str: str) -> None:
    try:
        import torch

        if device_str == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception as _exc:
        _LOG.debug("suppressed non-fatal error at L150: %s", _exc)


def _device_memory_report(device_str: str) -> dict[str, Any]:
    out: dict[str, Any] = {"device_backend": device_str}
    try:
        import torch

        if device_str == "cuda" and torch.cuda.is_available():
            mib = 1024.0 * 1024.0
            out["device_memory_allocated_mb"] = round(
                float(torch.cuda.memory_allocated()) / mib, 3
            )
            out["device_max_memory_allocated_mb"] = round(
                float(torch.cuda.max_memory_allocated()) / mib, 3
            )
            out["device_max_memory_reserved_mb"] = round(
                float(torch.cuda.max_memory_reserved()) / mib, 3
            )
        elif device_str == "mps" and torch.backends.mps.is_available():
            mib = 1024.0 * 1024.0
            if hasattr(torch.mps, "current_allocated_memory"):
                out["device_memory_allocated_mb"] = round(
                    float(torch.mps.current_allocated_memory()) / mib, 3
                )
            if hasattr(torch.mps, "driver_allocated_memory"):
                out["device_driver_allocated_mb"] = round(
                    float(torch.mps.driver_allocated_memory()) / mib, 3
                )
            if hasattr(torch.mps, "recommended_max_memory"):
                out["device_recommended_max_memory_mb"] = round(
                    float(torch.mps.recommended_max_memory()) / mib, 3
                )
        else:
            out["device_memory_note"] = "no accelerator memory reported for this device"
    except Exception as exc:  # pragma: no cover - host/env specific
        out["device_memory_error"] = type(exc).__name__
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = _build_config(args)
    try:
        config.validate()
        timings: dict[str, float] = {}
        metrics: dict[str, float] = {}
        rss_before = _peak_rss_bytes()
        _reset_device_peak_stats(config.device)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            t0 = time.perf_counter()
            report = run_postgame_review(
                config=config,
                checkpoint=args.checkpoint,
                out_dataset=tmp / "exit_bench.jsonl",
                out_report=tmp / "review_bench.json",
                timing_out=timings,
                metrics_out=metrics,
            )
            wall_s = time.perf_counter() - t0
        memory = {
            "rss_before_mb": round(float(rss_before) / (1024.0 * 1024.0), 3),
            "peak_rss_mb": round(
                float(_peak_rss_bytes()) / (1024.0 * 1024.0), 3
            ),
            **_device_memory_report(config.device),
        }
    except Exception as exc:  # keep CLI output concise and privacy-safe
        print(f"[bench] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    timing_s = {key: round(float(timings.get(key, 0.0)), 6) for key in TIMING_KEYS}
    timing_pct = {
        key: round(100.0 * float(timing_s[key]) / wall_s, 3) if wall_s > 0 else 0.0
        for key in TIMING_KEYS
    }
    rollouts_evaluated = 0
    for review in report.get("reviews", []):
        rollouts_evaluated += int(review.get("n_candidates", 0)) * int(
            review.get("rollouts_k", 0)
        )
    summary: dict[str, Any] = {
        "schema": "closed_loop_pool_bench_v1",
        "checkpoint": Path(str(args.checkpoint)).name,
        "device": config.device,
        "rollout_engine": config.rollout_engine,
        "config": {
            "seeds_start": config.seeds_start,
            "num_seeds": config.num_seeds,
            "stake": config.stake,
            "max_inflections": config.max_inflections,
            "max_inflections_per_seed": config.max_inflections_per_seed,
            "candidates_m": config.candidates_m,
            "rollouts_k": config.rollouts_k,
            "n_slots": config.n_slots,
            "n_threads": config.n_threads,
            "torch_threads": config.torch_threads,
            "replay_slots": config.replay_slots,
            "pool_slots": config.pool_slots,
            "pool_subpools": config.pool_subpools,
            "cuda_copy_stream": config.cuda_copy_stream,
            "rayon_threads": config.rayon_threads,
            "horizon_play_actions": config.horizon_play_actions,
            "horizon_steps": config.horizon_steps,
            "use_ema": config.use_ema,
        },
        "wall_s": round(wall_s, 6),
        "timing_s": timing_s,
        "timing_pct_of_wall": timing_pct,
        "occupancy": {
            "total_slots": int(metrics.get("pool_total_capacity", 0.0)),
            "avg_slot_occupancy_pct": round(
                float(metrics.get("pool_avg_slot_occupancy_pct", 0.0)), 3
            ),
            "min_slot_occupancy_pct": round(
                float(metrics.get("pool_min_slot_occupancy_pct", 0.0)), 3
            ),
            "peak_active_slots": int(metrics.get("pool_peak_active_slots", 0.0)),
            "peak_slot_occupancy_pct": round(
                float(metrics.get("pool_peak_slot_occupancy_pct", 0.0)), 3
            ),
            "subpool_assigned_tasks": {
                f"subpool_{idx}": int(
                    metrics.get(f"pool_{idx}_assigned_tasks", 0.0)
                )
                for idx in range(int(config.pool_subpools))
            },
        },
        "memory": memory,
        "episodes": {
            "requested": int(report["episodes"]["seeds_requested"]),
            "lost": int(report["episodes"]["lost"]),
            "won": int(report["episodes"]["won"]),
        },
        "inflections": int(report["inflections"]["total"]),
        "rollouts_evaluated": int(rollouts_evaluated),
        "inflections_per_s": round(
            float(report["inflections"]["total"]) / wall_s, 6
        )
        if wall_s > 0
        else 0.0,
        "rollouts_per_s": round(float(rollouts_evaluated) / wall_s, 6)
        if wall_s > 0
        else 0.0,
    }
    lines = [
        "[bench] section                      seconds       %wall",
        *[
            f"[bench] {key:<28} {timing_s[key]:>10.4f} {timing_pct[key]:>9.2f}%"
            for key in TIMING_KEYS
        ],
        f"[bench] occupancy avg={summary['occupancy']['avg_slot_occupancy_pct']:.2f}% "
        f"min={summary['occupancy']['min_slot_occupancy_pct']:.2f}% "
        f"peak={summary['occupancy']['peak_slot_occupancy_pct']:.2f}% "
        f"slots={summary['occupancy']['total_slots']}",
        f"[bench] memory peak_rss={memory['peak_rss_mb']:.2f} MiB"
        + (
            f" cuda_max_alloc={memory['device_max_memory_allocated_mb']:.2f} MiB"
            if "device_max_memory_allocated_mb" in memory
            else (
                f" mps_driver={memory['device_driver_allocated_mb']:.2f} MiB"
                if "device_driver_allocated_mb" in memory
                else ""
            )
        ),
    ]
    print("\n".join(lines))
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
