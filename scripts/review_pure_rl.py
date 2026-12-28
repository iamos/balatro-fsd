#!/usr/bin/env python3
"""CLI entrypoint for v39d Pure-RL VSR + Ante 1-3 counterfactual ExIt.

Zero human categories / zero strategy heuristics. Example (CPU smoke):
  python scripts/review_pure_rl.py --checkpoint <ckpt> --smoke \
      --out-dataset /tmp/pure_rl.jsonl --out-report /tmp/pure_rl.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Hide CUDA unless explicitly requested in argv (CPU/MPS-safe default).
if "cuda" not in " ".join(sys.argv).lower():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.cli_presets import (  # noqa: E402
    V39D_EXIT_SEED_MAX_INDEX,
    V39D_NUM_SEEDS,
    V39D_SEED_START,
    effective_config_json,
)
from balatro_fsd.review.pure_rl_vsr import (  # noqa: E402
    VSR_SELECTION_POLICY,
    VSRConfig,
    run_pure_rl_vsr,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "v39d pure-RL VSR review: outcome-variance top-quantile + failure-run "
            "Ante 1-3 PublicSnapshotRing<3> anchors, public-snapshot paired-CRN "
            "candidate evaluation with strict primary p_win gate (tie-break OFF)."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="pointer_v1 + p_win checkpoint")
    parser.add_argument("--seeds-start", type=int, default=V39D_SEED_START)
    parser.add_argument("--num-seeds", type=int, default=V39D_NUM_SEEDS)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=V39D_EXIT_SEED_MAX_INDEX,
    )
    parser.add_argument("--deck", default="b_red")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=128)
    parser.add_argument("--n-threads", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--replay-slots", type=int, default=128)
    parser.add_argument("--pool-slots", type=int, default=1024)
    parser.add_argument("--pool-subpools", type=int, default=2)
    parser.add_argument("--rayon-threads", type=int, default=24)
    parser.add_argument(
        "--no-pool-finite-check",
        action="store_true",
        default=False,
    )
    parser.add_argument("--anchor-quantile", type=float, default=0.90)
    parser.add_argument(
        "--failure-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--variance-ante-min", type=int, default=1)
    parser.add_argument("--variance-ante-max", type=int, default=3)
    parser.add_argument("--ring-max-ante", type=int, default=3)
    parser.add_argument("--ring-ante-min", type=int, default=1)
    parser.add_argument("--ring-ante-max", type=int, default=3)
    parser.add_argument("--max-anchors", type=int, default=1024)
    parser.add_argument("--max-anchors-per-seed", type=int, default=4)
    parser.add_argument("--max-variance-anchors", type=int, default=512)
    parser.add_argument("--max-ring-anchors", type=int, default=512)
    parser.add_argument("--max-ring-per-seed", type=int, default=3)
    parser.add_argument("--candidates-m", type=int, default=6)
    parser.add_argument("--rollouts-k", type=int, default=32)
    parser.add_argument("--min-delta-pwin", type=float, default=0.05)
    parser.add_argument(
        "--paired-gate-mode",
        choices=["split_half", "full_k_holm"],
        default="split_half",
    )
    parser.add_argument(
        "--paired-fallback-full-k-holm",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--paired-alpha", type=float, default=0.05)
    parser.add_argument("--paired-holm-alpha", type=float, default=0.05)
    parser.add_argument("--paired-min-pairs-fold", type=int, default=8)
    parser.add_argument("--paired-min-pairs-total", type=int, default=16)
    parser.add_argument("--paired-min-nonzero-pairs", type=int, default=4)
    parser.add_argument("--paired-max-invalid-pair-frac", type=float, default=0.05)
    parser.add_argument("--max-aborted-frac", type=float, default=0.25)
    parser.add_argument("--horizon-play-actions", type=int, default=8)
    parser.add_argument("--horizon-steps", type=int, default=96)
    parser.add_argument("--sell-multi-round-blinds", type=int, default=2)
    parser.add_argument("--budget-ms", type=float, default=60000.0)
    parser.add_argument(
        "--out-dataset",
        default="artifacts/v39d_pure_rl_exit.jsonl",
    )
    parser.add_argument(
        "--out-report",
        default="artifacts/v39d_pure_rl_vsr_report.json",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="fast CPU-only end-to-end check (2 seeds inside window, K=4)",
    )
    parser.add_argument(
        "--allow-subwindow",
        action="store_true",
        default=False,
        help="Allow an EXIT_TRAIN sub-window inside 22000..23999 (tests/smoke).",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        default=False,
    )
    return parser


def args_to_config(args: argparse.Namespace) -> VSRConfig:
    seeds_start = int(args.seeds_start)
    num_seeds = int(args.num_seeds)
    exit_seed_max_index = int(args.exit_seed_max_index)
    allow_subwindow = bool(args.allow_subwindow)
    rollouts_k = int(args.rollouts_k)
    candidates_m = int(args.candidates_m)
    max_anchors = int(args.max_anchors)
    max_anchors_per_seed = int(args.max_anchors_per_seed)
    max_variance_anchors = int(args.max_variance_anchors)
    max_ring_anchors = int(args.max_ring_anchors)
    max_ring_per_seed = int(args.max_ring_per_seed)
    max_steps = int(args.max_steps)
    n_slots = int(args.n_slots)
    n_threads = int(args.n_threads)
    replay_slots = int(args.replay_slots)
    pool_slots = int(args.pool_slots)
    pool_subpools = int(args.pool_subpools)
    rayon_threads = int(args.rayon_threads)
    if args.smoke:
        seeds_start = V39D_SEED_START
        num_seeds = 2
        exit_seed_max_index = V39D_EXIT_SEED_MAX_INDEX
        allow_subwindow = True
        rollouts_k = 4
        candidates_m = 2
        max_anchors = min(max_anchors, 2)
        max_anchors_per_seed = min(max_anchors_per_seed, 2)
        max_variance_anchors = min(max_variance_anchors, max_anchors)
        max_ring_anchors = min(max_ring_anchors, max_anchors)
        max_ring_per_seed = min(max_ring_per_seed, 2)
        max_steps = min(max_steps, 400)
        n_slots = 1
        n_threads = 1
        replay_slots = 1
        pool_slots = min(pool_slots, 64)
        pool_subpools = 1
        rayon_threads = 1
    return VSRConfig(
        seeds_start=seeds_start,
        num_seeds=num_seeds,
        stake=int(args.stake),
        exit_seed_max_index=exit_seed_max_index,
        allow_subwindow=allow_subwindow,
        deck=str(args.deck),
        device=str(args.device),
        use_ema=bool(args.use_ema) and not bool(args.smoke),
        max_steps=max_steps,
        n_slots=n_slots,
        n_threads=n_threads,
        torch_threads=int(args.torch_threads),
        replay_slots=replay_slots,
        pool_slots=pool_slots,
        pool_subpools=pool_subpools,
        rayon_threads=rayon_threads,
        pool_obs_check_finite=not bool(args.no_pool_finite_check),
        anchor_quantile=float(args.anchor_quantile),
        failure_only=bool(args.failure_only),
        variance_ante_min=int(args.variance_ante_min),
        variance_ante_max=int(args.variance_ante_max),
        ring_max_ante=int(args.ring_max_ante),
        ring_ante_min=int(args.ring_ante_min),
        ring_ante_max=int(args.ring_ante_max),
        max_anchors=max_anchors,
        max_anchors_per_seed=max_anchors_per_seed,
        max_variance_anchors=max_variance_anchors,
        max_ring_anchors=max_ring_anchors,
        max_ring_per_seed=max_ring_per_seed,
        candidates_m=candidates_m,
        rollouts_k=rollouts_k,
        min_delta_pwin=float(args.min_delta_pwin),
        paired_gate_mode=str(args.paired_gate_mode),
        paired_fallback_full_k_holm=bool(args.paired_fallback_full_k_holm),
        paired_alpha=float(args.paired_alpha),
        paired_holm_alpha=float(args.paired_holm_alpha),
        paired_min_pairs_fold=int(args.paired_min_pairs_fold),
        paired_min_pairs_total=int(args.paired_min_pairs_total),
        paired_min_nonzero_pairs=int(args.paired_min_nonzero_pairs),
        paired_max_invalid_pair_frac=float(args.paired_max_invalid_pair_frac),
        max_aborted_frac=float(args.max_aborted_frac),
        horizon_play_actions=int(args.horizon_play_actions),
        horizon_steps=int(args.horizon_steps),
        sell_multi_round_blinds=int(args.sell_multi_round_blinds),
        budget_ms=float(args.budget_ms),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if bool(args.print_effective_config):
        try:
            config = args_to_config(args)
            config.validate()
        except ValueError as exc:
            print(f"[pure_rl_vsr] rejected: {exc}", file=sys.stderr)
            return 2
        print(effective_config_json(args))
        return 0
    try:
        config = args_to_config(args)
        config.validate()
        timing: dict[str, float] = {}
        metrics: dict[str, float] = {}
        report = run_pure_rl_vsr(
            config=config,
            checkpoint=args.checkpoint,
            out_dataset=args.out_dataset,
            out_report=args.out_report,
            timing_out=timing,
            metrics_out=metrics,
        )
    except ValueError as exc:
        print(f"[pure_rl_vsr] rejected: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(
            f"[pure_rl_vsr] failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    summary = {
        "schema": report.get("schema"),
        "selection_policy": VSR_SELECTION_POLICY,
        "public_state_only": True,
        "strategy_heuristics": False,
        "human_categories": False,
        "episodes": report.get("episodes"),
        "anchors": {
            "selection": report.get("anchors", {}).get("selection"),
            "evaluated": report.get("anchors", {}).get("pass2", {}).get(
                "anchors_evaluated"
            ),
            "accepted": report.get("anchors", {}).get("accepted"),
            "rejected": report.get("anchors", {}).get("rejected"),
            "gate_tie_break_enabled": False,
        },
        "dataset": report.get("dataset"),
        "report": args.out_report,
        "timing_s": report.get("timing_s"),
        "pool_metrics": report.get("pool_metrics"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
