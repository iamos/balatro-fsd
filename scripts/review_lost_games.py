#!/usr/bin/env python3
"""CLI entrypoint for the v38 public-state-only post-game review pipeline.

Examples:
  python scripts/review_lost_games.py --checkpoint artifacts/entity_token_v37a_seg7.pt \
      --seeds-start 0 --num-seeds 20 --stake 8 --device cpu \
      --out-dataset artifacts/v38_exit_review.jsonl \
      --out-report artifacts/v38_review_report.json

  python scripts/review_lost_games.py --checkpoint <ckpt> --smoke \
      --out-dataset /tmp/exit.jsonl --out-report /tmp/report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Hide CUDA unless explicitly requested or auto preset may select it.
_ARGV_LOWER = " ".join(sys.argv).lower()
if "cuda" not in _ARGV_LOWER and "v38c-auto" not in _ARGV_LOWER:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.cli_presets import (  # noqa: E402
    REVIEW_PRESET_NAMES,
    REVIEW_SCRIPT,
    STANDARD_DEFAULTS,
    effective_config_json,
    parse_args_with_preset,
)
from balatro_fsd.review.postgame_review import (  # noqa: E402
    EXIT_TRAIN_MAX_INDEX,
    ReviewConfig,
    run_postgame_review,
    validate_exit_train_seed_range,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "v38 public-state-only post-game review: PIMC counterfactual replay "
            "over lost EXIT_TRAIN episodes."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="pointer_v1 + p_win checkpoint")
    parser.add_argument("--seeds-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument(
        "--max-inflections",
        type=int,
        default=int(STANDARD_DEFAULTS["max_inflections"]),
        help=(
            "Global inflection budget for balanced extraction "
            f"(standard default {STANDARD_DEFAULTS['max_inflections']})."
        ),
    )
    parser.add_argument(
        "--max-inflections-per-seed",
        type=int,
        default=8,
        help="per-seed inflection cap so extraction spreads evenly across lost runs",
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help=(
            "optional comma-separated inflection category filter "
            "(legacy: boss_blunder,combat_critical,missed_lethal_discard,"
            "combat_panic_sell,shop_skip,other; opt-in non-combat expansion: "
            "shop_decision,pack_opening,blind_select)"
        ),
    )
    parser.add_argument(
        "--max-aborted-frac",
        type=float,
        default=None,
        help=(
            "opt-in review acceptance gate: reject a review when original/best "
            "candidate aborted fraction exceeds this value in [0,1]"
        ),
    )
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=EXIT_TRAIN_MAX_INDEX,
        help=(
            "maximum allowed EXIT_TRAIN seed index (default 1999; benchmark/sealed "
            "prefix guards remain enforced)"
        ),
    )
    parser.add_argument("--candidates-m", type=int, default=4)
    parser.add_argument("--rollouts-k", type=int, default=16)
    parser.add_argument(
        "--adaptive-rollout-z",
        type=float,
        default=None,
        help=(
            "Opt-in 0-heuristic adaptive rollout early stop: z * combined_SE "
            "dominance threshold (default None = OFF / legacy fixed K)."
        ),
    )
    parser.add_argument(
        "--adaptive-min-rollouts",
        type=int,
        default=0,
        help=(
            "Minimum rollout count before adaptive early stop is allowed "
            "(requires --adaptive-rollout-z; default 0 = OFF)."
        ),
    )
    parser.add_argument(
        "--drop-unsolvable-exit-rows",
        action="store_true",
        default=False,
        help=(
            "Opt-in ExIt-policy-only drop of unsolvable_blind combat rows "
            "(default OFF; value/GRVC/PPO learning data untouched)."
        ),
    )
    parser.add_argument(
        "--pwin-floor-eps",
        type=float,
        default=0.05,
        help=(
            "Bounded-statistic p_win floor for adaptive all_hopeless / "
            "unsolvable_blind Wilson upper bound tests (default 0.05)."
        ),
    )
    parser.add_argument("--min-delta-pwin", type=float, default=0.05)
    parser.add_argument(
        "--balanced-extraction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "P0-1 balanced extraction: round-robin all lost seeds, combat/noncombat "
            "per-seed quota, cPS blind dedup, and crisis-cPS reserved slots "
            "(v38g-validated default ON; opt-out with --no-balanced-extraction; "
            "requires --rollout-engine pool)."
        ),
    )
    parser.add_argument(
        "--ante-stratified-noncombat",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["ante_stratified_noncombat"]),
        help=(
            "Balanced extraction: stratify non-combat categories across Ante "
            "buckets (1/2/3/4/5+) round-robin (standard default ON; opt-out "
            "with --no-ante-stratified-noncombat)."
        ),
    )
    parser.add_argument(
        "--noncombat-exploration-injection",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["noncombat_exploration_injection"]),
        help=(
            "Inject missing legal non-combat action-space candidates for "
            "shop/pack/blind_select (standard default ON; opt-out with "
            "--no-noncombat-exploration-injection)."
        ),
    )
    parser.add_argument(
        "--noncombat-candidates-m",
        type=int,
        default=int(STANDARD_DEFAULTS["noncombat_candidates_m"]),
        help=(
            "Non-combat candidate budget when exploration injection is enabled "
            f"(standard default {STANDARD_DEFAULTS['noncombat_candidates_m']})."
        ),
    )
    parser.add_argument(
        "--cps-max-per-blind",
        type=int,
        default=2,
        help="Max combat_panic_sell rows per blind under balanced extraction (default 2).",
    )
    parser.add_argument(
        "--cps-reserved-slots",
        type=int,
        default=0,
        help=(
            "Global combat_panic_sell reserved slots under balanced extraction "
            "(default 0 = auto 10%% of max_inflections)."
        ),
    )
    parser.add_argument(
        "--balanced-combat-frac",
        type=float,
        default=0.5,
        help="Per-seed combat slot fraction under balanced extraction (default 0.5).",
    )
    parser.add_argument(
        "--pwin-tie-score-ratio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "P0-2: save candidate_final_score_ratio/candidate_clear_rate and apply "
            "final-score-ratio tie-break for combat p_win ties (v38g-validated "
            "default ON; opt-out with --no-pwin-tie-score-ratio)."
        ),
    )
    parser.add_argument(
        "--pwin-tie-eps",
        type=float,
        default=1.0e-4,
        help="p_win tie threshold for P0-2 score-ratio tie-break (default 1e-4).",
    )
    parser.add_argument(
        "--pwin-tie-se-mult",
        type=float,
        default=float(STANDARD_DEFAULTS["pwin_tie_se_mult"]),
        help=(
            "SE-aware p_win tie multiplier: tied when spread <= "
            "max(pwin_tie_eps, se_mult * combined_se) (default "
            f"{STANDARD_DEFAULTS['pwin_tie_se_mult']}; 0 disables SE extension)."
        ),
    )
    parser.add_argument(
        "--pwin-tie-metric",
        choices=["score_ratio", "clear_rate"],
        default=str(STANDARD_DEFAULTS["pwin_tie_metric"]),
        help=(
            "Pure-physics tie-break metric on statistically tied combat rows: "
            "candidate_final_score_ratio or candidate_clear_rate "
            f"(default {STANDARD_DEFAULTS['pwin_tie_metric']})."
        ),
    )
    parser.add_argument(
        "--pwin-tie-clear-rate-min-delta",
        type=float,
        default=float(STANDARD_DEFAULTS["pwin_tie_clear_rate_min_delta"]),
        help=(
            "Minimum candidate_clear_rate gain when --pwin-tie-metric=clear_rate "
            f"(default {STANDARD_DEFAULTS['pwin_tie_clear_rate_min_delta']})."
        ),
    )
    parser.add_argument(
        "--score-ratio-min-delta",
        type=float,
        default=0.02,
        help="Minimum final-score-ratio gain for P0-2 tie-break (default 0.02).",
    )
    parser.add_argument(
        "--cps-single-blind-aux",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "P1-1: rescue combat_panic_sell Type A via single-blind "
            "candidate_clear_rate delta/z gate (v38g-validated default ON; "
            "opt-out with --no-cps-single-blind-aux)."
        ),
    )
    parser.add_argument(
        "--cps-clear-rate-min-delta",
        type=float,
        default=0.0625,
        help="Minimum single-blind clear-rate delta for P1-1 aux accept (default 0.0625).",
    )
    parser.add_argument(
        "--cps-clear-rate-z",
        type=float,
        default=1.645,
        help="Combined-SE z threshold for P1-1 aux accept (default 1.645).",
    )
    parser.add_argument(
        "--min-orig-pwin",
        type=float,
        default=0.0,
        help="skip already-doomed states where max(p_win, prev_p_win) < threshold",
    )
    parser.add_argument(
        "--sell-multi-round-blinds",
        type=int,
        default=2,
        help="blinds to simulate via pure multi-round rollout when SellJoker is among combat candidates (1=single blind)",
    )
    parser.add_argument(
        "--exempt-panic-sell-min-pwin",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exempt combat_panic_sell inflections from --min-orig-pwin floor",
    )
    parser.add_argument("--z-thresh", type=float, default=1.645)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dataset", default="artifacts/v38_exit_review.jsonl")
    parser.add_argument("--out-report", default="artifacts/v38_review_report.json")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--horizon-play-actions", type=int, default=8)
    parser.add_argument("--horizon-steps", type=int, default=96)
    parser.add_argument("--budget-ms", type=float, default=60000.0)
    parser.add_argument(
        "--n-slots",
        type=int,
        default=4,
        help="NativeEvalArena slots for Phase-1 seed outcome evaluation (legacy default 4, batched 64..256)",
    )
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--replay-slots",
        type=int,
        default=1,
        help="Phase-2 lost-seed chunk replay slots (pool engine; 64..256)",
    )
    parser.add_argument("--pool-slots", type=int, default=1024)
    parser.add_argument(
        "--pool-subpools",
        type=int,
        default=1,
        help="K-way split-pool opt-in: 1=single pool, 2/3=ping-pong subpools (each with --pool-slots slots)",
    )
    parser.add_argument(
        "--cuda-copy-stream",
        action="store_true",
        help="CUDA opt-in: run pinned H2D copies on a dedicated copy stream",
    )
    parser.add_argument("--rayon-threads", type=int, default=4)
    parser.add_argument("--no-pool-finite-check", action="store_true")
    parser.add_argument(
        "--save-all-candidates",
        action="store_true",
        help="GISE opt-in: save all analyzed inflections and M-candidate arrays to ExIt NPZ",
    )
    parser.add_argument("--deck", default="b_red")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="fast CPU-only end-to-end check (2 seeds, K=4, max 2 inflections)",
    )
    parser.add_argument(
        "--preset",
        choices=REVIEW_PRESET_NAMES,
        default=None,
        help="Named CLI preset; explicit flags override preset values.",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="Print final resolved config as sorted JSON and exit 0 without running.",
    )
    parser.set_defaults(rollout_engine="pool")
    return parser


def _display_path(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(_REPO_ROOT))
    except Exception:
        return p.name


def args_to_config(args: argparse.Namespace) -> ReviewConfig:
    seeds_start = int(args.seeds_start)
    num_seeds = int(args.num_seeds)
    rollouts_k = int(args.rollouts_k)
    max_inflections = int(args.max_inflections)
    max_inflections_per_seed = int(args.max_inflections_per_seed)
    categories_raw = getattr(args, "categories", None)
    categories: tuple[str, ...] | None = None
    if categories_raw is not None and str(categories_raw).strip():
        categories = tuple(
            part.strip() for part in str(categories_raw).split(",") if part.strip()
        )
    max_steps = int(args.max_steps)
    n_slots = int(args.n_slots)
    n_threads = int(args.n_threads)
    replay_slots = int(args.replay_slots)
    pool_slots = int(args.pool_slots)
    pool_subpools = int(args.pool_subpools)
    if args.smoke:
        seeds_start = 0
        num_seeds = 2
        rollouts_k = 4
        max_inflections = min(max_inflections, 2)
        max_inflections_per_seed = min(max_inflections_per_seed, 2)
        max_steps = min(max_steps, 400)
        n_slots = 1
        n_threads = 1
        replay_slots = 1
        pool_slots = min(int(args.pool_slots), 64)
        pool_subpools = 1
    exit_seed_max_index = int(
        getattr(args, "exit_seed_max_index", EXIT_TRAIN_MAX_INDEX)
    )
    validate_exit_train_seed_range(
        seeds_start, num_seeds, max_index=exit_seed_max_index
    )
    return ReviewConfig(
        seeds_start=seeds_start,
        num_seeds=num_seeds,
        stake=int(args.stake),
        max_inflections=max_inflections,
        max_inflections_per_seed=max_inflections_per_seed,
        categories=categories,
        candidates_m=int(args.candidates_m),
        rollouts_k=rollouts_k,
        min_delta_pwin=float(args.min_delta_pwin),
        min_orig_pwin=float(args.min_orig_pwin),
        sell_multi_round_blinds=int(args.sell_multi_round_blinds),
        exempt_panic_sell_min_pwin=bool(args.exempt_panic_sell_min_pwin),
        balanced_extraction=bool(args.balanced_extraction),
        ante_stratified_noncombat=bool(args.ante_stratified_noncombat),
        noncombat_exploration_injection=bool(
            args.noncombat_exploration_injection
        ),
        noncombat_candidates_m=int(args.noncombat_candidates_m),
        cps_max_per_blind=int(args.cps_max_per_blind),
        cps_reserved_slots=int(args.cps_reserved_slots),
        balanced_combat_frac=float(args.balanced_combat_frac),
        pwin_tie_score_ratio=bool(args.pwin_tie_score_ratio),
        pwin_tie_eps=float(args.pwin_tie_eps),
        pwin_tie_se_mult=float(args.pwin_tie_se_mult),
        pwin_tie_metric=str(args.pwin_tie_metric),
        pwin_tie_clear_rate_min_delta=float(
            args.pwin_tie_clear_rate_min_delta
        ),
        score_ratio_min_delta=float(args.score_ratio_min_delta),
        cps_single_blind_aux=bool(args.cps_single_blind_aux),
        cps_clear_rate_min_delta=float(args.cps_clear_rate_min_delta),
        cps_clear_rate_z=float(args.cps_clear_rate_z),
        z_thresh=float(args.z_thresh),
        device=str(args.device),
        max_steps=max_steps,
        horizon_play_actions=int(args.horizon_play_actions),
        horizon_steps=int(args.horizon_steps),
        budget_ms=float(args.budget_ms),
        use_ema=bool(args.use_ema),
        n_slots=n_slots,
        n_threads=n_threads,
        torch_threads=int(args.torch_threads),
        deck=str(args.deck),
        rollout_engine="pool",
        replay_slots=replay_slots,
        pool_slots=pool_slots,
        pool_subpools=pool_subpools,
        cuda_copy_stream=bool(args.cuda_copy_stream),
        rayon_threads=int(args.rayon_threads),
        pool_obs_check_finite=not bool(args.no_pool_finite_check),
        save_all_candidates=bool(args.save_all_candidates),
        max_aborted_frac=getattr(args, "max_aborted_frac", None),
        exit_seed_max_index=exit_seed_max_index,
        adaptive_rollout_z=getattr(args, "adaptive_rollout_z", None),
        adaptive_min_rollouts=int(getattr(args, "adaptive_min_rollouts", 0) or 0),
        drop_unsolvable_exit_rows=bool(
            getattr(args, "drop_unsolvable_exit_rows", False)
        ),
        pwin_floor_eps=float(getattr(args, "pwin_floor_eps", 0.05)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parse_args_with_preset(parser, REVIEW_SCRIPT, argv)
    except ValueError as exc:
        print(f"[review] rejected: {exc}", file=sys.stderr)
        return 2
    if bool(getattr(args, "print_effective_config", False)):
        print(effective_config_json(args))
        return 0
    try:
        config = args_to_config(args)
        config.validate()
        pool_metrics: dict[str, float] = {}
        report = run_postgame_review(
            config=config,
            checkpoint=args.checkpoint,
            out_dataset=args.out_dataset,
            out_report=args.out_report,
            metrics_out=pool_metrics,
        )
    except ValueError as exc:
        print(f"[review] rejected: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # keep CLI errors concise and privacy-safe
        print(f"[review] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    out_dataset = str(args.out_dataset)
    if out_dataset.lower().endswith(".npz"):
        dataset_jsonl = Path(out_dataset).with_suffix(".jsonl")
    elif out_dataset.lower().endswith(".jsonl"):
        dataset_jsonl = Path(out_dataset)
    else:
        dataset_jsonl = Path(out_dataset + ".jsonl")
    summary: dict[str, Any] = {
        "schema": report.get("schema"),
        "episodes": {
            "requested": report["episodes"]["seeds_requested"],
            "won": report["episodes"]["won"],
            "lost": report["episodes"]["lost"],
        },
        "inflections": {
            "total": report["inflections"]["total"],
            "accepted": report["inflections"]["accepted"],
            "by_category": {
                cat: report["inflections"]["by_category"][cat]["count"]
                for cat in report.get("required_categories", [])
            },
        },
        "dataset": {
            "jsonl": _display_path(dataset_jsonl),
            "records": report["exit_distillation_contract"]["records"],
            "total_records": report["exit_distillation_contract"].get(
                "total_records", report["exit_distillation_contract"]["records"]
            ),
            "accepted_records": report["exit_distillation_contract"].get(
                "accepted_records", report["exit_distillation_contract"]["records"]
            ),
        },
        "report": _display_path(args.out_report),
        "seed_namespace": f"EXIT_TRAIN_0..{config.exit_seed_max_index}",
        "max_aborted_frac": config.max_aborted_frac,
        "device": str(config.device).strip().lower(),
        "pool_metrics": dict(pool_metrics),
    }
    if "adaptive_rollout" in report:
        summary["adaptive_rollout"] = report["adaptive_rollout"]
    if "unsolvable_exit_drop" in report:
        summary["unsolvable_exit_drop"] = report["unsolvable_exit_drop"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
