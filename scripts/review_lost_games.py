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
if (
    "cuda" not in _ARGV_LOWER
    and "v38c-auto" not in _ARGV_LOWER
    and "v39c-auto" not in _ARGV_LOWER
):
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
    is_v39c_preset,
    parse_args_with_preset,
    validate_v39c_seed_ids,
    validate_v39c_seed_window,
)
from balatro_fsd.review.postgame_review import (  # noqa: E402
    DEFAULT_REVIEW_CATEGORIES,
    EXIT_TRAIN_MAX_INDEX,
    ReviewConfig,
    exit_train_seeds,
    run_postgame_review,
    validate_exit_train_seed_range,
)

_DEFAULT_CATEGORIES_STR = ",".join(DEFAULT_REVIEW_CATEGORIES)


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
        default=_DEFAULT_CATEGORIES_STR,
        help=(
            "comma-separated inflection category filter "
            f"(default: {_DEFAULT_CATEGORIES_STR}; shop_decision remains opt-in)"
        ),
    )
    parser.add_argument(
        "--max-aborted-frac",
        type=float,
        default=0.25,
        help=(
            "R2 paired gate abort threshold: reject a review when original/best "
            "candidate aborted fraction exceeds this value in [0,1] (default 0.25)"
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
    parser.add_argument("--rollouts-k", type=int, default=32, help="paired CRN worlds per candidate (R2 default 32)")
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
            "P0-1 balanced extraction: action-agnostic category/seed round-robin "
            "with combat/noncombat per-seed quota (no CPS-specific dedup/quota; "
            "default ON; opt-out with --no-balanced-extraction; requires "
            "--rollout-engine pool)."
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
        default=0,
        help=(
            "Deprecated no-op legacy flag retained for CLI compatibility "
            "(default 0 = quiet); any nonzero value emits a UserWarning and "
            "balanced extraction still applies no CPS per-blind dedup."
        ),
    )
    parser.add_argument(
        "--cps-reserved-slots",
        type=int,
        default=0,
        help=(
            "Deprecated no-op legacy flag retained for CLI compatibility "
            "(default 0 = quiet); any nonzero value emits a UserWarning and no "
            "CPS reserved quota is applied (requested/selected stay 0)."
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
            "Deprecated no-op legacy flag retained for CLI compatibility; "
            "CPS-specific single-blind aux rescue is replaced by the action-agnostic "
            "low-win tie-break gate."
        ),
    )
    parser.add_argument(
        "--cps-clear-rate-min-delta",
        type=float,
        default=0.0625,
        help=(
            "Deprecated no-op legacy threshold retained for CLI compatibility "
            "(low-win clear_rate fallback uses the action-agnostic tie-break gate)."
        ),
    )
    parser.add_argument(
        "--cps-clear-rate-z",
        type=float,
        default=1.645,
        help="Deprecated no-op legacy threshold retained for CLI compatibility.",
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
        help=(
            "R2 uniform multi-round protocol H: every reviewed decision uses "
            "combat_multi:H with horizon_steps=max(horizon_steps,H*48) "
            "(default 2; action-agnostic, legacy flag name retained)"
        ),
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
    parser.add_argument(
        "--paired-gate-mode",
        choices=["split_half", "full_k_holm"],
        default="split_half",
        help="R2 paired CRN gate mode (default split_half; fallback full_k_holm opt-in)",
    )
    parser.add_argument(
        "--paired-fallback-full-k-holm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow full-K Holm-Bonferroni fallback when split-half is inconclusive.",
    )
    parser.add_argument("--paired-alpha", type=float, default=0.05)
    parser.add_argument("--paired-holm-alpha", type=float, default=0.05)
    parser.add_argument("--paired-min-pairs-fold", type=int, default=8)
    parser.add_argument("--paired-min-pairs-total", type=int, default=16)
    parser.add_argument("--paired-min-nonzero-pairs", type=int, default=4)
    parser.add_argument("--paired-max-invalid-pair-frac", type=float, default=0.05)
    parser.add_argument("--paired-delta-tie", type=float, default=0.02)
    parser.add_argument(
        "--eb-shrinkage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="R2 seed-grouped 5-fold out-of-fold empirical-Bayes shrinkage.",
    )
    parser.add_argument("--eb-folds", type=int, default=5)
    parser.add_argument("--eb-min-rows-mom", type=int, default=200)
    parser.add_argument("--eb-tau0", type=float, default=0.05)
    parser.add_argument("--seed-weight-cap", type=float, default=2.0)
    parser.add_argument(
        "--positive-mining",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="R2 winning-run positive mining (Gen1 default OFF).",
    )
    parser.add_argument("--positive-candidates-m", type=int, default=6)
    parser.add_argument("--positive-max-inflections", type=int, default=256)
    parser.add_argument("--positive-max-per-seed", type=int, default=2)
    parser.add_argument("--positive-window-decisions", type=int, default=8)
    parser.add_argument("--positive-delta-ni", type=float, default=0.02)
    parser.add_argument("--positive-alpha-ni", type=float, default=0.05)
    parser.add_argument("--positive-repeat-k", type=int, default=16)
    parser.add_argument("--positive-row-share-cap", type=float, default=0.25)
    parser.add_argument("--positive-weight-share-target", type=float, default=0.15)
    parser.add_argument("--positive-weight-share-cap", type=float, default=0.25)
    parser.add_argument("--positive-min-cluster-visit", type=int, default=3)
    parser.add_argument("--positive-min-distinct-seed-support", type=int, default=3)
    parser.add_argument("--positive-min-confirmed-seed-support", type=int, default=2)
    parser.add_argument("--positive-near-dup-jaccard", type=float, default=0.85)
    parser.add_argument("--positive-recent-k", type=int, default=2)
    parser.add_argument("--positive-gen1-enabled", action="store_true", default=False)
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
    preset_name = getattr(args, "preset", None)
    if is_v39c_preset(preset_name):
        validate_v39c_seed_window(
            seeds_start, num_seeds, exit_seed_max_index
        )
        validate_v39c_seed_ids(
            exit_train_seeds(
                seeds_start, num_seeds, max_index=exit_seed_max_index
            )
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
        paired_gate_mode=str(getattr(args, "paired_gate_mode", "split_half")),
        paired_fallback_full_k_holm=bool(
            getattr(args, "paired_fallback_full_k_holm", False)
        ),
        paired_alpha=float(getattr(args, "paired_alpha", 0.05)),
        paired_holm_alpha=float(getattr(args, "paired_holm_alpha", 0.05)),
        paired_min_pairs_fold=int(getattr(args, "paired_min_pairs_fold", 8)),
        paired_min_pairs_total=int(getattr(args, "paired_min_pairs_total", 16)),
        paired_min_nonzero_pairs=int(getattr(args, "paired_min_nonzero_pairs", 4)),
        paired_max_invalid_pair_frac=float(
            getattr(args, "paired_max_invalid_pair_frac", 0.05)
        ),
        paired_delta_tie=float(getattr(args, "paired_delta_tie", 0.02)),
        eb_shrinkage=bool(getattr(args, "eb_shrinkage", True)),
        eb_folds=int(getattr(args, "eb_folds", 5)),
        eb_min_rows_mom=int(getattr(args, "eb_min_rows_mom", 200)),
        eb_tau0=float(getattr(args, "eb_tau0", 0.05)),
        seed_weight_cap=float(getattr(args, "seed_weight_cap", 2.0)),
        positive_mining=bool(getattr(args, "positive_mining", False)),
        positive_candidates_m=int(getattr(args, "positive_candidates_m", 6)),
        positive_max_inflections=int(
            getattr(args, "positive_max_inflections", 256)
        ),
        positive_max_per_seed=int(getattr(args, "positive_max_per_seed", 2)),
        positive_window_decisions=int(
            getattr(args, "positive_window_decisions", 8)
        ),
        positive_delta_ni=float(getattr(args, "positive_delta_ni", 0.02)),
        positive_alpha_ni=float(getattr(args, "positive_alpha_ni", 0.05)),
        positive_repeat_k=int(getattr(args, "positive_repeat_k", 16)),
        positive_row_share_cap=float(
            getattr(args, "positive_row_share_cap", 0.25)
        ),
        positive_weight_share_target=float(
            getattr(args, "positive_weight_share_target", 0.15)
        ),
        positive_weight_share_cap=float(
            getattr(args, "positive_weight_share_cap", 0.25)
        ),
        positive_min_cluster_visit=int(
            getattr(args, "positive_min_cluster_visit", 3)
        ),
        positive_min_distinct_seed_support=int(
            getattr(args, "positive_min_distinct_seed_support", 3)
        ),
        positive_min_confirmed_seed_support=int(
            getattr(args, "positive_min_confirmed_seed_support", 2)
        ),
        positive_near_dup_jaccard=float(
            getattr(args, "positive_near_dup_jaccard", 0.85)
        ),
        positive_recent_k=int(getattr(args, "positive_recent_k", 2)),
        positive_gen1_enabled=bool(
            getattr(args, "positive_gen1_enabled", False)
        ),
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
        "seed_namespace": (
            f"EXIT_TRAIN_{int(config.seeds_start)}.."
            f"{int(config.seeds_start) + int(config.num_seeds) - 1}"
        ),
        "max_aborted_frac": config.max_aborted_frac,
        "device": str(config.device).strip().lower(),
        "pool_metrics": dict(pool_metrics),
    }
    if "adaptive_rollout" in report:
        summary["adaptive_rollout"] = report["adaptive_rollout"]
    if "unsolvable_exit_drop" in report:
        summary["unsolvable_exit_drop"] = report["unsolvable_exit_drop"]
    if "paired_gate" in report:
        summary["paired_gate"] = {
            k: report["paired_gate"].get(k)
            for k in (
                "protocol",
                "gate_mode",
                "k",
                "accepted_primary",
                "accepted_holm_fallback",
                "tie_break_applied",
                "positive_accepted",
            )
        }
    if "positive_mining" in report:
        summary["positive_mining"] = {
            k: report["positive_mining"].get(k)
            for k in (
                "enabled",
                "selected_for_eval",
                "accepted_positive",
                "accepted_positive_pre_prune",
                "pruned_positive_rows",
                "discarded_positive",
                "final_positive_rows",
                "final_positive_row_share",
            )
        }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
