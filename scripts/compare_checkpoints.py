#!/usr/bin/env python3
"""CPU-only two-checkpoint comparison scorecard.

Runs two pointer_v1 checkpoints over the same seed range and reports:
  - Wins / N, mean Ante, D1-3 death ratio
  - cSell (combat panic-sell) events and run ratio
  - four postmortem physical effort metrics (mean / median / <0.5 ratio):
    final_blind_score_ratio, final_hand_effort_current,
    final_hand_effort_retained, joker_count_drop

Sealed holdout seed prefixes (SEALED_HOLDOUT*, GOLD_HOLDOUT*) are rejected using
the same guard as review.postmortem.
"""

# ruff: noqa: F401 - compatibility shim re-exports the split eval modules.
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from balatro_fsd._native import NativeEvalArena  # noqa: E402

from balatro_fsd.diagnostics.eval_diversity import (  # noqa: E402
    EvalDiversityTracker,
    default_diversity_summary,
)
from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker  # noqa: E402
from balatro_fsd.eval.checkpoint_compare import (  # noqa: E402
    CAT_STRIDE,
    NUM_MACRO_ACTIONS,
    _model_forward,
    evaluate_checkpoint,
)
from balatro_fsd.eval.promotion_gate import (  # noqa: E402
    PROMOTION_GATE_THRESHOLDS,
    _gate_check,
    _gate_from_thresholds,
    _result_safety_map,
    evaluate_promotion_gate,
    format_promotion_gate,
    parse_steering_report,
)
from balatro_fsd.eval.promotion_stats import (  # noqa: E402
    DIVERSITY_METRICS,
    EFFORT_METRICS,
    PROMOTION_GATE_MIN_GAMES,
    SAFETY_LATENCY_P95_SLA_MS,
    WILSON_Z_95,
    _exact_nonneg_int,
    _extract_seed_outcomes,
    _finite,
    _metric_summary,
    _seed_sort_key,
    _seed_win_map,
    compute_promotion_statistics,
    mcnemar_exact_p_value,
    summarize_checkpoint_result,
    validate_compare_seed_prefix,
    validate_compare_seed_window,
    wilson_confidence_interval,
)
from balatro_fsd.eval.scorecard import (  # noqa: E402
    _fmt_num,
    format_scorecard,
)
from balatro_fsd.eval.two_stage_window import (  # noqa: E402
    TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS,
    TWO_STAGE_STAGE1_BORDERLINE_MAX_PP,
    TWO_STAGE_STAGE1_BORDERLINE_MIN_PP,
    TWO_STAGE_STAGE1_NUM_SEEDS,
    _merge_two_stage_diversity,
    _merge_two_stage_metric_entry,
    _merge_two_stage_safety,
    _merge_two_stage_side,
    _require_nonneg_int,
    _seed_outcome_rows,
    commit_stage2_unseen_window_used,
    evaluate_two_stage_recommendation,
    format_two_stage_unseen,
    merge_two_stage_checkpoint_results,
    prepare_stage2_unseen_window,
    select_stage2_unseen_window,
    validate_stage2_unseen_window,
)
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.review.seed_registry import (  # noqa: E402
    UNSEEN_OFFICIAL_NUM_SEEDS,
    UNSEEN_OFFICIAL_START,
    UNSEEN_PREFIX,
    UNSEEN_PROMOTION_MIN_GAMES,
    SeedWindowRegistry,
    list_seed_windows,
    load_registry_state,
    next_unseen_window,
    record_unseen_window_used_in_state,
    reserve_unseen_window,
    save_registry_state,
    validate_eval_seed_window,
    validate_promotion_seed_window,
    validate_unseen_window,
)
from balatro_fsd.training.checkpoint import (  # noqa: E402
    checkpoint_obs_version,
    load_token_checkpoint,
)
from balatro_fsd.training.encoder import HYBRID_OBS_DIM  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.policy_math import sample_pointer_policy  # noqa: E402
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    native_token_tensors,
    slice_token_inputs_for_model,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS  # noqa: E402

PROMOTION_GATE_NON_PROMOTE_EXIT_CODE = 3

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ckpt", required=True)
    parser.add_argument("--candidate-ckpt", required=True)
    parser.add_argument("--seed-prefix", default="GOLD_BENCH_")
    parser.add_argument("--seeds-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back key for both checkpoints (default b_red).",
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--n-slots", type=int, default=8)
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--stop-on-win",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--optimize-order", action="store_true", default=False)
    parser.add_argument("--use-ema", action="store_true", default=False)
    parser.add_argument(
        "--promotion-gate",
        action="store_true",
        default=False,
        help="Run the multi-axis PROMOTE/HOLD/REJECT gate on the scorecard.",
    )
    parser.add_argument(
        "--pure-win-promotion",
        action="store_true",
        default=False,
        help=(
            "With --promotion-gate, downgrade non-passing dignity/effort checks "
            "to DIAGNOSTIC-only warnings (do not block PROMOTE); safety, growth, "
            "statistics, diversity, and aux axes remain strict. Default OFF "
            "(strict hard-fail dignity as before)."
        ),
    )
    parser.add_argument(
        "--two-stage-unseen",
        action="store_true",
        default=False,
        help=(
            "Enable two-stage Unseen evaluation: Stage 1 = official UNSEEN-500 "
            "(UNSEEN_20000..20499). If Stage 1 paired delta is borderline within "
            "the configured bounds (default [-1pp, +4pp]), expand to Stage 2 on "
            "an adjacent reserved/free UNSEEN window and report combined paired "
            "McNemar + Wilson CI. Requires --promotion-gate; default OFF "
            "(Stage1-only unchanged)."
        ),
    )
    parser.add_argument(
        "--stage2-num-seeds",
        type=int,
        default=TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS,
        help=(
            "Stage 2 UNSEEN expansion size when --two-stage-unseen triggers "
            f"(default {TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS})."
        ),
    )
    parser.add_argument(
        "--stage2-seeds-start",
        type=int,
        default=None,
        help=(
            "Optional explicit Stage 2 UNSEEN start (must be forward/non-"
            "overlapping after Stage 1; auto-selected next free adjacent window "
            "when omitted)."
        ),
    )
    parser.add_argument(
        "--two-stage-borderline-min-pp",
        "--stage2-borderline-min-pp",
        dest="two_stage_borderline_min_pp",
        type=float,
        default=TWO_STAGE_STAGE1_BORDERLINE_MIN_PP,
        help=(
            "Stage 1 paired-delta borderline lower bound in pp "
            f"(default {TWO_STAGE_STAGE1_BORDERLINE_MIN_PP})."
        ),
    )
    parser.add_argument(
        "--two-stage-borderline-max-pp",
        "--stage2-borderline-max-pp",
        dest="two_stage_borderline_max_pp",
        type=float,
        default=TWO_STAGE_STAGE1_BORDERLINE_MAX_PP,
        help=(
            "Stage 1 paired-delta borderline upper bound in pp "
            f"(default {TWO_STAGE_STAGE1_BORDERLINE_MAX_PP})."
        ),
    )
    parser.add_argument(
        "--unseen-registry-state",
        type=Path,
        default=None,
        help=(
            "Optional JSON UNSEEN registry state file for promotion validation; "
            "atomically records the evaluated UNSEEN window as used after a "
            "successful evaluation (default: read-only in-code registry, no "
            "repository mutation). With --two-stage-unseen, Stage 2 reservation/"
            "used status is persisted only to this explicit state file."
        ),
    )
    parser.add_argument(
        "--exit-audit-json",
        default=None,
        help="Optional exit_dataset_audit.py JSON for the auxiliary health axis.",
    )
    parser.add_argument(
        "--steering-report",
        default=None,
        help="Optional steering report .txt for White-100/polE90/dorm%% health.",
    )
    parser.add_argument("--json", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    promotion_registry: SeedWindowRegistry | None = None
    try:
        validate_compare_seed_prefix(args.seed_prefix)
        if bool(args.promotion_gate):
            if int(args.num_seeds) < PROMOTION_GATE_MIN_GAMES:
                raise ValueError(
                    f"--promotion-gate requires at least "
                    f"{PROMOTION_GATE_MIN_GAMES} games per checkpoint, "
                    f"got {int(args.num_seeds)}"
                )
            if args.unseen_registry_state is not None:
                promotion_registry = load_registry_state(
                    args.unseen_registry_state
                )
            validate_compare_seed_window(
                args.seed_prefix,
                int(args.seeds_start),
                int(args.num_seeds),
                promotion_gate=True,
                registry=promotion_registry,
            )
            if bool(args.two_stage_unseen):
                official_end = int(UNSEEN_OFFICIAL_START) + int(
                    UNSEEN_OFFICIAL_NUM_SEEDS
                ) - 1
                if (
                    str(args.seed_prefix) != UNSEEN_PREFIX
                    or int(args.seeds_start) != int(UNSEEN_OFFICIAL_START)
                    or int(args.num_seeds) != int(UNSEEN_OFFICIAL_NUM_SEEDS)
                ):
                    raise ValueError(
                        "--two-stage-unseen Stage 1 must use the official "
                        f"Unseen-500 window {UNSEEN_PREFIX}{UNSEEN_OFFICIAL_START}.."
                        f"{UNSEEN_PREFIX}{official_end}; got "
                        f"{args.seed_prefix}{args.seeds_start}.."
                        f"{args.seed_prefix}{int(args.seeds_start) + int(args.num_seeds) - 1}"
                    )
                if int(args.stage2_num_seeds) <= 0:
                    raise ValueError("--stage2-num-seeds must be > 0")
                min_pp = float(args.two_stage_borderline_min_pp)
                max_pp = float(args.two_stage_borderline_max_pp)
                if (
                    not (math.isfinite(min_pp) and math.isfinite(max_pp))
                    or min_pp > max_pp
                ):
                    raise ValueError(
                        "--two-stage-borderline-min-pp must be <= "
                        "--two-stage-borderline-max-pp (finite values)"
                    )
                if args.stage2_seeds_start is not None:
                    # Non-mutating upfront validation against the loaded registry.
                    prepare_stage2_unseen_window(
                        stage1_seeds_start=int(args.seeds_start),
                        stage1_num_seeds=int(args.num_seeds),
                        stage2_num_seeds=int(args.stage2_num_seeds),
                        stage2_seeds_start=int(args.stage2_seeds_start),
                        state_path=args.unseen_registry_state,
                    )
        else:
            if bool(args.two_stage_unseen):
                raise ValueError(
                    "--two-stage-unseen requires --promotion-gate "
                    "(Stage 1 = official Unseen-500)"
                )
            validate_compare_seed_window(
                args.seed_prefix,
                int(args.seeds_start),
                int(args.num_seeds),
                promotion_gate=False,
            )
        common = dict(
            seed_prefix=args.seed_prefix,
            seeds_start=int(args.seeds_start),
            num_seeds=int(args.num_seeds),
            stake=int(args.stake),
            deck=str(args.deck),
            max_steps=int(args.max_steps),
            n_slots=int(args.n_slots),
            n_threads=int(args.n_threads),
            torch_threads=int(args.torch_threads),
            device_name=str(args.device),
            stop_on_win=bool(args.stop_on_win),
            optimize_order=bool(args.optimize_order),
            use_ema=bool(args.use_ema),
        )
        if promotion_registry is not None:
            common["registry"] = promotion_registry
        baseline = evaluate_checkpoint(checkpoint=args.baseline_ckpt, **common)
        candidate = evaluate_checkpoint(checkpoint=args.candidate_ckpt, **common)
    except Exception as exc:
        detail = str(exc)
        if len(detail) > 240:
            detail = detail[:240] + "..."
        print(
            f"[compare] rejected: {type(exc).__name__}: {detail}",
            file=sys.stderr,
        )
        return 2
    state_record: dict[str, Any] | None = None
    if bool(args.promotion_gate) and args.unseen_registry_state is not None:
        try:
            state_record = record_unseen_window_used_in_state(
                args.unseen_registry_state,
                seeds_start=int(args.seeds_start),
                num_seeds=int(args.num_seeds),
            )
        except Exception as exc:
            detail = str(exc)
            if len(detail) > 240:
                detail = detail[:240] + "..."
            print(
                f"[compare] rejected: {type(exc).__name__}: {detail}",
                file=sys.stderr,
            )
            return 2
    gate = None
    two_stage_payload: dict[str, Any] | None = None
    combined_baseline: dict[str, Any] | None = None
    combined_candidate: dict[str, Any] | None = None
    if bool(args.promotion_gate):
        gate = evaluate_promotion_gate(
            baseline,
            candidate,
            exit_audit_json=args.exit_audit_json,
            steering_report=args.steering_report,
            pure_win_promotion=bool(args.pure_win_promotion),
        )
        if gate is not None and state_record is not None:
            gate["registry_state"] = {
                "file": Path(str(args.unseen_registry_state)).name,
                "window": state_record["name"],
                "start": state_record["start"],
                "end": state_record["end"],
                "status": state_record["status"],
            }
        if bool(args.two_stage_unseen) and gate is not None:
            try:
                recommendation = evaluate_two_stage_recommendation(
                    baseline,
                    candidate,
                    borderline_min_pp=float(args.two_stage_borderline_min_pp),
                    borderline_max_pp=float(args.two_stage_borderline_max_pp),
                    statistics=gate.get("statistics"),
                )
                stage1_meta = {
                    "seeds_start": int(args.seeds_start),
                    "num_seeds": int(args.num_seeds),
                    "end": int(args.seeds_start) + int(args.num_seeds) - 1,
                    "delta_pp": recommendation["delta_pp"],
                    "delta_source": recommendation["delta_source"],
                    "borderline": recommendation["borderline"],
                    "borderline_min_pp": recommendation["borderline_min_pp"],
                    "borderline_max_pp": recommendation["borderline_max_pp"],
                    "recommendation": recommendation["recommendation"],
                    "guidance": recommendation["guidance"],
                    "verdict": gate.get("verdict"),
                    "registry_state": gate.get("registry_state"),
                    "statistics": recommendation["statistics"],
                }
                two_stage_payload = {
                    "enabled": True,
                    "final_scope": "stage1",
                    "stage1": stage1_meta,
                    "stage2": {"executed": False},
                }
                if recommendation["borderline"]:
                    prepared = prepare_stage2_unseen_window(
                        stage1_seeds_start=int(args.seeds_start),
                        stage1_num_seeds=int(args.num_seeds),
                        stage2_num_seeds=int(args.stage2_num_seeds),
                        stage2_seeds_start=(
                            int(args.stage2_seeds_start)
                            if args.stage2_seeds_start is not None
                            else None
                        ),
                        state_path=args.unseen_registry_state,
                    )
                    s2_window = prepared["window"]
                    stage2_common = dict(common)
                    stage2_common["seeds_start"] = int(s2_window["seeds_start"])
                    stage2_common["num_seeds"] = int(s2_window["num_seeds"])
                    stage2_common["registry"] = prepared["registry"]
                    stage2_baseline = evaluate_checkpoint(
                        checkpoint=args.baseline_ckpt, **stage2_common
                    )
                    stage2_candidate = evaluate_checkpoint(
                        checkpoint=args.candidate_ckpt, **stage2_common
                    )
                    combined_baseline, combined_candidate = (
                        merge_two_stage_checkpoint_results(
                            baseline,
                            candidate,
                            stage2_baseline,
                            stage2_candidate,
                        )
                    )
                    used_entry = commit_stage2_unseen_window_used(prepared)
                    combined_gate = evaluate_promotion_gate(
                        combined_baseline,
                        combined_candidate,
                        exit_audit_json=args.exit_audit_json,
                        steering_report=args.steering_report,
                        pure_win_promotion=bool(args.pure_win_promotion),
                    )
                    stage2_stats = compute_promotion_statistics(
                        stage2_baseline, stage2_candidate
                    )
                    s2_mcnemar = stage2_stats.get("paired_mcnemar") or {}
                    s2_delta = (
                        _finite(s2_mcnemar.get("delta_pp"))
                        if isinstance(s2_mcnemar, Mapping)
                        and s2_mcnemar.get("available")
                        else None
                    )
                    if s2_delta is None:
                        s2_delta = _finite(stage2_stats.get("win_rate_delta_pp"))
                    combined_stats = combined_gate.get("statistics") or {}
                    combined_mcnemar = (
                        combined_stats.get("paired_mcnemar") or {}
                    )
                    combined_delta = (
                        _finite(combined_mcnemar.get("delta_pp"))
                        if isinstance(combined_mcnemar, Mapping)
                        and combined_mcnemar.get("available")
                        else None
                    )
                    if combined_delta is None:
                        combined_delta = _finite(
                            combined_stats.get("win_rate_delta_pp")
                        )
                    two_stage_payload = {
                        "enabled": True,
                        "final_scope": "combined_stage1_plus_stage2",
                        "stage1": stage1_meta,
                        "stage2": {
                            "executed": True,
                            "seed_prefix": UNSEEN_PREFIX,
                            "seeds_start": int(s2_window["seeds_start"]),
                            "num_seeds": int(s2_window["num_seeds"]),
                            "end": int(s2_window["end"]),
                            "window": s2_window["window"],
                            "window_name": s2_window["name"],
                            "registration": s2_window["registration"],
                            "newly_reserved": bool(
                                s2_window["newly_reserved"]
                            ),
                            "registry_status": used_entry.get("status"),
                            "selection": s2_window["selection"],
                            "delta_pp": s2_delta,
                            "statistics": stage2_stats,
                        },
                        "combined": {
                            "games": int(combined_baseline.get("games", 0) or 0),
                            "baseline_wins": combined_baseline.get("wins"),
                            "candidate_wins": combined_candidate.get("wins"),
                            "delta_pp": combined_delta,
                            "verdict": combined_gate.get("verdict"),
                            "statistics": combined_stats,
                        },
                    }
                    if args.unseen_registry_state is not None:
                        combined_gate["registry_state"] = {
                            "file": Path(
                                str(args.unseen_registry_state)
                            ).name,
                            "window": s2_window["name"],
                            "start": int(s2_window["seeds_start"]),
                            "end": int(s2_window["end"]),
                            "status": str(used_entry.get("status")),
                            "stage": 2,
                        }
                    combined_gate["two_stage_unseen"] = two_stage_payload
                    gate = combined_gate
                else:
                    gate["two_stage_unseen"] = two_stage_payload
            except Exception as exc:
                detail = str(exc)
                if len(detail) > 240:
                    detail = detail[:240] + "..."
                print(
                    f"[compare] rejected: {type(exc).__name__}: {detail}",
                    file=sys.stderr,
                )
                return 2
    if bool(args.json):
        payload: dict[str, Any] = {
            "baseline": baseline,
            "candidate": candidate,
        }
        if gate is not None:
            payload["promotion_gate"] = gate
        if two_stage_payload is not None:
            payload["two_stage_unseen"] = two_stage_payload
        if combined_baseline is not None and combined_candidate is not None:
            payload["combined"] = {
                "baseline": combined_baseline,
                "candidate": combined_candidate,
            }
        print(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
        )
    else:
        text = format_scorecard(
            baseline,
            candidate,
            baseline_name=Path(str(args.baseline_ckpt)).name,
            candidate_name=Path(str(args.candidate_ckpt)).name,
        )
        if two_stage_payload is not None:
            text = text + "\n\n" + format_two_stage_unseen(two_stage_payload)
        if gate is not None:
            text = text + "\n\n" + format_promotion_gate(gate)
        print(text)
    if bool(args.promotion_gate) and gate is not None:
        if str(gate.get("verdict")) != "PROMOTE":
            return PROMOTION_GATE_NON_PROMOTE_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
