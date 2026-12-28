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

NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
PROMOTION_GATE_MIN_GAMES = int(UNSEEN_PROMOTION_MIN_GAMES)
PROMOTION_GATE_NON_PROMOTE_EXIT_CODE = 3
WILSON_Z_95 = 1.959963984540054
SAFETY_LATENCY_P95_SLA_MS = 100.0
# Two-stage Unseen promotion contract:
#   Stage 1 = official UNSEEN_20000..20499 (500 games).
#   If Stage 1 paired delta (candidate - baseline) is borderline within
#   [-1pp, +4pp], expand to Stage 2 = adjacent UNSEEN window (default N=1000)
#   and decide from combined Stage1+Stage2 paired McNemar + Wilson CI.
TWO_STAGE_STAGE1_BORDERLINE_MIN_PP = -1.0
TWO_STAGE_STAGE1_BORDERLINE_MAX_PP = 4.0
TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS = 1000
TWO_STAGE_STAGE1_NUM_SEEDS = int(UNSEEN_OFFICIAL_NUM_SEEDS)
EFFORT_METRICS = (
    "final_blind_score_ratio",
    "final_hand_effort_current",
    "final_hand_effort_retained",
    "joker_count_drop",
)
DIVERSITY_METRICS = (
    "unique_jokers_held",
    "joker_entropy_bits",
    "top5_joker_share",
    "action_type_entropy_bits",
)

# Multi-axis promotion gate thresholds (see evaluate_promotion_gate).
PROMOTION_GATE_THRESHOLDS: dict[str, float] = {
    # Growth axis: candidate must not materially regress win rate / mean ante.
    "growth_win_rate_warn_pp": -1.0,
    "growth_win_rate_fail_pp": -5.0,
    "growth_mean_ante_warn": -0.05,
    "growth_mean_ante_fail": -0.20,
    # Dignity axis: effort retained / joker drop / cSell run ratio non-worsening.
    "dignity_effort_warn_drop": 0.02,
    "dignity_effort_fail_drop": 0.05,
    "dignity_joker_drop_warn": 0.05,
    "dignity_joker_drop_fail": 0.15,
    "dignity_csell_warn_delta": 0.02,
    "dignity_csell_fail_delta": 0.05,
    # Diversity axis: >20% entropy/unique collapse or top5 share surge.
    "diversity_relative_fail": 0.80,
    "diversity_relative_warn": 0.90,
    "diversity_top5_warn_delta": 0.05,
    "diversity_top5_fail_delta": 0.10,
    "diversity_top5_warn_ratio": 1.15,
    "diversity_top5_fail_ratio": 1.25,
    # Auxiliary health axis (optional files).
    "steering_white_pass_pct": 82.0,
    "steering_white_warn_pct": 75.0,
    "steering_pol_e90_pass": 15.0,
    "steering_pol_e90_warn": 10.0,
    "steering_dorm_pass_pct": 5.0,
    "steering_dorm_warn_pct": 20.0,
    "exit_gap_min_mean_pwin_gain": 0.01,
    "exit_gap_min_override_rate": 0.10,
}


def validate_compare_seed_prefix(seed_prefix: str) -> str:
    """Reject sealed holdout namespaces using the canonical postmortem guard."""
    prefix = str(seed_prefix)
    validate_postmortem_seed(prefix)
    return prefix


def validate_compare_seed_window(
    seed_prefix: str,
    seeds_start: int,
    num_seeds: int,
    *,
    promotion_gate: bool = False,
    registry: SeedWindowRegistry | None = None,
) -> None:
    """Validate compare seed namespace/window; UNSEEN_ uses the registry."""
    prefix = validate_compare_seed_prefix(seed_prefix)
    if promotion_gate:
        validate_promotion_seed_window(
            prefix, seeds_start, num_seeds, registry=registry
        )
    elif prefix == UNSEEN_PREFIX:
        validate_eval_seed_window(
            prefix, seeds_start, num_seeds, registry=registry
        )


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _exact_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return int(value)


def _metric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "lt_0.5_ratio": None}
    return {
        "count": len(values),
        "mean": round(float(statistics.mean(values)), 6),
        "median": round(float(statistics.median(values)), 6),
        "lt_0.5_ratio": round(
            sum(1 for v in values if v < 0.5) / float(len(values)), 6
        ),
    }


def _seed_sort_key(seed: Any) -> tuple[int, str]:
    text = str(seed)
    match = re.search(r"(\d+)$", text)
    if match:
        return (int(match.group(1)), text)
    return (2**32, text)


def wilson_confidence_interval(
    successes: int,
    n: int,
    *,
    z: float = WILSON_Z_95,
) -> dict[str, Any]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise ValueError(f"successes must be an integer, got {successes!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} outside 0..n={n}")
    p = float(successes) / float(n)
    z_sq = float(z) * float(z)
    denom = 1.0 + z_sq / float(n)
    center = (p + z_sq / (2.0 * float(n))) / denom
    half = (
        float(z)
        * math.sqrt((p * (1.0 - p) + z_sq / (4.0 * float(n))) / float(n))
        / denom
    )
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "successes": int(successes),
        "n": int(n),
        "proportion": round(p, 6),
        "low": round(low, 6),
        "high": round(high, 6),
        "low_pct": round(100.0 * low, 4),
        "high_pct": round(100.0 * high, 4),
        "level": 0.95,
        "z": round(float(z), 6),
    }


def mcnemar_exact_p_value(discordant_b: int, discordant_c: int) -> float:
    """Exact two-sided paired McNemar p-value from discordant pair counts.

    Uses arbitrary-precision integer arithmetic + Fraction so discordant totals
    >= 1024 (where ``float(2**total)`` would overflow) stay exact and safe.
    """
    b = int(discordant_b)
    c = int(discordant_c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be >= 0")
    total = b + c
    if total == 0:
        return 1.0
    tail = sum(math.comb(total, k) for k in range(0, min(b, c) + 1))
    probability = Fraction(2 * tail, 1 << total)
    if probability >= 1:
        return 1.0
    return float(probability)


def _seed_win_map(raw: Any) -> dict[str, bool]:
    if isinstance(raw, Mapping):
        out: dict[str, bool] = {}
        for seed, value in raw.items():
            if isinstance(value, Mapping):
                won = value.get("won")
            else:
                won = value
            if not isinstance(won, bool) and won not in (0, 1):
                raise ValueError(f"seed outcome for {seed!r} must be bool")
            out[str(seed)] = bool(won)
        return out
    if isinstance(raw, (list, tuple)):
        out = {}
        for row in raw:
            if isinstance(row, Mapping):
                seed = row.get("seed")
                won = row.get("won")
            elif isinstance(row, (list, tuple)) and len(row) >= 2:
                seed, won = row[0], row[1]
            else:
                raise ValueError("seed outcome entries must be mappings or pairs")
            if seed is None or str(seed) == "":
                raise ValueError("seed outcome entry missing seed")
            seed_s = str(seed)
            if seed_s in out:
                raise ValueError(f"duplicate seed outcome entry {seed_s!r}")
            if not isinstance(won, bool) and won not in (0, 1):
                raise ValueError(f"seed outcome for {seed_s!r} must be bool")
            out[seed_s] = bool(won)
        return out
    raise ValueError("seed outcomes must be a mapping or sequence")


def _extract_seed_outcomes(result: Mapping[str, Any]) -> dict[str, bool] | None:
    for key in ("seed_outcomes", "outcomes"):
        if key in result and result[key] is not None:
            try:
                out = _seed_win_map(result[key])
            except ValueError:
                return None
            return out if out else None
    return None


def compute_promotion_statistics(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    min_games: int = PROMOTION_GATE_MIN_GAMES,
) -> dict[str, Any]:
    """Compute sample-size checks, exact paired McNemar, and Wilson 95% CIs."""
    b_games_raw = baseline.get("games")
    c_games_raw = candidate.get("games")
    b_games = _exact_nonneg_int(b_games_raw)
    c_games = _exact_nonneg_int(c_games_raw)
    sample_size_ok = bool(
        b_games is not None
        and c_games is not None
        and b_games >= int(min_games)
        and c_games >= int(min_games)
    )
    b_map = _extract_seed_outcomes(baseline)
    c_map = _extract_seed_outcomes(candidate)
    stats: dict[str, Any] = {
        "min_games_required": int(min_games),
        "baseline_games": b_games,
        "candidate_games": c_games,
        "sample_size_ok": sample_size_ok,
        "paired_mcnemar": {
            "available": False,
            "reason": "paired per-seed outcomes unavailable",
        },
        "wilson_95": {
            "available": False,
            "reason": "paired per-seed outcomes unavailable",
        },
    }
    b_rate = _finite(baseline.get("win_rate_pct"))
    c_rate = _finite(candidate.get("win_rate_pct"))
    if b_rate is not None and c_rate is not None:
        stats["win_rate_delta_pp"] = round(c_rate - b_rate, 4)
    if not b_map or not c_map:
        return stats
    if b_games is not None and len(b_map) != b_games:
        stats["paired_mcnemar"]["reason"] = (
            f"baseline paired outcomes count {len(b_map)} != games {b_games}"
        )
        stats["wilson_95"]["reason"] = stats["paired_mcnemar"]["reason"]
        return stats
    if c_games is not None and len(c_map) != c_games:
        stats["paired_mcnemar"]["reason"] = (
            f"candidate paired outcomes count {len(c_map)} != games {c_games}"
        )
        stats["wilson_95"]["reason"] = stats["paired_mcnemar"]["reason"]
        return stats
    b_seeds = set(b_map)
    c_seeds = set(c_map)
    if b_seeds != c_seeds:
        only_b = len(b_seeds - c_seeds)
        only_c = len(c_seeds - b_seeds)
        reason = (
            f"paired seed set mismatch baseline_only={only_b} candidate_only={only_c}"
        )
        stats["paired_mcnemar"] = {"available": False, "reason": reason}
        stats["wilson_95"] = {"available": False, "reason": reason}
        return stats
    n = len(b_map)
    if n <= 0:
        return stats
    n11 = n10 = n01 = n00 = 0
    for seed in sorted(b_map):
        bw = b_map[seed]
        cw = c_map[seed]
        if bw and cw:
            n11 += 1
        elif bw and not cw:
            n10 += 1
        elif not bw and cw:
            n01 += 1
        else:
            n00 += 1
    b_disc = n01  # baseline loss, candidate win
    c_disc = n10  # baseline win, candidate loss
    discordant = b_disc + c_disc
    p_value = mcnemar_exact_p_value(b_disc, c_disc)
    b_wins = n11 + n10
    c_wins = n11 + n01
    wb = wilson_confidence_interval(b_wins, n)
    wc = wilson_confidence_interval(c_wins, n)
    p_base = float(b_wins) / float(n)
    p_cand = float(c_wins) / float(n)
    delta = p_cand - p_base
    phi_den = math.sqrt(
        float(n11 + n10)
        * float(n01 + n00)
        * float(n11 + n01)
        * float(n10 + n00)
    )
    phi = ((float(n11 * n00) - float(n10 * n01)) / phi_den) if phi_den > 0 else 0.0
    a_term = (
        (p_cand - wc["low"]) ** 2
        - 2.0 * phi * (p_cand - wc["low"]) * (wb["high"] - p_base)
        + (wb["high"] - p_base) ** 2
    )
    b_term = (
        (wc["high"] - p_cand) ** 2
        - 2.0 * phi * (wc["high"] - p_cand) * (p_base - wb["low"])
        + (p_base - wb["low"]) ** 2
    )
    low = max(-1.0, delta - math.sqrt(max(0.0, a_term)))
    high = min(1.0, delta + math.sqrt(max(0.0, b_term)))
    stats["paired_mcnemar"] = {
        "available": True,
        "method": "exact_two_sided_binomial",
        "baseline_wins": int(b_wins),
        "candidate_wins": int(c_wins),
        "n11_both_win": int(n11),
        "n10_baseline_win_candidate_loss": int(n10),
        "n01_baseline_loss_candidate_win": int(n01),
        "n00_both_lose": int(n00),
        "discordant_b": int(b_disc),
        "discordant_c": int(c_disc),
        "discordant_pairs": int(discordant),
        "exact_p_value": round(float(p_value), 12),
        "significant_0_05": bool(p_value < 0.05),
        "delta_proportion": round(float(delta), 6),
        "delta_pp": round(100.0 * float(delta), 4),
    }
    stats["wilson_95"] = {
        "available": True,
        "level": 0.95,
        "baseline": wb,
        "candidate": wc,
        "paired_delta": {
            "method": "newcombe_wilson_paired_method_10",
            "proportion": round(float(delta), 6),
            "low": round(float(low), 6),
            "high": round(float(high), 6),
            "delta_pp": round(100.0 * float(delta), 4),
            "low_pp": round(100.0 * float(low), 4),
            "high_pp": round(100.0 * float(high), 4),
            "phi": round(float(phi), 6),
        },
    }
    return stats


def summarize_checkpoint_result(
    outcomes: list[dict[str, Any]],
    postmortem_records: list[dict[str, Any]],
    *,
    csell_events: int | None = None,
    csell_runs: int | None = None,
    games: int | None = None,
    diversity: dict[str, Any] | None = None,
    safety: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate one checkpoint's outcomes and loss-postmortem records.

    ``postmortem_records`` is the arena capture stream; won episodes are excluded
    from the effort-metric aggregation to match the loss-episode postmortem sidecar.
    """
    rows = [o for o in outcomes if isinstance(o, dict)]
    n_games = int(games if games is not None else len(rows))
    if n_games < 0:
        raise ValueError("games must be >= 0")
    wins = 0
    ante_sum = 0.0
    d1_3 = 0
    seed_outcomes: list[dict[str, Any]] = []
    for row in rows:
        seed_raw = row.get("seed")
        if seed_raw is not None:
            validate_postmortem_seed(str(seed_raw))
        won = bool(row.get("won", False))
        ante = _finite(row.get("ante"))
        ante_sum += float(ante) if ante is not None else 0.0
        if won:
            wins += 1
        elif ante is not None and ante <= 3.0:
            d1_3 += 1
        if seed_raw is not None:
            seed_outcomes.append(
                {
                    "seed": str(seed_raw),
                    "won": bool(won),
                    "ante": round(float(ante), 3) if ante is not None else None,
                }
            )
    seed_outcomes.sort(key=lambda r: _seed_sort_key(r["seed"]))
    losses = max(0, n_games - wins)
    csell_ev = int(csell_events) if csell_events is not None else 0
    csell_run_count = int(csell_runs) if csell_runs is not None else 0
    if csell_events is None or csell_runs is None:
        # Fallback for callers passing postmortem records without tracker telemetry:
        # action_type 13 is SellJoker; count combat phase action records.
        if csell_events is None:
            csell_ev = 0
            for rec in postmortem_records:
                if not isinstance(rec, dict):
                    continue
                if bool(rec.get("won", False)):
                    continue
                for action in rec.get("action_history") or []:
                    if isinstance(action, dict) and int(action.get("action_type", -1)) == 13:
                        csell_ev += 1
        if csell_runs is None:
            csell_run_count = sum(
                1
                for rec in postmortem_records
                if isinstance(rec, dict)
                and not bool(rec.get("won", False))
                and any(
                    isinstance(action, dict)
                    and int(action.get("action_type", -1)) == 13
                    for action in (rec.get("action_history") or [])
                )
            )
    metric_values: dict[str, list[float]] = {m: [] for m in EFFORT_METRICS}
    for rec in postmortem_records:
        if not isinstance(rec, dict):
            continue
        seed_raw = rec.get("seed")
        if seed_raw is not None:
            validate_postmortem_seed(str(seed_raw))
        if bool(rec.get("won", False)):
            continue
        for metric in EFFORT_METRICS:
            val = _finite(rec.get(metric))
            if val is not None:
                metric_values[metric].append(val)
    effort = {metric: _metric_summary(metric_values[metric]) for metric in EFFORT_METRICS}
    if isinstance(diversity, dict):
        div = dict(diversity)
        for key in DIVERSITY_METRICS:
            if key not in div:
                div[key] = default_diversity_summary()[key]
        div.setdefault("available", True)
    else:
        div = default_diversity_summary()
    safety_info = dict(safety) if isinstance(safety, dict) else {}
    return {
        "games": n_games,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / max(1, n_games), 2),
        "mean_ante": round(ante_sum / max(1, n_games), 3),
        "d1_3_count": d1_3,
        "d1_3_ratio": round(d1_3 / max(1, n_games), 6),
        "d1_3_pct": round(100.0 * d1_3 / max(1, n_games), 2),
        "csell_events": csell_ev,
        "csell_runs": csell_run_count,
        "csell_run_ratio": round(csell_run_count / max(1, n_games), 6),
        "csell_run_pct": round(100.0 * csell_run_count / max(1, n_games), 2),
        "effort_metrics": effort,
        "diversity": div,
        "seed_outcomes": seed_outcomes,
        "safety": safety_info,
        "refused_actions": safety_info.get("refused_actions"),
        "softlocks": safety_info.get("softlocks"),
        "truncated_games": safety_info.get("truncated_games"),
        "nan_count": safety_info.get("nan_count"),
        "inf_count": safety_info.get("inf_count"),
        "guard_overrides": safety_info.get("guard_overrides"),
        "latency_p95_ms": safety_info.get("latency_p95_ms"),
        "sla": safety_info.get("sla"),
        "sla_passed": safety_info.get("sla_passed"),
    }


def _fmt_num(value: Any, *, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def format_scorecard(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> str:
    """Render a compact comparison table (markdown) with all required metrics."""
    b_games = int(baseline.get("games", 0) or 0)
    c_games = int(candidate.get("games", 0) or 0)
    b_effort = baseline.get("effort_metrics") or {}
    c_effort = candidate.get("effort_metrics") or {}
    b_wr = _finite(baseline.get("win_rate_pct")) or 0.0
    c_wr = _finite(candidate.get("win_rate_pct")) or 0.0
    b_ante = _finite(baseline.get("mean_ante")) or 0.0
    c_ante = _finite(candidate.get("mean_ante")) or 0.0
    b_d13 = (_finite(baseline.get("d1_3_ratio")) or 0.0) * 100.0
    c_d13 = (_finite(candidate.get("d1_3_ratio")) or 0.0) * 100.0
    b_csell = int(baseline.get("csell_events", 0))
    c_csell = int(candidate.get("csell_events", 0))
    b_csell_runs = int(baseline.get("csell_runs", 0))
    c_csell_runs = int(candidate.get("csell_runs", 0))
    b_csell_ratio = (_finite(baseline.get("csell_run_ratio")) or 0.0) * 100.0
    c_csell_ratio = (_finite(candidate.get("csell_run_ratio")) or 0.0) * 100.0
    lines = [
        "# Checkpoint Comparison Scorecard",
        f"- Baseline: `{baseline_name}`",
        f"- Candidate: `{candidate_name}`",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Wins / N | {int(baseline.get('wins', 0))}/{b_games} "
            f"({_fmt_num(baseline.get('win_rate_pct'), digits=2)}%) | "
            f"{int(candidate.get('wins', 0))}/{c_games} "
            f"({_fmt_num(candidate.get('win_rate_pct'), digits=2)}%) | "
            f"{_fmt_num(c_wr - b_wr, digits=2)}pp |"
        ),
        (
            f"| Mean Ante | {_fmt_num(baseline.get('mean_ante'))} | "
            f"{_fmt_num(candidate.get('mean_ante'))} | "
            f"{_fmt_num(c_ante - b_ante)} |"
        ),
        (
            f"| D1-3 ratio | {_fmt_num(b_d13, digits=2)}% | "
            f"{_fmt_num(c_d13, digits=2)}% | "
            f"{_fmt_num(c_d13 - b_d13, digits=2)}pp |"
        ),
        (
            f"| cSell events | {b_csell} | {c_csell} | "
            f"{c_csell - b_csell} |"
        ),
        (
            f"| cSell runs | {b_csell_runs} | {c_csell_runs} | "
            f"{c_csell_runs - b_csell_runs} |"
        ),
        (
            f"| cSell run ratio | {_fmt_num(b_csell_ratio, digits=2)}% | "
            f"{_fmt_num(c_csell_ratio, digits=2)}% | "
            f"{_fmt_num(c_csell_ratio - b_csell_ratio, digits=2)}pp |"
        ),
    ]
    for metric in EFFORT_METRICS:
        b_m = b_effort.get(metric) or {}
        c_m = c_effort.get(metric) or {}
        for stat, label in (("mean", "mean"), ("median", "median"), ("lt_0.5_ratio", "<0.5 ratio")):
            b_val = _finite(b_m.get(stat))
            c_val = _finite(c_m.get(stat))
            display_b = b_val * 100.0 if stat == "lt_0.5_ratio" and b_val is not None else b_val
            display_c = c_val * 100.0 if stat == "lt_0.5_ratio" and c_val is not None else c_val
            delta = (
                (c_val - b_val) * (100.0 if stat == "lt_0.5_ratio" else 1.0)
                if b_val is not None and c_val is not None
                else None
            )
            suffix = "%" if stat == "lt_0.5_ratio" else ""
            lines.append(
                f"| {metric} {label} | {_fmt_num(display_b)}{suffix} | "
                f"{_fmt_num(display_c)}{suffix} | {_fmt_num(delta)}{suffix} |"
            )
    b_div = baseline.get("diversity") or {}
    c_div = candidate.get("diversity") or {}
    for metric in DIVERSITY_METRICS:
        b_val = _finite(b_div.get(metric))
        c_val = _finite(c_div.get(metric))
        is_share = metric == "top5_joker_share"
        is_count = metric == "unique_jokers_held"
        if is_share:
            b_disp = b_val * 100.0 if b_val is not None else None
            c_disp = c_val * 100.0 if c_val is not None else None
            delta = (
                (c_val - b_val) * 100.0
                if b_val is not None and c_val is not None
                else None
            )
            lines.append(
                f"| {metric} | {_fmt_num(b_disp, digits=2)}% | "
                f"{_fmt_num(c_disp, digits=2)}% | {_fmt_num(delta, digits=2)}pp |"
            )
        elif is_count:
            delta = (
                int(c_val) - int(b_val)
                if b_val is not None and c_val is not None
                else None
            )
            lines.append(
                f"| {metric} | {int(b_val) if b_val is not None else 'n/a'} | "
                f"{int(c_val) if c_val is not None else 'n/a'} | "
                f"{delta if delta is not None else 'n/a'} |"
            )
        else:
            delta = (
                c_val - b_val
                if b_val is not None and c_val is not None
                else None
            )
            lines.append(
                f"| {metric} | {_fmt_num(b_val, digits=3)} | "
                f"{_fmt_num(c_val, digits=3)} | {_fmt_num(delta, digits=3)} |"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Multi-axis promotion gate (positive-feedback growth + negative-feedback
# dignity/diversity/aux safety brakes)
# ---------------------------------------------------------------------------
def _gate_check(
    name: str,
    status: str,
    reason: str,
    *,
    baseline: Any = None,
    candidate: Any = None,
    delta: Any = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "reason": reason,
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
    }


def _result_safety_map(result: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    safety = result.get("safety")
    if isinstance(safety, Mapping):
        merged.update(safety)
    for key in (
        "refused_actions",
        "softlocks",
        "truncated_games",
        "nan_count",
        "inf_count",
        "guard_overrides",
        "latency_p95_ms",
        "sla",
        "sla_passed",
    ):
        if key not in merged and key in result:
            merged[key] = result.get(key)
    return merged


def _gate_from_thresholds(
    name: str,
    baseline: float | None,
    candidate: float | None,
    *,
    warn_value: float,
    fail_value: float,
    higher_is_better: bool,
    reason: str,
    missing_reason: str,
    missing_status: str = "FAIL",
) -> dict[str, Any]:
    if baseline is None or candidate is None:
        return _gate_check(
            name,
            missing_status,
            missing_reason,
            baseline=baseline,
            candidate=candidate,
            delta=None,
        )
    delta = float(candidate) - float(baseline)
    if higher_is_better:
        if delta <= fail_value:
            status = "FAIL"
        elif delta <= warn_value:
            status = "WARN"
        else:
            status = "PASS"
    else:
        if delta >= fail_value:
            status = "FAIL"
        elif delta >= warn_value:
            status = "WARN"
        else:
            status = "PASS"
    return _gate_check(
        name,
        status,
        reason,
        baseline=round(float(baseline), 6),
        candidate=round(float(candidate), 6),
        delta=round(delta, 6),
    )


def parse_steering_report(path: str | Path) -> dict[str, Any]:
    """Parse the latest segment row from a convergence steering report (.txt)."""
    p = Path(path)
    if not p.exists():
        return {"available": False, "reason": "file_missing", "source": p.name}
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return {
            "available": False,
            "reason": f"read_error:{type(exc).__name__}",
            "source": p.name,
        }
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 12 or not parts[0].isdigit():
            continue
        try:
            seg = int(parts[0])
        except ValueError:
            continue
        white_match = re.search(r"(\d+(?:\.\d+)?)\s*%", parts[2])
        white_pct = float(white_match.group(1)) if white_match else None
        health = parts[6].split()
        dorm_parts = parts[7].split()
        pol_e90 = None
        if len(health) >= 5:
            try:
                pol_e90 = float(health[4])
            except ValueError:
                pol_e90 = None
        dorm_pct = None
        if dorm_parts:
            try:
                dorm_pct = float(dorm_parts[0])
            except ValueError:
                dorm_pct = None
        flags = [
            f.strip() for f in parts[11].split(",") if f.strip()
        ]
        rows.append(
            {
                "segment": seg,
                "best": bool(parts[1].strip().startswith("*")),
                "white_win_pct": white_pct,
                "pol_e90": pol_e90,
                "dormant_pct": dorm_pct,
                "flags": flags,
            }
        )
    if not rows:
        return {"available": False, "reason": "no_rows", "source": p.name}
    latest = max(rows, key=lambda r: int(r["segment"]))
    best_rows = [r for r in rows if r["best"]]
    best = max(best_rows, key=lambda r: int(r["segment"])) if best_rows else None
    out = {
        "available": True,
        "source": p.name,
        "n_segments": len(rows),
        "latest_segment": int(latest["segment"]),
        "latest": latest,
        "best": best,
    }
    return out


def evaluate_promotion_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    exit_audit_json: str | Path | None = None,
    steering_report: str | Path | None = None,
    thresholds: dict[str, float] | None = None,
    pure_win_promotion: bool = False,
) -> dict[str, Any]:
    """Evaluate the promotion gate axes and return PROMOTE / HOLD / REJECT.

    ``pure_win_promotion=True`` downgrades non-passing dignity/effort checks to
    ``DIAGNOSTIC`` (warning/diagnostic only): they are still reported with full
    reasons/values but do not cause REJECT/HOLD. Growth, statistics, diversity,
    safety, and aux-health axes keep their strict semantics. With the default
    ``False``, dignity failures remain hard FAIL -> REJECT as before.
    """
    thr = dict(PROMOTION_GATE_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)
    axes: list[dict[str, Any]] = []
    stats = compute_promotion_statistics(baseline, candidate)

    # 1. Growth axis (positive feedback).
    growth_checks = [
        _gate_from_thresholds(
            "win_rate_pct",
            _finite(baseline.get("win_rate_pct")),
            _finite(candidate.get("win_rate_pct")),
            warn_value=float(thr["growth_win_rate_warn_pp"]),
            fail_value=float(thr["growth_win_rate_fail_pp"]),
            higher_is_better=True,
            reason=(
                f"candidate win rate delta vs baseline: warn<={thr['growth_win_rate_warn_pp']}pp, "
                f"fail<={thr['growth_win_rate_fail_pp']}pp"
            ),
            missing_reason="win_rate_pct unavailable",
        ),
        _gate_from_thresholds(
            "mean_ante",
            _finite(baseline.get("mean_ante")),
            _finite(candidate.get("mean_ante")),
            warn_value=float(thr["growth_mean_ante_warn"]),
            fail_value=float(thr["growth_mean_ante_fail"]),
            higher_is_better=True,
            reason=(
                f"candidate mean ante delta vs baseline: warn<={thr['growth_mean_ante_warn']}, "
                f"fail<={thr['growth_mean_ante_fail']}"
            ),
            missing_reason="mean_ante unavailable",
        ),
    ]
    axes.append(
        {
            "axis": "growth",
            "label": "성장 축 (양의 피드백)",
            "checks": growth_checks,
        }
    )

    # 1b. Statistical axis: N>=500 + exact paired McNemar + Wilson 95% CIs.
    stat_checks: list[dict[str, Any]] = []
    sample_ok = bool(stats.get("sample_size_ok"))
    stat_checks.append(
        _gate_check(
            "sample_size_min_500",
            "PASS" if sample_ok else "FAIL",
            (
                f"games baseline={stats.get('baseline_games')} "
                f"candidate={stats.get('candidate_games')} "
                f"(min required {stats.get('min_games_required')})"
            ),
            baseline=stats.get("baseline_games"),
            candidate=stats.get("candidate_games"),
        )
    )
    mcnemar = stats.get("paired_mcnemar") or {}
    if mcnemar.get("available"):
        stat_checks.append(
            _gate_check(
                "paired_mcnemar_exact",
                "PASS",
                (
                    f"n10={mcnemar['n10_baseline_win_candidate_loss']} "
                    f"n01={mcnemar['n01_baseline_loss_candidate_win']} "
                    f"discordant={mcnemar['discordant_pairs']} "
                    f"exact_p={mcnemar['exact_p_value']}"
                ),
                baseline=mcnemar["baseline_wins"],
                candidate=mcnemar["candidate_wins"],
                delta=mcnemar["delta_pp"],
            )
        )
        wilson = stats.get("wilson_95") or {}
        b_ci = wilson.get("baseline") or {}
        c_ci = wilson.get("candidate") or {}
        d_ci = wilson.get("paired_delta") or {}
        stat_checks.append(
            _gate_check(
                "wilson_95_ci",
                "PASS",
                (
                    f"baseline={b_ci.get('low_pct')}..{b_ci.get('high_pct')}% "
                    f"candidate={c_ci.get('low_pct')}..{c_ci.get('high_pct')}% "
                    f"paired_delta={d_ci.get('delta_pp')}pp "
                    f"[{d_ci.get('low_pp')}..{d_ci.get('high_pp')}pp]"
                ),
                baseline=b_ci.get("low_pct"),
                candidate=c_ci.get("high_pct"),
                delta=d_ci.get("delta_pp"),
            )
        )
    else:
        reason = str(mcnemar.get("reason") or "paired outcomes unavailable")
        stat_checks.append(
            _gate_check("paired_mcnemar_exact", "FAIL", reason)
        )
        stat_checks.append(
            _gate_check("wilson_95_ci", "FAIL", reason)
        )
    axes.append(
        {
            "axis": "statistics",
            "label": "통계 축 (N>=500 + paired McNemar + Wilson 95% CI)",
            "checks": stat_checks,
        }
    )

    # 2. Dignity axis (negative feedback: combat quality + effort coverage).
    b_eff_metrics = baseline.get("effort_metrics") or {}
    c_eff_metrics = candidate.get("effort_metrics") or {}
    dignity_checks: list[dict[str, Any]] = []
    for metric in EFFORT_METRICS:
        b_m = (_finite((b_eff_metrics.get(metric) or {}).get("mean")))
        c_m = (_finite((c_eff_metrics.get(metric) or {}).get("mean")))
        if metric == "joker_count_drop":
            dignity_checks.append(
                _gate_from_thresholds(
                    metric,
                    b_m,
                    c_m,
                    warn_value=float(thr["dignity_joker_drop_warn"]),
                    fail_value=float(thr["dignity_joker_drop_fail"]),
                    higher_is_better=False,
                    reason=(
                        "joker_count_drop mean must not worsen: "
                        f"warn delta>{thr['dignity_joker_drop_warn']}, "
                        f"fail delta>{thr['dignity_joker_drop_fail']}"
                    ),
                    missing_reason=f"{metric} mean unavailable (hard fail-fast)",
                    missing_status="FAIL",
                )
            )
        else:
            dignity_checks.append(
                _gate_from_thresholds(
                    metric,
                    b_m,
                    c_m,
                    warn_value=-float(thr["dignity_effort_warn_drop"]),
                    fail_value=-float(thr["dignity_effort_fail_drop"]),
                    higher_is_better=True,
                    reason=(
                        f"{metric} mean must not worsen: "
                        f"warn drop>{thr['dignity_effort_warn_drop']}, "
                        f"fail drop>{thr['dignity_effort_fail_drop']}"
                    ),
                    missing_reason=f"{metric} mean unavailable (hard fail-fast)",
                    missing_status="FAIL",
                )
            )
    dignity_checks.append(
        _gate_from_thresholds(
            "csell_run_ratio",
            _finite(baseline.get("csell_run_ratio")),
            _finite(candidate.get("csell_run_ratio")),
            warn_value=float(thr["dignity_csell_warn_delta"]),
            fail_value=float(thr["dignity_csell_fail_delta"]),
            higher_is_better=False,
            reason=(
                "cSell combat panic-sell run ratio must not surge: "
                f"warn delta>{thr['dignity_csell_warn_delta']}, "
                f"fail delta>{thr['dignity_csell_fail_delta']}"
            ),
            missing_reason="csell_run_ratio unavailable (hard fail-fast)",
            missing_status="FAIL",
        )
    )
    if pure_win_promotion:
        for check in dignity_checks:
            if str(check.get("status")) not in ("PASS", "SKIP"):
                check["raw_status"] = check["status"]
                check["status"] = "DIAGNOSTIC"
                check["diagnostic_only"] = True
                check["reason"] = (
                    "[pure-win diagnostic-only] " + str(check.get("reason", ""))
                )
    axes.append(
        {
            "axis": "dignity",
            "label": "품격 축 (음의 피드백)",
            "checks": dignity_checks,
            "pure_win_promotion": bool(pure_win_promotion),
            "diagnostic_only": bool(pure_win_promotion),
        }
    )

    # 3. Diversity axis (mode-collapse prevention).
    b_div = baseline.get("diversity") or {}
    c_div = candidate.get("diversity") or {}
    div_checks: list[dict[str, Any]] = []
    for metric in ("joker_entropy_bits", "unique_jokers_held"):
        b_val = _finite(b_div.get(metric))
        c_val = _finite(c_div.get(metric))
        if b_val is None or c_val is None or b_val <= 0.0:
            if b_val is not None and c_val is not None and b_val == 0.0 and c_val == 0.0:
                div_checks.append(
                    _gate_check(
                        metric,
                        "WARN",
                        "no joker diversity samples (baseline and candidate are zero)",
                        baseline=b_val,
                        candidate=c_val,
                        delta=0.0,
                    )
                )
            else:
                div_checks.append(
                    _gate_check(
                        metric,
                        "FAIL",
                        "diversity metric unavailable (hard fail-fast)",
                        baseline=b_val,
                        candidate=c_val,
                        delta=None,
                    )
                )
            continue
        ratio = float(c_val) / float(b_val)
        if ratio < float(thr["diversity_relative_fail"]):
            status = "FAIL"
        elif ratio < float(thr["diversity_relative_warn"]):
            status = "WARN"
        else:
            status = "PASS"
        div_checks.append(
            _gate_check(
                metric,
                status,
                (
                    f"relative ratio={ratio:.3f} vs baseline "
                    f"(fail<{thr['diversity_relative_fail']}, "
                    f"warn<{thr['diversity_relative_warn']})"
                ),
                baseline=round(float(b_val), 6),
                candidate=round(float(c_val), 6),
                delta=round(float(c_val) - float(b_val), 6),
            )
        )
    b_top5 = _finite(b_div.get("top5_joker_share"))
    c_top5 = _finite(c_div.get("top5_joker_share"))
    if b_top5 is None or c_top5 is None:
        div_checks.append(
            _gate_check(
                "top5_joker_share",
                "FAIL",
                "top5_joker_share unavailable (hard fail-fast)",
                baseline=b_top5,
                candidate=c_top5,
                delta=None,
            )
        )
    else:
        top5_delta = float(c_top5) - float(b_top5)
        top5_ratio = (
            float(c_top5) / float(b_top5) if float(b_top5) > 0.0 else None
        )
        if top5_delta >= float(thr["diversity_top5_fail_delta"]) or (
            top5_ratio is not None
            and top5_ratio >= float(thr["diversity_top5_fail_ratio"])
        ):
            status = "FAIL"
        elif top5_delta >= float(thr["diversity_top5_warn_delta"]) or (
            top5_ratio is not None
            and top5_ratio >= float(thr["diversity_top5_warn_ratio"])
        ):
            status = "WARN"
        else:
            status = "PASS"
        div_checks.append(
            _gate_check(
                "top5_joker_share",
                status,
                (
                    f"delta={top5_delta:.3f}, ratio="
                    f"{top5_ratio if top5_ratio is not None else 'n/a'}; "
                    f"fail delta>={thr['diversity_top5_fail_delta']} or "
                    f"ratio>={thr['diversity_top5_fail_ratio']}"
                ),
                baseline=round(float(b_top5), 6),
                candidate=round(float(c_top5), 6),
                delta=round(top5_delta, 6),
            )
        )
    axes.append(
        {
            "axis": "diversity",
            "label": "다양성 축 (붕괴 방지)",
            "checks": div_checks,
        }
    )

    # 4. Safety axis (fail-fast: missing or nonzero safety metrics reject).
    b_safe = _result_safety_map(baseline)
    c_safe = _result_safety_map(candidate)
    safety_checks: list[dict[str, Any]] = []

    def _zero_metric_check(name: str, *keys: str) -> None:
        def _side_values(side: Mapping[str, Any]) -> tuple[bool, list[int]]:
            vals: list[int] = []
            for key in keys:
                if key not in side:
                    return False, vals
                val = _exact_nonneg_int(side.get(key))
                if val is None:
                    return False, vals
                vals.append(val)
            return True, vals

        b_ok, b_vals = _side_values(b_safe)
        c_ok, c_vals = _side_values(c_safe)
        b_val = max(b_vals) if b_vals else None
        c_val = max(c_vals) if c_vals else None
        if not b_ok or not c_ok:
            missing = [
                key
                for key in keys
                if key not in b_safe
                or key not in c_safe
                or _exact_nonneg_int(b_safe.get(key)) is None
                or _exact_nonneg_int(c_safe.get(key)) is None
            ]
            safety_checks.append(
                _gate_check(
                    name,
                    "FAIL",
                    f"{name} safety metric unavailable/invalid for {missing} "
                    "(hard fail-fast; alias bypass forbidden)",
                    baseline=b_val,
                    candidate=c_val,
                )
            )
        elif max(b_vals) != 0 or max(c_vals) != 0:
            safety_checks.append(
                _gate_check(
                    name,
                    "FAIL",
                    f"{name} must be 0 (got baseline={b_vals}, candidate={c_vals})",
                    baseline=b_val,
                    candidate=c_val,
                    delta=(c_val or 0) - (b_val or 0),
                )
            )
        else:
            safety_checks.append(
                _gate_check(
                    name,
                    "PASS",
                    f"{name}=0 (baseline and candidate)",
                    baseline=b_val,
                    candidate=c_val,
                    delta=0,
                )
            )

    _zero_metric_check("refused_actions", "refused_actions")
    _zero_metric_check("softlocks_truncated", "softlocks", "truncated_games")
    _zero_metric_check("nan_count", "nan_count")
    _zero_metric_check("inf_count", "inf_count")

    sla_issues: list[str] = []
    sla_latencies: dict[str, float | None] = {}
    for side_name, side in (("baseline", b_safe), ("candidate", c_safe)):
        lat_raw = side.get("latency_p95_ms")
        lat = _finite(lat_raw) if "latency_p95_ms" in side else None
        sla_latencies[side_name] = lat
        if "latency_p95_ms" not in side:
            sla_issues.append(f"{side_name}.latency_p95_ms missing (required)")
        elif lat is None:
            sla_issues.append(f"{side_name}.latency_p95_ms non-finite")
        elif lat > SAFETY_LATENCY_P95_SLA_MS:
            sla_issues.append(
                f"{side_name}.latency_p95_ms={lat}>{SAFETY_LATENCY_P95_SLA_MS}"
            )
        if "sla_passed" in side:
            val = side.get("sla_passed")
            if val is not True:
                sla_issues.append(f"{side_name}.sla_passed={val!r}")
        if "sla" in side:
            sla = side.get("sla")
            if isinstance(sla, Mapping):
                if "passed" in sla and sla.get("passed") is not True:
                    sla_issues.append(
                        f"{side_name}.sla.passed={sla.get('passed')!r}"
                    )
                obs = _finite(sla.get("observed_ms"))
                budget = _finite(sla.get("budget_ms"))
                if obs is not None and budget is not None and obs > budget:
                    sla_issues.append(
                        f"{side_name}.sla observed_ms={obs}>{budget}"
                    )
            else:
                sla_issues.append(f"{side_name}.sla must be object")
    if sla_issues:
        safety_checks.append(
            _gate_check(
                "sla",
                "FAIL",
                "SLA violation: " + "; ".join(sla_issues),
                baseline=sla_latencies.get("baseline"),
                candidate=sla_latencies.get("candidate"),
            )
        )
    else:
        safety_checks.append(
            _gate_check(
                "sla",
                "PASS",
                "latency_p95_ms SLA satisfied for baseline and candidate",
                baseline=sla_latencies.get("baseline"),
                candidate=sla_latencies.get("candidate"),
            )
        )
    axes.append(
        {
            "axis": "safety",
            "label": "안전 축 (fail-fast)",
            "checks": safety_checks,
        }
    )

    # 5. Auxiliary health axis (optional files only).
    aux_checks: list[dict[str, Any]] = []
    if exit_audit_json is not None:
        audit_path = Path(exit_audit_json)
        if not audit_path.exists():
            aux_checks.append(
                _gate_check(
                    "exit_audit_status",
                    "WARN",
                    f"exit audit file missing: {audit_path.name}",
                )
            )
        else:
            try:
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                aux_checks.append(
                    _gate_check(
                        "exit_audit_status",
                        "WARN",
                        f"exit audit unreadable: {type(exc).__name__}",
                    )
                )
                audit = None
            if audit is not None and not isinstance(audit, dict):
                aux_checks.append(
                    _gate_check(
                        "exit_audit_status",
                        "WARN",
                        f"exit audit unreadable: root must be a JSON object "
                        f"(got {type(audit).__name__})",
                    )
                )
            if isinstance(audit, dict):
                audit_status = str(audit.get("status", "UNKNOWN")).upper()
                if audit_status == "PASS":
                    st = "PASS"
                elif audit_status == "WARN":
                    st = "WARN"
                else:
                    st = "FAIL"
                audit_warnings = [
                    str(w.get("code")) for w in (audit.get("warnings") or [])
                    if isinstance(w, dict)
                ]
                aux_checks.append(
                    _gate_check(
                        "exit_audit_status",
                        st,
                        f"exit audit status={audit_status}; warnings={audit_warnings[:5]}",
                        candidate=audit_status,
                    )
                )
                gap = (audit.get("checks") or {}).get("teacher_student_gap")
                if isinstance(gap, dict) and gap.get("available"):
                    mean_gain = _finite(gap.get("mean_pwin_gain"))
                    override_rate = _finite(
                        gap.get("non_top1_override_rate")
                    )
                    low = (
                        "TEACHER_GAP_LOW" in audit_warnings
                        or (
                            mean_gain is not None
                            and mean_gain < float(thr["exit_gap_min_mean_pwin_gain"])
                        )
                        or (
                            override_rate is not None
                            and override_rate
                            < float(thr["exit_gap_min_override_rate"])
                        )
                    )
                    aux_checks.append(
                        _gate_check(
                            "teacher_student_gap",
                            "WARN" if low else "PASS",
                            (
                                f"mean_pwin_gain={mean_gain}, "
                                f"non_top1_override_rate={override_rate} "
                                f"(min mean gain={thr['exit_gap_min_mean_pwin_gain']}, "
                                f"min override={thr['exit_gap_min_override_rate']})"
                            ),
                            baseline=float(thr["exit_gap_min_mean_pwin_gain"]),
                            candidate=mean_gain,
                        )
                    )
                else:
                    aux_checks.append(
                        _gate_check(
                            "teacher_student_gap",
                            "WARN",
                            "teacher_student_gap unavailable in exit audit JSON",
                        )
                    )
    if steering_report is not None:
        parsed = parse_steering_report(steering_report)
        if not parsed.get("available"):
            aux_checks.append(
                _gate_check(
                    "steering_report",
                    "WARN",
                    f"steering report unavailable ({parsed.get('reason')})",
                )
            )
        else:
            latest = parsed.get("latest") or {}
            white = _finite(latest.get("white_win_pct"))
            pol = _finite(latest.get("pol_e90"))
            dorm = _finite(latest.get("dormant_pct"))
            if white is None:
                white_status = "WARN"
                white_reason = "White-100 unavailable"
            elif white < float(thr["steering_white_warn_pct"]):
                white_status = "FAIL"
                white_reason = (
                    f"White-100={white:.1f}% < "
                    f"{thr['steering_white_warn_pct']}%"
                )
            elif white < float(thr["steering_white_pass_pct"]):
                white_status = "WARN"
                white_reason = (
                    f"White-100={white:.1f}% < guard "
                    f"{thr['steering_white_pass_pct']}%"
                )
            else:
                white_status = "PASS"
                white_reason = f"White-100={white:.1f}%"
            aux_checks.append(
                _gate_check(
                    "steering_white_100",
                    white_status,
                    white_reason,
                    candidate=white,
                )
            )
            if pol is None:
                pol_status = "WARN"
                pol_reason = "polE90 unavailable"
            elif pol < float(thr["steering_pol_e90_warn"]):
                pol_status = "FAIL"
                pol_reason = (
                    f"polE90={pol:.2f} < {thr['steering_pol_e90_warn']}"
                )
            elif pol < float(thr["steering_pol_e90_pass"]):
                pol_status = "WARN"
                pol_reason = (
                    f"polE90={pol:.2f} < {thr['steering_pol_e90_pass']}"
                )
            else:
                pol_status = "PASS"
                pol_reason = f"polE90={pol:.2f}"
            aux_checks.append(
                _gate_check(
                    "steering_pol_e90",
                    pol_status,
                    pol_reason,
                    candidate=pol,
                )
            )
            if dorm is None:
                dorm_status = "WARN"
                dorm_reason = "dorm% unavailable"
            elif dorm >= float(thr["steering_dorm_warn_pct"]):
                dorm_status = "FAIL"
                dorm_reason = (
                    f"dorm%={dorm:.2f} >= {thr['steering_dorm_warn_pct']}"
                )
            elif dorm >= float(thr["steering_dorm_pass_pct"]):
                dorm_status = "WARN"
                dorm_reason = (
                    f"dorm%={dorm:.2f} >= {thr['steering_dorm_pass_pct']}"
                )
            else:
                dorm_status = "PASS"
                dorm_reason = f"dorm%={dorm:.2f}"
            aux_checks.append(
                _gate_check(
                    "steering_dorm",
                    dorm_status,
                    dorm_reason,
                    candidate=dorm,
                )
            )
    if aux_checks:
        axes.append(
            {
                "axis": "aux_health",
                "label": "보조 건전성 축 (선택 파일)",
                "checks": aux_checks,
            }
        )
    else:
        axes.append(
            {
                "axis": "aux_health",
                "label": "보조 건전성 축 (선택 파일)",
                "checks": [
                    _gate_check(
                        "optional_files",
                        "SKIP",
                        "exit-audit-json / steering-report not provided",
                    )
                ],
            }
        )

    for axis in axes:
        statuses = [str(c.get("status")) for c in axis["checks"]]
        if "FAIL" in statuses:
            axis["status"] = "FAIL"
        elif "WARN" in statuses:
            axis["status"] = "WARN"
        elif "DIAGNOSTIC" in statuses:
            axis["status"] = "DIAGNOSTIC"
        elif statuses and all(s == "SKIP" for s in statuses):
            axis["status"] = "SKIP"
        else:
            axis["status"] = "PASS"
    active_statuses = [
        str(c.get("status"))
        for axis in axes
        for c in axis["checks"]
        if str(c.get("status")) != "SKIP"
    ]
    # DIAGNOSTIC checks are reported but excluded from the verdict decision.
    verdict_statuses = [s for s in active_statuses if s != "DIAGNOSTIC"]
    if "FAIL" in verdict_statuses:
        verdict = "REJECT"
    elif "WARN" in verdict_statuses:
        verdict = "HOLD"
    else:
        verdict = "PROMOTE"
    reasons = [
        f"{axis['axis']}/{check['name']}={check['status']}: {check['reason']}"
        for axis in axes
        for check in axis["checks"]
        if str(check.get("status")) != "PASS"
    ]
    diagnostic_reasons = [
        f"{axis['axis']}/{check['name']}={check['status']}: {check['reason']}"
        for axis in axes
        for check in axis["checks"]
        if str(check.get("status")) == "DIAGNOSTIC"
    ]
    return {
        "verdict": verdict,
        "active_checks": len(active_statuses),
        "diagnostic_checks": len(diagnostic_reasons),
        "pure_win_promotion": bool(pure_win_promotion),
        "axes": axes,
        "reasons": reasons,
        "diagnostic_reasons": diagnostic_reasons,
        "statistics": stats,
        "mcnemar": stats.get("paired_mcnemar"),
        "paired_mcnemar": stats.get("paired_mcnemar"),
        "wilson_95": stats.get("wilson_95"),
        "thresholds": {
            k: thr[k]
            for k in sorted(thr)
        },
    }


def format_promotion_gate(gate: dict[str, Any]) -> str:
    """Render the multi-axis promotion gate as a markdown table."""
    lines = [
        "## Promotion Gate",
        f"- Verdict: **{gate.get('verdict')}**",
        f"- Active checks: {int(gate.get('active_checks', 0) or 0)}",
    ]
    if bool(gate.get("pure_win_promotion")):
        lines.append(
            f"- Pure-win promotion: **ON** (dignity/effort failures are "
            f"DIAGNOSTIC-only; {int(gate.get('diagnostic_checks', 0) or 0)} "
            f"diagnostic check(s))"
        )
        for item in gate.get("diagnostic_reasons") or []:
            lines.append(f"  - diagnostic: {item}")
    stats = gate.get("statistics") or {}
    if isinstance(stats, Mapping) and stats:
        lines.extend(
            [
                "",
                "### Statistics & 95% Confidence Intervals",
                (
                    f"- Games: baseline={stats.get('baseline_games')}, "
                    f"candidate={stats.get('candidate_games')} "
                    f"(min required {stats.get('min_games_required')})"
                ),
            ]
        )
        mcnemar = stats.get("paired_mcnemar") or {}
        if mcnemar.get("available"):
            lines.append(
                "- Exact paired McNemar: "
                f"n10={mcnemar.get('n10_baseline_win_candidate_loss')}, "
                f"n01={mcnemar.get('n01_baseline_loss_candidate_win')}, "
                f"discordant={mcnemar.get('discordant_pairs')}, "
                f"exact two-sided p={mcnemar.get('exact_p_value')}"
            )
        else:
            lines.append(
                "- Exact paired McNemar: unavailable ("
                f"{mcnemar.get('reason', 'no paired outcomes')})"
            )
        wilson = stats.get("wilson_95") or {}
        if wilson.get("available"):
            b_ci = wilson.get("baseline") or {}
            c_ci = wilson.get("candidate") or {}
            d_ci = wilson.get("paired_delta") or {}
            lines.append(
                "- Wilson 95% CI baseline: "
                f"{b_ci.get('low_pct')}% .. {b_ci.get('high_pct')}% "
                f"(rate {b_ci.get('proportion')})"
            )
            lines.append(
                "- Wilson 95% CI candidate: "
                f"{c_ci.get('low_pct')}% .. {c_ci.get('high_pct')}% "
                f"(rate {c_ci.get('proportion')})"
            )
            lines.append(
                "- Paired difference 95% CI (Newcombe/Wilson method 10): "
                f"delta={d_ci.get('delta_pp')}pp "
                f"[{d_ci.get('low_pp')}..{d_ci.get('high_pp')}pp]"
            )
        else:
            lines.append(
                "- Wilson 95% CI: unavailable ("
                f"{wilson.get('reason', 'no paired outcomes')})"
            )
    lines.extend(
        [
            "",
            "| Axis | Check | Status | Baseline | Candidate | Delta | Reason |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for axis in gate.get("axes") or []:
        for check in axis.get("checks") or []:
            lines.append(
                f"| {axis.get('axis')} | {check.get('name')} | "
                f"{check.get('status')} | {_fmt_num(check.get('baseline'))} | "
                f"{_fmt_num(check.get('candidate'))} | {_fmt_num(check.get('delta'))} | "
                f"{check.get('reason')} |"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Two-stage Unseen evaluation (Stage 1 official UNSEEN-500 -> Stage 2 adjacent
# UNSEEN-1000 expansion when Stage 1 paired delta is borderline).
# ---------------------------------------------------------------------------
def _require_nonneg_int(value: Any, what: str) -> int:
    out = _exact_nonneg_int(value)
    if out is None:
        raise ValueError(f"{what} must be a non-negative integer, got {value!r}")
    return out


def evaluate_two_stage_recommendation(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    borderline_min_pp: float = TWO_STAGE_STAGE1_BORDERLINE_MIN_PP,
    borderline_max_pp: float = TWO_STAGE_STAGE1_BORDERLINE_MAX_PP,
    statistics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return Stage 1 paired-delta borderline check and Stage 2 guidance."""
    min_pp = float(borderline_min_pp)
    max_pp = float(borderline_max_pp)
    if not (math.isfinite(min_pp) and math.isfinite(max_pp)) or min_pp > max_pp:
        raise ValueError(
            "two-stage borderline bounds must be finite with min <= max; "
            f"got min={borderline_min_pp!r}, max={borderline_max_pp!r}"
        )
    stats = (
        dict(statistics)
        if isinstance(statistics, Mapping)
        else compute_promotion_statistics(baseline, candidate)
    )
    mcnemar = stats.get("paired_mcnemar") or {}
    delta_pp: float | None = None
    delta_source: str | None = None
    if isinstance(mcnemar, Mapping) and mcnemar.get("available"):
        delta_pp = _finite(mcnemar.get("delta_pp"))
        if delta_pp is not None:
            delta_source = "paired_mcnemar_delta_pp"
    if delta_pp is None:
        delta_pp = _finite(stats.get("win_rate_delta_pp"))
        if delta_pp is not None:
            delta_source = "win_rate_delta_pp"
    if delta_pp is None:
        b_rate = _finite(baseline.get("win_rate_pct"))
        c_rate = _finite(candidate.get("win_rate_pct"))
        if b_rate is not None and c_rate is not None:
            delta_pp = round(c_rate - b_rate, 4)
            delta_source = "win_rate_pct_delta"
    borderline = False
    if delta_pp is None:
        recommendation = "stage1_insufficient_data"
        guidance = (
            "Stage 1 paired win-rate delta unavailable; Stage 2 expansion "
            "not triggered."
        )
    else:
        delta_pp = round(float(delta_pp), 4)
        borderline = bool(min_pp <= delta_pp <= max_pp)
        if borderline:
            recommendation = "expand_stage2"
            guidance = (
                f"Stage 1 paired delta {delta_pp:+.2f}pp is borderline within "
                f"[{min_pp:+.2f}, {max_pp:+.2f}]pp; recommend Stage 2 Unseen "
                "expansion with combined paired McNemar + Wilson CI."
            )
        elif delta_pp < min_pp:
            recommendation = "stage1_sufficient_negative"
            guidance = (
                f"Stage 1 paired delta {delta_pp:+.2f}pp is below the "
                f"borderline range [{min_pp:+.2f}, {max_pp:+.2f}]pp; Stage 2 "
                "expansion not required."
            )
        else:
            recommendation = "stage1_sufficient_positive"
            guidance = (
                f"Stage 1 paired delta {delta_pp:+.2f}pp is above the "
                f"borderline range [{min_pp:+.2f}, {max_pp:+.2f}]pp; Stage 2 "
                "expansion not required."
            )
    return {
        "stage": 1,
        "delta_pp": delta_pp,
        "delta_source": delta_source,
        "borderline": bool(borderline),
        "borderline_min_pp": min_pp,
        "borderline_max_pp": max_pp,
        "recommendation": recommendation,
        "guidance": guidance,
        "statistics": stats,
    }


def validate_stage2_unseen_window(
    *,
    stage1_seeds_start: int,
    stage1_num_seeds: int,
    stage2_seeds_start: int,
    stage2_num_seeds: int,
    registry: SeedWindowRegistry | None = None,
    require_registered: bool = True,
) -> tuple[int, int]:
    """Validate a forward/non-overlapping adjacent Stage 2 UNSEEN window."""
    s1_start = _require_nonneg_int(stage1_seeds_start, "stage1_seeds_start")
    s1_count = _require_nonneg_int(stage1_num_seeds, "stage1_num_seeds")
    s2_start = _require_nonneg_int(stage2_seeds_start, "stage2_seeds_start")
    s2_count = _require_nonneg_int(stage2_num_seeds, "stage2_num_seeds")
    if s1_count <= 0:
        raise ValueError("stage1_num_seeds must be > 0")
    if s2_count <= 0:
        raise ValueError("stage2_num_seeds must be > 0")
    s1_end = s1_start + s1_count - 1
    s2_end = s2_start + s2_count - 1
    if s2_start <= s1_end:
        raise ValueError(
            f"stage2 {UNSEEN_PREFIX} window {s2_start}..{s2_end} overlaps or "
            f"precedes stage1 window {s1_start}..{s1_end}; Stage 2 must be a "
            f"non-overlapping forward/adjacent window starting >= {s1_end + 1}"
        )
    if require_registered:
        validate_promotion_seed_window(
            UNSEEN_PREFIX, s2_start, s2_count, registry=registry
        )
    else:
        validate_unseen_window(s2_start, s2_count, registry=registry)
    return s2_start, s2_count


def select_stage2_unseen_window(
    *,
    stage1_seeds_start: int,
    stage1_num_seeds: int,
    stage2_num_seeds: int = TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS,
    stage2_seeds_start: int | None = None,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Select explicit or next-free adjacent Stage 2 UNSEEN window (non-mutating)."""
    s1_start = _require_nonneg_int(stage1_seeds_start, "stage1_seeds_start")
    s1_count = _require_nonneg_int(stage1_num_seeds, "stage1_num_seeds")
    s2_count = _require_nonneg_int(stage2_num_seeds, "stage2_num_seeds")
    if s1_count <= 0:
        raise ValueError("stage1_num_seeds must be > 0")
    if s2_count <= 0:
        raise ValueError("stage2_num_seeds must be > 0")
    if stage2_seeds_start is not None:
        s2_start, count = validate_stage2_unseen_window(
            stage1_seeds_start=s1_start,
            stage1_num_seeds=s1_count,
            stage2_seeds_start=int(stage2_seeds_start),
            stage2_num_seeds=s2_count,
            registry=registry,
            require_registered=False,
        )
        selection = "explicit"
    else:
        min_start = s1_start + s1_count
        reserved = list_seed_windows(
            seed_prefix=UNSEEN_PREFIX, status="reserved", registry=registry
        )
        adjacent = [
            entry
            for entry in reserved
            if int(entry["start"]) == min_start
            and (int(entry["end"]) - int(entry["start"]) + 1) == s2_count
        ]
        if adjacent:
            s2_start, count = min_start, s2_count
            selection = "existing_reserved_adjacent"
        else:
            s2_start, count = next_unseen_window(
                s2_count, start_min=min_start, registry=registry
            )
            selection = "next_non_overlapping"
        validate_stage2_unseen_window(
            stage1_seeds_start=s1_start,
            stage1_num_seeds=s1_count,
            stage2_seeds_start=s2_start,
            stage2_num_seeds=count,
            registry=registry,
            require_registered=False,
        )
    end = s2_start + count - 1
    return {
        "stage": 2,
        "seed_prefix": UNSEEN_PREFIX,
        "seeds_start": int(s2_start),
        "num_seeds": int(count),
        "end": int(end),
        "window": f"{UNSEEN_PREFIX}{s2_start}..{UNSEEN_PREFIX}{end}",
        "selection": selection,
    }


def prepare_stage2_unseen_window(
    *,
    stage1_seeds_start: int,
    stage1_num_seeds: int,
    stage2_num_seeds: int = TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS,
    stage2_seeds_start: int | None = None,
    state_path: str | Path | None = None,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Resolve/validate/reserve (in-memory) adjacent Stage 2 UNSEEN window.

    Never writes files: callers persist state explicitly via
    ``commit_stage2_unseen_window_used`` after successful evaluation.
    """
    if registry is not None:
        reg = registry
    elif state_path is not None:
        reg = load_registry_state(state_path)
    else:
        reg = SeedWindowRegistry()
    window = select_stage2_unseen_window(
        stage1_seeds_start=stage1_seeds_start,
        stage1_num_seeds=stage1_num_seeds,
        stage2_num_seeds=stage2_num_seeds,
        stage2_seeds_start=stage2_seeds_start,
        registry=reg,
    )
    start = int(window["seeds_start"])
    count = int(window["num_seeds"])
    end = int(window["end"])
    exact = [
        entry
        for entry in reg.overlapping_windows(start, end)
        if str(entry["seed_prefix"]) == UNSEEN_PREFIX
        and int(entry["start"]) == start
        and int(entry["end"]) == end
    ]
    if len(exact) > 1:
        raise ValueError(
            f"multiple registered UNSEEN windows exactly match {start}..{end}"
        )
    if exact:
        entry = exact[0]
        validate_promotion_seed_window(
            UNSEEN_PREFIX, start, count, registry=reg
        )
        name = str(entry["name"])
        newly_reserved = False
        registration = "existing_registered"
    else:
        validate_stage2_unseen_window(
            stage1_seeds_start=stage1_seeds_start,
            stage1_num_seeds=stage1_num_seeds,
            stage2_seeds_start=start,
            stage2_num_seeds=count,
            registry=reg,
            require_registered=False,
        )
        base_name = f"two_stage_unseen_stage2_{start}_{end}"
        name = base_name
        suffix = 2
        while reg.lookup(name) is not None:
            name = f"{base_name}_{suffix}"
            suffix += 1
        entry = reserve_unseen_window(
            name,
            start,
            count,
            reason=(
                "two-stage unseen Stage 2 expansion after Stage 1 "
                f"{UNSEEN_PREFIX}{stage1_seeds_start}.."
                f"{UNSEEN_PREFIX}{int(stage1_seeds_start) + int(stage1_num_seeds) - 1}"
            ),
            registry=reg,
        )
        validate_promotion_seed_window(
            UNSEEN_PREFIX, start, count, registry=reg
        )
        newly_reserved = True
        registration = "reserved_by_compare"
    prepared_window = {
        **window,
        "name": name,
        "newly_reserved": newly_reserved,
        "registration": registration,
        "registered_entry": dict(entry),
    }
    return {
        "registry": reg,
        "window": prepared_window,
        "state_path": str(state_path) if state_path is not None else None,
    }


def commit_stage2_unseen_window_used(prepared: Mapping[str, Any]) -> dict[str, Any]:
    """Mark prepared Stage 2 window used; persist only if state_path was explicit."""
    reg = prepared.get("registry")
    window = prepared.get("window")
    if not isinstance(reg, SeedWindowRegistry):
        raise ValueError("prepared Stage 2 window missing registry")
    if not isinstance(window, Mapping):
        raise ValueError("prepared Stage 2 window missing metadata")
    name = str(window.get("name") or "")
    if not name:
        raise ValueError("prepared Stage 2 window missing name")
    updated = reg.mark_used(name)
    state_path = prepared.get("state_path")
    if state_path:
        save_registry_state(str(state_path), reg)
    return updated


def _seed_outcome_rows(
    result: Mapping[str, Any], label: str
) -> dict[str, dict[str, Any]]:
    raw = result.get("seed_outcomes")
    if raw is None:
        raw = result.get("outcomes")
    if raw is None:
        raise ValueError(f"{label} seed outcomes unavailable for Stage 2 merge")
    rows: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        iterable: list[Any] = []
        for seed, value in raw.items():
            if isinstance(value, Mapping):
                won = value.get("won")
                ante = value.get("ante")
            else:
                won, ante = value, None
            iterable.append({"seed": seed, "won": won, "ante": ante})
    elif isinstance(raw, (list, tuple)):
        iterable = list(raw)
    else:
        raise ValueError(f"{label} seed outcomes must be mapping/sequence")
    for row in iterable:
        if isinstance(row, Mapping):
            seed = row.get("seed")
            won = row.get("won")
            ante = row.get("ante")
        elif isinstance(row, (list, tuple)) and len(row) >= 2:
            seed = row[0]
            won = row[1]
            ante = row[2] if len(row) >= 3 else None
        else:
            raise ValueError(f"{label} seed outcome entry must be mapping/pair")
        if seed is None or str(seed) == "":
            raise ValueError(f"{label} seed outcome entry missing seed")
        if not isinstance(won, bool) and won not in (0, 1):
            raise ValueError(f"{label} seed outcome for {seed!r} must be bool")
        seed_s = str(seed)
        if seed_s in rows:
            raise ValueError(f"{label} duplicate seed outcome {seed_s!r}")
        ante_val = _finite(ante)
        rows[seed_s] = {
            "seed": seed_s,
            "won": bool(won),
            "ante": round(ante_val, 3) if ante_val is not None else None,
        }
    if not rows:
        raise ValueError(f"{label} paired seed outcomes unavailable")
    games = _exact_nonneg_int(result.get("games"))
    if games is not None and len(rows) != games:
        raise ValueError(
            f"{label} paired outcomes count {len(rows)} != games {games}"
        )
    return rows


def _merge_two_stage_metric_entry(
    a: Any, b: Any
) -> dict[str, Any]:
    a_d = a if isinstance(a, Mapping) else {}
    b_d = b if isinstance(b, Mapping) else {}
    c1 = _exact_nonneg_int(a_d.get("count"))
    c2 = _exact_nonneg_int(b_d.get("count"))
    count = int(c1 or 0) + int(c2 or 0)
    if c1 is None and a_d:
        c1 = 1 if _finite(a_d.get("mean")) is not None else 0
    if c2 is None and b_d:
        c2 = 1 if _finite(b_d.get("mean")) is not None else 0
    n1 = int(c1 or 0)
    n2 = int(c2 or 0)
    out: dict[str, Any] = {"count": count}
    for stat in ("mean", "median", "lt_0.5_ratio"):
        v1 = _finite(a_d.get(stat))
        v2 = _finite(b_d.get(stat))
        if (
            (n1 > 0 and v1 is None)
            or (n2 > 0 and v2 is None)
            or (n1 <= 0 and n2 <= 0)
        ):
            out[stat] = None
        elif n1 <= 0:
            out[stat] = round(float(v2), 6)
        elif n2 <= 0:
            out[stat] = round(float(v1), 6)
        else:
            out[stat] = round(
                (float(v1) * n1 + float(v2) * n2) / float(n1 + n2), 6
            )
    return out


def _merge_two_stage_diversity(
    a: Any, b: Any, games1: int, games2: int
) -> dict[str, Any]:
    d1 = a if isinstance(a, Mapping) else {}
    d2 = b if isinstance(b, Mapping) else {}
    out: dict[str, Any] = {}
    w1 = float(games1) if games1 > 0 else 1.0
    w2 = float(games2) if games2 > 0 else 1.0
    keys = sorted(set(DIVERSITY_METRICS) | set(d1) | set(d2))
    for key in keys:
        if key == "available":
            out["available"] = bool(
                d1.get("available", False) and d2.get("available", False)
            )
        elif key == "action_count_total":
            a_n = _exact_nonneg_int(d1.get(key))
            b_n = _exact_nonneg_int(d2.get(key))
            out[key] = (
                int(a_n or 0) + int(b_n or 0)
                if (a_n is not None or b_n is not None)
                else None
            )
        else:
            v1 = _finite(d1.get(key))
            v2 = _finite(d2.get(key))
            if v1 is not None and v2 is not None:
                out[key] = round((v1 * w1 + v2 * w2) / (w1 + w2), 6)
            elif v1 is not None:
                out[key] = v1
            elif v2 is not None:
                out[key] = v2
            else:
                out[key] = d1.get(key, d2.get(key))
    return out


def _merge_two_stage_safety(
    stage1: Mapping[str, Any], stage2: Mapping[str, Any]
) -> dict[str, Any]:
    m1 = _result_safety_map(stage1)
    m2 = _result_safety_map(stage2)
    out: dict[str, Any] = {}
    for key in (
        "refused_actions",
        "softlocks",
        "truncated_games",
        "nan_count",
        "inf_count",
        "guard_overrides",
        "upstream_panic_resets",
    ):
        if key not in m1 or key not in m2:
            continue
        v1 = _exact_nonneg_int(m1.get(key))
        v2 = _exact_nonneg_int(m2.get(key))
        if v1 is not None and v2 is not None:
            out[key] = max(v1, v2)
        elif v1 is None and v2 is None:
            out[key] = None
        else:
            out[key] = v1 if v1 is None else v2
    if "latency_p95_ms" in m1 and "latency_p95_ms" in m2:
        l1 = _finite(m1.get("latency_p95_ms"))
        l2 = _finite(m2.get("latency_p95_ms"))
        if l1 is not None and l2 is not None:
            out["latency_p95_ms"] = round(max(l1, l2), 4)
        else:
            out["latency_p95_ms"] = (
                m1.get("latency_p95_ms")
                if l1 is None
                else m2.get("latency_p95_ms")
            )
    if "sla_passed" in m1 and "sla_passed" in m2:
        out["sla_passed"] = bool(
            m1.get("sla_passed") is True and m2.get("sla_passed") is True
        )
    s1 = m1.get("sla")
    s2 = m2.get("sla")
    if isinstance(s1, Mapping) and isinstance(s2, Mapping):
        o1, o2 = _finite(s1.get("observed_ms")), _finite(s2.get("observed_ms"))
        b1, b2 = _finite(s1.get("budget_ms")), _finite(s2.get("budget_ms"))
        if o1 is not None and o2 is not None and b1 is not None and b2 is not None:
            observed = round(max(o1, o2), 4)
            budget = min(b1, b2)
            passed = bool(
                s1.get("passed") is True
                and s2.get("passed") is True
                and out.get("sla_passed", True) is True
                and observed <= budget
            )
            out["sla"] = {
                "name": str(s1.get("name") or "latency_p95_ms"),
                "budget_ms": budget,
                "observed_ms": observed,
                "passed": passed,
            }
        else:
            out["sla"] = (
                s1 if s1.get("passed") is not True else dict(s2)
            )
    return out


def _merge_two_stage_side(
    stage1: Mapping[str, Any],
    stage2: Mapping[str, Any],
    rows1: Mapping[str, dict[str, Any]],
    rows2: Mapping[str, dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    rows = {**rows1, **rows2}
    games = len(rows)
    wins = sum(1 for row in rows.values() if row["won"])
    g1 = len(rows1)
    g2 = len(rows2)
    v1 = _finite(stage1.get("mean_ante"))
    v2 = _finite(stage2.get("mean_ante"))
    if v1 is not None and v2 is not None and g1 > 0 and g2 > 0:
        mean_ante = round((v1 * g1 + v2 * g2) / float(g1 + g2), 3)
    else:
        antes = [
            float(row["ante"])
            for row in rows.values()
            if row.get("ante") is not None
        ]
        mean_ante = round(statistics.mean(antes), 3) if antes else 0.0
    d1_cnt = _exact_nonneg_int(stage1.get("d1_3_count"))
    d2_cnt = _exact_nonneg_int(stage2.get("d1_3_count"))
    if d1_cnt is not None and d2_cnt is not None:
        d1_3 = d1_cnt + d2_cnt
    else:
        d1_3 = sum(
            1
            for row in rows.values()
            if not row["won"]
            and row.get("ante") is not None
            and float(row["ante"]) <= 3.0
        )
    csell_events = int(_exact_nonneg_int(stage1.get("csell_events")) or 0) + int(
        _exact_nonneg_int(stage2.get("csell_events")) or 0
    )
    csell_runs = int(_exact_nonneg_int(stage1.get("csell_runs")) or 0) + int(
        _exact_nonneg_int(stage2.get("csell_runs")) or 0
    )
    em1 = stage1.get("effort_metrics")
    em2 = stage2.get("effort_metrics")
    em1_d = em1 if isinstance(em1, Mapping) else {}
    em2_d = em2 if isinstance(em2, Mapping) else {}
    effort_metrics = {
        metric: _merge_two_stage_metric_entry(em1_d.get(metric), em2_d.get(metric))
        for metric in EFFORT_METRICS
    }
    diversity = _merge_two_stage_diversity(
        stage1.get("diversity"), stage2.get("diversity"), g1, g2
    )
    safety = _merge_two_stage_safety(stage1, stage2)
    seed_outcomes = sorted(
        (dict(row) for row in rows.values()), key=lambda r: _seed_sort_key(r["seed"])
    )
    combined: dict[str, Any] = {
        "games": games,
        "wins": wins,
        "losses": games - wins,
        "win_rate_pct": round(100.0 * wins / max(1, games), 2),
        "mean_ante": mean_ante,
        "d1_3_count": d1_3,
        "d1_3_ratio": round(d1_3 / max(1, games), 6),
        "d1_3_pct": round(100.0 * d1_3 / max(1, games), 2),
        "csell_events": csell_events,
        "csell_runs": csell_runs,
        "csell_run_ratio": round(csell_runs / max(1, games), 6),
        "csell_run_pct": round(100.0 * csell_runs / max(1, games), 2),
        "effort_metrics": effort_metrics,
        "diversity": diversity,
        "seed_outcomes": seed_outcomes,
        "safety": safety,
        "stage_merge": {"baseline_or_candidate": label, "stages": 2},
    }
    for key in (
        "refused_actions",
        "softlocks",
        "truncated_games",
        "nan_count",
        "inf_count",
        "guard_overrides",
        "upstream_panic_resets",
        "latency_p95_ms",
        "sla",
        "sla_passed",
    ):
        if key in safety:
            combined[key] = safety[key]
    return combined


def merge_two_stage_checkpoint_results(
    stage1_baseline: Mapping[str, Any],
    stage1_candidate: Mapping[str, Any],
    stage2_baseline: Mapping[str, Any],
    stage2_candidate: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge Stage1+Stage2 results for combined paired McNemar + Wilson stats."""
    b1 = _seed_outcome_rows(stage1_baseline, "baseline stage1")
    c1 = _seed_outcome_rows(stage1_candidate, "candidate stage1")
    b2 = _seed_outcome_rows(stage2_baseline, "baseline stage2")
    c2 = _seed_outcome_rows(stage2_candidate, "candidate stage2")
    if set(b1) != set(c1):
        raise ValueError("stage1 baseline/candidate paired seed sets differ")
    if set(b2) != set(c2):
        raise ValueError("stage2 baseline/candidate paired seed sets differ")
    if set(b1) & set(b2):
        raise ValueError("stage2 baseline seed set overlaps stage1")
    if set(c1) & set(c2):
        raise ValueError("stage2 candidate seed set overlaps stage1")
    combined_base = _merge_two_stage_side(
        stage1_baseline, stage2_baseline, b1, b2, "baseline"
    )
    combined_candidate = _merge_two_stage_side(
        stage1_candidate, stage2_candidate, c1, c2, "candidate"
    )
    if (set(b1) | set(b2)) != (set(c1) | set(c2)):
        raise ValueError("combined baseline/candidate paired seed sets differ")
    return combined_base, combined_candidate


def format_two_stage_unseen(two_stage: Mapping[str, Any]) -> str:
    """Render Stage 1/Stage 2 expansion guidance and combined statistics."""
    s1 = two_stage.get("stage1") or {}
    s2 = two_stage.get("stage2") or {}
    lines = [
        "## Two-Stage Unseen Evaluation",
        f"- Final scope: {two_stage.get('final_scope', 'stage1')}",
    ]
    delta = _finite(s1.get("delta_pp"))
    delta_txt = f"{delta:+.2f}pp" if delta is not None else "n/a"
    lines.append(
        f"- Stage 1: {UNSEEN_PREFIX}{s1.get('seeds_start')}.."
        f"{UNSEEN_PREFIX}{s1.get('end')} (N={s1.get('num_seeds')}); "
        f"paired delta={delta_txt} "
        f"(source={s1.get('delta_source') or 'n/a'}); "
        f"borderline={bool(s1.get('borderline'))} within "
        f"[{_fmt_num(s1.get('borderline_min_pp'), digits=2)}, "
        f"{_fmt_num(s1.get('borderline_max_pp'), digits=2)}]pp; "
        f"recommendation={s1.get('recommendation')}"
    )
    if s1.get("guidance"):
        lines.append(f"- Guidance: {s1.get('guidance')}")
    if s2.get("executed"):
        s2_delta = _finite(s2.get("delta_pp"))
        s2_delta_txt = f"{s2_delta:+.2f}pp" if s2_delta is not None else "n/a"
        lines.append(
            f"- Stage 2: {s2.get('window')} (N={s2.get('num_seeds')}, "
            f"window={s2.get('window_name')}, "
            f"registration={s2.get('registration')}); "
            f"paired delta={s2_delta_txt}"
        )
        combined = two_stage.get("combined") or {}
        stats = combined.get("statistics") or {}
        cd = None
        mcnemar = stats.get("paired_mcnemar") or {}
        if isinstance(mcnemar, Mapping) and mcnemar.get("available"):
            cd = _finite(mcnemar.get("delta_pp"))
        if cd is None:
            cd = _finite(stats.get("win_rate_delta_pp"))
        cd_txt = f"{cd:+.2f}pp" if cd is not None else "n/a"
        lines.append(
            f"- Combined Stage 1+2: N={combined.get('games')} "
            f"baseline_wins={combined.get('baseline_wins')} "
            f"candidate_wins={combined.get('candidate_wins')} "
            f"paired delta={cd_txt} verdict={combined.get('verdict')}"
        )
        if isinstance(mcnemar, Mapping) and mcnemar.get("available"):
            lines.append(
                "- Combined exact paired McNemar: "
                f"n10={mcnemar.get('n10_baseline_win_candidate_loss')}, "
                f"n01={mcnemar.get('n01_baseline_loss_candidate_win')}, "
                f"discordant={mcnemar.get('discordant_pairs')}, "
                f"exact two-sided p={mcnemar.get('exact_p_value')}"
            )
        wilson = stats.get("wilson_95") or {}
        if isinstance(wilson, Mapping) and wilson.get("available"):
            d_ci = wilson.get("paired_delta") or {}
            lines.append(
                "- Combined paired difference 95% CI (Newcombe/Wilson method 10): "
                f"delta={d_ci.get('delta_pp')}pp "
                f"[{d_ci.get('low_pp')}..{d_ci.get('high_pp')}pp]"
            )
    else:
        lines.append(
            "- Stage 2: not executed (Stage 1 paired delta outside borderline "
            "range or unavailable)"
        )
    return "\n".join(lines)


def _model_forward(
    model: Any,
    g_t: torch.Tensor,
    grp_t: list[torch.Tensor],
    cat_t: torch.Tensor,
    pad_t: torch.Tensor,
    *,
    subset_kwargs: dict[str, torch.Tensor],
    entity_mask: torch.Tensor,
    physics_summary: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    g_s, grp_s, cat_s, pad_s = slice_token_inputs_for_model(
        model, g_t, list(grp_t), cat_t, pad_t
    )
    kwargs: dict[str, Any] = {
        **subset_kwargs,
        "entity_mask": entity_mask,
    }
    if bool(getattr(model, "use_physics_skip", False)):
        if physics_summary is None:
            raise ValueError("physics_summary is required for use_physics_skip model")
        kwargs["physics_summary"] = physics_summary
    return model(g_s, grp_s, cat_s, pad_s, **kwargs)


def evaluate_checkpoint(
    *,
    checkpoint: str | Path,
    seed_prefix: str,
    seeds_start: int,
    num_seeds: int,
    stake: int = 8,
    max_steps: int = 2000,
    n_slots: int = 8,
    n_threads: int = 4,
    torch_threads: int = 4,
    device_name: str = "cpu",
    stop_on_win: bool = True,
    optimize_order: bool = False,
    use_ema: bool = False,
    registry: SeedWindowRegistry | None = None,
) -> dict[str, Any]:
    """Run one pointer_v1 checkpoint on identical CPU seeds and summarize."""
    prefix = validate_compare_seed_prefix(seed_prefix)
    if int(num_seeds) < 1:
        raise ValueError("num_seeds must be >= 1")
    if int(seeds_start) < 0:
        raise ValueError("seeds_start must be >= 0")
    if prefix == UNSEEN_PREFIX:
        validate_eval_seed_window(
            prefix,
            int(seeds_start),
            int(num_seeds),
            registry=registry,
        )
    torch.set_num_threads(max(1, int(torch_threads)))
    device = torch.device(device_name)
    try:
        model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
            Path(checkpoint),
            device=device,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            use_ema=bool(use_ema),
        )
    except Exception as exc:
        detail = str(exc)
        if len(detail) > 240:
            detail = detail[:240] + "..."
        raise ValueError(
            f"failed to load checkpoint {Path(str(checkpoint)).name}: "
            f"{type(exc).__name__}: {detail}"
        ) from exc
    if str(getattr(model, "policy_head_mode", "")) != "pointer_v1":
        raise ValueError("compare_checkpoints requires pointer_v1 checkpoints")
    model.use_bf16_autocast = False
    model.eval()
    requested_version = normalize_obs_version(checkpoint_obs_version(cfg))
    slots = max(1, min(int(n_slots), int(num_seeds)))
    threads = max(1, min(int(n_threads), slots))
    arena = NativeEvalArena(
        n_games=int(num_seeds),
        seed_prefix=prefix,
        seed_offset=int(seeds_start),
        stake=int(stake),
        n_slots=slots,
        n_threads=threads,
        max_steps=int(max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=bool(stop_on_win),
        optimize_order=bool(optimize_order),
        obs_version=requested_version,
        deck="b_red",
        back=None,
    )
    arena.enable_postmortem_capture()
    max_slots = int(arena.max_slots)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
    model_global_dim = int(
        getattr(
            model,
            "global_token_dim",
            global_token_dim_for_version(requested_version),
        )
    )
    model_group_dims = getattr(
        model, "group_dims", group_dims_for_version(requested_version)
    )
    model_group_flat_dim = sum(
        int(GROUP_MAX_SLOTS[name]) * int(model_group_dims[name]) for name in TOKEN_GROUPS
    )
    global_f = np.empty((max_slots, model_global_dim), dtype=np.float32)
    group_f = np.empty((max_slots, model_group_flat_dim), dtype=np.float32)
    cat_f = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
    pad_f = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
    play_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    play_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_c = np.empty((max_slots,), dtype=np.int32)
    disc_m = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
    disc_f = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_c = np.empty((max_slots,), dtype=np.int32)
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM) if physics_skip else 0
    )
    physics_summary_f = (
        np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        if physics_skip
        else None
    )
    action_type_mask_buf = np.empty((max_slots,), dtype=np.uint32)
    entity_mask_buf = np.empty(
        (max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64
    )
    card_active_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced_buf = np.zeros((max_slots, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    boss_group_offset = (
        sum(
            int(GROUP_MAX_SLOTS[name]) * int(model_group_dims[name])
            for name in TOKEN_GROUPS[: TOKEN_GROUPS.index("boss")]
        )
        if "boss" in TOKEN_GROUPS
        else -1
    )
    verdant_leaf_feat_idx = (
        BOSS_BLIND_KEYS.index("bl_final_leaf")
        if "bl_final_leaf" in BOSS_BLIND_KEYS
        else -1
    )
    tracker = MissedOneshotTracker()
    diversity_tracker = EvalDiversityTracker()
    nan_count = 0
    inf_count = 0
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, masks))
        if k <= 0:
            break
        kt = int(arena.write_token_batch_into(global_f, group_f, cat_f, pad_f))
        if kt != k:
            raise RuntimeError(f"arena token batch size mismatch: {kt} != {k}")
        ps_t: torch.Tensor | None = None
        if physics_skip:
            ks = int(arena.write_physics_summary_into(physics_summary_f))
            if ks != k:
                raise RuntimeError(f"arena physics_summary batch size mismatch: {ks} != {k}")
            ps_t = torch.from_numpy(
                np.ascontiguousarray(physics_summary_f[:k, :physics_skip_dim], dtype=np.float32)
            ).to(device)
        ks = int(arena.write_combat_subsets_into(play_m, play_f, play_c, disc_m, disc_f, disc_c))
        if ks != k:
            raise RuntimeError(f"arena subset batch size mismatch: {ks} != {k}")
        kp = int(
            arena.write_pointer_mask_batch_into(
                action_type_mask_buf,
                entity_mask_buf,
                card_active_buf,
                card_min_buf,
                card_max_buf,
                card_allowed_buf,
                card_forced_buf,
            )
        )
        if kp != k:
            raise RuntimeError(f"arena pointer-mask batch size mismatch: {kp} != {k}")
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            global_f[:k], group_f[:k], cat_f[:k], pad_f[:k],
            device=device, obs_version=requested_version,
        )
        play_masks_t = torch.from_numpy(
            np.ascontiguousarray(play_m[:k], dtype=np.int64)
        ).to(device)
        play_counts_t = torch.from_numpy(
            np.ascontiguousarray(play_c[:k], dtype=np.int64)
        ).to(device)
        disc_masks_t = torch.from_numpy(
            np.ascontiguousarray(disc_m[:k], dtype=np.int64)
        ).to(device)
        disc_counts_t = torch.from_numpy(
            np.ascontiguousarray(disc_c[:k], dtype=np.int64)
        ).to(device)
        subset_kwargs = {
            "play_masks": play_masks_t,
            "play_feats": torch.from_numpy(play_f[:k]).to(device),
            "play_counts": play_counts_t,
            "disc_masks": disc_masks_t,
            "disc_feats": torch.from_numpy(disc_f[:k]).to(device),
            "disc_counts": disc_counts_t,
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((action_type_mask_buf[:k, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
        ).to(device)
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            ((entity_mask_buf[:k, :, None] >> ent_shifts[None, None, :])
             & np.uint64(1)).astype(bool)
        ).to(device)
        card_active_t = torch.from_numpy(card_active_buf[:k].astype(np.int64)).to(device)
        card_min_t = torch.from_numpy(card_min_buf[:k].astype(np.int64)).to(device)
        card_max_t = torch.from_numpy(card_max_buf[:k].astype(np.int64)).to(device)
        card_allowed_t = torch.from_numpy(card_allowed_buf[:k].astype(np.int64)).to(device)
        card_forced_t = torch.from_numpy(card_forced_buf[:k].astype(np.int64)).to(device)
        with torch.no_grad():
            out = _model_forward(
                model, g_t, grp_t, cat_t, pad_t,
                subset_kwargs=subset_kwargs,
                entity_mask=entity_mask_t,
                physics_summary=ps_t,
            )
            row_nan = torch.zeros(k, dtype=torch.bool, device=device)
            row_inf = torch.zeros(k, dtype=torch.bool, device=device)
            for tensor in (
                out["policy_logits"].float(),
                out["pointer_entity_logits"].float(),
                out["play_subset_logits"].float(),
                out["disc_subset_logits"].float(),
                out["value"].float().reshape(k, -1),
            ):
                flat = tensor.reshape(k, -1)
                row_nan |= torch.isnan(flat).any(dim=1)
                row_inf |= torch.isinf(flat).any(dim=1)
            nan_count += int(row_nan.sum().item())
            inf_count += int(row_inf.sum().item())
            pointer_sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=action_type_mask_t,
                entity_mask=entity_mask_t,
                pad_mask=pad_t,
                card_active=card_active_t,
                card_min=card_min_t,
                card_max=card_max_t,
                card_allowed=card_allowed_t,
                card_forced=card_forced_t,
                action_mode="argmax",
            )
            actions_np = (
                pointer_sample["action_types"]
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
            entity_slots_np = (
                pointer_sample["entity_slots"]
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
            card_targets_np = (
                pointer_sample["card_targets"]
                .detach().cpu().numpy().astype(np.int64, copy=False)
            )
            card_masks = np.zeros(k, dtype=np.uint32)
            play_logits_np = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits_np = out["disc_subset_logits"].detach().float().cpu().numpy()
            phases_k = global_f[:k, :6].argmax(axis=1)
            selecting = phases_k == 1
            chosen_play_slot_by_row: dict[int, int] = {}
            for row in np.nonzero(selecting & (actions_np == 3))[0]:
                cnt = int(play_c[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(play_logits_np[row, :cnt]))
                chosen_play_slot_by_row[int(row)] = slot
                card_masks[row] = int(play_m[row, slot])
            for row in np.nonzero(selecting & (actions_np == 4))[0]:
                cnt = int(disc_c[row])
                if cnt <= 0:
                    continue
                slot = int(np.argmax(disc_logits_np[row, :cnt]))
                card_masks[row] = int(disc_m[row, slot])
            hands_left_k = np.rint(global_f[:k, 10].astype(np.float64) * 6.0).astype(np.int64)
            is_verdant_leaf_k = None
            if boss_group_offset >= 0 and verdant_leaf_feat_idx >= 0:
                is_verdant_leaf_k = (
                    group_f[:k, boss_group_offset + verdant_leaf_feat_idx] >= 0.5
                ) & (group_f[:k, boss_group_offset + 57] < 0.5)
            active_seeds_k = arena.active_seeds()
            tracker.record_batch(
                active_seeds_k,
                phases_k,
                play_f[:k],
                play_c[:k],
                actions_np,
                chosen_play_slot_by_row,
                hands_left_k,
                is_verdant_leaf=is_verdant_leaf_k,
            )
            diversity_tracker.record_batch(
                active_seeds_k,
                actions_np,
                cat_f=cat_f[:k],
                pad_f=pad_f[:k],
            )
            batch_ms = 0.0
        arena.step_batch_pointer(
            actions_np.astype(np.uint8),
            entity_slots_np.astype(np.uint8),
            np.ascontiguousarray(card_masks, dtype=np.uint32),
            np.ascontiguousarray(card_targets_np.astype(np.uint32)),
            batch_latency_ms=batch_ms,
        )
    summary = json.loads(arena.summary_json())
    outcomes = summary.get("outcomes") or []
    missed = tracker.finalize(outcomes)
    diversity = diversity_tracker.finalize(outcomes)
    raw_records = json.loads(arena.take_postmortem_records_json())
    refused = _exact_nonneg_int(summary.get("refused_actions"))
    softlocks = _exact_nonneg_int(summary.get("softlocks"))
    latency_p95 = _finite(summary.get("latency_p95_ms"))
    sla_passed = bool(
        latency_p95 is not None
        and latency_p95 <= SAFETY_LATENCY_P95_SLA_MS
        and refused == 0
        and softlocks == 0
        and int(nan_count) == 0
        and int(inf_count) == 0
    )
    safety = {
        "refused_actions": refused,
        "softlocks": softlocks,
        "truncated_games": softlocks,
        "nan_count": int(nan_count),
        "inf_count": int(inf_count),
        "guard_overrides": _exact_nonneg_int(summary.get("guard_overrides")),
        "upstream_panic_resets": _exact_nonneg_int(
            summary.get("upstream_panic_resets")
        ),
        "latency_p95_ms": (
            round(float(latency_p95), 4) if latency_p95 is not None else None
        ),
        "sla": {
            "name": "latency_p95_ms",
            "budget_ms": SAFETY_LATENCY_P95_SLA_MS,
            "observed_ms": (
                round(float(latency_p95), 4)
                if latency_p95 is not None
                else None
            ),
            "passed": sla_passed,
        },
        "sla_passed": sla_passed,
    }
    result = summarize_checkpoint_result(
        outcomes,
        raw_records,
        csell_events=int(missed.get("combat_sell_joker_count", 0)),
        csell_runs=int(missed.get("combat_sell_joker_runs", 0)),
        games=int(summary.get("games", num_seeds)),
        diversity=diversity,
        safety=safety,
    )
    result["checkpoint"] = str(checkpoint)
    result["seed_prefix"] = prefix
    result["seeds_start"] = int(seeds_start)
    result["num_seeds"] = int(num_seeds)
    result["stake"] = int(stake)
    result["device"] = str(device_name)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ckpt", required=True)
    parser.add_argument("--candidate-ckpt", required=True)
    parser.add_argument("--seed-prefix", default="GOLD_BENCH_")
    parser.add_argument("--seeds-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--stake", type=int, default=8)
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
