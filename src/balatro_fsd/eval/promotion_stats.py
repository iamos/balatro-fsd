"""Promotion statistics, seed validation, and checkpoint result aggregation."""
from __future__ import annotations

import math
import re
import statistics
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from balatro_fsd.diagnostics.eval_diversity import default_diversity_summary
from balatro_fsd.review.postmortem import validate_postmortem_seed
from balatro_fsd.review.seed_registry import (
    UNSEEN_PREFIX,
    UNSEEN_PROMOTION_MIN_GAMES,
    SeedWindowRegistry,
    validate_eval_seed_window,
    validate_promotion_seed_window,
)

PROMOTION_GATE_MIN_GAMES = int(UNSEEN_PROMOTION_MIN_GAMES)
WILSON_Z_95 = 1.959963984540054
SAFETY_LATENCY_P95_SLA_MS = 100.0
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


