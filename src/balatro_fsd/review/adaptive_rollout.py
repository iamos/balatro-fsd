"""0-Heuristic adaptive rollout early-stop prototype.

Uses only calibrated candidate rollout scores and bounded-statistic Wilson
score intervals (safe at 0/n and n/n boundaries). No phase, action-type, or
game-rule heuristics participate in stopping. Defaults are OFF; when enabled
the review path requests staged rollout prefixes and only stops when:
  * clear_winner: Wald z-test for non-degenerate samples; disjoint Wilson
    score intervals when either top-1/top-2 sample has zero Wald SE
  * all_hopeless: max_i(bounded_upper_i) < floor_eps and candidate gap ~ 0
    (Wilson upper replaces Wald at se == 0 / 0-n / n-n collapse)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

REASON_CLEAR_WINNER = "clear_winner"
REASON_ALL_HOPELESS = "all_hopeless"
REASON_MAX_ROLLOUTS = "max_rollouts"
REASON_CONTINUE = "continue"


@dataclass(frozen=True)
class AdaptiveRolloutDecision:
    stop: bool
    reason: str
    n_used: int
    top1_index: int
    top2_index: int | None
    top1_mean: float | None
    top2_mean: float | None
    top1_se: float | None
    top2_se: float | None
    combined_se: float | None
    z_score: float | None
    upper_bound_max: float | None
    early_stopped: bool


def sample_mean_se(scores: Sequence[float]) -> tuple[float | None, float | None, int]:
    vals = [
        float(x)
        for x in scores
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
    ]
    n = len(vals)
    if n == 0:
        return None, None, 0
    mean = sum(vals) / float(n)
    if n < 2:
        return mean, 0.0, n
    var = sum((x - mean) ** 2 for x in vals) / float(n - 1)
    return mean, math.sqrt(max(0.0, var / float(n))), n


def wilson_bounds(mean: float, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a bounded [0,1] sample mean/proportion.

    Used at 0/n and n/n boundaries where the Wald SE collapses to zero.
    """
    if int(n) <= 0:
        return 0.0, 1.0
    p = min(1.0, max(0.0, float(mean)))
    zf = float(z)
    z2 = zf * zf
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (p + z2 / (2.0 * nf)) / denom
    half = (zf / denom) * math.sqrt(
        max(0.0, p * (1.0 - p) / nf + z2 / (4.0 * nf * nf))
    )
    return max(0.0, center - half), min(1.0, center + half)


def wilson_upper(mean: float, n: int, z: float) -> float:
    return float(wilson_bounds(mean, n, z)[1])


def wilson_lower(mean: float, n: int, z: float) -> float:
    return float(wilson_bounds(mean, n, z)[0])


def bounded_upper(mean: float, se: float, n: int, z: float) -> float:
    """Upper confidence bound for a [0,1] bounded sample mean.

    Wald ``mean + z*se`` is kept for non-degenerate samples (preserving exact
    legacy behavior when variance is informative). At 0/n, n/n, or any
    constant-sample collapse where ``se == 0`` the Wald bound collapses to the
    sample mean, so we fall back to the Wilson score upper bound instead.
    """
    m = float(mean)
    s = float(se)
    nf = int(n)
    if nf <= 0:
        return 1.0
    wald = m + float(z) * max(0.0, s)
    if s <= 1e-12:
        return max(wald, wilson_upper(m, nf, z))
    return wald


def is_unsolvable_blind(
    candidates: Sequence[Any],
    *,
    z_thresh: float = 3.0,
    eps: float = 0.05,
    gap_eps: float = 1e-6,
) -> bool:
    """0-Heuristic unsolvable_blind check over candidate rollout stats.

    Uses Wilson score upper bounds so 0/n and n/n samples cannot collapse to
    zero uncertainty. Unsolvable when every candidate's clear-rate upper bound
    is below eps, OR all candidate pwin upper bounds are below eps and the
    max-min candidate gap is <= gap_eps. Candidates without valid n/sample
    evidence are treated conservatively (not proven unsolvable).
    """
    if not candidates:
        return False
    clear_uppers: list[float] = []
    pwin_means: list[float] = []
    pwin_uppers: list[float] = []
    for cand in candidates:
        if isinstance(cand, Mapping):
            n_clear = cand.get("n_cleared")
            n_roll = cand.get("n_rollouts")
            clear_rate = cand.get("clear_rate")
            mean = cand.get("mean_pwin")
            se = cand.get("se_pwin")
        else:
            n_clear = getattr(cand, "n_cleared", None)
            n_roll = getattr(cand, "n_rollouts", None)
            clear_rate = getattr(cand, "clear_rate", None)
            mean = getattr(cand, "mean_pwin", None)
            se = getattr(cand, "se_pwin", None)
        n_int = (
            int(n_roll)
            if isinstance(n_roll, (int, float))
            and not isinstance(n_roll, bool)
            and n_roll > 0
            else 0
        )
        rate: float | None = None
        if clear_rate is not None and isinstance(clear_rate, (int, float)):
            rate = float(clear_rate)
        elif (
            isinstance(n_clear, (int, float))
            and n_int > 0
            and n_clear >= 0
        ):
            rate = float(n_clear) / float(n_int)
        if rate is not None and n_int > 0:
            clear_uppers.append(wilson_upper(rate, n_int, z_thresh))
        if (
            isinstance(mean, (int, float))
            and math.isfinite(float(mean))
            and n_int > 0
        ):
            se_val = (
                float(se)
                if isinstance(se, (int, float)) and math.isfinite(float(se)) and float(se) >= 0.0
                else 0.0
            )
            pwin_means.append(float(mean))
            pwin_uppers.append(
                bounded_upper(float(mean), se_val, n_int, float(z_thresh))
            )
    if (
        len(clear_uppers) == len(candidates)
        and clear_uppers
        and max(clear_uppers) < float(eps)
    ):
        return True
    if len(pwin_uppers) == len(candidates) and pwin_uppers:
        upper_max = max(pwin_uppers)
        gap = max(pwin_means) - min(pwin_means)
        if upper_max < float(eps) and gap <= float(gap_eps):
            return True
    return False


def evaluate_early_stop(
    prefix_scores: Sequence[Sequence[float]],
    *,
    z_thresh: float,
    min_rollouts: int,
    max_rollouts: int,
    floor_eps: float = 0.05,
    floor_gap_eps: float = 1e-6,
) -> AdaptiveRolloutDecision:
    """Evaluate one staged prefix of candidate rollout scores."""
    if not prefix_scores:
        raise ValueError("prefix_scores must contain at least one candidate")
    if not math.isfinite(float(z_thresh)) or float(z_thresh) <= 0.0:
        raise ValueError("z_thresh must be finite and > 0")
    n_min = max(1, int(min_rollouts))
    n_max = max(n_min, int(max_rollouts))
    stats: list[tuple[int, float, float, int]] = []
    for idx, seq in enumerate(prefix_scores):
        mean, se, n = sample_mean_se(seq)
        if mean is None or se is None:
            stats.append((idx, float("nan"), float("nan"), n))
        else:
            stats.append((idx, mean, se, n))
    min_n = min(item[3] for item in stats)
    if min_n < n_min:
        return AdaptiveRolloutDecision(
            stop=False,
            reason=REASON_CONTINUE,
            n_used=int(min_n),
            top1_index=-1,
            top2_index=None,
            top1_mean=None,
            top2_mean=None,
            top1_se=None,
            top2_se=None,
            combined_se=None,
            z_score=None,
            upper_bound_max=None,
            early_stopped=False,
        )
    valid = [
        (idx, mean, se, n)
        for idx, mean, se, n in stats
        if math.isfinite(mean) and math.isfinite(se)
    ]
    if not valid:
        return AdaptiveRolloutDecision(
            stop=False,
            reason=REASON_CONTINUE,
            n_used=int(min_n),
            top1_index=-1,
            top2_index=None,
            top1_mean=None,
            top2_mean=None,
            top1_se=None,
            top2_se=None,
            combined_se=None,
            z_score=None,
            upper_bound_max=None,
            early_stopped=False,
        )
    ranked = sorted(valid, key=lambda item: (-item[1], item[0]))
    top1_idx, top1_mean, top1_se, _ = ranked[0]
    top2 = ranked[1] if len(ranked) > 1 else None
    top2_idx = int(top2[0]) if top2 is not None else None
    top2_mean = float(top2[1]) if top2 is not None else None
    top2_se = float(top2[2]) if top2 is not None else None
    combined_se = (
        math.sqrt(top1_se * top1_se + top2_se * top2_se)
        if top2 is not None and top2_se is not None
        else None
    )
    z_score = None
    bounds_by_idx: dict[int, tuple[float, float]] = {}
    for idx, mean, _se, n in valid:
        bounds_by_idx[idx] = wilson_bounds(mean, n, z_thresh)
    upper_by_idx: dict[int, float] = {}
    for idx, mean, se, n in valid:
        upper_by_idx[idx] = bounded_upper(mean, se, n, z_thresh)
    top1_lower, top1_upper = bounds_by_idx[int(top1_idx)]
    top2_lower, top2_upper = (
        bounds_by_idx[int(top2_idx)]
        if top2_idx is not None and int(top2_idx) in bounds_by_idx
        else (0.0, 1.0)
    )
    if top2 is not None and combined_se is not None:
        gap = top1_mean - (top2_mean if top2_mean is not None else 0.0)
        if combined_se > 1e-12:
            z_score = gap / combined_se
        elif abs(gap) > 1e-12:
            z_score = math.copysign(float("inf"), gap)
        else:
            z_score = 0.0
    upper_bound_max = max(upper_by_idx.values())
    mean_gap = max(mean for _, mean, _, _ in valid) - min(
        mean for _, mean, _, _ in valid
    )
    n_used = int(min_n)
    if top2 is not None and combined_se is not None:
        gap = top1_mean - float(top2_mean or 0.0)
        both_non_degenerate = (
            float(top1_se) > 1e-12 and float(top2_se or 0.0) > 1e-12
        )
        clear_by_wald = (
            both_non_degenerate
            and float(combined_se) > 1e-12
            and gap > float(z_thresh) * float(combined_se)
        )
        clear_by_wilson = gap > 0.0 and top1_lower > top2_upper
        if clear_by_wald or (not both_non_degenerate and clear_by_wilson):
            return AdaptiveRolloutDecision(
                stop=True,
                reason=REASON_CLEAR_WINNER,
                n_used=n_used,
                top1_index=int(top1_idx),
                top2_index=top2_idx,
                top1_mean=float(top1_mean),
                top2_mean=float(top2_mean or 0.0),
                top1_se=float(top1_se),
                top2_se=float(top2_se or 0.0),
                combined_se=float(combined_se),
                z_score=float(z_score or 0.0),
                upper_bound_max=float(upper_bound_max),
                early_stopped=True,
            )
    if upper_bound_max < float(floor_eps) and mean_gap <= float(floor_gap_eps):
        return AdaptiveRolloutDecision(
            stop=True,
            reason=REASON_ALL_HOPELESS,
            n_used=n_used,
            top1_index=int(top1_idx),
            top2_index=top2_idx,
            top1_mean=float(top1_mean),
            top2_mean=float(top2_mean) if top2_mean is not None else None,
            top1_se=float(top1_se),
            top2_se=float(top2_se) if top2_se is not None else None,
            combined_se=float(combined_se) if combined_se is not None else None,
            z_score=float(z_score) if z_score is not None else None,
            upper_bound_max=float(upper_bound_max),
            early_stopped=True,
        )
    if n_used >= n_max:
        return AdaptiveRolloutDecision(
            stop=True,
            reason=REASON_MAX_ROLLOUTS,
            n_used=n_used,
            top1_index=int(top1_idx),
            top2_index=top2_idx,
            top1_mean=float(top1_mean),
            top2_mean=float(top2_mean) if top2_mean is not None else None,
            top1_se=float(top1_se),
            top2_se=float(top2_se) if top2_se is not None else None,
            combined_se=float(combined_se) if combined_se is not None else None,
            z_score=float(z_score) if z_score is not None else None,
            upper_bound_max=float(upper_bound_max),
            early_stopped=False,
        )
    return AdaptiveRolloutDecision(
        stop=False,
        reason=REASON_CONTINUE,
        n_used=n_used,
        top1_index=int(top1_idx),
        top2_index=top2_idx,
        top1_mean=float(top1_mean),
        top2_mean=float(top2_mean) if top2_mean is not None else None,
        top1_se=float(top1_se),
        top2_se=float(top2_se) if top2_se is not None else None,
        combined_se=float(combined_se) if combined_se is not None else None,
        z_score=float(z_score) if z_score is not None else None,
        upper_bound_max=float(upper_bound_max),
        early_stopped=False,
    )


def adaptive_prefix_plan(
    candidate_rollout_sequences: Sequence[Sequence[float]],
    *,
    z_thresh: float,
    min_rollouts: int,
    max_rollouts: int,
    step_size: int | None = None,
    floor_eps: float = 0.05,
) -> dict[str, Any]:
    """Simulate staged early stopping from already available rollout sequences.

    Returns the chosen prefix length, stop reason, top-1 candidate, and
    per-decision rollout savings. Used for synthetic/CPU-seed comparison and as
    a shared prefix planner.
    """
    if not candidate_rollout_sequences:
        raise ValueError("candidate_rollout_sequences must be non-empty")
    full = [[float(x) for x in seq] for seq in candidate_rollout_sequences]
    k_full = max(len(seq) for seq in full)
    n_min = max(1, min(int(min_rollouts), k_full))
    n_max = max(n_min, min(int(max_rollouts), k_full))
    step = max(1, int(step_size) if step_size is not None else n_min)
    n = n_min
    decision = evaluate_early_stop(
        [seq[:n] for seq in full],
        z_thresh=float(z_thresh),
        min_rollouts=n_min,
        max_rollouts=n_max,
        floor_eps=floor_eps,
    )
    while not decision.stop and n < n_max:
        n = min(n_max, n + step)
        decision = evaluate_early_stop(
            [seq[:n] for seq in full],
            z_thresh=float(z_thresh),
            min_rollouts=n_min,
            max_rollouts=n_max,
            floor_eps=floor_eps,
        )
    if not decision.stop:
        decision = AdaptiveRolloutDecision(
            stop=True,
            reason=REASON_MAX_ROLLOUTS,
            n_used=int(n),
            top1_index=decision.top1_index,
            top2_index=decision.top2_index,
            top1_mean=decision.top1_mean,
            top2_mean=decision.top2_mean,
            top1_se=decision.top1_se,
            top2_se=decision.top2_se,
            combined_se=decision.combined_se,
            z_score=decision.z_score,
            upper_bound_max=decision.upper_bound_max,
            early_stopped=False,
        )
    m_candidates = len(full)
    planned = m_candidates * k_full
    used = m_candidates * int(decision.n_used)
    return {
        "n_used": int(decision.n_used),
        "n_min": int(n_min),
        "n_max": int(n_max),
        "rollouts_k": int(k_full),
        "candidate_count": int(m_candidates),
        "reason": decision.reason,
        "early_stopped": bool(decision.early_stopped),
        "top1_index": int(decision.top1_index),
        "top2_index": decision.top2_index,
        "top1_mean": decision.top1_mean,
        "top2_mean": decision.top2_mean,
        "combined_se": decision.combined_se,
        "z_score": decision.z_score,
        "upper_bound_max": decision.upper_bound_max,
        "planned_rollouts": int(planned),
        "used_rollouts": int(used),
        "saved_rollouts": int(planned - used),
        "savings_pct": round(
            100.0 * float(planned - used) / float(planned), 4
        )
        if planned > 0
        else 0.0,
    }


def aggregate_adaptive_telemetry(
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-decision adaptive stats into report/log telemetry."""
    reason_counts: dict[str, int] = {
        REASON_CLEAR_WINNER: 0,
        REASON_ALL_HOPELESS: 0,
        REASON_MAX_ROLLOUTS: 0,
    }
    early = 0
    planned = 0
    used = 0
    saved = 0
    savings_pcts: list[float] = []
    for item in decisions:
        reason = str(item.get("reason", REASON_MAX_ROLLOUTS))
        if reason not in reason_counts:
            reason_counts[reason] = 0
        reason_counts[reason] += 1
        if bool(item.get("early_stopped", False)):
            early += 1
        p = int(item.get("planned_rollouts", 0) or 0)
        u = int(item.get("used_rollouts", 0) or 0)
        s = int(item.get("saved_rollouts", max(0, p - u)) or 0)
        planned += p
        used += u
        saved += s
        if p > 0:
            savings_pcts.append(100.0 * float(s) / float(p))
    n = len(decisions)
    return {
        "decisions": int(n),
        "early_stopped_decisions": int(early),
        "early_stopped_pct": round(100.0 * early / n, 2) if n else 0.0,
        "reason_counts": reason_counts,
        "planned_rollouts": int(planned),
        "used_rollouts": int(used),
        "saved_rollouts": int(saved),
        "mean_saved_rollouts_per_decision": round(float(saved) / n, 2) if n else 0.0,
        "savings_pct": round(100.0 * float(saved) / float(planned), 4)
        if planned > 0
        else 0.0,
        "mean_savings_pct": round(sum(savings_pcts) / len(savings_pcts), 4)
        if savings_pcts
        else 0.0,
    }


def select_top1_prefix(
    candidate_rollout_sequences: Sequence[Sequence[float]],
    *,
    n_used: int,
) -> int:
    """Return top-1 candidate index using only the first n_used scores."""
    best_idx = 0
    best_mean = -math.inf
    for idx, seq in enumerate(candidate_rollout_sequences):
        mean, _se, _n = sample_mean_se(list(seq)[: int(n_used)])
        if mean is not None and mean > best_mean:
            best_mean = mean
            best_idx = idx
    return int(best_idx)
