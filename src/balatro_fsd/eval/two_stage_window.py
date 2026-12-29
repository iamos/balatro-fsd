"""Two-stage Unseen promotion window selection and result merging."""
from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from balatro_fsd.eval.promotion_gate import _result_safety_map
from balatro_fsd.eval.promotion_stats import (
    DIVERSITY_METRICS,
    EFFORT_METRICS,
    _exact_nonneg_int,
    _finite,
    _seed_sort_key,
    compute_promotion_statistics,
)
from balatro_fsd.eval.scorecard import _fmt_num
from balatro_fsd.review.seed_registry import (
    UNSEEN_OFFICIAL_NUM_SEEDS,
    UNSEEN_PREFIX,
    SeedWindowRegistry,
    list_seed_windows,
    load_registry_state,
    next_unseen_window,
    reserve_unseen_window,
    save_registry_state,
    validate_promotion_seed_window,
    validate_unseen_window,
)

# Two-stage Unseen promotion contract:
#   Stage 1 = official UNSEEN_20000..20499 (500 games).
#   If Stage 1 paired delta (candidate - baseline) is borderline within
#   [-1pp, +4pp], expand to Stage 2 = adjacent UNSEEN window (default N=1000)
#   and decide from combined Stage1+Stage2 paired McNemar + Wilson CI.
TWO_STAGE_STAGE1_BORDERLINE_MIN_PP = -1.0
TWO_STAGE_STAGE1_BORDERLINE_MAX_PP = 4.0
TWO_STAGE_DEFAULT_STAGE2_NUM_SEEDS = 1000
TWO_STAGE_STAGE1_NUM_SEEDS = int(UNSEEN_OFFICIAL_NUM_SEEDS)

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


