"""Checkpoint comparison markdown scorecard formatting."""
from __future__ import annotations

from typing import Any

from balatro_fsd.eval.promotion_stats import (
    DIVERSITY_METRICS,
    EFFORT_METRICS,
    _finite,
)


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
