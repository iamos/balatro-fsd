"""Multi-axis promotion gate evaluation and reporting."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from balatro_fsd.eval.promotion_stats import (
    EFFORT_METRICS,
    SAFETY_LATENCY_P95_SLA_MS,
    _exact_nonneg_int,
    _finite,
    compute_promotion_statistics,
)
from balatro_fsd.eval.scorecard import _fmt_num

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


def _summarize_latency_tiers_advisory(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Build warn-only additive summary when ``latency_tiers`` is present."""
    entries: dict[str, dict[str, Any]] = {}
    for side_name, side in (("baseline", baseline), ("candidate", candidate)):
        tiers = side.get("latency_tiers")
        if not isinstance(tiers, Mapping):
            continue
        mode = str(tiers.get("mode") or "unknown")
        warns: list[str] = []
        budget = tiers.get("budget_checks_warn_only")
        if isinstance(budget, Mapping):
            for bk, bv in budget.items():
                if isinstance(bv, Mapping) and str(bv.get("status", "")).upper() == "WARN":
                    warns.append(str(bk))
        entries[side_name] = {
            "mode": mode,
            "t1_rpc_p95_ms": _finite(tiers.get("t1_rpc_p95_ms")),
            "t2_policy_p95_ms": _finite(tiers.get("t2_policy_p95_ms")),
            "t3_pimc_stall_p95_ms": _finite(tiers.get("t3_pimc_stall_p95_ms")),
            "t4_blind_boundary_p95_ms": _finite(tiers.get("t4_blind_boundary_p95_ms")),
            "budget_warnings": warns,
        }
    return entries or None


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
    out: dict[str, Any] = {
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
    advisory = _summarize_latency_tiers_advisory(baseline, candidate)
    if advisory is not None:
        out["latency_tiers_advisory"] = advisory
    return out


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
    advisory = gate.get("latency_tiers_advisory")
    if isinstance(advisory, Mapping) and advisory:
        parts: list[str] = []
        for side_name, info in advisory.items():
            if not isinstance(info, Mapping):
                continue
            warns = list(info.get("budget_warnings") or [])
            warn_str = f", warns={','.join(warns)}" if warns else ""
            parts.append(
                f"{side_name}(mode={info.get('mode')}, "
                f"t1={_fmt_num(info.get('t1_rpc_p95_ms'))}ms, "
                f"t2={_fmt_num(info.get('t2_policy_p95_ms'))}ms, "
                f"t3_stall={_fmt_num(info.get('t3_pimc_stall_p95_ms'))}ms, "
                f"t4_bb={_fmt_num(info.get('t4_blind_boundary_p95_ms'))}ms"
                f"{warn_str})"
            )
        if parts:
            lines.append(
                "- Latency tiers (warn-only, non-blocking): " + "; ".join(parts)
            )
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
