"""Lightweight stdlib-only telemetry sanity checks (warn-only, <1s)."""

from __future__ import annotations

import math
from typing import Any

# Known unbounded norm/rank ratios that legitimately exceed [0, 1].
_UNBOUNDED_RATIO_KEYS = frozenset(
    {
        "cls_to_pool_ratio",
        "pooled_to_cls_ratio",
        "skip_l2_ratios",
        "module_update_ratios",
        "update_ratio",
    }
)
_UNIT_INTERVAL_SUFFIXES = ("_rate", "_share", "_ratio", "_fraction")
_UNIT_INTERVAL_SUBSTRINGS = ("_ece", "_brier")
_SLACK = 1.0e-6
_OVERLAP_SLACK = 1.0e-3
_KL_T1_WARN_THRESHOLD = 10.0
_LATENCY_BUDGET_T1_RPC_MS = 5.0
_LATENCY_BUDGET_T2_POLICY_MS = 20.0
_LATENCY_BUDGET_T3_STALL_MS = 30.0
_LATENCY_BUDGET_T4_BLIND_BOUNDARY_MS = 80.0
_LATENCY_QUANTILE_GROUPS = (
    ("t1_rpc", "t1_rpc_p50_ms", "t1_rpc_p95_ms", "t1_rpc_p99_ms", "t1_rpc_n"),
    (
        "t2_policy",
        "t2_policy_p50_ms",
        "t2_policy_p95_ms",
        "t2_policy_p99_ms",
        "t2_policy_n",
    ),
    (
        "t3_pimc_compute",
        "t3_pimc_compute_p50_ms",
        "t3_pimc_compute_p95_ms",
        "t3_pimc_compute_p99_ms",
        "t3_pimc_compute_n",
    ),
    (
        "t3_pimc_stall",
        "t3_pimc_stall_p50_ms",
        "t3_pimc_stall_p95_ms",
        "t3_pimc_stall_p99_ms",
        "t3_pimc_stall_n",
    ),
    (
        "t4_action_tempo_normal",
        "t4_action_tempo_normal_p50_ms",
        "t4_action_tempo_normal_p95_ms",
        "t4_action_tempo_normal_p99_ms",
        "t4_action_tempo_normal_n",
    ),
    (
        "t4_blind_boundary",
        "t4_blind_boundary_p50_ms",
        "t4_blind_boundary_p95_ms",
        "t4_blind_boundary_p99_ms",
        "t4_blind_boundary_n",
    ),
)
_LATENCY_BUDGET_SPECS = (
    ("t1_rpc_p95_ms", "t1_rpc_n", _LATENCY_BUDGET_T1_RPC_MS),
    ("t2_policy_p95_ms", "t2_policy_n", _LATENCY_BUDGET_T2_POLICY_MS),
    ("t3_pimc_stall_p95_ms", "t3_pimc_stall_n", _LATENCY_BUDGET_T3_STALL_MS),
    (
        "t4_blind_boundary_p95_ms",
        "t4_blind_boundary_n",
        _LATENCY_BUDGET_T4_BLIND_BOUNDARY_MS,
    ),
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_unit_bound(key: str, val: float, path: str, warnings: list[str]) -> None:
    if key in _UNBOUNDED_RATIO_KEYS:
        return
    if key.endswith("_pct"):
        if val < -_SLACK or val > 100.0 + _SLACK:
            warnings.append(f"{path}={val!r} outside [0, 100]")
        return
    if (
        key.endswith(_UNIT_INTERVAL_SUFFIXES)
        or any(sub in key for sub in _UNIT_INTERVAL_SUBSTRINGS)
    ) and (val < -_SLACK or val > 1.0 + _SLACK):
        warnings.append(f"{path}={val!r} outside [0, 1]")


def _check_death_buckets(obj: dict[str, Any], path: str, warnings: list[str]) -> None:
    buckets = obj.get("death_ante_buckets")
    if not isinstance(buckets, dict):
        return
    wins_raw = obj.get("wins")
    total_raw = obj.get("games")
    if total_raw is None:
        total_raw = obj.get("episodes_finished")
    if not (_is_number(wins_raw) and _is_number(total_raw)):
        return
    required = ("D1-3", "D4-5", "D6-7", "A8_death")
    bucket_sum = 0
    for bk in required:
        bv = buckets.get(bk, 0)
        if not _is_number(bv):
            return
        bucket_sum += int(bv)
    wins = int(wins_raw)
    total = int(total_raw)
    if bucket_sum + wins != total:
        warnings.append(
            f"{path}: death_ante_buckets({bucket_sum})+wins({wins})!={total}"
        )


def _check_overlap(obj: dict[str, Any], path: str, warnings: list[str]) -> None:
    collect = obj.get("collect_elapsed_s")
    if not _is_number(collect):
        return
    overlap = obj.get("overlap_saved_s")
    if _is_number(overlap):
        ov_f = float(overlap)
        col_f = float(collect)
        if ov_f < -_OVERLAP_SLACK or ov_f > col_f + _OVERLAP_SLACK:
            warnings.append(
                f"{path}: overlap_saved_s({ov_f}) outside [0, collect_elapsed_s({col_f})]"
            )
    async_ring = obj.get("async_ring")
    if isinstance(async_ring, dict):
        ov_nested = async_ring.get("overlap_saved_s")
        if _is_number(ov_nested):
            ov_f = float(ov_nested)
            col_f = float(collect)
            if ov_f < -_OVERLAP_SLACK or ov_f > col_f + _OVERLAP_SLACK:
                warnings.append(
                    f"{path}.async_ring: overlap_saved_s({ov_f}) outside "
                    f"[0, collect_elapsed_s({col_f})]"
                )


def _check_kl_t1(obj: dict[str, Any], path: str, warnings: list[str]) -> None:
    metrics_post = obj.get("metrics_post")
    if not isinstance(metrics_post, dict):
        return
    overall = metrics_post.get("overall")
    if not isinstance(overall, dict):
        return
    kl_t1 = overall.get("kl_t1")
    if (
        _is_number(kl_t1)
        and math.isfinite(float(kl_t1))
        and float(kl_t1) > _KL_T1_WARN_THRESHOLD
    ):
        warnings.append(
            f"{path}.metrics_post.overall.kl_t1={float(kl_t1):.4g} > "
            f"{_KL_T1_WARN_THRESHOLD}"
        )


def _walk_latency_ms_nonneg(node: Any, path: str, warnings: list[str]) -> None:
    if not isinstance(node, dict):
        return
    for key, val in node.items():
        key_s = str(key)
        child_path = f"{path}.{key_s}" if path else key_s
        if isinstance(val, dict):
            _walk_latency_ms_nonneg(val, child_path, warnings)
        elif key_s.endswith("_ms") and _is_number(val):
            fv = float(val)
            if not math.isfinite(fv):
                msg = f"{child_path} is non-finite ({val!r})"
                if msg not in warnings:
                    warnings.append(msg)
            elif fv < -_SLACK:
                warnings.append(f"{child_path}={val!r} must be >= 0")


def _check_latency_tiers(
    obj: dict[str, Any], path: str, warnings: list[str]
) -> dict[str, Any] | None:
    """Warn-only validator for additive ``latency_tiers`` telemetry."""
    tiers = obj.get("latency_tiers")
    if not isinstance(tiers, dict):
        return None
    prefix = f"{path}.latency_tiers" if path else "latency_tiers"
    _walk_latency_ms_nonneg(tiers, prefix, warnings)

    # Quantile monotonicity and sample-count consistency.
    for label, k50, k95, k99, kn in _LATENCY_QUANTILE_GROUPS:
        n_raw = tiers.get(kn)
        n_val: int | None = None
        if n_raw is not None:
            if not _is_number(n_raw):
                warnings.append(f"{prefix}.{kn}={n_raw!r} must be numeric")
            else:
                nf = float(n_raw)
                if not math.isfinite(nf) or nf < 0 or nf != int(nf):
                    warnings.append(
                        f"{prefix}.{kn}={n_raw!r} must be a non-negative integer"
                    )
                else:
                    n_val = int(nf)
        vals: dict[str, float] = {}
        present_any = False
        for qk in (k50, k95, k99):
            raw = tiers.get(qk)
            if raw is not None:
                present_any = True
                if _is_number(raw):
                    fv = float(raw)
                    if math.isfinite(fv):
                        vals[qk] = fv
        if n_val == 0 and present_any:
            warnings.append(
                f"{prefix}.{label}: {kn}=0 but quantile values are present"
            )
        if k50 in vals and k95 in vals and vals[k50] > vals[k95] + _SLACK:
            warnings.append(
                f"{prefix}.{label}: quantile non-monotonic "
                f"{k50}({vals[k50]}) > {k95}({vals[k95]})"
            )
        if k95 in vals and k99 in vals and vals[k95] > vals[k99] + _SLACK:
            warnings.append(
                f"{prefix}.{label}: quantile non-monotonic "
                f"{k95}({vals[k95]}) > {k99}({vals[k99]})"
            )
        if k50 in vals and k99 in vals and vals[k50] > vals[k99] + _SLACK:
            warnings.append(
                f"{prefix}.{label}: quantile non-monotonic "
                f"{k50}({vals[k50]}) > {k99}({vals[k99]})"
            )

    # Fallback rate and count consistency.
    fb_rate_raw = tiers.get("t3_pimc_fallback_rate")
    if _is_number(fb_rate_raw):
        fb_rate = float(fb_rate_raw)
        if math.isfinite(fb_rate) and (
            fb_rate < -_SLACK or fb_rate > 1.0 + _SLACK
        ):
            msg = f"{prefix}.t3_pimc_fallback_rate={fb_rate_raw!r} outside [0, 1]"
            if msg not in warnings:
                warnings.append(msg)
    for cnt_key in ("t3_pimc_fallback_count", "t3_pimc_deadline_exceeded_count"):
        cnt_raw = tiers.get(cnt_key)
        if cnt_raw is not None:
            if not _is_number(cnt_raw):
                warnings.append(f"{prefix}.{cnt_key}={cnt_raw!r} must be numeric")
            else:
                cf = float(cnt_raw)
                if not math.isfinite(cf) or cf < 0 or cf != int(cf):
                    warnings.append(
                        f"{prefix}.{cnt_key}={cnt_raw!r} must be a non-negative integer"
                    )
    fb_cnt_raw = tiers.get("t3_pimc_fallback_count")
    if _is_number(fb_cnt_raw) and math.isfinite(float(fb_cnt_raw)):
        fb_cnt = int(float(fb_cnt_raw))
        bounds: list[int] = []
        for nk in ("t3_pimc_compute_n", "t3_pimc_stall_n"):
            nr = tiers.get(nk)
            if _is_number(nr) and math.isfinite(float(nr)) and float(nr) >= 0:
                bounds.append(int(float(nr)))
        if bounds and fb_cnt > max(bounds):
            warnings.append(
                f"{prefix}.t3_pimc_fallback_count({fb_cnt}) > "
                f"max(compute_n, stall_n)({max(bounds)})"
            )

    mode = str(tiers.get("mode") or "").strip().lower()
    is_arena_batch = mode == "arena_batch"
    budget_checks: dict[str, dict[str, Any]] = {}
    for metric_key, n_key, limit_ms in _LATENCY_BUDGET_SPECS:
        raw_val = tiers.get(metric_key)
        n_raw = tiers.get(n_key)
        n_zero = _is_number(n_raw) and math.isfinite(float(n_raw)) and int(float(n_raw)) == 0
        entry: dict[str, Any] = {"limit_ms": limit_ms}
        if metric_key == "t2_policy_p95_ms":
            entry["hard_limit_ms"] = 100.0
        if metric_key == "t2_policy_p95_ms" and is_arena_batch:
            entry["status"] = "SKIP"
            entry["note"] = "arena_batch mode (batched wall time, not single-step k=1)"
        elif raw_val is None or n_zero:
            entry["status"] = "SKIP"
        elif _is_number(raw_val) and math.isfinite(float(raw_val)):
            fv = float(raw_val)
            if fv > limit_ms:
                entry["status"] = "WARN"
                warnings.append(
                    f"{prefix}.{metric_key}={fv:.4g}ms > warn budget {limit_ms}ms"
                )
            else:
                entry["status"] = "PASS"
        else:
            entry["status"] = "SKIP"
        budget_checks[metric_key] = entry
    return {
        "mode": mode or None,
        "arena_batch_note": is_arena_batch,
        "budget_checks_warn_only": budget_checks,
    }


def _walk(
    node: Any,
    path: str,
    warnings: list[str],
    counters: list[int],
) -> None:
    if isinstance(node, dict):
        _check_death_buckets(node, path or "root", warnings)
        _check_overlap(node, path or "root", warnings)
        _check_kl_t1(node, path or "root", warnings)
        _check_latency_tiers(node, path, warnings)
        for k, v in node.items():
            key = str(k)
            child_path = f"{path}.{key}" if path else key
            if _is_number(v):
                counters[0] += 1
                fv = float(v)
                if not math.isfinite(fv):
                    warnings.append(f"{child_path} is non-finite ({v!r})")
                else:
                    _check_unit_bound(key, fv, child_path, warnings)
            elif isinstance(v, (dict, list)):
                _walk(v, child_path, warnings, counters)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            child_path = f"{path}[{idx}]"
            if _is_number(item):
                counters[0] += 1
                fv = float(item)
                if not math.isfinite(fv):
                    warnings.append(f"{child_path} is non-finite ({item!r})")
            elif isinstance(item, (dict, list)):
                _walk(item, child_path, warnings, counters)


def telemetry_sanity_check(
    payload: dict[str, Any], *, kind: str = "eval"
) -> dict[str, Any]:
    """Run warn-only structural & numerical sanity checks on telemetry payloads."""
    warnings: list[str] = []
    errors: list[str] = []
    counters = [0]
    if not isinstance(payload, dict):
        warnings.append(f"payload ({kind}) is not a dict: {type(payload).__name__}")
        return {
            "status": "WARN",
            "errors": errors,
            "warnings": warnings,
            "checked_fields": 0,
        }
    _walk(payload, "", warnings, counters)
    out: dict[str, Any] = {
        "status": "PASS" if (not errors and not warnings) else "WARN",
        "errors": errors,
        "warnings": warnings,
        "checked_fields": int(counters[0]),
    }
    if isinstance(payload.get("latency_tiers"), dict):
        dummy_warnings: list[str] = []
        tier_summary = _check_latency_tiers(payload, "", dummy_warnings)
        if tier_summary is not None:
            out["latency_tier_checks"] = tier_summary
    return out
