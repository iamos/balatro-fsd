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
    return {
        "status": "PASS" if (not errors and not warnings) else "WARN",
        "errors": errors,
        "warnings": warnings,
        "checked_fields": int(counters[0]),
    }
