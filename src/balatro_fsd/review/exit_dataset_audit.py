"""CPU-only pre-training health gate for v38 ExIt NPZ/JSONL datasets.

Designed to run immediately after Pool Reanalyze and before GISE/PPO training.
The gate is pure statistics/integrity: no model forward pass, no torch, and no
strategy heuristics. It fails fast on poisoned data (active NaN/Inf, invalid
candidate masks, high aborted fractions, guard overrides, forbidden seeds) and
emits warnings for distribution anomalies (action collapse, non-combat
SellJoker surges).
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

SCHEMA_AUDIT = "v38_exit_dataset_audit_v1"
EXPECTED_DATASET_SCHEMA = "v38_exit_review_dataset_v1"
KNOWN_DATASET_SCHEMAS = (EXPECTED_DATASET_SCHEMA, "v38_exit_review_v1")

POINTER_ACTION_NAMES: dict[int, str] = {
    0: "select_blind",
    1: "skip_blind",
    2: "cash_out",
    3: "play_hand",
    4: "discard",
    5: "buy_shop",
    6: "buy_and_use",
    7: "buy_voucher",
    8: "buy_pack",
    9: "reroll_shop",
    10: "next_round",
    11: "pick_pack_item",
    12: "skip_pack",
    13: "sell_joker",
    14: "sell_consumable",
    15: "use_consumable",
    16: "reroll_boss",
}
POINTER_SELL_JOKER = 13
POINTER_USE_CONSUMABLE = 15
NON_COMBAT_PHASES = frozenset(
    {"shop", "pack_opening", "blind_select", "round_eval", "game_over"}
)
FORBIDDEN_SEED_MARKERS = (
    "GOLD_BENCH_",
    "WHITE_BENCH_",
    "GOLD_HOLDOUT1",
    "SEALED_HOLDOUT2",
    "DIAG_PROBE_",
    "STAKE_DIAG_",
    "TOKEN_TRAIN_",
    "FSD_BENCH_",
    "BLIND_GEN",
)
_EXIT_SEED_RE = re.compile(r"^EXIT_TRAIN_(0|[1-9][0-9]*)$")

COMBAT_CATEGORIES = frozenset(
    {
        "combat_panic_sell",
        "missed_lethal_discard",
        "boss_blunder",
        "combat_critical",
    }
)
NONCOMBAT_ANTE_CATEGORIES: tuple[str, ...] = (
    "shop_decision",
    "shop_skip",
    "pack_opening",
    "blind_select",
)
ANTE_BUCKET_LABELS: tuple[str, ...] = (
    "ante_1",
    "ante_2",
    "ante_3",
    "ante_4",
    "ante_5plus",
)


@dataclass(frozen=True)
class ExitDatasetAuditThresholds:
    """Configurable gate thresholds with conservative production defaults."""

    min_records: int = 1
    max_invalid_rate_overall: float = 0.05
    max_invalid_rate_per_action: float = 0.15
    min_action_invalid_samples: int = 20
    max_aborted_frac_mean: float = 0.05
    max_aborted_frac_max: float = 0.25
    max_guard_overrides: int = 0
    max_guard_override_rate: float = 0.05
    noncombat_sell_warn_count: int = 5
    noncombat_sell_warn_share: float = 0.01
    noncombat_sell_fail_count: int = 50
    noncombat_sell_fail_share: float = 0.05
    max_best_action_share_warn: float = 0.65
    max_top_transition_share_warn: float = 0.90
    max_category_transition_share_warn: float = 0.98
    min_category_transition_samples: int = 20
    # Teacher-Student Gap saturation warning thresholds (TEACHER_GAP_LOW).
    min_teacher_gap_samples: int = 20
    min_mean_pwin_gain_warn: float = 0.01
    min_non_top1_override_rate_warn: float = 0.10
    teacher_gap_tie_pwin_eps: float = 1.0e-4
    max_runtime_s: float = 10.0
    # Large-scale balanced-extraction truncation defense (v39a Stage 2 fix).
    min_lost_seed_coverage: float = 0.80
    min_balanced_total_rows: int = 1000
    # Reviews with at least this many seeds/lost seeds are treated as large-scale;
    # smaller smoke/unit reviews remain compatible with the production defaults.
    balanced_scale_min_seeds: int = 500
    # R2 paired-gate / positive-mining audit thresholds.
    max_r2_guard_override_rate: float = 0.05
    max_positive_row_share: float = 0.25
    max_positive_weight_share: float = 0.25
    positive_min_cluster_visit: int = 3
    positive_min_distinct_seed_support: int = 3
    positive_min_confirmed_seed_support: int = 2


def _action_name(action_type: int) -> str:
    return POINTER_ACTION_NAMES.get(int(action_type), f"action_{int(action_type)}")


def _display_path(path: str | Path) -> str:
    p = Path(path)
    return p.name if p.is_absolute() else str(p)


def resolve_dataset_paths(path: str | Path) -> tuple[Path, Path]:
    """Return ``(jsonl_path, npz_path)`` for a dataset base path."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return p.with_suffix(".jsonl"), p
    if p.suffix.lower() == ".jsonl":
        return p, p.with_suffix(".npz")
    return Path(str(p) + ".jsonl"), Path(str(p) + ".npz")


def _resolve_review_report(
    dataset_path: Path, report_path: str | Path | None
) -> Path | None:
    if report_path is not None:
        return Path(report_path)
    candidates = [
        dataset_path.with_suffix(".review_report.json"),
        dataset_path.with_suffix(".autopsy.json"),
    ]
    for suffix in ("_exit_all_candidates", "_gise_exit_dataset", "_exit_dataset", "_exit"):
        stem = dataset_path.name
        if stem.endswith(suffix + dataset_path.suffix):
            base = stem[: -len(suffix + dataset_path.suffix)]
            parent = dataset_path.parent
            candidates.extend(
                [
                    parent / f"{base}_review_report.json",
                    parent / f"{base}_autopsy.json",
                    parent / f"{base}_gise_autopsy.json",
                ]
            )
            break
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _row_scope_metrics(
    *,
    phases: Sequence[str],
    categories: Sequence[str],
    orig_at: Sequence[int],
    best_at: Sequence[int],
    indices: Sequence[int],
) -> dict[str, Any]:
    """Compute scope-specific action/transition/noncombat metrics for row subsets."""
    n = len(indices)
    orig_counts: dict[int, int] = {}
    best_counts: dict[int, int] = {}
    cat_counts: dict[str, int] = {}
    trans_counts: dict[str, int] = {}
    phase_counts: dict[str, dict[str, int]] = {}
    noncombat_rows = 0
    best_sell = 0
    orig_sell = 0
    non_sell = 0
    induced = 0
    for i in indices:
        o = int(orig_at[i])
        b = int(best_at[i])
        phase = str(phases[i])
        cat = str(categories[i])
        orig_counts[o] = orig_counts.get(o, 0) + 1
        best_counts[b] = best_counts.get(b, 0) + 1
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        key = f"{o}->{b}"
        trans_counts[key] = trans_counts.get(key, 0) + 1
        if phase in NON_COMBAT_PHASES:
            noncombat_rows += 1
            if b == POINTER_SELL_JOKER:
                best_sell += 1
            if o == POINTER_SELL_JOKER:
                orig_sell += 1
            else:
                non_sell += 1
                if b == POINTER_SELL_JOKER:
                    induced += 1
            ps = phase_counts.setdefault(
                phase,
                {
                    "count": 0,
                    "best_sell_joker": 0,
                    "orig_sell_joker": 0,
                    "orig_non_sell_to_best_sell": 0,
                },
            )
            ps["count"] += 1
            if b == POINTER_SELL_JOKER:
                ps["best_sell_joker"] += 1
            if o == POINTER_SELL_JOKER:
                ps["orig_sell_joker"] += 1
            elif b == POINTER_SELL_JOKER:
                ps["orig_non_sell_to_best_sell"] += 1
    top_best = (
        max(best_counts, key=lambda k: (best_counts[k], k)) if best_counts else None
    )
    top_trans = (
        max(trans_counts, key=lambda k: (trans_counts[k], k)) if trans_counts else None
    )
    sell_share = float(best_sell) / float(noncombat_rows) if noncombat_rows else 0.0
    induced_share = float(induced) / float(non_sell) if non_sell else 0.0
    return {
        "n_rows": int(n),
        "category_counts": dict(sorted(cat_counts.items())),
        "orig_action_bits": round(_entropy_bits(orig_counts), 6),
        "best_action_bits": round(_entropy_bits(best_counts), 6),
        "top_best_action": int(top_best) if top_best is not None else None,
        "top_best_action_name": _action_name(int(top_best)) if top_best is not None else None,
        "top_best_action_share": (
            round(float(best_counts[top_best]) / float(n), 6)
            if top_best is not None and n
            else 0.0
        ),
        "top_transition": top_trans,
        "top_transition_share": (
            round(float(trans_counts[top_trans]) / float(n), 6)
            if top_trans is not None and n
            else 0.0
        ),
        "top_best_action_counts": {str(k): v for k, v in sorted(best_counts.items())},
        "noncombat_sell_joker": {
            "noncombat_rows": int(noncombat_rows),
            "best_sell_joker_count": int(best_sell),
            "orig_sell_joker_count": int(orig_sell),
            "orig_non_sell_rows": int(non_sell),
            "orig_non_sell_to_best_sell": int(induced),
            "best_sell_joker_share": round(sell_share, 6),
            "orig_non_sell_to_best_sell_share": round(induced_share, 6),
            "by_phase": {k: phase_counts[k] for k in sorted(phase_counts)},
        },
    }


def _extract_report_metric(
    report_path: Path | None,
    *,
    keys: tuple[str, ...],
    walk_substring: str,
    as_int: bool,
) -> dict[str, Any]:
    if report_path is None:
        return {"available": False, "source": None, "value": None}
    if not report_path.exists():
        return {
            "available": False,
            "source": _display_path(report_path),
            "value": None,
            "reason": "report_missing",
        }
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - malformed file is reported
        return {
            "available": False,
            "source": _display_path(report_path),
            "value": None,
            "reason": f"invalid_report:{type(exc).__name__}",
        }
    if not isinstance(report, dict):
        return {
            "available": False,
            "source": _display_path(report_path),
            "value": None,
            "reason": "report_not_object",
        }

    def _finite(value: Any) -> int | float | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return int(value) if as_int else float(value)
        return None

    for container_name in ("pool_metrics", "metrics"):
        container = report.get(container_name)
        if isinstance(container, dict):
            for key in keys:
                if key in container:
                    value = _finite(container.get(key))
                    if value is not None:
                        return {
                            "available": True,
                            "source": f"{_display_path(report_path)}:{container_name}.{key}",
                            "value": value,
                        }
    for key in keys:
        if key in report:
            value = _finite(report.get(key))
            if value is not None:
                return {
                    "available": True,
                    "source": f"{_display_path(report_path)}:{key}",
                    "value": value,
                }
    found: list[tuple[str, int | float]] = []

    def _walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else str(k)
                if walk_substring in str(k).lower():
                    fv = _finite(v)
                    if fv is not None:
                        found.append((p, fv))
                if isinstance(v, (dict, list)):
                    _walk(v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                if isinstance(v, (dict, list)):
                    _walk(v, f"{prefix}[{i}]")

    _walk(report)
    if found:
        return {
            "available": True,
            "source": f"{_display_path(report_path)}:{found[0][0]}",
            "value": found[0][1],
        }
    return {
        "available": False,
        "source": _display_path(report_path),
        "value": None,
        "reason": f"{walk_substring}_not_in_report",
    }


def _load_report_guard_overrides(report_path: Path | None) -> dict[str, Any]:
    return _extract_report_metric(
        report_path,
        keys=("pool_guard_overrides", "guard_overrides"),
        walk_substring="guard_overrides",
        as_int=True,
    )


def _load_report_rollout_worlds(report_path: Path | None) -> dict[str, Any]:
    return _extract_report_metric(
        report_path,
        keys=("pool_rollout_worlds",),
        walk_substring="rollout_worlds",
        as_int=False,
    )


def _extract_npz_guard_overrides(arrays: Mapping[str, Any]) -> dict[str, Any]:
    for key in ("pool_guard_overrides", "guard_overrides"):
        if key in arrays:
            arr = arrays[key]
            if getattr(arr, "size", 0) and getattr(arr.dtype, "kind", "") in "fiu":
                value = int(np.nansum(arr).item())
                return {"available": True, "source": f"npz:{key}", "value": value}
    return {"available": False, "source": None, "value": None}


def _extract_npz_rollout_worlds(arrays: Mapping[str, Any]) -> dict[str, Any]:
    if "pool_rollout_worlds" in arrays:
        arr = arrays["pool_rollout_worlds"]
        if getattr(arr, "size", 0) and getattr(arr.dtype, "kind", "") in "fiu":
            value = float(np.nansum(arr).item())
            if math.isfinite(value):
                return {
                    "available": True,
                    "source": "npz:pool_rollout_worlds",
                    "value": value,
                }
    return {"available": False, "source": None, "value": None}


def _load_review_report_with_reason(
    report_path: Path | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if report_path is None:
        return None, "report_not_provided"
    if not report_path.exists():
        return None, "report_missing"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"invalid_report:{type(exc).__name__}"
    if not isinstance(report, dict):
        return None, "report_not_object"
    return report, None


def _load_review_report_json(report_path: Path | None) -> dict[str, Any] | None:
    report, _reason = _load_review_report_with_reason(report_path)
    return report


def _balanced_extraction_truncation_check(
    report_path: Path | None,
    *,
    total_rows: int,
    thresholds: ExitDatasetAuditThresholds,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fail large-scale balanced-extraction reviews that were silently truncated."""
    check: dict[str, Any] = {
        "available": False,
        "source": _display_path(report_path) if report_path is not None else None,
        "balanced_extraction": False,
        "large_scale": False,
        "enforced": False,
        "passed": None,
        "reason": None,
        "review_seeds": None,
        "lost_seeds_total": None,
        "seeds_with_selected": None,
        "lost_seed_coverage": None,
        "scale_basis": 0,
        "total_rows": int(total_rows),
        "thresholds": {
            "min_lost_seed_coverage": float(thresholds.min_lost_seed_coverage),
            "min_balanced_total_rows": int(thresholds.min_balanced_total_rows),
            "balanced_scale_min_seeds": int(thresholds.balanced_scale_min_seeds),
        },
    }
    failures: list[dict[str, Any]] = []
    report, report_error = _load_review_report_with_reason(report_path)

    def _finite_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return int(value)
        return None

    config = report.get("config") if report is not None else None
    config = config if isinstance(config, Mapping) else {}
    balanced_raw = report.get("balanced_extraction") if report is not None else None
    balanced_stats = balanced_raw if isinstance(balanced_raw, Mapping) else None
    balanced_enabled = bool(
        config.get("balanced_extraction") is True or balanced_stats is not None
    )
    check["available"] = report is not None
    check["balanced_extraction"] = balanced_enabled
    check["review_seeds"] = _finite_int(config.get("num_seeds"))
    check["lost_seeds_total"] = (
        _finite_int(balanced_stats.get("lost_seeds_total"))
        if balanced_stats is not None
        else None
    )
    check["seeds_with_selected"] = (
        _finite_int(balanced_stats.get("seeds_with_selected"))
        if balanced_stats is not None
        else None
    )

    scale_candidates = [
        value
        for value in (
            check["review_seeds"],
            check["lost_seeds_total"],
            int(total_rows),
        )
        if value is not None and int(value) > 0
    ]
    scale_basis = max(scale_candidates) if scale_candidates else 0
    check["scale_basis"] = int(scale_basis)
    large_scale = scale_basis >= max(0, int(thresholds.balanced_scale_min_seeds))
    check["large_scale"] = bool(large_scale)
    if not large_scale:
        check["passed"] = True
        check["reason"] = report_error
        return check, failures

    check["enforced"] = True
    if report is None:
        check["passed"] = False
        check["reason"] = report_error or "report_unavailable"
        failures.append(
            _issue(
                "balanced_extraction_report_unavailable",
                "large-scale dataset cannot verify balanced-extraction truncation "
                f"coverage: review report {check['reason']} "
                f"(scale_basis={scale_basis}, total_rows={int(total_rows)})",
                {
                    "reason": check["reason"],
                    "scale_basis": int(scale_basis),
                    "total_rows": int(total_rows),
                    "source": check["source"],
                    "thresholds": dict(check["thresholds"]),
                },
            )
        )
        return check, failures
    if not balanced_enabled or balanced_stats is None:
        check["passed"] = False
        check["reason"] = "balanced_stats_unavailable"
        failures.append(
            _issue(
                "balanced_extraction_stats_unavailable",
                "large-scale review report lacks balanced_extraction statistics; "
                "truncation coverage cannot be verified "
                f"(scale_basis={scale_basis}, total_rows={int(total_rows)})",
                {
                    "scale_basis": int(scale_basis),
                    "total_rows": int(total_rows),
                    "source": check["source"],
                    "thresholds": dict(check["thresholds"]),
                },
            )
        )
        return check, failures

    lost_total = check["lost_seeds_total"]
    seeds_selected = check["seeds_with_selected"]
    coverage: float | None = None
    if lost_total == 0:
        coverage = 1.0
    elif lost_total is not None and lost_total > 0 and seeds_selected is not None:
        coverage = float(seeds_selected) / float(lost_total)
    elif balanced_stats is not None:
        pct = balanced_stats.get("covered_seed_pct")
        if (
            isinstance(pct, (int, float))
            and not isinstance(pct, bool)
            and math.isfinite(float(pct))
        ):
            coverage = float(pct) / 100.0
    check["lost_seed_coverage"] = (
        round(coverage, 6) if coverage is not None else None
    )
    if coverage is None:
        check["passed"] = False
        check["reason"] = "lost_seed_coverage_unavailable"
        failures.append(
            _issue(
                "balanced_extraction_stats_unavailable",
                "large-scale review balanced_extraction stats lack lost_seed_coverage "
                f"(lost_seeds_total={lost_total}, seeds_with_selected={seeds_selected})",
                {
                    "lost_seeds_total": lost_total,
                    "seeds_with_selected": seeds_selected,
                    "source": check["source"],
                },
            )
        )
        return check, failures

    passed = True
    min_coverage = float(thresholds.min_lost_seed_coverage)
    if coverage is not None and coverage < min_coverage:
        passed = False
        failures.append(
            _issue(
                "balanced_extraction_truncated_lost_seed_coverage",
                (
                    f"balanced review lost_seed_coverage={coverage:.4f} < "
                    f"{min_coverage:.4f} (seeds_with_selected={seeds_selected}, "
                    f"lost_seeds_total={lost_total})"
                ),
                {
                    "lost_seed_coverage": round(coverage, 6),
                    "min_lost_seed_coverage": min_coverage,
                    "seeds_with_selected": seeds_selected,
                    "lost_seeds_total": lost_total,
                    "review_seeds": check["review_seeds"],
                    "source": check["source"],
                },
            )
        )
    min_rows = max(0, int(thresholds.min_balanced_total_rows))
    if int(total_rows) < min_rows:
        passed = False
        failures.append(
            _issue(
                "balanced_extraction_truncated_total_rows",
                (
                    f"balanced review total_rows={int(total_rows)} < "
                    f"{min_rows} minimum"
                ),
                {
                    "total_rows": int(total_rows),
                    "min_balanced_total_rows": min_rows,
                    "review_seeds": check["review_seeds"],
                    "lost_seeds_total": lost_total,
                    "source": check["source"],
                },
            )
        )
    check["passed"] = passed
    return check, failures


def _load_npz_arrays(npz_path: Path) -> dict[str, Any]:
    if np is None:
        raise RuntimeError("numpy is required for audit_exit_dataset")
    try:
        with npz_path.open("rb") as fh:
            with np.load(fh, allow_pickle=False) as payload:
                return {key: payload[key] for key in payload.files}
    except Exception as exc:
        raise ValueError(
            f"failed to load NPZ dataset {_display_path(npz_path)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _load_jsonl_rows(jsonl_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                text = line.strip()
                if not text:
                    continue
                try:
                    row = json.loads(text)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"{_display_path(jsonl_path)}:{line_no}: invalid JSONL line: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ValueError(
                        f"{_display_path(jsonl_path)}:{line_no}: JSONL line must be a "
                        f"JSON object, got {type(row).__name__}"
                    )
                rows.append(row)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"failed to read JSONL dataset {_display_path(jsonl_path)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(
            f"failed to read JSONL dataset {_display_path(jsonl_path)}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return rows


def _entropy_bits(counts: Mapping[int, int]) -> float:
    total = sum(int(v) for v in counts.values())
    if total <= 0:
        return 0.0
    out = 0.0
    for v in counts.values():
        if v <= 0:
            continue
        p = float(v) / float(total)
        out -= p * math.log2(p)
    return float(out)


def _float_summary(values: Any) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "p50": round(float(np.median(arr)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "p99": round(float(np.percentile(arr, 99)), 6),
        "max": round(float(np.max(arr)), 6),
        "zero_frac": round(float(np.mean(arr == 0.0)), 6),
    }


def _issue(code: str, message: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if details:
        out["details"] = dict(details)
    return out


def _evaluate_guard_overrides(
    *,
    guard: Mapping[str, Any],
    rollout_worlds: Mapping[str, Any] | None,
    thresholds: ExitDatasetAuditThresholds,
    n_records: int,
    failures: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Judge guard overrides by rate when the rollout-world denominator exists.

    Legacy datasets without ``pool_rollout_worlds`` (or with a non-positive
    denominator) fall back to the legacy raw-count threshold so existing
    fixtures remain compatible without divide-by-zero.
    """
    guard_summary = dict(guard)
    if not guard.get("available"):
        warnings.append(
            _issue(
                "guard_overrides_unavailable",
                "guard_overrides metric not found in dataset or review report",
                {"source": guard.get("source")},
            )
        )
        return guard_summary
    value = int(guard["value"])
    max_rate = float(thresholds.max_guard_override_rate)
    max_count = int(thresholds.max_guard_overrides)
    worlds_val: float | None = None
    worlds_source: str | None = None
    if rollout_worlds is not None and rollout_worlds.get("available"):
        raw_worlds = rollout_worlds.get("value")
        if isinstance(raw_worlds, (int, float)) and not isinstance(raw_worlds, bool):
            candidate = float(raw_worlds)
            if math.isfinite(candidate):
                worlds_val = candidate
                worlds_source = rollout_worlds.get("source")
    guard_summary["value"] = value
    guard_summary["rollout_worlds"] = worlds_val
    guard_summary["denominator"] = worlds_val
    guard_summary["rollout_worlds_source"] = worlds_source
    guard_summary["max_guard_override_rate"] = max_rate
    guard_summary["max_guard_overrides"] = max_count
    guard_summary["thresholds"] = {
        "max_guard_override_rate": max_rate,
        "max_guard_overrides": max_count,
    }
    guard_summary["rate_per_record"] = (
        round(float(value) / float(n_records), 6) if n_records > 0 else 0.0
    )
    if worlds_val is not None and worlds_val > 0.0:
        rate = float(value) / worlds_val
        guard_summary["criterion"] = "rate"
        guard_summary["rate"] = round(rate, 8)
        guard_summary["threshold"] = max_rate
        guard_summary["passed"] = bool(rate <= max_rate)
        if rate > max_rate:
            failures.append(
                _issue(
                    "guard_overrides_exceeded",
                    f"guard_override_rate={rate:.6f} > allowed {max_rate} "
                    f"(guard_overrides={value}, rollout_worlds={worlds_val:.0f})",
                    {
                        "guard_overrides": value,
                        "rollout_worlds": worlds_val,
                        "rate": round(rate, 8),
                        "max_guard_override_rate": max_rate,
                        "source": guard.get("source"),
                        "rollout_worlds_source": worlds_source,
                        "criterion": "rate",
                    },
                )
            )
    else:
        guard_summary["criterion"] = "legacy_count"
        guard_summary["rate"] = None
        guard_summary["threshold"] = max_count
        guard_summary["denominator_available"] = False
        guard_summary["passed"] = bool(value <= max_count)
        if value > max_count:
            failures.append(
                _issue(
                    "guard_overrides_exceeded",
                    f"guard_overrides={value} > allowed {max_count} "
                    "(legacy raw-count fallback: pool_rollout_worlds missing or <=0)",
                    {
                        "guard_overrides": value,
                        "max_allowed": max_count,
                        "max_guard_override_rate": max_rate,
                        "rollout_worlds": worlds_val,
                        "source": guard.get("source"),
                        "criterion": "legacy_count",
                    },
                )
            )
        elif value > 0:
            warnings.append(
                _issue(
                    "guard_overrides_legacy_denominator_missing",
                    f"guard_overrides={value} checked with legacy raw-count "
                    f"threshold because pool_rollout_worlds is missing or <=0 "
                    f"(max_allowed={max_count})",
                    {
                        "guard_overrides": value,
                        "max_allowed": max_count,
                        "max_guard_override_rate": max_rate,
                        "rollout_worlds": worlds_val,
                    },
                )
            )
    return guard_summary


def _audit_r2_gate_npz(
    arrays: Mapping[str, Any],
    *,
    n: int,
    thresholds: ExitDatasetAuditThresholds,
    failures: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """R2 paired-gate / guard / multiplicity / EB / positive integrity checks."""
    out: dict[str, Any] = {"available": False}
    r2_markers = (
        "row_weight",
        "candidate_paired_delta_pwin",
        "positive_row",
        "eb_lambda",
        "paired_base_k",
    )
    present = any(k in arrays for k in r2_markers)
    if not present:
        return out
    out["available"] = True
    accepted_bool = np.zeros((n,), dtype=bool)
    if "is_accepted" in arrays and np.asarray(arrays["is_accepted"]).size == n:
        accepted_bool = np.asarray(arrays["is_accepted"], dtype=np.int64).reshape(-1) != 0
    elif "accepted" in arrays and np.asarray(arrays["accepted"]).size == n:
        accepted_bool = np.asarray(arrays["accepted"], dtype=np.int64).reshape(-1) != 0
    # --- guard override integrity ---
    guard_info: dict[str, Any] = {}
    if "accepted_init_guard_override" in arrays:
        aio = np.asarray(arrays["accepted_init_guard_override"], dtype=np.int64).reshape(-1)
        bad = int(np.sum(accepted_bool & (aio != 0)))
        guard_info["accepted_init_guard_override_nonzero"] = bad
        if bad:
            failures.append(
                _issue(
                    "accepted_candidate_init_guard_override",
                    f"{bad} accepted row(s) have nonzero accepted init_guard_override",
                    {"count": bad},
                )
            )
    if "best_init_guard_override" in arrays:
        bio = np.asarray(arrays["best_init_guard_override"], dtype=np.int64).reshape(-1)
        bad = int(np.sum(accepted_bool & (bio != 0)))
        guard_info["accepted_best_guard_override_nonzero"] = bad
        if bad:
            failures.append(
                _issue(
                    "accepted_best_init_guard_override",
                    f"{bad} accepted row(s) have nonzero best init_guard_override",
                    {"count": bad},
                )
            )
    if "orig_init_guard_override" in arrays:
        oio = np.asarray(arrays["orig_init_guard_override"], dtype=np.int64).reshape(-1)
        bad = int(np.sum(accepted_bool & (oio != 0)))
        guard_info["accepted_orig_guard_override_nonzero"] = bad
        if bad:
            failures.append(
                _issue(
                    "orig_guard_override_accepted",
                    f"{bad} accepted row(s) have original init_guard_override={1}",
                    {"count": bad},
                )
            )
    if "guard_override_total" in arrays and "guard_override_evaluated_worlds" in arrays:
        ov = np.asarray(arrays["guard_override_total"], dtype=np.float64).reshape(-1)
        ew = np.asarray(arrays["guard_override_evaluated_worlds"], dtype=np.float64).reshape(-1)
        total_ov = int(np.nansum(np.maximum(0.0, ov)))
        total_w = float(np.nansum(np.maximum(0.0, ew)))
        rate = float(total_ov) / total_w if total_w > 0.0 else 0.0
        guard_info.update(
            {
                "total_guard_overrides": total_ov,
                "evaluated_worlds": total_w,
                "rate": round(rate, 8),
            }
        )
        max_rate = float(thresholds.max_r2_guard_override_rate)
        if total_w > 0.0 and rate > max_rate + 1e-12:
            failures.append(
                _issue(
                    "r2_guard_override_rate_exceeded",
                    f"R2 per-world guard override rate {rate:.6f} > {max_rate} "
                    f"({total_ov}/{total_w:.0f})",
                    {
                        "total_guard_overrides": total_ov,
                        "evaluated_worlds": total_w,
                        "rate": round(rate, 8),
                        "max_rate": max_rate,
                    },
                )
            )
        elif total_w <= 0.0 and total_ov > 0:
            failures.append(
                _issue(
                    "r2_guard_override_denominator_missing",
                    "R2 guard_override_total > 0 with no evaluated-world denominator",
                    {"total_guard_overrides": total_ov},
                )
            )
    out["guard_overrides"] = guard_info
    # --- weights formula / EB telemetry ---
    if "row_weight" in arrays:
        rw = np.asarray(arrays["row_weight"], dtype=np.float64).reshape(-1)
        if rw.size != n:
            failures.append(
                _issue(
                    "row_weight_row_mismatch",
                    f"row_weight has {rw.size} rows, expected {n}",
                )
            )
        else:
            bad_rw = int(np.sum((~np.isfinite(rw)) | (rw < 0.0)))
            if bad_rw:
                failures.append(
                    _issue(
                        "row_weight_invalid",
                        f"{bad_rw} row_weight value(s) non-finite or negative",
                        {"count": bad_rw},
                    )
                )
            comp_keys = ("w_kind", "w_gate", "w_eb", "w_seed", "w_source")
            if all(k in arrays for k in comp_keys):
                comp = [np.asarray(arrays[k], dtype=np.float64).reshape(-1) for k in comp_keys]
                expected = np.ones((n,), dtype=np.float64)
                for arr in comp:
                    expected = expected * arr
                if "w_positive_cap" in arrays:
                    expected = expected * np.asarray(
                        arrays["w_positive_cap"], dtype=np.float64
                    ).reshape(-1)
                mismatch = np.abs(rw - expected) > (1.0e-4 + 1.0e-4 * np.abs(expected))
                cnt = int(np.sum(mismatch))
                if cnt:
                    failures.append(
                        _issue(
                            "row_weight_formula_mismatch",
                            f"{cnt} row_weight value(s) disagree with "
                            "w_kind*w_gate*w_eb*w_seed*w_source*w_positive_cap",
                            {"count": cnt},
                        )
                    )
            out["row_weight"] = _float_summary(rw)
    for key in ("eb_lambda", "eb_tau2", "eb_fold", "eb_tilde_delta"):
        if key not in arrays:
            failures.append(
                _issue(
                    "r2_eb_telemetry_missing",
                    f"R2 dataset missing required EB array {key!r}",
                    {"missing": key},
                )
            )
    eb_lambda = None
    if "eb_lambda" in arrays:
        eb_lambda = np.asarray(arrays["eb_lambda"], dtype=np.float64).reshape(-1)
        bad_lam = int(
            np.sum((~np.isfinite(eb_lambda)) | (eb_lambda < 0.0) | (eb_lambda > 1.0))
        )
        if bad_lam:
            failures.append(
                _issue(
                    "eb_lambda_invalid",
                    f"{bad_lam} eb_lambda value(s) outside [0,1] or non-finite",
                    {"count": bad_lam},
                )
            )
    if "eb_tau2" in arrays:
        eb_tau2 = np.asarray(arrays["eb_tau2"], dtype=np.float64).reshape(-1)
        bad_tau = int(np.sum((~np.isfinite(eb_tau2)) | (eb_tau2 < 0.0)))
        if bad_tau:
            failures.append(
                _issue(
                    "eb_tau2_invalid",
                    f"{bad_tau} eb_tau2 value(s) negative or non-finite",
                    {"count": bad_tau},
                )
            )
    if eb_lambda is not None and "row_weight" in arrays:
        rw = np.asarray(arrays["row_weight"], dtype=np.float64).reshape(-1)
        if rw.size == eb_lambda.size == n:
            zero_lam = eb_lambda <= 0.0
            nonzero_w = rw > 0.0
            bad = int(np.sum(zero_lam & nonzero_w))
            n_zero = int(np.sum(zero_lam))
            out["eb_tau_zero_rows"] = n_zero
            if n_zero:
                warnings.append(
                    _issue(
                        "eb_tau_zero_rows",
                        f"{n_zero} R2 row(s) have EB tau=0 (lambda=0)",
                        {"count": n_zero},
                    )
                )
            if bad:
                failures.append(
                    _issue(
                        "eb_tau_zero_nonzero_weight",
                        f"{bad} row(s) with EB tau=0/lambda=0 have nonzero weight",
                        {"count": bad},
                    )
                )
    # --- multiplicity telemetry ---
    cand_count = arrays.get("candidate_count")
    has_candidates = "candidate_paired_delta_pwin" in arrays
    mult_info: dict[str, Any] = {"has_candidate_arrays": bool(has_candidates)}
    if has_candidates:
        missing = [
            k
            for k in (
                "candidate_paired_delta_pwin",
                "candidate_paired_se_pwin",
                "candidate_tilde_delta_pwin",
                "candidate_eb_lambda",
                "candidate_init_guard_override",
                "candidate_fold_a_delta",
                "candidate_fold_b_delta",
                "candidate_lcb_fold_b",
                "candidate_confirmed",
                "candidate_p_holm",
            )
            if k not in arrays
        ]
        if missing:
            failures.append(
                _issue(
                    "r2_multiplicity_telemetry_missing",
                    "R2 candidate paired arrays present but telemetry keys missing: "
                    + ", ".join(missing),
                    {"missing": missing},
                )
            )
        if "candidate_p_holm" in arrays:
            ph = np.asarray(arrays["candidate_p_holm"], dtype=np.float64)
            cc = (
                np.asarray(cand_count, dtype=np.int64).reshape(-1)
                if cand_count is not None
                else None
            )
            if ph.ndim == 2 and (cc is None or cc.size == n):
                if cc is not None:
                    cols = np.arange(ph.shape[1])[None, :]
                    active = cols < np.maximum(0, cc)[:, None]
                    vals = ph[active]
                else:
                    vals = ph.reshape(-1)
                bad_ph = int(
                    np.sum((~np.isfinite(vals)) | (vals < 0.0) | (vals > 1.0))
                )
                mult_info["p_holm_count"] = int(vals.size)
                if bad_ph:
                    failures.append(
                        _issue(
                            "r2_multiplicity_values_invalid",
                            f"{bad_ph} active candidate p_holm value(s) invalid",
                            {"count": bad_ph},
                        )
                    )
        if "candidate_init_guard_override" in arrays:
            cig = np.asarray(arrays["candidate_init_guard_override"], dtype=np.int64)
            cc = (
                np.asarray(cand_count, dtype=np.int64).reshape(-1)
                if cand_count is not None
                else None
            )
            if cig.ndim == 2 and cc is not None and cc.size == n:
                cols = np.arange(cig.shape[1])[None, :]
                active = cols < np.maximum(0, cc)[:, None]
                mult_info["candidate_guard_override_active"] = int(
                    np.sum(cig[active] != 0)
                )
    else:
        if "gate_best_p_holm" not in arrays:
            failures.append(
                _issue(
                    "r2_multiplicity_telemetry_missing",
                    "R2 NPZ missing multiplicity telemetry (gate_best_p_holm)",
                )
            )
        else:
            p_holm_row = np.asarray(arrays["gate_best_p_holm"], dtype=np.float64).reshape(-1)
            bad = int(
                np.sum((~np.isfinite(p_holm_row)) | (p_holm_row < 0.0) | (p_holm_row > 1.0))
            )
            mult_info["row_p_holm_count"] = int(p_holm_row.size)
            if bad:
                failures.append(
                    _issue(
                        "r2_multiplicity_values_invalid",
                        f"{bad} row-level p_holm value(s) invalid",
                        {"count": bad},
                    )
                )
    out["multiplicity"] = mult_info
    # --- positive pool caps / support / seed provenance ---
    pos_info: dict[str, Any] = {"available": False}
    if "positive_row" in arrays:
        pos = np.asarray(arrays["positive_row"], dtype=np.int64).reshape(-1) != 0
        pos_info["available"] = True
        n_pos = int(pos.sum())
        pos_info["positive_rows"] = n_pos
        if n_pos:
            row_share = float(n_pos) / float(n) if n > 0 else 0.0
            pos_info["row_share"] = round(row_share, 8)
            if row_share > float(thresholds.max_positive_row_share) + 1e-12:
                failures.append(
                    _issue(
                        "positive_row_share_cap_exceeded",
                        f"positive row share {row_share:.6f} > "
                        f"{thresholds.max_positive_row_share}",
                        {"positive_rows": n_pos, "n_rows": int(n), "share": round(row_share, 8)},
                    )
                )
            if "row_weight" in arrays:
                rw = np.asarray(arrays["row_weight"], dtype=np.float64).reshape(-1)
                if rw.size == n:
                    total_w = float(np.sum(np.maximum(0.0, rw)))
                    pos_w = float(np.sum(np.maximum(0.0, rw[pos])))
                    wshare = pos_w / total_w if total_w > 0 else 0.0
                    pos_info["weight_share"] = round(wshare, 8)
                    if wshare > float(thresholds.max_positive_weight_share) + 1e-12:
                        failures.append(
                            _issue(
                                "positive_weight_share_cap_exceeded",
                                f"positive weight share {wshare:.6f} > "
                                f"{thresholds.max_positive_weight_share}",
                                {"share": round(wshare, 8), "positive_weight": pos_w, "total_weight": total_w},
                            )
                        )
            if "seed_ids" in arrays and np.asarray(arrays["seed_ids"]).size == n:
                seeds_arr = np.asarray(arrays["seed_ids"]).reshape(-1).astype(str)
                bad_pos_seeds = [
                    str(s) for s in seeds_arr[pos]
                    if (not _EXIT_SEED_RE.match(str(s)))
                    or any(m in str(s) for m in FORBIDDEN_SEED_MARKERS)
                ]
                pos_info["bad_seed_count"] = len(bad_pos_seeds)
                if bad_pos_seeds:
                    failures.append(
                        _issue(
                            "positive_seed_provenance_violation",
                            f"{len(bad_pos_seeds)} positive row seed id(s) are not valid EXIT_TRAIN",
                            {"bad_examples": bad_pos_seeds[:5]},
                        )
                    )
                strata_arr = (
                    np.asarray(arrays["pivot_stratum"]).reshape(-1).astype(str)
                    if "pivot_stratum" in arrays and np.asarray(arrays["pivot_stratum"]).size == n
                    else np.full((n,), "other", dtype=object)
                )
                at_arr = (
                    np.asarray(arrays["orig_action_type"], dtype=np.int64).reshape(-1)
                    if "orig_action_type" in arrays and np.asarray(arrays["orig_action_type"]).size == n
                    else np.zeros((n,), dtype=np.int64)
                )
                kind_arr = (
                    np.asarray(arrays["positive_kind"]).reshape(-1).astype(str)
                    if "positive_kind" in arrays and np.asarray(arrays["positive_kind"]).size == n
                    else np.full((n,), "", dtype=object)
                )
                clusters: dict[tuple[str, int], dict[str, Any]] = {}
                for i in np.flatnonzero(pos).tolist():
                    ck = (str(strata_arr[i]), int(at_arr[i]))
                    info = clusters.setdefault(
                        ck, {"visits": 0, "seeds": set(), "confirmed_seeds": set()}
                    )
                    info["visits"] += 1
                    info["seeds"].add(str(seeds_arr[i]))
                    if accepted_bool[i] and str(kind_arr[i]) != "discarded":
                        info["confirmed_seeds"].add(str(seeds_arr[i]))
                support_rows = []
                for ck, info in sorted(clusters.items()):
                    visits = int(info["visits"])
                    n_seeds = len(info["seeds"])
                    n_conf = len(info["confirmed_seeds"])
                    support_rows.append(
                        {
                            "cluster": f"{ck[0]}|action_{ck[1]}",
                            "visit_count": visits,
                            "distinct_seed_support": n_seeds,
                            "confirmed_seed_support": n_conf,
                        }
                    )
                    if visits < int(thresholds.positive_min_cluster_visit):
                        failures.append(
                            _issue(
                                "positive_cluster_visit_insufficient",
                                f"positive cluster {ck} visit_count={visits} < "
                                f"{thresholds.positive_min_cluster_visit}",
                                {"cluster": f"{ck[0]}|action_{ck[1]}", "visit_count": visits},
                            )
                        )
                    if n_seeds < int(thresholds.positive_min_distinct_seed_support):
                        failures.append(
                            _issue(
                                "positive_seed_support_insufficient",
                                f"positive cluster {ck} distinct_seed_support={n_seeds} < "
                                f"{thresholds.positive_min_distinct_seed_support}",
                                {"cluster": f"{ck[0]}|action_{ck[1]}", "distinct_seed_support": n_seeds},
                            )
                        )
                    if n_conf < int(thresholds.positive_min_confirmed_seed_support):
                        failures.append(
                            _issue(
                                "positive_confirmed_support_insufficient",
                                f"positive cluster {ck} confirmed_seed_support={n_conf} < "
                                f"{thresholds.positive_min_confirmed_seed_support}",
                                {"cluster": f"{ck[0]}|action_{ck[1]}", "confirmed_seed_support": n_conf},
                            )
                        )
                pos_info["clusters"] = support_rows
    out["positive"] = pos_info
    # --- action-agnostic concentration telemetry (diagnostic, no action gate) ---
    if "best_action_type" in arrays and np.asarray(arrays["best_action_type"]).size == n:
        best_at = np.asarray(arrays["best_action_type"], dtype=np.int64).reshape(-1)
        counts: dict[int, int] = {}
        for a in best_at.tolist():
            counts[int(a)] = counts.get(int(a), 0) + 1
        top = max(counts, key=lambda k: (counts[k], k)) if counts else None
        out["action_agnostic"] = {
            "top_best_action": top,
            "top_best_action_name": _action_name(int(top)) if top is not None else None,
            "top_best_action_share": (
                round(float(counts[top]) / float(n), 6) if top is not None and n else 0.0
            ),
            "by_action_counts": {str(k): v for k, v in sorted(counts.items())},
            "no_category_gate": True,
        }
    return out


def _audit_r2_gate_jsonl(
    rows: Sequence[Mapping[str, Any]],
    *,
    n: int,
    thresholds: ExitDatasetAuditThresholds,
    failures: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False}
    present = any(
        isinstance(r, Mapping)
        and any(
            k in r
            for k in (
                "row_weight",
                "paired_gate",
                "eb",
                "positive",
                "guard_overrides",
            )
        )
        for r in rows
    )
    if not present:
        return out
    out["available"] = True
    r2_rows = [
        r
        for r in rows
        if isinstance(r, Mapping)
        and any(k in r for k in ("paired_gate", "eb", "row_weight", "positive"))
    ]
    out["r2_rows"] = int(len(r2_rows))
    accepted_flags = [
        bool(r.get("is_accepted", r.get("accepted", False)))
        for r in r2_rows
    ]
    # guard override integrity
    guard_bad_accepted = 0
    guard_bad_orig = 0
    total_ov = 0.0
    total_worlds = 0.0
    missing_guard = 0
    weights: list[float] = []
    weight_formula_bad = 0
    eb_bad = 0
    eb_zero_nonzero_w = 0
    positive_rows = 0
    pos_weight = 0.0
    total_weight = 0.0
    cluster_map: dict[tuple[str, int], dict[str, Any]] = {}
    bad_pos_seeds = 0
    multiplicity_missing = 0
    for r, acc in zip(r2_rows, accepted_flags, strict=True):
        g = r.get("guard_overrides")
        if isinstance(g, Mapping):
            if acc and (
                int(g.get("accepted_guard_override", 0) or 0) != 0
                or int(g.get("accepted_init_guard_override", 0) or 0) != 0
                or int(g.get("init_guard_override", 0) or 0) != 0
            ):
                guard_bad_accepted += 1
            if acc and int(g.get("orig_guard_override", 0) or 0) != 0:
                guard_bad_orig += 1
            total_ov += float(g.get("total_guard_overrides", 0) or 0)
            total_worlds += float(g.get("evaluated_worlds", 0) or 0)
        else:
            missing_guard += 1
        eb = r.get("eb")
        lam = None
        if isinstance(eb, Mapping):
            try:
                lam = float(eb.get("lambda"))
                tau2 = float(eb.get("tau2"))
                if not (math.isfinite(lam) and 0.0 <= lam <= 1.0 and math.isfinite(tau2) and tau2 >= 0.0):
                    eb_bad += 1
            except (TypeError, ValueError):
                eb_bad += 1
        else:
            eb_bad += 1
        rw_raw = r.get("row_weight")
        rw = float(rw_raw) if isinstance(rw_raw, (int, float)) and not isinstance(rw_raw, bool) and math.isfinite(float(rw_raw)) else 0.0
        weights.append(rw)
        total_weight += max(0.0, rw)
        wc = r.get("weight_components")
        if isinstance(wc, Mapping):
            expected = 1.0
            for k in ("w_kind", "w_gate", "w_eb", "w_seed", "w_source", "w_positive_cap"):
                try:
                    expected *= float(wc.get(k, 1.0))
                except (TypeError, ValueError):
                    expected = float("nan")
            if not (math.isfinite(expected) and abs(expected - rw) <= 1e-4 + 1e-4 * abs(expected)):
                weight_formula_bad += 1
        if lam is not None and lam <= 0.0 and rw > 0.0:
            eb_zero_nonzero_w += 1
        pg = r.get("paired_gate")
        if isinstance(pg, Mapping):
            mult = pg.get("multiplicity")
            if not isinstance(mult, Mapping) or "method" not in mult:
                multiplicity_missing += 1
        elif isinstance(r.get("gate_mode"), str):
            multiplicity_missing += 1
        else:
            # R2 row without paired_gate metadata (e.g. positive confirmed?) still
            # requires multiplicity telemetry.
            if "eb" in r or "row_weight" in r:
                multiplicity_missing += 1
        if bool(r.get("positive", False)):
            positive_rows += 1
            pos_weight += max(0.0, rw)
            seed = str(r.get("seed_id", ""))
            if (not _EXIT_SEED_RE.match(seed)) or any(m in seed for m in FORBIDDEN_SEED_MARKERS):
                bad_pos_seeds += 1
            prov = r.get("positive_provenance") or {}
            prov = prov if isinstance(prov, Mapping) else {}
            stratum = str(prov.get("stratum", r.get("pivot_stratum", "other")))
            orig = r.get("orig_action") or {}
            at = int(orig.get("action_type", 0)) if isinstance(orig, Mapping) else 0
            ck = (stratum, at)
            info = cluster_map.setdefault(
                ck, {"visits": 0, "seeds": set(), "confirmed_seeds": set()}
            )
            info["visits"] += 1
            info["seeds"].add(seed)
            if acc:
                info["confirmed_seeds"].add(seed)
    if guard_bad_accepted:
        failures.append(
            _issue(
                "accepted_candidate_init_guard_override",
                f"{guard_bad_accepted} accepted JSONL row(s) have nonzero accepted init_guard_override",
                {"count": guard_bad_accepted},
            )
        )
    if guard_bad_orig:
        failures.append(
            _issue(
                "orig_guard_override_accepted",
                f"{guard_bad_orig} accepted JSONL row(s) have original guard override",
                {"count": guard_bad_orig},
            )
        )
    if missing_guard:
        warnings.append(
            _issue(
                "r2_guard_telemetry_missing",
                f"{missing_guard} R2 JSONL row(s) lack guard_overrides metadata",
                {"count": missing_guard},
            )
        )
    if weight_formula_bad:
        failures.append(
            _issue(
                "row_weight_formula_mismatch",
                f"{weight_formula_bad} JSONL row_weight value(s) disagree with components",
                {"count": weight_formula_bad},
            )
        )
    if eb_bad:
        failures.append(
            _issue(
                "r2_eb_telemetry_missing",
                f"{eb_bad} R2 JSONL row(s) have missing/invalid EB telemetry",
                {"count": eb_bad},
            )
        )
    if eb_zero_nonzero_w:
        failures.append(
            _issue(
                "eb_tau_zero_nonzero_weight",
                f"{eb_zero_nonzero_w} JSONL row(s) with EB tau=0 have nonzero weight",
                {"count": eb_zero_nonzero_w},
            )
        )
    if multiplicity_missing:
        failures.append(
            _issue(
                "r2_multiplicity_telemetry_missing",
                f"{multiplicity_missing} R2 JSONL row(s) lack multiplicity telemetry",
                {"count": multiplicity_missing},
            )
        )
    rate = total_ov / total_worlds if total_worlds > 0 else 0.0
    if total_worlds > 0 and rate > float(thresholds.max_r2_guard_override_rate) + 1e-12:
        failures.append(
            _issue(
                "r2_guard_override_rate_exceeded",
                f"R2 JSONL guard override rate {rate:.6f} > {thresholds.max_r2_guard_override_rate}",
                {"total_guard_overrides": total_ov, "evaluated_worlds": total_worlds, "rate": round(rate, 8)},
            )
        )
    out["guard_overrides"] = {
        "total_guard_overrides": total_ov,
        "evaluated_worlds": total_worlds,
        "rate": round(rate, 8),
    }
    out["row_weight"] = _float_summary(weights)
    pos_info: dict[str, Any] = {"available": bool(positive_rows)}
    if positive_rows:
        row_share = float(positive_rows) / float(len(r2_rows)) if r2_rows else 0.0
        wshare = pos_weight / total_weight if total_weight > 0 else 0.0
        pos_info.update(
            {
                "positive_rows": positive_rows,
                "row_share": round(row_share, 8),
                "weight_share": round(wshare, 8),
                "bad_seed_count": bad_pos_seeds,
            }
        )
        if row_share > float(thresholds.max_positive_row_share) + 1e-12:
            failures.append(
                _issue(
                    "positive_row_share_cap_exceeded",
                    f"positive row share {row_share:.6f} > {thresholds.max_positive_row_share}",
                    {"positive_rows": positive_rows, "rows": len(r2_rows), "share": round(row_share, 8)},
                )
            )
        if wshare > float(thresholds.max_positive_weight_share) + 1e-12:
            failures.append(
                _issue(
                    "positive_weight_share_cap_exceeded",
                    f"positive weight share {wshare:.6f} > {thresholds.max_positive_weight_share}",
                    {"share": round(wshare, 8)},
                )
            )
        if bad_pos_seeds:
            failures.append(
                _issue(
                    "positive_seed_provenance_violation",
                    f"{bad_pos_seeds} positive JSONL row(s) use invalid seed provenance",
                    {"count": bad_pos_seeds},
                )
            )
        support_rows = []
        for ck, info in sorted(cluster_map.items()):
            visits = int(info["visits"])
            n_seeds = len(info["seeds"])
            n_conf = len(info["confirmed_seeds"])
            support_rows.append(
                {
                    "cluster": f"{ck[0]}|action_{ck[1]}",
                    "visit_count": visits,
                    "distinct_seed_support": n_seeds,
                    "confirmed_seed_support": n_conf,
                }
            )
            if visits < int(thresholds.positive_min_cluster_visit):
                failures.append(
                    _issue(
                        "positive_cluster_visit_insufficient",
                        f"positive cluster {ck} visit_count={visits} < {thresholds.positive_min_cluster_visit}",
                        {"cluster": f"{ck[0]}|action_{ck[1]}", "visit_count": visits},
                    )
                )
            if n_seeds < int(thresholds.positive_min_distinct_seed_support):
                failures.append(
                    _issue(
                        "positive_seed_support_insufficient",
                        f"positive cluster {ck} distinct_seed_support={n_seeds} < {thresholds.positive_min_distinct_seed_support}",
                        {"cluster": f"{ck[0]}|action_{ck[1]}", "distinct_seed_support": n_seeds},
                    )
                )
            if n_conf < int(thresholds.positive_min_confirmed_seed_support):
                failures.append(
                    _issue(
                        "positive_confirmed_support_insufficient",
                        f"positive cluster {ck} confirmed_seed_support={n_conf} < {thresholds.positive_min_confirmed_seed_support}",
                        {"cluster": f"{ck[0]}|action_{ck[1]}", "confirmed_seed_support": n_conf},
                    )
                )
        pos_info["clusters"] = support_rows
    out["positive"] = pos_info
    return out


def _summarize_noncombat_ante(
    categories: Sequence[str] | Any,
    ante_values: Sequence[int] | Any | None,
    *,
    source: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Non-combat category Ante 1-2 vs 3-5+ distribution + early-only warning."""
    out: dict[str, Any] = {
        "available": False,
        "source": source,
        "categories": {},
        "warning_rule": (
            "NONCOMBAT_EARLY_ANTE_ONLY when shop_decision or shop_skip has "
            "known Ante rows and Ante 3-5+ share is 0%"
        ),
    }
    warnings: list[dict[str, Any]] = []
    if ante_values is None:
        return out, warnings
    cats = [str(c) for c in list(categories)]
    antes = [int(a) for a in list(ante_values)]
    if len(cats) != len(antes):
        return out, warnings
    valid_total = sum(1 for a in antes if a >= 1)
    if valid_total <= 0:
        return out, warnings
    out["available"] = True
    for cat in NONCOMBAT_ANTE_CATEGORIES:
        rows = [(c, a) for c, a in zip(cats, antes, strict=True) if c == cat]
        known = [a for _, a in rows if a >= 1]
        buckets = {label: 0 for label in ANTE_BUCKET_LABELS}
        for ante in known:
            b = min(5, max(1, int(ante)))
            buckets[ANTE_BUCKET_LABELS[b - 1]] += 1
        n_known = len(known)
        ante12 = buckets["ante_1"] + buckets["ante_2"]
        ante35 = buckets["ante_3"] + buckets["ante_4"] + buckets["ante_5plus"]
        stats = {
            "count": int(len(rows)),
            "ante_known": int(n_known),
            "ante_1_2": int(ante12),
            "ante_3_5plus": int(ante35),
            "share_ante_1_2": (
                round(float(ante12) / float(n_known), 6) if n_known else None
            ),
            "share_ante_3_5plus": (
                round(float(ante35) / float(n_known), 6) if n_known else None
            ),
            "ante_3_plus_share": (
                round(float(ante35) / float(n_known), 6) if n_known else None
            ),
            "buckets": buckets,
        }
        out["categories"][cat] = stats
        if cat in ("shop_decision", "shop_skip") and n_known > 0 and ante35 == 0:
            warnings.append(
                _issue(
                    "NONCOMBAT_EARLY_ANTE_ONLY",
                    f"{cat} has {n_known} known-Ante rows but 0.0% at "
                    "Ante 3-5+ (all Ante 1-2)",
                    {
                        "category": cat,
                        "ante_known": int(n_known),
                        "ante_1_2": int(ante12),
                        "ante_3_5plus": 0,
                        "buckets": buckets,
                    },
                )
            )
    return out, warnings


def _noncombat_ante_npz(
    arrays: Mapping[str, Any], categories: Any, n: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    source = None
    values: Any | None = None
    if "ante" in arrays:
        arr = np.asarray(arrays["ante"], dtype=np.float64).reshape(-1)
        if arr.size == n:
            clean = np.where(np.isfinite(arr), np.rint(arr).astype(np.int64), 0)
            if int(np.sum(clean >= 1)) > 0:
                values = clean
                source = "ante"
    if values is None and "global_obs" in arrays:
        go = np.asarray(arrays["global_obs"], dtype=np.float64)
        if go.ndim == 2 and go.shape[0] == n and go.shape[1] > 6:
            raw = go[:, 6]
            clean = np.where(
                np.isfinite(raw), np.rint(raw * 8.0).astype(np.int64), 0
            )
            if int(np.sum(clean >= 1)) > 0:
                values = clean
                source = "global_obs[6]"
    if values is None:
        return _summarize_noncombat_ante(categories, None, source=None)
    return _summarize_noncombat_ante(categories, values.tolist(), source=source)


def _noncombat_ante_jsonl(
    rows: Sequence[Mapping[str, Any]], categories: Sequence[str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    values: list[int | None] = []
    source = None
    for row in rows:
        ante_v: int | None = None
        raw_ante = row.get("ante")
        if (
            isinstance(raw_ante, (int, float))
            and not isinstance(raw_ante, bool)
            and math.isfinite(float(raw_ante))
            and float(raw_ante) >= 1.0
        ):
            ante_v = int(round(float(raw_ante)))
            source = "row.ante"
        if ante_v is None:
            public = row.get("public_obs")
            if isinstance(public, Mapping):
                b64 = public.get("global_b64")
                if isinstance(b64, str) and b64 and np is not None:
                    try:
                        import base64

                        arr = np.frombuffer(
                            base64.b64decode(b64), dtype=np.float32
                        ).reshape(-1)
                        if arr.size > 6 and math.isfinite(float(arr[6])):
                            val = int(round(float(arr[6]) * 8.0))
                            if val >= 1:
                                ante_v = val
                                source = "public_obs.global_b64[6]"
                    except Exception:
                        ante_v = None
        values.append(ante_v)
    if not any(v is not None for v in values):
        return _summarize_noncombat_ante(categories, None, source=None)
    # Rows with unknown ante are represented as 0 so only known rows count.
    return _summarize_noncombat_ante(
        categories,
        [0 if v is None else int(v) for v in values],
        source=source,
    )


def _teacher_gap_template() -> dict[str, Any]:
    return {
        "available": False,
        "source": None,
        "accepted_samples": 0,
        "mean_pwin_gain": None,
        "median_pwin_gain": None,
        "non_top1_override_rate": None,
        "override_samples": 0,
        "combat_accepted_samples": 0,
        "accepted_clear_rate_samples": 0,
        "clear_rate_lift": None,
        "clear_rate_scope": "all_phases_actions",
        "tie_score_ratio_samples": 0,
        "tie_score_ratio_lift": None,
        "thresholds": None,
    }


def _summarize_mean_median(values: list[float]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return round(float(arr.mean()), 6), round(float(np.median(arr)), 6)


def _teacher_gap_warnings(
    gap: Mapping[str, Any], thresholds: ExitDatasetAuditThresholds
) -> list[dict[str, Any]]:
    if not bool(gap.get("available")):
        return []
    samples = int(gap.get("accepted_samples", 0) or 0)
    if samples < max(1, int(thresholds.min_teacher_gap_samples)):
        return []
    mean_gain = gap.get("mean_pwin_gain")
    override_rate = gap.get("non_top1_override_rate")
    low_reasons: list[str] = []
    if mean_gain is not None and float(mean_gain) < float(
        thresholds.min_mean_pwin_gain_warn
    ):
        low_reasons.append(
            f"mean_pwin_gain={float(mean_gain):.6f} < "
            f"{float(thresholds.min_mean_pwin_gain_warn):.6f}"
        )
    if override_rate is not None and float(override_rate) < float(
        thresholds.min_non_top1_override_rate_warn
    ):
        low_reasons.append(
            f"non_top1_override_rate={float(override_rate):.6f} < "
            f"{float(thresholds.min_non_top1_override_rate_warn):.6f}"
        )
    if not low_reasons:
        return []
    return [
        _issue(
            "TEACHER_GAP_LOW",
            "Teacher-Student gap is abnormally low (search engine saturation): "
            + "; ".join(low_reasons),
            {
                "accepted_samples": samples,
                "mean_pwin_gain": mean_gain,
                "non_top1_override_rate": override_rate,
                "min_mean_pwin_gain_warn": float(
                    thresholds.min_mean_pwin_gain_warn
                ),
                "min_non_top1_override_rate_warn": float(
                    thresholds.min_non_top1_override_rate_warn
                ),
            },
        )
    ]


def _compute_teacher_student_gap_npz(
    arrays: Mapping[str, Any],
    thresholds: ExitDatasetAuditThresholds,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Teacher-Student Gap metrics from NPZ candidate/row arrays.

    Definitions:
      * mean/median_pwin_gain (accepted): teacher best_mean_pwin minus
        student orig_mean_pwin.
      * non_top1_override_rate (accepted): teacher best action tuple differs
        from the student top-1 candidate (argmax candidate_prior_logp over
        active valid candidates). Action tuple fields are (action_type,
        entity_slot, card_mask, target_mask) when present, else action_type.
      * clear_rate_lift (combat accepted): candidate_clear_rate[best] -
        candidate_clear_rate[orig].
      * tie_score_ratio_lift (combat p_win=0 tie rows): best minus original
        candidate_final_score_ratio among rows whose active candidate p_win
        spread is below teacher_gap_tie_pwin_eps with max p_win <= 0.
    """
    out = _teacher_gap_template()
    out["source"] = "npz"
    out["thresholds"] = {
        "min_teacher_gap_samples": int(thresholds.min_teacher_gap_samples),
        "min_mean_pwin_gain_warn": float(thresholds.min_mean_pwin_gain_warn),
        "min_non_top1_override_rate_warn": float(
            thresholds.min_non_top1_override_rate_warn
        ),
        "tie_pwin_eps": float(thresholds.teacher_gap_tie_pwin_eps),
    }
    if "candidate_mean_pwin" not in arrays or "candidate_prior_logp" not in arrays:
        return out, []
    mean_pwin = np.asarray(arrays["candidate_mean_pwin"], dtype=np.float64)
    prior = np.asarray(arrays["candidate_prior_logp"], dtype=np.float64)
    if mean_pwin.ndim != 2 or prior.ndim != 2 or mean_pwin.shape != prior.shape:
        return out, []
    n, m = int(mean_pwin.shape[0]), int(mean_pwin.shape[1])
    if n <= 0 or m <= 0:
        return out, []
    out["available"] = True
    if "candidate_action_types" in arrays:
        action_types = np.asarray(arrays["candidate_action_types"], dtype=np.int64)
        if action_types.shape != mean_pwin.shape:
            action_types = np.zeros_like(mean_pwin, dtype=np.int64)
    else:
        action_types = np.zeros_like(mean_pwin, dtype=np.int64)
    valid = (
        np.asarray(arrays["candidate_valid_mask"], dtype=np.int64) > 0
        if "candidate_valid_mask" in arrays
        and np.asarray(arrays["candidate_valid_mask"]).shape == mean_pwin.shape
        else np.ones(mean_pwin.shape, dtype=bool)
    )
    if "candidate_count" in arrays:
        cc = np.asarray(arrays["candidate_count"], dtype=np.int64).reshape(-1)
        if cc.size == n:
            cols = np.arange(m, dtype=np.int64)[None, :]
            valid = valid & (cols < np.maximum(0, cc)[:, None])
    row_idx = np.arange(n)

    optional_pairs = (
        ("candidate_entity_slots", "orig_entity_slot", "best_entity_slot"),
        ("candidate_card_masks", "orig_card_mask", "best_card_mask"),
        ("candidate_target_masks", "orig_target_mask", "best_target_mask"),
    )
    present_optional: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for cand_key, orig_key, best_key in optional_pairs:
        if (
            cand_key in arrays
            and np.asarray(arrays[cand_key]).shape == mean_pwin.shape
            and orig_key in arrays
            and best_key in arrays
        ):
            present_optional.append(
                (
                    np.asarray(arrays[cand_key], dtype=np.int64),
                    np.asarray(arrays[orig_key], dtype=np.int64).reshape(-1),
                    np.asarray(arrays[best_key], dtype=np.int64).reshape(-1),
                )
            )

    orig_at = (
        np.asarray(arrays["orig_action_type"], dtype=np.int64).reshape(-1)
        if "orig_action_type" in arrays and np.asarray(arrays["orig_action_type"]).size == n
        else None
    )
    best_at = (
        np.asarray(arrays["best_action_type"], dtype=np.int64).reshape(-1)
        if "best_action_type" in arrays and np.asarray(arrays["best_action_type"]).size == n
        else None
    )
    if orig_at is not None:
        orig_match = valid & (action_types == orig_at[:, None])
        for cand_arr, orig_arr, _best_arr in present_optional:
            orig_match &= cand_arr == orig_arr[:, None]
        has_orig_match = orig_match.any(axis=1)
        orig_idx = np.where(has_orig_match, np.argmax(orig_match, axis=1), 0)
    else:
        orig_idx = np.zeros(n, dtype=np.int64)
    if best_at is not None:
        best_match = valid & (action_types == best_at[:, None])
        for cand_arr, _orig_arr, best_arr in present_optional:
            best_match &= cand_arr == best_arr[:, None]
        has_best_match = best_match.any(axis=1)
        best_mean_row = (
            np.asarray(arrays["best_mean_pwin"], dtype=np.float64).reshape(-1)
            if "best_mean_pwin" in arrays and np.asarray(arrays["best_mean_pwin"]).size == n
            else None
        )
        if best_mean_row is not None:
            diff = np.where(
                best_match,
                np.abs(mean_pwin - best_mean_row[:, None]),
                np.inf,
            )
            matched_idx = np.argmin(diff, axis=1)
        else:
            matched_idx = np.argmax(best_match, axis=1)
    else:
        has_best_match = np.zeros(n, dtype=bool)
        matched_idx = np.zeros(n, dtype=np.int64)
    has_valid_row = valid.any(axis=1)
    fallback_best_idx = np.argmax(
        np.where(valid & np.isfinite(mean_pwin), mean_pwin, -np.inf), axis=1
    )
    best_idx = np.where(
        has_best_match,
        matched_idx,
        np.where(has_valid_row, fallback_best_idx, 0),
    )
    has_best = has_best_match | has_valid_row

    if "is_accepted" in arrays and np.asarray(arrays["is_accepted"]).size == n:
        accepted_mask = np.asarray(arrays["is_accepted"], dtype=np.int64).reshape(-1) != 0
    elif "accepted" in arrays and np.asarray(arrays["accepted"]).size == n:
        accepted_mask = np.asarray(arrays["accepted"], dtype=np.int64).reshape(-1) != 0
    else:
        accepted_mask = np.zeros(n, dtype=bool)

    # 1) mean/median p_win gain on accepted rows.
    orig_p = (
        np.asarray(arrays["orig_mean_pwin"], dtype=np.float64).reshape(-1)
        if "orig_mean_pwin" in arrays and np.asarray(arrays["orig_mean_pwin"]).size == n
        else mean_pwin[row_idx, orig_idx]
    )
    best_p = (
        np.asarray(arrays["best_mean_pwin"], dtype=np.float64).reshape(-1)
        if "best_mean_pwin" in arrays and np.asarray(arrays["best_mean_pwin"]).size == n
        else mean_pwin[row_idx, best_idx]
    )
    gain_mask = accepted_mask & has_best & np.isfinite(orig_p) & np.isfinite(best_p)
    gains = (best_p - orig_p)[gain_mask]
    mean_gain, median_gain = _summarize_mean_median(gains.tolist())
    out["accepted_samples"] = int(gains.size)
    out["mean_pwin_gain"] = mean_gain
    out["median_pwin_gain"] = median_gain

    # 2) non-top1 override rate on accepted rows.
    legal_prior = valid & np.isfinite(prior)
    has_top1 = legal_prior.any(axis=1)
    top1_idx = np.argmax(
        np.where(legal_prior, prior, -np.inf), axis=1
    )
    override_mask = accepted_mask & has_best & has_top1
    override_rows = override_mask.copy()
    best_at_row = action_types[row_idx, best_idx]
    top1_at_row = action_types[row_idx, top1_idx]
    override = best_at_row != top1_at_row
    for cand_arr, _orig_arr, _best_arr in present_optional:
        override |= cand_arr[row_idx, best_idx] != cand_arr[row_idx, top1_idx]
    override &= override_mask
    override_samples = int(override_mask.sum())
    out["override_samples"] = override_samples
    out["non_top1_override_rate"] = (
        round(float(override.sum()) / float(override_samples), 6)
        if override_samples
        else None
    )

    categories = (
        np.asarray(arrays["categories"]).reshape(-1).astype(str)
        if "categories" in arrays and np.asarray(arrays["categories"]).size == n
        else np.zeros((n,), dtype=str)
    )
    combat = np.isin(categories, np.asarray(sorted(COMBAT_CATEGORIES), dtype=str))

    # 3) clear_rate_lift on all accepted rows (R2: remove combat-only limit).
    if "candidate_clear_rate" in arrays and np.asarray(arrays["candidate_clear_rate"]).shape == mean_pwin.shape:
        clear_rate = np.asarray(arrays["candidate_clear_rate"], dtype=np.float64)
        clear_best = clear_rate[row_idx, best_idx]
        clear_orig = clear_rate[row_idx, orig_idx]
        clear_mask = (
            accepted_mask
            & has_best
            & np.isfinite(clear_best)
            & np.isfinite(clear_orig)
        )
        clear_lifts = (clear_best - clear_orig)[clear_mask]
        out["accepted_clear_rate_samples"] = int(clear_lifts.size)
        # Deprecated legacy key kept for schema compatibility (now all-phase).
        out["combat_accepted_samples"] = int(clear_lifts.size)
        out["clear_rate_lift"] = (
            round(float(clear_lifts.mean()), 6) if clear_lifts.size else None
        )

    # 4) tie_score_ratio_lift on all-phase p_win=0 tie rows.
    if (
        "candidate_final_score_ratio" in arrays
        and np.asarray(arrays["candidate_final_score_ratio"]).shape == mean_pwin.shape
    ):
        final_ratio = np.asarray(
            arrays["candidate_final_score_ratio"], dtype=np.float64
        )
        max_p = np.where(valid & np.isfinite(mean_pwin), mean_pwin, -np.inf).max(axis=1)
        min_p = np.where(valid & np.isfinite(mean_pwin), mean_pwin, np.inf).min(axis=1)
        tie_zero = (
            has_best
            & has_valid_row
            & (max_p <= 1.0e-9)
            & ((max_p - min_p) < float(thresholds.teacher_gap_tie_pwin_eps))
        )
        ratio_best = final_ratio[row_idx, best_idx]
        ratio_orig = final_ratio[row_idx, orig_idx]
        tie_mask = tie_zero & np.isfinite(ratio_best) & np.isfinite(ratio_orig)
        tie_lifts = (ratio_best - ratio_orig)[tie_mask]
        out["tie_score_ratio_samples"] = int(tie_lifts.size)
        out["tie_score_ratio_lift"] = (
            round(float(tie_lifts.mean()), 6) if tie_lifts.size else None
        )

    warnings = _teacher_gap_warnings(out, thresholds)
    return out, warnings


def _action_tuple_from_dict(action: Any) -> tuple[int, int, int, int]:
    if not isinstance(action, Mapping):
        return (0, 0, 0, 0)
    return (
        int(action.get("action_type", 0) or 0),
        int(action.get("entity_slot", 0) or 0),
        int(action.get("card_mask", 0) or 0),
        int(action.get("target_mask", 0) or 0),
    )


def _compute_teacher_student_gap_jsonl(
    rows: Sequence[Mapping[str, Any]],
    thresholds: ExitDatasetAuditThresholds,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out = _teacher_gap_template()
    out["source"] = "jsonl"
    out["thresholds"] = {
        "min_teacher_gap_samples": int(thresholds.min_teacher_gap_samples),
        "min_mean_pwin_gain_warn": float(thresholds.min_mean_pwin_gain_warn),
        "min_non_top1_override_rate_warn": float(
            thresholds.min_non_top1_override_rate_warn
        ),
        "tie_pwin_eps": float(thresholds.teacher_gap_tie_pwin_eps),
    }
    gains: list[float] = []
    overrides = 0
    override_samples = 0
    clear_lifts: list[float] = []
    tie_lifts: list[float] = []
    saw_gap_arrays = False
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        cands_raw = row.get("candidates")
        if not isinstance(cands_raw, list) or not cands_raw:
            continue
        candidates: list[dict[str, Any]] = []
        for c in cands_raw:
            if not isinstance(c, Mapping):
                continue
            stats = {
                "action": _action_tuple_from_dict(c.get("action")),
                "mean_pwin": (
                    float(c["mean_pwin"])
                    if isinstance(c.get("mean_pwin"), (int, float))
                    and math.isfinite(float(c["mean_pwin"]))
                    else None
                ),
                "policy_logp": (
                    float(c["policy_logp"])
                    if isinstance(c.get("policy_logp"), (int, float))
                    and math.isfinite(float(c["policy_logp"]))
                    else None
                ),
                "valid": bool(c.get("valid", False)),
                "is_original": bool(c.get("is_original", False)),
                "clear_rate": (
                    float(c["clear_rate"])
                    if isinstance(c.get("clear_rate"), (int, float))
                    and math.isfinite(float(c["clear_rate"]))
                    else None
                ),
                "final_score_ratio": (
                    float(c["final_score_ratio"])
                    if isinstance(c.get("final_score_ratio"), (int, float))
                    and math.isfinite(float(c["final_score_ratio"]))
                    else None
                ),
            }
            candidates.append(stats)
        if not candidates:
            continue
        saw_gap_arrays = True
        accepted = bool(row.get("is_accepted", row.get("accepted", False)))
        category = str(row.get("category", ""))
        combat = category in COMBAT_CATEGORIES
        orig_action = _action_tuple_from_dict(row.get("orig_action"))
        best_action = _action_tuple_from_dict(row.get("best_action"))
        orig_idx = next(
            (i for i, c in enumerate(candidates) if c["is_original"]), None
        )
        if orig_idx is None:
            orig_idx = next(
                (i for i, c in enumerate(candidates) if c["action"] == orig_action), 0
            )
        valid_indices = [i for i, c in enumerate(candidates) if c["valid"]]
        best_matches = [
            i
            for i in valid_indices
            if candidates[i]["action"] == best_action
        ]
        best_idx = best_matches[0] if best_matches else None
        if best_idx is None and valid_indices:
            valid_pwin = [
                i for i in valid_indices if candidates[i]["mean_pwin"] is not None
            ]
            if valid_pwin:
                best_idx = max(
                    valid_pwin,
                    key=lambda i: (float(candidates[i]["mean_pwin"]), -i),
                )
        top1_candidates = [
            i
            for i in valid_indices
            if candidates[i]["policy_logp"] is not None
        ]
        top1_idx = (
            max(
                top1_candidates,
                key=lambda i: (float(candidates[i]["policy_logp"]), -i),
            )
            if top1_candidates
            else None
        )
        if accepted:
            orig_p = row.get("orig_mean_pwin")
            best_p = row.get("best_mean_pwin")
            if not (
                isinstance(orig_p, (int, float))
                and isinstance(best_p, (int, float))
                and math.isfinite(float(orig_p))
                and math.isfinite(float(best_p))
            ):
                orig_p = candidates[orig_idx]["mean_pwin"]
                best_p = (
                    candidates[best_idx]["mean_pwin"]
                    if best_idx is not None
                    else None
                )
            if (
                isinstance(orig_p, (int, float))
                and isinstance(best_p, (int, float))
                and math.isfinite(float(orig_p))
                and math.isfinite(float(best_p))
            ):
                gains.append(float(best_p) - float(orig_p))
            if best_idx is not None and top1_idx is not None:
                override_samples += 1
                if candidates[best_idx]["action"] != candidates[top1_idx]["action"]:
                    overrides += 1
            if best_idx is not None:
                cb = candidates[best_idx]["clear_rate"]
                co = candidates[orig_idx]["clear_rate"]
                if cb is not None and co is not None:
                    clear_lifts.append(float(cb) - float(co))
        if best_idx is not None and valid_indices:
            pvals = [
                float(candidates[i]["mean_pwin"])
                for i in valid_indices
                if candidates[i]["mean_pwin"] is not None
            ]
            if (
                pvals
                and max(pvals) <= 1.0e-9
                and (max(pvals) - min(pvals))
                < float(thresholds.teacher_gap_tie_pwin_eps)
            ):
                rb = candidates[best_idx]["final_score_ratio"]
                ro = candidates[orig_idx]["final_score_ratio"]
                if rb is not None and ro is not None:
                    tie_lifts.append(float(rb) - float(ro))
    out["available"] = saw_gap_arrays
    mean_gain, median_gain = _summarize_mean_median(gains)
    out["accepted_samples"] = len(gains)
    out["mean_pwin_gain"] = mean_gain
    out["median_pwin_gain"] = median_gain
    out["override_samples"] = override_samples
    out["non_top1_override_rate"] = (
        round(float(overrides) / float(override_samples), 6)
        if override_samples
        else None
    )
    out["accepted_clear_rate_samples"] = len(clear_lifts)
    out["combat_accepted_samples"] = len(clear_lifts)
    out["clear_rate_lift"] = (
        round(float(sum(clear_lifts) / len(clear_lifts)), 6) if clear_lifts else None
    )
    out["tie_score_ratio_samples"] = len(tie_lifts)
    out["tie_score_ratio_lift"] = (
        round(float(sum(tie_lifts) / len(tie_lifts)), 6) if tie_lifts else None
    )
    return out, _teacher_gap_warnings(out, thresholds)


def _scan_nonfinite(
    arrays: Mapping[str, Any],
    *,
    candidate_count: Any | None,
    candidate_valid: Any | None,
) -> tuple[dict[str, Any], list[str]]:
    """Scan core arrays and active candidate slots for NaN/Inf."""
    nonfinite_by_array: dict[str, int] = {}
    active_nan_inf: dict[str, int] = {}
    candidate_slot_arrays = {
        key
        for key in arrays
        if key.startswith("candidate_") and key not in ("candidate_count",)
    }
    cc = None
    if candidate_count is not None:
        cc = np.asarray(candidate_count).reshape(-1)
    for key, arr in arrays.items():
        a = np.asarray(arr)
        if a.dtype.kind != "f" or a.size == 0:
            continue
        if key in candidate_slot_arrays and a.ndim == 2:
            if cc is not None and cc.size == a.shape[0]:
                mask = np.arange(a.shape[1])[None, :] < cc[:, None]
            else:
                mask = np.ones(a.shape, dtype=bool)
            bad = ~np.isfinite(a) & mask
            cnt = int(bad.sum())
            if cnt:
                active_nan_inf[key] = cnt
                nonfinite_by_array[key] = cnt
            continue
        if key in ("candidate_count",):
            continue
        bad_core = ~np.isfinite(a)
        cnt = int(bad_core.sum())
        if cnt:
            nonfinite_by_array[key] = cnt
    # Scalar metadata arrays (e.g. schema are strings; floats checked above).
    return (
        {
            "nonfinite_by_array": nonfinite_by_array,
            "active_candidate_nonfinite_total": int(sum(active_nan_inf.values())),
            "active_candidate_nonfinite_by_array": active_nan_inf,
            "core_nonfinite_total": int(
                sum(v for k, v in nonfinite_by_array.items() if k not in active_nan_inf)
            ),
        },
        sorted(nonfinite_by_array),
    )


def _audit_rows_npz(
    arrays: Mapping[str, Any],
    thresholds: ExitDatasetAuditThresholds,
    *,
    review_report_path: Path | None,
    exit_seed_max_index: int | None,
) -> dict[str, Any]:
    warnings: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    n_records_arr = arrays.get("n_records")
    if n_records_arr is None:
        failures.append(_issue("missing_n_records", "NPZ is missing n_records"))
        n = 0
    else:
        n_arr = np.asarray(n_records_arr)
        if (
            n_arr.ndim > 1
            or n_arr.size != 1
            or n_arr.dtype.kind not in "iu"
        ):
            failures.append(
                _issue(
                    "invalid_n_records",
                    "NPZ n_records must be a scalar integer "
                    f"(got shape={n_arr.shape}, dtype={n_arr.dtype})",
                    {"shape": list(n_arr.shape), "dtype": str(n_arr.dtype)},
                )
            )
            n = 0
        else:
            n = int(n_arr.reshape(-1)[0])
    if n < int(thresholds.min_records):
        failures.append(
            _issue(
                "insufficient_records",
                f"dataset has {n} records (minimum {thresholds.min_records})",
                {"n_records": n},
            )
        )
    for key in ("schema",):
        if key in arrays:
            schema_val = str(np.asarray(arrays[key]).reshape(-1)[0])
            checks["schema"] = schema_val
            if schema_val not in KNOWN_DATASET_SCHEMAS:
                failures.append(
                    _issue(
                        "unexpected_schema",
                        f"unexpected dataset schema {schema_val!r}",
                        {"expected": list(KNOWN_DATASET_SCHEMAS), "got": schema_val},
                    )
                )

    required_rows = ("categories", "phases", "orig_action_type", "best_action_type")
    missing = [k for k in required_rows if k not in arrays]
    if missing:
        failures.append(
            _issue("missing_required_arrays", "NPZ missing required arrays", {"missing": missing})
        )
    def _col(name: str) -> Any:
        return np.asarray(arrays[name]).reshape(-1)

    if missing:
        return {
            "status": "FAIL",
            "checks": checks,
            "warnings": warnings,
            "failures": failures,
            "summary": {"n_records": n},
        }

    for name in required_rows + ("accepted", "is_accepted", "seed_ids", "stakes"):
        if name in arrays:
            arr = np.asarray(arrays[name])
            row_count = int(arr.shape[0]) if arr.ndim >= 1 else 0
            if arr.ndim >= 1 and row_count != n:
                failures.append(
                    _issue(
                        "row_count_mismatch",
                        f"array {name} has {row_count} rows, expected n_records={n}",
                        {"array": name, "rows": row_count, "n_records": n},
                    )
                )

    if n == 0:
        return {
            "status": "FAIL",
            "checks": checks,
            "warnings": warnings,
            "failures": failures,
            "summary": {"n_records": 0},
        }

    phases = _col("phases").astype(str)
    categories = _col("categories").astype(str)
    orig_at = _col("orig_action_type").astype(np.int64)
    best_at = _col("best_action_type").astype(np.int64)
    accepted_arr = None
    if "is_accepted" in arrays and np.asarray(arrays["is_accepted"]).size:
        accepted_arr = _col("is_accepted").astype(np.int64)
    elif "accepted" in arrays and np.asarray(arrays["accepted"]).size:
        accepted_arr = _col("accepted").astype(np.int64)
    if accepted_arr is None:
        failures.append(
            _issue(
                "missing_acceptance",
                "NPZ has neither is_accepted nor accepted array",
            )
        )
    elif accepted_arr.size != n:
        failures.append(
            _issue(
                "acceptance_row_mismatch",
                f"acceptance array has {accepted_arr.size} rows, expected {n}",
            )
        )
    if "is_accepted" in arrays and "accepted" in arrays:
        ia = _col("is_accepted").astype(np.int64)
        ac = _col("accepted").astype(np.int64)
        if ia.size == ac.size == n and not np.array_equal(ia, ac):
            mism = int(np.sum(ia != ac))
            warnings.append(
                _issue(
                    "acceptance_arrays_disagree",
                    f"is_accepted and accepted disagree on {mism} rows",
                    {"mismatch_rows": mism},
                )
            )

    # --- NaN / Inf fail-fast ---
    candidate_count = arrays.get("candidate_count")
    candidate_valid = arrays.get("candidate_valid_mask")
    nonfinite, _ = _scan_nonfinite(
        arrays,
        candidate_count=candidate_count,
        candidate_valid=candidate_valid,
    )
    checks["nan_inf"] = nonfinite
    if nonfinite["nonfinite_by_array"]:
        failures.append(
            _issue(
                "nonfinite_values",
                "NaN/Inf detected in active dataset arrays",
                {
                    "nonfinite_by_array": nonfinite["nonfinite_by_array"],
                    "active_candidate_nonfinite_total": nonfinite[
                        "active_candidate_nonfinite_total"
                    ],
                },
            )
        )

    # --- Seed namespace isolation ---
    seeds_summary: dict[str, Any] = {"available": False}
    if "seed_ids" not in arrays:
        seeds_summary = {"available": False, "reason": "missing_seed_ids"}
        failures.append(
            _issue(
                "missing_seed_ids",
                "NPZ is missing required seed_ids array; seed isolation cannot be verified",
                {"n_records": int(n)},
            )
        )
    else:
        seed_arr = _col("seed_ids")
        if seed_arr.size == 0:
            seeds_summary = {"available": False, "reason": "empty_seed_ids"}
            failures.append(
                _issue(
                    "empty_seed_ids",
                    f"NPZ seed_ids array is empty for n_records={n}",
                    {"n_records": int(n)},
                )
            )
        else:
            seeds = [str(x) for x in seed_arr.tolist()]
            bad_seeds: list[str] = []
            for seed in seeds:
                if any(marker in seed for marker in FORBIDDEN_SEED_MARKERS):
                    bad_seeds.append(seed)
                    continue
                m = _EXIT_SEED_RE.match(seed)
                if m is None:
                    bad_seeds.append(seed)
                    continue
                if exit_seed_max_index is not None and int(m.group(1)) > int(exit_seed_max_index):
                    bad_seeds.append(seed)
            seeds_summary = {
                "available": int(seed_arr.size) == int(n),
                "unique": len(set(seeds)),
                "n_rows": len(seeds),
                "bad_count": len(bad_seeds),
                "bad_examples": bad_seeds[:5],
            }
            if int(seed_arr.size) != int(n):
                failures.append(
                    _issue(
                        "seed_ids_row_mismatch",
                        f"seed_ids has {int(seed_arr.size)} rows, expected n_records={n}",
                        {"rows": int(seed_arr.size), "n_records": int(n)},
                    )
                )
            if bad_seeds:
                failures.append(
                    _issue(
                        "seed_namespace_violation",
                        f"{len(bad_seeds)} seed id(s) violate EXIT_TRAIN isolation",
                        {"bad_examples": bad_seeds[:5]},
                    )
                )
    checks["seeds"] = seeds_summary

    # --- Category counts & acceptance ---
    category_summary: dict[str, Any] = {}
    for cat in sorted(set(categories.tolist())):
        m = categories == cat
        cnt = int(m.sum())
        acc_cnt = (
            int(accepted_arr[m].sum())
            if accepted_arr is not None and accepted_arr.size == n
            else None
        )
        cat_trans: dict[str, int] = {}
        for o, b in zip(orig_at[m].tolist(), best_at[m].tolist(), strict=True):
            key = f"{int(o)}->{int(b)}"
            cat_trans[key] = cat_trans.get(key, 0) + 1
        top_key = max(cat_trans, key=lambda k: (cat_trans[k], k)) if cat_trans else None
        top_best_counts: dict[str, int] = {}
        for b in best_at[m].tolist():
            key = str(int(b))
            top_best_counts[key] = top_best_counts.get(key, 0) + 1
        top_best = (
            max(top_best_counts, key=lambda k: (top_best_counts[k], k))
            if top_best_counts
            else None
        )
        category_summary[cat] = {
            "count": cnt,
            "accepted": acc_cnt,
            "acceptance_rate": (
                round(float(acc_cnt) / float(cnt), 6)
                if acc_cnt is not None and cnt > 0
                else None
            ),
            "top_transition": top_key,
            "top_transition_share": (
                round(float(cat_trans[top_key]) / float(cnt), 6) if top_key and cnt else None
            ),
            "top_best_action": int(top_best) if top_best is not None else None,
            "top_best_action_name": _action_name(int(top_best)) if top_best is not None else None,
            "top_best_action_share": (
                round(float(top_best_counts[top_best]) / float(cnt), 6)
                if top_best is not None and cnt
                else None
            ),
        }
    checks["categories"] = category_summary
    acceptance_summary: dict[str, Any] = {"available": accepted_arr is not None}
    if accepted_arr is not None:
        accepted_bool = accepted_arr != 0
        acc_total = int(accepted_bool.sum())
        acceptance_summary.update(
            {
                "accepted": acc_total,
                "total": int(n),
                "rate": round(float(acc_total) / float(n), 6),
            }
        )
    checks["acceptance"] = acceptance_summary

    selection_policy_val: str | None = None
    if "selection_policy" in arrays:
        sp_arr = np.asarray(arrays["selection_policy"]).reshape(-1)
        if sp_arr.size:
            selection_policy_val = str(sp_arr[0])
    if selection_policy_val is not None:
        from balatro_fsd.review.pure_rl_vsr import audit_vsr_selection

        def _vsr_scalar(name: str, default: Any = 0) -> Any:
            if name not in arrays:
                return default
            arr = np.asarray(arrays[name]).reshape(-1)
            if arr.size == 0:
                return default
            return arr[0].item()

        def _vsr_str_list(name: str) -> list[str]:
            if name not in arrays:
                return []
            return [str(x) for x in np.asarray(arrays[name]).reshape(-1).tolist()]

        vsr_check, vsr_failures = audit_vsr_selection(
            selection_policy=str(selection_policy_val),
            categories=[str(x) for x in categories.tolist()],
            anchor_ante=arrays.get("anchor_ante", np.zeros((0,), dtype=np.int64)),
            anchor_pwin=arrays.get("anchor_pwin", np.zeros((0,), dtype=np.float64)),
            anchor_outcome_variance=arrays.get(
                "anchor_outcome_variance", np.zeros((0,), dtype=np.float64)
            ),
            anchor_source_variance=arrays.get(
                "anchor_source_variance", np.zeros((0,), dtype=np.uint8)
            ),
            anchor_source_ring=arrays.get(
                "anchor_source_ring", np.zeros((0,), dtype=np.uint8)
            ),
            anchor_failure_run=arrays.get(
                "anchor_failure_run", np.zeros((0,), dtype=np.uint8)
            ),
            anchor_selection_rank=arrays.get(
                "anchor_selection_rank", np.zeros((0,), dtype=np.int32)
            ),
            anchor_public_digest=_vsr_str_list("anchor_public_digest"),
            anchor_snapshot_digest=_vsr_str_list("anchor_snapshot_digest"),
            anchor_world_seed_digest=_vsr_str_list("anchor_world_seed_digest"),
            gate_tie_break_applied=arrays.get(
                "gate_tie_break_applied", np.zeros((0,), dtype=np.uint8)
            ),
            accepted=(
                accepted_arr
                if accepted_arr is not None
                else np.zeros((n,), dtype=np.int64)
            ),
            gate_selected_index=arrays.get(
                "gate_selected_index", np.zeros((0,), dtype=np.int32)
            ),
            candidate_confirmed=arrays.get(
                "candidate_confirmed", np.zeros((0, 0), dtype=np.uint8)
            ),
            candidate_count=arrays.get(
                "candidate_count", np.zeros((0,), dtype=np.int32)
            ),
            public_state_only=_vsr_scalar("public_state_only", 0),
            strategy_heuristics=_vsr_scalar("strategy_heuristics", 0),
            human_categories=_vsr_scalar("human_categories", 0),
        )
        checks["vsr_selection"] = vsr_check
        failures.extend(vsr_failures)

    # --- Entropy summaries ---
    orig_counts: dict[int, int] = {}
    best_counts: dict[int, int] = {}
    for a in orig_at.tolist():
        orig_counts[int(a)] = orig_counts.get(int(a), 0) + 1
    for a in best_at.tolist():
        best_counts[int(a)] = best_counts.get(int(a), 0) + 1
    accepted_mask = (
        accepted_arr != 0
        if accepted_arr is not None and accepted_arr.size == n
        else None
    )
    best_accept_counts: dict[int, int] = {}
    if accepted_mask is not None:
        for a in best_at[accepted_mask].tolist():
            best_accept_counts[int(a)] = best_accept_counts.get(int(a), 0) + 1
    prior_entropy_mean = None
    prior_entropy_rows = 0
    prior_entropy_dist: dict[str, Any] = {"count": 0, "mean": None, "p50": None,
                                          "p90": None, "p95": None, "p99": None}
    if "candidate_prior_logp" in arrays and "candidate_count" in arrays:
        cp = np.asarray(arrays["candidate_prior_logp"], dtype=np.float64)
        cc = np.asarray(arrays["candidate_count"], dtype=np.int64).reshape(-1)
        if cp.ndim == 2 and cc.size == n:
            m_slots = min(cp.shape[1], int(cc.max()) if cc.size else 0)
            if m_slots > 0:
                active = np.arange(m_slots)[None, :] < cc[:, None]
                valid_prior = active & np.isfinite(cp[:, :m_slots])
                if candidate_valid is not None:
                    vm = np.asarray(candidate_valid)[:, :m_slots]
                    valid_prior &= vm > 0
                row_has = valid_prior.any(axis=1)
                shifted = np.where(valid_prior, cp[:, :m_slots], -np.inf)
                row_max = np.max(shifted, axis=1, keepdims=True)
                row_max = np.where(np.isfinite(row_max), row_max, 0.0)
                weights = np.where(valid_prior, np.exp(cp[:, :m_slots] - row_max), 0.0)
                wsum = weights.sum(axis=1, keepdims=True)
                probs = np.divide(
                    weights,
                    wsum,
                    out=np.zeros_like(weights),
                    where=wsum > 0,
                )
                terms = np.where(probs > 0, probs * np.log(np.clip(probs, 1e-300, 1.0)), 0.0)
                ent = -terms.sum(axis=1)
                prior_entropy_rows = int(row_has.sum())
                prior_entropy_mean = (
                    round(float(ent[row_has].mean()), 6) if prior_entropy_rows else 0.0
                )
                if prior_entropy_rows:
                    row_ent = ent[row_has]
                    prior_entropy_dist = {
                        "count": int(row_ent.size),
                        "mean": prior_entropy_mean,
                        "p50": round(float(np.median(row_ent)), 6),
                        "p90": round(float(np.percentile(row_ent, 90)), 6),
                        "p95": round(float(np.percentile(row_ent, 95)), 6),
                        "p99": round(float(np.percentile(row_ent, 99)), 6),
                        "max": round(float(np.max(row_ent)), 6),
                    }
    checks["entropy"] = {
        "best_action_bits": round(_entropy_bits(best_counts), 6),
        "orig_action_bits": round(_entropy_bits(orig_counts), 6),
        "accepted_best_action_bits": round(_entropy_bits(best_accept_counts), 6),
        "candidate_prior_nats_mean": prior_entropy_mean,
        "candidate_prior_nats": prior_entropy_dist,
        "candidate_prior_rows": prior_entropy_rows,
        "best_action_counts": {str(k): v for k, v in sorted(best_counts.items())},
        "orig_action_counts": {str(k): v for k, v in sorted(orig_counts.items())},
    }

    # --- SE distribution ---
    se_summary: dict[str, Any] = {}
    if "candidate_se_pwin" in arrays and candidate_count is not None:
        se = np.asarray(arrays["candidate_se_pwin"], dtype=np.float64)
        cc = np.asarray(candidate_count, dtype=np.int64).reshape(-1)
        if se.ndim == 2 and cc.size == n:
            m_slots = min(se.shape[1], int(cc.max()) if cc.size else 0)
            active = np.arange(m_slots)[None, :] < cc[:, None]
            se_summary["candidate_se_pwin"] = _float_summary(se[:, :m_slots][active])
    for key in ("orig_se_pwin", "best_se_pwin"):
        if key in arrays:
            se_summary[key] = _float_summary(arrays[key])
    checks["se"] = se_summary

    # --- Transition matrix ---
    matrix = [[0 for _ in range(17)] for _ in range(17)]
    trans_counts: dict[str, int] = {}
    for o, b in zip(orig_at.tolist(), best_at.tolist(), strict=True):
        oi, bi = int(o), int(b)
        key = f"{oi}->{bi}"
        trans_counts[key] = trans_counts.get(key, 0) + 1
        if 0 <= oi < 17 and 0 <= bi < 17:
            matrix[oi][bi] += 1
    sorted_trans = sorted(
        trans_counts.items(), key=lambda kv: (-kv[1], kv[0])
    )
    top_transitions = []
    for key, count in sorted_trans[:20]:
        o_s, b_s = key.split("->")
        oi, bi = int(o_s), int(b_s)
        top_transitions.append(
            {
                "orig_action": oi,
                "orig_name": _action_name(oi),
                "best_action": bi,
                "best_name": _action_name(bi),
                "count": int(count),
                "share": round(float(count) / float(n), 6),
            }
        )
    top_best_action = max(best_counts, key=lambda k: (best_counts[k], k)) if best_counts else None
    top_best_share = (
        round(float(best_counts[top_best_action]) / float(n), 6)
        if top_best_action is not None and n
        else 0.0
    )
    top_transition_share = (
        round(float(sorted_trans[0][1]) / float(n), 6) if sorted_trans and n else 0.0
    )
    checks["transitions"] = {
        "orig_action_names": {str(k): v for k, v in POINTER_ACTION_NAMES.items()},
        "matrix_counts": matrix,
        "top_transitions": top_transitions,
        "top_best_action": int(top_best_action) if top_best_action is not None else None,
        "top_best_action_name": (
            _action_name(int(top_best_action)) if top_best_action is not None else None
        ),
        "top_best_action_share": top_best_share,
        "top_transition_share": top_transition_share,
    }
    if top_best_share >= float(thresholds.max_best_action_share_warn):
        warnings.append(
            _issue(
                "action_collapse_warning",
                f"top best_action share {top_best_share:.3f} >= "
                f"{thresholds.max_best_action_share_warn:.3f}",
                {
                    "best_action": int(top_best_action),
                    "best_action_name": _action_name(int(top_best_action)),
                    "share": top_best_share,
                },
            )
        )
    if top_transition_share >= float(thresholds.max_top_transition_share_warn):
        warnings.append(
            _issue(
                "transition_collapse_warning",
                f"top orig->best transition share {top_transition_share:.3f} >= "
                f"{thresholds.max_top_transition_share_warn:.3f}",
                {"top_transitions": top_transitions[:1]},
            )
        )
    for cat, stats in category_summary.items():
        if (
            int(stats["count"]) >= int(thresholds.min_category_transition_samples)
            and stats["top_transition_share"] is not None
            and float(stats["top_transition_share"])
            >= float(thresholds.max_category_transition_share_warn)
        ):
            warnings.append(
                _issue(
                    "category_transition_collapse_warning",
                    f"category {cat} top transition share "
                    f"{stats['top_transition_share']:.3f} >= "
                    f"{thresholds.max_category_transition_share_warn:.3f}",
                    {"category": cat, "top_transition": stats["top_transition"]},
                )
            )

    # --- Non-combat SellJoker surge (all rows vs is_accepted rows) ---
    phases_list = [str(x) for x in phases.tolist()]
    categories_list = [str(x) for x in categories.tolist()]
    orig_list = [int(x) for x in orig_at.tolist()]
    best_list = [int(x) for x in best_at.tolist()]
    all_indices = list(range(n))
    accepted_indices = (
        [int(i) for i in np.flatnonzero(accepted_mask).tolist()]
        if accepted_mask is not None
        else None
    )
    all_scope = _row_scope_metrics(
        phases=phases_list,
        categories=categories_list,
        orig_at=orig_list,
        best_at=best_list,
        indices=all_indices,
    )
    accepted_scope = (
        _row_scope_metrics(
            phases=phases_list,
            categories=categories_list,
            orig_at=orig_list,
            best_at=best_list,
            indices=accepted_indices,
        )
        if accepted_indices is not None
        else None
    )
    checks["row_scopes"] = {
        "all_rows": all_scope,
        "accepted_rows": accepted_scope,
        "scope_note": (
            "noncombat_sell_joker legacy keys report all_rows; accepted_rows "
            "reports the is_accepted subset separately"
        ),
    }
    all_nc = all_scope["noncombat_sell_joker"]
    checks["noncombat_sell_joker"] = {
        "scope_default": "all_rows",
        **all_nc,
        "all_rows": all_nc,
        "accepted_rows": (
            accepted_scope["noncombat_sell_joker"] if accepted_scope is not None else None
        ),
    }
    for scope_name, scope_data in (
        ("all_rows", all_nc),
        (
            "accepted_rows",
            accepted_scope["noncombat_sell_joker"] if accepted_scope is not None else None,
        ),
    ):
        if scope_data is None:
            continue
        nc_rows = int(scope_data["noncombat_rows"])
        nc_non_sell = int(scope_data["orig_non_sell_rows"])
        nc_induced = int(scope_data["orig_non_sell_to_best_sell"])
        nc_share = float(scope_data["orig_non_sell_to_best_sell_share"])
        if nc_non_sell > 0 and (
            nc_induced >= int(thresholds.noncombat_sell_fail_count)
            or nc_share >= float(thresholds.noncombat_sell_fail_share)
        ):
            # R2 action-agnostic audit: diagnostic telemetry only; no fail gate.
            warnings.append(
                _issue(
                    "noncombat_sell_joker_surge_warning",
                    f"[{scope_name}] diagnostic non-combat orig!=SellJoker -> best SellJoker={nc_induced} "
                    f"({nc_share:.1%} of {nc_non_sell} non-combat non-sell rows)",
                    {
                        "scope": scope_name,
                        "count": nc_induced,
                        "share": round(nc_share, 6),
                        "noncombat_rows": nc_rows,
                        "noncombat_non_sell_rows": nc_non_sell,
                        "best_sell_joker_count": int(scope_data["best_sell_joker_count"]),
                        "diagnostic_only": True,
                    },
                )
            )
        elif nc_non_sell > 0 and (
            nc_induced >= int(thresholds.noncombat_sell_warn_count)
            or nc_share >= float(thresholds.noncombat_sell_warn_share)
        ):
            warnings.append(
                _issue(
                    "noncombat_sell_joker_warning",
                    f"[{scope_name}] non-combat orig!=SellJoker -> best SellJoker={nc_induced} "
                    f"({nc_share:.1%} of {nc_non_sell} non-combat non-sell rows)",
                    {
                        "scope": scope_name,
                        "count": nc_induced,
                        "share": round(nc_share, 6),
                        "noncombat_rows": nc_rows,
                        "noncombat_non_sell_rows": nc_non_sell,
                        "best_sell_joker_count": int(scope_data["best_sell_joker_count"]),
                    },
                )
            )

    # --- valid_mask invalid rate ---
    valid_summary: dict[str, Any] = {"available": False}
    has_valid = "candidate_valid_mask" in arrays and candidate_count is not None
    if has_valid:
        vm = np.asarray(arrays["candidate_valid_mask"], dtype=np.uint8)
        cc = np.asarray(arrays["candidate_count"], dtype=np.int64).reshape(-1)
        at_c = np.asarray(arrays.get("candidate_action_types", np.zeros_like(vm)), dtype=np.int64)
        if vm.ndim == 2 and cc.size == n:
            m_slots = vm.shape[1]
            active = np.arange(m_slots)[None, :] < cc[:, None]
            active_total = int(active.sum())
            invalid_active = active & (vm == 0)
            invalid_total = int(invalid_active.sum())
            overall_rate = invalid_total / float(active_total) if active_total else 0.0
            per_action: dict[str, Any] = {}
            for action in np.unique(at_c[active]).tolist():
                am = active & (at_c == int(action))
                n_act = int(am.sum())
                inv = int((am & (vm == 0)).sum())
                rate = inv / float(n_act) if n_act else 0.0
                per_action[str(int(action))] = {
                    "name": _action_name(int(action)),
                    "count": n_act,
                    "invalid": inv,
                    "invalid_rate": round(rate, 6),
                }
                if (
                    n_act >= int(thresholds.min_action_invalid_samples)
                    and rate > float(thresholds.max_invalid_rate_per_action)
                ):
                    failures.append(
                        _issue(
                            "valid_mask_invalid_rate_action",
                            f"action {int(action)} ({_action_name(int(action))}) "
                            f"invalid candidate rate {rate:.1%} ({inv}/{n_act}) > "
                            f"{thresholds.max_invalid_rate_per_action:.1%}",
                            {
                                "action": int(action),
                                "action_name": _action_name(int(action)),
                                "invalid": inv,
                                "count": n_act,
                                "invalid_rate": round(rate, 6),
                            },
                        )
                    )
            valid_summary = {
                "available": True,
                "active_slots": active_total,
                "invalid_active_slots": invalid_total,
                "overall_invalid_rate": round(overall_rate, 6),
                "per_action": per_action,
            }
            if overall_rate > float(thresholds.max_invalid_rate_overall):
                failures.append(
                    _issue(
                        "valid_mask_invalid_rate_overall",
                        f"active candidate invalid rate {overall_rate:.1%} > "
                        f"{thresholds.max_invalid_rate_overall:.1%}",
                        {
                            "invalid": invalid_total,
                            "active_slots": active_total,
                            "invalid_rate": round(overall_rate, 6),
                        },
                    )
                )
    else:
        warnings.append(
            _issue(
                "valid_mask_unavailable",
                "candidate_valid_mask/candidate_count not present in dataset",
            )
        )
    checks["valid_mask"] = valid_summary

    # --- aborted_frac ---
    aborted_summary: dict[str, Any] = {"available": False}
    if "candidate_aborted_frac" in arrays and candidate_count is not None:
        ab = np.asarray(arrays["candidate_aborted_frac"], dtype=np.float64)
        cc = np.asarray(arrays["candidate_count"], dtype=np.int64).reshape(-1)
        if ab.ndim == 2 and cc.size == n:
            m_slots = min(ab.shape[1], int(cc.max()) if cc.size else 0)
            active = np.arange(m_slots)[None, :] < cc[:, None]
            vals = ab[:, :m_slots][active]
            finite_vals = vals[np.isfinite(vals)]
            mean_v = float(np.mean(finite_vals)) if finite_vals.size else 0.0
            max_v = float(np.max(finite_vals)) if finite_vals.size else 0.0
            p95_v = float(np.percentile(finite_vals, 95)) if finite_vals.size else 0.0
            nonzero = int(np.sum(finite_vals > 0.0))
            aborted_summary = {
                "available": True,
                "count": int(finite_vals.size),
                "mean": round(mean_v, 6),
                "p95": round(p95_v, 6),
                "max": round(max_v, 6),
                "nonzero": nonzero,
                "gt_0_5": int(np.sum(finite_vals > 0.5)),
            }
            if mean_v > float(thresholds.max_aborted_frac_mean) or max_v > float(
                thresholds.max_aborted_frac_max
            ):
                failures.append(
                    _issue(
                        "aborted_frac_exceeded",
                        f"candidate aborted_frac mean={mean_v:.3f}, max={max_v:.3f}",
                        {
                            "mean": round(mean_v, 6),
                            "max": round(max_v, 6),
                            "limits": {
                                "mean": thresholds.max_aborted_frac_mean,
                                "max": thresholds.max_aborted_frac_max,
                            },
                        },
                    )
                )
    else:
        warnings.append(
            _issue(
                "aborted_frac_unavailable",
                "candidate_aborted_frac not present in dataset (legacy schema?)",
            )
        )
    checks["aborted_frac"] = aborted_summary

    # --- guard_overrides ---
    guard = _extract_npz_guard_overrides(arrays)
    if not guard.get("available"):
        report_guard = _load_report_guard_overrides(review_report_path)
        if (
            report_guard.get("available")
            or review_report_path is not None
            or report_guard.get("reason") != "report_missing"
        ):
            guard = report_guard
    npz_worlds = _extract_npz_rollout_worlds(arrays)
    if npz_worlds.get("available") and float(npz_worlds["value"]) > 0.0:
        rollout_worlds = npz_worlds
    else:
        report_worlds = _load_report_rollout_worlds(review_report_path)
        rollout_worlds = (
            report_worlds if report_worlds.get("available") else npz_worlds
        )
    checks["guard_overrides"] = _evaluate_guard_overrides(
        guard=guard,
        rollout_worlds=rollout_worlds,
        thresholds=thresholds,
        n_records=int(n),
        failures=failures,
        warnings=warnings,
    )

    # --- Large-scale balanced-extraction truncation defense ---
    if selection_policy_val is not None:
        checks["balanced_extraction_truncation"] = {
            "available": False,
            "reason": "pure_rl_vsr_dataset_uses_vsr_coverage_telemetry",
        }
    else:
        trunc_check, trunc_failures = _balanced_extraction_truncation_check(
            review_report_path,
            total_rows=int(n),
            thresholds=thresholds,
        )
        checks["balanced_extraction_truncation"] = trunc_check
        failures.extend(trunc_failures)

    # --- delta_pwin sanity ---
    if "delta_pwin" in arrays:
        dp = np.asarray(arrays["delta_pwin"], dtype=np.float64).reshape(-1)
        finite = dp[np.isfinite(dp)]
        checks["delta_pwin"] = {
            "count": int(finite.size),
            "mean": round(float(np.mean(finite)), 6) if finite.size else None,
            "p50": round(float(np.median(finite)), 6) if finite.size else None,
            "p95": round(float(np.percentile(finite, 95)), 6) if finite.size else None,
            "negative": int(np.sum(finite < 0.0)),
            "zero": int(np.sum(finite == 0.0)),
        }

    # --- Non-combat Ante distribution (Ante 1-2 vs 3-5+) ---
    noncombat_ante, ante_warnings = _noncombat_ante_npz(arrays, categories, n)
    checks["noncombat_ante"] = noncombat_ante
    warnings.extend(ante_warnings)

    # --- R2 paired-gate / positive / guard / EB integrity ---
    checks["r2_gate"] = _audit_r2_gate_npz(
        arrays, n=int(n), thresholds=thresholds, failures=failures, warnings=warnings
    )

    # --- Teacher-Student Gap (positive-feedback search engine health) ---
    gap_summary, gap_warnings = _compute_teacher_student_gap_npz(arrays, thresholds)
    checks["teacher_student_gap"] = gap_summary
    warnings.extend(gap_warnings)

    # --- summary / status ---
    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
        "summary": {
            "n_records": int(n),
            "schema": checks.get("schema"),
            "accepted": acceptance_summary.get("accepted"),
            "acceptance_rate": acceptance_summary.get("rate"),
            "category_counts": {
                cat: stats["count"] for cat, stats in category_summary.items()
            },
            "nonfinite_active": nonfinite["active_candidate_nonfinite_total"],
            "nonfinite_core": nonfinite["core_nonfinite_total"],
            "row_scopes": {
                "all_rows": {
                    "n_rows": all_scope["n_rows"],
                    "noncombat_sell_joker_count": all_nc["orig_non_sell_to_best_sell"],
                    "noncombat_sell_joker_share": all_nc[
                        "orig_non_sell_to_best_sell_share"
                    ],
                },
                "accepted_rows": (
                    {
                        "n_rows": accepted_scope["n_rows"],
                        "noncombat_sell_joker_count": accepted_scope[
                            "noncombat_sell_joker"
                        ]["orig_non_sell_to_best_sell"],
                        "noncombat_sell_joker_share": accepted_scope[
                            "noncombat_sell_joker"
                        ]["orig_non_sell_to_best_sell_share"],
                    }
                    if accepted_scope is not None
                    else None
                ),
            },
        },
    }


def _audit_rows_jsonl(
    rows: Sequence[Mapping[str, Any]],
    thresholds: ExitDatasetAuditThresholds,
    *,
    exit_seed_max_index: int | None,
    review_report_path: Path | None = None,
) -> dict[str, Any]:
    warnings: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    n = len(rows)
    if n < int(thresholds.min_records):
        failures.append(
            _issue(
                "insufficient_records",
                f"JSONL has {n} records (minimum {thresholds.min_records})",
            )
        )
    phases: list[str] = []
    categories: list[str] = []
    orig_at: list[int] = []
    best_at: list[int] = []
    accepted: list[int] = []
    seeds: list[str] = []
    candidate_valid: list[list[int]] = []
    candidate_prior: list[list[float]] = []
    candidate_se: list[list[float]] = []
    candidate_aborted: list[list[float]] = []
    candidate_at: list[list[int]] = []
    candidate_counts: list[int] = []
    for i, row in enumerate(rows):
        try:
            phases.append(str(row.get("phase", "")))
            categories.append(str(row.get("category", "")))
            orig = row.get("orig_action") or {}
            best = row.get("best_action") or {}
            orig_at.append(int(orig.get("action_type", 0)))
            best_at.append(int(best.get("action_type", 0)))
            if "is_accepted" in row:
                accepted.append(1 if bool(row.get("is_accepted")) else 0)
            elif "accepted" in row:
                accepted.append(1 if bool(row.get("accepted")) else 0)
            else:
                # Legacy accepted-only JSONL records omitted acceptance metadata;
                # the legacy writer filtered rejected rows out, so treat as accepted.
                accepted.append(1)
            seeds.append(str(row.get("seed_id", "")))
        except Exception as exc:
            failures.append(
                _issue(
                    "malformed_record",
                    f"record {i} malformed: {type(exc).__name__}",
                    {"index": i},
                )
            )
            continue
        cands = row.get("candidates") or []
        if isinstance(cands, list) and cands:
            candidate_counts.append(len(cands))
            row_valid, row_prior, row_se, row_ab, row_at = [], [], [], [], []
            for c in cands:
                if not isinstance(c, dict):
                    continue
                row_at.append(int((c.get("action") or {}).get("action_type", 0)))
                row_valid.append(1 if bool(c.get("valid", False)) else 0)
                lp = c.get("policy_logp")
                row_prior.append(
                    float(lp)
                    if isinstance(lp, (int, float)) and math.isfinite(float(lp))
                    else float("nan")
                )
                mean_se = c.get("se_pwin")
                row_se.append(float(mean_se) if isinstance(mean_se, (int, float)) else 0.0)
                ab = c.get("aborted_frac")
                row_ab.append(float(ab) if isinstance(ab, (int, float)) else 0.0)
            candidate_valid.append(row_valid)
            candidate_prior.append(row_prior)
            candidate_se.append(row_se)
            candidate_aborted.append(row_ab)
            candidate_at.append(row_at)
    if n == 0:
        return {
            "status": "FAIL",
            "checks": checks,
            "warnings": warnings,
            "failures": failures,
            "summary": {"n_records": 0},
        }
    # Core scalar nonfinite scan for records (nested numbers).
    bad_numeric = 0
    def _scan_numbers(obj: Any) -> None:
        nonlocal bad_numeric
        if isinstance(obj, dict):
            for v in obj.values():
                _scan_numbers(v)
        elif isinstance(obj, list):
            for v in obj:
                _scan_numbers(v)
        elif isinstance(obj, bool):
            return
        elif isinstance(obj, (int, float)) and not math.isfinite(float(obj)):
            bad_numeric += 1

    for row in rows:
        _scan_numbers(row)
    active_nonfinite = int(
        sum(
            sum(1 for v in row if not math.isfinite(v))
            for row in candidate_prior
        )
    )
    checks["nan_inf"] = {
        "nonfinite_values": bad_numeric,
        "active_candidate_nonfinite_total": active_nonfinite,
    }
    if bad_numeric or active_nonfinite:
        failures.append(
            _issue(
                "nonfinite_values",
                f"{bad_numeric + active_nonfinite} non-finite numeric value(s) "
                "in JSONL records",
                {
                    "nonfinite_values": bad_numeric,
                    "active_candidate_nonfinite_total": active_nonfinite,
                },
            )
        )
    bad_seeds = []
    for seed in seeds:
        if any(marker in seed for marker in FORBIDDEN_SEED_MARKERS):
            bad_seeds.append(seed)
            continue
        m = _EXIT_SEED_RE.match(seed)
        if m is None or (
            exit_seed_max_index is not None
            and int(m.group(1)) > int(exit_seed_max_index)
        ):
            bad_seeds.append(seed)
    checks["seeds"] = {
        "available": True,
        "unique": len(set(seeds)),
        "n_rows": n,
        "bad_count": len(bad_seeds),
        "bad_examples": bad_seeds[:5],
    }
    if bad_seeds:
        failures.append(
            _issue(
                "seed_namespace_violation",
                f"{len(bad_seeds)} seed id(s) violate EXIT_TRAIN isolation",
            )
        )
    acc_total = sum(accepted)
    checks["acceptance"] = {
        "available": True,
        "accepted": int(acc_total),
        "total": n,
        "rate": round(float(acc_total) / float(n), 6),
    }
    jsonl_selection_policy: str | None = None
    for row in rows:
        raw_policy = row.get("selection_policy")
        if isinstance(raw_policy, str) and raw_policy:
            jsonl_selection_policy = raw_policy
            break
    if jsonl_selection_policy is not None:
        from balatro_fsd.review.pure_rl_vsr import audit_vsr_selection

        def _meta_value(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
            meta = row.get("review_meta")
            if isinstance(meta, Mapping) and key in meta:
                return meta.get(key)
            return row.get(key, default)

        def _first_scalar(key: str, default: Any = 0) -> Any:
            for row in rows:
                if key in row:
                    return row.get(key)
            return default

        pwin_rows: list[float] = []
        uv_rows: list[float] = []
        ante_rows: list[int] = []
        rank_rows: list[int] = []
        src_var_rows: list[int] = []
        src_ring_rows: list[int] = []
        fail_rows: list[int] = []
        pub_digest_rows: list[str] = []
        snap_digest_rows: list[str] = []
        world_digest_rows: list[str] = []
        tie_rows: list[int] = []
        sel_rows: list[int] = []
        confirmed_rows: list[list[int]] = []
        candidate_count_rows: list[int] = []
        def _float_or_nan(raw: Any) -> float:
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return float(raw)
            return float("nan")

        def _int_or_default(raw: Any, default: int) -> int:
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                return int(raw)
            return int(default)

        for row in rows:
            sources = list(_meta_value(row, "anchor_sources", []) or [])
            pwin_rows.append(_float_or_nan(_meta_value(row, "anchor_pwin", None)))
            uv_rows.append(
                _float_or_nan(_meta_value(row, "anchor_outcome_variance", None))
            )
            ante_rows.append(_int_or_default(_meta_value(row, "anchor_ante", None), 0))
            rank_rows.append(
                _int_or_default(_meta_value(row, "anchor_selection_rank", None), -1)
            )
            src_var_rows.append(1 if "outcome_variance_top_q" in sources else 0)
            src_ring_rows.append(1 if "failure_ante_ring" in sources else 0)
            fail_rows.append(
                1 if bool(_meta_value(row, "anchor_failure_run", False)) else 0
            )
            pub_digest_rows.append(str(_meta_value(row, "anchor_public_digest", "")))
            snap_digest_rows.append(str(_meta_value(row, "anchor_snapshot_digest", "")))
            world_digest_rows.append(
                str(_meta_value(row, "anchor_world_seed_digest", ""))
            )
            pg = row.get("paired_gate")
            pg = pg if isinstance(pg, Mapping) else {}
            tie_raw = row.get("gate_tie_break_applied")
            if tie_raw is None:
                tie_raw = bool((pg.get("tie_break") or {}).get("applied", False))
            tie_rows.append(1 if bool(tie_raw) else 0)
            sel_raw = row.get("gate_selected_index", pg.get("selected_index", -1))
            sel_rows.append(int(sel_raw) if isinstance(sel_raw, int) else -1)
            cands = row.get("candidates") or []
            candidate_count_rows.append(len(cands) if isinstance(cands, list) else 0)
            confirmed_rows.append(
                [
                    1 if isinstance(c, Mapping) and bool(c.get("paired_confirmed", False)) else 0
                    for c in (cands if isinstance(cands, list) else [])
                ]
            )
        max_m = max((len(r) for r in confirmed_rows), default=0)
        confirmed_mat = np.zeros((n, max(1, max_m)), dtype=np.uint8)
        for i, vals in enumerate(confirmed_rows):
            if vals:
                confirmed_mat[i, : len(vals)] = np.asarray(vals, dtype=np.uint8)
        vsr_check, vsr_failures = audit_vsr_selection(
            selection_policy=str(jsonl_selection_policy),
            categories=categories,
            anchor_ante=np.asarray(ante_rows, dtype=np.int64),
            anchor_pwin=np.asarray(pwin_rows, dtype=np.float64),
            anchor_outcome_variance=np.asarray(uv_rows, dtype=np.float64),
            anchor_source_variance=np.asarray(src_var_rows, dtype=np.uint8),
            anchor_source_ring=np.asarray(src_ring_rows, dtype=np.uint8),
            anchor_failure_run=np.asarray(fail_rows, dtype=np.uint8),
            anchor_selection_rank=np.asarray(rank_rows, dtype=np.int32),
            anchor_public_digest=pub_digest_rows,
            anchor_snapshot_digest=snap_digest_rows,
            anchor_world_seed_digest=world_digest_rows,
            gate_tie_break_applied=np.asarray(tie_rows, dtype=np.uint8),
            accepted=np.asarray(accepted, dtype=np.int64),
            gate_selected_index=np.asarray(sel_rows, dtype=np.int32),
            candidate_confirmed=confirmed_mat,
            candidate_count=np.asarray(candidate_count_rows, dtype=np.int32),
            public_state_only=_first_scalar("public_state_only", 0),
            strategy_heuristics=_first_scalar("strategy_heuristics", 0),
            human_categories=_first_scalar("human_categories", 0),
        )
        checks["vsr_selection"] = vsr_check
        failures.extend(vsr_failures)
    cat_counts: dict[str, int] = {}
    cat_trans: dict[str, dict[str, int]] = {}
    for cat, o, b in zip(categories, orig_at, best_at, strict=True):
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        key = f"{o}->{b}"
        cat_trans.setdefault(cat, {})[key] = cat_trans.setdefault(cat, {}).get(key, 0) + 1
    per_category = {}
    for cat, cnt in sorted(cat_counts.items()):
        trans = cat_trans.get(cat, {})
        top_key = max(trans, key=lambda k: (trans[k], k)) if trans else None
        per_category[cat] = {
            "count": cnt,
            "top_transition": top_key,
            "top_transition_share": (
                round(float(trans[top_key]) / float(cnt), 6) if top_key and cnt else None
            ),
        }
    checks["categories"] = per_category
    orig_counts: dict[int, int] = {}
    best_counts: dict[int, int] = {}
    for a in orig_at:
        orig_counts[a] = orig_counts.get(a, 0) + 1
    for a in best_at:
        best_counts[a] = best_counts.get(a, 0) + 1
    prior_ent = []
    for row in candidate_prior:
        vals = [v for v in row if math.isfinite(v)]
        if not vals:
            prior_ent.append(0.0)
            continue
        mx = max(vals)
        ws = [math.exp(v - mx) for v in vals]
        s = sum(ws)
        probs = [w / s for w in ws]
        prior_ent.append(-sum(p * math.log(max(p, 1e-300)) for p in probs if p > 0))
    checks["entropy"] = {
        "best_action_bits": round(_entropy_bits(best_counts), 6),
        "orig_action_bits": round(_entropy_bits(orig_counts), 6),
        "candidate_prior_nats_mean": round(float(sum(prior_ent) / len(prior_ent)), 6)
        if prior_ent
        else None,
    }
    se_flat = [v for row in candidate_se for v in row if math.isfinite(v)]
    checks["se"] = {
        "candidate_se_pwin": (
            {
                "count": len(se_flat),
                "mean": round(float(sum(se_flat) / len(se_flat)), 6),
                "max": round(float(max(se_flat)), 6),
            }
            if se_flat
            else {"count": 0}
        )
    }
    checks["transitions"] = {
        "top_transitions": [
            {
                "orig_action": o,
                "best_action": b,
                "count": cnt,
            }
            for (o, b), cnt in sorted(
                (
                    ((int(k.split("->")[0]), int(k.split("->")[1])), v)
                    for cat in cat_trans.values()
                    for k, v in cat.items()
                ),
                key=lambda kv: -kv[1],
            )[:20]
        ]
    }
    # Valid mask / aborted / noncombat sell from JSONL rows (all vs accepted)
    all_indices = list(range(n))
    accepted_indices = [i for i, acc in enumerate(accepted) if int(acc) != 0]
    all_scope = _row_scope_metrics(
        phases=phases,
        categories=categories,
        orig_at=orig_at,
        best_at=best_at,
        indices=all_indices,
    )
    accepted_scope = _row_scope_metrics(
        phases=phases,
        categories=categories,
        orig_at=orig_at,
        best_at=best_at,
        indices=accepted_indices,
    )
    checks["row_scopes"] = {
        "all_rows": all_scope,
        "accepted_rows": accepted_scope,
        "scope_note": (
            "all row metrics include rejected reviews; accepted_rows restricts "
            "to is_accepted (accepted) rows"
        ),
    }
    all_nc = all_scope["noncombat_sell_joker"]
    checks["noncombat_sell_joker"] = {
        "scope_default": "all_rows",
        **all_nc,
        "all_rows": all_nc,
        "accepted_rows": accepted_scope["noncombat_sell_joker"],
    }
    for scope_name, scope_data in (
        ("all_rows", all_nc),
        ("accepted_rows", accepted_scope["noncombat_sell_joker"]),
    ):
        nc_rows = int(scope_data["noncombat_rows"])
        nc_non_sell = int(scope_data["orig_non_sell_rows"])
        nc_induced = int(scope_data["orig_non_sell_to_best_sell"])
        nc_share = float(scope_data["orig_non_sell_to_best_sell_share"])
        if nc_non_sell > 0 and (
            nc_induced >= int(thresholds.noncombat_sell_fail_count)
            or nc_share >= float(thresholds.noncombat_sell_fail_share)
        ):
            # R2 action-agnostic audit: diagnostic telemetry only; no fail gate.
            warnings.append(
                _issue(
                    "noncombat_sell_joker_surge_warning",
                    f"[{scope_name}] diagnostic non-combat orig!=SellJoker -> best SellJoker={nc_induced} "
                    f"({nc_share:.1%} of {nc_non_sell} non-combat non-sell rows)",
                    {
                        "scope": scope_name,
                        "count": nc_induced,
                        "share": round(nc_share, 6),
                        "noncombat_rows": nc_rows,
                        "noncombat_non_sell_rows": nc_non_sell,
                        "best_sell_joker_count": int(scope_data["best_sell_joker_count"]),
                        "diagnostic_only": True,
                    },
                )
            )
        elif nc_non_sell > 0 and (
            nc_induced >= int(thresholds.noncombat_sell_warn_count)
            or nc_share >= float(thresholds.noncombat_sell_warn_share)
        ):
            warnings.append(
                _issue(
                    "noncombat_sell_joker_warning",
                    f"[{scope_name}] non-combat orig!=SellJoker -> best SellJoker={nc_induced} "
                    f"({nc_share:.1%} of {nc_non_sell} non-combat non-sell rows)",
                    {
                        "scope": scope_name,
                        "count": nc_induced,
                        "share": round(nc_share, 6),
                        "noncombat_rows": nc_rows,
                        "noncombat_non_sell_rows": nc_non_sell,
                        "best_sell_joker_count": int(scope_data["best_sell_joker_count"]),
                    },
                )
            )
    if candidate_valid:
        invalid = 0
        total = 0
        per_action_invalid: dict[str, list[int]] = {}
        for valid_row, at_row in zip(candidate_valid, candidate_at, strict=True):
            for v, at in zip(valid_row, at_row, strict=True):
                total += 1
                pair = per_action_invalid.setdefault(str(at), [0, 0])
                pair[1] += 1
                if v == 0:
                    invalid += 1
                    pair[0] += 1
        checks["valid_mask"] = {
            "available": True,
            "active_slots": total,
            "invalid_active_slots": invalid,
            "overall_invalid_rate": round(invalid / total, 6) if total else 0.0,
            "per_action": {
                at: {
                    "invalid": vals[0],
                    "count": vals[1],
                    "invalid_rate": round(vals[0] / vals[1], 6) if vals[1] else 0.0,
                }
                for at, vals in per_action_invalid.items()
            },
        }
        if total and invalid / total > float(thresholds.max_invalid_rate_overall):
            failures.append(
                _issue(
                    "valid_mask_invalid_rate_overall",
                    f"active candidate invalid rate {invalid / total:.1%}",
                )
            )
        for at, vals in per_action_invalid.items():
            if (
                vals[1] >= int(thresholds.min_action_invalid_samples)
                and vals[1] > 0
                and vals[0] / vals[1] > float(thresholds.max_invalid_rate_per_action)
            ):
                failures.append(
                    _issue(
                        "valid_mask_invalid_rate_action",
                        f"action {at} invalid candidate rate {vals[0] / vals[1]:.1%}",
                    )
                )
    else:
        checks["valid_mask"] = {"available": False}
    ab_flat = [v for row in candidate_aborted for v in row if math.isfinite(v)]
    ab_mean = sum(ab_flat) / len(ab_flat) if ab_flat else 0.0
    ab_max = max(ab_flat) if ab_flat else 0.0
    checks["aborted_frac"] = {
        "available": bool(candidate_aborted),
        "mean": round(ab_mean, 6),
        "max": round(ab_max, 6),
    }
    if candidate_aborted and (
        ab_mean > float(thresholds.max_aborted_frac_mean)
        or ab_max > float(thresholds.max_aborted_frac_max)
    ):
        failures.append(
            _issue(
                "aborted_frac_exceeded",
                f"candidate aborted_frac mean={ab_mean:.3f}, max={ab_max:.3f}",
            )
        )
    guard_value: int | None = None
    for row in rows:
        for key in ("pool_guard_overrides", "guard_overrides"):
            raw = row.get(key)
            if (
                isinstance(raw, (int, float))
                and not isinstance(raw, bool)
                and math.isfinite(float(raw))
            ):
                guard_value = (guard_value or 0) + int(raw)
    if guard_value is not None:
        guard_rec = {
            "available": True,
            "source": "jsonl",
            "value": guard_value,
        }
    else:
        guard_rec = _load_report_guard_overrides(review_report_path)
    worlds_value: float | None = None
    for row in rows:
        raw_worlds = row.get("pool_rollout_worlds")
        if (
            isinstance(raw_worlds, (int, float))
            and not isinstance(raw_worlds, bool)
            and math.isfinite(float(raw_worlds))
        ):
            worlds_value = (worlds_value or 0.0) + float(raw_worlds)
    if worlds_value is not None:
        worlds_rec = {
            "available": True,
            "source": "jsonl",
            "value": worlds_value,
        }
    else:
        worlds_rec = _load_report_rollout_worlds(review_report_path)
    checks["guard_overrides"] = _evaluate_guard_overrides(
        guard=guard_rec,
        rollout_worlds=worlds_rec,
        thresholds=thresholds,
        n_records=int(n),
        failures=failures,
        warnings=warnings,
    )
    checks["r2_gate"] = _audit_r2_gate_jsonl(
        rows, n=int(n), thresholds=thresholds, failures=failures, warnings=warnings
    )
    noncombat_ante, ante_warnings = _noncombat_ante_jsonl(rows, categories)
    checks["noncombat_ante"] = noncombat_ante
    warnings.extend(ante_warnings)
    gap_summary, gap_warnings = _compute_teacher_student_gap_jsonl(rows, thresholds)
    checks["teacher_student_gap"] = gap_summary
    warnings.extend(gap_warnings)
    if jsonl_selection_policy is not None:
        checks["balanced_extraction_truncation"] = {
            "available": False,
            "reason": "pure_rl_vsr_dataset_uses_vsr_coverage_telemetry",
        }
    else:
        trunc_check, trunc_failures = _balanced_extraction_truncation_check(
            review_report_path,
            total_rows=int(n),
            thresholds=thresholds,
        )
        checks["balanced_extraction_truncation"] = trunc_check
        failures.extend(trunc_failures)
    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
        "summary": {
            "n_records": n,
            "accepted": int(acc_total),
            "acceptance_rate": round(float(acc_total) / float(n), 6),
            "category_counts": cat_counts,
            "row_scopes": {
                "all_rows": {
                    "n_rows": all_scope["n_rows"],
                    "noncombat_sell_joker_count": all_nc["orig_non_sell_to_best_sell"],
                    "noncombat_sell_joker_share": all_nc["orig_non_sell_to_best_sell_share"],
                },
                "accepted_rows": {
                    "n_rows": accepted_scope["n_rows"],
                    "noncombat_sell_joker_count": accepted_scope[
                        "noncombat_sell_joker"
                    ]["orig_non_sell_to_best_sell"],
                    "noncombat_sell_joker_share": accepted_scope[
                        "noncombat_sell_joker"
                    ]["orig_non_sell_to_best_sell_share"],
                },
            },
        },
    }


def audit_exit_dataset(
    path: str | Path,
    *,
    review_report: str | Path | None = None,
    thresholds: ExitDatasetAuditThresholds | None = None,
    exit_seed_max_index: int | None = None,
) -> dict[str, Any]:
    """Run the pre-training ExIt dataset health gate and return a JSON-safe dict."""
    if np is None:
        raise RuntimeError("numpy is required for audit_exit_dataset")
    t0 = time.perf_counter()
    thr = thresholds or ExitDatasetAuditThresholds()
    jsonl_path, npz_path = resolve_dataset_paths(path)
    if not npz_path.exists() and not jsonl_path.exists():
        raise FileNotFoundError(f"exit dataset not found: {_display_path(path)}")
    input_kind = "npz"
    if npz_path.exists():
        arrays = _load_npz_arrays(npz_path)
        resolved_report = _resolve_review_report(npz_path, review_report)
        result = _audit_rows_npz(
            arrays,
            thr,
            review_report_path=resolved_report,
            exit_seed_max_index=exit_seed_max_index,
        )
        dataset_path = npz_path
    else:
        rows = _load_jsonl_rows(jsonl_path)
        resolved_report = _resolve_review_report(jsonl_path, review_report)
        result = _audit_rows_jsonl(
            rows,
            thr,
            exit_seed_max_index=exit_seed_max_index,
            review_report_path=resolved_report,
        )
        dataset_path = jsonl_path
        input_kind = "jsonl"
    elapsed = time.perf_counter() - t0
    result["elapsed_s"] = round(float(elapsed), 6)
    if thr.max_runtime_s > 0.0 and elapsed > float(thr.max_runtime_s):
        result["warnings"].append(
            _issue(
                "runtime_budget_exceeded",
                f"audit took {elapsed:.3f}s > {thr.max_runtime_s:.1f}s budget",
                {"elapsed_s": round(float(elapsed), 6), "max_runtime_s": thr.max_runtime_s},
            )
        )
        if result["status"] == "PASS":
            result["status"] = "WARN"
    report = {
        "schema": SCHEMA_AUDIT,
        "status": result["status"],
        "input": {"kind": input_kind, "name": _display_path(dataset_path)},
        "elapsed_s": result["elapsed_s"],
        "summary": result.get("summary", {}),
        "checks": result.get("checks", {}),
        "warnings": result.get("warnings", []),
        "failures": result.get("failures", []),
    }
    return report


def audit_exit_datasets(
    paths: Sequence[str | Path],
    *,
    review_report: str | Path | None = None,
    thresholds: ExitDatasetAuditThresholds | None = None,
    exit_seed_max_index: int | None = None,
) -> dict[str, Any]:
    """Audit one or more ExIt datasets; single input preserves the flat report schema."""
    paths_list = [Path(p) for p in paths]
    if not paths_list:
        raise ValueError("at least one ExIt dataset path is required")
    if len(paths_list) == 1:
        return audit_exit_dataset(
            paths_list[0],
            review_report=review_report,
            thresholds=thresholds,
            exit_seed_max_index=exit_seed_max_index,
        )
    t0 = time.perf_counter()
    reports = [
        audit_exit_dataset(
            path,
            review_report=review_report,
            thresholds=thresholds,
            exit_seed_max_index=exit_seed_max_index,
        )
        for path in paths_list
    ]
    statuses = [str(r.get("status")) for r in reports]
    status = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    return {
        "schema": "v38_exit_dataset_audit_batch_v1",
        "status": status,
        "n_datasets": len(reports),
        "elapsed_s": round(float(time.perf_counter() - t0), 6),
        "reports": reports,
        "failures": [
            {"dataset": r["input"]["name"], **failure}
            for r in reports
            for failure in (r.get("failures", []) or [])
        ],
        "warnings": [
            {"dataset": r["input"]["name"], **warning}
            for r in reports
            for warning in (r.get("warnings", []) or [])
        ],
    }


def format_human_summary(report: Mapping[str, Any]) -> str:
    summary = report.get("summary", {}) or {}
    lines = [
        f"[exit-audit] status={report.get('status')} records={summary.get('n_records')} "
        f"accepted={summary.get('accepted')} rate={summary.get('acceptance_rate')} "
        f"elapsed={report.get('elapsed_s')}s"
    ]
    checks = report.get("checks", {}) or {}
    cats = checks.get("categories", {}) or {}
    if cats:
        lines.append(
            "categories: "
            + ", ".join(f"{k}={v.get('count')}" for k, v in sorted(cats.items()))
        )
    trans = checks.get("transitions", {}) or {}
    if trans.get("top_best_action_name"):
        lines.append(
            f"top_best_action={trans.get('top_best_action_name')} "
            f"share={trans.get('top_best_action_share')}"
        )
    noncombat_ante = checks.get("noncombat_ante", {}) or {}
    if noncombat_ante.get("available"):
        parts = []
        for cat in NONCOMBAT_ANTE_CATEGORIES:
            st = (noncombat_ante.get("categories") or {}).get(cat) or {}
            parts.append(
                f"{cat}:ante3+={st.get('ante_3_plus_share')}"
            )
        lines.append("noncombat_ante: " + " ".join(parts))
    guard = checks.get("guard_overrides", {}) or {}
    if guard.get("available"):
        lines.append(
            f"guard_overrides={guard.get('value')} "
            f"rollout_worlds={guard.get('rollout_worlds')} "
            f"rate={guard.get('rate')} criterion={guard.get('criterion')} "
            f"max_rate={guard.get('max_guard_override_rate')}"
        )
    gap = checks.get("teacher_student_gap", {}) or {}
    if gap.get("available"):
        lines.append(
            "teacher_student_gap: "
            f"mean_pwin_gain={gap.get('mean_pwin_gain')} "
            f"median_pwin_gain={gap.get('median_pwin_gain')} "
            f"non_top1_override_rate={gap.get('non_top1_override_rate')} "
            f"clear_rate_lift={gap.get('clear_rate_lift')} "
            f"tie_score_ratio_lift={gap.get('tie_score_ratio_lift')}"
        )
    noncombat = checks.get("noncombat_sell_joker", {}) or {}
    if noncombat:
        all_nc = noncombat.get("all_rows") or noncombat
        acc_nc = noncombat.get("accepted_rows")
        lines.append(
            f"noncombat_sell_joker[all_rows]={all_nc.get('best_sell_joker_count')} "
            f"induced={all_nc.get('orig_non_sell_to_best_sell')} "
            f"share={all_nc.get('orig_non_sell_to_best_sell_share')} "
            f"rows={all_nc.get('noncombat_rows')}"
        )
        if isinstance(acc_nc, Mapping):
            lines.append(
                f"noncombat_sell_joker[accepted_rows]={acc_nc.get('best_sell_joker_count')} "
                f"induced={acc_nc.get('orig_non_sell_to_best_sell')} "
                f"share={acc_nc.get('orig_non_sell_to_best_sell_share')} "
                f"rows={acc_nc.get('noncombat_rows')}"
            )
    lines.extend(
        f"FAIL {item.get('code')}: {item.get('message')}"
        for item in (report.get("failures", []) or [])
    )
    lines.extend(
        f"WARN {item.get('code')}: {item.get('message')}"
        for item in (report.get("warnings", []) or [])
    )
    return "\n".join(lines)
