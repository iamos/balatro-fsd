#!/usr/bin/env python3
"""Pre-training ExIt dataset health gate (CPU-only, <10s target).

Usage:
  python scripts/audit_exit_dataset.py dataset.npz [dataset2.npz ...] \
      [--out audit.json] [--strict thresholds...]

Exit codes:
  0 = PASS or WARN (use --fail-on-warn to treat warnings as failure)
  1 = FAIL (poisoned dataset / integrity violation)
  2 = usage or load error
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.review.exit_dataset_audit import (  # noqa: E402
    ExitDatasetAuditThresholds,
    audit_exit_datasets,
    format_human_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-fast pre-training health gate for ExIt NPZ/JSONL datasets: "
            "NaN/Inf, valid_mask invalid rate, aborted_frac, guard_overrides, "
            "seed isolation, action collapse, non-combat SellJoker surge, and "
            "Teacher-Student Gap saturation (TEACHER_GAP_LOW)."
        )
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="One or more ExIt dataset .npz or .jsonl paths",
    )
    parser.add_argument(
        "--dataset",
        dest="dataset_opts",
        action="append",
        default=[],
        help="Alternative flag form for a dataset path (repeatable)",
    )
    parser.add_argument(
        "--review-report",
        default=None,
        help="Optional postgame review report JSON containing pool_guard_overrides",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write the JSON audit report",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Print compact JSON only without pretty indentation",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Print a short human summary instead of JSON",
    )
    parser.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="Return exit code 1 when any warning is present",
    )
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=None,
        help="Optional upper bound for EXIT_TRAIN seed indices (e.g. 3999)",
    )
    parser.add_argument("--max-runtime-s", type=float, default=10.0)
    parser.add_argument("--min-records", type=int, default=1)
    parser.add_argument("--max-invalid-rate-overall", type=float, default=0.05)
    parser.add_argument("--max-invalid-rate-per-action", type=float, default=0.15)
    parser.add_argument("--min-action-invalid-samples", type=int, default=20)
    parser.add_argument("--max-aborted-frac-mean", type=float, default=0.05)
    parser.add_argument("--max-aborted-frac-max", type=float, default=0.25)
    parser.add_argument(
        "--max-guard-overrides",
        type=int,
        default=0,
        help=(
            "Legacy raw-count guard_override threshold used only when "
            "pool_rollout_worlds denominator is missing or <=0 (default 0)."
        ),
    )
    parser.add_argument(
        "--max-guard-override-rate",
        type=float,
        default=0.05,
        help=(
            "Maximum allowed pool_guard_overrides / pool_rollout_worlds rate "
            "(default 0.05 = 5 percent)."
        ),
    )
    parser.add_argument("--noncombat-sell-warn-count", type=int, default=5)
    parser.add_argument("--noncombat-sell-warn-share", type=float, default=0.01)
    parser.add_argument("--noncombat-sell-fail-count", type=int, default=50)
    parser.add_argument("--noncombat-sell-fail-share", type=float, default=0.05)
    parser.add_argument("--max-best-action-share-warn", type=float, default=0.65)
    parser.add_argument("--max-top-transition-share-warn", type=float, default=0.90)
    parser.add_argument("--max-category-transition-share-warn", type=float, default=0.98)
    parser.add_argument("--min-teacher-gap-samples", type=int, default=20)
    parser.add_argument("--min-mean-pwin-gain-warn", type=float, default=0.01)
    parser.add_argument("--min-non-top1-override-rate-warn", type=float, default=0.10)
    parser.add_argument("--teacher-gap-tie-pwin-eps", type=float, default=1.0e-4)
    parser.add_argument(
        "--min-lost-seed-coverage",
        type=float,
        default=0.80,
        help=(
            "Large-scale balanced-extraction review minimum lost-seed coverage "
            "(default 0.80; lower for small smoke/unit flows)."
        ),
    )
    parser.add_argument(
        "--min-balanced-total-rows",
        type=int,
        default=1000,
        help=(
            "Large-scale balanced-extraction review minimum total dataset rows "
            "(default 1000; lower for small smoke/unit flows)."
        ),
    )
    parser.add_argument(
        "--balanced-scale-min-seeds",
        type=int,
        default=500,
        help=(
            "Review scale (max of config.num_seeds and lost_seeds_total) at which "
            "the balanced-extraction truncation gate is enforced (default 500)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    datasets = [str(p) for p in args.datasets] + [
        str(p) for p in args.dataset_opts
    ]
    if not datasets:
        parser.print_usage(sys.stderr)
        print("[exit-audit] rejected: dataset path required", file=sys.stderr)
        return 2
    thresholds = ExitDatasetAuditThresholds(
        min_records=max(0, int(args.min_records)),
        max_invalid_rate_overall=float(args.max_invalid_rate_overall),
        max_invalid_rate_per_action=float(args.max_invalid_rate_per_action),
        min_action_invalid_samples=max(0, int(args.min_action_invalid_samples)),
        max_aborted_frac_mean=float(args.max_aborted_frac_mean),
        max_aborted_frac_max=float(args.max_aborted_frac_max),
        max_guard_overrides=max(0, int(args.max_guard_overrides)),
        max_guard_override_rate=max(0.0, float(args.max_guard_override_rate)),
        noncombat_sell_warn_count=max(0, int(args.noncombat_sell_warn_count)),
        noncombat_sell_warn_share=float(args.noncombat_sell_warn_share),
        noncombat_sell_fail_count=max(0, int(args.noncombat_sell_fail_count)),
        noncombat_sell_fail_share=float(args.noncombat_sell_fail_share),
        max_best_action_share_warn=float(args.max_best_action_share_warn),
        max_top_transition_share_warn=float(args.max_top_transition_share_warn),
        max_category_transition_share_warn=float(
            args.max_category_transition_share_warn
        ),
        min_teacher_gap_samples=max(0, int(args.min_teacher_gap_samples)),
        min_mean_pwin_gain_warn=float(args.min_mean_pwin_gain_warn),
        min_non_top1_override_rate_warn=float(
            args.min_non_top1_override_rate_warn
        ),
        teacher_gap_tie_pwin_eps=float(args.teacher_gap_tie_pwin_eps),
        max_runtime_s=float(args.max_runtime_s),
        min_lost_seed_coverage=float(args.min_lost_seed_coverage),
        min_balanced_total_rows=max(0, int(args.min_balanced_total_rows)),
        balanced_scale_min_seeds=max(0, int(args.balanced_scale_min_seeds)),
    )
    try:
        payload: dict[str, Any] = audit_exit_datasets(
            datasets,
            review_report=args.review_report,
            thresholds=thresholds,
            exit_seed_max_index=(
                None
                if args.exit_seed_max_index is None
                else int(args.exit_seed_max_index)
            ),
        )
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"[exit-audit] rejected: {exc}", file=sys.stderr)
        return 2
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.human:
        if "reports" in payload:
            for report in payload["reports"]:
                print(f"== {report.get('input', {}).get('name')} ==")
                print(format_human_summary(report))
        else:
            print(format_human_summary(payload))
    else:
        print(
            json.dumps(
                payload,
                indent=None if args.json_only else 2,
                ensure_ascii=False,
                sort_keys=bool(args.json_only),
            )
        )
    if payload["status"] == "FAIL":
        return 1
    if payload["status"] == "WARN" and bool(args.fail_on_warn):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
