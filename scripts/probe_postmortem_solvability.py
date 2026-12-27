#!/usr/bin/env python3
"""CPU-only enrichment of postmortem jsonl.gz with solvable/unsolvable probe."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.review.postmortem import (  # noqa: E402
    load_postmortem_records,
    summarize_postmortem,
    write_postmortem_record,
)
from balatro_fsd.review.postmortem_probe import (  # noqa: E402
    probe_postmortem_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Input postmortem .jsonl.gz")
    parser.add_argument("--checkpoint", required=True, help="Review checkpoint (CPU)")
    parser.add_argument("--out", required=True, help="Output enriched .jsonl.gz")
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--candidates-m", type=int, default=4)
    parser.add_argument("--horizon-play-actions", type=int, default=8)
    parser.add_argument("--horizon-steps", type=int, default=96)
    parser.add_argument("--budget-ms", type=float, default=60000.0)
    parser.add_argument("--use-ema", action="store_true", default=False)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--decision-position",
        choices=("blind_entry", "final"),
        default="blind_entry",
        help=(
            "Decision state to probe: blind_entry = first selecting_hand of the "
            "death blind (default), final = last recorded decision."
        ),
    )
    parser.add_argument(
        "--no-physics-candidate",
        action="store_true",
        default=False,
        help="Disable top-physics PlayHand candidate injection (default: included).",
    )
    parser.add_argument("--json-summary-out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        records = load_postmortem_records(args.input)
        if args.limit is not None:
            records = records[: max(0, int(args.limit))]
        enriched = probe_postmortem_records(
            records,
            checkpoint=args.checkpoint,
            rollouts=int(args.rollouts),
            candidates_m=int(args.candidates_m),
            horizon_play_actions=int(args.horizon_play_actions),
            horizon_steps=int(args.horizon_steps),
            budget_ms=float(args.budget_ms),
            use_ema=bool(args.use_ema),
            torch_threads=int(args.torch_threads),
            device="cpu",
            decision_position=str(args.decision_position),
            include_physics_candidate=not bool(args.no_physics_candidate),
        )
    except Exception as exc:
        print(f"[solvability-probe] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    if out_path.parent != Path(""):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        for record in enriched:
            write_postmortem_record(fh, record)
    summary = summarize_postmortem(enriched)
    if args.json_summary_out:
        out_summary = Path(args.json_summary_out)
        if out_summary.parent != Path(""):
            out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
