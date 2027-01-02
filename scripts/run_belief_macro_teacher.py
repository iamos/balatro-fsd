#!/usr/bin/env python3
"""Offline CLI for Belief-Aware Macro Value Teacher dataset generation.

Enforces:
- ``EXIT_TRAIN_`` seed prefix isolation (blocks ``GOLD_HOLDOUT*`` / ``SEALED_HOLDOUT*``).
- Mandatory ``val_ece_pwin < 0.03`` calibration entry gate via ``--calibration-json``.
- ``belief_k >= 16`` paired-CRN independent public-state belief reseeding.
- Exports validated ``BeliefMacroRecord`` datasets to ``.jsonl`` and/or ``.npz``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from balatro_fsd.search.belief_macro_spec import (
    DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES,
    MAX_ENTRY_VAL_ECE_PWIN,
    MIN_BELIEF_SAMPLES,
    BeliefMacroRecord,
    check_entry_calibration_gate,
    validate_search_seed_prefix,
)
from balatro_fsd.search.belief_macro_teacher import (
    BeliefMacroTeacherConfig,
    BeliefMacroTeacherDriver,
    save_belief_macro_records_jsonl,
    save_belief_macro_records_npz,
)
from balatro_fsd.training.obs_versions import (
    OBS_VERSION_AUTO_CHOICES,
    OBS_VERSION_V11,
    normalize_obs_version,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run offline Belief-Aware Macro Value Teacher (Phase D Pillar 2)."
    )
    parser.add_argument(
        "--seed-prefix",
        default="EXIT_TRAIN_",
        help="Allowed seed prefix (default: EXIT_TRAIN_).",
    )
    parser.add_argument("--seeds-start", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--deck", default="b_red")
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--horizon-antes", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--belief-k", type=int, default=MIN_BELIEF_SAMPLES)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--max-play-actions", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--budget-ms", type=float, default=15000.0)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument(
        "--obs-version",
        default="auto",
        choices=OBS_VERSION_AUTO_CHOICES,
    )
    parser.add_argument("--rayon-threads", type=int, default=2)
    parser.add_argument("--teacher-id", default="belief_macro_teacher_v1")
    parser.add_argument(
        "--calibration-json",
        required=True,
        help="JSON containing val_ece_by_deck (and optional bias/Platt metadata).",
    )
    parser.add_argument(
        "--snapshots-jsonl",
        default=None,
        help="Optional JSONL of captured public snapshots to evaluate.",
    )
    parser.add_argument("--out-jsonl", default=None)
    parser.add_argument("--out-npz", default=None)
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_calibration_payload(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("calibration-json must contain a JSON object")
    if "val_ece_by_deck" not in data or not isinstance(data["val_ece_by_deck"], dict):
        raise ValueError("calibration-json must include object field 'val_ece_by_deck'")
    return data


def _validate_seed_range(
    seed_prefix: str, seeds_start: int, num_seeds: int
) -> list[str]:
    if num_seeds < 1:
        raise ValueError(f"--num-seeds must be >= 1, got {num_seeds}")
    seeds: list[str] = []
    for idx in range(seeds_start, seeds_start + num_seeds):
        candidate = f"{seed_prefix}{idx}"
        seeds.append(
            validate_search_seed_prefix(
                candidate, allowed_prefixes=DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES
            )
        )
    return seeds


def _load_snapshots_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            item = json.loads(text)
            if not isinstance(item, dict):
                raise ValueError(f"Line {line_no} in snapshots-jsonl is not an object")
            if "seed" in item:
                validate_search_seed_prefix(str(item["seed"]))
            rows.append(item)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Enforce strict seed prefix isolation before loading any snapshots.
    seeds = _validate_seed_range(args.seed_prefix, args.seeds_start, args.num_seeds)

    cal = _load_calibration_payload(args.calibration_json)
    passed, reasons = check_entry_calibration_gate(
        cal["val_ece_by_deck"],
        mean_pred_by_deck=cal.get("mean_pred_by_deck"),
        target_rate_by_deck=cal.get("target_rate_by_deck"),
        max_ece=MAX_ENTRY_VAL_ECE_PWIN,
    )
    if not passed:
        print(
            "[belief-macro-teacher] calibration gate BLOCKED: " + "; ".join(reasons),
            file=sys.stderr,
        )
        return 2

    requested_obs = str(args.obs_version).strip().lower()
    resolved_obs = (
        OBS_VERSION_V11 if requested_obs == "auto" else normalize_obs_version(requested_obs)
    )
    cfg = BeliefMacroTeacherConfig(
        horizon_antes=int(args.horizon_antes),
        belief_k=int(args.belief_k),
        max_candidates=int(args.max_candidates),
        max_play_actions=int(args.max_play_actions),
        max_steps=int(args.max_steps),
        budget_ms=float(args.budget_ms),
        temperature=float(args.temperature),
        obs_version=resolved_obs,
        rayon_threads=int(args.rayon_threads),
        teacher_id=str(args.teacher_id),
        platt_a=cal.get("platt_a"),
        platt_b=cal.get("platt_b"),
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "seed_count": len(seeds),
                    "first_seed": seeds[0],
                    "last_seed": seeds[-1],
                    "mode": cfg.mode_string,
                    "belief_k": cfg.belief_k,
                    "device": args.device,
                    "platt_enabled": cfg.platt_a is not None,
                },
                sort_keys=True,
            )
        )
        return 0

    if not args.snapshots_jsonl:
        print(
            "[belief-macro-teacher] --snapshots-jsonl is required unless --dry-run",
            file=sys.stderr,
        )
        return 2

    snapshots = _load_snapshots_jsonl(args.snapshots_jsonl)
    driver = BeliefMacroTeacherDriver(
        cfg,
        val_ece_by_deck=cal["val_ece_by_deck"],
        mean_pred_by_deck=cal.get("mean_pred_by_deck"),
        target_rate_by_deck=cal.get("target_rate_by_deck"),
    )
    records: list[BeliefMacroRecord] = []

    def _uniform_fallback_leaf(_obs: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(
            "Batch live leaf evaluator requires a checkpoint runner; "
            "provide precomputed snapshots via BeliefMacroTeacherDriver API."
        )

    for idx, row in enumerate(snapshots):
        snap_json = row.get("snapshot_json")
        if not isinstance(snap_json, str):
            snap_json = json.dumps(row.get("snapshot", {}), separators=(",", ":"))
        rec = driver.evaluate_snapshot(
            seed=str(row.get("seed", seeds[0])),
            snapshot_json=snap_json,
            legal_action_types=row.get("legal_action_types", ()),
            candidate_actions=row.get("candidate_actions", ()),
            leaf_evaluator=_uniform_fallback_leaf,
            deck=str(row.get("deck", args.deck)),
            stake=int(row.get("stake", args.stake)),
            seed_index=idx,
            decision_index=int(row.get("decision_index", idx)),
        )
        if rec is not None:
            records.append(rec)

    if args.out_jsonl:
        save_belief_macro_records_jsonl(args.out_jsonl, records)
    if args.out_npz:
        save_belief_macro_records_npz(args.out_npz, records)
    print(f"[belief-macro-teacher] saved {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
