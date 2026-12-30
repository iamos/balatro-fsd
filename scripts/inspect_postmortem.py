#!/usr/bin/env python3
"""Read-only CLI for postmortem jsonl.gz sidecars.

Modes:
  python scripts/inspect_postmortem.py FILE             # summary / measured distributions
                                                         # incl. 4 offline physical effort metrics
  python scripts/inspect_postmortem.py FILE --seed S    # single episode
  python scripts/inspect_postmortem.py FILE --index I   # single episode by index
  python scripts/inspect_postmortem.py FILE --verify-replay
  python scripts/inspect_postmortem.py --diff OLD NEW   # generation comparison
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.diagnostics.eval_breakdowns import (  # noqa: E402
    compute_combat_sell_attribution,
    compute_reroll_boss_audit,
    format_postmortem_audits_text,
)
from balatro_fsd.review.postmortem import (  # noqa: E402
    diff_postmortem,
    format_diff_text,
    format_single_record_text,
    format_summary_text,
    load_postmortem_records,
    normalize_board_snapshot,
    summarize_postmortem,
)
from balatro_fsd.training.obs_versions import OBS_VERSION_V9  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Postmortem .jsonl.gz path(s)")
    parser.add_argument(
        "--summary",
        action="store_true",
        help=(
            "Print summary mode (includes final_blind_score_ratio, "
            "final_hand_effort_current/retained distributions, joker_count_drop, "
            "and effort gap cases)"
        ),
    )
    parser.add_argument("--seed", default=None, help="Single episode by seed")
    parser.add_argument("--index", type=int, default=None, help="Single episode by 0-based index")
    parser.add_argument(
        "--verify-replay",
        action="store_true",
        help="Replay saved action histories in the engine and verify final state bit-exact",
    )
    parser.add_argument(
        "--diff",
        nargs=2,
        metavar=("OLD", "NEW"),
        default=None,
        help="Compare two postmortem files (boss/cause loss delta)",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    return parser


def _display(path: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(_REPO_ROOT))
    except Exception:
        return p.name


def _replay_snapshot(record: dict[str, Any], cache: dict[tuple[Any, ...], Any]) -> dict[str, Any]:
    from balatro_fsd._native import NativeEvalArena

    key = (
        int(record.get("stake", 8)),
        str(record.get("deck", "b_red")),
        record.get("back"),
        str(record.get("obs_version", OBS_VERSION_V9)),
        int(record.get("max_steps", 2000)),
        bool(record.get("stop_on_win", True)),
        bool(record.get("optimize_order", False)),
    )
    arena = cache.get(key)
    if arena is None:
        stake, deck, back, obs_version, max_steps, stop_on_win, optimize_order = key
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="REPLAY_",
            seed_offset=0,
            stake=int(stake),
            n_slots=1,
            n_threads=1,
            max_steps=int(max_steps),
            num_macro_actions=36,
            stop_on_win=bool(stop_on_win),
            optimize_order=bool(optimize_order),
            obs_version=str(obs_version),
            deck=str(deck),
            back=back,
        )
        cache[key] = arena
    actions = record.get("action_history") or []
    action_types = [int(a.get("action_type", 0)) & 0xFF for a in actions]
    entity_slots = [int(a.get("entity_slot", 0)) & 0xFF for a in actions]
    card_masks = [int(a.get("card_mask", 0)) & 0xFFFFFFFF for a in actions]
    target_masks = [int(a.get("target_mask", 0)) & 0xFFFFFFFF for a in actions]
    result = json.loads(
        arena.replay_pointer_actions_json(
            str(record.get("seed", "")),
            action_types,
            entity_slots,
            card_masks,
            target_masks,
        )
    )
    snapshot = result.get("snapshot")
    if not isinstance(snapshot, dict):
        raise RuntimeError("replay returned no snapshot")
    return snapshot


def _f64_bits(value: Any) -> bytes:
    return struct.pack("<d", float(value))


def verify_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    cache: dict[tuple[Any, ...], Any] = {}
    results: list[dict[str, Any]] = []
    matched = 0
    for idx, record in enumerate(records):
        saved = record.get("snapshot") or {}
        mismatch: dict[str, Any] = {}
        try:
            raw = _replay_snapshot(record, cache)
            replay_view = normalize_board_snapshot(raw)
            checks = (
                ("ante", int(saved.get("ante", 0)), int(replay_view.get("ante", 0))),
                ("round", int(saved.get("round", 0)), int(replay_view.get("round", 0))),
                ("dollars", int(saved.get("dollars", 0)), int(replay_view.get("dollars", 0))),
            )
            for name, a, b in checks:
                if a != b:
                    mismatch[name] = {"saved": a, "replay": b}
            saved_score = float(saved.get("score_achieved", 0.0))
            replay_score = float(replay_view.get("score_achieved", 0.0))
            if _f64_bits(saved_score) != _f64_bits(replay_score):
                mismatch["score_achieved"] = {
                    "saved": saved_score,
                    "replay": replay_score,
                }
            if saved.get("blind_name") != replay_view.get("blind_name"):
                mismatch["blind_name"] = {
                    "saved": saved.get("blind_name"),
                    "replay": replay_view.get("blind_name"),
                }
        except Exception as exc:
            mismatch["error"] = f"{type(exc).__name__}: {exc}"
        ok = not mismatch
        if ok:
            matched += 1
        results.append(
            {
                "index": idx,
                "seed": record.get("seed"),
                "matched": ok,
                "mismatches": mismatch,
                "action_count": len(record.get("action_history") or []),
            }
        )
    return {
        "checked": len(records),
        "matched": matched,
        "mismatch": len(records) - matched,
        "mismatches": [r for r in results if not r["matched"]],
        "results": results,
    }


def _verify_text(result: dict[str, Any]) -> str:
    lines = [
        f"=== Postmortem Verify Replay: checked={result['checked']} "
        f"matched={result['matched']} mismatch={result['mismatch']} ==="
    ]
    lines.extend(
        f"  MISMATCH index={item.get('index')} seed={item.get('seed')} "
        f"details={json.dumps(item.get('mismatches'), ensure_ascii=False, sort_keys=True)}"
        for item in result.get("mismatches", [])[:20]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.diff is not None:
            old_path, new_path = args.diff
            old_records = load_postmortem_records(old_path)
            new_records = load_postmortem_records(new_path)
            diff = diff_postmortem(old_records, new_records)
            if args.json:
                print(json.dumps(diff, indent=2, ensure_ascii=False, sort_keys=True))
            else:
                print(
                    f"# old={_display(old_path)} new={_display(new_path)}"
                )
                print(format_diff_text(diff))
            return 0
        if not args.paths:
            parser.print_usage(sys.stderr)
            print("[postmortem] rejected: path required", file=sys.stderr)
            return 2
        if args.verify_replay:
            all_results: list[dict[str, Any]] = []
            for path in args.paths:
                records = load_postmortem_records(path)
                res = verify_records(records)
                res["file"] = _display(path)
                all_results.append(res)
            overall = {
                "checked": sum(r["checked"] for r in all_results),
                "matched": sum(r["matched"] for r in all_results),
                "mismatch": sum(r["mismatch"] for r in all_results),
                "files": all_results,
            }
            if args.json:
                print(json.dumps(overall, indent=2, ensure_ascii=False, sort_keys=True))
            else:
                for path, res in zip(args.paths, all_results, strict=True):
                    print(f"# {_display(path)}")
                    print(_verify_text(res))
                print(
                    f"TOTAL checked={overall['checked']} matched={overall['matched']} "
                    f"mismatch={overall['mismatch']}"
                )
            return 0 if overall["mismatch"] == 0 else 1
        if len(args.paths) != 1:
            print("[postmortem] rejected: exactly one path required", file=sys.stderr)
            return 2
        path = args.paths[0]
        records = load_postmortem_records(path)
        if args.seed is not None or args.index is not None:
            matches: list[tuple[int, dict[str, Any]]] = []
            for idx, rec in enumerate(records):
                if args.seed is not None and str(rec.get("seed")) != str(args.seed):
                    continue
                if args.index is not None and idx != int(args.index):
                    continue
                matches.append((idx, rec))
            if not matches:
                print("[postmortem] rejected: episode not found", file=sys.stderr)
                return 2
            idx, rec = matches[0]
            payload = dict(rec)
            payload["_index"] = idx
            if args.json:
                print(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
            else:
                print(format_single_record_text(payload))
            return 0
        summary = summarize_postmortem(records)
        summary["reroll_boss_audit"] = compute_reroll_boss_audit(records)
        summary["combat_sell_attribution"] = compute_combat_sell_attribution(records)
        summary["file"] = _display(path)
        if args.json:
            print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
        else:
            print(f"# {_display(path)}")
            print(format_summary_text(summary))
            print(
                format_postmortem_audits_text(
                    summary["reroll_boss_audit"],
                    summary["combat_sell_attribution"],
                )
            )
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"[postmortem] rejected: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
