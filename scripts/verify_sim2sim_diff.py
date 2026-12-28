#!/usr/bin/env python3
"""Sim-to-Sim/Real diff for captured PlayerView snapshots vs simulator state.

Reads a captured ``jackdaw.player_view/1`` JSON document (live companion
exporter or atomic fallback file) and a simulator state (canonical fixture
wrapper ``{"snapshot": ..., "mask": ...}``, a plain ``StateSnapshot`` JSON, or
a simulator PlayerView JSON). The captured view is converted through the same
canonical public-state adapter path and compared field by field. Internal
hidden card ``sort_id`` values are ignored by default (PlayerView deliberately
exposes only opaque card ids; use ``--compare-sort-id`` to include them).

Exit codes: 0 match, 1 field differences or invalid PlayerView contract,
2 unreadable input / invalid CLI arguments. CPU-only, stdlib-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from balatro_fsd.bridge.player_view_adapter import (  # noqa: E402
    PLAYER_VIEW_FORMAT,
    PlayerViewAdapter,
    PlayerViewTranslationError,
    normalize_mask_dict,
    normalize_snapshot_dict,
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not allowed: {token}")


def _display_path(path: str | Path) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(_REPO_ROOT).as_posix()
    except Exception:
        return p.name


def _load_json_payload(path: str | Path) -> Any:
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{_display_path(path)}: not valid UTF-8") from exc
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as first_exc:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            try:
                return json.loads(lines[-1], parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"{_display_path(path)}: invalid JSON: {exc}"
                ) from exc
        raise ValueError(
            f"{_display_path(path)}: empty/invalid JSON: {first_exc}"
        ) from first_exc


def load_player_view(path: str | Path) -> dict[str, Any]:
    payload = _load_json_payload(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{_display_path(path)}: PlayerView root must be an object")
    if payload.get("format") != PLAYER_VIEW_FORMAT:
        raise ValueError(
            f"{_display_path(path)}: expected format {PLAYER_VIEW_FORMAT!r}, "
            f"got {payload.get('format')!r}"
        )
    return dict(payload)


def load_simulator_state(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    payload = _load_json_payload(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{_display_path(path)}: simulator state must be an object")
    if payload.get("format") == PLAYER_VIEW_FORMAT:
        snapshot, mask = PlayerViewAdapter().translate(payload)
        return (
            normalize_snapshot_dict(snapshot),
            normalize_mask_dict(mask),
        )
    if "snapshot" in payload:
        raw_snapshot = payload.get("snapshot")
        if not isinstance(raw_snapshot, Mapping):
            raise ValueError(f"{_display_path(path)}: snapshot must be an object")
        if raw_snapshot.get("format") == PLAYER_VIEW_FORMAT:
            snapshot, mask = PlayerViewAdapter().translate(raw_snapshot)
            return (normalize_snapshot_dict(snapshot), normalize_mask_dict(mask))
        snapshot = normalize_snapshot_dict(raw_snapshot)
        raw_mask = payload.get("mask")
        mask = normalize_mask_dict(raw_mask) if isinstance(raw_mask, Mapping) else None
        return (snapshot, mask)
    if "schema_version" in payload and "phase" in payload:
        return (normalize_snapshot_dict(payload), None)
    raise ValueError(
        f"{_display_path(path)}: unrecognized simulator state (expected fixture "
        "wrapper, StateSnapshot, or jackdaw.player_view/1)"
    )


@dataclass(slots=True)
class FieldDifference:
    path: str
    kind: str  # "missing" | "extra" | "mismatch"
    simulator: Any = None
    captured: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "simulator": self.simulator,
            "captured": self.captured,
        }


@dataclass(slots=True)
class Sim2SimDiffResult:
    ok: bool
    player_view: str
    sim_state: str
    compared_fields: int = 0
    differences: list[FieldDifference] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    adapted: dict[str, Any] | None = None

    @property
    def counts(self) -> dict[str, int]:
        counts = {"missing": 0, "extra": 0, "mismatch": 0}
        for diff in self.differences:
            counts[diff.kind] = counts.get(diff.kind, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "player_view": self.player_view,
            "sim_state": self.sim_state,
            "compared_fields": self.compared_fields,
            "counts": self.counts,
            "differences": [diff.to_dict() for diff in self.differences],
            "errors": list(self.errors),
        }


def _scalar_equal(a: Any, b: Any, float_tol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if float_tol <= 0.0:
            return float(a) == float(b)
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=float_tol)
    return a == b


def diff_values(
    simulator: Any,
    captured: Any,
    *,
    path: str,
    float_tol: float = 1e-6,
    differences: list[FieldDifference],
) -> int:
    """Recursively diff simulator (expected) vs captured; return compared leaf count."""
    if isinstance(simulator, Mapping) and isinstance(captured, Mapping):
        compared = 0
        sim_keys = set(simulator.keys())
        cap_keys = set(captured.keys())
        for key in sorted(sim_keys | cap_keys, key=str):
            child_path = f"{path}.{key}" if path else str(key)
            if key not in captured:
                differences.append(
                    FieldDifference(
                        path=child_path,
                        kind="missing",
                        simulator=simulator[key],
                        captured=None,
                    )
                )
                compared += 1
            elif key not in simulator:
                differences.append(
                    FieldDifference(
                        path=child_path,
                        kind="extra",
                        simulator=None,
                        captured=captured[key],
                    )
                )
                compared += 1
            else:
                compared += diff_values(
                    simulator[key],
                    captured[key],
                    path=child_path,
                    float_tol=float_tol,
                    differences=differences,
                )
        return compared
    if isinstance(simulator, (list, tuple)) and isinstance(captured, (list, tuple)):
        compared = 0
        sim_len, cap_len = len(simulator), len(captured)
        for i in range(max(sim_len, cap_len)):
            child_path = f"{path}[{i}]"
            if i >= cap_len:
                differences.append(
                    FieldDifference(
                        path=child_path,
                        kind="missing",
                        simulator=simulator[i],
                        captured=None,
                    )
                )
                compared += 1
            elif i >= sim_len:
                differences.append(
                    FieldDifference(
                        path=child_path,
                        kind="extra",
                        simulator=None,
                        captured=captured[i],
                    )
                )
                compared += 1
            else:
                compared += diff_values(
                    simulator[i],
                    captured[i],
                    path=child_path,
                    float_tol=float_tol,
                    differences=differences,
                )
        return compared
    if isinstance(simulator, Mapping) or isinstance(captured, Mapping):
        differences.append(
            FieldDifference(path=path, kind="mismatch", simulator=simulator, captured=captured)
        )
        return 1
    if isinstance(simulator, (list, tuple)) or isinstance(captured, (list, tuple)):
        differences.append(
            FieldDifference(path=path, kind="mismatch", simulator=simulator, captured=captured)
        )
        return 1
    if not _scalar_equal(simulator, captured, float_tol):
        differences.append(
            FieldDifference(path=path, kind="mismatch", simulator=simulator, captured=captured)
        )
    return 1


def _normalize_hidden_identity(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Ignore internal hidden sort ids (PlayerView names cards by opaque ids)."""
    normalized = copy.deepcopy(dict(snapshot))
    for area in ("hand", "jokers", "consumables"):
        cards = normalized.get(area)
        if isinstance(cards, list):
            for card in cards:
                if isinstance(card, dict) and "sort_id" in card:
                    card["sort_id"] = 0
    return normalized


def verify_sim2sim(
    player_view_path: str | Path,
    sim_state_path: str | Path,
    *,
    float_tol: float = 1e-6,
    compare_mask: bool = True,
    compare_sort_id: bool = False,
) -> Sim2SimDiffResult:
    """Compare a captured PlayerView with simulator state; input errors raise ValueError/OSError."""
    if not math.isfinite(float_tol) or float_tol < 0.0:
        raise ValueError("float_tol must be a finite number >= 0")
    player_display = _display_path(player_view_path)
    sim_display = _display_path(sim_state_path)
    result = Sim2SimDiffResult(ok=False, player_view=player_display, sim_state=sim_display)
    view = load_player_view(player_view_path)
    try:
        captured_snapshot, captured_mask = PlayerViewAdapter().translate(view)
    except PlayerViewTranslationError as exc:
        result.errors.append(str(exc))
        for issue in exc.issues:
            issue_path = str(issue.get("path", "$"))
            kind = "missing" if issue.get("kind") == "missing" else "mismatch"
            result.differences.append(
                FieldDifference(
                    path=f"player_view.{issue_path}",
                    kind=kind,
                    simulator="<required public field>" if kind == "missing" else None,
                    captured=None,
                )
            )
        if not result.differences:
            result.differences.append(
                FieldDifference(
                    path="player_view",
                    kind="mismatch",
                    simulator="valid jackdaw.player_view/1",
                    captured=None,
                )
            )
        return result
    captured_snapshot = normalize_snapshot_dict(captured_snapshot)
    captured_mask = normalize_mask_dict(captured_mask)
    result.adapted = {"snapshot": captured_snapshot, "mask": captured_mask}

    sim_snapshot, sim_mask = load_simulator_state(sim_state_path)
    if not compare_sort_id:
        sim_snapshot = _normalize_hidden_identity(sim_snapshot)
        captured_snapshot = _normalize_hidden_identity(captured_snapshot)
    differences: list[FieldDifference] = []
    compared = diff_values(
        sim_snapshot,
        captured_snapshot,
        path="snapshot",
        float_tol=float_tol,
        differences=differences,
    )
    if compare_mask and sim_mask is not None:
        compared += diff_values(
            sim_mask,
            captured_mask,
            path="mask",
            float_tol=float_tol,
            differences=differences,
        )
    result.differences = differences
    result.compared_fields = compared
    result.ok = not differences and not result.errors
    return result


def _format_value(value: Any, limit: int = 160) -> str:
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        text = repr(value)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def format_diff_text(result: Sim2SimDiffResult) -> str:
    counts = result.counts
    if result.ok:
        return (
            f"[PASS] sim2sim diff: {result.player_view} vs {result.sim_state} "
            f"({result.compared_fields} fields compared, 0 differences)"
        )
    head = (
        f"[FAIL] sim2sim diff: {result.player_view} vs {result.sim_state} "
        f"({result.compared_fields} fields compared, "
        f"missing={counts.get('missing', 0)} extra={counts.get('extra', 0)} "
        f"mismatch={counts.get('mismatch', 0)})"
    )
    lines = [head]
    for error in result.errors:
        lines.append(f"  [ERROR] {error}")
    for diff in result.differences:
        if diff.kind == "missing":
            lines.append(
                f"  [MISSING] {diff.path}: simulator={_format_value(diff.simulator)} "
                "captured=<missing>"
            )
        elif diff.kind == "extra":
            lines.append(
                f"  [EXTRA] {diff.path}: simulator=<absent> "
                f"captured={_format_value(diff.captured)}"
            )
        else:
            lines.append(
                f"  [MISMATCH] {diff.path}: simulator={_format_value(diff.simulator)} "
                f"captured={_format_value(diff.captured)}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--player-view",
        required=True,
        help="Captured jackdaw.player_view/1 JSON (or last NDJSON line) path",
    )
    parser.add_argument(
        "--sim-state",
        required=True,
        help="Simulator fixture wrapper, StateSnapshot JSON, or simulator PlayerView path",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument(
        "--float-tol",
        type=float,
        default=1e-6,
        help="Absolute float tolerance for numeric fields (default 1e-6)",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Compare snapshots only, skip simulator ActionMask",
    )
    parser.add_argument(
        "--compare-sort-id",
        action="store_true",
        help=(
            "Compare internal card sort_id values (default: ignored because "
            "jackdaw.player_view/1 replaces hidden sort ids with opaque card ids)"
        ),
    )
    parser.add_argument(
        "--save-adapted",
        default=None,
        help="Atomically save translated captured {snapshot, mask} JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not math.isfinite(args.float_tol) or args.float_tol < 0.0:
        if args.json:
            print(json.dumps({"ok": False, "errors": ["float_tol must be finite >= 0"]}))
        else:
            print("[FAIL] verify_sim2sim_diff: --float-tol must be finite >= 0", file=sys.stderr)
        return 2
    try:
        result = verify_sim2sim(
            args.player_view,
            args.sim_state,
            float_tol=args.float_tol,
            compare_mask=not args.no_mask,
            compare_sort_id=args.compare_sort_id,
        )
    except (OSError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "errors": [str(exc)]}, sort_keys=True))
        else:
            print(f"[FAIL] verify_sim2sim_diff: {exc}", file=sys.stderr)
        return 2
    if args.save_adapted and result.adapted is not None:
        from balatro_fsd.bridge.companion_stream import write_atomic_json

        write_atomic_json(args.save_adapted, result.adapted)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        print(format_diff_text(result))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
