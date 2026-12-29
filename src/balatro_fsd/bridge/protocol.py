"""Shared bridge protocol constants, strict JSON parsing, and value coercion.

All public constants/helpers are re-exported from their original bridge modules
so existing imports remain valid.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from balatro_fsd.schema import SCHEMA_VERSION as SCHEMA_VERSION
from balatro_fsd.schema import PhaseKind

PLAYER_VIEW_FORMAT = "jackdaw.player_view/1"
PLAYER_VIEW_PHASES = frozenset(phase.value for phase in PhaseKind)
ACTIVE_PHASES = PLAYER_VIEW_PHASES - {"game_over"}

DEFAULT_EXPORTER_HOST = "127.0.0.1"
DEFAULT_EXPORTER_PORT = 47830
DEFAULT_MAX_LINE_BYTES = 1024 * 1024


def reject_json_constant(token: str) -> Any:
    """Reject non-standard JSON constants (NaN/Infinity/-Infinity)."""
    raise ValueError(f"non-standard JSON constant not allowed: {token}")


def parse_json_strict(text: str) -> Any:
    """Parse JSON while rejecting non-standard NaN/Infinity constants."""
    return json.loads(text, parse_constant=reject_json_constant)


def as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def to_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if not math.isfinite(out) or abs(out) > 1.0e12:
        return int(default)
    try:
        return int(round(out))
    except (ValueError, OverflowError):
        return int(default)


def to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off", "", "none", "null"):
            return False
    return bool(default)


def to_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)
