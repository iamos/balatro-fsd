"""Pure JSON sanitization helpers extracted from duplicated per-module versions.

Each helper preserves the exact coercion semantics of the call site it serves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def json_safe_basic(value: Any) -> Any:
    """Convert *value* into a JSON-serializable structure without raising.

    Preserves the live-log-rotator semantics: finite floats pass through,
    non-finite floats become ``None``, Path -> str, mappings/lists/tuples/sets
    recurse, and unknown objects stringify.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe_basic(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_basic(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe_basic(item) for item in value]
    return str(value)


def json_safe_cli(value: Any) -> Any:
    """Convert CLI namespace values to deterministic JSON-safe structures.

    Preserves ``cli_presets`` semantics: Path -> str, dict/list/tuple recurse,
    scalar primitives (including NaN/Inf floats) pass through, else ``str``.
    """
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe_cli(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_cli(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def json_safe_rounded(
    value: Any,
    *,
    digits: int = 6,
    numpy: Any | None = None,
    scrub_text: Callable[[str], str] | None = None,
) -> Any:
    """Sanitize report structures with optional numpy, rounding, and text scrub.

    Preserves the ``postgame_review`` / ``audit_gold_losses`` semantics:
    dict/list/tuple recurse, numpy scalars/arrays normalize, floats round to
    *digits* (non-finite -> ``None``), and strings optionally pass through
    *scrub_text*.
    """
    if isinstance(value, dict):
        return {
            str(k): json_safe_rounded(
                v, digits=digits, numpy=numpy, scrub_text=scrub_text
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            json_safe_rounded(v, digits=digits, numpy=numpy, scrub_text=scrub_text)
            for v in value
        ]
    if numpy is not None and isinstance(value, numpy.ndarray):
        return json_safe_rounded(
            value.tolist(), digits=digits, numpy=numpy, scrub_text=scrub_text
        )
    if numpy is not None and isinstance(value, (numpy.bool_,)):
        return bool(value)
    if numpy is not None and isinstance(value, (numpy.integer,)):
        return int(value)
    if numpy is not None and isinstance(value, (numpy.floating,)):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, digits)
    if isinstance(value, str):
        return scrub_text(value) if scrub_text is not None else value
    return value


def json_safe_public(value: Any) -> Any:
    """Normalize public JSON-compatible values (ability.extra) without mutating input."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        out = float(value)
        return value if math.isfinite(out) else None
    if isinstance(value, Mapping):
        return {str(k): json_safe_public(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_public(v) for v in value]
    return None
