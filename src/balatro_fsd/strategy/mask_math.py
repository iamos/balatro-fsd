"""Pure mask bit/selection math shared by strategy, bridge, and metadata code.

All formulas preserve the exact bit-level behavior of their original locations;
historical private names are re-exported/aliased from those modules.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

MASK_WIDTH_U16 = 16
MASK_U16 = 0xFFFF


def masked_log_softmax_1d(logits: Any, mask: Any) -> Any:
    """Numpy fp64 masked log-softmax (1-D)."""
    import numpy as np

    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if x.shape != m.shape:
        raise ValueError(f"logits/mask shape mismatch: {x.shape} vs {m.shape}")
    out = np.full(x.shape, -math.inf, dtype=np.float64)
    if not bool(np.any(m)):
        return out
    valid = x[m]
    vmax = float(np.max(valid))
    if not math.isfinite(vmax):
        out[m] = -math.inf
        return out
    exps = np.exp(valid - vmax)
    lse = vmax + math.log(float(np.sum(exps)))
    out[m] = valid - lse
    return out


def masked_log_softmax_rows(logits: Any, mask: Any) -> Any:
    """Numpy fp64 masked log-softmax row-wise (2-D)."""
    import numpy as np

    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if x.shape != m.shape:
        raise ValueError(f"logits/mask shape mismatch: {x.shape} vs {m.shape}")
    out = np.full(x.shape, -math.inf, dtype=np.float64)
    for row in range(x.shape[0]):
        xr = x[row]
        mr = m[row]
        if not bool(np.any(mr)):
            continue
        valid = xr[mr]
        vmax = float(np.max(valid))
        if not math.isfinite(vmax):
            out[row, mr] = -math.inf
            continue
        exps = np.exp(valid - vmax)
        lse = vmax + math.log(float(np.sum(exps)))
        out[row, mr] = valid - lse
    return out


def bitmask_to_indices(mask_u16: int, *, width: int = MASK_WIDTH_U16) -> list[int]:
    """Decode a low-*width*-bit mask into sorted set-bit indices."""
    m = int(mask_u16) & MASK_U16
    return [i for i in range(width) if (m >> i) & 1]


def indices_to_bitmask(indices: Iterable[int], *, width: int = MASK_WIDTH_U16) -> int:
    """Encode in-range indices into a bitmask (out-of-range indices ignored)."""
    m = 0
    for i in indices:
        if 0 <= i < width:
            m |= 1 << i
    return m


def safe_mask_int_set(mask: Mapping[str, Any] | None, key: str) -> set[int]:
    if not isinstance(mask, Mapping):
        return set()
    raw = mask.get(key)
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return set()
    out: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if item >= 0:
            out.add(int(item))
    return out


def safe_mask_int_list(mask: Mapping[str, Any] | None, key: str) -> list[int]:
    if not isinstance(mask, Mapping):
        return []
    raw = mask.get(key)
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if item >= 0:
            out.append(int(item))
    return out


def safe_choice_index_set(mask: Mapping[str, Any] | None, key: str) -> set[int]:
    if not isinstance(mask, Mapping):
        return set()
    raw = mask.get(key)
    if not isinstance(raw, (list, tuple)):
        return set()
    out: set[int] = set()
    for choice in raw:
        if not isinstance(choice, Mapping):
            continue
        idx = choice.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            continue
        if idx >= 0:
            out.add(int(idx))
    return out
