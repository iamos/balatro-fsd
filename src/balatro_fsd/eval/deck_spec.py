"""Single-source-of-truth definitions for Balatro's 15 decks and 8 stakes."""

from __future__ import annotations

import math
from collections.abc import Sequence

ALL_15_DECKS: tuple[str, ...] = (
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
)

CANONICAL_STAKES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)


def parse_deck_mixture(spec: str | None) -> list[tuple[str, float]] | None:
    """Parse ``--deck-mixture`` like ``"b_red:0.4,b_blue:0.15,..."``.

    Validates non-empty deck keys and positive finite numeric weights; rejects
    booleans, negative/zero/NaN/Inf weights, and malformed pairs. Returns ``None``
    when omitted or empty/whitespace-only.
    """
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError(f"--deck-mixture must be a string or None, got {spec!r}")
    raw_spec = str(spec).strip()
    if not raw_spec:
        return None
    entries: list[tuple[str, float]] = []
    for raw in raw_spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid deck mixture entry {item!r} (expected deck:weight)")
        deck_raw, weight_raw = item.split(":", 1)
        deck_key = deck_raw.strip()
        weight_str = weight_raw.strip()
        if not deck_key:
            raise ValueError(f"invalid deck mixture entry {item!r}: deck key must be non-empty")
        if not weight_str or weight_str.lower() in ("true", "false"):
            raise ValueError(f"invalid deck mixture weight {weight_raw!r} for deck {deck_key!r}")
        try:
            weight = float(weight_str)
        except ValueError as exc:
            raise ValueError(
                f"invalid deck mixture weight {weight_raw!r} for deck {deck_key!r}"
            ) from exc
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"deck mixture weight must be finite and > 0, got {weight!r} for {deck_key!r}"
            )
        entries.append((deck_key, float(weight)))
    if not entries:
        raise ValueError(f"invalid deck mixture {spec!r}: no valid deck:weight entries found")
    return entries


def format_deck_mixture(entries: Sequence[tuple[str, float]]) -> str:
    """Format ``(deck, weight)`` pairs into canonical CLI ``deck:weight,...`` form."""
    return ",".join(f"{deck}:{weight:g}" for deck, weight in entries)


__all__ = [
    "ALL_15_DECKS",
    "CANONICAL_STAKES",
    "format_deck_mixture",
    "parse_deck_mixture",
]
