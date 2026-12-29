"""Canonical pure-physics constants shared by strategy and bridge adapters.

These values mirror the public game/center data and the Rust pure-physics
modules; they carry zero strategy heuristics. Original module-level names are
re-exported (aliased) from their historical locations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

POKER_HAND_NAMES: tuple[str, ...] = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)
HAND_NAME_TO_ID: dict[str, int] = {
    name: i for i, name in enumerate(POKER_HAND_NAMES)
}

RANK_NOMINAL_CHIPS: dict[str, float] = {
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
    "5": 5.0,
    "6": 6.0,
    "7": 7.0,
    "8": 8.0,
    "9": 9.0,
    "10": 10.0,
    "Jack": 10.0,
    "Queen": 10.0,
    "King": 10.0,
    "Ace": 11.0,
}

ENHANCEMENT_ORDER: tuple[str, ...] = (
    "m_bonus",
    "m_mult",
    "m_wild",
    "m_glass",
    "m_steel",
    "m_stone",
    "m_gold",
    "m_lucky",
)
EDITION_ORDER: tuple[str, ...] = ("foil", "holo", "polychrome", "negative")
SEAL_ORDER: tuple[str, ...] = ("red", "blue", "purple", "gold")

# Public edition score effects (mirrors the game center table e_* config.extra).
EDITION_ARITHMETIC_BONUS: dict[str, tuple[float, float, float]] = {
    "foil": (50.0, 0.0, 1.0),
    "holo": (0.0, 10.0, 1.0),
    "polychrome": (0.0, 0.0, 1.5),
    "negative": (0.0, 0.0, 1.0),
}

IS_SCALING_JOKER_KEYS: frozenset[str] = frozenset(
    {
        "j_green_joker",
        "j_ride_the_bus",
        "j_red_card",
        "j_square",
        "j_runner",
        "j_ice_cream",
        "j_constellation",
        "j_hologram",
        "j_vampire",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_madness",
        "j_ceremonial",
        "j_trousers",
        "j_flash",
        "j_fortune_teller",
        "j_castle",
        "j_wee",
        "j_hiker",
        "j_rocket",
        "j_caino",
        "j_yorick",
        "j_glass",
        "j_steel_joker",
        "j_stone",
        "j_bull",
        "j_bootstraps",
        "j_swashbuckler",
        "j_erosion",
        "j_throwback",
        "j_hit_the_road",
        "j_stencil",
        "j_blue_joker",
        "j_supernova",
        "j_egg",
    }
)

# Vanilla Planet-set consumables (CENTER_KEY_TO_SET center_set == "Planet").
PLANET_CONSUMABLES: frozenset[str] = frozenset(
    {
        "c_ceres",
        "c_earth",
        "c_eris",
        "c_jupiter",
        "c_mars",
        "c_mercury",
        "c_neptune",
        "c_planet_x",
        "c_pluto",
        "c_saturn",
        "c_uranus",
        "c_venus",
    }
)
# The Hermit, Temperance, Black Hole and every Planet are unconditionally usable.
ALWAYS_USABLE_CONSUMABLES: frozenset[str] = frozenset(
    {"c_hermit", "c_temperance", "c_black_hole"}
) | PLANET_CONSUMABLES
# Spectral cards that need no highlighted targets but require hand size > 1.
TARGET_LESS_HAND_CONSUMABLES: frozenset[str] = frozenset(
    {"c_familiar", "c_grim", "c_incantation", "c_immolate", "c_sigil", "c_ouija"}
)


def joker_editionless(jokers: list[Mapping[str, Any]]) -> bool:
    """Return True if any joker has no non-empty string edition."""
    return any(
        isinstance(j, Mapping)
        and (
            not isinstance(j.get("edition"), str)
            or not j.get("edition", "").strip()
        )
        for j in jokers
    )


HALF_JOKER_DEFAULT_MULT: float = 20.0
HALF_JOKER_DEFAULT_SIZE: float = 3.0
MYSTIC_SUMMIT_DEFAULT_D_REMAINING: float = 0.0
MYSTIC_SUMMIT_DEFAULT_MULT: float = 15.0
ODD_TODD_DEFAULT_CHIPS: float = 31.0
BLUE_JOKER_DEFAULT_CHIPS_PER_CARD: float = 2.0


def _public_number(value: Any, default: float) -> float:
    if isinstance(value, bool) or value is None:
        return float(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def half_joker_extra(extra: Any) -> tuple[float, float]:
    """Return ``(mult, size)`` for Half Joker's public ``ability.extra``."""
    if isinstance(extra, Mapping):
        mult = _public_number(extra.get("mult"), HALF_JOKER_DEFAULT_MULT)
        size = _public_number(extra.get("size"), HALF_JOKER_DEFAULT_SIZE)
        return max(0.0, mult), max(0.0, size)
    return HALF_JOKER_DEFAULT_MULT, HALF_JOKER_DEFAULT_SIZE


def mystic_summit_extra(extra: Any) -> tuple[float, float]:
    """Return ``(d_remaining, mult)`` for Mystic Summit's public ``ability.extra``."""
    if isinstance(extra, Mapping):
        d_remaining = _public_number(
            extra.get("d_remaining"), MYSTIC_SUMMIT_DEFAULT_D_REMAINING
        )
        mult = _public_number(extra.get("mult"), MYSTIC_SUMMIT_DEFAULT_MULT)
        return max(0.0, d_remaining), max(0.0, mult)
    return MYSTIC_SUMMIT_DEFAULT_D_REMAINING, MYSTIC_SUMMIT_DEFAULT_MULT


def odd_todd_chips_per_card(extra: Any) -> float:
    """Return Odd Todd's +Chips per scored odd-rank card from public extra."""
    if isinstance(extra, Mapping):
        raw = extra.get("chips")
        if raw is None:
            raw = extra.get("chip_mod")
        return max(0.0, _public_number(raw, ODD_TODD_DEFAULT_CHIPS))
    return max(0.0, _public_number(extra, ODD_TODD_DEFAULT_CHIPS))


def blue_joker_chips_per_card(extra: Any) -> float:
    """Return Blue Joker's +Chips per remaining deck card from public extra."""
    if isinstance(extra, Mapping):
        raw = extra.get("chips")
        if raw is None:
            raw = extra.get("chip_mod")
        return max(0.0, _public_number(raw, BLUE_JOKER_DEFAULT_CHIPS_PER_CARD))
    return max(0.0, _public_number(extra, BLUE_JOKER_DEFAULT_CHIPS_PER_CARD))
