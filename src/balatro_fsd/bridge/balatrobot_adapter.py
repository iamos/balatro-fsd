"""Pure-Python adapter for the coder/balatrobot JSON-RPC 2.0 HTTP API.

The adapter is intentionally limited to the Python standard library. It provides:

* :class:`BalatroBotRPCClient` -- HTTP/1.1 JSON-RPC 2.0 client using ``urllib``;
* :class:`StateTranslator` -- defensive ``gamestate`` -> canonical ``StateSnapshot`` /
  ``ActionMask`` converter following the public-state-only contract;
* :class:`ActionTranslator` -- validated canonical action -> balatrobot JSON-RPC call
  translator (never emits an action outside the supplied ``ActionMask``).

BalatroBot's ``gamestate`` view is a simplified public view (v1.5.2). Fields that the
view does not expose are documented in ``docs/WINDOWS11_BALATROBOT_ADAPTER.md`` and are
reconstructed from deterministic public rules where possible (deck/stake modifiers) or
left at canonical defaults. Optional ``fsd``/``extra`` aliases are accepted when present
so a future companion bridge can provide richer per-card data without changing the API.
"""

from __future__ import annotations

import copy
import http.client
import json
import math
import re
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from balatro_fsd.bridge.phase_state_machine import (
    ACTIVE_RUN_PHASES as ACTIVE_RUN_PHASES,
)
from balatro_fsd.bridge.phase_state_machine import (
    NON_TERMINAL_RAW_STATES as NON_TERMINAL_RAW_STATES,
)
from balatro_fsd.bridge.phase_state_machine import (
    PHASE_ALIASES as PHASE_ALIASES,
)
from balatro_fsd.bridge.phase_state_machine import (
    TERMINAL_RAW_STATES as TERMINAL_RAW_STATES,
)
from balatro_fsd.bridge.phase_state_machine import (
    SessionPhase,
    normalize_session_phase,
)
from balatro_fsd.bridge.player_view_centers import CENTER_KEY_TO_SET as CENTER_KEY_TO_SET
from balatro_fsd.bridge.protocol import (
    SCHEMA_VERSION,
    parse_json_strict,
    reject_json_constant,
)
from balatro_fsd.bridge.protocol import as_list as _as_list
from balatro_fsd.bridge.protocol import as_mapping as _as_mapping
from balatro_fsd.bridge.protocol import to_bool as _to_bool
from balatro_fsd.bridge.protocol import to_float as _to_float
from balatro_fsd.bridge.protocol import to_int as _to_int
from balatro_fsd.bridge.protocol import to_str as _to_str
from balatro_fsd.card_targets import (
    CONSUMABLE_CARD_TARGET_REQUIREMENTS,
    PACK_CARD_TARGET_REQUIREMENTS,
    allowed_target_masks_for_card,
    card_target_requirement,
    has_valid_target_selection,
)
from balatro_fsd.strategy.mask_math import safe_choice_index_set as _safe_choice_index_set
from balatro_fsd.strategy.mask_math import safe_mask_int_list as _safe_mask_int_list
from balatro_fsd.strategy.mask_math import safe_mask_int_set as _safe_mask_int_set
from balatro_fsd.strategy.physics_formulas import (
    ALWAYS_USABLE_CONSUMABLES,
    POKER_HAND_NAMES,
    TARGET_LESS_HAND_CONSUMABLES,
    blue_joker_chips_per_card as _blue_joker_chips_per_card,
    mystic_summit_extra as _mystic_summit_extra,
    odd_todd_chips_per_card as _odd_todd_chips_per_card,
)
from balatro_fsd.strategy.physics_formulas import (
    EDITION_ARITHMETIC_BONUS as _EDITION_ARITHMETIC_BONUS,
)
from balatro_fsd.strategy.physics_formulas import EDITION_ORDER as _EDITION_ORDER
from balatro_fsd.strategy.physics_formulas import ENHANCEMENT_ORDER as _ENHANCEMENT_FIELD_ORDER
from balatro_fsd.strategy.physics_formulas import IS_SCALING_JOKER_KEYS as _IS_SCALING_JOKER_KEYS
from balatro_fsd.strategy.physics_formulas import PLANET_CONSUMABLES as PLANET_CONSUMABLES
from balatro_fsd.strategy.physics_formulas import RANK_NOMINAL_CHIPS as _RANK_NOMINAL_CHIPS
from balatro_fsd.strategy.physics_formulas import SEAL_ORDER as _SEAL_ORDER
from balatro_fsd.strategy.physics_formulas import joker_editionless as _joker_editionless
from balatro_fsd.util.json_safe import json_safe_public as _public_json_value

_reject_json_constant = reject_json_constant

# ---------------------------------------------------------------------------
# Canonical public constants (mirrors src/balatro_fsd/schema.py / training vocab)
# ---------------------------------------------------------------------------

DECK_NAME_TO_KEY: dict[str, str] = {
    "RED": "b_red",
    "BLUE": "b_blue",
    "YELLOW": "b_yellow",
    "GREEN": "b_green",
    "BLACK": "b_black",
    "MAGIC": "b_magic",
    "NEBULA": "b_nebula",
    "GHOST": "b_ghost",
    "ABANDONED": "b_abandoned",
    "CHECKERED": "b_checkered",
    "ZODIAC": "b_zodiac",
    "PAINTED": "b_painted",
    "ANAGLYPH": "b_anaglyph",
    "PLASMA": "b_plasma",
    "ERRATIC": "b_erratic",
}
DECK_KEY_TO_NAME: dict[str, str] = {v: k for k, v in DECK_NAME_TO_KEY.items()}

STAKE_NAME_TO_LEVEL: dict[str, int] = {
    "WHITE": 1,
    "RED": 2,
    "GREEN": 3,
    "BLACK": 4,
    "BLUE": 5,
    "PURPLE": 6,
    "ORANGE": 7,
    "GOLD": 8,
}

STAKE_LEVEL_TO_NAME: dict[int, str] = {
    level: name for name, level in STAKE_NAME_TO_LEVEL.items()
}


def normalize_deck_for_start(value: Any) -> str | None:
    """Normalize a public snapshot back key / deck name to BalatroBot start enum."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    upper = text.upper()
    if upper in DECK_NAME_TO_KEY:
        return upper
    lower = text.lower()
    if lower in DECK_KEY_TO_NAME:
        return DECK_KEY_TO_NAME[lower]
    suffix_stripped = re.sub(r"\s+DECK$", "", upper)
    if suffix_stripped in DECK_NAME_TO_KEY:
        return suffix_stripped
    return None


def normalize_stake_for_start(value: Any) -> str | None:
    """Normalize a stake level/name to BalatroBot start enum (WHITE..GOLD)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (
            not math.isfinite(value) or not value.is_integer()
        ):
            return None
        try:
            level = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return STAKE_LEVEL_TO_NAME.get(level)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        upper = text.upper()
        if upper in STAKE_NAME_TO_LEVEL:
            return upper
        try:
            level = int(text, 10)
        except (ValueError, OverflowError):
            return None
        return STAKE_LEVEL_TO_NAME.get(level)
    return None


def run_identity_from_snapshot(
    snapshot: Mapping[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Extract normalized BalatroBot start (deck, stake) from a public snapshot."""
    if not isinstance(snapshot, Mapping):
        return None, None
    raw_deck = snapshot.get("back")
    if raw_deck is None:
        raw_deck = snapshot.get("deck_key", snapshot.get("deck"))
    return (
        normalize_deck_for_start(raw_deck),
        normalize_stake_for_start(snapshot.get("stake")),
    )


def is_active_run_raw_state(raw_state: Any) -> bool:
    raw = str(raw_state or "").strip()
    if not raw:
        return False
    mapped = normalize_session_phase(raw)
    return mapped is not None and mapped.value in ACTIVE_RUN_PHASES


def raw_gamestate_state(gamestate: Mapping[str, Any] | None) -> str:
    """Return uppercase raw balatrobot ``state``/``phase`` without phase coercion."""
    if not isinstance(gamestate, Mapping):
        return ""
    return str(gamestate.get("state") or gamestate.get("phase") or "").strip().upper()


def _snapshot_rejects_terminal(
    raw_state: str,
    snapshot: Mapping[str, Any] | None,
    gamestate: Mapping[str, Any] | None = None,
) -> bool:
    """True when a public snapshot contradicts a terminal raw state.

    Exporter transient states (hands still left in the round) previously leaked
    as phase=game_over; never treat such a minimal exporter snapshot as
    terminal. Full BalatroBot RPC gamestates keep legacy behavior because many
    fixtures report default hands_left on GAME_OVER. Missing fields preserve
    compatibility.
    """
    if raw_state not in TERMINAL_RAW_STATES or not isinstance(snapshot, Mapping):
        return False
    snap_phase = snapshot.get("phase")
    if isinstance(snap_phase, str) and snap_phase and snap_phase != "game_over":
        return True
    if raw_state == "GAME_OVER":
        is_exporter_minimal = not (
            isinstance(gamestate, Mapping)
            and (
                isinstance(gamestate.get("round"), Mapping)
                or "round" in gamestate
                or "blinds" in gamestate
            )
        )
        if is_exporter_minimal:
            hands_raw = snapshot.get("hands_left")
            if hands_raw is not None and not isinstance(hands_raw, bool):
                try:
                    if int(hands_raw) > 0:
                        return True
                except (TypeError, ValueError):
                    pass
    return False


def is_terminal_gamestate(
    gamestate: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
) -> bool:
    """True only for actual terminal raw states (never MENU/UNKNOWN/stale won alone)."""
    raw = raw_gamestate_state(gamestate)
    if raw not in TERMINAL_RAW_STATES:
        return False
    return not _snapshot_rejects_terminal(raw, snapshot, gamestate)


def terminal_outcome_for_gamestate(
    gamestate: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
    verified_win: bool = False,
) -> str | None:
    """Return ``'win'``/``'loss'`` only for actual terminal raw states.

    Raw ``GAME_OVER`` with ``won=true`` is not a win: vanilla/jackdaw sets
    ``G.GAME.won`` for the boss of exactly ``win_ante`` before its game-over
    check, so losing the Ante-8 boss also carries ``won=true``. Only an
    explicit ``GAME_WON`` state or a caller-supplied/verified win latch
    (``won`` observed before ``game_over`` or Ante-8 clear -> ante>=9) yields
    ``'win'``.
    """
    raw = raw_gamestate_state(gamestate)
    if raw not in TERMINAL_RAW_STATES:
        return None
    if _snapshot_rejects_terminal(raw, snapshot, gamestate):
        return None
    if raw == "GAME_WON":
        return "win"
    if raw == "GAME_OVER":
        verified = bool(verified_win)
        if isinstance(snapshot, Mapping):
            if (
                snapshot.get("win_verified") is True
                or snapshot.get("verified_win") is True
            ):
                verified = True
        return "win" if verified else "loss"
    return None


SET_ALIASES: dict[str, str] = {
    "JOKER": "Joker",
    "TAROT": "Tarot",
    "PLANET": "Planet",
    "SPECTRAL": "Spectral",
    "VOUCHER": "Voucher",
    "BOOSTER": "Booster",
    "EDITION": "Edition",
    "DEFAULT": "Default",
    "ENHANCED": "Enhanced",
    "Joker": "Joker",
    "Tarot": "Tarot",
    "Planet": "Planet",
    "Spectral": "Spectral",
    "Voucher": "Voucher",
    "Booster": "Booster",
    "Edition": "Edition",
    "Default": "Default",
    "Enhanced": "Enhanced",
}

_RANK_LETTER_TO_NAME: dict[str, str] = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "10",
    "T": "10",
    "J": "Jack",
    "Q": "Queen",
    "K": "King",
    "A": "Ace",
    "Jack": "Jack",
    "Queen": "Queen",
    "King": "King",
    "Ace": "Ace",
}
_RANK_INDEX: dict[str, int] = {
    "2": 0,
    "3": 1,
    "4": 2,
    "5": 3,
    "6": 4,
    "7": 5,
    "8": 6,
    "9": 7,
    "10": 8,
    "Jack": 9,
    "Queen": 10,
    "King": 11,
    "Ace": 12,
}
_SUIT_LETTER_TO_NAME: dict[str, str] = {
    "H": "Hearts",
    "D": "Diamonds",
    "C": "Clubs",
    "S": "Spades",
    "Hearts": "Hearts",
    "Diamonds": "Diamonds",
    "Clubs": "Clubs",
    "Spades": "Spades",
}
_SUIT_NAME_TO_INDEX: dict[str, int] = {
    "Hearts": 0,
    "Diamonds": 1,
    "Clubs": 2,
    "Spades": 3,
}
_ENHANCEMENT_ALIASES: dict[str, str] = {
    "BONUS": "m_bonus",
    "MULT": "m_mult",
    "WILD": "m_wild",
    "GLASS": "m_glass",
    "STEEL": "m_steel",
    "STONE": "m_stone",
    "GOLD": "m_gold",
    "LUCKY": "m_lucky",
    "m_bonus": "m_bonus",
    "m_mult": "m_mult",
    "m_wild": "m_wild",
    "m_glass": "m_glass",
    "m_steel": "m_steel",
    "m_stone": "m_stone",
    "m_gold": "m_gold",
    "m_lucky": "m_lucky",
}
JOKER_ARITHMETIC_CATEGORY_CHIPS = "chips"
JOKER_ARITHMETIC_CATEGORY_MULT = "mult"
JOKER_ARITHMETIC_CATEGORY_XMULT = "xmult"
JOKER_ARITHMETIC_CATEGORY_NEUTRAL = "neutral"
# Stable canonical ordering: +Chips -> +Mult -> unknown/neutral -> xMult.
# Unknown (no public arithmetic signal; e.g. copy or conditional jokers) stay after
# known additive effects but before known multiplicative effects; ties preserve the
# original snapshot index (deterministic stable sort).
JOKER_ARITHMETIC_CATEGORY_RANK: dict[str, int] = {
    JOKER_ARITHMETIC_CATEGORY_CHIPS: 0,
    JOKER_ARITHMETIC_CATEGORY_MULT: 1,
    JOKER_ARITHMETIC_CATEGORY_NEUTRAL: 2,
    JOKER_ARITHMETIC_CATEGORY_XMULT: 3,
}
# Public center arithmetic-channel metadata (from the game's public center
# definitions) used only when a live BalatroBot gamestate omits numeric ability
# fields. Values are public arithmetic defaults, never strategy/tier rules:
# ``(category, static_value)`` with 0/1 sentinel meaning "dynamic public value".
_PUBLIC_JOKER_ARITHMETIC_HINTS: dict[str, tuple[str, float]] = {
    # +Chips jokers
    "j_blue_joker": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_runner": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_square": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_ice_cream": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 100.0),
    "j_castle": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_wee": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_stone": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_bull": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 0.0),
    "j_banner": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 30.0),
    "j_odd_todd": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 31.0),
    "j_scary_face": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 30.0),
    "j_stuntman": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 250.0),
    "j_sly": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 50.0),
    "j_wily": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 100.0),
    "j_clever": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 80.0),
    "j_devious": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 100.0),
    "j_crafty": (JOKER_ARITHMETIC_CATEGORY_CHIPS, 80.0),
    # +Mult jokers
    "j_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 4.0),
    "j_greedy_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 3.0),
    "j_lusty_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 3.0),
    "j_wrathful_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 3.0),
    "j_gluttenous_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 3.0),
    "j_jolly": (JOKER_ARITHMETIC_CATEGORY_MULT, 8.0),
    "j_half": (JOKER_ARITHMETIC_CATEGORY_MULT, 20.0),
    "j_zany": (JOKER_ARITHMETIC_CATEGORY_MULT, 12.0),
    "j_mad": (JOKER_ARITHMETIC_CATEGORY_MULT, 10.0),
    "j_crazy": (JOKER_ARITHMETIC_CATEGORY_MULT, 12.0),
    "j_droll": (JOKER_ARITHMETIC_CATEGORY_MULT, 10.0),
    "j_gros_michel": (JOKER_ARITHMETIC_CATEGORY_MULT, 15.0),
    "j_supernova": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_green_joker": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_ride_the_bus": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_red_card": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_flash": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_trousers": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_fortune_teller": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_bootstraps": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_swashbuckler": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_erosion": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_ceremonial": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    "j_abstract": (JOKER_ARITHMETIC_CATEGORY_MULT, 0.0),
    # xMult jokers
    "j_cavendish": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_card_sharp": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_blackboard": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_constellation": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_hologram": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_vampire": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_obelisk": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_lucky_cat": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_campfire": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_madness": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_caino": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_yorick": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_glass": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_steel_joker": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_throwback": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_hit_the_road": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_stencil": (JOKER_ARITHMETIC_CATEGORY_XMULT, 0.0),
    "j_duo": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    "j_trio": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_family": (JOKER_ARITHMETIC_CATEGORY_XMULT, 4.0),
    "j_order": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_tribe": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    "j_seeing_double": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    "j_ramen": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    "j_triboulet": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    "j_drivers_license": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
    "j_photograph": (JOKER_ARITHMETIC_CATEGORY_XMULT, 2.0),
    # j_baseball is omitted intentionally: its 1.5x fires once per OTHER Uncommon
    # joker (OtherJoker pass), so a flat 1.5x hint overestimates at 0 and
    # underestimates at >=2 Uncommons.
    "j_bloodstone": (JOKER_ARITHMETIC_CATEGORY_XMULT, 1.5),
    "j_acrobat": (JOKER_ARITHMETIC_CATEGORY_XMULT, 3.0),
}


# Public vanilla joker center ability defaults (from the pinned jackdaw public
# center table): deterministic physics metadata used only to reconstruct the
# same public ability/functional fields as balatro-core::extract.rs when the
# BalatroBot v1.5.2 gamestate omits card.ability. Dynamic scaling values that
# the game stores in ability.* are refreshed from the public UI effect text.
_PUBLIC_JOKER_ABILITY_CONFIG: dict[str, dict[str, Any]] = {'j_joker': {'mult': 4.0},
 'j_greedy_joker': {'extra': {'s_mult': 3.0, 'suit': 'Diamonds'}},
 'j_lusty_joker': {'extra': {'s_mult': 3.0, 'suit': 'Hearts'}},
 'j_wrathful_joker': {'extra': {'s_mult': 3.0, 'suit': 'Spades'}},
 'j_gluttenous_joker': {'extra': {'s_mult': 3.0, 'suit': 'Clubs'}},
 'j_jolly': {'t_mult': 8.0},
 'j_zany': {'t_mult': 12.0},
 'j_mad': {'t_mult': 10.0},
 'j_crazy': {'t_mult': 12.0},
 'j_droll': {'t_mult': 10.0},
 'j_sly': {'t_chips': 50.0},
 'j_wily': {'t_chips': 100.0},
 'j_clever': {'t_chips': 80.0},
 'j_devious': {'t_chips': 100.0},
 'j_crafty': {'t_chips': 80.0},
 'j_half': {'extra': {'mult': 20.0, 'size': 3.0}},
 'j_mime': {'extra': 1.0},
 'j_credit_card': {'extra': 20.0},
 'j_ceremonial': {'mult': 0.0},
 'j_banner': {'extra': 30.0},
 'j_mystic_summit': {'extra': {'d_remaining': 0.0, 'mult': 15.0}},
 'j_marble': {'extra': 1.0},
 'j_loyalty_card': {'extra': {'Xmult': 4.0, 'every': 5.0, 'remaining': '5 remaining'}},
 'j_8_ball': {'extra': 4.0},
 'j_misprint': {'extra': {'max': 23.0, 'min': 0.0}},
 'j_dusk': {'extra': 1.0},
 'j_chaos': {'extra': 1.0},
 'j_fibonacci': {'extra': 8.0},
 'j_steel_joker': {'extra': 0.2},
 'j_scary_face': {'extra': 30.0},
 'j_abstract': {'extra': 3.0},
 'j_delayed_grat': {'extra': 2.0},
 'j_hack': {'extra': 1.0},
 'j_gros_michel': {'extra': {'mult': 15.0, 'odds': 6.0}},
 'j_even_steven': {'extra': 4.0},
 'j_odd_todd': {'extra': 31.0},
 'j_scholar': {'extra': {'chips': 20.0, 'mult': 4.0}},
 'j_business': {'extra': 2.0},
 'j_supernova': {'extra': 1.0},
 'j_ride_the_bus': {'extra': 1.0},
 'j_space': {'extra': 4.0},
 'j_egg': {'extra': 3.0},
 'j_burglar': {'extra': 3.0},
 'j_blackboard': {'extra': 3.0},
 'j_runner': {'extra': {'chip_mod': 15.0, 'chips': 0.0}},
 'j_ice_cream': {'extra': {'chip_mod': 5.0, 'chips': 100.0}},
 'j_blue_joker': {'extra': 2.0},
 'j_constellation': {'Xmult': 1.0, 'extra': 0.1},
 'j_hiker': {'extra': 5.0},
 'j_faceless': {'extra': {'dollars': 5.0, 'faces': 3.0}},
 'j_green_joker': {'extra': {'discard_sub': 1.0, 'hand_add': 1.0}},
 'j_todo_list': {'extra': {'dollars': 4.0, 'poker_hand': 'High Card'}},
 'j_cavendish': {'extra': {'Xmult': 3.0, 'odds': 1000.0}},
 'j_card_sharp': {'extra': {'Xmult': 3.0}},
 'j_red_card': {'extra': 3.0},
 'j_madness': {'extra': 0.5},
 'j_square': {'extra': {'chip_mod': 4.0, 'chips': 0.0}},
 'j_seance': {'extra': {'poker_hand': 'Straight Flush'}},
 'j_riff_raff': {'extra': 2.0},
 'j_vampire': {'Xmult': 1.0, 'extra': 0.1},
 'j_hologram': {'Xmult': 1.0, 'extra': 0.25},
 'j_vagabond': {'extra': 4.0},
 'j_baron': {'extra': 1.5},
 'j_cloud_9': {'extra': 1.0},
 'j_rocket': {'extra': {'dollars': 1.0, 'increase': 2.0}},
 'j_obelisk': {'Xmult': 1.0, 'extra': 0.2},
 'j_photograph': {'extra': 2.0},
 'j_gift': {'extra': 1.0},
 'j_turtle_bean': {'extra': {'h_mod': 1.0, 'h_size': 5.0}},
 'j_erosion': {'extra': 4.0},
 'j_reserved_parking': {'extra': {'dollars': 1.0, 'odds': 2.0}},
 'j_mail': {'extra': 5.0},
 'j_to_the_moon': {'extra': 1.0},
 'j_hallucination': {'extra': 2.0},
 'j_fortune_teller': {'extra': 1.0},
 'j_juggler': {'h_size': 1.0},
 'j_drunkard': {'d_size': 1.0},
 'j_stone': {'extra': 25.0},
 'j_golden': {'extra': 4.0},
 'j_lucky_cat': {'Xmult': 1.0, 'extra': 0.25},
 'j_baseball': {'extra': 1.5},
 'j_bull': {'extra': 2.0},
 'j_trading': {'extra': 3.0},
 'j_flash': {'mult': 0.0, 'extra': 2.0},
 'j_popcorn': {'mult': 20.0, 'extra': 4.0},
 'j_trousers': {'extra': 2.0},
 'j_ancient': {'extra': 1.5},
 'j_ramen': {'Xmult': 2.0, 'extra': 0.01},
 'j_walkie_talkie': {'extra': {'chips': 10.0, 'mult': 4.0}},
 'j_selzer': {'extra': 10.0},
 'j_castle': {'extra': {'chip_mod': 3.0, 'chips': 0.0}},
 'j_smiley': {'extra': 5.0},
 'j_campfire': {'extra': 0.25},
 'j_ticket': {'extra': 4.0},
 'j_acrobat': {'extra': 3.0},
 'j_sock_and_buskin': {'extra': 1.0},
 'j_swashbuckler': {'mult': 1.0},
 'j_troubadour': {'extra': {'h_plays': -1.0, 'h_size': 2.0}},
 'j_throwback': {'extra': 0.25},
 'j_hanging_chad': {'extra': 2.0},
 'j_rough_gem': {'extra': 1.0},
 'j_bloodstone': {'extra': {'Xmult': 1.5, 'odds': 2.0}},
 'j_arrowhead': {'extra': 50.0},
 'j_onyx_agate': {'extra': 7.0},
 'j_glass': {'Xmult': 1.0, 'extra': 0.75},
 'j_flower_pot': {'extra': 3.0},
 'j_wee': {'extra': {'chip_mod': 8.0, 'chips': 0.0}},
 'j_merry_andy': {'h_size': -1.0, 'd_size': 3.0},
 'j_idol': {'extra': 2.0},
 'j_seeing_double': {'extra': 2.0},
 'j_matador': {'extra': 8.0},
 'j_hit_the_road': {'extra': 0.5},
 'j_duo': {'Xmult': 2.0},
 'j_trio': {'Xmult': 3.0},
 'j_family': {'Xmult': 4.0},
 'j_order': {'Xmult': 3.0},
 'j_tribe': {'Xmult': 2.0},
 'j_stuntman': {'extra': {'chip_mod': 250.0, 'h_size': 2.0}},
 'j_invisible': {'extra': 2.0},
 'j_satellite': {'extra': 1.0},
 'j_shoot_the_moon': {'extra': 13.0},
 'j_drivers_license': {'extra': 3.0},
 'j_burnt': {'h_size': 0.0, 'extra': 4.0},
 'j_bootstraps': {'extra': {'dollars': 5.0, 'mult': 2.0}},
 'j_caino': {'extra': 1.0},
 'j_triboulet': {'extra': 2.0},
 'j_yorick': {'extra': {'discards': 23.0, 'xmult': 1.0}}}

# Keys whose public "Currently ..." UI effect reflects a value mutated in
# card.ability (and therefore visible to extract_joker_functional_stats).
_PUBLIC_JOKER_EFFECT_CHANNELS: dict[str, str] = {
    "j_hologram": "x_mult",
    "j_constellation": "x_mult",
    "j_vampire": "x_mult",
    "j_obelisk": "x_mult",
    "j_lucky_cat": "x_mult",
    "j_glass": "x_mult",
    "j_madness": "x_mult",
    "j_hit_the_road": "x_mult",
    "j_campfire": "x_mult",
    "j_caino": "x_mult",
    "j_yorick": "x_mult",
    "j_green_joker": "mult",
    "j_ride_the_bus": "mult",
    "j_trousers": "mult",
    "j_red_card": "mult",
    "j_flash": "mult",
    "j_ceremonial": "mult",
    "j_swashbuckler": "mult",
    "j_runner": "chips",
    "j_square": "chips",
    "j_ice_cream": "chips",
    "j_castle": "chips",
    "j_wee": "chips",
}
_ABILITY_NUMERIC_FIELDS: tuple[str, ...] = (
    "mult",
    "h_mult",
    "h_x_mult",
    "h_dollars",
    "p_dollars",
    "t_mult",
    "t_chips",
    "x_mult",
    "h_size",
    "d_size",
    "extra_value",
    "perma_bonus",
    "bonus",
    "hands_played_at_create",
)
_ABILITY_OPTIONAL_NUMERIC_FIELDS: tuple[str, ...] = (
    "invis_rounds",
    "caino_xmult",
    "yorick_discards",
    "burnt_hand",
    "loyalty_remaining",
)
_ABILITY_BOOL_FIELDS: tuple[str, ...] = (
    "forced_selection",
    "couponed",
    "played_this_ante",
    "perma_debuff",
    "queue_negative_removal",
)
_EFFECT_CURRENT_RE = re.compile(
    r"(?i)(?:currently|current|현재)\s*([^)]*)"
)
_EFFECT_X_RE = re.compile(r"([xX\u00d7])\s*([0-9]+(?:\.[0-9]+)?)")
_EFFECT_NUM_RE = re.compile(r"([+-]?)\s*([0-9]+(?:\.[0-9]+)?)")


def _public_joker_ability_defaults(key: str) -> dict[str, Any]:
    cfg = _PUBLIC_JOKER_ABILITY_CONFIG.get(key, {})
    ability: dict[str, Any] = {
        ability_field: 0.0 for ability_field in _ABILITY_NUMERIC_FIELDS
    }
    ability["x_mult"] = _to_float(cfg.get("Xmult"), 1.0)
    for ability_field in _ABILITY_NUMERIC_FIELDS:
        if ability_field == "x_mult":
            continue
        if ability_field in cfg:
            ability[ability_field] = _to_float(cfg.get(ability_field), 0.0)
    ability["extra"] = copy.deepcopy(cfg["extra"]) if "extra" in cfg else None
    for ability_field in _ABILITY_OPTIONAL_NUMERIC_FIELDS:
        ability[ability_field] = None
    for ability_field in _ABILITY_BOOL_FIELDS:
        ability[ability_field] = False
    ability["to_do_poker_hand"] = None
    if key == "j_invisible":
        ability["invis_rounds"] = 0.0
    elif key == "j_caino":
        ability["caino_xmult"] = 1.0
    elif key == "j_yorick":
        extra = ability.get("extra")
        if isinstance(extra, Mapping) and isinstance(extra.get("discards"), (int, float)):
            ability["yorick_discards"] = float(extra["discards"])
    elif key == "j_loyalty_card":
        ability["burnt_hand"] = 0.0
        extra = ability.get("extra")
        if isinstance(extra, Mapping) and isinstance(extra.get("every"), (int, float)):
            ability["loyalty_remaining"] = float(extra["every"])
    return ability


def _public_joker_effect_current(card: Mapping[str, Any]) -> tuple[str, float] | None:
    value = _as_mapping(card.get("value"))
    effect = value.get("effect")
    if not isinstance(effect, str) or not effect.strip():
        effect = card.get("effect")
    if not isinstance(effect, str) or not effect.strip():
        return None
    text = effect
    match = _EFFECT_CURRENT_RE.search(text)
    if match is not None:
        tail = match.group(1)
        x_match = _EFFECT_X_RE.search(tail)
        if x_match is not None:
            return "x", float(x_match.group(2))
        num_match = _EFFECT_NUM_RE.search(tail)
        if num_match is not None:
            val = float(num_match.group(2))
            if num_match.group(1) == "-":
                val = -val
            return "plus", val
    x_matches = list(_EFFECT_X_RE.finditer(text))
    if x_matches:
        return "x", float(x_matches[-1].group(2))
    return None


def _apply_public_joker_effect(
    ability: dict[str, Any], key: str, card: Mapping[str, Any]
) -> None:
    channel = _PUBLIC_JOKER_EFFECT_CHANNELS.get(key)
    if channel is None:
        return
    parsed = _public_joker_effect_current(card)
    if parsed is None:
        return
    kind, value = parsed
    if channel == "x_mult":
        if kind != "x":
            return
        target = max(1.0, value)
        if key == "j_caino":
            ability["caino_xmult"] = target
        else:
            ability["x_mult"] = target
    elif channel == "mult":
        if kind != "plus":
            return
        ability["mult"] = max(0.0, value)
    elif channel == "chips":
        if kind != "plus":
            return
        extra = ability.get("extra")
        if isinstance(extra, dict):
            extra["chips"] = max(0.0, value)

_EDITION_ALIASES: dict[str, str] = {
    "FOIL": "foil",
    "HOLO": "holo",
    "HOLOGRAPHIC": "holo",
    "POLYCHROME": "polychrome",
    "NEGATIVE": "negative",
    "foil": "foil",
    "holo": "holo",
    "holographic": "holo",
    "polychrome": "polychrome",
    "negative": "negative",
}
_SEAL_ALIASES: dict[str, str] = {
    "RED": "red",
    "BLUE": "blue",
    "PURPLE": "purple",
    "GOLD": "gold",
    "red": "red",
    "blue": "blue",
    "purple": "purple",
    "gold": "gold",
}

BLIND_NAME_TO_KEY: dict[str, str] = {
    "The Arm": "bl_arm",
    "Big Blind": "bl_big",
    "The Club": "bl_club",
    "The Eye": "bl_eye",
    "Amber Acorn": "bl_final_acorn",
    "Cerulean Bell": "bl_final_bell",
    "Crimson Heart": "bl_final_heart",
    "Verdant Leaf": "bl_final_leaf",
    "Violet Vessel": "bl_final_vessel",
    "The Fish": "bl_fish",
    "The Flint": "bl_flint",
    "The Goad": "bl_goad",
    "The Head": "bl_head",
    "The Hook": "bl_hook",
    "The House": "bl_house",
    "The Manacle": "bl_manacle",
    "The Mark": "bl_mark",
    "The Mouth": "bl_mouth",
    "The Needle": "bl_needle",
    "The Ox": "bl_ox",
    "The Pillar": "bl_pillar",
    "The Plant": "bl_plant",
    "The Psychic": "bl_psychic",
    "The Serpent": "bl_serpent",
    "Small Blind": "bl_small",
    "The Tooth": "bl_tooth",
    "The Wall": "bl_wall",
    "The Water": "bl_water",
    "The Wheel": "bl_wheel",
    "The Window": "bl_window",
    "bl_arm": "bl_arm",
    "bl_big": "bl_big",
    "bl_club": "bl_club",
    "bl_eye": "bl_eye",
    "bl_final_acorn": "bl_final_acorn",
    "bl_final_bell": "bl_final_bell",
    "bl_final_heart": "bl_final_heart",
    "bl_final_leaf": "bl_final_leaf",
    "bl_final_vessel": "bl_final_vessel",
    "bl_fish": "bl_fish",
    "bl_flint": "bl_flint",
    "bl_goad": "bl_goad",
    "bl_head": "bl_head",
    "bl_hook": "bl_hook",
    "bl_house": "bl_house",
    "bl_manacle": "bl_manacle",
    "bl_mark": "bl_mark",
    "bl_mouth": "bl_mouth",
    "bl_needle": "bl_needle",
    "bl_ox": "bl_ox",
    "bl_pillar": "bl_pillar",
    "bl_plant": "bl_plant",
    "bl_psychic": "bl_psychic",
    "bl_serpent": "bl_serpent",
    "bl_small": "bl_small",
    "bl_tooth": "bl_tooth",
    "bl_wall": "bl_wall",
    "bl_water": "bl_water",
    "bl_wheel": "bl_wheel",
    "bl_window": "bl_window",
}

TAG_NAME_TO_KEY: dict[str, str] = {
    "Boss Tag": "tag_boss",
    "Buffoon Tag": "tag_buffoon",
    "Charm Tag": "tag_charm",
    "Coupon Tag": "tag_coupon",
    "D6 Tag": "tag_d_six",
    "Double Tag": "tag_double",
    "Economy Tag": "tag_economy",
    "Ethereal Tag": "tag_ethereal",
    "Foil Tag": "tag_foil",
    "Garbage Tag": "tag_garbage",
    "Handy Tag": "tag_handy",
    "Holographic Tag": "tag_holo",
    "Investment Tag": "tag_investment",
    "Juggle Tag": "tag_juggle",
    "Meteor Tag": "tag_meteor",
    "Negative Tag": "tag_negative",
    "Orbital Tag": "tag_orbital",
    "Polychrome Tag": "tag_polychrome",
    "Rare Tag": "tag_rare",
    "Skip Tag": "tag_skip",
    "Standard Tag": "tag_standard",
    "Top-up Tag": "tag_top_up",
    "Uncommon Tag": "tag_uncommon",
    "Voucher Tag": "tag_voucher",
    "tag_boss": "tag_boss",
    "tag_buffoon": "tag_buffoon",
    "tag_charm": "tag_charm",
    "tag_coupon": "tag_coupon",
    "tag_d_six": "tag_d_six",
    "tag_double": "tag_double",
    "tag_economy": "tag_economy",
    "tag_ethereal": "tag_ethereal",
    "tag_foil": "tag_foil",
    "tag_garbage": "tag_garbage",
    "tag_handy": "tag_handy",
    "tag_holo": "tag_holo",
    "tag_investment": "tag_investment",
    "tag_juggle": "tag_juggle",
    "tag_meteor": "tag_meteor",
    "tag_negative": "tag_negative",
    "tag_orbital": "tag_orbital",
    "tag_polychrome": "tag_polychrome",
    "tag_rare": "tag_rare",
    "tag_skip": "tag_skip",
    "tag_standard": "tag_standard",
    "tag_top_up": "tag_top_up",
    "tag_uncommon": "tag_uncommon",
    "tag_voucher": "tag_voucher",
}

# Hand-selection requirements for balatrobot `use` (`max_highlighted` in card config).
# Aura is intentionally absent from the consumable `use` table: its config has no
# `max_highlighted`, so balatrobot's `use` endpoint cannot highlight a target for it
# (documented in jackdaw's live notes). Shared pointer metadata still special-cases
# Aura for both consumables and packs via `card_target_requirement`.
CONSUMABLE_TARGET_REQUIREMENTS: dict[str, tuple[int, int]] = (
    CONSUMABLE_CARD_TARGET_REQUIREMENTS
)
# Pack selection uses the same targets plus Aura's special case and Ankh's joker check.
PACK_TARGET_REQUIREMENTS: dict[str, tuple[int, int]] = PACK_CARD_TARGET_REQUIREMENTS
# Consumables with no max_highlighted that still fail `can_use_consumeable` without a
# needed resource (mirrors pack.lua's `requires_joker` special case for Ankh).
CONSUMABLE_REQUIRES_JOKER: frozenset[str] = frozenset({"c_ankh"})
# Mirror training/eval Rust `action_map.rs::MAX_SHOP_REROLLS_SAFETY_BOUND`: the
# artificial 3-reroll cap is removed; only a high safety bound (64) guards runaway
# Reroll loops into NextRound while existing max_steps/deadline guards remain.
SHOP_REROLL_CAP: int = 64

# BalatroBot v1.5.2 has no RerollBoss RPC endpoint (vendored `balatrobot.lua`,
# `src/lua/utils/openrpc.json`, and `src/lua/endpoints/` expose no `reroll_boss`
# method).  The live mask must therefore stay RPC-legal so a mask-selected action
# never becomes an `UnsupportedActionError` drop.
REROLL_BOSS_RPC_SUPPORTED: bool = False


def can_reroll_boss_public(
    *,
    phase: str,
    dollars: int,
    bankrupt_at: int,
    used_vouchers: Iterable[str],
    boss_rerolled: bool,
) -> bool:
    """Mirror Rust `pointer.rs` / `legal.rs` canonical RerollBoss condition.

    Vanilla legal only in BlindSelect, with $10 spendable and Retcon or a fresh
    Director's Cut.  The live mask gates this through ``REROLL_BOSS_RPC_SUPPORTED``.
    """
    if str(phase) != "blind_select":
        return False
    if int(dollars) - int(bankrupt_at) - 10 < 0:
        return False
    vouchers = {str(v) for v in used_vouchers}
    if "v_retcon" in vouchers:
        return True
    return "v_directors_cut" in vouchers and not bool(boss_rerolled)


def apply_shop_reroll_guard(
    action: list[Any] | None,
    *,
    phase: str,
    rerolls_this_shop: int,
) -> tuple[list[Any] | None, bool]:
    """Force NextRound when a shop Reroll reaches the safety bound."""
    if (
        str(phase) == "shop"
        and int(rerolls_this_shop) >= SHOP_REROLL_CAP
        and action
        and str(action[0]) == "Reroll"
    ):
        return ["NextRound"], True
    return action, False

_GHOST_SPECTRAL_KEYS: frozenset[str] = frozenset(
    {
        "c_familiar",
        "c_grim",
        "c_incantation",
        "c_talisman",
        "c_aura",
        "c_wraith",
        "c_sigil",
        "c_ouija",
        "c_ectoplasm",
        "c_immolate",
        "c_ankh",
        "c_deja_vu",
        "c_hex",
        "c_trance",
        "c_medium",
        "c_cryptid",
        "c_soul",
        "c_black_hole",
    }
)


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower()) if value is not None else ""


_TAG_NORM_TO_KEY: dict[str, str] = {}
for _raw, _key in TAG_NAME_TO_KEY.items():
    _TAG_NORM_TO_KEY[_normalize_key(_raw)] = _key
    if _raw.lower().startswith("tag_"):
        _TAG_NORM_TO_KEY[_raw.lower()] = _key
for _key, _name in {
    "tag_boss": "Boss",
    "tag_buffoon": "Buffoon",
    "tag_charm": "Charm",
    "tag_coupon": "Coupon",
    "tag_d_six": "D6",
    "tag_double": "Double",
    "tag_economy": "Economy",
    "tag_ethereal": "Ethereal",
    "tag_foil": "Foil",
    "tag_garbage": "Garbage",
    "tag_handy": "Handy",
    "tag_holo": "Holographic",
    "tag_investment": "Investment",
    "tag_juggle": "Juggle",
    "tag_meteor": "Meteor",
    "tag_negative": "Negative",
    "tag_orbital": "Orbital",
    "tag_polychrome": "Polychrome",
    "tag_rare": "Rare",
    "tag_skip": "Skip",
    "tag_standard": "Standard",
    "tag_top_up": "Topup",
    "tag_top_up_alt": "Top-up",
    "tag_uncommon": "Uncommon",
    "tag_voucher": "Voucher",
}.items():
    if _key != "tag_top_up_alt":
        _TAG_NORM_TO_KEY[_normalize_key(_name)] = _key
        _TAG_NORM_TO_KEY[_normalize_key(_name + " Tag")] = _key

_BLIND_NORM_TO_KEY: dict[str, str] = {}
for _raw, _key in BLIND_NAME_TO_KEY.items():
    _BLIND_NORM_TO_KEY[_normalize_key(_raw)] = _key
    if _raw.lower().startswith("bl_"):
        _BLIND_NORM_TO_KEY[_raw.lower()] = _key
for _raw in list(BLIND_NAME_TO_KEY):
    if _raw.startswith("The "):
        _BLIND_NORM_TO_KEY.setdefault(_normalize_key(_raw[4:]), BLIND_NAME_TO_KEY[_raw])
_BLIND_NORM_TO_KEY.setdefault(_normalize_key("Small"), "bl_small")
_BLIND_NORM_TO_KEY.setdefault(_normalize_key("Big"), "bl_big")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BalatroBotError(RuntimeError):
    """Base exception for adapter errors."""


class BalatroBotTransportError(BalatroBotError):
    """Connection refused, timeout, socket reset, or HTTP transport failure."""


class BalatroBotProtocolError(BalatroBotError):
    """Malformed HTTP/JSON/JSON-RPC envelope or mismatched response id."""


class BalatroBotRPCError(BalatroBotError):
    """A JSON-RPC 2.0 ``error`` object returned by the BalatroBot server."""

    def __init__(
        self,
        code: int,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.code = int(code)
        self.message = str(message)
        self.data = dict(data) if isinstance(data, Mapping) else {}
        name = self.data.get("name")
        self.error_name = str(name) if name is not None else ""
        super().__init__(f"JSON-RPC error {self.code}: {self.message}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "data": self.data,
            "name": self.error_name,
        }


class StateTranslationError(BalatroBotError):
    """Raised when balatrobot ``gamestate`` cannot be translated safely."""


class ActionTranslationError(BalatroBotError):
    """Base exception for canonical-action -> RPC translation failures."""


class IllegalActionError(ActionTranslationError):
    """Action is not legal under the supplied ``ActionMask`` / current phase."""


class UnsupportedActionError(ActionTranslationError):
    """Canonical action has no safe BalatroBot endpoint equivalent."""


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 HTTP client
# ---------------------------------------------------------------------------

MAX_RPC_BODY_BYTES = 64 * 1024


@dataclass(frozen=True)
class RPCCommand:
    """One validated JSON-RPC call (``method`` + ``params``)."""

    method: str
    params: dict[str, Any] = field(default_factory=dict)

    def as_tuple(self) -> tuple[str, dict[str, Any]]:
        return self.method, self.params


class BalatroBotRPCClient:
    """Minimal stdlib HTTP/1.1 JSON-RPC 2.0 client for the balatrobot mod."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:12346",
        timeout: float = 30.0,
        *,
        max_body_bytes: int = MAX_RPC_BODY_BYTES,
    ) -> None:
        if not base_url or not isinstance(base_url, str):
            raise ValueError("base_url must be a non-empty string")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0.0:
            raise ValueError("timeout must be a positive finite number")
        self.max_body_bytes = int(max_body_bytes)
        self._next_id = 0

    def _allocate_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        request_id: int | None = None,
    ) -> Any:
        if not isinstance(method, str) or not method:
            raise ValueError("JSON-RPC method must be a non-empty string")
        request_id = self._allocate_id() if request_id is None else int(request_id)
        request_params = dict(params) if isinstance(params, Mapping) else {}
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": request_params,
            "id": request_id,
        }
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(body) > self.max_body_bytes:
            raise BalatroBotProtocolError(
                f"request body exceeds {self.max_body_bytes} bytes "
                f"({len(body)} bytes) for method {method!r}"
            )
        url = f"{self.base_url}/"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        if timeout is None:
            effective_timeout = self.timeout
        else:
            try:
                effective_timeout = float(timeout)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("timeout must be a positive finite number") from exc
            if not math.isfinite(effective_timeout) or effective_timeout <= 0.0:
                raise ValueError("timeout must be a positive finite number")
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                status = int(getattr(resp, "status", resp.getcode()))
                content_length_raw = None
                try:
                    headers = getattr(resp, "headers", None)
                    if headers is not None and hasattr(headers, "get"):
                        content_length_raw = headers.get("Content-Length")
                except Exception:
                    content_length_raw = None
                content_length: int | None = None
                if content_length_raw is not None:
                    try:
                        content_length = int(str(content_length_raw).strip())
                    except (TypeError, ValueError, OverflowError):
                        content_length = None
                if content_length is not None and content_length < 0:
                    content_length = None
                deadline = time.monotonic() + effective_timeout
                chunks: list[bytes] = []
                total = 0
                while True:
                    if time.monotonic() >= deadline:
                        raise BalatroBotTransportError(
                            f"timeout reading response body for balatrobot method {method!r}"
                        )
                    remaining_budget = self.max_body_bytes + 1 - total
                    if remaining_budget <= 0:
                        break
                    read_amt = min(4096, remaining_budget)
                    if hasattr(resp, "read1"):
                        chunk = resp.read1(read_amt)
                    else:
                        chunk = resp.read(read_amt)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > self.max_body_bytes:
                        raise BalatroBotProtocolError(
                            f"response body exceeds {self.max_body_bytes} bytes "
                            f"for method {method!r}"
                        )
                raw = b"".join(chunks)
                if (
                    content_length is not None
                    and content_length > self.max_body_bytes
                ):
                    raise BalatroBotProtocolError(
                        f"response Content-Length exceeds {self.max_body_bytes} bytes "
                        f"for method {method!r}"
                    )
                if content_length is not None and len(raw) < content_length:
                    raise BalatroBotProtocolError(
                        f"truncated HTTP response body for method {method!r}: "
                        f"got {len(raw)} of {content_length} bytes"
                    )
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail_bytes = exc.read(512)
                detail = detail_bytes.decode("utf-8", errors="replace")
            except Exception:
                detail = ""
            raise BalatroBotTransportError(
                f"HTTP {exc.code} from balatrobot method {method!r}"
                + (f": {detail}" if detail else "")
            ) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise BalatroBotTransportError(
                    f"timeout calling balatrobot method {method!r} at {url}"
                ) from exc
            if isinstance(reason, http.client.HTTPException):
                raise BalatroBotTransportError(
                    f"HTTP protocol error calling balatrobot method {method!r}: {reason}"
                ) from exc
            raise BalatroBotTransportError(
                f"cannot reach balatrobot at {url} for method {method!r}: {reason}"
            ) from exc
        except http.client.IncompleteRead as exc:
            raise BalatroBotProtocolError(
                f"incomplete HTTP response from balatrobot method {method!r}: "
                f"got {len(exc.partial)} bytes"
            ) from exc
        except http.client.HTTPException as exc:
            raise BalatroBotTransportError(
                f"HTTP protocol error calling balatrobot method {method!r}: {exc}"
            ) from exc
        except TimeoutError as exc:
            raise BalatroBotTransportError(
                f"timeout calling balatrobot method {method!r} at {url}"
            ) from exc
        except OSError as exc:
            raise BalatroBotTransportError(
                f"transport error calling balatrobot method {method!r}: {exc}"
            ) from exc
        if status < 200 or status >= 300:
            raise BalatroBotTransportError(
                f"unexpected HTTP status {status} from balatrobot method {method!r}"
            )
        if len(raw) > self.max_body_bytes:
            raise BalatroBotProtocolError(
                f"response body exceeds {self.max_body_bytes} bytes for method {method!r}"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BalatroBotProtocolError(
                f"non-UTF-8 response from balatrobot method {method!r}"
            ) from exc
        try:
            response = parse_json_strict(text)
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            detail_msg = getattr(exc, "msg", str(exc))
            raise BalatroBotProtocolError(
                f"invalid JSON response from balatrobot method {method!r}: {detail_msg}"
            ) from exc
        if not isinstance(response, Mapping):
            raise BalatroBotProtocolError(
                f"JSON-RPC response must be an object, got {type(response).__name__}"
            )
        if response.get("jsonrpc") != "2.0":
            raise BalatroBotProtocolError(
                f"unsupported JSON-RPC version: {response.get('jsonrpc')!r}"
            )
        resp_id = response.get("id")
        if resp_id != request_id:
            raise BalatroBotProtocolError(
                f"JSON-RPC id mismatch: sent {request_id!r}, got {resp_id!r}"
            )
        if "error" in response and response.get("error") is not None:
            err = response["error"]
            if not isinstance(err, Mapping):
                raise BalatroBotProtocolError("JSON-RPC error must be an object")
            code = err.get("code")
            message = err.get("message")
            if not isinstance(code, (int, float)) or isinstance(code, bool):
                raise BalatroBotProtocolError("JSON-RPC error.code must be numeric")
            if not isinstance(message, str):
                raise BalatroBotProtocolError("JSON-RPC error.message must be a string")
            data = err.get("data")
            raise BalatroBotRPCError(
                int(code),
                message,
                dict(data) if isinstance(data, Mapping) else None,
            )
        if "result" not in response:
            raise BalatroBotProtocolError("JSON-RPC response missing result/error")
        return response["result"]

    def _mapping_call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        result = self.call(method, params or {}, **kwargs)
        if not isinstance(result, Mapping):
            raise BalatroBotProtocolError(
                f"{method} result must be an object, got {type(result).__name__}"
            )
        return dict(result)

    @staticmethod
    def _nonneg_index(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be a non-negative integer")
        if value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return int(value)

    def health(self) -> dict[str, Any]:
        return self._mapping_call("health", {})

    def check_health(self) -> None:
        result = self.health()
        if result.get("status") != "ok":
            raise BalatroBotProtocolError(f"balatrobot health is not ok: {result!r}")

    def gamestate(self) -> dict[str, Any]:
        return self._mapping_call("gamestate", {})

    def start(self, deck: str, stake: str, seed: str | None = None) -> dict[str, Any]:
        deck_norm = normalize_deck_for_start(deck)
        stake_norm = normalize_stake_for_start(stake)
        if deck_norm is None:
            raise ValueError(f"invalid deck enum for start RPC: {deck!r}")
        if stake_norm is None:
            raise ValueError(f"invalid stake enum for start RPC: {stake!r}")
        params: dict[str, Any] = {"deck": deck_norm, "stake": stake_norm}
        if seed is not None:
            params["seed"] = seed
        return self._mapping_call("start", params)

    def select(self) -> dict[str, Any]:
        return self._mapping_call("select", {})

    def skip(self) -> dict[str, Any]:
        return self._mapping_call("skip", {})

    def play(self, cards: list[int]) -> dict[str, Any]:
        safe = [self._nonneg_index(c, "card") for c in cards]
        return self._mapping_call("play", {"cards": safe})

    def discard(self, cards: list[int]) -> dict[str, Any]:
        safe = [self._nonneg_index(c, "card") for c in cards]
        return self._mapping_call("discard", {"cards": safe})

    def cash_out(self) -> dict[str, Any]:
        return self._mapping_call("cash_out", {})

    def buy(
        self,
        *,
        card: int | None = None,
        voucher: int | None = None,
        pack: int | None = None,
    ) -> dict[str, Any]:
        return self._mapping_call(
            "buy", self._buy_params(card=card, voucher=voucher, pack=pack)
        )

    @classmethod
    def _buy_params(
        cls, *, card: int | None = None, voucher: int | None = None, pack: int | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if card is not None:
            params["card"] = cls._nonneg_index(card, "card")
        if voucher is not None:
            params["voucher"] = cls._nonneg_index(voucher, "voucher")
        if pack is not None:
            params["pack"] = cls._nonneg_index(pack, "pack")
        return params

    def reroll(self) -> dict[str, Any]:
        return self._mapping_call("reroll", {})

    def next_round(self) -> dict[str, Any]:
        return self._mapping_call("next_round", {})

    def sell(
        self,
        *,
        joker: int | None = None,
        consumable: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if joker is not None:
            params["joker"] = self._nonneg_index(joker, "joker")
        if consumable is not None:
            params["consumable"] = self._nonneg_index(consumable, "consumable")
        return self._mapping_call("sell", params)

    def use(self, consumable: int, cards: list[int] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {
            "consumable": self._nonneg_index(consumable, "consumable")
        }
        if cards:
            params["cards"] = [self._nonneg_index(c, "card") for c in cards]
        return self._mapping_call("use", params)

    def pack(
        self,
        *,
        card: int | None = None,
        targets: list[int] | None = None,
        skip: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if card is not None:
            params["card"] = self._nonneg_index(card, "card")
        if targets:
            params["targets"] = [self._nonneg_index(t, "target") for t in targets]
        if skip:
            params["skip"] = True
        return self._mapping_call("pack", params)

    def rearrange(self, kind: str, indices: list[int]) -> dict[str, Any]:
        if kind not in ("hand", "jokers", "consumables"):
            raise ValueError(f"unsupported rearrange kind: {kind!r}")
        safe = [self._nonneg_index(i, "index") for i in indices]
        return self._mapping_call("rearrange", {kind: safe})

    def menu(self) -> dict[str, Any]:
        return self._mapping_call("menu", {})

    def close(self) -> None:
        return None

    def __enter__(self) -> BalatroBotRPCClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Defensive value helpers for StateTranslator
# ---------------------------------------------------------------------------


def _raw_area_cards(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, Mapping):
        raw = value.get("cards")
    else:
        raw = value
    if isinstance(raw, (list, tuple)):
        return [card for card in raw if isinstance(card, Mapping)]
    return []


def _is_empty_alias_value(value: Any) -> bool:
    if isinstance(value, (Mapping, list, tuple)) and len(value) == 0:
        return True
    if isinstance(value, Mapping) and "cards" in value:
        cards = value.get("cards")
        if isinstance(cards, (list, tuple)) and len(cards) == 0:
            return True
    return False


def _lookup(mapping: Any, *keys: str, default: Any = None) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    first_empty: Any = _SENTINEL
    for key in keys:
        if key not in mapping:
            continue
        value = mapping[key]
        if value is None:
            continue
        if _is_empty_alias_value(value):
            if first_empty is _SENTINEL:
                first_empty = value
            continue
        return value
    if first_empty is not _SENTINEL:
        return first_empty
    return default


def _extra_lookup(obj: Any, *keys: str, default: Any = None) -> Any:
    found = _lookup(obj, *keys, default=_SENTINEL)
    if found is not _SENTINEL:
        return found
    if isinstance(obj, Mapping):
        for container_key in ("fsd", "extra", "ability"):
            container = obj.get(container_key)
            if isinstance(container, Mapping):
                found = _lookup(container, *keys, default=_SENTINEL)
                if found is not _SENTINEL:
                    return found
    return default


_SENTINEL = object()


def _nested_public_lookup(
    gamestate: Any,
    *keys: str,
    containers: tuple[str, ...] = (),
    default: Any = None,
) -> Any:
    """Look up public fields on the top level, then nested round/alias containers."""
    if not isinstance(gamestate, Mapping):
        return default
    for key in keys:
        if key in gamestate:
            value = gamestate[key]
            if value is not None and not _is_empty_alias_value(value):
                return value
    for container_key in (*containers, "fsd", "extra"):
        container = _as_mapping(gamestate.get(container_key))
        if not container:
            continue
        for key in keys:
            if key in container:
                value = container[key]
                if value is not None and not _is_empty_alias_value(value):
                    return value
    return default


def _normalize_blind_slot(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = _lookup(value, "slot", "name", "blind_on_deck", "key")
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    norm = _normalize_key(text)
    if norm in ("small", "smallblind", "blsmall"):
        return "Small"
    if norm in ("big", "bigblind", "blbig"):
        return "Big"
    if norm in ("boss", "bossblind"):
        return "Boss"
    return None


def _slot_from_blind_key(key: str | None) -> str | None:
    if not key:
        return None
    if key == "bl_small":
        return "Small"
    if key == "bl_big":
        return "Big"
    if key.startswith("bl_"):
        return "Boss"
    return None


def _blind_key_from_value(value: Any) -> str | None:
    if isinstance(value, Mapping):
        value = _lookup(value, "key", "blind_key", "id", "name", "label")
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    mapped = _blind_key_from_name(text)
    if mapped is not None:
        return mapped
    if text.lower().startswith("bl_"):
        return text.lower()
    return None


def _blind_name_from_key(key: str | None) -> str | None:
    if not key:
        return None
    for name, candidate in BLIND_NAME_TO_KEY.items():
        if candidate == key and not name.lower().startswith("bl_"):
            return name
    return None


def _has_blind_alias_content(extra_blind: Mapping[str, Any], extra_key: str | None) -> bool:
    if extra_key is not None:
        return True
    if not extra_blind:
        return False
    for key in (
        "key",
        "blind_key",
        "id",
        "name",
        "label",
        "slot",
        "blind_on_deck",
        "position",
        "chips_required",
        "chips",
        "score",
        "target",
        "target_chips",
        "chipsRequired",
        "is_boss",
        "boss",
        "type",
        "blind_type",
        "disabled",
        "is_disabled",
        "mouth_hand",
        "mouthHand",
        "eye_hands",
        "eyeHands",
    ):
        if key in extra_blind:
            value = extra_blind[key]
            if value is not None and not _is_empty_alias_value(value):
                return True
    return False


def _blind_on_deck_from_gamestate(gamestate: Mapping[str, Any]) -> str | None:
    raw = _nested_public_lookup(
        gamestate,
        "blind_on_deck",
        "blind_on_deck_name",
        "on_deck",
        containers=("round", "round_info", "current_round", "round_resets"),
    )
    slot = _normalize_blind_slot(raw)
    if slot is not None:
        return slot
    round_resets = _as_mapping(gamestate.get("round_resets"))
    return _normalize_blind_slot(
        _lookup(round_resets, "blind_on_deck", "on_deck")
    )


def _upcoming_boss_key_from_gamestate(gamestate: Mapping[str, Any]) -> str | None:
    raw = _nested_public_lookup(
        gamestate,
        "upcoming_boss_key",
        "boss_key",
        "next_boss_key",
        containers=("round", "round_info", "current_round", "round_resets"),
    )
    key = _blind_key_from_value(raw)
    if key in ("bl_small", "bl_big"):
        key = None
    if key is not None:
        return key
    blinds = _as_mapping(gamestate.get("blinds"))
    boss = _as_mapping(blinds.get("boss")) or _as_mapping(blinds.get("Boss"))
    if not boss:
        round_resets = _as_mapping(
            _lookup(
                gamestate,
                "round_resets",
                default=_lookup(
                    _as_mapping(gamestate.get("round")), "round_resets"
                ),
            )
        )
        choices = _as_mapping(
            _lookup(round_resets, "blind_choices", "blindChoices")
        )
        if choices:
            boss = _as_mapping(_lookup(choices, "Boss", "boss"))
            raw_choice = _lookup(choices, "Boss", "boss")
            if not boss and raw_choice is not None:
                key = _blind_key_from_value(raw_choice)
                if key in ("bl_small", "bl_big"):
                    key = None
                return key
    raw_key = _lookup(boss, "key", "blind_key", "id")
    key = _blind_key_from_value(raw_key)
    if key is None:
        key = _blind_key_from_value(_lookup(boss, "name", "label"))
    if key is None:
        key = _blind_key_from_name(_to_str(_lookup(boss, "name", "label", default="")))
    if key in ("bl_small", "bl_big"):
        return None
    return key


def _tag_key_from_item(item: Any) -> str | None:
    if item is None:
        return None
    if isinstance(item, Mapping):
        raw = _lookup(item, "key", "tag_key", "name", "tag_name", "id", "tag")
        return _tag_key_from_name(raw) if raw is not None else None
    if isinstance(item, (str, int, float)):
        return _tag_key_from_name(item)
    return None


def _tag_items_from_raw(raw: Any) -> list[Any]:
    if raw is None or isinstance(raw, (str, bytes)):
        return []
    if isinstance(raw, Mapping):
        if any(k in raw for k in ("key", "tag_key", "name", "tag_name", "id")):
            return [raw]
        for wrap_key in ("tags", "held_tags", "blind_tags", "items"):
            wrapped = raw.get(wrap_key)
            if isinstance(wrapped, (list, tuple)):
                return list(wrapped)
        values = [v for v in raw.values() if v is not None]
        if values and all(isinstance(v, (str, Mapping)) for v in values):
            return values
        return [k for k in raw.keys() if _tag_key_from_item(k) is not None]
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _coerce_tag_list(
    raw: Any,
    *,
    max_items: int | None = None,
    preserve_unknown_strings: bool = False,
) -> list[str | None]:
    if isinstance(raw, (str, bytes)):
        return [None] * max_items if max_items is not None else []
    items = _tag_items_from_raw(raw)
    out: list[str | None] = []
    for item in items:
        key = _tag_key_from_item(item)
        if key is None and preserve_unknown_strings and isinstance(item, str):
            text = item.strip()
            if text:
                key = text
        if key is not None:
            out.append(key)
        elif max_items is not None:
            out.append(None)
    if max_items is not None:
        out = out[:max_items]
        while len(out) < max_items:
            out.append(None)
    return out


def _parse_blind_tags_provided(raw: Any) -> list[str | None] | None:
    """Parse explicit blind_tags payload variants; None when not explicitly provided."""
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    if isinstance(raw, Mapping):
        if any(k in raw for k in ("Small", "small", "Big", "big")):
            def _slot_tag(slot_value: Any) -> str | None:
                if isinstance(slot_value, str):
                    return _tag_key_from_item(slot_value)
                parsed = _coerce_tag_list(slot_value, max_items=1)
                return parsed[0] if parsed else None

            small = _lookup(raw, "Small", "small")
            big = _lookup(raw, "Big", "big")
            return [_slot_tag(small), _slot_tag(big)]
        return None
    if isinstance(raw, (list, tuple)):
        return _coerce_tag_list(raw, max_items=2)
    return None


def _held_tags_from_gamestate(gamestate: Mapping[str, Any]) -> list[str]:
    raw = _nested_public_lookup(
        gamestate,
        "held_tags",
        "owned_tags",
        "tags",
        containers=("run", "round", "round_info", "current_round"),
    )
    parsed = _coerce_tag_list(raw, preserve_unknown_strings=True)
    return [tag for tag in parsed if tag is not None]


def _public_played_hand_count(snapshot: Mapping[str, Any] | None) -> float:
    if not isinstance(snapshot, Mapping):
        return 0.0
    rows = snapshot.get("poker_hands")
    if not isinstance(rows, (list, tuple)):
        return 0.0
    best = 0.0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        played = _to_int(row.get("played"), 0)
        if played > best:
            best = float(played)
    return best


def evaluate_joker_arithmetic(
    joker: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify one snapshot joker into public ``+Chips`` / ``+Mult`` / ``xMult``.

    Pure arithmetic evaluation (no strategy heuristics) using only public
    snapshot values:

    * ``chips_val`` / ``mult_val`` / ``x_mult_val``: current public arithmetic
      contributions (dynamic scaling jokers expose their current scaled value
      here via :class:`StateTranslator` / public ability state; e.g.
      Constellation's current ``x_mult_val``, Runner's current ``chips_val``,
      Supernova/Green Joker's current ``mult_val``).
    * ``is_scaling`` / ``scaling_counter``: public dynamic-scaling metadata; when
      a channel is known, the counter supplies the dynamic magnitude when the
      canonical field is still at its default. For Supernova the public
      ``snapshot["poker_hands"][*]["played"]`` count is used (+1 for the hand
      being evaluated); for Blue Joker the public ``deck_remaining`` count is
      used.
    * ``edition``: public Foil (+50 Chips), Holographic (+10 Mult) and
      Polychrome (x1.5 Mult) bonuses are applied when the corresponding
      canonical value is still at its default, avoiding double-counting on
      engine snapshots whose ``*_val`` fields already include the edition.
    * Public center arithmetic hints (from the game's public center data) are
      consulted only as a channel fallback when a live BalatroBot gamestate
      omits numeric ability fields; this keeps standard live snapshots
      classifiable without any strategy/name-tier rules.

    Category priority is ``xMult > +Mult > +Chips > neutral``: a joker with a
    multiplicative component must be placed after all additive components;
    within a category the order is score-invariant and kept stable by the
    caller (deterministic tie behavior).
    """
    card = _as_mapping(joker)
    key = _to_str(card.get("key"), "").strip()
    chips_val = max(0.0, _to_float(card.get("chips_val"), 0.0))
    mult_val = max(0.0, _to_float(card.get("mult_val"), 0.0))
    x_mult_val = max(1.0, _to_float(card.get("x_mult_val"), 1.0))
    is_scaling = _to_bool(card.get("is_scaling"), False)
    scaling_counter = max(0.0, _to_float(card.get("scaling_counter"), 0.0))
    edition = _to_str(card.get("edition"), "").strip().lower()
    ed_chips, ed_mult, ed_x = _EDITION_ARITHMETIC_BONUS.get(
        edition, (0.0, 0.0, 1.0)
    )
    acrobat_active = False
    if key == "j_acrobat":
        phase = _to_str(snapshot.get("phase"), "") if isinstance(snapshot, Mapping) else ""
        hands_left_raw = (
            snapshot.get("hands_left") if isinstance(snapshot, Mapping) else None
        )
        acrobat_active = (
            phase == "selecting_hand"
            and hands_left_raw is not None
            and max(0, _to_int(hands_left_raw, 0)) <= 1
        )
    if ed_chips > 0.0 and chips_val <= 0.0:
        chips_val = ed_chips
    if ed_mult > 0.0 and mult_val <= 0.0:
        mult_val = ed_mult
    if key == "j_acrobat":
        # Public scalar ability.extra=3 is Acrobat's last-hand xMult; it is
        # active only while selecting a hand with hands_left <= 1, else neutral.
        base_x = 3.0 if acrobat_active else 1.0
        x_mult_val = base_x * (ed_x if ed_x > 1.0 else 1.0)
    elif ed_x > 1.0 and x_mult_val <= 1.0:
        x_mult_val = ed_x

    explicit_signal = (
        chips_val > 1e-9 or mult_val > 1e-9 or x_mult_val > 1.0 + 1e-9
    )
    hint = _PUBLIC_JOKER_ARITHMETIC_HINTS.get(key)
    hint_channel: str | None = None
    if hint is not None:
        hint_category, hint_default = hint
        if hint_category == JOKER_ARITHMETIC_CATEGORY_CHIPS and chips_val <= 0.0:
            if key == "j_blue_joker" and isinstance(snapshot, Mapping):
                deck_remaining = _to_int(snapshot.get("deck_remaining"), 0)
                chips_val = max(
                    1.0,
                    _blue_joker_chips_per_card(card.get("extra"))
                    * float(max(0, deck_remaining)),
                )
            elif key == "j_odd_todd":
                chips_val = max(
                    1.0, _odd_todd_chips_per_card(card.get("extra"))
                )
            elif is_scaling and scaling_counter > 1.0:
                chips_val = scaling_counter
            elif key == "j_banner" and isinstance(snapshot, Mapping):
                discards_left = max(0, _to_int(snapshot.get("discards_left"), 0))
                chips_val = hint_default * float(discards_left)
            elif hint_default > 0.0:
                chips_val = hint_default
            elif is_scaling and scaling_counter > 0.0:
                chips_val = scaling_counter
            else:
                chips_val = 1.0
            hint_channel = hint_category
        elif hint_category == JOKER_ARITHMETIC_CATEGORY_MULT and mult_val <= 0.0:
            if key == "j_mystic_summit" and isinstance(snapshot, Mapping):
                d_remaining, summit_mult = _mystic_summit_extra(card.get("extra"))
                discards_left = max(0, _to_int(snapshot.get("discards_left"), 0))
                if discards_left == int(d_remaining):
                    mult_val = summit_mult
                    hint_channel = hint_category
            else:
                if key == "j_supernova":
                    if is_scaling and scaling_counter > 1.0:
                        mult_val = scaling_counter
                    else:
                        mult_val = _public_played_hand_count(snapshot) + 1.0
                elif is_scaling and scaling_counter > 0.0:
                    mult_val = scaling_counter
                elif hint_default > 0.0:
                    mult_val = hint_default
                else:
                    mult_val = max(1.0, scaling_counter)
                hint_channel = hint_category
        elif hint_category == JOKER_ARITHMETIC_CATEGORY_XMULT and x_mult_val <= 1.0:
            if key == "j_acrobat" and not acrobat_active:
                # Inactive Acrobat stays neutral (edition xMult still applies
                # above when present); do not apply the x3 hint.
                hint_channel = None
            else:
                if (is_scaling and scaling_counter > 1.0) or scaling_counter > 1.0:
                    x_mult_val = scaling_counter
                elif hint_default > 1.0:
                    x_mult_val = hint_default
                hint_channel = hint_category
        if hint_channel is not None and not explicit_signal:
            category = hint_channel
        elif x_mult_val > 1.0 + 1e-9:
            category = JOKER_ARITHMETIC_CATEGORY_XMULT
        elif mult_val > 1e-9:
            category = JOKER_ARITHMETIC_CATEGORY_MULT
        elif chips_val > 1e-9:
            category = JOKER_ARITHMETIC_CATEGORY_CHIPS
        else:
            category = JOKER_ARITHMETIC_CATEGORY_NEUTRAL
    elif x_mult_val > 1.0 + 1e-9:
        category = JOKER_ARITHMETIC_CATEGORY_XMULT
    elif mult_val > 1e-9:
        category = JOKER_ARITHMETIC_CATEGORY_MULT
    elif chips_val > 1e-9:
        category = JOKER_ARITHMETIC_CATEGORY_CHIPS
    else:
        category = JOKER_ARITHMETIC_CATEGORY_NEUTRAL
    return {
        "category": category,
        "category_rank": int(JOKER_ARITHMETIC_CATEGORY_RANK[category]),
        "chips": max(0.0, chips_val),
        "mult": max(0.0, mult_val),
        "x_mult": max(1.0, x_mult_val),
        "is_scaling": is_scaling,
        "scaling_counter": scaling_counter,
        "dynamic_value": (
            scaling_counter if is_scaling and scaling_counter > 0.0 else 0.0
        ),
        "edition": edition or None,
        "channel_hint": hint_channel,
    }


def classify_joker_arithmetic(
    joker: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
) -> str:
    """Return the public arithmetic category for one snapshot joker."""
    return str(evaluate_joker_arithmetic(joker, snapshot)["category"])


def classify_transient_ui_error(exc: BaseException | None) -> str | None:
    """Return ``"ui_not_ready"`` for bounded-retryable BalatroBot UI errors.

    BalatroBot returns Lua runtime failures as JSON-RPC ``INTERNAL_ERROR``
    (code -32000), e.g. ``attempt to index field 'buttons' (a nil value)`` or
    ``play() play button not found`` while the UI/animation/menu is still
    settling. Permanent protocol/validation/illegal-action errors
    (``BAD_REQUEST``, ``INVALID_STATE``, ``NOT_ALLOWED``, JSON-RPC transport or
    envelope errors) are never classified as transient UI errors.
    """
    if not isinstance(exc, BalatroBotRPCError):
        return None
    error_name = (exc.error_name or "").strip().upper()
    if error_name in {"BAD_REQUEST", "INVALID_STATE", "NOT_ALLOWED"}:
        return None
    if exc.code in {-32001, -32002, -32003}:
        return None
    # Only server-side Lua/internal failures can be transient UI-not-ready.
    if error_name and error_name != "INTERNAL_ERROR":
        return None
    if error_name != "INTERNAL_ERROR" and exc.code != -32000:
        return None
    message = (exc.message or "").lower()
    if not message:
        return None
    permanent_markers = (
        "invalid card index",
        "must provide",
        "can only",
        "not allowed",
        "requires one of these states",
        "unknown method",
        "bad request",
        "validation failed",
        "duplicate index",
        "index out of range",
    )
    if any(marker in message for marker in permanent_markers):
        return None
    if is_blind_transition_error(exc):
        # Exact BalatroBot endpoint assert family (select/skip) fired during a
        # phase transition (e.g. blind not yet materialized on deck). Keep the
        # safe matcher narrow so unrelated permanent errors stay permanent.
        return "ui_not_ready"
    ui_ui_patterns = (
        "field 'buttons'",
        'field "buttons"',
        "field `buttons`",
        "field 'uiroot'",
        'field "uiroot"',
        "field 'g.funcs'",
        'field "g.funcs"',
        "global 'buttons'",
        'global "buttons"',
        "buttons' (a nil value)",
        'buttons" (a nil value)',
        "button not found",
        "attempt to index field 'buttons'",
        "attempt to index a nil value (field 'buttons')",
        "attempt to call a nil value (field 'play_cards_from_highlighted')",
        "attempt to call a nil value (field 'discard_cards_from_highlighted')",
        "attempt to call a nil value (field 'select_blind')",
        "attempt to call a nil value (field 'cash_out')",
        "attempt to call a nil value (field 'toggle_shop')",
        "attempt to call a nil value (field 'reroll_shop')",
    )
    if any(pattern in message for pattern in ui_ui_patterns):
        return "ui_not_ready"
    # Generic Lua "attempt to index/call a nil value" is only transient when the
    # error explicitly mentions the game UI/buttons layer.
    if (
        ("attempt to index" in message or "attempt to call" in message)
        and "nil" in message
        and any(
            marker in message
            for marker in (
                "buttons",
                "button",
                "uiroot",
                "uibox",
                "g.funcs",
                "uie",
                "controller",
                "state_complete",
                "animation",
                "menu",
            )
        )
    ):
        return "ui_not_ready"
    if "not found" in message and "button" in message:
        return "ui_not_ready"
    return None


def is_blind_transition_error(exc: BaseException | None) -> bool:
    """True for BalatroBot's select()/skip() ``no blind on deck`` transition race."""
    if not isinstance(exc, BalatroBotRPCError):
        return False
    error_name = (exc.error_name or "").strip().upper()
    if error_name in {"BAD_REQUEST", "INVALID_STATE", "NOT_ALLOWED"}:
        return False
    if exc.code in {-32001, -32002, -32003}:
        return False
    if error_name and error_name != "INTERNAL_ERROR":
        return False
    if error_name != "INTERNAL_ERROR" and exc.code != -32000:
        return False
    message = (exc.message or "").lower()
    if "no blind on deck" not in message:
        return False
    return any(
        marker in message
        for marker in (
            "select() called with no blind on deck",
            "skip() called with no blind on deck",
            "select:",
            "skip:",
            "endpoints/select.lua",
            "endpoints/skip.lua",
        )
    )


def is_transient_ui_error(exc: BaseException | None) -> bool:
    """Return True when ``exc`` is a bounded-retryable UI-not-ready error."""
    return classify_transient_ui_error(exc) is not None


def classify_rpc_error(exc: BaseException | None) -> str:
    """Return a stable telemetry error class for a BalatroBot failure."""
    if exc is None:
        return "none"
    if isinstance(exc, BalatroBotTransportError):
        return "transport"
    if isinstance(exc, BalatroBotProtocolError):
        return "protocol"
    if isinstance(exc, BalatroBotRPCError):
        ui_class = classify_transient_ui_error(exc)
        if ui_class is not None:
            return ui_class
        name = (exc.error_name or "").strip().upper()
        if name in {"BAD_REQUEST", "INVALID_STATE", "NOT_ALLOWED"}:
            if name in {"INVALID_STATE", "NOT_ALLOWED"}:
                return "permanent_illegal_action"
            return "permanent_protocol"
        return "permanent_rpc"
    return type(exc).__name__


def _coerce_translation_int(value: Any, what: str) -> int:
    """Strict integer coercion for action/card normalization (no NaN/inf/overflow)."""
    if isinstance(value, bool):
        raise ActionTranslationError(f"{what} must be an integer, got bool")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ActionTranslationError(f"{what} must be an integer, got {value!r}")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ActionTranslationError(f"{what} must be an integer, got empty string")
        try:
            return int(text, 10)
        except (ValueError, OverflowError) as exc:
            raise ActionTranslationError(f"{what} must be an integer, got {value!r}") from exc
    raise ActionTranslationError(
        f"{what} must be an integer, got {type(value).__name__}"
    )


def snapshot_pack_cards(snapshot: Mapping[str, Any] | None) -> list[Any]:
    """Return materialized pack card entries, tolerating list/dict/None values."""
    if not isinstance(snapshot, Mapping):
        return []
    raw = snapshot.get("pack_cards")
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        if "cards" in raw:
            cards = raw.get("cards")
            if isinstance(cards, (list, tuple)):
                return [card for card in cards if isinstance(card, Mapping)]
            return []
        return [value for value in raw.values() if isinstance(value, Mapping)]
    if isinstance(raw, (list, tuple)):
        return [card for card in raw if isinstance(card, Mapping)]
    return []


def snapshot_has_pack_cards(snapshot: Mapping[str, Any] | None) -> bool:
    """Return True only when the snapshot contains at least one pack card."""
    return bool(snapshot_pack_cards(snapshot))


def pack_skip_legal(
    snapshot: Mapping[str, Any] | None,
    *,
    pack_kind: str = "",
) -> bool:
    """Mirror Rust `can_skip_booster` (`dealt_or_none`) and PlayerView pack-kind rules.

    A pack with no materialized cards cannot be skipped.  Arcana/Spectral packs also
    require a dealt hand (or a hand limit of zero); Celestial/Standard/Buffoon packs
    can be skipped while the hand is empty.  When the raw BalatroBot view lacks a
    pack kind, infer it from the pack card's public set (Tarot/Spectral need a hand).
    """
    if not isinstance(snapshot, Mapping):
        return False
    pack_cards = snapshot_pack_cards(snapshot)
    if not pack_cards:
        return False
    hand = list(snapshot.get("hand") or [])
    hand_limit = max(0, _to_int(snapshot.get("hand_size"), 8))
    if str(pack_kind).strip():
        normalized_kind = _normalize_key(pack_kind)
        needs_dealt_hand = normalized_kind in {
            "arcana",
            "tarot",
            "tarotpack",
            "spectral",
            "spectralpack",
        }
    else:
        sets = {
            _to_str(card.get("set"), "").strip().lower()
            for card in pack_cards
            if isinstance(card, Mapping)
        }
        needs_dealt_hand = bool(sets & {"tarot", "spectral"})
    if not needs_dealt_hand:
        return True
    return bool(hand) or hand_limit <= 0


class StateTranslator:
    """Translate balatrobot ``gamestate`` JSON to canonical snapshot/mask dicts."""

    def __init__(self, *, strict: bool = False) -> None:
        self.strict = bool(strict)

    # -- public API ---------------------------------------------------------

    def translate(self, gamestate: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(gamestate, Mapping):
            raise StateTranslationError(
                f"gamestate must be a JSON object, got {type(gamestate).__name__}"
            )
        phase = self._phase(gamestate)
        snapshot = self._snapshot(gamestate, phase)
        mask = self._action_mask(gamestate, snapshot, phase)
        return snapshot, mask

    def translate_snapshot(self, gamestate: Mapping[str, Any]) -> dict[str, Any]:
        return self.translate(gamestate)[0]

    def translate_mask(self, gamestate: Mapping[str, Any]) -> dict[str, Any]:
        return self.translate(gamestate)[1]

    # -- field mapping helpers ---------------------------------------------

    def _phase(self, gamestate: Mapping[str, Any]) -> str:
        raw = _lookup(gamestate, "state", "phase")
        if raw is None:
            return "game_over"
        if not isinstance(raw, str):
            raise StateTranslationError(f"gamestate.state must be a string, got {raw!r}")
        normalized = normalize_session_phase(raw.strip())
        if normalized is None or normalized in (
            SessionPhase.MENU,
            SessionPhase.SPLASH,
        ):
            raise StateTranslationError(f"unsupported balatrobot state: {raw!r}")
        return normalized.value

    @staticmethod
    def _deck_key(gamestate: Mapping[str, Any]) -> str:
        raw = _lookup(gamestate, "back", "deck_key", "deck")
        if isinstance(raw, Mapping):
            raw = _lookup(raw, "key", "name", "back")
        if raw is None:
            return ""
        text = str(raw).strip()
        if text in DECK_NAME_TO_KEY:
            return DECK_NAME_TO_KEY[text]
        upper = text.upper()
        if upper in DECK_NAME_TO_KEY:
            return DECK_NAME_TO_KEY[upper]
        lower = text.lower()
        if lower in DECK_KEY_TO_NAME:
            return lower
        normalized = re.sub(r"\s+deck$", "", upper.strip())
        if normalized in DECK_NAME_TO_KEY:
            return DECK_NAME_TO_KEY[normalized]
        return lower if lower.startswith("b_") else ""

    @staticmethod
    def _stake_level(gamestate: Mapping[str, Any]) -> int:
        raw = _lookup(gamestate, "stake")
        if raw is None:
            return 1
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return min(8, max(1, _to_int(raw, 1)))
        text = str(raw).strip()
        if text.upper() in STAKE_NAME_TO_LEVEL:
            return STAKE_NAME_TO_LEVEL[text.upper()]
        return min(8, max(1, _to_int(text, 1)))

    @staticmethod
    def _round_info(gamestate: Mapping[str, Any]) -> Mapping[str, Any]:
        round_obj = gamestate.get("round")
        if isinstance(round_obj, Mapping):
            return round_obj
        round_nested = gamestate.get("round_info")
        return round_nested if isinstance(round_nested, Mapping) else {}

    def _area(
        self, gamestate: Mapping[str, Any], *keys: str
    ) -> tuple[Mapping[str, Any], list[Any]]:
        first_result: tuple[Mapping[str, Any], list[Any]] | None = None
        for key in keys:
            if key not in gamestate:
                continue
            value = gamestate[key]
            if value is None:
                continue
            if isinstance(value, list):
                cards = [card for card in value if isinstance(card, Mapping)]
                result = ({}, cards)
            elif isinstance(value, Mapping):
                raw_cards = value.get("cards")
                cards = (
                    [card for card in raw_cards if isinstance(card, Mapping)]
                    if isinstance(raw_cards, (list, tuple))
                    else []
                )
                result = (value, cards)
            else:
                continue
            if first_result is None:
                first_result = result
            if result[1]:
                return result
            count = _to_int(result[0].get("count"), 0) if result[0] else 0
            if count > 0 and result[1] == [] and not isinstance(value, Mapping):
                return result
        return first_result if first_result is not None else ({}, [])

    @staticmethod
    def _parse_rank(raw: Any) -> str | None:
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        if text in _RANK_LETTER_TO_NAME:
            return _RANK_LETTER_TO_NAME[text]
        if text.upper() in _RANK_LETTER_TO_NAME:
            return _RANK_LETTER_TO_NAME[text.upper()]
        low = text.lower()
        for name in ("jack", "queen", "king", "ace"):
            if low == name:
                return name.capitalize()
        return None

    @staticmethod
    def _parse_suit(raw: Any) -> str | None:
        if raw is None:
            return None
        text = str(raw).strip()
        if not text:
            return None
        if text in _SUIT_LETTER_TO_NAME:
            return _SUIT_LETTER_TO_NAME[text]
        if text.upper() in _SUIT_LETTER_TO_NAME:
            return _SUIT_LETTER_TO_NAME[text.upper()]
        if text.capitalize() in _SUIT_NAME_TO_INDEX:
            return text.capitalize()
        return None

    def _rank_suit_from_card(self, card: Mapping[str, Any]) -> tuple[str | None, str | None]:
        value = _as_mapping(card.get("value"))
        rank = self._parse_rank(
            _lookup(value, "rank", "value", default=_extra_lookup(card, "rank"))
        )
        suit = self._parse_suit(_lookup(value, "suit", default=_extra_lookup(card, "suit")))
        key = _to_str(_lookup(card, "key", default=""))
        match = re.match(r"^([HDCS])_([2-9TJQKA])$", key.strip().upper())
        if match:
            if suit is None:
                suit = self._parse_suit(match.group(1))
            if rank is None:
                rank = self._parse_rank(match.group(2))
        return rank, suit

    @staticmethod
    def _card_key(card: Mapping[str, Any]) -> str:
        return _to_str(_extra_lookup(card, "key", default="")).strip()

    @staticmethod
    def _is_playing_card_key(key: str) -> bool:
        return bool(re.match(r"^[HDCS]_[2-9TJQKA]$", key.strip().upper()))

    def _map_set(self, card: Mapping[str, Any], key: str) -> str:
        raw = _extra_lookup(card, "set")
        if raw is not None:
            text = _to_str(raw).strip()
            if text in SET_ALIASES:
                return SET_ALIASES[text]
            mapped = SET_ALIASES.get(text.upper())
            if mapped is not None:
                return mapped
        if self._is_playing_card_key(key):
            return "Enhanced" if _extra_lookup(card, "enhancement") else "Default"
        if key.startswith("j_"):
            return "Joker"
        if key.startswith("c_"):
            return "Spectral" if key in _GHOST_SPECTRAL_KEYS else "Tarot"
        if key.startswith("v_"):
            return "Voucher"
        if key.startswith("p_"):
            return "Booster"
        return "Default"

    @staticmethod
    def _map_edition(raw: Any) -> str | None:
        if raw is None:
            return None
        text = _to_str(raw).strip()
        if not text:
            return None
        return _EDITION_ALIASES.get(text) or _EDITION_ALIASES.get(text.upper())

    @staticmethod
    def _map_seal(raw: Any) -> str | None:
        if raw is None:
            return None
        text = _to_str(raw).strip()
        if not text:
            return None
        return _SEAL_ALIASES.get(text) or _SEAL_ALIASES.get(text.upper())

    @staticmethod
    def _map_enhancement(raw: Any, set_name: str, key: str) -> str | None:
        if raw is None:
            return None
        if set_name not in ("Default", "Enhanced") and not re.match(
            r"^[HDCS]_[2-9TJQKA]$", key.strip().upper()
        ):
            return None
        text = _to_str(raw).strip()
        if not text:
            return None
        return _ENHANCEMENT_ALIASES.get(text) or _ENHANCEMENT_ALIASES.get(text.upper())

    def _edition_from_card(self, card: Mapping[str, Any]) -> str | None:
        modifier = _as_mapping(card.get("modifier"))
        return self._map_edition(
            _extra_lookup(card, "edition", default=_lookup(modifier, "edition"))
        )

    def _seal_from_card(self, card: Mapping[str, Any]) -> str | None:
        modifier = _as_mapping(card.get("modifier"))
        return self._map_seal(_extra_lookup(card, "seal", default=_lookup(modifier, "seal")))

    def _enhancement_from_card(self, card: Mapping[str, Any], set_name: str) -> str | None:
        modifier = _as_mapping(card.get("modifier"))
        return self._map_enhancement(
            _extra_lookup(card, "enhancement", default=_lookup(modifier, "enhancement")),
            set_name,
            self._card_key(card),
        )

    @staticmethod
    def _sort_id(card: Mapping[str, Any], fallback: int) -> int:
        raw = _extra_lookup(card, "sort_id", "id")
        return _to_int(raw, fallback) if raw is not None else int(fallback)

    @staticmethod
    def _index(card: Mapping[str, Any], fallback: int) -> int:
        raw = _extra_lookup(card, "index")
        value = _to_int(raw, fallback) if raw is not None else int(fallback)
        return value if value >= 0 else int(fallback)

    @staticmethod
    def _buy_cost(card: Mapping[str, Any]) -> int:
        cost = _as_mapping(card.get("cost"))
        extra = _extra_lookup(card, "cost")
        if isinstance(extra, (int, float)) and not isinstance(extra, bool):
            return _to_int(extra, 0)
        buy = _lookup(cost, "buy")
        if buy is not None:
            return _to_int(buy, 0)
        sell = _lookup(cost, "sell")
        if sell is not None:
            return _to_int(sell, 0)
        return _to_int(_extra_lookup(card, "cost_buy", "cost"), 0)

    @staticmethod
    def _sell_cost(card: Mapping[str, Any]) -> int:
        cost = _as_mapping(card.get("cost"))
        extra = _extra_lookup(card, "sell_cost")
        if extra is not None:
            return _to_int(extra, 0)
        sell = _lookup(cost, "sell")
        if sell is not None:
            return _to_int(sell, 0)
        return 0

    @staticmethod
    def _playing_card_base_chips(
        enhancement: str | None,
        rank: str | None,
        extra_chips: Any,
        *,
        has_extra: bool = False,
    ) -> float:
        if has_extra:
            return _to_float(extra_chips, 0.0)
        if enhancement == "m_stone":
            return 50.0
        nominal = _RANK_NOMINAL_CHIPS.get(rank or "", 0.0)
        if enhancement == "m_bonus":
            nominal += 30.0
        return nominal

    def _translate_hand_card(self, card: Any, index: int) -> dict[str, Any]:
        card_map = _as_mapping(card)
        state = _as_mapping(card_map.get("state"))
        hidden = _to_bool(_lookup(state, "hidden", default=_extra_lookup(card_map, "hidden")))
        forced = _to_bool(_extra_lookup(card_map, "forced_selection"))
        if hidden:
            return {
                "index": self._index(card_map, index),
                "sort_id": 0,
                "rank": None,
                "suit": None,
                "enhancement": None,
                "edition": None,
                "seal": None,
                "debuffed": False,
                "forced_selection": forced,
                "base_chips": 0.0,
            }
        key = self._card_key(card_map)
        set_name = self._map_set(card_map, key)
        rank, suit = self._rank_suit_from_card(card_map)
        enhancement = self._enhancement_from_card(card_map, set_name)
        if enhancement == "m_stone":
            rank = None
            suit = None
        extra_chips = _extra_lookup(card_map, "base_chips", default=_SENTINEL)
        base_chips = self._playing_card_base_chips(
            enhancement,
            rank,
            None if extra_chips is _SENTINEL else extra_chips,
            has_extra=extra_chips is not _SENTINEL,
        )
        return {
            "index": self._index(card_map, index),
            "sort_id": self._sort_id(card_map, index),
            "rank": rank,
            "suit": suit,
            "enhancement": enhancement,
            "edition": self._edition_from_card(card_map),
            "seal": self._seal_from_card(card_map),
            "debuffed": _to_bool(
                _lookup(state, "debuff", "debuffed", default=_extra_lookup(card_map, "debuffed"))
            ),
            "forced_selection": forced,
            "base_chips": base_chips,
        }

    def _sticker_fields(self, card: Mapping[str, Any]) -> dict[str, Any]:
        modifier = _as_mapping(card.get("modifier"))
        eternal = _to_bool(_extra_lookup(card, "eternal", default=_lookup(modifier, "eternal")))
        rental = _to_bool(_extra_lookup(card, "rental", default=_lookup(modifier, "rental")))
        perish_raw = _extra_lookup(
            card, "perish_tally", default=_lookup(modifier, "perishable", "perish_tally")
        )
        perishable_extra = _extra_lookup(card, "perishable")
        if perishable_extra is not None:
            perishable = _to_bool(perishable_extra)
            perish_tally = _to_float(_extra_lookup(card, "perish_tally"), 0.0)
        elif isinstance(perish_raw, bool):
            perishable = perish_raw
            perish_tally = _to_float(_extra_lookup(card, "perish_tally"), 0.0)
        elif perish_raw is not None:
            tally = _to_float(perish_raw, 0.0)
            perishable = tally > 0.0
            perish_tally = tally
        else:
            perishable = False
            perish_tally = 0.0
        return {
            "eternal": eternal,
            "perishable": perishable,
            "rental": rental,
            "perish_tally": perish_tally,
        }

    _ABILITY_MARKERS: tuple[str, ...] = (
        "mult",
        "h_mult",
        "h_x_mult",
        "h_dollars",
        "p_dollars",
        "t_mult",
        "t_chips",
        "x_mult",
        "Xmult",
        "xmult",
        "h_size",
        "d_size",
        "extra_value",
        "perma_bonus",
        "bonus",
        "hands_played_at_create",
        "extra",
        "forced_selection",
        "invis_rounds",
        "caino_xmult",
        "yorick_discards",
        "burnt_hand",
        "loyalty_remaining",
        "to_do_poker_hand",
        "couponed",
        "played_this_ante",
        "perma_debuff",
        "queue_negative_removal",
        "chips",
    )

    @classmethod
    def _ability_source(cls, card: Mapping[str, Any]) -> Mapping[str, Any]:
        for container_key in ("ability", "fsd", "extra"):
            candidate = card.get(container_key)
            if isinstance(candidate, Mapping) and any(
                marker in candidate for marker in cls._ABILITY_MARKERS
            ):
                return candidate
        return {}

    @staticmethod
    def _ability_lookup(
        card: Mapping[str, Any],
        ability: Mapping[str, Any],
        *keys: str,
        default: Any = None,
    ) -> Any:
        for key in keys:
            if key in ability:
                return ability[key]
        for key in keys:
            found = _extra_lookup(card, key, default=_SENTINEL)
            if found is not _SENTINEL:
                return found
        return default

    def _resolved_joker_ability(
        self, card: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Resolve public joker ability fields (explicit > legacy aliases > center/effect)."""
        key = self._card_key(card)
        ability = _public_joker_ability_defaults(key)
        explicit = self._ability_source(card)
        if not explicit:
            _apply_public_joker_effect(ability, key, card)
            return ability
        for ability_field in _ABILITY_NUMERIC_FIELDS:
            aliases = (
                (ability_field, "Xmult", "xmult")
                if ability_field == "x_mult"
                else (ability_field,)
            )
            found: Any = _SENTINEL
            for alias in aliases:
                if alias in explicit:
                    found = explicit[alias]
                    break
            if found is _SENTINEL:
                found = _extra_lookup(card, *aliases, default=_SENTINEL)
            if found is not _SENTINEL:
                ability[ability_field] = _to_float(found, ability[ability_field])
        if "extra" in explicit:
            ability["extra"] = _public_json_value(explicit.get("extra"))
        for ability_field in _ABILITY_OPTIONAL_NUMERIC_FIELDS:
            raw = self._ability_lookup(
                card, explicit, ability_field, default=_SENTINEL
            )
            if raw is _SENTINEL:
                continue
            if raw is None or isinstance(raw, bool):
                ability[ability_field] = None
            else:
                try:
                    val = float(raw)
                except (TypeError, ValueError, OverflowError):
                    val = float("nan")
                ability[ability_field] = val if math.isfinite(val) else None
        todo_raw = self._ability_lookup(
            card, explicit, "to_do_poker_hand", default=None
        )
        if isinstance(todo_raw, Mapping):
            todo_raw = _lookup(todo_raw, "name", "key")
        todo_text = _to_str(todo_raw).strip() if todo_raw is not None else ""
        if todo_text:
            ability["to_do_poker_hand"] = todo_text
        for ability_field in _ABILITY_BOOL_FIELDS:
            found = _SENTINEL
            if ability_field in explicit:
                found = explicit[ability_field]
            else:
                found = _extra_lookup(card, ability_field, default=_SENTINEL)
            if found is not _SENTINEL:
                ability[ability_field] = _to_bool(found, False)
        return ability

    def _joker_ability_fields(
        self,
        card: Mapping[str, Any],
        *,
        hidden: bool = False,
    ) -> dict[str, Any]:
        """Translate public PlayerView ability fields (F2 zero-drop) matching schema.rs."""
        if hidden:
            numeric_defaults = {
                ability_field: 0.0 for ability_field in _ABILITY_NUMERIC_FIELDS
            }
            return {
                **numeric_defaults,
                "extra": None,
                "forced_selection": False,
                "invis_rounds": None,
                "caino_xmult": None,
                "yorick_discards": None,
                "burnt_hand": None,
                "loyalty_remaining": None,
                "to_do_poker_hand": None,
                "couponed": False,
                "played_this_ante": False,
                "perma_debuff": False,
                "queue_negative_removal": False,
            }
        ability = self._resolved_joker_ability(card)
        fields: dict[str, Any] = {
            ability_field: _to_float(ability.get(ability_field), 0.0)
            for ability_field in _ABILITY_NUMERIC_FIELDS
        }
        fields["extra"] = _public_json_value(ability.get("extra"))
        fields["forced_selection"] = _to_bool(
            ability.get("forced_selection"), False
        )
        for option_key in _ABILITY_OPTIONAL_NUMERIC_FIELDS:
            raw = ability.get(option_key)
            if raw is None or isinstance(raw, bool):
                fields[option_key] = None
            else:
                try:
                    value = float(raw)
                except (TypeError, ValueError, OverflowError):
                    value = float("nan")
                fields[option_key] = value if math.isfinite(value) else None
        todo_raw = ability.get("to_do_poker_hand")
        todo_text = _to_str(todo_raw).strip() if todo_raw is not None else ""
        fields["to_do_poker_hand"] = todo_text or None
        for flag_key in (
            "couponed",
            "played_this_ante",
            "perma_debuff",
            "queue_negative_removal",
        ):
            fields[flag_key] = _to_bool(ability.get(flag_key), False)
        return fields

    def _joker_functional_fields(
        self,
        card: Mapping[str, Any],
        *,
        phase: Any = None,
        hands_left: Any = None,
        discards_left: Any = None,
        deck_remaining: Any = None,
    ) -> dict[str, Any]:
        """Translate public joker functional stats mirroring balatro-core::extract.rs.

        Canonical aliases (top-level or ``fsd``/``extra``/``ability``) win when
        present. Otherwise the public center ability defaults plus any dynamic
        value exposed by the public UI effect are used, followed by the same
        edition arithmetic bonus extraction as the Rust core.
        """
        card_map = _as_mapping(card)
        direct_chips = _extra_lookup(card_map, "chips_val", default=_SENTINEL)
        direct_mult = _extra_lookup(card_map, "mult_val", default=_SENTINEL)
        direct_x = _extra_lookup(card_map, "x_mult_val", default=_SENTINEL)
        direct_scaling = _extra_lookup(card_map, "is_scaling", default=_SENTINEL)
        direct_counter = _extra_lookup(card_map, "scaling_counter", default=_SENTINEL)

        key = self._card_key(card_map)
        ability = self._resolved_joker_ability(card_map)
        raw_chips = max(0.0, _to_float(ability.get("t_chips"), 0.0))
        raw_mult = max(
            0.0,
            _to_float(ability.get("mult"), 0.0)
            + _to_float(ability.get("t_mult"), 0.0),
        )
        raw_x = max(1.0, _to_float(ability.get("x_mult"), 1.0))
        caino_raw = ability.get("caino_xmult")
        if caino_raw is not None and not isinstance(caino_raw, bool):
            raw_x = max(raw_x, _to_float(caino_raw, 0.0))
        extra = ability.get("extra")
        if isinstance(extra, Mapping):
            if key == "j_half":
                # Half Joker (+Mult when played hand has <= size cards) depends
                # on the chosen PlayHand subset; evaluated per-subset in combat.
                pass
            elif key == "j_mystic_summit":
                d_remaining, summit_mult = _mystic_summit_extra(extra)
                if (
                    discards_left is not None
                    and max(0, _to_int(discards_left, 0)) == int(d_remaining)
                ):
                    raw_mult += summit_mult
            elif key in ("j_blue_joker", "j_odd_todd"):
                # Blue Joker is evaluated per remaining deck card below; Odd Todd
                # is per scored odd-rank card in combat_physics. Never also fold
                # their mapping extra into flat chips_val (double counting).
                pass
            else:
                raw_chips += max(0.0, _to_float(extra.get("chips"), 0.0))
                raw_mult += max(0.0, _to_float(extra.get("mult"), 0.0))
                for extra_key in ("x_mult", "Xmult", "xmult"):
                    if extra_key in extra:
                        xm_val = _to_float(extra.get(extra_key), 0.0)
                        if xm_val > 1.0:
                            raw_x = max(raw_x, xm_val)
        if key == "j_blue_joker" and deck_remaining is not None:
            raw_chips += _blue_joker_chips_per_card(extra) * float(
                max(0, _to_int(deck_remaining, 0))
            )
        # Scalar exact-value jokers such as j_odd_todd (extra=31) are per-scored-card
        # effects; combat scoring applies them to matching cards, not unconditionally.
        # j_certificate has no immediate scoring effect (round-start hand addition only).

        edition = self._edition_from_card(card_map)
        ed_chips, ed_mult, ed_x = _EDITION_ARITHMETIC_BONUS.get(
            edition or "", (0.0, 0.0, 1.0)
        )
        chips_val = max(0.0, raw_chips + ed_chips)
        mult_val = max(0.0, raw_mult + ed_mult)
        if key == "j_acrobat":
            # Public scalar ability.extra=3 is Acrobat's last-hand xMult,
            # active only while selecting a hand with hands_left <= 1.
            acrobat_active = (
                _to_str(phase, "") == "selecting_hand"
                and hands_left is not None
                and max(0, _to_int(hands_left, 0)) <= 1
            )
            base_x = 3.0 if acrobat_active else 1.0
            x_mult_val = base_x * (ed_x if ed_x > 1.0 else 1.0)
        else:
            x_mult_val = max(1.0, raw_x) * (ed_x if ed_x > 1.0 else 1.0)
        if direct_chips is not _SENTINEL:
            chips_val = _to_float(direct_chips, 0.0)
        if direct_mult is not _SENTINEL:
            mult_val = _to_float(direct_mult, 0.0)
        if key != "j_acrobat" and direct_x is not _SENTINEL:
            x_mult_val = _to_float(direct_x, 1.0)
        if direct_scaling is not _SENTINEL:
            is_scaling = _to_bool(direct_scaling, False)
        else:
            is_scaling = key in _IS_SCALING_JOKER_KEYS
        if direct_counter is not _SENTINEL:
            scaling_counter = _to_float(direct_counter, 0.0)
        elif is_scaling:
            counter = 0.0
            if caino_raw is not None and not isinstance(caino_raw, bool):
                counter = _to_float(caino_raw, 0.0)
            elif _to_float(ability.get("x_mult"), 1.0) > 1.0:
                counter = _to_float(ability.get("x_mult"), 0.0)
            elif _to_float(ability.get("mult"), 0.0) > 0.0:
                counter = _to_float(ability.get("mult"), 0.0)
            elif _to_float(ability.get("t_chips"), 0.0) > 0.0:
                counter = _to_float(ability.get("t_chips"), 0.0)
            elif isinstance(extra, Mapping):
                for extra_key in ("chips", "mult", "x_mult", "Xmult", "dollars"):
                    if extra_key in extra and extra.get(extra_key) is not None:
                        counter = _to_float(extra.get(extra_key), 0.0)
                        break
            elif isinstance(extra, (int, float)) and not isinstance(extra, bool):
                counter = _to_float(extra, 0.0)
            scaling_counter = max(0.0, counter)
        else:
            scaling_counter = 0.0
        return {
            "chips_val": chips_val,
            "mult_val": mult_val,
            "x_mult_val": x_mult_val,
            "is_scaling": bool(is_scaling),
            "scaling_counter": scaling_counter,
        }

    @staticmethod
    def _card_name(card: Mapping[str, Any], key: str) -> str:
        value = _as_mapping(card.get("value"))
        return _to_str(
            _extra_lookup(
                card,
                "name",
                "label",
                default=_lookup(value, "effect", default=key),
            ),
            key,
        )

    def _translate_joker(
        self,
        card: Any,
        index: int,
        *,
        phase: Any = None,
        hands_left: Any = None,
        discards_left: Any = None,
        deck_remaining: Any = None,
    ) -> dict[str, Any]:
        card_map = _as_mapping(card)
        state = _as_mapping(card_map.get("state"))
        hidden = _to_bool(_lookup(state, "hidden", default=_extra_lookup(card_map, "hidden")))
        if hidden:
            return {
                "index": self._index(card_map, index),
                "sort_id": 0,
                "key": "hidden",
                "name": "Hidden Joker",
                "edition": None,
                "sell_cost": 0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "debuffed": False,
                "chips_val": 0.0,
                "mult_val": 0.0,
                "x_mult_val": 1.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "perish_tally": 0.0,
                **self._joker_ability_fields(card_map, hidden=True),
            }
        key = self._card_key(card_map)
        stickers = self._sticker_fields(card_map)
        return {
            "index": self._index(card_map, index),
            "sort_id": self._sort_id(card_map, index),
            "key": key,
            "name": self._card_name(card_map, key),
            "edition": self._edition_from_card(card_map),
            "sell_cost": self._sell_cost(card_map),
            "eternal": stickers["eternal"],
            "perishable": stickers["perishable"],
            "rental": stickers["rental"],
            "debuffed": _to_bool(
                _lookup(state, "debuff", "debuffed", default=_extra_lookup(card_map, "debuffed"))
            ),
            **self._joker_functional_fields(
                card_map,
                phase=phase,
                hands_left=hands_left,
                discards_left=discards_left,
                deck_remaining=deck_remaining,
            ),
            "perish_tally": stickers["perish_tally"],
            **self._joker_ability_fields(card_map),
        }

    def _translate_consumable(self, card: Any, index: int) -> dict[str, Any]:
        card_map = _as_mapping(card)
        key = self._card_key(card_map)
        return {
            "index": self._index(card_map, index),
            "sort_id": self._sort_id(card_map, index),
            "key": key,
            "name": self._card_name(card_map, key),
            "set": self._map_set(card_map, key),
            "sell_cost": self._sell_cost(card_map),
        }

    def _translate_shop_item(self, card: Any, index: int) -> dict[str, Any]:
        card_map = _as_mapping(card)
        key = self._card_key(card_map)
        set_name = self._map_set(card_map, key)
        rank, suit = self._rank_suit_from_card(card_map)
        is_playing_card = set_name in ("Default", "Enhanced") or self._is_playing_card_key(key)
        enhancement = self._enhancement_from_card(card_map, set_name)
        if is_playing_card and enhancement == "m_stone":
            rank = None
            suit = None
        if not is_playing_card:
            rank = None
            suit = None
            enhancement = None
        extra_chips = _extra_lookup(card_map, "base_chips", default=_SENTINEL)
        if is_playing_card:
            base_chips = self._playing_card_base_chips(
                enhancement,
                rank,
                None if extra_chips is _SENTINEL else extra_chips,
                has_extra=extra_chips is not _SENTINEL,
            )
        else:
            base_chips = 0.0
        stickers = self._sticker_fields(card_map)
        state = _as_mapping(card_map.get("state"))
        hidden = _to_bool(
            _lookup(state, "hidden", default=_extra_lookup(card_map, "hidden"))
        )
        functional = (
            self._joker_functional_fields(card_map)
            if set_name == "Joker"
            else {
                "chips_val": 0.0,
                "mult_val": 0.0,
                "x_mult_val": _to_float(_extra_lookup(card_map, "x_mult_val"), 0.0),
                "is_scaling": False,
                "scaling_counter": 0.0,
            }
        )
        return {
            "index": self._index(card_map, index),
            "key": key,
            "name": self._card_name(card_map, key),
            "set": set_name,
            "cost": self._buy_cost(card_map),
            "edition": self._edition_from_card(card_map),
            **functional,
            "eternal": stickers["eternal"],
            "perishable": stickers["perishable"],
            "rental": stickers["rental"],
            "perish_tally": stickers["perish_tally"],
            "rank": rank,
            "suit": suit,
            "base_chips": base_chips,
            "is_playing_card": is_playing_card,
            "enhancement": enhancement,
            "seal": self._seal_from_card(card_map),
            **self._joker_ability_fields(card_map, hidden=hidden),
        }

    @staticmethod
    def _empty_deck_summary() -> dict[str, Any]:
        return {
            "suit_counts": [0, 0, 0, 0],
            "face_cards": 0,
            "aces": 0,
            "enhanced_cards": 0,
            "steel_cards": 0,
            "glass_cards": 0,
            "gold_cards": 0,
            "edition_cards": 0,
            "seal_cards": 0,
            "full_deck_rank_counts": [0] * 13,
            "remaining_suit_counts": [0, 0, 0, 0],
            "remaining_rank_counts": [0] * 13,
            "full_enhancement_counts": [0] * 8,
            "full_seal_counts": [0] * 4,
            "full_edition_counts": [0] * 4,
            "remaining_enhancement_counts": [0] * 8,
            "remaining_seal_counts": [0] * 4,
            "remaining_edition_counts": [0] * 4,
        }

    @staticmethod
    def _starting_full_deck_summary(back: str) -> dict[str, Any]:
        """Public starting-deck composition baseline for full-deck summary fields."""
        summary = StateTranslator._empty_deck_summary()
        if back == "b_abandoned":
            # 40 cards: A + 2..10 in all four suits (J/Q/K removed) = 10 cards per suit.
            summary["suit_counts"] = [10, 10, 10, 10]
            summary["full_deck_rank_counts"] = [4] * 9 + [0, 0, 0, 4]
            summary["face_cards"] = 0
            summary["aces"] = 4
            return summary
        if back == "b_checkered":
            # 26 Spades + 26 Hearts (two copies of every rank in each suit).
            summary["suit_counts"] = [26, 0, 0, 26]
            summary["full_deck_rank_counts"] = [4] * 13
            summary["face_cards"] = 12
            summary["aces"] = 4
            return summary
        if back == "b_erratic":
            # Erratic Deck randomizes rank/suit composition per run; without
            # explicit full_deck_cards / deck_summary the standard-52 baseline
            # would fabricate suit/rank counts that are wrong for this deck.
            # Leave the full-deck baseline zeroed (remaining counts still come
            # from the observed draw pile below).
            return summary
        summary["suit_counts"] = [13, 13, 13, 13]
        summary["full_deck_rank_counts"] = [4] * 13
        summary["face_cards"] = 12
        summary["aces"] = 4
        return summary

    def _card_deck_attributes(self, card: Any) -> dict[str, Any]:
        card_map = _as_mapping(card)
        key = self._card_key(card_map)
        set_name = self._map_set(card_map, key)
        # Deck composition is public summary information; balatrobot marks draw-pile cards
        # hidden but still exposes their rank/suit/modifiers. Only aggregate counts are used.
        rank, suit = self._rank_suit_from_card(card_map)
        return {
            "set": set_name,
            "key": key,
            "rank": rank,
            "suit": suit,
            "enhancement": self._enhancement_from_card(card_map, set_name),
            "edition": self._edition_from_card(card_map),
            "seal": self._seal_from_card(card_map),
        }

    def _apply_deck_counts(self, cards: list[Any], summary: dict[str, Any], *, full: bool) -> None:
        suit_key = "suit_counts" if full else "remaining_suit_counts"
        rank_key = "full_deck_rank_counts" if full else "remaining_rank_counts"
        enh_key = "full_enhancement_counts" if full else "remaining_enhancement_counts"
        seal_key = "full_seal_counts" if full else "remaining_seal_counts"
        edition_key = "full_edition_counts" if full else "remaining_edition_counts"
        for card in cards:
            attrs = self._card_deck_attributes(card)
            enhancement = attrs["enhancement"]
            edition = attrs["edition"]
            seal = attrs["seal"]
            if full:
                if enhancement is not None:
                    summary["enhanced_cards"] = int(summary["enhanced_cards"]) + 1
                    if enhancement == "m_steel":
                        summary["steel_cards"] = int(summary["steel_cards"]) + 1
                    elif enhancement == "m_glass":
                        summary["glass_cards"] = int(summary["glass_cards"]) + 1
                    elif enhancement == "m_gold":
                        summary["gold_cards"] = int(summary["gold_cards"]) + 1
                if edition is not None:
                    summary["edition_cards"] = int(summary["edition_cards"]) + 1
                if seal is not None:
                    summary["seal_cards"] = int(summary["seal_cards"]) + 1
            if enhancement in _ENHANCEMENT_FIELD_ORDER:
                summary[enh_key][_ENHANCEMENT_FIELD_ORDER.index(enhancement)] += 1
            if edition in _EDITION_ORDER:
                summary[edition_key][_EDITION_ORDER.index(edition)] += 1
            if seal in _SEAL_ORDER:
                summary[seal_key][_SEAL_ORDER.index(seal)] += 1
            if enhancement != "m_stone":
                rank = attrs["rank"]
                suit = attrs["suit"]
                if suit in _SUIT_NAME_TO_INDEX:
                    summary[suit_key][_SUIT_NAME_TO_INDEX[suit]] += 1
                if rank in _RANK_INDEX:
                    summary[rank_key][_RANK_INDEX[rank]] += 1
                    if full:
                        if rank in ("Jack", "Queen", "King"):
                            summary["face_cards"] = int(summary["face_cards"]) + 1
                        elif rank == "Ace":
                            summary["aces"] = int(summary["aces"]) + 1

    def _apply_full_special_counts(self, cards: list[Any], summary: dict[str, Any]) -> None:
        """Add observed public enhancement/edition/seal counts to the starting deck baseline."""
        for card in cards:
            attrs = self._card_deck_attributes(card)
            enhancement = attrs["enhancement"]
            edition = attrs["edition"]
            seal = attrs["seal"]
            if enhancement is not None:
                summary["enhanced_cards"] = int(summary["enhanced_cards"]) + 1
                if enhancement == "m_steel":
                    summary["steel_cards"] = int(summary["steel_cards"]) + 1
                elif enhancement == "m_glass":
                    summary["glass_cards"] = int(summary["glass_cards"]) + 1
                elif enhancement == "m_gold":
                    summary["gold_cards"] = int(summary["gold_cards"]) + 1
            if edition is not None:
                summary["edition_cards"] = int(summary["edition_cards"]) + 1
            if seal is not None:
                summary["seal_cards"] = int(summary["seal_cards"]) + 1
            if enhancement in _ENHANCEMENT_FIELD_ORDER:
                summary["full_enhancement_counts"][_ENHANCEMENT_FIELD_ORDER.index(enhancement)] += 1
            if edition in _EDITION_ORDER:
                summary["full_edition_counts"][_EDITION_ORDER.index(edition)] += 1
            if seal in _SEAL_ORDER:
                summary["full_seal_counts"][_SEAL_ORDER.index(seal)] += 1

    def _deck_summary(
        self,
        gamestate: Mapping[str, Any],
        cards: list[Any],
        *,
        hand_cards: list[Any] | None = None,
    ) -> dict[str, Any]:
        summary = self._empty_deck_summary()
        provided = _lookup(gamestate, "deck_summary")
        full_keys = (
            "suit_counts",
            "face_cards",
            "aces",
            "enhanced_cards",
            "steel_cards",
            "glass_cards",
            "gold_cards",
            "edition_cards",
            "seal_cards",
            "full_deck_rank_counts",
            "full_enhancement_counts",
            "full_seal_counts",
            "full_edition_counts",
        )
        has_explicit_full = False
        if isinstance(provided, Mapping):
            for key in summary:
                if key in provided and isinstance(provided[key], (list, tuple)):
                    values = [int(_to_int(v, 0)) for v in provided[key]]
                    if len(values) >= len(summary[key]):
                        summary[key] = values[: len(summary[key])]
                        if key in full_keys and any(values):
                            has_explicit_full = True
                elif key in provided and isinstance(provided[key], (int, float)):
                    summary[key] = int(_to_int(provided[key], 0))
                    if key in full_keys and summary[key] != 0:
                        has_explicit_full = True
        full_cards = _lookup(gamestate, "full_deck_cards", "playing_cards")
        if isinstance(full_cards, (list, tuple)) and full_cards:
            full_cards_list = list(full_cards)
            self._apply_deck_counts(full_cards_list, summary, full=True)
            has_explicit_full = True
        elif not has_explicit_full:
            back = self._deck_key(gamestate)
            baseline = self._starting_full_deck_summary(back)
            for key in full_keys:
                summary[key] = copy.deepcopy(baseline[key])
            observed_full = list(cards) + list(hand_cards or [])
            if observed_full:
                self._apply_full_special_counts(observed_full, summary)
        if cards:
            summary["remaining_suit_counts"] = [0, 0, 0, 0]
            summary["remaining_rank_counts"] = [0] * 13
            summary["remaining_enhancement_counts"] = [0] * 8
            summary["remaining_seal_counts"] = [0] * 4
            summary["remaining_edition_counts"] = [0] * 4
            self._apply_deck_counts(cards, summary, full=False)
        return summary

    def _blind_slot_and_view(
        self, gamestate: Mapping[str, Any], phase: str
    ) -> tuple[str | None, dict[str, Any] | None]:
        blinds = _as_mapping(gamestate.get("blinds"))
        ordered = (
            ("Small", "small"),
            ("Big", "big"),
            ("Boss", "boss"),
        )
        slot_objs: dict[str, Mapping[str, Any]] = {}
        slot_statuses: dict[str, str] = {}
        for slot_name, key in ordered:
            obj = _as_mapping(blinds.get(key))
            if not obj:
                for alias in (slot_name, slot_name.upper()):
                    obj = _as_mapping(blinds.get(alias))
                    if obj:
                        break
            slot_objs[slot_name] = obj
            slot_statuses[slot_name] = _to_str(
                _lookup(obj, "status", "state", default="")
            ).strip().upper()

        active_slot: str | None = None
        active_status = ""
        # Prefer CURRENT (active round), then SELECT (blind selection screen).
        for wanted in ("CURRENT", "SELECT"):
            for slot_name, _key in ordered:
                if slot_statuses[slot_name] == wanted:
                    active_slot, active_status = slot_name, wanted
                    break
            if active_slot is not None:
                break
        fallback_slot: str | None = None
        if active_slot is None:
            # No active blind: preserve the last decided slot mirroring G.GAME.blind_on_deck.
            for slot_name, _key in ordered:
                if slot_statuses[slot_name] in ("DEFEATED", "SKIPPED"):
                    fallback_slot = slot_name

        extra_blind_raw = _nested_public_lookup(
            gamestate,
            "blind",
            "active_blind",
            containers=("round", "round_info", "current_round"),
        )
        extra_blind = _as_mapping(extra_blind_raw)
        extra_blind_key = (
            _blind_key_from_value(extra_blind_raw)
            if extra_blind_raw is not None and not isinstance(extra_blind_raw, Mapping)
            else None
        )
        if extra_blind and extra_blind_key is None:
            extra_blind_key = _blind_key_from_value(
                _lookup(extra_blind, "key", "blind_key", "name", "label")
            )
        explicit_on_deck = _blind_on_deck_from_gamestate(gamestate)
        alias_has_content = _has_blind_alias_content(extra_blind, extra_blind_key)

        source_slot: str | None = None
        source_kind: str | None = None
        explicit_upcoming: Any = None
        if active_slot is not None:
            source_slot = active_slot
            source_kind = active_status.lower() or "active"
        elif alias_has_content:
            source_kind = "alias"
            alias_slot = _normalize_blind_slot(
                _lookup(extra_blind, "slot", "blind_on_deck", "position")
            )
            if alias_slot is None:
                alias_slot = explicit_on_deck
            if alias_slot is None:
                alias_slot = _slot_from_blind_key(extra_blind_key)
            source_slot = alias_slot
        elif phase == "selecting_hand" and fallback_slot is not None:
            source_slot = fallback_slot
            source_kind = "fallback_selecting_hand"
        elif explicit_on_deck is not None:
            on_deck_status = slot_statuses.get(explicit_on_deck, "")
            if on_deck_status not in ("DEFEATED", "SKIPPED") and (
                on_deck_status != "" or explicit_on_deck == "Boss"
            ):
                source_slot = explicit_on_deck
                source_kind = "explicit_on_deck"
        else:
            explicit_upcoming = _nested_public_lookup(
                gamestate,
                "upcoming_boss_key",
                "boss_key",
                "next_boss_key",
                containers=("round", "round_info", "current_round", "round_resets"),
            )
            boss_obj = slot_objs.get("Boss", {})
            boss_has_alias = any(
                key in boss_obj
                for key in (
                    "key",
                    "blind_key",
                    "is_boss",
                    "boss",
                    "disabled",
                    "chips_required",
                    "target",
                )
            )
            if phase in ("blind_select", "shop") and (
                _blind_key_from_value(explicit_upcoming) is not None or boss_has_alias
            ):
                source_slot = "Boss"
                source_kind = "upcoming_boss"

        blind_view: dict[str, Any] | None = None
        if source_kind is not None and (source_slot is not None or source_kind == "alias"):
            if source_kind == "alias":
                primary = extra_blind
                secondary = slot_objs.get(source_slot or "", {})
            elif source_kind == "upcoming_boss":
                primary = slot_objs.get("Boss", {})
                secondary = extra_blind
            else:
                primary = slot_objs.get(source_slot or "", {})
                secondary = extra_blind
            if not isinstance(primary, Mapping):
                primary = {}
            if not isinstance(secondary, Mapping):
                secondary = {}

            slot_for_view = source_slot
            slot_from_primary = _normalize_blind_slot(
                _lookup(primary, "slot", "blind_on_deck", "position")
            )
            if slot_from_primary is not None and (
                source_kind == "alias" or slot_for_view is None
            ):
                slot_for_view = slot_from_primary
            raw_name = _to_str(
                _lookup(
                    primary,
                    "name",
                    "label",
                    default=_lookup(secondary, "name", "label", default=""),
                )
            )
            raw_key = _lookup(
                primary,
                "key",
                "blind_key",
                "id",
                default=_lookup(secondary, "key", "blind_key", "id"),
            )
            mapped_key = _blind_key_from_value(raw_key)
            if mapped_key is None:
                mapped_key = _blind_key_from_value(raw_name)
            if mapped_key is None and extra_blind_key is not None:
                mapped_key = extra_blind_key
            if source_kind == "alias" and extra_blind_key is not None:
                mapped_key = extra_blind_key
            if source_kind == "upcoming_boss":
                explicit_key = _blind_key_from_value(explicit_upcoming)
                if explicit_key is not None:
                    mapped_key = explicit_key
            if mapped_key is None and slot_for_view in ("Small", "Big"):
                mapped_key = "bl_small" if slot_for_view == "Small" else "bl_big"
            if mapped_key is None and slot_for_view == "Boss":
                mapped_key = _upcoming_boss_key_from_gamestate(gamestate)
            if source_kind in ("alias", "upcoming_boss", "explicit_on_deck"):
                derived_name = _blind_name_from_key(mapped_key)
                if derived_name and (
                    not raw_name or _blind_key_from_value(raw_name) != mapped_key
                ):
                    raw_name = derived_name
            type_upper = _to_str(
                _lookup(
                    primary,
                    "type",
                    "blind_type",
                    default=_lookup(secondary, "type", "blind_type", default=""),
                )
            ).strip().upper()
            default_is_boss = type_upper == "BOSS" or slot_for_view == "Boss"
            raw_is_boss = _lookup(
                primary,
                "is_boss",
                "boss",
                default=_lookup(secondary, "is_boss", "boss"),
            )
            is_boss = (
                _to_bool(raw_is_boss, default_is_boss)
                if raw_is_boss is not None
                else default_is_boss
            )
            if slot_for_view is None and is_boss:
                slot_for_view = "Boss"
            if mapped_key is None and slot_for_view == "Boss":
                mapped_key = _upcoming_boss_key_from_gamestate(gamestate)
            if not raw_name:
                raw_name = _blind_name_from_key(mapped_key) or ""
            disabled = _to_bool(
                _lookup(
                    primary,
                    "disabled",
                    "is_disabled",
                    default=_lookup(secondary, "disabled", "is_disabled"),
                ),
                False,
            )
            raw_chips = _lookup(
                primary,
                "chips_required",
                "chips",
                "score",
                "target",
                "target_chips",
                "chipsRequired",
                default=_lookup(
                    secondary,
                    "chips_required",
                    "chips",
                    "score",
                    "target",
                    "target_chips",
                    "chipsRequired",
                ),
            )
            mouth_hand = _lookup(
                primary,
                "mouth_hand",
                "mouthHand",
                default=_lookup(secondary, "mouth_hand", "mouthHand"),
            )
            eye_raw = _lookup(
                primary,
                "eye_hands",
                "eyeHands",
                default=_lookup(secondary, "eye_hands", "eyeHands"),
            )
            eye_hands = [_to_str(v) for v in _as_list(eye_raw) if v is not None]
            blind_view = {
                "key": mapped_key,
                "name": raw_name or ((slot_for_view + " Blind") if slot_for_view else "Blind"),
                "slot": slot_for_view,
                "chips_required": _to_float(raw_chips, 0.0),
                "is_boss": is_boss,
                "disabled": disabled,
                "mouth_hand": _to_str(mouth_hand) if mouth_hand is not None else None,
                "eye_hands": eye_hands,
            }
            if slot_for_view is not None and source_kind == "alias":
                fallback_slot = slot_for_view
        if active_slot is not None:
            return active_slot, blind_view
        if source_kind == "alias" and blind_view is not None and blind_view.get("slot"):
            return str(blind_view["slot"]), blind_view
        if source_kind in ("explicit_on_deck", "upcoming_boss") and source_slot is not None:
            return source_slot, blind_view
        return fallback_slot, blind_view

    def _blind_tags(self, gamestate: Mapping[str, Any]) -> list[str | None]:
        provided = _nested_public_lookup(
            gamestate,
            "blind_tags",
            "skip_tags",
            containers=("round", "round_info", "current_round", "round_resets"),
        )
        parsed = _parse_blind_tags_provided(provided)
        if parsed is not None:
            return parsed
        blinds = _as_mapping(gamestate.get("blinds"))
        out: list[str | None] = []
        for slot_key in ("small", "big"):
            obj = _as_mapping(blinds.get(slot_key))
            if not obj:
                obj = _as_mapping(blinds.get(slot_key.capitalize()))
            raw = _lookup(obj, "tag_key", "tag", "tag_name", "tagKey", "tagName")
            tag_key = _tag_key_from_item(raw) if raw is not None else None
            out.append(tag_key)
        return out

    @staticmethod
    def _poker_hands(gamestate: Mapping[str, Any]) -> list[dict[str, Any]]:
        hands = _as_mapping(gamestate.get("hands"))
        if not hands:
            return []
        lower_map = {str(k).strip().lower(): v for k, v in hands.items()}
        out: list[dict[str, Any]] = []
        for name in POKER_HAND_NAMES:
            raw = hands.get(name)
            if raw is None:
                raw = lower_map.get(name.lower())
            if raw is None:
                continue
            row = _as_mapping(raw)
            out.append(
                {
                    "name": name,
                    "level": max(1, _to_int(row.get("level"), 1)),
                    "chips": _to_float(row.get("chips"), 0.0),
                    "mult": _to_float(row.get("mult"), 0.0),
                    "played": max(0, _to_int(row.get("played"), 0)),
                }
            )
        return out

    @staticmethod
    def _round_played_hands(gamestate: Mapping[str, Any]) -> list[bool]:
        provided = gamestate.get("round_played_hands")
        if isinstance(provided, (list, tuple)):
            vals = [_to_bool(v) for v in provided[:12]]
            while len(vals) < 12:
                vals.append(False)
            return vals
        hands = _as_mapping(gamestate.get("hands"))
        if not hands:
            return []
        lower_map = {str(k).strip().lower(): v for k, v in hands.items()}
        output: list[bool] = []
        for name in POKER_HAND_NAMES:
            raw = hands.get(name)
            if raw is None:
                raw = lower_map.get(name.lower())
            row = _as_mapping(raw)
            output.append(_to_int(row.get("played_this_round"), 0) > 0)
        return output

    @staticmethod
    def _most_played_hand(gamestate: Mapping[str, Any]) -> str | None:
        provided = _lookup(gamestate, "most_played_hand")
        if provided is not None:
            return _to_str(provided)
        hands = _as_mapping(gamestate.get("hands"))
        if not hands:
            return None
        lower_map = {str(k).strip().lower(): v for k, v in hands.items()}
        best_name = "High Card"
        best_count = 0
        found_any = False
        for name in POKER_HAND_NAMES:
            raw = hands.get(name)
            if raw is None:
                raw = lower_map.get(name.lower())
            if raw is None:
                continue
            found_any = True
            count = max(0, _to_int(_as_mapping(raw).get("played"), 0))
            if count > best_count:
                best_count = count
                best_name = name
        return best_name if found_any else None

    @staticmethod
    def _used_vouchers(gamestate: Mapping[str, Any]) -> list[str]:
        raw = gamestate.get("used_vouchers")
        if isinstance(raw, Mapping):
            return sorted(_to_str(k) for k in raw if _to_str(k))
        if isinstance(raw, (list, tuple)):
            out = []
            for item in raw:
                if isinstance(item, Mapping):
                    item = _lookup(item, "key", "name")
                if item is not None and _to_str(item):
                    out.append(_to_str(item))
            return out
        return []

    def _snapshot(self, gamestate: Mapping[str, Any], phase: str) -> dict[str, Any]:
        round_info = self._round_info(gamestate)
        back = self._deck_key(gamestate)
        stake = self._stake_level(gamestate)
        ante = max(
            1,
            _to_int(
                _lookup(
                    gamestate, "ante_num", "ante", default=_lookup(round_info, "ante", default=1)
                ),
                1,
            ),
        )
        round_raw = gamestate.get("round")
        if isinstance(round_raw, Mapping):
            round_num = _to_int(
                _lookup(gamestate, "round_num", default=_lookup(round_raw, "round_num", default=0)),
                0,
            )
        else:
            round_num = _to_int(
                _lookup(gamestate, "round_num", default=_lookup(gamestate, "round", default=0)),
                0,
            )
        dollars = _to_int(_lookup(gamestate, "money", "dollars"), 0)

        jokers_area, jokers_raw = self._area(gamestate, "jokers")
        consumables_area, consumables_raw = self._area(gamestate, "consumables", "consumeables")
        hand_area, hand_raw = self._area(gamestate, "hand")
        cards_area, cards_raw = self._area(gamestate, "cards", "deck_area", "draw_pile", "deck")
        shop_area, shop_raw = self._area(gamestate, "shop", "shop_jokers", "shop_cards")
        vouchers_area, vouchers_raw = self._area(gamestate, "vouchers", "shop_vouchers")
        boosters_area, boosters_raw = self._area(gamestate, "packs", "shop_boosters", "boosters")
        pack_area, pack_raw = self._area(gamestate, "pack", "pack_cards")

        hands_left_value = max(
            0,
            _to_int(
                _lookup(
                    round_info,
                    "hands_left",
                    default=_lookup(gamestate, "hands_left", default=0),
                ),
                0,
            ),
        )
        discards_left_value = max(
            0,
            _to_int(
                _lookup(
                    round_info,
                    "discards_left",
                    default=_lookup(gamestate, "discards_left", default=0),
                ),
                0,
            ),
        )
        if cards_raw:
            deck_remaining = len(cards_raw)
        else:
            deck_remaining = max(
                0,
                _to_int(
                    _lookup(cards_area, "count", default=_lookup(gamestate, "deck_remaining")),
                    0,
                ),
            )
        jokers = [
            self._translate_joker(
                card,
                i,
                phase=phase,
                hands_left=hands_left_value,
                discards_left=discards_left_value,
                deck_remaining=deck_remaining,
            )
            for i, card in enumerate(jokers_raw)
        ]
        consumables = [
            self._translate_consumable(card, i) for i, card in enumerate(consumables_raw)
        ]
        hand = [self._translate_hand_card(card, i) for i, card in enumerate(hand_raw)]
        shop_items = [self._translate_shop_item(card, i) for i, card in enumerate(shop_raw)]
        shop_vouchers = [self._translate_shop_item(card, i) for i, card in enumerate(vouchers_raw)]
        shop_boosters = [self._translate_shop_item(card, i) for i, card in enumerate(boosters_raw)]
        pack_cards = [self._translate_shop_item(card, i) for i, card in enumerate(pack_raw)]
        deck_total_raw = _lookup(gamestate, "deck_total")
        if deck_total_raw is not None:
            deck_total = max(0, _to_int(deck_total_raw, 0))
        else:
            deck_limit = _to_int(_lookup(cards_area, "limit"), 0)
            if deck_limit > 0:
                deck_total = deck_limit
            elif phase in ("blind_select", "selecting_hand", "shop", "pack_opening"):
                deck_total = max(deck_remaining, 52)
            else:
                deck_total = deck_remaining
        deck_summary = self._deck_summary(gamestate, cards_raw, hand_cards=hand_raw)

        active_slot, blind_view = self._blind_slot_and_view(gamestate, phase)
        blind_on_deck_alias = _blind_on_deck_from_gamestate(gamestate)
        if blind_on_deck_alias is not None:
            blind_on_deck = blind_on_deck_alias
        else:
            blind_on_deck = active_slot
        upcoming_boss_key = _upcoming_boss_key_from_gamestate(gamestate)

        joker_limit = _to_int(
            _lookup(gamestate, "joker_limit", default=_lookup(jokers_area, "limit", default=5)),
            5,
        )
        consumable_limit = _to_int(
            _lookup(
                gamestate,
                "consumable_limit",
                default=_lookup(consumables_area, "limit", default=2),
            ),
            2,
        )
        hand_size = _to_int(
            _lookup(gamestate, "hand_size", default=_lookup(hand_area, "limit", default=8)),
            8,
        )

        poker_hands = self._poker_hands(gamestate)
        round_played_hands = self._round_played_hands(gamestate)
        used_vouchers = self._used_vouchers(gamestate)
        blind_tags = self._blind_tags(gamestate)
        held_tags = _held_tags_from_gamestate(gamestate)

        def _orbital_hand(slot_key: str, tag_key: str | None) -> str | None:
            # Public-State-Only: mirror PlayerView blinds()[slot].orbital_hand, which
            # is exposed only while that slot's skip tag is tag_orbital (Boss has none).
            if tag_key != "tag_orbital":
                return None
            blinds = _as_mapping(gamestate.get("blinds"))
            slot_obj = _as_mapping(blinds.get(slot_key)) or _as_mapping(
                blinds.get(slot_key.capitalize())
            )
            raw = _lookup(slot_obj, "orbital_hand", "orbitalHand", "orbital_hand_name")
            if raw is None:
                raw = _lookup(gamestate, f"orbital_hand_{slot_key}")
            if isinstance(raw, Mapping):
                raw = _lookup(raw, "name", "key")
            text = _to_str(raw) if raw is not None else ""
            return text or None

        small_tag = blind_tags[0] if len(blind_tags) > 0 else None
        big_tag = blind_tags[1] if len(blind_tags) > 1 else None
        orbital_hand_small = _orbital_hand("small", small_tag)
        orbital_hand_big = _orbital_hand("big", big_tag)

        # Deterministic public deck/stake modifiers (mirrors balatro-core extract defaults).
        derived_no_interest = back == "b_green"
        derived_ante_scaling = 2.0 if back == "b_plasma" else 1.0
        derived_spectral_rate = 2.0 if back == "b_ghost" else 0.0
        derived_money_per_hand = 2 if back == "b_green" else 1
        derived_money_per_discard = 1 if back == "b_green" else 0
        derived_stake_scaling = 3.0 if stake >= 6 else (2.0 if stake >= 3 else 0.0)
        derived_interest_cap = (
            100
            if "v_money_tree" in used_vouchers
            else (50 if "v_seed_money" in used_vouchers else 25)
        )
        joker_keys = [j["key"] for j in jokers]
        derived_interest_amount = 1 + joker_keys.count("j_to_the_moon")
        derived_bankrupt_at = -20 * joker_keys.count("j_credit_card")

        def pick(key: str, derived: Any) -> Any:
            value = _nested_public_lookup(
                gamestate,
                key,
                containers=("round", "round_info", "current_round", "sim", "run"),
            )
            return value if value is not None else derived

        round_idol_suit = _nested_public_lookup(
            gamestate,
            "round_idol_suit",
            "idol_suit",
            containers=("round", "round_info", "current_round"),
        )
        round_idol_rank = _nested_public_lookup(
            gamestate,
            "round_idol_rank",
            "idol_rank",
            containers=("round", "round_info", "current_round"),
        )
        round_mail_rank = _nested_public_lookup(
            gamestate,
            "round_mail_rank",
            "mail_rank",
            containers=("round", "round_info", "current_round"),
        )
        round_ancient_suit = _nested_public_lookup(
            gamestate,
            "round_ancient_suit",
            "ancient_suit",
            containers=("round", "round_info", "current_round"),
        )
        round_castle_suit = _nested_public_lookup(
            gamestate,
            "round_castle_suit",
            "castle_suit",
            containers=("round", "round_info", "current_round"),
        )
        round_played = _nested_public_lookup(
            gamestate,
            "round_played_hands",
            containers=("round", "round_info", "current_round"),
        )
        if round_played is not None:
            round_played_hands = self._round_played_hands(gamestate)

        free_rerolls_raw = _nested_public_lookup(
            gamestate,
            "free_rerolls",
            "free_reroll",
            containers=("round", "round_info", "current_round", "sim", "run"),
        )
        pack_choices_raw = _nested_public_lookup(
            gamestate,
            "pack_choices_left",
            "pack_choices",
            "pack_choices_remaining",
            containers=("round", "round_info", "current_round", "pack"),
        )
        if pack_choices_raw is None:
            pack_choices_raw = _nested_public_lookup(
                gamestate,
                "choices_remaining",
                "choices_left",
                "choices",
                containers=("pack",),
            )
        shop_free_raw = _nested_public_lookup(
            gamestate,
            "shop_free",
            "free_shop",
            containers=("sim", "round", "round_info", "current_round"),
        )

        snapshot: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "phase": phase,
            "ante": ante,
            "round": max(0, round_num),
            "stake": stake,
            "won": _to_bool(_lookup(gamestate, "won"), False),
            "dollars": dollars,
            "interest_cap": _to_int(pick("interest_cap", derived_interest_cap), 25),
            "reroll_cost": _to_int(
                _lookup(
                    round_info, "reroll_cost", default=_lookup(gamestate, "reroll_cost", default=5)
                ),
                5,
            ),
            "hands_left": hands_left_value,
            "discards_left": discards_left_value,
            "chips": _to_float(
                _lookup(round_info, "chips", default=_lookup(gamestate, "chips")),
                0.0,
            ),
            "blind_chips": (
                _to_float(blind_view.get("chips_required"), 0.0) if blind_view else 0.0
            ),
            "blind": blind_view,
            "hand": hand,
            "jokers": jokers,
            "joker_limit": max(0, joker_limit),
            "consumables": consumables,
            "consumable_limit": max(0, consumable_limit),
            "shop_items": shop_items,
            "shop_vouchers": shop_vouchers,
            "shop_boosters": shop_boosters,
            "pack_cards": pack_cards,
            "deck_remaining": deck_remaining,
            "deck_total": deck_total,
            "poker_hands": poker_hands,
            "deck_summary": deck_summary,
            "upcoming_boss_key": upcoming_boss_key,
            "blind_tags": blind_tags,
            "orbital_hand_small": orbital_hand_small,
            "orbital_hand_big": orbital_hand_big,
            "orbital_hand_boss": None,
            "used_vouchers": used_vouchers,
            "free_rerolls": max(
                0, _to_int(free_rerolls_raw if free_rerolls_raw is not None else 0, 0)
            ),
            "held_tags": held_tags,
            "blind_on_deck": blind_on_deck,
            "pack_choices_left": max(
                0, _to_int(pack_choices_raw if pack_choices_raw is not None else 0, 0)
            ),
            "last_tarot_planet": (
                _to_str(_lookup(gamestate, "last_tarot_planet"))
                if _lookup(gamestate, "last_tarot_planet") is not None
                else None
            ),
            "round_hands_played": max(
                0,
                _to_int(
                    _nested_public_lookup(
                        gamestate,
                        "round_hands_played",
                        "hands_played",
                        containers=("current_round", "round", "round_info"),
                        default=0,
                    ),
                    0,
                ),
            ),
            "round_discards_used": max(
                0,
                _to_int(
                    _nested_public_lookup(
                        gamestate,
                        "round_discards_used",
                        "discards_used",
                        containers=("current_round", "round", "round_info"),
                        default=0,
                    ),
                    0,
                ),
            ),
            "round_cash_out": _to_float(
                _nested_public_lookup(
                    gamestate,
                    "round_cash_out",
                    "cash_out",
                    "pending_cashout",
                    containers=("current_round", "round", "sim", "round_info"),
                    default=0.0,
                ),
                0.0,
            ),
            "usage_tarot": self._usage_count(gamestate, "tarot"),
            "usage_planet": self._usage_count(gamestate, "planet"),
            "usage_spectral": self._usage_count(gamestate, "spectral"),
            "usage_all": self._usage_count(gamestate, "all"),
            "round_played_hands": round_played_hands,
            "most_played_hand": self._most_played_hand(gamestate),
            "round_idol_suit": _to_str(round_idol_suit) if round_idol_suit is not None else None,
            "round_idol_rank": _to_str(round_idol_rank) if round_idol_rank is not None else None,
            "round_mail_rank": _to_str(round_mail_rank) if round_mail_rank is not None else None,
            "round_ancient_suit": (
                _to_str(round_ancient_suit) if round_ancient_suit is not None else None
            ),
            "round_castle_suit": (
                _to_str(round_castle_suit) if round_castle_suit is not None else None
            ),
            "skips": max(
                0,
                _to_int(
                    pick(
                        "skips",
                        sum(
                            1
                            for key in ("small", "big", "boss")
                            if _to_str(
                                _as_mapping(_as_mapping(gamestate.get("blinds")).get(key)).get(
                                    "status", ""
                                )
                            )
                            .strip()
                            .upper()
                            == "SKIPPED"
                        ),
                    ),
                    0,
                ),
            ),
            "hands_played": max(
                0,
                _to_int(
                    pick(
                        "hands_played",
                        sum(int(h.get("played", 0)) for h in poker_hands),
                    ),
                    0,
                ),
            ),
            "unused_discards": max(0, _to_int(pick("unused_discards", 0), 0)),
            "hand_size": max(0, hand_size),
            "bankrupt_at": _to_int(pick("bankrupt_at", derived_bankrupt_at), 0),
            "shop_free": _to_bool(
                shop_free_raw if shop_free_raw is not None else False, False
            ),
            "back": back,
            "no_blind_reward_small": _to_bool(
                pick("no_blind_reward_small", stake >= 2), stake >= 2
            ),
            "stake_scaling": _to_float(
                pick("stake_scaling", derived_stake_scaling), derived_stake_scaling
            ),
            "enable_eternals_in_shop": _to_bool(
                pick("enable_eternals_in_shop", stake >= 4), stake >= 4
            ),
            "enable_perishables_in_shop": _to_bool(
                pick("enable_perishables_in_shop", stake >= 7), stake >= 7
            ),
            "enable_rentals_in_shop": _to_bool(
                pick("enable_rentals_in_shop", stake >= 8), stake >= 8
            ),
            "no_interest": _to_bool(pick("no_interest", derived_no_interest), derived_no_interest),
            "interest_amount": _to_int(
                pick("interest_amount", derived_interest_amount), derived_interest_amount
            ),
            "rental_rate": _to_int(pick("rental_rate", 3), 3),
            "ante_scaling": _to_float(
                pick("ante_scaling", derived_ante_scaling), derived_ante_scaling
            ),
            "money_per_hand": _to_int(
                pick("money_per_hand", derived_money_per_hand), derived_money_per_hand
            ),
            "money_per_discard": _to_int(
                pick("money_per_discard", derived_money_per_discard),
                derived_money_per_discard,
            ),
            "spectral_rate": _to_float(
                pick("spectral_rate", derived_spectral_rate), derived_spectral_rate
            ),
        }
        return snapshot

    @staticmethod
    def _usage_count(gamestate: Mapping[str, Any], usage_key: str) -> int:
        direct = _lookup(gamestate, f"usage_{usage_key}")
        if direct is not None:
            return max(0, _to_int(direct, 0))
        usage_map = _lookup(
            gamestate,
            "consumable_usage",
            "consumeable_usage",
            default=_nested_public_lookup(
                gamestate,
                "consumable_usage",
                "consumeable_usage",
                containers=("run", "game", "current_round"),
            ),
        )
        if isinstance(usage_map, Mapping):
            return max(0, _to_int(_lookup(usage_map, usage_key), 0))
        return 0

    # -- ActionMask ---------------------------------------------------------

    def _consumable_usable(
        self,
        cons: Mapping[str, Any],
        snapshot: Mapping[str, Any],
        phase: str,
        *,
        for_pack: bool = False,
        raw_card: Mapping[str, Any] | None = None,
        check_use: bool = True,
        in_consumables: bool = True,
    ) -> bool:
        """Return whether the card is usable; never prefills leading target cards.

        Mirrors vanilla ``Card:can_use_consumeable`` and ``Card:check_use``
        (jackdaw ``Game::can_use_consumeable_with`` / ``Game::check_use``).
        """
        if (
            cons.get("debuffed") is True
            or cons.get("usable") is False
            or cons.get("can_use") is False
        ):
            return False
        if raw_card is not None:
            raw_state = _as_mapping(raw_card.get("state"))
            raw_fsd = _as_mapping(raw_card.get("fsd"))
            if (
                raw_state.get("debuff") is True
                or raw_state.get("debuffed") is True
                or raw_card.get("usable") is False
                or raw_card.get("can_use") is False
                or raw_fsd.get("usable") is False
                or raw_fsd.get("can_use") is False
            ):
                return False
        key = _to_str(cons.get("key", ""))
        if not key or key == "hidden":
            return False
        jokers = list(snapshot.get("jokers") or [])
        consumables = list(snapshot.get("consumables") or [])
        joker_limit = max(0, _to_int(snapshot.get("joker_limit"), 5))
        consumable_limit = max(0, _to_int(snapshot.get("consumable_limit"), 2))
        consumable_room = len(consumables) < consumable_limit or in_consumables
        if for_pack:
            if phase != "pack_opening":
                return False
        elif phase not in ("selecting_hand", "shop"):
            return False
        if key in ALWAYS_USABLE_CONSUMABLES:
            return True
        if key == "c_wheel_of_fortune":
            return _joker_editionless(jokers)
        if key == "c_ankh":
            if not jokers or joker_limit <= 1:
                return False
            if check_use and len(jokers) >= joker_limit:
                return False
            return True
        if key == "c_aura":
            # balatrobot `use` never highlights a target for Aura (its config has no
            # `max_highlighted`), so Aura is only selectable from packs.
            if not for_pack:
                return False
            if phase != "pack_opening":
                return False
            return has_valid_target_selection(snapshot, cons, for_pack=True)
        if key in ("c_ectoplasm", "c_hex"):
            return _joker_editionless(jokers)
        if key in ("c_emperor", "c_high_priestess"):
            return consumable_room
        if key == "c_fool":
            last_tp = _to_str(snapshot.get("last_tarot_planet") or "")
            return consumable_room and bool(last_tp) and last_tp != "c_fool"
        if key in ("c_judgement", "c_soul", "c_wraith"):
            return len(jokers) < joker_limit
        if card_target_requirement(cons, for_pack=for_pack) is not None:
            if for_pack:
                if phase != "pack_opening":
                    return False
            elif phase != "selecting_hand":
                return False
            return has_valid_target_selection(snapshot, cons, for_pack=for_pack)
        if key in TARGET_LESS_HAND_CONSUMABLES:
            if for_pack:
                if phase != "pack_opening":
                    return False
            elif phase != "selecting_hand":
                return False
            return len(list(snapshot.get("hand") or [])) > 1
        return False

    def _action_mask(
        self,
        gamestate: Mapping[str, Any],
        snapshot: dict[str, Any],
        phase: str,
    ) -> dict[str, Any]:
        hand = snapshot["hand"]
        jokers = snapshot["jokers"]
        consumables = snapshot["consumables"]
        shop_items = snapshot["shop_items"]
        spendable = int(snapshot["dollars"]) - int(snapshot["bankrupt_at"])

        forced_hand_indices = [int(card["index"]) for card in hand if card.get("forced_selection")]
        can_play_hand = phase == "selecting_hand" and len(hand) > 0 and snapshot["hands_left"] > 0
        can_discard = phase == "selecting_hand" and len(hand) > 0 and snapshot["discards_left"] > 0

        joker_limit = int(snapshot["joker_limit"])
        consumable_limit = int(snapshot["consumable_limit"])

        buyable_shop_indices: list[int] = []
        buy_and_use_choices: list[dict[str, Any]] = []
        if phase == "shop":
            raw_shop_list = _raw_area_cards(
                _lookup(gamestate, "shop", "shop_jokers", "shop_cards")
            )
            for pos, item in enumerate(shop_items):
                idx = int(item["index"])
                if int(item["cost"]) > spendable:
                    continue
                item_set = item.get("set")
                # balatrobot buy.lua has no Negative full-slot exception (vanilla
                # check_for_buy_space does).  Live masks follow the RPC endpoint.
                if item_set == "Joker" and len(jokers) >= joker_limit:
                    continue
                if (
                    item_set in ("Tarot", "Planet", "Spectral")
                    and len(consumables) >= consumable_limit
                ):
                    continue
                buyable_shop_indices.append(idx)
                if item_set in ("Tarot", "Planet", "Spectral"):
                    raw_shop_c = (
                        _as_mapping(raw_shop_list[pos])
                        if pos < len(raw_shop_list)
                        else None
                    )
                    # Composite [buy, use] must pass both endpoints: the bought card
                    # needs a consumable slot and use.lua runs check_use (Ankh full).
                    if self._consumable_usable(
                        item,
                        snapshot,
                        "shop",
                        raw_card=raw_shop_c,
                        check_use=True,
                        in_consumables=False,
                    ):
                        buy_and_use_choices.append({"index": idx, "targets": None})

        redeemable_voucher_indices: list[int] = []
        openable_booster_indices: list[int] = []
        if phase == "shop":
            redeemable_voucher_indices = [
                int(item["index"])
                for item in snapshot["shop_vouchers"]
                if int(item["cost"]) <= spendable
            ]
            openable_booster_indices = [
                int(item["index"])
                for item in snapshot["shop_boosters"]
                if int(item["cost"]) <= spendable
            ]

        if phase in ("selecting_hand", "shop"):
            sellable_joker_indices = [int(j["index"]) for j in jokers if not j.get("eternal")]
            sellable_consumable_indices = [int(c["index"]) for c in consumables]
        else:
            sellable_joker_indices = []
            sellable_consumable_indices = []

        usable_consumable_indices: list[int] = []
        usable_consumable_choices: list[dict[str, Any]] = []
        if phase in ("selecting_hand", "shop"):
            raw_cons_list = _raw_area_cards(
                _lookup(gamestate, "consumables", "consumeables")
            )
            for pos, cons in enumerate(consumables):
                idx = int(cons["index"])
                raw_c = _as_mapping(raw_cons_list[pos]) if pos < len(raw_cons_list) else None
                if not self._consumable_usable(
                    cons,
                    snapshot,
                    phase,
                    raw_card=raw_c,
                    check_use=True,
                    in_consumables=True,
                ):
                    continue
                # Metadata-only: hand targets come exclusively from the model card-target
                # head (or explicit caller targets), never from adapter-prefilled defaults.
                usable_consumable_indices.append(idx)
                usable_consumable_choices.append({"index": idx, "targets": None})

        pickable_pack_indices: list[int] = []
        pickable_pack_choices: list[dict[str, Any]] = []
        pack_cards = snapshot_pack_cards(snapshot)
        has_pack_cards = bool(pack_cards)
        if phase == "pack_opening" and has_pack_cards:
            raw_pack_list = _raw_area_cards(_lookup(gamestate, "pack", "pack_cards"))
            for pos, card in enumerate(pack_cards):
                idx = int(card["index"])
                card_set = card.get("set")
                # balatrobot's pack endpoint refuses any Joker pick at full slots
                # (no Negative exception in v1.5.2).
                if card_set == "Joker" and len(jokers) >= joker_limit:
                    continue
                if card_set in ("Tarot", "Planet", "Spectral"):
                    raw_pc = (
                        _as_mapping(raw_pack_list[pos])
                        if pos < len(raw_pack_list)
                        else None
                    )
                    if not self._consumable_usable(
                        card,
                        snapshot,
                        phase,
                        for_pack=True,
                        raw_card=raw_pc,
                        check_use=True,
                        in_consumables=False,
                    ):
                        continue
                pickable_pack_indices.append(idx)
                pickable_pack_choices.append({"index": idx, "targets": None})

        can_select_blind = phase == "blind_select"
        can_skip_blind = phase == "blind_select" and snapshot.get("blind_on_deck") != "Boss"
        can_cash_out = phase == "round_eval"
        can_reroll = phase == "shop" and (
            int(snapshot["free_rerolls"]) > 0
            or int(snapshot["reroll_cost"]) <= spendable
        )
        can_next_round = phase == "shop"
        # Rust `can_reroll_boss` condition (BlindSelect + Retcon/Director's Cut + $10)
        # is mirrored above, but BalatroBot v1.5.2 has no RPC endpoint for RerollBoss,
        # so the live mask intentionally keeps the RPC-legal False value.
        raw_boss_rerolled = _nested_public_lookup(
            gamestate,
            "boss_rerolled",
            containers=("round", "round_info", "current_round", "sim", "run"),
        )
        can_reroll_boss = can_reroll_boss_public(
            phase=phase,
            dollars=int(snapshot["dollars"]),
            bankrupt_at=int(snapshot["bankrupt_at"]),
            used_vouchers=snapshot["used_vouchers"],
            boss_rerolled=_to_bool(raw_boss_rerolled, False),
        ) and REROLL_BOSS_RPC_SUPPORTED
        raw_pack_kind = ""
        raw_pack_obj = _lookup(gamestate, "pack", default=None)
        if isinstance(raw_pack_obj, Mapping):
            raw_pack_kind = _to_str(raw_pack_obj.get("kind"), "")
        # Rust `can_skip_booster` (`dealt_or_none`): empty/undelivered Arcana or
        # Spectral packs (no hand yet) cannot be skipped.  Empty pack cards also stay
        # masked out because Steamodded's delayed booster callback can nil-deref.
        can_skip_pack = phase == "pack_opening" and pack_skip_legal(
            snapshot, pack_kind=raw_pack_kind
        )

        # Match balatro-core `extract_action_mask` legal count conventions where feasible
        # (includes SortHand/hand swaps/joker swaps; metadata only, not encoded in tensors).
        legal_count = 0
        if can_select_blind:
            legal_count += 1
        if can_skip_blind:
            legal_count += 1
        if can_reroll_boss:
            legal_count += 1
        if can_play_hand:
            legal_count += 1
        if can_discard:
            legal_count += 1
        if phase == "selecting_hand" and len(hand) > 1:
            legal_count += 2  # SortHand(Desc), SortHand(SuitDesc)
            legal_count += 2 * (len(hand) - 1)  # SwapHandLeft/Right
        if can_cash_out:
            legal_count += 1
        if can_reroll:
            legal_count += 1
        if can_next_round:
            legal_count += 1
        if can_skip_pack:
            legal_count += 1
        legal_count += len(buyable_shop_indices)
        legal_count += len(buy_and_use_choices)
        legal_count += len(redeemable_voucher_indices)
        legal_count += len(openable_booster_indices)
        legal_count += len(pickable_pack_indices)
        legal_count += len(sellable_joker_indices)
        legal_count += len(sellable_consumable_indices)
        legal_count += len(usable_consumable_choices)
        joker_swaps = 2 * max(0, len(jokers) - 1)
        # balatrobot `rearrange` (joker swaps) requires SELECTING_HAND/SHOP/BOOSTER.
        if phase in ("selecting_hand", "shop", "pack_opening"):
            legal_count += joker_swaps

        return {
            "phase": phase,
            "can_select_blind": can_select_blind,
            "can_skip_blind": can_skip_blind,
            "can_reroll_boss": can_reroll_boss,
            "can_play_hand": can_play_hand,
            "can_discard": can_discard,
            "hand_size": len(hand),
            "forced_hand_indices": forced_hand_indices,
            "can_cash_out": can_cash_out,
            "can_reroll": can_reroll,
            "can_next_round": can_next_round,
            "buyable_shop_indices": buyable_shop_indices,
            "redeemable_voucher_indices": redeemable_voucher_indices,
            "openable_booster_indices": openable_booster_indices,
            "sellable_joker_indices": sellable_joker_indices,
            "sellable_consumable_indices": sellable_consumable_indices,
            "usable_consumable_indices": usable_consumable_indices,
            "usable_consumable_choices": usable_consumable_choices,
            "buy_and_use_choices": buy_and_use_choices,
            "pickable_pack_indices": pickable_pack_indices,
            "pickable_pack_choices": pickable_pack_choices,
            "can_skip_pack": can_skip_pack,
            "legal_action_count": legal_count,
        }


def _blind_key_from_name(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in BLIND_NAME_TO_KEY:
        return BLIND_NAME_TO_KEY[text]
    upper = text.upper()
    if upper in BLIND_NAME_TO_KEY:
        return BLIND_NAME_TO_KEY[upper]
    return _BLIND_NORM_TO_KEY.get(_normalize_key(text))


def _tag_key_from_name(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    if text in TAG_NAME_TO_KEY:
        return TAG_NAME_TO_KEY[text]
    if text.lower() in TAG_NAME_TO_KEY:
        return TAG_NAME_TO_KEY[text.lower()]
    norm = _normalize_key(text)
    if norm in _TAG_NORM_TO_KEY:
        return _TAG_NORM_TO_KEY[norm]
    if norm.startswith("tag") and norm in _TAG_NORM_TO_KEY:
        return _TAG_NORM_TO_KEY[norm]
    return None


# ---------------------------------------------------------------------------
# ActionTranslator
# ---------------------------------------------------------------------------


class ActionTranslator:
    """Translate canonical actions / model outputs into validated RPC commands."""

    _RPC_STATE_GATES: dict[str, frozenset[str]] = {
        "SelectBlind": frozenset({"blind_select"}),
        "SkipBlind": frozenset({"blind_select"}),
        "PlayHand": frozenset({"selecting_hand"}),
        "Discard": frozenset({"selecting_hand"}),
        "CashOut": frozenset({"round_eval"}),
        "BuyCard": frozenset({"shop"}),
        "BuyAndUse": frozenset({"shop"}),
        "RedeemVoucher": frozenset({"shop"}),
        "OpenBooster": frozenset({"shop"}),
        "Reroll": frozenset({"shop"}),
        "NextRound": frozenset({"shop"}),
        "PickPackCard": frozenset({"pack_opening"}),
        "SkipPack": frozenset({"pack_opening"}),
        "SellCard": frozenset({"selecting_hand", "shop"}),
        "UseConsumable": frozenset({"selecting_hand", "shop"}),
        "SwapJokersRight": frozenset({"selecting_hand", "shop", "pack_opening"}),
        "SwapJokersLeft": frozenset({"selecting_hand", "shop", "pack_opening"}),
    }

    # -- normalization ------------------------------------------------------

    def _action_from_macro_id(
        self,
        macro_id: int,
        snapshot: Mapping[str, Any] | None,
        mask: Mapping[str, Any] | None,
    ) -> list[Any]:
        if macro_id == 0:
            return ["SelectBlind"]
        if macro_id == 1:
            return ["SkipBlind"]
        if macro_id == 2:
            return ["CashOut"]
        if macro_id == 3:
            hand = list((snapshot or {}).get("hand") or [])
            forced = _safe_mask_int_list(mask, "forced_hand_indices")
            if forced:
                cards = forced[:5]
            elif hand:
                cards = [_to_int(_as_mapping(hand[0]).get("index", 0), 0)]
            else:
                cards = []
            return ["PlayHand", cards]
        if macro_id == 4:
            hand = list((snapshot or {}).get("hand") or [])
            forced = _safe_mask_int_list(mask, "forced_hand_indices")
            picks = list(forced)
            for card in hand:
                idx = _to_int(_as_mapping(card).get("index", 0), 0)
                if len(picks) >= 5:
                    break
                if idx not in picks:
                    picks.append(idx)
            return ["Discard", picks[:5]]
        if 6 <= macro_id <= 9:
            return ["BuyCard", macro_id - 6]
        if 10 <= macro_id <= 13:
            idx = macro_id - 10
            return ["BuyAndUse", idx, self._choice_targets(mask, "buy_and_use_choices", idx)]
        if 14 <= macro_id <= 15:
            return ["RedeemVoucher", macro_id - 14]
        if 16 <= macro_id <= 17:
            return ["OpenBooster", macro_id - 16]
        if macro_id == 18:
            return ["Reroll"]
        if macro_id == 19:
            return ["NextRound"]
        if 20 <= macro_id <= 24:
            idx = macro_id - 20
            return ["PickPackCard", idx, self._choice_targets(mask, "pickable_pack_choices", idx)]
        if macro_id == 25:
            return ["SkipPack"]
        if 26 <= macro_id <= 30:
            return ["SellCard", "jokers", macro_id - 26]
        if 31 <= macro_id <= 33:
            if macro_id == 33:
                return ["RerollBoss"]
            idx = macro_id - 31
            return [
                "UseConsumable",
                idx,
                self._choice_targets(mask, "usable_consumable_choices", idx),
            ]
        if 34 <= macro_id <= 35:
            return ["SellCard", "consumables", macro_id - 34]
        raise IllegalActionError(f"unknown macro action id: {macro_id}")

    @staticmethod
    def _choice_targets(mask: Mapping[str, Any] | None, key: str, index: int) -> list[int] | None:
        if not isinstance(mask, Mapping):
            return None
        try:
            wanted = int(index)
        except (TypeError, ValueError, OverflowError):
            return None
        raw_choices = mask.get(key)
        if not isinstance(raw_choices, (list, tuple)):
            return None
        for choice in raw_choices:
            if not isinstance(choice, Mapping):
                continue
            idx_val = choice.get("index")
            if isinstance(idx_val, bool) or not isinstance(idx_val, int):
                continue
            if int(idx_val) != wanted:
                continue
            targets = choice.get("targets")
            if isinstance(targets, (list, tuple)):
                out: list[int] = []
                for raw_target in targets:
                    try:
                        out.append(_coerce_translation_int(raw_target, "target card index"))
                    except ActionTranslationError:
                        return None
                return out
            return None
        return None

    @staticmethod
    def _cards_from_subset_value(value: Any, hand_size: int) -> list[int] | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [
                _coerce_translation_int(v, "card index") for v in value
            ]
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            if value < 0:
                raise IllegalActionError(f"negative subset mask: {value}")
            # Subset masks are bitmasks over hand indices.
            limit = max(hand_size, 16)
            return [i for i in range(limit) if (value >> i) & 1]
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("["):
                try:
                    parsed = parse_json_strict(text)
                except (json.JSONDecodeError, ValueError, RecursionError, OverflowError):
                    return None
                if isinstance(parsed, list):
                    return [
                        _coerce_translation_int(v, "card index") for v in parsed
                    ]
        return None

    def normalize_action(
        self,
        action: Any,
        *,
        snapshot: Mapping[str, Any] | None = None,
        mask: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """Normalize a canonical action list or model output dict to canonical list form."""
        hand_size = 0
        if isinstance(snapshot, Mapping):
            hand_size = len(snapshot.get("hand") or [])
        if isinstance(mask, Mapping):
            hand_size = max(hand_size, _to_int(mask.get("hand_size"), 0))

        card_override: list[int] | None = None
        target_override: list[int] | None = None
        base: list[Any] | None = None

        if isinstance(action, Mapping):
            raw_cards = None
            for key in (
                "cards",
                "subset_cards",
                "subset_card_indices",
                "pointer_cards",
                "pointer_card_indices",
                "card_indices",
                "card_override",
            ):
                if action.get(key) is not None:
                    raw_cards = action.get(key)
                    break
            if raw_cards is None:
                for key in ("subset_mask", "card_mask", "pointer_card_mask"):
                    if action.get(key) is not None:
                        card_override = self._cards_from_subset_value(action.get(key), hand_size)
                        if card_override is None:
                            raise ActionTranslationError(
                                f"invalid subset mask field: {action.get(key)!r}"
                            )
                        break
            else:
                card_override = self._cards_from_subset_value(raw_cards, hand_size)
                if card_override is None and raw_cards is not None:
                    raise ActionTranslationError(f"invalid card index field: {raw_cards!r}")
            raw_targets = None
            for key in ("targets", "card_targets", "target_indices"):
                if action.get(key) is not None:
                    raw_targets = action.get(key)
                    break
            if raw_targets is not None:
                target_override = self._cards_from_subset_value(raw_targets, hand_size)
                if target_override is None:
                    raise ActionTranslationError(f"invalid target index field: {raw_targets!r}")

            source = None
            for key in ("action", "macro_action", "macro", "operation", "op"):
                if action.get(key) is not None:
                    source = action.get(key)
                    break
            if source is None:
                for key in ("macro_id", "macro_index", "action_id"):
                    if action.get(key) is not None:
                        source = _coerce_translation_int(action[key], "macro_id")
                        break
            if source is None and action.get("macro") is None:
                raise ActionTranslationError("action dict missing macro/action field")
            if isinstance(source, Mapping):
                base = self.normalize_action(source, snapshot=snapshot, mask=mask)
            elif isinstance(source, (list, tuple)):
                base = list(source)
            elif isinstance(source, bool):
                raise ActionTranslationError("invalid action macro value: bool")
            elif isinstance(source, int):
                base = self._action_from_macro_id(source, snapshot, mask)
            elif isinstance(source, str):
                text = source.strip()
                if text in self._RPC_STATE_GATES or text == "RerollBoss":
                    base = [text]
                elif text.isdigit():
                    try:
                        macro_val = int(text, 10)
                    except (ValueError, OverflowError) as exc:
                        raise ActionTranslationError(
                            f"invalid macro action id: {text!r}"
                        ) from exc
                    base = self._action_from_macro_id(macro_val, snapshot, mask)
                else:
                    raise ActionTranslationError(f"unknown macro action: {text!r}")
            else:
                raise ActionTranslationError(f"unsupported action spec: {action!r}")
        elif isinstance(action, (list, tuple)):
            base = list(action)
        elif isinstance(action, bool):
            raise ActionTranslationError("action cannot be a bool")
        elif isinstance(action, int):
            base = self._action_from_macro_id(int(action), snapshot, mask)
        elif isinstance(action, str):
            text = action.strip()
            if text in self._RPC_STATE_GATES or text == "RerollBoss":
                base = [text]
            else:
                raise ActionTranslationError(f"unknown macro action: {text!r}")
        else:
            raise ActionTranslationError(f"unsupported action type: {type(action).__name__}")
        if not base or not isinstance(base[0], str):
            raise ActionTranslationError(f"action must start with an operation string: {action!r}")

        op = base[0]
        if op in ("PlayHand", "Discard") and card_override is not None:
            base = [op, list(card_override)]
        elif op in ("PlayHand", "Discard") and len(base) == 1:
            base = [op, []]
        if op in ("UseConsumable", "PickPackCard") and target_override is not None:
            if op == "UseConsumable":
                idx = base[1] if len(base) > 1 else 0
                base = [op, idx, list(target_override)]
            else:
                idx = base[1] if len(base) > 1 else 0
                base = [op, idx, list(target_override)]
        if op == "PickPackCard" and len(base) == 2:
            idx = self._require_index(base[1], "pack card")
            base.append(self._choice_targets(mask, "pickable_pack_choices", idx))
        if op == "UseConsumable" and len(base) == 2:
            idx = self._require_index(base[1], "consumable")
            base.append(self._choice_targets(mask, "usable_consumable_choices", idx))
        if op == "BuyAndUse" and len(base) == 2:
            idx = self._require_index(base[1], "card")
            base.append(self._choice_targets(mask, "buy_and_use_choices", idx))
        return base

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _require_index(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise IllegalActionError(f"{name} must be an integer index, got bool")
        if isinstance(value, int):
            idx = value
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
            idx = int(value)
        else:
            raise IllegalActionError(f"{name} must be an integer index, got {value!r}")
        if idx < 0:
            raise IllegalActionError(f"{name} index must be non-negative, got {idx}")
        if idx > 1_000_000:
            raise IllegalActionError(f"{name} index out of range: {idx}")
        return idx

    @staticmethod
    def _validate_cards(
        cards_raw: Any,
        *,
        snapshot: Mapping[str, Any] | None,
        mask: Mapping[str, Any] | None,
        max_cards: int = 5,
        min_cards: int = 1,
        target_card: Mapping[str, Any] | None = None,
        for_pack: bool = False,
    ) -> list[int]:
        if not isinstance(cards_raw, (list, tuple)):
            raise IllegalActionError(f"card indices must be a list, got {cards_raw!r}")
        cards: list[int] = []
        for item in cards_raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise IllegalActionError(f"invalid card index: {item!r}")
            if isinstance(item, float):
                if not math.isfinite(item) or not item.is_integer():
                    raise IllegalActionError(f"invalid card index: {item!r}")
                if abs(item) > 1_000_000:
                    raise IllegalActionError(f"card index out of range: {item!r}")
            cards.append(int(item))
        if len(cards) < min_cards:
            raise IllegalActionError("card selection cannot be empty")
        if len(cards) > max_cards:
            raise IllegalActionError(f"card selection has {len(cards)} cards (max {max_cards})")
        if len(set(cards)) != len(cards):
            raise IllegalActionError(f"duplicate card indices: {cards!r}")
        hand_len = None
        if isinstance(snapshot, Mapping) and snapshot.get("hand") is not None:
            hand_len = len(snapshot.get("hand") or [])
        elif isinstance(mask, Mapping):
            hand_len = _to_int(mask.get("hand_size"), 0)
        for idx in cards:
            if idx < 0:
                raise IllegalActionError(f"negative card index: {idx}")
            if idx > 1_000_000:
                raise IllegalActionError(f"card index out of range: {idx}")
            if hand_len is not None and idx >= hand_len:
                raise IllegalActionError(f"card index {idx} out of range for hand size {hand_len}")
        forced = _safe_mask_int_list(mask, "forced_hand_indices")
        if isinstance(snapshot, Mapping):
            forced_from_snapshot = [
                _to_int(c.get("index"), 0)
                for c in (snapshot.get("hand") or [])
                if isinstance(c, Mapping) and c.get("forced_selection")
            ]
            if forced_from_snapshot:
                forced = forced_from_snapshot
        if forced:
            missing = [idx for idx in forced if idx not in cards]
            if missing:
                raise IllegalActionError(
                    f"forced hand card(s) {missing} must be included in selection {cards}"
                )
        if target_card is not None and isinstance(snapshot, Mapping):
            req = card_target_requirement(target_card, for_pack=for_pack)
            if req is not None:
                req_min, req_max, _is_aura = req
                if len(cards) < req_min or len(cards) > req_max:
                    raise IllegalActionError(
                        f"card selection has {len(cards)} cards "
                        f"(requires {req_min}..{req_max})"
                    )
                info = allowed_target_masks_for_card(
                    snapshot, target_card, mask=mask, for_pack=for_pack
                )
                if info is not None:
                    _min_k, _max_k, allowed, forced_mask, is_aura = info
                    for idx in cards:
                        if idx >= 16 or not ((allowed >> idx) & 1):
                            if is_aura:
                                raise IllegalActionError(
                                    f"Aura target card {idx} must be editionless "
                                    f"(allowed mask {allowed:#06x})"
                                )
                            raise IllegalActionError(
                                f"target card {idx} is not allowed for selection "
                                f"(allowed mask {allowed:#06x}, forced mask {forced_mask:#06x})"
                            )
        return cards

    @staticmethod
    def _require_mask(mask: Mapping[str, Any] | None, key: str) -> Any:
        if mask is None:
            return None
        return mask.get(key)

    def _validate_macro_against_mask(
        self,
        canonical: list[Any],
        *,
        snapshot: Mapping[str, Any] | None,
        mask: Mapping[str, Any] | None,
        cards: list[int] | None = None,
    ) -> None:
        if mask is None:
            return
        op = canonical[0]
        if op == "SelectBlind":
            if not _to_bool(mask.get("can_select_blind")):
                raise IllegalActionError("SelectBlind is not legal in the current ActionMask")
        elif op == "SkipBlind":
            if not _to_bool(mask.get("can_skip_blind")):
                raise IllegalActionError("SkipBlind is not legal in the current ActionMask")
        elif op == "CashOut":
            if not _to_bool(mask.get("can_cash_out")):
                raise IllegalActionError("CashOut is not legal in the current ActionMask")
        elif op == "PlayHand":
            if not _to_bool(mask.get("can_play_hand")):
                raise IllegalActionError("PlayHand is not legal in the current ActionMask")
        elif op == "Discard":
            if not _to_bool(mask.get("can_discard")):
                raise IllegalActionError("Discard is not legal in the current ActionMask")
        elif op == "BuyCard":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "card")
            if idx not in _safe_mask_int_set(mask, "buyable_shop_indices"):
                raise IllegalActionError(f"BuyCard index {idx} is not buyable in ActionMask")
        elif op == "BuyAndUse":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "card")
            allowed = _safe_choice_index_set(mask, "buy_and_use_choices")
            if idx not in allowed:
                raise IllegalActionError(f"BuyAndUse index {idx} is not in ActionMask")
        elif op == "RedeemVoucher":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "voucher")
            if idx not in _safe_mask_int_set(mask, "redeemable_voucher_indices"):
                raise IllegalActionError(f"RedeemVoucher index {idx} is not in ActionMask")
        elif op == "OpenBooster":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "pack")
            if idx not in _safe_mask_int_set(mask, "openable_booster_indices"):
                raise IllegalActionError(f"OpenBooster index {idx} is not in ActionMask")
        elif op == "Reroll":
            if not _to_bool(mask.get("can_reroll")):
                raise IllegalActionError("Reroll is not legal in the current ActionMask")
        elif op == "NextRound":
            if not _to_bool(mask.get("can_next_round")):
                raise IllegalActionError("NextRound is not legal in the current ActionMask")
        elif op == "PickPackCard":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "pack card")
            if idx not in _safe_mask_int_set(mask, "pickable_pack_indices"):
                raise IllegalActionError(f"PickPackCard index {idx} is not in ActionMask")
        elif op == "SkipPack":
            if not _to_bool(mask.get("can_skip_pack")):
                raise IllegalActionError("SkipPack is not legal in the current ActionMask")
        elif op == "SellCard":
            area = canonical[1] if len(canonical) > 1 else None
            idx = self._require_index(canonical[2] if len(canonical) > 2 else None, "sell")
            if area == "jokers":
                allowed = _safe_mask_int_set(mask, "sellable_joker_indices")
            elif area == "consumables":
                allowed = _safe_mask_int_set(mask, "sellable_consumable_indices")
            else:
                raise IllegalActionError(f"invalid SellCard area: {area!r}")
            if idx not in allowed:
                raise IllegalActionError(f"SellCard index {idx} is not in ActionMask")
        elif op == "UseConsumable":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "consumable")
            allowed = _safe_choice_index_set(mask, "usable_consumable_choices")
            if not allowed:
                allowed = _safe_mask_int_set(mask, "usable_consumable_indices")
            if idx not in allowed:
                raise IllegalActionError(f"UseConsumable index {idx} is not usable in ActionMask")
        elif op in ("SwapJokersRight", "SwapJokersLeft"):
            if snapshot is None:
                raise ActionTranslationError(
                    f"{op} translation requires a snapshot to build a joker permutation"
                )
            if len(snapshot.get("jokers") or []) < 2:
                raise IllegalActionError(f"{op} requires at least two jokers")
        elif op == "RerollBoss":
            if not _to_bool(mask.get("can_reroll_boss")):
                raise IllegalActionError("RerollBoss is not legal in the current ActionMask")
            raise IllegalActionError("RerollBoss has no balatrobot JSON-RPC endpoint")
        else:
            raise UnsupportedActionError(f"unsupported canonical action: {op!r}")

    def _validate_phase(self, op: str, snapshot: Mapping[str, Any] | None) -> None:
        if snapshot is None:
            return
        allowed_phases = self._RPC_STATE_GATES.get(op)
        if allowed_phases is None:
            return
        phase = _to_str(snapshot.get("phase", ""))
        if phase not in allowed_phases:
            raise IllegalActionError(
                f"balatrobot {op} is not allowed in phase {phase!r} "
                f"(allowed: {sorted(allowed_phases)})"
            )

    # -- translation --------------------------------------------------------

    def translate(
        self,
        action: Any,
        *,
        snapshot: Mapping[str, Any] | None = None,
        mask: Mapping[str, Any] | None = None,
    ) -> list[RPCCommand]:
        """Translate a canonical action/model output to one or more RPC commands.

        Validation happens before any command is returned, so callers never send an
        action that failed the ActionMask or endpoint-state guard.
        """
        canonical = self.normalize_action(action, snapshot=snapshot, mask=mask)
        op = canonical[0]
        self._validate_macro_against_mask(canonical, snapshot=snapshot, mask=mask)
        if op == "RerollBoss":
            raise IllegalActionError("RerollBoss has no balatrobot JSON-RPC endpoint")
        self._validate_phase(op, snapshot)

        if op == "SelectBlind":
            return [RPCCommand("select", {})]
        if op == "SkipBlind":
            if snapshot is not None and snapshot.get("blind_on_deck") == "Boss":
                raise IllegalActionError("cannot SkipBlind a Boss blind")
            return [RPCCommand("skip", {})]
        if op == "CashOut":
            return [RPCCommand("cash_out", {})]
        if op in ("PlayHand", "Discard"):
            cards_raw = canonical[1] if len(canonical) > 1 else []
            cards = self._validate_cards(cards_raw, snapshot=snapshot, mask=mask)
            method = "play" if op == "PlayHand" else "discard"
            return [RPCCommand(method, {"cards": cards})]
        if op == "BuyCard":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "card")
            if snapshot is not None and idx >= len(_as_list(snapshot.get("shop_items"))):
                raise IllegalActionError(f"BuyCard index {idx} out of range for shop items")
            return [RPCCommand("buy", {"card": idx})]
        if op == "BuyAndUse":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "card")
            if snapshot is None:
                raise ActionTranslationError(
                    "BuyAndUse translation requires a snapshot (consumable slot index)"
                )
            shop_items = _as_list(snapshot.get("shop_items"))
            if idx < 0 or idx >= len(shop_items):
                raise IllegalActionError(f"BuyAndUse index {idx} out of range")
            item = _as_mapping(shop_items[idx])
            key = _to_str(item.get("key", ""))
            consumables = _as_list(snapshot.get("consumables"))
            consumable_limit = _to_int(snapshot.get("consumable_limit", 2), 2)
            if len(consumables) >= consumable_limit:
                raise IllegalActionError("consumables are full; cannot BuyAndUse")
            if key in CONSUMABLE_TARGET_REQUIREMENTS or key == "c_aura":
                raise IllegalActionError(
                    f"balatrobot cannot target hand cards for BuyAndUse({key}) "
                    "in the shop (use endpoint rejects targeted consumables/Aura in SHOP)"
                )
            if key in CONSUMABLE_REQUIRES_JOKER:
                jokers = _as_list(snapshot.get("jokers"))
                joker_limit = _to_int(snapshot.get("joker_limit", 5), 5)
                if not jokers or joker_limit <= 1 or len(jokers) >= joker_limit:
                    raise IllegalActionError(
                        f"BuyAndUse({key}) requires a free joker slot"
                    )
            targets_raw = canonical[2] if len(canonical) > 2 else None
            targets: list[int] | None = None
            if targets_raw is not None:
                targets = self._validate_cards(
                    targets_raw, snapshot=snapshot, mask=mask, max_cards=5
                )
            commands = [RPCCommand("buy", {"card": idx})]
            use_params: dict[str, Any] = {"consumable": len(consumables)}
            if targets:
                use_params["cards"] = targets
            commands.append(RPCCommand("use", use_params))
            return commands
        if op == "RedeemVoucher":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "voucher")
            if snapshot is not None and idx >= len(_as_list(snapshot.get("shop_vouchers"))):
                raise IllegalActionError(
                    f"RedeemVoucher index {idx} out of range for shop vouchers"
                )
            return [RPCCommand("buy", {"voucher": idx})]
        if op == "OpenBooster":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "pack")
            if snapshot is not None and idx >= len(_as_list(snapshot.get("shop_boosters"))):
                raise IllegalActionError(f"OpenBooster index {idx} out of range for shop boosters")
            return [RPCCommand("buy", {"pack": idx})]
        if op == "Reroll":
            return [RPCCommand("reroll", {})]
        if op == "NextRound":
            return [RPCCommand("next_round", {})]
        if op == "PickPackCard":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "pack card")
            pack_cards = _as_list((snapshot or {}).get("pack_cards"))
            card: Mapping[str, Any] = {}
            if snapshot is not None:
                if idx < 0 or idx >= len(pack_cards):
                    raise IllegalActionError(
                        f"PickPackCard index {idx} out of range for pack cards"
                    )
                card = _as_mapping(pack_cards[idx])
            key = _to_str(card.get("key", ""))
            if (
                snapshot is not None
                and card.get("set") == "Joker"
                and len(_as_list(snapshot.get("jokers")))
                >= _to_int(snapshot.get("joker_limit", 5), 5)
            ):
                raise IllegalActionError("joker slots are full; cannot pick a Joker from a pack")
            targets_raw = canonical[2] if len(canonical) > 2 else None
            req = card_target_requirement(card, for_pack=True) if card else None
            if req is None and key:
                req = card_target_requirement({"key": key}, for_pack=True)
            requires_joker = key in CONSUMABLE_REQUIRES_JOKER
            params: dict[str, Any] = {"card": idx}
            if requires_joker:
                if snapshot is not None and len(snapshot.get("jokers") or []) < 1:
                    raise IllegalActionError(f"pack card {key} requires at least one joker")
            elif req is not None:
                min_cards, max_cards, _is_aura = req
                if targets_raw is None:
                    raise IllegalActionError(
                        f"pack card {key} requires {min_cards}..{max_cards} hand targets "
                        "(no implicit leading-card default)"
                    )
                targets = self._validate_cards(
                    targets_raw,
                    snapshot=snapshot,
                    mask=mask,
                    max_cards=max_cards,
                    min_cards=min_cards,
                    target_card=card if card else {"key": key},
                    for_pack=True,
                )
                params["targets"] = targets
            return [RPCCommand("pack", params)]
        if op == "SkipPack":
            if snapshot is not None and not snapshot_has_pack_cards(snapshot):
                raise IllegalActionError(
                    "SkipPack refused: pack_opening has no materialized pack cards"
                )
            if snapshot is not None and not pack_skip_legal(snapshot):
                raise IllegalActionError(
                    "SkipPack refused: Arcana/Spectral pack hand is not dealt"
                )
            return [RPCCommand("pack", {"skip": True})]
        if op == "SellCard":
            area = _to_str(canonical[1] if len(canonical) > 1 else "")
            idx = self._require_index(canonical[2] if len(canonical) > 2 else None, "sell")
            if snapshot is not None:
                list_key = "jokers" if area == "jokers" else "consumables"
                items = _as_list(snapshot.get(list_key))
                if idx < 0 or idx >= len(items):
                    raise IllegalActionError(f"SellCard {area} index {idx} out of range")
                if area == "jokers" and _as_mapping(items[idx]).get("eternal"):
                    raise IllegalActionError("cannot sell an eternal joker")
            param = "joker" if area == "jokers" else "consumable"
            return [RPCCommand("sell", {param: idx})]
        if op == "UseConsumable":
            idx = self._require_index(canonical[1] if len(canonical) > 1 else None, "consumable")
            consumables = _as_list((snapshot or {}).get("consumables"))
            if snapshot is not None and (idx < 0 or idx >= len(consumables)):
                raise IllegalActionError(f"UseConsumable index {idx} out of range for consumables")
            key = _to_str(consumables[idx].get("key", "")) if snapshot is not None else ""
            if (
                snapshot is not None
                and key in CONSUMABLE_REQUIRES_JOKER
                and len(snapshot.get("jokers") or []) < 1
            ):
                raise IllegalActionError(f"consumable {key} requires at least one joker")
            targets_raw = canonical[2] if len(canonical) > 2 else None
            params: dict[str, Any] = {"consumable": idx}
            card = (
                _as_mapping(consumables[idx])
                if snapshot is not None and 0 <= idx < len(consumables)
                else None
            )
            if snapshot is not None and key == "c_aura":
                raise IllegalActionError(
                    "balatrobot use endpoint cannot target cards for Aura "
                    "(no max_highlighted in config)"
                )
            req = card_target_requirement(card, for_pack=False) if card else None
            if req is None and key:
                req = card_target_requirement({"key": key}, for_pack=False)
            if req is not None:
                min_cards, max_cards, _is_aura = req
                if targets_raw is None:
                    raise IllegalActionError(
                        f"consumable {key} requires {min_cards}..{max_cards} hand targets "
                        "(no implicit leading-card default)"
                    )
                targets = self._validate_cards(
                    targets_raw,
                    snapshot=snapshot,
                    mask=mask,
                    max_cards=max_cards,
                    min_cards=min_cards,
                    target_card=card if card else {"key": key},
                    for_pack=False,
                )
                params["cards"] = targets
            elif targets_raw:
                targets = self._validate_cards(
                    targets_raw, snapshot=snapshot, mask=mask, max_cards=5
                )
                params["cards"] = targets
            return [RPCCommand("use", params)]
        if op in ("SwapJokersRight", "SwapJokersLeft"):
            if snapshot is None:
                raise ActionTranslationError(f"{op} translation requires a snapshot")
            jokers = list(snapshot.get("jokers") or [])
            n = len(jokers)
            if n < 2:
                raise IllegalActionError(f"{op} requires at least two jokers")
            raw_idx = canonical[1] if len(canonical) > 1 else 0
            idx = self._require_index(raw_idx, "joker swap")
            if op == "SwapJokersRight":
                if idx < 0 or idx >= n - 1:
                    raise IllegalActionError(f"SwapJokersRight index {idx} out of range")
                other = idx + 1
            else:
                if idx < 1 or idx >= n:
                    raise IllegalActionError(f"SwapJokersLeft index {idx} out of range")
                other = idx - 1
            order = list(range(n))
            order[idx], order[other] = order[other], order[idx]
            return [RPCCommand("rearrange", {"jokers": order})]
        raise UnsupportedActionError(f"unsupported canonical action: {op!r}")

    def translate_one(
        self,
        action: Any,
        *,
        snapshot: Mapping[str, Any] | None = None,
        mask: Mapping[str, Any] | None = None,
    ) -> RPCCommand:
        commands = self.translate(action, snapshot=snapshot, mask=mask)
        if len(commands) != 1:
            raise ActionTranslationError(
                f"action requires {len(commands)} RPC calls; use translate()"
            )
        return commands[0]

    # -- safe fallback ------------------------------------------------------

    def fallback_action(
        self,
        snapshot: Mapping[str, Any],
        mask: Mapping[str, Any],
    ) -> list[Any] | None:
        """Deterministic safe action derived solely from the current mask/state."""
        phase = _to_str(snapshot.get("phase", ""))
        if phase == "blind_select":
            if _to_bool(mask.get("can_select_blind")):
                return ["SelectBlind"]
            if _to_bool(mask.get("can_skip_blind")):
                return ["SkipBlind"]
            return None
        if phase == "selecting_hand":
            hand = list(snapshot.get("hand") or [])
            forced = [int(i) for i in (mask.get("forced_hand_indices") or [])]
            if _to_bool(mask.get("can_play_hand")) and hand:
                cards = forced[:5] if forced else [int(hand[0].get("index", 0))]
                return ["PlayHand", cards]
            if _to_bool(mask.get("can_discard")) and hand:
                picks = list(forced[:5])
                for card in hand:
                    idx = int(card.get("index", 0))
                    if len(picks) >= 5:
                        break
                    if idx not in picks:
                        picks.append(idx)
                return ["Discard", picks]
            return None
        if phase == "round_eval":
            if _to_bool(mask.get("can_cash_out")):
                return ["CashOut"]
            return None
        if phase == "shop":
            if _to_bool(mask.get("can_next_round")):
                return ["NextRound"]
            if _to_bool(mask.get("can_reroll")):
                return ["Reroll"]
            return None
        if phase == "pack_opening":
            if not snapshot_has_pack_cards(snapshot):
                return None
            pack_cards = snapshot_pack_cards(snapshot)
            pickable = [int(i) for i in (mask.get("pickable_pack_indices") or [])]
            for idx in pickable:
                card = pack_cards[idx] if 0 <= idx < len(pack_cards) else None
                # Deterministic fallback cannot invent hand targets; leave target-requiring
                # card picks to the model card-target head (or explicit caller targets).
                if card_target_requirement(card, for_pack=True) is not None:
                    continue
                targets = self._choice_targets(mask, "pickable_pack_choices", idx)
                return ["PickPackCard", idx, targets]
            if _to_bool(mask.get("can_skip_pack")):
                return ["SkipPack"]
            return None
        return None
