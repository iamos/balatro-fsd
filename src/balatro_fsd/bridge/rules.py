"""Pure-Python public bridge rules shared by live and RPC adapters.

This module intentionally depends only on the Python standard library so
lightweight callers (``player_view_adapter``, ``rl_policy``) can share canonical
legality constants and helpers without importing the 5.2k-line
``balatrobot_adapter`` module, PyTorch, or NumPy.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any

# Mirror training/eval Rust `action_map.rs::MAX_SHOP_REROLLS_SAFETY_BOUND`: the
# artificial 3-reroll cap is removed; only a high safety bound (64) guards runaway
# Reroll loops into NextRound while existing max_steps/deadline guards remain.
SHOP_REROLL_CAP: int = 64

# BalatroBot v1.5.2 has no RerollBoss RPC endpoint (vendored `balatrobot.lua`,
# `src/lua/utils/openrpc.json`, and `src/lua/endpoints/` expose no `reroll_boss`
# method).  The live mask must therefore stay RPC-legal so a mask-selected action
# never becomes an `UnsupportedActionError` drop.
REROLL_BOSS_RPC_SUPPORTED: bool = False

# Canonical deck name <-> center key mapping (15 vanilla Balatro decks).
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

CONSUMABLE_SETS: frozenset[str] = frozenset({"Tarot", "Planet", "Spectral"})
PACK_KINDS_ALLOWING_HAND_TARGETS: frozenset[str] = frozenset(
    {"Arcana", "Spectral", "Celestial"}
)

ABILITY_REQUIRED_KEYS: tuple[str, ...] = (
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
    "extra",
    "forced_selection",
)
ABILITY_NUMERIC_FIELDS: tuple[str, ...] = tuple(
    key for key in ABILITY_REQUIRED_KEYS if key not in ("extra", "forced_selection")
)
ABILITY_OPTIONAL_NUMERIC_FIELDS: tuple[str, ...] = (
    "invis_rounds",
    "caino_xmult",
    "yorick_discards",
    "burnt_hand",
    "loyalty_remaining",
)
ABILITY_BOOL_FIELDS: tuple[str, ...] = (
    "forced_selection",
    "couponed",
    "played_this_ante",
    "perma_debuff",
    "queue_negative_removal",
)

__all__ = (
    "ABILITY_BOOL_FIELDS",
    "ABILITY_NUMERIC_FIELDS",
    "ABILITY_OPTIONAL_NUMERIC_FIELDS",
    "ABILITY_REQUIRED_KEYS",
    "CONSUMABLE_SETS",
    "DECK_KEY_TO_NAME",
    "DECK_NAME_TO_KEY",
    "PACK_KINDS_ALLOWING_HAND_TARGETS",
    "REROLL_BOSS_RPC_SUPPORTED",
    "SHOP_REROLL_CAP",
    "apply_deck_stake_modifiers",
    "apply_shop_reroll_guard",
    "can_reroll_boss_public",
    "consumable_usable",
    "count_legal_actions",
    "default_joker_ability_fields",
    "edition_arithmetic_bonus",
    "empty_deck_summary",
    "infer_set_from_key",
    "joker_ability_fields",
    "joker_functional_stats",
    "joker_swap_count",
    "normalize_deck_key",
    "normalize_key",
    "normalize_probabilities_normal",
    "orbital_hand_public",
    "pack_skip_legal",
    "phase_scalar_flags",
    "pickable_pack_masks",
    "playing_card_base_chips",
    "sellable_masks",
    "shop_buy_and_use_masks",
    "snapshot_pack_cards",
    "voucher_and_booster_masks",
)


def _to_int(value: Any, default: int = 0) -> int:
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


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _to_bool(value: Any, default: bool = False) -> bool:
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


def _to_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    return str(value)


def normalize_key(value: Any) -> str:
    """Normalize a center/pack/tag key to lowercase ASCII alphanumerics."""
    return (
        re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
        if value is not None
        else ""
    )


def normalize_deck_key(raw: Any, *, preserve_unknown: bool = False) -> str:
    """Normalize deck key/display-name variants to canonical ``b_*`` keys.

    Supports all 15 vanilla deck names (with optional ``Deck`` suffix) and
    ``b_*`` keys.  When ``preserve_unknown`` is True, unrecognized non-empty
    strings are returned trimmed (PlayerView compat); otherwise unknown values
    return ``""`` unless they already start with ``b_``.
    """
    if not isinstance(raw, str):
        return ""
    trimmed = raw.strip()
    if not trimmed:
        return ""
    collapsed = " ".join(trimmed.lower().split())
    if collapsed in DECK_KEY_TO_NAME:
        return collapsed
    upper = collapsed.upper()
    if upper in DECK_NAME_TO_KEY:
        return DECK_NAME_TO_KEY[upper]
    suffix_stripped = re.sub(r"\s+DECK$", "", upper)
    if suffix_stripped in DECK_NAME_TO_KEY:
        return DECK_NAME_TO_KEY[suffix_stripped]
    if preserve_unknown:
        return trimmed
    return collapsed if collapsed.startswith("b_") else ""


def normalize_probabilities_normal(raw_value: Any) -> float:
    """Return a finite positive ``probabilities_normal`` multiplier (default ``1.0``)."""
    if raw_value is None or isinstance(raw_value, bool):
        return 1.0
    try:
        value = float(raw_value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    return value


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


def empty_deck_summary() -> dict[str, Any]:
    """Return a fresh zero-initialized canonical ``deck_summary`` mapping."""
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


def apply_deck_stake_modifiers(
    back: str,
    stake: int,
    *,
    used_vouchers: Iterable[str] = (),
    joker_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Return deterministic public deck/stake modifier defaults.

    Mirrors ``balatro-core::extract`` public defaults for deck/stake rules,
    voucher interest caps, To the Moon interest scaling, and Credit Card debt.
    """
    back_key = str(back or "")
    stake_lvl = int(stake)
    vouchers = set(used_vouchers)
    jkeys = list(joker_keys)
    return {
        "no_blind_reward_small": stake_lvl >= 2,
        "stake_scaling": 3.0 if stake_lvl >= 6 else (2.0 if stake_lvl >= 3 else 0.0),
        "enable_eternals_in_shop": stake_lvl >= 4,
        "enable_perishables_in_shop": stake_lvl >= 7,
        "enable_rentals_in_shop": stake_lvl >= 8,
        "no_interest": back_key == "b_green",
        "ante_scaling": 2.0 if back_key == "b_plasma" else 1.0,
        "money_per_hand": 2 if back_key == "b_green" else 1,
        "money_per_discard": 1 if back_key == "b_green" else 0,
        "spectral_rate": 2.0 if back_key == "b_ghost" else 0.0,
        "interest_cap": (
            100
            if "v_money_tree" in vouchers
            else (50 if "v_seed_money" in vouchers else 25)
        ),
        "interest_amount": 1 + jkeys.count("j_to_the_moon"),
        "rental_rate": 3,
        "bankrupt_at": -20 * jkeys.count("j_credit_card"),
    }


def infer_set_from_key(
    key: str,
    *,
    center_key_to_set: Mapping[str, str] | None = None,
    spectral_keys: Collection[str] = (),
    default: str = "",
    include_back_and_enhanced: bool = True,
) -> str:
    """Infer the canonical Balatro card set from a public center key prefix."""
    if center_key_to_set is not None:
        mapped = center_key_to_set.get(key)
        if mapped is not None:
            return mapped
    if key.startswith("j_"):
        return "Joker"
    if key.startswith("p_"):
        return "Booster"
    if key.startswith("v_"):
        return "Voucher"
    if include_back_and_enhanced:
        if key.startswith("m_"):
            return "Enhanced"
        if key == "c_base":
            return "Default"
        if key.startswith("b_"):
            return "Back"
    if key.startswith("c_"):
        if key in spectral_keys:
            return "Spectral"
        return "Tarot"
    return default


def edition_arithmetic_bonus(
    edition: Any,
    edition_table: Mapping[str, tuple[float, float, float]] | None = None,
) -> tuple[float, float, float]:
    """Return ``(chips, mult, x_mult)`` edition arithmetic bonus from ``edition_table``."""
    if edition_table is None or not isinstance(edition, str):
        return (0.0, 0.0, 1.0)
    return edition_table.get(edition.strip().lower(), (0.0, 0.0, 1.0))


def default_joker_ability_fields() -> dict[str, Any]:
    """Return a fresh zeroed canonical joker ability schema mapping."""
    fields: dict[str, Any] = {field: 0.0 for field in ABILITY_NUMERIC_FIELDS}
    fields["extra"] = None
    for flag_key in ABILITY_BOOL_FIELDS:
        fields[flag_key] = False
    for opt_key in ABILITY_OPTIONAL_NUMERIC_FIELDS:
        fields[opt_key] = None
    fields["to_do_poker_hand"] = None
    return fields


def joker_ability_fields(
    ability: Mapping[str, Any] | None,
    *,
    hidden: bool = False,
    sanitize_extra: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Normalize public ability/extra fields matching ``StateSnapshot`` ``JokerView``."""
    if hidden:
        return default_joker_ability_fields()
    ab = ability if isinstance(ability, Mapping) else {}
    fields: dict[str, Any] = {
        field: _to_float(ab.get(field), 0.0) for field in ABILITY_NUMERIC_FIELDS
    }
    raw_extra = ab.get("extra")
    fields["extra"] = (
        sanitize_extra(raw_extra)
        if sanitize_extra is not None
        else copy.deepcopy(raw_extra)
    )
    for opt_key in ABILITY_OPTIONAL_NUMERIC_FIELDS:
        raw = ab.get(opt_key)
        if raw is None or isinstance(raw, bool):
            fields[opt_key] = None
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                value = float("nan")
            fields[opt_key] = value if math.isfinite(value) else None
    todo_raw = ab.get("to_do_poker_hand")
    if isinstance(todo_raw, Mapping):
        todo_raw = todo_raw.get("name") or todo_raw.get("key")
    todo_text = _to_str(todo_raw).strip() if todo_raw is not None else ""
    fields["to_do_poker_hand"] = todo_text or None
    for flag_key in ABILITY_BOOL_FIELDS:
        fields[flag_key] = _to_bool(ab.get(flag_key), False)
    return fields


def joker_functional_stats(
    *,
    key: str,
    ability: Mapping[str, Any] | None,
    edition: Any = None,
    is_joker: bool = True,
    phase: Any = None,
    hands_left: Any = None,
    discards_left: Any = None,
    deck_remaining: Any = None,
    edition_table: Mapping[str, tuple[float, float, float]] | None = None,
    scaling_keys: Collection[str] = (),
    blue_joker_chips_per_card: Callable[[Any], float] | None = None,
    mystic_summit_extra: Callable[[Any], tuple[float, float]] | None = None,
    clamp_nonneg: bool = False,
) -> tuple[float, float, float, bool, float]:
    """Compute ``(chips_val, mult_val, x_mult_val, is_scaling, scaling_counter)``.

    Mirrors ``balatro-core::extract.rs`` while guarding conditional/per-card
    jokers so flat stats never double-count:

    - ``j_half``: evaluated per subset size in combat physics.
    - ``j_mystic_summit``: active only when ``discards_left == d_remaining``.
    - ``j_blue_joker``: evaluated per remaining deck card (never also folded from extra).
    - ``j_odd_todd``: evaluated per scored odd-rank card in combat physics.
    - ``j_baseball``: evaluated per other Uncommon joker (OtherJoker pass) in
      combat physics; base ``x_mult_val`` stays neutral (``1.0``) before edition.
    - ``j_acrobat``: active only in ``selecting_hand`` with ``hands_left <= 1``.
    """
    if not is_joker:
        return (0.0, 0.0, 0.0, False, 0.0)
    ab = ability if isinstance(ability, Mapping) else {}
    chips_val = _to_float(ab.get("t_chips"), 0.0)
    mult_val = _to_float(ab.get("mult"), 0.0) + _to_float(ab.get("t_mult"), 0.0)
    if clamp_nonneg:
        chips_val = max(0.0, chips_val)
        mult_val = max(0.0, mult_val)
    x_mult_val = max(1.0, _to_float(ab.get("x_mult"), 1.0 if clamp_nonneg else 0.0))
    caino_raw = ab.get("caino_xmult")
    if caino_raw is not None and not isinstance(caino_raw, bool):
        x_mult_val = max(x_mult_val, _to_float(caino_raw, 0.0))
    extra = ab.get("extra")
    if isinstance(extra, Mapping):
        if key == "j_half":
            pass
        elif key == "j_mystic_summit":
            if mystic_summit_extra is not None:
                d_remaining, summit_mult = mystic_summit_extra(extra)
                if (
                    discards_left is not None
                    and max(0, _to_int(discards_left, 0)) == int(d_remaining)
                ):
                    mult_val += summit_mult
        elif key in ("j_blue_joker", "j_odd_todd", "j_baseball"):
            pass
        else:
            extra_chips = _to_float(extra.get("chips"), 0.0)
            extra_mult = _to_float(extra.get("mult"), 0.0)
            chips_val += max(0.0, extra_chips) if clamp_nonneg else extra_chips
            mult_val += max(0.0, extra_mult) if clamp_nonneg else extra_mult
            for extra_key in ("x_mult", "Xmult", "xmult"):
                if extra_key in extra and extra.get(extra_key) is not None:
                    xm_val = _to_float(extra.get(extra_key), 0.0)
                    if xm_val > 1.0:
                        x_mult_val = max(x_mult_val, xm_val)
    if (
        key == "j_blue_joker"
        and deck_remaining is not None
        and blue_joker_chips_per_card is not None
    ):
        chips_val += blue_joker_chips_per_card(extra) * float(
            max(0, _to_int(deck_remaining, 0))
        )
    if key == "j_baseball":
        x_mult_val = 1.0
    elif key == "j_acrobat":
        acrobat_active = (
            _to_str(phase, "") == "selecting_hand"
            and hands_left is not None
            and max(0, _to_int(hands_left, 0)) <= 1
        )
        x_mult_val = 3.0 if acrobat_active else 1.0
    ed_chips, ed_mult, ed_x = edition_arithmetic_bonus(edition, edition_table)
    chips_val += ed_chips
    mult_val += ed_mult
    if clamp_nonneg:
        chips_val = max(0.0, chips_val)
        mult_val = max(0.0, mult_val)
    if ed_x > 1.0:
        x_mult_val *= ed_x
    is_scaling = key in scaling_keys
    scaling_counter = 0.0
    if is_scaling:
        if caino_raw is not None and not isinstance(caino_raw, bool):
            scaling_counter = _to_float(caino_raw, 0.0)
        elif _to_float(ab.get("x_mult"), 0.0) > 1.0:
            scaling_counter = _to_float(ab.get("x_mult"), 0.0)
        elif _to_float(ab.get("mult"), 0.0) > 0.0:
            scaling_counter = _to_float(ab.get("mult"), 0.0)
        elif _to_float(ab.get("t_chips"), 0.0) > 0.0:
            scaling_counter = _to_float(ab.get("t_chips"), 0.0)
        elif isinstance(extra, Mapping):
            for extra_key in ("chips", "mult", "x_mult", "Xmult", "dollars"):
                if extra.get(extra_key) is not None:
                    scaling_counter = _to_float(extra.get(extra_key), 0.0)
                    break
        elif isinstance(extra, (int, float)) and not isinstance(extra, bool):
            scaling_counter = _to_float(extra, 0.0)
        if clamp_nonneg:
            scaling_counter = max(0.0, scaling_counter)
    return (chips_val, mult_val, x_mult_val, is_scaling, scaling_counter)


def playing_card_base_chips(
    *,
    rank: str | None = None,
    enhancement: str | None = None,
    bonus: float = 0.0,
    perma_bonus: float = 0.0,
    explicit_chips: Any = None,
    has_explicit: bool = False,
    use_enhancement_defaults: bool = False,
    rank_nominal_chips: Mapping[str, float] | None = None,
) -> float:
    """Compute a playing card's canonical ``base_chips`` value."""
    if has_explicit:
        return _to_float(explicit_chips, 0.0)
    ranks = rank_nominal_chips if rank_nominal_chips is not None else {}
    if use_enhancement_defaults:
        if enhancement == "m_stone":
            return 50.0
        nominal = float(ranks.get(rank or "", 0.0))
        if enhancement == "m_bonus":
            nominal += 30.0
        return nominal
    bonus_f = _to_float(bonus, 0.0)
    perma_f = _to_float(perma_bonus, 0.0)
    if enhancement == "m_stone":
        return bonus_f + perma_f
    return float(ranks.get(_to_str(rank, ""), 0.0)) + bonus_f + perma_f


def orbital_hand_public(
    raw_value: Any,
    tag_key: str | None,
    *,
    strip_whitespace: bool = True,
) -> str | None:
    """Public-State-Only rule: expose ``orbital_hand`` only for ``tag_orbital``."""
    if tag_key != "tag_orbital":
        return None
    raw = raw_value
    if isinstance(raw, Mapping):
        raw = raw.get("name") or raw.get("key")
    if raw is None:
        return None
    text = _to_str(raw)
    if strip_whitespace:
        text = text.strip()
    return text or None


def consumable_usable(
    item: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    phase: str,
    *,
    raw_card: Mapping[str, Any] | None = None,
    pack_kind: str | None = None,
    for_pack: bool = False,
    check_use: bool = True,
    in_consumables: bool = True,
    always_usable: Collection[str] = (),
    target_less_hand: Collection[str] = (),
    joker_editionless_fn: Callable[[Sequence[Any]], bool] = lambda _j: False,
    card_target_requirement_fn: Callable[..., Any] = lambda _c, **_kw: None,
    has_valid_target_fn: Callable[..., bool] = lambda _s, _c, **_kw: False,
) -> bool:
    """Core public consumable usability legality shared across live adapters.

    When ``pack_kind`` is provided (string, including ``""``), hand-targeted
    pack consumables are additionally restricted to ``Arcana``/``Spectral``/
    ``Celestial`` packs (PlayerView contract).  When ``pack_kind`` is ``None``,
    any ``pack_opening`` pack may evaluate hand targets (BalatroBot contract).
    """
    if (
        item.get("debuffed") is True
        or item.get("usable") is False
        or item.get("can_use") is False
    ):
        return False
    if isinstance(raw_card, Mapping):
        if _to_bool(raw_card.get("debuff"), False):
            return False
        if raw_card.get("key") is None and raw_card.get("face_down") is True:
            return False
        raw_state = raw_card.get("state")
        raw_fsd = raw_card.get("fsd")
        if isinstance(raw_state, Mapping) and (
            raw_state.get("debuff") is True or raw_state.get("debuffed") is True
        ):
            return False
        if raw_card.get("usable") is False or raw_card.get("can_use") is False:
            return False
        if isinstance(raw_fsd, Mapping) and (
            raw_fsd.get("usable") is False or raw_fsd.get("can_use") is False
        ):
            return False
    key = _to_str(item.get("key"), "")
    if not key or key == "hidden":
        return False
    jokers = list(snapshot.get("jokers") or [])
    consumables = list(snapshot.get("consumables") or [])
    joker_limit = max(0, _to_int(snapshot.get("joker_limit"), 5))
    consumable_limit = max(0, _to_int(snapshot.get("consumable_limit"), 2))
    consumable_room = len(consumables) < consumable_limit or in_consumables
    pack_allows_hand_targets = (
        True if pack_kind is None else (pack_kind in PACK_KINDS_ALLOWING_HAND_TARGETS)
    )
    if for_pack:
        if phase != "pack_opening":
            return False
    elif phase not in ("selecting_hand", "shop"):
        return False
    if key in always_usable:
        return True
    if key == "c_wheel_of_fortune":
        return bool(joker_editionless_fn(jokers))
    if key == "c_ankh":
        if not jokers or joker_limit <= 1:
            return False
        if check_use and len(jokers) >= joker_limit:
            return False
        return True
    if key == "c_aura":
        # balatrobot `use` never highlights a target for Aura (its config has no
        # `max_highlighted`); only pack selection special-cases Aura.
        if not for_pack:
            return False
        if phase != "pack_opening" or not pack_allows_hand_targets:
            return False
        return bool(has_valid_target_fn(snapshot, item, for_pack=True))
    if key in ("c_ectoplasm", "c_hex"):
        return bool(joker_editionless_fn(jokers))
    if key in ("c_emperor", "c_high_priestess"):
        return consumable_room
    if key == "c_fool":
        last_tp = _to_str(snapshot.get("last_tarot_planet"), "")
        return consumable_room and bool(last_tp) and last_tp != "c_fool"
    if key in ("c_judgement", "c_soul", "c_wraith"):
        return len(jokers) < joker_limit
    if card_target_requirement_fn(item, for_pack=for_pack) is not None:
        if phase == "selecting_hand":
            pass
        elif for_pack:
            if phase != "pack_opening" or not pack_allows_hand_targets:
                return False
        elif phase == "pack_opening":
            if not pack_allows_hand_targets:
                return False
        else:
            return False
        return bool(has_valid_target_fn(snapshot, item, for_pack=for_pack))
    if key in target_less_hand:
        if phase == "selecting_hand":
            pass
        elif phase == "pack_opening" and pack_allows_hand_targets:
            pass
        else:
            return False
        return len(list(snapshot.get("hand") or [])) > 1
    return False


def shop_buy_and_use_masks(
    *,
    phase: str,
    shop_items: Sequence[Mapping[str, Any]],
    raw_shop_items: Sequence[Any] = (),
    joker_count: int,
    joker_limit: int,
    consumable_count: int,
    consumable_limit: int,
    spendable: int,
    consumable_usable_fn: Callable[[Mapping[str, Any], Mapping[str, Any] | None], bool],
    free_cost_always_ok: bool = True,
    allow_unknown_set: bool = False,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Compute ``(buyable_shop_indices, buy_and_use_choices)`` for the shop."""
    buyable_shop_indices: list[int] = []
    buy_and_use_choices: list[dict[str, Any]] = []
    if phase != "shop":
        return buyable_shop_indices, buy_and_use_choices
    for pos, item in enumerate(shop_items):
        cost = _to_int(item.get("cost"), 0)
        if not ((free_cost_always_ok and cost <= 0) or cost <= spendable):
            continue
        set_name = _to_str(item.get("set"), "")
        if set_name == "Joker":
            # balatrobot buy.lua has no Negative full-slot exception.
            fits = joker_count < joker_limit
        elif set_name in CONSUMABLE_SETS:
            fits = consumable_count < consumable_limit
        elif set_name in ("Voucher", "Enhanced", "Default"):
            fits = True
        else:
            fits = allow_unknown_set
        if not fits:
            continue
        idx = int(item["index"])
        buyable_shop_indices.append(idx)
        if set_name in CONSUMABLE_SETS:
            raw_card = raw_shop_items[pos] if pos < len(raw_shop_items) else None
            raw_map = raw_card if isinstance(raw_card, Mapping) else None
            if consumable_usable_fn(item, raw_map):
                buy_and_use_choices.append({"index": idx, "targets": None})
    return buyable_shop_indices, buy_and_use_choices


def voucher_and_booster_masks(
    *,
    phase: str,
    shop_vouchers: Sequence[Mapping[str, Any]],
    shop_boosters: Sequence[Mapping[str, Any]],
    spendable: int,
    shop_only: bool = True,
    free_booster_always_ok: bool = False,
) -> tuple[list[int], list[int]]:
    """Compute ``(redeemable_voucher_indices, openable_booster_indices)``."""
    if shop_only and phase != "shop":
        return [], []
    redeemable_voucher_indices = [
        int(item["index"])
        for item in shop_vouchers
        if _to_int(item.get("cost"), 0) <= spendable
    ]
    openable_booster_indices = [
        int(item["index"])
        for item in shop_boosters
        if (
            (free_booster_always_ok and _to_int(item.get("cost"), 0) <= 0)
            or _to_int(item.get("cost"), 0) <= spendable
        )
    ]
    return redeemable_voucher_indices, openable_booster_indices


def sellable_masks(
    *,
    phase: str,
    jokers: Sequence[Mapping[str, Any]],
    consumables: Sequence[Mapping[str, Any]],
    raw_jokers: Sequence[Any] = (),
    raw_consumables: Sequence[Any] = (),
    respect_raw_sellable: bool = False,
) -> tuple[list[int], list[int]]:
    """Compute ``(sellable_joker_indices, sellable_consumable_indices)``."""
    if phase not in ("selecting_hand", "shop"):
        return [], []
    sellable_joker_indices: list[int] = []
    for pos, joker in enumerate(jokers):
        raw = raw_jokers[pos] if pos < len(raw_jokers) else None
        if respect_raw_sellable and isinstance(raw, Mapping) and "sellable" in raw:
            sellable = _to_bool(raw.get("sellable"), False)
        else:
            sellable = not joker.get("eternal")
        if sellable:
            sellable_joker_indices.append(int(joker["index"]))
    sellable_consumable_indices: list[int] = []
    for pos, cons in enumerate(consumables):
        raw = raw_consumables[pos] if pos < len(raw_consumables) else None
        if respect_raw_sellable and isinstance(raw, Mapping) and "sellable" in raw:
            sellable = _to_bool(raw.get("sellable"), False)
        else:
            sellable = True
        if sellable:
            sellable_consumable_indices.append(int(cons["index"]))
    return sellable_joker_indices, sellable_consumable_indices


def pickable_pack_masks(
    *,
    phase: str,
    pack_cards: Sequence[Mapping[str, Any]],
    raw_pack_cards: Sequence[Any] = (),
    joker_count: int,
    joker_limit: int,
    consumable_usable_fn: Callable[[Mapping[str, Any], Mapping[str, Any] | None], bool],
    pack_choices_left: int = 1,
    require_choices_left: bool = True,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Compute ``(pickable_pack_indices, pickable_pack_choices)``."""
    pickable_pack_indices: list[int] = []
    pickable_pack_choices: list[dict[str, Any]] = []
    if phase != "pack_opening" or not pack_cards:
        return pickable_pack_indices, pickable_pack_choices
    if require_choices_left and pack_choices_left <= 0:
        return pickable_pack_indices, pickable_pack_choices
    for pos, card in enumerate(pack_cards):
        set_name = _to_str(card.get("set"), "")
        if set_name in CONSUMABLE_SETS:
            raw_card = raw_pack_cards[pos] if pos < len(raw_pack_cards) else None
            raw_map = raw_card if isinstance(raw_card, Mapping) else None
            if not consumable_usable_fn(card, raw_map):
                continue
        elif set_name == "Joker":
            # balatrobot pack.lua refuses any Joker pick at full slots.
            if joker_count >= joker_limit:
                continue
        idx = int(card["index"])
        pickable_pack_indices.append(idx)
        pickable_pack_choices.append({"index": idx, "targets": None})
    return pickable_pack_indices, pickable_pack_choices


def can_reroll_boss_public(
    *,
    phase: str,
    dollars: int,
    bankrupt_at: int,
    used_vouchers: Iterable[str],
    boss_rerolled: bool,
) -> bool:
    """Mirror Rust ``pointer.rs`` / ``legal.rs`` canonical RerollBoss condition.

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


def pack_skip_legal(
    snapshot: Mapping[str, Any] | None,
    *,
    pack_kind: str = "",
) -> bool:
    """Mirror Rust ``can_skip_booster`` and PlayerView pack-kind skip rules.

    A pack with no materialized cards cannot be skipped.  Arcana/Spectral packs also
    require a dealt hand (or a hand limit of zero); Celestial/Standard/Buffoon packs
    can be skipped while the hand is empty.  When the raw view lacks a pack kind,
    infer it from the pack card's public set (Tarot/Spectral need a hand).
    """
    if not isinstance(snapshot, Mapping):
        return False
    pack_cards = snapshot_pack_cards(snapshot)
    if not pack_cards:
        return False
    hand = list(snapshot.get("hand") or [])
    hand_limit = max(0, _to_int(snapshot.get("hand_size"), 8))
    if str(pack_kind).strip():
        normalized_kind = normalize_key(pack_kind)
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


def joker_swap_count(pinned: Sequence[bool]) -> int:
    """Count legal adjacent joker swaps (Left + Right), skipping pinned pairs."""
    n = len(pinned)
    if n < 2:
        return 0
    count = 0
    for i in range(1, n):
        if not pinned[i] and not pinned[i - 1]:
            count += 1
    for i in range(n - 1):
        if not pinned[i] and not pinned[i + 1]:
            count += 1
    return count


def phase_scalar_flags(
    *,
    phase: str,
    blind_on_deck: Any,
    hand_len: int,
    hands_left: int,
    discards_left: int,
    dollars: int,
    bankrupt_at: int,
    used_vouchers: Iterable[str],
    boss_rerolled: bool,
    free_rerolls: int,
    reroll_cost: int,
    snapshot: Mapping[str, Any],
    pack_kind: str = "",
    has_pack_cards: bool = False,
    round_eval_ready: bool | None = None,
    free_reroll_always_ok: bool = False,
    reroll_boss_rpc_supported: bool = REROLL_BOSS_RPC_SUPPORTED,
) -> dict[str, bool]:
    """Compute canonical phase-gated scalar action-mask booleans."""
    spendable = int(dollars) - int(bankrupt_at)
    can_select_blind = phase == "blind_select"
    can_skip_blind = phase == "blind_select" and blind_on_deck != "Boss"
    can_reroll_boss = can_reroll_boss_public(
        phase=phase,
        dollars=dollars,
        bankrupt_at=bankrupt_at,
        used_vouchers=used_vouchers,
        boss_rerolled=boss_rerolled,
    ) and bool(reroll_boss_rpc_supported)
    can_play_hand = phase == "selecting_hand" and hand_len > 0 and hands_left > 0
    can_discard = phase == "selecting_hand" and hand_len > 0 and discards_left > 0
    can_cash_out = phase == "round_eval"
    if can_cash_out and round_eval_ready is not None:
        can_cash_out = bool(round_eval_ready)
    can_reroll = phase == "shop" and (
        free_rerolls > 0
        or (free_reroll_always_ok and reroll_cost <= 0)
        or reroll_cost <= spendable
    )
    can_next_round = phase == "shop"
    can_skip_pack = (
        phase == "pack_opening"
        and bool(has_pack_cards)
        and pack_skip_legal(snapshot, pack_kind=pack_kind)
    )
    return {
        "can_select_blind": can_select_blind,
        "can_skip_blind": can_skip_blind,
        "can_reroll_boss": can_reroll_boss,
        "can_play_hand": can_play_hand,
        "can_discard": can_discard,
        "can_cash_out": can_cash_out,
        "can_reroll": can_reroll,
        "can_next_round": can_next_round,
        "can_skip_pack": can_skip_pack,
    }


def count_legal_actions(
    *,
    phase: str,
    hand_len: int,
    flags: Mapping[str, bool],
    buyable_shop_indices: Sequence[Any],
    buy_and_use_choices: Sequence[Any],
    redeemable_voucher_indices: Sequence[Any],
    openable_booster_indices: Sequence[Any],
    pickable_pack_indices: Sequence[Any],
    sellable_joker_indices: Sequence[Any],
    sellable_consumable_indices: Sequence[Any],
    usable_consumable_choices: Sequence[Any],
    joker_swaps: int = 0,
    include_pack_hand_swaps: bool = False,
) -> int:
    """Tally canonical ``legal_action_count`` across scalar flags, indices, and swaps."""
    legal_count = 0
    for key in (
        "can_select_blind",
        "can_skip_blind",
        "can_reroll_boss",
        "can_play_hand",
        "can_discard",
        "can_cash_out",
        "can_reroll",
        "can_next_round",
        "can_skip_pack",
    ):
        if flags.get(key):
            legal_count += 1
    if phase == "selecting_hand" and hand_len > 1:
        legal_count += 2  # SortHand(Desc), SortHand(SuitDesc)
        legal_count += 2 * (hand_len - 1)  # SwapHandLeft/Right
    elif include_pack_hand_swaps and phase == "pack_opening" and hand_len > 1:
        legal_count += 2 * (hand_len - 1)
    legal_count += len(buyable_shop_indices)
    legal_count += len(buy_and_use_choices)
    legal_count += len(redeemable_voucher_indices)
    legal_count += len(openable_booster_indices)
    legal_count += len(pickable_pack_indices)
    legal_count += len(sellable_joker_indices)
    legal_count += len(sellable_consumable_indices)
    legal_count += len(usable_consumable_choices)
    # balatrobot `rearrange` (joker swaps) requires SELECTING_HAND/SHOP/BOOSTER.
    if phase in ("selecting_hand", "shop", "pack_opening"):
        legal_count += max(0, int(joker_swaps))
    return legal_count
