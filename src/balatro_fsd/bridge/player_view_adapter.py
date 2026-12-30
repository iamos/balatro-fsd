"""Convert public ``jackdaw.player_view/1`` documents to canonical repo state.

The exporter in ``mods/BalatroFSD_Exporter`` emits the same public PlayerView
document as jackdaw's ``player_view.rs``.  This module adapts that document to
the repo's canonical ``StateSnapshot`` + ``ActionMask`` JSON schema
(``src/balatro_fsd/schema.py`` / ``crates/balatro-core/src/schema.rs``) using
only public PlayerView fields.  No seed, RNG state, sort id, draw order or
unrevealed shop/pack content is consulted.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from balatro_fsd.bridge.player_view_centers import CENTER_KEY_TO_NAME, CENTER_KEY_TO_SET
from balatro_fsd.bridge.protocol import (
    PLAYER_VIEW_FORMAT,
    PLAYER_VIEW_PHASES,
    as_list as _as_list,
    as_mapping as _as_mapping,
    to_bool as _to_bool,
    to_float as _to_float,
    to_int as _to_int,
    to_str as _to_str,
)
from balatro_fsd.card_targets import card_target_requirement, has_valid_target_selection
from balatro_fsd.schema import SCHEMA_VERSION
from balatro_fsd.strategy.physics_formulas import (
    ALWAYS_USABLE_CONSUMABLES,
    EDITION_ARITHMETIC_BONUS,
    EDITION_ORDER,
    ENHANCEMENT_ORDER,
    IS_SCALING_JOKER_KEYS,
    PLANET_CONSUMABLES,
    POKER_HAND_NAMES,
    RANK_NOMINAL_CHIPS,
    SEAL_ORDER,
    TARGET_LESS_HAND_CONSUMABLES,
    blue_joker_chips_per_card as _blue_joker_chips_per_card,
    joker_editionless as _joker_editionless,
    mystic_summit_extra as _mystic_summit_extra,
)
from balatro_fsd.util.json_safe import json_safe_public as _public_json_value

# Mirrored from balatrobot_adapter.py so standalone PlayerView translation does
# not import the 5.2k-line RPC/StateTranslator adapter (kept in lockstep by
# test_standalone_s2_boundaries.py until shared bridge/public_rules.py lands).
REROLL_BOSS_RPC_SUPPORTED: bool = False


def _normalize_key(value: Any) -> str:
    return (
        re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
        if value is not None
        else ""
    )


def _snapshot_pack_cards(snapshot: Mapping[str, Any] | None) -> list[Any]:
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


def can_reroll_boss_public(
    *,
    phase: str,
    dollars: int,
    bankrupt_at: int,
    used_vouchers: Iterable[str],
    boss_rerolled: bool,
) -> bool:
    """Mirror Rust ``pointer.rs`` / ``legal.rs`` canonical RerollBoss condition."""
    if str(phase) != "blind_select":
        return False
    if int(dollars) - int(bankrupt_at) - 10 < 0:
        return False
    vouchers = {str(v) for v in used_vouchers}
    if "v_retcon" in vouchers:
        return True
    return "v_directors_cut" in vouchers and not bool(boss_rerolled)


def pack_skip_legal(
    snapshot: Mapping[str, Any] | None,
    *,
    pack_kind: str = "",
) -> bool:
    """Mirror Rust ``can_skip_booster`` and PlayerView pack-kind skip rules."""
    if not isinstance(snapshot, Mapping):
        return False
    pack_cards = _snapshot_pack_cards(snapshot)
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


TOP_LEVEL_KEYS = (
    "format",
    "phase",
    "run",
    "game",
    "current_round",
    "blind",
    "blinds",
    "hands",
    "vouchers",
    "tags",
    "consumable_usage",
    "hand",
    "play",
    "jokers",
    "consumables",
    "shop",
    "pack",
    "deck",
    "deck_size",
    "discard_size",
    "last_score",
    "last_play",
)
RUN_KEYS = ("back", "stake", "challenge", "win_ante", "won")
GAME_KEYS = (
    "ante",
    "round",
    "dollars",
    "chips",
    "skips",
    "hands_played",
    "unused_discards",
    "hand_size",
    "joker_slots",
    "consumable_slots",
    "interest_cap",
    "interest_amount",
    "discount_percent",
    "inflation",
    "rental_rate",
    "bankrupt_at",
    "probabilities_normal",
    "last_tarot_planet",
    "last_hand_played",
    "most_played_hand",
    "blind_on_deck",
    "boss_rerolled",
)
CURRENT_ROUND_KEYS = (
    "hands_left",
    "discards_left",
    "hands_played",
    "discards_used",
    "reroll_cost",
    "free_rerolls",
    "cash_out",
)
BLIND_KEYS = (
    "key",
    "name",
    "chips",
    "mult",
    "dollars",
    "boss",
    "disabled",
    "eye_hands",
    "mouth_hand",
)
BLINDS_SLOT_KEYS = ("key", "state", "chips", "tag", "orbital_hand")
HANDS_ROW_KEYS = ("level", "chips", "mult", "played", "played_this_round", "visible")
CARD_KEYS = (
    "id",
    "face_down",
    "key",
    "front",
    "suit",
    "rank",
    "edition",
    "seal",
    "debuff",
    "cost",
    "sell_cost",
    "stickers",
    "ability",
    "shape",
    "sellable",
    "shaking",
    "forced",
)
STICKER_KEYS = ("eternal", "perishable", "perish_tally", "rental", "pinned")
ABILITY_REQUIRED_KEYS = (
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
_ABILITY_NUMERIC_FIELDS: tuple[str, ...] = tuple(
    key for key in ABILITY_REQUIRED_KEYS if key not in ("extra", "forced_selection")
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
DECK_ENTRY_KEYS = (
    "key",
    "front",
    "suit",
    "rank",
    "edition",
    "seal",
    "perma_bonus",
    "remaining",
)
SHOP_KEYS = ("jokers", "vouchers", "boosters")
PACK_KEYS = ("kind", "choices_remaining", "cards")
LAST_SCORE_KEYS = ("hand_type", "chips", "mult", "total", "dollars", "debuffed")
LAST_PLAY_KEYS = ("hand", "level", "played", "scoring", "events")
# Public-only exporter readiness side-channel keys (fsd_meta).  Only these
# documented readiness/pacing fields are propagated; hidden/unknown keys are
# dropped.
FSD_META_KEYS = (
    "state_epoch",
    "phase_ready",
    "anim_idle",
    "state_fingerprint",
    "board_fingerprint",
    "ui_fingerprint",
    "frame_id",
    "pacing_mode_override",
    "state_complete",
    "controller_locked",
    "blind_on_deck",
    "blind_status_on_deck",
    "skips_count",
    "pack_open",
    "tag_transition_pending",
    "blind_select_ready",
    "queues_base_len",
    "queues_main_len",
    "queues_other_len",
    "queues_pending_n",
    "queue_summary",
    "pack_cards_n",
    "shop_jokers_n",
    "shop_vouchers_n",
    "shop_booster_n",
    "hand_cards_n",
    "joker_cards_n",
    "round_eval_ready",
    "terminal_state",
    "inactive_phase",
    "run_generation",
    "run_start_kind",
    "run_digest",
    "run_public_id",
    "overlay_open",
    "overlay_kind",
    "settings_paused",
    "endless",
    "win_screen",
)
_RUN_START_KINDS = frozenset({"new", "continue", "unknown"})
_OVERLAY_KINDS = frozenset(
    {"none", "overlay", "options", "run_info", "deck_view", "pause", "other"}
)
_BOOL_FSD_META_KEYS = frozenset(
    {"overlay_open", "settings_paused", "endless", "win_screen"}
)
_QUEUE_SUMMARY_KEYS = ("base", "main", "other", "pending_blocking")


def extract_fsd_meta(view: Any) -> dict[str, Any] | None:
    """Return a sanitized public-only ``fsd_meta`` mapping from a PlayerView.

    Missing or malformed side-channels return ``None`` so balatrobot-only and
    legacy exporter views remain backward compatible.  Only documented public
    scalar fields (and the bounded ``queue_summary`` counts dict) are copied;
    other nested/unknown keys are never propagated.
    """
    if not isinstance(view, Mapping):
        return None
    raw = view.get("fsd_meta")
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in FSD_META_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key == "queue_summary":
            if isinstance(value, Mapping):
                qsum: dict[str, int] = {}
                for qkey in _QUEUE_SUMMARY_KEYS:
                    qval = value.get(qkey)
                    if (
                        isinstance(qval, (int, float))
                        and not isinstance(qval, bool)
                        and math.isfinite(float(qval))
                    ):
                        qsum[qkey] = int(qval)
                out[key] = qsum
            continue
        if key == "run_generation":
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                if value >= 0:
                    out[key] = int(value)
            elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
                iv = int(value)
                if iv >= 0:
                    out[key] = iv
            continue
        if key == "run_start_kind":
            out[key] = value if isinstance(value, str) and value in _RUN_START_KINDS else "unknown"
            continue
        if key == "overlay_kind":
            out[key] = value if isinstance(value, str) and value in _OVERLAY_KINDS else "other"
            continue
        if key in ("run_digest", "run_public_id"):
            if isinstance(value, str) and value and all(
                ch in "0123456789abcdefABCDEF" for ch in value
            ):
                out[key] = value
            continue
        if key in _BOOL_FSD_META_KEYS:
            if isinstance(value, bool):
                out[key] = value
            continue
        if value is None:
            out[key] = None
        elif isinstance(value, bool):
            out[key] = value
        elif isinstance(value, str):
            out[key] = value
        elif isinstance(value, (int, float)):
            numeric = float(value)
            if math.isfinite(numeric):
                out[key] = value
    return out


def sanitize_public_player_view(view: Any) -> dict[str, Any]:
    """Return only documented top-level public PlayerView keys (drop side-channels)."""
    if not isinstance(view, Mapping):
        raise ValueError("PlayerView must be an object")
    return {key: view[key] for key in TOP_LEVEL_KEYS if key in view}

ENHANCEMENT_KEYS = frozenset(ENHANCEMENT_ORDER)
EDITION_KEYS = frozenset(EDITION_ORDER)
SEAL_KEYS = frozenset(SEAL_ORDER)
CONSUMABLE_SETS = frozenset({"Tarot", "Planet", "Spectral"})
PLAYING_SETS = frozenset({"Default", "Enhanced"})
PLANET_KEYS = PLANET_CONSUMABLES


class PlayerViewTranslationError(ValueError):
    """Raised when a PlayerView document is incomplete or malformed."""

    def __init__(self, message: str, *, issues: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.issues = list(issues or [])

    @property
    def missing_fields(self) -> list[str]:
        return [
            str(issue.get("path", ""))
            for issue in self.issues
            if issue.get("kind") == "missing"
        ]


def _round_i64(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if not math.isfinite(out) or abs(out) > 1.0e15:
        return int(default)
    if out >= 0:
        return int(math.floor(out + 0.5))
    return int(math.ceil(out - 0.5))


def _validate_card(card: Any, path: str, issues: list[dict[str, Any]]) -> None:
    if not isinstance(card, Mapping):
        issues.append({"path": path, "kind": "invalid", "message": "expected object"})
        return
    for key in CARD_KEYS:
        if key not in card:
            issues.append(
                {
                    "path": f"{path}.{key}",
                    "kind": "missing",
                    "message": f"missing field {path}.{key}",
                }
            )
    if "face_down" in card and not isinstance(card.get("face_down"), bool):
        issues.append(
            {
                "path": f"{path}.face_down",
                "kind": "invalid",
                "message": "face_down must be boolean",
            }
        )
    hidden = bool(card.get("face_down")) and card.get("key") is None
    if hidden:
        return
    stickers = card.get("stickers")
    if isinstance(stickers, Mapping):
        for key in STICKER_KEYS:
            if key not in stickers:
                issues.append(
                    {
                        "path": f"{path}.stickers.{key}",
                        "kind": "missing",
                        "message": f"missing field {path}.stickers.{key}",
                    }
                )
    elif "stickers" in card and stickers is not None:
        issues.append(
            {
                "path": f"{path}.stickers",
                "kind": "invalid",
                "message": "stickers must be object or null",
            }
        )
    ability = card.get("ability")
    if isinstance(ability, Mapping):
        for key in ABILITY_REQUIRED_KEYS:
            if key not in ability:
                issues.append(
                    {
                        "path": f"{path}.ability.{key}",
                        "kind": "missing",
                        "message": f"missing field {path}.ability.{key}",
                    }
                )
    elif "ability" in card and ability is not None:
        issues.append(
            {
                "path": f"{path}.ability",
                "kind": "invalid",
                "message": "ability must be object or null",
            }
        )


def validate_player_view(view: Any) -> list[dict[str, Any]]:
    """Return missing/invalid field issues for a PlayerView document."""
    issues: list[dict[str, Any]] = []

    def missing(path: str) -> None:
        issues.append(
            {"path": path, "kind": "missing", "message": f"missing field {path}"}
        )

    def invalid(path: str, message: str) -> None:
        issues.append({"path": path, "kind": "invalid", "message": message})

    if not isinstance(view, Mapping):
        invalid("$", f"PlayerView must be an object, got {type(view).__name__}")
        return issues
    if view.get("format") != PLAYER_VIEW_FORMAT:
        invalid(
            "format",
            f"expected format {PLAYER_VIEW_FORMAT!r}, got {view.get('format')!r}",
        )
    if view.get("phase") not in PLAYER_VIEW_PHASES:
        invalid("phase", f"unsupported phase {view.get('phase')!r}")
    for key in TOP_LEVEL_KEYS:
        if key not in view:
            missing(key)

    run = view.get("run")
    if isinstance(run, Mapping):
        for key in RUN_KEYS:
            if key not in run:
                missing(f"run.{key}")
    elif "run" in view:
        invalid("run", "run must be object")

    game = view.get("game")
    if isinstance(game, Mapping):
        for key in GAME_KEYS:
            if key not in game:
                missing(f"game.{key}")
    elif "game" in view:
        invalid("game", "game must be object")

    current_round = view.get("current_round")
    if isinstance(current_round, Mapping):
        for key in CURRENT_ROUND_KEYS:
            if key not in current_round:
                missing(f"current_round.{key}")
        for key in ("idol_card", "mail_card", "ancient_card", "castle_card"):
            if key in current_round and not isinstance(current_round.get(key), Mapping):
                invalid(f"current_round.{key}", f"{key} must be object")
    elif "current_round" in view:
        invalid("current_round", "current_round must be object")

    blind = view.get("blind")
    if isinstance(blind, Mapping):
        for key in BLIND_KEYS:
            if key not in blind:
                missing(f"blind.{key}")
    elif "blind" in view and blind is not None:
        invalid("blind", "blind must be object or null")

    blinds = view.get("blinds")
    if isinstance(blinds, Mapping):
        for slot in ("Small", "Big", "Boss"):
            entry = blinds.get(slot)
            if not isinstance(entry, Mapping):
                missing(f"blinds.{slot}")
                continue
            for key in BLINDS_SLOT_KEYS:
                if key not in entry:
                    missing(f"blinds.{slot}.{key}")
    elif "blinds" in view:
        invalid("blinds", "blinds must be object")

    hands = view.get("hands")
    if isinstance(hands, Mapping):
        for name in POKER_HAND_NAMES:
            row = hands.get(name)
            if not isinstance(row, Mapping):
                missing(f"hands.{name}")
                continue
            for key in HANDS_ROW_KEYS:
                if key not in row:
                    missing(f"hands.{name}.{key}")
    elif "hands" in view:
        invalid("hands", "hands must be object")

    for key in ("vouchers", "tags", "hand", "play", "jokers", "consumables", "deck"):
        if key in view and not isinstance(view.get(key), (list, tuple)):
            invalid(key, f"{key} must be array")

    consumable_usage = view.get("consumable_usage")
    if "consumable_usage" in view and not isinstance(consumable_usage, Mapping):
        invalid("consumable_usage", "consumable_usage must be object")

    for area_key in ("hand", "play", "jokers", "consumables"):
        for i, card in enumerate(_as_list(view.get(area_key))):
            _validate_card(card, f"{area_key}[{i}]", issues)

    for i, entry in enumerate(_as_list(view.get("deck"))):
        path = f"deck[{i}]"
        if not isinstance(entry, Mapping):
            invalid(path, "deck entry must be object")
            continue
        for key in DECK_ENTRY_KEYS:
            if key not in entry:
                missing(f"{path}.{key}")

    shop = view.get("shop")
    if isinstance(shop, Mapping):
        for key in SHOP_KEYS:
            cards = shop.get(key)
            if not isinstance(cards, (list, tuple)):
                missing(f"shop.{key}")
                continue
            for i, card in enumerate(cards):
                _validate_card(card, f"shop.{key}[{i}]", issues)
    elif "shop" in view and shop is not None:
        invalid("shop", "shop must be object or null")

    pack = view.get("pack")
    if isinstance(pack, Mapping):
        for key in PACK_KEYS:
            if key not in pack:
                missing(f"pack.{key}")
        if isinstance(pack.get("cards"), (list, tuple)):
            for i, card in enumerate(pack["cards"]):
                _validate_card(card, f"pack.cards[{i}]", issues)
        elif "cards" in pack:
            invalid("pack.cards", "pack.cards must be array")
    elif "pack" in view and pack is not None:
        invalid("pack", "pack must be object or null")

    last_score = view.get("last_score")
    if isinstance(last_score, Mapping):
        for key in LAST_SCORE_KEYS:
            if key not in last_score:
                missing(f"last_score.{key}")
    elif "last_score" in view and last_score is not None:
        invalid("last_score", "last_score must be object or null")

    last_play = view.get("last_play")
    if isinstance(last_play, Mapping):
        for key in LAST_PLAY_KEYS:
            if key not in last_play:
                missing(f"last_play.{key}")
    elif "last_play" in view and last_play is not None:
        invalid("last_play", "last_play must be object or null")

    return issues


def _default_deck_summary() -> dict[str, Any]:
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


_JOKER_ABILITY_DEFAULTS: dict[str, Any] = {
    **{field: 0.0 for field in _ABILITY_NUMERIC_FIELDS},
    "extra": None,
    **{key: False for key in _ABILITY_BOOL_FIELDS},
    **{key: None for key in _ABILITY_OPTIONAL_NUMERIC_FIELDS},
    "to_do_poker_hand": None,
}

SNAPSHOT_DEFAULTS: dict[str, Any] = {
    "dollars": 0,
    "interest_cap": 25,
    "reroll_cost": 5,
    "joker_limit": 5,
    "consumable_limit": 2,
    "poker_hands": [],
    "deck_summary": None,
    "upcoming_boss_key": None,
    "blind_tags": [],
    "orbital_hand_small": None,
    "orbital_hand_big": None,
    "orbital_hand_boss": None,
    "used_vouchers": [],
    "free_rerolls": 0,
    "held_tags": [],
    "blind_on_deck": None,
    "pack_choices_left": 0,
    "last_tarot_planet": None,
    "round_hands_played": 0,
    "round_discards_used": 0,
    "round_cash_out": 0.0,
    "usage_tarot": 0,
    "usage_planet": 0,
    "usage_spectral": 0,
    "usage_all": 0,
    "round_played_hands": [],
    "most_played_hand": None,
    "round_idol_suit": None,
    "round_idol_rank": None,
    "round_mail_rank": None,
    "round_ancient_suit": None,
    "round_castle_suit": None,
    "skips": 0,
    "hands_played": 0,
    "unused_discards": 0,
    "hand_size": 8,
    "bankrupt_at": 0,
    "shop_free": False,
    "back": "",
    "no_blind_reward_small": False,
    "stake_scaling": 0.0,
    "enable_eternals_in_shop": False,
    "enable_perishables_in_shop": False,
    "enable_rentals_in_shop": False,
    "no_interest": False,
    "interest_amount": 1,
    "rental_rate": 3,
    "ante_scaling": 1.0,
    "money_per_hand": 1,
    "money_per_discard": 0,
    "spectral_rate": 0.0,
}
SHOP_ITEM_DEFAULTS: dict[str, Any] = {
    "edition": None,
    "chips_val": 0.0,
    "mult_val": 0.0,
    "x_mult_val": 0.0,
    "is_scaling": False,
    "scaling_counter": 0.0,
    "eternal": False,
    "perishable": False,
    "rental": False,
    "perish_tally": 0.0,
    "rank": None,
    "suit": None,
    "base_chips": 0.0,
    "is_playing_card": False,
    "enhancement": None,
    "seal": None,
    **_JOKER_ABILITY_DEFAULTS,
}
JOKER_DEFAULTS: dict[str, Any] = {
    "chips_val": 0.0,
    "mult_val": 0.0,
    "x_mult_val": 0.0,
    "is_scaling": False,
    "scaling_counter": 0.0,
    "perish_tally": 0.0,
    **_JOKER_ABILITY_DEFAULTS,
}
BLIND_DEFAULTS: dict[str, Any] = {
    "key": None,
    "mouth_hand": None,
    "eye_hands": [],
}
MASK_DEFAULTS: dict[str, Any] = {
    "can_reroll_boss": False,
    "sellable_consumable_indices": [],
    "buy_and_use_choices": [],
}


def normalize_snapshot_dict(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy a snapshot and fill serde-default fields missing from old fixtures."""
    data = copy.deepcopy(dict(snapshot))
    for key, default in SNAPSHOT_DEFAULTS.items():
        if key not in data:
            data[key] = copy.deepcopy(default)
    if data.get("deck_summary") is None:
        data["deck_summary"] = _default_deck_summary()
    elif isinstance(data["deck_summary"], Mapping):
        summary = _default_deck_summary()
        summary.update(copy.deepcopy(dict(data["deck_summary"])))
        data["deck_summary"] = summary
    for key in ("jokers",):
        if isinstance(data.get(key), list):
            for item in data[key]:
                if isinstance(item, Mapping):
                    for field, default in JOKER_DEFAULTS.items():
                        item.setdefault(field, copy.deepcopy(default))
    for key in ("shop_items", "shop_vouchers", "shop_boosters", "pack_cards"):
        if isinstance(data.get(key), list):
            for item in data[key]:
                if isinstance(item, Mapping):
                    for field, default in SHOP_ITEM_DEFAULTS.items():
                        item.setdefault(field, copy.deepcopy(default))
    if data.get("blind") is None:
        pass
    elif isinstance(data["blind"], Mapping):
        for field, default in BLIND_DEFAULTS.items():
            data["blind"].setdefault(field, copy.deepcopy(default))
    return data


def normalize_mask_dict(mask: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-copy an ActionMask and fill serde-default fields missing from old fixtures."""
    data = copy.deepcopy(dict(mask))
    for key, default in MASK_DEFAULTS.items():
        if key not in data:
            data[key] = copy.deepcopy(default)
    return data


def _enhancement_for_key(key: str) -> str | None:
    return key if key in ENHANCEMENT_KEYS else None


def _set_for_key(key: str) -> str:
    set_name = CENTER_KEY_TO_SET.get(key)
    if set_name is not None:
        return set_name
    if key.startswith("j_"):
        return "Joker"
    if key.startswith("p_"):
        return "Booster"
    if key.startswith("v_"):
        return "Voucher"
    if key.startswith("m_"):
        return "Enhanced"
    if key == "c_base":
        return "Default"
    if key.startswith("b_"):
        return "Back"
    if key.startswith("c_"):
        return "Tarot"
    return ""


def _center_name(key: str) -> str:
    if key == "hidden":
        return "Hidden Joker"
    return CENTER_KEY_TO_NAME.get(key, key)


def _sort_id(card: Mapping[str, Any], fallback: int) -> int:
    raw = card.get("id")
    if isinstance(raw, bool) or raw is None:
        return max(0, int(fallback))
    try:
        value = int(float(raw))
    except (TypeError, ValueError, OverflowError):
        return max(0, int(fallback))
    if not math.isfinite(float(raw)) or value < 0:
        return max(0, int(fallback))
    return value & 0xFFFFFFFF


def _ability_numbers(card: Mapping[str, Any]) -> tuple[float, float, float, float, float, float]:
    ability = _as_mapping(card.get("ability"))
    chips = _to_float(ability.get("t_chips"), 0.0)
    mult = _to_float(ability.get("mult"), 0.0) + _to_float(ability.get("t_mult"), 0.0)
    x_mult = max(1.0, _to_float(ability.get("x_mult"), 0.0))
    return (
        chips,
        mult,
        x_mult,
        _to_float(ability.get("perma_bonus"), 0.0),
        _to_float(ability.get("bonus"), 0.0),
        _to_float(ability.get("extra_value"), 0.0),
    )


_DECK_NAME_ALIASES: dict[str, str] = {
    "b_green": "b_green",
    "green deck": "b_green",
    "b_plasma": "b_plasma",
    "plasma deck": "b_plasma",
    "b_ghost": "b_ghost",
    "ghost deck": "b_ghost",
}


def _normalize_deck_key(raw: Any) -> str:
    """Normalize key/display-name variants of Green/Plasma/Ghost decks to ``b_*``."""
    if not isinstance(raw, str):
        return ""
    trimmed = raw.strip()
    if not trimmed:
        return ""
    collapsed = " ".join(trimmed.lower().split())
    return _DECK_NAME_ALIASES.get(collapsed, trimmed)


def _edition_arithmetic(card: Mapping[str, Any]) -> tuple[float, float, float]:
    edition = card.get("edition")
    if not isinstance(edition, str):
        return (0.0, 0.0, 1.0)
    return EDITION_ARITHMETIC_BONUS.get(edition.strip().lower(), (0.0, 0.0, 1.0))


def _joker_functional_stats(
    card: Mapping[str, Any],
    *,
    phase: Any = None,
    hands_left: Any = None,
    discards_left: Any = None,
    deck_remaining: Any = None,
) -> tuple[float, float, float, bool, float]:
    key = _to_str(card.get("key"), "")
    if _set_for_key(key) != "Joker":
        return (0.0, 0.0, 0.0, False, 0.0)
    ability = _as_mapping(card.get("ability"))
    chips_val = _to_float(ability.get("t_chips"), 0.0)
    mult_val = _to_float(ability.get("mult"), 0.0) + _to_float(ability.get("t_mult"), 0.0)
    x_mult_val = max(1.0, _to_float(ability.get("x_mult"), 0.0))
    if ability.get("caino_xmult") is not None:
        x_mult_val = max(x_mult_val, _to_float(ability.get("caino_xmult"), 0.0))
    extra = ability.get("extra")
    if isinstance(extra, Mapping):
        if key == "j_half":
            # Half Joker depends on the chosen PlayHand subset size; combat
            # scoring evaluates it per-subset from public extra/defaults.
            pass
        elif key == "j_mystic_summit":
            d_remaining, summit_mult = _mystic_summit_extra(extra)
            if (
                discards_left is not None
                and max(0, _to_int(discards_left, 0)) == int(d_remaining)
            ):
                mult_val += summit_mult
        elif key in ("j_blue_joker", "j_odd_todd", "j_baseball"):
            # Blue Joker is evaluated per remaining deck card below; Odd Todd is
            # per scored odd-rank card in combat_physics; Baseball Card is per
            # other Uncommon joker (OtherJoker pass) in combat_physics. Never
            # fold their extra into flat chips_val / x_mult_val (avoids double counting).
            pass
        else:
            chips_val += _to_float(extra.get("chips"), 0.0)
            mult_val += _to_float(extra.get("mult"), 0.0)
            xm = extra.get("x_mult", extra.get("Xmult"))
            if xm is not None:
                xm_val = _to_float(xm, 0.0)
                if xm_val > 1.0:
                    x_mult_val = max(x_mult_val, xm_val)
    if key == "j_blue_joker" and deck_remaining is not None:
        chips_val += _blue_joker_chips_per_card(extra) * float(
            max(0, _to_int(deck_remaining, 0))
        )
    # j_odd_todd scalar extra is applied per scored odd-rank card in combat_physics;
    # j_baseball scalar extra is applied per other Uncommon joker (OtherJoker pass)
    # in combat_physics, so keep x_mult_val neutral here to prevent over/double counting;
    # j_certificate is a round-start-only effect (no immediate scoring contribution).
    if key == "j_baseball":
        x_mult_val = 1.0
    elif key == "j_acrobat":
        # Public scalar ability.extra=3 is Acrobat's last-hand xMult, active
        # only while selecting a hand with hands_left <= 1; otherwise neutral.
        acrobat_active = (
            _to_str(phase, "") == "selecting_hand"
            and hands_left is not None
            and max(0, _to_int(hands_left, 0)) <= 1
        )
        x_mult_val = 3.0 if acrobat_active else 1.0
    ed_chips, ed_mult, ed_x = _edition_arithmetic(card)
    chips_val += ed_chips
    mult_val += ed_mult
    if ed_x > 1.0:
        x_mult_val *= ed_x
    is_scaling = key in IS_SCALING_JOKER_KEYS
    scaling_counter = 0.0
    if is_scaling:
        if ability.get("caino_xmult") is not None:
            scaling_counter = _to_float(ability.get("caino_xmult"), 0.0)
        elif _to_float(ability.get("x_mult"), 0.0) > 1.0:
            scaling_counter = _to_float(ability.get("x_mult"), 0.0)
        elif _to_float(ability.get("mult"), 0.0) > 0.0:
            scaling_counter = _to_float(ability.get("mult"), 0.0)
        elif _to_float(ability.get("t_chips"), 0.0) > 0.0:
            scaling_counter = _to_float(ability.get("t_chips"), 0.0)
        elif isinstance(extra, Mapping):
            for extra_key in ("chips", "mult", "x_mult", "Xmult", "dollars"):
                if extra.get(extra_key) is not None:
                    scaling_counter = _to_float(extra.get(extra_key), 0.0)
                    break
        elif isinstance(extra, (int, float)) and not isinstance(extra, bool):
            scaling_counter = _to_float(extra, 0.0)
    return (chips_val, mult_val, x_mult_val, is_scaling, scaling_counter)


def _base_chips(card: Mapping[str, Any]) -> float:
    key = _to_str(card.get("key"), "")
    _chips, _mult, _x, perma_bonus, bonus, _extra_value = _ability_numbers(card)
    if key == "m_stone":
        return bonus + perma_bonus
    rank = card.get("rank")
    nominal = RANK_NOMINAL_CHIPS.get(_to_str(rank, ""), 0.0)
    return nominal + bonus + perma_bonus


def _sticker_fields(card: Mapping[str, Any]) -> dict[str, Any]:
    stickers = _as_mapping(card.get("stickers"))
    return {
        "eternal": _to_bool(stickers.get("eternal"), False),
        "perishable": _to_bool(stickers.get("perishable"), False),
        "rental": _to_bool(stickers.get("rental"), False),
        "perish_tally": _to_float(stickers.get("perish_tally"), 0.0),
    }


def _is_hidden_card(card: Mapping[str, Any]) -> bool:
    return bool(card.get("face_down")) and card.get("key") is None


def _translate_hand_card(card: Mapping[str, Any], index: int) -> dict[str, Any]:
    forced = _to_bool(card.get("forced"), False)
    if _is_hidden_card(card):
        return {
            "index": index,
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
    key = _to_str(card.get("key"), "")
    enhancement = _enhancement_for_key(key)
    rank = card.get("rank") if isinstance(card.get("rank"), str) else None
    suit = card.get("suit") if isinstance(card.get("suit"), str) else None
    if enhancement == "m_stone":
        rank = None
        suit = None
    return {
        "index": index,
        "sort_id": _sort_id(card, index),
        "rank": rank,
        "suit": suit,
        "enhancement": enhancement,
        "edition": card.get("edition") if isinstance(card.get("edition"), str) else None,
        "seal": card.get("seal") if isinstance(card.get("seal"), str) else None,
        "debuffed": _to_bool(card.get("debuff"), False),
        "forced_selection": forced,
        "base_chips": _base_chips(card),
    }


def _joker_ability_fields(
    card: Mapping[str, Any],
    *,
    hidden: bool = False,
) -> dict[str, Any]:
    """Preserve public PlayerView ability/extra fields matching StateSnapshot JokerView.

    Keeps configurable ``ability.extra`` (mult/size/d_remaining/chips/...) and
    public ability numbers available to combat scoring and arithmetic helpers in
    the same shape as the BalatroBot path; hidden cards keep zeroed defaults.
    """
    if hidden:
        return dict(_JOKER_ABILITY_DEFAULTS)
    ability = _as_mapping(card.get("ability"))
    fields: dict[str, Any] = {
        field: _to_float(ability.get(field), 0.0)
        for field in _ABILITY_NUMERIC_FIELDS
    }
    fields["extra"] = _public_json_value(ability.get("extra"))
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
    if isinstance(todo_raw, Mapping):
        todo_raw = todo_raw.get("name") or todo_raw.get("key")
    todo_text = _to_str(todo_raw).strip() if todo_raw is not None else ""
    fields["to_do_poker_hand"] = todo_text or None
    for flag_key in _ABILITY_BOOL_FIELDS:
        fields[flag_key] = _to_bool(ability.get(flag_key), False)
    return fields


def _translate_joker(
    card: Mapping[str, Any],
    index: int,
    *,
    phase: Any = None,
    hands_left: Any = None,
    discards_left: Any = None,
    deck_remaining: Any = None,
) -> dict[str, Any]:
    if _is_hidden_card(card):
        return {
            "index": index,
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
            **_joker_ability_fields(card, hidden=True),
        }
    key = _to_str(card.get("key"), "")
    stickers = _sticker_fields(card)
    chips_val, mult_val, x_mult_val, is_scaling, scaling_counter = (
        _joker_functional_stats(
            card,
            phase=phase,
            hands_left=hands_left,
            discards_left=discards_left,
            deck_remaining=deck_remaining,
        )
    )
    return {
        "index": index,
        "sort_id": _sort_id(card, index),
        "key": key,
        "name": _center_name(key),
        "edition": card.get("edition") if isinstance(card.get("edition"), str) else None,
        "sell_cost": _round_i64(card.get("sell_cost"), 0),
        "eternal": stickers["eternal"],
        "perishable": stickers["perishable"],
        "rental": stickers["rental"],
        "debuffed": _to_bool(card.get("debuff"), False),
        "chips_val": chips_val,
        "mult_val": mult_val,
        "x_mult_val": x_mult_val,
        "is_scaling": is_scaling,
        "scaling_counter": scaling_counter,
        "perish_tally": stickers["perish_tally"],
        **_joker_ability_fields(card),
    }


def _translate_consumable(card: Mapping[str, Any], index: int) -> dict[str, Any]:
    key = _to_str(card.get("key"), "")
    if key == "" and card.get("key") is None:
        key = "hidden"
    return {
        "index": index,
        "sort_id": _sort_id(card, index),
        "key": key,
        "name": _center_name(key),
        "set": _set_for_key(key),
        "sell_cost": _round_i64(card.get("sell_cost"), 0),
    }


def _translate_shop_item(card: Mapping[str, Any], index: int) -> dict[str, Any]:
    if bool(card.get("face_down")):
        return {
            "index": index,
            "key": "hidden",
            "name": "Hidden Card",
            "set": "",
            "cost": _round_i64(card.get("cost"), 0),
            "edition": None,
            "chips_val": 0.0,
            "mult_val": 0.0,
            "x_mult_val": 0.0,
            "is_scaling": False,
            "scaling_counter": 0.0,
            "eternal": False,
            "perishable": False,
            "rental": False,
            "perish_tally": 0.0,
            "rank": None,
            "suit": None,
            "base_chips": 0.0,
            "is_playing_card": False,
            "enhancement": None,
            "seal": None,
            **_joker_ability_fields(card, hidden=True),
        }
    key = _to_str(card.get("key"), "")
    set_name = _set_for_key(key)
    is_playing = set_name in PLAYING_SETS
    enhancement = key if set_name == "Enhanced" else None
    rank = card.get("rank") if isinstance(card.get("rank"), str) else None
    suit = card.get("suit") if isinstance(card.get("suit"), str) else None
    if not is_playing or enhancement == "m_stone":
        rank = None
        suit = None
        if not is_playing:
            enhancement = None
    stickers = _sticker_fields(card)
    if set_name == "Joker":
        chips_val, mult_val, x_mult_val, is_scaling, scaling_counter = (
            _joker_functional_stats(card)
        )
    else:
        chips_val = 0.0
        mult_val = 0.0
        x_mult_val = 0.0
        is_scaling = False
        scaling_counter = 0.0
    return {
        "index": index,
        "key": key,
        "name": _center_name(key),
        "set": set_name,
        "cost": _round_i64(card.get("cost"), 0),
        "edition": card.get("edition") if isinstance(card.get("edition"), str) else None,
        "chips_val": chips_val,
        "mult_val": mult_val,
        "x_mult_val": x_mult_val,
        "is_scaling": is_scaling,
        "scaling_counter": scaling_counter,
        "eternal": stickers["eternal"],
        "perishable": stickers["perishable"],
        "rental": stickers["rental"],
        "perish_tally": stickers["perish_tally"],
        "rank": rank,
        "suit": suit,
        "base_chips": _base_chips(card) if is_playing else 0.0,
        "is_playing_card": is_playing,
        "enhancement": enhancement,
        "seal": card.get("seal") if isinstance(card.get("seal"), str) else None,
        **_joker_ability_fields(card),
    }


def _deck_summary(deck: list[Any]) -> dict[str, Any]:
    summary = _default_deck_summary()
    suit_order = {"Hearts": 0, "Diamonds": 1, "Clubs": 2, "Spades": 3}
    rank_order = {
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
    for entry in deck:
        if not isinstance(entry, Mapping):
            continue
        key = _to_str(entry.get("key"), "")
        remaining = _to_bool(entry.get("remaining"), False)
        if key in ENHANCEMENT_KEYS:
            idx = ENHANCEMENT_ORDER.index(key)
            summary["enhanced_cards"] += 1
            summary["full_enhancement_counts"][idx] += 1
            if key == "m_steel":
                summary["steel_cards"] += 1
            elif key == "m_glass":
                summary["glass_cards"] += 1
            elif key == "m_gold":
                summary["gold_cards"] += 1
        edition = entry.get("edition")
        if isinstance(edition, str) and edition.lower() in EDITION_KEYS:
            summary["edition_cards"] += 1
            summary["full_edition_counts"][EDITION_ORDER.index(edition.lower())] += 1
        seal = entry.get("seal")
        if isinstance(seal, str) and seal.lower() in SEAL_KEYS:
            summary["seal_cards"] += 1
            summary["full_seal_counts"][SEAL_ORDER.index(seal.lower())] += 1
        if key != "m_stone":
            suit = entry.get("suit")
            rank = entry.get("rank")
            if isinstance(suit, str) and suit in suit_order:
                summary["suit_counts"][suit_order[suit]] += 1
            if isinstance(rank, str) and rank in rank_order:
                summary["full_deck_rank_counts"][rank_order[rank]] += 1
                if rank in ("Jack", "Queen", "King"):
                    summary["face_cards"] += 1
                elif rank == "Ace":
                    summary["aces"] += 1
        if remaining:
            if key in ENHANCEMENT_KEYS:
                summary["remaining_enhancement_counts"][ENHANCEMENT_ORDER.index(key)] += 1
            if isinstance(edition, str) and edition.lower() in EDITION_KEYS:
                summary["remaining_edition_counts"][EDITION_ORDER.index(edition.lower())] += 1
            if isinstance(seal, str) and seal.lower() in SEAL_KEYS:
                summary["remaining_seal_counts"][SEAL_ORDER.index(seal.lower())] += 1
            if key != "m_stone":
                suit = entry.get("suit")
                rank = entry.get("rank")
                if isinstance(suit, str) and suit in suit_order:
                    summary["remaining_suit_counts"][suit_order[suit]] += 1
                if isinstance(rank, str) and rank in rank_order:
                    summary["remaining_rank_counts"][rank_order[rank]] += 1
    return summary


def _consumable_usable(
    item: Mapping[str, Any],
    raw_card: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    view: Mapping[str, Any],
    phase: str,
    *,
    for_pack: bool = False,
    check_use: bool = True,
    in_consumables: bool = True,
) -> bool:
    if _to_bool(raw_card.get("debuff"), False):
        return False
    if raw_card.get("key") is None and raw_card.get("face_down") is True:
        return False
    key = _to_str(item.get("key"), "")
    if key == "" or key == "hidden":
        return False
    jokers = list(snapshot.get("jokers") or [])
    consumables = list(snapshot.get("consumables") or [])
    joker_limit = max(0, _to_int(snapshot.get("joker_limit"), 5))
    consumable_limit = max(0, _to_int(snapshot.get("consumable_limit"), 2))
    consumable_room = len(consumables) < consumable_limit or in_consumables
    pack = _as_mapping(view.get("pack"))
    pack_kind = _to_str(pack.get("kind"), "")
    pack_allows_hand_targets = pack_kind in ("Arcana", "Spectral", "Celestial")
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
        # `max_highlighted`); only pack selection special-cases Aura.
        if not for_pack:
            return False
        if phase != "pack_opening" or not pack_allows_hand_targets:
            return False
        return has_valid_target_selection(snapshot, item, for_pack=True)
    if key in ("c_ectoplasm", "c_hex"):
        return _joker_editionless(jokers)
    if key in ("c_emperor", "c_high_priestess"):
        return consumable_room
    if key == "c_fool":
        last_tp = _to_str(snapshot.get("last_tarot_planet"), "")
        return consumable_room and bool(last_tp) and last_tp != "c_fool"
    if key in ("c_judgement", "c_soul", "c_wraith"):
        return len(jokers) < joker_limit

    if card_target_requirement(item, for_pack=for_pack) is not None:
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
        return has_valid_target_selection(snapshot, item, for_pack=for_pack)
    if key in TARGET_LESS_HAND_CONSUMABLES:
        if phase == "selecting_hand":
            pass
        elif phase == "pack_opening" and pack_allows_hand_targets:
            pass
        else:
            return False
        return len(list(snapshot.get("hand") or [])) > 1
    return False


class PlayerViewAdapter:
    """Translate ``jackdaw.player_view/1`` to canonical snapshot/mask dicts."""

    def __init__(self, *, strict: bool = True) -> None:
        self.strict = bool(strict)

    def translate(self, view: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(view, Mapping):
            raise PlayerViewTranslationError(
                f"PlayerView must be an object, got {type(view).__name__}",
                issues=[{"path": "$", "kind": "invalid", "message": "expected object"}],
            )
        issues = validate_player_view(view)
        if self.strict and issues:
            paths = ", ".join(
                f"{issue.get('path')} ({issue.get('kind')})" for issue in issues[:6]
            )
            extra = f" (+{len(issues) - 6} more)" if len(issues) > 6 else ""
            raise PlayerViewTranslationError(
                f"invalid PlayerView: {paths}{extra}", issues=issues
            )
        snapshot = self._snapshot(view)
        mask = self._action_mask(view, snapshot)
        return snapshot, mask

    def translate_snapshot(self, view: Mapping[str, Any]) -> dict[str, Any]:
        return self.translate(view)[0]

    def translate_mask(self, view: Mapping[str, Any]) -> dict[str, Any]:
        return self.translate(view)[1]

    @staticmethod
    def _translate_round_card_suit_rank(
        cr: Mapping[str, Any], key: str
    ) -> str | None:
        raw = cr.get(key)
        if not isinstance(raw, Mapping):
            return None
        if key in ("idol_card",):
            suit = raw.get("suit")
            return str(suit) if isinstance(suit, str) else None
        if key in ("mail_card",):
            rank = raw.get("rank")
            return str(rank) if isinstance(rank, str) else None
        if key in ("ancient_card", "castle_card"):
            suit = raw.get("suit")
            return str(suit) if isinstance(suit, str) else None
        return None

    def _snapshot(self, view: Mapping[str, Any]) -> dict[str, Any]:
        run = _as_mapping(view.get("run"))
        game = _as_mapping(view.get("game"))
        cr = _as_mapping(view.get("current_round"))
        phase_view = _to_str(view.get("phase"), "game_over")
        hands_left_view = max(0, _to_int(cr.get("hands_left"), 0))
        discards_left_view = max(0, _to_int(cr.get("discards_left"), 0))
        deck_remaining_view = max(0, _to_int(view.get("deck_size"), 0))
        blind_raw = view.get("blind")
        blind_map = blind_raw if isinstance(blind_raw, Mapping) else None
        blinds = _as_mapping(view.get("blinds"))
        hands = _as_mapping(view.get("hands"))
        deck = _as_list(view.get("deck"))
        hand_raw = _as_list(view.get("hand"))
        jokers_raw = _as_list(view.get("jokers"))
        consumables_raw = _as_list(view.get("consumables"))
        shop = _as_mapping(view.get("shop"))
        pack = _as_mapping(view.get("pack"))

        hand = [
            _translate_hand_card(_as_mapping(card), i)
            for i, card in enumerate(hand_raw)
        ]
        jokers = [
            _translate_joker(
                _as_mapping(card),
                i,
                phase=phase_view,
                hands_left=hands_left_view,
                discards_left=discards_left_view,
                deck_remaining=deck_remaining_view,
            )
            for i, card in enumerate(jokers_raw)
        ]
        consumables = [
            _translate_consumable(_as_mapping(card), i)
            for i, card in enumerate(consumables_raw)
        ]
        shop_items = [
            _translate_shop_item(_as_mapping(card), i)
            for i, card in enumerate(_as_list(shop.get("jokers")))
        ]
        shop_vouchers = [
            _translate_shop_item(_as_mapping(card), i)
            for i, card in enumerate(_as_list(shop.get("vouchers")))
        ]
        shop_boosters = [
            _translate_shop_item(_as_mapping(card), i)
            for i, card in enumerate(_as_list(shop.get("boosters")))
        ]
        pack_cards = [
            _translate_shop_item(_as_mapping(card), i)
            for i, card in enumerate(_as_list(pack.get("cards")))
        ]

        poker_hands: list[dict[str, Any]] = []
        for name in POKER_HAND_NAMES:
            row = _as_mapping(hands.get(name))
            poker_hands.append(
                {
                    "name": name,
                    "level": max(1, _to_int(row.get("level"), 1)),
                    "chips": _to_float(row.get("chips"), 0.0),
                    "mult": _to_float(row.get("mult"), 0.0),
                    "played": max(0, _to_int(row.get("played"), 0)),
                }
            )

        blind_view: dict[str, Any] | None = None
        if blind_map is not None:
            blind_key = blind_map.get("key")
            blind_name = _to_str(blind_map.get("name"), "")
            if blind_key is not None or blind_name:
                blind_view = {
                    "key": str(blind_key) if isinstance(blind_key, str) else None,
                    "name": blind_name,
                    "slot": (
                        str(game.get("blind_on_deck"))
                        if isinstance(game.get("blind_on_deck"), str)
                        else None
                    ),
                    "chips_required": _to_float(blind_map.get("chips"), 0.0),
                    "is_boss": _to_bool(blind_map.get("boss"), False),
                    "disabled": _to_bool(blind_map.get("disabled"), False),
                    "mouth_hand": (
                        str(blind_map.get("mouth_hand"))
                        if isinstance(blind_map.get("mouth_hand"), str)
                        else None
                    ),
                    "eye_hands": [
                        str(h)
                        for h in _as_list(blind_map.get("eye_hands"))
                        if isinstance(h, str)
                    ],
                }

        blind_chips = (
            _to_float(blind_map.get("chips"), 0.0) if blind_map is not None else 0.0
        )
        active_eye = bool(
            blind_view
            and not blind_view["disabled"]
            and (blind_view["key"] == "bl_eye" or blind_view["name"] == "The Eye")
        )
        active_mouth = bool(
            blind_view
            and not blind_view["disabled"]
            and (blind_view["key"] == "bl_mouth" or blind_view["name"] == "The Mouth")
        )
        round_played_hands: list[bool] = []
        for name in POKER_HAND_NAMES:
            if active_eye:
                round_played_hands.append(name in (blind_view or {}).get("eye_hands", []))
            elif active_mouth:
                round_played_hands.append(
                    (blind_view or {}).get("mouth_hand") == name
                )
            else:
                row = _as_mapping(hands.get(name))
                round_played_hands.append(_to_float(row.get("played_this_round"), 0.0) > 0.0)

        small = _as_mapping(blinds.get("Small"))
        big = _as_mapping(blinds.get("Big"))
        boss = _as_mapping(blinds.get("Boss"))
        blind_tags = [
            small.get("tag") if isinstance(small.get("tag"), str) else None,
            big.get("tag") if isinstance(big.get("tag"), str) else None,
        ]

        def _orbital_hand(slot_map: Mapping[str, Any], tag_key: str | None) -> str | None:
            # Public-State-Only (F8): mirror PlayerView blinds()[slot].orbital_hand,
            # exposed only while that slot's skip tag is tag_orbital (Boss has none).
            if tag_key != "tag_orbital":
                return None
            raw = slot_map.get("orbital_hand")
            if isinstance(raw, Mapping):
                raw = raw.get("name") or raw.get("key")
            text = _to_str(raw).strip() if raw is not None else ""
            return text or None

        orbital_hand_small = _orbital_hand(small, blind_tags[0])
        orbital_hand_big = _orbital_hand(big, blind_tags[1])
        usage_map = _as_mapping(view.get("consumable_usage"))
        shop_free_raw = game.get("shop_free")
        if shop_free_raw is None:
            shop_free_raw = cr.get("shop_free")
        upcoming_boss_key = (
            str(boss.get("key")) if isinstance(boss.get("key"), str) else None
        )
        used_vouchers = sorted(
            str(v)
            for v in _as_list(view.get("vouchers"))
            if isinstance(v, str) and v
        )
        held_tags = [
            str(t) for t in _as_list(view.get("tags")) if isinstance(t, str) and t
        ]
        back = _normalize_deck_key(_to_str(run.get("back"), ""))
        stake = max(1, min(8, _to_int(run.get("stake"), 1)))
        joker_limit = max(0, _to_int(game.get("joker_slots"), 5))
        consumable_limit = max(0, _to_int(game.get("consumable_slots"), 2))
        hand_size = max(0, _to_int(game.get("hand_size"), 8))
        round_idol_suit = self._translate_round_card_suit_rank(cr, "idol_card")
        round_idol_rank = None
        idol_raw = cr.get("idol_card")
        if isinstance(idol_raw, Mapping) and isinstance(idol_raw.get("rank"), str):
            round_idol_rank = str(idol_raw.get("rank"))
        round_mail_rank = self._translate_round_card_suit_rank(cr, "mail_card")
        round_ancient_suit = self._translate_round_card_suit_rank(cr, "ancient_card")
        round_castle_suit = self._translate_round_card_suit_rank(cr, "castle_card")
        most_played = game.get("most_played_hand")
        blind_on_deck = game.get("blind_on_deck")
        last_tarot_planet = game.get("last_tarot_planet")

        raw_won = _to_bool(run.get("won"), False)
        if phase_view == "game_over":
            # Only an explicitly verified genuine win may surface as won on
            # game_over; raw G.GAME.won is also true on an Ante-8 boss loss.
            won = raw_won and _to_bool(view.get("win_verified"), False)
        else:
            won = raw_won
        return {
            "schema_version": SCHEMA_VERSION,
            "phase": phase_view,
            "ante": max(1, _to_int(game.get("ante"), 1)),
            "round": max(0, _to_int(game.get("round"), 0)),
            "stake": stake,
            "won": won,
            "dollars": _round_i64(game.get("dollars"), 0),
            "interest_cap": _round_i64(game.get("interest_cap"), 25),
            "reroll_cost": _round_i64(cr.get("reroll_cost"), 5),
            "hands_left": hands_left_view,
            "discards_left": discards_left_view,
            "chips": _to_float(game.get("chips"), 0.0),
            "blind_chips": blind_chips,
            "blind": blind_view,
            "hand": hand,
            "jokers": jokers,
            "joker_limit": joker_limit,
            "consumables": consumables,
            "consumable_limit": consumable_limit,
            "shop_items": shop_items,
            "shop_vouchers": shop_vouchers,
            "shop_boosters": shop_boosters,
            "pack_cards": pack_cards,
            "deck_remaining": deck_remaining_view,
            "deck_total": len(deck),
            "poker_hands": poker_hands,
            "deck_summary": _deck_summary(deck),
            "upcoming_boss_key": upcoming_boss_key,
            "blind_tags": blind_tags,
            "orbital_hand_small": orbital_hand_small,
            "orbital_hand_big": orbital_hand_big,
            "orbital_hand_boss": None,
            "used_vouchers": used_vouchers,
            "free_rerolls": max(0, _to_int(cr.get("free_rerolls"), 0)),
            "held_tags": held_tags,
            "blind_on_deck": (
                str(blind_on_deck) if isinstance(blind_on_deck, str) else None
            ),
            "pack_choices_left": max(
                0, _to_int(pack.get("choices_remaining"), 0)
            )
            if pack
            else 0,
            "last_tarot_planet": (
                str(last_tarot_planet)
                if isinstance(last_tarot_planet, str)
                else None
            ),
            "round_hands_played": max(0, _to_int(cr.get("hands_played"), 0)),
            "round_discards_used": max(0, _to_int(cr.get("discards_used"), 0)),
            "round_cash_out": _to_float(cr.get("cash_out"), 0.0),
            "usage_tarot": max(0, _to_int(usage_map.get("tarot"), 0)),
            "usage_planet": max(0, _to_int(usage_map.get("planet"), 0)),
            "usage_spectral": max(0, _to_int(usage_map.get("spectral"), 0)),
            "usage_all": max(0, _to_int(usage_map.get("all"), 0)),
            "round_played_hands": round_played_hands,
            "most_played_hand": (
                str(most_played) if isinstance(most_played, str) else None
            ),
            "round_idol_suit": round_idol_suit,
            "round_idol_rank": round_idol_rank,
            "round_mail_rank": round_mail_rank,
            "round_ancient_suit": round_ancient_suit,
            "round_castle_suit": round_castle_suit,
            "skips": max(0, _to_int(game.get("skips"), 0)),
            "hands_played": max(0, _to_int(game.get("hands_played"), 0)),
            "unused_discards": max(0, _to_int(game.get("unused_discards"), 0)),
            "hand_size": hand_size,
            "bankrupt_at": _round_i64(game.get("bankrupt_at"), 0),
            "shop_free": _to_bool(shop_free_raw, False),
            "back": back,
            "no_blind_reward_small": stake >= 2,
            "stake_scaling": 3.0 if stake >= 6 else (2.0 if stake >= 3 else 0.0),
            "enable_eternals_in_shop": stake >= 4,
            "enable_perishables_in_shop": stake >= 7,
            "enable_rentals_in_shop": stake >= 8,
            "no_interest": back == "b_green",
            "interest_amount": _to_int(game.get("interest_amount"), 1),
            "rental_rate": _to_int(game.get("rental_rate"), 3),
            "ante_scaling": 2.0 if back == "b_plasma" else 1.0,
            "money_per_hand": 2 if back == "b_green" else 1,
            "money_per_discard": 1 if back == "b_green" else 0,
            "spectral_rate": 2.0 if back == "b_ghost" else 0.0,
        }

    def _joker_swap_count(self, view: Mapping[str, Any]) -> int:
        raw_jokers = _as_list(view.get("jokers"))
        pinned: list[bool] = []
        for card in raw_jokers:
            card_map = _as_mapping(card)
            stickers = _as_mapping(card_map.get("stickers"))
            ability = _as_mapping(card_map.get("ability"))
            pinned.append(
                _to_bool(stickers.get("pinned"), False)
                or _to_bool(ability.get("pinned"), False)
            )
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

    def _action_mask(
        self, view: Mapping[str, Any], snapshot: Mapping[str, Any]
    ) -> dict[str, Any]:
        phase = _to_str(snapshot.get("phase"), "game_over")
        hand = list(snapshot.get("hand") or [])
        jokers = list(snapshot.get("jokers") or [])
        consumables = list(snapshot.get("consumables") or [])
        shop_items = list(snapshot.get("shop_items") or [])
        shop_vouchers = list(snapshot.get("shop_vouchers") or [])
        shop_boosters = list(snapshot.get("shop_boosters") or [])
        pack_cards = list(snapshot.get("pack_cards") or [])
        game = _as_mapping(view.get("game"))
        dollars = _to_int(snapshot.get("dollars"), 0)
        bankrupt_at = _to_int(snapshot.get("bankrupt_at"), 0)
        spendable = dollars - bankrupt_at
        used_vouchers = set(snapshot.get("used_vouchers") or [])
        raw_jokers = _as_list(view.get("jokers"))
        raw_consumables = _as_list(view.get("consumables"))
        raw_shop = _as_mapping(view.get("shop"))
        raw_shop_items = _as_list(raw_shop.get("jokers"))
        raw_pack = _as_mapping(view.get("pack"))
        raw_pack_cards = _as_list(raw_pack.get("cards"))
        joker_limit = max(0, _to_int(snapshot.get("joker_limit"), 5))
        consumable_limit = max(0, _to_int(snapshot.get("consumable_limit"), 2))

        def spend_ok(cost: int) -> bool:
            return cost <= 0 or cost <= spendable

        forced_hand_indices = [
            int(card["index"]) for card in hand if card.get("forced_selection")
        ]
        can_select_blind = phase == "blind_select"
        can_skip_blind = (
            phase == "blind_select"
            and snapshot.get("blind_on_deck") != "Boss"
        )
        can_reroll_boss = can_reroll_boss_public(
            phase=phase,
            dollars=dollars,
            bankrupt_at=bankrupt_at,
            used_vouchers=used_vouchers,
            boss_rerolled=_to_bool(game.get("boss_rerolled"), False),
        ) and REROLL_BOSS_RPC_SUPPORTED
        can_play_hand = phase == "selecting_hand" and len(hand) > 0 and snapshot["hands_left"] > 0
        can_discard = (
            phase == "selecting_hand"
            and len(hand) > 0
            and snapshot["discards_left"] > 0
        )
        can_cash_out = phase == "round_eval"
        if can_cash_out and "round_eval_ready" in view:
            can_cash_out = _to_bool(view.get("round_eval_ready"), False)
        free_rerolls = _to_int(snapshot.get("free_rerolls"), 0)
        can_reroll = phase == "shop" and (
            free_rerolls > 0 or spend_ok(_to_int(snapshot.get("reroll_cost"), 5))
        )
        can_next_round = phase == "shop"

        buyable_shop_indices: list[int] = []
        buy_and_use_choices: list[dict[str, Any]] = []
        if phase == "shop":
            for pos, item in enumerate(shop_items):
                cost = _to_int(item.get("cost"), 0)
                if not spend_ok(cost):
                    continue
                set_name = _to_str(item.get("set"), "")
                fits = False
                if set_name in ("Voucher", "Enhanced", "Default"):
                    fits = True
                elif set_name == "Joker":
                    # balatrobot buy.lua has no Negative full-slot exception.
                    fits = len(jokers) < joker_limit
                elif set_name in CONSUMABLE_SETS:
                    fits = len(consumables) < consumable_limit
                if fits:
                    buyable_shop_indices.append(int(item["index"]))
                if fits and set_name in CONSUMABLE_SETS:
                    raw_card = (
                        _as_mapping(raw_shop_items[pos])
                        if pos < len(raw_shop_items)
                        else {}
                    )
                    if _consumable_usable(
                        item,
                        raw_card,
                        snapshot,
                        view,
                        phase,
                        for_pack=False,
                        check_use=True,
                        in_consumables=False,
                    ):
                        buy_and_use_choices.append(
                            {"index": int(item["index"]), "targets": None}
                        )

        redeemable_voucher_indices = [
            int(item["index"])
            for item in shop_vouchers
            if _to_int(item.get("cost"), 0) <= spendable
        ]
        openable_booster_indices = [
            int(item["index"])
            for item in shop_boosters
            if spend_ok(_to_int(item.get("cost"), 0))
        ]

        # balatrobot `sell`/`use` require SELECTING_HAND or SHOP; live masks follow
        # the RPC gate so no mask-legal action becomes an Illegal/Unsupported drop.
        if phase in ("selecting_hand", "shop"):
            sellable_joker_indices = []
            for pos, j in enumerate(jokers):
                raw = _as_mapping(raw_jokers[pos]) if pos < len(raw_jokers) else {}
                if "sellable" in raw:
                    sellable = _to_bool(raw.get("sellable"), False)
                else:
                    sellable = not j.get("eternal")
                if sellable:
                    sellable_joker_indices.append(int(j["index"]))
            sellable_consumable_indices = []
            for pos, c in enumerate(consumables):
                raw = (
                    _as_mapping(raw_consumables[pos])
                    if pos < len(raw_consumables)
                    else {}
                )
                if "sellable" in raw:
                    sellable = _to_bool(raw.get("sellable"), False)
                else:
                    sellable = True
                if sellable:
                    sellable_consumable_indices.append(int(c["index"]))
        else:
            sellable_joker_indices = []
            sellable_consumable_indices = []

        usable_consumable_indices: list[int] = []
        usable_consumable_choices: list[dict[str, Any]] = []
        if phase in ("selecting_hand", "shop"):
            for pos, cons in enumerate(consumables):
                raw_card = (
                    _as_mapping(raw_consumables[pos])
                    if pos < len(raw_consumables)
                    else {}
                )
                if not _consumable_usable(
                    cons,
                    raw_card,
                    snapshot,
                    view,
                    phase,
                    for_pack=False,
                    check_use=True,
                    in_consumables=True,
                ):
                    continue
                idx = int(cons["index"])
                usable_consumable_indices.append(idx)
                usable_consumable_choices.append({"index": idx, "targets": None})

        pickable_pack_indices: list[int] = []
        pickable_pack_choices: list[dict[str, Any]] = []
        pack_choices_left = _to_int(snapshot.get("pack_choices_left"), 0)
        if phase == "pack_opening" and pack_cards and pack_choices_left > 0:
            for pos, card in enumerate(pack_cards):
                raw_card = (
                    _as_mapping(raw_pack_cards[pos])
                    if pos < len(raw_pack_cards)
                    else {}
                )
                set_name = _to_str(card.get("set"), "")
                if set_name in CONSUMABLE_SETS:
                    if not _consumable_usable(
                        card,
                        raw_card,
                        snapshot,
                        view,
                        phase,
                        for_pack=True,
                        check_use=True,
                        in_consumables=False,
                    ):
                        continue
                elif set_name == "Joker":
                    # balatrobot pack.lua refuses any Joker pick at full slots
                    # (no Negative exception in v1.5.2).
                    if len(jokers) >= joker_limit:
                        continue
                idx = int(card["index"])
                pickable_pack_indices.append(idx)
                pickable_pack_choices.append({"index": idx, "targets": None})

        pack_kind = _to_str(raw_pack.get("kind"), "") if raw_pack else ""
        can_skip_pack = (
            phase == "pack_opening"
            and bool(pack_cards)
            and pack_skip_legal(snapshot, pack_kind=pack_kind)
        )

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
            legal_count += 2 * (len(hand) - 1)
        elif phase == "pack_opening" and len(hand) > 1:
            legal_count += 2 * (len(hand) - 1)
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
        # balatrobot `rearrange` (joker swaps) requires SELECTING_HAND/SHOP/BOOSTER.
        if phase in ("selecting_hand", "shop", "pack_opening"):
            legal_count += self._joker_swap_count(view)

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
