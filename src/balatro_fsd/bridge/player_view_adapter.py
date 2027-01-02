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
from collections.abc import Mapping
from typing import Any

from balatro_fsd.bridge.player_view_centers import CENTER_KEY_TO_NAME, CENTER_KEY_TO_SET
from balatro_fsd.bridge.protocol import (
    PLAYER_VIEW_FORMAT,
    PLAYER_VIEW_PHASES,
)
from balatro_fsd.bridge.protocol import as_list as _as_list
from balatro_fsd.bridge.protocol import as_mapping as _as_mapping
from balatro_fsd.bridge.protocol import to_bool as _to_bool
from balatro_fsd.bridge.protocol import to_float as _to_float
from balatro_fsd.bridge.protocol import to_int as _to_int
from balatro_fsd.bridge.protocol import to_str as _to_str
from balatro_fsd.bridge.rules import ABILITY_BOOL_FIELDS as _ABILITY_BOOL_FIELDS  # noqa: F401
from balatro_fsd.bridge.rules import (  # noqa: F401
    ABILITY_NUMERIC_FIELDS as _ABILITY_NUMERIC_FIELDS,
)
from balatro_fsd.bridge.rules import (  # noqa: F401
    ABILITY_OPTIONAL_NUMERIC_FIELDS as _ABILITY_OPTIONAL_NUMERIC_FIELDS,
)
from balatro_fsd.bridge.rules import ABILITY_REQUIRED_KEYS as ABILITY_REQUIRED_KEYS
from balatro_fsd.bridge.rules import CONSUMABLE_SETS as CONSUMABLE_SETS
from balatro_fsd.bridge.rules import REROLL_BOSS_RPC_SUPPORTED as REROLL_BOSS_RPC_SUPPORTED
from balatro_fsd.bridge.rules import SHOP_REROLL_CAP as SHOP_REROLL_CAP
from balatro_fsd.bridge.rules import apply_deck_stake_modifiers as _apply_deck_stake_modifiers
from balatro_fsd.bridge.rules import apply_shop_reroll_guard as apply_shop_reroll_guard
from balatro_fsd.bridge.rules import can_reroll_boss_public as can_reroll_boss_public
from balatro_fsd.bridge.rules import consumable_usable as _rules_consumable_usable
from balatro_fsd.bridge.rules import count_legal_actions as _count_legal_actions
from balatro_fsd.bridge.rules import default_joker_ability_fields as _default_joker_ability_fields
from balatro_fsd.bridge.rules import edition_arithmetic_bonus as _rules_edition_arithmetic_bonus
from balatro_fsd.bridge.rules import empty_deck_summary as _empty_deck_summary
from balatro_fsd.bridge.rules import infer_set_from_key as _infer_set_from_key
from balatro_fsd.bridge.rules import joker_ability_fields as _rules_joker_ability_fields
from balatro_fsd.bridge.rules import joker_functional_stats as _rules_joker_functional_stats
from balatro_fsd.bridge.rules import joker_swap_count as _rules_joker_swap_count
from balatro_fsd.bridge.rules import normalize_deck_key as _rules_normalize_deck_key
from balatro_fsd.bridge.rules import normalize_key as _normalize_key  # noqa: F401
from balatro_fsd.bridge.rules import (
    normalize_probabilities_normal as normalize_probabilities_normal,
)
from balatro_fsd.bridge.rules import orbital_hand_public as _orbital_hand_public
from balatro_fsd.bridge.rules import pack_skip_legal as pack_skip_legal
from balatro_fsd.bridge.rules import phase_scalar_flags as _phase_scalar_flags
from balatro_fsd.bridge.rules import pickable_pack_masks as _pickable_pack_masks
from balatro_fsd.bridge.rules import playing_card_base_chips as _playing_card_base_chips
from balatro_fsd.bridge.rules import sellable_masks as _sellable_masks
from balatro_fsd.bridge.rules import shop_buy_and_use_masks as _shop_buy_and_use_masks
from balatro_fsd.bridge.rules import snapshot_pack_cards as _snapshot_pack_cards  # noqa: F401
from balatro_fsd.bridge.rules import voucher_and_booster_masks as _voucher_and_booster_masks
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
)
from balatro_fsd.strategy.physics_formulas import (
    blue_joker_chips_per_card as _blue_joker_chips_per_card,
)
from balatro_fsd.strategy.physics_formulas import joker_editionless as _joker_editionless
from balatro_fsd.strategy.physics_formulas import mystic_summit_extra as _mystic_summit_extra
from balatro_fsd.util.json_safe import json_safe_public as _public_json_value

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
    "raw_state",
    "actionable",
    "terminal_state",
    "inactive_phase",
    "run_generation",
    "run_start_kind",
    "run_digest",
    "run_public_id",
    # Offline replay/JSONL diagnostic telemetry only; NEVER copied into
    # StateSnapshot, model observations, policy inputs, or Rust solver RNG.
    "seed",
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
    {"overlay_open", "settings_paused", "endless", "win_screen", "actionable"}
)
_EXPORTER_TRANSITIONAL_RAW_STATES = frozenset(
    {
        "HAND_PLAYED",
        "DRAW_TO_HAND",
        "NEW_ROUND",
        "PLAY_TAROT",
        "MENU",
        "SPLASH",
        "TUTORIAL",
        "SANDBOX",
        "DEMO_CTA",
    }
)
_EXPORTER_RAW_STATES_BY_PHASE: dict[str, frozenset[str]] = {
    "selecting_hand": frozenset({"SELECTING_HAND"}),
    "blind_select": frozenset({"BLIND_SELECT"}),
    "round_eval": frozenset({"ROUND_EVAL"}),
    "shop": frozenset({"SHOP"}),
    "pack_opening": frozenset(
        {
            "SMODS_BOOSTER_OPENED",
            "BOOSTER_OPENED",
            "PACK_OPENING",
            "TAROT_PACK",
            "PLANET_PACK",
            "SPECTRAL_PACK",
            "STANDARD_PACK",
            "BUFFOON_PACK",
        }
    ),
    "game_over": frozenset({"GAME_OVER", "GAME_WON"}),
}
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
        if key == "seed":
            if isinstance(value, str) and len(value) > 0:
                out[key] = value
            elif value is None:
                out[key] = None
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


def _is_non_actionable_view(
    view: Mapping[str, Any],
    phase: str,
    meta: Mapping[str, Any],
) -> bool:
    """Return True for transitional/paused/non-actionable exporter frames."""
    actionable = meta.get("actionable")
    if isinstance(actionable, bool) and not actionable:
        return True
    if meta.get("overlay_open") is True or meta.get("settings_paused") is True:
        return True
    if phase == "round_eval" and meta.get("round_eval_ready") is False:
        return True
    raw_state = meta.get("raw_state")
    if not isinstance(raw_state, str) or not raw_state.strip():
        raw_state = view.get("raw_state")
    if not isinstance(raw_state, str) or not raw_state.strip():
        raw_state = view.get("state")
    if isinstance(raw_state, str) and raw_state.strip():
        raw_upper = raw_state.strip().upper()
        if raw_upper in _EXPORTER_TRANSITIONAL_RAW_STATES:
            return True
        expected = _EXPORTER_RAW_STATES_BY_PHASE.get(phase)
        if expected is not None and raw_upper not in expected:
            return True
    return False


def _empty_action_mask(phase: str, *, hand_size: int) -> dict[str, Any]:
    return {
        "phase": phase,
        "can_select_blind": False,
        "can_skip_blind": False,
        "can_reroll_boss": False,
        "can_play_hand": False,
        "can_discard": False,
        "hand_size": int(hand_size),
        "forced_hand_indices": [],
        "can_cash_out": False,
        "can_reroll": False,
        "can_next_round": False,
        "buyable_shop_indices": [],
        "redeemable_voucher_indices": [],
        "openable_booster_indices": [],
        "sellable_joker_indices": [],
        "sellable_consumable_indices": [],
        "usable_consumable_indices": [],
        "usable_consumable_choices": [],
        "buy_and_use_choices": [],
        "pickable_pack_indices": [],
        "pickable_pack_choices": [],
        "can_skip_pack": False,
        "legal_action_count": 0,
    }


def sanitize_public_player_view(view: Any) -> dict[str, Any]:
    """Return only documented top-level public PlayerView keys (drop side-channels)."""
    if not isinstance(view, Mapping):
        raise ValueError("PlayerView must be an object")
    return {key: view[key] for key in TOP_LEVEL_KEYS if key in view}

ENHANCEMENT_KEYS = frozenset(ENHANCEMENT_ORDER)
EDITION_KEYS = frozenset(EDITION_ORDER)
SEAL_KEYS = frozenset(SEAL_ORDER)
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
    return _empty_deck_summary()


_JOKER_ABILITY_DEFAULTS: dict[str, Any] = _default_joker_ability_fields()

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
    "probabilities_normal": 1.0,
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
    return _infer_set_from_key(
        key,
        center_key_to_set=CENTER_KEY_TO_SET,
        default="",
        include_back_and_enhanced=True,
    )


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


def _normalize_deck_key(raw: Any) -> str:
    """Normalize key/display-name variants of vanilla decks to ``b_*``."""
    return _rules_normalize_deck_key(raw, preserve_unknown=True)


def _edition_arithmetic(card: Mapping[str, Any]) -> tuple[float, float, float]:
    return _rules_edition_arithmetic_bonus(
        card.get("edition"), EDITION_ARITHMETIC_BONUS
    )


def _joker_functional_stats(
    card: Mapping[str, Any],
    *,
    phase: Any = None,
    hands_left: Any = None,
    discards_left: Any = None,
    deck_remaining: Any = None,
) -> tuple[float, float, float, bool, float]:
    key = _to_str(card.get("key"), "")
    return _rules_joker_functional_stats(
        key=key,
        ability=_as_mapping(card.get("ability")),
        edition=card.get("edition"),
        is_joker=(_set_for_key(key) == "Joker"),
        phase=phase,
        hands_left=hands_left,
        discards_left=discards_left,
        deck_remaining=deck_remaining,
        edition_table=EDITION_ARITHMETIC_BONUS,
        scaling_keys=IS_SCALING_JOKER_KEYS,
        blue_joker_chips_per_card=_blue_joker_chips_per_card,
        mystic_summit_extra=_mystic_summit_extra,
        clamp_nonneg=False,
    )


def _base_chips(card: Mapping[str, Any]) -> float:
    key = _to_str(card.get("key"), "")
    _chips, _mult, _x, perma_bonus, bonus, _extra_value = _ability_numbers(card)
    return _playing_card_base_chips(
        rank=_to_str(card.get("rank"), ""),
        enhancement=key if key == "m_stone" else None,
        bonus=bonus,
        perma_bonus=perma_bonus,
        use_enhancement_defaults=False,
        rank_nominal_chips=RANK_NOMINAL_CHIPS,
    )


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
    return _rules_joker_ability_fields(
        _as_mapping(card.get("ability")),
        hidden=hidden,
        sanitize_extra=_public_json_value,
    )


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
    pack = _as_mapping(view.get("pack"))
    pack_kind = _to_str(pack.get("kind"), "")
    return _rules_consumable_usable(
        item,
        snapshot,
        phase,
        raw_card=raw_card,
        pack_kind=pack_kind,
        for_pack=for_pack,
        check_use=check_use,
        in_consumables=in_consumables,
        always_usable=ALWAYS_USABLE_CONSUMABLES,
        target_less_hand=TARGET_LESS_HAND_CONSUMABLES,
        joker_editionless_fn=_joker_editionless,
        card_target_requirement_fn=card_target_requirement,
        has_valid_target_fn=has_valid_target_selection,
    )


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

        orbital_hand_small = _orbital_hand_public(small.get("orbital_hand"), blind_tags[0])
        orbital_hand_big = _orbital_hand_public(big.get("orbital_hand"), blind_tags[1])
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

        modifiers = _apply_deck_stake_modifiers(
            back,
            stake,
            used_vouchers=used_vouchers,
            joker_keys=(j["key"] for j in jokers),
        )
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
            "probabilities_normal": normalize_probabilities_normal(
                game.get("probabilities_normal")
            ),
            "back": back,
            "no_blind_reward_small": modifiers["no_blind_reward_small"],
            "stake_scaling": modifiers["stake_scaling"],
            "enable_eternals_in_shop": modifiers["enable_eternals_in_shop"],
            "enable_perishables_in_shop": modifiers["enable_perishables_in_shop"],
            "enable_rentals_in_shop": modifiers["enable_rentals_in_shop"],
            "no_interest": modifiers["no_interest"],
            "interest_amount": _to_int(game.get("interest_amount"), 1),
            "rental_rate": _to_int(game.get("rental_rate"), 3),
            "ante_scaling": modifiers["ante_scaling"],
            "money_per_hand": modifiers["money_per_hand"],
            "money_per_discard": modifiers["money_per_discard"],
            "spectral_rate": modifiers["spectral_rate"],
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
        return _rules_joker_swap_count(pinned)

    def _action_mask(
        self, view: Mapping[str, Any], snapshot: Mapping[str, Any]
    ) -> dict[str, Any]:
        phase = _to_str(snapshot.get("phase"), "game_over")
        hand = list(snapshot.get("hand") or [])
        meta_view = view.get("fsd_meta")
        meta_map = meta_view if isinstance(meta_view, Mapping) else {}
        if _is_non_actionable_view(view, phase, meta_map):
            return _empty_action_mask(phase, hand_size=len(hand))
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
        pack_kind = _to_str(raw_pack.get("kind"), "") if raw_pack else ""

        forced_hand_indices = [
            int(card["index"]) for card in hand if card.get("forced_selection")
        ]
        flags = _phase_scalar_flags(
            phase=phase,
            blind_on_deck=snapshot.get("blind_on_deck"),
            hand_len=len(hand),
            hands_left=int(snapshot["hands_left"]),
            discards_left=int(snapshot["discards_left"]),
            dollars=dollars,
            bankrupt_at=bankrupt_at,
            used_vouchers=used_vouchers,
            boss_rerolled=_to_bool(game.get("boss_rerolled"), False),
            free_rerolls=_to_int(snapshot.get("free_rerolls"), 0),
            reroll_cost=_to_int(snapshot.get("reroll_cost"), 5),
            snapshot=snapshot,
            pack_kind=pack_kind,
            has_pack_cards=bool(pack_cards),
            round_eval_ready=(
                _to_bool(view.get("round_eval_ready"), False)
                if "round_eval_ready" in view
                else (
                    _to_bool(meta_map.get("round_eval_ready"), False)
                    if "round_eval_ready" in meta_map
                    else None
                )
            ),
            free_reroll_always_ok=True,
            reroll_boss_rpc_supported=REROLL_BOSS_RPC_SUPPORTED,
        )
        can_select_blind = flags["can_select_blind"]
        can_skip_blind = flags["can_skip_blind"]
        can_reroll_boss = flags["can_reroll_boss"]
        can_play_hand = flags["can_play_hand"]
        can_discard = flags["can_discard"]
        can_cash_out = flags["can_cash_out"]
        can_reroll = flags["can_reroll"]
        can_next_round = flags["can_next_round"]
        can_skip_pack = flags["can_skip_pack"]

        buyable_shop_indices, buy_and_use_choices = _shop_buy_and_use_masks(
            phase=phase,
            shop_items=shop_items,
            raw_shop_items=raw_shop_items,
            joker_count=len(jokers),
            joker_limit=joker_limit,
            consumable_count=len(consumables),
            consumable_limit=consumable_limit,
            spendable=spendable,
            consumable_usable_fn=lambda item, raw_card: _consumable_usable(
                item,
                raw_card if isinstance(raw_card, Mapping) else {},
                snapshot,
                view,
                phase,
                for_pack=False,
                check_use=True,
                in_consumables=False,
            ),
            free_cost_always_ok=True,
            allow_unknown_set=False,
        )
        redeemable_voucher_indices, openable_booster_indices = (
            _voucher_and_booster_masks(
                phase=phase,
                shop_vouchers=shop_vouchers,
                shop_boosters=shop_boosters,
                spendable=spendable,
                # PlayerView keeps the shop visible during a pack opened from
                # the shop (matching jackdaw player_view.rs `shop_open`), but
                # voucher/booster purchase endpoints are SHOP-only. Match the
                # BalatroBot adapter so pack_opening cannot expose shop actions.
                shop_only=True,
                free_booster_always_ok=True,
            )
        )
        # balatrobot `sell`/`use` require SELECTING_HAND or SHOP; live masks follow
        # the RPC gate so no mask-legal action becomes an Illegal/Unsupported drop.
        sellable_joker_indices, sellable_consumable_indices = _sellable_masks(
            phase=phase,
            jokers=jokers,
            consumables=consumables,
            raw_jokers=raw_jokers,
            raw_consumables=raw_consumables,
            respect_raw_sellable=True,
        )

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

        pickable_pack_indices, pickable_pack_choices = _pickable_pack_masks(
            phase=phase,
            pack_cards=pack_cards,
            raw_pack_cards=raw_pack_cards,
            joker_count=len(jokers),
            joker_limit=joker_limit,
            consumable_usable_fn=lambda card, raw_card: _consumable_usable(
                card,
                raw_card if isinstance(raw_card, Mapping) else {},
                snapshot,
                view,
                phase,
                for_pack=True,
                check_use=True,
                in_consumables=False,
            ),
            pack_choices_left=_to_int(snapshot.get("pack_choices_left"), 0),
            require_choices_left=True,
        )

        legal_count = _count_legal_actions(
            phase=phase,
            hand_len=len(hand),
            flags=flags,
            buyable_shop_indices=buyable_shop_indices,
            buy_and_use_choices=buy_and_use_choices,
            redeemable_voucher_indices=redeemable_voucher_indices,
            openable_booster_indices=openable_booster_indices,
            pickable_pack_indices=pickable_pack_indices,
            sellable_joker_indices=sellable_joker_indices,
            sellable_consumable_indices=sellable_consumable_indices,
            usable_consumable_choices=usable_consumable_choices,
            joker_swaps=self._joker_swap_count(view),
            include_pack_hand_swaps=True,
        )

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
