"""Entity-centric observation encoder & macro action space shared across BC/RL/Inference."""

from __future__ import annotations

import hashlib
import math
from typing import Any

from balatro_fsd.training.vocab import (
    _BOSS_KEY_TO_INDEX,
    _TAG_KEY_TO_INDEX,
    _VOUCHER_KEY_TO_INDEX,
    ENTITY_DIM,
    GLOBAL_DIM,
    ITEM_KEY_TO_ID,
    MACRO_ID_REROLL_BOSS,
    MAX_ENTITIES,
    NUM_MACRO_ACTIONS,
    TAG_KEYS,
)
from balatro_fsd.training.vocab import BOOSTER_KEYS as BOOSTER_KEYS
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS as BOSS_BLIND_KEYS
from balatro_fsd.training.vocab import CONSUMABLE_KEYS as CONSUMABLE_KEYS
from balatro_fsd.training.vocab import HYBRID_OBS_DIM as HYBRID_OBS_DIM
from balatro_fsd.training.vocab import JOKER_EMBED_DIM as JOKER_EMBED_DIM
from balatro_fsd.training.vocab import JOKER_KEY_TO_ID as JOKER_KEY_TO_ID
from balatro_fsd.training.vocab import NUM_ITEM_IDS as NUM_ITEM_IDS
from balatro_fsd.training.vocab import NUM_JOKER_IDS as NUM_JOKER_IDS
from balatro_fsd.training.vocab import NUM_MACRO_ACTIONS_V3 as NUM_MACRO_ACTIONS_V3
from balatro_fsd.training.vocab import VANILLA_JOKER_KEYS as VANILLA_JOKER_KEYS
from balatro_fsd.training.vocab import VOUCHER_KEYS as VOUCHER_KEYS

_PHASE_INDEX = {
    "blind_select": 0,
    "selecting_hand": 1,
    "round_eval": 2,
    "shop": 3,
    "pack_opening": 4,
    "game_over": 5,
}

# Phase-aware fallback macro when the canonical mask is unexpectedly empty.
# Mirrors Rust `encode_hybrid_obs_and_mask` (never emit a Shop-only NextRound in packs).
_FALLBACK_MACRO_BY_PHASE = {
    "blind_select": 0,
    "selecting_hand": 3,
    "round_eval": 2,
    "shop": 19,
    "pack_opening": 25,
    "game_over": 19,
}

_RANK_VALUE = {
    "2": 2.0,
    "3": 3.0,
    "4": 4.0,
    "5": 5.0,
    "6": 6.0,
    "7": 7.0,
    "8": 8.0,
    "9": 9.0,
    "10": 10.0,
    "Jack": 11.0,
    "Queen": 12.0,
    "King": 13.0,
    "Ace": 14.0,
}

_SUIT_INDEX = {"Hearts": 0, "Diamonds": 1, "Clubs": 2, "Spades": 3}

_ENTITY_KIND_HAND = 0
_ENTITY_KIND_JOKER = 1
_ENTITY_KIND_CONSUMABLE = 2
_ENTITY_KIND_SHOP = 3
_ENTITY_KIND_PACK = 4


def _stable_hash_bucket(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, "little") / 65535.0


def _log_scale(value: float, scale: float = 10.0) -> float:
    return math.log1p(max(0.0, float(value))) / scale


def _encode_joker_functional_fields(tok: list[float], card: dict[str, Any]) -> None:
    """Populate `obs_v2` public functional Joker stats strictly from `card` public view."""
    chips_val = float(card.get("chips_val", 0.0))
    mult_val = float(card.get("mult_val", 0.0))
    x_mult_val = max(1.0, float(card.get("x_mult_val", 1.0)))
    is_scaling = bool(card.get("is_scaling", False))
    scaling_counter = float(card.get("scaling_counter", 0.0))

    tok[6] = min(2.5, max(0.0, chips_val / 100.0))
    tok[7] = min(3.0, max(0.0, mult_val / 30.0))
    tok[8] = min(3.0, _log_scale(max(0.0, x_mult_val - 1.0), 2.0))
    tok[9] = 1.0 if is_scaling else 0.0
    tok[10] = min(3.0, _log_scale(max(0.0, scaling_counter), 4.0))
    tok[14] = 1.0 if card.get("edition") == "negative" else 0.0


def encode_entity_joker_ids(snapshot: dict[str, Any]) -> list[int]:
    """Return `[MAX_ENTITIES]` unified integer Item IDs (`0` for playing cards/unknown) aligned with `encode_state`."""  # noqa: E501
    ids: list[int] = []

    def push_id(jid: int) -> None:
        if len(ids) < MAX_ENTITIES:
            ids.append(jid)

    for _ in snapshot.get("hand", []):
        push_id(0)
    for joker in snapshot.get("jokers", []):
        push_id(ITEM_KEY_TO_ID.get(str(joker.get("key", "")), 0))
    for cons in snapshot.get("consumables", []):
        push_id(ITEM_KEY_TO_ID.get(str(cons.get("key", "")), 0))
    for item in snapshot.get("shop_items", []):
        push_id(ITEM_KEY_TO_ID.get(str(item.get("key", "")), 0))
    for v in snapshot.get("shop_vouchers", []):
        push_id(ITEM_KEY_TO_ID.get(str(v.get("key", "")), 0))
    for b in snapshot.get("shop_boosters", []):
        push_id(ITEM_KEY_TO_ID.get(str(b.get("key", "")), 0))
    for item in snapshot.get("pack_cards", []):
        push_id(ITEM_KEY_TO_ID.get(str(item.get("key", "")), 0))

    while len(ids) < MAX_ENTITIES:
        ids.append(0)
    return ids


def encode_state_v2(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    num_macro_actions: int = NUM_MACRO_ACTIONS,
) -> tuple[list[float], list[list[float]], list[bool], list[bool], list[int]]:
    """Encode `(StateSnapshot, ActionMask)` into `obs_v2` inputs including `joker_ids`."""
    g, ent, pad, amask = encode_state(snapshot, mask, num_macro_actions=num_macro_actions)
    joker_ids = encode_entity_joker_ids(snapshot)
    return g, ent, pad, amask, joker_ids


def encode_solver_feats(
    snapshot: dict[str, Any],
    combat: dict[str, Any] | None = None,
) -> list[float]:
    """Encode the 4-dim Rust combat solver hint features shared by MLP v2 and Entity Transformer."""
    if combat is None:
        return [0.0, 0.0, 0.0, 0.0]
    best_score = float(combat.get("expected_score", 0.0))
    clears = 1.0 if combat.get("clears_blind") else 0.0
    remaining = max(
        1.0, float(snapshot.get("blind_chips", 0.0)) - float(snapshot.get("chips", 0.0))
    )
    return [
        math.log1p(max(0.0, best_score)) / 16.0,
        clears,
        min(2.0, best_score / remaining),
        1.0,
    ]


def encode_hybrid_obs_and_mask(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    combat: dict[str, Any] | None = None,
    num_macro_actions: int = NUM_MACRO_ACTIONS,
) -> tuple[list[float], list[bool]]:
    """Shared `obs_v4` (769-dim) + `macro_v3` (36-dim) encoder for `BalatroHybridEnv` and `HybridPPOPolicy`."""  # noqa: E501
    g, ent, _pad, amask, jids = encode_state_v2(snapshot, mask, num_macro_actions=num_macro_actions)
    # SwapJokersRight (macro_id=5) is handled automatically inside Rust worker.
    amask[5] = False

    # UXGuard anti-suicide rules shared identically across training (HybridEnv) & evaluation
    # (HybridPPOPolicy):
    if snapshot.get("phase") == "selecting_hand" and amask[4] and combat is not None:
        clears = bool(combat.get("clears_blind"))
        hands_left = int(snapshot.get("hands_left", 0))
        discards_left = int(snapshot.get("discards_left", 0))
        # 1) Never PlayHand on final hand with discards remaining if best hand fails to clear (saves
        # The Needle / clutches).
        if not clears and hands_left == 1 and discards_left > 0:
            amask[3] = False
        # 2) On The Mouth Turn 1 (chips == 0), don't lock the round onto un-leveled High Card when
        # discards remain.
        blind = snapshot.get("blind") or {}
        if (
            not clears
            and (blind.get("key") == "bl_mouth" or blind.get("name") == "The Mouth")
            and not bool(blind.get("disabled"))
            and float(snapshot.get("chips", 0.0)) <= 0.0
            and hands_left > 1
            and discards_left > 0
            and combat.get("hand_type") == "High Card"
        ):
            poker_hands = snapshot.get("poker_hands") or []
            hc_lvl = int(poker_hands[11].get("level", 1)) if len(poker_hands) > 11 else 1
            if hc_lvl <= 2:
                amask[3] = False
        # Zero-score combat (e.g. The Mouth lock with no valid hand, or The Eye repeated hand
        # type): never burn a hand while a discard is still legal.
        if float(combat.get("expected_score", 0.0)) <= 0.0:
            amask[3] = False

    solver_feats = encode_solver_feats(snapshot, combat)
    flat_ent = [val for row in ent for val in row]
    obs_vec = g + flat_ent + solver_feats + [float(j) for j in jids]
    if not any(amask) and snapshot.get("phase") != "game_over":
        phase = str(snapshot.get("phase", ""))
        fallback = _FALLBACK_MACRO_BY_PHASE.get(phase, 19)
        if fallback < len(amask):
            amask[fallback] = True
        elif len(amask) > 19:
            amask[19] = True
    return obs_vec, amask


def encode_state(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    num_macro_actions: int = NUM_MACRO_ACTIONS,
) -> tuple[list[float], list[list[float]], list[bool], list[bool]]:
    """Encode a canonical `(StateSnapshot, ActionMask)` into fixed-shape Entity Transformer inputs.

    Returns:
        global_feats: `[GLOBAL_DIM]` float features
        entity_tokens: `[MAX_ENTITIES, ENTITY_DIM]` float entity tokens
        entity_pad_mask: `[MAX_ENTITIES]` bool (`True` = padded slot, ignored by attention)
        macro_action_mask: `[num_macro_actions]` bool (`True` = legal macro action)
    """
    global_feats = [0.0] * GLOBAL_DIM
    phase_idx = _PHASE_INDEX.get(str(snapshot.get("phase", "")), 5)
    global_feats[phase_idx] = 1.0

    ante = float(snapshot.get("ante", 1))
    round_num = float(snapshot.get("round", 0))
    stake = float(snapshot.get("stake", 1))
    dollars = float(snapshot.get("dollars", 0))
    hands_left = float(snapshot.get("hands_left", 0))
    discards_left = float(snapshot.get("discards_left", 0))
    chips = float(snapshot.get("chips", 0.0))
    blind_chips = max(1.0, float(snapshot.get("blind_chips", 0.0)))
    jokers = snapshot.get("jokers", [])
    joker_limit = max(1.0, float(snapshot.get("joker_limit", 5)))
    deck_rem = float(snapshot.get("deck_remaining", 0))
    deck_tot = max(1.0, float(snapshot.get("deck_total", 52)))

    global_feats[6] = min(1.5, ante / 8.0)
    global_feats[7] = min(1.5, round_num / 24.0)
    global_feats[8] = stake / 8.0
    global_feats[9] = min(2.0, max(-0.5, dollars / 25.0))
    global_feats[10] = hands_left / 6.0
    global_feats[11] = discards_left / 6.0
    global_feats[12] = min(2.0, chips / blind_chips) if blind_chips > 1.0 else 0.0
    global_feats[13] = _log_scale(blind_chips, 16.0)
    global_feats[14] = len(jokers) / joker_limit
    global_feats[15] = deck_rem / deck_tot

    # obs_v2.1 (16..36): Public Run Info Poker Hand scaling & levels
    poker_hands = snapshot.get("poker_hands") or []
    for h_idx in range(min(12, len(poker_hands))):
        h = poker_hands[h_idx]
        chips_h = float(h.get("chips", 0.0))
        mult_h = float(h.get("mult", 0.0))
        global_feats[16 + h_idx] = min(3.0, _log_scale(max(0.0, chips_h * mult_h), 12.0))
    # Indices 3..11 of HandType::ALL are the 9 standard hands (Straight Flush .. High Card)
    for std_i, h_idx in enumerate(range(3, 12)):
        if h_idx < len(poker_hands):
            lvl = float(poker_hands[h_idx].get("level", 1))
            global_feats[28 + std_i] = min(2.0, max(0.0, lvl - 1.0) / 8.0)

    # obs_v2.1 (37..47): Public View Deck composition ratios
    deck_summary = snapshot.get("deck_summary") or {}
    suit_counts = deck_summary.get("suit_counts") or [0, 0, 0, 0]
    for s_i in range(4):
        if s_i < len(suit_counts):
            global_feats[37 + s_i] = min(1.5, float(suit_counts[s_i]) / deck_tot)
    deck_stat_keys = (
        "face_cards",
        "aces",
        "enhanced_cards",
        "steel_cards",
        "glass_cards",
        "edition_cards",
        "seal_cards",
    )
    for k_i, k_name in enumerate(deck_stat_keys):
        global_feats[41 + k_i] = min(1.5, float(deck_summary.get(k_name, 0)) / deck_tot)

    # obs_v2.1 (48..49): Aggregate held xMult Joker synergy
    xmult_count = 0
    total_xmult = 1.0
    for j in jokers:
        xm = float(j.get("x_mult_val", 1.0))
        if xm > 1.0:
            xmult_count += 1
            total_xmult *= xm
    global_feats[48] = min(2.0, xmult_count / 4.0)
    global_feats[49] = min(3.0, _log_scale(max(0.0, total_xmult - 1.0), 4.0))

    # obs_v3 (50..79): Active & upcoming Boss Blind identity + boss/disabled flags
    upcoming_boss_key = snapshot.get("upcoming_boss_key")
    if upcoming_boss_key:
        ub_idx = _BOSS_KEY_TO_INDEX.get(str(upcoming_boss_key))
        if ub_idx is not None:
            global_feats[50 + ub_idx] = 0.5
    blind = snapshot.get("blind") or {}
    active_boss_key = blind.get("key")
    if active_boss_key:
        ab_idx = _BOSS_KEY_TO_INDEX.get(str(active_boss_key))
        if ab_idx is not None:
            global_feats[50 + ab_idx] = 1.0
    global_feats[78] = 1.0 if blind.get("is_boss") else 0.0
    global_feats[79] = 1.0 if blind.get("disabled") else 0.0

    # obs_v3 (80..111): Owned permanent vouchers multi-hot
    for v_key in snapshot.get("used_vouchers") or []:
        v_idx = _VOUCHER_KEY_TO_INDEX.get(str(v_key))
        if v_idx is not None:
            global_feats[80 + v_idx] = 1.0

    # obs_v3 (112..114): Small/Big Blind skip tags & free rerolls
    blind_tags = snapshot.get("blind_tags") or []
    tag_denom = float(len(TAG_KEYS))
    for t_slot in range(2):
        if t_slot < len(blind_tags) and blind_tags[t_slot]:
            t_idx = _TAG_KEY_TO_INDEX.get(str(blind_tags[t_slot]))
            if t_idx is not None:
                global_feats[112 + t_slot] = float(t_idx + 1) / tag_denom
    global_feats[114] = min(1.0, float(snapshot.get("free_rerolls", 0)) / 3.0)

    # obs_v4 (115..176): Remaining full public game state (Public-State-Only Contract)
    blind_slot = snapshot.get("blind_on_deck")
    if blind_slot == "Small":
        global_feats[115] = 1.0
    elif blind_slot == "Big":
        global_feats[116] = 1.0
    elif blind_slot == "Boss":
        global_feats[117] = 1.0

    global_feats[118] = min(2.0, float(snapshot.get("interest_cap", 25)) / 100.0)
    global_feats[119] = min(2.0, float(snapshot.get("reroll_cost", 5)) / 15.0)
    global_feats[120] = min(2.0, float(snapshot.get("consumable_limit", 2)) / 4.0)
    global_feats[121] = min(2.0, float(snapshot.get("pack_choices_left", 0)) / 2.0)
    global_feats[122] = 1.0 if snapshot.get("shop_free") else 0.0

    global_feats[123] = min(2.0, float(snapshot.get("skips", 0)) / 10.0)
    global_feats[124] = min(2.0, float(snapshot.get("hands_played", 0)) / 40.0)
    global_feats[125] = min(2.0, float(snapshot.get("unused_discards", 0)) / 30.0)
    global_feats[126] = min(2.0, float(snapshot.get("hand_size", 8)) / 12.0)
    global_feats[127] = min(2.0, abs(float(snapshot.get("bankrupt_at", 0))) / 20.0)
    global_feats[128] = min(1.5, float(deck_summary.get("gold_cards", 0)) / deck_tot)

    for h_idx in range(min(12, len(poker_hands))):
        global_feats[129 + h_idx] = min(1.5, float(poker_hands[h_idx].get("played", 0)) / 20.0)

    round_played_hands = snapshot.get("round_played_hands") or []
    for h_idx in range(min(12, len(round_played_hands))):
        if round_played_hands[h_idx]:
            global_feats[141 + h_idx] = 1.0

    rem_deck_denom = max(1.0, deck_rem)
    rem_ranks = deck_summary.get("remaining_rank_counts") or []
    for r_idx in range(min(13, len(rem_ranks))):
        global_feats[153 + r_idx] = min(1.5, float(rem_ranks[r_idx]) / rem_deck_denom)

    rem_suits = deck_summary.get("remaining_suit_counts") or []
    for s_idx in range(min(4, len(rem_suits))):
        global_feats[166 + s_idx] = min(1.5, float(rem_suits[s_idx]) / rem_deck_denom)

    held_tags = snapshot.get("held_tags") or []
    global_feats[170] = min(2.0, len(held_tags) / 4.0)
    global_feats[171] = 1.0 if "tag_double" in held_tags else 0.0
    global_feats[172] = (
        1.0
        if any(
            t in held_tags
            for t in ("tag_investment", "tag_economy", "tag_handy", "tag_garbage", "tag_skip")
        )
        else 0.0
    )
    global_feats[173] = 1.0 if any(t in held_tags for t in ("tag_coupon", "tag_d_six")) else 0.0
    global_feats[174] = (
        1.0
        if any(
            t in held_tags
            for t in (
                "tag_negative",
                "tag_polychrome",
                "tag_holo",
                "tag_foil",
                "tag_rare",
                "tag_uncommon",
            )
        )
        else 0.0
    )
    global_feats[175] = 1.0 if "tag_boss" in held_tags else 0.0
    global_feats[176] = 1.0 if snapshot.get("last_tarot_planet") else 0.0

    entities: list[list[float]] = []

    def push_entity(feats: list[float]) -> None:
        if len(entities) < MAX_ENTITIES:
            entities.append(feats)

    for idx, card in enumerate(snapshot.get("hand", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_HAND] = 1.0
        tok[5] = idx / 10.0
        tok[6] = _RANK_VALUE.get(str(card.get("rank")), 0.0) / 14.0
        suit_i = _SUIT_INDEX.get(str(card.get("suit")))
        if suit_i is not None:
            tok[7 + suit_i] = 1.0
        tok[11] = min(1.0, float(card.get("base_chips", 0.0)) / 50.0)
        tok[12] = 1.0 if card.get("enhancement") else 0.0
        tok[13] = 1.0 if card.get("edition") else 0.0
        tok[14] = 1.0 if card.get("seal") else 0.0
        tok[15] = 1.0 if card.get("debuffed") else 0.0
        tok[16] = 1.0 if card.get("forced_selection") else 0.0
        push_entity(tok)

    for idx, joker in enumerate(jokers):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_JOKER] = 1.0
        tok[5] = idx / 8.0
        _encode_joker_functional_fields(tok, joker)
        tok[11] = min(1.0, float(joker.get("sell_cost", 0)) / 15.0)
        tok[13] = 1.0 if joker.get("edition") else 0.0
        tok[15] = 1.0 if joker.get("debuffed") else 0.0
        tok[17] = 1.0 if joker.get("eternal") else 0.0
        tok[18] = 1.0 if joker.get("perishable") else 0.0
        tok[19] = 1.0 if joker.get("rental") else 0.0
        push_entity(tok)

    for idx, cons in enumerate(snapshot.get("consumables", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_CONSUMABLE] = 1.0
        tok[5] = idx / 4.0
        tok[6] = _stable_hash_bucket(str(cons.get("key", "")))
        tok[11] = min(1.0, float(cons.get("sell_cost", 0)) / 10.0)
        push_entity(tok)

    for idx, item in enumerate(snapshot.get("shop_items", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_SHOP] = 1.0
        tok[5] = idx / 6.0
        if item.get("set") == "Joker":
            _encode_joker_functional_fields(tok, item)
        else:
            tok[6] = _stable_hash_bucket(str(item.get("key", "")))
        tok[11] = min(1.0, float(item.get("cost", 0)) / 15.0)
        tok[13] = 1.0 if item.get("edition") else 0.0
        tok[17] = 1.0 if item.get("set") == "Joker" else 0.0
        tok[18] = 1.0 if item.get("set") == "Planet" else 0.0
        tok[19] = 1.0 if item.get("set") == "Tarot" else 0.0
        push_entity(tok)

    for idx, v in enumerate(snapshot.get("shop_vouchers", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_SHOP] = 1.0
        tok[5] = idx / 4.0
        tok[6] = _stable_hash_bucket(str(v.get("key", "")))
        tok[11] = min(1.0, float(v.get("cost", 0)) / 15.0)
        tok[16] = 1.0
        push_entity(tok)

    for idx, b in enumerate(snapshot.get("shop_boosters", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_SHOP] = 1.0
        tok[5] = idx / 4.0
        tok[6] = _stable_hash_bucket(str(b.get("key", "")))
        tok[11] = min(1.0, float(b.get("cost", 0)) / 15.0)
        tok[12] = 1.0
        push_entity(tok)

    for idx, item in enumerate(snapshot.get("pack_cards", [])):
        tok = [0.0] * ENTITY_DIM
        tok[_ENTITY_KIND_PACK] = 1.0
        tok[5] = idx / 6.0
        if item.get("set") == "Joker":
            _encode_joker_functional_fields(tok, item)
        else:
            tok[6] = _stable_hash_bucket(str(item.get("key", "")))
        tok[17] = 1.0 if item.get("set") == "Joker" else 0.0
        tok[18] = 1.0 if item.get("set") == "Planet" else 0.0
        tok[19] = 1.0 if item.get("set") in ("Tarot", "Spectral") else 0.0
        push_entity(tok)

    num_real = len(entities)
    pad_mask = [i >= num_real for i in range(MAX_ENTITIES)]
    while len(entities) < MAX_ENTITIES:
        entities.append([0.0] * ENTITY_DIM)

    action_mask = [False] * num_macro_actions
    if mask.get("can_select_blind"):
        action_mask[0] = True
    if mask.get("can_skip_blind"):
        action_mask[1] = True
    if mask.get("can_cash_out"):
        action_mask[2] = True
    if mask.get("can_play_hand"):
        action_mask[3] = True
    if mask.get("can_discard"):
        action_mask[4] = True
    if snapshot.get("phase") == "selecting_hand" and len(jokers) >= 2:
        action_mask[5] = True
    for i in mask.get("buyable_shop_indices", []):
        if 0 <= i < 4:
            action_mask[6 + i] = True
    for choice in mask.get("buy_and_use_choices", []):
        idx = int(choice["index"])
        if 0 <= idx < 4:
            action_mask[10 + idx] = True
    for i in mask.get("redeemable_voucher_indices", []):
        if 0 <= i < 2:
            action_mask[14 + i] = True
    for i in mask.get("openable_booster_indices", []):
        if 0 <= i < 2:
            action_mask[16 + i] = True
    if mask.get("can_reroll"):
        action_mask[18] = True
    if mask.get("can_next_round"):
        action_mask[19] = True
    for i in mask.get("pickable_pack_indices", []):
        if 0 <= i < 5:
            action_mask[20 + i] = True
    if mask.get("can_skip_pack"):
        action_mask[25] = True

    # macro_v2 (26..30): SELL_JOKER_0..4 — phase-agnostic; engine mask already gates legality.
    for i in mask.get("sellable_joker_indices", []):
        idx = int(i)
        if 0 <= idx < 5:
            action_mask[26 + idx] = True

    # macro_v2 (31..32): USE_CONSUMABLE_0..1 — phase-agnostic; engine mask already gates legality.
    seen_cons: set[int] = set()
    for choice in mask.get("usable_consumable_choices", []):
        idx = int(choice["index"])
        if not (0 <= idx < 2) or idx in seen_cons:
            continue
        seen_cons.add(idx)
        action_mask[31 + idx] = True

    if num_macro_actions > MACRO_ID_REROLL_BOSS and mask.get("can_reroll_boss"):
        action_mask[MACRO_ID_REROLL_BOSS] = True

    # macro_v3 (34..35): SELL_CONSUMABLE_0..1
    if num_macro_actions > 35:
        for i in mask.get("sellable_consumable_indices", []):
            idx = int(i)
            if 0 <= idx < 2:
                action_mask[34 + idx] = True

    return global_feats, entities, pad_mask, action_mask


def action_to_macro_id(action: list[Any] | None) -> int | None:
    """Map a canonical `jackdaw-core` Action JSON array to a macro action id in `0..32`."""
    if not action:
        return None
    op = action[0]
    if op == "SelectBlind":
        return 0
    if op == "SkipBlind":
        return 1
    if op == "CashOut":
        return 2
    if op == "PlayHand":
        return 3
    if op == "Discard":
        return 4
    if op in ("SwapJokersRight", "SwapJokersLeft"):
        return 5
    if op == "BuyCard" and len(action) >= 2 and 0 <= int(action[1]) < 4:
        return 6 + int(action[1])
    if op == "BuyAndUse" and len(action) >= 2 and 0 <= int(action[1]) < 4:
        return 10 + int(action[1])
    if op == "RedeemVoucher" and len(action) >= 2 and 0 <= int(action[1]) < 2:
        return 14 + int(action[1])
    if op == "OpenBooster" and len(action) >= 2 and 0 <= int(action[1]) < 2:
        return 16 + int(action[1])
    if op == "Reroll":
        return 18
    if op == "NextRound":
        return 19
    if op == "PickPackCard" and len(action) >= 2 and 0 <= int(action[1]) < 5:
        return 20 + int(action[1])
    if op == "SkipPack":
        return 25
    if (
        op == "SellCard"
        and len(action) >= 3
        and str(action[1]) == "jokers"
        and 0 <= int(action[2]) < 5
    ):
        return 26 + int(action[2])
    if op == "UseConsumable" and len(action) >= 2 and 0 <= int(action[1]) < 2:
        return 31 + int(action[1])
    if op == "RerollBoss":
        return MACRO_ID_REROLL_BOSS
    if (
        op == "SellCard"
        and len(action) >= 3
        and str(action[1]) == "consumables"
        and 0 <= int(action[2]) < 2
    ):
        return 34 + int(action[2])
    return None


def macro_id_to_action(
    macro_id: int,
    snapshot: dict[str, Any],
    mask: dict[str, Any],
) -> tuple[list[Any], str]:
    """Resolve a macro action id back into an executable `jackdaw-core` Action JSON + label."""
    if macro_id == 0:
        return ["SelectBlind"], "Select Blind"
    if macro_id == 1:
        return ["SkipBlind"], "Skip Blind"
    if macro_id == 2:
        return ["CashOut"], "Cash Out"
    if macro_id == 3:
        forced = list(mask.get("forced_hand_indices", []))
        hand_len = len(snapshot.get("hand", []))
        if forced:
            indices = forced[:5]
        elif hand_len > 0:
            indices = [0]
        else:
            indices = []
        return ["PlayHand", indices], "Play Hand"
    if macro_id == 4:
        forced = list(mask.get("forced_hand_indices", []))
        hand = snapshot.get("hand", [])
        picks = list(forced)
        for i, _ in enumerate(hand):
            if len(picks) >= 5:
                break
            if i not in picks:
                picks.append(i)
        return ["Discard", picks[:5]], "Discard"
    if macro_id == 5:
        return ["SwapJokersRight", 0], "Swap Jokers"
    if 6 <= macro_id <= 9:
        idx = macro_id - 6
        return ["BuyCard", idx], f"Buy Shop Item #{idx}"
    if 10 <= macro_id <= 13:
        idx = macro_id - 10
        targets = None
        for c in mask.get("buy_and_use_choices", []):
            if int(c["index"]) == idx:
                targets = c.get("targets")
                break
        return ["BuyAndUse", idx, targets], f"Buy & Use #{idx}"
    if 14 <= macro_id <= 15:
        idx = macro_id - 14
        return ["RedeemVoucher", idx], f"Redeem Voucher #{idx}"
    if 16 <= macro_id <= 17:
        idx = macro_id - 16
        return ["OpenBooster", idx], f"Open Booster #{idx}"
    if macro_id == 18:
        return ["Reroll"], "Reroll Shop"
    if macro_id == 19:
        return ["NextRound"], "Next Round"
    if 20 <= macro_id <= 24:
        idx = macro_id - 20
        targets = None
        for c in mask.get("pickable_pack_choices", []):
            if int(c["index"]) == idx:
                targets = c.get("targets")
                break
        return ["PickPackCard", idx, targets], f"Pick Pack Card #{idx}"
    if macro_id == 25:
        return ["SkipPack"], "Skip Pack"
    if 26 <= macro_id <= 30:
        idx = macro_id - 26
        return ["SellCard", "jokers", idx], f"Sell Joker #{idx}"
    if 31 <= macro_id <= 32:
        idx = macro_id - 31
        targets = None
        for c in mask.get("usable_consumable_choices", []):
            if int(c["index"]) == idx:
                targets = c.get("targets")
                break
        return ["UseConsumable", idx, targets], f"Use Consumable #{idx}"
    if macro_id == MACRO_ID_REROLL_BOSS:
        return ["RerollBoss"], "Reroll Boss ($10)"
    if 34 <= macro_id <= 35:
        idx = macro_id - 34
        return ["SellCard", "consumables", idx], f"Sell Consumable #{idx}"
    raise ValueError(f"Unknown macro_id: {macro_id}")
