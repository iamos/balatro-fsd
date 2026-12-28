"""Entity-group token encoder (`obs_v5` / entity-token v1) built from canonical snapshots.

One game object (hand card, joker, consumable, shop item/voucher/booster, pack card)
becomes one token. Each token combines:

* group-specific continuous features projected by a per-group `Linear(D_type, d_model)`;
* learned type + per-group slot embeddings (added in the transformer);
* catalog/attribute integer IDs (`item_id`, `subtype`, `rank`, `suit`, `edition`,
  `enhancement`, `seal`) consumed by `nn.Embedding` tables in the token model.

The action mask is intentionally *not* reimplemented here: training/eval callers should use
the existing `encode_hybrid_obs_and_mask` / `encode_state` mask contract so the UXGuard and
macro action semantics stay 1:1 with `obs_v4`.
"""

from __future__ import annotations

import math
import struct
from typing import Any

from balatro_fsd.training.encoder import (
    BOSS_BLIND_KEYS,
    GLOBAL_DIM,
    ITEM_KEY_TO_ID,
    NUM_ITEM_IDS,
    TAG_KEYS,
    VOUCHER_KEYS,
    _RANK_VALUE,
    _SUIT_INDEX,
    encode_solver_feats,
    encode_state,
)

OBS_VERSION: str = "entity_token_v7"
OBS_VERSION_V7: str = "v7"
OBS_VERSION_V8: str = "v8_physics"
OBS_VERSION_V9: str = "v9_all_deck"
OBS_VERSION_V10: str = "v10_zero_drop"

ENTITY_TOKEN_GROUPS: tuple[str, ...] = ("hand", "jokers", "consumables", "shop", "pack")
CONTEXT_GROUPS: tuple[str, ...] = (
    "boss",
    "hand_levels",
    "deck_summary",
    "vouchers",
    "tags",
)
TOKEN_GROUPS: tuple[str, ...] = ENTITY_TOKEN_GROUPS + CONTEXT_GROUPS
# Step 0 canonical caps: observed maxima in teacher data are hand=14 / jokers=7 /
# consumables=3 / total=25, so these caps guarantee zero truncation with headroom.
# `obs_v4` keeps its own fixed `MAX_ENTITIES=28` layout; token slots are independent.
# The trailing context groups are singleton summary tokens (`[BOSS]`,
# `[HAND_LEVELS]`, `[DECK_SUMMARY]`, `[VOUCHERS]`, `[TAGS]`) appended after the entity
# slots. `[VOUCHERS]`/`[TAGS]` are masked (`pad_mask=True`) when all of their source
# fields are empty (`has_any == 0`).
VOUCHER_FEAT_DIM: int = len(VOUCHER_KEYS) + 1  # 32 multi-hot + normalized count
TAG_FEAT_DIM: int = 2 * len(TAG_KEYS)  # 24 held_tags + 24 blind_tags skip preview
DECK_SUMMARY_FEAT_DIM: int = 68  # 48 legacy + 16 suit-shape + 2 v5 discard + 2 v6 boss-impact scalars
DECK_SUMMARY_FEAT_DIM_V8: int = 100  # v8: + 32 full/remaining enhancement/seal/edition counts
GROUP_MAX_SLOTS: dict[str, int] = {
    "hand": 16,
    "jokers": 10,
    "consumables": 4,
    "shop": 8,  # shop_items(<=4) + shop_vouchers(<=2) + shop_boosters(<=2)
    "pack": 5,
    "boss": 1,
    "hand_levels": 1,
    "deck_summary": 1,
    "vouchers": 1,
    "tags": 1,
}
GROUP_DIMS: dict[str, int] = {
    "hand": 8,
    "jokers": 11,  # v7: + perish_tally
    "consumables": 1,
    "shop": 12,  # v7: + eternal/perishable/rental/perish_tally (joker-gated)
    "pack": 11,  # v7: + eternal/perishable/rental/perish_tally (joker-gated)
    "boss": 64,
    "hand_levels": 60,
    "deck_summary": DECK_SUMMARY_FEAT_DIM,
    "vouchers": VOUCHER_FEAT_DIM,
    "tags": TAG_FEAT_DIM,
}
GROUP_DIMS_V8: dict[str, int] = {
    "hand": 8,
    "jokers": 15,
    "consumables": 1,
    "shop": 16,
    "pack": 15,
    "boss": 75,
    "hand_levels": 84,
    "deck_summary": DECK_SUMMARY_FEAT_DIM_V8,
    "vouchers": VOUCHER_FEAT_DIM,
    "tags": TAG_FEAT_DIM,
}
# v10_zero_drop appends F2 joker public ability fields (jokers/shop/pack), F3 pack
# joker functional stats, and F8 Orbital Tag `orbital_hand` slots (boss context).
JOKER_ABILITY_FEAT_DIM: int = 28
PACK_JOKER_FUNC_FEAT_DIM: int = 5
BOSS_ORBITAL_FEAT_DIM: int = 3
GROUP_DIMS_V10: dict[str, int] = {
    **GROUP_DIMS_V8,
    "jokers": 15 + JOKER_ABILITY_FEAT_DIM,
    "shop": 16 + JOKER_ABILITY_FEAT_DIM,
    "pack": 15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM,
    "boss": 75 + BOSS_ORBITAL_FEAT_DIM,
}
ENTITY_SLOTS: int = sum(GROUP_MAX_SLOTS.values())
assert ENTITY_SLOTS == 48
ENTITY_SLOTS_V1: int = 43
ENTITY_SLOTS_V2: int = 46

TOKEN_SEQ_LEN: int = 1 + ENTITY_SLOTS  # GLOBAL token at index 0
# 177 `obs_v4` global features + 4 solver hint features + 5 v7 stake-modifier flags.
GLOBAL_TOKEN_DIM: int = GLOBAL_DIM + 4 + 5
GLOBAL_TOKEN_DIM_V8: int = 190
GLOBAL_TOKEN_DIM_V9: int = 211
GLOBAL_TOKEN_DIM_V10: int = 211
# v34 fixed-width pure-physics summary (`crates/balatro-core/src/physics_summary.rs`).
PHYSICS_SUMMARY_DIM: int = 64
PHYSICS_SUMMARY_FIELDS: tuple[str, ...] = (
    "any_subset_clears",
    "num_clearing_subsets",
    "clear_fraction",
    "max_subset_score_ratio",
    "best_score_log1p_20",
    "best_chips_log1p_16",
    "best_mult_log1p_16",
    "best_hand_type_11",
    "best_len_5",
    "best_scoring_count_5",
    "hands_left_1",
    "discards_left_0",
    "hands_left_6",
    "discards_left_6",
    "clears_and_hl1",
    "chips_remaining_log1p_20",
    "clears_with_chips",
    "boss_unrestricted_log1p_20",
    "boss_under_boss_log1p_20",
    "boss_chips_target_log1p_20",
    "boss_available_hands_6",
    "boss_rounds_until_3",
    "joker_agg_chips_log1p_16",
    "joker_agg_mult_log1p_16",
    "joker_agg_xmult_log1p_8",
    "joker_agg_count_10",
    "probe_base_score_log1p_20",
    "probe_base_chips_log1p_16",
    "probe_base_mult_log1p_16",
    "shop_delta_score_min",
    "shop_delta_score_max",
    "shop_delta_score_mean",
    "shop_sell_required",
    "round_idol_suit_valid",
    "round_idol_suit_id",
    "round_idol_rank_valid",
    "round_idol_rank_id",
    "round_mail_rank_valid",
    "round_mail_rank_id",
    "round_ancient_suit_valid",
    "round_ancient_suit_id",
    "round_castle_suit_valid",
    "round_castle_suit_id",
    "blind_mouth_hand_valid",
    "blind_mouth_hand_id",
    "blind_eye_hands_count_12",
    "interest_amount_25",
    "rental_rate_10",
    "dollars_100",
    "joker_slots_free_8",
    "rental_upkeep_10",
    "perishable_expiring_1",
    "rental_joker_count_5",
    "perishable_joker_count_5",
    "perishable_min_tally_5",
    "interest_held_10",
    "no_interest_1",
    "interest_cap_100",
    "free_rerolls_3",
    "reroll_cost_15",
    "shop_free_1",
    "pack_choices_left_2",
    "hand_size_12",
    "consumable_slots_free_4",
)
PHYSICS_SUMMARY_VERSION_LEGACY: int = 1
PHYSICS_SUMMARY_VERSION_H3: int = 2
PHYSICS_SUMMARY_H3_START: int = 50
PHYSICS_SUMMARY_H3_END: int = PHYSICS_SUMMARY_DIM
assert len(PHYSICS_SUMMARY_FIELDS) == PHYSICS_SUMMARY_DIM
PHYSICS_SUMMARY_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(PHYSICS_SUMMARY_FIELDS)
}
V9_DECK_KEYS: tuple[str, ...] = (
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

GROUP_FLAT_OFFSETS_V8: tuple[int, ...] = tuple(
    sum(GROUP_MAX_SLOTS[name] * GROUP_DIMS_V8[name] for name in TOKEN_GROUPS[:i])
    for i in range(len(TOKEN_GROUPS) + 1)
)
GROUP_FLAT_DIM_V8: int = GROUP_FLAT_OFFSETS_V8[-1]
GROUP_FLAT_OFFSETS_V10: tuple[int, ...] = tuple(
    sum(GROUP_MAX_SLOTS[name] * GROUP_DIMS_V10[name] for name in TOKEN_GROUPS[:i])
    for i in range(len(TOKEN_GROUPS) + 1)
)
GROUP_FLAT_DIM_V10: int = GROUP_FLAT_OFFSETS_V10[-1]


def normalize_obs_version(version: Any = "v7") -> str:
    """Normalize `obs_version` spellings to v7/v8_physics/v9_all_deck/v10_zero_drop."""
    key = str(version or "").strip().lower()
    if key in ("", "v7", "entity_token_v7"):
        return OBS_VERSION_V7
    if key in ("v8_physics", "entity_token_v8_physics", "v8"):
        return OBS_VERSION_V8
    if key in ("v9_all_deck", "entity_token_v9_all_deck", "v9"):
        return OBS_VERSION_V9
    if key in ("v10_zero_drop", "entity_token_v10_zero_drop", "v10"):
        return OBS_VERSION_V10
    raise ValueError(f"unknown obs_version: {version!r}")


def group_dims_for_version(version: Any = "v7") -> dict[str, int]:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V10:
        return GROUP_DIMS_V10
    return GROUP_DIMS_V8 if normalized in (OBS_VERSION_V8, OBS_VERSION_V9) else GROUP_DIMS


def global_token_dim_for_version(version: Any = "v7") -> int:
    normalized = normalize_obs_version(version)
    if normalized in (OBS_VERSION_V9, OBS_VERSION_V10):
        return GLOBAL_TOKEN_DIM_V9
    if normalized == OBS_VERSION_V8:
        return GLOBAL_TOKEN_DIM_V8
    return GLOBAL_TOKEN_DIM


def group_flat_offsets_for_version(version: Any = "v7") -> tuple[int, ...]:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V10:
        return GROUP_FLAT_OFFSETS_V10
    if normalized in (OBS_VERSION_V8, OBS_VERSION_V9):
        return GROUP_FLAT_OFFSETS_V8
    return tuple(
        sum(GROUP_MAX_SLOTS[name] * GROUP_DIMS[name] for name in TOKEN_GROUPS[:i])
        for i in range(len(TOKEN_GROUPS) + 1)
    )


def group_flat_dim_for_version(version: Any = "v7") -> int:
    return group_flat_offsets_for_version(version)[-1]

# Canonical order of `snapshot.poker_hands` in the public StateSnapshot.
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

# Process-wide truncation counters for long-running rollouts/eval loops. Per-call counts
# are also returned in the payload under `truncation`; reset before a run and log the
# totals at the end so overflows are never silently dropped.
_TRUNCATION_COUNTERS: dict[str, int] = {name: 0 for name in TOKEN_GROUPS}


def reset_truncation_counters() -> None:
    """Reset process-wide truncation counters."""
    for name in TOKEN_GROUPS:
        _TRUNCATION_COUNTERS[name] = 0


def truncation_counters() -> dict[str, int]:
    """Return a copy of process-wide per-group truncation counters plus `total`."""
    counts = {name: int(_TRUNCATION_COUNTERS[name]) for name in TOKEN_GROUPS}
    counts["total"] = sum(counts.values())
    return counts

CAT_FIELDS: tuple[str, ...] = (
    "item_id",
    "subtype",
    "rank",
    "suit",
    "edition",
    "enhancement",
    "seal",
)
NUM_CAT_FIELDS: int = len(CAT_FIELDS)
CAT_VOCAB: dict[str, int] = {
    "item_id": max(NUM_ITEM_IDS, max(ITEM_KEY_TO_ID.values()) + 1),
    "subtype": 8,
    "rank": 15,  # 0 = none, 2..14 = 2..Ace
    "suit": 5,  # 0 = none, 1..4 = Hearts..Spades
    "edition": 5,  # none/foil/holo/polychrome/negative
    "enhancement": 10,  # 0 none, 1..8 vanilla enhancements, 9 unknown
    "seal": 5,  # none/red/blue/purple/gold
}

SUBTYPE_NONE = 0
SUBTYPE_JOKER = 1
SUBTYPE_TAROT = 2
SUBTYPE_PLANET = 3
SUBTYPE_SPECTRAL = 4
SUBTYPE_VOUCHER = 5
SUBTYPE_BOOSTER = 6
SUBTYPE_PLAYING_CARD = 7

_SUBTYPE_BY_SET = {
    "joker": SUBTYPE_JOKER,
    "tarot": SUBTYPE_TAROT,
    "planet": SUBTYPE_PLANET,
    "spectral": SUBTYPE_SPECTRAL,
    "voucher": SUBTYPE_VOUCHER,
    "booster": SUBTYPE_BOOSTER,
    "default": SUBTYPE_PLAYING_CARD,
    "enhanced": SUBTYPE_PLAYING_CARD,
}

# Ghost Deck spectral offer keys that can appear with an absent/empty `set` and must
# fall back to `SUBTYPE_SPECTRAL` instead of the default `c_` -> Tarot heuristic.
_GHOST_SPECTRAL_KEYS = frozenset(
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

_EDITION_KEYS = ("foil", "holo", "polychrome", "negative")
_EDITION_TO_ID = {key: i + 1 for i, key in enumerate(_EDITION_KEYS)}

_ENHANCEMENT_KEYS = (
    "m_bonus",
    "m_mult",
    "m_wild",
    "m_glass",
    "m_steel",
    "m_stone",
    "m_gold",
    "m_lucky",
)
_ENHANCEMENT_TO_ID = {key: i + 1 for i, key in enumerate(_ENHANCEMENT_KEYS)}
_ENHANCEMENT_UNKNOWN = 9

_SEAL_KEYS = ("red", "blue", "purple", "gold")
_SEAL_TO_ID = {key: i + 1 for i, key in enumerate(_SEAL_KEYS)}
_BOSS_KEY_TO_INDEX: dict[str, int] = {key: i for i, key in enumerate(BOSS_BLIND_KEYS)}
_VOUCHER_KEY_TO_INDEX: dict[str, int] = {key: i for i, key in enumerate(VOUCHER_KEYS)}
_TAG_KEY_TO_INDEX: dict[str, int] = {key: i for i, key in enumerate(TAG_KEYS)}


_BLIND_AMOUNT_BITS: tuple[tuple[int, ...], ...] = (
    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072c00000000000,
        0x4089000000000000,
        0x409f400000000000,
        0x40b3880000000000,
        0x40c57c0000000000,
        0x40d3880000000000,
        0x40e1170000000000,
        0x40e86a0000000000,
        0x40fadb0000000000,
        0x4121170000000000,
        0x415b774000000000,
        0x41b1e1a300000000,
        0x4225e2d62c000000,
        0x42ba6016b2d00000,
        0x437118f178fb4800,
        0x44474f72e1c329f8,
        0x45415eec47f6cf7e,
        0x465d07b368abd53f,
        0x479baf6c14fe7f6b,
        0x48fed9da488dd782,
        0x4a84bd9b82a94060,
        0x4c2fdca16e04b86d,
        0x4e0135f184e48bb8,
        0x4ff61bcca7119916,
        0x52134da7c0d0e81c,
        0x54563ceb1f5cd524,
        0x56c1e2288e362b3c,
        0x59535ceaeb2d28c1,
        0x5c0db7bd6d5c451f,
        0x5ef06c5fdf397456,
        0x61fb81b320be3616,
        0x6530a849252d9a4e,
        0x688e232b3d968ca8,
        0x6c14e9794e475495,
        0x6fc715c79e65b322,
        0x73a3aa61f30e9a19,
        0x77aa2acf06cc36e6,
        0x7bdd8d7b7390feef,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
    ),    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072c00000000000,
        0x408c200000000000,
        0x40a4500000000000,
        0x40bf400000000000,
        0x40d3880000000000,
        0x40e1940000000000,
        0x40ed4c0000000000,
        0x40f86a0000000000,
        0x410c138000000000,
        0x4130c8e000000000,
        0x416ab3f000000000,
        0x41c1e1a300000000,
        0x4235e2d62c000000,
        0x42ca6016b2d00000,
        0x4380a741a4627800,
        0x44570a0f5040e504,
        0x45515eec47f6cf7e,
        0x466c662460d49e87,
        0x47ab1559096844ff,
        0x490ed9da488dd782,
        0x4a9450218a861777,
        0x4c40ba3b268f4739,
        0x4e10520cc039d3f1,
        0x5006ccab0c4a25df,
        0x5223b49b3f7fecf1,
        0x5466d2bb6a4b10a5,
        0x56d108269fd210cb,
        0x59635ceaeb2d28c1,
        0x5c1e449fbffa6c54,
        0x5f00d07a891c58a1,
        0x620a652fc4ea3e3e,
        0x6540a849252d9a4e,
        0x689e7ad75e49b6fb,
        0x6c25264f0c4252a2,
        0x6fd715c79e65b322,
        0x73b3aa61f30e9a19,
        0x77baa6dc578424f4,
        0x7bed8d7b7390feef,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
    ),    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072c00000000000,
        0x408f400000000000,
        0x40a9000000000000,
        0x40c1940000000000,
        0x40d86a0000000000,
        0x40ed4c0000000000,
        0x40fadb0000000000,
        0x41086a0000000000,
        0x411c138000000000,
        0x4140c8e000000000,
        0x417ba81400000000,
        0x41d1e1a300000000,
        0x4244f46b04000000,
        0x42d902d7bb380000,
        0x4390a741a4627800,
        0x44670a0f5040e504,
        0x45608b2a2c280291,
        0x467d30172aa1a2ef,
        0x47bbd5f0d7e40e06,
        0x491e7e04657a5501,
        0x4aa450218a861777,
        0x4c50ba3b268f4739,
        0x4e210ff60ec817c2,
        0x5016ccab0c4a25df,
        0x5233b49b3f7fecf1,
        0x5476d2bb6a4b10a5,
        0x56e19067d4d0a151,
        0x59739ae10e1db944,
        0x5c2e449fbffa6c54,
        0x5f10d07a891c58a1,
        0x621b1701de4eb925,
        0x654ed8d34e547314,
        0x68ad1c26db7d0dae,
        0x6c3432f814565a6d,
        0x6fe6ac3f7b919914,
        0x73c3aa61f30e9a19,
        0x77caa6dc578424f4,
        0x7bfd8d7b7390feef,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
        0xfff8000000000000,
    ),)


def _f64_from_bits(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits)))[0]


def _blind_amount(scaling: int, ante: int) -> float:
    """Port of `jackdaw_data::blind_amount(scaling, ante)` (LuaJIT `get_blind_amount`)."""
    row = _BLIND_AMOUNT_BITS[min(3, max(1, int(scaling))) - 1]
    index = min(len(row) - 1, max(0, int(ante) + 1))
    return _f64_from_bits(row[index])


def _stake_scaling_level(stake: int) -> int:
    stake_i = int(stake)
    if stake_i >= 6:
        return 3
    if stake_i >= 3:
        return 2
    return 1


def _boss_chip_mult(key: Any) -> float:
    if key == "bl_wall":
        return 4.0
    if key == "bl_final_vessel":
        return 6.0
    if key == "bl_needle":
        return 1.0
    return 2.0


def _boss_target_chips(
    snapshot: dict[str, Any],
    ante: int,
    key: Any = None,
    actual: float | None = None,
) -> float:
    if actual is not None and math.isfinite(float(actual)) and float(actual) > 0.0:
        return float(actual)
    scaling = _stake_scaling_level(int(snapshot.get("stake", 1) or 1))
    base = _blind_amount(scaling, max(1, int(ante)))
    if not math.isfinite(base):
        return 0.0
    mult = _boss_chip_mult(key) if key is not None else 2.0
    ante_scaling_raw = snapshot.get("ante_scaling", 1.0)
    ante_scaling = 1.0 if ante_scaling_raw is None else float(ante_scaling_raw)
    if not math.isfinite(ante_scaling):
        return 0.0
    return base * mult * ante_scaling


def _abs_log_scale(value: float) -> float:
    """v8 absolute score/chips/mult normalization: `log1p(max(x, 0)) / 16`."""
    return _log_scale(value, 16.0)


def _log_ratio_norm(a: float, b: float) -> float:
    """v8 delta / log-ratio normalization: `(log1p(a) - log1p(b)).clamp(-10, 10) / 5`."""
    diff = math.log1p(max(0.0, float(a))) - math.log1p(max(0.0, float(b)))
    return max(-10.0, min(10.0, diff)) / 5.0


def _snapshot_int(snapshot: dict[str, Any], key: str, default: int) -> int:
    raw = snapshot.get(key)
    return default if raw is None else int(raw)


def _snapshot_float(snapshot: dict[str, Any], key: str, default: float) -> float:
    raw = snapshot.get(key)
    return default if raw is None else float(raw)


def _interest_for_dollars(snapshot: dict[str, Any], dollars: int) -> float:
    """Dollar interest for `dollars`: `interest_amount * min(floor(d/5), cap/5)`."""
    if bool(snapshot.get("no_interest", False)):
        return 0.0
    interest_cap = _snapshot_int(snapshot, "interest_cap", 25)
    if interest_cap <= 0:
        return 0.0
    interest_amount = _snapshot_int(snapshot, "interest_amount", 1)
    ticks = min(
        math.floor(max(0, int(dollars)) / 5.0),
        float(interest_cap) / 5.0,
    )
    return float(interest_amount) * float(ticks)


def _interest_held(snapshot: dict[str, Any]) -> float:
    return _interest_for_dollars(snapshot, _snapshot_int(snapshot, "dollars", 0))


def _interest_loss_if_bought(
    snapshot: dict[str, Any], cost: int, is_rental: bool = False
) -> float:
    """Dollar interest lost by buying `cost` (+ round-end rental charge when `is_rental`)."""
    if bool(snapshot.get("no_interest", False)):
        return 0.0
    interest_cap = _snapshot_int(snapshot, "interest_cap", 25)
    if interest_cap <= 0:
        return 0.0
    curr = _interest_held(snapshot)
    dollars = _snapshot_int(snapshot, "dollars", 0)
    rental_deduction = (
        max(0, _snapshot_int(snapshot, "rental_rate", 3)) if is_rental else 0
    )
    after_dollars = max(0, dollars - max(0, int(cost)) - rental_deduction)
    after = _interest_for_dollars(snapshot, after_dollars)
    return max(0.0, curr - after)


def _encode_v8_global_extra(snapshot: dict[str, Any]) -> list[float]:
    joker_limit = max(1, _snapshot_int(snapshot, "joker_limit", 5))
    joker_count = len(snapshot.get("jokers") or [])
    joker_free = min(1.0, max(0.0, (joker_limit - joker_count) / float(joker_limit)))
    cons_limit = max(1, _snapshot_int(snapshot, "consumable_limit", 2))
    cons_count = len(snapshot.get("consumables") or [])
    cons_free = min(1.0, max(0.0, (cons_limit - cons_count) / float(cons_limit)))
    interest_cap = _snapshot_int(snapshot, "interest_cap", 25)
    dollars = _snapshot_int(snapshot, "dollars", 0)
    if bool(snapshot.get("no_interest", False)) or interest_cap <= 0:
        interest_progress = 0.0
    else:
        interest_progress = min(1.0, max(0.0, float(dollars) / float(interest_cap)))
    spendable = min(1.0, max(0.0, float(dollars % 5) / 5.0))
    return [joker_free, cons_free, interest_progress, spendable]


def _encode_v9_deck_extra(snapshot: dict[str, Any]) -> list[float]:
    """v9_all_deck GLOBAL[190..211]: 15 deck one-hots + 6 pure deck-rule scalars."""
    feats = [0.0] * (len(V9_DECK_KEYS) + 6)
    back = _norm_lower(snapshot.get("back"))
    for idx, key in enumerate(V9_DECK_KEYS):
        if back == key:
            feats[idx] = 1.0
            break
    feats[15] = 1.0 if bool(snapshot.get("no_interest", False)) else 0.0
    feats[16] = _clamp_finite(_snapshot_float(snapshot, "ante_scaling", 1.0) / 2.0, 0.0, 4.0)
    feats[17] = float(max(0, min(4, _snapshot_int(snapshot, "money_per_hand", 1)))) / 2.0
    feats[18] = float(max(0, min(4, _snapshot_int(snapshot, "money_per_discard", 0))))
    feats[19] = _clamp01(_snapshot_float(snapshot, "spectral_rate", 0.0) / 2.0)
    feats[20] = 1.0 if back in ("b_plasma", "plasma deck") else 0.0
    return feats


def _clamp01(value: float) -> float:
    return _clamp_finite(value, 0.0, 1.0)


def _clamp_finite(value: float, low: float, high: float) -> float:
    v = float(value)
    if math.isnan(v):
        return float(low)
    # Match Rust `f64::clamp` exactly, including preserving -0.0 when in range
    # (min/max would return +0.0 and flip the sign bit).
    if v < float(low):
        return float(low)
    if v > float(high):
        return float(high)
    return v


def _log_scale(value: float, scale: float = 10.0) -> float:
    return math.log1p(max(0.0, float(value))) / scale


def _norm_lower(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _edition_id(value: Any) -> int:
    return _EDITION_TO_ID.get(_norm_lower(value), 0)


def _enhancement_id(value: Any) -> int:
    key = _norm_lower(value)
    if not key:
        return 0
    return _ENHANCEMENT_TO_ID.get(key, _ENHANCEMENT_UNKNOWN)


def _seal_id(value: Any) -> int:
    return _SEAL_TO_ID.get(_norm_lower(value), 0)


def _rank_id(rank: Any) -> int:
    val = _RANK_VALUE.get(str(rank))
    return int(val) if val is not None else 0


def _suit_id(suit: Any) -> int:
    idx = _SUIT_INDEX.get(str(suit))
    return int(idx) + 1 if idx is not None else 0


def _item_id(card: dict[str, Any]) -> int:
    return int(ITEM_KEY_TO_ID.get(str(card.get("key", "")), 0))


def _subtype_for_item(card: dict[str, Any], default: int = SUBTYPE_NONE) -> int:
    set_name = card.get("set")
    if set_name is not None:
        normalized = str(set_name).strip().lower()
        if normalized:
            return _SUBTYPE_BY_SET.get(normalized, SUBTYPE_NONE)
    key = str(card.get("key", ""))
    if key.startswith("j_"):
        return SUBTYPE_JOKER
    if key.startswith("c_"):
        if key in _GHOST_SPECTRAL_KEYS:
            return SUBTYPE_SPECTRAL
        return SUBTYPE_TAROT
    if key.startswith("v_"):
        return SUBTYPE_VOUCHER
    if key.startswith("p_"):
        return SUBTYPE_BOOSTER
    return default


def _encode_hand_card(card: dict[str, Any]) -> tuple[list[float], list[int]]:
    is_stone = _norm_lower(card.get("enhancement")) == "m_stone"
    rank = None if is_stone else card.get("rank")
    suit = None if is_stone else card.get("suit")
    feats = [
        _clamp01(float(_RANK_VALUE.get(str(rank), 0.0)) / 14.0),
        1.0 if suit == "Hearts" else 0.0,
        1.0 if suit == "Diamonds" else 0.0,
        1.0 if suit == "Clubs" else 0.0,
        1.0 if suit == "Spades" else 0.0,
        min(1.0, max(0.0, float(card.get("base_chips", 0.0)) / 50.0)),
        1.0 if card.get("debuffed") else 0.0,
        1.0 if card.get("forced_selection") else 0.0,
    ]
    cats = [
        0,
        SUBTYPE_PLAYING_CARD,
        _rank_id(rank),
        _suit_id(suit),
        _edition_id(card.get("edition")),
        _enhancement_id(card.get("enhancement")),
        _seal_id(card.get("seal")),
    ]
    return feats, cats


def _ability_float(item: dict[str, Any], key: str) -> float:
    raw = item.get(key)
    return 0.0 if raw is None else float(raw)


def _extra_summary(extra: Any) -> tuple[float, float]:
    if extra is None:
        return 0.0, 0.0
    if isinstance(extra, bool):
        num = 1.0 if extra else 0.0
    elif isinstance(extra, (int, float)):
        num = float(extra)
    elif isinstance(extra, dict):
        num = 0.0
        for key in sorted(extra):
            value = extra[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                num += float(value)
    else:
        num = 0.0
    return _clamp_finite(_log_scale(max(0.0, num), 4.0), 0.0, 3.0), 1.0


def _joker_ability_feats(item: dict[str, Any]) -> list[float]:
    """28-dim F2 public joker ability vector (append-only v10 feature block)."""
    extra_feat, extra_present = _extra_summary(item.get("extra"))
    todo_raw = item.get("to_do_poker_hand")
    todo_idx: int | None = None
    if todo_raw is not None:
        todo_key = str(todo_raw)
        if todo_key in POKER_HAND_NAMES:
            todo_idx = POKER_HAND_NAMES.index(todo_key)
    todo_valid = 1.0 if todo_idx is not None else 0.0
    todo_id = (float(todo_idx) + 1.0) / 12.0 if todo_idx is not None else 0.0
    invis = _ability_float(item, "invis_rounds")
    caino = _ability_float(item, "caino_xmult")
    yorick = _ability_float(item, "yorick_discards")
    burnt = _ability_float(item, "burnt_hand")
    loyalty = _ability_float(item, "loyalty_remaining")
    return [
        _clamp_finite(_ability_float(item, "mult") / 30.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "h_mult") / 30.0, 0.0, 3.0),
        _clamp_finite(_log_scale(_ability_float(item, "h_x_mult"), 2.0), 0.0, 3.0),
        _clamp_finite(_ability_float(item, "h_dollars") / 10.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "p_dollars") / 10.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "t_mult") / 30.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "t_chips") / 100.0, 0.0, 2.5),
        _clamp_finite(
            _log_scale(max(0.0, max(1.0, _ability_float(item, "x_mult")) - 1.0), 2.0),
            0.0,
            3.0,
        ),
        _clamp_finite(_ability_float(item, "h_size") / 10.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "d_size") / 10.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "extra_value") / 10.0, 0.0, 3.0),
        _clamp_finite(_ability_float(item, "perma_bonus") / 50.0, 0.0, 2.0),
        _clamp_finite(_ability_float(item, "bonus") / 50.0, 0.0, 2.0),
        _clamp_finite(_ability_float(item, "hands_played_at_create") / 40.0, 0.0, 2.0),
        1.0 if item.get("forced_selection") else 0.0,
        _clamp_finite(invis / 5.0, 0.0, 2.0),
        _clamp_finite(
            _log_scale(max(0.0, max(1.0, caino) - 1.0), 2.0),
            0.0,
            3.0,
        ),
        _clamp_finite(yorick / 20.0, 0.0, 2.0),
        _clamp_finite(burnt / 5.0, 0.0, 2.0),
        _clamp_finite(loyalty / 10.0, 0.0, 2.0),
        todo_valid,
        todo_id,
        1.0 if item.get("couponed") else 0.0,
        1.0 if item.get("played_this_ante") else 0.0,
        1.0 if item.get("perma_debuff") else 0.0,
        1.0 if item.get("queue_negative_removal") else 0.0,
        extra_feat,
        extra_present,
    ]


def _pack_joker_func_feats(item: dict[str, Any]) -> list[float]:
    """5-dim F3 pack Joker functional stats (matches shop joker features 1..5)."""
    x_mult_val = max(1.0, float(item.get("x_mult_val", 1.0) or 1.0))
    return [
        _clamp_finite(_ability_float(item, "chips_val") / 100.0, 0.0, 2.5),
        _clamp_finite(_ability_float(item, "mult_val") / 30.0, 0.0, 3.0),
        _clamp_finite(_log_scale(max(0.0, x_mult_val - 1.0), 2.0), 0.0, 3.0),
        1.0 if item.get("is_scaling") else 0.0,
        min(3.0, _log_scale(max(0.0, float(item.get("scaling_counter", 0.0) or 0.0)), 4.0)),
    ]


def _encode_joker(
    joker: dict[str, Any],
    *,
    v8: bool = False,
    v10: bool = False,
    drop_delta: list[float] | None = None,
) -> tuple[list[float], list[int]]:
    chips_val = float(joker.get("chips_val", 0.0))
    mult_val = float(joker.get("mult_val", 0.0))
    x_mult_val = max(1.0, float(joker.get("x_mult_val", 1.0)))
    feats = [
        min(2.5, max(0.0, chips_val / 100.0)),
        min(3.0, max(0.0, mult_val / 30.0)),
        min(3.0, _log_scale(max(0.0, x_mult_val - 1.0), 2.0)),
        1.0 if joker.get("is_scaling") else 0.0,
        min(3.0, _log_scale(max(0.0, float(joker.get("scaling_counter", 0.0))), 4.0)),
        min(1.0, max(0.0, float(joker.get("sell_cost", 0)) / 15.0)),
        1.0 if joker.get("debuffed") else 0.0,
        1.0 if joker.get("eternal") else 0.0,
        1.0 if joker.get("perishable") else 0.0,
        1.0 if joker.get("rental") else 0.0,
        min(1.0, max(0.0, float(joker.get("perish_tally", 0.0) or 0.0) / 5.0)),
    ]
    if v8:
        d = list(drop_delta) if drop_delta is not None else [0.0, 0.0, 0.0]
        while len(d) < 3:
            d.append(0.0)
        feats.extend([float(d[0]), float(d[1]), float(d[2]), 0.0])
    if v10:
        feats.extend(_joker_ability_feats(joker))
    cats = [
        _item_id(joker),
        SUBTYPE_JOKER,
        0,
        0,
        _edition_id(joker.get("edition")),
        0,
        0,
    ]
    return feats, cats


def _encode_consumable(cons: dict[str, Any]) -> tuple[list[float], list[int]]:
    feats = [min(1.0, max(0.0, float(cons.get("sell_cost", 0)) / 10.0))]
    cats = [
        _item_id(cons),
        _subtype_for_item(cons, default=SUBTYPE_TAROT),
        0,
        0,
        0,
        0,
        0,
    ]
    return feats, cats


def _encode_shop_item(
    item: dict[str, Any],
    *,
    subtype_override: int | None = None,
    v8: bool = False,
    v10: bool = False,
    deltas: list[float] | None = None,
    interest_loss: float = 0.0,
) -> tuple[list[float], list[int]]:
    subtype = subtype_override if subtype_override is not None else _subtype_for_item(item)
    is_joker = subtype == SUBTYPE_JOKER
    feats = [
        min(1.0, max(0.0, float(item.get("cost", 0)) / 15.0)),
        min(2.5, max(0.0, float(item.get("chips_val", 0.0)) / 100.0)) if is_joker else 0.0,
        min(3.0, max(0.0, float(item.get("mult_val", 0.0)) / 30.0)) if is_joker else 0.0,
        (
            min(3.0, _log_scale(max(0.0, max(1.0, float(item.get("x_mult_val", 1.0))) - 1.0), 2.0))
            if is_joker
            else 0.0
        ),
        1.0 if (is_joker and item.get("is_scaling")) else 0.0,
        (
            min(3.0, _log_scale(max(0.0, float(item.get("scaling_counter", 0.0))), 4.0))
            if is_joker
            else 0.0
        ),
        1.0 if subtype == SUBTYPE_VOUCHER else 0.0,
        1.0 if subtype == SUBTYPE_BOOSTER else 0.0,
        1.0 if (is_joker and item.get("eternal")) else 0.0,
        1.0 if (is_joker and item.get("perishable")) else 0.0,
        1.0 if (is_joker and item.get("rental")) else 0.0,
        (
            min(1.0, max(0.0, float(item.get("perish_tally", 0.0) or 0.0) / 5.0))
            if is_joker
            else 0.0
        ),
    ]
    if v8:
        d = list(deltas) if deltas is not None else [0.0, 0.0, 0.0]
        while len(d) < 3:
            d.append(0.0)
        feats.extend([float(d[0]), float(d[1]), float(d[2]), float(interest_loss)])
    if v10:
        if is_joker:
            feats.extend(_joker_ability_feats(item))
        else:
            feats.extend([0.0] * JOKER_ABILITY_FEAT_DIM)
    cats = [
        _item_id(item),
        subtype,
        0,
        0,
        _edition_id(item.get("edition")),
        0,
        0,
    ]
    return feats, cats


def _encode_pack_card(
    item: dict[str, Any],
    *,
    v8: bool = False,
    v10: bool = False,
    deltas: list[float] | None = None,
) -> tuple[list[float], list[int]]:
    if item.get("is_playing_card"):
        subtype = SUBTYPE_PLAYING_CARD
    else:
        set_name = item.get("set")
        is_item = set_name is not None or "key" in item
        subtype = (
            _subtype_for_item(item, default=SUBTYPE_PLAYING_CARD)
            if is_item
            else SUBTYPE_PLAYING_CARD
        )
    is_playing_card = subtype == SUBTYPE_PLAYING_CARD
    is_stone = is_playing_card and _norm_lower(item.get("enhancement")) == "m_stone"
    rank = item.get("rank") if (is_playing_card and not is_stone) else None
    suit = item.get("suit") if (is_playing_card and not is_stone) else None
    feats = [
        _clamp01(float(_RANK_VALUE.get(str(rank), 0.0)) / 14.0) if is_playing_card else 0.0,
        1.0 if (is_playing_card and suit == "Hearts") else 0.0,
        1.0 if (is_playing_card and suit == "Diamonds") else 0.0,
        1.0 if (is_playing_card and suit == "Clubs") else 0.0,
        1.0 if (is_playing_card and suit == "Spades") else 0.0,
        min(1.0, max(0.0, float(item.get("base_chips", 0.0)) / 50.0)) if is_playing_card else 0.0,
        1.0 if not is_playing_card else 0.0,
        1.0 if (subtype == SUBTYPE_JOKER and item.get("eternal")) else 0.0,
        1.0 if (subtype == SUBTYPE_JOKER and item.get("perishable")) else 0.0,
        1.0 if (subtype == SUBTYPE_JOKER and item.get("rental")) else 0.0,
        (
            min(1.0, max(0.0, float(item.get("perish_tally", 0.0) or 0.0) / 5.0))
            if subtype == SUBTYPE_JOKER
            else 0.0
        ),
    ]
    if v8:
        d = list(deltas) if deltas is not None else [0.0, 0.0, 0.0]
        while len(d) < 3:
            d.append(0.0)
        feats.extend([float(d[0]), float(d[1]), float(d[2]), 0.0])
    if v10:
        if subtype == SUBTYPE_JOKER:
            feats.extend(_pack_joker_func_feats(item))
            feats.extend(_joker_ability_feats(item))
        else:
            feats.extend([0.0] * (PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM))
    cats = [
        _item_id(item) if not is_playing_card else 0,
        subtype,
        _rank_id(rank) if is_playing_card else 0,
        _suit_id(suit) if is_playing_card else 0,
        _edition_id(item.get("edition")),
        _enhancement_id(item.get("enhancement")),
        _seal_id(item.get("seal")),
    ]
    return feats, cats


def _encode_boss_context(
    snapshot: dict[str, Any],
    *,
    v8: bool = False,
    v10: bool = False,
    combat: dict[str, Any] | None = None,
) -> list[float]:
    """`[BOSS]` singleton token: active/upcoming boss identity + blind flags."""
    feats = [0.0] * (78 if v10 else (75 if v8 else 64))
    blind_raw = snapshot.get("blind")
    blind = blind_raw if isinstance(blind_raw, dict) else {}
    upcoming = snapshot.get("upcoming_boss_key")
    if upcoming:
        idx = _BOSS_KEY_TO_INDEX.get(str(upcoming))
        if idx is not None:
            feats[28 + idx] = 1.0
        feats[62] = 1.0
    active_key = blind.get("key")
    if active_key:
        idx = _BOSS_KEY_TO_INDEX.get(str(active_key))
        if idx is not None:
            feats[idx] = 1.0
    feats[56] = 1.0 if blind.get("is_boss") else 0.0
    feats[57] = 1.0 if blind.get("disabled") else 0.0
    feats[58] = 1.0 if blind_raw is not None else 0.0
    slot = snapshot.get("blind_on_deck")
    if slot == "Small":
        feats[59] = 1.0
    elif slot == "Big":
        feats[60] = 1.0
    elif slot == "Boss":
        feats[61] = 1.0
    if v8:
        in_play = str(snapshot.get("phase", "")) == "selecting_hand"
        play_combat = combat if in_play else None
        if play_combat is not None:
            expected_score = float(play_combat.get("expected_score", 0.0) or 0.0)
            best_chips = float(play_combat.get("best_chips", 0.0) or 0.0)
            best_mult = float(play_combat.get("best_mult", 0.0) or 0.0)
            feats[64] = _abs_log_scale(best_chips)
            feats[65] = _abs_log_scale(best_mult)
            blind_chips = float(snapshot.get("blind_chips", 0.0) or 0.0)
            current_chips = float(snapshot.get("chips", 0.0) or 0.0)
            feats[66] = (
                1.0
                if blind_chips > 0.0
                and current_chips + expected_score >= blind_chips
                else 0.0
            )
            chips_remaining = max(0.0, blind_chips - float(snapshot.get("chips", 0.0) or 0.0))
            hands_left = max(1.0, float(snapshot.get("hands_left", 1) or 1))
            per_hand = chips_remaining / hands_left
            feats[67] = _log_ratio_norm(expected_score, chips_remaining)
            feats[68] = _log_ratio_norm(expected_score, per_hand)
        active_blind = blind if blind.get("is_boss") else None
        active_key_v = active_blind.get("key") if active_blind else None
        if active_key_v == "":
            active_key_v = None
        upcoming_key_v = snapshot.get("upcoming_boss_key")
        if upcoming_key_v == "":
            upcoming_key_v = None
        actual_curr = None
        if active_blind is not None:
            cr = float(active_blind.get("chips_required", 0.0) or 0.0)
            if cr > 0.0:
                actual_curr = cr
        curr_key = active_key_v or upcoming_key_v
        ante_raw = int(snapshot.get("ante", 1) or 0)
        ante = max(1, ante_raw)
        curr_chips = _boss_target_chips(snapshot, ante, curr_key, actual_curr)
        next_chips = _boss_target_chips(snapshot, ante + 1, None, None)
        if ante == 8:
            ante8_key, ante8_actual = curr_key, actual_curr
        else:
            ante8_key, ante8_actual = None, None
        ante8_chips = _boss_target_chips(snapshot, 8, ante8_key, ante8_actual)
        feats[69] = _abs_log_scale(curr_chips)
        feats[70] = _abs_log_scale(next_chips)
        feats[71] = _abs_log_scale(ante8_chips)
        if play_combat is not None:
            expected_score = float(play_combat.get("expected_score", 0.0) or 0.0)
            feats[72] = _log_ratio_norm(expected_score, curr_chips)
            feats[73] = _log_ratio_norm(expected_score, next_chips)
        feats[74] = min(1.0, max(0.0, (8.0 - float(ante_raw)) / 8.0))
    if v10:
        for offset, key in enumerate(
            ("orbital_hand_small", "orbital_hand_big", "orbital_hand_boss")
        ):
            hand = snapshot.get(key)
            if hand is not None and str(hand) in POKER_HAND_NAMES:
                feats[75 + offset] = (
                    float(POKER_HAND_NAMES.index(str(hand))) + 1.0
                ) / 12.0
    return feats


def _encode_hand_levels_context(
    snapshot: dict[str, Any],
    *,
    v8: bool = False,
) -> list[float]:
    """`[HAND_LEVELS]` singleton token: 12 poker hands x (level, scaling, played, round)."""
    feats = [0.0] * (84 if v8 else 60)
    poker_hands = snapshot.get("poker_hands") or []
    round_played = snapshot.get("round_played_hands") or []
    for h_idx in range(12):
        base = h_idx * 4
        if h_idx < len(poker_hands):
            h = poker_hands[h_idx] or {}
            level = float(h.get("level", 1))
            feats[base] = min(2.0, max(0.0, level - 1.0) / 8.0)
            chips = float(h.get("chips", 0.0))
            mult = float(h.get("mult", 0.0))
            feats[base + 1] = min(3.0, _log_scale(max(0.0, chips * mult), 12.0))
            feats[base + 2] = min(1.5, max(0.0, float(h.get("played", 0))) / 20.0)
            if v8:
                feats[60 + h_idx * 2] = _abs_log_scale(chips)
                feats[60 + h_idx * 2 + 1] = _abs_log_scale(mult)
        if h_idx < len(round_played) and round_played[h_idx]:
            feats[base + 3] = 1.0
    most_played = snapshot.get("most_played_hand")
    if most_played is not None:
        try:
            feats[48 + POKER_HAND_NAMES.index(str(most_played))] = 1.0
        except ValueError:
            pass
    return feats


_LN_4: float = 1.3862943611198906  # ln(4), shared literal with Rust for bit parity


def _suit_shape_derived(
    raw_counts: list[float], denom: float
) -> tuple[list[float], int, float, float, float, float]:
    """Derived suit-shape stats: fractions, dominant index, max/min/spread, entropy."""
    vals = [float(raw_counts[i]) if i < len(raw_counts) else 0.0 for i in range(4)]
    fracs = [min(1.5, vals[i] / denom) for i in range(4)]
    total = vals[0] + vals[1] + vals[2] + vals[3]
    best_i = 0
    for i in range(1, 4):
        if vals[i] > vals[best_i]:
            best_i = i
    max_f = max(fracs)
    min_f = min(fracs)
    spread = max_f - min_f
    entropy = 0.0
    if total > 0.0:
        for i in range(4):
            p = vals[i] / total
            if p > 0.0:
                entropy -= p * math.log(p)
        entropy = max(0.0, min(1.0, entropy / _LN_4))
    return fracs, best_i, max_f, min_f, spread, entropy


def _encode_deck_summary_context(
    snapshot: dict[str, Any],
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    *,
    v8: bool = False,
) -> list[float]:
    """`[DECK_SUMMARY]` singleton token: deck composition, hand size, suit-shape stats."""
    feats = [0.0] * (DECK_SUMMARY_FEAT_DIM_V8 if v8 else DECK_SUMMARY_FEAT_DIM)
    ds = snapshot.get("deck_summary") or {}
    deck_tot = max(1.0, float(snapshot.get("deck_total", 52)))
    deck_rem = max(1.0, float(snapshot.get("deck_remaining", 0)))
    suit_counts = ds.get("suit_counts") or [0, 0, 0, 0]
    full_fracs, full_dom, full_max, full_min, full_spread, full_entropy = (
        _suit_shape_derived(list(suit_counts), deck_tot)
    )
    for i in range(4):
        feats[i] = full_fracs[i]
    deck_stat_keys = (
        "face_cards",
        "aces",
        "enhanced_cards",
        "steel_cards",
        "glass_cards",
        "gold_cards",
        "edition_cards",
        "seal_cards",
    )
    for k_i, k_name in enumerate(deck_stat_keys):
        feats[4 + k_i] = min(1.5, float(ds.get(k_name, 0)) / deck_tot)
    full_ranks = ds.get("full_deck_rank_counts") or []
    for i in range(13):
        val = float(full_ranks[i]) if i < len(full_ranks) else 0.0
        feats[12 + i] = min(1.5, val / deck_tot)
    rem_suits = ds.get("remaining_suit_counts") or []
    rem_fracs, _rem_dom, rem_max, rem_min, rem_spread, rem_entropy = _suit_shape_derived(
        list(rem_suits), deck_rem
    )
    for i in range(4):
        feats[25 + i] = rem_fracs[i]
    rem_ranks = ds.get("remaining_rank_counts") or []
    for i in range(13):
        val = float(rem_ranks[i]) if i < len(rem_ranks) else 0.0
        feats[29 + i] = min(1.5, val / deck_rem)
    feats[42] = min(1.5, float(snapshot.get("deck_remaining", 0)) / deck_tot)
    feats[43] = min(2.0, float(snapshot.get("hand_size", 8)) / 12.0)
    # Derived full-deck suit shape (48..63): dominant suit one-hot, deviation from the
    # uniform 25% share, max/min/spread, normalized entropy; remaining draw-pile shape.
    if sum(float(suit_counts[i]) if i < len(suit_counts) else 0.0 for i in range(4)) > 0.0:
        feats[48 + full_dom] = 1.0
    for i in range(4):
        feats[52 + i] = full_fracs[i] - 0.25
    feats[56] = full_max
    feats[57] = full_min
    feats[58] = full_spread
    feats[59] = full_entropy
    feats[60] = rem_max
    feats[61] = rem_min
    feats[62] = rem_spread
    feats[63] = rem_entropy
    # v5 discard counterfactual scalars (64..65): passed in via combat hint only;
    # sentinel 0 when combat/discard is unavailable.
    if combat is not None:
        blind_chips = max(1.0, float(snapshot.get("blind_chips", 0.0) or 0.0))
        best_discard_ev = max(0.0, float(combat.get("best_discard_ev", 0.0) or 0.0))
        feats[64] = min(2.0, best_discard_ev / blind_chips)
        upgrade_prob = float(combat.get("discard_upgrade_prob", 0.0) or 0.0)
        feats[65] = min(1.0, max(0.0, upgrade_prob))
    # v6 active/upcoming boss impact scalars (66..67): passed in via boss_impact only;
    # sentinel 0 when boss_impact is unavailable.
    if boss_impact is not None:
        score_ratio = float(boss_impact.get("boss_score_ratio", 0.0) or 0.0)
        hands_ratio = float(boss_impact.get("boss_expected_hands_ratio", 0.0) or 0.0)
        feats[66] = min(2.0, max(0.0, score_ratio))
        feats[67] = min(4.0, max(0.0, hands_ratio))
    if v8:
        def _count(key: str, idx: int) -> float:
            arr = ds.get(key) or []
            return float(arr[idx]) if idx < len(arr) else 0.0

        for i in range(8):
            feats[68 + i] = min(1.5, _count("full_enhancement_counts", i) / deck_tot)
        for i in range(4):
            feats[76 + i] = min(1.5, _count("full_seal_counts", i) / deck_tot)
        for i in range(4):
            feats[80 + i] = min(1.5, _count("full_edition_counts", i) / deck_tot)
        for i in range(8):
            feats[84 + i] = min(
                1.5, _count("remaining_enhancement_counts", i) / deck_rem
            )
        for i in range(4):
            feats[92 + i] = min(1.5, _count("remaining_seal_counts", i) / deck_rem)
        for i in range(4):
            feats[96 + i] = min(1.5, _count("remaining_edition_counts", i) / deck_rem)
    return feats


def _encode_vouchers_context(snapshot: dict[str, Any]) -> tuple[list[float], bool]:
    """`[VOUCHERS]` singleton token: owned permanent vouchers multi-hot + count."""
    feats = [0.0] * VOUCHER_FEAT_DIM
    used_vouchers = snapshot.get("used_vouchers") or []
    has_any = False
    count = 0
    for v_key in used_vouchers:
        if v_key is None or str(v_key) == "":
            continue
        has_any = True
        count += 1
        v_idx = _VOUCHER_KEY_TO_INDEX.get(str(v_key))
        if v_idx is not None:
            feats[v_idx] = 1.0
    feats[len(VOUCHER_KEYS)] = min(2.0, float(count) / 8.0)
    return feats, has_any


def _encode_tags_context(snapshot: dict[str, Any]) -> tuple[list[float], bool]:
    """`[TAGS]` singleton token: held tags + BlindSelect skip-preview tags multi-hot."""
    feats = [0.0] * TAG_FEAT_DIM
    has_any = False
    tag_offset = len(TAG_KEYS)
    for t_key in snapshot.get("held_tags") or []:
        if t_key is None or str(t_key) == "":
            continue
        has_any = True
        t_idx = _TAG_KEY_TO_INDEX.get(str(t_key))
        if t_idx is not None:
            feats[t_idx] = 1.0
    for t_key in snapshot.get("blind_tags") or []:
        if t_key is None or str(t_key) == "":
            continue
        has_any = True
        t_idx = _TAG_KEY_TO_INDEX.get(str(t_key))
        if t_idx is not None:
            feats[tag_offset + t_idx] = 1.0
    return feats, has_any


def _encode_stake_modifier_feats(snapshot: dict[str, Any]) -> list[float]:
    """v7 `G.GAME.modifiers` flags (5 scalars appended after the solver hints)."""
    scaling = float(snapshot.get("stake_scaling", 0.0) or 0.0)
    return [
        1.0 if snapshot.get("no_blind_reward_small") else 0.0,
        min(1.0, max(0.0, scaling / 3.0)),
        1.0 if snapshot.get("enable_eternals_in_shop") else 0.0,
        1.0 if snapshot.get("enable_perishables_in_shop") else 0.0,
        1.0 if snapshot.get("enable_rentals_in_shop") else 0.0,
    ]


def encode_entity_tokens(
    snapshot: dict[str, Any],
    *,
    global_feats: list[float] | Any | None = None,
    solver_feats: list[float] | None = None,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    obs_version: str = "v7",
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode `snapshot` into `(global, groups, cat_ids, pad_mask)` token arrays.

    `pad_mask` is length `TOKEN_SEQ_LEN` with `True` for empty/padded slots (index 0, the
    GLOBAL token, is always `False`). `[VOUCHERS]` / `[TAGS]` stay masked when their
    source fields are all empty. `cat_ids` has shape `[ENTITY_SLOTS, NUM_CAT_FIELDS]` in
    `CAT_FIELDS` order, aligned with the flattened group order
    `hand -> jokers -> consumables -> shop -> pack -> boss -> hand_levels -> deck_summary
    -> vouchers -> tags` (context groups carry zero catalog IDs).
    """
    version = normalize_obs_version(obs_version)
    is_v10 = version == OBS_VERSION_V10
    is_v9 = version in (OBS_VERSION_V9, OBS_VERSION_V10)
    v8 = version in (OBS_VERSION_V8, OBS_VERSION_V9, OBS_VERSION_V10)
    dims = GROUP_DIMS_V10 if is_v10 else (GROUP_DIMS_V8 if v8 else GROUP_DIMS)
    if global_feats is None:
        g, _ent, _pad, _amask = encode_state(snapshot, {})
    else:
        g = list(global_feats)
    if len(g) < GLOBAL_DIM:
        g = g + [0.0] * (GLOBAL_DIM - len(g))
    g = g[:GLOBAL_DIM]
    s_feats = (
        list(solver_feats)
        if solver_feats is not None
        else encode_solver_feats(snapshot, combat)
    )

    phys = physics if isinstance(physics, dict) else {}

    def _delta(key: str, idx: int) -> float:
        arr = phys.get(key) or []
        if idx < len(arr):
            return float(arr[idx])
        return 0.0

    groups: dict[str, list[list[float]]] = {name: [] for name in TOKEN_GROUPS}
    group_cats: dict[str, list[list[int]]] = {name: [] for name in TOKEN_GROUPS}
    dropped: dict[str, int] = {name: 0 for name in TOKEN_GROUPS}

    def push(group: str, feats: list[float], cat_ids: list[int]) -> None:
        if len(groups[group]) >= GROUP_MAX_SLOTS[group]:
            dropped[group] += 1
            _TRUNCATION_COUNTERS[group] += 1
            return
        width = dims[group]
        row = list(feats[:width]) + [0.0] * max(0, width - len(feats))
        groups[group].append(row[:width])
        group_cats[group].append(list(cat_ids[:NUM_CAT_FIELDS]))

    for card in snapshot.get("hand", []):
        feats, c = _encode_hand_card(card)
        push("hand", feats, c)
    for j_idx, joker in enumerate(snapshot.get("jokers", [])):
        drop_delta = None
        if v8:
            drop_delta = [
                _delta("joker_drop_delta_score", j_idx),
                _delta("joker_drop_delta_chips", j_idx),
                _delta("joker_drop_delta_mult", j_idx),
            ]
        feats, c = _encode_joker(joker, v8=v8, v10=is_v10, drop_delta=drop_delta)
        push("jokers", feats, c)
    for cons in snapshot.get("consumables", []):
        feats, c = _encode_consumable(cons)
        push("consumables", feats, c)
    shop_slot = 0

    def push_shop(item: dict[str, Any], subtype_override: int | None = None) -> None:
        nonlocal shop_slot
        deltas = None
        interest_loss = 0.0
        if v8:
            deltas = [
                _delta("shop_delta_score", shop_slot),
                _delta("shop_delta_chips", shop_slot),
                _delta("shop_delta_mult", shop_slot),
            ]
            interest_loss = _interest_loss_if_bought(
                snapshot,
                int(item.get("cost", 0) or 0),
                bool(item.get("rental")),
            )
        feats, c = _encode_shop_item(
            item,
            subtype_override=subtype_override,
            v8=v8,
            v10=is_v10,
            deltas=deltas,
            interest_loss=interest_loss,
        )
        push("shop", feats, c)
        shop_slot += 1

    for item in snapshot.get("shop_items", []):
        push_shop(item)
    for voucher in snapshot.get("shop_vouchers", []):
        push_shop(voucher, SUBTYPE_VOUCHER)
    for booster in snapshot.get("shop_boosters", []):
        push_shop(booster, SUBTYPE_BOOSTER)
    for p_idx, card in enumerate(snapshot.get("pack_cards", [])):
        deltas = None
        if v8:
            deltas = [
                _delta("pack_delta_score", p_idx),
                _delta("pack_delta_chips", p_idx),
                _delta("pack_delta_mult", p_idx),
            ]
        feats, c = _encode_pack_card(card, v8=v8, v10=is_v10, deltas=deltas)
        push("pack", feats, c)
    zero_cats = [0] * NUM_CAT_FIELDS
    push(
        "boss",
        _encode_boss_context(snapshot, v8=v8, v10=is_v10, combat=combat),
        zero_cats,
    )
    push("hand_levels", _encode_hand_levels_context(snapshot, v8=v8), zero_cats)
    push(
        "deck_summary",
        _encode_deck_summary_context(snapshot, combat, boss_impact, v8=v8),
        zero_cats,
    )
    voucher_feats, has_vouchers = _encode_vouchers_context(snapshot)
    if has_vouchers:
        push("vouchers", voucher_feats, zero_cats)
    tag_feats, has_tags = _encode_tags_context(snapshot)
    if has_tags:
        push("tags", tag_feats, zero_cats)

    padded_groups: dict[str, list[list[float]]] = {}
    pad_mask: list[bool] = [False]  # GLOBAL token never masked
    cats: list[list[int]] = []
    for name in TOKEN_GROUPS:
        width = dims[name]
        max_slots = GROUP_MAX_SLOTS[name]
        rows = groups[name]
        real_count = len(rows)
        while len(rows) < max_slots:
            rows.append([0.0] * width)
        padded_groups[name] = rows
        pad_mask.extend([i >= real_count for i in range(max_slots)])
        c_rows = group_cats[name]
        while len(c_rows) < max_slots:
            c_rows.append([0] * NUM_CAT_FIELDS)
        cats.extend(c_rows[:max_slots])

    cats = cats[:ENTITY_SLOTS]

    global_out = g + s_feats + _encode_stake_modifier_feats(snapshot)
    if v8:
        global_out = global_out + _encode_v8_global_extra(snapshot)
    if is_v9:
        global_out = global_out + _encode_v9_deck_extra(snapshot)
    total_dropped = sum(dropped.values())
    return {
        "global": global_out,
        "groups": padded_groups,
        "cat_ids": cats,
        "pad_mask": pad_mask,
        "truncation": {
            "counts": dropped,
            "total": total_dropped,
        },
    }


__all__ = [
    "CAT_FIELDS",
    "CAT_VOCAB",
    "CONTEXT_GROUPS",
    "DECK_SUMMARY_FEAT_DIM_V8",
    "ENTITY_SLOTS",
    "ENTITY_SLOTS_V1",
    "ENTITY_SLOTS_V2",
    "ENTITY_TOKEN_GROUPS",
    "GLOBAL_TOKEN_DIM_V8",
    "GLOBAL_TOKEN_DIM_V9",
    "GROUP_DIMS_V8",
    "GROUP_FLAT_DIM_V8",
    "GROUP_FLAT_OFFSETS_V8",
    "OBS_VERSION",
    "OBS_VERSION_V7",
    "OBS_VERSION_V8",
    "OBS_VERSION_V9",
    "OBS_VERSION_V10",
    "JOKER_ABILITY_FEAT_DIM",
    "PACK_JOKER_FUNC_FEAT_DIM",
    "BOSS_ORBITAL_FEAT_DIM",
    "GROUP_DIMS_V10",
    "GROUP_FLAT_DIM_V10",
    "GROUP_FLAT_OFFSETS_V10",
    "GLOBAL_TOKEN_DIM_V10",
    "POKER_HAND_NAMES",
    "PHYSICS_SUMMARY_DIM",
    "PHYSICS_SUMMARY_FIELDS",
    "PHYSICS_SUMMARY_INDEX",
    "GLOBAL_TOKEN_DIM",
    "V9_DECK_KEYS",
    "GROUP_DIMS",
    "GROUP_MAX_SLOTS",
    "NUM_CAT_FIELDS",
    "TAG_FEAT_DIM",
    "TOKEN_GROUPS",
    "TOKEN_SEQ_LEN",
    "VOUCHER_FEAT_DIM",
    "encode_entity_tokens",
    "global_token_dim_for_version",
    "group_dims_for_version",
    "normalize_obs_version",
    "reset_truncation_counters",
    "truncation_counters",
]
