"""Single source of truth for entity-token `obs_version` tokens and layouts.

Every active consumer (training modules, review/strategy modules, and CLI scripts)
derives canonical version spellings, valid CLI choices, global token dims, group
dims, and flat group offsets from this module. `token_encoder` re-exports the
public obs-domain names for backward-compatible imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from balatro_fsd.training.vocab import GLOBAL_DIM, TAG_KEYS, VOUCHER_KEYS

# ---------------------------------------------------------------------------
# Canonical version tokens & accepted spellings
# ---------------------------------------------------------------------------
OBS_VERSION: str = "entity_token_v7"
OBS_VERSION_V7: str = "v7"
OBS_VERSION_V8: str = "v8_physics"
OBS_VERSION_V9: str = "v9_all_deck"
OBS_VERSION_V10: str = "v10_zero_drop"
DEFAULT_OBS_VERSION: str = OBS_VERSION_V7

CANONICAL_OBS_VERSIONS: tuple[str, ...] = (
    OBS_VERSION_V7,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    OBS_VERSION_V10,
)
OBS_VERSION_CHOICES: tuple[str, ...] = CANONICAL_OBS_VERSIONS
OBS_VERSION_AUTO_CHOICES: tuple[str, ...] = ("auto", *CANONICAL_OBS_VERSIONS)

# Canonical version -> accepted lowercase input spellings (legacy aliases included).
OBS_VERSION_SPELLINGS: dict[str, tuple[str, ...]] = {
    OBS_VERSION_V7: (OBS_VERSION_V7, "entity_token_v7"),
    OBS_VERSION_V8: (OBS_VERSION_V8, "entity_token_v8_physics", "v8"),
    OBS_VERSION_V9: (OBS_VERSION_V9, "entity_token_v9_all_deck", "v9"),
    OBS_VERSION_V10: (OBS_VERSION_V10, "entity_token_v10_zero_drop", "v10"),
}

OBS_VERSION_ALIASES: dict[str, str] = {"": OBS_VERSION_V7}
for _canonical, _spellings in OBS_VERSION_SPELLINGS.items():
    for _spelling in _spellings:
        if _spelling in OBS_VERSION_ALIASES:
            raise AssertionError(f"duplicate obs_version spelling: {_spelling!r}")
        OBS_VERSION_ALIASES[_spelling] = _canonical


def normalize_obs_version(version: Any = OBS_VERSION_V7) -> str:
    """Normalize `obs_version` spellings to v7/v8_physics/v9_all_deck/v10_zero_drop."""
    key = str(version or "").strip().lower()
    canonical = OBS_VERSION_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"unknown obs_version: {version!r}")
    return canonical


# ---------------------------------------------------------------------------
# Token layout dimensions
# ---------------------------------------------------------------------------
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
# 48 legacy + 16 suit-shape + 2 v5 discard + 2 v6 boss-impact scalars.
DECK_SUMMARY_FEAT_DIM: int = 68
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


def _compute_group_flat_offsets(group_dims: dict[str, int]) -> tuple[int, ...]:
    offsets = [0]
    for name in TOKEN_GROUPS:
        offsets.append(offsets[-1] + GROUP_MAX_SLOTS[name] * group_dims[name])
    return tuple(offsets)


# Flattened group offsets in the native Rust token buffer
# (`[hand, jokers, consumables, shop, pack, boss, hand_levels, deck_summary,
#   vouchers, tags]`).
GROUP_FLAT_OFFSETS: tuple[int, ...] = _compute_group_flat_offsets(GROUP_DIMS)
GROUP_FLAT_DIM: int = GROUP_FLAT_OFFSETS[-1]
GROUP_FLAT_OFFSETS_V8: tuple[int, ...] = _compute_group_flat_offsets(GROUP_DIMS_V8)
GROUP_FLAT_DIM_V8: int = GROUP_FLAT_OFFSETS_V8[-1]
GROUP_FLAT_OFFSETS_V10: tuple[int, ...] = _compute_group_flat_offsets(GROUP_DIMS_V10)
GROUP_FLAT_DIM_V10: int = GROUP_FLAT_OFFSETS_V10[-1]


@dataclass(frozen=True)
class ObsLayout:
    """Per-version token layout dimensions and flat group offsets."""

    version: str
    global_token_dim: int
    group_dims: dict[str, int]
    group_flat_offsets: tuple[int, ...]
    group_flat_dim: int


OBS_VERSION_LAYOUTS: dict[str, ObsLayout] = {
    OBS_VERSION_V7: ObsLayout(
        version=OBS_VERSION_V7,
        global_token_dim=GLOBAL_TOKEN_DIM,
        group_dims=GROUP_DIMS,
        group_flat_offsets=GROUP_FLAT_OFFSETS,
        group_flat_dim=GROUP_FLAT_DIM,
    ),
    OBS_VERSION_V8: ObsLayout(
        version=OBS_VERSION_V8,
        global_token_dim=GLOBAL_TOKEN_DIM_V8,
        group_dims=GROUP_DIMS_V8,
        group_flat_offsets=GROUP_FLAT_OFFSETS_V8,
        group_flat_dim=GROUP_FLAT_DIM_V8,
    ),
    OBS_VERSION_V9: ObsLayout(
        version=OBS_VERSION_V9,
        global_token_dim=GLOBAL_TOKEN_DIM_V9,
        group_dims=GROUP_DIMS_V8,
        group_flat_offsets=GROUP_FLAT_OFFSETS_V8,
        group_flat_dim=GROUP_FLAT_DIM_V8,
    ),
    OBS_VERSION_V10: ObsLayout(
        version=OBS_VERSION_V10,
        global_token_dim=GLOBAL_TOKEN_DIM_V10,
        group_dims=GROUP_DIMS_V10,
        group_flat_offsets=GROUP_FLAT_OFFSETS_V10,
        group_flat_dim=GROUP_FLAT_DIM_V10,
    ),
}


def obs_layout_for_version(version: Any = OBS_VERSION_V7) -> ObsLayout:
    """Return the immutable layout descriptor for a normalized `obs_version`."""
    return OBS_VERSION_LAYOUTS[normalize_obs_version(version)]


def group_dims_for_version(version: Any = OBS_VERSION_V7) -> dict[str, int]:
    return obs_layout_for_version(version).group_dims


def global_token_dim_for_version(version: Any = OBS_VERSION_V7) -> int:
    return obs_layout_for_version(version).global_token_dim


def group_flat_offsets_for_version(version: Any = OBS_VERSION_V7) -> tuple[int, ...]:
    return obs_layout_for_version(version).group_flat_offsets


def group_flat_dim_for_version(version: Any = OBS_VERSION_V7) -> int:
    return obs_layout_for_version(version).group_flat_dim


__all__ = [
    "BOSS_ORBITAL_FEAT_DIM",
    "CANONICAL_OBS_VERSIONS",
    "CONTEXT_GROUPS",
    "DECK_SUMMARY_FEAT_DIM",
    "DECK_SUMMARY_FEAT_DIM_V8",
    "DEFAULT_OBS_VERSION",
    "ENTITY_SLOTS",
    "ENTITY_SLOTS_V1",
    "ENTITY_SLOTS_V2",
    "ENTITY_TOKEN_GROUPS",
    "GLOBAL_TOKEN_DIM",
    "GLOBAL_TOKEN_DIM_V8",
    "GLOBAL_TOKEN_DIM_V9",
    "GLOBAL_TOKEN_DIM_V10",
    "GROUP_DIMS",
    "GROUP_DIMS_V8",
    "GROUP_DIMS_V10",
    "GROUP_FLAT_DIM",
    "GROUP_FLAT_DIM_V8",
    "GROUP_FLAT_DIM_V10",
    "GROUP_FLAT_OFFSETS",
    "GROUP_FLAT_OFFSETS_V8",
    "GROUP_FLAT_OFFSETS_V10",
    "GROUP_MAX_SLOTS",
    "JOKER_ABILITY_FEAT_DIM",
    "OBS_VERSION",
    "OBS_VERSION_ALIASES",
    "OBS_VERSION_AUTO_CHOICES",
    "OBS_VERSION_CHOICES",
    "OBS_VERSION_LAYOUTS",
    "OBS_VERSION_SPELLINGS",
    "OBS_VERSION_V7",
    "OBS_VERSION_V8",
    "OBS_VERSION_V9",
    "OBS_VERSION_V10",
    "ObsLayout",
    "PACK_JOKER_FUNC_FEAT_DIM",
    "TAG_FEAT_DIM",
    "TOKEN_GROUPS",
    "TOKEN_SEQ_LEN",
    "V9_DECK_KEYS",
    "VOUCHER_FEAT_DIM",
    "global_token_dim_for_version",
    "group_dims_for_version",
    "group_flat_dim_for_version",
    "group_flat_offsets_for_version",
    "normalize_obs_version",
    "obs_layout_for_version",
]
