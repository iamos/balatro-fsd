"""Pure-Python pointer_v1 9-slot card-target metadata (mirrors Rust ``pointer.rs``).

The 9 metadata slots cover the 4 consumable entity tokens (slots 27..=30) followed by
the 5 pack-card entity tokens (slots 39..=43). Rules are derived solely from public
snapshot state and the canonical ActionMask:

* Aura: exactly one editionless hand card; with Cerulean Bell's forced card that card
  is the only selectable target (or none if it already carries an edition).
* Other target cards: ``min_highlighted`` (default 1) ..= ``max_highlighted`` from the
  vanilla card config; when a forced card is present and ``max <= 1`` only the forced
  card is selectable.
* Forced hand-slot bits are exposed separately; card selection never invents leading
  default targets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from balatro_fsd.strategy.mask_math import bitmask_to_indices

POINTER_NUM_CARD_ENTITIES = 9
POINTER_CONSUMABLE_CARD_SLOTS = 4
POINTER_PACK_CARD_SLOTS = 5
POINTER_HAND_MAX_SLOTS = 16
POINTER_CONSUMABLE_TOKEN_START = 27
POINTER_PACK_TOKEN_START = 39

# Vanilla card config `min_highlighted`/`max_highlighted` (ceil/floor clamp 0..=5).
CONSUMABLE_CARD_TARGET_REQUIREMENTS: dict[str, tuple[int, int]] = {
    "c_magician": (1, 2),
    "c_empress": (1, 2),
    "c_heirophant": (1, 2),
    "c_lovers": (1, 1),
    "c_chariot": (1, 1),
    "c_justice": (1, 1),
    "c_strength": (1, 2),
    "c_hanged_man": (1, 2),
    "c_death": (2, 2),
    "c_devil": (1, 1),
    "c_tower": (1, 1),
    "c_star": (1, 3),
    "c_moon": (1, 3),
    "c_sun": (1, 3),
    "c_world": (1, 3),
    "c_talisman": (1, 1),
    "c_deja_vu": (1, 1),
    "c_trance": (1, 1),
    "c_medium": (1, 1),
    "c_cryptid": (1, 1),
}
PACK_CARD_TARGET_REQUIREMENTS: dict[str, tuple[int, int]] = {
    **CONSUMABLE_CARD_TARGET_REQUIREMENTS,
    "c_aura": (1, 1),
}

_CARD_NAME_TO_KEY: dict[str, str] = {
    "the magician": "c_magician",
    "the empress": "c_empress",
    "the hierophant": "c_heirophant",
    "the lovers": "c_lovers",
    "the chariot": "c_chariot",
    "justice": "c_justice",
    "strength": "c_strength",
    "the hanged man": "c_hanged_man",
    "death": "c_death",
    "the devil": "c_devil",
    "the tower": "c_tower",
    "the star": "c_star",
    "the moon": "c_moon",
    "the sun": "c_sun",
    "the world": "c_world",
    "talisman": "c_talisman",
    "aura": "c_aura",
    "deja vu": "c_deja_vu",
    "trance": "c_trance",
    "medium": "c_medium",
    "cryptid": "c_cryptid",
}


def _card_key(card: Mapping[str, Any]) -> str:
    raw_key = str(card.get("key") or "").strip().lower()
    if raw_key:
        return raw_key
    raw_name = str(card.get("name") or "").strip().lower()
    return _CARD_NAME_TO_KEY.get(raw_name, "")


def is_aura_card(card: Mapping[str, Any]) -> bool:
    if not isinstance(card, Mapping):
        return False
    if _card_key(card) == "c_aura":
        return True
    return str(card.get("name") or "").strip().lower() == "aura"


def card_target_requirement(
    card: Mapping[str, Any] | None,
    *,
    for_pack: bool = False,
) -> tuple[int, int, bool] | None:
    """Return ``(min_cards, max_cards, is_aura)`` or ``None`` for non-target cards."""
    if not isinstance(card, Mapping):
        return None
    if is_aura_card(card):
        return (1, 1, True)
    key = _card_key(card)
    if not key:
        name = str(card.get("name") or "").strip().lower()
        key = _CARD_NAME_TO_KEY.get(name, "")
    table = (
        PACK_CARD_TARGET_REQUIREMENTS
        if for_pack
        else CONSUMABLE_CARD_TARGET_REQUIREMENTS
    )
    req = table.get(key)
    if req is None and key == "c_aura":
        req = (1, 1)
    if req is None:
        return None
    min_raw, max_raw = req
    max_k = int(max(0, min(5, math.floor(float(max_raw)))))
    min_k = int(max(0, min(5, math.ceil(float(min_raw)))))
    return (min_k, max_k, False)


def _snapshot_pack_cards(snapshot: Mapping[str, Any]) -> list[Any]:
    raw = snapshot.get("pack_cards")
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        if "cards" in raw:
            cards = raw.get("cards")
            return [c for c in cards if c is not None] if isinstance(cards, (list, tuple)) else []
        return [v for v in raw.values() if v is not None]
    if isinstance(raw, (list, tuple)):
        return [c for c in raw if c is not None]
    return []


def snapshot_hand_context(
    snapshot: Mapping[str, Any],
    mask: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive hand slot masks/forced position exactly like Rust ``HandContext``."""
    hand = list(snapshot.get("hand") or [])
    length = min(len(hand), POINTER_HAND_MAX_SLOTS)
    all_mask = (1 << length) - 1 if length else 0
    editionless_mask = 0
    forced_pos: int | None = None
    for i in range(length):
        card = hand[i]
        if not isinstance(card, Mapping):
            card = {}
        edition = card.get("edition")
        if edition is None or edition == "" or edition is False:
            editionless_mask |= 1 << i
        if forced_pos is None and bool(card.get("forced_selection")):
            forced_pos = i
    if forced_pos is None and isinstance(mask, Mapping):
        for raw_idx in mask.get("forced_hand_indices") or []:
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < length:
                forced_pos = idx
                break
    forced_mask = (1 << forced_pos) if forced_pos is not None else 0
    return {
        "all_mask": all_mask,
        "editionless_mask": editionless_mask,
        "forced_pos": forced_pos,
        "forced_mask": forced_mask,
    }


def pointer_card_meta_index(token_slot: int) -> int | None:
    """Return the metadata index (0..8) for an absolute entity token slot."""
    slot = int(token_slot)
    if POINTER_CONSUMABLE_TOKEN_START <= slot <= POINTER_CONSUMABLE_TOKEN_START + POINTER_CONSUMABLE_CARD_SLOTS - 1:
        return slot - POINTER_CONSUMABLE_TOKEN_START
    if POINTER_PACK_TOKEN_START <= slot <= POINTER_PACK_TOKEN_START + POINTER_PACK_CARD_SLOTS - 1:
        return (slot - POINTER_PACK_TOKEN_START) + POINTER_CONSUMABLE_CARD_SLOTS
    return None


def card_target_masks(
    card: Mapping[str, Any] | None,
    ctx: Mapping[str, Any],
    *,
    for_pack: bool = False,
) -> tuple[int, int, int, int, int, bool] | None:
    """Return ``(active, min, max, allowed_mask, forced_mask, is_aura)`` or ``None``."""
    req = card_target_requirement(card, for_pack=for_pack)
    if req is None:
        return None
    min_k, max_k, is_aura = req
    all_mask = int(ctx.get("all_mask", 0)) & 0xFFFF
    forced_mask = int(ctx.get("forced_mask", 0)) & 0xFFFF
    forced_pos = ctx.get("forced_pos")
    editionless_mask = int(ctx.get("editionless_mask", 0)) & 0xFFFF
    if is_aura:
        allowed = (
            editionless_mask & forced_mask
            if forced_pos is not None
            else editionless_mask
        )
    else:
        allowed = (
            forced_mask
            if forced_pos is not None and max_k <= 1
            else all_mask
        )
    return (
        1,
        int(min_k),
        int(max_k),
        int(allowed & all_mask),
        forced_mask,
        bool(is_aura),
    )


def allowed_target_masks_for_card(
    snapshot: Mapping[str, Any],
    card: Mapping[str, Any] | None,
    *,
    mask: Mapping[str, Any] | None = None,
    for_pack: bool = False,
) -> tuple[int, int, int, int, bool] | None:
    """Return ``(min, max, allowed_mask, forced_mask, is_aura)`` for ``card``."""
    ctx = snapshot_hand_context(snapshot, mask)
    out = card_target_masks(card, ctx, for_pack=for_pack)
    if out is None:
        return None
    _active, min_k, max_k, allowed, forced, is_aura = out
    return (min_k, max_k, allowed, forced, is_aura)


def has_valid_target_selection(
    snapshot: Mapping[str, Any],
    card: Mapping[str, Any] | None,
    *,
    mask: Mapping[str, Any] | None = None,
    for_pack: bool = False,
) -> bool:
    """Whether at least one legal target selection exists for ``card``."""
    info = allowed_target_masks_for_card(
        snapshot, card, mask=mask, for_pack=for_pack
    )
    if info is None:
        return True
    min_k, max_k, allowed, forced, _is_aura = info
    if min_k > max_k:
        return False
    if forced and (forced & allowed) != forced:
        return False
    allowed_count = int(allowed).bit_count()
    forced_count = int(forced).bit_count()
    if forced_count > max_k:
        return False
    return allowed_count >= min_k and allowed_count >= forced_count


def _masked_card_indices(
    mask: Mapping[str, Any] | None,
    indices_key: str,
    choices_key: str,
) -> set[int]:
    if not isinstance(mask, Mapping):
        return set()
    out: set[int] = set()
    for raw in mask.get(indices_key) or []:
        try:
            out.add(int(raw))
        except (TypeError, ValueError):
            continue
    for choice in mask.get(choices_key) or []:
        if not isinstance(choice, Mapping):
            continue
        try:
            out.add(int(choice.get("index")))
        except (TypeError, ValueError):
            continue
    return out


def build_pointer_card_metadata(
    snapshot: Mapping[str, Any],
    mask: Mapping[str, Any] | None = None,
) -> dict[str, list[int]]:
    """Build the 9-slot pointer card-target metadata arrays from public snapshot/mask."""
    card_active = [0] * POINTER_NUM_CARD_ENTITIES
    card_min = [0] * POINTER_NUM_CARD_ENTITIES
    card_max = [0] * POINTER_NUM_CARD_ENTITIES
    card_allowed = [0] * POINTER_NUM_CARD_ENTITIES
    card_forced = [0] * POINTER_NUM_CARD_ENTITIES
    ctx = snapshot_hand_context(snapshot, mask)

    usable = _masked_card_indices(
        mask, "usable_consumable_indices", "usable_consumable_choices"
    )
    consumables = list(snapshot.get("consumables") or [])
    for idx in range(min(len(consumables), POINTER_CONSUMABLE_CARD_SLOTS)):
        if mask is not None and idx not in usable:
            continue
        filled = card_target_masks(consumables[idx], ctx, for_pack=False)
        if filled is None:
            continue
        active, min_k, max_k, allowed, forced, _is_aura = filled
        card_active[idx] = active
        card_min[idx] = min_k
        card_max[idx] = max_k
        card_allowed[idx] = allowed
        card_forced[idx] = forced

    pickable = _masked_card_indices(
        mask, "pickable_pack_indices", "pickable_pack_choices"
    )
    pack_cards = _snapshot_pack_cards(snapshot)
    for idx in range(min(len(pack_cards), POINTER_PACK_CARD_SLOTS)):
        if mask is not None and idx not in pickable:
            continue
        filled = card_target_masks(pack_cards[idx], ctx, for_pack=True)
        if filled is None:
            continue
        active, min_k, max_k, allowed, forced, _is_aura = filled
        meta_idx = POINTER_CONSUMABLE_CARD_SLOTS + idx
        card_active[meta_idx] = active
        card_min[meta_idx] = min_k
        card_max[meta_idx] = max_k
        card_allowed[meta_idx] = allowed
        card_forced[meta_idx] = forced

    return {
        "card_active": card_active,
        "card_min": card_min,
        "card_max": card_max,
        "card_allowed": card_allowed,
        "card_forced": card_forced,
    }


def decode_target_mask(mask_u16: int) -> list[int]:
    """Decode a 16-bit hand-slot mask into sorted hand indices."""
    return bitmask_to_indices(mask_u16, width=POINTER_HAND_MAX_SLOTS)


def validate_pointer_card_targets(
    metadata: Mapping[str, Any],
    meta_idx: int,
    target_mask: int,
) -> tuple[list[int] | None, str | None]:
    """Validate a target bitmask against metadata; mirrors Rust ``validated_pointer_card_targets``."""
    if not (0 <= int(meta_idx) < POINTER_NUM_CARD_ENTITIES):
        return None, None
    active = int((metadata.get("card_active") or [0] * 9)[int(meta_idx)])
    if active == 0:
        return None, None
    bits = int(target_mask) & 0xFFFF
    allowed = int((metadata.get("card_allowed") or [0] * 9)[int(meta_idx)]) & 0xFFFF
    forced = int((metadata.get("card_forced") or [0] * 9)[int(meta_idx)]) & 0xFFFF
    if bits & ~allowed:
        return None, (
            f"pointer card target mask {bits:#06x} escapes allowed mask {allowed:#06x}"
        )
    if bits & forced != forced:
        return None, (
            f"pointer card target mask {bits:#06x} omits forced card mask {forced:#06x}"
        )
    count = bits.bit_count()
    min_k = int((metadata.get("card_min") or [0] * 9)[int(meta_idx)])
    max_k = int((metadata.get("card_max") or [0] * 9)[int(meta_idx)])
    if count < min_k or count > max_k:
        return None, f"pointer card target count {count} outside {min_k}..={max_k}"
    return decode_target_mask(bits), None
