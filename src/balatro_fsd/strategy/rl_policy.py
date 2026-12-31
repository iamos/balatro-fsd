"""Pluggable RL StrategyPolicy implementation backed by BalatroEntityTokenTransformer."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from balatro_fsd.bridge.rules import (
    SHOP_REROLL_CAP,
    apply_shop_reroll_guard,
)
from balatro_fsd.card_targets import (
    build_pointer_card_metadata,
    decode_target_mask,
    pointer_card_meta_index,
)
from balatro_fsd.schema import (
    SCHEMA_VERSION,
    ActionDecision,
    ActionProposal,
    OperationMode,
    PhaseKind,
)
from balatro_fsd.strategy.base import UXGuard
from balatro_fsd.strategy.combat_physics import (
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    build_discard_subsets_py,
    build_physics_summary_py,
    build_play_subsets_py,
    compute_physics_probe_py,
    estimate_boss_impact_py,
)
from balatro_fsd.strategy.joker_reorder import compute_joker_reorder
from balatro_fsd.strategy.mask_math import (
    bitmask_to_indices as _bitmask_to_indices,
    masked_log_softmax_1d as _shared_masked_log_softmax_1d,
    masked_log_softmax_rows as _masked_log_softmax_rows,
)
from balatro_fsd.training.checkpoint import checkpoint_obs_version, load_token_checkpoint
from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
    macro_id_to_action,
)
from balatro_fsd.training.obs_versions import (
    GROUP_MAX_SLOTS,
    OBS_VERSION_V11,
    TOKEN_GROUPS,
    global_token_dim_for_version,
    group_dims_for_version,
    group_flat_offsets_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    sample_pointer_policy,
    slice_token_inputs_for_model,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_H3_START,
    PHYSICS_SUMMARY_VERSION_LEGACY,
    encode_entity_tokens,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
)

_POINTER_ACTION_LABELS: tuple[str, ...] = (
    "Select Blind",
    "Skip Blind",
    "Cash Out",
    "Play Hand",
    "Discard",
    "Buy Shop Item",
    "Buy & Use",
    "Redeem Voucher",
    "Open Booster",
    "Reroll Shop",
    "Next Round",
    "Pick Pack Card",
    "Skip Pack",
    "Sell Joker",
    "Sell Consumable",
    "Use Consumable",
    "Reroll Boss ($10)",
)

_POINTER_ENTITY_ACTION_TYPES: tuple[int, ...] = (5, 6, 7, 8, 11, 13, 14, 15)
_POINTER_STATIC_ACTION_TYPES: tuple[int, ...] = (0, 1, 2, 9, 10, 12, 16)
_POINTER_CARD_TARGET_ACTION_TYPES: tuple[int, ...] = (11, 15)


@dataclass(slots=True)
class PimcCandidate:
    """One legal pointer-v1 candidate emitted by the policy's single forward pass."""

    action_type: int
    entity_slot: int
    card_mask: int
    target_mask: int
    logp: float | None
    action: tuple[Any, ...]
    label: str
    is_baseline: bool = False


def _masked_log_softmax_1d(logits: Any, valid_mask: Any) -> Any:
    """Numpy fp64 masked log-softmax mirroring postgame_review candidate math."""
    return _shared_masked_log_softmax_1d(logits, valid_mask)


_LIVE_FRAME_REQUIRED_KEYS: tuple[str, ...] = (
    "obs_version",
    "has_live_game",
    "global",
    "group_feats",
    "cat_ids",
    "pad_mask",
    "truncation",
    "physics_summary",
    "physics_summary_version",
    "boss_impact",
    "pointer_mask",
    "combat",
    "joker_reorder",
)


def _resolve_native_encode_live_frame_json() -> Any | None:
    """Return ``balatro_fsd._native.encode_live_frame_json`` if exported, else ``None``."""
    try:
        from balatro_fsd import _native
    except Exception:
        return None
    fn = getattr(_native, "encode_live_frame_json", None)
    return fn if callable(fn) else None


def _resolve_native_encode_live_frame_from_player_view_json() -> Any | None:
    """Return ``balatro_fsd._native.encode_live_frame_from_player_view_json`` if exported."""
    try:
        from balatro_fsd import _native
    except Exception:
        return None
    fn = getattr(_native, "encode_live_frame_from_player_view_json", None)
    return fn if callable(fn) else None


def _is_native_module_loaded() -> bool:
    """True when the compiled ``balatro_fsd._native`` extension is importable."""
    try:
        from balatro_fsd import _native  # noqa: F401
    except Exception:
        return False
    return True


_PLAYER_VIEW_FRAME_REQUIRED_KEYS: tuple[str, ...] = (
    *_LIVE_FRAME_REQUIRED_KEYS,
    "action_mask",
    "play_subsets",
    "disc_subsets",
)


def _validate_player_view_live_frame_payload(
    payload: Any,
    *,
    obs_version: str,
    expected_physics_summary_version: int | None = None,
) -> bool:
    """Validate decoded ``encode_live_frame_from_player_view_json`` payload."""
    if not validate_live_frame_json_payload(
        payload,
        obs_version=obs_version,
        expected_physics_summary_version=expected_physics_summary_version,
    ):
        return False
    for key in _PLAYER_VIEW_FRAME_REQUIRED_KEYS:
        if key not in payload:
            return False
    if not isinstance(payload.get("action_mask"), list):
        return False
    if not isinstance(payload.get("pointer_mask"), dict):
        return False
    for sub_key in ("play_subsets", "disc_subsets"):
        sub = payload.get(sub_key)
        if not isinstance(sub, dict):
            return False
        if not isinstance(sub.get("masks"), list) or not isinstance(sub.get("feats"), list):
            return False
        if isinstance(sub.get("count"), bool) or not isinstance(sub.get("count"), int):
            return False
    return True


def _unpack_native_live_frame_tokens(
    payload: Mapping[str, Any], obs_version: str
) -> dict[str, Any]:
    """Convert flat Rust ``group_feats`` and ``cat_ids`` to token-model nested layout."""
    version = normalize_obs_version(obs_version)
    offsets = group_flat_offsets_for_version(version)
    dims = group_dims_for_version(version)
    flat_groups = payload["group_feats"]
    groups: dict[str, list[list[float]]] = {}
    for i, name in enumerate(TOKEN_GROUPS):
        start, end = offsets[i], offsets[i + 1]
        slots = GROUP_MAX_SLOTS[name]
        dim = dims[name]
        block = flat_groups[start:end]
        groups[name] = [block[s * dim : (s + 1) * dim] for s in range(slots)]
    flat_cats = payload["cat_ids"]
    n_slots = sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS)
    cat_width = len(flat_cats) // n_slots if n_slots > 0 else 0
    cat_ids = [
        flat_cats[s * cat_width : (s + 1) * cat_width] for s in range(n_slots)
    ]
    return {
        "global": payload["global"],
        "groups": groups,
        "cat_ids": cat_ids,
        "pad_mask": [bool(v) for v in payload["pad_mask"]],
    }


def _unpack_native_pointer_masks(
    pm: Mapping[str, Any],
) -> tuple[list[bool], list[list[bool]], dict[str, list[int]]]:
    """Convert Rust ``PointerMask`` JSON object into Python policy mask structures."""
    raw_at = int(pm.get("action_type_mask", 0))
    at_mask = [bool((raw_at >> i) & 1) for i in range(POINTER_NUM_ACTION_TYPES)]
    raw_ent = pm.get("entity_mask") or []
    ent_mask = [
        [
            bool((int(raw_ent[at]) >> slot) & 1) if at < len(raw_ent) else False
            for slot in range(POINTER_ENTITY_SEQ_LEN)
        ]
        for at in range(POINTER_NUM_ACTION_TYPES)
    ]
    card_meta = {
        "card_active": [int(v) for v in (pm.get("card_active") or [0] * 9)],
        "card_min": [int(v) for v in (pm.get("card_min") or [0] * 9)],
        "card_max": [int(v) for v in (pm.get("card_max") or [0] * 9)],
        "card_allowed": [int(v) for v in (pm.get("card_allowed_mask") or [0] * 9)],
        "card_forced": [int(v) for v in (pm.get("card_forced_mask") or [0] * 9)],
    }
    return at_mask, ent_mask, card_meta


_EXTRA_CONFIG_NIL = object()
_CENTER_EXTRA_CONFIG_CACHE: dict[str, Any] | None = None
_CARD_EXTRA_LIST_KEYS: tuple[str, ...] = ("jokers", "consumables", "hand", "play")
_SHOP_CARD_EXTRA_LIST_KEYS: tuple[str, ...] = ("jokers", "vouchers", "boosters")


def _center_extra_config_path() -> Path:
    """Path to the vendored jackdaw public center config data (read-only)."""
    return (
        Path(__file__).resolve().parents[3]
        / "vendor"
        / "jackdaw-balatro"
        / "jackdaw"
        / "engine"
        / "data"
        / "centers.json"
    )


def _load_center_extra_configs() -> dict[str, Any]:
    """Map center key to its vendored ``config.extra`` shape or nil sentinel."""
    global _CENTER_EXTRA_CONFIG_CACHE
    if _CENTER_EXTRA_CONFIG_CACHE is not None:
        return _CENTER_EXTRA_CONFIG_CACHE
    configs: dict[str, Any] = {}
    try:
        raw = json.loads(_center_extra_config_path().read_text(encoding="utf-8"))
    except Exception:
        raw = None
    if isinstance(raw, Mapping):
        for key, entry in raw.items():
            if not isinstance(key, str) or not isinstance(entry, Mapping):
                continue
            config = entry.get("config")
            if isinstance(config, Mapping) and "extra" in config:
                configs[key] = config["extra"]
            else:
                configs[key] = _EXTRA_CONFIG_NIL
    _CENTER_EXTRA_CONFIG_CACHE = configs
    return configs


def _is_extra_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalize_extra_number(
    raw: Any, default: int | float
) -> tuple[int | float, bool]:
    """Match ``snapshot.rs:69-82`` numeric coercion, falling back to config default."""
    if _is_extra_number(raw):
        if isinstance(raw, int) or math.isfinite(raw):
            return raw, False
        return default, True
    if isinstance(raw, str):
        try:
            parsed = float(raw)
        except (TypeError, ValueError):
            return default, True
        if math.isfinite(parsed):
            if isinstance(default, int) and parsed.is_integer():
                return int(parsed), True
            return parsed, True
    return default, True


def _normalize_extra_table(
    raw: Mapping[str, Any], defaults: Mapping[str, Any]
) -> tuple[dict[str, Any], bool]:
    changed = set(raw.keys()) != set(defaults.keys())
    out: dict[str, Any] = {}
    for key, default in defaults.items():
        if key not in raw:
            out[key] = default
            changed = True
            continue
        value = raw[key]
        if isinstance(default, bool):
            if isinstance(value, bool):
                out[key] = value
            else:
                out[key] = default
                changed = True
        elif _is_extra_number(default):
            normalized, sub_changed = _normalize_extra_number(value, default)
            out[key] = normalized
            changed = bool(changed or sub_changed)
        elif isinstance(default, str):
            if isinstance(value, str):
                out[key] = value
            else:
                out[key] = default
                changed = True
        elif value is None:
            out[key] = default
            changed = True
        else:
            out[key] = value
    return out, changed


def _normalize_extra_value(raw: Any, expected: Any) -> tuple[Any, bool]:
    """Mirror ``extra_from`` (vendor snapshot.rs:266-304) accepted-shape checks."""
    if raw is None:
        if isinstance(expected, Mapping):
            return dict(expected), True
        if isinstance(expected, list) and not expected:
            return {}, True
        return None, False
    if expected is _EXTRA_CONFIG_NIL:
        return None, True
    if isinstance(expected, bool):
        if isinstance(raw, bool):
            return raw, False
        return expected, True
    if _is_extra_number(expected):
        if _is_extra_number(raw) and (
            isinstance(raw, int) or math.isfinite(raw)
        ):
            return raw, False
        normalized, _ = _normalize_extra_number(raw, expected)
        return normalized, True
    if isinstance(expected, str):
        if isinstance(raw, str) and raw == expected:
            return raw, False
        return expected, True
    if isinstance(expected, Mapping):
        if not isinstance(raw, Mapping) or "$f" in raw:
            return dict(expected), True
        table, changed = _normalize_extra_table(raw, expected)
        if not changed:
            return raw, False
        return table, True
    if isinstance(expected, list) and not expected:
        if not isinstance(raw, Mapping) or "$f" in raw:
            return {}, True
        table, changed = _normalize_extra_table(raw, {})
        if not changed:
            return raw, False
        return table, True
    return raw, False


def _normalize_card_extra(
    card: Any, configs: Mapping[str, Any]
) -> tuple[Any, bool]:
    if not isinstance(card, Mapping):
        return card, False
    key = card.get("key")
    ability = card.get("ability")
    if not isinstance(key, str) or not isinstance(ability, Mapping):
        return card, False
    if key not in configs:
        return card, False
    raw_extra = ability["extra"] if "extra" in ability else None
    new_extra, changed = _normalize_extra_value(raw_extra, configs[key])
    if not changed:
        return card, False
    new_ability = dict(ability)
    new_ability["extra"] = new_extra
    new_card = dict(card)
    new_card["ability"] = new_ability
    return new_card, True


def _normalize_card_list_extra(
    cards: Any, configs: Mapping[str, Any]
) -> tuple[Any, bool]:
    if not isinstance(cards, list):
        return cards, False
    changed = False
    out: list[Any] | None = None
    for idx, card in enumerate(cards):
        new_card, card_changed = _normalize_card_extra(card, configs)
        if card_changed:
            if out is None:
                out = list(cards)
            out[idx] = new_card
            changed = True
    return (out if changed else cards), changed


def _normalize_player_view_ability_extra(player_view: Any) -> Any:
    """Normalize PlayerView ``ability.extra`` shapes to the vendored center config.

    Mirrors the accepted key/type rules of ``extra_from`` in
    ``vendor/jackdaw-balatro/crates/jackdaw-core/src/snapshot.rs:266-304``:
    missing table keys take center config defaults, unregistered keys are
    dropped, scalar/table/nil mismatches revert to the center config default,
    and numeric values accept int/float while non-numeric entries revert to the
    config default. Returns the input object unchanged when no card needs
    normalization; never mutates the input mapping.
    """
    if not isinstance(player_view, Mapping):
        return player_view
    configs = _load_center_extra_configs()
    if not configs:
        return player_view
    top_updates: dict[str, Any] = {}
    for list_key in _CARD_EXTRA_LIST_KEYS:
        cards, changed = _normalize_card_list_extra(player_view.get(list_key), configs)
        if changed:
            top_updates[list_key] = cards
    shop = player_view.get("shop")
    if isinstance(shop, Mapping):
        shop_updates: dict[str, Any] = {}
        for list_key in _SHOP_CARD_EXTRA_LIST_KEYS:
            cards, changed = _normalize_card_list_extra(shop.get(list_key), configs)
            if changed:
                shop_updates[list_key] = cards
        if shop_updates:
            new_shop = dict(shop)
            new_shop.update(shop_updates)
            top_updates["shop"] = new_shop
    pack = player_view.get("pack")
    if isinstance(pack, Mapping):
        cards, changed = _normalize_card_list_extra(pack.get("cards"), configs)
        if changed:
            new_pack = dict(pack)
            new_pack["cards"] = cards
            top_updates["pack"] = new_pack
    if not top_updates:
        return player_view
    out = dict(player_view)
    out.update(top_updates)
    return out


def encode_live_frame_from_player_view_native(
    player_view: Mapping[str, Any] | str | None,
    *,
    obs_version: str = OBS_VERSION_V11,
    include_joker_reorder: bool = False,
    include_physics_probe: bool = True,
    enabled: bool = True,
    expected_physics_summary_version: int | None = None,
    native_fn: Any | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Call native ``encode_live_frame_from_player_view_json`` once per live step.

    Returns ``(payload, fallback_reason)`` where ``fallback_reason`` is empty on
    success. Never silently swallows native errors: logs a warning with traceback
    whenever ``_native`` fails or returns an invalid payload.
    """
    if not enabled:
        return None, "disabled"
    if player_view is None:
        return None, "no_player_view"
    fn = (
        native_fn
        if native_fn is not None
        else _resolve_native_encode_live_frame_from_player_view_json()
    )
    if not callable(fn):
        return None, "native_symbol_missing"
    try:
        if isinstance(player_view, str):
            try:
                parsed_pv = json.loads(player_view)
            except Exception:
                parsed_pv = None
            if parsed_pv is not None:
                normalized_pv = _normalize_player_view_ability_extra(parsed_pv)
                pv_json = (
                    player_view
                    if normalized_pv is parsed_pv
                    else json.dumps(normalized_pv)
                )
            else:
                pv_json = player_view
        else:
            pv_json = json.dumps(
                _normalize_player_view_ability_extra(player_view)
            )
        raw = fn(
            pv_json,
            obs_version=obs_version,
            include_joker_reorder=bool(include_joker_reorder),
            include_physics_probe=bool(include_physics_probe),
        )
        if not isinstance(raw, str):
            _LOGGER.warning(
                "Rust _native encode_live_frame_from_player_view_json returned non-str %s; falling back to Python",
                type(raw).__name__,
            )
            return None, f"invalid_return_type:{type(raw).__name__}"
        payload = json.loads(raw)
        if not _validate_player_view_live_frame_payload(
            payload,
            obs_version=obs_version,
            expected_physics_summary_version=expected_physics_summary_version,
        ):
            _LOGGER.warning(
                "Rust _native encode_live_frame_from_player_view_json failed schema validation; falling back to Python"
            )
            return None, "invalid_payload"
        return payload, ""
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        _LOGGER.warning(
            "Rust _native encode_live_frame_from_player_view_json raised %s: %s; falling back to Python",
            type(exc).__name__,
            exc,
            exc_info=True,
        )
        return None, f"native_error:{type(exc).__name__}:{exc}"


def validate_live_frame_json_payload(
    payload: Any,
    *,
    obs_version: str,
    expected_physics_summary_version: int | None = None,
) -> bool:
    """Validate decoded ``encode_live_frame_json`` output schema and parity invariants."""
    if not isinstance(payload, dict):
        return False
    for key in _LIVE_FRAME_REQUIRED_KEYS:
        if key not in payload:
            return False
    if str(payload.get("obs_version")) != str(obs_version):
        return False
    if not isinstance(payload.get("has_live_game"), bool):
        return False
    ps_version = payload.get("physics_summary_version")
    if isinstance(ps_version, bool) or not isinstance(ps_version, int) or ps_version < 0:
        return False
    if (
        expected_physics_summary_version is not None
        and ps_version != int(expected_physics_summary_version)
    ):
        return False
    for seq_key in (
        "global",
        "group_feats",
        "cat_ids",
        "pad_mask",
        "truncation",
        "physics_summary",
    ):
        if not isinstance(payload.get(seq_key), list):
            return False
    boss_impact = payload.get("boss_impact")
    if not isinstance(boss_impact, dict):
        return False
    for bkey in ("boss_score_ratio", "boss_expected_hands_ratio"):
        raw = boss_impact.get(bkey)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False
        if not math.isfinite(float(raw)):
            return False
    for opt_key in ("pointer_mask", "combat", "joker_reorder"):
        val = payload.get(opt_key)
        if val is not None and not isinstance(val, dict):
            return False
    return True


def encode_live_frame_json_native(
    snapshot: dict[str, Any],
    *,
    obs_version: str = OBS_VERSION_V11,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    physics_hint: dict[str, Any] | None = None,
    include_joker_reorder: bool = True,
    include_physics_probe: bool = True,
    enabled: bool = True,
    expected_physics_summary_version: int | None = None,
    native_fn: Any | None = None,
) -> dict[str, Any] | None:
    """Call native ``encode_live_frame_json`` with safe auto-fallback on any failure.

    Matches ``crates/balatro-py/src/json_api.rs::encode_live_frame_json`` signature:
    ``(snapshot_json, obs_version="v9_all_deck", combat_json=None,
       boss_impact_json=None, physics_json=None, include_joker_reorder=True,
       include_physics_probe=True)``.

    Returns ``None`` (triggering caller fallback) when disabled, when the native
    symbol is unavailable, when invocation/JSON decoding raises, or when the
    decoded frame fails :func:`validate_live_frame_json_payload`.
    """
    if not enabled:
        return None
    fn = native_fn if native_fn is not None else _resolve_native_encode_live_frame_json()
    if not callable(fn):
        return None
    try:
        snapshot_json = json.dumps(snapshot)
        combat_json = json.dumps(combat) if combat is not None else None
        boss_impact_json = json.dumps(boss_impact) if boss_impact is not None else None
        physics_json = json.dumps(physics_hint) if physics_hint is not None else None
        raw = fn(
            snapshot_json,
            obs_version=obs_version,
            combat_json=combat_json,
            boss_impact_json=boss_impact_json,
            physics_json=physics_json,
            include_joker_reorder=bool(include_joker_reorder),
            include_physics_probe=bool(include_physics_probe),
        )
        if not isinstance(raw, str):
            return None
        payload = json.loads(raw)
        if not validate_live_frame_json_payload(
            payload,
            obs_version=obs_version,
            expected_physics_summary_version=expected_physics_summary_version,
        ):
            return None
        return payload
    except Exception:
        return None


def _boss_impact_for_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    try:
        from balatro_fsd._native import estimate_boss_impact_json

        return json.loads(estimate_boss_impact_json(json.dumps(snap)))
    except Exception:
        return estimate_boss_impact_py(snap)[0]


def _targets_for_choice(mask: dict[str, Any], key: str, index: int) -> Any:
    for choice in mask.get(key, []) or []:
        try:
            if int(choice.get("index", -1)) == int(index):
                return choice.get("targets")
        except Exception:
            continue
    return None


def _resolve_pointer_action(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    action_type: int,
    entity_slot: int,
    *,
    play_indices: list[int] | None = None,
    disc_indices: list[int] | None = None,
    target_indices: list[int] | None = None,
) -> tuple[list[Any], str] | None:
    """Map a legal `(pointer action type, entity slot)` to a canonical action JSON."""
    at = int(action_type)
    slot = int(entity_slot)
    shop_items = snapshot.get("shop_items") or []
    vouchers = snapshot.get("shop_vouchers") or []
    if at == 0:
        return ["SelectBlind"], _POINTER_ACTION_LABELS[at]
    if at == 1:
        return ["SkipBlind"], _POINTER_ACTION_LABELS[at]
    if at == 2:
        return ["CashOut"], _POINTER_ACTION_LABELS[at]
    if at == 3:
        if play_indices:
            return ["PlayHand", list(play_indices)], _POINTER_ACTION_LABELS[at]
        return macro_id_to_action(at, snapshot, mask)
    if at == 4:
        if disc_indices:
            return ["Discard", list(disc_indices)], _POINTER_ACTION_LABELS[at]
        return macro_id_to_action(at, snapshot, mask)
    if at in (5, 6):
        idx = slot - 31
        if idx < 0 or idx >= len(shop_items):
            return None
        if at == 5:
            return ["BuyCard", idx], f"Buy Shop Item #{idx}"
        targets = _targets_for_choice(mask, "buy_and_use_choices", idx)
        return ["BuyAndUse", idx, targets], f"Buy & Use #{idx}"
    if at == 7:
        idx = slot - 31 - len(shop_items)
        if idx < 0 or idx >= len(vouchers):
            return None
        return ["RedeemVoucher", idx], f"Redeem Voucher #{idx}"
    if at == 8:
        idx = slot - 31 - len(shop_items) - len(vouchers)
        boosters = snapshot.get("shop_boosters") or []
        if idx < 0 or idx >= len(boosters):
            return None
        return ["OpenBooster", idx], f"Open Booster #{idx}"
    if at == 9:
        return ["Reroll"], _POINTER_ACTION_LABELS[at]
    if at == 10:
        return ["NextRound"], _POINTER_ACTION_LABELS[at]
    if at == 11:
        idx = slot - 39
        if idx < 0:
            return None
        targets = (
            list(target_indices)
            if target_indices is not None
            else _targets_for_choice(mask, "pickable_pack_choices", idx)
        )
        return ["PickPackCard", idx, targets], f"Pick Pack Card #{idx}"
    if at == 12:
        return ["SkipPack"], _POINTER_ACTION_LABELS[at]
    if at == 13:
        idx = slot - 17
        if idx < 0:
            return None
        return ["SellCard", "jokers", idx], f"Sell Joker #{idx}"
    if at == 14:
        idx = slot - 27
        if idx < 0:
            return None
        return ["SellCard", "consumables", idx], f"Sell Consumable #{idx}"
    if at == 15:
        idx = slot - 27
        if idx < 0:
            return None
        targets = (
            list(target_indices)
            if target_indices is not None
            else _targets_for_choice(mask, "usable_consumable_choices", idx)
        )
        return ["UseConsumable", idx, targets], f"Use Consumable #{idx}"
    if at == 16:
        return ["RerollBoss"], _POINTER_ACTION_LABELS[at]
    return None


def _pointer_legal_masks(
    snapshot: dict[str, Any],
    amask: list[bool] | tuple[bool, ...] | Any,
    mask: dict[str, Any] | None = None,
) -> tuple[list[bool], list[list[bool]]]:
    """Derive canonical dense pointer action/entity masks (Rust pointer.rs layout).

    Live ``mask`` provides full joker (10) / consumable (4) / shop (8) / pack (5)
    legality beyond the 36-macro training mask caps; the macro mask remains the
    fallback for callers that only supply ``amask``.
    """
    at_mask = [False] * POINTER_NUM_ACTION_TYPES
    ent_mask = [
        [False] * POINTER_ENTITY_SEQ_LEN for _ in range(POINTER_NUM_ACTION_TYPES)
    ]

    def bind_slot(at: int, slot: int) -> None:
        if (
            0 <= at < POINTER_NUM_ACTION_TYPES
            and 0 <= slot < POINTER_ENTITY_SEQ_LEN
        ):
            at_mask[at] = True
            ent_mask[at][slot] = True

    def bind_static(at: int) -> None:
        # Rust pointer.rs canonical layout: zero-entity action types set only the
        # action_type bit (entity_mask remains 0), including RerollBoss (type 16).
        if 0 <= at < POINTER_NUM_ACTION_TYPES:
            at_mask[at] = True

    def flag(mask_key: str, macro_id: int) -> bool:
        if isinstance(mask, dict) and mask_key in mask:
            return bool(mask.get(mask_key))
        return 0 <= macro_id < len(amask) and bool(amask[macro_id])

    def indices(mask_key: str, choices_key: str | None = None) -> list[int] | None:
        if not isinstance(mask, dict):
            return None
        if mask_key not in mask:
            if choices_key is None or choices_key not in mask:
                return None
        out: list[int] = []
        for raw in mask.get(mask_key) or []:
            if isinstance(raw, dict):
                raw = raw.get("index")
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if idx not in out:
                out.append(idx)
        if choices_key is not None:
            for choice in mask.get(choices_key) or []:
                if not isinstance(choice, dict):
                    continue
                try:
                    idx = int(choice.get("index"))
                except (TypeError, ValueError):
                    continue
                if idx not in out:
                    out.append(idx)
        return out

    if flag("can_select_blind", 0):
        bind_static(0)
    if flag("can_skip_blind", 1):
        bind_static(1)
    if flag("can_cash_out", 2):
        bind_static(2)
    if flag("can_play_hand", 3):
        bind_static(3)
    if flag("can_discard", 4):
        bind_static(4)

    shop_items = list(snapshot.get("shop_items") or [])
    vouchers = list(snapshot.get("shop_vouchers") or [])
    boosters = list(snapshot.get("shop_boosters") or [])
    buyable = indices("buyable_shop_indices")
    if buyable is None:
        buyable = [
            i
            for i in range(min(len(shop_items), 8))
            if 6 + i < len(amask) and bool(amask[6 + i])
        ]
    for idx in buyable:
        if 0 <= idx < min(len(shop_items), 8):
            bind_slot(5, 31 + idx)
    buy_use = indices("buy_and_use_choices")
    if buy_use is None:
        buy_use = [
            i
            for i in range(min(len(shop_items), 8))
            if 10 + i < len(amask) and bool(amask[10 + i])
        ]
    for idx in buy_use:
        if 0 <= idx < min(len(shop_items), 8):
            bind_slot(6, 31 + idx)
    voucher_indices = indices("redeemable_voucher_indices")
    if voucher_indices is None:
        voucher_indices = [
            i
            for i in range(min(len(vouchers), 2))
            if 14 + i < len(amask) and bool(amask[14 + i])
        ]
    for idx in voucher_indices:
        slot = 31 + len(shop_items) + idx
        if slot < 39 and 0 <= idx < len(vouchers):
            bind_slot(7, slot)
    booster_indices = indices("openable_booster_indices")
    if booster_indices is None:
        booster_indices = [
            i
            for i in range(min(len(boosters), 2))
            if 16 + i < len(amask) and bool(amask[16 + i])
        ]
    for idx in booster_indices:
        slot = 31 + len(shop_items) + len(vouchers) + idx
        if slot < 39 and 0 <= idx < len(boosters):
            bind_slot(8, slot)
    if flag("can_reroll", 18):
        bind_static(9)
    if flag("can_next_round", 19):
        bind_static(10)

    pack_cards = list(snapshot.get("pack_cards") or [])
    pickable = indices("pickable_pack_indices", "pickable_pack_choices")
    if pickable is None:
        pickable = [
            i
            for i in range(min(len(pack_cards), 5))
            if 20 + i < len(amask) and bool(amask[20 + i])
        ]
    for idx in pickable:
        if 0 <= idx < min(len(pack_cards), 5):
            bind_slot(11, 39 + idx)
    if flag("can_skip_pack", 25):
        bind_static(12)

    jokers = list(snapshot.get("jokers") or [])
    sellable_jokers = indices("sellable_joker_indices")
    if sellable_jokers is not None:
        joker_indices = sellable_jokers
    elif isinstance(mask, dict):
        joker_indices = []
    else:
        joker_indices = []
        any_sell_joker_macro = any(
            26 + i < len(amask) and bool(amask[26 + i]) for i in range(5)
        )
        for i, joker in enumerate(jokers[:10]):
            if i < 5 and 26 + i < len(amask) and bool(amask[26 + i]):
                joker_indices.append(i)
            elif (
                i >= 5
                and any_sell_joker_macro
                and not (isinstance(joker, dict) and joker.get("eternal"))
            ):
                joker_indices.append(i)
    for idx in joker_indices:
        if 0 <= idx < min(len(jokers), 10):
            bind_slot(13, 17 + idx)

    consumables = list(snapshot.get("consumables") or [])
    sellable_cons = indices("sellable_consumable_indices")
    if sellable_cons is None:
        if isinstance(mask, dict):
            sellable_cons = []
        else:
            any_sell_cons_macro = any(
                34 + i < len(amask) and bool(amask[34 + i]) for i in range(2)
            )
            sellable_cons = []
            for i in range(min(len(consumables), 4)):
                if i < 2 and 34 + i < len(amask) and bool(amask[34 + i]):
                    sellable_cons.append(i)
                elif i >= 2 and any_sell_cons_macro:
                    sellable_cons.append(i)
    for idx in sellable_cons:
        if 0 <= idx < min(len(consumables), 4):
            bind_slot(14, 27 + idx)
    usable_cons = indices("usable_consumable_indices", "usable_consumable_choices")
    if usable_cons is None:
        if isinstance(mask, dict):
            usable_cons = []
        else:
            any_use_cons_macro = any(
                31 + i < len(amask) and bool(amask[31 + i]) for i in range(2)
            )
            usable_cons = []
            for i, cons in enumerate(consumables[:4]):
                if isinstance(cons, dict) and (
                    cons.get("debuffed") is True
                    or cons.get("usable") is False
                    or cons.get("can_use") is False
                ):
                    continue
                if i < 2 and 31 + i < len(amask) and bool(amask[31 + i]):
                    usable_cons.append(i)
                elif i >= 2 and any_use_cons_macro:
                    usable_cons.append(i)
    for idx in usable_cons:
        if 0 <= idx < min(len(consumables), 4):
            bind_slot(15, 27 + idx)
    if flag("can_reroll_boss", 33):
        bind_static(16)
    return at_mask, ent_mask


def _empty_subset_bundle() -> dict[str, Any]:
    return {
        "masks": [0] * SUBSET_MAX,
        "feats": [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX)],
        "count": 0,
    }


def _subset_tensors(
    play_subsets: dict[str, Any],
    disc_subsets: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    play_masks_list = list(play_subsets.get("masks") or [])[:SUBSET_MAX]
    if len(play_masks_list) < SUBSET_MAX:
        play_masks_list.extend([0] * (SUBSET_MAX - len(play_masks_list)))
    play_feats_list = list(play_subsets.get("feats") or [])[:SUBSET_MAX]
    if len(play_feats_list) < SUBSET_MAX:
        play_feats_list.extend(
            [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX - len(play_feats_list))]
        )
    play_cnt = int(play_subsets.get("count", 0))

    disc_masks_list = list(disc_subsets.get("masks") or [])[:SUBSET_MAX]
    if len(disc_masks_list) < SUBSET_MAX:
        disc_masks_list.extend([0] * (SUBSET_MAX - len(disc_masks_list)))
    disc_feats_list = list(disc_subsets.get("feats") or [])[:SUBSET_MAX]
    if len(disc_feats_list) < SUBSET_MAX:
        disc_feats_list.extend(
            [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX - len(disc_feats_list))]
        )
    disc_cnt = int(disc_subsets.get("count", 0))

    return {
        "play_masks": torch.tensor([play_masks_list], dtype=torch.long, device=device),
        "play_feats": torch.tensor([play_feats_list], dtype=torch.float32, device=device),
        "play_counts": torch.tensor([play_cnt], dtype=torch.long, device=device),
        "disc_masks": torch.tensor([disc_masks_list], dtype=torch.long, device=device),
        "disc_feats": torch.tensor([disc_feats_list], dtype=torch.float32, device=device),
        "disc_counts": torch.tensor([disc_cnt], dtype=torch.long, device=device),
    }


class TokenTransformerPolicy:
    """Wrapper around an entity-token Transformer emitting canonical `ActionDecision` payloads."""

    SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        *,
        use_ema: bool = True,
        use_nonlinear_physics_skip: bool | None = None,
        use_context_conditioned_physics_skip: bool | None = None,
        use_aux_survival_head: bool | None = None,
        use_p_win_head: bool | None = None,
        p_win_trunk_grad_scale: float | None = None,
        use_mean_pool_readout_skip: bool | None = None,
        use_l2_readout_skip: bool | None = None,
        use_dual_privileged_critic: bool | None = None,
        disable_bf16_autocast: bool = True,
        use_native_live_frame_json: bool = True,
    ) -> None:
        if device is None:
            device = "cpu"
        self.device = torch.device(device)
        ckpt_path = Path(checkpoint_path)
        load_kwargs: dict[str, Any] = {
            "device": self.device,
            "dropout": 0.0,
            "use_nonlinear_physics_skip": use_nonlinear_physics_skip,
            "use_context_conditioned_physics_skip": use_context_conditioned_physics_skip,
            "use_aux_survival_head": use_aux_survival_head,
            "use_p_win_head": use_p_win_head,
            "p_win_trunk_grad_scale": p_win_trunk_grad_scale,
            "use_mean_pool_readout_skip": use_mean_pool_readout_skip,
            "use_l2_readout_skip": use_l2_readout_skip,
            "use_dual_privileged_critic": use_dual_privileged_critic,
        }
        used_ema = False
        model = cfg = None
        if use_ema:
            try:
                model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                    ckpt_path, use_ema=True, **load_kwargs
                )
                used_ema = True
            except ValueError as exc:
                if "does not contain ema_state_dict" not in str(exc):
                    raise
        if not used_ema:
            model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                ckpt_path, use_ema=False, **load_kwargs
            )
        assert model is not None and cfg is not None
        if disable_bf16_autocast and hasattr(model, "use_bf16_autocast"):
            # Inference keeps fp32 parity across CPU / CUDA / MPS (matching eval paths).
            model.use_bf16_autocast = False
        self.model = model
        self.config = dict(cfg)
        self.used_ema = used_ema
        self.use_ema_requested = bool(use_ema)
        self.obs_version = checkpoint_obs_version(cfg)
        self.global_token_dim = int(
            getattr(
                model,
                "global_token_dim",
                global_token_dim_for_version(self.obs_version),
            )
        )
        self.policy_head_mode = str(getattr(model, "policy_head_mode", "phase_multi"))
        self.enable_subset_scorer = bool(getattr(model, "enable_subset_scorer", False))
        self.critic_mode = str(getattr(model, "critic_mode", ""))
        self.use_physics_skip = bool(getattr(model, "use_physics_skip", False))
        self.physics_skip_dim = int(
            getattr(model, "physics_skip_dim", 0) if self.use_physics_skip else 0
        )
        self.physics_summary_version = int(
            getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY)
        )
        self.use_nonlinear_physics_skip = bool(
            getattr(model, "use_nonlinear_physics_skip", False)
        )
        self.use_context_conditioned_physics_skip = bool(
            getattr(model, "use_context_conditioned_physics_skip", False)
        )
        self.use_aux_survival_head = bool(
            getattr(model, "use_aux_survival_head", False)
        )
        self.use_p_win_head = bool(getattr(model, "use_p_win_head", False))
        self.use_mean_pool_readout_skip = bool(
            getattr(model, "use_mean_pool_readout_skip", False)
        )
        self.use_l2_readout_skip = bool(
            getattr(model, "use_l2_readout_skip", False)
        )
        self.use_dual_privileged_critic = bool(
            getattr(model, "use_dual_privileged_critic", False)
        )
        # Guard against config/model flag drift for v34/v35a/v36a/v36b/v37a/v37b checkpoints.
        if "physics_summary_version" in cfg and int(cfg["physics_summary_version"]) != int(
            self.physics_summary_version
        ):
            raise RuntimeError(
                f"checkpoint config physics_summary_version={cfg['physics_summary_version']!r} "
                f"does not match model ({self.physics_summary_version!r})"
            )
        for flag in (
            "use_physics_skip",
            "use_nonlinear_physics_skip",
            "use_context_conditioned_physics_skip",
            "use_aux_survival_head",
            "use_p_win_head",
            "use_mean_pool_readout_skip",
            "use_l2_readout_skip",
            "use_dual_privileged_critic",
            "use_split_phase_heads",
            "enable_subset_scorer",
        ):
            if flag in cfg and bool(getattr(model, flag, False)) != bool(cfg[flag]):
                raise RuntimeError(
                    f"checkpoint config flag {flag}={cfg[flag]!r} does not match model "
                    f"({getattr(model, flag, None)!r})"
                )
        self.model.eval()
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}
        self.last_timing_info: dict[str, float] = {}
        self.use_native_live_frame_json: bool = bool(use_native_live_frame_json)
        self.last_native_live_frame_used: bool = False
        self.live_physics_backend: str = "python_fallback"
        self.live_physics_fallback_reason: str = ""
        self.rerolls_this_shop: int = 0
        self._last_phase: str = ""
        self._last_shop_key: tuple[Any, ...] | None = None

    @property
    def name(self) -> str:
        return "entity-token-transformer"

    def compute_joker_reorder(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Return the Rust-solver parity joker reorder plan for ``snapshot``."""
        return compute_joker_reorder(snapshot)

    def _p_win_from_out(self, out: dict[str, torch.Tensor]) -> float:
        if "p_win_prob" in out:
            return float(torch.clamp(out["p_win_prob"][0].float(), 0.0, 1.0).item())
        if "p_win_calib_logit" in out:
            return float(torch.sigmoid(out["p_win_calib_logit"][0].float()).item())
        if self.critic_mode == "hl_gauss":
            # Trained PPO critic outputs HL-Gauss expected win probability in [0, 1].
            # With privileged=None, value_pub equals value.
            val_t = out.get("value_pub", out["value"])[0].float()
            return float(torch.clamp(val_t, 0.0, 1.0).item())
        return float(torch.sigmoid(out["p_win_logit"][0]).item())

    def _physics_summary_tensor(
        self,
        snapshot: dict[str, Any],
        combat: dict[str, Any] | None,
        *,
        play_summary: dict[str, Any] | None = None,
        boss_detail: dict[str, Any] | None = None,
        probe_detail: dict[str, Any] | None = None,
        override: list[float] | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if not self.use_physics_skip:
            return None
        if override is not None:
            if isinstance(override, torch.Tensor):
                ps = override.to(device=self.device, dtype=torch.float32)
                if ps.ndim == 1:
                    ps = ps.unsqueeze(0)
                ps = ps[:, : self.physics_skip_dim]
                if (
                    self.physics_summary_version == PHYSICS_SUMMARY_VERSION_LEGACY
                    and self.physics_skip_dim > PHYSICS_SUMMARY_H3_START
                ):
                    ps = torch.cat(
                        [
                            ps[:, :PHYSICS_SUMMARY_H3_START],
                            torch.zeros_like(ps[:, PHYSICS_SUMMARY_H3_START:]),
                        ],
                        dim=-1,
                    )
                return ps
            values = [float(x) for x in override[: self.physics_skip_dim]]
        else:
            if boss_detail is None:
                _, boss_detail = estimate_boss_impact_py(snapshot)
            raw = build_physics_summary_py(
                snapshot,
                combat,
                play_summary,
                boss_detail,
                probe_detail=probe_detail,
            )
            values = [float(x) for x in raw[: self.physics_skip_dim]]
        if len(values) < self.physics_skip_dim:
            values.extend([0.0] * (self.physics_skip_dim - len(values)))
        if (
            self.physics_summary_version == PHYSICS_SUMMARY_VERSION_LEGACY
            and self.physics_skip_dim > PHYSICS_SUMMARY_H3_START
        ):
            values[PHYSICS_SUMMARY_H3_START :] = [0.0] * (
                self.physics_skip_dim - PHYSICS_SUMMARY_H3_START
            )
        return torch.tensor([values], dtype=torch.float32, device=self.device)

    def forward_pointer_batch(
        self,
        global_feats: torch.Tensor,
        groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
        cat_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        *,
        action_type_mask: torch.Tensor,
        entity_mask: torch.Tensor,
        physics_summary: torch.Tensor | None = None,
        play_masks: torch.Tensor | None = None,
        play_feats: torch.Tensor | None = None,
        play_counts: torch.Tensor | None = None,
        disc_masks: torch.Tensor | None = None,
        disc_feats: torch.Tensor | None = None,
        disc_counts: torch.Tensor | None = None,
        card_active: torch.Tensor | None = None,
        card_min: torch.Tensor | None = None,
        card_max: torch.Tensor | None = None,
        card_allowed: torch.Tensor | None = None,
        card_forced: torch.Tensor | None = None,
        action_mode: str = "argmax",
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run exact batched pointer_v1 + subset forward matching `eval_token_transformer.py`."""
        g_t, grp_t, cat_t, pad_t = slice_token_inputs_for_model(
            self.model, global_feats, list(groups), cat_ids, pad_mask
        )
        bsz = int(g_t.shape[0])
        fwd_kwargs: dict[str, Any] = {
            "entity_mask": entity_mask.to(device=self.device, dtype=torch.bool),
            "privileged": None,
        }
        if self.use_physics_skip:
            if physics_summary is None:
                raise ValueError("physics_summary is required for use_physics_skip model")
            fwd_kwargs["physics_summary"] = physics_summary.to(
                device=self.device, dtype=torch.float32
            )[:, : self.physics_skip_dim]
        if self.enable_subset_scorer and all(
            v is not None
            for v in (
                play_masks,
                play_feats,
                play_counts,
                disc_masks,
                disc_feats,
                disc_counts,
            )
        ):
            fwd_kwargs["play_masks"] = play_masks.to(device=self.device, dtype=torch.long)
            fwd_kwargs["play_feats"] = play_feats.to(device=self.device, dtype=torch.float32)
            fwd_kwargs["play_counts"] = play_counts.to(device=self.device, dtype=torch.long)
            fwd_kwargs["disc_masks"] = disc_masks.to(device=self.device, dtype=torch.long)
            fwd_kwargs["disc_feats"] = disc_feats.to(device=self.device, dtype=torch.float32)
            fwd_kwargs["disc_counts"] = disc_counts.to(device=self.device, dtype=torch.long)

        if card_active is None:
            card_active = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_min is None:
            card_min = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_max is None:
            card_max = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_allowed is None:
            card_allowed = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)
        if card_forced is None:
            card_forced = torch.zeros((bsz, 9), dtype=torch.long, device=self.device)

        with torch.no_grad():
            out = self.model(g_t, grp_t, cat_t, pad_t, **fwd_kwargs)
            sample = sample_pointer_policy(
                self.model,
                out,
                action_type_mask=action_type_mask.to(device=self.device, dtype=torch.bool),
                entity_mask=entity_mask.to(device=self.device, dtype=torch.bool),
                pad_mask=pad_t,
                card_active=card_active.to(device=self.device, dtype=torch.long),
                card_min=card_min.to(device=self.device, dtype=torch.long),
                card_max=card_max.to(device=self.device, dtype=torch.long),
                card_allowed=card_allowed.to(device=self.device, dtype=torch.long),
                card_forced=card_forced.to(device=self.device, dtype=torch.long),
                action_mode=action_mode,
            )
        return out, sample

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
        *,
        play_subsets: dict[str, Any] | None = None,
        disc_subsets: dict[str, Any] | None = None,
        physics_summary: list[float] | torch.Tensor | None = None,
        boss_impact: dict[str, Any] | None = None,
        physics_hint: dict[str, Any] | None = None,
        probe_detail: dict[str, Any] | None = None,
        player_view: Mapping[str, Any] | str | None = None,
    ) -> ActionDecision:
        decision, _candidates = self._decide_impl(
            snapshot,
            mask,
            mode=mode,
            combat=combat,
            play_subsets=play_subsets,
            disc_subsets=disc_subsets,
            physics_summary=physics_summary,
            boss_impact=boss_impact,
            physics_hint=physics_hint,
            probe_detail=probe_detail,
            player_view=player_view,
            collect_candidates=False,
            max_candidates=0,
        )
        return decision

    def decide_with_pimc_candidates(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
        *,
        play_subsets: dict[str, Any] | None = None,
        disc_subsets: dict[str, Any] | None = None,
        physics_summary: list[float] | torch.Tensor | None = None,
        boss_impact: dict[str, Any] | None = None,
        physics_hint: dict[str, Any] | None = None,
        probe_detail: dict[str, Any] | None = None,
        player_view: Mapping[str, Any] | str | None = None,
        max_candidates: int = 24,
    ) -> tuple[ActionDecision, list[PimcCandidate]]:
        """Return the normal decision plus top-M pointer candidates from one forward pass.

        The baseline ``decide()`` model forward is reused (zero duplicate forward); the
        candidate list always contains the baseline action first (``is_baseline=True``)
        followed by legal pointer-v1 candidates ordered by factorized log-probability.
        """
        m = max(1, int(max_candidates))
        return self._decide_impl(
            snapshot,
            mask,
            mode=mode,
            combat=combat,
            play_subsets=play_subsets,
            disc_subsets=disc_subsets,
            physics_summary=physics_summary,
            boss_impact=boss_impact,
            physics_hint=physics_hint,
            probe_detail=probe_detail,
            player_view=player_view,
            collect_candidates=True,
            max_candidates=m,
        )

    def _decide_impl(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        *,
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
        play_subsets: dict[str, Any] | None = None,
        disc_subsets: dict[str, Any] | None = None,
        physics_summary: list[float] | torch.Tensor | None = None,
        boss_impact: dict[str, Any] | None = None,
        physics_hint: dict[str, Any] | None = None,
        probe_detail: dict[str, Any] | None = None,
        player_view: Mapping[str, Any] | str | None = None,
        collect_candidates: bool = False,
        max_candidates: int = 0,
    ) -> tuple[ActionDecision, list[PimcCandidate]]:
        t0 = time.perf_counter()
        self.last_card_target_info = {}
        self.last_reroll_guard_info = {}
        self.last_timing_info = {}
        self.last_native_live_frame_used = False
        self.live_physics_backend = "python_fallback"
        self.live_physics_fallback_reason = ""
        probe_ms = 0.0
        subset_ms = 0.0
        model_ms = 0.0
        boss_impact_ms = 0.0
        encode_ms = 0.0
        mask_ms = 0.0
        candidate_extract_ms = 0.0
        pimc_candidates: list[PimcCandidate] = []
        play_logits_np: Any = None
        disc_logits_np: Any = None
        phase = str(snapshot.get("phase") or "")
        is_selecting = phase == "selecting_hand"
        is_shop = phase == "shop"
        if is_shop:
            shop_key = (snapshot.get("ante"), snapshot.get("round"))
            if self._last_phase != "shop" or (
                self._last_shop_key is not None and shop_key != self._last_shop_key
            ):
                self.rerolls_this_shop = 0
            self._last_shop_key = shop_key
        else:
            self.rerolls_this_shop = 0
            self._last_shop_key = None

        is_pointer = self.policy_head_mode == "pointer_v1"
        at_mask_np: list[bool] = []
        ent_mask_np: list[list[bool]] = []
        card_meta: dict[str, list[int]] | None = None
        card_meta_tensors: dict[str, torch.Tensor] | None = None

        # Preferred single-engine path: full-fidelity Rust _native from PlayerView.
        # Computes tokens, masks, subsets, physics probe, physics summary, and combat in one call.
        t_pv0 = time.perf_counter()
        native_pv_frame, pv_fallback_reason = encode_live_frame_from_player_view_native(
            player_view,
            obs_version=self.obs_version,
            include_joker_reorder=False,
            include_physics_probe=bool(
                physics_hint is None or (self.use_physics_skip and physics_summary is None)
            ),
            enabled=self.use_native_live_frame_json,
            expected_physics_summary_version=(
                self.physics_summary_version if self.use_physics_skip else None
            ),
        )
        if native_pv_frame is not None:
            encode_ms = (time.perf_counter() - t_pv0) * 1000.0
            self.last_native_live_frame_used = True
            self.live_physics_backend = "rust_native"
            self.live_physics_fallback_reason = ""
            if boss_impact is None:
                boss_impact = native_pv_frame["boss_impact"]
            if combat is None and native_pv_frame.get("combat") is not None:
                combat = native_pv_frame["combat"]
            if play_subsets is None:
                play_subsets = native_pv_frame["play_subsets"]
            if disc_subsets is None:
                disc_subsets = native_pv_frame["disc_subsets"]
            if self.use_physics_skip and physics_summary is None:
                ps_native = native_pv_frame.get("physics_summary")
                if isinstance(ps_native, list) and len(ps_native) >= self.physics_skip_dim:
                    physics_summary = ps_native
            amask = [bool(v) for v in native_pv_frame["action_mask"]]
            payload = _unpack_native_live_frame_tokens(native_pv_frame, self.obs_version)
            physics_t = (
                self._physics_summary_tensor(
                    snapshot,
                    combat,
                    override=physics_summary,
                )
                if self.use_physics_skip
                else None
            )
            if is_pointer:
                t_mask0 = time.perf_counter()
                at_mask_np, ent_mask_np, card_meta = _unpack_native_pointer_masks(
                    native_pv_frame["pointer_mask"]
                )
                card_meta_tensors = {
                    key: torch.tensor([values], dtype=torch.long, device=self.device)
                    for key, values in card_meta.items()
                }
                mask_ms = (time.perf_counter() - t_mask0) * 1000.0
        else:
            self.live_physics_backend = "python_fallback"
            self.live_physics_fallback_reason = pv_fallback_reason
            if (
                player_view is not None
                and self.use_native_live_frame_json
                and _is_native_module_loaded()
                and not pv_fallback_reason.startswith("native_error:")
                and pv_fallback_reason != "invalid_payload"
            ):
                _LOGGER.warning(
                    "Falling back to Python live physics despite _native being loaded (reason=%s)",
                    pv_fallback_reason,
                )
            if physics_hint is None or probe_detail is None:
                t_probe0 = time.perf_counter()
                computed_hint, computed_detail = compute_physics_probe_py(snapshot, mask)
                probe_ms = (time.perf_counter() - t_probe0) * 1000.0
                if physics_hint is None:
                    physics_hint = computed_hint
                if probe_detail is None:
                    probe_detail = computed_detail

            if is_selecting:
                t_subset0 = time.perf_counter()
                if play_subsets is None and (
                    combat is None or self.enable_subset_scorer or self.use_physics_skip
                ):
                    play_subsets = build_play_subsets_py(snapshot, mask)
                if combat is None and play_subsets is not None:
                    combat = play_subsets.get("combat")
                if disc_subsets is None and self.enable_subset_scorer:
                    disc_subsets = build_discard_subsets_py(snapshot, mask)
                subset_ms = (time.perf_counter() - t_subset0) * 1000.0

            t_boss0 = time.perf_counter()
            boss_detail: dict[str, float] | None = None
            native_live_frame = encode_live_frame_json_native(
                snapshot,
                obs_version=self.obs_version,
                combat=combat,
                boss_impact=boss_impact,
                physics_hint=physics_hint,
                include_joker_reorder=False,
                include_physics_probe=bool(self.use_physics_skip and physics_summary is None),
                enabled=self.use_native_live_frame_json,
                expected_physics_summary_version=(
                    self.physics_summary_version if self.use_physics_skip else None
                ),
            )
            if native_live_frame is not None:
                self.last_native_live_frame_used = True
                if boss_impact is None:
                    boss_impact = native_live_frame["boss_impact"]
                if combat is None and native_live_frame.get("combat") is not None:
                    combat = native_live_frame["combat"]
                if self.use_physics_skip and physics_summary is None:
                    ps_native = native_live_frame.get("physics_summary")
                    if isinstance(ps_native, list) and len(ps_native) >= self.physics_skip_dim:
                        physics_summary = ps_native
            if boss_impact is None:
                boss_impact = _boss_impact_for_snapshot(snapshot)
            if self.use_physics_skip and physics_summary is None:
                _, boss_detail = estimate_boss_impact_py(snapshot)
            boss_impact_ms = (time.perf_counter() - t_boss0) * 1000.0

            t_enc0 = time.perf_counter()
            obs_vec, amask = encode_hybrid_obs_and_mask(snapshot, mask, combat)
            payload = encode_entity_tokens(
                snapshot,
                global_feats=obs_vec[:GLOBAL_DIM],
                solver_feats=obs_vec[self.SOLVER_START : self.SOLVER_START + 4],
                combat=combat,
                boss_impact=boss_impact,
                physics=physics_hint,
                obs_version=self.obs_version,
            )
            play_summary = play_subsets.get("summary") if play_subsets is not None else None
            physics_t = self._physics_summary_tensor(
                snapshot,
                combat,
                play_summary=play_summary,
                boss_detail=boss_detail,
                probe_detail=probe_detail,
                override=physics_summary,
            )
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0
            if is_pointer:
                t_mask0 = time.perf_counter()
                at_mask_np, ent_mask_np = _pointer_legal_masks(snapshot, amask, mask)
                card_meta = build_pointer_card_metadata(snapshot, mask)
                card_meta_tensors = {
                    key: torch.tensor([values], dtype=torch.long, device=self.device)
                    for key, values in card_meta.items()
                }
                mask_ms = (time.perf_counter() - t_mask0) * 1000.0

        play_bundle = play_subsets if play_subsets is not None else _empty_subset_bundle()
        disc_bundle = disc_subsets if disc_subsets is not None else _empty_subset_bundle()
        play_count = int(play_bundle.get("count", 0))
        disc_count = int(disc_bundle.get("count", 0))

        t_model0 = time.perf_counter()
        with torch.no_grad():
            g_t = torch.tensor([payload["global"]], dtype=torch.float32, device=self.device)
            groups_t = [
                torch.tensor([payload["groups"][name]], dtype=torch.float32, device=self.device)
                for name in TOKEN_GROUPS
            ]
            cat_t = torch.tensor([payload["cat_ids"]], dtype=torch.long, device=self.device)
            pad_t = torch.tensor([payload["pad_mask"]], dtype=torch.bool, device=self.device)
            g_t, groups_t, cat_t, pad_t = slice_token_inputs_for_model(
                self.model, g_t, groups_t, cat_t, pad_t
            )
            fwd_kwargs: dict[str, Any] = {
                # Public-state-only contract: privileged stays None at inference time.
                "privileged": None,
            }
            if physics_t is not None:
                fwd_kwargs["physics_summary"] = physics_t
            if self.enable_subset_scorer:
                fwd_kwargs.update(_subset_tensors(play_bundle, disc_bundle, self.device))
            if is_pointer:
                assert card_meta is not None and card_meta_tensors is not None
                at_mask_t = torch.tensor(
                    [at_mask_np], dtype=torch.bool, device=self.device
                )
                ent_mask_t = torch.tensor(
                    [ent_mask_np], dtype=torch.bool, device=self.device
                )
                card_active_t = card_meta_tensors["card_active"]
                card_min_t = card_meta_tensors["card_min"]
                card_max_t = card_meta_tensors["card_max"]
                card_allowed_t = card_meta_tensors["card_allowed"]
                card_forced_t = card_meta_tensors["card_forced"]
                fwd_kwargs["entity_mask"] = ent_mask_t
                # Card-target metadata is public-state-only and drives the pointer card
                # head (argmax target mask) below; it never alters logits.
                fwd_kwargs["card_active"] = card_active_t
                fwd_kwargs["card_min"] = card_min_t
                fwd_kwargs["card_max"] = card_max_t
                fwd_kwargs["card_allowed"] = card_allowed_t
                fwd_kwargs["card_forced"] = card_forced_t
                out = self.model(g_t, groups_t, cat_t, pad_t, **fwd_kwargs)
                type_logits = out["policy_logits"].float()
                masked_type = type_logits.masked_fill(~at_mask_t, -1e9)
                probs_t = torch.softmax(masked_type, dim=-1)[0]
                type_probs = [float(p) for p in probs_t.detach().cpu().tolist()]
                ent_logits = out.get("pointer_entity_logits")
                if ent_logits is not None:
                    ent_logits_f = ent_logits[0].float().detach().cpu().tolist()
                else:
                    ent_logits_f = None
                p_win = self._p_win_from_out(out)
                ante_pred = float(out["ante_pred"][0].item())
            else:
                m_t = torch.tensor([amask], dtype=torch.bool, device=self.device)
                out = self.model(g_t, groups_t, cat_t, pad_t, **fwd_kwargs)
                logits = out["policy_logits"].masked_fill(~m_t, -1e9)
                probs = torch.softmax(logits, dim=-1)[0]
                p_win = self._p_win_from_out(out)
                ante_pred = float(out["ante_pred"][0].item())

            chosen_play_indices: list[int] | None = None
            chosen_disc_indices: list[int] | None = None
            if self.enable_subset_scorer and is_selecting:
                play_logits = out.get("play_subset_logits")
                if play_logits is not None and play_count > 0:
                    p_slot = int(torch.argmax(play_logits[0, :play_count]).item())
                    p_mask = int(play_bundle["masks"][p_slot])
                    decoded = _bitmask_to_indices(p_mask)
                    if decoded:
                        chosen_play_indices = decoded
                disc_logits = out.get("disc_subset_logits")
                if disc_logits is not None and disc_count > 0:
                    d_slot = int(torch.argmax(disc_logits[0, :disc_count]).item())
                    d_mask = int(disc_bundle["masks"][d_slot])
                    decoded = _bitmask_to_indices(d_mask)
                    if decoded:
                        chosen_disc_indices = decoded
                if collect_candidates:
                    if play_logits is not None:
                        play_logits_np = (
                            play_logits[0].detach().float().cpu().numpy()
                        )
                    if disc_logits is not None:
                        disc_logits_np = (
                            disc_logits[0].detach().float().cpu().numpy()
                        )
        model_ms = (time.perf_counter() - t_model0) * 1000.0

        proposals: list[ActionProposal] = []
        chosen_action: list[Any] | None = None
        baseline_pointer_key: tuple[int, int, int, int] | None = None
        baseline_action: list[Any] | None = None
        baseline_label = ""
        if is_pointer:
            ranked_types = sorted(
                (i for i in range(POINTER_NUM_ACTION_TYPES) if at_mask_np[i]),
                key=lambda i: type_probs[i],
                reverse=True,
            )
            assert card_meta is not None
            seen_proposal_keys: set[str] = set()
            seen_at_slots: set[tuple[int, int]] = set()
            for at in ranked_types:
                if len(proposals) >= 3:
                    break
                slot = 0
                if at in POINTER_ENTITY_ACTION_TYPES:
                    legal_slots = [s for s, ok in enumerate(ent_mask_np[at]) if ok]
                    if not legal_slots:
                        continue
                    if ent_logits_f is not None:
                        slot = max(
                            legal_slots,
                            key=lambda s: float(ent_logits_f[at][s]),
                        )
                    else:
                        slot = legal_slots[0]
                target_indices: list[int] | None = None
                card_target_mask = 0
                target_source = "none"
                meta_idx = (
                    pointer_card_meta_index(slot) if at in (11, 15) else None
                )
                if (
                    meta_idx is not None
                    and 0 <= meta_idx < len(card_meta["card_active"])
                    and int(card_meta["card_active"][meta_idx]) != 0
                ):
                    at_t = torch.tensor(
                        [at], dtype=torch.long, device=self.device
                    )
                    slot_t = torch.tensor(
                        [slot], dtype=torch.long, device=self.device
                    )
                    t_target0 = time.perf_counter()
                    with torch.no_grad():
                        target_bits_t, _card_lp, _card_ent = (
                            self.model.sample_pointer_card_targets(
                                out["pointer_encoded"],
                                out["pointer_hand_out"],
                                pad_t,
                                at_t,
                                slot_t,
                                card_active_t,
                                card_min_t,
                                card_max_t,
                                card_allowed_t,
                                card_forced_t,
                                action_mode="argmax",
                            )
                        )
                    model_ms += (time.perf_counter() - t_target0) * 1000.0
                    card_target_mask = int(target_bits_t[0].item()) & 0xFFFF
                    target_indices = decode_target_mask(card_target_mask)
                    target_source = "model"
                resolved = _resolve_pointer_action(
                    snapshot,
                    mask,
                    at,
                    slot,
                    play_indices=chosen_play_indices,
                    disc_indices=chosen_disc_indices,
                    target_indices=target_indices,
                )
                if resolved is None:
                    continue
                act, label = resolved
                guard_overridden = False
                if is_shop and at == 9 and self.rerolls_this_shop >= SHOP_REROLL_CAP:
                    guarded_action, guard_overridden = apply_shop_reroll_guard(
                        act,
                        phase=phase,
                        rerolls_this_shop=self.rerolls_this_shop,
                    )
                    act = guarded_action
                    if guard_overridden:
                        label = "Next Round (Reroll guard)"
                prop_key = json.dumps(act, ensure_ascii=False, separators=(",", ":"))
                if chosen_action is None:
                    chosen_action = act
                    baseline_action = list(act)
                    baseline_label = str(label)
                    baseline_cm = 0
                    if at == 3 and chosen_play_indices:
                        for idx in chosen_play_indices:
                            baseline_cm |= 1 << int(idx)
                    elif at == 4 and chosen_disc_indices:
                        for idx in chosen_disc_indices:
                            baseline_cm |= 1 << int(idx)
                    baseline_tm = (
                        int(card_target_mask) & 0xFFFF if at in (11, 15) else 0
                    )
                    baseline_pointer_key = (
                        int(at),
                        int(slot),
                        int(baseline_cm),
                        int(baseline_tm),
                    )
                    self.last_card_target_info = {
                        "action_type": int(at),
                        "entity_slot": int(slot),
                        "meta_index": meta_idx,
                        "card_target_mask": int(card_target_mask),
                        "hand_targets": (
                            list(target_indices)
                            if target_indices is not None
                            else []
                        ),
                        "target_source": target_source,
                    }
                    if guard_overridden:
                        self.last_reroll_guard_info = {
                            "guard_overridden": True,
                            "rerolls_this_shop": int(self.rerolls_this_shop),
                            "cap": SHOP_REROLL_CAP,
                            "forced_action": ["NextRound"],
                            "original_action": ["Reroll"],
                            "phase": phase,
                        }
                seen_at_slots.add((int(at), int(slot)))
                if prop_key not in seen_proposal_keys:
                    seen_proposal_keys.add(prop_key)
                    proposals.append(
                        ActionProposal(
                            action=act,
                            score=ante_pred,
                            prob=float(type_probs[at]),
                            label=label,
                        )
                    )
            if len(proposals) < 3:
                # Backfill secondary legal entity slots (e.g., shop with <3 distinct
                # action types but >=3 legal items/boosters/vouchers) sorted by joint
                # probability descending without altering rank-1 chosen_action.
                secondary: list[tuple[float, int, int]] = []
                for at in ranked_types:
                    if at not in POINTER_ENTITY_ACTION_TYPES:
                        continue
                    legal_slots = [s for s, ok in enumerate(ent_mask_np[at]) if ok]
                    if len(legal_slots) <= 1:
                        continue
                    if ent_logits_f is not None:
                        slot_t = torch.tensor(
                            [float(ent_logits_f[at][s]) for s in legal_slots],
                            dtype=torch.float32,
                        )
                        slot_probs = torch.softmax(slot_t, dim=-1).tolist()
                    else:
                        uniform = 1.0 / float(len(legal_slots))
                        slot_probs = [uniform] * len(legal_slots)
                    for s, sp in zip(legal_slots, slot_probs):
                        if (int(at), int(s)) in seen_at_slots:
                            continue
                        secondary.append((float(type_probs[at]) * float(sp), int(at), int(s)))
                secondary.sort(key=lambda item: item[0], reverse=True)
                for joint_prob, at, slot in secondary:
                    if len(proposals) >= 3:
                        break
                    resolved = _resolve_pointer_action(
                        snapshot,
                        mask,
                        at,
                        slot,
                        play_indices=chosen_play_indices,
                        disc_indices=chosen_disc_indices,
                        target_indices=None,
                    )
                    if resolved is None:
                        continue
                    act, label = resolved
                    prop_key = json.dumps(act, ensure_ascii=False, separators=(",", ":"))
                    if prop_key in seen_proposal_keys:
                        continue
                    seen_proposal_keys.add(prop_key)
                    proposals.append(
                        ActionProposal(
                            action=act,
                            score=ante_pred,
                            prob=float(joint_prob),
                            label=label,
                        )
                    )
                if len(proposals) > 2:
                    proposals = [proposals[0], *sorted(proposals[1:], key=lambda p: p.prob, reverse=True)]
        else:
            legal_ids = [i for i, ok in enumerate(amask) if ok]
            if legal_ids:
                ranked = sorted(
                    legal_ids, key=lambda i: float(probs[i].item()), reverse=True
                )
                for rank_idx, macro_id in enumerate(ranked[:3]):
                    guard_overridden = False
                    if macro_id == 3 and chosen_play_indices:
                        act, label = ["PlayHand", list(chosen_play_indices)], "Play Hand"
                    elif macro_id == 4 and chosen_disc_indices:
                        act, label = ["Discard", list(chosen_disc_indices)], "Discard"
                    else:
                        act, label = macro_id_to_action(macro_id, snapshot, mask)
                    if is_shop and macro_id == 18 and self.rerolls_this_shop >= SHOP_REROLL_CAP:
                        act, guard_overridden = apply_shop_reroll_guard(
                            act,
                            phase=phase,
                            rerolls_this_shop=self.rerolls_this_shop,
                        )
                        if guard_overridden:
                            label = "Next Round (Reroll guard)"
                    if rank_idx == 0:
                        chosen_action = act
                        if guard_overridden:
                            self.last_reroll_guard_info = {
                                "guard_overridden": True,
                                "rerolls_this_shop": int(self.rerolls_this_shop),
                                "cap": SHOP_REROLL_CAP,
                                "forced_action": ["NextRound"],
                                "original_action": ["Reroll"],
                                "phase": phase,
                            }
                    proposals.append(
                        ActionProposal(
                            action=act,
                            score=ante_pred,
                            prob=float(probs[macro_id].item()),
                            label=label,
                        )
                    )
        if (
            collect_candidates
            and is_pointer
            and chosen_action is not None
            and baseline_action is not None
            and baseline_pointer_key is not None
        ):
            t_cand0 = time.perf_counter()
            try:
                with torch.no_grad():
                    pimc_candidates = self._collect_pimc_candidates(
                        snapshot=snapshot,
                        mask=mask,
                        max_candidates=int(max_candidates),
                        at_mask_np=at_mask_np,
                        ent_mask_np=ent_mask_np,
                        card_meta=card_meta or {},
                        card_meta_tensors=card_meta_tensors or {},
                        type_probs=type_probs,
                        ent_logits_f=ent_logits_f,
                        out=out,
                        pad_t=pad_t,
                        play_count=play_count,
                        disc_count=disc_count,
                        play_bundle=play_bundle,
                        disc_bundle=disc_bundle,
                        play_logits_np=play_logits_np,
                        disc_logits_np=disc_logits_np,
                        baseline_key=baseline_pointer_key,
                        baseline_action=list(baseline_action),
                        baseline_label=baseline_label,
                    )
            except Exception:
                # Candidate extraction is diagnostic/opt-in; never break baseline decide.
                pimc_candidates = []
            candidate_extract_ms = (time.perf_counter() - t_cand0) * 1000.0
        if is_shop:
            if chosen_action and str(chosen_action[0]) == "Reroll":
                self.rerolls_this_shop += 1
                if not self.last_reroll_guard_info:
                    self.last_reroll_guard_info = {
                        "guard_overridden": False,
                        "rerolls_this_shop": int(self.rerolls_this_shop),
                        "cap": SHOP_REROLL_CAP,
                        "forced_action": None,
                        "phase": phase,
                    }
            elif not self.last_reroll_guard_info:
                self.last_reroll_guard_info = {
                    "guard_overridden": False,
                    "rerolls_this_shop": int(self.rerolls_this_shop),
                    "cap": SHOP_REROLL_CAP,
                    "forced_action": None,
                    "phase": phase,
                }
        self._last_phase = phase
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_timing_info = {
            "probe_ms": float(probe_ms),
            "subset_ms": float(subset_ms),
            "model_ms": float(model_ms),
            "boss_impact_ms": float(boss_impact_ms),
            "encode_ms": float(encode_ms),
            "mask_ms": float(mask_ms),
            "candidate_extract_ms": float(candidate_extract_ms),
        }
        decision = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=mode,
            should_execute=False,
            action=chosen_action,
            proposals=proposals,
            expected_score=float(combat.get("expected_score")) if combat else None,
            p_win=p_win,
            latency_ms=latency_ms,
            source=self.name,
        )
        return (
            UXGuard.apply_mode_gate(decision, PhaseKind(snapshot["phase"])),
            pimc_candidates,
        )

    def _collect_pimc_candidates(
        self,
        *,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        max_candidates: int,
        at_mask_np: list[bool],
        ent_mask_np: list[list[bool]],
        card_meta: dict[str, Any],
        card_meta_tensors: dict[str, torch.Tensor],
        type_probs: list[float],
        ent_logits_f: Any,
        out: dict[str, torch.Tensor],
        pad_t: torch.Tensor,
        play_count: int,
        disc_count: int,
        play_bundle: dict[str, Any],
        disc_bundle: dict[str, Any],
        play_logits_np: Any,
        disc_logits_np: Any,
        baseline_key: tuple[int, int, int, int],
        baseline_action: list[Any],
        baseline_label: str,
    ) -> list[PimcCandidate]:
        """Build top-M legal pointer candidates using only the existing forward outputs."""
        if max_candidates <= 0:
            return []
        import numpy as np

        lp_type = np.full((POINTER_NUM_ACTION_TYPES,), -math.inf, dtype=np.float64)
        for t, prob in enumerate(type_probs):
            p = float(prob)
            if t < lp_type.size and p > 0.0 and math.isfinite(p):
                lp_type[t] = math.log(p)
        ent_mask_bool = np.asarray(ent_mask_np, dtype=bool)
        if ent_logits_f is not None:
            lp_ent = _masked_log_softmax_rows(
                np.asarray(ent_logits_f, dtype=np.float64), ent_mask_bool
            )
        else:
            lp_ent = np.where(ent_mask_bool, 0.0, -math.inf)

        p_count = max(0, min(int(play_count), SUBSET_MAX))
        d_count = max(0, min(int(disc_count), SUBSET_MAX))
        play_masks_arr = np.asarray(play_bundle.get("masks") or [], dtype=np.int64)
        disc_masks_arr = np.asarray(disc_bundle.get("masks") or [], dtype=np.int64)
        if play_logits_np is not None and p_count > 0:
            play_lp = _masked_log_softmax_1d(
                np.asarray(play_logits_np)[:p_count],
                play_masks_arr[:p_count] != 0,
            )
        else:
            play_lp = np.zeros((0,), dtype=np.float64)
        if disc_logits_np is not None and d_count > 0:
            disc_lp = _masked_log_softmax_1d(
                np.asarray(disc_logits_np)[:d_count],
                disc_masks_arr[:d_count] != 0,
            )
        else:
            disc_lp = np.zeros((0,), dtype=np.float64)

        card_lookup: dict[tuple[int, int], tuple[int, float]] = {}
        encoded = out.get("pointer_encoded")
        hand_out = out.get("pointer_hand_out")
        if (
            encoded is not None
            and hand_out is not None
            and card_meta_tensors
            and hasattr(self.model, "sample_pointer_card_targets")
        ):
            pairs: list[tuple[int, int]] = []
            card_active_list = list(card_meta.get("card_active") or [])
            for at in _POINTER_CARD_TARGET_ACTION_TYPES:
                if not bool(at_mask_np[at]):
                    continue
                for slot in np.flatnonzero(ent_mask_bool[at]).tolist():
                    meta_idx = pointer_card_meta_index(int(slot))
                    if (
                        meta_idx is None
                        or meta_idx >= len(card_active_list)
                        or int(card_active_list[meta_idx]) == 0
                    ):
                        card_lookup[(int(at), int(slot))] = (0, 0.0)
                    else:
                        pairs.append((int(at), int(slot)))
            if pairs:
                try:
                    k = len(pairs)

                    def _rep(t: torch.Tensor) -> torch.Tensor:
                        return t.repeat((k,) + (1,) * (t.ndim - 1))

                    at_t = torch.tensor(
                        [p[0] for p in pairs], dtype=torch.long, device=self.device
                    )
                    slot_t = torch.tensor(
                        [p[1] for p in pairs], dtype=torch.long, device=self.device
                    )
                    targets, logps, _ent = self.model.sample_pointer_card_targets(
                        _rep(encoded[0:1]),
                        _rep(hand_out[0:1]),
                        _rep(pad_t),
                        at_t,
                        slot_t,
                        _rep(card_meta_tensors["card_active"]),
                        _rep(card_meta_tensors["card_min"]),
                        _rep(card_meta_tensors["card_max"]),
                        _rep(card_meta_tensors["card_allowed"]),
                        _rep(card_meta_tensors["card_forced"]),
                        action_mode="argmax",
                        need_entropy=False,
                    )
                    targets_np = targets.detach().to("cpu").numpy().reshape(-1)
                    logps_np = logps.detach().float().to("cpu").numpy().reshape(-1)
                    for i, pair in enumerate(pairs):
                        card_lookup[pair] = (
                            int(targets_np[i]) & 0xFFFF,
                            float(logps_np[i]),
                        )
                except Exception:
                    card_lookup = {}

        ranked: list[tuple[float, tuple[int, int, int, int]]] = []
        seen: set[tuple[int, int, int, int]] = set()

        def _add(key: tuple[int, int, int, int], score: float) -> None:
            if key in seen:
                return
            if key[0] < 0 or key[0] >= POINTER_NUM_ACTION_TYPES:
                return
            if not bool(at_mask_np[key[0]]):
                return
            if not math.isfinite(score):
                return
            seen.add(key)
            ranked.append((float(score), key))

        for t in _POINTER_STATIC_ACTION_TYPES:
            if bool(at_mask_np[t]):
                _add((t, 0, 0, 0), float(lp_type[t]))
        if bool(at_mask_np[3]):
            added = False
            if play_logits_np is not None and p_count > 0 and play_lp.size:
                base = float(lp_type[3])
                for slot in range(p_count):
                    cm = int(play_masks_arr[slot])
                    if cm == 0:
                        continue
                    _add((3, 0, cm, 0), base + float(play_lp[slot]))
                    added = True
            if not added:
                _add((3, 0, 0, 0), float(lp_type[3]))
        if bool(at_mask_np[4]):
            added = False
            if disc_logits_np is not None and d_count > 0 and disc_lp.size:
                base = float(lp_type[4])
                for slot in range(d_count):
                    cm = int(disc_masks_arr[slot])
                    if cm == 0:
                        continue
                    _add((4, 0, cm, 0), base + float(disc_lp[slot]))
                    added = True
            if not added:
                _add((4, 0, 0, 0), float(lp_type[4]))
        for t in _POINTER_ENTITY_ACTION_TYPES:
            if not bool(at_mask_np[t]):
                continue
            base = float(lp_type[t])
            is_card_target = t in _POINTER_CARD_TARGET_ACTION_TYPES
            for slot in np.flatnonzero(ent_mask_bool[t]).tolist():
                target_mask = 0
                card_lp = 0.0
                if is_card_target:
                    entry = card_lookup.get((int(t), int(slot)))
                    if entry is not None:
                        target_mask = int(entry[0]) & 0xFFFF
                        card_lp = float(entry[1])
                score = base + float(lp_ent[t, int(slot)]) + card_lp
                _add((int(t), int(slot), 0, target_mask), score)

        score_by_key = {key: score for score, key in ranked}
        ranked.sort(key=lambda item: (-item[0], item[1]))

        def _baseline_logp(key: tuple[int, int, int, int]) -> float | None:
            if key in score_by_key:
                return float(score_by_key[key])
            t, slot, cm, tm = key
            if t < 0 or t >= POINTER_NUM_ACTION_TYPES:
                return None
            base = float(lp_type[t])
            if not math.isfinite(base):
                return None
            if t == 3:
                if cm == 0 or play_lp.size == 0:
                    return None
                matches = np.flatnonzero(
                    play_masks_arr[: play_lp.size] == int(cm)
                )
                if matches.size == 0:
                    return None
                sub = float(play_lp[int(matches[0])])
                return base + sub if math.isfinite(sub) else None
            if t == 4:
                if cm == 0 or disc_lp.size == 0:
                    return None
                matches = np.flatnonzero(
                    disc_masks_arr[: disc_lp.size] == int(cm)
                )
                if matches.size == 0:
                    return None
                sub = float(disc_lp[int(matches[0])])
                return base + sub if math.isfinite(sub) else None
            if t in _POINTER_ENTITY_ACTION_TYPES:
                if slot < 0 or slot >= lp_ent.shape[1]:
                    return None
                ent = float(lp_ent[t, slot])
                if not math.isfinite(ent):
                    return None
                card_lp = 0.0
                if t in _POINTER_CARD_TARGET_ACTION_TYPES:
                    entry = card_lookup.get((t, slot))
                    if entry is not None and (int(entry[0]) & 0xFFFF) == int(tm):
                        card_lp = float(entry[1])
                if not math.isfinite(card_lp):
                    return None
                return base + ent + card_lp
            return base

        def _resolve_key(
            key: tuple[int, int, int, int],
        ) -> tuple[list[Any], str] | None:
            t, slot, cm, tm = key
            if not bool(at_mask_np[t]):
                return None
            play_indices = _bitmask_to_indices(cm) if (t == 3 and cm) else None
            disc_indices = _bitmask_to_indices(cm) if (t == 4 and cm) else None
            target_indices: list[int] | None = None
            if t in _POINTER_CARD_TARGET_ACTION_TYPES:
                meta_idx = pointer_card_meta_index(int(slot))
                card_active_list = list(card_meta.get("card_active") or [])
                if (
                    meta_idx is not None
                    and meta_idx < len(card_active_list)
                    and int(card_active_list[meta_idx]) != 0
                ):
                    target_indices = decode_target_mask(int(tm))
            return _resolve_pointer_action(
                snapshot,
                mask,
                int(t),
                int(slot),
                play_indices=play_indices,
                disc_indices=disc_indices,
                target_indices=target_indices,
            )

        candidates: list[PimcCandidate] = []
        seen_actions: set[str] = set()

        def _action_dedupe_key(action: Any) -> str:
            return json.dumps(action, sort_keys=True, separators=(",", ":"))

        base_action_tuple = tuple(baseline_action)
        candidates.append(
            PimcCandidate(
                action_type=int(baseline_key[0]),
                entity_slot=int(baseline_key[1]),
                card_mask=int(baseline_key[2]),
                target_mask=int(baseline_key[3]),
                logp=_baseline_logp(baseline_key),
                action=base_action_tuple,
                label=str(baseline_label),
                is_baseline=True,
            )
        )
        seen_actions.add(_action_dedupe_key(baseline_action))
        for score, key in ranked:
            if len(candidates) >= max_candidates:
                break
            if key == baseline_key:
                continue
            resolved = _resolve_key(key)
            if resolved is None:
                continue
            act, label = resolved
            dedupe_key = _action_dedupe_key(act)
            if dedupe_key in seen_actions:
                continue
            seen_actions.add(dedupe_key)
            candidates.append(
                PimcCandidate(
                    action_type=int(key[0]),
                    entity_slot=int(key[1]),
                    card_mask=int(key[2]),
                    target_mask=int(key[3]),
                    logp=float(score),
                    action=tuple(act),
                    label=str(label),
                    is_baseline=False,
                )
            )
        return candidates[:max_candidates]
