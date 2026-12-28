"""Public-state-only post-game review (PIMC counterfactual replay) for v38.

This module builds a statistically rigorous "go-style post-game review" on top of
the existing public-state-only Rust closed-loop rollout batcher:

* Samples **lost** episodes from the strict training-only `EXIT_TRAIN_0..1999`
  namespace (never benchmark or sealed holdout seeds).
* Extracts high-leverage inflection points from public-state snapshots:
  sharp calibrated p_win drops, low-win/critical/boss combat states (including
  combat SellJoker situations without action-specific bans), and
  high-leverage shop states (dollars >= 6 with a legal buyable joker / pack /
  voucher).
* For each inflection, takes the top-M legal policy candidates plus legal
  public-state coverage (original action always retained), and evaluates every
  candidate over fresh randomized future RNG seeds via the native
  public-state-only closed-loop simulator. The original
  episode's future RNG seed is never reused: rollout seed identities are derived
  from the public observation digest and candidate/rollout indices, and the
  Rust simulator re-seeds the hidden deck and RNG from the public snapshot hash.
  No privileged fields or strategy heuristics are used anywhere.
* Scores terminal/leaf states with the calibrated undiscounted `p_win_prob`
  head and accepts a counterfactual correction only when the gain passes both
  the minimum effect-size gate and the combined-SE z-score gate.
* Emits a structured Failure Autopsy report and a verified ExIt distillation
  dataset (JSONL metadata + NPZ public observation/mask arrays) for v38 mixed
  PPO + ExIt training.
"""

from __future__ import annotations

import base64
import hashlib
import heapq
import json
import math
import threading
import time
import warnings
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

try:  # Keep pure seed-isolation / statistics helpers importable without torch.
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

from balatro_fsd.cli_presets import (  # noqa: F401
    V39C_EXIT_SEED_MAX_INDEX,
    V39C_NUM_SEEDS,
    V39C_PRESET_NAMES,
    V39C_SEED_END,
    V39C_SEED_START,
    validate_v39c_seed_ids,
    validate_v39c_seed_window,
)
from balatro_fsd.review.adaptive_rollout import (
    adaptive_prefix_plan,
    aggregate_adaptive_telemetry,
    evaluate_early_stop,
    is_unsolvable_blind,
)
from balatro_fsd.review.exit_dataset_audit import ExitDatasetAuditThresholds
from balatro_fsd.training.token_encoder import (
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
    GROUP_FLAT_OFFSETS_V8,
    GROUP_FLAT_OFFSETS_V10,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    OBS_VERSION_V10,
    PHYSICS_SUMMARY_DIM,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    normalize_obs_version,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

# ---------------------------------------------------------------------------
# Strict benchmark isolation: EXIT_TRAIN_0..1999 only.
# ---------------------------------------------------------------------------
EXIT_TRAIN_PREFIX = "EXIT_TRAIN_"
EXIT_TRAIN_MIN_INDEX = 0
EXIT_TRAIN_MAX_INDEX = 1999
EXIT_TRAIN_NUM_SEEDS = EXIT_TRAIN_MAX_INDEX - EXIT_TRAIN_MIN_INDEX + 1
DEFAULT_EXIT_TRAIN_MAX_INDEX = EXIT_TRAIN_MAX_INDEX
# Hard ceiling for the Rust seed_max_index/slot field (u32) and Python range checks.
EXIT_TRAIN_INDEX_CEILING = 2**32 - 1

FORBIDDEN_BENCHMARK_PREFIXES = ("GOLD_BENCH_", "WHITE_BENCH_")
FORBIDDEN_SEALED_PREFIXES = ("GOLD_HOLDOUT1", "SEALED_HOLDOUT2")
FORBIDDEN_OTHER_PREFIXES = (
    "DIAG_PROBE_",
    "STAKE_DIAG_",
    "TOKEN_TRAIN_",
    "FSD_BENCH_",
    "BLIND_GEN",
)
FORBIDDEN_SEED_MARKERS = (
    *FORBIDDEN_BENCHMARK_PREFIXES,
    *FORBIDDEN_SEALED_PREFIXES,
    *FORBIDDEN_OTHER_PREFIXES,
)

# ---------------------------------------------------------------------------
# Public pointer action schema constants (mirrors token_model/policy_math).
# ---------------------------------------------------------------------------
NUM_POINTER_ACTION_TYPES = 17
POINTER_ENTITY_SEQ_LEN = 49
POINTER_NUM_CARD_ENTITIES = 9
SUBSET_MAX = 256
SUBSET_FEAT_DIM = 10
NUM_MACRO_ACTIONS = 36

PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
POINTER_PLAY = 3
POINTER_DISCARD = 4
POINTER_BUY_SHOP = 5
POINTER_BUY_AND_USE = 6
POINTER_BUY_VOUCHER = 7
POINTER_BUY_PACK = 8
POINTER_PICK_PACK_ITEM = 11
POINTER_SELL_JOKER = 13
POINTER_USE_CONSUMABLE = 15
POINTER_REROLL_BOSS = 16
POINTER_CARD_TARGET_ACTION_TYPES: tuple[int, ...] = (
    POINTER_PICK_PACK_ITEM,
    POINTER_USE_CONSUMABLE,
)
POINTER_ENTITY_ACTION_TYPES: tuple[int, ...] = (5, 6, 7, 8, 11, 13, 14, 15)
POINTER_STATIC_ACTION_TYPES: tuple[int, ...] = (
    0,
    1,
    2,
    9,
    10,
    12,
    POINTER_REROLL_BOSS,
)
POINTER_BUY_ACTION_TYPES: tuple[int, ...] = (5, 6, 7, 8)

VERDANT_LEAF_BOSS_KEY = "bl_final_leaf"
PWIN_DROP_THRESHOLD = -0.15
SHOP_HIGH_LEVERAGE_DOLLARS = 6
CRITICAL_COMBAT_HANDS_LEFT = 2
# Action-agnostic public combat low-win trigger / fair low-win gate scaling.
LOW_WIN_COMBAT_PWIN_MAX = 0.10
LOW_WIN_RELATIVE_MIN_DELTA = 0.25
LOW_WIN_MIN_DELTA_FLOOR = 0.01

CL_RUNNING = 0
CL_CLEARED = 1
CL_LOST = 2
CL_ABORTED = 3
CL_INVALID = 4

CATEGORY_COMBAT_PANIC_SELL = "combat_panic_sell"
CATEGORY_MISSED_LETHAL_DISCARD = "missed_lethal_discard"
CATEGORY_SHOP_SKIP = "shop_skip"
CATEGORY_BOSS_BLUNDER = "boss_blunder"
CATEGORY_COMBAT_CRITICAL = "combat_critical"
CATEGORY_OTHER = "other"
CATEGORY_SHOP_DECISION = "shop_decision"
CATEGORY_PACK_OPENING = "pack_opening"
CATEGORY_BLIND_SELECT = "blind_select"
NONCOMBAT_EXPLORATION_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_SHOP_DECISION,
        CATEGORY_SHOP_SKIP,
        CATEGORY_PACK_OPENING,
        CATEGORY_BLIND_SELECT,
    }
)
# 0-heuristic non-sell action-type universe for non-combat exploration
# (public phase + legal mask only; no joker name/tier/price rules).
# shop_skip is the legacy shop-phase category emitted when --categories is
# omitted; it shares the same legal non-sell universe as shop_decision.
NONCOMBAT_EXPLORATION_ACTION_TYPES: dict[str, frozenset[int]] = {
    CATEGORY_SHOP_DECISION: frozenset({5, 7, 8, 9, 10}),
    CATEGORY_SHOP_SKIP: frozenset({5, 7, 8, 9, 10}),
    CATEGORY_PACK_OPENING: frozenset({11, 12}),
    CATEGORY_BLIND_SELECT: frozenset({0, 1, POINTER_REROLL_BOSS}),
}
NONCOMBAT_ANTE_BUCKETS: tuple[int, ...] = (1, 2, 3, 4, 5)  # 5 means 5+

BALANCED_COMBAT_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_COMBAT_PANIC_SELL,
        CATEGORY_MISSED_LETHAL_DISCARD,
        CATEGORY_BOSS_BLUNDER,
        CATEGORY_COMBAT_CRITICAL,
    }
)
BALANCED_NONCOMBAT_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_SHOP_DECISION,
        CATEGORY_BLIND_SELECT,
        CATEGORY_PACK_OPENING,
        CATEGORY_SHOP_SKIP,
    }
)
OPT_IN_CATEGORIES: tuple[str, ...] = (
    CATEGORY_SHOP_DECISION,
    CATEGORY_PACK_OPENING,
    CATEGORY_BLIND_SELECT,
)
COMBAT_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_COMBAT_PANIC_SELL,
        CATEGORY_MISSED_LETHAL_DISCARD,
        CATEGORY_BOSS_BLUNDER,
        CATEGORY_COMBAT_CRITICAL,
    }
)
NON_COMBAT_CATEGORIES: frozenset[str] = frozenset(
    {
        CATEGORY_SHOP_DECISION,
        CATEGORY_PACK_OPENING,
        CATEGORY_BLIND_SELECT,
        CATEGORY_SHOP_SKIP,
    }
)
REQUIRED_CATEGORIES: tuple[str, ...] = (
    CATEGORY_COMBAT_PANIC_SELL,
    CATEGORY_MISSED_LETHAL_DISCARD,
    CATEGORY_SHOP_SKIP,
    CATEGORY_BOSS_BLUNDER,
)
CATEGORIES: tuple[str, ...] = (
    *REQUIRED_CATEGORIES,
    CATEGORY_COMBAT_CRITICAL,
    CATEGORY_OTHER,
    *OPT_IN_CATEGORIES,
)
# Default review extraction used by the pipeline and review CLI. Includes the
# legacy shop_skip taxonomy plus pack_opening/blind_select; shop_decision remains
# an explicit opt-in alias that extracts every shop decision row.
DEFAULT_REVIEW_CATEGORIES: tuple[str, ...] = (
    CATEGORY_COMBAT_PANIC_SELL,
    CATEGORY_MISSED_LETHAL_DISCARD,
    CATEGORY_SHOP_SKIP,
    CATEGORY_BOSS_BLUNDER,
    CATEGORY_COMBAT_CRITICAL,
    CATEGORY_OTHER,
    CATEGORY_PACK_OPENING,
    CATEGORY_BLIND_SELECT,
)

SCHEMA_REPORT = "v38_postgame_review_report_v1"
SCHEMA_EXIT_RECORD = "v38_exit_review_v1"
SCHEMA_EXIT_DATASET = "v38_exit_review_dataset_v1"

# R2 action-agnostic paired CRN ExIt gate constants.
PAIRED_GATE_SPLIT_HALF = "split_half"
PAIRED_GATE_FULL_K_HOLM = "full_k_holm"
PAIRED_GATE_MODES: tuple[str, ...] = (PAIRED_GATE_SPLIT_HALF, PAIRED_GATE_FULL_K_HOLM)
UNIFORM_MULTI_ROUND_BLINDS = 2
POSITIVE_WINDOW_ANTE_MIN = 2
POSITIVE_WINDOW_ANTE_MAX = 5
POSITIVE_STRATA: tuple[str, ...] = ("x_mult", "scaling", "econ", "other")
POSITIVE_MIN_ROW_SHARE = 0.0
POSITIVE_MAX_ROW_SHARE = 0.25
POSITIVE_WEIGHT_SHARE_TARGET = 0.15
POSITIVE_WEIGHT_SHARE_CAP = 0.25
POSITIVE_WKIND_CORRECTIVE = 0.75
POSITIVE_WKIND_CONFIRMED = 0.5
POSITIVE_DELTA_NI = 0.02
POSITIVE_ALPHA_NI = 0.05
POSITIVE_REPEAT_K = 16
POSITIVE_STRATUM_ANTE_CAP = 0.60


# ---------------------------------------------------------------------------
# Seed isolation guards
# ---------------------------------------------------------------------------
def _validate_exit_seed_max_index(max_index: int) -> int:
    try:
        max_idx = int(max_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("exit seed max_index must be an integer") from exc
    if max_idx != max_index:
        raise ValueError("exit seed max_index must be an exact integer")
    if max_idx < EXIT_TRAIN_MIN_INDEX or max_idx > EXIT_TRAIN_INDEX_CEILING:
        raise ValueError(
            f"exit seed max_index must be in {EXIT_TRAIN_MIN_INDEX}..{EXIT_TRAIN_INDEX_CEILING}, "
            f"got {max_idx}"
        )
    return max_idx


def validate_exit_train_seed(
    seed: str, *, max_index: int = EXIT_TRAIN_MAX_INDEX
) -> str:
    """Validate a seed belongs strictly to the configurable EXIT_TRAIN namespace.

    Benchmark seeds (`GOLD_BENCH_*`, `WHITE_BENCH_*`) and sealed holdout seeds
    (`GOLD_HOLDOUT1*`, `SEALED_HOLDOUT2*`) are always rejected regardless of the
    configured upper bound. The default upper bound stays 1999 for compatibility.
    """
    max_idx = _validate_exit_seed_max_index(max_index)
    s = str(seed) if seed is not None else ""
    if not s:
        raise ValueError("EXIT_TRAIN seed must be non-empty")
    for marker in FORBIDDEN_SEALED_PREFIXES:
        if marker in s:
            raise ValueError(
                f"Refusing sealed holdout seed {s!r}: marker {marker!r} is strictly reserved"
            )
    for marker in FORBIDDEN_BENCHMARK_PREFIXES:
        if marker in s:
            raise ValueError(
                f"Refusing benchmark seed {s!r}: marker {marker!r} is not EXIT_TRAIN"
            )
    for marker in FORBIDDEN_SEED_MARKERS:
        if marker in s:
            raise ValueError(
                f"Refusing non-EXIT_TRAIN seed {s!r}: forbidden marker {marker!r}"
            )
    if not s.startswith(EXIT_TRAIN_PREFIX):
        raise ValueError(
            f"Seed {s!r} must use the strict EXIT_TRAIN namespace "
            f"({EXIT_TRAIN_PREFIX}0..{max_idx})"
        )
    suffix = s[len(EXIT_TRAIN_PREFIX) :]
    if not suffix or not suffix.isdigit():
        raise ValueError(f"Seed {s!r} has a non-numeric EXIT_TRAIN index")
    if len(suffix) > 1 and suffix.startswith("0"):
        raise ValueError(f"Seed {s!r} must use canonical integer formatting")
    idx = int(suffix)
    if not (EXIT_TRAIN_MIN_INDEX <= idx <= max_idx):
        raise ValueError(
            f"Seed {s!r} index {idx} is outside EXIT_TRAIN range "
            f"{EXIT_TRAIN_MIN_INDEX}..{max_idx}"
        )
    return s


def validate_exit_train_seed_range(
    seeds_start: int, num_seeds: int, *, max_index: int = EXIT_TRAIN_MAX_INDEX
) -> tuple[int, int]:
    """Validate a contiguous EXIT_TRAIN seed range and return `(start, count)`."""
    max_idx = _validate_exit_seed_max_index(max_index)
    try:
        start = int(seeds_start)
        count = int(num_seeds)
    except (TypeError, ValueError) as exc:
        raise ValueError("seeds_start and num_seeds must be integers") from exc
    if start != seeds_start or count != num_seeds:
        raise ValueError("seeds_start and num_seeds must be exact integers")
    if start < EXIT_TRAIN_MIN_INDEX:
        raise ValueError(
            f"seeds_start={start} below EXIT_TRAIN minimum {EXIT_TRAIN_MIN_INDEX}"
        )
    if count <= 0:
        raise ValueError(f"num_seeds must be > 0, got {count}")
    end = start + count - 1
    if end > max_idx:
        raise ValueError(
            f"Requested EXIT_TRAIN range {start}..{end} exceeds max index "
            f"{max_idx}; benchmark/sealed seeds are never allowed"
        )
    return start, count


def exit_train_seeds(
    seeds_start: int, num_seeds: int, *, max_index: int = EXIT_TRAIN_MAX_INDEX
) -> list[str]:
    """Return validated contiguous EXIT_TRAIN seed IDs."""
    start, count = validate_exit_train_seed_range(
        seeds_start, num_seeds, max_index=max_index
    )
    seeds = [f"{EXIT_TRAIN_PREFIX}{idx}" for idx in range(start, start + count)]
    for seed in seeds:
        validate_exit_train_seed(seed, max_index=max_index)
    return seeds


# ---------------------------------------------------------------------------
# Observation version helpers & public observation container
# ---------------------------------------------------------------------------
def _group_flat_offsets(version: str) -> tuple[int, ...]:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V10:
        return GROUP_FLAT_OFFSETS_V10
    if normalized in (OBS_VERSION_V8, OBS_VERSION_V9):
        return GROUP_FLAT_OFFSETS_V8
    offsets = [0]
    for name in TOKEN_GROUPS:
        offsets.append(offsets[-1] + GROUP_MAX_SLOTS[name] * GROUP_DIMS[name])
    return tuple(offsets)


def _group_dims(version: str) -> dict[str, int]:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V10:
        return GROUP_DIMS_V10
    return GROUP_DIMS_V8 if normalized in (OBS_VERSION_V8, OBS_VERSION_V9) else GROUP_DIMS


def _group_flat_dim(version: str) -> int:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V10:
        return GROUP_FLAT_DIM_V10
    if normalized in (OBS_VERSION_V8, OBS_VERSION_V9):
        return GROUP_FLAT_DIM_V8
    return _group_flat_offsets(version)[-1]


def _global_token_dim(version: str) -> int:
    normalized = normalize_obs_version(version)
    if normalized in (OBS_VERSION_V9, OBS_VERSION_V10):
        return GLOBAL_TOKEN_DIM_V9
    if normalized == OBS_VERSION_V8:
        return GLOBAL_TOKEN_DIM_V8
    return GLOBAL_TOKEN_DIM


@dataclass
class PublicObs:
    """All public model inputs + legal masks captured at one decision point."""

    global_obs: Any
    group_obs: Any
    cat_ids: Any
    pad_mask: Any
    physics_summary: Any
    action_type_mask: int
    entity_mask: Any
    card_active: Any
    card_min: Any
    card_max: Any
    card_allowed: Any
    card_forced: Any
    play_masks: Any
    play_feats: Any
    play_counts: Any
    disc_masks: Any
    disc_feats: Any
    disc_counts: Any
    macro_action_mask: Any
    obs_version: str = OBS_VERSION_V9


def _as_array(value: Any, shape: tuple[int, ...], dtype: Any) -> Any:
    if np is None:
        raise RuntimeError("numpy is required for public observation arrays")
    if value is None:
        return np.zeros(shape, dtype=dtype)
    arr = np.asarray(value, dtype=dtype)
    if arr.shape != shape:
        arr = arr.reshape(shape)
    return arr.copy()


def make_public_obs(
    *,
    global_obs: Any,
    group_obs: Any = None,
    cat_ids: Any = None,
    pad_mask: Any = None,
    physics_summary: Any = None,
    action_type_mask: int = 0,
    entity_mask: Any = None,
    card_active: Any = None,
    card_min: Any = None,
    card_max: Any = None,
    card_allowed: Any = None,
    card_forced: Any = None,
    play_masks: Any = None,
    play_feats: Any = None,
    play_counts: Any = 0,
    disc_masks: Any = None,
    disc_feats: Any = None,
    disc_counts: Any = 0,
    macro_action_mask: Any = None,
    obs_version: str = OBS_VERSION_V9,
) -> PublicObs:
    """Create a validated public observation snapshot with zero-filled defaults."""
    if np is None:
        raise RuntimeError("numpy is required to build PublicObs")
    version = normalize_obs_version(obs_version)
    g_dim = _global_token_dim(version)
    grp_dim = _group_flat_dim(version)
    cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS
    n_card = POINTER_NUM_CARD_ENTITIES
    n_at = NUM_POINTER_ACTION_TYPES

    def _scalar_int(value: Any) -> int:
        arr = np.asarray(value)
        return int(arr.reshape(-1)[0]) if arr.size else 0

    return PublicObs(
        global_obs=_as_array(global_obs, (g_dim,), np.float32),
        group_obs=_as_array(group_obs, (grp_dim,), np.float32),
        cat_ids=_as_array(cat_ids, (cat_stride,), np.int64),
        pad_mask=_as_array(pad_mask, (TOKEN_SEQ_LEN,), np.uint8),
        physics_summary=_as_array(
            physics_summary, (PHYSICS_SUMMARY_DIM,), np.float32
        ),
        action_type_mask=_scalar_int(action_type_mask),
        entity_mask=_as_array(entity_mask, (n_at,), np.uint64),
        card_active=_as_array(card_active, (n_card,), np.uint8),
        card_min=_as_array(card_min, (n_card,), np.uint8),
        card_max=_as_array(card_max, (n_card,), np.uint8),
        card_allowed=_as_array(card_allowed, (n_card,), np.uint32),
        card_forced=_as_array(card_forced, (n_card,), np.uint32),
        play_masks=_as_array(play_masks, (SUBSET_MAX,), np.uint16),
        play_feats=_as_array(play_feats, (SUBSET_MAX, SUBSET_FEAT_DIM), np.float32),
        play_counts=np.int32(_scalar_int(play_counts)),
        disc_masks=_as_array(disc_masks, (SUBSET_MAX,), np.uint16),
        disc_feats=_as_array(disc_feats, (SUBSET_MAX, SUBSET_FEAT_DIM), np.float32),
        disc_counts=np.int32(_scalar_int(disc_counts)),
        macro_action_mask=_as_array(macro_action_mask, (NUM_MACRO_ACTIONS,), np.uint8),
        obs_version=version,
    )


def public_obs_digest(public_obs: PublicObs) -> str:
    """Stable SHA-256 digest of all public observation/mask arrays (no hidden state)."""
    if np is None:
        raise RuntimeError("numpy is required for public_obs_digest")
    h = hashlib.sha256()
    h.update(public_obs.obs_version.encode("utf-8"))
    h.update(b"|")
    h.update(str(int(public_obs.action_type_mask)).encode("ascii"))
    for name in (
        "global_obs",
        "group_obs",
        "cat_ids",
        "pad_mask",
        "physics_summary",
        "entity_mask",
        "card_active",
        "card_min",
        "card_max",
        "card_allowed",
        "card_forced",
        "play_masks",
        "play_feats",
        "play_counts",
        "disc_masks",
        "disc_feats",
        "disc_counts",
        "macro_action_mask",
    ):
        arr = np.ascontiguousarray(getattr(public_obs, name))
        h.update(name.encode("ascii"))
        h.update(str(arr.dtype.str).encode("ascii"))
        h.update(str(tuple(int(x) for x in arr.shape)).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def decode_global_features(global_obs: Any) -> dict[str, Any]:
    """Decode the public `obs_v4` global feature prefix (177 dims)."""
    if np is None:
        raise RuntimeError("numpy is required for global decoding")
    g = np.asarray(global_obs, dtype=np.float64)
    phase_idx = int(np.argmax(g[:6]))
    ante = int(round(float(g[6]) * 8.0))
    round_num = int(round(float(g[7]) * 24.0))
    stake = int(round(float(g[8]) * 8.0))
    dollars = int(round(float(g[9]) * 25.0))
    hands_left = int(round(float(g[10]) * 6.0))
    discards_left = int(round(float(g[11]) * 6.0))
    is_boss = bool(float(g[78]) > 0.5) if g.size > 78 else False
    active_boss_key: str | None = None
    if g.size >= 78:
        active_idx = np.flatnonzero(g[50:78] > 0.9)
        if active_idx.size:
            idx = int(active_idx[0])
            if 0 <= idx < len(BOSS_BLIND_KEYS):
                active_boss_key = BOSS_BLIND_KEYS[idx]
    return {
        "phase_idx": phase_idx,
        "phase": PHASE_NAMES[phase_idx] if 0 <= phase_idx < len(PHASE_NAMES) else "unknown",
        "ante": ante,
        "round": round_num,
        "stake": stake,
        "dollars": dollars,
        "hands_left": hands_left,
        "discards_left": discards_left,
        "is_boss": is_boss,
        "active_boss_key": active_boss_key,
    }


def _group_slots(
    group_obs: Any, name: str, obs_version: str
) -> Any:
    if np is None:
        raise RuntimeError("numpy is required for token group decoding")
    row = np.asarray(group_obs, dtype=np.float32)
    offsets = _group_flat_offsets(obs_version)
    dims = _group_dims(obs_version)
    idx = TOKEN_GROUPS.index(name)
    start = offsets[idx]
    slots = int(GROUP_MAX_SLOTS[name])
    dim = int(dims[name])
    return row[start : start + slots * dim].reshape(slots, dim)


def decode_shop_items(public_obs: PublicObs) -> list[dict[str, Any]]:
    """Decode public shop token group rows into lightweight item metadata."""
    if np is None:
        raise RuntimeError("numpy is required for shop decoding")
    version = normalize_obs_version(public_obs.obs_version)
    feats = _group_slots(public_obs.group_obs, "shop", version)
    cats = np.asarray(public_obs.cat_ids, dtype=np.int64).reshape(
        ENTITY_SLOTS, NUM_CAT_FIELDS
    )
    pad = np.asarray(public_obs.pad_mask)
    # Entity slots before shop: hand(16) + jokers(10) + consumables(4) = 30.
    entity_start = sum(
        int(GROUP_MAX_SLOTS[n]) for n in ("hand", "jokers", "consumables")
    )
    token_start = 1 + entity_start
    items: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if token_start + slot < pad.size and bool(pad[token_start + slot]):
            continue
        row = feats[slot]
        ent = entity_start + slot
        subtype = int(cats[ent, 1]) if ent < cats.shape[0] else 0
        is_voucher = subtype == 5 or float(row[6]) > 0.5
        is_booster = subtype == 6 or float(row[7]) > 0.5
        kind = "voucher" if is_voucher else ("booster" if is_booster else "shop_item")
        items.append(
            {
                "slot": slot,
                "item_id": int(cats[ent, 0]) if ent < cats.shape[0] else 0,
                "subtype": subtype,
                "kind": kind,
                "is_joker": bool(subtype == 1),
                "cost": int(round(float(row[0]) * 15.0)),
            }
        )
    return items


def _has_legal_entity_buy(public_obs: PublicObs) -> bool:
    em = np.asarray(public_obs.entity_mask, dtype=np.uint64)
    for action_type in POINTER_BUY_ACTION_TYPES:
        if (
            int(public_obs.action_type_mask) & (1 << action_type)
            and action_type < em.size
            and int(em[action_type]) != 0
        ):
            return True
    return False


def has_legal_sell_joker(public_obs: PublicObs) -> bool:
    """True if the public legal mask exposes any SellJoker entity target."""
    if np is None:
        return False
    action_type = int(POINTER_SELL_JOKER)
    if not (int(public_obs.action_type_mask) & (1 << action_type)):
        return False
    em = np.asarray(public_obs.entity_mask, dtype=np.uint64).reshape(-1)
    return bool(action_type < em.size and int(em[action_type]) != 0)


def has_buyable_joker_pack_voucher(public_obs: PublicObs, dollars: int) -> bool:
    """True if a legal joker/pack/voucher offer is affordable in the public shop."""
    if np is None:
        return False
    if int(dollars) < SHOP_HIGH_LEVERAGE_DOLLARS:
        return False
    if not _has_legal_entity_buy(public_obs):
        return False
    for item in decode_shop_items(public_obs):
        if int(item["cost"]) > int(dollars):
            continue
        if item["kind"] in ("voucher", "booster"):
            return True
        if item["kind"] == "shop_item" and bool(item["is_joker"]):
            return True
    return False


def has_lethal_play_candidate(public_obs: PublicObs) -> bool:
    """True if any legal PlayHand subset is flagged as clearing the blind."""
    if np is None:
        return False
    count = int(np.asarray(public_obs.play_counts).reshape(-1)[0])
    if count <= 0:
        return False
    count = min(count, SUBSET_MAX)
    feats = np.asarray(public_obs.play_feats, dtype=np.float32)
    masks = np.asarray(public_obs.play_masks)
    if feats.shape[0] < count or masks.shape[0] < count:
        return False
    clear_flags = feats[:count, 2] >= 0.5
    legal_masks = masks[:count] != 0
    return bool(np.any(clear_flags & legal_masks))


# ---------------------------------------------------------------------------
# Pointer action & decision view
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PointerAction:
    action_type: int
    entity_slot: int = 0
    card_mask: int = 0
    target_mask: int = 0

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            int(self.action_type),
            int(self.entity_slot),
            int(self.card_mask),
            int(self.target_mask),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "action_type": int(self.action_type),
            "entity_slot": int(self.entity_slot),
            "card_mask": int(self.card_mask),
            "target_mask": int(self.target_mask),
        }


@dataclass
class DecisionView:
    """Public-state-only snapshot + policy/action context at one decision."""

    seed_id: str
    stake: int
    decision_index: int
    phase_idx: int
    phase: str
    orig_action: PointerAction
    p_win_prob: float
    prev_p_win_prob: float | None
    public_obs: PublicObs


@dataclass
class InflectionClassification:
    triggers: tuple[str, ...]
    category: str
    delta_step_pwin: float | None
    meta: dict[str, Any] = field(default_factory=dict)


def classify_inflection(
    view: DecisionView,
    *,
    categories: Sequence[str] | None = None,
    decoded_meta: dict[str, Any] | None = None,
) -> InflectionClassification | None:
    """Return inflection classification if this decision is high-leverage.

    Legacy/default behavior is unchanged. Phase-specific Shop/PackOpening/BlindSelect
    categories are opt-in: they only trigger when explicitly present in
    ``categories`` (i.e. ``--categories shop_decision,pack_opening,blind_select``).

    ``decoded_meta`` lets replay fast paths reuse an already-decoded
    ``decode_global_features(public_obs.global_obs)`` result without decoding twice.
    """
    if np is None:
        raise RuntimeError("numpy is required for inflection detection")
    active_categories = (
        {str(c).strip() for c in categories if str(c).strip()}
        if categories is not None
        else set()
    )
    obs = view.public_obs
    meta = (
        dict(decoded_meta)
        if decoded_meta is not None
        else decode_global_features(obs.global_obs)
    )
    phase_idx = int(view.phase_idx)
    phase = view.phase or str(meta.get("phase", "unknown"))
    delta_step: float | None = None
    if view.prev_p_win_prob is not None:
        delta_step = float(view.p_win_prob) - float(view.prev_p_win_prob)
    triggers: list[str] = []
    if delta_step is not None and delta_step <= PWIN_DROP_THRESHOLD:
        triggers.append("pwin_drop")
    is_boss = bool(meta["is_boss"])
    hands_left = int(meta["hands_left"])
    dollars = int(meta["dollars"])
    orig_type = int(view.orig_action.action_type)
    if phase_idx == 1:  # selecting_hand
        # Action-agnostic public-state triggers: never depend on the original
        # action type. Low-win combat states (including combat SellJoker panic
        # situations) and critical/boss states remain reachable as inflections.
        if hands_left <= CRITICAL_COMBAT_HANDS_LEFT or is_boss:
            triggers.append("critical_combat")
        if math.isfinite(float(view.p_win_prob)) and float(
            view.p_win_prob
        ) <= LOW_WIN_COMBAT_PWIN_MAX:
            triggers.append("low_win_combat")
    buyable_shop = False
    if phase_idx == 3:  # shop
        buyable_shop = has_buyable_joker_pack_voucher(obs, dollars)
        if buyable_shop:
            triggers.append("shop_high_leverage")
        if CATEGORY_SHOP_DECISION in active_categories:
            triggers.append("shop_decision")
    elif phase_idx == 4 and CATEGORY_PACK_OPENING in active_categories:
        triggers.append("pack_opening")
    elif phase_idx == 0 and CATEGORY_BLIND_SELECT in active_categories:
        triggers.append("blind_select")
    if not triggers:
        return None
    lethal_play = has_lethal_play_candidate(obs)
    if phase_idx == 1:
        # Public-state categories: boss/low-win/pwin-drop/legal-sell state
        # determine boss_blunder/combat_panic_sell independently of the
        # original action. The legacy missed_lethal_discard extraction label
        # intentionally still requires the original action to be Discard plus
        # a public lethal PlayHand; it is a diagnostic label only and never
        # changes the action-agnostic paired gate or excludes any action.
        # Verdant Leaf boss rows remain boss_blunder and are judged fairly.
        if orig_type == POINTER_DISCARD and lethal_play:
            category = CATEGORY_MISSED_LETHAL_DISCARD
        elif is_boss:
            category = CATEGORY_BOSS_BLUNDER
        elif has_legal_sell_joker(obs) and (
            "low_win_combat" in triggers or "pwin_drop" in triggers
        ):
            category = CATEGORY_COMBAT_PANIC_SELL
        else:
            category = CATEGORY_COMBAT_CRITICAL
    elif phase_idx == 3:
        if CATEGORY_SHOP_DECISION in active_categories:
            category = CATEGORY_SHOP_DECISION
        else:
            category = CATEGORY_SHOP_SKIP
    elif phase_idx == 4 and CATEGORY_PACK_OPENING in active_categories:
        category = CATEGORY_PACK_OPENING
    elif phase_idx == 0 and CATEGORY_BLIND_SELECT in active_categories:
        category = CATEGORY_BLIND_SELECT
    else:
        category = CATEGORY_OTHER
    meta.update(
        {
            "lethal_play_available": bool(lethal_play),
            "buyable_shop_offer": bool(buyable_shop),
            "delta_step_pwin": delta_step,
            "p_win_prob": float(view.p_win_prob),
            "prev_p_win_prob": (
                None if view.prev_p_win_prob is None else float(view.prev_p_win_prob)
            ),
            "phase": phase,
            "orig_action_type": orig_type,
            "opt_in_category": category in OPT_IN_CATEGORIES,
        }
    )
    return InflectionClassification(
        triggers=tuple(triggers),
        category=category,
        delta_step_pwin=delta_step,
        meta=meta,
    )


def detect_inflection(
    view: DecisionView,
    *,
    categories: Sequence[str] | None = None,
    decoded_meta: dict[str, Any] | None = None,
) -> InflectionClassification | None:
    """Alias of `classify_inflection` used by the review runner."""
    return classify_inflection(
        view, categories=categories, decoded_meta=decoded_meta
    )


# ---------------------------------------------------------------------------
# Top-M legal policy candidate selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CandidateSpec:
    action: PointerAction
    policy_logp: float | None = None
    is_original: bool = False


def _masked_log_softmax_1d(logits: Any, mask: Any) -> Any:
    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if x.shape != m.shape:
        raise ValueError(f"logits/mask shape mismatch: {x.shape} vs {m.shape}")
    out = np.full(x.shape, -math.inf, dtype=np.float64)
    if not np.any(m):
        return out
    valid = x[m]
    vmax = float(np.max(valid))
    if not math.isfinite(vmax):
        out[m] = -math.inf
        return out
    exps = np.exp(valid - vmax)
    lse = vmax + math.log(float(np.sum(exps)))
    out[m] = valid - lse
    return out


def _masked_log_softmax_rows(logits: Any, mask: Any) -> Any:
    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if x.shape != m.shape:
        raise ValueError(f"logits/mask shape mismatch: {x.shape} vs {m.shape}")
    out = np.full(x.shape, -math.inf, dtype=np.float64)
    for row in range(x.shape[0]):
        xr = x[row]
        mr = m[row]
        if not np.any(mr):
            continue
        valid = xr[mr]
        vmax = float(np.max(valid))
        if not math.isfinite(vmax):
            # Preserve the exact all -inf safety behavior for NaN/Inf logits.
            out[row, mr] = -math.inf
            continue
        exps = np.exp(valid - vmax)
        lse = vmax + math.log(float(np.sum(exps)))
        out[row, mr] = valid - lse
    return out


def _decode_action_type_mask(action_type_mask: int) -> Any:
    bits = int(action_type_mask) & ((1 << NUM_POINTER_ACTION_TYPES) - 1)
    shifts = np.arange(NUM_POINTER_ACTION_TYPES, dtype=np.uint32)
    return ((np.uint32(bits) >> shifts) & np.uint32(1)).astype(bool)


def _decode_entity_masks(entity_mask: Any) -> Any:
    em = np.asarray(entity_mask, dtype=np.uint64).reshape(NUM_POINTER_ACTION_TYPES)
    shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
    return (
        (em[:, None] >> shifts[None, :]) & np.uint64(1)
    ).astype(bool)


def _action_policy_logp(
    action: PointerAction,
    *,
    lp_type: Any,
    lp_ent: Any,
    play_lp: Any,
    play_masks: Any,
    disc_lp: Any,
    disc_masks: Any,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    card_logp_override: float | None = None,
) -> float | None:
    t = int(action.action_type)
    if t < 0 or t >= NUM_POINTER_ACTION_TYPES:
        return None
    base = float(lp_type[t])
    if not math.isfinite(base):
        return None
    if t == POINTER_PLAY:
        if action.card_mask == 0 or play_lp.size == 0:
            return None
        matches = np.flatnonzero(
            np.asarray(play_masks)[: play_lp.size] == int(action.card_mask)
        )
        if matches.size == 0:
            return None
        sub = float(play_lp[int(matches[0])])
        return base + sub if math.isfinite(sub) else None
    if t == POINTER_DISCARD:
        if action.card_mask == 0 or disc_lp.size == 0:
            return None
        matches = np.flatnonzero(
            np.asarray(disc_masks)[: disc_lp.size] == int(action.card_mask)
        )
        if matches.size == 0:
            return None
        sub = float(disc_lp[int(matches[0])])
        return base + sub if math.isfinite(sub) else None
    if t in POINTER_ENTITY_ACTION_TYPES:
        slot = int(action.entity_slot)
        if slot < 0 or slot >= lp_ent.shape[1]:
            return None
        ent = float(lp_ent[t, slot])
        if not math.isfinite(ent):
            return None
        card_lp = 0.0
        if t in POINTER_CARD_TARGET_ACTION_TYPES:
            if card_logp_override is not None:
                card_lp = float(card_logp_override)
            elif card_target_lookup is not None:
                entry = card_target_lookup.get((t, slot))
                if entry is not None and (int(entry[0]) & 0xFFFF) == (
                    int(action.target_mask) & 0xFFFF
                ):
                    card_lp = float(entry[1])
        if not math.isfinite(card_lp):
            return None
        return base + ent + card_lp
    return base


def _entity_action_with_target(
    action_type: int,
    entity_slot: int,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None,
) -> PointerAction:
    target_mask = 0
    if (
        int(action_type) in POINTER_CARD_TARGET_ACTION_TYPES
        and card_target_lookup is not None
    ):
        entry = card_target_lookup.get((int(action_type), int(entity_slot)))
        if entry is not None:
            target_mask = int(entry[0]) & 0xFFFF
    return PointerAction(
        action_type=int(action_type),
        entity_slot=int(entity_slot),
        card_mask=0,
        target_mask=target_mask,
    )


def _inject_noncombat_exploration_candidates(
    chosen: Sequence[CandidateSpec],
    *,
    orig_action: PointerAction,
    public_obs: PublicObs,
    category: str,
    max_candidates: int,
    lp_type: Any,
    lp_ent: Any,
    play_lp: Any,
    play_masks: Any,
    disc_lp: Any,
    disc_masks: Any,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    at_legal: Any | None = None,
    ent_legal: Any | None = None,
) -> list[CandidateSpec]:
    """Legal-action-space stratification for non-combat review candidates.

    0-heuristic: uses only legal action-type/entity masks and deterministic
    round-robin/first-legal-slot selection. No joker/price/strategy policy.
    """
    category_s = str(category)
    if category_s not in NONCOMBAT_EXPLORATION_CATEGORIES:
        return list(chosen)
    m = max(2, int(max_candidates))
    result = list(chosen[:m])
    if not result:
        return result
    if at_legal is None:
        at_legal = _decode_action_type_mask(int(public_obs.action_type_mask))
    if ent_legal is None:
        ent_legal = _decode_entity_masks(public_obs.entity_mask)
    orig_tuple = orig_action.as_tuple()
    protected_indices: set[int] = set()
    for i, cand in enumerate(result):
        if cand.is_original or cand.action.as_tuple() == orig_tuple:
            protected_indices.add(i)
            break
    existing_tuples = {c.action.as_tuple() for c in result}

    def _protect_existing_type(action_type: int) -> bool:
        for i, cand in enumerate(result):
            if int(cand.action.action_type) == int(action_type):
                protected_indices.add(i)
                return True
        return False

    def _legal_slots(action_type: int) -> list[int]:
        if not bool(at_legal[action_type]):
            return []
        return [int(x) for x in np.flatnonzero(ent_legal[action_type]).tolist()]

    def _legal_actions_for_type(action_type: int) -> list[PointerAction]:
        if action_type in (5, 6, 7, 8, 11):
            return [
                _entity_action_with_target(
                    action_type, slot, card_target_lookup
                )
                for slot in _legal_slots(action_type)
            ]
        if bool(at_legal[action_type]):
            return [PointerAction(action_type, 0, 0, 0)]
        return []

    required_types: list[int] = []
    if category_s in (CATEGORY_SHOP_DECISION, CATEGORY_SHOP_SKIP):
        required_types = [10, 9, 7, 5, 8]  # LeaveShop/reroll/voucher/buy_shop/buy_pack
    elif category_s == CATEGORY_PACK_OPENING:
        required_types = [12, 11]  # skip_pack/pick_pack_item
    elif category_s == CATEGORY_BLIND_SELECT:
        required_types = [
            0,
            1,
            POINTER_REROLL_BOSS,
        ]  # select_blind/skip_blind/reroll_boss

    mandatory_actions: list[PointerAction] = []
    extra_actions: list[PointerAction] = []
    for action_type in required_types:
        legal_actions = _legal_actions_for_type(action_type)
        if not legal_actions:
            continue
        existing_for_type = [
            c for c in result if int(c.action.action_type) == action_type
        ]
        if action_type == POINTER_PICK_PACK_ITEM:
            legal_tuples = {a.as_tuple() for a in legal_actions}
            for i, cand in enumerate(result):
                if (
                    int(cand.action.action_type) == action_type
                    and cand.action.as_tuple() in legal_tuples
                ):
                    protected_indices.add(i)
            mandatory_actions.extend(
                a for a in legal_actions if a.as_tuple() not in existing_tuples
            )
            continue
        if existing_for_type:
            _protect_existing_type(action_type)
        else:
            mandatory_actions.append(legal_actions[0])
        # Stratified extra slots (additional legal slots of the same action type)
        # fill any remaining removable capacity after mandatory coverage.
        for a in legal_actions:
            if a.as_tuple() not in existing_tuples:
                extra_actions.append(a)

    mandatory_missing: list[PointerAction] = []
    seen_actions = set(existing_tuples)
    for action in mandatory_actions:
        if action.as_tuple() in seen_actions:
            continue
        seen_actions.add(action.as_tuple())
        mandatory_missing.append(action)
    # Preserve orig + top policy candidates while guaranteeing mandatory coverage.
    available_for_top = max(
        0, m - len(protected_indices) - len(mandatory_missing)
    )
    top_keep = min(2, available_for_top)
    kept_top = 0
    for i, cand in enumerate(result):
        if kept_top >= top_keep:
            break
        if i in protected_indices or cand.is_original:
            continue
        protected_indices.add(i)
        kept_top += 1
    inject_actions: list[PointerAction] = list(mandatory_missing)
    for action in extra_actions:
        if action.as_tuple() not in seen_actions:
            seen_actions.add(action.as_tuple())
            inject_actions.append(action)

    existing_tuples = {c.action.as_tuple() for c in result}
    injected_specs: list[tuple[PointerAction, CandidateSpec]] = []
    for action in inject_actions:
        if action.as_tuple() in existing_tuples:
            continue
        existing_tuples.add(action.as_tuple())
        logp = _action_policy_logp(
            action,
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_lp=play_lp,
            play_masks=play_masks,
            disc_lp=disc_lp,
            disc_masks=disc_masks,
            card_target_lookup=card_target_lookup,
            card_logp_override=None,
        )
        injected_specs.append(
            (
                action,
                CandidateSpec(
                    action=PointerAction(*action.as_tuple()),
                    policy_logp=logp,
                    is_original=False,
                ),
            )
        )
    mandatory_keys = {a.as_tuple() for a in mandatory_missing}
    for action, spec in injected_specs:
        if len(result) < m:
            result.append(spec)
            protected_indices.add(len(result) - 1)
            continue
        replace_idx = next(
            (
                i
                for i in range(len(result) - 1, -1, -1)
                if i not in protected_indices and not result[i].is_original
            ),
            None,
        )
        if replace_idx is None and action.as_tuple() in mandatory_keys:
            # Tight-budget mandatory coverage (e.g. blind_select RerollBoss)
            # may displace a previously protected non-original candidate while
            # never displacing the original decision.
            replace_idx = next(
                (
                    i
                    for i in range(len(result) - 1, -1, -1)
                    if not result[i].is_original
                ),
                None,
            )
        if replace_idx is None:
            break
        result[replace_idx] = spec
        protected_indices.add(replace_idx)
    return result[:m]


def build_policy_candidates(
    *,
    orig_action: PointerAction,
    lp_type: Any,
    lp_ent: Any,
    play_logits: Any,
    play_masks: Any,
    play_count: int,
    disc_logits: Any,
    disc_masks: Any,
    disc_count: int,
    action_type_mask: int,
    entity_mask: Any,
    candidates_m: int = 4,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    orig_card_logp: float | None = None,
    noncombat_category: str | None = None,
    noncombat_candidates_m: int | None = None,
    noncombat_exploration_injection: bool = False,
    public_obs: PublicObs | None = None,
    at_legal: Any | None = None,
    ent_legal: Any | None = None,
) -> list[CandidateSpec]:
    """Select top-M legal policy candidates (action-agnostic; original retained).

    ``card_target_lookup`` maps ``(action_type, entity_slot)`` to the model's
    greedy legal ``(target_mask, card_target_logp)`` for PickPackItem and
    UseConsumable actions. The resulting candidate logp is the exact factorized
    total log-probability (type + entity + card-target + subset), matching
    ``ExitDistillationDataset`` / GISE total logp.

    When ``noncombat_category`` is one of
    shop_decision/shop_skip/pack_opening/blind_select and
    ``noncombat_exploration_injection=True``, the candidate budget expands to
    ``max(candidates_m, noncombat_candidates_m)``, non-original candidates are
    restricted to the 0-heuristic non-sell legal action-type universe
    (``NONCOMBAT_EXPLORATION_ACTION_TYPES``; original action always retained),
    and missing legal-space actions are injected (requires ``public_obs``).
    """
    if np is None:
        raise RuntimeError("numpy is required for candidate selection")
    m = int(candidates_m)
    if m < 1:
        raise ValueError(f"candidates_m must be >= 1, got {m}")
    noncombat_enabled = bool(
        noncombat_exploration_injection
        and noncombat_category is not None
        and str(noncombat_category) in NONCOMBAT_EXPLORATION_CATEGORIES
        and public_obs is not None
    )
    if noncombat_enabled:
        m = max(m, int(noncombat_candidates_m or m))
    allowed_noncombat_types: frozenset[int] | None = (
        NONCOMBAT_EXPLORATION_ACTION_TYPES.get(str(noncombat_category))
        if noncombat_enabled
        else None
    )
    lp_type_arr = np.asarray(lp_type, dtype=np.float64).reshape(-1)
    lp_ent_arr = np.asarray(lp_ent, dtype=np.float64).reshape(
        NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN
    )
    if at_legal is None:
        at_legal = _decode_action_type_mask(action_type_mask)
    if ent_legal is None:
        ent_legal = _decode_entity_masks(entity_mask)
    p_count = max(0, min(int(play_count), SUBSET_MAX))
    d_count = max(0, min(int(disc_count), SUBSET_MAX))
    play_masks_arr = np.asarray(play_masks).reshape(-1)
    disc_masks_arr = np.asarray(disc_masks).reshape(-1)
    play_lp = (
        _masked_log_softmax_1d(
            play_logits[:p_count], play_masks_arr[:p_count] != 0
        )
        if p_count > 0
        else np.zeros((0,), dtype=np.float64)
    )
    disc_lp = (
        _masked_log_softmax_1d(
            disc_logits[:d_count], disc_masks_arr[:d_count] != 0
        )
        if d_count > 0
        else np.zeros((0,), dtype=np.float64)
    )
    orig_lp = _action_policy_logp(
        orig_action,
        lp_type=lp_type_arr,
        lp_ent=lp_ent_arr,
        play_lp=play_lp,
        play_masks=play_masks_arr,
        disc_lp=disc_lp,
        disc_masks=disc_masks_arr,
        card_target_lookup=card_target_lookup,
        card_logp_override=orig_card_logp,
    )
    orig_tuple = orig_action.as_tuple()
    orig = CandidateSpec(
        action=PointerAction(*orig_tuple),
        policy_logp=orig_lp,
        is_original=True,
    )
    ranked: list[tuple[float, tuple[int, int, int, int]]] = []
    seen: set[tuple[int, int, int, int]] = {orig_tuple}
    isfinite = math.isfinite
    at_legal_local = at_legal
    ranked_append = ranked.append
    seen_add = seen.add

    def _add_key(key: tuple[int, int, int, int], score: float) -> None:
        if key in seen or key[0] < 0 or key[0] >= NUM_POINTER_ACTION_TYPES:
            return
        if not bool(at_legal_local[key[0]]):
            return
        if (
            allowed_noncombat_types is not None
            and int(key[0]) not in allowed_noncombat_types
        ):
            return
        if not isfinite(score):
            return
        seen_add(key)
        ranked_append((float(score), key))

    for t in POINTER_STATIC_ACTION_TYPES:
        if bool(at_legal[t]):
            _add_key((t, 0, 0, 0), float(lp_type_arr[t]))
    if bool(at_legal[POINTER_PLAY]) and p_count > 0:
        base = float(lp_type_arr[POINTER_PLAY])
        for slot in range(p_count):
            cm = int(play_masks_arr[slot])
            if cm == 0:
                continue
            _add_key(
                (POINTER_PLAY, 0, cm, 0), base + float(play_lp[slot])
            )
    if bool(at_legal[POINTER_DISCARD]) and d_count > 0:
        base = float(lp_type_arr[POINTER_DISCARD])
        for slot in range(d_count):
            cm = int(disc_masks_arr[slot])
            if cm == 0:
                continue
            _add_key(
                (POINTER_DISCARD, 0, cm, 0), base + float(disc_lp[slot])
            )
    card_lookup = card_target_lookup
    for t in POINTER_ENTITY_ACTION_TYPES:
        if not bool(at_legal[t]):
            continue
        base = float(lp_type_arr[t])
        is_card_target = (
            t in POINTER_CARD_TARGET_ACTION_TYPES and card_lookup is not None
        )
        for slot in np.flatnonzero(ent_legal[t]).tolist():
            target_mask = 0
            card_lp = 0.0
            if is_card_target:
                entry = card_lookup.get((t, slot))
                if entry is not None:
                    target_mask = int(entry[0]) & 0xFFFF
                    card_lp = float(entry[1])
            score = base + float(lp_ent_arr[t, slot]) + card_lp
            _add_key((t, slot, 0, target_mask), score)
    ranked.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[CandidateSpec] = [orig]
    for score, key in ranked:
        if len(chosen) >= m:
            break
        chosen.append(
            CandidateSpec(
                action=PointerAction(*key), policy_logp=score, is_original=False
            )
        )
    # R2 action-agnostic candidate selection: pure top-M policy candidates plus
    # the original decision. No action-type forcing (legacy SellJoker/Discard
    # forced PlayHand candidate removed).
    if noncombat_enabled and public_obs is not None and noncombat_category is not None:
        inject_at_legal = (
            at_legal
            if int(public_obs.action_type_mask) == int(action_type_mask)
            else None
        )
        inject_ent_legal = (
            ent_legal
            if np.array_equal(
                np.asarray(public_obs.entity_mask, dtype=np.uint64),
                np.asarray(entity_mask, dtype=np.uint64),
            )
            else None
        )
        chosen = _inject_noncombat_exploration_candidates(
            chosen,
            orig_action=orig_action,
            public_obs=public_obs,
            category=str(noncombat_category),
            max_candidates=m,
            lp_type=lp_type_arr,
            lp_ent=lp_ent_arr,
            play_lp=play_lp,
            play_masks=play_masks_arr,
            disc_lp=disc_lp,
            disc_masks=disc_masks_arr,
            card_target_lookup=card_target_lookup,
            at_legal=inject_at_legal,
            ent_legal=inject_ent_legal,
        )
    return chosen[:m]


# ---------------------------------------------------------------------------
# Fresh RNG seed schedule (public-observation-derived, never episode RNG)
# ---------------------------------------------------------------------------
def fresh_rollout_seed_ids(
    public_digest: str, candidate_index: int, rollouts_k: int
) -> list[str]:
    """Deterministic fresh RNG seed IDs derived from public digest + indices."""
    if rollouts_k <= 0:
        raise ValueError(f"rollouts_k must be > 0, got {rollouts_k}")
    if candidate_index < 0:
        raise ValueError(f"candidate_index must be >= 0, got {candidate_index}")
    digest = str(public_digest)
    if not digest:
        raise ValueError("public_digest must be non-empty")
    seeds: list[str] = []
    for r in range(int(rollouts_k)):
        token = hashlib.sha256(
            f"{digest}:candidate={int(candidate_index)}:rollout={r}".encode()
        ).hexdigest()[:16]
        seeds.append(
            f"FRESH_RNG_{digest[:16]}_c{int(candidate_index)}_r{r}_{token}"
        )
    return seeds


def build_rollout_seed_schedule(
    public_digest: str, num_candidates: int, rollouts_k: int
) -> list[list[str]]:
    """Per-candidate K fresh seed IDs; all IDs globally unique."""
    if num_candidates <= 0:
        raise ValueError(f"num_candidates must be > 0, got {num_candidates}")
    schedule = [
        fresh_rollout_seed_ids(public_digest, c, rollouts_k)
        for c in range(int(num_candidates))
    ]
    flat = [seed for group in schedule for seed in group]
    if len(set(flat)) != len(flat):
        raise ValueError("fresh rollout seed schedule contains duplicates")
    return schedule


def validate_fresh_rollout_seeds(
    episode_seed_id: str,
    seed_ids: Sequence[str],
    *,
    forbidden_seeds: Sequence[str] = (),
) -> None:
    """Guard: K rollout seeds must be unique and never reuse an episode RNG seed."""
    seeds = [str(s) for s in seed_ids]
    if not seeds:
        raise ValueError("rollout seed list must be non-empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("fresh rollout seeds must be unique across K rollouts")
    forbidden = {str(episode_seed_id), *(str(x) for x in forbidden_seeds if str(x))}
    for seed in seeds:
        if seed in forbidden:
            raise ValueError(
                f"fresh rollout seed {seed!r} reuses original episode seed identity"
            )
        if any(marker in seed for marker in FORBIDDEN_SEED_MARKERS):
            raise ValueError(
                f"fresh rollout seed {seed!r} contains forbidden benchmark/holdout marker"
            )


def fresh_world_seed_ids(
    public_digest: str, rollouts_k: int, *, world_offset: int = 0
) -> list[str]:
    """Deterministic paired CRN world seed IDs derived from public digest + world index."""
    if int(rollouts_k) <= 0:
        raise ValueError(f"rollouts_k must be > 0, got {rollouts_k}")
    if int(world_offset) < 0:
        raise ValueError(f"world_offset must be >= 0, got {world_offset}")
    digest = str(public_digest)
    if not digest:
        raise ValueError("public_digest must be non-empty")
    seeds: list[str] = []
    for r in range(int(rollouts_k)):
        w = int(world_offset) + r
        token = hashlib.sha256(f"{digest}:world={w}".encode()).hexdigest()[:16]
        seeds.append(f"FRESH_RNG_{digest[:16]}_w{w}_{token}")
    return seeds


def build_paired_rollout_seed_schedule(
    public_digest: str, num_candidates: int, rollouts_k: int, *, world_offset: int = 0
) -> list[list[str]]:
    """Paired CRN schedule: every candidate sees the exact same K world seeds."""
    if int(num_candidates) <= 0:
        raise ValueError(f"num_candidates must be > 0, got {num_candidates}")
    world_seeds = fresh_world_seed_ids(
        public_digest, int(rollouts_k), world_offset=int(world_offset)
    )
    return [list(world_seeds) for _ in range(int(num_candidates))]


def validate_paired_rollout_seeds(
    episode_seed_id: str,
    schedule: Sequence[Sequence[str]],
    *,
    forbidden_seeds: Sequence[str] = (),
) -> None:
    """Guard paired CRN schedule: identical per-candidate world lists, unique worlds."""
    rows = [[str(s) for s in grp] for grp in schedule]
    if not rows or not rows[0]:
        raise ValueError("paired rollout seed schedule must be non-empty")
    k = len(rows[0])
    if any(len(row) != k for row in rows):
        raise ValueError("paired rollout seed schedule must have uniform K across candidates")
    first = rows[0]
    for row in rows[1:]:
        if row != first:
            raise ValueError("paired rollout seed schedule must be identical across candidates")
    if len(set(first)) != k:
        raise ValueError("paired rollout world seeds must be unique across K worlds")
    forbidden = {str(episode_seed_id), *(str(x) for x in forbidden_seeds if str(x))}
    for seed in first:
        if seed in forbidden:
            raise ValueError(
                f"fresh rollout seed {seed!r} reuses original episode seed identity"
            )
        if any(marker in seed for marker in FORBIDDEN_SEED_MARKERS):
            raise ValueError(
                f"fresh rollout seed {seed!r} contains forbidden benchmark/holdout marker"
            )


# ---------------------------------------------------------------------------
# Significance filter & PIMC simulator orchestration
# ---------------------------------------------------------------------------
@dataclass
class SignificanceResult:
    orig_mean_pwin: float
    orig_se_pwin: float
    best_mean_pwin: float
    best_se_pwin: float
    delta_pwin: float
    combined_se: float
    z_score: float
    accepted: bool
    reason: str
    lcb: float = float("nan")
    ucb: float = float("nan")
    n_pairs: int = 0
    alpha: float = 0.05
    zero_variance: bool = False
    exact_sign_pvalue: float | None = None


def _sample_mean_se(scores: Any) -> tuple[float, float]:
    if np is None:
        raise RuntimeError("numpy is required for significance stats")
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    if n < 2:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(float(n)))
    return mean, se


def pwin_tie_combined_se(se_a: float, se_b: float) -> float:
    """Combined candidate SE for two p_win estimates (0 if unavailable)."""
    a = float(se_a)
    b = float(se_b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return 0.0
    return math.sqrt(max(0.0, a) ** 2 + max(0.0, b) ** 2)


def pwin_tie_threshold(
    pwin_tie_eps: float, se_mult: float, combined_se: float
) -> float:
    """SE-aware p_win tie threshold: max(eps, se_mult * combined_se)."""
    eps = float(pwin_tie_eps)
    sm = float(se_mult)
    cs = float(combined_se)
    if sm > 0.0 and math.isfinite(cs) and cs > 0.0:
        return max(eps, sm * cs)
    return eps


def evaluate_significance(
    orig_scores: Sequence[float],
    best_scores: Sequence[float],
    *,
    min_delta_pwin: float = 0.05,
    z_thresh: float = 1.645,
) -> SignificanceResult:
    """Variance-aware acceptance gate for a counterfactual correction."""
    o = np.asarray(orig_scores, dtype=np.float64).reshape(-1)
    b = np.asarray(best_scores, dtype=np.float64).reshape(-1)
    o = o[np.isfinite(o)]
    b = b[np.isfinite(b)]
    if o.size == 0 or b.size == 0:
        return SignificanceResult(
            orig_mean_pwin=float("nan"),
            orig_se_pwin=float("nan"),
            best_mean_pwin=float("nan"),
            best_se_pwin=float("nan"),
            delta_pwin=float("nan"),
            combined_se=float("nan"),
            z_score=0.0,
            accepted=False,
            reason="no_valid_rollouts",
        )
    orig_mean, orig_se = _sample_mean_se(o)
    best_mean, best_se = _sample_mean_se(b)
    delta = best_mean - orig_mean
    if o.size < 2 or b.size < 2:
        return SignificanceResult(
            orig_mean_pwin=orig_mean,
            orig_se_pwin=orig_se,
            best_mean_pwin=best_mean,
            best_se_pwin=best_se,
            delta_pwin=delta,
            combined_se=float("nan"),
            z_score=0.0,
            accepted=False,
            reason="insufficient_rollouts",
        )
    combined_se = math.sqrt(orig_se * orig_se + best_se * best_se)
    zero_variance = bool(combined_se <= 1e-12)
    min_nonzero = 4
    if zero_variance:
        # No ZERO_SE_Z_SENTINEL: zero-variance paired evidence uses an exact
        # sign rule requiring at least min_nonzero non-zero pairs.
        diffs = np.asarray(b - o, dtype=np.float64) if o.size == b.size else np.asarray([], dtype=np.float64)
        n_nonzero = int(np.sum(diffs != 0.0)) if diffs.size else 0
        z_score = (
            float("inf") if delta > 0 else (float("-inf") if delta < 0 else 0.0)
        )
        zero_ok = bool(delta > 0.0 and n_nonzero >= min_nonzero)
    else:
        z_score = delta / combined_se
        zero_ok = False
    if delta <= 0.0:
        accepted = False
        reason = "non_positive_delta"
    elif delta < float(min_delta_pwin):
        accepted = False
        reason = "below_min_delta"
    elif zero_variance and not zero_ok:
        accepted = False
        reason = "zero_variance_insufficient_nonzero"
    elif z_score < float(z_thresh):
        accepted = False
        reason = "below_z_threshold"
    else:
        accepted = True
        reason = "accepted"
    return SignificanceResult(
        orig_mean_pwin=orig_mean,
        orig_se_pwin=orig_se,
        best_mean_pwin=best_mean,
        best_se_pwin=best_se,
        delta_pwin=delta,
        combined_se=combined_se,
        z_score=float(z_score),
        accepted=accepted,
        reason=reason,
        zero_variance=zero_variance,
    )



# ---------------------------------------------------------------------------
# R2 paired CRN statistics (action-agnostic, float64 gate stats)
# ---------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta (Numerical Recipes)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = float(a + b)
    qap = float(a + 1.0)
    qam = float(a - 1.0)
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return float(h)


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    """CDF of Student's t distribution for df >= 1."""
    df_i = int(df)
    if df_i < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    x = float(t)
    if not math.isfinite(x):
        return 0.0 if x < 0 else 1.0
    if x == 0.0:
        return 0.5
    p = 0.5 * _betai(0.5 * df_i, 0.5, df_i / (df_i + x * x))
    return 1.0 - p if x > 0 else p


@lru_cache(maxsize=256)
def student_t_ppf(p: float, df: int) -> float:
    """Inverse Student's t CDF via deterministic bisection (df >= 1)."""
    df_i = int(df)
    if df_i < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    prob = float(p)
    if not (0.0 < prob < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    if prob == 0.5:
        return 0.0
    if prob < 0.5:
        return -student_t_ppf(1.0 - prob, df_i)
    lo, hi = 0.0, 1.0
    while student_t_cdf(hi, df_i) < prob and hi < 1.0e12:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df_i) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def exact_sign_test_pvalue(n_positive: int, n_negative: int) -> float:
    """One-sided exact sign-test p-value for positive paired differences."""
    pos = int(max(0, n_positive))
    neg = int(max(0, n_negative))
    n = pos + neg
    if n <= 0:
        return 1.0
    if pos <= 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(pos, n + 1))
    return float(min(1.0, tail / float(2**n)))


@dataclass
class PairedDeltaStats:
    n_total: int
    n_pairs: int
    invalid_pairs: int
    invalid_pair_frac: float
    mean: float
    se: float
    df: int
    t_crit: float
    lcb: float
    ucb: float
    z_score: float
    p_value: float
    n_nonzero: int
    n_positive: int
    n_negative: int
    zero_variance: bool
    exact_sign_pvalue: float | None
    zero_variance_accept: bool


def paired_delta_stats(
    x_alt: Any,
    x_orig: Any,
    *,
    valid_alt: Any | None = None,
    valid_orig: Any | None = None,
    valid_mask: Any | None = None,
    alpha: float = 0.05,
    min_nonzero_pairs: int = 4,
) -> PairedDeltaStats:
    """Paired CRN complete-case difference stats (alt - orig), float64."""
    if np is None:
        raise RuntimeError("numpy is required for paired stats")
    alt = np.asarray(x_alt, dtype=np.float64).reshape(-1)
    orig = np.asarray(x_orig, dtype=np.float64).reshape(-1)
    if alt.shape != orig.shape:
        raise ValueError(f"paired score shape mismatch: {alt.shape} vs {orig.shape}")
    k = int(alt.size)
    v_alt = np.isfinite(alt) & (alt >= 0.0) & (alt <= 1.0)
    v_orig = np.isfinite(orig) & (orig >= 0.0) & (orig <= 1.0)
    if valid_alt is not None:
        va = np.asarray(valid_alt, dtype=bool).reshape(-1)
        if va.size == k:
            v_alt &= va
    if valid_orig is not None:
        vo = np.asarray(valid_orig, dtype=bool).reshape(-1)
        if vo.size == k:
            v_orig &= vo
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if vm.size == k:
            v_alt &= vm
            v_orig &= vm
    pair_valid = v_alt & v_orig
    n_pairs = int(np.sum(pair_valid))
    invalid_pairs = int(k - n_pairs)
    invalid_frac = float(invalid_pairs) / float(k) if k > 0 else 1.0
    diffs = (alt - orig)[pair_valid]
    n_nonzero = int(np.sum(diffs != 0.0))
    n_pos = int(np.sum(diffs > 0.0))
    n_neg = int(np.sum(diffs < 0.0))
    if n_pairs == 0:
        return PairedDeltaStats(
            n_total=k,
            n_pairs=0,
            invalid_pairs=invalid_pairs,
            invalid_pair_frac=invalid_frac,
            mean=float("nan"),
            se=float("nan"),
            df=0,
            t_crit=float("nan"),
            lcb=float("nan"),
            ucb=float("nan"),
            z_score=0.0,
            p_value=1.0,
            n_nonzero=0,
            n_positive=0,
            n_negative=0,
            zero_variance=True,
            exact_sign_pvalue=1.0,
            zero_variance_accept=False,
        )
    mean = float(np.mean(diffs))
    if n_pairs >= 2:
        se = float(np.std(diffs, ddof=1) / math.sqrt(float(n_pairs)))
        df = n_pairs - 1
        t_crit = student_t_ppf(1.0 - float(alpha), df)
    else:
        se = float("nan")
        df = 0
        t_crit = float("nan")
    zero_var = bool(n_pairs >= 2 and math.isfinite(se) and se <= 1e-12)
    if zero_var:
        se = 0.0
        lcb = mean
        ucb = mean
    elif n_pairs >= 2:
        lcb = mean - t_crit * se
        ucb = mean + t_crit * se
    else:
        lcb = float("nan")
        ucb = float("nan")
    if zero_var:
        z = float("inf") if mean > 0 else (float("-inf") if mean < 0 else 0.0)
        pval = exact_sign_test_pvalue(n_pos, n_neg)
        sign_p = pval
    elif n_pairs >= 2 and se > 1e-12:
        z = mean / se
        pval = float(1.0 - student_t_cdf(z, df))
        sign_p = exact_sign_test_pvalue(n_pos, n_neg)
    else:
        z = 0.0
        pval = 1.0
        sign_p = exact_sign_test_pvalue(n_pos, n_neg)
    zero_ok = bool(
        zero_var and mean > 0.0 and n_nonzero >= int(min_nonzero_pairs)
    )
    return PairedDeltaStats(
        n_total=k,
        n_pairs=n_pairs,
        invalid_pairs=invalid_pairs,
        invalid_pair_frac=invalid_frac,
        mean=mean,
        se=float(se),
        df=int(df),
        t_crit=float(t_crit),
        lcb=float(lcb),
        ucb=float(ucb),
        z_score=float(z),
        p_value=float(pval),
        n_nonzero=int(n_nonzero),
        n_positive=int(n_pos),
        n_negative=int(n_neg),
        zero_variance=zero_var,
        exact_sign_pvalue=float(sign_p) if sign_p is not None else None,
        zero_variance_accept=zero_ok,
    )


def _subset_paired_stats(
    x_alt: Any,
    x_orig: Any,
    indices: Sequence[int],
    *,
    valid_alt: Any,
    valid_orig: Any,
    alpha: float,
    min_nonzero_pairs: int,
) -> PairedDeltaStats:
    idx = np.asarray(list(indices), dtype=np.int64)
    if idx.size == 0:
        z = np.zeros((0,), dtype=np.float64)
        f = np.zeros((0,), dtype=bool)
        return paired_delta_stats(
            z, z, valid_alt=f, valid_orig=f, alpha=alpha,
            min_nonzero_pairs=min_nonzero_pairs,
        )
    alt = np.asarray(x_alt, dtype=np.float64).reshape(-1)[idx]
    orig = np.asarray(x_orig, dtype=np.float64).reshape(-1)[idx]
    va = np.asarray(valid_alt, dtype=bool).reshape(-1)[idx]
    vo = np.asarray(valid_orig, dtype=bool).reshape(-1)[idx]
    return paired_delta_stats(
        alt,
        orig,
        valid_alt=va,
        valid_orig=vo,
        alpha=alpha,
        min_nonzero_pairs=min_nonzero_pairs,
    )


def split_world_folds(public_digest: str, k: int) -> tuple[list[int], list[int]]:
    """Deterministic two-fold hash split of K paired CRN worlds (A discovery / B confirmation)."""
    k_i = int(k)
    if k_i <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    digest = str(public_digest)
    if not digest:
        raise ValueError("public_digest must be non-empty")
    order = sorted(
        range(k_i),
        key=lambda w: (
            hashlib.sha256(f"{digest}:paired_fold:{w}".encode()).hexdigest(),
            w,
        ),
    )
    n_a = k_i // 2
    fold_a = sorted(order[:n_a])
    fold_b = sorted(order[n_a:])
    return fold_a, fold_b


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    ps = [float(p) if math.isfinite(float(p)) else 1.0 for p in p_values]
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (ps[i], i))
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = float(m - rank) * ps[idx]
        running = max(running, val)
        adj[idx] = min(1.0, max(0.0, running))
    return adj


def benjamini_hochberg_qvalues(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg adjusted q-values (same order as input)."""
    ps = [float(p) if math.isfinite(float(p)) else 1.0 for p in p_values]
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (-ps[i], -i))
    q = [1.0] * m
    running = 1.0
    for desc_rank, idx in enumerate(order):
        rank = m - desc_rank
        val = min(1.0, ps[idx] * float(m) / float(rank))
        running = min(running, val)
        q[idx] = max(0.0, running)
    return q


def _empty_gate_candidate(idx: int, action_type: int | None = None) -> dict[str, Any]:
    return {
        "candidate_index": int(idx),
        "action_type": None if action_type is None else int(action_type),
        "eligible": False,
        "n_pairs": 0,
        "invalid_pair_frac": 1.0,
        "delta_a": None,
        "se_a": None,
        "lcb_a": None,
        "n_pairs_a": 0,
        "delta_b": None,
        "se_b": None,
        "lcb_b": None,
        "n_pairs_b": 0,
        "delta_full": None,
        "se_full": None,
        "lcb_full": None,
        "p_value": 1.0,
        "p_holm": 1.0,
        "q_bh": 1.0,
        "zero_variance": False,
        "exact_sign_pvalue": None,
        "selected_a": False,
        "confirmed_b": False,
        "guard_override": False,
    }


def _stats_to_dict(s: PairedDeltaStats) -> dict[str, Any]:
    return {
        "n_pairs": int(s.n_pairs),
        "n_total": int(s.n_total),
        "invalid_pair_frac": float(s.invalid_pair_frac),
        "mean": float(s.mean),
        "se": float(s.se),
        "df": int(s.df),
        "t_crit": float(s.t_crit),
        "lcb": float(s.lcb),
        "ucb": float(s.ucb),
        "z_score": float(s.z_score),
        "p_value": float(s.p_value),
        "n_nonzero": int(s.n_nonzero),
        "zero_variance": bool(s.zero_variance),
        "exact_sign_pvalue": s.exact_sign_pvalue,
        "zero_variance_accept": bool(s.zero_variance_accept),
    }


def paired_tie_break_decision(
    scores: Any,
    *,
    orig_index: int,
    public_digest: str,
    valid_mask: Any | None = None,
    secondary_scores: Any | None = None,
    secondary_min_delta: float = 0.02,
    delta_tie: float = 0.02,
    alpha: float = 0.05,
    min_pairs_fold: int = 8,
    min_nonzero_pairs: int = 4,
) -> dict[str, Any]:
    """Action-agnostic split-half equivalence tie-break.

    Primary equivalence on a fold requires ``|delta| + t*SE <= delta_tie``.
    Secondary metric must be a bounded fixed-denominator per-world signal
    (clamped [0,1]); fold A selects, fold B confirms primary equivalence plus
    secondary delta >= min and lower confidence bound > 0. No category or
    action-type condition is applied.
    """
    if np is None:
        raise RuntimeError("numpy is required for paired tie-break")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("scores must be a 2-D [M, K] matrix")
    m, k = int(arr.shape[0]), int(arr.shape[1])
    oi = int(orig_index)
    if not (0 <= oi < m):
        raise ValueError(f"orig_index {oi} out of range for M={m}")
    vm = (
        np.asarray(valid_mask, dtype=bool)
        if valid_mask is not None
        else np.ones((m, k), dtype=bool)
    )
    if vm.shape != (m, k):
        raise ValueError("valid_mask shape must match scores")
    base_valid = vm & np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
    sec: np.ndarray | None = None
    if secondary_scores is not None:
        sec = np.asarray(secondary_scores, dtype=np.float64)
        if sec.shape != (m, k):
            raise ValueError("secondary_scores shape must match scores")
        # Fixed-denominator bounded secondary metric (clamp [0,1]).
        sec = np.where(np.isfinite(sec), np.clip(sec, 0.0, 1.0), 0.0)
        sec = np.where(vm, sec, np.nan)
    fold_a, fold_b = split_world_folds(public_digest, k)
    out: dict[str, Any] = {
        "schema": "r2_action_agnostic_tie_break_v1",
        "applied": False,
        "reason": "no_secondary_metric" if sec is None else "not_equivalent",
        "orig_index": oi,
        "candidate_index": None,
        "delta_tie": float(delta_tie),
        "secondary_min_delta": float(secondary_min_delta),
        "fold_a_size": len(fold_a),
        "fold_b_size": len(fold_b),
        "candidates": [],
    }
    if sec is None:
        return out
    orig_ok_sec = np.isfinite(sec[oi]) & base_valid[oi]
    best_a: tuple[float, int] | None = None
    candidates: list[dict[str, Any]] = []
    for cand in range(m):
        if cand == oi:
            continue
        cand_ok = np.isfinite(sec[cand]) & base_valid[cand]
        prim_a = _subset_paired_stats(
            arr[cand], arr[oi], fold_a,
            valid_alt=base_valid[cand], valid_orig=base_valid[oi],
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        prim_b = _subset_paired_stats(
            arr[cand], arr[oi], fold_b,
            valid_alt=base_valid[cand], valid_orig=base_valid[oi],
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        sec_a = _subset_paired_stats(
            sec[cand], sec[oi], fold_a,
            valid_alt=cand_ok, valid_orig=orig_ok_sec,
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        sec_b = _subset_paired_stats(
            sec[cand], sec[oi], fold_b,
            valid_alt=cand_ok, valid_orig=orig_ok_sec,
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )

        def _equiv(st: PairedDeltaStats, n_req: int) -> bool:
            if st.n_pairs < n_req or not math.isfinite(st.mean):
                return False
            if st.zero_variance:
                bound = abs(st.mean)
            elif not math.isfinite(st.se):
                return False
            else:
                bound = abs(st.mean) + st.t_crit * st.se
            return bool(bound <= float(delta_tie) + 1e-12)

        equiv_a = _equiv(prim_a, int(min_pairs_fold))
        equiv_b = _equiv(prim_b, int(min_pairs_fold))
        sec_ok_a = bool(
            sec_a.n_pairs >= int(min_pairs_fold)
            and math.isfinite(sec_a.mean)
            and sec_a.mean >= float(secondary_min_delta)
        )
        if sec_b.zero_variance:
            sec_lcb_ok = bool(
                sec_b.mean > 0.0 and sec_b.zero_variance_accept
            )
        else:
            sec_lcb_ok = bool(math.isfinite(sec_b.lcb) and sec_b.lcb > 0.0)
        sec_ok_b = bool(
            sec_b.n_pairs >= int(min_pairs_fold)
            and math.isfinite(sec_b.mean)
            and sec_b.mean >= float(secondary_min_delta)
            and sec_lcb_ok
        )
        row = {
            "candidate_index": int(cand),
            "primary_a": _stats_to_dict(prim_a),
            "primary_b": _stats_to_dict(prim_b),
            "secondary_a": _stats_to_dict(sec_a),
            "secondary_b": _stats_to_dict(sec_b),
            "primary_equiv_a": bool(equiv_a),
            "primary_equiv_b": bool(equiv_b),
            "secondary_ok_a": bool(sec_ok_a),
            "secondary_ok_b": bool(sec_ok_b),
        }
        candidates.append(row)
        if equiv_a and sec_ok_a and math.isfinite(sec_a.mean):
            key = (float(sec_a.mean), -int(cand))
            if best_a is None or key > (best_a[0], -int(best_a[1])):
                best_a = (float(sec_a.mean), int(cand))
    out["candidates"] = candidates
    if best_a is None:
        out["reason"] = "no_equivalent_candidate_fold_a"
        return out
    chosen = int(best_a[1])
    row = next(r for r in candidates if int(r["candidate_index"]) == chosen)
    if not bool(row["primary_equiv_b"]):
        out["reason"] = "primary_not_equivalent_fold_b"
        out["candidate_index"] = chosen
        return out
    if not bool(row["secondary_ok_b"]):
        out["reason"] = "secondary_not_confirmed_fold_b"
        out["candidate_index"] = chosen
        return out
    out["applied"] = True
    out["reason"] = "tie_break_confirmed"
    out["candidate_index"] = chosen
    out["primary_delta_a"] = float(row["primary_a"]["mean"])
    out["primary_delta_b"] = float(row["primary_b"]["mean"])
    out["secondary_delta_a"] = float(row["secondary_a"]["mean"])
    out["secondary_delta_b"] = float(row["secondary_b"]["mean"])
    out["secondary_lcb_b"] = float(row["secondary_b"]["lcb"])
    return out


def paired_rollout_gate(
    scores: Any,
    *,
    orig_index: int,
    public_digest: str,
    valid_mask: Any | None = None,
    secondary_scores: Any | None = None,
    clear_scores: Any | None = None,
    secondary_metric: str = "score_ratio",
    secondary_min_delta: float = 0.02,
    clear_rate_min_delta: float = 0.0625,
    min_delta_pwin: float = 0.05,
    alpha: float = 0.05,
    holm_alpha: float = 0.05,
    delta_tie: float = 0.02,
    min_pairs_fold: int = 8,
    min_pairs_total: int = 16,
    min_nonzero_pairs: int = 4,
    max_invalid_pair_frac: float = 0.05,
    gate_mode: str = PAIRED_GATE_SPLIT_HALF,
    fallback_full_k_holm: bool = False,
    enable_tie_break: bool = True,
    low_win_pwin_max: float = LOW_WIN_COMBAT_PWIN_MAX,
    low_win_relative_min_delta: float = LOW_WIN_RELATIVE_MIN_DELTA,
    low_win_min_delta_floor: float = LOW_WIN_MIN_DELTA_FLOOR,
    candidate_guard_override: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Full R2 action-agnostic paired CRN gate (split-half + Holm fallback + tie)."""
    if np is None:
        raise RuntimeError("numpy is required for paired rollout gate")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("scores must be a 2-D [M, K] matrix")
    m, k = int(arr.shape[0]), int(arr.shape[1])
    oi = int(orig_index)
    if not (0 <= oi < m):
        raise ValueError(f"orig_index {oi} out of range for M={m}")
    mode = str(gate_mode).strip().lower()
    if mode not in PAIRED_GATE_MODES:
        raise ValueError(f"unknown paired gate_mode {gate_mode!r}; allowed {PAIRED_GATE_MODES}")
    vm = (
        np.asarray(valid_mask, dtype=bool)
        if valid_mask is not None
        else np.ones((m, k), dtype=bool)
    )
    if vm.shape != (m, k):
        raise ValueError("valid_mask shape must match scores")
    base_valid = vm & np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
    guard_flags = (
        [bool(x) for x in candidate_guard_override]
        if candidate_guard_override is not None
        else [False] * m
    )
    if len(guard_flags) != m:
        raise ValueError("candidate_guard_override length must equal M")
    fold_a, fold_b = split_world_folds(public_digest, k)
    orig_valid = base_valid[oi]
    orig_pwin_mean = (
        float(np.mean(arr[oi][orig_valid])) if bool(np.any(orig_valid)) else 0.0
    )
    low_win_active = bool(
        math.isfinite(orig_pwin_mean)
        and orig_pwin_mean <= max(0.0, float(low_win_pwin_max))
    )
    eff_min_delta = float(min_delta_pwin)
    if low_win_active:
        rel = max(0.0, float(low_win_relative_min_delta)) * max(
            0.0, orig_pwin_mean
        )
        low_floor = max(0.0, float(low_win_min_delta_floor))
        eff_min_delta = min(eff_min_delta, max(low_floor, rel))
    cand_rows: list[dict[str, Any]] = []
    for cand in range(m):
        at = None
        row = _empty_gate_candidate(cand, at)
        row["guard_override"] = bool(guard_flags[cand])
        cand_rows.append(row)
    alt_indices = [i for i in range(m) if i != oi]
    p_values: list[float] = []
    full_stats_by_idx: dict[int, PairedDeltaStats] = {}
    a_stats_by_idx: dict[int, PairedDeltaStats] = {}
    b_stats_by_idx: dict[int, PairedDeltaStats] = {}
    for cand in alt_indices:
        st_full = paired_delta_stats(
            arr[cand], arr[oi],
            valid_alt=base_valid[cand], valid_orig=base_valid[oi],
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        st_a = _subset_paired_stats(
            arr[cand], arr[oi], fold_a,
            valid_alt=base_valid[cand], valid_orig=base_valid[oi],
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        st_b = _subset_paired_stats(
            arr[cand], arr[oi], fold_b,
            valid_alt=base_valid[cand], valid_orig=base_valid[oi],
            alpha=alpha, min_nonzero_pairs=min_nonzero_pairs,
        )
        full_stats_by_idx[cand] = st_full
        a_stats_by_idx[cand] = st_a
        b_stats_by_idx[cand] = st_b
        p_values.append(float(st_full.p_value))
        row = cand_rows[cand]
        row.update(
            {
                "eligible": bool(
                    not guard_flags[cand]
                    and st_full.n_pairs >= int(min_pairs_total)
                    and st_full.invalid_pair_frac <= float(max_invalid_pair_frac) + 1e-12
                    and st_a.n_pairs >= int(min_pairs_fold)
                    and st_b.n_pairs >= int(min_pairs_fold)
                ),
                "n_pairs": int(st_full.n_pairs),
                "invalid_pair_frac": float(st_full.invalid_pair_frac),
                "delta_a": float(st_a.mean),
                "se_a": float(st_a.se),
                "lcb_a": float(st_a.lcb),
                "n_pairs_a": int(st_a.n_pairs),
                "delta_b": float(st_b.mean),
                "se_b": float(st_b.se),
                "lcb_b": float(st_b.lcb),
                "n_pairs_b": int(st_b.n_pairs),
                "delta_full": float(st_full.mean),
                "se_full": float(st_full.se),
                "lcb_full": float(st_full.lcb),
                "p_value": float(st_full.p_value),
                "zero_variance": bool(st_full.zero_variance),
                "exact_sign_pvalue": st_full.exact_sign_pvalue,
                "zero_variance_accept": bool(st_full.zero_variance_accept),
                "stats_full": _stats_to_dict(st_full),
                "stats_a": _stats_to_dict(st_a),
                "stats_b": _stats_to_dict(st_b),
            }
        )
    p_holm = holm_bonferroni_adjust(p_values)
    p_bh = benjamini_hochberg_qvalues(p_values)
    for pos, cand in enumerate(alt_indices):
        cand_rows[cand]["p_holm"] = float(p_holm[pos])
        cand_rows[cand]["q_bh"] = float(p_bh[pos])
    out: dict[str, Any] = {
        "schema": "r2_paired_crn_gate_v1",
        "gate_mode": mode,
        "fallback_full_k_holm": bool(fallback_full_k_holm),
        "fallback_used": False,
        "k": int(k),
        "orig_index": oi,
        "fold_a_indices": fold_a,
        "fold_b_indices": fold_b,
        "alpha": float(alpha),
        "holm_alpha": float(holm_alpha),
        "min_delta_pwin": float(min_delta_pwin),
        "min_pairs_fold": int(min_pairs_fold),
        "min_pairs_total": int(min_pairs_total),
        "min_nonzero_pairs": int(min_nonzero_pairs),
        "max_invalid_pair_frac": float(max_invalid_pair_frac),
        "delta_tie": float(delta_tie),
        "multiplicity": {
            "method": PAIRED_GATE_FULL_K_HOLM,
            "family_size": int(len(alt_indices)),
            "alpha": float(holm_alpha),
        },
        "selected_index": None,
        "confirmed": False,
        "accepted_primary": False,
        "reason": "insufficient_pairs",
        "lcb_best": None,
        "delta_best": None,
        "selected_fold_b_stats": None,
        "selected_full_stats": None,
        "candidates": cand_rows,
        "tie_break": None,
    }
    if guard_flags[oi]:
        out["reason"] = "orig_guard_override"
        out["best_fallback_index"] = oi
        return out
    eligible_a = [
        i for i in alt_indices
        if bool(cand_rows[i]["eligible"])
        and int(cand_rows[i]["n_pairs_a"]) >= int(min_pairs_fold)
        and math.isfinite(float(cand_rows[i]["delta_a"]))
    ]

    def _confirm_b(cand: int) -> tuple[bool, str]:
        row = cand_rows[cand]
        if not bool(row["eligible"]):
            return False, "insufficient_pairs"
        st_b = b_stats_by_idx[cand]
        if not math.isfinite(st_b.mean):
            return False, "insufficient_pairs"
        if st_b.n_pairs < int(min_pairs_fold):
            return False, "insufficient_pairs"
        if st_b.mean < float(eff_min_delta):
            return False, "below_min_delta"
        lcb_ok = bool(
            (st_b.zero_variance and st_b.zero_variance_accept)
            or (math.isfinite(st_b.lcb) and st_b.lcb > 0.0)
        )
        if not lcb_ok:
            return False, "lcb_non_positive"
        return True, "confirmed"

    def _run_holm() -> tuple[bool, int | None, str]:
        candidates = [
            i for i in alt_indices
            if bool(cand_rows[i]["eligible"])
            and math.isfinite(float(cand_rows[i]["delta_full"]))
            and float(cand_rows[i]["delta_full"]) >= float(eff_min_delta)
        ]
        if not candidates:
            return False, None, "insufficient_pairs"
        # Pick maximum full-K paired delta; require Holm-adjusted significance.
        best = max(
            candidates,
            key=lambda i: (float(cand_rows[i]["delta_full"]), -i),
        )
        row = cand_rows[best]
        st = full_stats_by_idx[best]
        lcb_ok = bool(
            (st.zero_variance and st.zero_variance_accept)
            or (math.isfinite(st.lcb) and st.lcb > 0.0)
        )
        if not lcb_ok:
            return False, best, "lcb_non_positive"
        if float(row["p_holm"]) > float(holm_alpha) + 1e-12:
            return False, best, "below_holm_alpha"
        return True, best, "accepted_holm_full_k"

    if mode == PAIRED_GATE_SPLIT_HALF:
        if eligible_a:
            selected = max(
                eligible_a,
                key=lambda i: (float(cand_rows[i]["delta_a"]), -i),
            )
            out["selected_index"] = int(selected)
            cand_rows[selected]["selected_a"] = True
            ok_b, why_b = _confirm_b(selected)
            out["selected_fold_b_stats"] = _stats_to_dict(b_stats_by_idx[selected])
            out["selected_full_stats"] = _stats_to_dict(full_stats_by_idx[selected])
            out["lcb_best"] = float(b_stats_by_idx[selected].lcb)
            out["delta_best"] = float(b_stats_by_idx[selected].mean)
            if ok_b:
                cand_rows[selected]["confirmed_b"] = True
                out["confirmed"] = True
                out["accepted_primary"] = True
                out["reason"] = "accepted_split_half"
            else:
                out["reason"] = why_b
        else:
            out["reason"] = "insufficient_pairs"
        if (
            not bool(out["accepted_primary"])
            and bool(fallback_full_k_holm)
        ):
            ok, idx, why = _run_holm()
            out["fallback_used"] = True
            if idx is not None:
                out["selected_index"] = int(idx)
                out["selected_full_stats"] = _stats_to_dict(full_stats_by_idx[idx])
                out["delta_best"] = float(full_stats_by_idx[idx].mean)
                out["lcb_best"] = float(full_stats_by_idx[idx].lcb)
            if ok:
                out["accepted_primary"] = True
                out["confirmed"] = True
                out["reason"] = why
                if idx is not None:
                    cand_rows[idx]["confirmed_b"] = True
            elif not bool(out["accepted_primary"]):
                out["reason"] = why if out["selected_index"] is None else out["reason"]
    else:
        ok, idx, why = _run_holm()
        if idx is not None:
            out["selected_index"] = int(idx)
            out["selected_full_stats"] = _stats_to_dict(full_stats_by_idx[idx])
            out["delta_best"] = float(full_stats_by_idx[idx].mean)
            out["lcb_best"] = float(full_stats_by_idx[idx].lcb)
        if ok:
            out["accepted_primary"] = True
            out["confirmed"] = True
            out["reason"] = why
            if idx is not None:
                cand_rows[idx]["confirmed_b"] = True
        else:
            out["reason"] = why
    # Action-agnostic tie-break only when primary was not accepted.
    if bool(enable_tie_break) and not bool(out["accepted_primary"]):
        metric = str(secondary_metric or "score_ratio").strip().lower()

        def _eval_tie(metric_name: str) -> dict[str, Any] | None:
            if metric_name == "clear_rate":
                sec_mat = clear_scores
                sec_min = float(clear_rate_min_delta)
            else:
                sec_mat = secondary_scores
                sec_min = float(secondary_min_delta)
            if sec_mat is None:
                return None
            tie_local = paired_tie_break_decision(
                arr,
                orig_index=oi,
                public_digest=public_digest,
                valid_mask=base_valid,
                secondary_scores=sec_mat,
                secondary_min_delta=sec_min,
                delta_tie=delta_tie,
                alpha=alpha,
                min_pairs_fold=min_pairs_fold,
                min_nonzero_pairs=min_nonzero_pairs,
            )
            tie_local["metric"] = metric_name
            # Guard-overridden candidate cannot win a tie-break.
            ci = tie_local.get("candidate_index")
            if (
                tie_local.get("applied")
                and ci is not None
                and guard_flags[int(ci)]
            ):
                tie_local["applied"] = False
                tie_local["reason"] = "candidate_guard_override"
            return tie_local

        tie = _eval_tie(metric)
        # Low-win fairness: when the configured metric has no confirmed signal,
        # evaluate the alternative bounded fixed-denominator metric on the same
        # split-half/equivalence gate. No action/category condition is used.
        if low_win_active and (tie is None or not bool(tie.get("applied"))):
            alt_metric = "clear_rate" if metric != "clear_rate" else "score_ratio"
            alt_tie = _eval_tie(alt_metric)
            if alt_tie is not None and bool(alt_tie.get("applied")):
                alt_tie["fallback_from_metric"] = metric
                alt_tie["low_win_fair_fallback"] = True
                tie = alt_tie
            elif tie is None and alt_tie is not None:
                tie = alt_tie
        if tie is None:
            tie = {
                "applied": False,
                "reason": "no_secondary_metric",
                "metric": metric,
            }
        out["tie_break"] = tie
    elif bool(enable_tie_break):
        out["tie_break"] = {
            "applied": False,
            "reason": "primary_already_accepted",
            "metric": str(secondary_metric or "score_ratio"),
        }
    return out


@dataclass
class CandidateRolloutResult:
    action: PointerAction
    scores: Any
    statuses: Any | None = None
    rollout_seed_ids: tuple[str, ...] = ()
    final_score_ratios: Any | None = None
    single_blind_cleared: Any | None = None
    # R2 guard override attribution (per-world bool array if available, else
    # scalar/None; guard_override_count is the conservative aggregate fallback).
    init_guard_override: Any | None = None
    guard_override_count: int = 0


@dataclass
class CandidateStat:
    action: PointerAction
    mean_pwin: float
    se_pwin: float
    n_rollouts: int
    n_cleared: int
    n_lost: int
    n_aborted: int
    n_invalid: int
    rollout_seed_ids: tuple[str, ...]
    policy_logp: float | None = None
    is_original: bool = False
    valid: bool = True
    scores: tuple[float, ...] = ()
    aborted_frac: float = 0.0
    final_score_ratio: float | None = None
    clear_rate: float | None = None
    init_guard_override: int = 0
    init_guard_override_worlds: int = 0
    paired_delta_pwin: float | None = None
    paired_se_pwin: float | None = None
    paired_lcb_pwin: float | None = None
    paired_tilde_delta_pwin: float | None = None
    paired_eb_lambda: float | None = None
    paired_fold_a_delta: float | None = None
    paired_fold_b_delta: float | None = None
    paired_fold_b_lcb: float | None = None
    paired_confirmed: bool = False
    paired_p_value: float | None = None
    paired_p_holm: float | None = None
    repeat_scores: tuple[float, ...] = ()
    repeat_statuses: tuple[int, ...] = ()


@dataclass
class InflectionReview:
    seed_id: str
    stake: int
    decision_index: int
    phase: str
    category: str
    triggers: tuple[str, ...]
    orig_action: PointerAction
    best_action: PointerAction
    candidates: tuple[CandidateStat, ...]
    best_index: int
    delta_pwin: float
    orig_mean_pwin: float
    orig_se_pwin: float
    best_mean_pwin: float
    best_se_pwin: float
    combined_se: float
    z_score: float
    accepted: bool
    reject_reason: str
    meta: dict[str, Any] = field(default_factory=dict)
    public_obs: PublicObs | None = None
    adaptive_rollout: dict[str, Any] | None = None
    unsolvable_blind: bool | None = None
    aux_accepted: bool = False
    aux_clear_rate_delta: float | None = None
    aux_clear_rate_z: float | None = None
    tie_break_applied: bool = False
    # R2 paired CRN gate / EB / weights / positive provenance.
    paired_gate: dict[str, Any] | None = None
    paired_matrix: Any | None = None
    repeat_paired_matrix: Any | None = None
    guard_overrides: dict[str, Any] | None = None
    eb_lambda: float = 1.0
    eb_tau2: float = 0.0
    eb_fold: int = 0
    eb_tilde_delta: float | None = None
    row_weight: float = 1.0
    weight_components: dict[str, float] | None = None
    positive: bool = False
    positive_kind: str | None = None
    positive_provenance: dict[str, Any] | None = None


class CounterfactualBackend(Protocol):
    def simulate(
        self,
        view: DecisionView,
        candidates: Sequence[CandidateSpec],
        rollout_seed_ids: Sequence[Sequence[str]],
        *,
        horizon_play_actions: int,
        horizon_steps: int,
        budget_ms: float,
    ) -> list[CandidateRolloutResult]:  # pragma: no cover - protocol
        ...


@dataclass
class ReviewConfig:
    seeds_start: int = 0
    num_seeds: int = 10
    stake: int = 8
    max_inflections: int = 32
    max_inflections_per_seed: int = 8
    categories: tuple[str, ...] | None = None
    min_orig_pwin: float = 0.0
    sell_multi_round_blinds: int = 2
    exempt_panic_sell_min_pwin: bool = True
    candidates_m: int = 4
    rollouts_k: int = 32
    min_delta_pwin: float = 0.05
    z_thresh: float = 1.645
    device: str = "cpu"
    max_steps: int = 2000
    horizon_play_actions: int = 8
    horizon_steps: int = 96
    budget_ms: float = 60000.0
    use_ema: bool = False
    n_slots: int = 4
    n_threads: int = 4
    torch_threads: int = 2
    deck: str = "b_red"
    rollout_engine: str = "legacy"
    replay_slots: int = 1
    pool_slots: int = 1024
    pool_subpools: int = 1
    cuda_copy_stream: bool = False
    rayon_threads: int = 4
    pool_obs_check_finite: bool = True
    save_all_candidates: bool = False
    max_aborted_frac: float | None = 0.25
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX
    adaptive_rollout_z: float | None = None
    adaptive_min_rollouts: int = 0
    drop_unsolvable_exit_rows: bool = False
    pwin_floor_eps: float = 0.05
    balanced_extraction: bool = False
    ante_stratified_noncombat: bool = True
    noncombat_exploration_injection: bool = True
    noncombat_candidates_m: int = 8
    # Deprecated no-op legacy CPS knobs retained for CLI/API/schema
    # compatibility. Defaults are 0 so normal invocations stay quiet; any
    # nonzero value emits a one-time UserWarning and has no selection effect.
    # Balanced extraction is strictly action-agnostic category round-robin:
    # no CPS per-blind dedup or reserved quota is applied.
    cps_max_per_blind: int = 0
    cps_reserved_slots: int = 0
    balanced_combat_frac: float = 0.5
    # R2 action-agnostic tie-break (default ON; --no-pwin-tie-score-ratio opts out).
    pwin_tie_score_ratio: bool = True
    pwin_tie_eps: float = 1.0e-4
    pwin_tie_se_mult: float = 1.0
    pwin_tie_metric: str = "score_ratio"
    pwin_tie_clear_rate_min_delta: float = 0.0625
    score_ratio_min_delta: float = 0.02
    # Low-win public-state fairness (action-agnostic: derived from scores only).
    low_win_pwin_max: float = LOW_WIN_COMBAT_PWIN_MAX
    low_win_relative_min_delta: float = LOW_WIN_RELATIVE_MIN_DELTA
    low_win_min_delta_floor: float = LOW_WIN_MIN_DELTA_FLOOR
    # Legacy B1 flags retained for CLI/schema compatibility; CPS aux rescue and
    # CPS quota branches are neutralized by the R2 action-agnostic gate.
    cps_single_blind_aux: bool = False
    cps_clear_rate_min_delta: float = 0.0625
    cps_clear_rate_z: float = 1.645
    # --- R2 paired CRN gate ---
    paired_gate_mode: str = PAIRED_GATE_SPLIT_HALF
    paired_fallback_full_k_holm: bool = False
    paired_alpha: float = 0.05
    paired_holm_alpha: float = 0.05
    paired_min_pairs_fold: int = 8
    paired_min_pairs_total: int = 16
    paired_min_nonzero_pairs: int = 4
    paired_max_invalid_pair_frac: float = 0.05
    paired_delta_tie: float = 0.02
    # --- R2 empirical-Bayes shrinkage & row weights ---
    eb_shrinkage: bool = True
    eb_folds: int = 5
    eb_min_rows_mom: int = 200
    eb_tau0: float = 0.05
    seed_weight_cap: float = 2.0
    # --- R2 winning-run positive mining (Gen1 default OFF) ---
    positive_mining: bool = False
    positive_candidates_m: int = 6
    positive_max_inflections: int = 256
    positive_max_per_seed: int = 2
    positive_window_decisions: int = 8
    positive_delta_phi_x: float = math.log(1.25)
    positive_delta_phi_s: float = 1.0
    positive_delta_phi_e: float = 2.0
    positive_delta_ni: float = 0.02
    positive_alpha_ni: float = 0.05
    positive_repeat_k: int = 16
    positive_row_share_cap: float = 0.25
    positive_weight_share_target: float = 0.15
    positive_weight_share_cap: float = 0.25
    positive_min_cluster_visit: int = 3
    positive_min_distinct_seed_support: int = 3
    positive_min_confirmed_seed_support: int = 2
    positive_near_dup_jaccard: float = 0.85
    positive_recent_k: int = 2
    positive_ante_min: int = 2
    positive_ante_max: int = 5
    positive_ante_stratum_cap: float = 0.60
    positive_gen1_enabled: bool = False
    positive_curriculum_warmup: int = 10
    positive_curriculum_ramp: int = 30
    positive_curriculum_target: float = 0.15

    def __post_init__(self) -> None:
        _warn_deprecated_cps_knobs(
            self.cps_max_per_blind,
            self.cps_reserved_slots,
            context="ReviewConfig",
        )

    def validate(self) -> None:
        _validate_exit_seed_max_index(self.exit_seed_max_index)
        validate_exit_train_seed_range(
            self.seeds_start, self.num_seeds, max_index=self.exit_seed_max_index
        )
        if self.max_aborted_frac is not None and (
            not math.isfinite(float(self.max_aborted_frac))
            or float(self.max_aborted_frac) < 0.0
            or float(self.max_aborted_frac) > 1.0
        ):
            raise ValueError(
                f"max_aborted_frac must be in [0, 1], got {self.max_aborted_frac}"
            )
        if not (1 <= int(self.stake) <= 8):
            raise ValueError(f"stake must be in 1..8, got {self.stake}")
        if int(self.max_inflections) < 1:
            raise ValueError(f"max_inflections must be >= 1, got {self.max_inflections}")
        if int(self.max_inflections_per_seed) < 1:
            raise ValueError(
                f"max_inflections_per_seed must be >= 1, got {self.max_inflections_per_seed}"
            )
        if self.categories is not None:
            cats = tuple(str(c).strip() for c in self.categories if str(c).strip())
            if not cats:
                raise ValueError("categories must be non-empty when specified")
            unknown = [c for c in cats if c not in CATEGORIES]
            if unknown:
                raise ValueError(
                    f"unknown categories {unknown}; allowed: {list(CATEGORIES)}"
                )
        if int(self.candidates_m) < 2:
            raise ValueError(f"candidates_m must be >= 2, got {self.candidates_m}")
        if int(self.noncombat_candidates_m) < 2:
            raise ValueError(
                "noncombat_candidates_m must be >= 2, got "
                f"{self.noncombat_candidates_m}"
            )
        if int(self.rollouts_k) < 2:
            raise ValueError(f"rollouts_k must be >= 2, got {self.rollouts_k}")
        if self.adaptive_rollout_z is not None:
            if (
                not math.isfinite(float(self.adaptive_rollout_z))
                or float(self.adaptive_rollout_z) <= 0.0
            ):
                raise ValueError("adaptive_rollout_z must be finite and > 0")
            if int(self.adaptive_min_rollouts) < 2:
                raise ValueError("adaptive_min_rollouts must be >= 2 when enabled")
            if int(self.adaptive_min_rollouts) > int(self.rollouts_k):
                raise ValueError(
                    "adaptive_min_rollouts must be <= rollouts_k"
                )
        elif int(self.adaptive_min_rollouts) != 0:
            raise ValueError(
                "adaptive_min_rollouts requires adaptive_rollout_z"
            )
        if (
            not math.isfinite(float(self.pwin_floor_eps))
            or float(self.pwin_floor_eps) <= 0.0
            or float(self.pwin_floor_eps) > 1.0
        ):
            raise ValueError(
                f"pwin_floor_eps must be finite and in (0, 1], got {self.pwin_floor_eps}"
            )
        if not math.isfinite(float(self.min_delta_pwin)) or self.min_delta_pwin < 0.0:
            raise ValueError("min_delta_pwin must be finite and >= 0")
        if not math.isfinite(float(self.min_orig_pwin)) or self.min_orig_pwin < 0.0:
            raise ValueError("min_orig_pwin must be finite and >= 0")
        if not (1 <= int(self.sell_multi_round_blinds) <= 8):
            raise ValueError(
                f"sell_multi_round_blinds must be in 1..8, got {self.sell_multi_round_blinds}"
            )
        if not math.isfinite(float(self.z_thresh)) or self.z_thresh < 0.0:
            raise ValueError("z_thresh must be finite and >= 0")
        dev = str(self.device).strip().lower()
        if dev not in ("cpu", "mps", "cuda"):
            raise ValueError(
                f"unsupported device {self.device!r}; must be one of ('cpu', 'mps', 'cuda')"
            )
        if int(self.max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        if int(self.horizon_play_actions) < 1 or int(self.horizon_steps) < 1:
            raise ValueError("rollout horizon bounds must be >= 1")
        if not math.isfinite(float(self.budget_ms)) or float(self.budget_ms) <= 0.0:
            raise ValueError("budget_ms must be finite and > 0")
        if int(self.n_slots) < 1 or int(self.n_threads) < 1:
            raise ValueError("n_slots and n_threads must be >= 1")
        engine = str(self.rollout_engine).strip().lower()
        if engine not in ("legacy", "pool"):
            raise ValueError(
                f"unsupported rollout_engine {self.rollout_engine!r}; must be 'legacy' or 'pool'"
            )
        if not (1 <= int(self.replay_slots) <= 256):
            raise ValueError(
                f"replay_slots must be in 1..=256, got {self.replay_slots}"
            )
        if not (1 <= int(self.pool_slots) <= 4096):
            raise ValueError(
                f"pool_slots must be in 1..=4096, got {self.pool_slots}"
            )
        if not (1 <= int(self.pool_subpools) <= 3):
            raise ValueError(
                f"pool_subpools must be in 1..=3, got {self.pool_subpools}"
            )
        if int(self.rayon_threads) < 1:
            raise ValueError(f"rayon_threads must be >= 1, got {self.rayon_threads}")
        # cps_max_per_blind / cps_reserved_slots are deprecated no-op legacy
        # knobs; no CPS quota/dedup validation is enforced.
        if (
            not math.isfinite(float(self.balanced_combat_frac))
            or float(self.balanced_combat_frac) <= 0.0
            or float(self.balanced_combat_frac) > 1.0
        ):
            raise ValueError(
                "balanced_combat_frac must be finite and in (0, 1], got "
                f"{self.balanced_combat_frac}"
            )
        if not math.isfinite(float(self.pwin_tie_eps)) or self.pwin_tie_eps < 0.0:
            raise ValueError(
                f"pwin_tie_eps must be finite and >= 0, got {self.pwin_tie_eps}"
            )
        if (
            not math.isfinite(float(self.pwin_tie_se_mult))
            or self.pwin_tie_se_mult < 0.0
        ):
            raise ValueError(
                "pwin_tie_se_mult must be finite and >= 0, got "
                f"{self.pwin_tie_se_mult}"
            )
        tie_metric = str(self.pwin_tie_metric).strip().lower()
        if tie_metric not in ("score_ratio", "clear_rate"):
            raise ValueError(
                "pwin_tie_metric must be 'score_ratio' or 'clear_rate', got "
                f"{self.pwin_tie_metric!r}"
            )
        if (
            not math.isfinite(float(self.pwin_tie_clear_rate_min_delta))
            or self.pwin_tie_clear_rate_min_delta < 0.0
        ):
            raise ValueError(
                "pwin_tie_clear_rate_min_delta must be finite and >= 0, got "
                f"{self.pwin_tie_clear_rate_min_delta}"
            )
        if (
            not math.isfinite(float(self.score_ratio_min_delta))
            or self.score_ratio_min_delta < 0.0
        ):
            raise ValueError(
                "score_ratio_min_delta must be finite and >= 0, got "
                f"{self.score_ratio_min_delta}"
            )
        if (
            not math.isfinite(float(self.low_win_pwin_max))
            or float(self.low_win_pwin_max) < 0.0
            or float(self.low_win_pwin_max) > 1.0
        ):
            raise ValueError(
                "low_win_pwin_max must be finite and in [0, 1], got "
                f"{self.low_win_pwin_max}"
            )
        if (
            not math.isfinite(float(self.low_win_relative_min_delta))
            or float(self.low_win_relative_min_delta) < 0.0
        ):
            raise ValueError(
                "low_win_relative_min_delta must be finite and >= 0, got "
                f"{self.low_win_relative_min_delta}"
            )
        if (
            not math.isfinite(float(self.low_win_min_delta_floor))
            or float(self.low_win_min_delta_floor) < 0.0
        ):
            raise ValueError(
                "low_win_min_delta_floor must be finite and >= 0, got "
                f"{self.low_win_min_delta_floor}"
            )
        if (
            not math.isfinite(float(self.cps_clear_rate_min_delta))
            or self.cps_clear_rate_min_delta < 0.0
        ):
            raise ValueError(
                "cps_clear_rate_min_delta must be finite and >= 0, got "
                f"{self.cps_clear_rate_min_delta}"
            )
        if (
            not math.isfinite(float(self.cps_clear_rate_z))
            or self.cps_clear_rate_z < 0.0
        ):
            raise ValueError(
                f"cps_clear_rate_z must be finite and >= 0, got {self.cps_clear_rate_z}"
            )
        # --- R2 paired CRN gate validation ---
        mode = str(self.paired_gate_mode).strip().lower()
        if mode not in PAIRED_GATE_MODES:
            raise ValueError(
                f"paired_gate_mode must be one of {PAIRED_GATE_MODES}, got {self.paired_gate_mode!r}"
            )
        for name, value in (
            ("paired_alpha", self.paired_alpha),
            ("paired_holm_alpha", self.paired_holm_alpha),
        ):
            if not math.isfinite(float(value)) or not (0.0 < float(value) < 0.5):
                raise ValueError(f"{name} must be finite in (0, 0.5), got {value}")
        for name, value in (
            ("paired_min_pairs_fold", self.paired_min_pairs_fold),
            ("paired_min_pairs_total", self.paired_min_pairs_total),
            ("paired_min_nonzero_pairs", self.paired_min_nonzero_pairs),
        ):
            if int(value) < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        for name, value in (
            ("paired_max_invalid_pair_frac", self.paired_max_invalid_pair_frac),
            ("paired_delta_tie", self.paired_delta_tie),
            ("eb_tau0", self.eb_tau0),
            ("seed_weight_cap", self.seed_weight_cap),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if float(self.paired_max_invalid_pair_frac) > 1.0:
            raise ValueError("paired_max_invalid_pair_frac must be <= 1")
        if int(self.eb_folds) < 2:
            raise ValueError(f"eb_folds must be >= 2, got {self.eb_folds}")
        if int(self.eb_min_rows_mom) < 1:
            raise ValueError(f"eb_min_rows_mom must be >= 1, got {self.eb_min_rows_mom}")
        if float(self.seed_weight_cap) < 1.0:
            raise ValueError("seed_weight_cap must be >= 1")
        if int(self.candidates_m) < 1:
            raise ValueError("candidates_m must be >= 1")
        if int(self.positive_candidates_m) < 2:
            raise ValueError("positive_candidates_m must be >= 2")
        if int(self.positive_max_inflections) < 0:
            raise ValueError("positive_max_inflections must be >= 0")
        if int(self.positive_max_per_seed) < 1:
            raise ValueError("positive_max_per_seed must be >= 1")
        if int(self.positive_window_decisions) < 1:
            raise ValueError("positive_window_decisions must be >= 1")
        if int(self.positive_repeat_k) < 0:
            raise ValueError("positive_repeat_k must be >= 0")
        for name, value in (
            ("positive_delta_ni", self.positive_delta_ni),
            ("positive_alpha_ni", self.positive_alpha_ni),
            ("positive_row_share_cap", self.positive_row_share_cap),
            ("positive_weight_share_target", self.positive_weight_share_target),
            ("positive_weight_share_cap", self.positive_weight_share_cap),
            ("positive_near_dup_jaccard", self.positive_near_dup_jaccard),
            ("positive_ante_stratum_cap", self.positive_ante_stratum_cap),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {value}")
        if float(self.positive_row_share_cap) > 1.0:
            raise ValueError("positive_row_share_cap must be <= 1")
        if float(self.positive_weight_share_cap) > 1.0:
            raise ValueError("positive_weight_share_cap must be <= 1")
        if float(self.positive_weight_share_target) > float(self.positive_weight_share_cap):
            raise ValueError(
                "positive_weight_share_target must be <= positive_weight_share_cap"
            )
        if not (0.0 < float(self.positive_near_dup_jaccard) <= 1.0):
            raise ValueError("positive_near_dup_jaccard must be in (0, 1]")
        if int(self.positive_min_cluster_visit) < 1:
            raise ValueError("positive_min_cluster_visit must be >= 1")
        if int(self.positive_min_distinct_seed_support) < 1:
            raise ValueError("positive_min_distinct_seed_support must be >= 1")
        if int(self.positive_min_confirmed_seed_support) < 1:
            raise ValueError("positive_min_confirmed_seed_support must be >= 1")
        if int(self.positive_recent_k) < 1:
            raise ValueError("positive_recent_k must be >= 1")
        if not (1 <= int(self.positive_ante_min) <= int(self.positive_ante_max) <= 8):
            raise ValueError("positive_ante_min/max must be in 1..8 with min <= max")
        if self.balanced_extraction and str(self.rollout_engine).strip().lower() != "pool":
            raise ValueError(
                "balanced_extraction requires rollout_engine='pool'"
            )


class CounterfactualSimulator:
    """Runs paired CRN candidate rollouts and applies the R2 action-agnostic gate."""

    def __init__(self, backend: CounterfactualBackend, config: ReviewConfig) -> None:
        config.validate()
        self.backend = backend
        self.config = config

    def evaluate(
        self,
        view: DecisionView,
        candidates: Sequence[CandidateSpec],
        *,
        classification: InflectionClassification | None = None,
    ) -> InflectionReview:
        if not candidates:
            raise ValueError("candidates must be non-empty")
        cls = (
            classification
            if classification is not None
            else classify_inflection(view, categories=self.config.categories)
        )
        if cls is None:
            raise ValueError("decision view is not an inflection point")
        is_positive = bool((cls.meta or {}).get("positive_mining", False))
        repeat_k = (
            int(self.config.positive_repeat_k)
            if is_positive and int(self.config.positive_repeat_k) > 0
            else 0
        )
        base_k = int(self.config.rollouts_k)
        total_k = base_k + repeat_k
        digest = public_obs_digest(view.public_obs)
        schedule = build_paired_rollout_seed_schedule(
            digest, len(candidates), total_k
        )
        validate_paired_rollout_seeds(
            view.seed_id, schedule, forbidden_seeds=(digest,)
        )
        if self.config.adaptive_rollout_z is None or is_positive:
            results = self.backend.simulate(
                view,
                candidates,
                schedule,
                horizon_play_actions=int(self.config.horizon_play_actions),
                horizon_steps=int(self.config.horizon_steps),
                budget_ms=float(self.config.budget_ms),
            )
            if len(results) != len(candidates):
                raise RuntimeError(
                    f"backend returned {len(results)} results for {len(candidates)} candidates"
                )
            return self.finalize_results(
                view,
                candidates,
                schedule,
                results,
                classification=cls,
                repeat_k=repeat_k,
            )
        z_thresh = float(self.config.adaptive_rollout_z)
        n_min = int(self.config.adaptive_min_rollouts)
        k_full = int(self.config.rollouts_k)
        m_candidates = len(candidates)
        accum_scores: list[list[float]] = [[] for _ in range(m_candidates)]
        accum_statuses: list[list[int]] = [[] for _ in range(m_candidates)]
        accum_seeds: list[list[str]] = [[] for _ in range(m_candidates)]
        accum_final_ratios: list[list[float]] = [[] for _ in range(m_candidates)]
        accum_clear_flags: list[list[int]] = [[] for _ in range(m_candidates)]
        accum_guard: list[list[int]] = [[] for _ in range(m_candidates)]
        statuses_present = True
        ratios_present = True
        clear_present = True
        prev_n = 0
        n = min(k_full, n_min)
        decision = None
        fixed_stride = bool(
            getattr(self.backend, "supports_fixed_world_stride", False)
        )
        while True:
            stage_size = n - prev_n
            stage_schedule = [list(grp[prev_n:n]) for grp in schedule]
            stage_kwargs: dict[str, Any] = {}
            if fixed_stride:
                stage_kwargs["world_stride"] = int(k_full)
                stage_kwargs["world_k_offset"] = int(prev_n)
            stage_results = self.backend.simulate(
                view,
                candidates,
                stage_schedule,
                horizon_play_actions=int(self.config.horizon_play_actions),
                horizon_steps=int(self.config.horizon_steps),
                budget_ms=float(self.config.budget_ms),
                **stage_kwargs,
            )
            if len(stage_results) != m_candidates:
                raise RuntimeError(
                    f"backend returned {len(stage_results)} results for "
                    f"{m_candidates} candidates"
                )
            for idx, res in enumerate(stage_results):
                if res.action.as_tuple() != candidates[idx].action.as_tuple():
                    raise RuntimeError(
                        f"backend candidate {idx} action mismatch: "
                        f"{res.action.as_tuple()} != {candidates[idx].action.as_tuple()}"
                    )
                scores = np.asarray(res.scores, dtype=np.float64).reshape(-1)
                if scores.size != stage_size:
                    raise RuntimeError(
                        f"adaptive backend candidate {idx} returned {scores.size} "
                        f"scores, expected stage size {stage_size}"
                    )
                accum_scores[idx].extend(float(x) for x in scores)
                if res.statuses is None:
                    statuses_present = False
                else:
                    st = np.asarray(res.statuses, dtype=np.uint8).reshape(-1)
                    if st.size != stage_size:
                        raise RuntimeError(
                            f"adaptive backend candidate {idx} statuses size mismatch"
                        )
                    accum_statuses[idx].extend(int(x) for x in st)
                seeds = list(res.rollout_seed_ids or stage_schedule[idx])
                if len(seeds) != stage_size:
                    raise RuntimeError(
                        f"adaptive backend candidate {idx} seed schedule mismatch"
                    )
                accum_seeds[idx].extend(str(s) for s in seeds)
                if res.final_score_ratios is None:
                    ratios_present = False
                else:
                    fr = np.asarray(
                        res.final_score_ratios, dtype=np.float64
                    ).reshape(-1)
                    if fr.size != stage_size:
                        raise RuntimeError(
                            f"adaptive backend candidate {idx} final_score_ratios "
                            f"size mismatch"
                        )
                    accum_final_ratios[idx].extend(float(x) for x in fr)
                if res.single_blind_cleared is None:
                    clear_present = False
                else:
                    cl = np.asarray(
                        res.single_blind_cleared, dtype=np.uint8
                    ).reshape(-1)
                    if cl.size != stage_size:
                        raise RuntimeError(
                            f"adaptive backend candidate {idx} single_blind_cleared "
                            f"size mismatch"
                        )
                    accum_clear_flags[idx].extend(int(x) for x in cl)
                go = res.init_guard_override
                if go is None:
                    go_val = 1 if int(res.guard_override_count) > 0 else 0
                elif isinstance(go, (bool, int, float)):
                    go_val = 1 if bool(go) else 0
                else:
                    arr_go = np.asarray(go, dtype=bool).reshape(-1)
                    go_val = 1 if (arr_go.size and bool(np.any(arr_go))) else 0
                accum_guard[idx].extend([go_val] * stage_size)
            decision = evaluate_early_stop(
                accum_scores,
                z_thresh=z_thresh,
                min_rollouts=n_min,
                max_rollouts=k_full,
                floor_eps=float(self.config.pwin_floor_eps),
            )
            if decision.stop or n >= k_full:
                break
            prev_n = n
            n = min(k_full, n + max(1, n_min))
        used_n = len(accum_scores[0])
        planned = m_candidates * k_full
        used = m_candidates * used_n
        adaptive_plan = {
            "n_used": int(used_n),
            "n_min": int(n_min),
            "n_max": int(k_full),
            "rollouts_k": int(k_full),
            "candidate_count": int(m_candidates),
            "reason": str(decision.reason if decision is not None else "max_rollouts"),
            "early_stopped": bool(decision.early_stopped if decision is not None else False),
            "top1_index": int(decision.top1_index) if decision is not None else -1,
            "top2_index": decision.top2_index if decision is not None else None,
            "top1_mean": decision.top1_mean if decision is not None else None,
            "top2_mean": decision.top2_mean if decision is not None else None,
            "combined_se": decision.combined_se if decision is not None else None,
            "z_score": decision.z_score if decision is not None else None,
            "upper_bound_max": decision.upper_bound_max if decision is not None else None,
            "planned_rollouts": int(planned),
            "used_rollouts": int(used),
            "saved_rollouts": int(planned - used),
            "savings_pct": round(100.0 * float(planned - used) / float(planned), 4)
            if planned > 0
            else 0.0,
        }
        combined_results = [
            CandidateRolloutResult(
                action=candidates[idx].action,
                scores=np.asarray(accum_scores[idx], dtype=np.float64),
                statuses=(
                    np.asarray(accum_statuses[idx], dtype=np.uint8)
                    if statuses_present
                    else None
                ),
                rollout_seed_ids=tuple(accum_seeds[idx]),
                final_score_ratios=(
                    np.asarray(accum_final_ratios[idx], dtype=np.float64)
                    if ratios_present
                    else None
                ),
                single_blind_cleared=(
                    np.asarray(accum_clear_flags[idx], dtype=np.uint8)
                    if clear_present
                    else None
                ),
                init_guard_override=np.asarray(accum_guard[idx], dtype=bool),
                guard_override_count=int(sum(accum_guard[idx])),
            )
            for idx in range(m_candidates)
        ]
        used_schedule = [list(grp[:used_n]) for grp in schedule]
        return self.finalize_results(
            view,
            candidates,
            used_schedule,
            combined_results,
            classification=cls,
            adaptive_rollout=adaptive_plan,
            repeat_k=0,
        )

    @staticmethod
    def _guard_mask(result: CandidateRolloutResult, k: int) -> tuple[np.ndarray, bool]:
        """Return (per-world guard override bool mask, aggregate_fallback_used)."""
        raw = result.init_guard_override
        if raw is None:
            count = int(getattr(result, "guard_override_count", 0) or 0)
            if count > 0:
                return np.ones((k,), dtype=bool), True
            return np.zeros((k,), dtype=bool), False
        if isinstance(raw, (bool, int, float)):
            return np.full((k,), bool(raw), dtype=bool), False
        arr = np.asarray(raw, dtype=bool).reshape(-1)
        if arr.size == k:
            return arr.copy(), False
        if arr.size == 1:
            return np.full((k,), bool(arr[0]), dtype=bool), False
        if bool(np.any(arr)):
            return np.ones((k,), dtype=bool), True
        return np.zeros((k,), dtype=bool), False

    def finalize_results(
        self,
        view: DecisionView,
        candidates: Sequence[CandidateSpec],
        schedule: Sequence[Sequence[str]],
        results: Sequence[CandidateRolloutResult],
        *,
        classification: InflectionClassification | None = None,
        adaptive_rollout: dict[str, Any] | None = None,
        repeat_k: int = 0,
    ) -> InflectionReview:
        """Compute paired CRN gate statistics and candidate review from rollouts."""
        if np is None:
            raise RuntimeError("numpy is required for paired review finalization")
        cls = (
            classification
            if classification is not None
            else classify_inflection(view, categories=self.config.categories)
        )
        if cls is None:
            raise ValueError("decision view is not an inflection point")
        cfg = self.config
        digest = public_obs_digest(view.public_obs)
        adaptive_enabled = cfg.adaptive_rollout_z is not None
        if adaptive_enabled and adaptive_rollout is None:
            full_scores = [
                np.asarray(r.scores, dtype=np.float64).reshape(-1).tolist()
                for r in results
            ]
            plan = adaptive_prefix_plan(
                full_scores,
                z_thresh=float(cfg.adaptive_rollout_z),
                min_rollouts=int(cfg.adaptive_min_rollouts),
                max_rollouts=int(cfg.rollouts_k),
                step_size=int(cfg.adaptive_min_rollouts),
                floor_eps=float(cfg.pwin_floor_eps),
            )
            used_n = int(plan["n_used"])
            schedule = [list(grp[:used_n]) for grp in schedule]
            truncated_results = []
            for idx, res in enumerate(results):
                score_arr = np.asarray(res.scores, dtype=np.float64).reshape(-1)
                status_arr = (
                    np.asarray(res.statuses, dtype=np.uint8).reshape(-1)
                    if res.statuses is not None
                    else None
                )
                seed_ids = list(res.rollout_seed_ids or schedule[idx])
                ratio_arr = (
                    np.asarray(res.final_score_ratios, dtype=np.float64).reshape(-1)
                    if res.final_score_ratios is not None
                    else None
                )
                clear_arr = (
                    np.asarray(res.single_blind_cleared, dtype=np.uint8).reshape(-1)
                    if res.single_blind_cleared is not None
                    else None
                )
                guard_arr = res.init_guard_override
                if guard_arr is not None and not isinstance(guard_arr, (bool, int, float)):
                    g_a = np.asarray(guard_arr, dtype=bool).reshape(-1)
                    guard_arr = g_a[:used_n] if g_a.size == score_arr.size else None
                if ratio_arr is not None and ratio_arr.size != score_arr.size:
                    ratio_arr = None
                if clear_arr is not None and clear_arr.size != score_arr.size:
                    clear_arr = None
                truncated_results.append(
                    CandidateRolloutResult(
                        action=res.action,
                        scores=score_arr[:used_n],
                        statuses=(
                            status_arr[:used_n] if status_arr is not None else None
                        ),
                        rollout_seed_ids=tuple(seed_ids[:used_n]),
                        final_score_ratios=(
                            ratio_arr[:used_n] if ratio_arr is not None else None
                        ),
                        single_blind_cleared=(
                            clear_arr[:used_n] if clear_arr is not None else None
                        ),
                        init_guard_override=guard_arr,
                        guard_override_count=int(getattr(res, "guard_override_count", 0) or 0),
                    )
                )
            results = truncated_results
            adaptive_rollout = dict(plan)
            repeat_k = 0
        if len(results) != len(candidates):
            raise RuntimeError(
                f"backend returned {len(results)} results for {len(candidates)} candidates"
            )
        if not schedule or not schedule[0]:
            raise ValueError("rollout seed schedule must be non-empty")
        total_k = len(schedule[0])
        all_same = all(list(grp) == list(schedule[0]) for grp in schedule)
        flat_seeds = [seed for grp in schedule for seed in grp]
        if all_same:
            validate_paired_rollout_seeds(
                view.seed_id, schedule, forbidden_seeds=(digest,)
            )
        else:
            validate_fresh_rollout_seeds(
                view.seed_id, flat_seeds, forbidden_seeds=(digest,)
            )
        rep_k = max(0, min(int(repeat_k), total_k))
        base_k = total_k - rep_k
        if base_k <= 0:
            raise ValueError("base paired world count must be > 0")
        expected_n = total_k
        is_positive = bool((cls.meta or {}).get("positive_mining", False))
        stats: list[CandidateStat] = []
        base_matrix = np.full((len(candidates), base_k), np.nan, dtype=np.float64)
        repeat_matrix = (
            np.full((len(candidates), rep_k), np.nan, dtype=np.float64)
            if rep_k > 0
            else None
        )
        valid_matrix = np.zeros((len(candidates), base_k), dtype=bool)
        repeat_valid = (
            np.zeros((len(candidates), rep_k), dtype=bool)
            if rep_k > 0 else None
        )
        guard_matrix = np.zeros((len(candidates), total_k), dtype=bool)
        ratio_matrix = np.full((len(candidates), base_k), np.nan, dtype=np.float64)
        clear_matrix = np.full((len(candidates), base_k), np.nan, dtype=np.float64)
        has_ratio_matrix = False
        has_clear_matrix = False
        aggregate_guard_fallback = False
        per_candidate_guard_any: list[bool] = []
        for idx, (spec, result) in enumerate(zip(candidates, results, strict=True)):
            if result.action.as_tuple() != spec.action.as_tuple():
                raise RuntimeError(
                    f"backend candidate {idx} action mismatch: "
                    f"{result.action.as_tuple()} != {spec.action.as_tuple()}"
                )
            scores = np.asarray(result.scores, dtype=np.float64).reshape(-1)
            if scores.size != expected_n:
                raise RuntimeError(
                    f"backend candidate {idx} returned {scores.size} rollout scores, "
                    f"expected {expected_n}"
                )
            statuses = (
                np.asarray(result.statuses, dtype=np.uint8).reshape(-1)
                if result.statuses is not None
                else np.zeros((scores.size,), dtype=np.uint8)
            )
            if statuses.size != expected_n:
                raise RuntimeError(
                    f"backend candidate {idx} returned {statuses.size} statuses, "
                    f"expected {expected_n}"
                )
            guard_mask, guard_fb = self._guard_mask(result, total_k)
            aggregate_guard_fallback = aggregate_guard_fallback or guard_fb
            guard_matrix[idx] = guard_mask
            per_candidate_guard_any.append(bool(np.any(guard_mask)))
            base_scores = scores[:base_k]
            base_status = statuses[:base_k]
            base_guard = guard_mask[:base_k]
            base_matrix[idx] = base_scores
            world_ok = (
                np.isfinite(base_scores)
                & (base_scores >= 0.0)
                & (base_scores <= 1.0)
                & (base_status != CL_INVALID)
                & (~base_guard)
            )
            valid_matrix[idx] = world_ok
            if rep_k > 0 and repeat_matrix is not None and repeat_valid is not None:
                rep_scores = scores[base_k:]
                rep_status = statuses[base_k:]
                rep_guard = guard_mask[base_k:]
                repeat_matrix[idx] = rep_scores
                repeat_valid[idx] = (
                    np.isfinite(rep_scores)
                    & (rep_scores >= 0.0)
                    & (rep_scores <= 1.0)
                    & (rep_status != CL_INVALID)
                    & (~rep_guard)
                )
            mean, se = _sample_mean_se(base_scores)
            n_cleared = int(np.sum(base_status == CL_CLEARED))
            n_lost = int(np.sum(base_status == CL_LOST))
            n_aborted = int(
                np.sum((base_status == CL_ABORTED) | (base_status == CL_RUNNING))
            )
            n_invalid = int(np.sum(base_status == CL_INVALID))
            aborted_frac = (
                float(n_aborted) / float(base_k) if base_k > 0 else 0.0
            )
            mean_final_score_ratio: float | None = None
            clear_rate_val: float | None = None
            clear_flags = (base_status == CL_CLEARED).astype(np.float64)
            if result.single_blind_cleared is not None:
                raw_clear = np.asarray(
                    result.single_blind_cleared, dtype=np.float64
                ).reshape(-1)
                if raw_clear.size == expected_n:
                    raw_base = raw_clear[:base_k]
                    base_clear = np.where(np.isfinite(raw_base), raw_base, 0.0)
                    clear_flags = base_clear
                    clear_matrix[idx] = np.clip(base_clear, 0.0, 1.0)
                    has_clear_matrix = True
                else:
                    clear_matrix[idx] = clear_flags
                    has_clear_matrix = True
            else:
                clear_matrix[idx] = clear_flags
                has_clear_matrix = True
            clear_rate_val = float(np.mean(clear_flags)) if clear_flags.size > 0 else 0.0
            if result.final_score_ratios is not None:
                raw_ratio = np.asarray(
                    result.final_score_ratios, dtype=np.float64
                ).reshape(-1)
                if raw_ratio.size == expected_n:
                    raw_base_r = raw_ratio[:base_k]
                    finite_r = raw_base_r[np.isfinite(raw_base_r)]
                    if finite_r.size:
                        mean_final_score_ratio = float(np.mean(finite_r))
                        ratio_matrix[idx] = np.clip(
                            np.nan_to_num(raw_base_r, nan=0.0), 0.0, 1.0
                        )
                    else:
                        mean_final_score_ratio = 0.0
                        ratio_matrix[idx] = 0.0
                    has_ratio_matrix = True
                else:
                    mean_final_score_ratio = 0.0
                    ratio_matrix[idx] = 0.0
                    has_ratio_matrix = True
            seed_ids = tuple(result.rollout_seed_ids or schedule[idx])
            validate_fresh_rollout_seeds(view.seed_id, seed_ids)
            guard_worlds = int(np.sum(guard_mask))
            stats.append(
                CandidateStat(
                    action=spec.action,
                    mean_pwin=float(mean) if math.isfinite(mean) else float("nan"),
                    se_pwin=float(se) if math.isfinite(se) else float("nan"),
                    n_rollouts=int(base_k),
                    n_cleared=n_cleared,
                    n_lost=n_lost,
                    n_aborted=n_aborted,
                    n_invalid=n_invalid,
                    rollout_seed_ids=seed_ids[:base_k],
                    policy_logp=spec.policy_logp,
                    is_original=bool(spec.is_original),
                    valid=bool(
                        not np.any(guard_mask)
                        and int(base_k) >= 2
                        and np.all(np.isfinite(base_scores))
                    ),
                    scores=tuple(float(x) for x in base_scores),
                    aborted_frac=float(aborted_frac),
                    final_score_ratio=mean_final_score_ratio,
                    clear_rate=clear_rate_val,
                    init_guard_override=int(1 if np.any(guard_mask) else 0),
                    init_guard_override_worlds=int(guard_worlds),
                    repeat_scores=(
                        tuple(float(x) for x in scores[base_k:])
                        if rep_k > 0 else ()
                    ),
                    repeat_statuses=(
                        tuple(int(x) for x in statuses[base_k:])
                        if rep_k > 0 else ()
                    ),
                )
            )
        orig_idx = next((i for i, c in enumerate(stats) if c.is_original), 0)
        # Aborted fraction gate (orig or any selected candidate > max_aborted_frac).
        max_aborted_frac = cfg.max_aborted_frac
        orig_abort_exceeded = bool(
            max_aborted_frac is not None
            and float(stats[orig_idx].aborted_frac) > float(max_aborted_frac)
        )
        gate_valid = valid_matrix.copy()
        if max_aborted_frac is not None:
            for i, st in enumerate(stats):
                if float(st.aborted_frac) > float(max_aborted_frac):
                    gate_valid[i, :] = False
        orig_guard_any = bool(per_candidate_guard_any[orig_idx])
        candidates_guard_flags = [bool(x) for x in per_candidate_guard_any]
        secondary_mat = ratio_matrix if has_ratio_matrix else None
        clear_mat = clear_matrix if has_clear_matrix else None
        gate_kwargs = dict(
            orig_index=orig_idx,
            public_digest=digest,
            valid_mask=gate_valid,
            secondary_scores=secondary_mat,
            clear_scores=clear_mat,
            secondary_metric=str(cfg.pwin_tie_metric),
            secondary_min_delta=float(cfg.score_ratio_min_delta),
            clear_rate_min_delta=float(cfg.pwin_tie_clear_rate_min_delta),
            min_delta_pwin=float(cfg.min_delta_pwin),
            alpha=float(cfg.paired_alpha),
            holm_alpha=float(cfg.paired_holm_alpha),
            delta_tie=float(cfg.paired_delta_tie),
            min_pairs_fold=int(cfg.paired_min_pairs_fold),
            min_pairs_total=int(cfg.paired_min_pairs_total),
            min_nonzero_pairs=int(cfg.paired_min_nonzero_pairs),
            max_invalid_pair_frac=float(cfg.paired_max_invalid_pair_frac),
            gate_mode=str(cfg.paired_gate_mode),
            fallback_full_k_holm=bool(cfg.paired_fallback_full_k_holm),
            enable_tie_break=bool(cfg.pwin_tie_score_ratio),
            low_win_pwin_max=float(cfg.low_win_pwin_max),
            low_win_relative_min_delta=float(cfg.low_win_relative_min_delta),
            low_win_min_delta_floor=float(cfg.low_win_min_delta_floor),
            candidate_guard_override=candidates_guard_flags,
        )
        gate = paired_rollout_gate(base_matrix, **gate_kwargs)
        for row, spec in zip(gate["candidates"], candidates):
            row["action_type"] = int(spec.action.action_type)
        repeated_gate: dict[str, Any] | None = None
        positive_meta: dict[str, Any] = {}
        w_kind = 1.0
        positive_kind: str | None = None
        positive_provenance: dict[str, Any] | None = None
        tie_break_applied = False
        accepted = False
        reject_reason = str(gate.get("reason", "rejected"))
        best_idx = orig_idx
        if aggregate_guard_fallback and bool(np.any(guard_matrix)):
            reject_reason = "guard_override_aggregate_fallback"
            accepted = False
            best_idx = orig_idx
        elif orig_guard_any:
            reject_reason = "orig_guard_override"
            accepted = False
            best_idx = orig_idx
        elif orig_abort_exceeded:
            reject_reason = "aborted_frac_exceeded"
            accepted = False
            best_idx = orig_idx
        elif is_positive:
            # --- R2 positive mining gate: primary corrective or NI confirmation ---
            alt_indices = [i for i in range(len(stats)) if i != orig_idx]
            sel_idx = gate.get("selected_index")
            repeat_ok = True
            repeat_info: dict[str, Any] = {
                "repeat_k": int(rep_k),
                "available": bool(rep_k > 0 and repeat_matrix is not None),
            }
            if bool(gate.get("accepted_primary")) and sel_idx is not None:
                sel = int(sel_idx)
                if rep_k > 0 and repeat_matrix is not None and repeat_valid is not None:
                    rep_stats = paired_delta_stats(
                        repeat_matrix[sel],
                        repeat_matrix[orig_idx],
                        valid_alt=repeat_valid[sel],
                        valid_orig=repeat_valid[orig_idx],
                        alpha=float(cfg.paired_alpha),
                        min_nonzero_pairs=int(cfg.paired_min_nonzero_pairs),
                    )
                    need_rep = min(int(cfg.paired_min_pairs_total), int(rep_k))
                    rep_lcb_ok = bool(
                        (rep_stats.zero_variance and rep_stats.zero_variance_accept)
                        or (math.isfinite(rep_stats.lcb) and rep_stats.lcb > 0.0)
                    )
                    repeat_ok = bool(
                        rep_stats.n_pairs >= need_rep
                        and rep_stats.invalid_pair_frac
                        <= float(cfg.paired_max_invalid_pair_frac) + 1e-12
                        and math.isfinite(rep_stats.mean)
                        and rep_stats.mean >= float(cfg.min_delta_pwin)
                        and rep_lcb_ok
                    )
                    repeat_info.update(
                        {
                            "candidate_index": int(sel),
                            "rule": "corrective_primary_confirmation",
                            "delta": float(rep_stats.mean),
                            "se": float(rep_stats.se),
                            "lcb": float(rep_stats.lcb),
                            "n_pairs": int(rep_stats.n_pairs),
                            "passed": bool(repeat_ok),
                            "stats": _stats_to_dict(rep_stats),
                        }
                    )
                if repeat_ok:
                    accepted = True
                    best_idx = sel
                    positive_kind = "corrective"
                    w_kind = POSITIVE_WKIND_CORRECTIVE
                    reject_reason = "positive_corrective_accepted"
                    positive_meta = {
                        "primary_corrective": True,
                        "selected_candidate": int(sel),
                        "non_inferiority": None,
                        "repeat_confirmation": repeat_info,
                    }
                else:
                    accepted = False
                    best_idx = orig_idx
                    reject_reason = "positive_repeat_confirmation_failed"
                    positive_meta = {
                        "primary_corrective": True,
                        "selected_candidate": int(sel),
                        "non_inferiority": None,
                        "repeat_confirmation": repeat_info,
                    }
            else:
                # Non-inferiority: all alternatives' upper bound <= delta_ni.
                n_alt = max(1, len(alt_indices))
                alpha_per = float(cfg.positive_alpha_ni) / float(n_alt)
                margin = float(cfg.positive_delta_ni)
                alt_nis: list[dict[str, Any]] = []
                ni_ok = True
                max_ucb = float("-inf")
                for cand in alt_indices:
                    st = paired_delta_stats(
                        base_matrix[cand],
                        base_matrix[orig_idx],
                        valid_alt=gate_valid[cand],
                        valid_orig=gate_valid[orig_idx],
                        alpha=alpha_per,
                        min_nonzero_pairs=int(cfg.paired_min_nonzero_pairs),
                    )
                    need = min(int(cfg.paired_min_pairs_total), base_k)
                    if st.n_pairs >= 2:
                        tcrit = student_t_ppf(1.0 - alpha_per, st.df)
                        ucb = (
                            st.mean
                            if st.zero_variance
                            else st.mean + tcrit * st.se
                        )
                    else:
                        ucb = float("inf")
                    passed = bool(
                        st.n_pairs >= need
                        and st.invalid_pair_frac
                        <= float(cfg.paired_max_invalid_pair_frac) + 1e-12
                        and math.isfinite(ucb)
                        and ucb <= margin + 1e-12
                    )
                    ni_ok = ni_ok and passed
                    if math.isfinite(ucb):
                        max_ucb = max(max_ucb, float(ucb))
                    alt_nis.append(
                        {
                            "candidate_index": int(cand),
                            "delta": float(st.mean),
                            "se": float(st.se),
                            "ucb": float(ucb),
                            "n_pairs": int(st.n_pairs),
                            "invalid_pair_frac": float(st.invalid_pair_frac),
                            "passed": bool(passed),
                        }
                    )
                repeat_ni_ok = True
                if rep_k > 0 and repeat_matrix is not None and repeat_valid is not None:
                    alpha_rep = float(cfg.positive_alpha_ni) / float(n_alt)
                    alt_rep: list[dict[str, Any]] = []
                    need_rep = min(int(cfg.paired_min_pairs_total), int(rep_k))
                    for cand in alt_indices:
                        st = paired_delta_stats(
                            repeat_matrix[cand],
                            repeat_matrix[orig_idx],
                            valid_alt=repeat_valid[cand],
                            valid_orig=repeat_valid[orig_idx],
                            alpha=alpha_rep,
                            min_nonzero_pairs=int(cfg.paired_min_nonzero_pairs),
                        )
                        if st.n_pairs >= 2:
                            tcrit = student_t_ppf(1.0 - alpha_rep, st.df)
                            ucb = (
                                st.mean
                                if st.zero_variance
                                else st.mean + tcrit * st.se
                            )
                        else:
                            ucb = float("inf")
                        passed = bool(
                            st.n_pairs >= need_rep
                            and st.invalid_pair_frac
                            <= float(cfg.paired_max_invalid_pair_frac) + 1e-12
                            and math.isfinite(ucb)
                            and ucb <= margin + 1e-12
                        )
                        repeat_ni_ok = repeat_ni_ok and passed
                        alt_rep.append(
                            {
                                "candidate_index": int(cand),
                                "delta": float(st.mean),
                                "se": float(st.se),
                                "ucb": float(ucb),
                                "n_pairs": int(st.n_pairs),
                                "passed": bool(passed),
                            }
                        )
                    repeat_info.update(
                        {
                            "rule": "non_inferiority_confirmation",
                            "alpha_per_test": float(alpha_rep),
                            "delta_ni": float(margin),
                            "alternatives": alt_rep,
                            "passed": bool(repeat_ni_ok),
                        }
                    )
                else:
                    repeat_info.update(
                        {
                            "rule": "non_inferiority_confirmation",
                            "alternatives": [],
                            "passed": True,
                            "available": False,
                        }
                    )
                positive_meta = {
                    "primary_corrective": False,
                    "selected_candidate": None,
                    "non_inferiority": {
                        "delta_ni": float(margin),
                        "alpha_ni": float(cfg.positive_alpha_ni),
                        "bonferroni_family_size": int(n_alt),
                        "alpha_per_test": float(alpha_per),
                        "max_alt_ucb": (
                            float(max_ucb) if math.isfinite(max_ucb) else None
                        ),
                        "alternatives": alt_nis,
                        "passed": bool(ni_ok),
                    },
                    "repeat_confirmation": repeat_info,
                }
                if ni_ok and repeat_ni_ok:
                    accepted = True
                    best_idx = orig_idx
                    positive_kind = "confirmed_original"
                    w_kind = POSITIVE_WKIND_CONFIRMED
                    reject_reason = "positive_original_confirmed"
                elif not ni_ok:
                    accepted = False
                    best_idx = orig_idx
                    reject_reason = "positive_non_inferiority_failed"
                else:
                    accepted = False
                    best_idx = orig_idx
                    reject_reason = "positive_repeat_confirmation_failed"
            base_prov = {
                k: cls.meta[k]
                for k in (
                    "positive_mining",
                    "winning_seed",
                    "ante",
                    "pivot_tags",
                    "stratum",
                    "delta_phi_x",
                    "delta_phi_s",
                    "delta_phi_e",
                    "window_decisions",
                    "phi_start",
                    "phi_end",
                    "public_obs_digest",
                    "simhash",
                )
                if k in cls.meta
            }
            positive_provenance = {**base_prov, **positive_meta}
            positive_meta = positive_provenance
        else:
            if bool(gate.get("accepted_primary")) and gate.get("selected_index") is not None:
                sel = int(gate["selected_index"])
                if sel == orig_idx:
                    accepted = False
                    reject_reason = "best_is_original"
                    best_idx = orig_idx
                else:
                    accepted = True
                    best_idx = sel
                    reject_reason = "accepted"
            elif (
                gate.get("tie_break")
                and bool(gate["tie_break"].get("applied"))
                and gate["tie_break"].get("candidate_index") is not None
            ):
                tie_idx = int(gate["tie_break"]["candidate_index"])
                if tie_idx == orig_idx:
                    accepted = False
                    best_idx = orig_idx
                    reject_reason = "best_is_original"
                elif candidates_guard_flags[tie_idx]:
                    accepted = False
                    best_idx = orig_idx
                    reject_reason = "candidate_guard_override"
                else:
                    # Confirmed split-half tie-break: primary p_win equivalence
                    # (both folds) + secondary bounded metric gain confirmed on
                    # fold B with LCB > 0. Emit the action-agnostic correction.
                    accepted = True
                    best_idx = tie_idx
                    tie_break_applied = True
                    reject_reason = "tie_break_accepted"
            else:
                accepted = False
                # Keep legacy diagnostic top-pwin best_action for rejected rows.
                valid_full = [
                    i for i in range(len(stats))
                    if math.isfinite(stats[i].mean_pwin)
                    and not candidates_guard_flags[i]
                ]
                if valid_full:
                    best_idx = max(
                        valid_full, key=lambda i: (stats[i].mean_pwin, -i)
                    )
                else:
                    best_idx = orig_idx
                reject_reason = str(gate.get("reason", "rejected"))
        best_idx = int(max(0, min(len(stats) - 1, best_idx)))
        orig_stat = stats[orig_idx]
        best_stat = stats[best_idx]
        # Fill candidate-level paired telemetry.
        cand_by_idx = {
            int(r["candidate_index"]): r for r in gate.get("candidates", [])
        }
        for i, st in enumerate(stats):
            row = cand_by_idx.get(i)
            if row is None:
                continue
            st.paired_delta_pwin = row.get("delta_full")
            st.paired_se_pwin = row.get("se_full")
            st.paired_lcb_pwin = row.get("lcb_full")
            st.paired_fold_a_delta = row.get("delta_a")
            st.paired_fold_b_delta = row.get("delta_b")
            st.paired_fold_b_lcb = row.get("lcb_b")
            st.paired_p_value = row.get("p_value")
            st.paired_p_holm = row.get("p_holm")
            st.paired_confirmed = bool(row.get("confirmed_b", False)) or (
                bool(gate.get("accepted_primary"))
                and gate.get("selected_index") is not None
                and int(gate["selected_index"]) == i
            )
        if best_idx != orig_idx and best_idx in cand_by_idx:
            delta_paired = float(cand_by_idx[best_idx].get("delta_full") or 0.0)
            se_paired = float(cand_by_idx[best_idx].get("se_full") or 0.0)
            lcb_paired = float(cand_by_idx[best_idx].get("lcb_full") or 0.0)
            pval = float(cand_by_idx[best_idx].get("p_value", 1.0))
            zero_var = bool(cand_by_idx[best_idx].get("zero_variance", False))
            exact_p = cand_by_idx[best_idx].get("exact_sign_pvalue")
            z_score = (
                float("inf")
                if zero_var and delta_paired > 0
                else (
                    float("-inf")
                    if zero_var and delta_paired < 0
                    else (delta_paired / se_paired if se_paired > 1e-12 else 0.0)
                )
            )
        else:
            delta_paired = 0.0
            se_paired = 0.0
            lcb_paired = 0.0
            pval = 1.0
            zero_var = True
            exact_p = 1.0
            z_score = 0.0
        sig = SignificanceResult(
            orig_mean_pwin=float(orig_stat.mean_pwin),
            orig_se_pwin=float(orig_stat.se_pwin),
            best_mean_pwin=float(best_stat.mean_pwin),
            best_se_pwin=float(best_stat.se_pwin),
            delta_pwin=float(delta_paired),
            combined_se=float(se_paired),
            z_score=float(z_score),
            accepted=bool(accepted),
            reason=str(reject_reason),
            lcb=float(lcb_paired),
            ucb=float(
                float(cand_by_idx[best_idx].get("stats_full", {}).get("ucb", float("nan")))
                if best_idx != orig_idx and best_idx in cand_by_idx
                else 0.0
            ),
            n_pairs=int(cand_by_idx[best_idx]["n_pairs"]) if best_idx in cand_by_idx else 0,
            alpha=float(cfg.paired_alpha),
            zero_variance=bool(zero_var),
            exact_sign_pvalue=(
                float(exact_p) if isinstance(exact_p, (int, float)) and math.isfinite(float(exact_p)) else None
            ),
        )
        unsolvable_blind: bool | None = None
        is_combat_row = bool(
            str(view.phase) == "selecting_hand"
            and str(cls.category) in COMBAT_CATEGORIES
        )
        if (
            bool(cfg.drop_unsolvable_exit_rows)
            or cfg.adaptive_rollout_z is not None
        ) and is_combat_row:
            z_judge = (
                float(cfg.adaptive_rollout_z)
                if cfg.adaptive_rollout_z is not None
                else 3.0
            )
            unsolvable_blind = is_unsolvable_blind(
                stats,
                z_thresh=z_judge,
                eps=float(cfg.pwin_floor_eps),
            )
        guard_summary = {
            "orig_guard_override": int(1 if orig_guard_any else 0),
            "best_guard_override": int(1 if candidates_guard_flags[best_idx] else 0),
            "accepted_guard_override": int(
                1 if accepted and candidates_guard_flags[best_idx] else 0
            ),
            "per_candidate_guard_override": [
                1 if x else 0 for x in candidates_guard_flags
            ],
            "per_candidate_guard_worlds": [
                int(np.sum(guard_matrix[i])) for i in range(len(stats))
            ],
            "init_guard_override": int(1 if candidates_guard_flags[best_idx] else 0),
            "attribution": (
                "aggregate_fallback" if aggregate_guard_fallback else "per_world"
            ),
            "total_guard_overrides": int(np.sum(guard_matrix)),
            "evaluated_worlds": int(len(stats) * total_k),
        }
        meta = dict(cls.meta)
        if is_positive:
            meta["positive_mining"] = True
            meta["positive_kind"] = positive_kind
            meta["positive_provenance"] = positive_provenance or {}
        return InflectionReview(
            seed_id=str(view.seed_id),
            stake=int(view.stake),
            decision_index=int(view.decision_index),
            phase=str(view.phase),
            category=str(cls.category),
            triggers=tuple(cls.triggers),
            orig_action=orig_stat.action,
            best_action=best_stat.action,
            candidates=tuple(stats),
            best_index=int(best_idx),
            delta_pwin=float(sig.delta_pwin),
            orig_mean_pwin=float(sig.orig_mean_pwin),
            orig_se_pwin=float(sig.orig_se_pwin),
            best_mean_pwin=float(sig.best_mean_pwin),
            best_se_pwin=float(sig.best_se_pwin),
            combined_se=float(sig.combined_se),
            z_score=float(sig.z_score),
            accepted=bool(sig.accepted),
            reject_reason=str(sig.reason),
            meta=meta,
            public_obs=view.public_obs,
            adaptive_rollout=adaptive_rollout,
            unsolvable_blind=unsolvable_blind,
            aux_accepted=False,
            aux_clear_rate_delta=None,
            aux_clear_rate_z=None,
            tie_break_applied=bool(tie_break_applied),
            paired_gate=gate,
            paired_matrix=base_matrix.tolist(),
            repeat_paired_matrix=(
                repeat_matrix.tolist() if repeat_matrix is not None else None
            ),
            guard_overrides=guard_summary,
            eb_lambda=1.0,
            eb_tau2=0.0,
            eb_fold=0,
            eb_tilde_delta=None,
            row_weight=1.0,
            weight_components=None,
            positive=bool(is_positive),
            positive_kind=positive_kind,
            positive_provenance=positive_provenance,
        )


# ---------------------------------------------------------------------------
# Native public-state-only closed-loop backend
# ---------------------------------------------------------------------------
def _require_torch_deps() -> None:
    if np is None or torch is None:
        raise RuntimeError("numpy and torch are required for native review rollouts")


def _to_token_tensors(
    global_buf: Any,
    group_buf: Any,
    cat_buf: Any,
    pad_buf: Any,
    *,
    device: Any,
    obs_version: str,
) -> tuple[Any, list[Any], Any, Any]:
    from balatro_fsd.training.token_online import native_token_tensors

    return native_token_tensors(
        np.ascontiguousarray(global_buf, dtype=np.float32),
        np.ascontiguousarray(group_buf, dtype=np.float32),
        np.ascontiguousarray(cat_buf, dtype=np.int64),
        np.ascontiguousarray(pad_buf, dtype=np.uint8),
        device=device,
        obs_version=obs_version,
    )


def _forward_public_tokens(
    model: Any,
    global_feats: Any,
    groups: Sequence[Any],
    cat_ids: Any,
    pad_mask: Any,
    *,
    physics_summary: Any | None = None,
    entity_mask: Any | None = None,
    compute_pointer_entity: bool = True,
    subset_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Public-state-only forward: no hidden/privileged tensor is ever supplied."""
    from balatro_fsd.training.token_online import slice_token_inputs_for_model

    g, grp, c, p = slice_token_inputs_for_model(
        model, global_feats, list(groups), cat_ids, pad_mask
    )
    kwargs: dict[str, Any] = {}
    if getattr(model, "policy_head_mode", "") == "pointer_v1":
        kwargs["compute_pointer_entity"] = compute_pointer_entity
    if entity_mask is not None:
        kwargs["entity_mask"] = entity_mask
    if physics_summary is not None:
        kwargs["physics_summary"] = physics_summary
    if subset_kwargs:
        kwargs.update(subset_kwargs)
    return model(g, grp, c, p, **kwargs)


def _card_entity_meta_index(entity_slot: int) -> int | None:
    """Map absolute pointer token slot to the 9-entry card-target metadata index."""
    slot = int(entity_slot)
    if 27 <= slot <= 30:
        return slot - 27
    if 39 <= slot <= 43:
        return (slot - 39) + 4
    return None


def _card_target_candidates_for_row(
    model: Any,
    out_batch: Any,
    buffers: dict[str, Any],
    row: int,
    public_obs: PublicObs,
    orig_action: PointerAction,
    *,
    device: Any,
) -> tuple[dict[tuple[int, int], tuple[int, float]], float]:
    """Return legal greedy card-target mask/logp per entity action and orig logp.

    This mirrors the model's autoregressive card-target decoder used by
    ``ExitDistillationDataset`` / GISE total logp: for every legal
    PickPackItem/UseConsumable entity action with an active card entity, run the
    same argmax decoder to obtain a legal ``target_mask`` and its total card logp.
    Non-card-target actions (and inactive card entities) map to ``(0, 0.0)``.
    """
    lookup: dict[tuple[int, int], tuple[int, float]] = {}
    if np is None or torch is None or model is None or not isinstance(out_batch, dict):
        return lookup, 0.0
    encoded_all = out_batch.get("pointer_encoded")
    hand_all = out_batch.get("hand_out")
    if hand_all is None:
        hand_all = out_batch.get("pointer_hand_out")
    if encoded_all is None or hand_all is None or not hasattr(
        model, "sample_pointer_card_targets"
    ):
        return lookup, 0.0
    action_type_mask = int(public_obs.action_type_mask)
    entity_mask = np.asarray(public_obs.entity_mask, dtype=np.uint64).reshape(-1)
    card_active = np.asarray(public_obs.card_active, dtype=np.int64).reshape(-1)
    pairs: list[tuple[int, int]] = []
    for at in POINTER_CARD_TARGET_ACTION_TYPES:
        if not bool((action_type_mask >> at) & 1):
            continue
        em = int(entity_mask[at]) if at < entity_mask.size else 0
        for slot in range(POINTER_ENTITY_SEQ_LEN):
            if not bool((em >> slot) & 1):
                continue
            meta = _card_entity_meta_index(slot)
            if meta is None or meta >= card_active.size or int(card_active[meta]) == 0:
                lookup[(at, slot)] = (0, 0.0)
            else:
                pairs.append((at, slot))

    if pairs:
        try:
            k = len(pairs)
            encoded = encoded_all[row : row + 1]
            hand = hand_all[row : row + 1]
            enc_rep = encoded.repeat((k,) + (1,) * (encoded.ndim - 1))
            hand_rep = hand.repeat((k,) + (1,) * (hand.ndim - 1))
            pad_row = np.asarray(buffers["pad"][row], dtype=bool).reshape(1, -1)
            pad_rep = torch.from_numpy(
                np.ascontiguousarray(np.repeat(pad_row, k, axis=0))
            ).to(device=device, dtype=torch.bool)

            def _meta_row(name: str) -> Any:
                arr = np.asarray(buffers[name][row], dtype=np.int64).reshape(1, -1)
                return torch.from_numpy(
                    np.ascontiguousarray(np.repeat(arr, k, axis=0))
                ).to(device=device, dtype=torch.long)

            at_t = torch.tensor(
                [p[0] for p in pairs], dtype=torch.long, device=device
            )
            slot_t = torch.tensor(
                [p[1] for p in pairs], dtype=torch.long, device=device
            )
            with torch.no_grad():
                targets, logps, _ent = model.sample_pointer_card_targets(
                    enc_rep,
                    hand_rep,
                    pad_rep,
                    at_t,
                    slot_t,
                    _meta_row("card_active"),
                    _meta_row("card_min"),
                    _meta_row("card_max"),
                    _meta_row("card_allowed"),
                    _meta_row("card_forced"),
                    action_mode="argmax",
                    need_entropy=False,
                )
            targets_np = targets.detach().to("cpu").numpy().reshape(-1)
            logps_np = logps.detach().float().to("cpu").numpy().reshape(-1)
            for i, pair in enumerate(pairs):
                lookup[pair] = (
                    int(targets_np[i]) & 0xFFFF,
                    float(logps_np[i]),
                )
        except Exception:
            # Keep legacy behavior (no card-target candidate lookup) if an older
            # custom model lacks the card-target API; never fail review extraction.
            lookup = {}

    orig_card_logp = 0.0
    orig_at = int(orig_action.action_type)
    if orig_at in POINTER_CARD_TARGET_ACTION_TYPES:
        meta = _card_entity_meta_index(int(orig_action.entity_slot))
        if meta is not None and meta < card_active.size and int(card_active[meta]) != 0:
            key = (orig_at, int(orig_action.entity_slot))
            entry = lookup.get(key)
            if entry is not None and (int(entry[0]) & 0xFFFF) == (
                int(orig_action.target_mask) & 0xFFFF
            ):
                orig_card_logp = float(entry[1])
            elif hasattr(model, "_pointer_card_target_terms"):
                try:
                    encoded = encoded_all[row : row + 1]
                    hand = hand_all[row : row + 1]
                    pad_row = np.asarray(buffers["pad"][row], dtype=bool).reshape(1, -1)
                    pad_t = torch.from_numpy(np.ascontiguousarray(pad_row)).to(
                        device=device, dtype=torch.bool
                    )

                    def _single(name: str) -> Any:
                        arr = np.asarray(buffers[name][row], dtype=np.int64).reshape(1, -1)
                        return torch.from_numpy(np.ascontiguousarray(arr)).to(
                            device=device, dtype=torch.long
                        )

                    with torch.no_grad():
                        logp_t, _ent = model._pointer_card_target_terms(
                            encoded,
                            hand,
                            pad_t,
                            torch.tensor([orig_at], dtype=torch.long, device=device),
                            torch.tensor(
                                [int(orig_action.entity_slot)],
                                dtype=torch.long,
                                device=device,
                            ),
                            torch.tensor(
                                [int(orig_action.target_mask) & 0xFFFF],
                                dtype=torch.long,
                                device=device,
                            ),
                            _single("card_active"),
                            _single("card_min"),
                            _single("card_max"),
                            _single("card_allowed"),
                            _single("card_forced"),
                        )
                    orig_card_logp = float(logp_t.detach().float().reshape(-1)[0].item())
                except Exception:
                    orig_card_logp = 0.0
    return lookup, float(orig_card_logp)


def _rollout_obs_buffers(n_worlds: int, obs_version: str) -> dict[str, Any]:
    version = normalize_obs_version(obs_version)
    g_dim = _global_token_dim(version)
    grp_dim = _group_flat_dim(version)
    cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS
    n_card = POINTER_NUM_CARD_ENTITIES
    return {
        "status": np.empty((n_worlds,), dtype=np.uint8),
        "global": np.empty((n_worlds, g_dim), dtype=np.float32),
        "group": np.empty((n_worlds, grp_dim), dtype=np.float32),
        "cat": np.empty((n_worlds, cat_stride), dtype=np.int64),
        "pad": np.empty((n_worlds, TOKEN_SEQ_LEN), dtype=np.uint8),
        "physics": np.empty((n_worlds, PHYSICS_SUMMARY_DIM), dtype=np.float32),
        "at_mask": np.empty((n_worlds,), dtype=np.uint32),
        "entity_mask": np.empty(
            (n_worlds, NUM_POINTER_ACTION_TYPES), dtype=np.uint64
        ),
        "card_active": np.zeros((n_worlds, n_card), dtype=np.uint8),
        "card_min": np.zeros((n_worlds, n_card), dtype=np.uint8),
        "card_max": np.zeros((n_worlds, n_card), dtype=np.uint8),
        "card_allowed": np.zeros((n_worlds, n_card), dtype=np.uint32),
        "card_forced": np.zeros((n_worlds, n_card), dtype=np.uint32),
        "play_masks": np.empty((n_worlds, SUBSET_MAX), dtype=np.uint16),
        "play_feats": np.empty(
            (n_worlds, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
        ),
        "play_counts": np.empty((n_worlds,), dtype=np.int32),
        "disc_masks": np.empty((n_worlds, SUBSET_MAX), dtype=np.uint16),
        "disc_feats": np.empty(
            (n_worlds, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
        ),
        "disc_counts": np.empty((n_worlds,), dtype=np.int32),
    }


def _write_rollout_obs(rollout: Any, buffers: dict[str, Any]) -> None:
    rollout.write_obs(
        buffers["status"],
        buffers["global"],
        buffers["group"],
        buffers["cat"],
        buffers["pad"],
        buffers["physics"],
        buffers["at_mask"],
        buffers["entity_mask"],
        buffers["card_active"],
        buffers["card_min"],
        buffers["card_max"],
        buffers["card_allowed"],
        buffers["card_forced"],
        buffers["play_masks"],
        buffers["play_feats"].reshape(-1),
        buffers["play_counts"],
        buffers["disc_masks"],
        buffers["disc_feats"].reshape(-1),
        buffers["disc_counts"],
    )


def _run_obs_buffers(
    max_slots: int, obs_version: str
) -> dict[str, Any]:
    version = normalize_obs_version(obs_version)
    g_dim = _global_token_dim(version)
    grp_dim = _group_flat_dim(version)
    cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS
    n_card = POINTER_NUM_CARD_ENTITIES
    return {
        "global": np.empty((max_slots, g_dim), dtype=np.float32),
        "group": np.empty((max_slots, grp_dim), dtype=np.float32),
        "cat": np.empty((max_slots, cat_stride), dtype=np.int64),
        "pad": np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8),
        "physics": np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32),
        "at_mask": np.zeros((max_slots,), dtype=np.uint32),
        "entity_mask": np.zeros(
            (max_slots, NUM_POINTER_ACTION_TYPES), dtype=np.uint64
        ),
        "card_active": np.zeros((max_slots, n_card), dtype=np.uint8),
        "card_min": np.zeros((max_slots, n_card), dtype=np.uint8),
        "card_max": np.zeros((max_slots, n_card), dtype=np.uint8),
        "card_allowed": np.zeros((max_slots, n_card), dtype=np.uint32),
        "card_forced": np.zeros((max_slots, n_card), dtype=np.uint32),
        "play_masks": np.empty((max_slots, SUBSET_MAX), dtype=np.uint16),
        "play_feats": np.empty(
            (max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
        ),
        "play_counts": np.empty((max_slots,), dtype=np.int32),
        "disc_masks": np.empty((max_slots, SUBSET_MAX), dtype=np.uint16),
        "disc_feats": np.empty(
            (max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
        ),
        "disc_counts": np.empty((max_slots,), dtype=np.int32),
        "mask": np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8),
    }


class NativeClosedLoopBackend:
    """Paired CRN adapter over `NativeEvalArena.start_closed_loop_rollout`.

    Python-only interim paired mode: each candidate is a 1-candidate task with
    ``native_k = rollouts_k`` and shared mode/horizon, so native world index
    ``k = 0 * stride + offset + w = w`` is identical across all candidates.
    """

    supports_fixed_world_stride = True

    def __init__(
        self,
        *,
        arena: Any,
        row_index: int,
        model: Any,
        device: Any,
        obs_version: str,
        physics_skip: bool,
        physics_skip_dim: int,
        sell_multi_round_blinds: int = UNIFORM_MULTI_ROUND_BLINDS,
    ) -> None:
        _require_torch_deps()
        self.arena = arena
        self.row_index = int(row_index)
        self.model = model
        self.device = device
        self.obs_version = normalize_obs_version(obs_version)
        self.physics_skip = bool(physics_skip)
        self.physics_skip_dim = int(physics_skip_dim)
        # Field name retained for config compatibility; now uniform H for all.
        self.sell_multi_round_blinds = int(sell_multi_round_blinds)

    def simulate(
        self,
        view: DecisionView,
        candidates: Sequence[CandidateSpec],
        rollout_seed_ids: Sequence[Sequence[str]],
        *,
        horizon_play_actions: int,
        horizon_steps: int,
        budget_ms: float,
        world_stride: int | None = None,
        world_k_offset: int = 0,
    ) -> list[CandidateRolloutResult]:
        _require_torch_deps()
        from balatro_fsd.training.token_online import sample_pointer_policy

        n_candidates = len(candidates)
        k_rollouts = int(len(rollout_seed_ids[0])) if rollout_seed_ids else 0
        if n_candidates <= 0 or k_rollouts <= 0:
            raise ValueError("candidates and rollout seeds must be non-empty")
        if any(len(ids) != k_rollouts for ids in rollout_seed_ids):
            raise ValueError("rollout seed schedule must have uniform K")
        h_blinds = max(1, int(self.sell_multi_round_blinds))
        mode = f"combat_multi:{h_blinds}"
        effective_horizon_steps = max(int(horizon_steps), h_blinds * 48)
        all_results: list[CandidateRolloutResult] = []
        for cand_idx, cand in enumerate(candidates):
            at_arr = np.asarray([cand.action.action_type], dtype=np.uint8)
            slot_arr = np.asarray([cand.action.entity_slot], dtype=np.uint8)
            cm_arr = np.asarray([cand.action.card_mask], dtype=np.uint32)
            tm_arr = np.asarray([cand.action.target_mask], dtype=np.uint32)
            counts = np.asarray([1], dtype=np.uint8)
            n_candidates_task = 1
            t0 = time.monotonic()
            if world_stride is None and int(world_k_offset) == 0:
                rollout = self.arena.start_closed_loop_rollout(
                    mode,
                    [self.row_index],
                    np.ascontiguousarray(at_arr),
                    np.ascontiguousarray(slot_arr),
                    np.ascontiguousarray(cm_arr),
                    np.ascontiguousarray(tm_arr),
                    np.ascontiguousarray(counts),
                    n_candidates_task,
                    k_rollouts,
                    int(horizon_play_actions),
                    int(effective_horizon_steps),
                    float(budget_ms),
                )
            else:
                rollout = self.arena.start_closed_loop_rollout(
                    mode,
                    [self.row_index],
                    np.ascontiguousarray(at_arr),
                    np.ascontiguousarray(slot_arr),
                    np.ascontiguousarray(cm_arr),
                    np.ascontiguousarray(tm_arr),
                    np.ascontiguousarray(counts),
                    n_candidates_task,
                    k_rollouts,
                    int(horizon_play_actions),
                    int(effective_horizon_steps),
                    float(budget_ms),
                    world_stride=int(world_stride) if world_stride is not None else None,
                    world_k_offset=int(world_k_offset),
                )
            n_worlds = int(rollout.world_count)
            buffers = _rollout_obs_buffers(n_worlds, self.obs_version)
            at_bits = np.arange(NUM_POINTER_ACTION_TYPES, dtype=np.uint32)
            ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
            _write_rollout_obs(rollout, buffers)
            last_global = np.zeros_like(buffers["global"])
            last_group = np.zeros_like(buffers["group"])
            last_cat = np.zeros_like(buffers["cat"])
            last_pad = np.zeros_like(buffers["pad"])
            last_physics = np.zeros_like(buffers["physics"])
            has_last_obs = buffers["status"] == CL_RUNNING
            if np.any(has_last_obs):
                init_idx = np.nonzero(has_last_obs)[0]
                last_global[init_idx] = buffers["global"][init_idx]
                last_group[init_idx] = buffers["group"][init_idx]
                last_cat[init_idx] = buffers["cat"][init_idx]
                last_pad[init_idx] = buffers["pad"][init_idx]
                last_physics[init_idx] = buffers["physics"][init_idx]
            max_iters = int(effective_horizon_steps) + 1
            iters = 0
            while iters < max_iters:
                if (time.monotonic() - t0) * 1000.0 >= float(budget_ms):
                    rollout.abort_running()
                    break
                status = buffers["status"]
                run_idx = np.nonzero(status == CL_RUNNING)[0]
                if run_idx.size == 0:
                    break
                iters += 1
                idx = run_idx.astype(np.int64)
                last_global[idx] = buffers["global"][idx]
                last_group[idx] = buffers["group"][idx]
                last_cat[idx] = buffers["cat"][idx]
                last_pad[idx] = buffers["pad"][idx]
                last_physics[idx] = buffers["physics"][idx]
                has_last_obs[idx] = True
                g_t, grp_t, cat_t, pad_t = _to_token_tensors(
                    buffers["global"][idx],
                    buffers["group"][idx],
                    buffers["cat"][idx],
                    buffers["pad"][idx],
                    device=self.device,
                    obs_version=self.obs_version,
                )
                ps_t = None
                if self.physics_skip:
                    ps_t = torch.from_numpy(
                        np.ascontiguousarray(
                            buffers["physics"][idx, : self.physics_skip_dim],
                            dtype=np.float32,
                        )
                    ).to(self.device)
                at_mask_bool = (
                    (buffers["at_mask"][idx, None] >> at_bits[None, :]) & np.uint32(1)
                ).astype(bool)
                ent_mask_bool = (
                    (buffers["entity_mask"][idx, :, None] >> ent_shifts[None, None, :])
                    & np.uint64(1)
                ).astype(bool)
                at_mask_t = torch.from_numpy(at_mask_bool).to(self.device)
                ent_mask_t = torch.from_numpy(ent_mask_bool).to(self.device)
                card_active_t = torch.from_numpy(
                    buffers["card_active"][idx].astype(np.int64)
                ).to(self.device)
                card_min_t = torch.from_numpy(
                    buffers["card_min"][idx].astype(np.int64)
                ).to(self.device)
                card_max_t = torch.from_numpy(
                    buffers["card_max"][idx].astype(np.int64)
                ).to(self.device)
                card_allowed_t = torch.from_numpy(
                    buffers["card_allowed"][idx].astype(np.int64)
                ).to(self.device)
                card_forced_t = torch.from_numpy(
                    buffers["card_forced"][idx].astype(np.int64)
                ).to(self.device)
                subset_kwargs = {
                    "play_masks": torch.from_numpy(
                        np.ascontiguousarray(buffers["play_masks"][idx], dtype=np.int64)
                    ).to(self.device),
                    "play_feats": torch.from_numpy(
                        np.ascontiguousarray(buffers["play_feats"][idx])
                    ).to(self.device),
                    "play_counts": torch.from_numpy(
                        np.ascontiguousarray(buffers["play_counts"][idx], dtype=np.int64)
                    ).to(self.device),
                    "disc_masks": torch.from_numpy(
                        np.ascontiguousarray(buffers["disc_masks"][idx], dtype=np.int64)
                    ).to(self.device),
                    "disc_feats": torch.from_numpy(
                        np.ascontiguousarray(buffers["disc_feats"][idx])
                    ).to(self.device),
                    "disc_counts": torch.from_numpy(
                        np.ascontiguousarray(buffers["disc_counts"][idx], dtype=np.int64)
                    ).to(self.device),
                }
                with torch.no_grad():
                    out = _forward_public_tokens(
                        self.model,
                        g_t,
                        list(grp_t),
                        cat_t,
                        pad_t,
                        physics_summary=ps_t,
                        entity_mask=ent_mask_t,
                        compute_pointer_entity=True,
                        subset_kwargs=subset_kwargs,
                    )
                    ptr = sample_pointer_policy(
                        self.model,
                        out,
                        action_type_mask=at_mask_t,
                        entity_mask=ent_mask_t,
                        pad_mask=pad_t,
                        card_active=card_active_t,
                        card_min=card_min_t,
                        card_max=card_max_t,
                        card_allowed=card_allowed_t,
                        card_forced=card_forced_t,
                        action_mode="argmax",
                    )
                    a_types = (
                        ptr["action_types"].detach().cpu().numpy().astype(np.int64)
                    )
                    e_slots = (
                        ptr["entity_slots"].detach().cpu().numpy().astype(np.int64)
                    )
                    t_masks = (
                        ptr["card_targets"].detach().cpu().numpy().astype(np.int64)
                    )
                    play_logits = (
                        out["play_subset_logits"].detach().float().cpu().numpy()
                    )
                    disc_logits = (
                        out["disc_subset_logits"].detach().float().cpu().numpy()
                    )
                at_full = np.zeros((n_worlds,), dtype=np.uint8)
                slot_full = np.zeros((n_worlds,), dtype=np.uint8)
                cm_full = np.zeros((n_worlds,), dtype=np.uint32)
                tm_full = np.zeros((n_worlds,), dtype=np.uint32)
                for li, wi in enumerate(run_idx.tolist()):
                    at = int(a_types[li])
                    slot = int(e_slots[li]) if at in POINTER_ENTITY_ACTION_TYPES else 0
                    cm = 0
                    if at == POINTER_PLAY:
                        cnt = int(buffers["play_counts"][wi])
                        if cnt > 0:
                            slot_idx = int(np.argmax(play_logits[li, :cnt]))
                            cm = int(buffers["play_masks"][wi, slot_idx])
                    elif at == POINTER_DISCARD:
                        cnt = int(buffers["disc_counts"][wi])
                        if cnt > 0:
                            slot_idx = int(np.argmax(disc_logits[li, :cnt]))
                            cm = int(buffers["disc_masks"][wi, slot_idx])
                    at_full[wi] = at
                    slot_full[wi] = slot
                    cm_full[wi] = cm
                    tm_full[wi] = int(t_masks[li]) & 0xFFFF
                rollout.step_pointer(
                    np.ascontiguousarray(at_full),
                    np.ascontiguousarray(slot_full),
                    np.ascontiguousarray(cm_full),
                    np.ascontiguousarray(tm_full),
                )
                _write_rollout_obs(rollout, buffers)
            _write_rollout_obs(rollout, buffers)
            run_after = buffers["status"] == CL_RUNNING
            if np.any(run_after):
                ra_idx = np.nonzero(run_after)[0]
                last_global[ra_idx] = buffers["global"][ra_idx]
                last_group[ra_idx] = buffers["group"][ra_idx]
                last_cat[ra_idx] = buffers["cat"][ra_idx]
                last_pad[ra_idx] = buffers["pad"][ra_idx]
                last_physics[ra_idx] = buffers["physics"][ra_idx]
                has_last_obs[ra_idx] = True
            statuses = buffers["status"].copy()
            scores = np.zeros((n_worlds,), dtype=np.float64)
            bad_idx = np.nonzero(statuses == CL_INVALID)[0]
            if bad_idx.size:
                scores[bad_idx] = np.nan

            def _score_leaf_rows(
                row_idx: Any,
                *,
                global_src: Any,
                group_src: Any,
                cat_src: Any,
                pad_src: Any,
                physics_src: Any,
            ) -> Any:
                idx = np.asarray(row_idx, dtype=np.int64)
                g_t, grp_t, cat_t, pad_t = _to_token_tensors(
                    global_src[idx],
                    group_src[idx],
                    cat_src[idx],
                    pad_src[idx],
                    device=self.device,
                    obs_version=self.obs_version,
                )
                ps_leaf = None
                if self.physics_skip:
                    ps_leaf = torch.from_numpy(
                        np.ascontiguousarray(
                            physics_src[idx, : self.physics_skip_dim],
                            dtype=np.float32,
                        )
                    ).to(self.device)
                with torch.no_grad():
                    out_v = _forward_public_tokens(
                        self.model,
                        g_t,
                        list(grp_t),
                        cat_t,
                        pad_t,
                        physics_summary=ps_leaf,
                        compute_pointer_entity=False,
                    )
                    if "p_win_prob" not in out_v:
                        raise RuntimeError(
                            "checkpoint lacks calibrated p_win_prob head "
                            "(use_p_win_head must be enabled)"
                        )
                    pwin = (
                        out_v["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
                    )
                if not bool(np.isfinite(pwin).all()):
                    raise RuntimeError(
                        "non-finite calibrated p_win_prob on leaf rollout state"
                    )
                return pwin.astype(np.float64)

            cleared_idx = np.nonzero(statuses == CL_CLEARED)[0]
            if cleared_idx.size:
                scores[cleared_idx] = _score_leaf_rows(
                    cleared_idx,
                    global_src=buffers["global"],
                    group_src=buffers["group"],
                    cat_src=buffers["cat"],
                    pad_src=buffers["pad"],
                    physics_src=buffers["physics"],
                )
            leaf_idx = np.nonzero(
                ((statuses == CL_ABORTED) | (statuses == CL_RUNNING)) & has_last_obs
            )[0]
            if leaf_idx.size:
                scores[leaf_idx] = _score_leaf_rows(
                    leaf_idx,
                    global_src=last_global,
                    group_src=last_group,
                    cat_src=last_cat,
                    pad_src=last_pad,
                    physics_src=last_physics,
                )
            final_ratios = np.zeros((n_worlds,), dtype=np.float64)
            single_clear = np.zeros((n_worlds,), dtype=np.uint8)
            outcomes_fn = getattr(rollout, "world_outcomes", None)
            if callable(outcomes_fn):
                try:
                    outcomes = list(outcomes_fn())
                except Exception:
                    outcomes = []
                if len(outcomes) == n_worlds:
                    for wi, item in enumerate(outcomes):
                        st_w = int(item[0])
                        blinds_cleared = int(item[1])
                        fr = float(item[2])
                        final_ratios[wi] = (
                            max(0.0, fr) if math.isfinite(fr) else 0.0
                        )
                        single_clear[wi] = np.uint8(blinds_cleared >= 1)
            guard_count = int(getattr(rollout, "guard_overrides", 0) or 0)
            all_results.append(
                CandidateRolloutResult(
                    action=cand.action,
                    scores=scores.copy(),
                    statuses=statuses.copy(),
                    rollout_seed_ids=tuple(rollout_seed_ids[cand_idx]),
                    final_score_ratios=final_ratios.copy(),
                    single_blind_cleared=single_clear.copy(),
                    init_guard_override=np.full(
                        (n_worlds,), bool(guard_count > 0), dtype=bool
                    ),
                    guard_override_count=int(guard_count),
                )
            )
        return all_results


# ---------------------------------------------------------------------------
# Fixed-capacity closed-loop pool backend (RFC Phase 1B single pool)
# ---------------------------------------------------------------------------
def _select_rollout_mode_and_steps(
    phase_idx: int,
    candidates: Sequence[CandidateSpec],
    cfg: ReviewConfig,
) -> tuple[str, int]:
    """R2 uniform multi-round protocol for every reviewed decision.

    No branch on phase, category, or candidate action types: all candidates
    share ``combat_multi:H`` with H=2 default and horizon_steps=max(horizon,H*48).
    """
    _ = (phase_idx, candidates)
    h_blinds = max(1, int(cfg.sell_multi_round_blinds))
    return (
        f"combat_multi:{h_blinds}",
        max(int(cfg.horizon_steps), h_blinds * 48),
    )


def _build_paired_native_tasks(
    arena: Any,
    row: int,
    mode_str: str,
    candidates: Sequence[CandidateSpec],
    *,
    worlds_per_candidate: int,
    horizon_play_actions: int,
    horizon_steps: int,
    budget_ms: float,
    seed_index: int,
    decision_index: int,
    inflection_ordinal: int,
) -> list[Any]:
    """Create one 1-candidate native task per candidate (paired CRN k=w)."""
    tasks: list[Any] = []
    for cand in candidates:
        at_arr = np.asarray([cand.action.action_type], dtype=np.uint8)
        slot_arr = np.asarray([cand.action.entity_slot], dtype=np.uint8)
        cm_arr = np.asarray([cand.action.card_mask], dtype=np.uint32)
        tm_arr = np.asarray([cand.action.target_mask], dtype=np.uint32)
        tasks.append(
            arena.create_closed_loop_task(
                row,
                mode_str,
                np.ascontiguousarray(at_arr),
                np.ascontiguousarray(slot_arr),
                np.ascontiguousarray(cm_arr),
                np.ascontiguousarray(tm_arr),
                1,
                int(worlds_per_candidate),
                int(horizon_play_actions),
                int(horizon_steps),
                float(budget_ms),
                int(seed_index),
                int(decision_index),
                int(inflection_ordinal),
            )
        )
    return tasks


def _build_review_candidates_for_row(
    public_obs: PublicObs,
    orig_action: PointerAction,
    decoded: dict[str, Any],
    row: int,
    *,
    phase_idx: int,
    phase: str,
    cfg: ReviewConfig,
    category: str | None = None,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    orig_card_logp: float | None = None,
    include_physics_play: bool = True,
) -> list[CandidateSpec]:
    """Build top-M candidates + top-physics PlayHand / noncombat legal injection."""
    at_mask_bool = _decode_action_type_mask(public_obs.action_type_mask)
    ent_mask_bool = _decode_entity_masks(public_obs.entity_mask)
    lp_type = _masked_log_softmax_1d(
        np.asarray(decoded["logits"][row], dtype=np.float64), at_mask_bool
    )
    if decoded["entity_logits"] is not None:
        lp_ent = _masked_log_softmax_rows(
            np.asarray(decoded["entity_logits"][row], dtype=np.float64),
            ent_mask_bool,
        )
    else:
        lp_ent = np.full(
            (NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            -math.inf,
            dtype=np.float64,
        )
    candidates = build_policy_candidates(
        orig_action=orig_action,
        lp_type=lp_type,
        lp_ent=lp_ent,
        play_logits=decoded["play_logits"][row],
        play_masks=public_obs.play_masks,
        play_count=int(public_obs.play_counts),
        disc_logits=decoded["disc_logits"][row],
        disc_masks=public_obs.disc_masks,
        disc_count=int(public_obs.disc_counts),
        action_type_mask=int(public_obs.action_type_mask),
        entity_mask=public_obs.entity_mask,
        candidates_m=int(cfg.candidates_m),
        card_target_lookup=card_target_lookup,
        orig_card_logp=orig_card_logp,
        noncombat_category=category,
        noncombat_candidates_m=int(cfg.noncombat_candidates_m),
        noncombat_exploration_injection=bool(
            cfg.noncombat_exploration_injection
        ),
        public_obs=public_obs,
        at_legal=at_mask_bool,
        ent_legal=ent_mask_bool,
    )
    max_candidates = max(int(cfg.candidates_m), int(cfg.noncombat_candidates_m)) if (
        bool(cfg.noncombat_exploration_injection)
        and str(category or "") in NONCOMBAT_EXPLORATION_CATEGORIES
    ) else int(cfg.candidates_m)
    play_cnt_now = int(public_obs.play_counts)
    if (
        bool(include_physics_play)
        and int(phase_idx) == 1
        and phase == "selecting_hand"
        and play_cnt_now > 0
        and int(public_obs.action_type_mask) & (1 << POINTER_PLAY)
    ):
        top_play_slot = int(np.argmax(public_obs.play_feats[:play_cnt_now, 0]))
        top_play_mask = int(public_obs.play_masks[top_play_slot]) & 0xFFFF
        top_play_action = PointerAction(
            action_type=POINTER_PLAY,
            entity_slot=0,
            card_mask=top_play_mask,
            target_mask=0,
        )
        if not any(c.action.as_tuple() == top_play_action.as_tuple() for c in candidates):
            play_masks_arr = np.asarray(public_obs.play_masks, dtype=np.int64).reshape(-1)
            play_lp_arr = _masked_log_softmax_1d(
                decoded["play_logits"][row][:play_cnt_now],
                play_masks_arr[:play_cnt_now] != 0,
            )
            top_play_logp: float | None = float(lp_type[POINTER_PLAY]) + float(
                play_lp_arr[top_play_slot]
            )
            if not math.isfinite(top_play_logp):
                top_play_logp = None
            top_spec = CandidateSpec(
                action=top_play_action, policy_logp=top_play_logp, is_original=False
            )
            if len(candidates) < max_candidates:
                candidates.append(top_spec)
            else:
                replace_idx = next(
                    (
                        i
                        for i in range(len(candidates) - 1, -1, -1)
                        if not candidates[i].is_original
                    ),
                    None,
                )
                if replace_idx is not None:
                    candidates[replace_idx] = top_spec
    return candidates


# ---------------------------------------------------------------------------
# R2 winning-run positive mining, dedup, EB shrinkage & row weights
# ---------------------------------------------------------------------------
def decode_public_joker_phi(public_obs: PublicObs) -> dict[str, float]:
    """Canonical public-state potential: xMult, scaling, economy."""
    if np is None:
        raise RuntimeError("numpy is required for public phi decoding")
    version = normalize_obs_version(public_obs.obs_version)
    feats = _group_slots(public_obs.group_obs, "jokers", version)
    pad = np.asarray(public_obs.pad_mask, dtype=np.uint8).reshape(-1)
    entity_start = int(GROUP_MAX_SLOTS["hand"])
    phi_x = 0.0
    phi_s = 0.0
    n_jokers = int(feats.shape[0])
    for slot in range(n_jokers):
        token_idx = 1 + entity_start + slot
        if token_idx < pad.size and int(pad[token_idx]) != 0:
            continue
        row = feats[slot]
        if row.size <= 4:
            continue
        # joker feats: [chips/100, mult/30, log1p(xmult-1)/2,
        #                is_scaling, log1p(scaling_counter)/4, ...]
        x_feat = max(0.0, float(row[2]))
        phi_x += 2.0 * x_feat
        is_scaling = float(row[3]) >= 0.5
        if is_scaling:
            s_feat = max(0.0, float(row[4]))
            counter = math.expm1(min(12.0, 4.0 * s_feat)) if s_feat > 0.0 else 0.0
            phi_s += max(0.0, counter)
    meta = decode_global_features(public_obs.global_obs)
    dollars = int(meta.get("dollars", 0))
    phi_e = float(min(max(dollars, 0), 25))
    return {
        "phi_x": float(phi_x),
        "phi_s": float(phi_s),
        "phi_e": float(phi_e),
        "ante": int(meta.get("ante", 1)),
        "phase_idx": int(meta.get("phase_idx", 0)),
        "dollars": int(dollars),
    }


def positive_pivot_tags(
    phi_start: Mapping[str, float],
    phi_end: Mapping[str, float],
    *,
    delta_phi_x: float = math.log(1.25),
    delta_phi_s: float = 1.0,
    delta_phi_e: float = 2.0,
) -> dict[str, Any]:
    """Pivot tags from public phi deltas (stratification/provenance only)."""
    dx = float(phi_end.get("phi_x", 0.0)) - float(phi_start.get("phi_x", 0.0))
    ds = float(phi_end.get("phi_s", 0.0)) - float(phi_start.get("phi_s", 0.0))
    de = float(phi_end.get("phi_e", 0.0)) - float(phi_start.get("phi_e", 0.0))
    tags: list[str] = []
    if dx >= float(delta_phi_x) - 1e-12:
        tags.append("x_mult")
    if ds >= float(delta_phi_s) - 1e-12:
        tags.append("scaling")
    if de >= float(delta_phi_e) - 1e-12:
        tags.append("econ")
    if "x_mult" in tags:
        stratum = "x_mult"
    elif "scaling" in tags:
        stratum = "scaling"
    elif "econ" in tags:
        stratum = "econ"
    else:
        stratum = "other"
    return {
        "tags": tags,
        "stratum": stratum,
        "delta_phi_x": float(dx),
        "delta_phi_s": float(ds),
        "delta_phi_e": float(de),
    }


def _ante_bucket_for_positive(ante: Any) -> int:
    try:
        value = int(round(float(ante)))
    except (TypeError, ValueError):
        value = 1
    return min(8, max(1, value))


def select_positive_pivot_events(
    events: Sequence[dict[str, Any]],
    *,
    max_rows: int,
    per_seed_cap: int = 2,
    strata_order: Sequence[str] = POSITIVE_STRATA,
    ante_cap: float = POSITIVE_STRATUM_ANTE_CAP,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Round-robin strata selection with per-winning-seed and Ante caps."""
    for ev in events:
        validate_exit_train_seed(
            str(ev.get("seed_id", "")), max_index=int(exit_seed_max_index)
        )
    ordered = sorted(
        events,
        key=lambda e: (
            int(e.get("seed_index", 0)),
            int(e.get("decision_index", 0)),
            str(e.get("seed_id", "")),
        ),
    )
    per_seed: dict[str, int] = {}
    per_seed_decision_seen: set[tuple[str, int]] = set()
    deduped: list[dict[str, Any]] = []
    seed_cap_dropped = 0
    for ev in ordered:
        sid = str(ev.get("seed_id", ""))
        didx = int(ev.get("decision_index", 0))
        if (sid, didx) in per_seed_decision_seen:
            continue
        per_seed_decision_seen.add((sid, didx))
        deduped.append(dict(ev))
    limit = max(0, int(max_rows))
    cap_rows = max(1, int(math.floor(float(ante_cap) * float(limit)))) if limit > 0 else 0
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in strata_order}
    for ev in deduped:
        stratum = str(ev.get("stratum") or "other")
        buckets.setdefault(stratum, []).append(ev)
    strata_keys = [s for s in strata_order if s in buckets]
    strata_keys.extend(sorted(s for s in buckets if s not in strata_keys))
    positions = {s: 0 for s in strata_keys}
    selected: list[dict[str, Any]] = []
    ante_counts: dict[int, int] = {}
    skipped_seed_cap: set[tuple[str, int]] = set()
    while len(selected) < limit:
        progressed = False
        for stratum in strata_keys:
            if len(selected) >= limit:
                break
            bucket = buckets.get(stratum, [])
            picked = None
            while positions[stratum] < len(bucket):
                ev = bucket[positions[stratum]]
                positions[stratum] += 1
                sid = str(ev.get("seed_id", ""))
                if per_seed.get(sid, 0) >= int(per_seed_cap):
                    key_drop = (sid, int(ev.get("decision_index", 0)))
                    if key_drop not in skipped_seed_cap:
                        skipped_seed_cap.add(key_drop)
                        seed_cap_dropped += 1
                    continue
                ab = _ante_bucket_for_positive(ev.get("ante", 1))
                if cap_rows > 0 and ante_counts.get(ab, 0) >= cap_rows:
                    continue
                picked = ev
                ante_counts[ab] = ante_counts.get(ab, 0) + 1
                per_seed[sid] = per_seed.get(sid, 0) + 1
                break
            if picked is not None:
                selected.append(picked)
                progressed = True
        if not progressed:
            break
    selected.sort(
        key=lambda e: (int(e.get("seed_index", 0)), int(e.get("decision_index", 0)))
    )
    stats = {
        "raw_events": int(len(events)),
        "after_seed_cap": int(len(deduped)),
        "seed_cap_dropped": int(seed_cap_dropped),
        "selected": int(len(selected)),
        "strata_selected": {
            s: int(sum(1 for e in selected if str(e.get("stratum")) == s))
            for s in strata_keys
        },
        "ante_bucket_selected": {
            str(b): int(v) for b, v in sorted(ante_counts.items())
        },
        "ante_cap_frac": float(ante_cap),
    }
    return selected, stats


def _simhash64(public_obs: PublicObs) -> int:
    """Deterministic 64-bit SimHash for public observation dedup/near-dup."""
    if np is None:
        raise RuntimeError("numpy is required for simhash")
    chunks: list[bytes] = []
    for name in (
        "global_obs",
        "group_obs",
        "cat_ids",
        "pad_mask",
        "action_type_mask",
        "play_masks",
        "disc_masks",
        "play_feats",
        "disc_feats",
    ):
        arr = np.asarray(getattr(public_obs, name))
        if arr.dtype.kind == "f":
            # Coarse quantization makes tiny public perturbations near-dups.
            arr = np.round(arr.astype(np.float64), 2).astype(np.float32)
        chunks.append(np.ascontiguousarray(arr).tobytes())
    blob = b"".join(chunks)
    votes = [0] * 64
    step = 64
    n_tokens = 0
    for off in range(0, len(blob), step):
        chunk = blob[off : off + step]
        if not chunk or not any(chunk):
            continue
        h = hashlib.sha256(chunk).digest()
        token = int.from_bytes(h[:8], "little")
        n_tokens += 1
        for bit in range(64):
            if (token >> bit) & 1:
                votes[bit] += 1
            else:
                votes[bit] -= 1
    if n_tokens == 0:
        return 0
    out = 0
    for bit in range(64):
        if votes[bit] > 0:
            out |= 1 << bit
    return out


def simhash_jaccard_estimate(a: int, b: int) -> float:
    """SimHash similarity estimate (treated as Jaccard for >=0.85 near-dup)."""
    x = int(a) ^ int(b)
    return float(1.0 - float(x.bit_count()) / 64.0)


def positive_decision_hash(digest: str, action: PointerAction) -> str:
    at, slot, cm, tm = action.as_tuple()
    return hashlib.sha256(
        f"{digest}|{at}|{slot}|{cm}|{tm}".encode()
    ).hexdigest()


def dedup_positive_events(
    events: Sequence[dict[str, Any]],
    *,
    near_dup_jaccard: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dedup positive pivot events: exact decision/state, per-seed, near-dup."""
    seen_seed_decision: set[tuple[str, int]] = set()
    seen_decision_hash: set[str] = set()
    seen_state_digest: set[str] = set()
    near_buckets: dict[tuple[Any, ...], list[int]] = {}
    kept: list[dict[str, Any]] = []
    dropped = {
        "per_seed_decision": 0,
        "exact_decision_hash": 0,
        "state_digest": 0,
        "near_dup": 0,
    }
    for ev in events:
        sid = str(ev.get("seed_id", ""))
        didx = int(ev.get("decision_index", 0))
        sdk = (sid, didx)
        if sdk in seen_seed_decision:
            dropped["per_seed_decision"] += 1
            continue
        seen_seed_decision.add(sdk)
        obs = ev.get("public_obs")
        digest = str(ev.get("public_obs_digest") or "")
        if not digest and obs is not None:
            digest = public_obs_digest(obs)
        action_raw = ev.get("orig_action")
        if isinstance(action_raw, PointerAction):
            action = action_raw
        elif isinstance(action_raw, Mapping):
            action = PointerAction(
                int(action_raw.get("action_type", 0)),
                int(action_raw.get("entity_slot", 0)),
                int(action_raw.get("card_mask", 0)),
                int(action_raw.get("target_mask", 0)),
            )
        else:
            action = PointerAction(int(action_raw or 0), 0, 0, 0)
        dhash = positive_decision_hash(digest, action)
        if dhash in seen_decision_hash:
            dropped["exact_decision_hash"] += 1
            continue
        if digest and digest in seen_state_digest:
            dropped["state_digest"] += 1
            continue
        sh = ev.get("simhash")
        if sh is None and obs is not None:
            sh = _simhash64(obs)
        coarse = (
            str(ev.get("phase", "")),
            _ante_bucket_for_positive(ev.get("ante", 1)),
            action.as_tuple(),
        )
        if sh is not None:
            bucket = near_buckets.setdefault(coarse, [])
            if any(
                simhash_jaccard_estimate(int(sh), int(prev)) >= float(near_dup_jaccard)
                for prev in bucket
            ):
                dropped["near_dup"] += 1
                continue
            bucket.append(int(sh))
        seen_decision_hash.add(dhash)
        if digest:
            seen_state_digest.add(digest)
        item = dict(ev)
        item["public_obs_digest"] = digest
        item["orig_action"] = action
        if sh is not None:
            item["simhash"] = int(sh)
        kept.append(item)
    stats = {
        "raw_events": int(len(events)),
        "kept": int(len(kept)),
        "dropped": dropped,
        "near_dup_jaccard": float(near_dup_jaccard),
    }
    return kept, stats


def cross_generation_replace_stale_labels(
    rows: Sequence[dict[str, Any]],
    *,
    recent_k: int = 2,
    key_field: str = "decision_hash",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep only the most recent ``recent_k`` generations per duplicate key."""
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for idx, row in enumerate(rows):
        key = str(row.get(key_field, ""))
        if not key:
            key = f"__row_{idx}"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(dict(row))
    out: list[dict[str, Any]] = []
    replaced = 0
    dropped = 0
    for key in order:
        grp = sorted(
            groups[key],
            key=lambda r: int(r.get("generation", 0)),
        )
        max_gen = int(grp[-1].get("generation", 0))
        min_gen = max_gen - max(0, int(recent_k) - 1)
        kept = [r for r in grp if int(r.get("generation", 0)) >= min_gen]
        dropped += len(grp) - len(kept)
        if len(grp) > 1:
            replaced += 1
        out.extend(kept)
    return out, {
        "input_rows": int(len(rows)),
        "kept_rows": int(len(out)),
        "duplicate_keys": int(replaced),
        "stale_rows_dropped": int(dropped),
        "recent_k": int(recent_k),
    }


def apply_positive_quality_gates(
    events: Sequence[dict[str, Any]],
    *,
    min_cluster_visit: int = 3,
    min_distinct_seed_support: int = 3,
    min_confirmed_seed_support: int = 2,
    confirmed_reviews: Sequence[Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cluster support gates for positive mining (provenance/seed isolation)."""
    def _cluster_key(ev: Mapping[str, Any]) -> tuple[str, str, int]:
        prov = ev.get("positive_provenance") or ev
        stratum = str(prov.get("stratum") or ev.get("stratum") or "other")
        action = ev.get("orig_action")
        if isinstance(action, PointerAction):
            at = int(action.action_type)
        elif isinstance(action, Mapping):
            at = int(action.get("action_type", 0))
        else:
            at = int(action or 0)
        ante_b = _ante_bucket_for_positive(ev.get("ante", 1))
        return (stratum, f"action_{at}", ante_b)

    clusters: dict[tuple[str, str, int], dict[str, Any]] = {}
    for ev in events:
        ck = _cluster_key(ev)
        info = clusters.setdefault(
            ck,
            {
                "visit_count": 0,
                "seed_ids": set(),
                "confirmed_seed_ids": set(),
            },
        )
        info["visit_count"] += 1
        sid = str(ev.get("seed_id", ""))
        if sid:
            info["seed_ids"].add(sid)
    for rev in confirmed_reviews or ():
        prov = getattr(rev, "positive_provenance", None) or getattr(rev, "meta", {}).get(
            "positive_provenance", {}
        )
        ck = _cluster_key(
            {
                "positive_provenance": prov,
                "orig_action": getattr(rev, "orig_action", None),
                "ante": (prov or {}).get("ante", 1),
            }
        )
        if ck in clusters:
            sid = str(getattr(rev, "seed_id", ""))
            if sid:
                clusters[ck]["confirmed_seed_ids"].add(sid)
    passed_clusters: set[tuple[str, str, int]] = set()
    failed = 0
    for ck, info in clusters.items():
        visit_ok = int(info["visit_count"]) >= int(min_cluster_visit)
        seed_ok = len(info["seed_ids"]) >= int(min_distinct_seed_support)
        conf_ok = (
            len(info["confirmed_seed_ids"]) >= int(min_confirmed_seed_support)
            if confirmed_reviews is not None
            else True
        )
        if visit_ok and seed_ok and conf_ok:
            passed_clusters.add(ck)
        else:
            failed += 1
    kept = [dict(ev) for ev in events if _cluster_key(ev) in passed_clusters]
    stats = {
        "min_cluster_visit": int(min_cluster_visit),
        "min_distinct_seed_support": int(min_distinct_seed_support),
        "min_confirmed_seed_support": int(min_confirmed_seed_support),
        "clusters_total": int(len(clusters)),
        "clusters_failed": int(failed),
        "events_kept": int(len(kept)),
        "events_dropped": int(len(events) - len(kept)),
    }
    return kept, stats


def _review_is_positive(review: Any) -> bool:
    if isinstance(review, Mapping):
        return bool(review.get("positive", False))
    return bool(getattr(review, "positive", False))


def _positive_row_audit_cluster(
    review: Any,
) -> tuple[tuple[str, int], str, bool, str]:
    """Return ((stratum, action_type), seed_id, accepted, positive_kind).

    Mirrors scripts/audit_exit_dataset.py positive-cluster keying: the NPZ audit
    uses ``pivot_stratum`` + ``orig_action_type`` and the JSONL audit uses
    ``positive_provenance.stratum`` + ``orig_action.action_type``. Both resolve
    to the same ``stratum|action_<id>`` cluster for written reviews.
    """
    if isinstance(review, Mapping):
        prov = review.get("positive_provenance") or {}
        if not isinstance(prov, Mapping):
            prov = {}
        stratum = str(
            prov.get("stratum", review.get("pivot_stratum", "other"))
        )
        orig = review.get("orig_action")
        if isinstance(orig, Mapping):
            at = int(orig.get("action_type", 0))
        elif orig is not None:
            at = int(getattr(orig, "action_type", 0))
        else:
            at = 0
        seed_id = str(review.get("seed_id", ""))
        accepted = bool(
            review.get("accepted", review.get("is_accepted", False))
        )
        kind = str(review.get("positive_kind") or "")
    else:
        prov = getattr(review, "positive_provenance", None) or {}
        if not isinstance(prov, Mapping):
            prov = {}
        stratum = str(prov.get("stratum", "other"))
        orig = getattr(review, "orig_action", None)
        if isinstance(orig, Mapping):
            at = int(orig.get("action_type", 0))
        elif orig is not None:
            at = int(getattr(orig, "action_type", 0))
        else:
            at = 0
        seed_id = str(getattr(review, "seed_id", ""))
        accepted = bool(getattr(review, "accepted", False))
        kind = str(getattr(review, "positive_kind", None) or "")
    return (stratum, int(at)), seed_id, accepted, kind


def prune_positive_rows_for_audit(
    reviews: Sequence[Any],
    *,
    min_cluster_visit: int = 3,
    min_distinct_seed_support: int = 3,
    min_confirmed_seed_support: int = 2,
) -> tuple[list[Any], dict[str, Any]]:
    """Prune positive rows in clusters failing final exit-dataset audit gates.

    Cluster definition and support counts mirror exit_dataset_audit.py exactly:
    key ``(pivot_stratum, orig_action_type)`` rendered ``stratum|action_<id>``,
    ``visit_count`` = positive rows in cluster, ``distinct_seed_support`` =
    unique positive seed IDs, ``confirmed_seed_support`` = unique seed IDs among
    accepted positive rows whose ``positive_kind != "discarded"``.

    Whole failing clusters are removed deterministically so surviving clusters
    keep their counts and satisfy every audit threshold. Non-positive rows are
    always retained unchanged in original order.
    """
    review_list = list(reviews)
    min_visit = max(1, int(min_cluster_visit))
    min_seeds = max(1, int(min_distinct_seed_support))
    min_conf = max(1, int(min_confirmed_seed_support))
    current = review_list
    pruned_cluster_records: list[dict[str, Any]] = []
    prune_reasons: dict[str, int] = {}
    pruned_rows_total = 0
    final_clusters: dict[tuple[str, int], dict[str, Any]] = {}
    while True:
        cluster_info: dict[tuple[str, int], dict[str, Any]] = {}
        row_cluster: dict[int, tuple[str, int]] = {}
        for idx, rev in enumerate(current):
            if not _review_is_positive(rev):
                continue
            ck, seed_id, accepted, kind = _positive_row_audit_cluster(rev)
            row_cluster[idx] = ck
            info = cluster_info.setdefault(
                ck,
                {
                    "visit_count": 0,
                    "seed_ids": set(),
                    "confirmed_seed_ids": set(),
                    "row_indices": [],
                },
            )
            info["visit_count"] += 1
            info["row_indices"].append(idx)
            if seed_id:
                info["seed_ids"].add(seed_id)
                if accepted and kind != "discarded":
                    info["confirmed_seed_ids"].add(seed_id)
        failing: dict[tuple[str, int], list[str]] = {}
        for ck, info in sorted(cluster_info.items()):
            reasons: list[str] = []
            if int(info["visit_count"]) < min_visit:
                reasons.append("positive_cluster_visit_insufficient")
            if len(info["seed_ids"]) < min_seeds:
                reasons.append("positive_seed_support_insufficient")
            if len(info["confirmed_seed_ids"]) < min_conf:
                reasons.append("positive_confirmed_support_insufficient")
            if reasons:
                failing[ck] = reasons
        if not failing:
            final_clusters = cluster_info
            break
        drop = {idx for idx, ck in row_cluster.items() if ck in failing}
        for ck in sorted(failing):
            info = cluster_info[ck]
            rows = len(info["row_indices"])
            pruned_rows_total += rows
            for reason in failing[ck]:
                prune_reasons[reason] = prune_reasons.get(reason, 0) + rows
            pruned_cluster_records.append(
                {
                    "cluster": f"{ck[0]}|action_{ck[1]}",
                    "stratum": ck[0],
                    "action_type": int(ck[1]),
                    "visit_count": int(info["visit_count"]),
                    "distinct_seed_support": int(len(info["seed_ids"])),
                    "confirmed_seed_support": int(len(info["confirmed_seed_ids"])),
                    "pruned_rows": int(rows),
                    "reasons": list(failing[ck]),
                }
            )
        current = [
            rev for idx, rev in enumerate(current) if idx not in drop
        ]
    kept_clusters = []
    for ck in sorted(final_clusters):
        info = final_clusters[ck]
        kept_clusters.append(
            {
                "cluster": f"{ck[0]}|action_{ck[1]}",
                "stratum": ck[0],
                "action_type": int(ck[1]),
                "visit_count": int(info["visit_count"]),
                "distinct_seed_support": int(len(info["seed_ids"])),
                "confirmed_seed_support": int(
                    len(info["confirmed_seed_ids"])
                ),
            }
        )
    stats = {
        "thresholds": {
            "min_cluster_visit": min_visit,
            "min_distinct_seed_support": min_seeds,
            "min_confirmed_seed_support": min_conf,
        },
        "clusters_total": len(final_clusters) + len(pruned_cluster_records),
        "clusters_pruned": len(pruned_cluster_records),
        "clusters_kept": len(final_clusters),
        "pruned_positive_rows": int(pruned_rows_total),
        "positive_rows_kept": int(
            sum(1 for rev in current if _review_is_positive(rev))
        ),
        "prune_reasons": dict(sorted(prune_reasons.items())),
        "pruned_clusters": sorted(
            pruned_cluster_records, key=lambda item: item["cluster"]
        ),
        "kept_clusters": kept_clusters,
    }
    return current, stats


def _inject_action_agnostic_legal_coverage(
    chosen: Sequence[CandidateSpec],
    *,
    public_obs: PublicObs,
    max_candidates: int,
    lp_type: Any,
    lp_ent: Any,
    play_lp: Any,
    play_masks: Any,
    disc_lp: Any,
    disc_masks: Any,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    required_types: Sequence[int] = (POINTER_REROLL_BOSS,),
) -> list[CandidateSpec]:
    """Fill candidate budget with legal actions in action-agnostic order.

    No action-type/joker whitelist or preference: iterate all legal action types
    in deterministic ascending order, injecting the first legal entity/action
    slot not already represented, then extra entity slots round-robin.

    ``required_types`` are action types that must be represented whenever the
    action mask marks them legal (currently static RerollBoss=16, whose legal
    bit is only set by the public blind-select mask when reroll is available).
    The original action and already-represented required types are preserved.
    """
    m = max(1, int(max_candidates))
    result = list(chosen[:m])
    existing = {c.action.as_tuple() for c in result}
    at_legal = _decode_action_type_mask(int(public_obs.action_type_mask))
    ent_legal = _decode_entity_masks(public_obs.entity_mask)
    candidates_actions: list[PointerAction] = []
    actions_by_type: dict[int, PointerAction] = {}
    for t in range(NUM_POINTER_ACTION_TYPES):
        if not bool(at_legal[t]):
            continue
        if t in (POINTER_PLAY, POINTER_DISCARD):
            # Subset actions are covered by policy candidate list; first legal
            # Play/Discard mask is added if absent.
            masks = (
                np.asarray(play_masks).reshape(-1)
                if t == POINTER_PLAY
                else np.asarray(disc_masks).reshape(-1)
            )
            cnt = int(
                np.asarray(public_obs.play_counts).reshape(-1)[0]
                if t == POINTER_PLAY
                else np.asarray(public_obs.disc_counts).reshape(-1)[0]
            )
            for slot in range(max(0, min(cnt, masks.size))):
                cm = int(masks[slot])
                if cm != 0:
                    action = PointerAction(t, 0, cm, 0)
                    candidates_actions.append(action)
                    actions_by_type.setdefault(t, action)
                    break
        elif t in POINTER_STATIC_ACTION_TYPES:
            action = PointerAction(t, 0, 0, 0)
            candidates_actions.append(action)
            actions_by_type.setdefault(t, action)
        elif t in POINTER_ENTITY_ACTION_TYPES:
            for slot in np.flatnonzero(ent_legal[t]).tolist():
                action = _entity_action_with_target(t, int(slot), card_target_lookup)
                candidates_actions.append(action)
                actions_by_type.setdefault(t, action)

    def _spec_for(action: PointerAction) -> CandidateSpec:
        key = action.as_tuple()
        return CandidateSpec(
            action=PointerAction(*key),
            policy_logp=_action_policy_logp(
                action,
                lp_type=lp_type,
                lp_ent=lp_ent,
                play_lp=play_lp,
                play_masks=play_masks,
                disc_lp=disc_lp,
                disc_masks=disc_masks,
                card_target_lookup=card_target_lookup,
            ),
            is_original=False,
        )

    protected_indices = {
        i for i, cand in enumerate(result) if bool(cand.is_original)
    }
    for t in required_types:
        try:
            type_i = int(t)
        except (TypeError, ValueError):
            continue
        if not (0 <= type_i < NUM_POINTER_ACTION_TYPES):
            continue
        if not bool(at_legal[type_i]):
            continue
        existing_idx = next(
            (
                i
                for i, cand in enumerate(result)
                if int(cand.action.action_type) == type_i
            ),
            None,
        )
        if existing_idx is not None:
            protected_indices.add(existing_idx)
            continue
        action = actions_by_type.get(type_i)
        if action is None:
            continue
        spec = _spec_for(action)
        if len(result) < m:
            existing.add(action.as_tuple())
            result.append(spec)
            protected_indices.add(len(result) - 1)
            continue
        replace_idx = next(
            (
                i
                for i in range(len(result) - 1, -1, -1)
                if i not in protected_indices and not bool(result[i].is_original)
            ),
            None,
        )
        if replace_idx is None:
            continue
        existing.discard(result[replace_idx].action.as_tuple())
        result[replace_idx] = spec
        existing.add(action.as_tuple())
        protected_indices.add(replace_idx)

    for action in candidates_actions:
        if len(result) >= m:
            break
        key = action.as_tuple()
        if key in existing:
            continue
        existing.add(key)
        result.append(_spec_for(action))
    return result[:m]


def _build_positive_candidates_for_row(
    public_obs: PublicObs,
    orig_action: PointerAction,
    decoded: dict[str, Any],
    row: int,
    *,
    cfg: ReviewConfig,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None = None,
    orig_card_logp: float | None = None,
) -> list[CandidateSpec]:
    at_mask_bool = _decode_action_type_mask(public_obs.action_type_mask)
    ent_mask_bool = _decode_entity_masks(public_obs.entity_mask)
    lp_type = _masked_log_softmax_1d(
        np.asarray(decoded["logits"][row], dtype=np.float64), at_mask_bool
    )
    if decoded.get("entity_logits") is not None:
        lp_ent = _masked_log_softmax_rows(
            np.asarray(decoded["entity_logits"][row], dtype=np.float64),
            ent_mask_bool,
        )
    else:
        lp_ent = np.full(
            (NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            -math.inf,
            dtype=np.float64,
        )
    m = max(2, int(cfg.positive_candidates_m))
    chosen = build_policy_candidates(
        orig_action=orig_action,
        lp_type=lp_type,
        lp_ent=lp_ent,
        play_logits=decoded["play_logits"][row],
        play_masks=public_obs.play_masks,
        play_count=int(public_obs.play_counts),
        disc_logits=decoded["disc_logits"][row],
        disc_masks=public_obs.disc_masks,
        disc_count=int(public_obs.disc_counts),
        action_type_mask=int(public_obs.action_type_mask),
        entity_mask=public_obs.entity_mask,
        candidates_m=m,
        card_target_lookup=card_target_lookup,
        orig_card_logp=orig_card_logp,
    )
    play_cnt = max(0, min(int(public_obs.play_counts), SUBSET_MAX))
    disc_cnt = max(0, min(int(public_obs.disc_counts), SUBSET_MAX))
    play_masks_arr = np.asarray(public_obs.play_masks).reshape(-1)
    disc_masks_arr = np.asarray(public_obs.disc_masks).reshape(-1)
    play_lp = (
        _masked_log_softmax_1d(
            np.asarray(decoded["play_logits"][row])[:play_cnt],
            play_masks_arr[:play_cnt] != 0,
        )
        if play_cnt > 0
        else np.zeros((0,), dtype=np.float64)
    )
    disc_lp = (
        _masked_log_softmax_1d(
            np.asarray(decoded["disc_logits"][row])[:disc_cnt],
            disc_masks_arr[:disc_cnt] != 0,
        )
        if disc_cnt > 0
        else np.zeros((0,), dtype=np.float64)
    )
    chosen = _inject_action_agnostic_legal_coverage(
        chosen,
        public_obs=public_obs,
        max_candidates=m,
        lp_type=lp_type,
        lp_ent=lp_ent,
        play_lp=play_lp,
        play_masks=play_masks_arr,
        disc_lp=disc_lp,
        disc_masks=disc_masks_arr,
        card_target_lookup=card_target_lookup,
    )
    return chosen


def positive_non_inferiority_decision(
    scores: Any,
    *,
    orig_index: int,
    valid_mask: Any | None = None,
    delta_ni: float = POSITIVE_DELTA_NI,
    alpha_ni: float = POSITIVE_ALPHA_NI,
    min_pairs_total: int = 16,
    max_invalid_pair_frac: float = 0.05,
    min_nonzero_pairs: int = 4,
) -> dict[str, Any]:
    """Non-inferiority of original action vs all alternatives (Bonferroni UCB)."""
    if np is None:
        raise RuntimeError("numpy is required for positive NI")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("scores must be [M, K]")
    m, k = int(arr.shape[0]), int(arr.shape[1])
    oi = int(orig_index)
    if not (0 <= oi < m):
        raise ValueError("orig_index out of range")
    vm = (
        np.asarray(valid_mask, dtype=bool)
        if valid_mask is not None
        else np.ones((m, k), dtype=bool)
    )
    if vm.shape != (m, k):
        raise ValueError("valid_mask shape mismatch")
    base_valid = vm & np.isfinite(arr) & (arr >= 0.0) & (arr <= 1.0)
    alts = [i for i in range(m) if i != oi]
    alpha_per = float(alpha_ni) / float(max(1, len(alts)))
    margin = float(delta_ni)
    need = min(int(min_pairs_total), k)
    rows: list[dict[str, Any]] = []
    all_pass = True
    max_ucb = float("-inf")
    for cand in alts:
        st = paired_delta_stats(
            arr[cand],
            arr[oi],
            valid_alt=base_valid[cand],
            valid_orig=base_valid[oi],
            alpha=alpha_per,
            min_nonzero_pairs=int(min_nonzero_pairs),
        )
        if st.n_pairs >= 2:
            tcrit = student_t_ppf(1.0 - alpha_per, st.df)
            ucb = st.mean if st.zero_variance else st.mean + tcrit * st.se
        else:
            ucb = float("inf")
        passed = bool(
            st.n_pairs >= need
            and st.invalid_pair_frac <= float(max_invalid_pair_frac) + 1e-12
            and math.isfinite(ucb)
            and ucb <= margin + 1e-12
        )
        all_pass = all_pass and passed
        if math.isfinite(ucb):
            max_ucb = max(max_ucb, float(ucb))
        rows.append(
            {
                "candidate_index": int(cand),
                "delta": float(st.mean),
                "se": float(st.se),
                "ucb": float(ucb),
                "n_pairs": int(st.n_pairs),
                "invalid_pair_frac": float(st.invalid_pair_frac),
                "passed": bool(passed),
            }
        )
    return {
        "schema": "r2_positive_non_inferiority_v1",
        "passed": bool(all_pass),
        "delta_ni": margin,
        "alpha_ni": float(alpha_ni),
        "bonferroni_family_size": int(len(alts)),
        "alpha_per_test": float(alpha_per),
        "max_alt_ucb": float(max_ucb) if math.isfinite(max_ucb) else None,
        "alternatives": rows,
    }


def compute_seed_oof_eb_shrinkage(
    rows: Sequence[Mapping[str, Any]],
    *,
    folds: int = 5,
    min_rows_mom: int = 200,
    tau0: float = 0.05,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Seed-grouped 5-fold out-of-fold empirical-Bayes shrinkage (MoM tau^2)."""
    n = len(rows)
    n_folds = max(2, int(folds))
    t0 = float(tau0)
    tau0_sq = max(0.0, t0) ** 2

    def _seed_fold(seed: str) -> int:
        h = hashlib.sha256(str(seed).encode()).hexdigest()
        return int(h[:8], 16) % n_folds

    parsed: list[dict[str, Any]] = []
    valid_rows = 0
    for idx, row in enumerate(rows):
        seed = str(row.get("seed_id", ""))
        try:
            delta = float(row.get("delta", 0.0))
        except (TypeError, ValueError):
            delta = float("nan")
        try:
            se = float(row.get("se", 0.0))
        except (TypeError, ValueError):
            se = float("nan")
        if math.isfinite(delta) and math.isfinite(se) and se >= 0.0:
            valid_rows += 1
        else:
            delta = 0.0
            se = 0.0
        parsed.append(
            {
                "index": idx,
                "seed_id": seed,
                "fold": _seed_fold(seed),
                "delta": delta,
                "se": se,
                "valid_input": bool(
                    math.isfinite(float(row.get("delta", float("nan"))))
                    and math.isfinite(float(row.get("se", float("nan"))))
                ),
            }
        )
    method = "tau0"
    tau2_by_fold: dict[int, float] = {}
    if valid_rows >= int(min_rows_mom):
        method = "method_of_moments_seed_grouped"
        for f in range(n_folds):
            train = [r for r in parsed if r["fold"] != f and r["valid_input"]]
            by_seed: dict[str, list[dict[str, Any]]] = {}
            for r in train:
                by_seed.setdefault(r["seed_id"], []).append(r)
            seed_means: list[float] = []
            seed_vars: list[float] = []
            for _sid, grp in by_seed.items():
                ys = [float(g["delta"]) for g in grp]
                vs = [float(g["se"]) ** 2 for g in grp]
                if not ys:
                    continue
                seed_means.append(float(sum(ys)) / len(ys))
                seed_vars.append(float(sum(vs)) / (len(vs) * len(vs)))
            g = len(seed_means)
            if g >= 2:
                mu = sum(seed_means) / float(g)
                sample_var = sum((y - mu) ** 2 for y in seed_means) / float(g - 1)
                mean_v = sum(seed_vars) / float(g)
                tau2 = max(0.0, sample_var - mean_v)
            else:
                tau2 = 0.0
            tau2_by_fold[f] = float(tau2)
    else:
        for f in range(n_folds):
            tau2_by_fold[f] = float(tau0_sq)
    out: list[dict[str, Any]] = []
    any_tau_zero = False
    for r in parsed:
        tau2 = float(tau2_by_fold.get(int(r["fold"]), tau0_sq))
        if tau2 <= 0.0:
            any_tau_zero = True
            lam = 0.0
        else:
            se2 = float(r["se"]) ** 2
            lam = tau2 / (tau2 + se2) if (tau2 + se2) > 0.0 else 0.0
        out.append(
            {
                "index": int(r["index"]),
                "seed_id": r["seed_id"],
                "fold": int(r["fold"]),
                "tau2": float(tau2),
                "lambda": float(lam),
                "delta": float(r["delta"]),
                "se": float(r["se"]),
                "tilde_delta": float(lam) * float(r["delta"]),
            }
        )
    summary = {
        "n_rows": int(n),
        "n_valid_inputs": int(valid_rows),
        "folds": int(n_folds),
        "min_rows_mom": int(min_rows_mom),
        "tau0": float(t0),
        "method": method,
        "tau2_by_fold": {str(k): round(float(v), 10) for k, v in sorted(tau2_by_fold.items())},
        "tau_zero_warning": bool(any_tau_zero),
        "out_of_fold": True,
    }
    return out, summary


def _clip_linear(value: float, low: float = 0.25, high: float = 1.0) -> float:
    if not math.isfinite(float(value)):
        return float(low)
    return float(min(high, max(low, float(value))))


def assign_review_eb_and_row_weights(
    reviews: Sequence[InflectionReview],
    *,
    folds: int = 5,
    min_rows_mom: int = 200,
    tau0: float = 0.05,
    seed_weight_cap: float = 2.0,
    positive_weight_share_target: float = POSITIVE_WEIGHT_SHARE_TARGET,
    positive_weight_share_cap: float = POSITIVE_WEIGHT_SHARE_CAP,
    enable_eb: bool = True,
) -> tuple[list[InflectionReview], dict[str, Any]]:
    """Apply seed-grouped OOF EB shrinkage and R2 row weights to reviews."""
    review_list = list(reviews)
    eb_inputs = []
    for rev in review_list:
        delta = float(rev.delta_pwin) if math.isfinite(float(rev.delta_pwin)) else 0.0
        se = float(rev.combined_se) if math.isfinite(float(rev.combined_se)) else 0.0
        eb_inputs.append({"seed_id": rev.seed_id, "delta": delta, "se": se})
    if enable_eb:
        eb_rows, eb_summary = compute_seed_oof_eb_shrinkage(
            eb_inputs, folds=folds, min_rows_mom=min_rows_mom, tau0=tau0
        )
    else:
        eb_rows = [
            {
                "index": i,
                "seed_id": r["seed_id"],
                "fold": 0,
                "tau2": 0.0,
                "lambda": 1.0,
                "delta": r["delta"],
                "se": r["se"],
                "tilde_delta": r["delta"],
            }
            for i, r in enumerate(eb_inputs)
        ]
        eb_summary = {
            "n_rows": len(eb_inputs),
            "n_valid_inputs": len(eb_inputs),
            "folds": int(folds),
            "min_rows_mom": int(min_rows_mom),
            "tau0": float(tau0),
            "method": "disabled",
            "tau2_by_fold": {},
            "tau_zero_warning": False,
            "out_of_fold": False,
        }
    for idx, rev in enumerate(review_list):
        eb = eb_rows[idx]
        lam = float(eb["lambda"])
        tau2 = float(eb["tau2"])
        rev.eb_lambda = lam
        rev.eb_tau2 = tau2
        rev.eb_fold = int(eb["fold"])
        rev.eb_tilde_delta = float(eb["tilde_delta"])
        # Candidate-level paired EB-shrunk advantages for GISE.
        prov = rev.paired_gate or {}
        cand_rows = {
            int(r.get("candidate_index", i)): r
            for i, r in enumerate(prov.get("candidates", []) or [])
        }
        for ci, cand in enumerate(rev.candidates):
            row = cand_rows.get(ci)
            if row is None:
                if cand.is_original:
                    cand.paired_delta_pwin = 0.0
                    cand.paired_se_pwin = 0.0
                    cand.paired_eb_lambda = lam
                    cand.paired_tilde_delta_pwin = 0.0
                continue
            d = row.get("delta_full")
            s = row.get("se_full")
            if d is None or not math.isfinite(float(d)):
                d = 0.0
            if s is None or not math.isfinite(float(s)):
                s = 0.0
            d_f = float(d)
            s_f = max(0.0, float(s))
            if cand.is_original or ci == int(prov.get("orig_index", 0)):
                d_f = 0.0
            if enable_eb and tau2 > 0.0:
                cand_lam = tau2 / (tau2 + s_f * s_f) if (tau2 + s_f * s_f) > 0 else 0.0
            elif enable_eb:
                cand_lam = 0.0
            else:
                cand_lam = 1.0
            cand.paired_delta_pwin = float(d_f)
            cand.paired_se_pwin = float(s_f)
            cand.paired_eb_lambda = float(cand_lam)
            cand.paired_tilde_delta_pwin = float(cand_lam * d_f)
        # Row gate weight from split-half / Holm / positive confirmation.
        if rev.positive and rev.positive_kind == "corrective":
            w_kind = POSITIVE_WKIND_CORRECTIVE
            lcb = None
            rep = (rev.positive_provenance or {}).get("repeat_confirmation") or {}
            if isinstance(rep, Mapping) and rep.get("stats"):
                lcb = rep["stats"].get("lcb")
            if lcb is None and isinstance(rep, Mapping):
                lcb = rep.get("lcb")
            if lcb is None:
                lcb = float(prov.get("lcb_best") or 0.0)
            w_gate = _clip_linear(float(lcb) / 0.10, 0.25, 1.0)
        elif rev.positive and rev.positive_kind == "confirmed_original":
            w_kind = POSITIVE_WKIND_CONFIRMED
            ni = (rev.positive_provenance or {}).get("non_inferiority") or {}
            margin = float(ni.get("delta_ni", POSITIVE_DELTA_NI))
            max_ucb = ni.get("max_alt_ucb")
            rep = (rev.positive_provenance or {}).get("repeat_confirmation") or {}
            reps = (rep.get("alternatives") or []) if isinstance(rep, Mapping) else []
            if reps:
                ucbs = [float(a.get("ucb")) for a in reps if a.get("ucb") is not None and math.isfinite(float(a.get("ucb")))]
                if ucbs:
                    max_ucb = max(ucbs) if max_ucb is None else max(float(max_ucb), max(ucbs))
            if margin > 0.0 and max_ucb is not None and math.isfinite(float(max_ucb)):
                w_gate = _clip_linear(
                    (margin - float(max_ucb)) / margin, 0.25, 1.0
                )
            else:
                w_gate = 0.25
        elif rev.tie_break_applied:
            w_kind = 1.0
            # Tie-break was confirmed on both split halves (primary equivalence
            # + secondary LCB > 0); it is a full confirmed anchor weight.
            w_gate = 1.0
        elif rev.accepted:
            w_kind = 1.0
            # Gate-confirmed split-half correction: full anchor weight. The
            # gate already enforces fold-B LCB > 0 and effect-size thresholds.
            w_gate = 1.0
        else:
            w_kind = 1.0
            w_gate = 0.25
        w_eb = float(lam) if enable_eb else 1.0
        if (
            (bool(rev.accepted) or bool(rev.tie_break_applied))
            and float(w_eb) > 0.0
        ):
            # EB lambda shrinks candidate effect magnitude (used in GISE
            # targets), not anchor-row confidence. Using lambda as row weight
            # collapsed v39b accepted rows to 0.37% weight share because
            # rejected se=0 rows dominated the MoM tau^2 estimate. Keep a
            # zero-lambda (degenerate tau=0) row at zero weight for audit
            # invariant safety.
            w_eb = 1.0
        w_source = 1.0
        rev.weight_components = {
            "w_kind": float(w_kind),
            "w_gate": float(w_gate),
            "w_eb": float(w_eb),
            "w_seed": 1.0,
            "w_source": float(w_source),
            "w_positive_cap": 1.0,
        }
        rev.row_weight = float(w_kind * w_gate * w_eb * w_source)
    # Alternate positive weight-share target and seed mass cap (both only
    # scale weights down; negatives are never upscaled).
    pos_rows = [r for r in review_list if r.positive]
    nonpos_rows = [r for r in review_list if not r.positive]
    pos_weight_share_before = 0.0
    pos_weight_share_after = 0.0
    active_seeds = sorted({r.seed_id for r in review_list})
    n_seeds = max(1, len(active_seeds))
    seed_cap_abs = float(seed_weight_cap)
    target_share = float(positive_weight_share_target)
    cap_share = float(positive_weight_share_cap)
    target_pos_share = min(target_share, cap_share)
    if pos_rows:
        total0 = sum(max(0.0, float(r.row_weight)) for r in review_list)
        pos0 = sum(max(0.0, float(r.row_weight)) for r in pos_rows)
        pos_weight_share_before = pos0 / total0 if total0 > 0 else 0.0
    for _ in range(100):
        changed = False
        if pos_rows:
            total = sum(max(0.0, float(r.row_weight)) for r in review_list)
            pos_sum = sum(max(0.0, float(r.row_weight)) for r in pos_rows)
            share = pos_sum / total if total > 0 else 0.0
            if share > target_pos_share + 1e-12 and total > 0 and pos_sum > 0:
                neg = max(0.0, total - pos_sum)
                if neg > 0.0 and target_pos_share < 1.0:
                    scale = (target_pos_share * neg) / ((1.0 - target_pos_share) * pos_sum)
                else:
                    scale = 0.0
                scale = min(1.0, max(0.0, scale))
                for r in pos_rows:
                    wc = dict(r.weight_components or {})
                    wc["w_positive_cap"] = float(wc.get("w_positive_cap", 1.0)) * scale
                    r.weight_components = wc
                    r.row_weight = float(r.row_weight) * scale
                changed = True
        if seed_cap_abs > 0.0:
            masses: dict[str, float] = {}
            for r in review_list:
                masses[r.seed_id] = masses.get(r.seed_id, 0.0) + max(0.0, float(r.row_weight))
            over = [
                (sid, mass)
                for sid, mass in masses.items()
                if mass > seed_cap_abs + 1e-12
            ]
            if over:
                for sid, mass in over:
                    factor = seed_cap_abs / mass
                    for r in review_list:
                        if r.seed_id == sid:
                            wc = dict(r.weight_components or {})
                            wc["w_seed"] = float(wc.get("w_seed", 1.0)) * float(factor)
                            r.weight_components = wc
                            r.row_weight = float(r.row_weight) * float(factor)
                changed = True
        if not changed:
            break
    total_after = sum(max(0.0, float(r.row_weight)) for r in review_list)
    pos_after = sum(max(0.0, float(r.row_weight)) for r in pos_rows) if pos_rows else 0.0
    pos_weight_share_after = pos_after / total_after if total_after > 0 else 0.0
    weight_summary = {
        "n_reviews": int(len(review_list)),
        "positive_rows": int(len(pos_rows)),
        "non_positive_rows": int(len(nonpos_rows)),
        "positive_row_share": (
            float(len(pos_rows)) / float(len(review_list))
            if review_list else 0.0
        ),
        "positive_weight_share_before": float(pos_weight_share_before),
        "positive_weight_share_after": float(pos_weight_share_after),
        "positive_weight_share_target": float(positive_weight_share_target),
        "positive_weight_share_cap": float(positive_weight_share_cap),
        "seed_weight_cap": float(seed_weight_cap),
        "max_seed_mass": float(
            max(
                (
                    sum(max(0.0, float(r.row_weight)) for r in review_list if r.seed_id == sid)
                    for sid in active_seeds
                ),
                default=0.0,
            )
        ),
        "n_seeds": int(len(active_seeds)),
        "total_row_weight": float(
            sum(max(0.0, float(r.row_weight)) for r in review_list)
        ),
        "eb": eb_summary,
    }
    return review_list, weight_summary


class _SubPoolState:
    def __init__(
        self,
        *,
        idx: int,
        capacity: int,
        cfg: ReviewConfig,
        obs_version: str,
        pin_memory: bool,
        pool_cls: Any,
    ) -> None:
        self.idx = int(idx)
        self.capacity = int(capacity)
        self.pool = pool_cls(
            capacity=self.capacity,
            obs_version=obs_version,
            rayon_threads=int(cfg.rayon_threads),
            seed_max_index=int(cfg.exit_seed_max_index),
        )
        self.obs_buffers = _allocate_pool_obs_buffers(
            self.capacity, obs_version, pin_memory=pin_memory
        )
        self.action_buffers = _allocate_pool_action_buffers(
            self.capacity, pin_memory=pin_memory
        )
        self.p_win_buf = _alloc_pool_array(
            (self.capacity,), np.float32, pin_memory=pin_memory
        )
        self.task_records: dict[int, dict[str, Any]] = {}
        self.active_slots = 0
        self.outstanding_worlds = 0
        self.assigned_tasks = 0


class PooledClosedLoopBackend:
    """Continuous fixed-shape pool backend for public-state-only review rollouts.

    `pool_subpools=1` is the Phase-1B single pool. `pool_subpools=2/3` opts into
    independent fixed-capacity subpools cycled round-robin so a Python worker
    thread can run Rust step/refill on subpool (i-1) while the main thread runs
    fixed-shape GPU/CPU forward on subpool i.
    """

    def __init__(
        self,
        *,
        model: Any,
        device: Any,
        cfg: ReviewConfig,
        obs_version: str,
        physics_skip: bool,
        physics_skip_dim: int,
        timing: dict[str, float] | None = None,
        metrics: dict[str, float] | None = None,
    ) -> None:
        _require_torch_deps()
        from balatro_fsd._native import NativeClosedLoopPool

        self.model = model
        self.device = device
        self.cfg = cfg
        self.obs_version = normalize_obs_version(obs_version)
        self.physics_skip = bool(physics_skip)
        self.physics_skip_dim = int(physics_skip_dim)
        self.capacity = int(cfg.pool_slots)
        self.num_subpools = int(cfg.pool_subpools)
        self.pin_memory = bool(getattr(device, "type", "cpu") == "cuda")
        self.non_blocking_h2d = bool(self.pin_memory)
        self.copy_stream = None
        if self.pin_memory and bool(cfg.cuda_copy_stream):
            self.copy_stream = torch.cuda.Stream()
        self.timing = timing
        self.metrics = metrics
        self.subpools = [
            _SubPoolState(
                idx=idx,
                capacity=self.capacity,
                cfg=cfg,
                obs_version=self.obs_version,
                pin_memory=self.pin_memory,
                pool_cls=NativeClosedLoopPool,
            )
            for idx in range(self.num_subpools)
        ]
        self.task_records: dict[tuple[int, int], dict[str, Any]] = {}
        self.pending_records: deque[dict[str, Any]] = deque()
        self.ready: list[tuple[tuple[int, int], InflectionReview]] = []
        if cfg.adaptive_rollout_z is not None:
            warnings.warn(
                "review_lost_games: pooled backend runs full K rollouts per task; "
                "adaptive early-stop uses post-hoc prefix selection in "
                "finalize_results (compute savings are telemetry-only, not skipped "
                "Rust pool worlds)",
                RuntimeWarning,
                stacklevel=2,
            )
        self.simulator = CounterfactualSimulator(self, cfg)
        self.stats: dict[str, int] = {
            "pool_steps": 0,
            "pool_initialized_slots": 0,
            "pool_stale_actions": 0,
            "pool_guard_overrides": 0,
            "pool_rollout_worlds": 0,
            "pool_tasks_completed": 0,
        }
        self.last_active_slots = 0
        self._assign_cursor = 0
        self._enqueue_seq = 0
        self._occ_pct_sum = 0.0
        self._occ_samples = 0
        self._occ_peak_active = 0
        self._occ_min_pct = 100.0

    def _add_timing(self, key: str, elapsed_s: float) -> None:
        if self.timing is not None:
            self.timing[key] = float(self.timing.get(key, 0.0)) + float(elapsed_s)

    def _record_occupancy(self) -> None:
        active = sum(s.active_slots for s in self.subpools)
        total_capacity = max(1, self.num_subpools * self.capacity)
        self._occ_peak_active = max(self._occ_peak_active, active)
        pct = 100.0 * float(active) / float(total_capacity)
        self._occ_min_pct = min(self._occ_min_pct, pct)
        self._occ_pct_sum += pct
        self._occ_samples += 1

    def _write_metrics(self) -> None:
        if self.metrics is None:
            return
        total_capacity = max(1, self.num_subpools * self.capacity)
        self.metrics["pool_total_capacity"] = float(total_capacity)
        self.metrics["pool_avg_slot_occupancy_pct"] = (
            self._occ_pct_sum / float(self._occ_samples)
            if self._occ_samples > 0
            else 0.0
        )
        self.metrics["pool_peak_active_slots"] = float(self._occ_peak_active)
        self.metrics["pool_peak_slot_occupancy_pct"] = (
            100.0 * float(self._occ_peak_active) / float(total_capacity)
        )
        self.metrics["pool_min_slot_occupancy_pct"] = (
            float(self._occ_min_pct) if self._occ_samples > 0 else 0.0
        )
        self.metrics["pool_guard_overrides"] = float(
            self.stats.get("pool_guard_overrides", 0)
        )
        self.metrics["pool_rollout_worlds"] = float(
            self.stats.get("pool_rollout_worlds", 0)
        )
        for idx, sub in enumerate(self.subpools):
            self.metrics[f"pool_{idx}_assigned_tasks"] = float(sub.assigned_tasks)

    def simulate(self, *_args: Any, **_kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError("PooledClosedLoopBackend uses submit_task/run_until_done")

    def enqueue_record(
        self, record: dict[str, Any], pool_idx: int | None = None
    ) -> int:
        """Queue a paired per-candidate task record into the shared pending deque."""
        schedule = record.get("schedule") or []
        if not schedule or not schedule[0]:
            raise ValueError("pooled record requires non-empty paired schedule")
        k_total = int(len(schedule[0]))
        m = len(record["candidates"])
        record["k_total"] = k_total
        record["repeat_k"] = int(record.get("repeat_k", 0))
        record["total_worlds"] = int(m) * int(k_total)
        record["scores"] = np.full((m, k_total), np.nan, dtype=np.float64)
        record["statuses"] = np.zeros((m, k_total), dtype=np.uint8)
        record["final_score_ratios"] = np.zeros((m, k_total), dtype=np.float32)
        record["single_blind_cleared"] = np.zeros((m, k_total), dtype=np.uint8)
        record["done"] = np.zeros((m, k_total), dtype=bool)
        record["completed_count"] = 0
        record["guard_overrides_by_cand"] = np.zeros((m,), dtype=bool)
        record["assigned_subpool_counted"] = False
        if "native_tasks" not in record:
            if "native_task" not in record:
                raise ValueError("pooled record requires native_task or native_tasks")
            record["native_tasks"] = [record["native_task"]]
        if len(record["native_tasks"]) != m:
            raise ValueError(
                f"paired pooled record requires one native task per candidate "
                f"({len(record['native_tasks'])} != {m})"
            )
        if any(len(grp) != k_total for grp in schedule):
            raise ValueError("paired pooled record schedule must have uniform K")
        seq = self._enqueue_seq
        self._enqueue_seq += 1
        if pool_idx is not None:
            self._assign_record_to_subpool(int(pool_idx), record)
        else:
            self.pending_records.append(record)
        return seq

    def _assign_record_to_subpool(self, pool_idx: int, record: dict[str, Any]) -> None:
        sub = self.subpools[pool_idx]
        k_total = int(record["k_total"])
        for cand_idx, native_task in enumerate(record["native_tasks"]):
            local_task_id = int(sub.pool.enqueue_task(native_task))
            entry = {
                "record": record,
                "candidate": int(cand_idx),
                "pool_idx": pool_idx,
                "local_task_id": local_task_id,
            }
            sub.task_records[local_task_id] = entry
            self.task_records[(pool_idx, local_task_id)] = entry
            sub.outstanding_worlds += int(k_total)
        if not bool(record.get("assigned_subpool_counted", False)):
            sub.assigned_tasks += 1
            record["assigned_subpool_counted"] = True

    def _fill_shared_pending(self) -> None:
        """Demand-based work stealing: assign a pending task only to a subpool with room.

        A subpool's demand is `outstanding_worlds` = all assigned worlds not yet
        completed (active slots + worlds still queued inside its Rust pool).
        Assigning only while outstanding_worlds < capacity keeps every subpool's
        native pending queue non-empty when work exists, while letting fast/drained
        subpools steal remaining shared tasks instead of leaving them idle.
        """
        if not self.pending_records:
            return
        while self.pending_records:
            progressed = False
            for sub in sorted(
                self.subpools, key=lambda item: (item.outstanding_worlds, item.idx)
            ):
                if not self.pending_records:
                    break
                if sub.outstanding_worlds >= self.capacity:
                    continue
                record = self.pending_records.popleft()
                self._assign_record_to_subpool(sub.idx, record)
                progressed = True
            if not progressed:
                break

    def _activate_pending_subpools(self) -> None:
        """Fill newly assigned tasks into subpools that currently have zero active slots."""
        for idx, sub in enumerate(self.subpools):
            if sub.active_slots > 0 or not sub.task_records:
                continue
            t0 = time.perf_counter()
            report = sub.pool.initial_fill(*_pool_obs_args(sub.obs_buffers))
            self._add_timing("rust_step_s", time.perf_counter() - t0)
            self._process_report(idx, report)

    def _pump_pending_until_active(self) -> None:
        """Keep pulling from shared pending while every subpool is idle.

        A task can complete entirely during its initial_fill (e.g. all worlds hit
        an immediate terminal status), leaving the subpool active_slots == 0 while
        more shared tasks wait. Pump again until at least one slot is active or the
        shared queue is empty.
        """
        while True:
            self._fill_shared_pending()
            self._activate_pending_subpools()
            if any(sub.active_slots > 0 for sub in self.subpools):
                return
            if not self.pending_records:
                return

    def _process_report(self, pool_idx: int, report: Any) -> None:
        sub = self.subpools[pool_idx]
        sub.active_slots = int(report.active_slots)
        self.last_active_slots = sum(s.active_slots for s in self.subpools)
        self.stats["pool_stale_actions"] += int(report.stale_actions)
        report_guard = int(getattr(report, "guard_overrides", 0))
        self.stats["pool_guard_overrides"] += report_guard
        self.stats["pool_initialized_slots"] += int(report.initialized)
        # Aggregate-fallback guard attribution: the Rust StepReport exposes only
        # an aggregate count per step/fill. Conservatively attribute to every
        # candidate task active/in-flight in this subpool so any flagged orig
        # rejects the decision and flagged alternatives are excluded.
        if report_guard > 0:
            for entry in list(sub.task_records.values()):
                rec = entry["record"]
                rec["guard_overrides_by_cand"][int(entry["candidate"])] = True
        to_pop: list[tuple[int, int]] = []
        for item in report.completed:
            task_id, _rust_cand, r, status, score = (
                int(item[0]),
                int(item[1]),
                int(item[2]),
                int(item[3]),
                float(item[4]),
            )
            final_ratio = float(item[5]) if len(item) > 5 else 0.0
            single_clear = int(item[6]) if len(item) > 6 else 0
            if not math.isfinite(final_ratio):
                final_ratio = 0.0
            key = (pool_idx, task_id)
            entry = self.task_records.get(key)
            if entry is None:
                raise RuntimeError(
                    f"pool {pool_idx} returned completion for unknown task {task_id}"
                )
            record = entry["record"]
            cand = int(entry["candidate"])
            k = int(record["k_total"])
            m = len(record["candidates"])
            if not (0 <= cand < m and 0 <= r < k):
                raise RuntimeError(
                    f"pool completion index out of range: pool={pool_idx} "
                    f"task={task_id} cand={cand} r={r}"
                )
            if record["done"][cand, r]:
                raise RuntimeError(
                    f"duplicate pool completion: pool={pool_idx} task={task_id} "
                    f"cand={cand} r={r}"
                )
            record["scores"][cand, r] = score
            record["statuses"][cand, r] = status
            record["final_score_ratios"][cand, r] = np.float32(final_ratio)
            record["single_blind_cleared"][cand, r] = np.uint8(
                1 if single_clear else 0
            )
            record["done"][cand, r] = True
            record["completed_count"] += 1
            sub.outstanding_worlds = max(0, sub.outstanding_worlds - 1)
            if bool(np.all(record["done"][cand])):
                to_pop.append((pool_idx, task_id))
            if record["completed_count"] == m * k:
                self.stats["pool_rollout_worlds"] += int(record["total_worlds"])
                k_rep = int(record.get("repeat_k", 0))
                k_cand = k
                results = []
                for c in range(m):
                    guard_flag = bool(record["guard_overrides_by_cand"][c])
                    guard_mask = np.full((k_cand,), guard_flag, dtype=bool)
                    results.append(
                        CandidateRolloutResult(
                            action=record["candidates"][c].action,
                            scores=record["scores"][c].copy(),
                            statuses=record["statuses"][c].copy(),
                            rollout_seed_ids=tuple(
                                list(record["schedule"][c])[:k_cand]
                            ),
                            final_score_ratios=record["final_score_ratios"][c].copy(),
                            single_blind_cleared=record[
                                "single_blind_cleared"
                            ][c].copy(),
                            init_guard_override=guard_mask,
                            guard_override_count=int(np.sum(guard_mask)),
                        )
                    )
                review = self.simulator.finalize_results(
                    record["view"],
                    record["candidates"],
                    record["schedule"],
                    results,
                    classification=record["classification"],
                    repeat_k=int(record.get("repeat_k", 0)),
                )
                self.ready.append((record["order_key"], review))
                self.stats["pool_tasks_completed"] += 1
                for entry_k in list(self.task_records):
                    e = self.task_records.get(entry_k)
                    if e is not None and e.get("record") is record:
                        to_pop.append(entry_k)
        for key_pop in set(to_pop):
            self.task_records.pop(key_pop, None)
            p_idx, t_id = key_pop
            if 0 <= p_idx < len(self.subpools):
                self.subpools[p_idx].task_records.pop(t_id, None)
        self._record_occupancy()

    def _store_actions(self, sub: _SubPoolState, decoded: dict[str, Any]) -> None:
        np.copyto(
            sub.action_buffers["action_types"],
            decoded["actions"].astype(np.uint8),
        )
        np.copyto(
            sub.action_buffers["entity_slots"],
            decoded["entity_slots"].astype(np.uint8),
        )
        np.copyto(
            sub.action_buffers["card_masks"],
            decoded["card_masks"].astype(np.uint32),
        )
        np.copyto(
            sub.action_buffers["target_masks"],
            decoded["target_masks"].astype(np.uint32),
        )
        np.copyto(sub.action_buffers["action_gen"], sub.obs_buffers["slot_gen"])
        np.copyto(sub.p_win_buf, decoded["p_win"])

    def _forward_subpool(self, pool_idx: int) -> None:
        sub = self.subpools[pool_idx]
        decoded = _pool_forward_decode(
            self.model,
            sub.obs_buffers,
            device=self.device,
            obs_version=self.obs_version,
            physics_skip=self.physics_skip,
            physics_skip_dim=self.physics_skip_dim,
            check_finite=bool(self.cfg.pool_obs_check_finite),
            non_blocking_h2d=self.non_blocking_h2d,
            copy_stream=self.copy_stream,
            timing=self.timing,
        )
        self._store_actions(sub, decoded)

    def _step_subpool_sync(self, pool_idx: int) -> Any:
        sub = self.subpools[pool_idx]
        obs_args = _pool_obs_args(sub.obs_buffers)
        t0 = time.perf_counter()
        report = sub.pool.step_and_refill(
            *obs_args,
            sub.action_buffers["action_types"],
            sub.action_buffers["entity_slots"],
            sub.action_buffers["card_masks"],
            sub.action_buffers["target_masks"],
            sub.action_buffers["action_gen"],
            sub.p_win_buf,
        )
        self._add_timing("rust_step_s", time.perf_counter() - t0)
        self.stats["pool_steps"] += 1
        return report

    def _launch_step_worker(self, pool_idx: int) -> tuple[threading.Thread, dict[str, Any]]:
        sub = self.subpools[pool_idx]
        obs_args = _pool_obs_args(sub.obs_buffers)
        box: dict[str, Any] = {}

        def _worker() -> None:
            t0 = time.perf_counter()
            try:
                box["report"] = sub.pool.step_and_refill(
                    *obs_args,
                    sub.action_buffers["action_types"],
                    sub.action_buffers["entity_slots"],
                    sub.action_buffers["card_masks"],
                    sub.action_buffers["target_masks"],
                    sub.action_buffers["action_gen"],
                    sub.p_win_buf,
                )
            except BaseException as exc:  # pragma: no cover - surfaced in caller
                box["error"] = exc
            finally:
                box["elapsed"] = time.perf_counter() - t0

        thread = threading.Thread(
            target=_worker,
            name=f"closed-loop-pool-step-{pool_idx}",
            daemon=True,
        )
        thread.start()
        return thread, box

    def _initial_fill_all(self) -> None:
        for idx, sub in enumerate(self.subpools):
            t0 = time.perf_counter()
            report = sub.pool.initial_fill(*_pool_obs_args(sub.obs_buffers))
            self._add_timing("rust_step_s", time.perf_counter() - t0)
            self._process_report(idx, report)

    def _run_single_subpool_loop(self, pool_idx: int) -> None:
        sub = self.subpools[pool_idx]
        while self.task_records or self.pending_records:
            self._pump_pending_until_active()
            if not self.task_records and not self.pending_records:
                break
            if sub.active_slots <= 0:
                raise RuntimeError(
                    "closed-loop pool has unfinished tasks but no active slots"
                )
            self._forward_subpool(pool_idx)
            report = self._step_subpool_sync(pool_idx)
            self._process_report(pool_idx, report)

    def _run_split_pool_loop(self, active_order: list[int]) -> None:
        if len(active_order) == 1:
            self._run_single_subpool_loop(active_order[0])
            return
        self._pump_pending_until_active()
        active_order = [
            idx
            for idx, sub in enumerate(self.subpools)
            if sub.active_slots > 0 or sub.task_records
        ]
        if len(active_order) == 1:
            self._run_single_subpool_loop(active_order[0])
            return
        if not active_order:
            raise RuntimeError(
                "closed-loop split pool has tasks but no active subpools"
            )
        # Prime the first GPU/CPU forward; no Rust step is ready yet.
        first = active_order[0]
        if self.subpools[first].active_slots > 0:
            self._forward_subpool(first)
        round_idx = 1
        m = len(active_order)
        while self.task_records or self.pending_records:
            self._pump_pending_until_active()
            if not self.task_records and not self.pending_records:
                break
            current = active_order[round_idx % m]
            prev = active_order[(round_idx - 1) % m]
            worker: tuple[threading.Thread, dict[str, Any]] | None = None
            if self.subpools[prev].active_slots > 0:
                worker = self._launch_step_worker(prev)
            if self.subpools[current].active_slots > 0:
                self._forward_subpool(current)
            if worker is not None:
                thread, box = worker
                thread.join()
                if "error" in box:
                    raise box["error"]
                self._add_timing("rust_step_s", float(box.get("elapsed", 0.0)))
                self.stats["pool_steps"] += 1
                self._process_report(prev, box["report"])
            round_idx += 1
            if (
                self.task_records or self.pending_records
            ) and all(s.active_slots <= 0 for s in self.subpools):
                self._pump_pending_until_active()
                if (
                    self.task_records or self.pending_records
                ) and all(s.active_slots <= 0 for s in self.subpools):
                    raise RuntimeError(
                        "closed-loop split pool has unfinished tasks but no active slots"
                    )

    def run_until_done(self) -> list[tuple[tuple[int, int], InflectionReview]]:
        if not self.task_records and not self.pending_records:
            return []
        self._fill_shared_pending()
        self._initial_fill_all()
        if self.task_records or self.pending_records:
            if self.num_subpools == 1:
                self._run_single_subpool_loop(0)
            else:
                active_order = [
                    idx
                    for idx, sub in enumerate(self.subpools)
                    if sub.active_slots > 0 or sub.task_records
                ]
                if not active_order and self.pending_records:
                    self._fill_shared_pending()
                    self._activate_pending_subpools()
                    active_order = [
                        idx
                        for idx, sub in enumerate(self.subpools)
                        if sub.active_slots > 0 or sub.task_records
                    ]
                if not active_order:
                    raise RuntimeError(
                        "closed-loop split pool has tasks but no active subpools"
                    )
                self._run_split_pool_loop(active_order)
        self._write_metrics()
        out = list(self.ready)
        out.sort(key=lambda item: item[0])
        self.ready.clear()
        return out


def _pool_dtype_to_torch(dtype: Any) -> Any:
    import torch

    return {
        np.dtype(np.uint8): torch.uint8,
        np.dtype(np.uint32): torch.uint32,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.float32): torch.float32,
    }[np.dtype(dtype)]


def _alloc_pool_array(
    shape: tuple[int, ...], dtype: Any, *, pin_memory: bool = False
) -> Any:
    if pin_memory:
        import torch

        host = torch.empty(shape, dtype=_pool_dtype_to_torch(dtype), pin_memory=True)
        arr = host.numpy()
        arr.fill(0)
        return arr
    return np.zeros(shape, dtype=dtype)


def _allocate_pool_obs_buffers(
    capacity: int, obs_version: str, *, pin_memory: bool = False
) -> dict[str, Any]:
    version = normalize_obs_version(obs_version)
    g_dim = _global_token_dim(version)
    grp_dim = _group_flat_dim(version)
    cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS
    n_card = POINTER_NUM_CARD_ENTITIES
    n_at = NUM_POINTER_ACTION_TYPES
    entity_seq = POINTER_ENTITY_SEQ_LEN
    spec: tuple[tuple[str, tuple[int, ...], Any], ...] = (
        ("slot_state", (capacity,), np.uint8),
        ("slot_gen", (capacity,), np.uint32),
        ("global", (capacity, g_dim), np.float32),
        ("group", (capacity, grp_dim), np.float32),
        ("cat", (capacity, ENTITY_SLOTS, NUM_CAT_FIELDS), np.int64),
        ("pad", (capacity, TOKEN_SEQ_LEN), np.uint8),
        ("physics", (capacity, PHYSICS_SUMMARY_DIM), np.float32),
        ("at_mask", (capacity, n_at), np.uint8),
        ("entity_mask", (capacity, n_at, entity_seq), np.uint8),
        ("card_active", (capacity, n_card), np.int64),
        ("card_min", (capacity, n_card), np.int64),
        ("card_max", (capacity, n_card), np.int64),
        ("card_allowed", (capacity, n_card), np.int64),
        ("card_forced", (capacity, n_card), np.int64),
        ("play_masks", (capacity, SUBSET_MAX), np.int64),
        ("play_feats", (capacity, SUBSET_MAX, SUBSET_FEAT_DIM), np.float32),
        ("play_counts", (capacity,), np.int64),
        ("disc_masks", (capacity, SUBSET_MAX), np.int64),
        ("disc_feats", (capacity, SUBSET_MAX, SUBSET_FEAT_DIM), np.float32),
        ("disc_counts", (capacity,), np.int64),
    )
    out: dict[str, Any] = {}
    for name, shape, dtype in spec:
        out[name] = _alloc_pool_array(shape, dtype, pin_memory=pin_memory)
    # Dummy legal action type 0 on every row until Rust writes real rows.
    out["at_mask"][:, 0] = 1
    _ = cat_stride
    return out


def _allocate_pool_action_buffers(
    capacity: int, *, pin_memory: bool = False
) -> dict[str, Any]:
    return {
        name: _alloc_pool_array((capacity,), dtype, pin_memory=pin_memory)
        for name, dtype in (
            ("action_types", np.uint8),
            ("entity_slots", np.uint8),
            ("card_masks", np.uint32),
            ("target_masks", np.uint32),
            ("action_gen", np.uint32),
        )
    }


def _pool_obs_args(buffers: dict[str, Any]) -> tuple[Any, ...]:
    return (
        buffers["slot_state"],
        buffers["slot_gen"],
        buffers["global"],
        buffers["group"],
        buffers["cat"],
        buffers["pad"],
        buffers["physics"],
        buffers["at_mask"],
        buffers["entity_mask"],
        buffers["card_active"],
        buffers["card_min"],
        buffers["card_max"],
        buffers["card_allowed"],
        buffers["card_forced"],
        buffers["play_masks"],
        buffers["play_feats"],
        buffers["play_counts"],
        buffers["disc_masks"],
        buffers["disc_feats"],
        buffers["disc_counts"],
    )


def _pool_build_device_inputs(
    buffers: dict[str, Any],
    *,
    version: str,
    capacity: int,
    device: Any,
    physics_skip: bool,
    physics_skip_dim: int,
    non_blocking_h2d: bool,
    copy_stream: Any | None = None,
) -> dict[str, Any]:
    """Build/transfer fixed-shape pool tensors, optionally on a CUDA copy stream."""
    from contextlib import nullcontext

    stream_ctx = (
        torch.cuda.stream(copy_stream)
        if copy_stream is not None
        else nullcontext()
    )
    with stream_ctx:
        g_t = torch.from_numpy(buffers["global"]).to(
            device, non_blocking=non_blocking_h2d
        )
        grp_t = torch.from_numpy(buffers["group"]).to(
            device, non_blocking=non_blocking_h2d
        )
        offsets = _group_flat_offsets(version)
        dims = _group_dims(version)
        split_sizes = [
            offsets[i + 1] - offsets[i] for i in range(len(TOKEN_GROUPS))
        ]
        chunks = torch.split(grp_t, split_sizes, dim=1)
        groups = [
            chunks[i].reshape(
                capacity,
                GROUP_MAX_SLOTS[name],
                dims[name],
            )
            for i, name in enumerate(TOKEN_GROUPS)
        ]
        cat_t = torch.from_numpy(buffers["cat"]).to(
            device, non_blocking=non_blocking_h2d
        )
        pad_t = torch.from_numpy(buffers["pad"].view(np.bool_)).to(
            device, non_blocking=non_blocking_h2d
        )
        ps_t = None
        if physics_skip:
            ps_t = torch.from_numpy(
                buffers["physics"][:, :physics_skip_dim]
            ).to(device, non_blocking=non_blocking_h2d)
        at_mask_t = torch.from_numpy(buffers["at_mask"].view(np.bool_)).to(
            device, non_blocking=non_blocking_h2d
        )
        ent_mask_t = torch.from_numpy(
            buffers["entity_mask"].view(np.bool_)
        ).to(device, non_blocking=non_blocking_h2d)
        card_active_t = torch.from_numpy(buffers["card_active"]).to(
            device, non_blocking=non_blocking_h2d
        )
        card_min_t = torch.from_numpy(buffers["card_min"]).to(
            device, non_blocking=non_blocking_h2d
        )
        card_max_t = torch.from_numpy(buffers["card_max"]).to(
            device, non_blocking=non_blocking_h2d
        )
        card_allowed_t = torch.from_numpy(buffers["card_allowed"]).to(
            device, non_blocking=non_blocking_h2d
        )
        card_forced_t = torch.from_numpy(buffers["card_forced"]).to(
            device, non_blocking=non_blocking_h2d
        )
        play_masks_t = torch.from_numpy(buffers["play_masks"]).to(
            device, non_blocking=non_blocking_h2d
        )
        play_feats_t = torch.from_numpy(buffers["play_feats"]).to(
            device, non_blocking=non_blocking_h2d
        )
        play_counts_t = torch.from_numpy(buffers["play_counts"]).to(
            device, non_blocking=non_blocking_h2d
        )
        disc_masks_t = torch.from_numpy(buffers["disc_masks"]).to(
            device, non_blocking=non_blocking_h2d
        )
        disc_feats_t = torch.from_numpy(buffers["disc_feats"]).to(
            device, non_blocking=non_blocking_h2d
        )
        disc_counts_t = torch.from_numpy(buffers["disc_counts"]).to(
            device, non_blocking=non_blocking_h2d
        )
        if copy_stream is not None:
            h2d_event = torch.cuda.Event()
            h2d_event.record(copy_stream)
    if copy_stream is not None:
        torch.cuda.current_stream().wait_event(h2d_event)
    return {
        "g_t": g_t,
        "groups": groups,
        "cat_t": cat_t,
        "pad_t": pad_t,
        "ps_t": ps_t,
        "at_mask_t": at_mask_t,
        "ent_mask_t": ent_mask_t,
        "card_active_t": card_active_t,
        "card_min_t": card_min_t,
        "card_max_t": card_max_t,
        "card_allowed_t": card_allowed_t,
        "card_forced_t": card_forced_t,
        "play_masks_t": play_masks_t,
        "play_feats_t": play_feats_t,
        "play_counts_t": play_counts_t,
        "disc_masks_t": disc_masks_t,
        "disc_feats_t": disc_feats_t,
        "disc_counts_t": disc_counts_t,
    }


def _pool_forward_decode(
    model: Any,
    buffers: dict[str, Any],
    *,
    device: Any,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    check_finite: bool = True,
    non_blocking_h2d: bool = False,
    copy_stream: Any | None = None,
    timing: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fixed-shape public forward on one preallocated pool buffer set."""

    def _add_timing(key: str, elapsed_s: float) -> None:
        if timing is not None:
            timing[key] = float(timing.get(key, 0.0)) + float(elapsed_s)

    _require_torch_deps()
    from balatro_fsd.training.token_online import sample_pointer_policy

    version = normalize_obs_version(obs_version)
    capacity = int(buffers["global"].shape[0])
    t_h2d = time.perf_counter()
    inputs = _pool_build_device_inputs(
        buffers,
        version=version,
        capacity=capacity,
        device=device,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        non_blocking_h2d=non_blocking_h2d,
        copy_stream=copy_stream,
    )
    g_t = inputs["g_t"]
    groups = inputs["groups"]
    cat_t = inputs["cat_t"]
    pad_t = inputs["pad_t"]
    ps_t = inputs["ps_t"]
    at_mask_t = inputs["at_mask_t"]
    ent_mask_t = inputs["ent_mask_t"]
    card_active_t = inputs["card_active_t"]
    card_min_t = inputs["card_min_t"]
    card_max_t = inputs["card_max_t"]
    card_allowed_t = inputs["card_allowed_t"]
    card_forced_t = inputs["card_forced_t"]
    subset_kwargs = {
        "play_masks": inputs["play_masks_t"],
        "play_feats": inputs["play_feats_t"],
        "play_counts": inputs["play_counts_t"],
        "disc_masks": inputs["disc_masks_t"],
        "disc_feats": inputs["disc_feats_t"],
        "disc_counts": inputs["disc_counts_t"],
    }
    _add_timing("h2d_s", time.perf_counter() - t_h2d)
    with torch.no_grad():
        t_forward = time.perf_counter()
        out = _forward_public_tokens(
            model,
            g_t,
            groups,
            cat_t,
            pad_t,
            physics_summary=ps_t,
            entity_mask=ent_mask_t,
            compute_pointer_entity=True,
            subset_kwargs=subset_kwargs,
        )
        if "p_win_prob" not in out:
            raise RuntimeError(
                "checkpoint lacks calibrated p_win_prob head "
                "(use_p_win_head must be enabled)"
            )
        if check_finite:
            finite_keys: list[str] = []
            finite_flags: list[torch.Tensor] = []
            for key in (
                "policy_logits",
                "p_win_prob",
                "play_subset_logits",
                "disc_subset_logits",
                "pointer_entity_logits",
            ):
                tensor = out.get(key)
                if tensor is not None:
                    finite_keys.append(key)
                    finite_flags.append(torch.isfinite(tensor).all())
            if finite_flags:
                # One D2H sync for all checked outputs instead of one per tensor.
                flags = torch.stack(finite_flags).cpu().tolist()
                for key, ok in zip(finite_keys, flags):
                    if not bool(ok):
                        raise RuntimeError(
                            f"non-finite pooled forward output: {key} (including dummy/padded rows)"
                        )
        _add_timing("forward_s", time.perf_counter() - t_forward)
        t_sample = time.perf_counter()
        ptr = sample_pointer_policy(
            model,
            out,
            action_type_mask=at_mask_t,
            entity_mask=ent_mask_t,
            pad_mask=pad_t,
            card_active=card_active_t,
            card_min=card_min_t,
            card_max=card_max_t,
            card_allowed=card_allowed_t,
            card_forced=card_forced_t,
            action_mode="argmax",
        )
        _add_timing("sample_s", time.perf_counter() - t_sample)
        t_d2h = time.perf_counter()
        actions = np.asarray(
            ptr["action_types"].detach().cpu().numpy(), dtype=np.int64
        )
        slots = np.asarray(
            ptr["entity_slots"].detach().cpu().numpy(), dtype=np.int64
        )
        targets = (
            np.asarray(
                ptr["card_targets"].detach().cpu().numpy(), dtype=np.int64
            )
            & 0xFFFF
        ).astype(np.uint32)
        play_logits = (
            out["play_subset_logits"].detach().float().cpu().numpy()
        )
        disc_logits = (
            out["disc_subset_logits"].detach().float().cpu().numpy()
        )
        p_win = out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
        _add_timing("d2h_s", time.perf_counter() - t_d2h)
    t_decode = time.perf_counter()
    entity_slots = np.where(
        np.isin(actions, POINTER_ENTITY_ACTION_TYPES), slots, 0
    ).astype(np.int64, copy=False)
    card_masks = np.zeros((capacity,), dtype=np.uint32)
    subset_slots = np.arange(SUBSET_MAX, dtype=np.int64)[None, :]
    play_rows = np.flatnonzero(
        (actions == POINTER_PLAY) & (buffers["play_counts"] > 0)
    )
    if play_rows.size:
        counts = np.minimum(buffers["play_counts"][play_rows], SUBSET_MAX)
        valid = subset_slots < counts.astype(np.int64)[:, None]
        masked = np.where(valid, play_logits[play_rows], -np.inf)
        choice = np.argmax(masked, axis=1)
        card_masks[play_rows] = buffers["play_masks"][play_rows, choice]
    disc_rows = np.flatnonzero(
        (actions == POINTER_DISCARD) & (buffers["disc_counts"] > 0)
    )
    if disc_rows.size:
        counts = np.minimum(buffers["disc_counts"][disc_rows], SUBSET_MAX)
        valid = subset_slots < counts.astype(np.int64)[:, None]
        masked = np.where(valid, disc_logits[disc_rows], -np.inf)
        choice = np.argmax(masked, axis=1)
        card_masks[disc_rows] = buffers["disc_masks"][disc_rows, choice]
    _add_timing("decode_s", time.perf_counter() - t_decode)
    return {
        "actions": actions,
        "entity_slots": entity_slots,
        "card_masks": card_masks,
        "target_masks": targets,
        "p_win": np.ascontiguousarray(p_win, dtype=np.float32),
    }


def _balanced_round_robin_by_category(
    events: Sequence[dict[str, Any]], category_order: Sequence[str]
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for event in sorted(events, key=lambda e: e["decision_index"]):
        buckets.setdefault(str(event["category"]), []).append(event)
    ordered_cats = [c for c in category_order if c in buckets]
    ordered_cats.extend(sorted(c for c in buckets if c not in ordered_cats))
    out: list[dict[str, Any]] = []
    layer = 0
    while True:
        progressed = False
        for cat in ordered_cats:
            bucket = buckets[cat]
            if layer < len(bucket):
                out.append(bucket[layer])
                progressed = True
        if not progressed:
            break
        layer += 1
    return out


def _ante_bucket(ante: Any) -> int:
    """Public-state Ante bucket: 1/2/3/4/5+ (5 represents 5 or higher)."""
    try:
        value = int(ante)
    except (TypeError, ValueError):
        value = 1
    return min(5, max(1, value))


def _balanced_round_robin_noncombat_by_ante(
    events: Sequence[dict[str, Any]],
    category_order: Sequence[str],
) -> list[dict[str, Any]]:
    """Ante-stratified round-robin for non-combat categories.

    Buckets are (Ante bucket x category); selection walks both dimensions with
    a deterministic diagonal round-robin so Ante 1 does not monopolize quotas.
    """
    cells: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for event in sorted(events, key=lambda e: int(e["decision_index"])):
        key = (_ante_bucket(event.get("ante", 1)), str(event["category"]))
        cells.setdefault(key, []).append(event)
    if not cells:
        return []
    bucket_keys = sorted({b for b, _ in cells})
    present_cats = {c for _, c in cells}
    cat_keys = [c for c in category_order if c in present_cats]
    cat_keys.extend(sorted(c for c in present_cats if c not in cat_keys))
    positions = {key: 0 for key in cells}
    out: list[dict[str, Any]] = []
    total = sum(len(v) for v in cells.values())
    nb = len(bucket_keys)
    nc = len(cat_keys)
    for step in range(total):
        picked: tuple[int, str] | None = None
        for bo in range(nb):
            bucket = bucket_keys[(step + bo) % nb]
            for co in range(nc):
                cat = cat_keys[(step + co) % nc]
                key = (bucket, cat)
                if positions.get(key, 0) < len(cells.get(key, ())):
                    picked = key
                    break
            if picked is not None:
                break
        if picked is None:
            break
        pos = positions[picked]
        out.append(cells[picked][pos])
        positions[picked] = pos + 1
    return out


def _warn_deprecated_cps_knobs(
    cps_max_per_blind: Any,
    cps_reserved_slots: Any,
    *,
    context: str,
) -> None:
    """Emit one UserWarning when deprecated nonzero CPS quota knobs are used.

    Default/zero values are completely silent. These legacy knobs are no-ops
    under action-agnostic balanced extraction.
    """
    try:
        max_v = int(cps_max_per_blind)
    except (TypeError, ValueError):
        max_v = cps_max_per_blind
    try:
        res_v = int(cps_reserved_slots)
    except (TypeError, ValueError):
        res_v = cps_reserved_slots
    if max_v != 0 or res_v != 0:
        warnings.warn(
            "Deprecated no-op CPS quota/dedup knob(s) supplied "
            f"({context}): cps_max_per_blind={max_v}, "
            f"cps_reserved_slots={res_v}. Action-agnostic balanced extraction "
            "ignores these values (no CPS per-blind dedup or reserved quota "
            "is applied).",
            UserWarning,
            stacklevel=3,
        )


def _select_balanced_seed_events(
    events: Sequence[dict[str, Any]],
    *,
    max_per_seed: int,
    combat_frac: float,
    cps_max_per_blind: int = 0,
    ante_stratified_noncombat: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Per-seed extraction: combat/noncombat balanced quota + action-agnostic RR.

    ``cps_max_per_blind`` is a deprecated no-op legacy parameter retained for
    CLI/API compatibility (default 0 = silent); any nonzero value emits one
    UserWarning per call. No CPS-specific per-blind dedup/quota or category
    priority is applied; all combat categories round-robin uniformly.
    """
    _warn_deprecated_cps_knobs(
        cps_max_per_blind, 0, context="_select_balanced_seed_events"
    )
    ordered = sorted(events, key=lambda e: (int(e["decision_index"])))
    combat_events = [
        e for e in ordered if str(e["category"]) in BALANCED_COMBAT_CATEGORIES
    ]
    noncombat_events = [
        e for e in ordered if str(e["category"]) not in BALANCED_COMBAT_CATEGORIES
    ]
    # Action-agnostic category round-robin over all combat events (including
    # lethal-play-flagged rows, which are telemetry-only, not special-cased).
    combat_order = _balanced_round_robin_by_category(
        combat_events, sorted(BALANCED_COMBAT_CATEGORIES)
    )
    if bool(ante_stratified_noncombat):
        noncombat_order = _balanced_round_robin_noncombat_by_ante(
            noncombat_events, sorted(BALANCED_NONCOMBAT_CATEGORIES)
        )
    else:
        noncombat_order = _balanced_round_robin_by_category(
            noncombat_events, sorted(BALANCED_NONCOMBAT_CATEGORIES)
        )
    max_per_seed = max(1, int(max_per_seed))
    combat_target = max(
        0,
        min(
            max_per_seed,
            int(round(float(max_per_seed) * float(combat_frac))),
        ),
    )
    noncombat_target = max_per_seed - combat_target
    sel_combat = combat_order[:combat_target]
    sel_noncombat = noncombat_order[:noncombat_target]
    remaining_slots = max_per_seed - len(sel_combat) - len(sel_noncombat)
    if remaining_slots > 0:
        extra_combat = combat_order[
            combat_target : combat_target + remaining_slots
        ]
        sel_combat.extend(extra_combat)
        remaining_slots -= len(extra_combat)
    if remaining_slots > 0:
        extra_noncombat = noncombat_order[
            noncombat_target : noncombat_target + remaining_slots
        ]
        sel_noncombat.extend(extra_noncombat)
        remaining_slots -= len(extra_noncombat)
    # Interleave groups so global round-robin preserves per-seed balance.
    selected: list[dict[str, Any]] = []
    ci = 0
    ni = 0
    take_combat = True
    while ci < len(sel_combat) or ni < len(sel_noncombat):
        if take_combat and ci < len(sel_combat):
            selected.append(sel_combat[ci])
            ci += 1
        elif ni < len(sel_noncombat):
            selected.append(sel_noncombat[ni])
            ni += 1
        elif ci < len(sel_combat):
            selected.append(sel_combat[ci])
            ci += 1
        take_combat = not take_combat
    stats = {
        "triggers": int(len(ordered)),
        # Legacy report key: no dedup stage exists, so count is unchanged.
        "after_dedup": int(len(ordered)),
        "cps_lethal_events": int(
            sum(
                1
                for e in ordered
                if str(e["category"]) == CATEGORY_COMBAT_PANIC_SELL
                and bool(e.get("lethal_play_available", False))
            )
        ),
        "selected": int(len(selected)),
        "selected_combat": int(
            sum(1 for e in selected if str(e["category"]) in BALANCED_COMBAT_CATEGORIES)
        ),
        "selected_noncombat": int(
            sum(
                1
                for e in selected
                if str(e["category"]) not in BALANCED_COMBAT_CATEGORIES
            )
        ),
        "selected_noncombat_ante_buckets": {
            str(b): int(
                sum(
                    1
                    for e in selected
                    if str(e["category"]) not in BALANCED_COMBAT_CATEGORIES
                    and _ante_bucket(e.get("ante", 1)) == b
                )
            )
            for b in NONCOMBAT_ANTE_BUCKETS
        },
    }
    return selected, stats


def _select_balanced_global_events(
    per_seed: Mapping[int, dict[str, Any]],
    *,
    max_inflections: int,
    cps_reserved_slots: int = 0,
    ante_stratified_noncombat: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Global round-robin seed coverage (strictly action-agnostic).

    ``cps_reserved_slots`` is a deprecated no-op legacy parameter retained for
    CLI/API compatibility (default 0 = silent); any nonzero value emits one
    UserWarning per call. No CPS-specific reserved quota, crisis branch, or
    per-blind dedup is applied; telemetry reports requested/selected quota as
    0 while ``cps_selected`` counts actual selected combat_panic_sell rows
    under general category/seed round-robin.
    """
    _warn_deprecated_cps_knobs(
        0, cps_reserved_slots, context="_select_balanced_global_events"
    )
    seed_indices = sorted(int(si) for si in per_seed)
    max_inflections = max(1, int(max_inflections))
    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[int, int]] = set()
    remaining = max_inflections - len(selected)
    remaining_order: list[tuple[int, list[dict[str, Any]]]] = []
    for si in seed_indices:
        evs = [
            e
            for e in per_seed[si]["events"]
            if (si, int(e["decision_index"])) not in selected_keys
        ]
        if not evs:
            continue
        if bool(ante_stratified_noncombat):
            combat_evs = [
                e
                for e in evs
                if str(e["category"]) in BALANCED_COMBAT_CATEGORIES
            ]
            noncombat_evs = [
                e
                for e in evs
                if str(e["category"]) not in BALANCED_COMBAT_CATEGORIES
            ]
            if noncombat_evs:
                rot = int(si) % len(noncombat_evs)
                noncombat_evs = (
                    noncombat_evs[rot:] + noncombat_evs[:rot]
                )
            if noncombat_evs and combat_evs:
                interleaved: list[dict[str, Any]] = []
                ci = 0
                ni = 0
                take_combat = True
                while ci < len(combat_evs) or ni < len(noncombat_evs):
                    if take_combat and ci < len(combat_evs):
                        interleaved.append(combat_evs[ci])
                        ci += 1
                    elif ni < len(noncombat_evs):
                        interleaved.append(noncombat_evs[ni])
                        ni += 1
                    elif ci < len(combat_evs):
                        interleaved.append(combat_evs[ci])
                        ci += 1
                    take_combat = not take_combat
                evs = interleaved
            elif noncombat_evs:
                evs = noncombat_evs
        remaining_order.append((si, evs))
    layer = 0
    while remaining > 0:
        progressed = False
        for si, evs in remaining_order:
            if remaining <= 0:
                break
            if layer < len(evs):
                event = evs[layer]
                key = (si, int(event["decision_index"]))
                if key not in selected_keys:
                    selected.append(event)
                    selected_keys.add(key)
                    remaining -= 1
                progressed = True
        if not progressed:
            break
        layer += 1
    selected_sorted = sorted(
        selected,
        key=lambda e: (int(e["seed_index"]), int(e["decision_index"])),
    )
    by_cat: dict[str, int] = {}
    for event in selected_sorted:
        cat = str(event["category"])
        by_cat[cat] = by_cat.get(cat, 0) + 1
    decision_indices = sorted(int(e["decision_index"]) for e in selected_sorted)
    if decision_indices:
        mid = len(decision_indices) // 2
        med = (
            float(decision_indices[mid])
            if len(decision_indices) % 2
            else 0.5
            * (
                float(decision_indices[mid - 1])
                + float(decision_indices[mid])
            )
        )
        max_dec = float(decision_indices[-1])
    else:
        med = 0.0
        max_dec = 0.0
    covered = len({int(e["seed_index"]) for e in selected_sorted})
    cps_selected = int(by_cat.get(CATEGORY_COMBAT_PANIC_SELL, 0))
    stats = {
        "lost_seeds_total": int(len(seed_indices)),
        "seeds_with_selected": int(covered),
        "covered_seed_pct": round(
            100.0 * float(covered) / float(max(1, len(seed_indices))), 4
        ),
        "selected_rows": int(len(selected_sorted)),
        "selected_by_category": dict(sorted(by_cat.items())),
        "selected_decision_index_median": med,
        "selected_decision_index_max": max_dec,
        # Deprecated quota keys retained for report/schema compatibility.
        # Quota is removed: both requested and selected are truthfully 0.
        "cps_reserved_slots_requested": 0,
        "cps_reserved_selected": 0,
        "cps_selected": int(cps_selected),
        "cps_lethal_selected": int(
            sum(
                1
                for e in selected_sorted
                if str(e["category"]) == CATEGORY_COMBAT_PANIC_SELL
                and bool(e.get("lethal_play_available", False))
            )
        ),
        "selected_noncombat_ante_buckets": {
            str(b): int(
                sum(
                    1
                    for e in selected_sorted
                    if str(e["category"]) not in BALANCED_COMBAT_CATEGORIES
                    and _ante_bucket(e.get("ante", 1)) == b
                )
            )
            for b in NONCOMBAT_ANTE_BUCKETS
        },
    }
    return selected_sorted, stats


def _collect_balanced_events_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    ordered: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Pass 1: replay all lost seeds and select per-seed balanced events."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    replay_slots = max(1, min(int(cfg.replay_slots), len(ordered)))
    per_seed: dict[int, dict[str, Any]] = {}
    agg = {
        "triggers": 0,
        "after_dedup": 0,
        "cps_lethal_events": 0,
        "per_seed_selected": 0,
    }
    t_pass = time.perf_counter()
    for chunk_start in range(0, len(ordered), replay_slots):
        chunk = ordered[chunk_start : chunk_start + replay_slots]
        chunk_specs: list[tuple[str, int]] = []
        for row in chunk:
            seed = validate_exit_train_seed(
                str(row.get("seed", "")), max_index=int(cfg.exit_seed_max_index)
            )
            seed_index = int(seed[len(EXIT_TRAIN_PREFIX) :])
            chunk_specs.append((seed, seed_index))
        hard_seeds = [seed for seed, _ in chunk_specs]
        seed_to_index = {seed: idx for seed, idx in chunk_specs}
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(idx for _, idx in chunk_specs),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {"decision_index": 0, "prev_pwin": None, "events": []}
            for seed in hard_seeds
        }
        while not arena.is_done:
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(
                    f"balanced replay active seed mismatch: {len(active)} != {k}"
                )
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError(f"balanced replay token batch mismatch {kt} != {k}")
            if int(arena.write_physics_summary_into(buffers["physics"][:k])) != k:
                raise RuntimeError("balanced replay physics batch mismatch")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError("balanced replay subset batch mismatch")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError("balanced replay pointer mask batch mismatch")
            _out_batch, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                pwin = float(decoded["p_win_prob"][row])
                at = int(decoded["actions"][row])
                slot = (
                    int(decoded["entity_slots"][row])
                    if at in POINTER_ENTITY_ACTION_TYPES
                    else 0
                )
                orig_action = PointerAction(
                    action_type=at,
                    entity_slot=slot,
                    card_mask=int(decoded["card_masks"][row]),
                    target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
                )
                step_at[row] = np.uint8(at)
                step_slot[row] = np.uint8(slot)
                step_cm[row] = np.uint32(orig_action.card_mask)
                step_tm[row] = np.uint32(orig_action.target_mask)
                decision_index = int(st["decision_index"])
                public_obs = _make_public_obs_view_from_buffers(
                    buffers, row, obs_version
                )
                meta_global = decode_global_features(public_obs.global_obs)
                phase_idx = int(meta_global["phase_idx"])
                phase = str(meta_global["phase"])
                view = DecisionView(
                    seed_id=seed_id,
                    stake=int(cfg.stake),
                    decision_index=decision_index,
                    phase_idx=phase_idx,
                    phase=phase,
                    orig_action=orig_action,
                    p_win_prob=pwin,
                    prev_p_win_prob=st["prev_pwin"],
                    public_obs=public_obs,
                )
                classification = detect_inflection(
                    view,
                    categories=cfg.categories,
                    decoded_meta=meta_global,
                )
                winnable_ok = _passes_min_orig_pwin(
                    pwin,
                    st["prev_pwin"],
                    classification.category
                    if classification is not None
                    else None,
                    min_orig_pwin=float(cfg.min_orig_pwin),
                    exempt_panic_sell_min_pwin=bool(
                        cfg.exempt_panic_sell_min_pwin
                    ),
                )
                if (
                    classification is not None
                    and winnable_ok
                    and (
                        cfg.categories is None
                        or classification.category in cfg.categories
                    )
                ):
                    cls_meta = classification.meta
                    st["events"].append(
                        {
                            "seed_id": seed_id,
                            "seed_index": int(seed_to_index[seed_id]),
                            "decision_index": int(decision_index),
                            "category": str(classification.category),
                            "lethal_play_available": bool(
                                cls_meta.get("lethal_play_available", False)
                            ),
                            "ante": int(cls_meta.get("ante", 0)),
                            "round": int(cls_meta.get("round", 0)),
                            "is_boss": bool(cls_meta.get("is_boss", False)),
                            "boss_key": cls_meta.get("active_boss_key"),
                        }
                    )
                st["prev_pwin"] = pwin
                st["decision_index"] = decision_index + 1
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        for seed_id, seed_index in chunk_specs:
            selected_events, stats = _select_balanced_seed_events(
                states[seed_id]["events"],
                max_per_seed=int(cfg.max_inflections_per_seed),
                combat_frac=float(cfg.balanced_combat_frac),
                # ReviewConfig.__post_init__ already warned once for any
                # deprecated nonzero knob; pass 0 to avoid per-seed spam.
                cps_max_per_blind=0,
                ante_stratified_noncombat=bool(
                    cfg.ante_stratified_noncombat
                ),
            )
            agg["triggers"] += stats["triggers"]
            agg["after_dedup"] += stats["after_dedup"]
            agg["cps_lethal_events"] += stats["cps_lethal_events"]
            agg["per_seed_selected"] += stats["selected"]
            per_seed[int(seed_index)] = {
                "seed_id": seed_id,
                "events": selected_events,
            }
    if timing is not None:
        timing["replay_extract_s"] = float(timing.get("replay_extract_s", 0.0)) + (
            time.perf_counter() - t_pass
        )
    return per_seed, agg


def _replay_balanced_selected_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    selected_events: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
    review_stats_out: dict[str, Any] | None = None,
) -> list[InflectionReview]:
    """Pass 2: replay selected seeds and evaluate balanced-selected tasks."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    if not selected_events:
        return []
    seed_map: dict[int, dict[str, Any]] = {}
    for event in selected_events:
        si = int(event["seed_index"])
        entry = seed_map.setdefault(
            si,
            {
                "seed_id": str(event["seed_id"]),
                "events": [],
            },
        )
        entry["events"].append(event)
    for entry in seed_map.values():
        entry["events"].sort(key=lambda e: int(e["decision_index"]))
        for ordinal, event in enumerate(entry["events"]):
            event["inflection_ordinal"] = int(ordinal)
    ordered_specs = [
        (seed_map[si]["seed_id"], int(si), seed_map[si]["events"])
        for si in sorted(seed_map)
    ]
    replay_slots = max(1, min(int(cfg.replay_slots), len(ordered_specs)))
    backend = PooledClosedLoopBackend(
        model=model,
        device=device,
        cfg=cfg,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        timing=timing,
        metrics=metrics,
    )
    review_entries: list[tuple[tuple[int, int], InflectionReview]] = []
    built_tasks = 0
    t_pass = time.perf_counter()
    for chunk_start in range(0, len(ordered_specs), replay_slots):
        chunk = ordered_specs[chunk_start : chunk_start + replay_slots]
        hard_seeds = [spec[0] for spec in chunk]
        seed_to_index = {spec[0]: spec[1] for spec in chunk}
        event_maps = {
            spec[0]: {
                int(e["decision_index"]): e for e in spec[2]
            }
            for spec in chunk
        }
        remaining_events = {spec[0]: len(spec[2]) for spec in chunk}
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(spec[1] for spec in chunk),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {"decision_index": 0, "prev_pwin": None}
            for seed in hard_seeds
        }
        chunk_tasks: list[dict[str, Any]] = []
        while not arena.is_done:
            if all(count <= 0 for count in remaining_events.values()):
                break
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(
                    f"balanced task replay active seed mismatch: {len(active)} != {k}"
                )
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError("balanced task token batch mismatch")
            if int(arena.write_physics_summary_into(buffers["physics"][:k])) != k:
                raise RuntimeError("balanced task physics batch mismatch")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError("balanced task subset batch mismatch")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError("balanced task pointer mask batch mismatch")
            out_batch, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                pwin = float(decoded["p_win_prob"][row])
                at = int(decoded["actions"][row])
                slot = (
                    int(decoded["entity_slots"][row])
                    if at in POINTER_ENTITY_ACTION_TYPES
                    else 0
                )
                orig_action = PointerAction(
                    action_type=at,
                    entity_slot=slot,
                    card_mask=int(decoded["card_masks"][row]),
                    target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
                )
                step_at[row] = np.uint8(at)
                step_slot[row] = np.uint8(slot)
                step_cm[row] = np.uint32(orig_action.card_mask)
                step_tm[row] = np.uint32(orig_action.target_mask)
                decision_index = int(st["decision_index"])
                selected_event = event_maps[seed_id].get(int(decision_index))
                if selected_event is not None and remaining_events[seed_id] > 0:
                    public_obs = _make_public_obs_view_from_buffers(
                        buffers, row, obs_version
                    )
                    meta_global = decode_global_features(public_obs.global_obs)
                    phase_idx = int(meta_global["phase_idx"])
                    phase = str(meta_global["phase"])
                    view = DecisionView(
                        seed_id=seed_id,
                        stake=int(cfg.stake),
                        decision_index=decision_index,
                        phase_idx=phase_idx,
                        phase=phase,
                        orig_action=orig_action,
                        p_win_prob=pwin,
                        prev_p_win_prob=st["prev_pwin"],
                        public_obs=public_obs,
                    )
                    classification = detect_inflection(
                        view,
                        categories=cfg.categories,
                        decoded_meta=meta_global,
                    )
                    if (
                        classification is not None
                        and classification.category
                        == str(selected_event["category"])
                    ):
                        card_target_lookup, orig_card_logp = (
                            _card_target_candidates_for_row(
                                model,
                                out_batch,
                                buffers,
                                row,
                                public_obs,
                                orig_action,
                                device=device,
                            )
                        )
                        candidates = _build_review_candidates_for_row(
                            public_obs,
                            orig_action,
                            decoded,
                            row,
                            phase_idx=phase_idx,
                            phase=phase,
                            cfg=cfg,
                            category=str(classification.category),
                            card_target_lookup=card_target_lookup,
                            orig_card_logp=orig_card_logp,
                        )
                        if candidates:
                            mode_str, eff_steps = _select_rollout_mode_and_steps(
                                phase_idx, candidates, cfg
                            )
                            digest = public_obs_digest(public_obs)
                            is_pos = bool(
                                selected_event.get("positive_mining", False)
                                or classification.meta.get("positive_mining", False)
                            )
                            repeat_k = (
                                int(cfg.positive_repeat_k)
                                if is_pos and int(cfg.positive_repeat_k) > 0
                                else 0
                            )
                            total_k = int(cfg.rollouts_k) + repeat_k
                            schedule = build_paired_rollout_seed_schedule(
                                digest,
                                len(candidates),
                                total_k,
                            )
                            validate_paired_rollout_seeds(
                                seed_id, schedule, forbidden_seeds=(digest,)
                            )
                            seed_index = int(seed_to_index[seed_id])
                            native_tasks = _build_paired_native_tasks(
                                arena,
                                row,
                                mode_str,
                                candidates,
                                worlds_per_candidate=total_k,
                                horizon_play_actions=int(cfg.horizon_play_actions),
                                horizon_steps=int(eff_steps),
                                budget_ms=float(cfg.budget_ms),
                                seed_index=seed_index,
                                decision_index=decision_index,
                                inflection_ordinal=int(
                                    selected_event.get("inflection_ordinal", 0)
                                ),
                            )
                            view.public_obs = _make_public_obs_from_buffers(
                                buffers, row, obs_version
                            )
                            chunk_tasks.append(
                                {
                                    "native_tasks": native_tasks,
                                    "repeat_k": int(repeat_k),
                                    "order_key": (seed_index, decision_index),
                                    "view": view,
                                    "candidates": tuple(candidates),
                                    "classification": classification,
                                    "schedule": schedule,
                                }
                            )
                            built_tasks += 1
                    remaining_events[seed_id] = max(
                        0, int(remaining_events[seed_id]) - 1
                    )
                st["prev_pwin"] = pwin
                st["decision_index"] = decision_index + 1
            if all(count <= 0 for count in remaining_events.values()):
                break
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        if chunk_tasks:
            chunk_tasks.sort(key=lambda task: task["order_key"])
            for task in chunk_tasks:
                backend.enqueue_record(task)
            t_pool = time.perf_counter()
            finished = backend.run_until_done()
            if timing is not None:
                timing["pool_driver_s"] = float(
                    timing.get("pool_driver_s", 0.0)
                ) + (time.perf_counter() - t_pool)
            review_entries.extend(finished)
    if timing is not None:
        timing["replay_extract_s"] = float(timing.get("replay_extract_s", 0.0)) + (
            time.perf_counter() - t_pass
        )
    if review_stats_out is not None:
        review_stats_out["built_tasks"] = int(built_tasks)
        review_stats_out["analyzed_reviews"] = int(len(review_entries))
    review_entries.sort(key=lambda item: item[0])
    return [review for _key, review in review_entries]


def _replay_lost_seeds_balanced_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    lost_rows: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
    review_stats_out: dict[str, Any] | None = None,
) -> list[InflectionReview]:
    ordered = sorted(
        lost_rows,
        key=lambda row: int(str(row.get("seed", "")).split("_")[-1]),
    )
    if not ordered:
        return []
    per_seed, pass1_stats = _collect_balanced_events_pooled(
        model=model,
        cfg=cfg,
        ordered=ordered,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
        timing=timing,
    )
    selected, global_stats = _select_balanced_global_events(
        per_seed,
        max_inflections=int(cfg.max_inflections),
        # ReviewConfig.__post_init__ already warned once for any deprecated
        # nonzero knob; pass 0 to avoid per-seed spam.
        cps_reserved_slots=0,
        ante_stratified_noncombat=bool(cfg.ante_stratified_noncombat),
    )
    if review_stats_out is not None:
        review_stats_out.update(pass1_stats)
        review_stats_out.update(global_stats)
    reviews = _replay_balanced_selected_pooled(
        model=model,
        cfg=cfg,
        selected_events=selected,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
        timing=timing,
        metrics=metrics,
        review_stats_out=review_stats_out,
    )
    return reviews


def _replay_lost_seeds_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    lost_rows: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
    review_stats_out: dict[str, Any] | None = None,
) -> list[InflectionReview]:
    """Batched lost-seed replay -> pool tasks -> continuous rollouts."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    if not lost_rows:
        return []
    if bool(cfg.balanced_extraction):
        return _replay_lost_seeds_balanced_pooled(
            model=model,
            cfg=cfg,
            lost_rows=lost_rows,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
            device=device,
            timing=timing,
            metrics=metrics,
            review_stats_out=review_stats_out,
        )
    ordered = sorted(
        lost_rows,
        key=lambda row: int(str(row.get("seed", "")).split("_")[-1]),
    )
    replay_slots = max(1, min(int(cfg.replay_slots), len(ordered)))
    remaining_budget = int(cfg.max_inflections)
    reviews: list[InflectionReview] = []
    backend = PooledClosedLoopBackend(
        model=model,
        device=device,
        cfg=cfg,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        timing=timing,
        metrics=metrics,
    )
    for chunk_start in range(0, len(ordered), replay_slots):
        if remaining_budget <= 0:
            break
        chunk = ordered[chunk_start : chunk_start + replay_slots]
        chunk_specs: list[tuple[str, int]] = []
        for row in chunk:
            seed = validate_exit_train_seed(
                str(row.get("seed", "")), max_index=int(cfg.exit_seed_max_index)
            )
            seed_index = int(seed[len(EXIT_TRAIN_PREFIX) :])
            chunk_specs.append((seed, seed_index))
        hard_seeds = [seed for seed, _ in chunk_specs]
        seed_to_index = {seed: idx for seed, idx in chunk_specs}
        t_extract = time.perf_counter()
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(idx for _, idx in chunk_specs),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {
                "decision_index": 0,
                "prev_pwin": None,
                "enqueued": 0,
            }
            for seed in hard_seeds
        }
        # Keep only the K smallest (seed_index, decision_index) candidate tasks.
        # Rows already worse than the current heap worst can never be selected, so
        # skip their public snapshot/classification/candidate work entirely.
        candidate_heap: list[tuple[int, int, int, dict[str, Any]]] = []
        heap_counter = 0
        while not arena.is_done:
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(
                    f"batched replay active seed mismatch: {len(active)} != {k}"
                )
            for seed_id in active:
                validate_exit_train_seed(
                    seed_id, max_index=int(cfg.exit_seed_max_index)
                )
                if seed_id not in states:
                    raise RuntimeError(
                        f"batched replay returned unexpected seed {seed_id!r}"
                    )
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError(f"token batch mismatch {kt} != {k}")
            kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
            if kps != k:
                raise RuntimeError(f"physics summary mismatch {kps} != {k}")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError(f"subset batch mismatch {ks} != {k}")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError(f"pointer mask mismatch {kp} != {k}")
            out_batch, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                pwin = float(decoded["p_win_prob"][row])
                at = int(decoded["actions"][row])
                slot = (
                    int(decoded["entity_slots"][row])
                    if at in POINTER_ENTITY_ACTION_TYPES
                    else 0
                )
                orig_action = PointerAction(
                    action_type=at,
                    entity_slot=slot,
                    card_mask=int(decoded["card_masks"][row]),
                    target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
                )
                step_at[row] = np.uint8(at)
                step_slot[row] = np.uint8(slot)
                step_cm[row] = np.uint32(orig_action.card_mask)
                step_tm[row] = np.uint32(orig_action.target_mask)
                decision_index = int(st["decision_index"])
                seed_index = int(seed_to_index[seed_id])
                order_key = (seed_index, decision_index)
                skip_inflection = (
                    len(candidate_heap) >= remaining_budget
                    and order_key
                    >= (-candidate_heap[0][0], -candidate_heap[0][1])
                )
                if not skip_inflection:
                    public_obs = _make_public_obs_view_from_buffers(
                        buffers, row, obs_version
                    )
                    meta_global = decode_global_features(public_obs.global_obs)
                    phase_idx = int(meta_global["phase_idx"])
                    phase = str(meta_global["phase"])
                    view = DecisionView(
                        seed_id=seed_id,
                        stake=int(cfg.stake),
                        decision_index=decision_index,
                        phase_idx=phase_idx,
                        phase=phase,
                        orig_action=orig_action,
                        p_win_prob=pwin,
                        prev_p_win_prob=st["prev_pwin"],
                        public_obs=public_obs,
                    )
                    classification = detect_inflection(
                        view,
                        categories=cfg.categories,
                        decoded_meta=meta_global,
                    )
                    winnable_ok = _passes_min_orig_pwin(
                        pwin,
                        st["prev_pwin"],
                        classification.category
                        if classification is not None
                        else None,
                        min_orig_pwin=float(cfg.min_orig_pwin),
                        exempt_panic_sell_min_pwin=bool(
                            cfg.exempt_panic_sell_min_pwin
                        ),
                    )
                    if (
                        classification is not None
                        and winnable_ok
                        and (
                            cfg.categories is None
                            or classification.category in cfg.categories
                        )
                        and int(st["enqueued"])
                        < int(cfg.max_inflections_per_seed)
                    ):
                        card_target_lookup, orig_card_logp = (
                            _card_target_candidates_for_row(
                                model,
                                out_batch,
                                buffers,
                                row,
                                public_obs,
                                orig_action,
                                device=device,
                            )
                        )
                        candidates = _build_review_candidates_for_row(
                            public_obs,
                            orig_action,
                            decoded,
                            row,
                            phase_idx=phase_idx,
                            phase=phase,
                            cfg=cfg,
                            category=str(classification.category),
                            card_target_lookup=card_target_lookup,
                            orig_card_logp=orig_card_logp,
                        )
                        if candidates:
                            mode_str, eff_steps = _select_rollout_mode_and_steps(
                                phase_idx, candidates, cfg
                            )
                            digest = public_obs_digest(public_obs)
                            is_pos = bool(
                                classification.meta.get("positive_mining", False)
                            )
                            repeat_k = (
                                int(cfg.positive_repeat_k)
                                if is_pos and int(cfg.positive_repeat_k) > 0
                                else 0
                            )
                            total_k = int(cfg.rollouts_k) + repeat_k
                            schedule = build_paired_rollout_seed_schedule(
                                digest,
                                len(candidates),
                                total_k,
                            )
                            validate_paired_rollout_seeds(
                                seed_id, schedule, forbidden_seeds=(digest,)
                            )
                            native_tasks = _build_paired_native_tasks(
                                arena,
                                row,
                                mode_str,
                                candidates,
                                worlds_per_candidate=total_k,
                                horizon_play_actions=int(cfg.horizon_play_actions),
                                horizon_steps=int(eff_steps),
                                budget_ms=float(cfg.budget_ms),
                                seed_index=seed_index,
                                decision_index=decision_index,
                                inflection_ordinal=int(st["enqueued"]),
                            )
                            # Retain an owned public snapshot only for triggered inflections;
                            # buffers are reused on the next replay step.
                            view.public_obs = _make_public_obs_from_buffers(
                                buffers, row, obs_version
                            )
                            task = {
                                "native_tasks": native_tasks,
                                "repeat_k": int(repeat_k),
                                "order_key": order_key,
                                "view": view,
                                "candidates": tuple(candidates),
                                "classification": classification,
                                "schedule": schedule,
                            }
                            heapq.heappush(
                                candidate_heap,
                                (-seed_index, -decision_index, heap_counter, task),
                            )
                            heap_counter += 1
                            if len(candidate_heap) > remaining_budget:
                                heapq.heappop(candidate_heap)
                            st["enqueued"] = int(st["enqueued"]) + 1
                st["prev_pwin"] = pwin
                st["decision_index"] = decision_index + 1
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        selected = [entry[3] for entry in candidate_heap]
        selected.sort(key=lambda task: task["order_key"])
        if timing is not None:
            timing["replay_extract_s"] = float(
                timing.get("replay_extract_s", 0.0)
            ) + (time.perf_counter() - t_extract)
        remaining_budget -= len(selected)
        if not selected:
            continue
        for task in selected:
            backend.enqueue_record(task)
        t_pool = time.perf_counter()
        finished = backend.run_until_done()
        if timing is not None:
            timing["pool_driver_s"] = float(
                timing.get("pool_driver_s", 0.0)
            ) + (time.perf_counter() - t_pool)
        for _order_key, review in finished:
            reviews.append(review)
    return reviews


def _collect_winning_positive_events_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    won_rows: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Phase 1: replay winning EXIT_TRAIN seeds and extract public phi pivots."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    ordered = sorted(
        won_rows,
        key=lambda row: int(str(row.get("seed", "")).split("_")[-1]),
    )
    stats: dict[str, Any] = {
        "winning_seeds_total": int(len(ordered)),
        "replayed_seeds": 0,
        "shop_visits_ante_2_5": 0,
        "pivot_window_events": 0,
    }
    if not ordered:
        return [], stats
    replay_slots = max(1, min(int(cfg.replay_slots), len(ordered)))
    events: list[dict[str, Any]] = []
    t_pass = time.perf_counter()
    for chunk_start in range(0, len(ordered), replay_slots):
        chunk = ordered[chunk_start : chunk_start + replay_slots]
        chunk_specs: list[tuple[str, int]] = []
        for row in chunk:
            seed = validate_exit_train_seed(
                str(row.get("seed", "")), max_index=int(cfg.exit_seed_max_index)
            )
            if not bool(row.get("won", False)):
                raise RuntimeError(
                    f"positive mining refused non-winning seed {seed!r}"
                )
            seed_index = int(seed[len(EXIT_TRAIN_PREFIX) :])
            chunk_specs.append((seed, seed_index))
        hard_seeds = [seed for seed, _ in chunk_specs]
        seed_to_index = {seed: idx for seed, idx in chunk_specs}
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(idx for _, idx in chunk_specs),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {
                "decision_index": 0,
                "in_shop": False,
                "shop_entries": [],
            }
            for seed in hard_seeds
        }
        while not arena.is_done:
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError("positive replay active seed mismatch")
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError("positive replay token batch mismatch")
            if int(arena.write_physics_summary_into(buffers["physics"][:k])) != k:
                raise RuntimeError("positive replay physics batch mismatch")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError("positive replay subset batch mismatch")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError("positive replay pointer mask batch mismatch")
            _out, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                decision_index = int(st["decision_index"])
                public_view = _make_public_obs_view_from_buffers(
                    buffers, row, obs_version
                )
                meta_global = decode_global_features(public_view.global_obs)
                phase_idx = int(meta_global["phase_idx"])
                phase = str(meta_global["phase"])
                phi = decode_public_joker_phi(public_view)
                at = int(decoded["actions"][row])
                slot = (
                    int(decoded["entity_slots"][row])
                    if at in POINTER_ENTITY_ACTION_TYPES
                    else 0
                )
                orig_action_entry = PointerAction(
                    action_type=at,
                    entity_slot=slot,
                    card_mask=int(decoded["card_masks"][row]),
                    target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
                )
                if phase_idx == 3:
                    if not bool(st["in_shop"]):
                        st["in_shop"] = True
                        if (
                            int(cfg.positive_ante_min)
                            <= int(phi["ante"])
                            <= int(cfg.positive_ante_max)
                        ):
                            st["shop_entries"].append(
                                {
                                    "seed_id": seed_id,
                                    "seed_index": int(seed_to_index[seed_id]),
                                    "decision_index": int(decision_index),
                                    "phase": phase,
                                    "phase_idx": int(phase_idx),
                                    "ante": int(phi["ante"]),
                                    "orig_action": orig_action_entry,
                                    "phi": {
                                        "phi_x": float(phi["phi_x"]),
                                        "phi_s": float(phi["phi_s"]),
                                        "phi_e": float(phi["phi_e"]),
                                    },
                                    "public_obs": _make_public_obs_from_buffers(
                                        buffers, row, obs_version
                                    ),
                                }
                            )
                else:
                    st["in_shop"] = False
                step_at[row] = np.uint8(at)
                step_slot[row] = np.uint8(slot)
                step_cm[row] = np.uint32(int(decoded["card_masks"][row]))
                step_tm[row] = np.uint32(int(decoded["target_masks"][row]) & 0xFFFF)
                st["decision_index"] = decision_index + 1
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        for seed_id, _seed_index in chunk_specs:
            st = states[seed_id]
            stats["replayed_seeds"] += 1
            entries = list(st["shop_entries"])
            stats["shop_visits_ante_2_5"] += len(entries)
            for i, entry in enumerate(entries):
                nxt = None
                for cand in entries[i + 1 :]:
                    gap = int(cand["decision_index"]) - int(entry["decision_index"])
                    if 0 < gap <= int(cfg.positive_window_decisions):
                        nxt = cand
                        break
                    if gap > int(cfg.positive_window_decisions):
                        break
                if nxt is None:
                    continue
                piv = positive_pivot_tags(
                    entry["phi"],
                    nxt["phi"],
                    delta_phi_x=float(cfg.positive_delta_phi_x),
                    delta_phi_s=float(cfg.positive_delta_phi_s),
                    delta_phi_e=float(cfg.positive_delta_phi_e),
                )
                events.append(
                    {
                        "seed_id": entry["seed_id"],
                        "seed_index": int(entry["seed_index"]),
                        "decision_index": int(entry["decision_index"]),
                        "phase": entry["phase"],
                        "ante": int(entry["ante"]),
                        "phi_start": dict(entry["phi"]),
                        "phi_end": dict(nxt["phi"]),
                        "tags": list(piv["tags"]),
                        "stratum": str(piv["stratum"]),
                        "delta_phi_x": float(piv["delta_phi_x"]),
                        "delta_phi_s": float(piv["delta_phi_s"]),
                        "delta_phi_e": float(piv["delta_phi_e"]),
                        "window_decisions": int(
                            int(nxt["decision_index"]) - int(entry["decision_index"])
                        ),
                        "public_obs": entry["public_obs"],
                        "orig_action": entry["orig_action"],
                        "public_obs_digest": public_obs_digest(entry["public_obs"]),
                        "simhash": _simhash64(entry["public_obs"]),
                    }
                )
                stats["pivot_window_events"] += 1
    if timing is not None:
        timing["positive_extract_s"] = float(timing.get("positive_extract_s", 0.0)) + (
            time.perf_counter() - t_pass
        )
    events, dedup_stats = dedup_positive_events(
        events, near_dup_jaccard=float(cfg.positive_near_dup_jaccard)
    )
    stats["dedup"] = dedup_stats
    return events, stats


def _evaluate_positive_selected_pooled(
    *,
    model: Any,
    cfg: ReviewConfig,
    selected_events: Sequence[dict[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
) -> tuple[list[InflectionReview], dict[str, Any]]:
    """Phase 2: replay winning seeds at selected pivots and run paired gate."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    stats: dict[str, Any] = {
        "selected_events": int(len(selected_events)),
        "evaluated_reviews": 0,
        "accepted_positive": 0,
        "discarded_positive": 0,
    }
    if not selected_events:
        return [], stats
    seed_map: dict[int, dict[str, Any]] = {}
    for ev in selected_events:
        si = int(ev["seed_index"])
        entry = seed_map.setdefault(
            si, {"seed_id": str(ev["seed_id"]), "events": {}}
        )
        entry["events"][int(ev["decision_index"])] = ev
    ordered_specs = [
        (seed_map[si]["seed_id"], int(si), seed_map[si]["events"])
        for si in sorted(seed_map)
    ]
    replay_slots = max(1, min(int(cfg.replay_slots), len(ordered_specs)))
    backend = PooledClosedLoopBackend(
        model=model,
        device=device,
        cfg=cfg,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        timing=timing,
        metrics=metrics,
    )
    review_entries: list[tuple[tuple[int, int], InflectionReview]] = []
    t_pass = time.perf_counter()
    for chunk_start in range(0, len(ordered_specs), replay_slots):
        chunk = ordered_specs[chunk_start : chunk_start + replay_slots]
        hard_seeds = [spec[0] for spec in chunk]
        seed_to_index = {spec[0]: spec[1] for spec in chunk}
        event_maps = {spec[0]: spec[2] for spec in chunk}
        remaining = {spec[0]: len(spec[2]) for spec in chunk}
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(spec[1] for spec in chunk),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {seed: {"decision_index": 0} for seed in hard_seeds}
        chunk_tasks: list[dict[str, Any]] = []
        while not arena.is_done:
            if all(count <= 0 for count in remaining.values()):
                break
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError("positive task active seed mismatch")
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError("positive task token batch mismatch")
            if int(arena.write_physics_summary_into(buffers["physics"][:k])) != k:
                raise RuntimeError("positive task physics batch mismatch")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError("positive task subset batch mismatch")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError("positive task pointer mask batch mismatch")
            out_batch, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                decision_index = int(st["decision_index"])
                pwin = float(decoded["p_win_prob"][row])
                at = int(decoded["actions"][row])
                slot = (
                    int(decoded["entity_slots"][row])
                    if at in POINTER_ENTITY_ACTION_TYPES
                    else 0
                )
                orig_action = PointerAction(
                    action_type=at,
                    entity_slot=slot,
                    card_mask=int(decoded["card_masks"][row]),
                    target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
                )
                step_at[row] = np.uint8(at)
                step_slot[row] = np.uint8(slot)
                step_cm[row] = np.uint32(orig_action.card_mask)
                step_tm[row] = np.uint32(orig_action.target_mask)
                ev = event_maps[seed_id].get(int(decision_index))
                if ev is not None and remaining[seed_id] > 0:
                    remaining[seed_id] -= 1
                    public_view = _make_public_obs_view_from_buffers(
                        buffers, row, obs_version
                    )
                    meta_global = decode_global_features(public_view.global_obs)
                    phase_idx = int(meta_global["phase_idx"])
                    phase = str(meta_global["phase"])
                    card_target_lookup, orig_card_logp = (
                        _card_target_candidates_for_row(
                            model,
                            out_batch,
                            buffers,
                            row,
                            public_view,
                            orig_action,
                            device=device,
                        )
                    )
                    candidates = _build_positive_candidates_for_row(
                        public_view,
                        orig_action,
                        decoded,
                        row,
                        cfg=cfg,
                        card_target_lookup=card_target_lookup,
                        orig_card_logp=orig_card_logp,
                    )
                    if candidates:
                        provenance = {
                            "positive_mining": True,
                            "winning_seed": True,
                            "ante": int(ev["ante"]),
                            "pivot_tags": list(ev["tags"]),
                            "stratum": str(ev["stratum"]),
                            "delta_phi_x": float(ev["delta_phi_x"]),
                            "delta_phi_s": float(ev["delta_phi_s"]),
                            "delta_phi_e": float(ev["delta_phi_e"]),
                            "window_decisions": int(ev["window_decisions"]),
                            "phi_start": dict(ev["phi_start"]),
                            "phi_end": dict(ev["phi_end"]),
                            "public_obs_digest": str(ev.get("public_obs_digest", "")),
                            "simhash": int(ev.get("simhash", 0)),
                        }
                        meta = dict(provenance)
                        meta["phase"] = phase
                        meta["positive_mining"] = True
                        classification = InflectionClassification(
                            triggers=("positive_pivot", *tuple(ev["tags"])),
                            category=CATEGORY_SHOP_DECISION,
                            delta_step_pwin=None,
                            meta=meta,
                        )
                        mode_str, eff_steps = _select_rollout_mode_and_steps(
                            phase_idx, candidates, cfg
                        )
                        digest = public_obs_digest(public_view)
                        repeat_k = max(0, int(cfg.positive_repeat_k))
                        total_k = int(cfg.rollouts_k) + repeat_k
                        schedule = build_paired_rollout_seed_schedule(
                            digest, len(candidates), total_k
                        )
                        validate_paired_rollout_seeds(
                            seed_id, schedule, forbidden_seeds=(digest,)
                        )
                        seed_index = int(seed_to_index[seed_id])
                        native_tasks = _build_paired_native_tasks(
                            arena,
                            row,
                            mode_str,
                            candidates,
                            worlds_per_candidate=total_k,
                            horizon_play_actions=int(cfg.horizon_play_actions),
                            horizon_steps=int(eff_steps),
                            budget_ms=float(cfg.budget_ms),
                            seed_index=seed_index,
                            decision_index=decision_index,
                            inflection_ordinal=0,
                        )
                        view = DecisionView(
                            seed_id=seed_id,
                            stake=int(cfg.stake),
                            decision_index=decision_index,
                            phase_idx=phase_idx,
                            phase=phase,
                            orig_action=orig_action,
                            p_win_prob=pwin,
                            prev_p_win_prob=None,
                            public_obs=_make_public_obs_from_buffers(
                                buffers, row, obs_version
                            ),
                        )
                        chunk_tasks.append(
                            {
                                "native_tasks": native_tasks,
                                "repeat_k": int(repeat_k),
                                "order_key": (seed_index, decision_index),
                                "view": view,
                                "candidates": tuple(candidates),
                                "classification": classification,
                                "schedule": schedule,
                            }
                        )
                st["decision_index"] = decision_index + 1
            if all(count <= 0 for count in remaining.values()):
                break
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        if chunk_tasks:
            chunk_tasks.sort(key=lambda task: task["order_key"])
            for task in chunk_tasks:
                backend.enqueue_record(task)
            t_pool = time.perf_counter()
            finished = backend.run_until_done()
            if timing is not None:
                timing["pool_driver_s"] = float(
                    timing.get("pool_driver_s", 0.0)
                ) + (time.perf_counter() - t_pool)
            review_entries.extend(finished)
    if timing is not None:
        timing["replay_extract_s"] = float(
            timing.get("replay_extract_s", 0.0)
        ) + (time.perf_counter() - t_pass)
    review_entries.sort(key=lambda item: item[0])
    reviews = [review for _key, review in review_entries]
    stats["evaluated_reviews"] = int(len(reviews))
    accepted = [r for r in reviews if bool(r.accepted)]
    stats["accepted_positive"] = int(len(accepted))
    stats["discarded_positive"] = int(len(reviews) - len(accepted))
    # Attach event provenance fields that only exist on the evaluation path.
    return accepted, stats


# ---------------------------------------------------------------------------
# Model loading / replay helpers
# ---------------------------------------------------------------------------
def load_review_model(
    checkpoint: str | Path,
    *,
    use_ema: bool = False,
    device: str = "cpu",
) -> tuple[Any, dict[str, Any], str, bool, int]:
    """Load a pointer_v1 + calibrated p_win head checkpoint in fp32."""
    _require_torch_deps()
    dev_str = str(device).strip().lower()
    if dev_str not in ("cpu", "mps", "cuda"):
        raise ValueError(
            f"unsupported device {device!r}; must be one of ('cpu', 'mps', 'cuda')"
        )
    target_device = torch.device(dev_str)
    from balatro_fsd.training.token_online import load_token_checkpoint

    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        Path(checkpoint),
        device=target_device,
        dropout=0.0,
        use_ema=bool(use_ema),
    )
    if getattr(model, "policy_head_mode", "") != "pointer_v1":
        raise RuntimeError(
            "v38 post-game review requires a pointer_v1 checkpoint "
            f"(got {getattr(model, 'policy_head_mode', '')!r})"
        )
    if not bool(getattr(model, "use_p_win_head", False)) or getattr(
        model, "p_win_calib_head", None
    ) is None:
        raise RuntimeError(
            "v38 post-game review requires a calibrated p_win_calib_head "
            "(use_p_win_head=True)"
        )
    obs_version = normalize_obs_version(cfg.get("obs_version", "v7"))
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = (
        int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
        if physics_skip
        else 0
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, obs_version, physics_skip, physics_skip_dim


def _eval_batch(
    model: Any,
    *,
    buffers: dict[str, Any],
    k: int,
    device: Any,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run public model forward + argmax pointer decode on `k` active rows."""
    _require_torch_deps()
    from balatro_fsd.training.token_online import sample_pointer_policy

    g_t, grp_t, cat_t, pad_t = _to_token_tensors(
        buffers["global"][:k],
        buffers["group"][:k],
        buffers["cat"][:k],
        buffers["pad"][:k],
        device=device,
        obs_version=obs_version,
    )
    ps_t = None
    if physics_skip:
        ps_t = torch.from_numpy(
            np.ascontiguousarray(
                buffers["physics"][:k, :physics_skip_dim], dtype=np.float32
            )
        ).to(device)
    at_bits = np.arange(NUM_POINTER_ACTION_TYPES, dtype=np.uint32)
    ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
    at_mask_bool = (
        (buffers["at_mask"][:k, None] >> at_bits[None, :]) & np.uint32(1)
    ).astype(bool)
    ent_mask_bool = (
        (buffers["entity_mask"][:k, :, None] >> ent_shifts[None, None, :])
        & np.uint64(1)
    ).astype(bool)
    at_mask_t = torch.from_numpy(at_mask_bool).to(device)
    ent_mask_t = torch.from_numpy(ent_mask_bool).to(device)
    card_active_t = torch.from_numpy(
        buffers["card_active"][:k].astype(np.int64)
    ).to(device)
    card_min_t = torch.from_numpy(buffers["card_min"][:k].astype(np.int64)).to(device)
    card_max_t = torch.from_numpy(buffers["card_max"][:k].astype(np.int64)).to(device)
    card_allowed_t = torch.from_numpy(
        buffers["card_allowed"][:k].astype(np.int64)
    ).to(device)
    card_forced_t = torch.from_numpy(
        buffers["card_forced"][:k].astype(np.int64)
    ).to(device)
    subset_kwargs = {
        "play_masks": torch.from_numpy(
            np.ascontiguousarray(buffers["play_masks"][:k], dtype=np.int64)
        ).to(device),
        "play_feats": torch.from_numpy(
            np.ascontiguousarray(buffers["play_feats"][:k])
        ).to(device),
        "play_counts": torch.from_numpy(
            np.ascontiguousarray(buffers["play_counts"][:k], dtype=np.int64)
        ).to(device),
        "disc_masks": torch.from_numpy(
            np.ascontiguousarray(buffers["disc_masks"][:k], dtype=np.int64)
        ).to(device),
        "disc_feats": torch.from_numpy(
            np.ascontiguousarray(buffers["disc_feats"][:k])
        ).to(device),
        "disc_counts": torch.from_numpy(
            np.ascontiguousarray(buffers["disc_counts"][:k], dtype=np.int64)
        ).to(device),
    }
    with torch.no_grad():
        out = _forward_public_tokens(
            model,
            g_t,
            list(grp_t),
            cat_t,
            pad_t,
            physics_summary=ps_t,
            entity_mask=ent_mask_t,
            compute_pointer_entity=True,
            subset_kwargs=subset_kwargs,
        )
        if "p_win_prob" not in out:
            raise RuntimeError(
                "checkpoint lacks calibrated p_win_prob head "
                "(use_p_win_head must be enabled)"
            )
        ptr = sample_pointer_policy(
            model,
            out,
            action_type_mask=at_mask_t,
            entity_mask=ent_mask_t,
            pad_mask=pad_t,
            card_active=card_active_t,
            card_min=card_min_t,
            card_max=card_max_t,
            card_allowed=card_allowed_t,
            card_forced=card_forced_t,
            action_mode="argmax",
        )
        logits_np = out["policy_logits"].detach().float().cpu().numpy()
        ent_logits_np = (
            out["pointer_entity_logits"].detach().float().cpu().numpy()
            if "pointer_entity_logits" in out
            else None
        )
        pwin_np = out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
        actions_np = ptr["action_types"].detach().cpu().numpy().astype(np.int64)
        slots_np = ptr["entity_slots"].detach().cpu().numpy().astype(np.int64)
        targets_np = ptr["card_targets"].detach().cpu().numpy().astype(np.int64)
        play_logits_np = (
            out["play_subset_logits"].detach().float().cpu().numpy()
        )
        disc_logits_np = (
            out["disc_subset_logits"].detach().float().cpu().numpy()
        )
    masks = np.zeros((k,), dtype=np.uint32)
    for row in range(k):
        at = int(actions_np[row])
        if at == POINTER_PLAY:
            cnt = int(buffers["play_counts"][row])
            if cnt > 0:
                slot_idx = int(np.argmax(play_logits_np[row, :cnt]))
                masks[row] = int(buffers["play_masks"][row, slot_idx])
        elif at == POINTER_DISCARD:
            cnt = int(buffers["disc_counts"][row])
            if cnt > 0:
                slot_idx = int(np.argmax(disc_logits_np[row, :cnt]))
                masks[row] = int(buffers["disc_masks"][row, slot_idx])
    decoded = {
        "actions": actions_np,
        "entity_slots": slots_np,
        "card_masks": masks,
        "target_masks": np.ascontiguousarray(targets_np.astype(np.uint32)),
        "p_win_prob": pwin_np,
        "logits": logits_np,
        "entity_logits": ent_logits_np,
        "play_logits": play_logits_np,
        "disc_logits": disc_logits_np,
    }
    return out, decoded


def _make_public_obs_from_buffers(
    buffers: dict[str, Any], row: int, obs_version: str
) -> PublicObs:
    return make_public_obs(
        global_obs=buffers["global"][row],
        group_obs=buffers["group"][row],
        cat_ids=buffers["cat"][row],
        pad_mask=buffers["pad"][row],
        physics_summary=buffers["physics"][row],
        action_type_mask=int(buffers["at_mask"][row]),
        entity_mask=buffers["entity_mask"][row],
        card_active=buffers["card_active"][row],
        card_min=buffers["card_min"][row],
        card_max=buffers["card_max"][row],
        card_allowed=buffers["card_allowed"][row],
        card_forced=buffers["card_forced"][row],
        play_masks=buffers["play_masks"][row],
        play_feats=buffers["play_feats"][row],
        play_counts=int(buffers["play_counts"][row]),
        disc_masks=buffers["disc_masks"][row],
        disc_feats=buffers["disc_feats"][row],
        disc_counts=int(buffers["disc_counts"][row]),
        macro_action_mask=buffers["mask"][row],
        obs_version=obs_version,
    )


def _make_public_obs_view_from_buffers(
    buffers: dict[str, Any], row: int, obs_version: str
) -> PublicObs:
    """Zero-copy read-only view into reusable replay buffers.

    Only valid within the current replay iteration; callers must materialize an
    owned snapshot via ``_make_public_obs_from_buffers`` before retaining a view.
    """
    return PublicObs(
        global_obs=buffers["global"][row],
        group_obs=buffers["group"][row],
        cat_ids=buffers["cat"][row],
        pad_mask=buffers["pad"][row],
        physics_summary=buffers["physics"][row],
        action_type_mask=int(buffers["at_mask"][row]),
        entity_mask=buffers["entity_mask"][row],
        card_active=buffers["card_active"][row],
        card_min=buffers["card_min"][row],
        card_max=buffers["card_max"][row],
        card_allowed=buffers["card_allowed"][row],
        card_forced=buffers["card_forced"][row],
        play_masks=buffers["play_masks"][row],
        play_feats=buffers["play_feats"][row],
        play_counts=int(buffers["play_counts"][row]),
        disc_masks=buffers["disc_masks"][row],
        disc_feats=buffers["disc_feats"][row],
        disc_counts=int(buffers["disc_counts"][row]),
        macro_action_mask=buffers["mask"][row],
        obs_version=obs_version,
    )


def _run_seed_outcomes(
    *,
    model: Any,
    cfg: ReviewConfig,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
) -> list[dict[str, Any]]:
    """Phase 1: greedy evaluation across EXIT_TRAIN seeds to find lost episodes."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    seeds = exit_train_seeds(
        cfg.seeds_start, cfg.num_seeds, max_index=int(cfg.exit_seed_max_index)
    )
    n_games = len(seeds)
    n_slots = max(1, min(int(cfg.n_slots), n_games))
    n_threads = max(1, min(int(cfg.n_threads), n_slots))
    arena = NativeEvalArena(
        n_games=n_games,
        seed_prefix=EXIT_TRAIN_PREFIX,
        seed_offset=int(cfg.seeds_start),
        stake=int(cfg.stake),
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=int(cfg.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=True,
        optimize_order=False,
        obs_version=obs_version,
        deck=str(cfg.deck),
    )
    max_slots = int(arena.max_slots)
    buffers = _run_obs_buffers(max_slots, obs_version)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, buffers["mask"]))
        if k <= 0:
            break
        for seed in arena.active_seeds():
            validate_exit_train_seed(
                seed, max_index=int(cfg.exit_seed_max_index)
            )
        kt = int(
            arena.write_token_batch_into(
                buffers["global"][:k],
                buffers["group"][:k],
                buffers["cat"][:k],
                buffers["pad"][:k],
            )
        )
        if kt != k:
            raise RuntimeError(f"token batch mismatch {kt} != {k}")
        kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
        if kps != k:
            raise RuntimeError(f"physics summary mismatch {kps} != {k}")
        ks = int(
            arena.write_combat_subsets_into(
                buffers["play_masks"][:k],
                buffers["play_feats"][:k],
                buffers["play_counts"][:k],
                buffers["disc_masks"][:k],
                buffers["disc_feats"][:k],
                buffers["disc_counts"][:k],
            )
        )
        if ks != k:
            raise RuntimeError(f"subset batch mismatch {ks} != {k}")
        kp = int(
            arena.write_pointer_mask_batch_into(
                buffers["at_mask"][:k],
                buffers["entity_mask"][:k],
                buffers["card_active"][:k],
                buffers["card_min"][:k],
                buffers["card_max"][:k],
                buffers["card_allowed"][:k],
                buffers["card_forced"][:k],
            )
        )
        if kp != k:
            raise RuntimeError(f"pointer mask mismatch {kp} != {k}")
        out_batch, decoded = _eval_batch(
            model,
            buffers=buffers,
            k=k,
            device=device,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        arena.step_batch_pointer(
            np.ascontiguousarray(decoded["actions"].astype(np.uint8)),
            np.ascontiguousarray(decoded["entity_slots"].astype(np.uint8)),
            np.ascontiguousarray(decoded["card_masks"], dtype=np.uint32),
            np.ascontiguousarray(decoded["target_masks"], dtype=np.uint32),
            batch_latency_ms=0.0,
        )
    summary = json.loads(arena.summary_json())
    outcomes = list(summary.get("outcomes") or [])
    for row in outcomes:
        validate_exit_train_seed(
            str(row.get("seed", "")), max_index=int(cfg.exit_seed_max_index)
        )
    return outcomes


def _passes_min_orig_pwin(
    pwin: float,
    prev_pwin: float | None,
    category: str | None,
    *,
    min_orig_pwin: float,
    exempt_panic_sell_min_pwin: bool = True,
) -> bool:
    """Return True if an inflection clears the uniform min_orig_pwin floor.

    R2 action-agnostic extraction: the legacy SellJoker/panic-sell exemption is
    neutralized (argument kept for CLI/API compatibility only).
    """
    _ = (category, exempt_panic_sell_min_pwin)
    if float(min_orig_pwin) <= 0.0:
        return True
    peak = max(float(pwin), float(prev_pwin) if prev_pwin is not None else 0.0)
    return peak >= float(min_orig_pwin)


def _replay_lost_seed(
    *,
    model: Any,
    cfg: ReviewConfig,
    seed_index: int,
    expected_seed: str,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    remaining_budget: int,
) -> list[InflectionReview]:
    """Phase 2: replay one lost seed and run PIMC at detected inflection points."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    arena = NativeEvalArena(
        n_games=1,
        seed_prefix=EXIT_TRAIN_PREFIX,
        seed_offset=int(seed_index),
        stake=int(cfg.stake),
        n_slots=1,
        n_threads=1,
        max_steps=int(cfg.max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=True,
        optimize_order=False,
        obs_version=obs_version,
        deck=str(cfg.deck),
    )
    buffers = _run_obs_buffers(1, obs_version)
    obs = np.empty((1, HYBRID_OBS_DIM), dtype=np.float32)
    reviews: list[InflectionReview] = []
    decision_index = 0
    prev_pwin: float | None = None
    while not arena.is_done and len(reviews) < remaining_budget:
        k = int(arena.write_batch_into(obs, buffers["mask"]))
        if k <= 0:
            break
        if k != 1:
            raise RuntimeError(f"single-seed replay expected k=1, got {k}")
        active = arena.active_seeds()
        if not active:
            break
        seed_id = validate_exit_train_seed(
            active[0], max_index=int(cfg.exit_seed_max_index)
        )
        if seed_id != expected_seed:
            raise RuntimeError(
                f"active seed mismatch during replay: {seed_id!r} != {expected_seed!r}"
            )
        kt = int(
            arena.write_token_batch_into(
                buffers["global"][:k],
                buffers["group"][:k],
                buffers["cat"][:k],
                buffers["pad"][:k],
            )
        )
        if kt != k:
            raise RuntimeError(f"token batch mismatch {kt} != {k}")
        kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
        if kps != k:
            raise RuntimeError(f"physics summary mismatch {kps} != {k}")
        ks = int(
            arena.write_combat_subsets_into(
                buffers["play_masks"][:k],
                buffers["play_feats"][:k],
                buffers["play_counts"][:k],
                buffers["disc_masks"][:k],
                buffers["disc_feats"][:k],
                buffers["disc_counts"][:k],
            )
        )
        if ks != k:
            raise RuntimeError(f"subset batch mismatch {ks} != {k}")
        kp = int(
            arena.write_pointer_mask_batch_into(
                buffers["at_mask"][:k],
                buffers["entity_mask"][:k],
                buffers["card_active"][:k],
                buffers["card_min"][:k],
                buffers["card_max"][:k],
                buffers["card_allowed"][:k],
                buffers["card_forced"][:k],
            )
        )
        if kp != k:
            raise RuntimeError(f"pointer mask mismatch {kp} != {k}")
        out_batch, decoded = _eval_batch(
            model,
            buffers=buffers,
            k=k,
            device=device,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        pwin = float(decoded["p_win_prob"][0])
        at = int(decoded["actions"][0])
        slot = int(decoded["entity_slots"][0]) if at in POINTER_ENTITY_ACTION_TYPES else 0
        orig_action = PointerAction(
            action_type=at,
            entity_slot=slot,
            card_mask=int(decoded["card_masks"][0]),
            target_mask=int(decoded["target_masks"][0]) & 0xFFFF,
        )
        public_obs = _make_public_obs_from_buffers(buffers, 0, obs_version)
        meta_global = decode_global_features(public_obs.global_obs)
        phase_idx = int(meta_global["phase_idx"])
        phase = str(meta_global["phase"])
        view = DecisionView(
            seed_id=seed_id,
            stake=int(cfg.stake),
            decision_index=int(decision_index),
            phase_idx=phase_idx,
            phase=phase,
            orig_action=orig_action,
            p_win_prob=pwin,
            prev_p_win_prob=prev_pwin,
            public_obs=public_obs,
        )
        classification = detect_inflection(
            view,
            categories=cfg.categories,
            decoded_meta=meta_global,
        )
        winnable_ok = _passes_min_orig_pwin(
            pwin,
            prev_pwin,
            classification.category if classification is not None else None,
            min_orig_pwin=float(cfg.min_orig_pwin),
            exempt_panic_sell_min_pwin=bool(cfg.exempt_panic_sell_min_pwin),
        )
        if (
            classification is not None
            and winnable_ok
            and (cfg.categories is None or classification.category in cfg.categories)
        ):
            card_target_lookup, orig_card_logp = _card_target_candidates_for_row(
                model,
                out_batch,
                buffers,
                0,
                public_obs,
                orig_action,
                device=device,
            )
            candidates = _build_review_candidates_for_row(
                public_obs,
                orig_action,
                decoded,
                0,
                phase_idx=phase_idx,
                phase=phase,
                cfg=cfg,
                category=str(classification.category),
                card_target_lookup=card_target_lookup,
                orig_card_logp=orig_card_logp,
            )
            backend = NativeClosedLoopBackend(
                arena=arena,
                row_index=0,
                model=model,
                device=device,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                sell_multi_round_blinds=int(cfg.sell_multi_round_blinds),
            )
            simulator = CounterfactualSimulator(backend, cfg)
            review = simulator.evaluate(
                view, candidates, classification=classification
            )
            reviews.append(review)
            if len(reviews) >= remaining_budget:
                break
        arena.step_batch_pointer(
            np.ascontiguousarray(
                np.asarray([orig_action.action_type], dtype=np.uint8)
            ),
            np.ascontiguousarray(
                np.asarray([orig_action.entity_slot], dtype=np.uint8)
            ),
            np.ascontiguousarray(
                np.asarray([orig_action.card_mask], dtype=np.uint32)
            ),
            np.ascontiguousarray(
                np.asarray([orig_action.target_mask], dtype=np.uint32)
            ),
            batch_latency_ms=0.0,
        )
        prev_pwin = pwin
        decision_index += 1
    return reviews


# ---------------------------------------------------------------------------
# Failure Autopsy report & ExIt dataset serialization
# ---------------------------------------------------------------------------
def _scrub_text(value: str) -> str:
    text = str(value)
    home = str(Path.home())
    for prefix in (home, "/" + "Us" + "ers"):
        if prefix and prefix in text:
            text = text.replace(prefix, "<redacted>")
    return text


def _round_or_none(value: Any, digits: int = 6) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if np is not None and isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if np is not None and isinstance(value, (np.bool_,)):
        return bool(value)
    if np is not None and isinstance(value, (np.integer,)):
        return int(value)
    if np is not None and isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    if isinstance(value, str):
        return _scrub_text(value)
    return value


def _empty_category_stats() -> dict[str, Any]:
    return {
        "count": 0,
        "accepted": 0,
        "rejected": 0,
        "mean_delta_pwin": 0.0,
        "mean_accepted_delta_pwin": 0.0,
        "sum_accepted_delta_pwin": 0.0,
        "win_rate_loss_attributed_pct": 0.0,
        "max_abs_delta_pwin": 0.0,
    }


def build_autopsy_report(
    *,
    config: ReviewConfig,
    outcomes: Sequence[dict[str, Any]],
    reviews: Sequence[InflectionReview],
    checkpoint_name: str,
    obs_version: str,
) -> dict[str, Any]:
    """Aggregate lost episodes + inflection reviews into Failure Autopsy report."""
    seeds_requested = exit_train_seeds(
        config.seeds_start, config.num_seeds, max_index=int(config.exit_seed_max_index)
    )
    outcomes_list = list(outcomes)
    lost_rows = [row for row in outcomes_list if not bool(row.get("won", False))]
    won_rows = [row for row in outcomes_list if bool(row.get("won", False))]
    lost_count = len(lost_rows)
    by_category: dict[str, dict[str, Any]] = {
        cat: _empty_category_stats() for cat in CATEGORIES
    }
    by_category_accum: dict[str, dict[str, list[float]]] = {
        cat: {"deltas": [], "accepted": []} for cat in CATEGORIES
    }
    for review in reviews:
        cat = review.category
        if cat not in by_category:
            by_category[cat] = _empty_category_stats()
            by_category_accum[cat] = {"deltas": [], "accepted": []}
        stats = by_category[cat]
        stats["count"] += 1
        if review.accepted:
            stats["accepted"] += 1
        else:
            stats["rejected"] += 1
        delta = float(review.delta_pwin)
        if math.isfinite(delta):
            by_category_accum[cat]["deltas"].append(delta)
            stats["max_abs_delta_pwin"] = max(
                stats["max_abs_delta_pwin"], abs(delta)
            )
            if review.accepted:
                by_category_accum[cat]["accepted"].append(delta)
    for cat, stats in by_category.items():
        deltas = by_category_accum.get(cat, {}).get("deltas", [])
        accepted = by_category_accum.get(cat, {}).get("accepted", [])
        stats["mean_delta_pwin"] = (
            round(float(sum(deltas)) / len(deltas), 6) if deltas else 0.0
        )
        stats["mean_accepted_delta_pwin"] = (
            round(float(sum(accepted)) / len(accepted), 6) if accepted else 0.0
        )
        stats["sum_accepted_delta_pwin"] = round(float(sum(accepted)), 6)
        stats["win_rate_loss_attributed_pct"] = round(
            100.0 * float(sum(accepted)) / max(1, lost_count), 3
        )
        stats["max_abs_delta_pwin"] = round(float(stats["max_abs_delta_pwin"]), 6)
    accepted_reviews = [r for r in reviews if r.accepted]
    rejected_count = len([r for r in reviews if not r.accepted])
    # R2 gate/EB/weight/guard/positive aggregate telemetry.
    # Primary/fallback counts are primary-gate-only (exclude tie-break accepted
    # rows, which are reported separately via tie_break_applied).
    accepted_primary_n = int(
        sum(
            1
            for r in reviews
            if r.accepted
            and not r.positive
            and not r.tie_break_applied
            and not bool(
                (r.paired_gate or {}).get("fallback_used", False)
            )
        )
    )
    accepted_holm_n = int(
        sum(
            1
            for r in reviews
            if r.accepted
            and not r.positive
            and not r.tie_break_applied
            and bool((r.paired_gate or {}).get("fallback_used", False))
        )
    )
    tie_break_n = int(sum(1 for r in reviews if bool(r.tie_break_applied)))
    positive_accepted_n = int(
        sum(1 for r in reviews if r.positive and r.accepted)
    )
    positive_rejected_n = int(
        sum(1 for r in reviews if r.positive and not r.accepted)
    )
    rejection_reasons: dict[str, int] = {}
    for r in reviews:
        if not r.accepted:
            key = str(r.reject_reason)
            rejection_reasons[key] = rejection_reasons.get(key, 0) + 1
    total_guard_overrides = int(
        sum(
            int((r.guard_overrides or {}).get("total_guard_overrides", 0))
            for r in reviews
        )
    )
    total_evaluated_worlds = int(
        sum(
            int((r.guard_overrides or {}).get("evaluated_worlds", 0))
            for r in reviews
        )
    )
    guard_override_rate = (
        float(total_guard_overrides) / float(total_evaluated_worlds)
        if total_evaluated_worlds > 0
        else 0.0
    )
    eb_lambdas = [
        float(r.eb_lambda)
        for r in reviews
        if math.isfinite(float(r.eb_lambda))
    ]
    eb_tau2s = [
        float(r.eb_tau2)
        for r in reviews
        if math.isfinite(float(r.eb_tau2))
    ]
    row_weights = [
        float(r.row_weight)
        for r in reviews
        if math.isfinite(float(r.row_weight))
    ]
    paired_gate_summary = {
        "protocol": "action_agnostic_paired_crn_v1",
        "gate_mode": str(config.paired_gate_mode),
        "fallback_full_k_holm": bool(config.paired_fallback_full_k_holm),
        "uniform_protocol": f"combat_multi:{max(1, int(config.sell_multi_round_blinds))}",
        "uniform_horizon_steps": max(
            int(config.horizon_steps),
            max(1, int(config.sell_multi_round_blinds)) * 48,
        ),
        "native_world_index": "per_candidate_1_candidate_task:native_k=rollout_k,k=w",
        "k": int(config.rollouts_k),
        "fold_split": {
            "fold_a": int(config.rollouts_k) // 2,
            "fold_b": int(config.rollouts_k) - int(config.rollouts_k) // 2,
            "rule": "sha256(public_obs_digest:paired_fold:w)",
        },
        "thresholds": {
            "min_delta_pwin": float(config.min_delta_pwin),
            "alpha": float(config.paired_alpha),
            "holm_alpha": float(config.paired_holm_alpha),
            "delta_tie": float(config.paired_delta_tie),
            "min_pairs_fold": int(config.paired_min_pairs_fold),
            "min_pairs_total": int(config.paired_min_pairs_total),
            "min_nonzero_pairs": int(config.paired_min_nonzero_pairs),
            "max_invalid_pair_frac": float(config.paired_max_invalid_pair_frac),
            "max_aborted_frac": (
                None if config.max_aborted_frac is None else float(config.max_aborted_frac)
            ),
            "secondary_metric": str(config.pwin_tie_metric),
            "secondary_score_ratio_min_delta": float(config.score_ratio_min_delta),
            "secondary_clear_rate_min_delta": float(config.pwin_tie_clear_rate_min_delta),
        },
        "accepted_primary": int(accepted_primary_n),
        "accepted_holm_fallback": int(accepted_holm_n),
        "tie_break_applied": int(tie_break_n),
        "positive_accepted": int(positive_accepted_n),
        "positive_rejected": int(positive_rejected_n),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "multiplicity": {
            "holm_family": "per_decision_candidates",
            "bh_q_audit": True,
        },
        "eb_shrinkage": {
            "enabled": bool(config.eb_shrinkage),
            "folds": int(config.eb_folds),
            "min_rows_mom": int(config.eb_min_rows_mom),
            "tau0": float(config.eb_tau0),
            "lambda_mean": (
                round(float(sum(eb_lambdas)) / len(eb_lambdas), 6)
                if eb_lambdas
                else None
            ),
            "tau2_mean": (
                round(float(sum(eb_tau2s)) / len(eb_tau2s), 6)
                if eb_tau2s
                else None
            ),
            "tau_zero_rows": int(
                sum(1 for r in reviews if float(r.eb_lambda) <= 0.0)
            ),
        },
        "row_weights": {
            "sum": round(float(sum(row_weights)), 6) if row_weights else 0.0,
            "mean": (
                round(float(sum(row_weights)) / len(row_weights), 6)
                if row_weights
                else None
            ),
            "seed_weight_cap": float(config.seed_weight_cap),
            "positive_weight_share_target": float(config.positive_weight_share_target),
            "positive_weight_share_cap": float(config.positive_weight_share_cap),
        },
        "guard_overrides": {
            "total": int(total_guard_overrides),
            "evaluated_worlds": int(total_evaluated_worlds),
            "rate": round(float(guard_override_rate), 8),
            "fixed_denominator": True,
        },
        "positive_mining": {
            "enabled": bool(config.positive_mining),
            "candidates_m": int(config.positive_candidates_m),
            "max_per_seed": int(config.positive_max_per_seed),
            "window_decisions": int(config.positive_window_decisions),
            "delta_ni": float(config.positive_delta_ni),
            "alpha_ni": float(config.positive_alpha_ni),
            "repeat_k": int(config.positive_repeat_k),
            "row_share_cap": float(config.positive_row_share_cap),
            "weight_share_target": float(config.positive_weight_share_target),
            "weight_share_cap": float(config.positive_weight_share_cap),
            "strata": list(POSITIVE_STRATA),
            "ante_stratum_cap": float(config.positive_ante_stratum_cap),
            "min_cluster_visit": int(config.positive_min_cluster_visit),
            "min_distinct_seed_support": int(
                config.positive_min_distinct_seed_support
            ),
            "min_confirmed_seed_support": int(
                config.positive_min_confirmed_seed_support
            ),
            "near_dup_jaccard": float(config.positive_near_dup_jaccard),
            "recent_k": int(config.positive_recent_k),
            "gen1_enabled": bool(config.positive_gen1_enabled),
            "curriculum_warmup": int(config.positive_curriculum_warmup),
            "curriculum_ramp": int(config.positive_curriculum_ramp),
            "curriculum_target": float(config.positive_curriculum_target),
        },
    }
    summaries = []
    for review in reviews:
        orig_cand = next(
            (c for c in review.candidates if c.is_original),
            review.candidates[0] if review.candidates else None,
        )
        best_cand = (
            review.candidates[review.best_index]
            if 0 <= int(review.best_index) < len(review.candidates)
            else None
        )
        summary_row = {
            "seed_id": review.seed_id,
            "stake": int(review.stake),
            "decision_index": int(review.decision_index),
            "phase": review.phase,
            "category": review.category,
            "triggers": list(review.triggers),
            "orig_action": review.orig_action.to_dict(),
            "best_action": review.best_action.to_dict(),
            "delta_pwin": _round_or_none(review.delta_pwin),
            "z_score": _round_or_none(review.z_score),
            "orig_mean_pwin": _round_or_none(review.orig_mean_pwin),
            "best_mean_pwin": _round_or_none(review.best_mean_pwin),
            "combined_se": _round_or_none(review.combined_se),
            "orig_aborted_frac": (
                _round_or_none(orig_cand.aborted_frac) if orig_cand is not None else None
            ),
            "best_aborted_frac": (
                _round_or_none(best_cand.aborted_frac) if best_cand is not None else None
            ),
            "max_aborted_frac": (
                None
                if config.max_aborted_frac is None
                else float(config.max_aborted_frac)
            ),
            "accepted": bool(review.accepted),
            "reject_reason": review.reject_reason,
            "n_candidates": len(review.candidates),
            "rollouts_k": int(config.rollouts_k),
        }
        if review.adaptive_rollout is not None:
            summary_row["adaptive_rollout"] = _json_safe(review.adaptive_rollout)
        if review.unsolvable_blind is not None:
            summary_row["unsolvable_blind"] = bool(review.unsolvable_blind)
        if bool(config.pwin_tie_score_ratio or config.cps_single_blind_aux):
            summary_row["orig_final_score_ratio"] = (
                _round_or_none(orig_cand.final_score_ratio)
                if orig_cand is not None
                else None
            )
            summary_row["orig_clear_rate"] = (
                _round_or_none(orig_cand.clear_rate)
                if orig_cand is not None
                else None
            )
            summary_row["best_final_score_ratio"] = (
                _round_or_none(best_cand.final_score_ratio)
                if best_cand is not None
                else None
            )
            summary_row["best_clear_rate"] = (
                _round_or_none(best_cand.clear_rate)
                if best_cand is not None
                else None
            )
        if bool(config.pwin_tie_score_ratio):
            summary_row["tie_break_applied"] = bool(review.tie_break_applied)
        if bool(config.cps_single_blind_aux):
            summary_row["aux_accepted"] = bool(review.aux_accepted)
            summary_row["aux_clear_rate_delta"] = _round_or_none(
                review.aux_clear_rate_delta
            )
            summary_row["aux_clear_rate_z"] = _round_or_none(
                review.aux_clear_rate_z
            )
        if review.paired_gate is not None or review.positive:
            pg = review.paired_gate or {}
            summary_row["gate_mode"] = pg.get("gate_mode")
            summary_row["paired_gate_reason"] = pg.get("reason")
            summary_row["paired_selected_index"] = pg.get("selected_index")
            summary_row["paired_lcb_best"] = _round_or_none(pg.get("lcb_best"))
            summary_row["paired_delta_best"] = _round_or_none(pg.get("delta_best"))
            summary_row["fallback_used"] = bool(pg.get("fallback_used", False))
            summary_row["tie_break_applied"] = bool(review.tie_break_applied)
            summary_row["eb_lambda"] = _round_or_none(review.eb_lambda)
            summary_row["eb_tau2"] = _round_or_none(review.eb_tau2)
            summary_row["eb_fold"] = int(review.eb_fold)
            summary_row["eb_tilde_delta"] = _round_or_none(review.eb_tilde_delta)
            summary_row["row_weight"] = _round_or_none(review.row_weight)
            summary_row["weight_components"] = _json_safe(
                review.weight_components
            )
            summary_row["guard_overrides"] = _json_safe(review.guard_overrides)
            summary_row["positive"] = bool(review.positive)
            summary_row["positive_kind"] = review.positive_kind
            summary_row["positive_provenance"] = _json_safe(
                review.positive_provenance
            )
            summary_row["orig_init_guard_override"] = (
                int((review.guard_overrides or {}).get("orig_guard_override", 0))
            )
            summary_row["best_init_guard_override"] = (
                int((review.guard_overrides or {}).get("init_guard_override", 0))
            )
            summary_row["accepted_init_guard_override"] = int(
                (review.guard_overrides or {}).get("accepted_guard_override", 0)
            )
        summaries.append(summary_row)
    report = {
        "schema": SCHEMA_REPORT,
        "checkpoint": _scrub_text(Path(str(checkpoint_name)).name),
        "obs_version": normalize_obs_version(obs_version),
        "public_state_only": True,
        "strategy_heuristics": False,
        "config": {
            "seeds_start": int(config.seeds_start),
            "num_seeds": int(config.num_seeds),
            "stake": int(config.stake),
            "max_inflections": int(config.max_inflections),
            "max_inflections_per_seed": int(config.max_inflections_per_seed),
            "categories": list(config.categories) if config.categories is not None else None,
            "min_orig_pwin": float(config.min_orig_pwin),
            "sell_multi_round_blinds": int(config.sell_multi_round_blinds),
            "exempt_panic_sell_min_pwin": bool(config.exempt_panic_sell_min_pwin),
            "candidates_m": int(config.candidates_m),
            "rollouts_k": int(config.rollouts_k),
            "min_delta_pwin": float(config.min_delta_pwin),
            "z_thresh": float(config.z_thresh),
            "device": str(config.device).strip().lower(),
            "horizon_play_actions": int(config.horizon_play_actions),
            "horizon_steps": int(config.horizon_steps),
            "budget_ms": float(config.budget_ms),
            "use_ema": bool(config.use_ema),
            "rollout_engine": str(config.rollout_engine).strip().lower(),
            "replay_slots": int(config.replay_slots),
            "pool_slots": int(config.pool_slots),
            "pool_subpools": int(config.pool_subpools),
            "cuda_copy_stream": bool(config.cuda_copy_stream),
            "rayon_threads": int(config.rayon_threads),
            "save_all_candidates": bool(config.save_all_candidates),
            "max_aborted_frac": (
                None if config.max_aborted_frac is None else float(config.max_aborted_frac)
            ),
            "exit_seed_max_index": int(config.exit_seed_max_index),
            "n_slots": int(config.n_slots),
            "n_threads": int(config.n_threads),
            "pwin_tie_score_ratio": bool(config.pwin_tie_score_ratio),
            "pwin_tie_eps": float(config.pwin_tie_eps),
            "pwin_tie_se_mult": float(config.pwin_tie_se_mult),
            "pwin_tie_metric": str(config.pwin_tie_metric),
            "paired_gate_mode": str(config.paired_gate_mode),
            "paired_fallback_full_k_holm": bool(config.paired_fallback_full_k_holm),
            "paired_alpha": float(config.paired_alpha),
            "paired_holm_alpha": float(config.paired_holm_alpha),
            "paired_min_pairs_fold": int(config.paired_min_pairs_fold),
            "paired_min_pairs_total": int(config.paired_min_pairs_total),
            "paired_min_nonzero_pairs": int(config.paired_min_nonzero_pairs),
            "paired_max_invalid_pair_frac": float(config.paired_max_invalid_pair_frac),
            "paired_delta_tie": float(config.paired_delta_tie),
            "eb_shrinkage": bool(config.eb_shrinkage),
            "eb_folds": int(config.eb_folds),
            "eb_min_rows_mom": int(config.eb_min_rows_mom),
            "eb_tau0": float(config.eb_tau0),
            "seed_weight_cap": float(config.seed_weight_cap),
            "positive_mining": bool(config.positive_mining),
            "positive_candidates_m": int(config.positive_candidates_m),
            "positive_max_inflections": int(config.positive_max_inflections),
            "positive_max_per_seed": int(config.positive_max_per_seed),
            "positive_window_decisions": int(config.positive_window_decisions),
            "positive_repeat_k": int(config.positive_repeat_k),
            "positive_delta_ni": float(config.positive_delta_ni),
            "positive_alpha_ni": float(config.positive_alpha_ni),
            "positive_row_share_cap": float(config.positive_row_share_cap),
            "positive_weight_share_target": float(config.positive_weight_share_target),
            "positive_weight_share_cap": float(config.positive_weight_share_cap),
            "positive_min_cluster_visit": int(config.positive_min_cluster_visit),
            "positive_min_distinct_seed_support": int(
                config.positive_min_distinct_seed_support
            ),
            "positive_min_confirmed_seed_support": int(
                config.positive_min_confirmed_seed_support
            ),
            "positive_near_dup_jaccard": float(config.positive_near_dup_jaccard),
            "positive_recent_k": int(config.positive_recent_k),
        },
        "seed_isolation": {
            "namespace": "EXIT_TRAIN",
            "min_index": EXIT_TRAIN_MIN_INDEX,
            "max_index": int(config.exit_seed_max_index),
            "requested_seed_ids": seeds_requested,
            "rejected_benchmark_prefixes": list(FORBIDDEN_BENCHMARK_PREFIXES),
            "rejected_sealed_prefixes": list(FORBIDDEN_SEALED_PREFIXES),
        },
        "episodes": {
            "seeds_requested": len(seeds_requested),
            "seeds_completed": len(outcomes_list),
            "won": len(won_rows),
            "lost": lost_count,
            "lost_seed_ids": [str(row.get("seed")) for row in lost_rows],
            "outcomes": _json_safe(outcomes_list),
        },
        "inflections": {
            "total": len(reviews),
            "analyzed": len(reviews),
            "accepted": len(accepted_reviews),
            "rejected": rejected_count,
            "by_category": by_category,
        },
        "required_categories": list(REQUIRED_CATEGORIES),
        "per_category": by_category,
        "reviews": summaries,
        "fresh_rng_policy": {
            "derivation": "paired CRN: sha256(public_obs_digest + world_index); same world seeds across all candidates",
            "legacy_derivation": "sha256(public_obs_digest + candidate_index + rollout_index)",
            "reuses_original_episode_rng": False,
            "native_closed_loop_reseeds_from_public_snapshot": True,
            "paired_common_random_numbers": True,
            "per_candidate_1_candidate_tasks": True,
        },
        "paired_gate": paired_gate_summary,
        "exit_distillation_contract": {
            "schema": SCHEMA_EXIT_RECORD,
            "accepted_only": not bool(config.save_all_candidates),
            "records": len(accepted_reviews),
            "total_records": (
                len(reviews)
                if bool(config.save_all_candidates)
                else len(accepted_reviews)
            ),
            "accepted_records": len(accepted_reviews),
            "public_obs_included": True,
            "legal_masks_included": True,
        },
    }
    if config.adaptive_rollout_z is not None:
        report["config"]["adaptive_rollout_z"] = float(config.adaptive_rollout_z)
        report["config"]["adaptive_min_rollouts"] = int(
            config.adaptive_min_rollouts
        )
        report["config"]["pwin_floor_eps"] = float(config.pwin_floor_eps)
        adaptive_decisions = [
            r.adaptive_rollout
            for r in reviews
            if isinstance(r.adaptive_rollout, Mapping)
        ]
        report["adaptive_rollout"] = aggregate_adaptive_telemetry(
            adaptive_decisions
        )
    if bool(config.drop_unsolvable_exit_rows):
        report["config"]["drop_unsolvable_exit_rows"] = True
        report["config"]["pwin_floor_eps"] = float(config.pwin_floor_eps)
    if bool(config.balanced_extraction):
        report["config"]["balanced_extraction"] = True
        report["config"]["ante_stratified_noncombat"] = bool(
            config.ante_stratified_noncombat
        )
        report["config"]["noncombat_exploration_injection"] = bool(
            config.noncombat_exploration_injection
        )
        report["config"]["noncombat_candidates_m"] = int(
            config.noncombat_candidates_m
        )
        report["config"]["cps_max_per_blind"] = int(config.cps_max_per_blind)
        report["config"]["cps_reserved_slots"] = int(config.cps_reserved_slots)
        report["config"]["balanced_combat_frac"] = float(
            config.balanced_combat_frac
        )
    if bool(config.pwin_tie_score_ratio):
        report["config"]["pwin_tie_score_ratio"] = True
        report["config"]["pwin_tie_eps"] = float(config.pwin_tie_eps)
        report["config"]["pwin_tie_se_mult"] = float(config.pwin_tie_se_mult)
        report["config"]["pwin_tie_metric"] = str(config.pwin_tie_metric)
        report["config"]["pwin_tie_clear_rate_min_delta"] = float(
            config.pwin_tie_clear_rate_min_delta
        )
        report["config"]["score_ratio_min_delta"] = float(
            config.score_ratio_min_delta
        )
    if bool(config.cps_single_blind_aux):
        report["config"]["cps_single_blind_aux"] = True
        report["config"]["cps_clear_rate_min_delta"] = float(
            config.cps_clear_rate_min_delta
        )
        report["config"]["cps_clear_rate_z"] = float(config.cps_clear_rate_z)
    return _json_safe(report)


def _public_obs_b64(arr: Any) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    ).decode("ascii")


def _record_from_review(
    index: int,
    review: InflectionReview,
    rollouts_k: int,
    *,
    include_candidate_meta: bool = False,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    include_progress_metrics: bool = False,
    include_aux_fields: bool = False,
    include_r2_fields: bool = False,
    include_review_meta: bool = False,
) -> dict[str, Any]:
    if np is None:
        raise RuntimeError("numpy is required to serialize ExIt records")
    if review.public_obs is None:
        raise ValueError("accepted review is missing public_obs")
    obs = review.public_obs
    digest = public_obs_digest(obs)
    legal_type_mask = _decode_action_type_mask(obs.action_type_mask)
    candidates_json = []
    for cand in review.candidates:
        cand_json = {
            "action": cand.action.to_dict(),
            "mean_pwin": _round_or_none(cand.mean_pwin),
            "se_pwin": _round_or_none(cand.se_pwin),
            "policy_logp": _round_or_none(cand.policy_logp),
            "is_original": bool(cand.is_original),
            "valid": bool(cand.valid),
            "n_rollouts": int(cand.n_rollouts),
            "n_cleared": int(cand.n_cleared),
            "n_lost": int(cand.n_lost),
            "n_aborted": int(cand.n_aborted),
            "aborted_frac": _round_or_none(cand.aborted_frac),
            "n_invalid": int(cand.n_invalid),
            "rollout_seed_ids": list(cand.rollout_seed_ids),
        }
        if include_progress_metrics:
            cand_json["final_score_ratio"] = _round_or_none(cand.final_score_ratio)
            cand_json["clear_rate"] = _round_or_none(cand.clear_rate)
        if include_r2_fields:
            cand_json["init_guard_override"] = int(cand.init_guard_override)
            cand_json["init_guard_override_worlds"] = int(
                cand.init_guard_override_worlds
            )
            cand_json["paired_delta_pwin"] = _round_or_none(cand.paired_delta_pwin)
            cand_json["paired_se_pwin"] = _round_or_none(cand.paired_se_pwin)
            cand_json["paired_lcb_pwin"] = _round_or_none(cand.paired_lcb_pwin)
            cand_json["paired_tilde_delta_pwin"] = _round_or_none(
                cand.paired_tilde_delta_pwin
            )
            cand_json["paired_eb_lambda"] = _round_or_none(cand.paired_eb_lambda)
            cand_json["paired_fold_a_delta"] = _round_or_none(
                cand.paired_fold_a_delta
            )
            cand_json["paired_fold_b_delta"] = _round_or_none(
                cand.paired_fold_b_delta
            )
            cand_json["paired_fold_b_lcb"] = _round_or_none(
                cand.paired_fold_b_lcb
            )
            cand_json["paired_confirmed"] = bool(cand.paired_confirmed)
            cand_json["paired_p_value"] = _round_or_none(cand.paired_p_value)
            cand_json["paired_p_holm"] = _round_or_none(cand.paired_p_holm)
        candidates_json.append(cand_json)
    orig_cand = next(
        (c for c in review.candidates if c.is_original),
        review.candidates[0] if review.candidates else None,
    )
    best_cand = (
        review.candidates[review.best_index]
        if 0 <= int(review.best_index) < len(review.candidates)
        else None
    )
    record = {
        "schema": SCHEMA_EXIT_RECORD,
        "index": int(index),
        "seed_id": validate_exit_train_seed(
            review.seed_id, max_index=int(exit_seed_max_index)
        ),
        "stake": int(review.stake),
        "decision_index": int(review.decision_index),
        "phase": str(review.phase),
        "category": str(review.category),
        "triggers": list(review.triggers),
        "public_obs_digest": digest,
        "public_obs": {
            "global_b64": _public_obs_b64(obs.global_obs),
            "physics_summary_b64": _public_obs_b64(obs.physics_summary),
            "global_dim": int(np.asarray(obs.global_obs).size),
            "physics_summary_dim": int(np.asarray(obs.physics_summary).size),
            "obs_version": obs.obs_version,
        },
        "legal_mask": {
            "action_type_mask": int(obs.action_type_mask),
            "legal_action_types": [
                int(t) for t in np.flatnonzero(legal_type_mask).tolist()
            ],
            "entity_mask_hex": [
                hex(int(x)) for x in np.asarray(obs.entity_mask).reshape(-1)
            ],
            "macro_action_mask": [
                int(x) for x in np.asarray(obs.macro_action_mask).reshape(-1)
            ],
        },
        "orig_action": review.orig_action.to_dict(),
        "best_action": review.best_action.to_dict(),
        "delta_pwin": _round_or_none(review.delta_pwin),
        "z_score": _round_or_none(review.z_score),
        "orig_mean_pwin": _round_or_none(review.orig_mean_pwin),
        "orig_se_pwin": _round_or_none(review.orig_se_pwin),
        "best_mean_pwin": _round_or_none(review.best_mean_pwin),
        "best_se_pwin": _round_or_none(review.best_se_pwin),
        "combined_se": _round_or_none(review.combined_se),
        "orig_aborted_frac": (
            _round_or_none(orig_cand.aborted_frac) if orig_cand is not None else None
        ),
        "best_aborted_frac": (
            _round_or_none(best_cand.aborted_frac) if best_cand is not None else None
        ),
        "reject_reason": review.reject_reason,
        "rollouts_k": int(rollouts_k),
        # Acceptance metadata is always persisted so audit can distinguish
        # accepted-only legacy JSONL records from rejected rows.
        "accepted": bool(review.accepted),
        "is_accepted": bool(review.accepted),
        "candidates": candidates_json,
    }
    if include_candidate_meta:
        record["best_z_score"] = _round_or_none(review.z_score)
        record["candidate_count"] = int(len(review.candidates))
    if include_aux_fields:
        record["aux_accepted"] = bool(review.aux_accepted)
        record["aux_clear_rate_delta"] = _round_or_none(review.aux_clear_rate_delta)
        record["aux_clear_rate_z"] = _round_or_none(review.aux_clear_rate_z)
    if include_r2_fields:
        guard = review.guard_overrides or {}
        record["gate_mode"] = (
            (review.paired_gate or {}).get("gate_mode")
            if review.paired_gate is not None
            else None
        )
        record["paired_gate"] = _json_safe(review.paired_gate)
        record["paired_matrix"] = _json_safe(review.paired_matrix)
        record["repeat_paired_matrix"] = _json_safe(review.repeat_paired_matrix)
        record["guard_overrides"] = _json_safe(guard)
        record["orig_init_guard_override"] = int(
            guard.get("orig_guard_override", 0)
        )
        record["best_init_guard_override"] = int(
            guard.get("init_guard_override", 0)
        )
        record["accepted_init_guard_override"] = int(
            guard.get("accepted_guard_override", 0)
        )
        record["eb"] = {
            "lambda": _round_or_none(review.eb_lambda),
            "tau2": _round_or_none(review.eb_tau2),
            "fold": int(review.eb_fold),
            "tilde_delta": _round_or_none(review.eb_tilde_delta),
        }
        record["row_weight"] = _round_or_none(review.row_weight)
        record["weight_components"] = _json_safe(review.weight_components)
        record["positive"] = bool(review.positive)
        record["positive_kind"] = review.positive_kind
        record["positive_provenance"] = _json_safe(review.positive_provenance)
        record["orig_candidate_index"] = next(
            (i for i, c in enumerate(review.candidates) if c.is_original), 0
        )
    if include_review_meta:
        record["review_meta"] = _json_safe(review.meta)
    return _json_safe(record)


def _dataset_paths(out_path: str | Path) -> tuple[Path, Path]:
    p = Path(out_path)
    if p.suffix.lower() == ".npz":
        return p.with_suffix(".jsonl"), p
    if p.suffix.lower() == ".jsonl":
        return p, p.with_suffix(".npz")
    return Path(str(p) + ".jsonl"), Path(str(p) + ".npz")


def write_exit_dataset(
    reviews: Sequence[InflectionReview],
    out_path: str | Path,
    *,
    include_rejected: bool = False,
    save_all_candidates: bool = False,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    include_progress_metrics: bool = False,
    include_aux_fields: bool = False,
    pool_metrics: Mapping[str, Any] | None = None,
    include_r2_fields: bool | None = None,
    include_review_meta: bool = False,
    extra_record_fields: Mapping[str, Any] | None = None,
    extra_npz_arrays: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write verified ExIt dataset JSONL metadata + NPZ public arrays.

    ``save_all_candidates=True`` opts into the GISE schema: all analyzed
    inflections (accepted and rejected) are saved with the full M-candidate
    action/value/uncertainty/prior arrays. Default False preserves the legacy
    accepted-only hard-CE dataset schema exactly.

    ``pool_metrics`` is an optional pooled-backend metrics mapping; when
    provided, ``pool_guard_overrides`` and its denominator
    ``pool_rollout_worlds`` are persisted as scalar NPZ metadata arrays
    (including 0.0) so the pre-training audit can verify the override rate
    from the dataset itself. Default None preserves the legacy NPZ schema
    exactly.
    """
    if np is None:
        raise RuntimeError("numpy is required to write the ExIt dataset")
    jsonl_path, npz_path = _dataset_paths(out_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if save_all_candidates:
        selected = [r for r in reviews if r.public_obs is not None]
    else:
        selected = [
            r for r in reviews if bool(r.accepted) or (include_rejected and r.public_obs)
        ]
    candidate_max_m = max((len(r.candidates) for r in selected), default=0)
    if include_r2_fields is None:
        include_r2_fields = any(
            r.paired_gate is not None
            or r.positive
            or r.paired_matrix is not None
            or r.weight_components is not None
            for r in selected
        )
    candidate_arrays: dict[str, list[Any]] = {
        "candidate_action_types": [],
        "candidate_entity_slots": [],
        "candidate_card_masks": [],
        "candidate_target_masks": [],
        "candidate_mean_pwin": [],
        "candidate_se_pwin": [],
        "candidate_prior_logp": [],
        "candidate_aborted_frac": [],
        "candidate_valid_mask": [],
        "candidate_count": [],
        "is_accepted": [],
        "best_z_score": [],
    }
    if include_progress_metrics:
        candidate_arrays["candidate_final_score_ratio"] = []
        candidate_arrays["candidate_clear_rate"] = []
    if include_r2_fields:
        candidate_arrays["candidate_paired_delta_pwin"] = []
        candidate_arrays["candidate_paired_se_pwin"] = []
        candidate_arrays["candidate_tilde_delta_pwin"] = []
        candidate_arrays["candidate_eb_lambda"] = []
        candidate_arrays["candidate_init_guard_override"] = []
        candidate_arrays["candidate_fold_a_delta"] = []
        candidate_arrays["candidate_fold_b_delta"] = []
        candidate_arrays["candidate_lcb_fold_b"] = []
        candidate_arrays["candidate_confirmed"] = []
        candidate_arrays["candidate_p_holm"] = []
    records: list[dict[str, Any]] = []
    arrays: dict[str, list[Any]] = {
        "global_obs": [],
        "group_obs": [],
        "cat_ids": [],
        "pad_mask": [],
        "physics_summary": [],
        "action_type_mask": [],
        "entity_mask": [],
        "card_active": [],
        "card_min": [],
        "card_max": [],
        "card_allowed": [],
        "card_forced": [],
        "play_masks": [],
        "play_feats": [],
        "play_counts": [],
        "disc_masks": [],
        "disc_feats": [],
        "disc_counts": [],
        "legal_action_mask": [],
        "macro_action_mask": [],
        "seed_ids": [],
        "phases": [],
        "categories": [],
        "decision_indices": [],
        "stakes": [],
        "orig_action_type": [],
        "orig_entity_slot": [],
        "orig_card_mask": [],
        "orig_target_mask": [],
        "best_action_type": [],
        "best_entity_slot": [],
        "best_card_mask": [],
        "best_target_mask": [],
        "delta_pwin": [],
        "z_score": [],
        "orig_mean_pwin": [],
        "orig_se_pwin": [],
        "best_mean_pwin": [],
        "best_se_pwin": [],
        "accepted": [],
    }
    if include_aux_fields:
        arrays["aux_accepted"] = []
    if include_r2_fields:
        arrays.update(
            {
                "row_weight": [],
                "w_kind": [],
                "w_gate": [],
                "w_eb": [],
                "w_seed": [],
                "w_source": [],
                "w_positive_cap": [],
                "eb_lambda": [],
                "eb_tau2": [],
                "eb_fold": [],
                "eb_tilde_delta": [],
                "positive_row": [],
                "positive_kind": [],
                "pivot_stratum": [],
                "orig_init_guard_override": [],
                "best_init_guard_override": [],
                "accepted_init_guard_override": [],
                "guard_override_total": [],
                "guard_override_evaluated_worlds": [],
                "orig_candidate_index": [],
                "paired_base_k": [],
                "paired_repeat_k": [],
                "gate_best_p_holm": [],
                "gate_best_p_bh": [],
                "gate_selected_index": [],
                "gate_fallback_used": [],
                "gate_tie_break_applied": [],
            }
        )
    for idx, review in enumerate(selected):
        rollouts_k = int(review.candidates[0].n_rollouts) if review.candidates else 0
        record = _record_from_review(
            idx,
            review,
            rollouts_k,
            include_candidate_meta=bool(save_all_candidates),
            exit_seed_max_index=int(exit_seed_max_index),
            include_progress_metrics=bool(include_progress_metrics),
            include_aux_fields=bool(include_aux_fields),
            include_r2_fields=bool(include_r2_fields),
            include_review_meta=bool(include_review_meta),
        )
        if extra_record_fields:
            for key, value in extra_record_fields.items():
                record[str(key)] = _json_safe(value)
        records.append(record)
        if save_all_candidates:
            m = len(review.candidates)
            at_row = np.zeros((candidate_max_m,), dtype=np.uint8)
            es_row = np.zeros((candidate_max_m,), dtype=np.uint8)
            cm_row = np.zeros((candidate_max_m,), dtype=np.uint32)
            tm_row = np.zeros((candidate_max_m,), dtype=np.uint32)
            mean_row = np.zeros((candidate_max_m,), dtype=np.float32)
            se_row = np.zeros((candidate_max_m,), dtype=np.float32)
            prior_row = np.full((candidate_max_m,), np.nan, dtype=np.float32)
            aborted_row = np.zeros((candidate_max_m,), dtype=np.float32)
            valid_row = np.zeros((candidate_max_m,), dtype=np.uint8)
            final_ratio_row = np.zeros((candidate_max_m,), dtype=np.float32)
            clear_rate_row = np.zeros((candidate_max_m,), dtype=np.float32)
            for ci, cand in enumerate(review.candidates):
                at_row[ci] = np.uint8(int(cand.action.action_type))
                es_row[ci] = np.uint8(int(cand.action.entity_slot))
                cm_row[ci] = np.uint32(int(cand.action.card_mask))
                tm_row[ci] = np.uint32(int(cand.action.target_mask))
                mean_row[ci] = np.float32(
                    float(cand.mean_pwin) if math.isfinite(float(cand.mean_pwin)) else 0.0
                )
                se_row[ci] = np.float32(
                    float(cand.se_pwin) if math.isfinite(float(cand.se_pwin)) else 0.0
                )
                if cand.policy_logp is not None and math.isfinite(float(cand.policy_logp)):
                    prior_row[ci] = np.float32(float(cand.policy_logp))
                aborted_row[ci] = np.float32(
                    float(cand.aborted_frac)
                    if math.isfinite(float(cand.aborted_frac))
                    else 0.0
                )
                valid_row[ci] = np.uint8(1 if bool(cand.valid) else 0)
                if include_progress_metrics:
                    final_ratio_row[ci] = np.float32(
                        float(cand.final_score_ratio)
                        if cand.final_score_ratio is not None
                        and math.isfinite(float(cand.final_score_ratio))
                        else 0.0
                    )
                    clear_rate_row[ci] = np.float32(
                        float(cand.clear_rate)
                        if cand.clear_rate is not None
                        and math.isfinite(float(cand.clear_rate))
                        else 0.0
                    )
            candidate_arrays["candidate_action_types"].append(at_row)
            candidate_arrays["candidate_entity_slots"].append(es_row)
            candidate_arrays["candidate_card_masks"].append(cm_row)
            candidate_arrays["candidate_target_masks"].append(tm_row)
            candidate_arrays["candidate_mean_pwin"].append(mean_row)
            candidate_arrays["candidate_se_pwin"].append(se_row)
            candidate_arrays["candidate_prior_logp"].append(prior_row)
            candidate_arrays["candidate_aborted_frac"].append(aborted_row)
            candidate_arrays["candidate_valid_mask"].append(valid_row)
            candidate_arrays["candidate_count"].append(np.int32(m))
            candidate_arrays["is_accepted"].append(np.uint8(1 if review.accepted else 0))
            candidate_arrays["best_z_score"].append(
                np.float32(float(review.z_score) if math.isfinite(float(review.z_score)) else 0.0)
            )
            if include_progress_metrics:
                candidate_arrays["candidate_final_score_ratio"].append(
                    final_ratio_row
                )
                candidate_arrays["candidate_clear_rate"].append(clear_rate_row)
            if include_r2_fields:
                def _f32_row(values: Sequence[float | None]) -> np.ndarray:
                    out = np.zeros((candidate_max_m,), dtype=np.float32)
                    for ii, v in enumerate(values):
                        if v is not None and math.isfinite(float(v)):
                            out[ii] = np.float32(float(v))
                    return out

                candidate_arrays["candidate_paired_delta_pwin"].append(
                    _f32_row([c.paired_delta_pwin for c in review.candidates])
                )
                candidate_arrays["candidate_paired_se_pwin"].append(
                    _f32_row([c.paired_se_pwin for c in review.candidates])
                )
                candidate_arrays["candidate_tilde_delta_pwin"].append(
                    _f32_row([c.paired_tilde_delta_pwin for c in review.candidates])
                )
                candidate_arrays["candidate_eb_lambda"].append(
                    _f32_row([c.paired_eb_lambda for c in review.candidates])
                )
                ig_row = np.zeros((candidate_max_m,), dtype=np.uint8)
                fold_a_row = np.zeros((candidate_max_m,), dtype=np.float32)
                fold_b_row = np.zeros((candidate_max_m,), dtype=np.float32)
                lcb_b_row = np.zeros((candidate_max_m,), dtype=np.float32)
                conf_row = np.zeros((candidate_max_m,), dtype=np.uint8)
                pholm_row = np.zeros((candidate_max_m,), dtype=np.float32)
                for ci, cand in enumerate(review.candidates):
                    ig_row[ci] = np.uint8(1 if int(cand.init_guard_override) > 0 else 0)
                    fold_a_row[ci] = np.float32(
                        float(cand.paired_fold_a_delta)
                        if cand.paired_fold_a_delta is not None
                        and math.isfinite(float(cand.paired_fold_a_delta))
                        else 0.0
                    )
                    fold_b_row[ci] = np.float32(
                        float(cand.paired_fold_b_delta)
                        if cand.paired_fold_b_delta is not None
                        and math.isfinite(float(cand.paired_fold_b_delta))
                        else 0.0
                    )
                    lcb_b_row[ci] = np.float32(
                        float(cand.paired_fold_b_lcb)
                        if cand.paired_fold_b_lcb is not None
                        and math.isfinite(float(cand.paired_fold_b_lcb))
                        else 0.0
                    )
                    conf_row[ci] = np.uint8(1 if bool(cand.paired_confirmed) else 0)
                    pholm_row[ci] = np.float32(
                        float(cand.paired_p_holm)
                        if cand.paired_p_holm is not None
                        and math.isfinite(float(cand.paired_p_holm))
                        else 1.0
                    )
                candidate_arrays["candidate_init_guard_override"].append(ig_row)
                candidate_arrays["candidate_fold_a_delta"].append(fold_a_row)
                candidate_arrays["candidate_fold_b_delta"].append(fold_b_row)
                candidate_arrays["candidate_lcb_fold_b"].append(lcb_b_row)
                candidate_arrays["candidate_confirmed"].append(conf_row)
                candidate_arrays["candidate_p_holm"].append(pholm_row)
        obs = review.public_obs
        assert obs is not None
        arrays["global_obs"].append(np.asarray(obs.global_obs, dtype=np.float32))
        arrays["group_obs"].append(np.asarray(obs.group_obs, dtype=np.float32))
        arrays["cat_ids"].append(np.asarray(obs.cat_ids, dtype=np.int64))
        arrays["pad_mask"].append(np.asarray(obs.pad_mask, dtype=np.uint8))
        arrays["physics_summary"].append(
            np.asarray(obs.physics_summary, dtype=np.float32)
        )
        arrays["action_type_mask"].append(np.uint32(obs.action_type_mask))
        arrays["entity_mask"].append(np.asarray(obs.entity_mask, dtype=np.uint64))
        arrays["card_active"].append(np.asarray(obs.card_active, dtype=np.uint8))
        arrays["card_min"].append(np.asarray(obs.card_min, dtype=np.uint8))
        arrays["card_max"].append(np.asarray(obs.card_max, dtype=np.uint8))
        arrays["card_allowed"].append(np.asarray(obs.card_allowed, dtype=np.uint32))
        arrays["card_forced"].append(np.asarray(obs.card_forced, dtype=np.uint32))
        arrays["play_masks"].append(np.asarray(obs.play_masks, dtype=np.uint16))
        arrays["play_feats"].append(np.asarray(obs.play_feats, dtype=np.float32))
        arrays["play_counts"].append(np.int32(int(obs.play_counts)))
        arrays["disc_masks"].append(np.asarray(obs.disc_masks, dtype=np.uint16))
        arrays["disc_feats"].append(np.asarray(obs.disc_feats, dtype=np.float32))
        arrays["disc_counts"].append(np.int32(int(obs.disc_counts)))
        arrays["legal_action_mask"].append(
            _decode_action_type_mask(obs.action_type_mask).astype(np.uint8)
        )
        arrays["macro_action_mask"].append(
            np.asarray(obs.macro_action_mask, dtype=np.uint8)
        )
        arrays["seed_ids"].append(str(review.seed_id))
        arrays["phases"].append(str(review.phase))
        arrays["categories"].append(str(review.category))
        arrays["decision_indices"].append(np.int64(review.decision_index))
        arrays["stakes"].append(np.int64(review.stake))
        arrays["orig_action_type"].append(np.uint8(review.orig_action.action_type))
        arrays["orig_entity_slot"].append(np.uint8(review.orig_action.entity_slot))
        arrays["orig_card_mask"].append(np.uint32(review.orig_action.card_mask))
        arrays["orig_target_mask"].append(np.uint32(review.orig_action.target_mask))
        arrays["best_action_type"].append(np.uint8(review.best_action.action_type))
        arrays["best_entity_slot"].append(np.uint8(review.best_action.entity_slot))
        arrays["best_card_mask"].append(np.uint32(review.best_action.card_mask))
        arrays["best_target_mask"].append(np.uint32(review.best_action.target_mask))
        arrays["delta_pwin"].append(np.float64(review.delta_pwin))
        arrays["z_score"].append(np.float64(review.z_score))
        arrays["orig_mean_pwin"].append(np.float64(review.orig_mean_pwin))
        arrays["orig_se_pwin"].append(np.float64(review.orig_se_pwin))
        arrays["best_mean_pwin"].append(np.float64(review.best_mean_pwin))
        arrays["best_se_pwin"].append(np.float64(review.best_se_pwin))
        arrays["accepted"].append(np.uint8(1 if review.accepted else 0))
        if include_aux_fields:
            arrays["aux_accepted"].append(
                np.uint8(1 if review.aux_accepted else 0)
            )
        if include_r2_fields:
            wc = review.weight_components or {}
            guard = review.guard_overrides or {}
            arrays["row_weight"].append(np.float32(float(review.row_weight)))
            arrays["w_kind"].append(np.float32(float(wc.get("w_kind", 1.0))))
            arrays["w_gate"].append(np.float32(float(wc.get("w_gate", 1.0))))
            arrays["w_eb"].append(np.float32(float(wc.get("w_eb", review.eb_lambda))))
            arrays["w_seed"].append(np.float32(float(wc.get("w_seed", 1.0))))
            arrays["w_source"].append(np.float32(float(wc.get("w_source", 1.0))))
            arrays["w_positive_cap"].append(
                np.float32(float(wc.get("w_positive_cap", 1.0)))
            )
            arrays["eb_lambda"].append(np.float32(float(review.eb_lambda)))
            arrays["eb_tau2"].append(np.float32(float(review.eb_tau2)))
            arrays["eb_fold"].append(np.int32(int(review.eb_fold)))
            arrays["eb_tilde_delta"].append(
                np.float64(
                    float(review.eb_tilde_delta)
                    if review.eb_tilde_delta is not None
                    and math.isfinite(float(review.eb_tilde_delta))
                    else 0.0
                )
            )
            arrays["positive_row"].append(np.uint8(1 if review.positive else 0))
            arrays["positive_kind"].append(str(review.positive_kind or ""))
            prov = review.positive_provenance or {}
            arrays["pivot_stratum"].append(str(prov.get("stratum", "")))
            arrays["orig_init_guard_override"].append(
                np.uint8(int(guard.get("orig_guard_override", 0)))
            )
            arrays["best_init_guard_override"].append(
                np.uint8(int(guard.get("init_guard_override", 0)))
            )
            arrays["accepted_init_guard_override"].append(
                np.uint8(int(guard.get("accepted_guard_override", 0)))
            )
            arrays["guard_override_total"].append(
                np.int32(int(guard.get("total_guard_overrides", 0)))
            )
            arrays["guard_override_evaluated_worlds"].append(
                np.int32(int(guard.get("evaluated_worlds", 0)))
            )
            arrays["orig_candidate_index"].append(
                np.int32(
                    next(
                        (i for i, c in enumerate(review.candidates) if c.is_original),
                        0,
                    )
                )
            )
            arrays["paired_base_k"].append(
                np.int32(
                    len(review.paired_matrix[0])
                    if isinstance(review.paired_matrix, list)
                    and review.paired_matrix
                    and isinstance(review.paired_matrix[0], list)
                    else int(rollouts_k)
                )
            )
            arrays["paired_repeat_k"].append(
                np.int32(
                    len(review.repeat_paired_matrix[0])
                    if isinstance(review.repeat_paired_matrix, list)
                    and review.repeat_paired_matrix
                    and isinstance(review.repeat_paired_matrix[0], list)
                    else 0
                )
            )
            pg = review.paired_gate or {}
            pg_cands = pg.get("candidates", []) if isinstance(pg, Mapping) else []
            sel_idx = pg.get("selected_index")
            best_row = None
            if sel_idx is not None:
                for rr in pg_cands:
                    if int(rr.get("candidate_index", -1)) == int(sel_idx):
                        best_row = rr
                        break
            if best_row is None and 0 <= int(review.best_index) < len(review.candidates):
                best_ci = int(review.best_index)
                for rr in pg_cands:
                    if int(rr.get("candidate_index", -1)) == best_ci:
                        best_row = rr
                        break
            p_holm_val = 1.0
            p_bh_val = 1.0
            if isinstance(best_row, Mapping):
                try:
                    p_holm_val = float(best_row.get("p_holm", 1.0))
                except (TypeError, ValueError):
                    p_holm_val = 1.0
                try:
                    p_bh_val = float(best_row.get("q_bh", 1.0))
                except (TypeError, ValueError):
                    p_bh_val = 1.0
                if not math.isfinite(p_holm_val):
                    p_holm_val = 1.0
                if not math.isfinite(p_bh_val):
                    p_bh_val = 1.0
            arrays["gate_best_p_holm"].append(np.float32(p_holm_val))
            arrays["gate_best_p_bh"].append(np.float32(p_bh_val))
            arrays["gate_selected_index"].append(
                np.int32(int(sel_idx) if sel_idx is not None else -1)
            )
            arrays["gate_fallback_used"].append(
                np.uint8(1 if bool(pg.get("fallback_used", False)) else 0)
            )
            arrays["gate_tie_break_applied"].append(
                np.uint8(1 if bool(review.tie_break_applied) else 0)
            )
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
    npz_payload: dict[str, Any] = {
        "schema": np.asarray(SCHEMA_EXIT_DATASET),
        "n_records": np.asarray(len(records), dtype=np.int64),
    }
    if pool_metrics is not None:
        def _metric_nonneg_float(key: str) -> float:
            value = 0.0
            if isinstance(pool_metrics, Mapping):
                raw = pool_metrics.get(key, 0.0)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    candidate = float(raw)
                    if math.isfinite(candidate) and candidate >= 0.0:
                        value = candidate
            return value

        npz_payload["pool_guard_overrides"] = np.asarray(
            _metric_nonneg_float("pool_guard_overrides"), dtype=np.float64
        )
        npz_payload["pool_rollout_worlds"] = np.asarray(
            _metric_nonneg_float("pool_rollout_worlds"), dtype=np.float64
        )
    if save_all_candidates:
        arrays.update(candidate_arrays)
    for key, values in arrays.items():
        if not values:
            if key in (
                "seed_ids",
                "phases",
                "categories",
                "positive_kind",
                "pivot_stratum",
            ):
                npz_payload[key] = np.asarray([], dtype="<U1")
            elif key in ("action_type_mask",):
                npz_payload[key] = np.asarray([], dtype=np.uint32)
            elif key in ("entity_mask",):
                npz_payload[key] = np.zeros((0, NUM_POINTER_ACTION_TYPES), dtype=np.uint64)
            elif key == "legal_action_mask":
                npz_payload[key] = np.zeros(
                    (0, NUM_POINTER_ACTION_TYPES), dtype=np.uint8
                )
            elif key == "macro_action_mask":
                npz_payload[key] = np.zeros((0, NUM_MACRO_ACTIONS), dtype=np.uint8)
            elif key.startswith("candidate_"):
                if key in (
                    "candidate_mean_pwin",
                    "candidate_se_pwin",
                    "candidate_prior_logp",
                    "candidate_aborted_frac",
                    "candidate_final_score_ratio",
                    "candidate_clear_rate",
                    "candidate_paired_delta_pwin",
                    "candidate_paired_se_pwin",
                    "candidate_tilde_delta_pwin",
                    "candidate_eb_lambda",
                    "candidate_fold_a_delta",
                    "candidate_fold_b_delta",
                    "candidate_lcb_fold_b",
                    "candidate_p_holm",
                ):
                    npz_payload[key] = np.zeros((0, 0), dtype=np.float32)
                elif key == "candidate_count":
                    npz_payload[key] = np.zeros((0,), dtype=np.int32)
                elif key in (
                    "candidate_valid_mask",
                    "candidate_action_types",
                    "candidate_entity_slots",
                    "candidate_init_guard_override",
                    "candidate_confirmed",
                ):
                    npz_payload[key] = np.zeros((0, 0), dtype=np.uint8)
                elif key in ("candidate_card_masks", "candidate_target_masks"):
                    npz_payload[key] = np.zeros((0, 0), dtype=np.uint32)
                elif key == "best_z_score":
                    npz_payload[key] = np.zeros((0,), dtype=np.float32)
                else:
                    npz_payload[key] = np.zeros((0,), dtype=np.uint8)
            elif key in ("eb_tilde_delta", "guard_override_evaluated_worlds"):
                npz_payload[key] = np.zeros((0,), dtype=np.float64)
            elif key in ("eb_fold", "guard_override_total", "orig_candidate_index", "paired_base_k", "paired_repeat_k"):
                npz_payload[key] = np.zeros((0,), dtype=np.int32)
            elif key in ("row_weight", "w_kind", "w_gate", "w_eb", "w_seed", "w_source", "w_positive_cap", "eb_lambda", "eb_tau2", "gate_best_p_holm", "gate_best_p_bh"):
                npz_payload[key] = np.zeros((0,), dtype=np.float32)
            elif key in ("gate_selected_index",):
                npz_payload[key] = np.zeros((0,), dtype=np.int32)
            elif key in ("positive_row", "orig_init_guard_override", "best_init_guard_override", "accepted_init_guard_override", "gate_fallback_used", "gate_tie_break_applied"):
                npz_payload[key] = np.zeros((0,), dtype=np.uint8)
            elif key == "aux_accepted":
                npz_payload[key] = np.zeros((0,), dtype=np.uint8)
            else:
                npz_payload[key] = np.asarray([], dtype=np.float64)
        else:
            npz_payload[key] = np.stack(values, axis=0)
    if include_r2_fields and selected:
        max_k = 0
        for r in selected:
            pm = r.paired_matrix
            if isinstance(pm, list) and pm and isinstance(pm[0], (list, tuple)):
                max_k = max(max_k, len(pm[0]))
        total_elems = len(selected) * max(1, candidate_max_m) * max(1, max_k)
        if max_k > 0 and total_elems <= 5_000_000:
            mat_rows = []
            for r in selected:
                row_arr = np.zeros((max(1, candidate_max_m), max_k), dtype=np.float32)
                pm = r.paired_matrix
                if isinstance(pm, list):
                    for ci, vals in enumerate(pm[:candidate_max_m]):
                        if isinstance(vals, (list, tuple)):
                            n_copy = min(len(vals), max_k)
                            row_arr[ci, :n_copy] = np.asarray(
                                vals[:n_copy], dtype=np.float32
                            )
                mat_rows.append(row_arr)
            npz_payload["paired_matrix"] = np.stack(mat_rows, axis=0)
            rep_k = 0
            for r in selected:
                rpm = r.repeat_paired_matrix
                if isinstance(rpm, list) and rpm and isinstance(rpm[0], (list, tuple)):
                    rep_k = max(rep_k, len(rpm[0]))
            if rep_k > 0 and len(selected) * max(1, candidate_max_m) * rep_k <= 5_000_000:
                rep_rows = []
                for r in selected:
                    row_arr = np.zeros((max(1, candidate_max_m), rep_k), dtype=np.float32)
                    rpm = r.repeat_paired_matrix
                    if isinstance(rpm, list):
                        for ci, vals in enumerate(rpm[:candidate_max_m]):
                            if isinstance(vals, (list, tuple)):
                                nc = min(len(vals), rep_k)
                                row_arr[ci, :nc] = np.asarray(vals[:nc], dtype=np.float32)
                    rep_rows.append(row_arr)
                npz_payload["repeat_paired_matrix"] = np.stack(rep_rows, axis=0)
    if extra_npz_arrays:
        for key, value in extra_npz_arrays.items():
            normalized_key = str(key)
            if normalized_key in npz_payload:
                raise ValueError(
                    f"extra_npz_arrays key collides with base ExIt NPZ key {normalized_key!r}"
                )
            npz_payload[normalized_key] = np.asarray(value)
    np.savez_compressed(npz_path, **npz_payload)
    return {"jsonl": jsonl_path, "npz": npz_path}


def load_exit_dataset(
    out_path: str | Path,
) -> dict[str, Any]:
    """Load a written ExIt dataset (JSONL records + NPZ arrays).

    Both components are required parts of a written dataset pair: a missing
    JSONL or NPZ file raises ``FileNotFoundError``, and malformed JSONL/NPZ
    content raises a file/line-context ``ValueError``. Callers needing only one
    component should read that file directly instead of relying on silent
    partial loads.
    """
    if np is None:
        raise RuntimeError("numpy is required to load the ExIt dataset")
    jsonl_path, npz_path = _dataset_paths(out_path)
    missing_files = [
        p for p in (jsonl_path, npz_path) if not p.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "ExIt dataset is missing required file(s): "
            + ", ".join(p.name for p in missing_files)
        )
    records: list[dict[str, Any]] = []
    try:
        jsonl_text = jsonl_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"failed to read ExIt dataset JSONL {jsonl_path.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    for line_no, line in enumerate(jsonl_text.splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            record = json.loads(text)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                f"ExIt dataset JSONL {jsonl_path.name}:{line_no}: invalid JSON: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise ValueError(
                f"ExIt dataset JSONL {jsonl_path.name}:{line_no}: record must be a "
                f"JSON object, got {type(record).__name__}"
            )
        if record.get("schema") != SCHEMA_EXIT_RECORD:
            raise ValueError(
                f"ExIt dataset JSONL {jsonl_path.name}:{line_no}: unsupported schema "
                f"{record.get('schema')!r} (expected {SCHEMA_EXIT_RECORD!r})"
            )
        records.append(record)
    arrays: dict[str, Any] = {}
    try:
        with npz_path.open("rb") as fh:
            with np.load(fh, allow_pickle=False) as payload:
                for key in payload.files:
                    arrays[key] = payload[key]
    except Exception as exc:
        raise ValueError(
            f"failed to load ExIt dataset NPZ {npz_path.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if "schema" not in arrays:
        raise ValueError(
            f"ExIt dataset NPZ {npz_path.name}: missing required 'schema' array"
        )
    schema_arr = np.asarray(arrays["schema"])
    if schema_arr.size != 1 or schema_arr.dtype.kind not in ("U", "S"):
        raise ValueError(
            f"ExIt dataset NPZ {npz_path.name}: invalid schema array "
            f"(shape={schema_arr.shape}, dtype={schema_arr.dtype})"
        )
    schema_val = str(schema_arr.reshape(-1)[0])
    if schema_val not in (SCHEMA_EXIT_DATASET, SCHEMA_EXIT_RECORD):
        raise ValueError(
            f"ExIt dataset NPZ {npz_path.name}: unsupported schema {schema_val!r} "
            f"(expected {SCHEMA_EXIT_DATASET!r})"
        )
    if "n_records" in arrays:
        n_arr = np.asarray(arrays["n_records"])
        if n_arr.ndim > 1 or n_arr.size != 1 or n_arr.dtype.kind not in "iu":
            raise ValueError(
                f"ExIt dataset NPZ {npz_path.name}: n_records must be a scalar "
                f"integer, got shape={n_arr.shape} dtype={n_arr.dtype}"
            )
        if int(n_arr.reshape(-1)[0]) < 0:
            raise ValueError(
                f"ExIt dataset NPZ {npz_path.name}: n_records must be >= 0"
            )
    return {
        "jsonl_path": jsonl_path,
        "npz_path": npz_path,
        "records": records,
        "arrays": arrays,
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def partition_unsolvable_exit_reviews(
    reviews: Sequence[InflectionReview],
    *,
    drop_unsolvable: bool,
) -> tuple[list[InflectionReview], list[InflectionReview]]:
    """Split reviews into (kept_for_exit_policy_dataset, dropped_unsolvable).

    Only ExIt policy learning rows are filtered; GRVC calibration and PPO
    critic/value training do not consume this list and are never modified.
    """
    if not bool(drop_unsolvable):
        return list(reviews), []
    kept: list[InflectionReview] = []
    dropped: list[InflectionReview] = []
    for review in reviews:
        category = str(review.category)
        is_combat = bool(
            str(review.phase) == "selecting_hand"
            and category not in NON_COMBAT_CATEGORIES
            and category in COMBAT_CATEGORIES
        )
        if is_combat and bool(review.unsolvable_blind):
            dropped.append(review)
        else:
            kept.append(review)
    return kept, dropped


def run_postgame_review(
    *,
    config: ReviewConfig,
    checkpoint: str | Path,
    out_dataset: str | Path,
    out_report: str | Path,
    timing_out: dict[str, float] | None = None,
    metrics_out: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute the full lost-game review pipeline and persist report + dataset."""
    _require_torch_deps()
    config.validate()
    if metrics_out is not None:
        metrics_out.clear()
        for key in (
            "pool_total_capacity",
            "pool_avg_slot_occupancy_pct",
            "pool_peak_active_slots",
            "pool_peak_slot_occupancy_pct",
            "pool_min_slot_occupancy_pct",
            "pool_guard_overrides",
            "pool_rollout_worlds",
        ):
            metrics_out[key] = 0.0
    if timing_out is not None:
        timing_out.clear()
        for key in (
            "phase1_eval_s",
            "replay_extract_s",
            "pool_driver_s",
            "rust_step_s",
            "h2d_s",
            "forward_s",
            "sample_s",
            "d2h_s",
            "decode_s",
            "phase2_total_s",
        ):
            timing_out[key] = 0.0
    torch.set_num_threads(max(1, int(config.torch_threads)))
    dev_str = str(config.device).strip().lower()
    device = torch.device(dev_str)
    model, _cfg, obs_version, physics_skip, physics_skip_dim = load_review_model(
        checkpoint, use_ema=bool(config.use_ema), device=dev_str
    )
    t_phase1 = time.perf_counter()
    outcomes = _run_seed_outcomes(
        model=model,
        cfg=config,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
    )
    if timing_out is not None:
        timing_out["phase1_eval_s"] = time.perf_counter() - t_phase1
    lost_rows = [row for row in outcomes if not bool(row.get("won", False))]
    lost_rows.sort(key=lambda row: int(str(row.get("seed", "")).split("_")[-1]))
    reviews: list[InflectionReview] = []
    review_stats: dict[str, Any] = {}
    t_phase2 = time.perf_counter()
    if str(config.rollout_engine).strip().lower() == "pool":
        reviews = _replay_lost_seeds_pooled(
            model=model,
            cfg=config,
            lost_rows=lost_rows,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
            device=device,
            timing=timing_out,
            metrics=metrics_out,
            review_stats_out=review_stats,
        )
    else:
        for row in lost_rows:
            if len(reviews) >= int(config.max_inflections):
                break
            seed = validate_exit_train_seed(
                str(row.get("seed", "")), max_index=int(config.exit_seed_max_index)
            )
            seed_index = int(seed[len(EXIT_TRAIN_PREFIX) :])
            per_seed_cap = min(
                int(config.max_inflections_per_seed),
                int(config.max_inflections) - len(reviews),
            )
            seed_reviews = _replay_lost_seed(
                model=model,
                cfg=config,
                seed_index=seed_index,
                expected_seed=seed,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                device=device,
                remaining_budget=per_seed_cap,
            )
            reviews.extend(seed_reviews)
    if timing_out is not None:
        timing_out["phase2_total_s"] = time.perf_counter() - t_phase2
    # --- R2 winning-run positive mining (Gen1 default OFF; opt-in config) ---
    if bool(config.positive_mining):
        won_rows = [row for row in outcomes if bool(row.get("won", False))]
        won_rows.sort(key=lambda row: int(str(row.get("seed", "")).split("_")[-1]))
        pos_stats: dict[str, Any] = {
            "enabled": True,
            "winning_seeds": int(len(won_rows)),
            "row_share_cap": float(config.positive_row_share_cap),
            "selected_for_eval": 0,
            "accepted_positive": 0,
            "discarded_positive": 0,
            "accepted_corrective": 0,
            "accepted_confirmed_original": 0,
            "accepted_positive_pre_prune": 0,
            "pruned_positive_rows": 0,
            "prune_reasons": {},
            "pruned_clusters": [],
            "post_prune_clusters": [],
            "repeat_k": int(config.positive_repeat_k),
            "gen1_enabled": bool(config.positive_gen1_enabled),
            "curriculum_warmup": int(config.positive_curriculum_warmup),
            "curriculum_ramp": int(config.positive_curriculum_ramp),
            "curriculum_target": float(config.positive_curriculum_target),
        }
        neg_count = (
            int(len(reviews))
            if bool(config.save_all_candidates)
            else int(sum(1 for r in reviews if r.accepted))
        )
        cap = float(config.positive_row_share_cap)
        if cap <= 0.0 or neg_count <= 0:
            budget = 0
            pos_stats["budget_reason"] = (
                "no_negative_rows" if neg_count <= 0 else "row_share_cap_zero"
            )
        elif cap >= 1.0:
            budget = int(config.positive_max_inflections)
            pos_stats["budget_reason"] = "uncapped"
        else:
            budget = int(
                math.floor(
                    float(neg_count) * cap / max(1.0e-9, 1.0 - cap)
                )
            )
            budget = min(budget, int(config.positive_max_inflections))
            pos_stats["budget_reason"] = "negative_row_share_cap"
        pos_stats["positive_row_budget"] = int(budget)
        accepted_pos: list[InflectionReview] = []
        if budget > 0 and won_rows:
            events, pass1_stats = _collect_winning_positive_events_pooled(
                model=model,
                cfg=config,
                won_rows=won_rows,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                device=device,
                timing=timing_out,
            )
            selected_events, select_stats = select_positive_pivot_events(
                events,
                max_rows=int(budget),
                per_seed_cap=int(config.positive_max_per_seed),
                ante_cap=float(config.positive_ante_stratum_cap),
                exit_seed_max_index=int(config.exit_seed_max_index),
            )
            pre_kept, pre_gate_stats = apply_positive_quality_gates(
                selected_events,
                min_cluster_visit=int(config.positive_min_cluster_visit),
                min_distinct_seed_support=int(
                    config.positive_min_distinct_seed_support
                ),
                min_confirmed_seed_support=int(
                    config.positive_min_confirmed_seed_support
                ),
                confirmed_reviews=None,
            )
            pos_stats["extract"] = _json_safe(pass1_stats)
            pos_stats["select"] = _json_safe(select_stats)
            pos_stats["quality_pre"] = _json_safe(pre_gate_stats)
            pos_stats["selected_for_eval"] = int(len(pre_kept))
            accepted_pos, eval_stats = _evaluate_positive_selected_pooled(
                model=model,
                cfg=config,
                selected_events=pre_kept,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                device=device,
                timing=timing_out,
                metrics=metrics_out,
            )
            pos_stats["eval"] = _json_safe(eval_stats)
            # Confirmed-seed support gate (per cluster) after evaluation.
            if accepted_pos:
                cluster_confirmed: dict[tuple[Any, ...], set[str]] = {}
                cluster_of: list[tuple[Any, ...]] = []
                for rev in accepted_pos:
                    prov = rev.positive_provenance or {}
                    stratum = str(prov.get("stratum") or "other")
                    at = int(rev.orig_action.action_type)
                    ante_b = _ante_bucket_for_positive(prov.get("ante", 1))
                    ck = (stratum, f"action_{at}", ante_b)
                    cluster_of.append(ck)
                    cluster_confirmed.setdefault(ck, set()).add(str(rev.seed_id))
                min_conf = int(config.positive_min_confirmed_seed_support)
                kept_reviews: list[InflectionReview] = []
                conf_dropped = 0
                for rev, ck in zip(accepted_pos, cluster_of, strict=True):
                    if len(cluster_confirmed.get(ck, set())) >= min_conf:
                        kept_reviews.append(rev)
                    else:
                        conf_dropped += 1
                pos_stats["quality_confirmed_dropped"] = int(conf_dropped)
                accepted_pos = kept_reviews
        if accepted_pos:
            # Enforce positive row share cap over final combined dataset rows.
            neg_dataset_rows = (
                int(len(reviews))
                if bool(config.save_all_candidates)
                else int(sum(1 for r in reviews if r.accepted))
            )
            max_pos = (
                neg_dataset_rows
                if cap >= 1.0
                else int(
                    math.floor(
                        float(neg_dataset_rows) * cap / max(1.0e-9, 1.0 - cap)
                    )
                )
            )
            accepted_pos = accepted_pos[: max(0, max_pos)]
            # Final audit-parity cluster pruning: remove whole accepted positive
            # clusters whose final support fails exit_dataset_audit.py criteria
            # (visit>=3, distinct seeds>=3, confirmed seeds>=2 at minimum).
            audit_defaults = ExitDatasetAuditThresholds()
            prune_min_visit = max(
                int(config.positive_min_cluster_visit),
                int(audit_defaults.positive_min_cluster_visit),
            )
            prune_min_seeds = max(
                int(config.positive_min_distinct_seed_support),
                int(audit_defaults.positive_min_distinct_seed_support),
            )
            prune_min_confirmed = max(
                int(config.positive_min_confirmed_seed_support),
                int(audit_defaults.positive_min_confirmed_seed_support),
            )
            accepted_pos_pre_prune = int(len(accepted_pos))
            accepted_pos, prune_stats = prune_positive_rows_for_audit(
                accepted_pos,
                min_cluster_visit=prune_min_visit,
                min_distinct_seed_support=prune_min_seeds,
                min_confirmed_seed_support=prune_min_confirmed,
            )
            pos_stats["accepted_positive_pre_prune"] = accepted_pos_pre_prune
            pos_stats["pruned_positive_rows"] = int(
                prune_stats["pruned_positive_rows"]
            )
            pos_stats["prune_reasons"] = _json_safe(
                prune_stats["prune_reasons"]
            )
            pos_stats["pruned_clusters"] = _json_safe(
                prune_stats["pruned_clusters"]
            )
            pos_stats["post_prune_clusters"] = _json_safe(
                prune_stats["kept_clusters"]
            )
            pos_stats["pruning"] = _json_safe(prune_stats)
            reviews.extend(accepted_pos)
        pos_stats["accepted_positive"] = int(len(accepted_pos))
        pos_stats["accepted_corrective"] = int(
            sum(1 for r in accepted_pos if r.positive_kind == "corrective")
        )
        pos_stats["accepted_confirmed_original"] = int(
            sum(1 for r in accepted_pos if r.positive_kind == "confirmed_original")
        )
        pos_stats["discarded_positive"] = int(
            pos_stats.get("eval", {}).get("discarded_positive", 0)
        )
        total_rows = len(reviews)
        pos_rows = len(accepted_pos)
        pos_stats["final_positive_rows"] = int(pos_rows)
        pos_stats["final_total_rows"] = int(total_rows)
        pos_stats["final_positive_row_share"] = (
            float(pos_rows) / float(total_rows) if total_rows > 0 else 0.0
        )
        pos_stats["all_discarded"] = bool(
            bool(config.positive_mining)
            and pos_stats.get("selected_for_eval", 0) > 0
            and pos_rows == 0
        )
        review_stats["positive_mining"] = pos_stats
    # --- R2 seed-grouped OOF EB shrinkage & row weights ---
    reviews, weight_stats = assign_review_eb_and_row_weights(
        reviews,
        folds=int(config.eb_folds),
        min_rows_mom=int(config.eb_min_rows_mom),
        tau0=float(config.eb_tau0),
        seed_weight_cap=float(config.seed_weight_cap),
        positive_weight_share_target=float(config.positive_weight_share_target),
        positive_weight_share_cap=float(config.positive_weight_share_cap),
        enable_eb=bool(config.eb_shrinkage),
    )
    review_stats["weights"] = weight_stats
    dataset_reviews, dropped_reviews = partition_unsolvable_exit_reviews(
        reviews, drop_unsolvable=bool(config.drop_unsolvable_exit_rows)
    )
    unsolvable_dropped = len(dropped_reviews)
    dataset_paths = write_exit_dataset(
        dataset_reviews,
        out_dataset,
        save_all_candidates=bool(config.save_all_candidates),
        exit_seed_max_index=int(config.exit_seed_max_index),
        include_progress_metrics=bool(
            config.pwin_tie_score_ratio or config.cps_single_blind_aux
        ),
        include_aux_fields=bool(config.cps_single_blind_aux),
        pool_metrics=metrics_out,
        include_r2_fields=True,
    )
    report = build_autopsy_report(
        config=config,
        outcomes=outcomes,
        reviews=reviews,
        checkpoint_name=Path(str(checkpoint)).name,
        obs_version=obs_version,
    )
    report["dataset"] = {
        "jsonl": dataset_paths["jsonl"].name,
        "npz": dataset_paths["npz"].name,
        "records": int(len([r for r in dataset_reviews if r.accepted])),
    }
    if metrics_out is not None:
        report["pool_metrics"] = _json_safe(
            {str(key): float(value) for key, value in metrics_out.items()}
        )
    if bool(config.balanced_extraction):
        balanced_stats = dict(review_stats)
        if not reviews and "lost_seeds_total" not in balanced_stats:
            balanced_stats["lost_seeds_total"] = int(len(lost_rows))
        report["balanced_extraction"] = _json_safe(balanced_stats)
    if "positive_mining" in review_stats:
        report["positive_mining"] = _json_safe(review_stats["positive_mining"])
    if "weights" in review_stats:
        report["eb_weights"] = _json_safe(review_stats["weights"])
        pg = report.get("paired_gate")
        if isinstance(pg, dict):
            pg["weights_summary"] = _json_safe(review_stats["weights"])
    if config.adaptive_rollout_z is not None:
        adaptive_stats = report.get("adaptive_rollout")
        if isinstance(adaptive_stats, dict):
            adaptive_stats["backend"] = str(config.rollout_engine).strip().lower()
            adaptive_stats["actual_early_stop"] = (
                str(config.rollout_engine).strip().lower() != "pool"
            )
            if str(config.rollout_engine).strip().lower() == "pool":
                adaptive_stats["note"] = (
                    "pool backend runs full K worlds; adaptive prefix selection "
                    "is applied post-hoc in finalize_results"
                )
    if bool(config.drop_unsolvable_exit_rows):
        analyzed = len(reviews)
        report["unsolvable_exit_drop"] = {
            "enabled": True,
            "analyzed_rows": int(analyzed),
            "dropped_unsolvable_rows": int(unsolvable_dropped),
            "kept_rows": int(len(dataset_reviews)),
            "dropped_pct": round(
                100.0 * float(unsolvable_dropped) / float(analyzed), 4
            )
            if analyzed
            else 0.0,
        }
        contract = report.get("exit_distillation_contract")
        if isinstance(contract, dict):
            contract["unsolvable_dropped"] = int(unsolvable_dropped)
            contract["records"] = int(
                len([r for r in dataset_reviews if r.accepted])
            )
            contract["total_records"] = int(
                len(dataset_reviews)
                if bool(config.save_all_candidates)
                else len([r for r in dataset_reviews if r.accepted])
            )
            contract["accepted_records"] = int(
                len([r for r in dataset_reviews if r.accepted])
            )
    report_path = Path(out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
