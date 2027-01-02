#!/usr/bin/env python3
"""Collect filtered clean-winner BC trajectories on EXIT_TRAIN seeds.

Plays greedy pointer_v1 games on CPU through the native eval arena, records
full ``ExitDistillationDataset``-compatible public observation/action records
for every decision, and keeps ONLY runs satisfying the configured filters.

Filter predicates (per run):
- ``won is True`` when ``require_win`` is enabled (default on).
- ``csell_count <= --max-csell`` (default 0): combat SellJoker count, defined
  exactly like ``MissedOneshotTracker``: action type 13 (SellJoker) during
  phase 1 (selecting_hand), excluding Verdant Leaf (boss feature
  ``bl_final_leaf >= 0.5`` AND boss feature ``blind.disabled < 0.5``).
- ``hl1_fatal_count <= --max-hl1-fatal`` (default 0): missed lethal play at
  ``hands_left <= 1``, applied to ALL runs (winner and loser), using the same
  missed-oneshot predicate as eval: phase selecting_hand, ``play_counts > 0``,
  at least one playable subset with ``play_feats[:, 2] >= 0.5`` (clears), and
  the chosen action is not PlayHand (type 3) selecting a clearing subset slot.
- Forbidden benchmark/holdout seed prefixes are rejected fail-fast. Only the
  strict ``EXIT_TRAIN_0..--seed-max-index`` namespace is allowed.

The output NPZ uses the exact legacy hard-CE ExIt schema accepted by
``balatro_fsd.training.exit_distill.ExitDistillationDataset``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import (  # noqa: E402
    EXIT_TRAIN_MAX_INDEX,
    EXIT_TRAIN_PREFIX,
    FORBIDDEN_SEED_MARKERS,
    NUM_MACRO_ACTIONS,
    PHASE_NAMES,
    _eval_batch,
    _run_obs_buffers,
    _validate_exit_seed_max_index,
    exit_train_seeds,
    validate_exit_train_seed,
    validate_exit_train_seed_range,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    OBS_VERSION_CHOICES,
    OBS_VERSION_V11,
    group_flat_offsets_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import PHYSICS_SUMMARY_DIM  # noqa: E402
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_NUM_ACTION_TYPES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS  # noqa: E402

FILTERED_BC_SCHEMA = "v43_filtered_winner_bc_v1"
DEFAULT_OBS_VERSION = OBS_VERSION_V11
DEFAULT_CHECKPOINT = (
    "artifacts/v42_gate_lr_pilot/balance_gate_highlr/"
    "entity_token_v42_balance_gate_highlr_seg2.pt"
)
FILTERED_BC_CATEGORY = "filtered_winner_bc"
_SCHEMA_EXIT_DATASET = "v38_exit_review_dataset_v1"
_SELL_JOKER_PHASE_SELECTING_HAND = 1
_BOSS_DISABLED_FEAT_INDEX = 57  # public boss token feature: blind.disabled
_PTR_PLAY = 3
_PTR_DISCARD = 4
_PTR_SELL_JOKER = 13


def _require_torch_deps() -> None:
    if torch is None:
        raise RuntimeError("torch and numpy are required for filtered BC collection")


def validate_filtered_seed(
    seed: Any, *, max_index: int = EXIT_TRAIN_MAX_INDEX
) -> str:
    """Reject benchmark/holdout/forbidden markers; require canonical EXIT_TRAIN_*."""
    text = str(seed) if seed is not None else ""
    for marker in FORBIDDEN_SEED_MARKERS:
        if marker in text:
            raise ValueError(
                f"Refusing forbidden non-EXIT_TRAIN seed {text!r}: marker {marker!r}"
            )
    if not text.startswith(EXIT_TRAIN_PREFIX):
        raise ValueError(
            f"Seed {text!r} must use the strict {EXIT_TRAIN_PREFIX} namespace"
        )
    return validate_exit_train_seed(text, max_index=int(max_index))


def compute_is_verdant_leaf(
    group_f: np.ndarray,
    k: int,
    *,
    boss_group_offset: int,
    verdant_leaf_feat_idx: int,
) -> np.ndarray:
    """Mirror eval's public-state Verdant Leaf detector for the active batch."""
    if (
        boss_group_offset >= 0
        and verdant_leaf_feat_idx >= 0
        and boss_group_offset + _BOSS_DISABLED_FEAT_INDEX < int(group_f.shape[1])
    ):
        return (
            group_f[:k, boss_group_offset + verdant_leaf_feat_idx] >= 0.5
        ) & (
            group_f[:k, boss_group_offset + _BOSS_DISABLED_FEAT_INDEX] < 0.5
        )
    return np.zeros((k,), dtype=bool)


def resolve_chosen_play_slots(
    actions: np.ndarray,
    play_logits: np.ndarray,
    play_counts: np.ndarray,
    phases: np.ndarray,
) -> dict[int, int]:
    """Map row index -> argmax play subset slot for selected PlayHand rows."""
    chosen: dict[int, int] = {}
    actions_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
    phases_arr = np.asarray(phases, dtype=np.int64).reshape(-1)
    counts_arr = np.asarray(play_counts, dtype=np.int64).reshape(-1)
    logits = np.asarray(play_logits)
    for row in range(actions_arr.shape[0]):
        if int(actions_arr[row]) != _PTR_PLAY:
            continue
        if int(phases_arr[row]) != _SELL_JOKER_PHASE_SELECTING_HAND:
            continue
        cnt = int(counts_arr[row])
        if cnt <= 0:
            continue
        chosen[row] = int(np.argmax(logits[row, :cnt]))
    return chosen


def compute_step_diagnostics(
    *,
    phases: np.ndarray,
    play_feats: np.ndarray,
    play_counts: np.ndarray,
    actions: np.ndarray,
    chosen_play_slots: dict[int, int],
    hands_left: np.ndarray,
    is_verdant_leaf: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute per-row csell/hl1-fatal/missed-oneshot deltas for a batch.

    All predicates are public-state only and mirror eval's MissedOneshotTracker.
    """
    phases_arr = np.asarray(phases, dtype=np.int64).reshape(-1)
    actions_arr = np.asarray(actions, dtype=np.int64).reshape(-1)
    counts_arr = np.asarray(play_counts, dtype=np.int64).reshape(-1)
    hands_arr = np.asarray(hands_left, dtype=np.int64).reshape(-1)
    k = int(actions_arr.shape[0])
    if phases_arr.shape[0] != k or counts_arr.shape[0] != k or hands_arr.shape[0] != k:
        raise ValueError("diagnostic batch arrays must have equal row counts")
    feats = np.asarray(play_feats)
    verdant = (
        np.asarray(is_verdant_leaf, dtype=bool).reshape(-1)
        if is_verdant_leaf is not None
        else np.zeros((k,), dtype=bool)
    )
    if verdant.shape[0] != k:
        raise ValueError("is_verdant_leaf row count mismatch")
    out: list[dict[str, Any]] = []
    for row in range(k):
        phase = int(phases_arr[row])
        act = int(actions_arr[row])
        verdant_row = bool(verdant[row])
        csell = int(
            act == _PTR_SELL_JOKER
            and phase == _SELL_JOKER_PHASE_SELECTING_HAND
            and not verdant_row
        )
        missed = 0
        hl1_fatal = 0
        miss_kind: str | None = None
        if phase == _SELL_JOKER_PHASE_SELECTING_HAND:
            pc = int(counts_arr[row])
            if pc > 0:
                clears = np.asarray(feats[row, :pc, 2], dtype=np.float32) >= 0.5
                if bool(clears.any()):
                    hl1 = int(hands_arr[row]) <= 1
                    if act == _PTR_PLAY:
                        slot = int(chosen_play_slots.get(row, -1))
                        cleared = 0 <= slot < pc and bool(clears[slot])
                        if not cleared:
                            missed = 1
                            miss_kind = "subset"
                    elif act == _PTR_DISCARD:
                        missed = 1
                        miss_kind = "macro_discard"
                    elif act == _PTR_SELL_JOKER:
                        missed = 1
                        miss_kind = "macro_sell_joker"
                    else:
                        missed = 1
                        miss_kind = "macro_other"
                    if missed and hl1:
                        hl1_fatal = 1
        out.append(
            {
                "csell_delta": int(csell),
                "missed_oneshot_delta": int(missed),
                "hl1_fatal_delta": int(hl1_fatal),
                "miss_kind": miss_kind,
            }
        )
    return out


def build_step_record(
    buffers: dict[str, Any],
    row: int,
    *,
    action_type: int,
    entity_slot: int,
    card_mask: int,
    target_mask: int,
    phase_idx: int,
    decision_index: int,
    stake: int,
    seed_id: str,
    category: str = FILTERED_BC_CATEGORY,
) -> dict[str, Any]:
    """Copy one active row into an ExIt-NPZ-compatible per-decision record."""
    from balatro_fsd.training.exit_distill import _decode_action_type_mask_batch

    r = int(row)
    pc = max(0, min(int(np.asarray(buffers["play_counts"])[r]), SUBSET_MAX))
    dc = max(0, min(int(np.asarray(buffers["disc_counts"])[r]), SUBSET_MAX))
    play_masks = np.zeros((SUBSET_MAX,), dtype=np.uint16)
    play_feats = np.zeros((SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_masks = np.zeros((SUBSET_MAX,), dtype=np.uint16)
    disc_feats = np.zeros((SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    if pc > 0:
        play_masks[:pc] = np.asarray(buffers["play_masks"])[r, :pc].astype(
            np.uint16, copy=False
        )
        play_feats[:pc] = np.asarray(buffers["play_feats"])[r, :pc].astype(
            np.float32, copy=False
        )
    if dc > 0:
        disc_masks[:dc] = np.asarray(buffers["disc_masks"])[r, :dc].astype(
            np.uint16, copy=False
        )
        disc_feats[:dc] = np.asarray(buffers["disc_feats"])[r, :dc].astype(
            np.float32, copy=False
        )
    at_mask = np.uint32(int(np.asarray(buffers["at_mask"])[r]))
    legal = _decode_action_type_mask_batch(
        np.asarray([at_mask], dtype=np.uint32),
        num_types=POINTER_NUM_ACTION_TYPES,
    )[0].astype(np.uint8)
    macro_mask = (
        np.asarray(buffers["mask"])[r].astype(np.uint8, copy=False).copy()
        if "mask" in buffers
        else np.zeros((NUM_MACRO_ACTIONS,), dtype=np.uint8)
    )
    phase = int(phase_idx)
    phase_name = PHASE_NAMES[phase] if 0 <= phase < len(PHASE_NAMES) else "unknown"
    best_at = int(action_type)
    best_slot = int(entity_slot)
    best_cm = int(card_mask) & 0xFFFFFFFF
    best_tm = int(target_mask) & 0xFFFFFFFF
    return {
        "seed_id": str(seed_id),
        "phase": str(phase_name),
        "category": str(category),
        "decision_index": int(decision_index),
        "stake": int(stake),
        "global_obs": np.asarray(buffers["global"])[r].astype(
            np.float32, copy=True
        ),
        "group_obs": np.asarray(buffers["group"])[r].astype(
            np.float32, copy=True
        ),
        "cat_ids": np.asarray(buffers["cat"])[r].astype(np.int64, copy=True),
        "pad_mask": np.asarray(buffers["pad"])[r].astype(np.uint8, copy=True),
        "physics_summary": np.asarray(buffers["physics"])[r].astype(
            np.float32, copy=True
        ),
        "action_type_mask": at_mask,
        "entity_mask": np.asarray(buffers["entity_mask"])[r].astype(
            np.uint64, copy=True
        ),
        "card_active": np.asarray(buffers["card_active"])[r].astype(
            np.uint8, copy=True
        ),
        "card_min": np.asarray(buffers["card_min"])[r].astype(
            np.uint8, copy=True
        ),
        "card_max": np.asarray(buffers["card_max"])[r].astype(
            np.uint8, copy=True
        ),
        "card_allowed": np.asarray(buffers["card_allowed"])[r].astype(
            np.uint32, copy=True
        ),
        "card_forced": np.asarray(buffers["card_forced"])[r].astype(
            np.uint32, copy=True
        ),
        "play_masks": play_masks,
        "play_feats": play_feats,
        "play_counts": int(pc),
        "disc_masks": disc_masks,
        "disc_feats": disc_feats,
        "disc_counts": int(dc),
        "legal_action_mask": legal,
        "macro_action_mask": macro_mask,
        "orig_action_type": np.uint8(best_at),
        "orig_entity_slot": np.uint8(best_slot),
        "orig_card_mask": np.uint32(best_cm),
        "orig_target_mask": np.uint32(best_tm),
        "best_action_type": np.uint8(best_at),
        "best_entity_slot": np.uint8(best_slot),
        "best_card_mask": np.uint32(best_cm),
        "best_target_mask": np.uint32(best_tm),
        "accepted": np.uint8(1),
        "is_accepted": np.uint8(1),
    }


def filter_run_records(
    records: list[dict[str, Any]],
    *,
    max_csell: int = 0,
    max_hl1_fatal: int = 0,
    require_win: bool = True,
    seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply clean-winner filters to per-run records; return kept steps + summary."""
    if int(max_csell) < 0:
        raise ValueError(f"max_csell must be >= 0, got {max_csell}")
    if int(max_hl1_fatal) < 0:
        raise ValueError(f"max_hl1_fatal must be >= 0, got {max_hl1_fatal}")
    max_idx = _validate_exit_seed_max_index(int(seed_max_index))
    max_csell_i = int(max_csell)
    max_hl1_i = int(max_hl1_fatal)
    drop_counts = {
        "not_won": 0,
        "csell_exceeded": 0,
        "hl1_fatal_exceeded": 0,
        "no_steps": 0,
    }
    kept_steps: list[dict[str, Any]] = []
    kept_runs = 0
    wins_total = 0
    total_csell = 0
    total_hl1 = 0
    total_missed = 0
    runs_with_csell = 0
    runs_with_hl1 = 0
    for rec in records:
        seed = validate_filtered_seed(rec.get("seed_id"), max_index=max_idx)
        won = bool(rec.get("won", False))
        csell = int(rec.get("csell_count", 0) or 0)
        hl1 = int(rec.get("hl1_fatal_count", 0) or 0)
        missed = int(rec.get("missed_oneshot_count", 0) or 0)
        if csell < 0 or hl1 < 0 or missed < 0:
            raise ValueError(
                f"negative diagnostic counter for seed {seed}: "
                f"csell={csell} hl1={hl1} missed={missed}"
            )
        steps = list(rec.get("steps") or [])
        wins_total += int(won)
        total_csell += csell
        total_hl1 += hl1
        total_missed += missed
        runs_with_csell += int(csell > 0)
        runs_with_hl1 += int(hl1 > 0)
        reason: str | None = None
        if bool(require_win) and not won:
            reason = "not_won"
        elif csell > max_csell_i:
            reason = "csell_exceeded"
        elif hl1 > max_hl1_i:
            reason = "hl1_fatal_exceeded"
        elif not steps:
            reason = "no_steps"
        if reason is not None:
            drop_counts[reason] += 1
            continue
        kept_runs += 1
        kept_steps.extend(steps)
    summary = {
        "total_runs": int(len(records)),
        "kept_runs": int(kept_runs),
        "kept_steps": int(len(kept_steps)),
        "dropped_total": int(sum(drop_counts.values())),
        "dropped_by_reason": {k: int(v) for k, v in drop_counts.items()},
        "wins_total": int(wins_total),
        "runs_with_csell": int(runs_with_csell),
        "runs_with_hl1_fatal": int(runs_with_hl1),
        "total_csell_events": int(total_csell),
        "total_hl1_fatal": int(total_hl1),
        "total_missed_oneshot": int(total_missed),
        "require_win": bool(require_win),
        "max_csell": int(max_csell_i),
        "max_hl1_fatal": int(max_hl1_i),
        "seed_max_index": int(max_idx),
    }
    return kept_steps, summary


_ARRAY_DTYPES: tuple[tuple[str, Any], ...] = (
    ("global_obs", np.float32),
    ("group_obs", np.float32),
    ("cat_ids", np.int64),
    ("pad_mask", np.uint8),
    ("physics_summary", np.float32),
    ("action_type_mask", np.uint32),
    ("entity_mask", np.uint64),
    ("card_active", np.uint8),
    ("card_min", np.uint8),
    ("card_max", np.uint8),
    ("card_allowed", np.uint32),
    ("card_forced", np.uint32),
    ("play_masks", np.uint16),
    ("play_feats", np.float32),
    ("play_counts", np.int32),
    ("disc_masks", np.uint16),
    ("disc_feats", np.float32),
    ("disc_counts", np.int32),
    ("legal_action_mask", np.uint8),
    ("macro_action_mask", np.uint8),
    ("orig_action_type", np.uint8),
    ("orig_entity_slot", np.uint8),
    ("orig_card_mask", np.uint32),
    ("orig_target_mask", np.uint32),
    ("best_action_type", np.uint8),
    ("best_entity_slot", np.uint8),
    ("best_card_mask", np.uint32),
    ("best_target_mask", np.uint32),
    ("accepted", np.uint8),
    ("is_accepted", np.uint8),
)


def write_filtered_dataset(
    out_path: str | Path,
    steps: list[dict[str, Any]],
    *,
    obs_version: str = DEFAULT_OBS_VERSION,
    schema: str = FILTERED_BC_SCHEMA,
    seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
) -> Path:
    """Write kept step records to an ExIt-compatible NPZ file."""
    if not steps:
        raise ValueError("cannot write filtered winner BC dataset with zero records")
    max_idx = _validate_exit_seed_max_index(int(seed_max_index))
    seed_ids = [
        validate_filtered_seed(step.get("seed_id"), max_index=max_idx)
        for step in steps
    ]
    payload: dict[str, Any] = {
        # Keep the canonical ExIt dataset schema so load_exit_dataset/audit accept it;
        # the filtered-BC provenance is recorded separately in bc_schema/summary.
        "schema": np.asarray(_SCHEMA_EXIT_DATASET),
        "bc_schema": np.asarray(schema),
        "obs_version": np.asarray(normalize_obs_version(obs_version)),
        "n_records": np.asarray(len(steps), dtype=np.int64),
        "seed_ids": np.asarray(seed_ids, dtype=str),
        "phases": np.asarray([str(s.get("phase", "unknown")) for s in steps], dtype=str),
        "categories": np.asarray(
            [str(s.get("category", FILTERED_BC_CATEGORY)) for s in steps], dtype=str
        ),
        "decision_indices": np.asarray(
            [int(s.get("decision_index", 0)) for s in steps], dtype=np.int64
        ),
        "stakes": np.asarray([int(s.get("stake", 0)) for s in steps], dtype=np.int64),
    }
    for key, dtype in _ARRAY_DTYPES:
        vals = [np.asarray(step[key], dtype=dtype) for step in steps]
        payload[key] = np.stack(vals, axis=0).astype(dtype, copy=False)
        if dtype in (np.float32,) and not bool(np.isfinite(payload[key]).all()):
            raise ValueError(f"non-finite values in filtered BC array {key!r}")
    out = Path(out_path)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    return out


def _model_obs_version(cfg: dict[str, Any]) -> str:
    return normalize_obs_version(str(cfg.get("obs_version", DEFAULT_OBS_VERSION)))


def _validate_loaded_model(
    model: Any, cfg: dict[str, Any], requested_version: str
) -> tuple[str, bool, int]:
    if getattr(model, "policy_head_mode", "") != "pointer_v1":
        raise RuntimeError(
            "filtered BC collection requires pointer_v1 checkpoint "
            f"(got {getattr(model, 'policy_head_mode', '')!r})"
        )
    if not bool(getattr(model, "enable_subset_scorer", False)):
        raise RuntimeError("pointer_v1 checkpoint must enable the subset scorer")
    if not bool(getattr(model, "use_p_win_head", False)) or getattr(
        model, "p_win_calib_head", None
    ) is None:
        raise RuntimeError(
            "filtered BC collection requires a calibrated p_win_calib_head "
            "(checkpoint use_p_win_head=True)"
        )
    model_version = _model_obs_version(cfg)
    if model_version != requested_version:
        raise ValueError(
            f"obs_version mismatch: requested {requested_version!r} but checkpoint "
            f"config has {model_version!r}"
        )
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = (
        int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
        if physics_skip
        else 0
    )
    return model_version, physics_skip, physics_skip_dim


def collect_filtered_winner_bc(
    *,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    out_filtered: str | Path,
    summary_out: str | Path,
    seeds_start: int = 0,
    num_seeds: int = 50,
    seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    stake: int = 8,
    device: str = "cpu",
    use_ema: bool = False,
    max_steps: int = 2000,
    n_slots: int = 64,
    n_threads: int = 8,
    torch_threads: int = 2,
    require_win: bool = True,
    max_csell: int = 0,
    max_hl1_fatal: int = 0,
    deck: str = "b_red",
    obs_version: str = DEFAULT_OBS_VERSION,
) -> dict[str, Any]:
    """Collect greedy filtered clean-winner trajectories and save NPZ + summary."""
    _require_torch_deps()
    from balatro_fsd._native import NativeEvalArena

    from balatro_fsd.training.encoder import HYBRID_OBS_DIM
    from balatro_fsd.training.token_online import load_token_checkpoint

    requested_version = normalize_obs_version(str(obs_version))
    max_index = _validate_exit_seed_max_index(int(seed_max_index))
    start, count = validate_exit_train_seed_range(
        int(seeds_start), int(num_seeds), max_index=max_index
    )
    if int(max_csell) < 0 or int(max_hl1_fatal) < 0:
        raise ValueError("max_csell and max_hl1_fatal must be >= 0")
    if int(max_steps) <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps}")
    max_csell_i = int(max_csell)
    max_hl1_i = int(max_hl1_fatal)
    seeds = exit_train_seeds(start, count, max_index=max_index)
    for seed in seeds:
        validate_filtered_seed(seed, max_index=max_index)
    n_slots = max(1, min(int(n_slots), count, 256))
    n_threads = max(1, min(int(n_threads), n_slots, 8))
    torch.set_num_threads(max(1, int(torch_threads)))
    dev = torch.device(str(device).strip().lower())
    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        Path(checkpoint),
        device=dev,
        dropout=0.0,
        use_ema=bool(use_ema),
    )
    model.use_bf16_autocast = False
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _model_version, physics_skip, physics_skip_dim = _validate_loaded_model(
        model, cfg, requested_version
    )
    offsets = group_flat_offsets_for_version(requested_version)
    from balatro_fsd.training.obs_versions import TOKEN_GROUPS

    boss_group_offset = (
        int(offsets[TOKEN_GROUPS.index("boss")]) if "boss" in TOKEN_GROUPS else -1
    )
    verdant_leaf_feat_idx = (
        BOSS_BLIND_KEYS.index("bl_final_leaf")
        if "bl_final_leaf" in BOSS_BLIND_KEYS
        else -1
    )
    arena = NativeEvalArena(
        n_games=count,
        seed_prefix=EXIT_TRAIN_PREFIX,
        seed_offset=start,
        stake=int(stake),
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=int(max_steps),
        num_macro_actions=NUM_MACRO_ACTIONS,
        stop_on_win=True,
        optimize_order=False,
        obs_version=requested_version,
        deck=str(deck),
    )
    max_slots = int(arena.max_slots)
    buffers = _run_obs_buffers(max_slots, requested_version)
    obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
    states: dict[str, dict[str, Any]] = {}

    def _state(seed_id: str) -> dict[str, Any]:
        st = states.get(seed_id)
        if st is None:
            st = {
                "decision_index": 0,
                "csell_count": 0,
                "hl1_fatal_count": 0,
                "missed_oneshot_count": 0,
                "early_drop_reason": None,
                "steps": [],
            }
            states[seed_id] = st
        return st

    t0 = time.perf_counter()
    while not arena.is_done:
        k = int(arena.write_batch_into(obs, buffers["mask"]))
        if k <= 0:
            break
        active = [str(s) for s in arena.active_seeds()]
        if len(active) != k:
            raise RuntimeError(f"filtered BC active seed mismatch: {len(active)} != {k}")
        for seed_id in active:
            validate_filtered_seed(seed_id, max_index=max_index)
        kt = int(
            arena.write_token_batch_into(
                buffers["global"][:k],
                buffers["group"][:k],
                buffers["cat"][:k],
                buffers["pad"][:k],
            )
        )
        if kt != k:
            raise RuntimeError(f"filtered BC token batch mismatch {kt} != {k}")
        kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
        if kps != k:
            raise RuntimeError(f"filtered BC physics summary mismatch {kps} != {k}")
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
            raise RuntimeError(f"filtered BC subset mismatch {ks} != {k}")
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
            raise RuntimeError(f"filtered BC pointer mask mismatch {kp} != {k}")
        _out, decoded = _eval_batch(
            model,
            buffers=buffers,
            k=k,
            device=dev,
            obs_version=requested_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        actions = np.asarray(decoded["actions"], dtype=np.int64)
        entity_slots = np.asarray(decoded["entity_slots"], dtype=np.int64)
        card_masks = np.ascontiguousarray(decoded["card_masks"], dtype=np.uint32)
        target_masks = np.ascontiguousarray(decoded["target_masks"], dtype=np.uint32)
        global_f = buffers["global"]
        phase_idx = np.argmax(global_f[:k, :6], axis=1).astype(np.int64)
        hands_left = np.rint(
            global_f[:k, 10].astype(np.float64) * 6.0
        ).astype(np.int64)
        is_verdant = compute_is_verdant_leaf(
            buffers["group"],
            k,
            boss_group_offset=boss_group_offset,
            verdant_leaf_feat_idx=verdant_leaf_feat_idx,
        )
        chosen_slots = resolve_chosen_play_slots(
            actions,
            decoded["play_logits"],
            buffers["play_counts"][:k],
            phase_idx,
        )
        diags = compute_step_diagnostics(
            phases=phase_idx,
            play_feats=buffers["play_feats"][:k],
            play_counts=buffers["play_counts"][:k],
            actions=actions,
            chosen_play_slots=chosen_slots,
            hands_left=hands_left,
            is_verdant_leaf=is_verdant,
        )
        for row, seed_id in enumerate(active):
            st = _state(seed_id)
            d = diags[row]
            st["csell_count"] += int(d["csell_delta"])
            st["hl1_fatal_count"] += int(d["hl1_fatal_delta"])
            st["missed_oneshot_count"] += int(d["missed_oneshot_delta"])
            if st["early_drop_reason"] is None:
                if int(st["csell_count"]) > max_csell_i:
                    st["early_drop_reason"] = "csell_exceeded"
                    st["steps"].clear()
                elif int(st["hl1_fatal_count"]) > max_hl1_i:
                    st["early_drop_reason"] = "hl1_fatal_exceeded"
                    st["steps"].clear()
            if st["early_drop_reason"] is None:
                record = build_step_record(
                    buffers,
                    row,
                    action_type=int(actions[row]),
                    entity_slot=int(entity_slots[row]),
                    card_mask=int(card_masks[row]),
                    target_mask=int(target_masks[row]),
                    phase_idx=int(phase_idx[row]),
                    decision_index=int(st["decision_index"]),
                    stake=int(stake),
                    seed_id=seed_id,
                )
                st["steps"].append(record)
                st["decision_index"] = int(st["decision_index"]) + 1
        arena.step_batch_pointer(
            np.ascontiguousarray(actions.astype(np.uint8)),
            np.ascontiguousarray(entity_slots.astype(np.uint8)),
            card_masks,
            target_masks,
            batch_latency_ms=0.0,
        )

    raw_summary = json.loads(arena.summary_json())
    outcomes = list(raw_summary.get("outcomes") or [])
    win_by_seed: dict[str, bool] = {}
    for row in outcomes:
        seed = validate_filtered_seed(
            str(row.get("seed", "")), max_index=max_index
        )
        win_by_seed[seed] = bool(row.get("won", False))
    missing = [seed for seed in seeds if seed not in win_by_seed]
    if missing:
        raise RuntimeError(
            f"filtered BC missing terminal outcomes for {len(missing)} seeds "
            f"(first={missing[0]})"
        )
    records: list[dict[str, Any]] = []
    for seed in seeds:
        st = _state(seed)
        records.append(
            {
                "seed_id": seed,
                "won": bool(win_by_seed[seed]),
                "csell_count": int(st["csell_count"]),
                "hl1_fatal_count": int(st["hl1_fatal_count"]),
                "missed_oneshot_count": int(st["missed_oneshot_count"]),
                "steps": list(st["steps"]),
            }
        )
    kept_steps, summary = filter_run_records(
        records,
        max_csell=max_csell_i,
        max_hl1_fatal=max_hl1_i,
        require_win=bool(require_win),
        seed_max_index=max_index,
    )
    summary.update(
        {
            "schema": FILTERED_BC_SCHEMA,
            "checkpoint": Path(str(checkpoint)).name,
            "use_ema": bool(use_ema),
            "obs_version": requested_version,
            "deck": str(deck),
            "stake": int(stake),
            "seeds_start": int(start),
            "num_seeds": int(count),
            "seed_max_index": int(max_index),
            "max_steps": int(max_steps),
            "n_slots": int(n_slots),
            "n_threads": int(n_threads),
            "torch_threads": int(torch_threads),
            "out_filtered": Path(str(out_filtered)).name,
            "summary_out": Path(str(summary_out)).name,
            "elapsed_s": round(time.perf_counter() - t0, 6),
        }
    )
    summary_path = Path(summary_out)
    if summary_path.parent != Path(""):
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not kept_steps:
        raise RuntimeError(
            "filtered BC collected zero clean-winner steps; "
            f"summary written to {summary_path.name}: "
            f"dropped_by_reason={summary['dropped_by_reason']}"
        )
    write_filtered_dataset(
        out_filtered,
        kept_steps,
        obs_version=requested_version,
        seed_max_index=max_index,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--obs-version", choices=OBS_VERSION_CHOICES, default=DEFAULT_OBS_VERSION
    )
    p.add_argument("--deck", default="b_red")
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--seeds-start", type=int, default=0)
    p.add_argument("--num-seeds", type=int, default=50)
    p.add_argument("--seed-max-index", type=int, default=EXIT_TRAIN_MAX_INDEX)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--n-slots", type=int, default=64)
    p.add_argument("--n-threads", type=int, default=8)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument(
        "--require-win", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--max-csell", type=int, default=0)
    p.add_argument("--max-hl1-fatal", type=int, default=0)
    p.add_argument("--out-filtered", required=True)
    p.add_argument("--summary-out", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = collect_filtered_winner_bc(
        checkpoint=args.checkpoint,
        out_filtered=args.out_filtered,
        summary_out=args.summary_out,
        seeds_start=int(args.seeds_start),
        num_seeds=int(args.num_seeds),
        seed_max_index=int(args.seed_max_index),
        stake=int(args.stake),
        device=str(args.device),
        use_ema=bool(args.use_ema),
        max_steps=int(args.max_steps),
        n_slots=int(args.n_slots),
        n_threads=int(args.n_threads),
        torch_threads=int(args.torch_threads),
        require_win=bool(args.require_win),
        max_csell=int(args.max_csell),
        max_hl1_fatal=int(args.max_hl1_fatal),
        deck=str(args.deck),
        obs_version=str(args.obs_version),
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
