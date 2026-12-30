"""Pre-allocated rollout buffer, shared-memory layout specs, and buffer evaluation."""

from __future__ import annotations

import hashlib
import math
import os
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training.encoder import ENTITY_DIM, GLOBAL_DIM, MAX_ENTITIES
from balatro_fsd.training.obs_versions import (
    DEFAULT_OBS_VERSION,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    group_flat_offsets_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (
    POINTER_CARD_ENTITY_SLOTS,
    POINTER_CARD_MAX_STEPS,
    POINTER_CARD_STOP_INDEX,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    PRIV_DIM,
    SUBSET_FEAT_DIM,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    model_uses_privileged_inputs,
    next_fixed_bucket,
    pad_first_dim,
)

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
NUM_MACRO_ACTIONS = 36

# Canonical phase one-hot order (matches encoder.py / Rust encoder):
# 0=blind_select, 1=selecting_hand, 2=round_eval, 3=shop, 4=pack_opening, 5=game_over.
PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
CRITIC_PARAM_PREFIXES: tuple[str, ...] = (
    "value_head.",
    "value_head_combat.",
    "value_head_shop.",
    "p_win_head.",
    "ante_head.",
    "critic_mlp.",
)


from balatro_fsd.training.metrics import PhaseMetrics, ValueBucketMetrics
from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    SUBSET_MAX,
    encode_step,
    masked_entropy,
    masked_teacher_kl,
    masked_type_teacher_kl,
    phase_index_from_global,
    phase_macro_mean,
    slice_token_inputs_for_model,
    teacher_logits_and_value,
)

_ROLLOUT_LAYOUT_ALIGN_BYTES = 64


def _align_up(value: int, alignment: int) -> int:
    align = max(1, int(alignment))
    return ((int(value) + align - 1) // align) * align


def rollout_buffer_field_specs(
    capacity: int,
    *,
    enable_subset_scorer: bool = False,
    pointer_mode: bool = False,
    obs_version: str = DEFAULT_OBS_VERSION,
    use_physics_skip: bool = False,
    physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
) -> list[tuple[str, tuple[int, ...], np.dtype, torch.dtype | None]]:
    """Deterministic ordered layout specs for every ``TokenRolloutBuffer`` array.

    ``torch_dtype is None`` marks arrays that are always plain numpy storage even on
    CUDA pinned-memory hosts (matching legacy behavior for subset masks/counts and
    pointer metadata).
    """
    if pointer_mode and not enable_subset_scorer:
        raise ValueError("pointer_mode rollout buffer requires enable_subset_scorer")
    cap = int(capacity)
    obs_v = normalize_obs_version(obs_version)
    global_dim = global_token_dim_for_version(obs_v)
    g_dims = group_dims_for_version(obs_v)
    specs: list[tuple[str, tuple[int, ...], np.dtype, torch.dtype | None]] = []

    def _add(
        key: str,
        shape: tuple[int, ...],
        np_dtype: Any,
        torch_dtype: torch.dtype | None,
    ) -> None:
        specs.append(
            (
                key,
                tuple(int(x) for x in shape),
                np.dtype(np_dtype),
                torch_dtype,
            )
        )

    _add("global_feats", (cap, global_dim), np.float32, torch.float32)
    for name in TOKEN_GROUPS:
        _add(
            f"groups.{name}",
            (cap, GROUP_MAX_SLOTS[name], g_dims[name]),
            np.float32,
            torch.float32,
        )
    _add("cat_ids", (cap, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), np.int64, torch.int64)
    _add("pad_mask", (cap, TOKEN_SEQ_LEN), np.bool_, torch.bool)
    # Training-only privileged critic features (never public obs/policy input).
    _add("privileged", (cap, PRIV_DIM), np.float32, torch.float32)
    _add("action_mask", (cap, NUM_MACRO_ACTIONS), np.bool_, torch.bool)
    _add("actions", (cap,), np.int64, torch.int64)
    _add("log_probs", (cap,), np.float32, torch.float32)
    _add("values", (cap,), np.float32, torch.float32)
    # Collector-captured public-state critic baseline V_pub(s) from the existing
    # action forward (dual critic value_pub head, or public-only value fallback).
    # `value_pub_valid` distinguishes captured rows from opt-out/legacy rows so
    # the learner never mistakes private V values or zero padding for V_pub.
    _add("value_pub", (cap,), np.float32, torch.float32)
    _add("value_pub_valid", (cap,), np.bool_, torch.bool)
    _add("rewards", (cap,), np.float32, torch.float32)
    _add("dones", (cap,), np.bool_, torch.bool)
    # Per-step TimeLimit truncation bit (subset of dones; truncated steps are not
    # true terminals and bootstrap V(s') in GAE / mask unknown aux outcomes).
    _add("truncated", (cap,), np.bool_, torch.bool)
    # Pre-reset V(s_final_truncated) evaluated by the collector before auto-reset,
    # transferred over shared memory so async ring + public-baseline GAE never
    # leaks post-reset next-episode V(s_0) into truncated steps.
    _add("truncated_values", (cap,), np.float32, torch.float32)
    _add("truncated_values_valid", (cap,), np.bool_, torch.bool)
    _add("teacher_logits", (cap, NUM_MACRO_ACTIONS), np.float32, torch.float32)
    _add("teacher_values", (cap,), np.float32, torch.float32)
    _add("phase_idx", (cap,), np.int64, torch.int64)
    _add("ante", (cap,), np.float32, torch.float32)
    _add("dollars", (cap,), np.float32, torch.float32)
    # Factored PPO subset action storage for macro 3 (PlayHand) / 4 (Discard).
    # Only rows whose macro action is 3 or 4 are populated; other rows stay zero.
    if enable_subset_scorer:
        _add("subset_masks", (cap, SUBSET_MAX), np.uint16, None)
        _add("subset_feats", (cap, SUBSET_MAX, SUBSET_FEAT_DIM), np.float16, torch.float16)
        _add("subset_counts", (cap,), np.int16, None)
        _add("subset_chosen", (cap,), np.int16, None)
    if pointer_mode:
        _add("action_type_mask", (cap, POINTER_NUM_ACTION_TYPES), np.bool_, None)
        _add(
            "entity_mask",
            (cap, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            np.bool_,
            None,
        )
        _add("card_active", (cap, POINTER_NUM_CARD_ENTITIES), np.uint8, None)
        _add("card_min", (cap, POINTER_NUM_CARD_ENTITIES), np.uint8, None)
        _add("card_max", (cap, POINTER_NUM_CARD_ENTITIES), np.uint8, None)
        _add("card_allowed", (cap, POINTER_NUM_CARD_ENTITIES), np.uint32, None)
        _add("card_forced", (cap, POINTER_NUM_CARD_ENTITIES), np.uint32, None)
        _add("pointer_entity_slots", (cap,), np.int64, None)
        _add("pointer_card_targets", (cap,), np.int64, None)
        _add("teacher_type_log_probs", (cap, POINTER_NUM_ACTION_TYPES), np.float32, None)
    if use_physics_skip:
        _add(
            "physics_summary",
            (cap, int(physics_skip_dim)),
            np.float32,
            torch.float32,
        )
    return specs


def compute_rollout_buffer_layout(
    capacity: int,
    *,
    enable_subset_scorer: bool = False,
    pointer_mode: bool = False,
    obs_version: str = DEFAULT_OBS_VERSION,
    use_physics_skip: bool = False,
    physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
) -> dict[str, Any]:
    """Compute 64-byte-aligned byte offsets for a single contiguous shared-memory slot."""
    specs = rollout_buffer_field_specs(
        capacity,
        enable_subset_scorer=enable_subset_scorer,
        pointer_mode=pointer_mode,
        obs_version=obs_version,
        use_physics_skip=use_physics_skip,
        physics_skip_dim=physics_skip_dim,
    )
    offset = 0
    fields: dict[str, dict[str, Any]] = {}
    for key, shape, dtype, _torch_dtype in specs:
        off = _align_up(offset, _ROLLOUT_LAYOUT_ALIGN_BYTES)
        nbytes = int(np.prod(shape, dtype=np.int64)) * int(dtype.itemsize)
        fields[key] = {
            "offset": int(off),
            "shape": list(shape),
            "dtype": dtype.name,
            "nbytes": int(nbytes),
        }
        offset = off + nbytes
    return {
        "capacity": int(capacity),
        "obs_version": normalize_obs_version(obs_version),
        "enable_subset_scorer": bool(enable_subset_scorer),
        "pointer_mode": bool(pointer_mode),
        "use_physics_skip": bool(use_physics_skip),
        "physics_skip_dim": int(physics_skip_dim) if use_physics_skip else 0,
        "alignment": int(_ROLLOUT_LAYOUT_ALIGN_BYTES),
        "fields": fields,
        "used_bytes": int(offset),
        "total_bytes": int(_align_up(offset, 4096)),
    }


class TokenRolloutBuffer:
    """Fixed-capacity token rollout buffer for small on-policy PPO pilots."""

    def __init__(
        self,
        capacity: int,
        *,
        pin_memory: bool = False,
        enable_subset_scorer: bool = False,
        pointer_mode: bool = False,
        obs_version: str = DEFAULT_OBS_VERSION,
        shared_memory: Any | None = None,
        use_physics_skip: bool = False,
        physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    ) -> None:
        self.capacity = int(capacity)
        self.size = 0
        self.enable_subset_scorer = bool(enable_subset_scorer)
        self.pointer_mode = bool(pointer_mode)
        self.use_physics_skip = bool(use_physics_skip)
        self.physics_skip_dim = int(physics_skip_dim) if self.use_physics_skip else 0
        self.obs_version = normalize_obs_version(obs_version)
        self.global_token_dim = global_token_dim_for_version(self.obs_version)
        self.group_dims = group_dims_for_version(self.obs_version)
        self.group_flat_offsets = group_flat_offsets_for_version(self.obs_version)
        self.group_flat_dim = self.group_flat_offsets[-1]
        self.is_pinned = bool(
            pin_memory and shared_memory is None and torch.cuda.is_available()
        )
        self._pinned_backing: list[torch.Tensor] = []
        self.shared_memory = shared_memory
        self.shared_layout = compute_rollout_buffer_layout(
            capacity,
            enable_subset_scorer=self.enable_subset_scorer,
            pointer_mode=self.pointer_mode,
            obs_version=self.obs_version,
            use_physics_skip=self.use_physics_skip,
            physics_skip_dim=self.physics_skip_dim,
        )
        specs = rollout_buffer_field_specs(
            capacity,
            enable_subset_scorer=self.enable_subset_scorer,
            pointer_mode=self.pointer_mode,
            obs_version=self.obs_version,
            use_physics_skip=self.use_physics_skip,
            physics_skip_dim=self.physics_skip_dim,
        )

        def _zeros(
            shape: tuple[int, ...],
            np_dtype: Any,
            torch_dtype: torch.dtype | None,
        ) -> np.ndarray:
            if self.is_pinned and torch_dtype is not None:
                # Hold the rollout storage in page-locked CPU memory so small-VRAM CUDA
                # hosts can copy microbatches H2D with non_blocking=True without spill.
                backing = torch.zeros(shape, dtype=torch_dtype, pin_memory=True)
                self._pinned_backing.append(backing)
                return backing.numpy()
            return np.zeros(shape, dtype=np_dtype)

        arrays: dict[str, np.ndarray] = {}
        for key, shape, np_dtype, torch_dtype in specs:
            if shared_memory is not None:
                offset = int(self.shared_layout["fields"][key]["offset"])
                arrays[key] = np.ndarray(
                    shape,
                    dtype=np_dtype,
                    buffer=shared_memory.buf,
                    offset=offset,
                )
            else:
                arrays[key] = _zeros(shape, np_dtype, torch_dtype)

        self.global_feats = arrays["global_feats"]
        self.groups = {
            name: arrays[f"groups.{name}"] for name in TOKEN_GROUPS
        }
        self.cat_ids = arrays["cat_ids"]
        self.pad_mask = arrays["pad_mask"]
        self.privileged = arrays["privileged"]
        self.action_mask = arrays["action_mask"]
        self.actions = arrays["actions"]
        self.log_probs = arrays["log_probs"]
        self.values = arrays["values"]
        self.value_pub = arrays["value_pub"]
        self.value_pub_valid = arrays["value_pub_valid"]
        self.rewards = arrays["rewards"]
        self.dones = arrays["dones"]
        self.truncated = arrays["truncated"]
        self.truncated_values = arrays["truncated_values"]
        self.truncated_values_valid = arrays["truncated_values_valid"]
        self.teacher_logits = arrays["teacher_logits"]
        self.teacher_values = arrays["teacher_values"]
        self.phase_idx = arrays["phase_idx"]
        self.ante = arrays["ante"]
        self.dollars = arrays["dollars"]
        if self.enable_subset_scorer:
            self.subset_masks = arrays["subset_masks"]
            self.subset_feats = arrays["subset_feats"]
            self.subset_counts = arrays["subset_counts"]
            self.subset_chosen = arrays["subset_chosen"]
        if self.pointer_mode:
            self.action_type_mask = arrays["action_type_mask"]
            self.entity_mask = arrays["entity_mask"]
            self.card_active = arrays["card_active"]
            self.card_min = arrays["card_min"]
            self.card_max = arrays["card_max"]
            self.card_allowed = arrays["card_allowed"]
            self.card_forced = arrays["card_forced"]
            self.pointer_entity_slots = arrays["pointer_entity_slots"]
            self.pointer_card_targets = arrays["pointer_card_targets"]
            self.teacher_type_log_probs = arrays["teacher_type_log_probs"]
        if self.use_physics_skip:
            self.physics_summary = arrays["physics_summary"]
        # Learner-side optional fp16 buffers for Full-Head Teacher KL Kickstart.
        # Kept outside `rollout_buffer_field_specs` so the shared-memory ring layout stays unchanged.
        self.teacher_subset_log_probs: np.ndarray | None = None
        self.teacher_pointer_entity_log_probs: np.ndarray | None = None
        self.teacher_has_subset_kl: bool = False
        self.teacher_has_pointer_entity_kl: bool = False

    def zero_in_place(self) -> None:
        """Zero every field view (used once for fresh shared-memory slots)."""
        self.teacher_has_subset_kl = False
        self.teacher_has_pointer_entity_kl = False
        arrays: list[np.ndarray] = [self.global_feats]
        arrays.extend(self.groups[name] for name in TOKEN_GROUPS)
        arrays.extend(
            [
                self.cat_ids,
                self.pad_mask,
                self.privileged,
                self.action_mask,
                self.actions,
                self.log_probs,
                self.values,
                self.value_pub,
                self.value_pub_valid,
                self.rewards,
                self.dones,
                self.truncated,
                self.truncated_values,
                self.truncated_values_valid,
                self.teacher_logits,
                self.teacher_values,
                self.phase_idx,
                self.ante,
                self.dollars,
            ]
        )
        if self.enable_subset_scorer:
            arrays.extend(
                [
                    self.subset_masks,
                    self.subset_feats,
                    self.subset_counts,
                    self.subset_chosen,
                ]
            )
        if self.pointer_mode:
            arrays.extend(
                [
                    self.action_type_mask,
                    self.entity_mask,
                    self.card_active,
                    self.card_min,
                    self.card_max,
                    self.card_allowed,
                    self.card_forced,
                    self.pointer_entity_slots,
                    self.pointer_card_targets,
                    self.teacher_type_log_probs,
                ]
            )
        if self.use_physics_skip:
            arrays.append(self.physics_summary)
        for arr in arrays:
            arr.fill(0)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        tokens: dict[str, Any],
        action_mask: np.ndarray,
        *,
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        teacher_logits: np.ndarray | torch.Tensor | None,
        teacher_value: float,
        phase_idx: int,
        ante: float = 0.0,
        dollars: float = 0.0,
        privileged: np.ndarray | None = None,
        physics_summary: np.ndarray | None = None,
        truncated: bool = False,
        value_pub: float | None = None,
        truncated_value: float | None = None,
    ) -> None:
        if self.size >= self.capacity:
            raise IndexError("TokenRolloutBuffer capacity exceeded")
        i = self.size
        self.global_feats[i] = tokens["global"]
        for name in TOKEN_GROUPS:
            self.groups[name][i] = tokens["groups"][name]
        self.cat_ids[i] = tokens["cat_ids"]
        self.pad_mask[i] = tokens["pad_mask"]
        if privileged is not None:
            self.privileged[i] = np.asarray(privileged, dtype=np.float32).reshape(-1)
        if self.use_physics_skip and physics_summary is not None:
            self.physics_summary[i] = np.asarray(
                physics_summary, dtype=np.float32
            ).reshape(-1)
        self.action_mask[i] = action_mask
        self.actions[i] = int(action)
        self.log_probs[i] = float(log_prob)
        self.values[i] = float(value)
        if value_pub is not None and math.isfinite(float(value_pub)):
            self.value_pub[i] = float(value_pub)
            self.value_pub_valid[i] = True
        else:
            self.value_pub[i] = 0.0
            self.value_pub_valid[i] = False
        self.rewards[i] = float(reward)
        self.dones[i] = bool(done)
        self.truncated[i] = bool(truncated)
        if truncated_value is not None and math.isfinite(float(truncated_value)):
            self.truncated_values[i] = float(truncated_value)
            self.truncated_values_valid[i] = True
        else:
            self.truncated_values[i] = 0.0
            self.truncated_values_valid[i] = False
        if teacher_logits is None:
            self.teacher_logits[i] = 0.0
        else:
            if isinstance(teacher_logits, torch.Tensor):
                self.teacher_logits[i] = teacher_logits.detach().cpu().numpy().reshape(-1)
            else:
                self.teacher_logits[i] = np.asarray(teacher_logits, dtype=np.float32).reshape(-1)
        self.teacher_values[i] = float(teacher_value)
        self.phase_idx[i] = int(phase_idx)
        self.ante[i] = float(ante)
        self.dollars[i] = float(dollars)
        self.size += 1

    def write_native_observations_at(
        self,
        indices: np.ndarray,
        *,
        global_buf: np.ndarray,
        group_buf: np.ndarray,
        cat_buf: np.ndarray,
        pad_buf: np.ndarray,
        action_mask: np.ndarray,
        privileged_buf: np.ndarray | None = None,
        physics_summary_buf: np.ndarray | None = None,
    ) -> None:
        """Scatter native token/obs buffer rows into ``buffer[indices]``."""
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        count = int(idx.shape[0])
        if count == 0:
            return
        if idx.min() < 0 or idx.max() >= self.capacity:
            raise IndexError("TokenRolloutBuffer index out of range")
        if global_buf.shape[1] != self.global_token_dim:
            raise ValueError("global buffer width mismatch")
        if cat_buf.shape[1] != TOKEN_SEQ_LEN - 1 or cat_buf.shape[2] != NUM_CAT_FIELDS:
            raise ValueError("cat buffer shape mismatch")
        if privileged_buf is not None:
            priv_src = np.asarray(privileged_buf, dtype=np.float32)
            if priv_src.ndim != 2 or priv_src.shape[1] != PRIV_DIM:
                raise ValueError(f"privileged buffer must be [B, {PRIV_DIM}]")
            self.privileged[idx] = priv_src[:count]
        if self.use_physics_skip:
            if physics_summary_buf is None:
                raise ValueError(
                    "physics_summary_buf is required when use_physics_skip=True"
                )
            ps_src = np.asarray(physics_summary_buf, dtype=np.float32)
            if ps_src.ndim != 2 or ps_src.shape[1] != self.physics_skip_dim:
                raise ValueError(
                    f"physics_summary buffer must be [B, {self.physics_skip_dim}]"
                )
            self.physics_summary[idx] = ps_src[:count]
        self.global_feats[idx] = global_buf[:count]
        group_src = np.ascontiguousarray(group_buf[:count], dtype=np.float32)
        if group_src.shape[1] != self.group_flat_dim:
            raise ValueError("group buffer width mismatch")
        for i, name in enumerate(TOKEN_GROUPS):
            slots, dim = GROUP_MAX_SLOTS[name], self.group_dims[name]
            block = group_src[:, self.group_flat_offsets[i] : self.group_flat_offsets[i + 1]]
            self.groups[name][idx] = block.reshape(count, slots, dim)
        self.cat_ids[idx] = cat_buf[:count]
        self.pad_mask[idx] = pad_buf[:count].astype(bool, copy=False)
        self.action_mask[idx] = action_mask[:count].astype(bool, copy=False)
        max_idx = int(idx.max()) + 1
        if self.size < max_idx:
            self.size = max_idx

    def write_native_subsets_at(
        self,
        indices: np.ndarray,
        *,
        actions: np.ndarray,
        play_masks: np.ndarray,
        play_feats: np.ndarray,
        play_counts: np.ndarray,
        disc_masks: np.ndarray,
        disc_feats: np.ndarray,
        disc_counts: np.ndarray,
        chosen_idx: np.ndarray,
    ) -> None:
        """Scatter subset data for macro 3/4 rows into ``buffer[indices]``."""
        if not self.enable_subset_scorer:
            return
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        act = np.asarray(actions, dtype=np.int64).reshape(-1)
        if idx.shape[0] != act.shape[0]:
            raise ValueError("subset scatter actions/indices mismatch")
        chosen = np.asarray(chosen_idx, dtype=np.int64).reshape(-1)
        play_rows = np.nonzero(act == 3)[0]
        if play_rows.size:
            dst = idx[play_rows]
            cnt = np.asarray(play_counts, dtype=np.int64)[play_rows]
            self.subset_masks[dst] = play_masks[play_rows].astype(np.uint16, copy=False)
            self.subset_feats[dst] = play_feats[play_rows].astype(np.float16, copy=False)
            self.subset_counts[dst] = cnt.astype(np.int16)
            self.subset_chosen[dst] = chosen[play_rows].astype(np.int16)
        disc_rows = np.nonzero(act == 4)[0]
        if disc_rows.size:
            dst = idx[disc_rows]
            cnt = np.asarray(disc_counts, dtype=np.int64)[disc_rows]
            self.subset_masks[dst] = disc_masks[disc_rows].astype(np.uint16, copy=False)
            self.subset_feats[dst] = disc_feats[disc_rows].astype(np.float16, copy=False)
            self.subset_counts[dst] = cnt.astype(np.int16)
            self.subset_chosen[dst] = chosen[disc_rows].astype(np.int16)
        # Rows that are not Play/Discard only need zeroed count/chosen metadata so
        # SubsetScorerHead/active_subset_batch ignores them without wasting ~101 MB/cycle
        # zeroing unread masks/feats.
        other_rows = np.nonzero((act != 3) & (act != 4))[0]
        if other_rows.size:
            dst = idx[other_rows]
            self.subset_counts[dst] = 0
            self.subset_chosen[dst] = 0

    def write_native_pointer_at(
        self,
        indices: np.ndarray,
        *,
        action_type_mask_u32: np.ndarray | None = None,
        entity_mask_u64: np.ndarray | None = None,
        action_type_mask_bool: np.ndarray | None = None,
        entity_mask_bool: np.ndarray | None = None,
        card_active: np.ndarray,
        card_min: np.ndarray,
        card_max: np.ndarray,
        card_allowed: np.ndarray,
        card_forced: np.ndarray,
        entity_slots: np.ndarray,
        card_targets: np.ndarray,
    ) -> None:
        """Scatter pointer mask metadata + sampled entity/card targets into the buffer."""
        if not self.pointer_mode:
            return
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        count = int(idx.shape[0])
        if count == 0:
            return
        if idx.min() < 0 or idx.max() >= self.capacity:
            raise IndexError("TokenRolloutBuffer index out of range")
        if action_type_mask_bool is not None:
            self.action_type_mask[idx] = action_type_mask_bool[:count]
        else:
            assert action_type_mask_u32 is not None
            at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
            at_u32 = np.asarray(action_type_mask_u32, dtype=np.uint32)[:count]
            self.action_type_mask[idx] = (
                (at_u32[:, None] >> at_bits[None, :]) & np.uint32(1)
            ).astype(bool)
        if entity_mask_bool is not None:
            self.entity_mask[idx] = entity_mask_bool[:count]
        else:
            assert entity_mask_u64 is not None
            ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
            ent_u64 = np.asarray(entity_mask_u64, dtype=np.uint64)[:count]
            self.entity_mask[idx] = (
                (ent_u64[:, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)
            ).astype(bool)
        self.card_active[idx] = np.asarray(card_active, dtype=np.uint8)[:count]
        self.card_min[idx] = np.asarray(card_min, dtype=np.uint8)[:count]
        self.card_max[idx] = np.asarray(card_max, dtype=np.uint8)[:count]
        self.card_allowed[idx] = np.asarray(card_allowed, dtype=np.uint32)[:count]
        self.card_forced[idx] = np.asarray(card_forced, dtype=np.uint32)[:count]
        self.pointer_entity_slots[idx] = np.asarray(entity_slots, dtype=np.int64)[:count]
        self.pointer_card_targets[idx] = np.asarray(card_targets, dtype=np.int64)[:count]

    def batch_tensors(
        self,
        indices: np.ndarray | torch.Tensor | slice | None = None,
        *,
        device: torch.device,
        non_blocking: bool = False,
        include_subsets: bool = True,
        include_pointer: bool = True,
        include_privileged: bool = True,
        include_action_mask: bool = True,
    ) -> dict[str, Any]:
        if self.size == 0:
            raise ValueError("Empty rollout buffer")
        if indices is None:
            idx: np.ndarray | slice = slice(0, self.size)
        elif isinstance(indices, slice):
            idx = indices
        elif isinstance(indices, torch.Tensor):
            idx = indices.detach().cpu().numpy()
        else:
            idx = np.asarray(indices)
        # The rollout buffer itself is always CPU-resident numpy storage. For CUDA
        # training, stage each requested (micro)batch through pinned host memory so the
        # H2D copy can overlap with the previous microbatch's forward/backward.
        use_pinned = bool(non_blocking) and device.type == "cuda"

        def _to_device(arr: np.ndarray, *, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = torch.from_numpy(arr)
            if dtype is not None:
                t = t.to(dtype=dtype)
            if use_pinned:
                t = t.pin_memory()
                return t.to(device, non_blocking=True)
            return t.to(device)

        g = _to_device(self.global_feats[idx])
        groups = [_to_device(self.groups[name][idx]) for name in TOKEN_GROUPS]
        cats = _to_device(self.cat_ids[idx], dtype=torch.long)
        pad = _to_device(self.pad_mask[idx])
        priv = (
            _to_device(self.privileged[idx])
            if include_privileged
            else None
        )
        out: dict[str, Any] = {
            "global": g,
            "groups": groups,
            "cat_ids": cats,
            "pad_mask": pad,
            "privileged": priv,
        }
        if self.use_physics_skip:
            out["physics_summary"] = _to_device(self.physics_summary[idx])
        if include_action_mask:
            out["action_mask"] = _to_device(self.action_mask[idx])
        if include_subsets and self.enable_subset_scorer:
            out["subset_masks"] = _to_device(
                np.ascontiguousarray(self.subset_masks[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["subset_feats"] = _to_device(
                self.subset_feats[idx], dtype=torch.float32
            )
            out["subset_counts"] = _to_device(
                np.ascontiguousarray(self.subset_counts[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["subset_chosen"] = _to_device(
                np.ascontiguousarray(self.subset_chosen[idx], dtype=np.int64),
                dtype=torch.long,
            )
        if include_pointer and self.pointer_mode:
            out["action_type_mask"] = _to_device(self.action_type_mask[idx])
            out["entity_mask"] = _to_device(self.entity_mask[idx])
            out["card_active"] = _to_device(
                np.ascontiguousarray(self.card_active[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["card_min"] = _to_device(
                np.ascontiguousarray(self.card_min[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["card_max"] = _to_device(
                np.ascontiguousarray(self.card_max[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["card_allowed"] = _to_device(
                np.ascontiguousarray(self.card_allowed[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["card_forced"] = _to_device(
                np.ascontiguousarray(self.card_forced[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["pointer_entity_slots"] = _to_device(
                np.ascontiguousarray(self.pointer_entity_slots[idx], dtype=np.int64),
                dtype=torch.long,
            )
            out["pointer_card_targets"] = _to_device(
                np.ascontiguousarray(self.pointer_card_targets[idx], dtype=np.int64),
                dtype=torch.long,
            )
        return out

    def active_subset_batch(
        self,
        idx_np: np.ndarray,
        *,
        device: torch.device,
        non_blocking: bool = False,
        include_teacher_subset: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Transfer only active Play/Discard subset rows (fp16 H2D -> fp32 on device)."""
        use_pinned = bool(non_blocking) and device.type == "cuda"

        def _to_dev(arr: np.ndarray, *, dtype: torch.dtype | None = None) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if dtype is not None:
                t = t.to(dtype=dtype)
            if use_pinned:
                t = t.pin_memory()
                return t.to(device, non_blocking=True)
            return t.to(device)

        acts = self.actions[idx_np]
        cnts = self.subset_counts[idx_np].reshape(-1)
        play_rel = np.nonzero((acts == 3) & (cnts > 0))[0]
        disc_rel = np.nonzero((acts == 4) & (cnts > 0))[0]
        out: dict[str, torch.Tensor] = {
            "play_idx": _to_dev(play_rel.astype(np.int64, copy=False)),
            "disc_idx": _to_dev(disc_rel.astype(np.int64, copy=False)),
        }
        want_teacher_sub = bool(
            include_teacher_subset
            and getattr(self, "teacher_has_subset_kl", False)
            and getattr(self, "teacher_subset_log_probs", None) is not None
        )
        for prefix, rel in (("play", play_rel), ("disc", disc_rel)):
            if rel.size == 0:
                continue
            gidx = idx_np[rel]
            out[f"{prefix}_masks_act"] = _to_dev(
                self.subset_masks[gidx].astype(np.int64, copy=False), dtype=torch.long
            )
            # IEEE-754 float16 -> float32 widening is 0-ULP exact on CPU/MPS/CUDA.
            feats_dev = _to_dev(self.subset_feats[gidx])
            out[f"{prefix}_feats_act"] = (
                feats_dev.float() if feats_dev.dtype == torch.float16 else feats_dev
            )
            out[f"{prefix}_counts_act"] = _to_dev(
                self.subset_counts[gidx].astype(np.int64, copy=False), dtype=torch.long
            )
            out[f"{prefix}_chosen_act"] = _to_dev(
                self.subset_chosen[gidx].astype(np.int64, copy=False), dtype=torch.long
            )
            if want_teacher_sub:
                assert self.teacher_subset_log_probs is not None
                out[f"{prefix}_teacher_lp_act"] = _to_dev(
                    self.teacher_subset_log_probs[gidx]
                )
        return out

    def compact_byte_size(
        self,
        *,
        include_pointer: bool = True,
        include_privileged: bool = True,
    ) -> int:
        n = int(self.size)
        if n <= 0:
            return 0
        total = self.global_feats[:n].nbytes + self.pad_mask[:n].nbytes + self.action_mask[:n].nbytes
        total += self.cat_ids[:n].size * 4  # int32 staged
        total += sum(self.groups[name][:n].nbytes for name in TOKEN_GROUPS)
        total += n * 8 * 2  # actions + phase_idx as int64
        if self.use_physics_skip:
            total += self.physics_summary[:n].nbytes
        if include_privileged:
            total += self.privileged[:n].nbytes
        if include_pointer and self.pointer_mode:
            total += self.action_type_mask[:n].nbytes
            total += n * POINTER_ENTITY_SEQ_LEN  # entity_mask_sel [N, 49] bool
            total += n * POINTER_NUM_CARD_ENTITIES * (1 + 1 + 1 + 4 + 4)  # native uint8/int32
            total += n * 8 * 2  # pointer_entity_slots + pointer_card_targets as int64
        return int(total)

    def stage_compact_tensors(
        self,
        *,
        device: torch.device,
        max_bytes: int = 1_500_000_000,
        non_blocking: bool = False,
        include_privileged: bool = True,
        include_teacher: bool = True,
        include_subsets: bool = False,
        play_scorer: Any | None = None,
        disc_scorer: Any | None = None,
        precompute_phys_dtype: torch.dtype | None = None,
    ) -> dict[str, Any] | None:
        """Stage compact tensors (and optional packed active subsets) on device once per cycle."""
        if self.size <= 0:
            return None
        est = self.compact_byte_size(
            include_pointer=self.pointer_mode,
            include_privileged=include_privileged,
        )
        if est > int(max_bytes):
            return None
        n = int(self.size)
        use_pinned = bool(non_blocking) and device.type == "cuda"

        def _to_device(
            arr: np.ndarray, *, dtype: torch.dtype | None = None
        ) -> torch.Tensor:
            c = np.ascontiguousarray(arr)
            if c.dtype == np.uint32:
                c = np.ascontiguousarray(c, dtype=np.int32)
            elif c.dtype == np.uint16:
                c = np.ascontiguousarray(c, dtype=np.int32)
            t = torch.from_numpy(c)
            if dtype is not None:
                t = t.to(dtype=dtype)
            if use_pinned:
                t = t.pin_memory()
                return t.to(device, non_blocking=True)
            return t.to(device)

        actions_np = self.actions[:n]
        base: dict[str, Any] = {
            "global": _to_device(self.global_feats[:n]),
            "groups": [_to_device(self.groups[name][:n]) for name in TOKEN_GROUPS],
            "cat_ids": _to_device(self.cat_ids[:n].astype(np.int32, copy=False), dtype=torch.int32),
            "pad_mask": _to_device(self.pad_mask[:n]),
            "privileged": _to_device(self.privileged[:n]) if include_privileged else None,
            "actions": _to_device(actions_np, dtype=torch.long),
            "phase_idx": _to_device(self.phase_idx[:n], dtype=torch.long),
        }
        if self.use_physics_skip:
            base["physics_summary"] = _to_device(self.physics_summary[:n])
        if not self.pointer_mode:
            base["action_mask"] = _to_device(self.action_mask[:n])
        else:
            base["action_type_mask"] = _to_device(self.action_type_mask[:n])
            # Pre-gather only the chosen action's entity mask row: [N, 49] (17x smaller than [N, 17, 49]).
            act_safe = np.clip(actions_np.astype(np.int64, copy=False), 0, POINTER_NUM_ACTION_TYPES - 1)
            ent_sel_np = self.entity_mask[np.arange(n), act_safe, :POINTER_ENTITY_SEQ_LEN]
            base["entity_mask"] = _to_device(ent_sel_np)
            # Keep native compact dtypes (uint8 / int32) instead of 4x-8x int64 bloat.
            base["card_active"] = _to_device(self.card_active[:n])
            base["card_min"] = _to_device(self.card_min[:n])
            base["card_max"] = _to_device(self.card_max[:n])
            base["card_allowed"] = _to_device(self.card_allowed[:n])
            base["card_forced"] = _to_device(self.card_forced[:n])
            base["pointer_entity_slots"] = _to_device(self.pointer_entity_slots[:n], dtype=torch.long)
            base["pointer_card_targets"] = _to_device(self.pointer_card_targets[:n], dtype=torch.long)
        if include_teacher:
            if self.pointer_mode:
                base["teacher_type_log_probs"] = _to_device(self.teacher_type_log_probs[:n])
                if (
                    getattr(self, "teacher_has_pointer_entity_kl", False)
                    and getattr(self, "teacher_pointer_entity_log_probs", None) is not None
                ):
                    base["teacher_pointer_entity_log_probs"] = _to_device(
                        self.teacher_pointer_entity_log_probs[:n]
                    )
            else:
                base["teacher_logits"] = _to_device(self.teacher_logits[:n])
        if include_subsets and self.enable_subset_scorer:
            rem_bytes = int(max_bytes) - est
            self._attach_active_subsets(
                base,
                device=device,
                max_bytes=rem_bytes,
                non_blocking=non_blocking,
                include_teacher_subset=bool(
                    include_teacher
                    and getattr(self, "teacher_has_subset_kl", False)
                    and getattr(self, "teacher_subset_log_probs", None) is not None
                ),
                play_scorer=play_scorer,
                disc_scorer=disc_scorer,
                precompute_phys_dtype=precompute_phys_dtype,
            )
        return base

    def _attach_active_subsets(
        self,
        staged: dict[str, Any],
        *,
        device: torch.device,
        max_bytes: int,
        non_blocking: bool = False,
        include_teacher_subset: bool = False,
        play_scorer: Any | None = None,
        disc_scorer: Any | None = None,
        precompute_phys_dtype: torch.dtype | None = None,
    ) -> bool:
        """Stage active Play/Discard subset rows once per cycle into ``staged``."""
        n = int(self.size)
        acts = self.actions[:n]
        cnts = self.subset_counts[:n].reshape(-1)
        play_mask_all = (acts == 3) & (cnts > 0)
        disc_mask_all = (acts == 4) & (cnts > 0)
        active_rows = np.nonzero(play_mask_all | disc_mask_all)[0].astype(np.int64, copy=False)
        k_total = int(active_rows.size)
        row_to_packed = np.full(n, -1, dtype=np.int32)
        if k_total > 0:
            row_to_packed[active_rows] = np.arange(k_total, dtype=np.int32)

        feat_dim_shape = self.subset_feats.shape[1:]
        bytes_per_row = (
            int(feat_dim_shape[0]) * 4  # masks int32
            + int(np.prod(feat_dim_shape)) * 2  # feats fp16
            + 4  # counts int32
            + 8  # chosen int64
        )
        if include_teacher_subset and self.teacher_subset_log_probs is not None:
            bytes_per_row += int(self.teacher_subset_log_probs.shape[1]) * 2
        est_sub = k_total * bytes_per_row
        if est_sub > int(max_bytes):
            return False

        meta: dict[str, Any] = {
            "row_to_packed": row_to_packed,
            "play_mask_all": play_mask_all,
            "disc_mask_all": disc_mask_all,
            "has_teacher": bool(
                include_teacher_subset and self.teacher_subset_log_probs is not None
            ),
            "k_total": k_total,
        }
        if k_total > 0:
            use_pinned = bool(non_blocking) and device.type == "cuda"

            def _to_dev(
                arr: np.ndarray, *, dtype: torch.dtype | None = None
            ) -> torch.Tensor:
                c = np.ascontiguousarray(arr)
                t = torch.from_numpy(c)
                if dtype is not None:
                    t = t.to(dtype=dtype)
                if use_pinned:
                    t = t.pin_memory()
                    return t.to(device, non_blocking=True)
                return t.to(device)

            masks_p = _to_dev(
                self.subset_masks[active_rows].astype(np.int32, copy=False),
                dtype=torch.int32,
            )
            feats_p = _to_dev(self.subset_feats[active_rows])
            counts_p = _to_dev(
                self.subset_counts[active_rows].reshape(-1).astype(np.int32, copy=False),
                dtype=torch.int32,
            )
            chosen_p = _to_dev(
                self.subset_chosen[active_rows].reshape(-1).astype(np.int64, copy=False),
                dtype=torch.long,
            )
            meta["masks"] = masks_p
            meta["feats"] = feats_p
            meta["counts"] = counts_p
            meta["chosen"] = chosen_p
            if meta["has_teacher"]:
                assert self.teacher_subset_log_probs is not None
                meta["teacher_lp"] = _to_dev(self.teacher_subset_log_probs[active_rows])
            # Optional #6: precompute static fp32-derived phys_in & play score_ratio once per cycle.
            if (
                play_scorer is not None
                and disc_scorer is not None
                and hasattr(play_scorer, "precompute_static_phys")
                and hasattr(disc_scorer, "precompute_static_phys")
            ):
                phys_dt = (
                    precompute_phys_dtype
                    if precompute_phys_dtype is not None
                    else torch.float32
                )
                m = int(feats_p.shape[1])
                fdim = int(feats_p.shape[2])
                extra_bytes = k_total * m * (fdim * 3) * (2 if phys_dt == torch.float16 else 4)
                extra_bytes += k_total * m * 4
                if est_sub + extra_bytes <= int(max_bytes):
                    is_play_p = play_mask_all[active_rows]
                    play_p_idx_np = np.nonzero(is_play_p)[0].astype(np.int64, copy=False)
                    disc_p_idx_np = np.nonzero(~is_play_p)[0].astype(np.int64, copy=False)
                    phys_in_p = torch.empty(
                        (k_total, m, fdim * 3), dtype=phys_dt, device=device
                    )
                    score_ratio_p = torch.zeros(
                        (k_total, m), dtype=torch.float32, device=device
                    )
                    if play_p_idx_np.size > 0:
                        pi_t = torch.from_numpy(play_p_idx_np).to(
                            device=device, dtype=torch.long
                        )
                        p_phys, p_sr = play_scorer.precompute_static_phys(
                            feats_p.index_select(0, pi_t),
                            counts_p.index_select(0, pi_t),
                            out_dtype=phys_dt,
                        )
                        phys_in_p.index_copy_(0, pi_t, p_phys)
                        if p_sr is not None:
                            score_ratio_p.index_copy_(0, pi_t, p_sr)
                    if disc_p_idx_np.size > 0:
                        di_t = torch.from_numpy(disc_p_idx_np).to(
                            device=device, dtype=torch.long
                        )
                        d_phys, _d_sr = disc_scorer.precompute_static_phys(
                            feats_p.index_select(0, di_t),
                            counts_p.index_select(0, di_t),
                            out_dtype=phys_dt,
                        )
                        phys_in_p.index_copy_(0, di_t, d_phys)
                    meta["phys_in"] = phys_in_p
                    meta["score_ratio"] = score_ratio_p
        staged["_subset_meta"] = meta
        return True


def fill_anchor_logits(
    anchor_model: BalatroEntityTokenTransformer,
    buffer: TokenRolloutBuffer,
    *,
    device: torch.device,
    batch_size: int = 4096,
) -> None:
    """Populate teacher log-prob targets from a frozen token-model KL anchor.

    When both anchor and buffer enable ``pointer_v1`` and ``enable_subset_scorer``,
    also populates learner-side fp16 buffers for ``play_subset``, ``disc_subset``,
    and ``pointer_entity`` KL kickstart. Uses ``-10000.0`` (fp16-safe sentinel) for
    masked entries and clamps valid log-probs to ``>= -60000.0`` to avoid fp16 ``-inf``.
    """
    _FP16_MASK_SENTINEL = -10000.0
    _FP16_LOGP_MIN = -60000.0

    anchor_has_subset = bool(
        getattr(anchor_model, "enable_subset_scorer", False)
        and getattr(buffer, "enable_subset_scorer", False)
    )
    anchor_has_pointer = bool(
        getattr(anchor_model, "policy_head_mode", "") == "pointer_v1"
        and getattr(buffer, "pointer_mode", False)
    )
    if anchor_has_subset:
        want_sub_shape = (buffer.capacity, SUBSET_MAX)
        if (
            buffer.teacher_subset_log_probs is None
            or buffer.teacher_subset_log_probs.shape != want_sub_shape
        ):
            buffer.teacher_subset_log_probs = np.full(
                want_sub_shape, _FP16_MASK_SENTINEL, dtype=np.float16
            )
        else:
            buffer.teacher_subset_log_probs[: buffer.size].fill(_FP16_MASK_SENTINEL)
    if anchor_has_pointer:
        want_ent_shape = (buffer.capacity, POINTER_ENTITY_SEQ_LEN)
        if (
            buffer.teacher_pointer_entity_log_probs is None
            or buffer.teacher_pointer_entity_log_probs.shape != want_ent_shape
        ):
            buffer.teacher_pointer_entity_log_probs = np.full(
                want_ent_shape, _FP16_MASK_SENTINEL, dtype=np.float16
            )
        else:
            buffer.teacher_pointer_entity_log_probs[: buffer.size].fill(
                _FP16_MASK_SENTINEL
            )

    was_training = anchor_model.training
    anchor_model.eval()
    with torch.no_grad():
        for start in range(0, buffer.size, batch_size):
            end = min(buffer.size, start + batch_size)
            idx = np.arange(start, end, dtype=np.int64)
            batch = buffer.batch_tensors(
                idx,
                device=device,
                include_subsets=False,
                include_pointer=bool(buffer.pointer_mode),
                include_privileged=False,
            )
            g, groups, cats, pad = slice_token_inputs_for_model(
                anchor_model,
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
            )
            if anchor_has_pointer:
                actions_np = buffer.actions[start:end]
                ent_active_np = np.nonzero(
                    np.isin(actions_np, POINTER_ENTITY_ACTION_TYPES)
                )[0].astype(np.int64, copy=False)
                actions_t = torch.from_numpy(
                    np.ascontiguousarray(actions_np, dtype=np.int64)
                ).to(device=device)
                ent_active_t = torch.from_numpy(ent_active_np).to(
                    device=device, dtype=torch.long
                )
                anchor_fwd = {
                    "compute_pointer_entity": True,
                    "entity_mask": batch["entity_mask"],
                    "chosen_action_type": actions_t,
                    "sparse_pointer_entity": True,
                    "pointer_entity_active_idx": ent_active_t,
                }
                if bool(getattr(anchor_model, "use_physics_skip", False)):
                    anchor_fwd["physics_summary"] = batch["physics_summary"]
                out = anchor_model(g, groups, cats, pad, **anchor_fwd)
                if ent_active_np.size > 0:
                    ent_logits_sel = out["pointer_entity_selected_logits"].float()
                    ent_logits_a = ent_logits_sel.index_select(0, ent_active_t)
                    at_a = actions_t.index_select(0, ent_active_t)
                    em_a = batch["entity_mask"].index_select(0, ent_active_t)
                    row_em_a = em_a[
                        torch.arange(ent_active_np.size, device=device),
                        at_a,
                        :POINTER_ENTITY_SEQ_LEN,
                    ].to(dtype=torch.bool)
                    has_valid = row_em_a.any(dim=-1)
                    row_fallback = torch.zeros_like(row_em_a)
                    row_fallback[:, 0] = True
                    safe_em = torch.where(
                        has_valid.unsqueeze(-1), row_em_a, row_fallback
                    )
                    ent_lp_a = F.log_softmax(
                        ent_logits_a.masked_fill(~safe_em, -1.0e9), dim=-1
                    )
                    ent_lp_a = ent_lp_a.clamp(min=_FP16_LOGP_MIN)
                    ent_lp_a = torch.where(
                        row_em_a & has_valid.unsqueeze(-1),
                        ent_lp_a,
                        torch.full_like(ent_lp_a, _FP16_MASK_SENTINEL),
                    )
                    assert buffer.teacher_pointer_entity_log_probs is not None
                    buffer.teacher_pointer_entity_log_probs[
                        start + ent_active_np
                    ] = ent_lp_a.to(dtype=torch.float16).detach().cpu().numpy()
            else:
                anchor_fwd = {"compute_pointer_entity": False}
                if bool(getattr(anchor_model, "use_physics_skip", False)):
                    anchor_fwd["physics_summary"] = batch["physics_summary"]
                out = anchor_model(g, groups, cats, pad, **anchor_fwd)
            logits = out["policy_logits"].float()
            if buffer.pointer_mode:
                if getattr(anchor_model, "policy_head_mode", "") == "pointer_v1":
                    at_mask = torch.from_numpy(buffer.action_type_mask[start:end]).to(
                        device=logits.device
                    )
                    type_log_probs = F.log_softmax(
                        logits.masked_fill(~at_mask, -1e9), dim=-1
                    )
                else:
                    from balatro_fsd.training.policy_math import (
                        macro_teacher_to_pointer_log_probs,
                    )

                    macro_mask = torch.from_numpy(buffer.action_mask[start:end]).to(
                        device=logits.device
                    )
                    type_log_probs = macro_teacher_to_pointer_log_probs(logits, macro_mask)
                buffer.teacher_type_log_probs[start:end] = (
                    type_log_probs.detach().cpu().numpy().astype(np.float32, copy=False)
                )
            else:
                logits_np = logits.detach().cpu().numpy()
                buffer.teacher_logits[start:end] = logits_np.astype(
                    np.float32, copy=False
                )
            if anchor_has_subset:
                assert buffer.teacher_subset_log_probs is not None
                sub_act = buffer.active_subset_batch(
                    idx, device=device, include_teacher_subset=False
                )
                cls_out = out["features"]
                hand_out = out["hand_out"]
                hand_valid = (~out["hand_pad_mask"]).to(device=device)
                for prefix, scorer in (
                    ("play", anchor_model.play_scorer),
                    ("disc", anchor_model.disc_scorer),
                ):
                    rows_t = sub_act[f"{prefix}_idx"]
                    if rows_t.numel() == 0:
                        continue
                    counts_a = sub_act[f"{prefix}_counts_act"]
                    k_rows = int(rows_t.numel())
                    bucket = next_fixed_bucket(k_rows)
                    sub_logits = scorer(
                        pad_first_dim(cls_out.index_select(0, rows_t), bucket, 0.0),
                        pad_first_dim(hand_out.index_select(0, rows_t), bucket, 0.0),
                        pad_first_dim(hand_valid.index_select(0, rows_t), bucket, False),
                        pad_first_dim(sub_act[f"{prefix}_masks_act"], bucket, 0),
                        pad_first_dim(sub_act[f"{prefix}_feats_act"], bucket, 0.0),
                        pad_first_dim(counts_a, bucket, 1),
                    )[:k_rows].float()
                    m = sub_logits.shape[1]
                    valid = torch.arange(m, device=device).unsqueeze(
                        0
                    ) < counts_a.unsqueeze(1)
                    has_valid = valid.any(dim=-1)
                    row_fallback = torch.zeros_like(valid)
                    row_fallback[:, 0] = True
                    safe_valid = torch.where(
                        has_valid.unsqueeze(-1), valid, row_fallback
                    )
                    sub_lp = F.log_softmax(
                        sub_logits.masked_fill(~safe_valid, -1.0e9), dim=-1
                    )
                    sub_lp = sub_lp.clamp(min=_FP16_LOGP_MIN)
                    sub_lp = torch.where(
                        valid & has_valid.unsqueeze(-1),
                        sub_lp,
                        torch.full_like(sub_lp, _FP16_MASK_SENTINEL),
                    )
                    rows_cpu = rows_t.detach().cpu().numpy()
                    buffer.teacher_subset_log_probs[start + rows_cpu, :m] = (
                        sub_lp.to(dtype=torch.float16).detach().cpu().numpy()
                    )
    buffer.teacher_has_subset_kl = anchor_has_subset
    buffer.teacher_has_pointer_entity_kl = anchor_has_pointer
    if was_training:
        anchor_model.train()


def slice_staged_batch(
    staged: dict[str, Any],
    sub_idx: torch.Tensor,
) -> dict[str, Any]:
    """Slice a staged compact tensor dict on-device via ``index_select``."""
    out: dict[str, Any] = {}
    for k, v in staged.items():
        if k.startswith("_"):
            continue
        if v is None:
            out[k] = None
        elif k == "groups":
            out[k] = [g.index_select(0, sub_idx) for g in v]
        else:
            out[k] = v.index_select(0, sub_idx)
    return out


def slice_staged_batch_contiguous(
    staged: dict[str, Any],
    start: int,
    end: int,
) -> dict[str, Any]:
    """Zero-copy contiguous view slice over a staged compact tensor dict."""
    out: dict[str, Any] = {}
    for k, v in staged.items():
        if k.startswith("_"):
            continue
        if v is None:
            out[k] = None
        elif k == "groups":
            out[k] = [g[start:end] for g in v]
        else:
            out[k] = v[start:end]
    return out


def slice_staged_subsets(
    staged: dict[str, Any],
    idx_np: np.ndarray,
    *,
    device: torch.device,
    include_teacher_subset: bool = False,
) -> dict[str, torch.Tensor]:
    """Slice pre-staged compact Play/Discard active subset tensors for a minibatch."""
    meta = staged["_subset_meta"]
    row_to_packed = meta["row_to_packed"]
    play_rel = np.nonzero(meta["play_mask_all"][idx_np])[0]
    disc_rel = np.nonzero(meta["disc_mask_all"][idx_np])[0]
    out: dict[str, torch.Tensor] = {
        "play_idx": torch.from_numpy(play_rel.astype(np.int64, copy=False)).to(device),
        "disc_idx": torch.from_numpy(disc_rel.astype(np.int64, copy=False)).to(device),
    }
    want_teacher = bool(include_teacher_subset and meta.get("has_teacher", False))
    has_phys = "phys_in" in meta
    for prefix, rel in (("play", play_rel), ("disc", disc_rel)):
        if rel.size == 0:
            continue
        p_idx_np = row_to_packed[idx_np[rel]].astype(np.int64, copy=False)
        p_idx_t = torch.from_numpy(p_idx_np).to(device=device, dtype=torch.long)
        out[f"{prefix}_masks_act"] = meta["masks"].index_select(0, p_idx_t)
        out[f"{prefix}_feats_act"] = meta["feats"].index_select(0, p_idx_t)
        out[f"{prefix}_counts_act"] = meta["counts"].index_select(0, p_idx_t)
        out[f"{prefix}_chosen_act"] = meta["chosen"].index_select(0, p_idx_t)
        if want_teacher:
            out[f"{prefix}_teacher_lp_act"] = meta["teacher_lp"].index_select(0, p_idx_t)
        if has_phys:
            out[f"{prefix}_phys_in_act"] = meta["phys_in"].index_select(0, p_idx_t)
            if prefix == "play":
                out["play_score_ratio_act"] = meta["score_ratio"].index_select(0, p_idx_t)
    return out


def evaluate_buffer(
    model: BalatroEntityTokenTransformer,
    buffer: TokenRolloutBuffer,
    targets_norm: np.ndarray,
    *,
    value_std: float,
    device: torch.device,
    batch_size: int = 4096,
    eval_temp: float = 1.5,
    staged: dict[str, Any] | None = None,
    has_teacher: bool = True,
) -> dict[str, Any]:
    """Run masked teacher/value metrics over a rollout buffer with the current model."""
    metrics = PhaseMetrics()
    buckets = ValueBucketMetrics()
    was_training = model.training
    model.eval()
    use_priv = model_uses_privileged_inputs(model)
    pointer_mode = bool(
        getattr(buffer, "pointer_mode", False)
        or getattr(model, "policy_head_mode", "") == "pointer_v1"
    )
    with torch.no_grad():
        for start in range(0, buffer.size, batch_size):
            end = min(buffer.size, start + batch_size)
            idx = np.arange(start, end)
            if staged is not None:
                batch = slice_staged_batch_contiguous(staged, start, end)
            else:
                batch = buffer.batch_tensors(
                    idx,
                    device=device,
                    include_subsets=False,
                    include_pointer=pointer_mode,
                    include_privileged=use_priv,
                )
            priv = batch["privileged"] if use_priv else None
            fwd_kwargs: dict[str, Any] = {}
            if getattr(model, "policy_head_mode", "") == "pointer_v1":
                fwd_kwargs["compute_pointer_entity"] = False
            if bool(getattr(model, "use_physics_skip", False)):
                fwd_kwargs["physics_summary"] = batch["physics_summary"]
            out = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                privileged=priv,
                **fwd_kwargs,
            )
            student_logits = out["policy_logits"]
            logits_f = student_logits.float()
            if pointer_mode:
                action_mask = batch["action_type_mask"]
                s_ent = masked_entropy(logits_f, action_mask)
                if has_teacher:
                    teacher_log_probs = (
                        batch["teacher_type_log_probs"]
                        if staged is not None and "teacher_type_log_probs" in batch
                        else torch.from_numpy(buffer.teacher_type_log_probs[idx]).to(
                            device
                        )
                    )
                    kl1 = masked_type_teacher_kl(
                        logits_f, teacher_log_probs, action_mask, temperature=1.0
                    )
                    kl15 = masked_type_teacher_kl(
                        logits_f,
                        teacher_log_probs,
                        action_mask,
                        temperature=eval_temp,
                    )
                    t_has_valid = action_mask.any(dim=-1)
                    t_lp_in = teacher_log_probs.to(device=device, dtype=torch.float32)
                    t_logp = F.log_softmax(
                        torch.where(
                            action_mask,
                            t_lp_in,
                            torch.full_like(t_lp_in, -1e9),
                        ),
                        dim=-1,
                    )
                    t_ent = torch.where(
                        t_has_valid,
                        -(t_logp.exp() * t_logp).sum(dim=-1),
                        torch.zeros_like(s_ent),
                    )
                    s_argmax = torch.where(
                        action_mask, logits_f, torch.full_like(logits_f, -1e9)
                    ).argmax(dim=-1)
                    t_argmax = torch.where(
                        action_mask, t_lp_in, torch.full_like(t_lp_in, -1e9)
                    ).argmax(dim=-1)
                    top1 = torch.where(
                        t_has_valid,
                        (s_argmax == t_argmax).float(),
                        torch.zeros_like(s_ent),
                    )
                else:
                    z = logits_f.new_zeros(logits_f.shape[0])
                    kl1 = z
                    kl15 = z
                    t_ent = z
                    top1 = z
            else:
                action_mask = batch["action_mask"]
                s_ent = masked_entropy(logits_f, action_mask)
                if has_teacher:
                    teacher_logits = (
                        batch["teacher_logits"]
                        if staged is not None and "teacher_logits" in batch
                        else torch.from_numpy(buffer.teacher_logits[idx]).to(device)
                    )
                    kl1 = masked_teacher_kl(
                        logits_f, teacher_logits, action_mask, temperature=1.0
                    )
                    kl15 = masked_teacher_kl(
                        logits_f, teacher_logits, action_mask, temperature=eval_temp
                    )
                    t_ent = masked_entropy(teacher_logits, action_mask)
                    t_l_in = teacher_logits.to(device=device, dtype=torch.float32)
                    s_argmax = torch.where(
                        action_mask, logits_f, torch.full_like(logits_f, -1e9)
                    ).argmax(dim=-1)
                    t_argmax = torch.where(
                        action_mask, t_l_in, torch.full_like(t_l_in, -1e9)
                    ).argmax(dim=-1)
                    top1 = torch.where(
                        action_mask.any(dim=-1),
                        (s_argmax == t_argmax).float(),
                        torch.zeros_like(s_ent),
                    )
                else:
                    z = logits_f.new_zeros(logits_f.shape[0])
                    kl1 = z
                    kl15 = z
                    t_ent = z
                    top1 = z
            values = out["value"].reshape(-1)
            target_t = torch.from_numpy(np.asarray(targets_norm[idx], dtype=np.float32)).to(device)
            # Single host transfer per batch instead of 7 separate .cpu().numpy() syncs.
            stacked = (
                torch.stack(
                    [
                        kl1.float(),
                        kl15.float(),
                        top1.float(),
                        s_ent.float(),
                        t_ent.float(),
                        values.float(),
                        target_t.float(),
                    ],
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            kl1_l = stacked[:, 0]
            kl15_l = stacked[:, 1]
            top1_l = stacked[:, 2]
            se_l = stacked[:, 3]
            te_l = stacked[:, 4]
            val_l = stacked[:, 5]
            tgt_l = stacked[:, 6]
            ph_l = buffer.phase_idx[idx]
            act_l = buffer.actions[idx]
            ante_l = buffer.ante[idx]
            dollars_l = buffer.dollars[idx]
            metrics.update_batch(
                ph_l,
                kl1=kl1_l,
                kl15=kl15_l,
                top1=top1_l,
                teacher_ent=te_l,
                student_ent=se_l,
                target_value=tgt_l,
                pred_value=val_l,
                actions=act_l,
            )
            buckets.update_batch(
                ante_l,
                dollars_l,
                target_value=tgt_l,
                pred_value=val_l,
            )
    if was_training:
        model.train()
    result = metrics.metrics(value_std=value_std)
    result["value_buckets"] = buckets.metrics(value_std=value_std, min_cell_count=50)
    return result

