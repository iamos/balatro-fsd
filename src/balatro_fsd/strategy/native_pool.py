"""Shared adapter for the native closed-loop pool and fixed-shape buffers.

Centralizes native pool creation, observation/action buffer allocation, buffer
argument binding, and decoded-action copies so strategy and review callers share
one surface without importing review-private helpers.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

try:  # Keep pure buffer/allocation helpers importable without torch.
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

from balatro_fsd.training.obs_versions import (
    ENTITY_SLOTS,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    group_flat_dim_for_version,
    group_flat_offsets_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)

# Mirrors the public pointer action schema constants in token_model/review.
NUM_POINTER_ACTION_TYPES = 17
POINTER_ENTITY_SEQ_LEN = 49
POINTER_NUM_CARD_ENTITIES = 9
SUBSET_MAX = 256
SUBSET_FEAT_DIM = 10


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
    g_dim = global_token_dim_for_version(version)
    grp_dim = group_flat_dim_for_version(version)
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
        offsets = group_flat_offsets_for_version(version)
        dims = group_dims_for_version(version)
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




# Public aliases (private names retained for existing imports/tests).
alloc_pool_array = _alloc_pool_array
allocate_pool_obs_buffers = _allocate_pool_obs_buffers
allocate_pool_action_buffers = _allocate_pool_action_buffers
pool_obs_args = _pool_obs_args
build_pool_device_inputs = _pool_build_device_inputs


def create_native_closed_loop_pool(
    *,
    capacity: int,
    obs_version: str,
    rayon_threads: int = 1,
    seed_max_index: int = 1999,
    pool_cls: Any | None = None,
) -> Any:
    """Create a native closed-loop pool with the canonical capacity/binding args."""
    if pool_cls is None:
        from balatro_fsd._native import NativeClosedLoopPool

        pool_cls = NativeClosedLoopPool
    return pool_cls(
        capacity=int(capacity),
        obs_version=obs_version,
        rayon_threads=int(rayon_threads),
        seed_max_index=int(seed_max_index),
    )


def store_pool_actions(
    obs_buffers: Mapping[str, Any],
    action_buffers: Mapping[str, Any],
    decoded: Mapping[str, Any],
    p_win_buf: Any,
) -> None:
    """Bind decoded policy outputs onto the pool's preallocated action buffers."""
    np.copyto(
        action_buffers["action_types"],
        decoded["actions"].astype(np.uint8),
    )
    np.copyto(
        action_buffers["entity_slots"],
        decoded["entity_slots"].astype(np.uint8),
    )
    np.copyto(
        action_buffers["card_masks"],
        decoded["card_masks"].astype(np.uint32),
    )
    np.copyto(
        action_buffers["target_masks"],
        decoded["target_masks"].astype(np.uint32),
    )
    np.copyto(action_buffers["action_gen"], obs_buffers["slot_gen"])
    np.copyto(p_win_buf, decoded["p_win"])


class NativeClosedLoopPoolAdapter:
    """Native closed-loop pool plus its fixed-shape observation/action buffers."""

    def __init__(
        self,
        *,
        capacity: int,
        obs_version: str,
        rayon_threads: int = 1,
        seed_max_index: int = 1999,
        pool_cls: Any | None = None,
        pin_memory: bool = False,
    ) -> None:
        self.capacity = int(capacity)
        self.obs_version = str(obs_version)
        self.pool = create_native_closed_loop_pool(
            capacity=self.capacity,
            obs_version=self.obs_version,
            rayon_threads=int(rayon_threads),
            seed_max_index=int(seed_max_index),
            pool_cls=pool_cls,
        )
        self.obs_buffers = allocate_pool_obs_buffers(
            self.capacity, self.obs_version, pin_memory=pin_memory
        )
        self.action_buffers = allocate_pool_action_buffers(
            self.capacity, pin_memory=pin_memory
        )
        self.p_win_buf = alloc_pool_array(
            (self.capacity,), np.float32, pin_memory=pin_memory
        )

    def obs_args(self) -> tuple[Any, ...]:
        return pool_obs_args(self.obs_buffers)

    def store_actions(self, decoded: Mapping[str, Any]) -> None:
        store_pool_actions(
            self.obs_buffers, self.action_buffers, decoded, self.p_win_buf
        )

    def initial_fill(self) -> Any:
        return self.pool.initial_fill(*self.obs_args())

    def step_and_refill(self, decoded: Mapping[str, Any] | None = None) -> Any:
        if decoded is not None:
            self.store_actions(decoded)
        return self.pool.step_and_refill(
            *self.obs_args(),
            self.action_buffers["action_types"],
            self.action_buffers["entity_slots"],
            self.action_buffers["card_masks"],
            self.action_buffers["target_masks"],
            self.action_buffers["action_gen"],
            self.p_win_buf,
        )
