"""Atomic checkpointing, RNG state, weight hashes, and v8->v9 warm-start helpers."""

from __future__ import annotations

import atexit
import copy
import hashlib
import math
import os
import random
import threading
import uuid
import warnings
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training.encoder import ENTITY_DIM, GLOBAL_DIM, MAX_ENTITIES
from balatro_fsd.training.obs_versions import (
    DEFAULT_OBS_VERSION,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GLOBAL_TOKEN_DIM_V10,
    GLOBAL_TOKEN_DIM_V11,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_DIMS_V11,
    GROUP_MAX_SLOTS,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    OBS_VERSION_V10,
    OBS_VERSION_V11,
    TOKEN_GROUPS,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_H3_START,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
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
    V41_DEFAULT_CLS_READOUT_INIT_STD,
    V41_DEFAULT_NEW_FEATURE_INIT_SCALE,
    V41_DEFAULT_NEW_FEATURE_INIT_STD,
    V42_DEFAULT_READOUT_GATE_INIT,
    V42_DEFAULT_READOUT_MODE,
    V42_READOUT_MODES,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    normalize_v42_readout_mode,
)

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
NUM_MACRO_ACTIONS = 36

# Checkpoint schema versions (v1: 4L d=256 legacy tap min(2, N-1); v2: dynamic N-2 tap for 6L+).
CHECKPOINT_SCHEMA_VERSION_V1: int = 1
CHECKPOINT_SCHEMA_VERSION_V2: int = 2
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: tuple[int, ...] = (
    CHECKPOINT_SCHEMA_VERSION_V1,
    CHECKPOINT_SCHEMA_VERSION_V2,
)


def normalize_checkpoint_schema_version(
    value: Any,
    *,
    default: int = CHECKPOINT_SCHEMA_VERSION_V1,
) -> int:
    """Validate and return a supported checkpoint schema version (1 or 2)."""
    if value is None:
        return int(default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"checkpoint_schema_version must be an int in "
            f"{SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS}, got {value!r}"
        )
    version = int(value)
    if version not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported checkpoint_schema_version={version}; "
            f"expected one of {SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS}"
        )
    return version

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
    "value_skip_combat.",
    "value_skip_shop.",
    "value_head_priv_combat.",
    "value_head_priv_shop.",
    "value_priv_skip_combat.",
    "value_priv_skip_shop.",
    "value_priv_extra_combat.",
    "value_priv_extra_shop.",
    "value_skip_mlp_combat.",
    "value_skip_mlp_shop.",
    "value_priv_skip_mlp_combat.",
    "value_priv_skip_mlp_shop.",
    "p_win_calib_head.",
    "p_win_head.",
    "ante_head.",
    "critic_mlp.",
)


from balatro_fsd.training.policy_math import (
    POLICY_HEAD_MODES,
    TeacherKlSchedule,
    hl_gauss_bin_edges_and_centers,
    hl_gauss_target_probs,
)

def weights_hash(
    model: torch.nn.Module,
    *,
    include_prefixes: tuple[str, ...] | None = None,
    exclude_prefixes: tuple[str, ...] | None = None,
) -> str:
    """Stable hash of selected model state tensors."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if include_prefixes is not None and not name.startswith(include_prefixes):
            continue
        if exclude_prefixes is not None and name.startswith(exclude_prefixes):
            continue
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def actor_hash(model: torch.nn.Module) -> str:
    return weights_hash(model, exclude_prefixes=CRITIC_PARAM_PREFIXES)


def critic_hash(model: torch.nn.Module) -> str:
    return weights_hash(model, include_prefixes=CRITIC_PARAM_PREFIXES)


def model_weight_hashes(model: torch.nn.Module) -> dict[str, str]:
    """Compute all actor/critic/trunk/subset digests in a single state_dict pass.

    This is bit-identical to calling ``actor_hash`` / ``critic_hash`` /
    ``weights_hash(...)`` separately but copies each parameter tensor to CPU once,
    eliminating the 8 full-model CPU copies per PPO cycle in the legacy trainer path.
    """
    hashers = {
        "all": hashlib.sha256(),
        "actor": hashlib.sha256(),
        "critic": hashlib.sha256(),
        "macro_trunk": hashlib.sha256(),
        "subset": hashlib.sha256(),
    }
    subset_prefixes = ("play_scorer.", "disc_scorer.")
    for name, tensor in model.state_dict().items():
        name_bytes = name.encode("utf-8")
        raw = tensor.detach().cpu().contiguous().numpy().tobytes()
        hashers["all"].update(name_bytes)
        hashers["all"].update(raw)
        in_critic = name.startswith(CRITIC_PARAM_PREFIXES)
        in_subset = name.startswith(subset_prefixes)
        if not in_critic:
            hashers["actor"].update(name_bytes)
            hashers["actor"].update(raw)
            if not in_subset:
                hashers["macro_trunk"].update(name_bytes)
                hashers["macro_trunk"].update(raw)
        if in_critic:
            hashers["critic"].update(name_bytes)
            hashers["critic"].update(raw)
        if in_subset:
            hashers["subset"].update(name_bytes)
            hashers["subset"].update(raw)
    return {key: h.hexdigest() for key, h in hashers.items()}


def checkpoint_obs_version(cfg: dict[str, Any]) -> str:
    return normalize_obs_version(cfg.get("obs_version", DEFAULT_OBS_VERSION))


class ObsVersionMismatchError(ValueError, RuntimeError):
    """Strict observation-version mismatch; also matches legacy RuntimeError callers."""


def ensure_obs_version_match(
    cfg: dict[str, Any],
    requested_version: str,
    *,
    source: str = "checkpoint",
    allow_v8_to_v9_warmstart: bool = False,
    allow_v9_to_v10_warmstart: bool = False,
    allow_v9_to_v11_warmstart: bool = False,
    allow_v10_to_v11_warmstart: bool = False,
) -> str:
    ckpt_version = checkpoint_obs_version(cfg)
    requested = normalize_obs_version(requested_version)
    if ckpt_version != requested:
        if (
            allow_v8_to_v9_warmstart
            and ckpt_version == OBS_VERSION_V8
            and requested == OBS_VERSION_V9
        ):
            return requested
        if (
            allow_v9_to_v10_warmstart
            and ckpt_version == OBS_VERSION_V9
            and requested == OBS_VERSION_V10
        ):
            return requested
        if (
            allow_v9_to_v11_warmstart
            and ckpt_version == OBS_VERSION_V9
            and requested == OBS_VERSION_V11
        ):
            return requested
        if (
            allow_v10_to_v11_warmstart
            and ckpt_version == OBS_VERSION_V10
            and requested == OBS_VERSION_V11
        ):
            return requested
        if (
            allow_v8_to_v9_warmstart
            and allow_v9_to_v10_warmstart
            and ckpt_version == OBS_VERSION_V8
            and requested == OBS_VERSION_V10
        ):
            return requested
        if (
            allow_v8_to_v9_warmstart
            and allow_v9_to_v10_warmstart
            and allow_v10_to_v11_warmstart
            and ckpt_version == OBS_VERSION_V8
            and requested == OBS_VERSION_V11
        ):
            return requested
        raise ObsVersionMismatchError(
            f"obs_version mismatch: {source} uses {ckpt_version!r} but requested "
            f"encoder version is {requested!r}"
        )
    return requested


def adapt_v8_state_dict_to_v9(
    state_dict: dict[str, torch.Tensor],
    *,
    v8_global_dim: int = GLOBAL_TOKEN_DIM_V8,
    v9_global_dim: int = GLOBAL_TOKEN_DIM_V9,
) -> dict[str, torch.Tensor]:
    """Explicit opt-in warm-start adapter: v8 ``global_proj.0.weight`` zero-padding.

    Only the first projection weight grows from ``(d_model, 190)`` to ``(d_model, 211)``.
    New columns ``[:, 190:211]`` are exactly zero so step-0 outputs are identical to the
    source v8 model when v9's appended deck features are zero (and also when arbitrary
    v9-only features are supplied because the corresponding weights start at zero).
    All other 164 keys are copied bit-identically.
    """
    if "global_proj.0.weight" not in state_dict:
        raise ValueError("v8 state_dict missing global_proj.0.weight")
    src = state_dict["global_proj.0.weight"]
    if src.ndim != 2 or int(src.shape[1]) != int(v8_global_dim):
        raise ValueError(
            "adapt_v8_state_dict_to_v9 expects global_proj.0.weight shape "
            f"(*, {v8_global_dim}), got {tuple(src.shape)}"
        )
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key == "global_proj.0.weight":
            expanded = tensor.new_zeros((int(tensor.shape[0]), int(v9_global_dim)))
            expanded[:, : int(v8_global_dim)] = tensor
            out[key] = expanded
        else:
            out[key] = tensor.clone()
    return out

def _validate_new_column_init_scale(scale: float) -> float:
    val = float(scale)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"new_column_init_scale must be finite and >= 0, got {scale!r}"
        )
    return val


def _new_column_noise(
    shape: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
    scale: float,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    noise = torch.randn(shape, generator=gen, dtype=torch.float32)
    return (noise * float(scale)).to(device=device, dtype=dtype)


def adapt_v9_state_dict_to_v10(
    state_dict: dict[str, torch.Tensor],
    *,
    v9_group_dims: Mapping[str, int] | None = None,
    v10_group_dims: Mapping[str, int] | None = None,
    token_groups: tuple[str, ...] | list[str] | None = None,
    new_column_init_scale: float = 0.0,
    new_column_init_seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Explicit opt-in warm-start adapter: v9 group projections zero-padded to v10.

    ``v10_zero_drop`` appends feature columns to the jokers, shop, pack and boss group
    projections. New columns are initialized to exactly zero by default so step-0
    outputs are identical to the source v9 model for both legacy and v10 inputs (the
    appended input channels contribute zero). With the opt-in v41
    ``new_column_init_scale > 0``, appended columns receive deterministic N(0, scale^2)
    noise instead (explicit zero-trap escape; outputs change from step 0). Every
    state_dict key is preserved and all other tensors are copied bit-identically.
    """
    scale = _validate_new_column_init_scale(new_column_init_scale)
    old_dims = {
        str(k): int(v) for k, v in (v9_group_dims or GROUP_DIMS_V8).items()
    }
    new_dims = {
        str(k): int(v) for k, v in (v10_group_dims or GROUP_DIMS_V10).items()
    }
    groups = tuple(str(g) for g in (token_groups or TOKEN_GROUPS))
    for group in groups:
        if group not in old_dims or group not in new_dims:
            raise ValueError(f"adapt_v9_state_dict_to_v10: missing dims for group {group!r}")
        if new_dims[group] < old_dims[group]:
            raise ValueError(
                f"adapt_v9_state_dict_to_v10: group {group!r} shrinks "
                f"{old_dims[group]} -> {new_dims[group]}"
            )
    out: dict[str, torch.Tensor] = {}
    padded = 0
    for key, tensor in state_dict.items():
        if key.startswith("group_projs.") and key.count(".") >= 3:
            # group_projs.<group_idx>.0.weight / .bias
            parts = key.split(".")
            if len(parts) == 4 and parts[1].isdigit():
                group_idx = int(parts[1])
                if 0 <= group_idx < len(groups):
                    group = groups[group_idx]
                    old_width = old_dims[group]
                    new_width = new_dims[group]
                    if key.endswith(".weight") and tensor.ndim == 2:
                        if int(tensor.shape[1]) != old_width:
                            raise ValueError(
                                f"adapt_v9_state_dict_to_v10: {key} shape "
                                f"{tuple(tensor.shape)} != (*, {old_width})"
                            )
                        if new_width > old_width:
                            expanded = tensor.new_zeros((int(tensor.shape[0]), new_width))
                            expanded[:, :old_width] = tensor
                            if scale > 0.0:
                                expanded[:, old_width:new_width] = _new_column_noise(
                                    (int(tensor.shape[0]), new_width - old_width),
                                    dtype=expanded.dtype,
                                    device=expanded.device,
                                    scale=scale,
                                    seed=int(new_column_init_seed)
                                    + 1009 * (group_idx + 1),
                                )
                            out[key] = expanded
                            padded += 1
                        else:
                            out[key] = tensor.clone()
                        continue
                    if key.endswith(".bias") and tensor.ndim == 1:
                        out[key] = tensor.clone()
                        continue
        out[key] = tensor.clone()
    _ = padded
    return out


def adapt_v10_state_dict_to_v11(
    state_dict: dict[str, torch.Tensor],
    *,
    v10_global_dim: int = GLOBAL_TOKEN_DIM_V10,
    v11_global_dim: int = GLOBAL_TOKEN_DIM_V11,
    new_column_init_scale: float = 0.0,
    new_column_init_seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Explicit opt-in warm-start adapter: v10 ``global_proj.0.weight`` zero-padding.

    ``v11_zero_drop_p2`` appends 41 GLOBAL feature columns (F6 7 + F10 34) and keeps
    the v10 group layout unchanged (1497 flat dims). Only
    ``global_proj.0.weight`` grows from ``(*, 211)`` to ``(*, 252)``;
    ``[:, 211:252]`` is exactly zero by default so step-0 outputs are identical to the
    source v10 model even with arbitrary non-zero F6/F10 inputs. With opt-in v41
    ``new_column_init_scale > 0``, appended columns receive deterministic N(0, scale^2)
    noise instead. All other keys/tensors are preserved bit-identically.
    """
    scale = _validate_new_column_init_scale(new_column_init_scale)
    if "global_proj.0.weight" not in state_dict:
        raise ValueError("v10 state_dict missing global_proj.0.weight")
    src = state_dict["global_proj.0.weight"]
    if src.ndim != 2 or int(src.shape[1]) != int(v10_global_dim):
        raise ValueError(
            "adapt_v10_state_dict_to_v11 expects global_proj.0.weight shape "
            f"(*, {int(v10_global_dim)}), got {tuple(src.shape)}"
        )
    if int(v11_global_dim) < int(v10_global_dim):
        raise ValueError(
            "adapt_v10_state_dict_to_v11 shrinks global width "
            f"{int(v10_global_dim)} -> {int(v11_global_dim)}"
        )
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key == "global_proj.0.weight":
            expanded = tensor.new_zeros((int(tensor.shape[0]), int(v11_global_dim)))
            expanded[:, : int(v10_global_dim)] = tensor
            if scale > 0.0:
                expanded[:, int(v10_global_dim) : int(v11_global_dim)] = (
                    _new_column_noise(
                        (
                            int(tensor.shape[0]),
                            int(v11_global_dim) - int(v10_global_dim),
                        ),
                        dtype=expanded.dtype,
                        device=expanded.device,
                        scale=scale,
                        seed=int(new_column_init_seed),
                    )
                )
            out[key] = expanded
        else:
            out[key] = tensor.clone()
    return out


def checkpoint_policy_head_mode(cfg: dict[str, Any]) -> str:
    return str(cfg.get("policy_head_mode", "phase_multi"))


def ensure_policy_head_mode_match(
    cfg: dict[str, Any],
    requested_mode: str,
    *,
    source: str = "checkpoint",
) -> str:
    ckpt_mode = checkpoint_policy_head_mode(cfg)
    requested = str(requested_mode)
    if requested not in POLICY_HEAD_MODES:
        raise RuntimeError(
            f"unsupported policy_head_mode {requested!r} (expected one of {POLICY_HEAD_MODES})"
        )
    if ckpt_mode != requested:
        raise RuntimeError(
            f"policy_head_mode mismatch: {source} uses {ckpt_mode!r} but requested "
            f"policy-head mode is {requested!r}"
        )
    return requested

def checkpoint_physics_summary_version(
    ckpt: Mapping[str, Any],
    *,
    source: str = "checkpoint",
) -> int:
    """Resolve/validate ``physics_summary_version`` (missing legacy => 1)."""
    raw_cfg = ckpt.get("config")
    if raw_cfg is not None and not isinstance(raw_cfg, Mapping):
        raise CheckpointFormatError(
            f"checkpoint {source}: config must be a mapping, got {type(raw_cfg).__name__}"
        )
    cfg = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    cfg_ver = cfg.get("physics_summary_version")
    top_ver = ckpt.get("physics_summary_version")
    for label, value in (
        ("config.physics_summary_version", cfg_ver),
        ("top-level physics_summary_version", top_ver),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or int(value) not in (1, 2):
            raise CheckpointFormatError(
                f"checkpoint {source}: {label} must be 1 or 2, got {value!r}"
            )
    if cfg_ver is not None and top_ver is not None and int(cfg_ver) != int(top_ver):
        raise CheckpointFormatError(
            f"checkpoint {source}: config.physics_summary_version={cfg_ver!r} "
            f"does not match top-level physics_summary_version={top_ver!r}"
        )
    if top_ver is not None:
        return int(top_ver)
    if cfg_ver is not None:
        return int(cfg_ver)
    return int(PHYSICS_SUMMARY_VERSION_LEGACY)


def zero_physics_h3_skip_columns(
    state_dict: dict[str, torch.Tensor],
    *,
    base_head_in_dim: int,
    physics_skip_dim: int,
    separate_physics_skip_heads: bool = False,
    use_dual_privileged_critic: bool = False,
    use_nonlinear_physics_skip: bool = False,
    use_p_win_head: bool = False,
) -> dict[str, torch.Tensor]:
    """Zero H3 skip columns 50..63 for explicit v1->v2 warm-start preservation.

    Applies to separate/fused/dual linear skip heads and nonlinear residual MLP fc1
    weights (plus p_win_calib_head's first linear layer when present). All other
    tensors are copied untouched.
    """
    out = dict(state_dict)
    skip_dim = int(physics_skip_dim)
    base_dim = int(base_head_in_dim)
    h3_start = int(PHYSICS_SUMMARY_H3_START)
    h3_end = min(skip_dim, int(PHYSICS_SUMMARY_DIM))
    if skip_dim <= h3_start or h3_end <= h3_start:
        return out

    def _zero_cols(key: str, start: int, end: int) -> None:
        weight = out.get(key)
        if weight is None or not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            return
        width = int(weight.shape[1])
        if width < end or start < 0:
            raise ValueError(
                f"zero_physics_h3_skip_columns: {key} shape {tuple(weight.shape)} "
                f"cannot zero columns {start}..{end}"
            )
        cloned = weight.clone()
        cloned[:, start:end] = 0.0
        out[key] = cloned

    # Separate physics-skip linear weights: shape [out, physics_skip_dim].
    for key in (
        "pointer_type_skip_combat.weight",
        "pointer_type_skip_shop.weight",
        "value_skip_combat.weight",
        "value_skip_shop.weight",
        "value_priv_skip_combat.weight",
        "value_priv_skip_shop.weight",
    ):
        weight = out.get(key)
        if (
            weight is not None
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and int(weight.shape[1]) == skip_dim
        ):
            _zero_cols(key, h3_start, h3_end)

    # Residual MLP fc1 weights: shape [hidden, physics_skip_dim].
    for prefix in (
        "pointer_type_skip_mlp_combat.",
        "pointer_type_skip_mlp_shop.",
        "value_skip_mlp_combat.",
        "value_skip_mlp_shop.",
        "value_priv_skip_mlp_combat.",
        "value_priv_skip_mlp_shop.",
    ):
        key = f"{prefix}fc1.weight"
        weight = out.get(key)
        if (
            weight is not None
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and int(weight.shape[1]) == skip_dim
        ):
            _zero_cols(key, h3_start, h3_end)

    # Fused split phase heads: shape [out, base_head_in_dim + physics_skip_dim].
    for key in (
        "pointer_type_head_combat.weight",
        "pointer_type_head_shop.weight",
        "value_head_combat.weight",
        "value_head_shop.weight",
    ):
        weight = out.get(key)
        if (
            weight is not None
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and int(weight.shape[1]) == base_dim + skip_dim
        ):
            _zero_cols(key, base_dim + h3_start, base_dim + h3_end)

    # Fused dual privileged critic heads: [out, base + skip + priv].
    for key in (
        "value_head_priv_combat.weight",
        "value_head_priv_shop.weight",
    ):
        weight = out.get(key)
        if (
            weight is not None
            and isinstance(weight, torch.Tensor)
            and weight.ndim == 2
            and int(weight.shape[1]) >= base_dim + skip_dim
        ):
            _zero_cols(key, base_dim + h3_start, base_dim + h3_end)

    # p_win_calib_head first linear layer receives head_in (base + skip).
    key = "p_win_calib_head.1.weight"
    weight = out.get(key)
    if (
        weight is not None
        and isinstance(weight, torch.Tensor)
        and weight.ndim == 2
        and int(weight.shape[1]) == base_dim + skip_dim
    ):
        _zero_cols(key, base_dim + h3_start, base_dim + h3_end)

    # Keep helper flags part of the explicit contract even when keys are absent.
    _ = (
        separate_physics_skip_heads,
        use_dual_privileged_critic,
        use_nonlinear_physics_skip,
        use_p_win_head,
    )
    return out


def adapt_state_dict_for_v33a_warmstart(
    state_dict: dict[str, torch.Tensor],
    *,
    use_split_phase_heads: bool = False,
    readout_fuse_mode: str = "add",
    d_model: int | None = None,
    use_physics_skip: bool = False,
    physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    separate_physics_skip_heads: bool = False,
    use_dual_privileged_critic: bool = False,
    priv_dim: int = 32,
) -> dict[str, torch.Tensor]:
    """Copy-init split Combat/Shop heads (and zero-pad concat/skip/priv tails) for 0-ULP step 0."""
    out = dict(state_dict)
    fuse_concat = str(readout_fuse_mode or "add") == "concat"
    skip_extra = int(physics_skip_dim) if use_physics_skip else 0
    if skip_extra < 0 or skip_extra > PHYSICS_SUMMARY_DIM:
        raise ValueError(f"physics_skip_dim out of range: {physics_skip_dim}")
    if d_model is None:
        global_w = out.get("global_proj.0.weight")
        if global_w is None or global_w.ndim != 2 or int(global_w.shape[0]) <= 0:
            raise ValueError(
                "adapt_state_dict_for_v33a_warmstart requires d_model when "
                "global_proj.0.weight is unavailable"
            )
        d_model = int(global_w.shape[0])

    dm = int(d_model)
    base_width = dm * 2 if fuse_concat else dm

    def _expand_or_clone(w: torch.Tensor) -> torch.Tensor:
        cur_width = int(w.shape[1])
        target_width = base_width + skip_extra
        if cur_width == target_width:
            return w.clone()
        # v32b -> v33 concat split heads (256 -> 512), optionally followed by skip cols.
        if fuse_concat and cur_width == dm:
            expanded = w.new_zeros((int(w.shape[0]), target_width))
            expanded[:, :dm] = w
            return expanded
        # v33b -> v34 skip columns (512 -> 512+K, or d_model -> d_model+K for add mode).
        if cur_width == base_width:
            expanded = w.new_zeros((int(w.shape[0]), target_width))
            expanded[:, :cur_width] = w
            return expanded
        raise ValueError(
            f"Cannot adapt weight shape {tuple(w.shape)} to target width {target_width} "
            f"(d_model={d_model}, concat={fuse_concat}, skip={skip_extra})"
        )

    if use_split_phase_heads:
        if (
            "pointer_type_head.weight" in out
            and "pointer_type_head_combat.weight" not in out
        ):
            w = out.pop("pointer_type_head.weight")
            b = out.pop("pointer_type_head.bias")
            out["pointer_type_head_combat.weight"] = _expand_or_clone(w)
            out["pointer_type_head_combat.bias"] = b.clone()
            out["pointer_type_head_shop.weight"] = _expand_or_clone(w)
            out["pointer_type_head_shop.bias"] = b.clone()
        elif fuse_concat or use_physics_skip:
            for k in ("pointer_type_head_combat.weight", "pointer_type_head_shop.weight"):
                if k in out and not (
                    separate_physics_skip_heads
                    and k.replace("_head_", "_skip_") in out
                ):
                    out[k] = _expand_or_clone(out[k])
        if "value_head.weight" in out and "value_head_combat.weight" not in out:
            vw = out.pop("value_head.weight")
            vb = out.pop("value_head.bias")
            out["value_head_combat.weight"] = _expand_or_clone(vw)
            out["value_head_combat.bias"] = vb.clone()
            out["value_head_shop.weight"] = _expand_or_clone(vw)
            out["value_head_shop.bias"] = vb.clone()
        elif fuse_concat or use_physics_skip:
            for k in ("value_head_combat.weight", "value_head_shop.weight"):
                if k in out and not (
                    separate_physics_skip_heads
                    and k.replace("_head_", "_skip_") in out
                ):
                    out[k] = _expand_or_clone(out[k])

        if separate_physics_skip_heads and skip_extra > 0:
            for head_k, skip_k in (
                ("pointer_type_head_combat.weight", "pointer_type_skip_combat.weight"),
                ("pointer_type_head_shop.weight", "pointer_type_skip_shop.weight"),
                ("value_head_combat.weight", "value_skip_combat.weight"),
                ("value_head_shop.weight", "value_skip_shop.weight"),
            ):
                if head_k in out and skip_k not in out:
                    w = out[head_k]
                    if int(w.shape[1]) == base_width + skip_extra:
                        out[head_k] = w[:, :base_width].clone()
                        out[skip_k] = w[:, base_width:].clone()
                    elif int(w.shape[1]) == base_width:
                        out[head_k] = w.clone()
                        out[skip_k] = w.new_zeros((int(w.shape[0]), skip_extra))
                    else:
                        raise ValueError(
                            f"Cannot split skip columns from {head_k} shape {tuple(w.shape)} "
                            f"(base={base_width}, skip={skip_extra})"
                        )

        if use_dual_privileged_critic:
            pdim = int(priv_dim)
            for phase in ("combat", "shop"):
                pub_w_k = f"value_head_{phase}.weight"
                pub_b_k = f"value_head_{phase}.bias"
                priv_w_k = f"value_head_priv_{phase}.weight"
                priv_b_k = f"value_head_priv_{phase}.bias"
                if priv_w_k not in out and pub_w_k in out and pub_b_k in out:
                    pub_w = out[pub_w_k]
                    pub_b = out[pub_b_k]
                    if separate_physics_skip_heads and skip_extra > 0:
                        pub_sk_k = f"value_skip_{phase}.weight"
                        priv_sk_k = f"value_priv_skip_{phase}.weight"
                        priv_ex_k = f"value_priv_extra_{phase}.weight"
                        out[priv_w_k] = pub_w.clone()
                        out[priv_b_k] = pub_b.clone()
                        if pub_sk_k in out and priv_sk_k not in out:
                            out[priv_sk_k] = out[pub_sk_k].clone()
                        if priv_ex_k not in out:
                            out[priv_ex_k] = pub_w.new_zeros((int(pub_w.shape[0]), pdim))
                    else:
                        expanded = pub_w.new_zeros(
                            (int(pub_w.shape[0]), int(pub_w.shape[1]) + pdim)
                        )
                        expanded[:, : int(pub_w.shape[1])] = pub_w
                        out[priv_w_k] = expanded
                        out[priv_b_k] = pub_b.clone()
    return out


PUBLIC_VALUE_HEAD_PARAM_PREFIXES: tuple[str, ...] = (
    "value_head.",
    "value_head_combat.",
    "value_head_shop.",
    "value_skip_combat.",
    "value_skip_shop.",
    "value_skip_mlp_combat.",
    "value_skip_mlp_shop.",
)


def checkpoint_value_support(ckpt: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve HL-Gauss value support from checkpoint metadata.

    New checkpoints persist top-level/config ``value_v_min``/``value_v_max``.
    Legacy checkpoints without those keys are explicitly classified as legacy
    (old v_min from ``critic_vmin`` or 0.0) so a requested new v_min cannot
    silently load into mismatched bin centers.
    """
    raw_cfg = ckpt.get("config")
    if raw_cfg is not None and not isinstance(raw_cfg, Mapping):
        raise CheckpointFormatError(
            "checkpoint config must be a mapping, got "
            f"{type(raw_cfg).__name__}"
        )
    cfg = raw_cfg if isinstance(raw_cfg, Mapping) else {}
    if "value_v_min" in ckpt or "value_v_max" in ckpt:
        vmin = _require_finite_number(
            ckpt.get("value_v_min", cfg.get("value_v_min", cfg.get("critic_vmin", 0.0))),
            source="checkpoint",
            key="value_v_min",
        )
        vmax = _require_finite_number(
            ckpt.get("value_v_max", cfg.get("value_v_max", cfg.get("critic_vmax", 1.0))),
            source="checkpoint",
            key="value_v_max",
        )
        source = "top_level_value_v"
        explicit = True
    elif "value_v_min" in cfg or "value_v_max" in cfg:
        vmin = _require_finite_number(
            cfg.get("value_v_min", cfg.get("critic_vmin", 0.0)),
            source="checkpoint config",
            key="value_v_min",
        )
        vmax = _require_finite_number(
            cfg.get("value_v_max", cfg.get("critic_vmax", 1.0)),
            source="checkpoint config",
            key="value_v_max",
        )
        source = "config_value_v"
        explicit = True
    elif "critic_vmin" in cfg or "critic_vmax" in cfg:
        vmin = _require_finite_number(
            cfg.get("critic_vmin", 0.0),
            source="checkpoint config",
            key="critic_vmin",
        )
        vmax = _require_finite_number(
            cfg.get("critic_vmax", 1.0),
            source="checkpoint config",
            key="critic_vmax",
        )
        source = "legacy_critic_vmin"
        explicit = False
    else:
        vmin = 0.0
        vmax = 1.0
        source = "legacy_default_0_1"
        explicit = False
    return {
        "v_min": vmin,
        "v_max": vmax,
        "source": source,
        "explicit": bool(explicit),
        "old_v_min": vmin,
        "old_v_max": vmax,
    }


def apply_hl_gauss_value_support(model: Any, v_min: float, v_max: float) -> None:
    """Set HL-Gauss support + non-persistent bin centers in-place (fp32)."""
    lo = float(v_min)
    hi = float(v_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"Invalid HL-Gauss support [{v_min}, {v_max}]")
    model.critic_vmin = lo
    model.critic_vmax = hi
    if hasattr(model, "value_v_min"):
        model.value_v_min = lo
    if hasattr(model, "value_v_max"):
        model.value_v_max = hi
    if getattr(model, "critic_mode", "scalar") == "hl_gauss":
        existing = getattr(model, "_hl_bin_centers", None)
        center_device = existing.device if isinstance(existing, torch.Tensor) else None
        _, centers = hl_gauss_bin_edges_and_centers(
            num_bins=int(model.critic_num_bins),
            vmin=lo,
            vmax=hi,
            device=center_device,
            dtype=torch.float32,
        )
        if hasattr(model, "_hl_bin_centers"):
            model._hl_bin_centers = centers
        else:
            model.register_buffer("_hl_bin_centers", centers, persistent=False)


def clone_model_with_value_support(model: Any, v_min: float, v_max: float) -> Any:
    """Deep-copy a model and switch only its HL-Gauss support/bin centers."""
    clone = copy.deepcopy(model)
    apply_hl_gauss_value_support(clone, v_min, v_max)
    return clone


def _public_value_head_params(model: Any) -> list[tuple[str, torch.nn.Parameter]]:
    out: list[tuple[str, torch.nn.Parameter]] = []
    for name, param in model.named_parameters():
        if name.startswith(PUBLIC_VALUE_HEAD_PARAM_PREFIXES):
            out.append((name, param))
    if not out:
        raise ValueError("Model has no public HL-Gauss value head parameters")
    return out


def _public_value_logits_from_cached(
    model: Any,
    val_head_in: torch.Tensor,
    cls_out: torch.Tensor,
    is_combat: torch.Tensor,
) -> torch.Tensor:
    """Recompute public value logits from cached frozen-trunk features."""
    if bool(getattr(model, "use_privileged_critic", False)):
        # Backward-compatible public path when privileged=None.
        return model.value_head(cls_out.detach())
    value_in = val_head_in
    if bool(getattr(model, "use_split_phase_heads", False)):
        assert model.value_head_combat is not None and model.value_head_shop is not None
        if bool(getattr(model, "separate_physics_skip_heads", False)):
            vc = F.linear(
                value_in,
                torch.cat(
                    [model.value_head_combat.weight, model.value_skip_combat.weight],
                    dim=1,
                ),
                model.value_head_combat.bias,
            )
            vs = F.linear(
                value_in,
                torch.cat(
                    [model.value_head_shop.weight, model.value_skip_shop.weight],
                    dim=1,
                ),
                model.value_head_shop.bias,
            )
        else:
            vc = model.value_head_combat(value_in)
            vs = model.value_head_shop(value_in)
        if bool(getattr(model, "use_nonlinear_physics_skip", False)):
            phys_in = value_in[:, -int(model.physics_skip_dim) :]
            ctx = cls_out if bool(getattr(model, "use_context_conditioned_physics_skip", False)) else None
            vc = vc + model.value_skip_mlp_combat(phys_in, ctx=ctx)
            vs = vs + model.value_skip_mlp_shop(phys_in, ctx=ctx)
        return torch.where(is_combat.unsqueeze(-1), vc, vs)
    if model.value_head is None:
        raise ValueError("Model has neither value_head nor split value heads")
    return model.value_head(value_in)


def _move_batch_to_device(
    batch: Mapping[str, Any],
    model: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Normalize a public-state batch mapping into model tensors on device."""
    g = batch.get("global_feats", batch.get("global"))
    if g is None:
        raise ValueError("batch requires global_feats/global")
    global_t = torch.as_tensor(g, dtype=torch.float32, device=device)
    groups_raw = batch.get("group_feats", batch.get("groups"))
    if groups_raw is None:
        raise ValueError("batch requires group_feats/groups")
    if isinstance(groups_raw, Mapping):
        group_ts = [
            torch.as_tensor(groups_raw[name], dtype=torch.float32, device=device)
            for name in model.token_groups
        ]
    elif isinstance(groups_raw, (list, tuple)):
        group_ts = [
            torch.as_tensor(x, dtype=torch.float32, device=device)
            for x in groups_raw
        ]
    else:
        flat = torch.as_tensor(groups_raw, dtype=torch.float32, device=device)
        group_ts = []
        cursor = 0
        for name in model.token_groups:
            slots = int(model.group_max_slots[name])
            dim = int(model.group_dims[name])
            width = slots * dim
            group_ts.append(flat[:, cursor : cursor + width].reshape(-1, slots, dim))
            cursor += width
    cat_raw = batch.get("cat_ids", batch.get("cats"))
    if cat_raw is None:
        raise ValueError("batch requires cat_ids/cats")
    cat_t = torch.as_tensor(cat_raw, dtype=torch.long, device=device)
    n = int(global_t.shape[0])
    if cat_t.ndim == 2:
        cat_t = cat_t.reshape(n, -1, len(model.cat_fields))
    pad_raw = batch.get("pad_mask", batch.get("pad"))
    if pad_raw is None:
        raise ValueError("batch requires pad_mask/pad")
    pad_t = torch.as_tensor(pad_raw, dtype=torch.bool, device=device)
    phys_raw = batch.get("physics_summary", batch.get("physics"))
    if bool(getattr(model, "use_physics_skip", False)):
        if phys_raw is None:
            phys_t = torch.zeros(
                (n, int(model.physics_skip_dim)), dtype=torch.float32, device=device
            )
        else:
            phys_t = torch.as_tensor(phys_raw, dtype=torch.float32, device=device)
        if (
            int(getattr(model, "physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY))
            == PHYSICS_SUMMARY_VERSION_LEGACY
            and phys_t.ndim == 2
            and int(phys_t.shape[-1]) > int(PHYSICS_SUMMARY_H3_START)
        ):
            phys_t = torch.cat(
                [
                    phys_t[:, : int(PHYSICS_SUMMARY_H3_START)],
                    torch.zeros_like(phys_t[:, int(PHYSICS_SUMMARY_H3_START) :]),
                ],
                dim=-1,
            )
    else:
        phys_t = None
    return {
        "global": global_t,
        "groups": group_ts,
        "cat_ids": cat_t,
        "pad_mask": pad_t,
        "physics_summary": phys_t,
    }


def _forward_public_value_cached(
    model: Any,
    batch_t: Mapping[str, Any],
    *,
    device: torch.device,
    max_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (v, val_head_in, cls_out, is_combat) on the full batch."""
    model.eval()
    n = int(batch_t["global"].shape[0])
    v_parts: list[torch.Tensor] = []
    vhi_parts: list[torch.Tensor] = []
    cls_parts: list[torch.Tensor] = []
    combat_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, n, max_chunk):
            end = min(n, start + max_chunk)
            g = batch_t["global"][start:end]
            grp = [x[start:end] for x in batch_t["groups"]]
            cat = batch_t["cat_ids"][start:end]
            pad = batch_t["pad_mask"][start:end]
            phys = (
                batch_t["physics_summary"][start:end]
                if batch_t["physics_summary"] is not None
                else None
            )
            out = model(
                g,
                grp,
                cat,
                pad,
                privileged=None,
                compute_pointer_entity=False,
                compute_aux_heads=False,
                physics_summary=phys,
            )
            vhi = out.get("val_head_in", out.get("head_in"))
            if vhi is None:
                raise RuntimeError("model forward did not expose val_head_in/head_in")
            v_parts.append(out["value"].detach().float().reshape(-1))
            vhi_parts.append(vhi.detach())
            cls_parts.append(out["features"].detach())
            combat_parts.append((g[:, 1] > 0.5).reshape(-1))
    return (
        torch.cat(v_parts, dim=0),
        torch.cat(vhi_parts, dim=0),
        torch.cat(cls_parts, dim=0),
        torch.cat(combat_parts, dim=0),
    )


def evaluate_hl_gauss_value_support_shift(
    old_model: Any,
    new_model: Any,
    batch: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Compare V_new(s) - V_old(s) on a public-state batch."""
    dev = torch.device(device)
    old_model = old_model.to(dev)
    new_model = new_model.to(dev)
    batch_t = _move_batch_to_device(batch, new_model, dev)
    v_old, _, _, _ = _forward_public_value_cached(old_model, batch_t, device=dev)
    v_new, _, _, _ = _forward_public_value_cached(new_model, batch_t, device=dev)
    diff = (v_new - v_old).float()
    return {
        "count": int(diff.numel()),
        "mae": float(diff.abs().mean().item()),
        "max_abs_diff": float(diff.abs().max().item()) if diff.numel() else 0.0,
        "mean_old": float(v_old.mean().item()),
        "mean_new": float(v_new.mean().item()),
        "mean_diff": float(diff.mean().item()),
    }


def reproject_hl_gauss_value_head(
    old_model: Any,
    new_model: Any,
    batch: Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
    steps: int = 300,
    lr: float = 5.0e-3,
    eval_batch: Mapping[str, Any] | None = None,
    max_samples: int = 512,
    seed: int = 0,
    tol: float = 1.0e-4,
) -> dict[str, Any]:
    """Distill old-model public value predictions into a new HL-Gauss support.

    Trains only public value-head parameters of ``new_model`` with fp32 HL-Gauss CE
    against targets built from ``old_model``'s predicted V(s) on ``batch`` states.
    Trunk / actor / p_win / privileged critic parameters are untouched.
    """
    if getattr(old_model, "critic_mode", None) != "hl_gauss" or getattr(
        new_model, "critic_mode", None
    ) != "hl_gauss":
        raise ValueError("reproject_hl_gauss_value_head requires hl_gauss models")
    if int(old_model.critic_num_bins) != int(new_model.critic_num_bins):
        raise ValueError("old/new HL-Gauss bin counts must match")
    dev = torch.device(device)
    old_model = old_model.to(dev)
    new_model = new_model.to(dev)
    batch_t = _move_batch_to_device(batch, new_model, dev)
    n = int(batch_t["global"].shape[0])
    if n > int(max_samples):
        sel = torch.linspace(0, n - 1, int(max_samples)).long()
        batch_t = {
            "global": batch_t["global"].index_select(0, sel),
            "groups": [x.index_select(0, sel) for x in batch_t["groups"]],
            "cat_ids": batch_t["cat_ids"].index_select(0, sel),
            "pad_mask": batch_t["pad_mask"].index_select(0, sel),
            "physics_summary": (
                batch_t["physics_summary"].index_select(0, sel)
                if batch_t["physics_summary"] is not None
                else None
            ),
        }
    old_was_training = bool(old_model.training)
    new_was_training = bool(new_model.training)
    old_model.eval()
    new_model.eval()
    with torch.no_grad():
        v_old, _, _, _ = _forward_public_value_cached(old_model, batch_t, device=dev)
        targets = hl_gauss_target_probs(
            v_old,
            num_bins=int(new_model.critic_num_bins),
            vmin=float(new_model.critic_vmin),
            vmax=float(new_model.critic_vmax),
            sigma_ratio=float(getattr(new_model, "critic_sigma_ratio", 0.75)),
        ).to(dev, dtype=torch.float32)
        _, val_head_in, cls_out, is_combat = _forward_public_value_cached(
            new_model, batch_t, device=dev
        )
    params = _public_value_head_params(new_model)
    param_ids = {id(p) for _, p in params}
    saved_grad: dict[int, bool] = {}
    for _, p in new_model.named_parameters():
        saved_grad[id(p)] = bool(p.requires_grad)
    for _, p in new_model.named_parameters():
        p.requires_grad_(id(p) in param_ids)
    train_params = [p for _, p in params]
    torch.manual_seed(int(seed))
    opt = torch.optim.AdamW(train_params, lr=float(lr), weight_decay=0.0)
    steps_run = 0
    last_loss = float("nan")
    try:
        for step in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            logits = _public_value_logits_from_cached(
                new_model, val_head_in, cls_out, is_combat
            ).float()
            logp = F.log_softmax(logits, dim=-1)
            loss = -(targets * logp).sum(dim=-1).mean()
            loss.backward()
            opt.step()
            steps_run = step + 1
            last_loss = float(loss.detach().item())
            if steps_run == 1 or steps_run % 25 == 0:
                with torch.no_grad():
                    centers = new_model._hl_bin_centers.to(device=dev, dtype=torch.float32)
                    v_now = (F.softmax(logits.detach().float(), dim=-1) * centers).sum(
                        dim=-1
                    )
                    mae_now = float((v_now - v_old).abs().mean().item())
                if mae_now <= float(tol):
                    break
    finally:
        opt.zero_grad(set_to_none=True)
        for _, p in new_model.named_parameters():
            p.requires_grad_(saved_grad.get(id(p), True))
        if old_was_training:
            old_model.train()
        if new_was_training:
            new_model.train()
    eval_src = eval_batch if eval_batch is not None else batch
    metrics = evaluate_hl_gauss_value_support_shift(
        old_model, new_model, eval_src, device=dev
    )
    metrics.update(
        {
            "steps_run": int(steps_run),
            "final_train_loss": last_loss,
            "old_v_min": float(old_model.critic_vmin),
            "old_v_max": float(old_model.critic_vmax),
            "new_v_min": float(new_model.critic_vmin),
            "new_v_max": float(new_model.critic_vmax),
        }
    )
    return metrics


class CheckpointFormatError(ValueError):
    """Fail-fast validation error for malformed or unsafe checkpoint payloads."""


_STRICT_BOOL_CONFIG_KEYS: tuple[str, ...] = (
    "use_pos_embedding",
    "use_catalog_embeddings",
    "detach_value_trunk",
    "use_privileged_critic",
    "enable_subset_scorer",
    "context_key_visible",
    "use_bf16_autocast",
    "use_post_readout_queries",
    "use_split_phase_heads",
    "use_physics_skip",
    "separate_physics_skip_heads",
    "use_nonlinear_physics_skip",
    "use_context_conditioned_physics_skip",
    "use_aux_survival_head",
    "use_p_win_head",
    "use_mean_pool_readout_skip",
    "use_l2_readout_skip",
    "use_phase_readout_adapter",
    "use_dual_privileged_critic",
    "use_v41_new_feature_adapter",
    "use_v41_cls_readout",
    "use_v42_decoupled_readout",
    "reset_critic_head",
    "reset_calibration_heads",
    "freeze_policy_encoder",
)

_STRICT_POSITIVE_INT_CONFIG_KEYS: tuple[str, ...] = (
    "d_model",
    "nhead",
    "num_layers",
    "dim_feedforward",
    "num_actions",
    "priv_dim",
    "critic_hidden_dim",
    "global_token_dim",
    "token_seq_len",
    "num_readout_queries",
    "critic_num_bins",
)

_STRICT_FLOAT_CONFIG_KEYS: tuple[str, ...] = (
    "dropout",
    "play_score_prior_init",
    "critic_sigma_ratio",
    "p_win_trunk_grad_scale",
    "critic_vmin",
    "critic_vmax",
    "value_v_min",
    "value_v_max",
    "v41_new_feature_init_std",
    "v41_new_feature_init_scale",
    "v41_cls_readout_init_std",
    "v42_readout_gate_init",
    "v43_val_l3_grad_scale",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _checkpoint_field_error(source: str, key: str, expected: str, value: Any) -> CheckpointFormatError:
    return CheckpointFormatError(
        f"checkpoint {source}: {key} must be {expected}, got {value!r} "
        f"({type(value).__name__})"
    )


def _require_finite_number(value: Any, *, source: str, key: str) -> float:
    if not _is_finite_number(value):
        raise _checkpoint_field_error(source, key, "a finite number", value)
    return float(value)


def _validate_checkpoint_config(cfg: Mapping[str, Any], *, source: str) -> None:
    for key in _STRICT_BOOL_CONFIG_KEYS:
        if key in cfg and not isinstance(cfg[key], bool):
            raise _checkpoint_field_error(source, f"config.{key}", "a bool", cfg[key])

    for key in _STRICT_POSITIVE_INT_CONFIG_KEYS:
        if key not in cfg:
            continue
        value = cfg[key]
        if not _is_strict_int(value) or int(value) <= 0:
            raise _checkpoint_field_error(
                source, f"config.{key}", "a positive integer", value
            )

    if "physics_skip_dim" in cfg:
        value = cfg["physics_skip_dim"]
        if not _is_strict_int(value) or int(value) < 0 or int(value) > int(PHYSICS_SUMMARY_DIM):
            raise _checkpoint_field_error(
                source,
                "config.physics_skip_dim",
                f"an integer in 0..{int(PHYSICS_SUMMARY_DIM)}",
                value,
            )
        if bool(cfg.get("use_physics_skip", False)) and int(value) <= 0:
            raise _checkpoint_field_error(
                source,
                "config.physics_skip_dim",
                "a positive integer when use_physics_skip is true",
                value,
            )

    if "physics_summary_version" in cfg:
        value = cfg["physics_summary_version"]
        if not _is_strict_int(value) or int(value) not in (
            PHYSICS_SUMMARY_VERSION_LEGACY,
            PHYSICS_SUMMARY_VERSION_H3,
        ):
            raise _checkpoint_field_error(
                source,
                "config.physics_summary_version",
                "1 or 2",
                value,
            )

    if "checkpoint_schema_version" in cfg:
        value = cfg["checkpoint_schema_version"]
        if not _is_strict_int(value) or int(value) not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
            raise _checkpoint_field_error(
                source,
                "config.checkpoint_schema_version",
                "1 or 2",
                value,
            )

    for key in _STRICT_FLOAT_CONFIG_KEYS:
        if key in cfg:
            value = _require_finite_number(cfg[key], source=source, key=f"config.{key}")
            if key == "dropout" and not (0.0 <= value < 1.0):
                raise _checkpoint_field_error(source, f"config.{key}", "in [0, 1)", cfg[key])
            elif key == "play_score_prior_init" and value < 0.0:
                raise _checkpoint_field_error(source, f"config.{key}", ">= 0", cfg[key])
            elif key == "p_win_trunk_grad_scale" and value < 0.0:
                raise _checkpoint_field_error(source, f"config.{key}", ">= 0", cfg[key])
            elif key == "critic_sigma_ratio" and value <= 0.0:
                raise _checkpoint_field_error(source, f"config.{key}", "> 0", cfg[key])
            elif key in (
                "v41_new_feature_init_std",
                "v41_new_feature_init_scale",
                "v41_cls_readout_init_std",
            ) and value < 0.0:
                raise _checkpoint_field_error(
                    source, f"config.{key}", ">= 0", cfg[key]
                )

    for min_key, max_key in (
        ("critic_vmin", "critic_vmax"),
        ("value_v_min", "value_v_max"),
    ):
        if min_key in cfg and max_key in cfg:
            lo = float(cfg[min_key])
            hi = float(cfg[max_key])
            if not hi > lo:
                raise CheckpointFormatError(
                    f"checkpoint {source}: config.{max_key} must be > config.{min_key} "
                    f"({hi} <= {lo})"
                )

    if "obs_version" in cfg:
        value = cfg["obs_version"]
        if not isinstance(value, str):
            raise _checkpoint_field_error(source, "config.obs_version", "a string", value)
        try:
            normalize_obs_version(value)
        except ValueError as exc:
            raise CheckpointFormatError(
                f"checkpoint {source}: invalid config.obs_version {value!r}"
            ) from exc

    if "policy_head_mode" in cfg:
        value = cfg["policy_head_mode"]
        if not isinstance(value, str) or value not in POLICY_HEAD_MODES:
            raise _checkpoint_field_error(
                source,
                "config.policy_head_mode",
                f"one of {POLICY_HEAD_MODES}",
                value,
            )

    if "critic_mode" in cfg:
        value = cfg["critic_mode"]
        if not isinstance(value, str) or value not in ("scalar", "hl_gauss"):
            raise _checkpoint_field_error(
                source, "config.critic_mode", "'scalar' or 'hl_gauss'", value
            )

    if "readout_fuse_mode" in cfg:
        value = cfg["readout_fuse_mode"]
        if not isinstance(value, str) or value not in ("add", "concat"):
            raise _checkpoint_field_error(
                source, "config.readout_fuse_mode", "'add' or 'concat'", value
            )

    if "v42_readout_mode" in cfg:
        value = cfg["v42_readout_mode"]
        try:
            normalize_v42_readout_mode(value)
        except ValueError as exc:
            raise _checkpoint_field_error(
                source,
                "config.v42_readout_mode",
                f"one of {V42_READOUT_MODES} (alias 'direct_pool_replace')",
                value,
            ) from exc

    for key in ("deck", "back", "model_type"):
        if key in cfg and cfg[key] is not None and not isinstance(cfg[key], str):
            raise _checkpoint_field_error(source, f"config.{key}", "a string or null", cfg[key])

    if "d_model" in cfg and "nhead" in cfg:
        d_model = int(cfg["d_model"])
        nhead = int(cfg["nhead"])
        if d_model % nhead != 0:
            raise CheckpointFormatError(
                f"checkpoint {source}: config.d_model={d_model} must be divisible by "
                f"config.nhead={nhead}"
            )
        if d_model // nhead < 32:
            raise CheckpointFormatError(
                f"checkpoint {source}: config.d_model/config.nhead="
                f"{d_model}/{nhead} must be >= 32"
            )

    if (
        "critic_num_bins" in cfg
        and str(cfg.get("critic_mode", "scalar")) == "hl_gauss"
        and int(cfg["critic_num_bins"]) < 2
    ):
        raise CheckpointFormatError(
            f"checkpoint {source}: config.critic_num_bins must be >= 2 for hl_gauss"
        )

    if "group_dims" in cfg or "group_max_slots" in cfg:
        if "group_dims" not in cfg or "group_max_slots" not in cfg:
            raise CheckpointFormatError(
                f"checkpoint {source}: config must provide both group_dims and group_max_slots"
            )
        for key in ("group_dims", "group_max_slots"):
            mapping = cfg[key]
            if not isinstance(mapping, Mapping) or not mapping:
                raise _checkpoint_field_error(source, f"config.{key}", "a non-empty mapping", mapping)
            for sub_key, sub_value in mapping.items():
                if not isinstance(sub_key, str) or not sub_key:
                    raise CheckpointFormatError(
                        f"checkpoint {source}: config.{key} keys must be non-empty strings"
                    )
                if not _is_strict_int(sub_value) or int(sub_value) <= 0:
                    raise _checkpoint_field_error(
                        source,
                        f"config.{key}[{sub_key!r}]",
                        "a positive integer",
                        sub_value,
                    )

    for key in ("token_groups", "cat_fields", "context_groups"):
        if key not in cfg:
            continue
        value = cfg[key]
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise _checkpoint_field_error(source, f"config.{key}", "a list of strings", value)

    for key in ("critic_heads_reset", "calibration_heads_reset"):
        if key not in cfg:
            continue
        value = cfg[key]
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            raise _checkpoint_field_error(source, f"config.{key}", "a list of strings", value)


def _validate_state_dict_mapping(
    state: Any,
    *,
    source: str,
    key: str,
    check_finite: bool = True,
) -> dict[str, torch.Tensor]:
    if not isinstance(state, Mapping):
        raise _checkpoint_field_error(source, key, "a mapping of tensors", state)
    out: dict[str, torch.Tensor] = {}
    for tensor_key, value in state.items():
        if not isinstance(tensor_key, str):
            raise CheckpointFormatError(
                f"checkpoint {source}: {key} keys must be strings, got {type(tensor_key).__name__}"
            )
        if not isinstance(value, torch.Tensor):
            raise CheckpointFormatError(
                f"checkpoint {source}: {key}[{tensor_key!r}] must be a torch.Tensor, "
                f"got {type(value).__name__}"
            )
        if check_finite and (value.is_floating_point() or value.is_complex()):
            if not bool(torch.isfinite(value).all().item()):
                raise CheckpointFormatError(
                    f"checkpoint {source}: non-finite values (NaN/Inf) in "
                    f"{key}[{tensor_key!r}]"
                )
        out[tensor_key] = value
    return out


def _validate_checkpoint_stats_and_online(
    ckpt: Mapping[str, Any], *, source: str
) -> tuple[dict[str, Any], float, float, dict[str, Any]]:
    raw_stats = ckpt.get("stats")
    if raw_stats is None:
        stats: dict[str, Any] = {}
    elif isinstance(raw_stats, Mapping):
        stats = dict(raw_stats)
    else:
        raise _checkpoint_field_error(source, "stats", "a mapping", raw_stats)
    raw_distill = stats.get("distill")
    if raw_distill is None:
        distill: Mapping[str, Any] = {}
    elif isinstance(raw_distill, Mapping):
        distill = raw_distill
    else:
        raise _checkpoint_field_error(
            source, "stats.distill", "a mapping", raw_distill
        )
    value_mean = _require_finite_number(
        distill.get("value_mean", 0.0), source=source, key="stats.distill.value_mean"
    )
    value_std = _require_finite_number(
        distill.get("value_std", 1.0), source=source, key="stats.distill.value_std"
    )
    if value_std <= 0.0:
        raise CheckpointFormatError(
            f"checkpoint {source}: stats.distill.value_std must be > 0, got {value_std!r}"
        )
    raw_online = ckpt.get("online_state")
    if raw_online is None:
        online_state: dict[str, Any] = {}
    elif isinstance(raw_online, Mapping):
        online_state = dict(raw_online)
    else:
        raise _checkpoint_field_error(
            source, "online_state", "a mapping", raw_online
        )
    return stats, value_mean, value_std, online_state


def load_token_checkpoint(
    path: Path | str,
    device: torch.device | str = "cpu",
    *,
    dropout: float = 0.0,
    use_privileged_critic: bool | None = None,
    priv_dim: int | None = None,
    enable_subset_scorer: bool | None = None,
    policy_head_mode: str | None = None,
    play_score_prior_init: float | None = None,
    allow_v8_to_v9_warmstart: bool = False,
    allow_v9_to_v10_warmstart: bool = False,
    allow_v9_to_v11_warmstart: bool = False,
    allow_v10_to_v11_warmstart: bool = False,
    target_obs_version: str | None = None,
    use_post_readout_queries: bool | None = None,
    num_readout_queries: int | None = None,
    use_split_phase_heads: bool | None = None,
    readout_fuse_mode: str | None = None,
    use_physics_skip: bool | None = None,
    physics_skip_dim: int | None = None,
    physics_summary_version: int | None = None,
    allow_physics_summary_v1_to_v2_warmstart: bool = False,
    separate_physics_skip_heads: bool | None = None,
    use_nonlinear_physics_skip: bool | None = None,
    use_context_conditioned_physics_skip: bool | None = None,
    use_aux_survival_head: bool | None = None,
    use_p_win_head: bool | None = None,
    p_win_trunk_grad_scale: float | None = None,
    use_mean_pool_readout_skip: bool | None = None,
    use_l2_readout_skip: bool | None = None,
    use_phase_readout_adapter: bool | None = None,
    use_dual_privileged_critic: bool | None = None,
    use_v41_new_feature_adapter: bool | None = None,
    v41_new_feature_init_std: float | None = None,
    v41_new_feature_init_scale: float | None = None,
    v41_new_feature_init_seed: int = 0,
    use_v41_cls_readout: bool | None = None,
    v41_cls_readout_init_std: float | None = None,
    v42_readout_mode: str | None = None,
    v42_readout_gate_init: float | None = None,
    use_v42_decoupled_readout: bool | None = None,
    use_v42_layer_fused_pma: bool | None = None,
    v42_pma_pol_queries: int | None = None,
    v42_pma_val_queries: int | None = None,
    v43_val_l3_grad_scale: float | None = None,
    use_v43_phase_routed_pma: bool | None = None,
    use_v43_combat_macro_gate: bool | None = None,
    use_deck_stake_film: bool | None = None,
    reinit_v42_readout: bool = False,
    value_v_min: float | None = None,
    value_v_max: float | None = None,
    allow_value_support_transition: bool = False,
    use_ema: bool = False,
) -> tuple[BalatroEntityTokenTransformer, dict[str, Any], dict[str, Any], float, float, dict[str, Any]]:
    """Load a token checkpoint for online training or frozen evaluation.

    ``use_privileged_critic`` optionally overrides the checkpoint config (e.g. enabling
    the training-only asymmetric critic when initializing from a Stage-1 checkpoint).
    Missing `critic_mlp.*` weights are transplanted from the public `value_head` so the
    privileged critic starts function-preserving. ``enable_subset_scorer`` optionally
    enables the pure-physics Play/Discard subset scorer; when loading a legacy
    checkpoint that predates it, only ``play_scorer.*`` and ``disc_scorer.*`` are
    freshly initialized. Optional ``allow_v8_to_v9_warmstart``,
    ``allow_v9_to_v10_warmstart``, ``allow_v9_to_v11_warmstart``, and
    ``allow_v10_to_v11_warmstart`` + ``target_obs_version`` explicitly upgrade legacy
    checkpoints by zero-padding only the new projection columns. Returns
    ``(model, config, stats, value_mean, value_std, online_state)``.
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise CheckpointFormatError(
            f"checkpoint {path}: failed to safely load payload: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    source = str(path)
    if not isinstance(ckpt, Mapping):
        raise CheckpointFormatError(
            f"checkpoint {source}: top-level payload must be a mapping, "
            f"got {type(ckpt).__name__}"
        )
    if "config" not in ckpt:
        raise CheckpointFormatError(f"checkpoint {source}: missing required 'config' mapping")
    raw_cfg = ckpt["config"]
    if not isinstance(raw_cfg, Mapping):
        raise _checkpoint_field_error(source, "config", "a mapping", raw_cfg)
    _validate_checkpoint_config(raw_cfg, source=source)
    for key in ("value_v_min", "value_v_max"):
        if key in ckpt:
            _require_finite_number(
                ckpt[key], source=source, key=f"top-level {key}"
            )
    source_ps_version = checkpoint_physics_summary_version(
        ckpt, source=source
    )
    if physics_summary_version is None:
        target_ps_version = source_ps_version
    else:
        if (
            isinstance(physics_summary_version, bool)
            or not isinstance(physics_summary_version, int)
            or int(physics_summary_version) not in (
                PHYSICS_SUMMARY_VERSION_LEGACY,
                PHYSICS_SUMMARY_VERSION_H3,
            )
        ):
            raise ValueError(
                "physics_summary_version must be 1 or 2, got "
                f"{physics_summary_version!r}"
            )
        target_ps_version = int(physics_summary_version)
    if (
        source_ps_version == PHYSICS_SUMMARY_VERSION_H3
        and target_ps_version == PHYSICS_SUMMARY_VERSION_LEGACY
    ):
        raise ValueError(
            f"physics_summary_version downgrade v2->v1 is not supported: "
            f"checkpoint {path} is v2 but requested v1"
        )
    upgrade_ps_v1_to_v2 = (
        source_ps_version == PHYSICS_SUMMARY_VERSION_LEGACY
        and target_ps_version == PHYSICS_SUMMARY_VERSION_H3
    )
    if upgrade_ps_v1_to_v2 and not bool(
        allow_physics_summary_v1_to_v2_warmstart
    ):
        raise ValueError(
            "physics_summary_version v1->v2 warm-start requires explicit "
            "allow_physics_summary_v1_to_v2_warmstart=True (zeroes skip columns 50..63 "
            "for function preservation)"
        )
    cfg = dict(raw_cfg)
    cfg["physics_summary_version"] = target_ps_version
    raw_schema_version = ckpt.get(
        "checkpoint_schema_version",
        cfg.get("checkpoint_schema_version", CHECKPOINT_SCHEMA_VERSION_V1),
    )
    cfg["checkpoint_schema_version"] = normalize_checkpoint_schema_version(
        raw_schema_version
    )
    stats, value_mean, value_std, online_state = _validate_checkpoint_stats_and_online(
        ckpt, source=source
    )
    if use_ema:
        if "ema_state_dict" not in ckpt or ckpt["ema_state_dict"] is None:
            raise CheckpointFormatError(
                f"checkpoint {source}: does not contain ema_state_dict"
            )
        state_dict = _validate_state_dict_mapping(
            ckpt["ema_state_dict"], source=source, key="ema_state_dict"
        )
    else:
        if "state_dict" not in ckpt or ckpt["state_dict"] is None:
            raise CheckpointFormatError(
                f"checkpoint {source}: missing required 'state_dict'"
            )
        state_dict = _validate_state_dict_mapping(
            ckpt["state_dict"], source=source, key="state_dict"
        )
    if "ema_state_dict" in ckpt and ckpt["ema_state_dict"] is not None and not use_ema:
        _validate_state_dict_mapping(
            ckpt["ema_state_dict"], source=source, key="ema_state_dict"
        )
    support_info = checkpoint_value_support(ckpt)
    ckpt_v_min = float(support_info["v_min"])
    ckpt_v_max = float(support_info["v_max"])
    target_v_min = ckpt_v_min if value_v_min is None else float(value_v_min)
    target_v_max = ckpt_v_max if value_v_max is None else float(value_v_max)
    support_changed = (
        abs(target_v_min - ckpt_v_min) > 1.0e-12
        or abs(target_v_max - ckpt_v_max) > 1.0e-12
    )
    if not (math.isfinite(target_v_min) and math.isfinite(target_v_max) and target_v_max > target_v_min):
        raise ValueError(
            f"Invalid requested HL-Gauss support [{target_v_min}, {target_v_max}]"
        )
    if support_changed and not bool(allow_value_support_transition):
        raise ValueError(
            "HL-Gauss value support mismatch (silent bin mismatch blocked): "
            f"checkpoint {path} support=[{ckpt_v_min},{ckpt_v_max}] "
            f"source={support_info['source']} vs requested "
            f"[{target_v_min},{target_v_max}]; pass allow_value_support_transition=True"
        )
    source_version = checkpoint_obs_version(cfg)
    legacy_group_dims = raw_cfg.get("group_dims")
    if isinstance(legacy_group_dims, Mapping):
        legacy_group_dims = {
            str(k): int(v) for k, v in legacy_group_dims.items()
        }
    elif source_version in (OBS_VERSION_V10, OBS_VERSION_V11):
        legacy_group_dims = dict(GROUP_DIMS_V10)
    else:
        legacy_group_dims = dict(GROUP_DIMS_V8)
    upgrade_v8_to_v9 = False
    upgrade_v9_to_v10 = False
    upgrade_v10_to_v11 = False
    if target_obs_version is not None:
        requested_target = normalize_obs_version(target_obs_version)
        if source_version != requested_target:
            if requested_target == OBS_VERSION_V11:
                if source_version == OBS_VERSION_V10 and allow_v10_to_v11_warmstart:
                    upgrade_v10_to_v11 = True
                elif source_version == OBS_VERSION_V9 and allow_v9_to_v11_warmstart:
                    upgrade_v9_to_v10 = True
                    upgrade_v10_to_v11 = True
                elif (
                    source_version == OBS_VERSION_V8
                    and allow_v8_to_v9_warmstart
                    and allow_v9_to_v10_warmstart
                    and allow_v10_to_v11_warmstart
                ):
                    upgrade_v8_to_v9 = True
                    upgrade_v9_to_v10 = True
                    upgrade_v10_to_v11 = True
                else:
                    ensure_obs_version_match(
                        cfg,
                        requested_target,
                        source=str(path),
                        allow_v8_to_v9_warmstart=bool(allow_v8_to_v9_warmstart),
                        allow_v9_to_v10_warmstart=bool(allow_v9_to_v10_warmstart),
                        allow_v9_to_v11_warmstart=bool(allow_v9_to_v11_warmstart),
                        allow_v10_to_v11_warmstart=bool(allow_v10_to_v11_warmstart),
                    )
                if (
                    upgrade_v8_to_v9
                    or upgrade_v9_to_v10
                    or upgrade_v10_to_v11
                ):
                    cfg["obs_version"] = OBS_VERSION_V11
                    cfg["global_token_dim"] = GLOBAL_TOKEN_DIM_V11
                    cfg["group_dims"] = dict(GROUP_DIMS_V11)
                    cfg["group_max_slots"] = dict(GROUP_MAX_SLOTS)
                    cfg["token_groups"] = list(TOKEN_GROUPS)
                    cfg["context_key_visible"] = True
            elif requested_target == OBS_VERSION_V10:
                if source_version == OBS_VERSION_V9 and allow_v9_to_v10_warmstart:
                    upgrade_v9_to_v10 = True
                elif (
                    source_version == OBS_VERSION_V8
                    and allow_v8_to_v9_warmstart
                    and allow_v9_to_v10_warmstart
                ):
                    upgrade_v8_to_v9 = True
                    upgrade_v9_to_v10 = True
                else:
                    ensure_obs_version_match(
                        cfg,
                        requested_target,
                        source=str(path),
                        allow_v8_to_v9_warmstart=bool(allow_v8_to_v9_warmstart),
                        allow_v9_to_v10_warmstart=bool(allow_v9_to_v10_warmstart),
                        allow_v9_to_v11_warmstart=bool(allow_v9_to_v11_warmstart),
                        allow_v10_to_v11_warmstart=bool(allow_v10_to_v11_warmstart),
                    )
                if upgrade_v9_to_v10 or upgrade_v8_to_v9:
                    cfg["obs_version"] = OBS_VERSION_V10
                    cfg["global_token_dim"] = GLOBAL_TOKEN_DIM_V10
                    cfg["group_dims"] = dict(GROUP_DIMS_V10)
                    cfg["group_max_slots"] = dict(GROUP_MAX_SLOTS)
                    cfg["token_groups"] = list(TOKEN_GROUPS)
                    cfg["context_key_visible"] = True
            elif (
                allow_v8_to_v9_warmstart
                and source_version == OBS_VERSION_V8
                and requested_target == OBS_VERSION_V9
            ):
                upgrade_v8_to_v9 = True
                cfg["obs_version"] = OBS_VERSION_V9
                cfg["global_token_dim"] = GLOBAL_TOKEN_DIM_V9
                cfg["context_key_visible"] = True
            else:
                ensure_obs_version_match(
                    cfg,
                    requested_target,
                    source=str(path),
                    allow_v8_to_v9_warmstart=bool(allow_v8_to_v9_warmstart),
                    allow_v9_to_v10_warmstart=bool(allow_v9_to_v10_warmstart),
                    allow_v9_to_v11_warmstart=bool(allow_v9_to_v11_warmstart),
                    allow_v10_to_v11_warmstart=bool(allow_v10_to_v11_warmstart),
                )
    kwargs = model_kwargs_from_config(cfg, dropout=float(dropout))
    kwargs["critic_vmin"] = target_v_min
    kwargs["critic_vmax"] = target_v_max
    if support_changed:
        cfg["critic_vmin"] = target_v_min
        cfg["critic_vmax"] = target_v_max
        cfg["value_v_min"] = target_v_min
        cfg["value_v_max"] = target_v_max
    if "policy_head_mode" not in cfg:
        kwargs["policy_head_mode"] = "phase_multi"
    if policy_head_mode is not None:
        ensure_policy_head_mode_match(cfg, policy_head_mode, source=str(path))
        kwargs["policy_head_mode"] = str(policy_head_mode)
        if str(policy_head_mode) == "pointer_v1":
            kwargs["enable_subset_scorer"] = True
    if use_privileged_critic is not None:
        kwargs["use_privileged_critic"] = bool(use_privileged_critic)
    if priv_dim is not None:
        kwargs["priv_dim"] = int(priv_dim)
    if enable_subset_scorer is not None:
        kwargs["enable_subset_scorer"] = bool(enable_subset_scorer)
    if play_score_prior_init is not None and float(play_score_prior_init) > 0.0:
        kwargs["play_score_prior_init"] = float(play_score_prior_init)
    if use_post_readout_queries is not None:
        kwargs["use_post_readout_queries"] = bool(use_post_readout_queries)
        cfg["use_post_readout_queries"] = bool(use_post_readout_queries)
    if num_readout_queries is not None:
        kwargs["num_readout_queries"] = int(num_readout_queries)
        cfg["num_readout_queries"] = int(num_readout_queries)
    if use_split_phase_heads is not None:
        kwargs["use_split_phase_heads"] = bool(use_split_phase_heads)
        cfg["use_split_phase_heads"] = bool(use_split_phase_heads)
    if readout_fuse_mode is not None:
        kwargs["readout_fuse_mode"] = str(readout_fuse_mode)
        cfg["readout_fuse_mode"] = str(readout_fuse_mode)
    if use_physics_skip is not None:
        kwargs["use_physics_skip"] = bool(use_physics_skip)
        cfg["use_physics_skip"] = bool(use_physics_skip)
    if physics_skip_dim is not None:
        kwargs["physics_skip_dim"] = int(physics_skip_dim)
        cfg["physics_skip_dim"] = int(physics_skip_dim)
    kwargs["physics_summary_version"] = target_ps_version
    cfg["physics_summary_version"] = target_ps_version
    if separate_physics_skip_heads is not None:
        kwargs["separate_physics_skip_heads"] = bool(separate_physics_skip_heads)
        cfg["separate_physics_skip_heads"] = bool(separate_physics_skip_heads)
    if use_nonlinear_physics_skip is not None:
        kwargs["use_nonlinear_physics_skip"] = bool(use_nonlinear_physics_skip)
        cfg["use_nonlinear_physics_skip"] = bool(use_nonlinear_physics_skip)
    if use_context_conditioned_physics_skip is not None:
        kwargs["use_context_conditioned_physics_skip"] = bool(
            use_context_conditioned_physics_skip
        )
        cfg["use_context_conditioned_physics_skip"] = bool(
            use_context_conditioned_physics_skip
        )
    if use_aux_survival_head is not None:
        kwargs["use_aux_survival_head"] = bool(use_aux_survival_head)
        cfg["use_aux_survival_head"] = bool(use_aux_survival_head)
    if use_p_win_head is not None:
        kwargs["use_p_win_head"] = bool(use_p_win_head)
        cfg["use_p_win_head"] = bool(use_p_win_head)
    if p_win_trunk_grad_scale is not None:
        kwargs["p_win_trunk_grad_scale"] = float(p_win_trunk_grad_scale)
        cfg["p_win_trunk_grad_scale"] = float(p_win_trunk_grad_scale)
    if use_mean_pool_readout_skip is not None:
        kwargs["use_mean_pool_readout_skip"] = bool(use_mean_pool_readout_skip)
        cfg["use_mean_pool_readout_skip"] = bool(use_mean_pool_readout_skip)
    if use_l2_readout_skip is not None:
        kwargs["use_l2_readout_skip"] = bool(use_l2_readout_skip)
        cfg["use_l2_readout_skip"] = bool(use_l2_readout_skip)
    if use_phase_readout_adapter is not None:
        kwargs["use_phase_readout_adapter"] = bool(use_phase_readout_adapter)
        cfg["use_phase_readout_adapter"] = bool(use_phase_readout_adapter)
    if use_dual_privileged_critic is not None:
        kwargs["use_dual_privileged_critic"] = bool(use_dual_privileged_critic)
        cfg["use_dual_privileged_critic"] = bool(use_dual_privileged_critic)
    if use_v41_new_feature_adapter is not None:
        kwargs["use_v41_new_feature_adapter"] = bool(use_v41_new_feature_adapter)
        cfg["use_v41_new_feature_adapter"] = bool(use_v41_new_feature_adapter)
    if v41_new_feature_init_std is not None:
        val = _require_finite_number(
            v41_new_feature_init_std,
            source="load_token_checkpoint",
            key="v41_new_feature_init_std",
        )
        if val < 0.0:
            raise ValueError("v41_new_feature_init_std must be >= 0")
        kwargs["v41_new_feature_init_std"] = val
        cfg["v41_new_feature_init_std"] = val
    if v41_new_feature_init_scale is not None:
        val = _validate_new_column_init_scale(v41_new_feature_init_scale)
        kwargs["v41_new_feature_init_scale"] = val
        cfg["v41_new_feature_init_scale"] = val
    if use_v41_cls_readout is not None:
        kwargs["use_v41_cls_readout"] = bool(use_v41_cls_readout)
        cfg["use_v41_cls_readout"] = bool(use_v41_cls_readout)
    if v41_cls_readout_init_std is not None:
        val = _require_finite_number(
            v41_cls_readout_init_std,
            source="load_token_checkpoint",
            key="v41_cls_readout_init_std",
        )
        if val < 0.0:
            raise ValueError("v41_cls_readout_init_std must be >= 0")
        kwargs["v41_cls_readout_init_std"] = val
        cfg["v41_cls_readout_init_std"] = val
    if v42_readout_mode is not None:
        mode_v42 = normalize_v42_readout_mode(v42_readout_mode)
        kwargs["v42_readout_mode"] = mode_v42
        cfg["v42_readout_mode"] = mode_v42
    if v42_readout_gate_init is not None:
        val = _require_finite_number(
            v42_readout_gate_init,
            source="load_token_checkpoint",
            key="v42_readout_gate_init",
        )
        kwargs["v42_readout_gate_init"] = val
        cfg["v42_readout_gate_init"] = val
    if use_v42_decoupled_readout is not None:
        kwargs["use_v42_decoupled_readout"] = bool(use_v42_decoupled_readout)
        cfg["use_v42_decoupled_readout"] = bool(use_v42_decoupled_readout)
    if use_v42_layer_fused_pma is not None:
        kwargs["use_v42_layer_fused_pma"] = bool(use_v42_layer_fused_pma)
        cfg["use_v42_layer_fused_pma"] = bool(use_v42_layer_fused_pma)
    if v42_pma_pol_queries is not None:
        val_i = int(v42_pma_pol_queries)
        if isinstance(v42_pma_pol_queries, bool) or val_i < 1:
            raise ValueError(
                f"v42_pma_pol_queries must be >= 1, got {v42_pma_pol_queries!r}"
            )
        kwargs["v42_pma_pol_queries"] = val_i
        cfg["v42_pma_pol_queries"] = val_i
    if v42_pma_val_queries is not None:
        val_i = int(v42_pma_val_queries)
        if isinstance(v42_pma_val_queries, bool) or val_i < 1:
            raise ValueError(
                f"v42_pma_val_queries must be >= 1, got {v42_pma_val_queries!r}"
            )
        kwargs["v42_pma_val_queries"] = val_i
        cfg["v42_pma_val_queries"] = val_i
    if v43_val_l3_grad_scale is not None:
        val_f = float(v43_val_l3_grad_scale)
        if (
            isinstance(v43_val_l3_grad_scale, bool)
            or not math.isfinite(val_f)
            or val_f < 0.0
            or val_f > 1.0
        ):
            raise ValueError(
                "v43_val_l3_grad_scale must be finite and in [0.0, 1.0], got "
                f"{v43_val_l3_grad_scale!r}"
            )
        kwargs["v43_val_l3_grad_scale"] = val_f
        cfg["v43_val_l3_grad_scale"] = val_f
    if use_v43_phase_routed_pma is not None:
        kwargs["use_v43_phase_routed_pma"] = bool(use_v43_phase_routed_pma)
        cfg["use_v43_phase_routed_pma"] = bool(use_v43_phase_routed_pma)
    if use_v43_combat_macro_gate is not None:
        kwargs["use_v43_combat_macro_gate"] = bool(use_v43_combat_macro_gate)
        cfg["use_v43_combat_macro_gate"] = bool(use_v43_combat_macro_gate)
    if use_deck_stake_film is not None:
        kwargs["use_deck_stake_film"] = bool(use_deck_stake_film)
        cfg["use_deck_stake_film"] = bool(use_deck_stake_film)
    resolved_new_feature_init_scale = float(
        kwargs.get(
            "v41_new_feature_init_scale",
            V41_DEFAULT_NEW_FEATURE_INIT_SCALE,
        )
    )
    model = BalatroEntityTokenTransformer(**kwargs)
    if upgrade_v8_to_v9:
        state_dict = adapt_v8_state_dict_to_v9(state_dict)
    if upgrade_v9_to_v10:
        state_dict = adapt_v9_state_dict_to_v10(
            state_dict,
            v9_group_dims=legacy_group_dims,
            v10_group_dims=GROUP_DIMS_V10,
            token_groups=TOKEN_GROUPS,
            new_column_init_scale=resolved_new_feature_init_scale,
            new_column_init_seed=int(v41_new_feature_init_seed),
        )
    if upgrade_v10_to_v11:
        state_dict = adapt_v10_state_dict_to_v11(
            state_dict,
            new_column_init_scale=resolved_new_feature_init_scale,
            new_column_init_seed=int(v41_new_feature_init_seed) + 7919,
        )
    if (
        bool(kwargs.get("use_split_phase_heads", False))
        or bool(kwargs.get("use_physics_skip", False))
        or bool(kwargs.get("separate_physics_skip_heads", False))
        or bool(kwargs.get("use_dual_privileged_critic", False))
    ):
        state_dict = adapt_state_dict_for_v33a_warmstart(
            state_dict,
            use_split_phase_heads=bool(kwargs.get("use_split_phase_heads", False)),
            readout_fuse_mode=str(kwargs.get("readout_fuse_mode", "add")),
            d_model=int(model.d_model),
            use_physics_skip=bool(kwargs.get("use_physics_skip", False)),
            physics_skip_dim=int(kwargs.get("physics_skip_dim", PHYSICS_SUMMARY_DIM)),
            separate_physics_skip_heads=bool(
                kwargs.get("separate_physics_skip_heads", False)
            ),
            use_dual_privileged_critic=bool(
                kwargs.get("use_dual_privileged_critic", False)
            ),
            priv_dim=int(kwargs.get("priv_dim", 32)),
        )
    if upgrade_ps_v1_to_v2:
        state_dict = zero_physics_h3_skip_columns(
            state_dict,
            base_head_in_dim=int(model.base_head_in_dim),
            physics_skip_dim=int(model.physics_skip_dim),
            separate_physics_skip_heads=bool(
                model.separate_physics_skip_heads
            ),
            use_dual_privileged_critic=bool(
                model.use_dual_privileged_critic
            ),
            use_nonlinear_physics_skip=bool(
                model.use_nonlinear_physics_skip
            ),
            use_p_win_head=bool(getattr(model, "use_p_win_head", False)),
        )
    legacy_cls_readout_proj_state: dict[str, torch.Tensor] | None = None
    legacy_v42_readout_gate_state: torch.Tensor | None = None
    layer_fused_pma = bool(getattr(model, "use_v42_layer_fused_pma", False))
    if bool(getattr(model, "use_v42_decoupled_readout", False)) or layer_fused_pma:
        # Legacy V40/V41 checkpoints store a single shared v41_cls_readout_proj
        # (and may store legacy v42_readout_gate). Drop those keys before load so
        # they are not rejected as unexpected; they are optionally warm-started
        # into the decoupled projections/gates below unless reinit is requested.
        state_dict = dict(state_dict)
        if bool(getattr(model, "use_v42_decoupled_readout", False)):
            legacy_proj: dict[str, torch.Tensor] = {}
            for suffix in ("weight", "bias"):
                key = f"v41_cls_readout_proj.{suffix}"
                if key in state_dict:
                    legacy_proj[suffix] = state_dict.pop(key)
            if legacy_proj:
                legacy_cls_readout_proj_state = legacy_proj
        elif layer_fused_pma and not bool(
            getattr(model, "use_v41_cls_readout", False)
        ):
            for key in list(state_dict.keys()):
                if key.startswith(
                    (
                        "v41_cls_readout_ln.",
                        "v41_cls_readout_proj.",
                        "pol_readout_proj.",
                        "val_readout_proj.",
                    )
                ):
                    state_dict.pop(key)
        legacy_gate = state_dict.pop("v42_readout_gate", None)
        if isinstance(legacy_gate, torch.Tensor):
            legacy_v42_readout_gate_state = legacy_gate
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:8]}")
        prior_missing = [
            k
            for k in missing
            if k == "play_scorer.play_score_prior"
            and getattr(model, "play_scorer", None) is not None
            and getattr(model.play_scorer, "play_score_prior", None) is not None
        ]
        readout_missing = [
            k
            for k in missing
            if getattr(model, "use_post_readout_queries", False)
            and k.startswith(
                ("readout_queries", "readout_attn.", "readout_norm.", "readout_proj.")
            )
        ]
        skip_mlp_missing = [
            k
            for k in missing
            if getattr(model, "use_nonlinear_physics_skip", False)
            and k.startswith(
                (
                    "pointer_type_skip_mlp_combat.",
                    "pointer_type_skip_mlp_shop.",
                    "value_skip_mlp_combat.",
                    "value_skip_mlp_shop.",
                    "value_priv_skip_mlp_combat.",
                    "value_priv_skip_mlp_shop.",
                )
            )
        ]
        aux_surv_missing = [
            k
            for k in missing
            if getattr(model, "use_aux_survival_head", False)
            and k.startswith("aux_survival_head.")
        ]
        pwin_missing = [
            k
            for k in missing
            if getattr(model, "use_p_win_head", False)
            and k.startswith("p_win_calib_head.")
        ]
        ro_skip_missing = [
            k
            for k in missing
            if getattr(model, "use_mean_pool_readout_skip", False)
            and k.startswith(
                ("mean_pool_ln.", "mean_pool_pol_skip.", "mean_pool_val_skip.")
            )
        ]
        l2_ro_skip_missing = [
            k
            for k in missing
            if getattr(model, "use_l2_readout_skip", False)
            and k.startswith(("l2_pool_ln.", "l2_pool_pol_skip.", "l2_pool_val_skip."))
        ]
        phase_ro_adapter_missing = [
            k
            for k in missing
            if getattr(model, "use_phase_readout_adapter", False)
            and k.startswith("phase_readout_")
        ]
        v41_feature_adapter_missing = [
            k
            for k in missing
            if getattr(model, "use_v41_new_feature_adapter", False)
            and k.startswith(("new_feat_global_proj.", "new_feat_group_projs."))
        ]
        v41_cls_readout_missing = [
            k
            for k in missing
            if getattr(model, "use_v41_cls_readout", False)
            and k.startswith(("v41_cls_readout_ln.", "v41_cls_readout_proj."))
        ]
        v42_readout_gate_missing = [
            k
            for k in missing
            if k == "v42_readout_gate"
            and getattr(model, "v42_readout_mode", "legacy") == "balance_gate"
            and getattr(model, "v42_readout_gate", None) is not None
        ]
        decoupled_readout_missing = [
            k
            for k in missing
            if bool(getattr(model, "use_v42_decoupled_readout", False))
            and (
                k.startswith(("pol_readout_proj.", "val_readout_proj."))
                or (
                    k
                    in (
                        "v42_pol_readout_gate",
                        "v42_val_readout_gate",
                    )
                    and getattr(model, "v42_readout_mode", "legacy")
                    == "balance_gate"
                )
            )
        ]
        layer_fused_pma_missing = [
            k
            for k in missing
            if bool(getattr(model, "use_v42_layer_fused_pma", False))
            and (
                k == "v42_layer_mix_logits"
                or k.startswith(
                    (
                        "v42_pol_pma_queries",
                        "v42_pol_pma_attn.",
                        "v42_pol_pma_norm.",
                        "v42_pol_pma_proj.",
                        "v42_val_pma_queries",
                        "v42_val_pma_attn.",
                        "v42_val_pma_norm.",
                        "v42_val_pma_proj.",
                    )
                )
                or (
                    k
                    in (
                        "v42_pol_readout_gate",
                        "v42_val_readout_gate",
                    )
                    and getattr(model, "v42_readout_mode", "legacy")
                    == "balance_gate"
                )
            )
        ]
        v43_missing = [
            k
            for k in missing
            if (
                bool(getattr(model, "use_v43_phase_routed_pma", False))
                and k == "v43_pol_pma_queries_shop"
            )
            or (
                bool(getattr(model, "use_v43_combat_macro_gate", False))
                and k.startswith(
                    ("v43_combat_macro_gate.", "v43_combat_macro_gate_scale")
                )
            )
            or (
                bool(getattr(model, "use_deck_stake_film", False))
                and k.startswith("deck_stake_film.")
            )
        ]
        subset_missing = [
            k
            for k in missing
            if k.startswith(("play_scorer.", "disc_scorer."))
            and k not in prior_missing
        ]
        other_missing = [
            k
            for k in missing
            if k not in subset_missing
            and k not in prior_missing
            and k not in readout_missing
            and k not in skip_mlp_missing
            and k not in aux_surv_missing
            and k not in pwin_missing
            and k not in ro_skip_missing
            and k not in l2_ro_skip_missing
            and k not in phase_ro_adapter_missing
            and k not in v41_feature_adapter_missing
            and k not in v41_cls_readout_missing
            and k not in v42_readout_gate_missing
            and k not in decoupled_readout_missing
            and k not in layer_fused_pma_missing
            and k not in v43_missing
        ]
        critic_missing = [k for k in other_missing if k.startswith("critic_mlp.")]
        if len(critic_missing) != len(other_missing):
            raise RuntimeError(f"Unexpected missing checkpoint keys: {other_missing[:8]}")
        if subset_missing and not model.enable_subset_scorer:
            raise RuntimeError(
                f"Checkpoint is missing subset scorer weights: {subset_missing[:8]}"
            )
        if critic_missing and model.critic_mlp is None:
            raise RuntimeError(
                "Checkpoint is missing critic_mlp weights but privileged critic is disabled"
            )
        if (
            readout_missing
            and model.readout_proj is not None
            and getattr(model, "readout_fuse_mode", "add") == "add"
        ):
            with torch.no_grad():
                model.readout_proj.weight.zero_()
                model.readout_proj.bias.zero_()
        if skip_mlp_missing:
            with torch.no_grad():
                for _mlp_name in (
                    "pointer_type_skip_mlp_combat",
                    "pointer_type_skip_mlp_shop",
                    "value_skip_mlp_combat",
                    "value_skip_mlp_shop",
                    "value_priv_skip_mlp_combat",
                    "value_priv_skip_mlp_shop",
                ):
                    _mlp = getattr(model, _mlp_name, None)
                    if _mlp is not None:
                        if any(k == f"{_mlp_name}.fc2.weight" for k in skip_mlp_missing):
                            _mlp.fc2.weight.zero_()
                        if getattr(_mlp, "ctx_film", None) is not None and any(
                            k.startswith(f"{_mlp_name}.ctx_film.") for k in skip_mlp_missing
                        ):
                            _mlp.ctx_film.weight.zero_()
                            _mlp.ctx_film.bias.zero_()
        if pwin_missing and getattr(model, "p_win_calib_head", None) is not None:
            with torch.no_grad():
                model.p_win_calib_head[-1].weight.zero_()
                model.p_win_calib_head[-1].bias.zero_()
        if ro_skip_missing:
            with torch.no_grad():
                if getattr(model, "mean_pool_pol_skip", None) is not None:
                    model.mean_pool_pol_skip.weight.zero_()
                if getattr(model, "mean_pool_val_skip", None) is not None:
                    model.mean_pool_val_skip.weight.zero_()
        if l2_ro_skip_missing:
            with torch.no_grad():
                if getattr(model, "l2_pool_pol_skip", None) is not None:
                    model.l2_pool_pol_skip.weight.zero_()
                if getattr(model, "l2_pool_val_skip", None) is not None:
                    model.l2_pool_val_skip.weight.zero_()
        if critic_missing:
            with torch.no_grad():
                model.critic_mlp.base.weight.copy_(model.value_head.weight)
                model.critic_mlp.base.bias.copy_(model.value_head.bias)
                model.critic_mlp.residual[-1].weight.zero_()
                model.critic_mlp.residual[-1].bias.zero_()
    v42_mode = getattr(model, "v42_readout_mode", "legacy")
    decoupled_readout = bool(getattr(model, "use_v42_decoupled_readout", False))
    layer_fused_pma = bool(getattr(model, "use_v42_layer_fused_pma", False))
    if decoupled_readout:
        cfg["use_v42_decoupled_readout"] = True
        cfg["use_v41_cls_readout"] = True
    if layer_fused_pma:
        cfg["use_v42_layer_fused_pma"] = True
        cfg["v42_pma_pol_queries"] = int(getattr(model, "v42_pma_pol_queries", 4))
        cfg["v42_pma_val_queries"] = int(getattr(model, "v42_pma_val_queries", 4))
    if float(getattr(model, "v43_val_l3_grad_scale", 1.0)) != 1.0:
        cfg["v43_val_l3_grad_scale"] = float(
            getattr(model, "v43_val_l3_grad_scale", 1.0)
        )
    if bool(getattr(model, "use_v43_phase_routed_pma", False)):
        cfg["use_v43_phase_routed_pma"] = True
    if bool(getattr(model, "use_v43_combat_macro_gate", False)):
        cfg["use_v43_combat_macro_gate"] = True
    if bool(getattr(model, "use_deck_stake_film", False)):
        cfg["use_deck_stake_film"] = True

    def _reinit_v42_cls_proj(proj: Any) -> None:
        if proj is None:
            return
        init_std = float(getattr(model, "v41_cls_readout_init_std", 0.0) or 0.0)
        if v42_mode == "replace":
            if init_std > 0.0:
                torch.nn.init.normal_(proj.weight, mean=0.0, std=init_std)
            else:
                torch.nn.init.xavier_normal_(proj.weight, gain=0.5)
        else:
            torch.nn.init.normal_(
                proj.weight,
                mean=0.0,
                std=(init_std if init_std > 0.0 else 0.02),
            )
        if proj.bias is not None:
            proj.bias.zero_()

    def _reinit_v42_pma_proj(proj: Any) -> None:
        if proj is None:
            return
        if v42_mode == "balance_gate":
            torch.nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        else:
            torch.nn.init.xavier_normal_(proj.weight, gain=0.5)
        if proj.bias is not None:
            proj.bias.zero_()

    if reinit_v42_readout and (
        v42_mode in ("replace", "balance_gate") or layer_fused_pma
    ):
        with torch.no_grad():
            if layer_fused_pma:
                mix = getattr(model, "v42_layer_mix_logits", None)
                if mix is not None:
                    mix.zero_()
                for q_name in ("v42_pol_pma_queries", "v42_val_pma_queries"):
                    q = getattr(model, q_name, None)
                    if q is not None:
                        torch.nn.init.normal_(q, mean=0.0, std=0.02)
                for attn_name in ("v42_pol_pma_attn", "v42_val_pma_attn"):
                    attn = getattr(model, attn_name, None)
                    if attn is not None and hasattr(attn, "_reset_parameters"):
                        attn._reset_parameters()
                for norm_name in ("v42_pol_pma_norm", "v42_val_pma_norm"):
                    norm = getattr(model, norm_name, None)
                    if norm is not None and hasattr(norm, "reset_parameters"):
                        norm.reset_parameters()
                _reinit_v42_pma_proj(getattr(model, "v42_pol_pma_proj", None))
                _reinit_v42_pma_proj(getattr(model, "v42_val_pma_proj", None))
            if v42_mode in ("replace", "balance_gate"):
                if getattr(model, "v41_cls_readout_ln", None) is not None:
                    model.v41_cls_readout_ln.reset_parameters()
                if decoupled_readout:
                    # Reinitialize both decoupled Policy/Value projections.
                    _reinit_v42_cls_proj(getattr(model, "pol_readout_proj", None))
                    _reinit_v42_cls_proj(getattr(model, "val_readout_proj", None))
                else:
                    _reinit_v42_cls_proj(getattr(model, "v41_cls_readout_proj", None))
            if v42_mode == "balance_gate":
                gate_init = float(getattr(model, "v42_readout_gate_init", -2.0))
                if decoupled_readout or layer_fused_pma:
                    for gate_name in (
                        "v42_pol_readout_gate",
                        "v42_val_readout_gate",
                    ):
                        gate = getattr(model, gate_name, None)
                        if gate is not None:
                            gate.fill_(gate_init)
                else:
                    gate = getattr(model, "v42_readout_gate", None)
                    if gate is not None:
                        gate.fill_(gate_init)
    else:
        # Warm-start migration from a legacy shared v41_cls_readout_proj (and
        # legacy v42_readout_gate) only when reinit_v42_readout is False.
        if (
            decoupled_readout
            and legacy_cls_readout_proj_state is not None
            and "weight" in legacy_cls_readout_proj_state
        ):
            legacy_w = legacy_cls_readout_proj_state["weight"]
            if bool((legacy_w != 0).any().item()):
                with torch.no_grad():
                    for attr in ("pol_readout_proj", "val_readout_proj"):
                        proj = getattr(model, attr, None)
                        if proj is None:
                            continue
                        if tuple(proj.weight.shape) == tuple(legacy_w.shape):
                            proj.weight.copy_(
                                legacy_w.to(
                                    device=proj.weight.device,
                                    dtype=proj.weight.dtype,
                                )
                            )
                            legacy_b = legacy_cls_readout_proj_state.get("bias")
                            if (
                                legacy_b is not None
                                and proj.bias is not None
                                and tuple(proj.bias.shape) == tuple(legacy_b.shape)
                            ):
                                proj.bias.copy_(
                                    legacy_b.to(
                                        device=proj.bias.device,
                                        dtype=proj.bias.dtype,
                                    )
                                )
        if (
            (decoupled_readout or layer_fused_pma)
            and v42_mode == "balance_gate"
            and legacy_v42_readout_gate_state is not None
        ):
            with torch.no_grad():
                for gate_name in ("v42_pol_readout_gate", "v42_val_readout_gate"):
                    gate = getattr(model, gate_name, None)
                    if gate is not None and tuple(gate.shape) == tuple(
                        legacy_v42_readout_gate_state.shape
                    ):
                        gate.copy_(
                            legacy_v42_readout_gate_state.to(
                                device=gate.device, dtype=gate.dtype
                            )
                        )
        if v42_mode == "replace":
            with torch.no_grad():
                if layer_fused_pma:
                    for attr in ("v42_pol_pma_proj", "v42_val_pma_proj"):
                        proj = getattr(model, attr, None)
                        if proj is not None and bool(
                            (proj.weight.detach() == 0).all().item()
                        ):
                            torch.nn.init.xavier_normal_(proj.weight, gain=0.5)
                            if proj.bias is not None:
                                proj.bias.zero_()
                if decoupled_readout:
                    for attr in ("pol_readout_proj", "val_readout_proj"):
                        proj = getattr(model, attr, None)
                        if proj is not None and bool(
                            (proj.weight.detach() == 0).all().item()
                        ):
                            torch.nn.init.xavier_normal_(proj.weight, gain=0.5)
                            if proj.bias is not None:
                                proj.bias.zero_()
                else:
                    proj = getattr(model, "v41_cls_readout_proj", None)
                    if proj is not None and bool(
                        (proj.weight.detach() == 0).all().item()
                    ):
                        torch.nn.init.xavier_normal_(proj.weight, gain=0.5)
                        if proj.bias is not None:
                            proj.bias.zero_()
    model.to(device)
    model.eval()
    if upgrade_v10_to_v11:
        source_global_dim = {
            OBS_VERSION_V8: int(GLOBAL_TOKEN_DIM_V8),
            OBS_VERSION_V9: int(GLOBAL_TOKEN_DIM_V9),
            OBS_VERSION_V10: int(GLOBAL_TOKEN_DIM_V10),
        }.get(source_version, int(GLOBAL_TOKEN_DIM_V10))
        online_state["warm_start"] = {
            "from": source_version,
            "to": OBS_VERSION_V11,
            "zero_padded_global_columns": [
                source_global_dim,
                int(GLOBAL_TOKEN_DIM_V11),
            ],
            "group_dims_from": dict(legacy_group_dims),
            "group_dims_to": dict(GROUP_DIMS_V11),
            "zero_padded_groups": {
                name: [int(legacy_group_dims[name]), int(GROUP_DIMS_V11[name])]
                for name in TOKEN_GROUPS
                if int(GROUP_DIMS_V11[name]) > int(legacy_group_dims.get(name, 0))
            },
            "optimizer_reset": True,
        }
    elif upgrade_v8_to_v9 and upgrade_v9_to_v10:
        online_state["warm_start"] = {
            "from": source_version,
            "to": OBS_VERSION_V10,
            "zero_padded_global_columns": [int(GLOBAL_TOKEN_DIM_V8), int(GLOBAL_TOKEN_DIM_V9)],
            "group_dims_from": dict(legacy_group_dims),
            "group_dims_to": dict(GROUP_DIMS_V10),
            "zero_padded_groups": {
                name: [int(legacy_group_dims[name]), int(GROUP_DIMS_V10[name])]
                for name in TOKEN_GROUPS
                if int(GROUP_DIMS_V10[name]) > int(legacy_group_dims.get(name, 0))
            },
            "optimizer_reset": True,
        }
    elif upgrade_v8_to_v9:
        online_state["warm_start"] = {
            "from": source_version,
            "to": OBS_VERSION_V9,
            "zero_padded_global_columns": [int(GLOBAL_TOKEN_DIM_V8), int(GLOBAL_TOKEN_DIM_V9)],
            "optimizer_reset": True,
        }
    elif upgrade_v9_to_v10:
        online_state["warm_start"] = {
            "from": source_version,
            "to": OBS_VERSION_V10,
            "group_dims_from": dict(legacy_group_dims),
            "group_dims_to": dict(GROUP_DIMS_V10),
            "zero_padded_groups": {
                name: [int(legacy_group_dims[name]), int(GROUP_DIMS_V10[name])]
                for name in TOKEN_GROUPS
                if int(GROUP_DIMS_V10[name]) > int(legacy_group_dims.get(name, 0))
            },
            "optimizer_reset": True,
        }
    if (
        (upgrade_v9_to_v10 or upgrade_v10_to_v11)
        and resolved_new_feature_init_scale > 0.0
    ):
        online_state = dict(online_state)
        ws = online_state.get("warm_start")
        if isinstance(ws, Mapping):
            merged = dict(ws)
            merged["new_feature_init_scale"] = float(
                resolved_new_feature_init_scale
            )
            merged["new_feature_init_seed"] = int(v41_new_feature_init_seed)
            online_state["warm_start"] = merged
    if upgrade_ps_v1_to_v2:
        ps_meta = {
            "from": int(PHYSICS_SUMMARY_VERSION_LEGACY),
            "to": int(PHYSICS_SUMMARY_VERSION_H3),
            "zeroed_columns": [
                int(PHYSICS_SUMMARY_H3_START),
                int(PHYSICS_SUMMARY_DIM),
            ],
            "optimizer_reset": True,
        }
        online_state = dict(online_state)
        online_state["physics_summary_warm_start"] = dict(ps_meta)
        ws = online_state.get("warm_start")
        if isinstance(ws, Mapping):
            merged = dict(ws)
            merged["physics_summary_from"] = ps_meta["from"]
            merged["physics_summary_to"] = ps_meta["to"]
            merged["zeroed_physics_columns"] = ps_meta["zeroed_columns"]
            online_state["warm_start"] = merged
    if support_changed:
        online_state = dict(online_state)
        online_state["value_support_transition"] = {
            "pending": True,
            "old_v_min": ckpt_v_min,
            "old_v_max": ckpt_v_max,
            "new_v_min": target_v_min,
            "new_v_max": target_v_max,
            "checkpoint_support_source": str(support_info["source"]),
            "legacy_old_v_min_detected": not bool(support_info["explicit"]),
        }
    return model, cfg, stats, value_mean, value_std, online_state


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _atomic_tmp_path(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def _to_rng_primitive(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_to_rng_primitive(v) for v in value]
    if isinstance(value, list):
        return [_to_rng_primitive(v) for v in value]
    return value


def _from_rng_sequence(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_from_rng_sequence(v) for v in value)
    return value


def capture_rng_state() -> dict[str, Any]:
    """Capture Python/NumPy/PyTorch CPU RNG states (no CUDA/MPS calls)."""
    np_state = np.random.get_state()
    return {
        "python": _to_rng_primitive(random.getstate()),
        "numpy": {
            "name": str(np_state[0]),
            "keys": [int(x) for x in np.asarray(np_state[1]).reshape(-1).tolist()],
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch_cpu": torch.get_rng_state().detach().cpu().clone(),
    }


def restore_rng_state(
    state: Mapping[str, Any] | None,
    *,
    strict: bool = True,
) -> bool:
    """Restore RNG state if present; returns True when any component was restored.

    Missing state returns False. Malformed state components are not silently
    ignored: with ``strict=True`` (default) they raise ``CheckpointFormatError``;
    with ``strict=False`` they emit a ``RuntimeWarning`` and return the restore
    status of any valid components.
    """
    if state is None:
        return False
    if not isinstance(state, Mapping):
        msg = (
            "Invalid RNG state: expected a mapping, got "
            f"{type(state).__name__}"
        )
        if strict:
            raise CheckpointFormatError(msg)
        warnings.warn(msg + "; skipping RNG restore", RuntimeWarning, stacklevel=2)
        return False
    restored = False
    errors: list[str] = []
    if "python" in state:
        try:
            random.setstate(_from_rng_sequence(_from_rng_sequence(state["python"])))
            restored = True
        except Exception as exc:
            errors.append(f"python: {type(exc).__name__}: {exc}")
    if "numpy" in state:
        ns_raw = state["numpy"]
        if not isinstance(ns_raw, Mapping):
            errors.append(
                f"numpy: expected mapping, got {type(ns_raw).__name__}"
            )
        else:
            try:
                np.random.set_state(
                    (
                        str(ns_raw.get("name", "MT19937")),
                        np.asarray(ns_raw.get("keys", []), dtype=np.uint32),
                        int(ns_raw.get("pos", 0)),
                        int(ns_raw.get("has_gauss", 0)),
                        float(ns_raw.get("cached_gaussian", 0.0)),
                    )
                )
                restored = True
            except Exception as exc:
                errors.append(f"numpy: {type(exc).__name__}: {exc}")
    if "torch_cpu" in state:
        try:
            t = state["torch_cpu"]
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"expected torch.Tensor, got {type(t).__name__}")
            torch.set_rng_state(t.detach().to("cpu", dtype=torch.uint8))
            restored = True
        except Exception as exc:
            errors.append(f"torch_cpu: {type(exc).__name__}: {exc}")
    if errors:
        msg = "Invalid RNG state: " + "; ".join(errors)
        if strict:
            raise CheckpointFormatError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return restored


def load_training_resume_state(path: Path | str) -> dict[str, Any]:
    """Read optional optimizer/RNG/cycle metadata from a checkpoint (legacy keys absent)."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise CheckpointFormatError(
            f"checkpoint {path}: failed to safely load payload: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, Mapping):
        raise CheckpointFormatError(
            f"checkpoint {path}: top-level payload must be a mapping, "
            f"got {type(payload).__name__}"
        )
    out: dict[str, Any] = {}
    for key in (
        "optimizer_state_dict",
        "rng_state",
        "cycle",
        "global_cycle",
        "obs_version",
    ):
        if key in payload and payload[key] is not None:
            out[key] = payload[key]
    return out


def _atomic_save_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        with tmp.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass


def _snapshot_to_cpu(obj: Any) -> Any:
    """Recursively detach/copy tensors to CPU using 1 batched D2H transfer per dtype."""
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    by_dtype_meta: dict[torch.dtype, list[tuple[torch.Size, int, int]]] = {}
    offset_by_dtype: dict[torch.dtype, int] = {}
    token_map: dict[int, tuple[torch.dtype, int]] = {}

    def _collect(x: Any) -> None:
        if isinstance(x, torch.Tensor):
            if x.device.type != "cpu" and id(x) not in token_map:
                dt = x.dtype
                flat = x.detach().reshape(-1)
                lst = by_dtype.setdefault(dt, [])
                meta = by_dtype_meta.setdefault(dt, [])
                start = offset_by_dtype.get(dt, 0)
                n_el = int(flat.numel())
                idx = len(lst)
                lst.append(flat)
                meta.append((x.shape, start, n_el))
                offset_by_dtype[dt] = start + n_el
                token_map[id(x)] = (dt, idx)
        elif isinstance(x, dict):
            for v in x.values():
                _collect(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _collect(v)

    _collect(obj)
    transferred: dict[torch.dtype, list[torch.Tensor]] = {}
    for dt, flats in by_dtype.items():
        if not flats:
            continue
        flat_cpu = torch.cat(flats, dim=0).to("cpu")
        meta = by_dtype_meta[dt]
        # Pure CPU memcpy clones so each saved tensor owns independent storage.
        transferred[dt] = [
            flat_cpu[s : s + length].reshape(shape).clone()
            for shape, s, length in meta
        ]

    def _rebuild(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            if x.device.type == "cpu":
                return x.detach().clone()
            dt, idx = token_map[id(x)]
            return transferred[dt][idx]
        if isinstance(x, dict):
            return {k: _rebuild(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_rebuild(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_rebuild(v) for v in x)
        return copy.deepcopy(x)

    return _rebuild(obj)


_V41_MODEL_CONFIG_FIELDS: tuple[tuple[str, str, object], ...] = (
    ("use_v41_new_feature_adapter", "use_v41_new_feature_adapter", False),
    (
        "v41_new_feature_init_std",
        "v41_new_feature_init_std",
        V41_DEFAULT_NEW_FEATURE_INIT_STD,
    ),
    (
        "v41_new_feature_init_scale",
        "v41_new_feature_init_scale",
        V41_DEFAULT_NEW_FEATURE_INIT_SCALE,
    ),
    ("use_v41_cls_readout", "use_v41_cls_readout", False),
    (
        "v41_cls_readout_init_std",
        "v41_cls_readout_init_std",
        V41_DEFAULT_CLS_READOUT_INIT_STD,
    ),
    ("v42_readout_mode", "v42_readout_mode", V42_DEFAULT_READOUT_MODE),
    (
        "v42_readout_gate_init",
        "v42_readout_gate_init",
        V42_DEFAULT_READOUT_GATE_INIT,
    ),
    ("use_v42_decoupled_readout", "use_v42_decoupled_readout", False),
    ("use_v42_layer_fused_pma", "use_v42_layer_fused_pma", False),
    ("v42_pma_pol_queries", "v42_pma_pol_queries", 4),
    ("v42_pma_val_queries", "v42_pma_val_queries", 4),
    ("v43_val_l3_grad_scale", "v43_val_l3_grad_scale", 1.0),
    ("use_v43_phase_routed_pma", "use_v43_phase_routed_pma", False),
    ("use_v43_combat_macro_gate", "use_v43_combat_macro_gate", False),
    ("use_deck_stake_film", "use_deck_stake_film", False),
)


def _merge_v41_model_config(
    cfg_save: dict[str, Any], model: Any
) -> dict[str, Any]:
    """Persist non-default v41 opt-in model flags into saved checkpoint config."""
    for key, attr, default in _V41_MODEL_CONFIG_FIELDS:
        val = getattr(model, attr, None)
        if val is None:
            continue
        if key in cfg_save or val != default:
            cfg_save[key] = val
    return cfg_save


class AsyncCheckpointSaver:
    """Serialized 1-worker async atomic checkpoint writer.

    Snapshots tensors to detached CPU memory on the calling thread, waits for any
    previous disk write to finish before queueing the next, writes to a temporary
    file with ``fsync`` + ``os.replace`` + parent dir ``fsync``, and guarantees
    drain/join on ``wait()``, ``close()``, and process exit via ``atexit``.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ckpt-writer"
        )
        self._lock = threading.Lock()
        self._pending: Future[None] | None = None
        self._closed = False
        self._error: BaseException | None = None
        self_ref = weakref.ref(self)

        def _atexit_close() -> None:
            inst = self_ref()
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass

        self._atexit_cb = _atexit_close
        atexit.register(self._atexit_cb)

    def _build_payload(
        self,
        model: BalatroEntityTokenTransformer,
        cfg: dict[str, Any],
        stats: dict[str, Any],
        online_state: dict[str, Any],
        *,
        optimizer_state_dict: dict[str, Any] | None = None,
        rng_state: dict[str, Any] | None = None,
        cycle: int | None = None,
        global_cycle: int | None = None,
        obs_version: str | None = None,
        model_state_dict_cpu: dict[str, Any] | None = None,
        ema_state_dict: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if model_state_dict_cpu is not None:
            sd_cpu = {
                k: (
                    torch.from_numpy(np.array(v, copy=True))
                    if isinstance(v, np.ndarray)
                    else v.detach().to("cpu").clone()
                    if isinstance(v, torch.Tensor)
                    else copy.deepcopy(v)
                )
                for k, v in model_state_dict_cpu.items()
            }
        else:
            sd_cpu = _snapshot_to_cpu(model.state_dict())
        psv = int(
            getattr(
                model,
                "physics_summary_version",
                cfg.get("physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY),
            )
        )
        cfg_save = _merge_v41_model_config(copy.deepcopy(dict(cfg)), model)
        cfg_save["physics_summary_version"] = psv
        payload: dict[str, Any] = {
            "config": cfg_save,
            "physics_summary_version": psv,
            "state_dict": sd_cpu,
            "stats": copy.deepcopy(dict(stats)),
            "online_state": copy.deepcopy(dict(online_state)),
        }
        if ema_state_dict is not None:
            payload["ema_state_dict"] = _snapshot_to_cpu(ema_state_dict)
        if optimizer_state_dict is not None:
            payload["optimizer_state_dict"] = _snapshot_to_cpu(optimizer_state_dict)
        if rng_state is not None:
            payload["rng_state"] = _snapshot_to_cpu(rng_state)
        if cycle is not None:
            payload["cycle"] = int(cycle)
        if global_cycle is not None:
            payload["global_cycle"] = int(global_cycle)
        if obs_version is not None:
            payload["obs_version"] = normalize_obs_version(obs_version)
        elif "obs_version" in cfg:
            payload["obs_version"] = normalize_obs_version(cfg["obs_version"])
        return payload

    def submit_payload(self, path: Path | str, payload: dict[str, Any]) -> None:
        """Queue a pre-snapshotted CPU payload for serialized atomic write."""
        self.wait()
        target = Path(path)
        with self._lock:
            if self._closed or self._executor is None:
                _atomic_save_payload(target, payload)
                return
            self._pending = self._executor.submit(_atomic_save_payload, target, payload)

    def submit(
        self,
        path: Path | str,
        model: BalatroEntityTokenTransformer,
        cfg: dict[str, Any],
        stats: dict[str, Any],
        online_state: dict[str, Any],
        *,
        optimizer_state_dict: dict[str, Any] | None = None,
        rng_state: dict[str, Any] | None = None,
        cycle: int | None = None,
        global_cycle: int | None = None,
        obs_version: str | None = None,
        model_state_dict_cpu: dict[str, Any] | None = None,
        ema_state_dict: dict[str, Any] | None = None,
    ) -> None:
        payload = self._build_payload(
            model,
            cfg,
            stats,
            online_state,
            optimizer_state_dict=optimizer_state_dict,
            rng_state=rng_state,
            cycle=cycle,
            global_cycle=global_cycle,
            obs_version=obs_version,
            model_state_dict_cpu=model_state_dict_cpu,
            ema_state_dict=ema_state_dict,
        )
        self.submit_payload(path, payload)

    def wait(self) -> None:
        with self._lock:
            fut = self._pending
            self._pending = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                self._error = exc
                raise
        if self._error is not None:
            err = self._error
            self._error = None
            raise err

    def close(self) -> None:
        try:
            self.wait()
        finally:
            ex: ThreadPoolExecutor | None = None
            with self._lock:
                if not self._closed:
                    self._closed = True
                    ex = self._executor
                    self._executor = None
            if ex is not None:
                try:
                    atexit.unregister(self._atexit_cb)
                except Exception:
                    pass
                ex.shutdown(wait=True)


def save_token_checkpoint(
    path: Path | str,
    model: BalatroEntityTokenTransformer,
    cfg: dict[str, Any],
    stats: dict[str, Any],
    online_state: dict[str, Any],
    *,
    optimizer_state_dict: dict[str, Any] | None = None,
    rng_state: dict[str, Any] | None = None,
    cycle: int | None = None,
    global_cycle: int | None = None,
    obs_version: str | None = None,
    ema_state_dict: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    value_v_min = float(
        getattr(model, "critic_vmin", cfg.get("value_v_min", cfg.get("critic_vmin", 0.0)))
    )
    value_v_max = float(
        getattr(model, "critic_vmax", cfg.get("value_v_max", cfg.get("critic_vmax", 1.0)))
    )
    physics_summary_version = int(
        getattr(
            model,
            "physics_summary_version",
            cfg.get("physics_summary_version", PHYSICS_SUMMARY_VERSION_LEGACY),
        )
    )
    if physics_summary_version not in (
        PHYSICS_SUMMARY_VERSION_LEGACY,
        PHYSICS_SUMMARY_VERSION_H3,
    ):
        raise ValueError(
            f"physics_summary_version must be 1 or 2, got {physics_summary_version!r}"
        )
    schema_version = normalize_checkpoint_schema_version(
        getattr(
            model,
            "checkpoint_schema_version",
            cfg.get("checkpoint_schema_version", CHECKPOINT_SCHEMA_VERSION_V1),
        )
    )
    cfg_to_save = _merge_v41_model_config(dict(cfg), model)
    cfg_to_save["value_v_min"] = value_v_min
    cfg_to_save["value_v_max"] = value_v_max
    cfg_to_save["critic_vmin"] = value_v_min
    cfg_to_save["critic_vmax"] = value_v_max
    cfg_to_save["physics_summary_version"] = physics_summary_version
    cfg_to_save["checkpoint_schema_version"] = schema_version
    payload: dict[str, Any] = {
        "config": cfg_to_save,
        "checkpoint_schema_version": schema_version,
        "value_v_min": value_v_min,
        "value_v_max": value_v_max,
        "physics_summary_version": physics_summary_version,
        "state_dict": model.state_dict(),
        "stats": dict(stats),
        "online_state": dict(online_state),
    }
    if ema_state_dict is not None:
        payload["ema_state_dict"] = {
            k: (v.detach().to("cpu").clone() if isinstance(v, torch.Tensor) else v)
            for k, v in ema_state_dict.items()
        }
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if cycle is not None:
        payload["cycle"] = int(cycle)
    if global_cycle is not None:
        payload["global_cycle"] = int(global_cycle)
    if obs_version is not None:
        payload["obs_version"] = normalize_obs_version(obs_version)
    elif "obs_version" in cfg:
        payload["obs_version"] = normalize_obs_version(cfg["obs_version"])
    _atomic_save_payload(path, payload)


def milestone_checkpoint_path(out_path: Path | str, cycle: int) -> Path:
    path = Path(out_path)
    return path.with_name(f"{path.stem}_milestone_c{int(cycle)}{path.suffix}")


def prune_milestone_checkpoints(out_path: Path | str, keep: int) -> list[Path]:
    """Keep only the newest `keep` milestone files; return remaining paths."""
    if int(keep) <= 0:
        return []
    path = Path(out_path)
    prefix = f"{path.stem}_milestone_c"
    suffix = path.suffix
    found: list[tuple[int, Path]] = []
    if path.parent.exists():
        for candidate in path.parent.glob(f"{prefix}*{suffix}"):
            tail = candidate.name[len(prefix) :]
            if not tail.endswith(suffix):
                continue
            num_text = tail[: -len(suffix)] if suffix else tail
            if not num_text.isdigit():
                continue
            found.append((int(num_text), candidate))
    found.sort(key=lambda item: item[0])
    remove = found[:-int(keep)] if len(found) > int(keep) else []
    for _, candidate in remove:
        try:
            candidate.unlink()
        except Exception:
            pass
    removed_names = {p for _, p in remove}
    return [p for _, p in found if p not in removed_names]

