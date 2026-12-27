"""Online PPO update loop, staleness KL, dryrun, critic warmup, and run_ppo driver."""

import argparse
import collections
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_fsd._native import NativeHybridVecEnv, estimate_boss_impact_json
from balatro_fsd.env.hybrid_env import DEFAULT_REWARD_CONFIG, BalatroHybridEnv
from balatro_fsd.training.encoder import (
    GLOBAL_DIM,
    HYBRID_OBS_DIM,
    NUM_MACRO_ACTIONS,
    encode_hybrid_obs_and_mask,
)
from balatro_fsd.training.token_encoder import (
    CAT_FIELDS,
    CONTEXT_GROUPS,
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_FLAT_DIM_V8,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    OBS_VERSION,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    PHYSICS_SUMMARY_DIM,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    normalize_obs_version,
    reset_truncation_counters,
    truncation_counters,
)
from balatro_fsd.training.token_model import (
    POINTER_CARD_ENTITY_SLOTS,
    POINTER_CARD_MAX_STEPS,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    PRIV_DIM,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    BalatroEntityTokenTransformer,
    PHYSICS_SKIP_PARAM_PREFIXES,
    compute_l2_readout_skip_l2_ratios,
    compute_mlp_l2_ratios,
    compute_readout_skip_l2_ratios,
    compute_skip_l2_ratios,
    model_kwargs_from_config,
    model_uses_privileged_inputs,
)
from balatro_fsd.review.postgame_review import EXIT_TRAIN_MAX_INDEX
from balatro_fsd.training.exit_distill import (
    ExitDistillationDataset,
    compute_exit_beta,
    compute_exit_ce_loss_and_acc,
)
from balatro_fsd.training.policy_math import (
    compute_aux_survival_targets_2d,
    compute_undiscounted_win_targets_2d,
)
from balatro_fsd.training.shared_ring import (
    AsyncRingSession,
    RolloutRingStorage,
    async_producer_process,
    build_weight_layout,
    recv_async_message,
    write_state_dict_to_shared,
)
from balatro_fsd.training.segment_runner import atomic_write_json
from balatro_fsd.training.token_online import (
    GROUP_FLAT_DIM,
    PHASE_NAMES,
    SOLVER_START,
    AsyncCheckpointSaver,
    PhaseMetrics,
    TeacherKlSchedule,
    TokenRolloutBuffer,
    actor_hash,
    capture_rng_state,
    clipped_value_loss,
    compute_gae,
    critic_hash,
    encode_step,
    ensure_obs_version_match,
    entropy_phase_weights,
    evaluate_buffer,
    fill_anchor_logits,
    hl_gauss_target_probs,
    kl_kickstart_beta,
    linear_lr_factor,
    load_token_checkpoint,
    load_training_resume_state,
    macro_teacher_to_pointer_log_probs,
    masked_distribution,
    masked_entropy,
    masked_teacher_kl,
    masked_type_teacher_kl,
    milestone_checkpoint_path,
    model_weight_hashes,
    native_token_tensors,
    phase_index_from_global,
    phase_macro_mean,
    pointer_entity_log_prob_and_entropy,
    prune_milestone_checkpoints,
    restore_rng_state,
    sample_pointer_policy,
    sample_subset_selection,
    save_token_checkpoint,
    single_token_tensors,
    subset_entropy,
    subset_select_log_prob,
    teacher_logits_and_value,
    update_adaptive_shop_ent_mult,
    update_running_std,
    weights_hash,
)
from balatro_fsd.training.checkpoint import (
    CRITIC_PARAM_PREFIXES,
    clone_model_with_value_support,
    reproject_hl_gauss_value_head,
)
from balatro_fsd.training.policy_math import update_adaptive_sub_ent_coef



from balatro_fsd.training.hardware import (
    _probe_cuda_microbatch,
    apply_auto_hw_profile,
    detect_hardware_profile,
    finalize_hardware_args,
    resolve_auto_hw_profile,
    resolve_runtime_microbatch,
)
from balatro_fsd.training.native_collector import (
    _STAKE_BUCKET_KEYS,
    NativePingPongRolloutState,
    NativeTokenRolloutState,
    _boss_impact_for_snapshot,
    _bootstrap_value,
    _empty_stake_bucket_totals,
    _stake_bucket_totals,
    _stake_cycle_telemetry,
    _teacher_step,
    collect_rollout_native,
    collect_rollout_native_pingpong,
    finalize_rollout_gae,
    load_config_file,
    load_hard_seeds,
    make_env,
    make_teacher,
    native_outcome_seed,
    parse_stake_mixture,
    rotate_hard_seeds,
)

CRITIC_HEAD_PREFIXES: tuple[str, ...] = (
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
    "critic_mlp.",
)
SUBSET_HEAD_PREFIXES: tuple[str, ...] = ("play_scorer.", "disc_scorer.")
MODULE_DIAG_GROUPS: tuple[str, ...] = (
    "encoder",
    "readout",
    "macro_head",
    "subset_head",
    "value_head",
)


def build_ppo_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    device: torch.device,
    skip_lr_mult: float = 1.0,
    skip_weight_decay: float | None = None,
    p_win_lr_mult: float = 1.0,
    base_weight_decay: float = 0.0,
) -> torch.optim.AdamW:
    """Create AdamW with optional physics-skip and p_win_calib_head LR/WD groups."""
    use_split = (
        abs(float(skip_lr_mult) - 1.0) > 1e-12
        or skip_weight_decay is not None
        or abs(float(p_win_lr_mult) - 1.0) > 1e-12
    )
    fused = device.type in ("mps", "cuda")
    if not use_split:
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(lr),
            weight_decay=float(base_weight_decay),
            fused=fused,
        )
    base_params: list[torch.nn.Parameter] = []
    skip_params: list[torch.nn.Parameter] = []
    pwin_params: list[torch.nn.Parameter] = []
    split_pwin = abs(float(p_win_lr_mult) - 1.0) > 1e-12
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if split_pwin and name.startswith("p_win_calib_head."):
            pwin_params.append(param)
        elif name.startswith(PHYSICS_SKIP_PARAM_PREFIXES):
            skip_params.append(param)
        else:
            base_params.append(param)
    groups: list[dict[str, Any]] = [
        {
            "params": base_params,
            "lr": float(lr),
            "weight_decay": float(base_weight_decay),
            "lr_mult": 1.0,
        }
    ]
    if skip_params:
        eff_skip_wd = (
            float(skip_weight_decay)
            if skip_weight_decay is not None
            else float(base_weight_decay)
        )
        groups.append(
            {
                "params": skip_params,
                "lr": float(lr) * float(skip_lr_mult),
                "weight_decay": eff_skip_wd,
                "lr_mult": float(skip_lr_mult),
            }
        )
    if pwin_params:
        groups.append(
            {
                "params": pwin_params,
                "lr": float(lr) * float(p_win_lr_mult),
                "weight_decay": 0.0,
                "lr_mult": float(p_win_lr_mult),
            }
        )
    return torch.optim.AdamW(groups, fused=fused)


def apply_warmstart_shrink_perturb(
    model: Any,
    *,
    alpha: float = 1.0,
    perturb_std: float = 0.0,
    seed: int = 0,
) -> dict[str, int]:
    """Opt-in generation-boundary Shrink-and-Perturb on transformer/policy/value linear weights.

    Protected (never modified): embedding layers, p_win_calib_head, all biases,
    LayerNorm weights, and scalar parameters. Defaults alpha=1.0, std=0.0 are an
    exact no-op (0-ULP). Noise is generated on CPU with a deterministic seed and
    moved to each parameter's device so MPS/CUDA/CPU are bit-compatible.
    """
    a = float(alpha)
    s = float(perturb_std)
    if not math.isfinite(a) or a < 0.0:
        raise ValueError(f"warmstart_shrink_alpha must be finite and >= 0, got {alpha}")
    if not math.isfinite(s) or s < 0.0:
        raise ValueError(f"warmstart_perturb_std must be finite and >= 0, got {perturb_std}")
    info = {
        "modified_weights": 0,
        "protected_weights": 0,
        "skipped_weights": 0,
    }
    if abs(a - 1.0) <= 0.0 and s <= 0.0:
        return info
    with torch.no_grad():
        for idx, (name, param) in enumerate(model.named_parameters()):
            if not param.is_floating_point():
                continue
            if name.startswith("p_win_calib_head.") or ("embed" in name.lower()):
                info["protected_weights"] += 1
                continue
            if param.ndim < 2 or not name.endswith(".weight"):
                info["skipped_weights"] += 1
                continue
            if a != 1.0:
                param.data.mul_(a)
            if s > 0.0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed) + idx)
                noise = torch.randn(
                    tuple(param.shape),
                    generator=gen,
                    dtype=torch.float32,
                    device="cpu",
                ).to(device=param.device, dtype=param.dtype)
                param.data.add_(noise, alpha=s)
            info["modified_weights"] += 1
    return info


def _classify_param_module(name: str) -> str:
    """Classify a parameter name into one of 5 lightweight diagnostic groups."""
    if name.startswith(CRITIC_PARAM_PREFIXES):
        return "value_head"
    if name.startswith(SUBSET_HEAD_PREFIXES):
        return "subset_head"
    if name.startswith(
        (
            "readout_queries",
            "readout_attn.",
            "readout_norm.",
            "readout_proj.",
            "context_fuse.",
            "norm.",
        )
    ):
        return "readout"
    if name.startswith(
        (
            "pointer_",
            "policy_head.",
            "blind_head.",
            "combat_head.",
            "shop_head.",
            "pack_head.",
            "action_net.",
        )
    ):
        return "macro_head"
    return "encoder"


def lr_warmup_factor(
    local_cycle: int, warmup_cycles: int, min_frac: float = 0.1
) -> float:
    """Linear LR warmup multiplier ramping `min_frac -> 1.0` over `warmup_cycles`."""
    wc = int(warmup_cycles)
    if wc <= 0 or int(local_cycle) >= wc - 1:
        return 1.0
    if wc == 1:
        return 1.0
    c = max(0, int(local_cycle))
    lo = float(min_frac)
    return lo + (1.0 - lo) * (float(c) / float(wc - 1))


def apply_subset_ent_floor_boost(
    current_coef: float,
    subset_entropy: float | None,
    *,
    floor: float,
    base_coef: float,
    max_coef: float,
    boost: float = 2.0,
) -> float:
    """Smooth bounded boost when batch subset entropy dips below `floor`."""
    cur = float(current_coef)
    if subset_entropy is None or float(floor) <= 0.0 or float(boost) <= 1.0:
        return min(float(max_coef), max(0.0, cur))
    ent_val = float(subset_entropy)
    if not math.isfinite(ent_val) or ent_val >= float(floor):
        return min(float(max_coef), max(0.0, cur))
    mult = 1.0 + 0.5 * (float(boost) - 1.0)
    boosted = max(cur, max(0.0, float(base_coef))) * mult
    return min(float(max_coef), max(0.0, boosted))


def update_ema_state_dict(
    ema_state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    decay: float,
    *,
    warmup_keys: set[str] | frozenset[str] | None = None,
    warmup_step: int | None = None,
) -> None:
    """In-place exponential moving average update of shadow eval weights.

    When ``warmup_keys`` and ``warmup_step`` are supplied, newly initialized
    parameters use the standard warmup ramp ``min(decay, (1 + step) / (10 + step))``
    to eliminate cold-start lag while preserving ``decay`` for pretrained weights.
    """
    d = float(decay)
    if d <= 0.0:
        return
    use_warmup = bool(warmup_keys) and warmup_step is not None
    d_warm = (
        min(d, (1.0 + float(warmup_step)) / (10.0 + float(warmup_step)))
        if use_warmup and warmup_step is not None
        else d
    )
    with torch.no_grad():
        for key, param in model.state_dict().items():
            ema_t = ema_state_dict.get(key)
            if ema_t is None:
                ema_state_dict[key] = param.detach().clone()
                continue
            src = param.detach()
            if src.device != ema_t.device:
                src = src.to(device=ema_t.device)
            if ema_t.is_floating_point():
                eff_d = d_warm if (use_warmup and warmup_keys and key in warmup_keys) else d
                ema_t.mul_(eff_d).add_(src, alpha=1.0 - eff_d)
            else:
                ema_t.copy_(src)


def reset_critic_head(model: Any) -> None:
    """Reinitialize only the public value head and privileged critic MLP.

    Shared encoder/trunk, 36-macro policy heads, and the play/discard subset scorers
    are left bit-identical.  The reset starts the critic near a small positive
    PureWin prior (``value_mean=0.0, value_std=1.0`` -> [0, 1] returns) so the
    initial value scale cannot shock the actor.
    """
    with torch.no_grad():
        if hasattr(model, "value_head") and isinstance(model.value_head, torch.nn.Linear):
            nn.init.normal_(model.value_head.weight, mean=0.0, std=0.01)
            if model.value_head.out_features > 1:
                nn.init.zeros_(model.value_head.bias)
            else:
                nn.init.constant_(model.value_head.bias, 0.15)
        critic = getattr(model, "critic_mlp", None)
        if critic is not None:
            base = getattr(critic, "base", None)
            if isinstance(base, torch.nn.Linear):
                base.weight.copy_(model.value_head.weight)
                base.bias.copy_(model.value_head.bias)
            residual = getattr(critic, "residual", None)
            if residual is not None:
                for i, layer in enumerate(residual):
                    if not isinstance(layer, torch.nn.Linear):
                        continue
                    if layer.out_features == 1:
                        nn.init.zeros_(layer.weight)
                        nn.init.zeros_(layer.bias)
                    else:
                        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                        bound = 1.0 / math.sqrt(max(1, layer.in_features))
                        nn.init.uniform_(layer.bias, -bound, bound)


def set_critic_only_trainable(model: Any, critic_only: bool) -> None:
    for name, p in model.named_parameters():
        if critic_only:
            p.requires_grad_(name.startswith(CRITIC_HEAD_PREFIXES))
        else:
            p.requires_grad_(True)


def set_cycle_trainable(
    model: Any,
    *,
    critic_only: bool,
    freeze_macro_trunk: bool = False,
) -> None:
    """Configure requires_grad for the current PPO cycle.

    With ``freeze_macro_trunk`` the encoder + 36-macro trunk (and aux heads) stay frozen
    for the entire run.  During critic burn-in only ``value_head.*`` / ``critic_mlp.*``
    train; afterwards ``play_scorer.*`` / ``disc_scorer.*`` are unfrozen as well.
    """
    if not freeze_macro_trunk:
        set_critic_only_trainable(model, critic_only)
        return
    allowed = (
        CRITIC_HEAD_PREFIXES
        if critic_only
        else SUBSET_HEAD_PREFIXES + CRITIC_HEAD_PREFIXES
    )
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(allowed))


from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    _score_and_select_active_subsets,
    _sparse_subset_log_prob_and_entropy,
    masked_row_teacher_kl,
)
from balatro_fsd.training.rollout_buffer import (
    slice_staged_batch,
    slice_staged_batch_contiguous,
    slice_staged_subsets,
)
from balatro_fsd.training.metrics import ValueBucketMetrics
from balatro_fsd.training.shared_ring import model_weight_hashes_from_shared


def _precompute_pointer_active_masks(
    actions_np: np.ndarray,
    card_active_np: np.ndarray | None,
    entity_slots_np: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute boolean entity/card active masks over the full rollout once per cycle."""
    from balatro_fsd.training.token_model import (
        POINTER_ACT_PICK_PACK_ITEM,
        POINTER_ACT_USE_CONSUMABLE,
    )

    atype = np.asarray(actions_np, dtype=np.int64).reshape(-1)
    ent_mask = np.isin(atype, POINTER_ENTITY_ACTION_TYPES)
    if card_active_np is not None and entity_slots_np is not None:
        slot = np.asarray(entity_slots_np, dtype=np.int64).reshape(-1)
        meta = np.full_like(slot, -1)
        c_mask = (slot >= 27) & (slot <= 30)
        p_mask = (slot >= 39) & (slot <= 43)
        meta[c_mask] = slot[c_mask] - 27
        meta[p_mask] = (slot[p_mask] - 39) + 4
        type_ok = (atype == POINTER_ACT_PICK_PACK_ITEM) | (
            atype == POINTER_ACT_USE_CONSUMABLE
        )
        row_ok = type_ok & (meta >= 0) & (slot < POINTER_ENTITY_SEQ_LEN)
        meta_s = np.clip(meta, 0, POINTER_NUM_CARD_ENTITIES - 1)
        ca = np.asarray(card_active_np)
        if ca.ndim == 2:
            active_flag = ca[np.arange(slot.shape[0]), meta_s] != 0
        else:
            active_flag = ca.reshape(-1) != 0
        card_mask = row_ok & active_flag
    else:
        card_mask = np.zeros(atype.shape[0], dtype=bool)
    return ent_mask, card_mask


def _fast_clip_grad_norm_(
    parameters: Any,
    max_norm: float,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Device-neutral L2 gradient clipping avoiding MPS sequential 166-kernel loop."""
    if device.type == "mps":
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            return torch.zeros((), dtype=torch.float32, device=device)
        flat = torch.cat([g.detach().float().reshape(-1) for g in grads], dim=0)
        total_norm = torch.linalg.vector_norm(flat, ord=2.0)
        clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
        coef_by_dtype: dict[torch.dtype, torch.Tensor] = {}
        for g in grads:
            c = coef_by_dtype.get(g.dtype)
            if c is None:
                c = clip_coef.to(dtype=g.dtype)
                coef_by_dtype[g.dtype] = c
            g.mul_(c)
        return total_norm
    return torch.nn.utils.clip_grad_norm_(parameters, float(max_norm), foreach=True)


def ppo_update(
    *,
    model: Any,
    optimizer: torch.optim.Optimizer,
    buffer: TokenRolloutBuffer,
    returns: np.ndarray,
    advantages: np.ndarray,
    beta: float,
    args: argparse.Namespace,
    device: torch.device,
    non_blocking_staging: bool = False,
    critic_only: bool = False,
    critic_warmup_updates_remaining: int = 0,
    amp_bf16: bool = False,
    staged: dict[str, Any] | None = None,
    shop_ent_mult_override: float | None = None,
    subset_ent_coef_override: float | None = None,
    ema_state_dict: dict[str, torch.Tensor] | None = None,
    ema_decay: float = 0.0,
    ema_warmup_keys: set[str] | frozenset[str] | None = None,
    ema_warmup_step: int = 0,
    has_teacher: bool = True,
    returns_t: torch.Tensor | None = None,
    old_log_probs_t: torch.Tensor | None = None,
    pre_p_win_probs: torch.Tensor | None = None,
    exit_dataset: ExitDistillationDataset | None = None,
    exit_beta: float = 0.0,
    exit_rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    n = buffer.size
    minibatch_size = int(args.minibatch_size)
    microbatch_size = int(getattr(args, "microbatch_size", None) or minibatch_size)
    if microbatch_size <= 0 or microbatch_size > minibatch_size:
        raise ValueError(
            f"microbatch_size must be in 1..minibatch_size, got {microbatch_size} "
            f"(minibatch_size={minibatch_size})"
        )
    # Gradient accumulation is mathematically exact for the separable sample-weighted
    # KL reduction. The non-separable phase-macro reduction is rejected to avoid silent
    # drift from the unaccumulated minibatch math.
    if (
        microbatch_size != minibatch_size
        and getattr(args, "phase_kl_mode", "sample") == "macro"
    ):
        raise ValueError(
            "--microbatch-size gradient accumulation requires --phase-kl-mode sample"
        )
    if returns_t is None:
        returns_t = torch.from_numpy(returns.astype(np.float32)).to(device)
    adv_t = torch.from_numpy(advantages.astype(np.float32)).to(device)
    if old_log_probs_t is None:
        old_log_probs_t = torch.from_numpy(buffer.log_probs[:n].astype(np.float32)).to(device)
    old_values_t = torch.from_numpy(buffer.values[:n].astype(np.float32)).to(device)
    compute_kl = bool(has_teacher) or (float(beta) != 0.0)
    teacher_logits_all = (
        (
            staged["teacher_logits"]
            if staged is not None and "teacher_logits" in staged
            else torch.from_numpy(buffer.teacher_logits[:n].astype(np.float32)).to(device)
        )
        if compute_kl and not bool(getattr(buffer, "pointer_mode", False))
        else None
    )
    teacher_type_log_probs_all = (
        (
            staged["teacher_type_log_probs"]
            if staged is not None and "teacher_type_log_probs" in staged
            else torch.from_numpy(buffer.teacher_type_log_probs[:n].astype(np.float32)).to(
                device
            )
        )
        if compute_kl and bool(getattr(buffer, "pointer_mode", False))
        else None
    )
    use_hl_gauss = getattr(model, "critic_mode", "scalar") == "hl_gauss"
    hl_targets_all = (
        hl_gauss_target_probs(
            returns_t,
            num_bins=int(getattr(model, "critic_num_bins", 51)),
            vmin=float(getattr(model, "critic_vmin", 0.0)),
            vmax=float(getattr(model, "critic_vmax", 1.0)),
            sigma_ratio=float(getattr(model, "critic_sigma_ratio", 0.75)),
        )
        if use_hl_gauss
        else None
    )
    use_priv = model_uses_privileged_inputs(model)

    use_subset = bool(
        getattr(args, "enable_subset_scorer", False)
        and getattr(model, "enable_subset_scorer", False)
    )
    if use_subset and not getattr(buffer, "enable_subset_scorer", False):
        raise RuntimeError("subset PPO update requires a subset-enabled rollout buffer")
    pointer_mode = bool(getattr(model, "policy_head_mode", "") == "pointer_v1")
    if pointer_mode:
        if not use_subset:
            raise RuntimeError(
                "pointer_v1 PPO update requires subset scorer support "
                "(--enable-subset-scorer)"
            )
        if not getattr(buffer, "pointer_mode", False):
            raise RuntimeError("pointer_v1 PPO update requires a pointer-enabled rollout buffer")
    ent_active_mask_all: np.ndarray | None = None
    card_active_mask_all: np.ndarray | None = None
    if pointer_mode:
        ent_active_mask_all, card_active_mask_all = _precompute_pointer_active_masks(
            buffer.actions[:n],
            buffer.card_active[:n],
            buffer.pointer_entity_slots[:n],
        )
    freeze_macro_trunk = bool(getattr(args, "freeze_macro_trunk", False))
    if freeze_macro_trunk and not use_subset:
        raise RuntimeError(
            "--freeze-macro-trunk requires --enable-subset-scorer (subset heads are the only actor parameters unfrozen after burn-in)"
        )
    kl_active = (
        (not critic_only) and (not freeze_macro_trunk) and (float(beta) > 0.0)
    )
    use_subset_kl = bool(
        kl_active
        and use_subset
        and getattr(buffer, "teacher_has_subset_kl", False)
        and getattr(buffer, "teacher_subset_log_probs", None) is not None
    )
    use_pointer_entity_kl = bool(
        kl_active
        and pointer_mode
        and getattr(buffer, "teacher_has_pointer_entity_kl", False)
        and getattr(buffer, "teacher_pointer_entity_log_probs", None) is not None
    )
    teacher_pointer_entity_log_probs_all = (
        (
            staged["teacher_pointer_entity_log_probs"]
            if staged is not None and "teacher_pointer_entity_log_probs" in staged
            else torch.from_numpy(
                np.ascontiguousarray(buffer.teacher_pointer_entity_log_probs[:n])
            ).to(device)
        )
        if use_pointer_entity_kl
        else None
    )
    policy_losses: list[float] = []
    value_losses: list[float] = []
    val_calib_losses: list[float] = []
    aux_surv_losses: list[float] = []
    p_win_losses: list[float] = []
    exit_ce_losses: list[float] = []
    exit_accs: list[float] = []
    exit_eff_betas: list[float] = []
    exit_active = bool(
        (not critic_only)
        and exit_dataset is not None
        and float(exit_beta) > 0.0
    )
    if exit_active and exit_rng is None:
        exit_rng = np.random.default_rng(38001)
    _exit_bs_raw = getattr(args, "exit_batch_size", None)
    exit_batch_size = int(256 if _exit_bs_raw is None else _exit_bs_raw)
    entropy_losses: list[float] = []
    macro_entropies: list[float] = []
    shop_ent_weighted_sum = 0.0
    shop_ent_weighted_cnt = 0.0
    pack_ent_weighted_sum = 0.0
    pack_ent_weighted_cnt = 0.0
    pointer_entropies: list[float] = []
    card_target_entropies: list[float] = []
    subset_entropies: list[float] = []
    teacher_kls_t1: list[float] = []
    teacher_kls_temp: list[float] = []
    teacher_kls_macro: list[float] = []
    approx_kls: list[float] = []
    clip_fractions: list[float] = []
    epoch_approx_kls: list[float] = []
    epochs_run = 0
    last_grad_norm = 0.0
    zero_s = torch.zeros((), dtype=torch.float32, device=device)
    trainable_named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    with torch.no_grad():
        w_before: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in trainable_named
        }
    last_mod_grad_sq: dict[str, float] = {}

    aux_surv_coef = float(getattr(args, "aux_survival_coef", 0.0) or 0.0)
    aux_surv_active = bool(
        (not critic_only)
        and aux_surv_coef > 0.0
        and getattr(model, "aux_survival_head", None) is not None
    )
    aux_surv_targets_t: torch.Tensor | None = None
    aux_surv_valid_t: torch.Tensor | None = None
    if aux_surv_active:
        n_envs_aux = int(getattr(args, "n_envs", 0) or 0)
        if n_envs_aux > 0 and n % n_envs_aux == 0:
            steps_aux = n // n_envs_aux
            t_np, v_np = compute_aux_survival_targets_2d(
                buffer.global_feats[:n].reshape(n_envs_aux, steps_aux, -1),
                buffer.dones[:n].reshape(n_envs_aux, steps_aux),
                buffer.rewards[:n].reshape(n_envs_aux, steps_aux),
            )
            aux_surv_targets_t = torch.from_numpy(
                t_np.reshape(n, 2)
            ).to(device=device, dtype=torch.float32)
            aux_surv_valid_t = torch.from_numpy(
                v_np.reshape(n, 2)
            ).to(device=device, dtype=torch.float32)
        else:
            aux_surv_active = False

    p_win_coef = float(getattr(args, "p_win_coef", 0.0) or 0.0)
    p_win_head_present = getattr(model, "p_win_calib_head", None) is not None
    p_win_active = bool(
        (not critic_only) and p_win_coef > 0.0 and p_win_head_present
    )
    use_mc_pwin_adv = bool(
        (not critic_only)
        and bool(getattr(args, "use_mc_pwin_advantage", False))
        and p_win_head_present
    )
    p_win_targets_t: torch.Tensor | None = None
    p_win_valid_t: torch.Tensor | None = None
    if p_win_active or use_mc_pwin_adv:
        n_envs_pw = int(getattr(args, "n_envs", 0) or 0)
        if n_envs_pw > 0 and n % n_envs_pw == 0:
            steps_pw = n // n_envs_pw
            pw_t_np, pw_v_np = compute_undiscounted_win_targets_2d(
                buffer.dones[:n].reshape(n_envs_pw, steps_pw),
                buffer.rewards[:n].reshape(n_envs_pw, steps_pw),
            )
            p_win_targets_t = torch.from_numpy(
                pw_t_np.reshape(n)
            ).to(device=device, dtype=torch.float32)
            p_win_valid_t = torch.from_numpy(
                pw_v_np.reshape(n)
            ).to(device=device, dtype=torch.float32)
        else:
            p_win_active = False
            use_mc_pwin_adv = False

    mc_adv_valid_t: torch.Tensor | None = None
    if use_mc_pwin_adv and p_win_targets_t is not None and p_win_valid_t is not None:
        if (
            pre_p_win_probs is not None
            and int(pre_p_win_probs.numel()) == int(n)
        ):
            p_win_probs_t = pre_p_win_probs.detach().to(
                device=device, dtype=torch.float32
            ).reshape(n)
        else:
            pw_parts: list[torch.Tensor] = []
            was_train_pw = bool(model.training)
            model.eval()
            bs_pw = max(1, int(getattr(args, "eval_batch_size", 4096) or 4096))
            try:
                with torch.inference_mode():
                    for s_pw in range(0, n, bs_pw):
                        e_pw = min(n, s_pw + bs_pw)
                        if staged is not None:
                            b_pw = slice_staged_batch_contiguous(staged, s_pw, e_pw)
                        else:
                            idx_pw = np.arange(s_pw, e_pw, dtype=np.int64)
                            b_pw = buffer.batch_tensors(
                                idx_pw,
                                device=device,
                                include_subsets=False,
                                include_pointer=False,
                                include_privileged=False,
                                include_action_mask=False,
                            )
                        fw_kw_pw: dict[str, Any] = {
                            "compute_pointer_entity": False,
                            "compute_aux_heads": False,
                        }
                        if bool(getattr(model, "use_physics_skip", False)):
                            fw_kw_pw["physics_summary"] = b_pw["physics_summary"]
                        out_pw = model(
                            b_pw["global"],
                            b_pw["groups"],
                            b_pw["cat_ids"],
                            b_pw["pad_mask"],
                            privileged=None,
                            **fw_kw_pw,
                        )
                        pw_parts.append(out_pw["p_win_prob"].detach().float().reshape(-1))
            finally:
                if was_train_pw:
                    model.train()
            p_win_probs_t = torch.cat(pw_parts, dim=0)
        mc_adv_valid_t = p_win_valid_t.float()
        # Phantom-free undiscounted MC advantage: strictly <= 0 on losing runs, 0 on tails.
        adv_t = (
            p_win_targets_t.float() - p_win_probs_t.detach().float().clamp(0.0, 1.0)
        ) * mc_adv_valid_t
    cur_ema_warmup_step = int(ema_warmup_step)
    critic_warmup_remaining = max(0, int(critic_warmup_updates_remaining))
    critic_warmup_frozen_now = False

    for _epoch in range(args.n_epochs):
        # Generate permutation on CPU to avoid a GPU->CPU sync per epoch.
        perm_cpu = torch.randperm(n)
        perm_np = perm_cpu.numpy()
        perm = perm_cpu.to(device=device)
        epoch_stat_rows: list[torch.Tensor] = []
        epoch_grad_norms: list[torch.Tensor] = []
        epoch_finite_flags: list[torch.Tensor] = []
        for start in range(0, n, minibatch_size):
            end = min(n, start + minibatch_size)
            mb_idx = perm[start:end]
            mb_count = int(mb_idx.numel())
            if mb_count <= 0:
                continue
            warmup_active = bool(
                (not critic_only) and critic_warmup_remaining > 0
            )
            mb_critic_only = bool(critic_only or warmup_active)
            if warmup_active:
                set_cycle_trainable(
                    model, critic_only=True, freeze_macro_trunk=freeze_macro_trunk
                )
                critic_warmup_frozen_now = True
            elif critic_warmup_frozen_now and not critic_only:
                set_cycle_trainable(
                    model, critic_only=False, freeze_macro_trunk=freeze_macro_trunk
                )
                critic_warmup_frozen_now = False
            # Advantage normalization is defined over the full logical minibatch so
            # splitting it into gradient-accumulation microbatches keeps the same math.
            adv_mb = adv_t[mb_idx]
            valid_mb: torch.Tensor | None = None
            if mc_adv_valid_t is not None:
                valid_mb = mc_adv_valid_t[mb_idx]
                valid_cnt = valid_mb.sum()
                rms = (
                    (adv_mb * adv_mb * valid_mb).sum() / valid_cnt.clamp(min=1.0)
                ).sqrt().clamp(min=1e-4)
                adv_mb = (adv_mb / rms) * valid_mb
            elif mb_count > 1:
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)

            optimizer.zero_grad(set_to_none=True)
            stat_sums: dict[str, torch.Tensor] = {}
            kl_temp_parts: list[torch.Tensor] = []
            phase_parts: list[torch.Tensor] = []
            logp_parts: list[torch.Tensor] = []
            old_lp_parts: list[torch.Tensor] = []
            mb_finite = torch.ones((), dtype=torch.bool, device=device)
            shop_kl_mult = float(getattr(args, "shop_kl_mult", 1.0))
            phase_kl_mode = getattr(args, "phase_kl_mode", "sample")

            for micro_start in range(0, mb_count, microbatch_size):
                micro_end = min(mb_count, micro_start + microbatch_size)
                micro_n = micro_end - micro_start
                micro_weight = float(micro_n) / float(mb_count)
                fix_trailing_mb = bool(
                    getattr(args, "fix_trailing_microbatch_weight", False)
                )
                grad_weight = (
                    float(micro_n) / float(minibatch_size)
                    if fix_trailing_mb
                    else micro_weight
                )
                sub_idx = mb_idx[micro_start:micro_end]
                idx_np = perm_np[start + micro_start : start + micro_end]
                if staged is not None:
                    batch = slice_staged_batch(staged, sub_idx)
                    actions = batch["actions"]
                    phase_idx_mb = batch["phase_idx"]
                else:
                    batch = buffer.batch_tensors(
                        idx_np,
                        device=device,
                        non_blocking=bool(non_blocking_staging),
                        include_subsets=False,
                        include_pointer=pointer_mode,
                        include_privileged=use_priv,
                    )
                    actions = torch.from_numpy(buffer.actions[idx_np]).long().to(
                        device, non_blocking=bool(non_blocking_staging)
                    )
                    phase_idx_mb = torch.from_numpy(buffer.phase_idx[idx_np]).long().to(
                        device
                    )
                priv = batch["privileged"] if use_priv else None
                if use_subset:
                    if staged is not None and "_subset_meta" in staged:
                        sub_act = slice_staged_subsets(
                            staged,
                            idx_np,
                            device=device,
                            include_teacher_subset=use_subset_kl,
                        )
                    else:
                        sub_act = buffer.active_subset_batch(
                            idx_np,
                            device=device,
                            non_blocking=bool(non_blocking_staging),
                            include_teacher_subset=use_subset_kl,
                        )
                else:
                    sub_act = None
                # Omit subset tensors from model(...) so SubsetScorerHead runs only on
                # active Play (3) / Discard (4) rows below.
                ent_active_idx: torch.Tensor | None = None
                model_forward_kwargs: dict[str, Any] = {"compute_aux_heads": aux_surv_active}
                if bool(getattr(model, "use_physics_skip", False)):
                    model_forward_kwargs["physics_summary"] = batch["physics_summary"]
                if pointer_mode:
                    assert ent_active_mask_all is not None and card_active_mask_all is not None
                    ent_active_idx = torch.from_numpy(
                        np.nonzero(ent_active_mask_all[idx_np])[0].astype(np.int64, copy=False)
                    ).to(device=device, dtype=torch.long)
                    card_active_idx = torch.from_numpy(
                        np.nonzero(card_active_mask_all[idx_np])[0].astype(np.int64, copy=False)
                    ).to(device=device, dtype=torch.long)
                    model_forward_kwargs.update(
                        {
                            "entity_mask": batch["entity_mask"],
                            "chosen_action_type": actions,
                            "chosen_entity_slot": batch["pointer_entity_slots"],
                            "target_hand_mask": batch["pointer_card_targets"],
                            "card_active": batch["card_active"],
                            "card_min": batch["card_min"],
                            "card_max": batch["card_max"],
                            "card_allowed": batch["card_allowed"],
                            "card_forced": batch["card_forced"],
                            "sparse_pointer_entity": True,
                            "pointer_entity_active_idx": ent_active_idx,
                            "card_active_idx": card_active_idx,
                        }
                    )
                subset_kl_samples: torch.Tensor | None = None
                use_amp = bool(amp_bf16) and device.type in ("mps", "cuda")
                if use_amp:
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        out = model(
                            batch["global"],
                            batch["groups"],
                            batch["cat_ids"],
                            batch["pad_mask"],
                            privileged=priv,
                            **model_forward_kwargs,
                        )
                        if use_subset:
                            assert sub_act is not None
                            if use_subset_kl:
                                subset_lp, subset_ent, subset_kl_samples = (
                                    _sparse_subset_log_prob_and_entropy(
                                        model=model,
                                        cls_out=out["features"],
                                        hand_out=out["hand_out"],
                                        hand_pad_mask=out["hand_pad_mask"],
                                        actions=actions,
                                        kl_temperature=float(args.kl_temp),
                                        return_kl=True,
                                        **sub_act,
                                    )
                                )
                            else:
                                subset_lp, subset_ent = _sparse_subset_log_prob_and_entropy(
                                    model=model,
                                    cls_out=out["features"],
                                    hand_out=out["hand_out"],
                                    hand_pad_mask=out["hand_pad_mask"],
                                    actions=actions,
                                    **sub_act,
                                )
                else:
                    out = model(
                        batch["global"],
                        batch["groups"],
                        batch["cat_ids"],
                        batch["pad_mask"],
                        privileged=priv,
                        **model_forward_kwargs,
                    )
                    if use_subset:
                        assert sub_act is not None
                        if use_subset_kl:
                            subset_lp, subset_ent, subset_kl_samples = (
                                _sparse_subset_log_prob_and_entropy(
                                    model=model,
                                    cls_out=out["features"],
                                    hand_out=out["hand_out"],
                                    hand_pad_mask=out["hand_pad_mask"],
                                    actions=actions,
                                    kl_temperature=float(args.kl_temp),
                                    return_kl=True,
                                    **sub_act,
                                )
                            )
                        else:
                            subset_lp, subset_ent = _sparse_subset_log_prob_and_entropy(
                                model=model,
                                cls_out=out["features"],
                                hand_out=out["hand_out"],
                                hand_pad_mask=out["hand_pad_mask"],
                                actions=actions,
                                **sub_act,
                            )
                # Keep every downstream loss/KL/advantage computation in fp32.
                logits = out["policy_logits"].float()
                if pointer_mode:
                    mask = batch["action_type_mask"]
                    log_probs, probs = masked_distribution(logits, mask)
                    type_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    ent_logits_in = out.get("pointer_entity_selected_logits")
                    if ent_logits_in is None:
                        ent_logits_in = out["pointer_entity_logits"]
                    ent_lp, ent_ent, _use_ent = pointer_entity_log_prob_and_entropy(
                        ent_logits_in,
                        batch["entity_mask"],
                        actions,
                        batch["pointer_entity_slots"],
                        active_idx=ent_active_idx,
                    )
                    card_lp = out.get("card_target_log_prob")
                    card_ent = out.get("card_target_entropy")
                    if card_lp is None or card_ent is None:
                        raise RuntimeError(
                            "pointer_v1 forward did not return card-target terms"
                        )
                    logp_macro = type_logp + ent_lp + card_lp.float()
                    pointer_ent_rows = ent_ent.float()
                    card_ent_rows = card_ent.float()
                else:
                    mask = batch["action_mask"]
                    log_probs, probs = masked_distribution(logits, mask)
                    logp_macro = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    pointer_ent_rows = logits.new_zeros(logits.shape[0])
                    card_ent_rows = logits.new_zeros(logits.shape[0])
                if use_subset:
                    logp_act = logp_macro + subset_lp
                    subset_entropy_loss = -subset_ent
                else:
                    logp_act = logp_macro
                    subset_ent = logits.new_zeros(())
                    subset_entropy_loss = logits.new_zeros(())
                old_lp = old_log_probs_t[sub_idx]
                ratio = torch.exp(logp_act - old_lp)

                adv = adv_mb[micro_start:micro_end]
                surr = torch.min(
                    adv * ratio,
                    adv * torch.clamp(
                        ratio, 1.0 - args.clip_range, 1.0 + args.clip_range
                    ),
                )
                if valid_mb is not None:
                    v_micro = valid_mb[micro_start:micro_end]
                    policy_loss = -(surr * v_micro).sum() / v_micro.sum().clamp(min=1.0)
                else:
                    policy_loss = -surr.mean()

                values = out["value"].float().reshape(-1)
                val_calib_coef = float(getattr(args, "val_calib_coef", 0.0) or 0.0)
                val_calib_loss = values.new_zeros(())
                if hl_targets_all is not None:
                    if (
                        "value_logits_priv" in out
                        and "value_logits_pub" in out
                    ):
                        log_probs_priv = F.log_softmax(
                            out["value_logits_priv"].float(), dim=-1
                        )
                        log_probs_pub = F.log_softmax(
                            out["value_logits_pub"].float(), dim=-1
                        )
                        vf_loss_priv = -(
                            hl_targets_all[sub_idx] * log_probs_priv
                        ).sum(dim=-1).mean()
                        vf_loss_pub = -(
                            hl_targets_all[sub_idx] * log_probs_pub
                        ).sum(dim=-1).mean()
                        value_loss = vf_loss_priv + vf_loss_pub
                        if val_calib_coef > 0.0:
                            ret_f = returns_t[sub_idx].float().reshape(-1)
                            val_calib_priv = F.smooth_l1_loss(
                                out["value_priv"].float().reshape(-1),
                                ret_f,
                                beta=0.5,
                            )
                            val_calib_pub = F.smooth_l1_loss(
                                out["value_pub"].float().reshape(-1),
                                ret_f,
                                beta=0.5,
                            )
                            val_calib_loss = val_calib_priv + val_calib_pub
                            value_loss = value_loss + val_calib_coef * val_calib_loss
                    else:
                        log_probs_v = F.log_softmax(out["value_logits"].float(), dim=-1)
                        value_loss = -(hl_targets_all[sub_idx] * log_probs_v).sum(dim=-1).mean()
                        if val_calib_coef > 0.0:
                            ret_f = returns_t[sub_idx].float().reshape(-1)
                            val_calib_loss = F.smooth_l1_loss(
                                values, ret_f, beta=0.5
                            )
                            value_loss = value_loss + val_calib_coef * val_calib_loss
                elif "value_priv" in out and "value_pub" in out:
                    value_loss = clipped_value_loss(
                        out["value_priv"].float().reshape(-1),
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    ) + clipped_value_loss(
                        out["value_pub"].float().reshape(-1),
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    )
                else:
                    value_loss = clipped_value_loss(
                        values,
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    )

                type_entropy = -(probs * log_probs).sum(dim=-1)
                if pointer_mode:
                    entropy_rows = type_entropy + pointer_ent_rows + card_ent_rows
                else:
                    entropy_rows = type_entropy
                include_pack_shop_ent = bool(
                    getattr(args, "include_pack_in_shop_ent", False)
                )
                if include_pack_shop_ent:
                    shop_mask_mb = (
                        (batch["global"][:, 3] > 0.5) | (batch["global"][:, 4] > 0.5)
                    ).to(dtype=type_entropy.dtype)
                else:
                    shop_mask_mb = (batch["global"][:, 3] > 0.5).to(
                        dtype=type_entropy.dtype
                    )
                shop_ent_sum_mb = (type_entropy.detach() * shop_mask_mb).sum()
                shop_ent_cnt_mb = shop_mask_mb.sum()
                pack_mask_mb = (batch["global"][:, 4] > 0.5).to(dtype=type_entropy.dtype)
                pack_ent_sum_mb = (type_entropy.detach() * pack_mask_mb).sum()
                pack_ent_cnt_mb = pack_mask_mb.sum()
                eff_shop_mult = (
                    float(shop_ent_mult_override)
                    if shop_ent_mult_override is not None
                    else float(args.shop_ent_mult)
                )
                ent_weights = entropy_phase_weights(
                    batch["global"],
                    shop_ent_mult=eff_shop_mult,
                    combat_ent_mult=args.combat_ent_mult,
                )
                entropy_loss = -(ent_weights * entropy_rows).mean()

                kl_needs_grad = (
                    (not mb_critic_only)
                    and (not freeze_macro_trunk)
                    and (float(beta) != 0.0)
                )
                if compute_kl:
                    kl_ctx = (
                        torch.enable_grad() if kl_needs_grad else torch.no_grad()
                    )
                    with kl_ctx:
                        if pointer_mode:
                            assert teacher_type_log_probs_all is not None
                            t_type_log_probs = teacher_type_log_probs_all[sub_idx]
                            kl_temp_samples = masked_type_teacher_kl(
                                logits, t_type_log_probs, mask, temperature=args.kl_temp
                            )
                            kl_t1_samples = (
                                kl_temp_samples
                                if float(args.kl_temp) == 1.0
                                else masked_type_teacher_kl(
                                    logits, t_type_log_probs, mask, temperature=1.0
                                )
                            )
                        else:
                            assert teacher_logits_all is not None
                            t_logits = teacher_logits_all[sub_idx]
                            kl_temp_samples = masked_teacher_kl(
                                logits, t_logits, mask, temperature=args.kl_temp
                            )
                            kl_t1_samples = (
                                kl_temp_samples
                                if float(args.kl_temp) == 1.0
                                else masked_teacher_kl(
                                    logits, t_logits, mask, temperature=1.0
                                )
                            )
                        if use_subset_kl and subset_kl_samples is not None:
                            kl_temp_samples = kl_temp_samples + subset_kl_samples
                            if float(args.kl_temp) == 1.0:
                                kl_t1_samples = kl_t1_samples + subset_kl_samples
                        if (
                            use_pointer_entity_kl
                            and teacher_pointer_entity_log_probs_all is not None
                        ):
                            row_idx_mb = torch.arange(logits.shape[0], device=device)
                            if ent_logits_in.dim() == 3:
                                ent_logits_sel = ent_logits_in[
                                    row_idx_mb, actions, :POINTER_ENTITY_SEQ_LEN
                                ]
                            else:
                                ent_logits_sel = ent_logits_in[:, :POINTER_ENTITY_SEQ_LEN]
                            em_mb = batch["entity_mask"]
                            if em_mb.ndim == 2:
                                row_ent_mask = em_mb[:, :POINTER_ENTITY_SEQ_LEN].to(
                                    dtype=torch.bool
                                )
                            else:
                                row_ent_mask = em_mb[
                                    row_idx_mb, actions, :POINTER_ENTITY_SEQ_LEN
                                ].to(dtype=torch.bool)
                            ent_active_mask = torch.zeros(
                                logits.shape[0], dtype=torch.bool, device=device
                            )
                            if ent_active_idx is not None and ent_active_idx.numel() > 0:
                                ent_active_mask.index_fill_(0, ent_active_idx, True)
                            effective_ent_mask = row_ent_mask & ent_active_mask.unsqueeze(-1)
                            ent_kl_samples = masked_row_teacher_kl(
                                ent_logits_sel,
                                teacher_pointer_entity_log_probs_all[sub_idx],
                                effective_ent_mask,
                                temperature=float(args.kl_temp),
                            )
                            kl_temp_samples = kl_temp_samples + ent_kl_samples
                            if float(args.kl_temp) == 1.0:
                                kl_t1_samples = kl_t1_samples + ent_kl_samples
                    kl_temp_macro = (
                        phase_macro_mean(kl_temp_samples, phase_idx_mb)
                        if phase_kl_mode == "macro"
                        else logits.new_zeros(())
                    )
                    if shop_kl_mult != 1.0:
                        w_shop = batch["global"][:, 3].to(kl_temp_samples.dtype)
                        kl_samples_weighted = kl_temp_samples * (
                            1.0 + (shop_kl_mult - 1.0) * w_shop
                        )
                        kl_temp_for_loss = (
                            phase_macro_mean(kl_samples_weighted, phase_idx_mb)
                            if phase_kl_mode == "macro"
                            else kl_samples_weighted.mean()
                        )
                    else:
                        kl_temp_for_loss = (
                            kl_temp_macro if phase_kl_mode == "macro" else kl_temp_samples.mean()
                        )
                    kl_temp = kl_temp_for_loss
                    kl_t1 = kl_t1_samples.mean()
                else:
                    kl_temp_samples = logits.new_zeros(logits.shape[0])
                    kl_t1_samples = kl_temp_samples
                    kl_temp_macro = logits.new_zeros(())
                    kl_temp = kl_temp_macro
                    kl_t1 = kl_temp_macro

                eff_sub_ent_coef = (
                    float(subset_ent_coef_override)
                    if subset_ent_coef_override is not None
                    else float(getattr(args, "subset_ent_coef", 0.002))
                )
                if mb_critic_only:
                    # Actor/encoder/subset are frozen during burn-in/warmup and only the
                    # PureWin critic objective contributes to the loss.
                    loss_raw = float(args.vf_coef) * value_loss
                elif freeze_macro_trunk:
                    # Encoder + 36-macro trunk are frozen: drop the macro entropy term
                    # (and macro KL term) so only subset policy loss, subset entropy,
                    # and the critic value loss update the trainable heads.
                    loss_raw = (
                        policy_loss
                        + float(args.vf_coef) * value_loss
                        + eff_sub_ent_coef * subset_entropy_loss
                    )
                else:
                    loss_raw = (
                        policy_loss
                        + float(args.vf_coef) * value_loss
                        + float(args.ent_coef) * entropy_loss
                        + float(beta) * kl_temp
                    )
                    if use_subset:
                        loss_raw = loss_raw + eff_sub_ent_coef * subset_entropy_loss
                aux_surv_loss = logits.new_zeros(())
                if (
                    aux_surv_active
                    and not mb_critic_only
                    and aux_surv_targets_t is not None
                    and aux_surv_valid_t is not None
                    and "aux_survival_logits" in out
                ):
                    aux_logits_f = out["aux_survival_logits"].float()
                    bce_raw = F.binary_cross_entropy_with_logits(
                        aux_logits_f,
                        aux_surv_targets_t[sub_idx],
                        reduction="none",
                    )
                    v_mask = aux_surv_valid_t[sub_idx]
                    aux_surv_loss = (bce_raw * v_mask).sum() / v_mask.sum().clamp(min=1.0)
                    loss_raw = loss_raw + aux_surv_coef * aux_surv_loss
                p_win_loss = logits.new_zeros(())
                if (
                    p_win_active
                    and not mb_critic_only
                    and p_win_targets_t is not None
                    and p_win_valid_t is not None
                    and "p_win_calib_logit" in out
                ):
                    pw_logits_f = out["p_win_calib_logit"].float().reshape(-1)
                    pw_bce = F.binary_cross_entropy_with_logits(
                        pw_logits_f,
                        p_win_targets_t[sub_idx],
                        reduction="none",
                    )
                    pw_mask = p_win_valid_t[sub_idx]
                    p_win_loss = (pw_bce * pw_mask).sum() / pw_mask.sum().clamp(min=1.0)
                    loss_raw = loss_raw + p_win_coef * p_win_loss
                # Track finiteness on device and raise at epoch sync to avoid per-microbatch stalls.
                mb_finite = mb_finite & torch.isfinite(loss_raw.detach())

                # Scale by microbatch share so the accumulated gradient equals the
                # mean loss gradient over the full logical minibatch.
                (loss_raw * grad_weight).backward()

                micro_stats: dict[str, torch.Tensor] = {
                    "policy": policy_loss.detach(),
                    "value": value_loss.detach(),
                    "val_calib": val_calib_loss.detach(),
                    "aux_surv": aux_surv_loss.detach(),
                    "p_win": p_win_loss.detach(),
                    "entropy": entropy_loss.detach(),
                    "kl_t1": kl_t1.detach(),
                    "kl_temp": kl_temp_samples.mean().detach(),
                    "macro_entropy": type_entropy.mean().detach(),
                    "shop_ent_sum": shop_ent_sum_mb.detach(),
                    "shop_ent_cnt": shop_ent_cnt_mb.detach(),
                    "pack_ent_sum": pack_ent_sum_mb.detach(),
                    "pack_ent_cnt": pack_ent_cnt_mb.detach(),
                }
                if use_subset:
                    micro_stats["subset"] = subset_ent.detach()
                if pointer_mode:
                    micro_stats["pointer_entropy"] = pointer_ent_rows.mean().detach()
                    micro_stats["card_target_entropy"] = card_ent_rows.mean().detach()
                _raw_sum_stat_keys = (
                    "shop_ent_sum",
                    "shop_ent_cnt",
                    "pack_ent_sum",
                    "pack_ent_cnt",
                )
                for stat_key, stat_val in micro_stats.items():
                    scaled = (
                        stat_val
                        if (fix_trailing_mb and stat_key in _raw_sum_stat_keys)
                        else stat_val * micro_weight
                    )
                    stat_sums[stat_key] = (
                        scaled if stat_key not in stat_sums else stat_sums[stat_key] + scaled
                    )
                kl_temp_parts.append(kl_temp_samples.detach())
                phase_parts.append(phase_idx_mb)
                logp_parts.append(logp_act.detach())
                old_lp_parts.append(old_lp.detach())

            if (
                exit_active
                and not critic_only
                and critic_warmup_remaining <= 0
                and end >= n
                and exit_dataset is not None
                and exit_rng is not None
            ):
                exit_batch = exit_dataset.sample_batch(
                    exit_batch_size, device=device, rng=exit_rng, model=model
                )
                exit_ce_t, exit_acc_t = compute_exit_ce_loss_and_acc(
                    model,
                    exit_batch,
                    device=device,
                    loss_mode=str(getattr(args, "exit_loss_mode", "hard_ce") or "hard_ce"),
                    gise_tau=float(getattr(args, "gise_tau", 0.15)),
                    gise_hard_anchor_coef=float(
                        getattr(args, "gise_hard_anchor_coef", 0.25)
                        if getattr(args, "gise_hard_anchor_coef", None) is not None
                        else 0.25
                    ),
                    gise_se_weight=bool(getattr(args, "gise_se_weight", False)),
                    pwin_tie_score_ratio=bool(
                        getattr(args, "pwin_tie_score_ratio", False)
                    ),
                    pwin_tie_eps=float(getattr(args, "pwin_tie_eps", 1.0e-4)),
                    pwin_tie_se_mult=float(
                        getattr(args, "pwin_tie_se_mult", 1.0)
                    ),
                    pwin_tie_metric=str(
                        getattr(args, "pwin_tie_metric", "score_ratio")
                    ),
                    pwin_tie_clear_rate_min_delta=float(
                        getattr(args, "pwin_tie_clear_rate_min_delta", 0.0625)
                    ),
                    score_ratio_min_delta=float(
                        getattr(args, "score_ratio_min_delta", 0.02)
                    ),
                    score_ratio_tie_tau=(
                        None
                        if getattr(args, "score_ratio_tie_tau", None) is None
                        else float(args.score_ratio_tie_tau)
                    ),
                )
                mb_finite = mb_finite & torch.isfinite(exit_ce_t.detach())
                exit_acc_val = float(exit_acc_t.detach().item())
                eff_exit_beta = float(exit_beta)
                (eff_exit_beta * exit_ce_t).backward()
                exit_ce_losses.append(float(exit_ce_t.detach().item()))
                exit_accs.append(exit_acc_val)
                exit_eff_betas.append(eff_exit_beta)

            grad_norm_t = _fast_clip_grad_norm_(
                model.parameters(), args.max_grad_norm, device=device
            ).detach()
            if end >= n:
                with torch.no_grad():
                    g_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
                    for p_name, p in trainable_named:
                        if p.grad is not None:
                            grp = _classify_param_module(p_name)
                            gv = p.grad.detach().float()
                            g_sq[grp] += float(torch.sum(gv * gv).item())
                    last_mod_grad_sq = g_sq
            optimizer.step()
            if warmup_active:
                critic_warmup_remaining -= 1
                if critic_warmup_remaining <= 0:
                    if critic_warmup_frozen_now and not critic_only:
                        set_cycle_trainable(
                            model,
                            critic_only=False,
                            freeze_macro_trunk=freeze_macro_trunk,
                        )
                        critic_warmup_frozen_now = False
            if ema_state_dict is not None and float(ema_decay) > 0.0:
                update_ema_state_dict(
                    ema_state_dict,
                    model,
                    float(ema_decay),
                    warmup_keys=ema_warmup_keys,
                    warmup_step=cur_ema_warmup_step,
                )
                cur_ema_warmup_step += 1

            kl_temp_all = (
                kl_temp_parts[0] if len(kl_temp_parts) == 1 else torch.cat(kl_temp_parts)
            )
            phase_all = phase_parts[0] if len(phase_parts) == 1 else torch.cat(phase_parts)
            kl_temp_macro_all = (
                phase_macro_mean(kl_temp_all, phase_all)
                if compute_kl
                else zero_s
            )
            logp_all = logp_parts[0] if len(logp_parts) == 1 else torch.cat(logp_parts)
            old_lp_all = old_lp_parts[0] if len(old_lp_parts) == 1 else torch.cat(old_lp_parts)
            with torch.no_grad():
                log_ratio = logp_all - old_lp_all
                ratio_m1 = torch.exp(log_ratio) - 1.0
                approx_kl = (ratio_m1 - log_ratio).mean()
                clip_frac = (ratio_m1.abs() > args.clip_range).float().mean()
            row_t = torch.stack(
                [
                    stat_sums.get("policy", zero_s).float(),
                    stat_sums.get("value", zero_s).float(),
                    stat_sums.get("entropy", zero_s).float(),
                    stat_sums.get("macro_entropy", zero_s).float(),
                    stat_sums.get("pointer_entropy", zero_s).float(),
                    stat_sums.get("card_target_entropy", zero_s).float(),
                    stat_sums.get("subset", zero_s).float(),
                    stat_sums.get("kl_t1", zero_s).float(),
                    stat_sums.get("kl_temp", zero_s).float(),
                    kl_temp_macro_all.float(),
                    approx_kl.float(),
                    clip_frac.float(),
                    stat_sums.get("shop_ent_sum", zero_s).float(),
                    stat_sums.get("shop_ent_cnt", zero_s).float(),
                    stat_sums.get("pack_ent_sum", zero_s).float(),
                    stat_sums.get("pack_ent_cnt", zero_s).float(),
                    stat_sums.get("val_calib", zero_s).float(),
                    stat_sums.get("aux_surv", zero_s).float(),
                    stat_sums.get("p_win", zero_s).float(),
                ]
            )
            epoch_stat_rows.append(row_t)
            epoch_grad_norms.append(grad_norm_t.float())
            epoch_finite_flags.append(mb_finite)

        # Single device->host sync per epoch (stats + grad norms + finite flag together).
        if epoch_stat_rows:
            epoch_stats_t = torch.stack(epoch_stat_rows, dim=0)
            epoch_gnorms_t = torch.stack(epoch_grad_norms, dim=0).unsqueeze(1)
            epoch_fin_t = torch.stack(epoch_finite_flags, dim=0).float().unsqueeze(1)
            packed_np = (
                torch.cat([epoch_stats_t, epoch_gnorms_t, epoch_fin_t], dim=1)
                .cpu()
                .numpy()
            )
            stats_np = packed_np[:, :-2]
            gnorms_np = packed_np[:, -2]
            finite_ok = bool((packed_np[:, -1] > 0.5).all())
            if not finite_ok:
                raise RuntimeError("Non-finite PPO loss detected in epoch")
            last_grad_norm = float(gnorms_np[-1])
            for r in stats_np:
                policy_losses.append(float(r[0]))
                value_losses.append(float(r[1]))
                entropy_losses.append(float(r[2]))
                macro_entropies.append(float(r[3]))
                if pointer_mode:
                    pointer_entropies.append(float(r[4]))
                    card_target_entropies.append(float(r[5]))
                if use_subset:
                    subset_entropies.append(float(r[6]))
                teacher_kls_t1.append(float(r[7]))
                teacher_kls_temp.append(float(r[8]))
                teacher_kls_macro.append(float(r[9]))
                approx_kls.append(float(r[10]))
                clip_fractions.append(float(r[11]))
                if float(r[13]) > 0.0:
                    shop_ent_weighted_sum += float(r[12])
                    shop_ent_weighted_cnt += float(r[13])
                if float(r[15]) > 0.0:
                    pack_ent_weighted_sum += float(r[14])
                    pack_ent_weighted_cnt += float(r[15])
                val_calib_losses.append(float(r[16]))
                aux_surv_losses.append(float(r[17]))
                p_win_losses.append(float(r[18]))
            epoch_approx = [float(r[10]) for r in stats_np]
        else:
            epoch_approx = []

        epochs_run += 1
        if epoch_approx:
            epoch_approx_mean = float(np.mean(epoch_approx))
            epoch_approx_kls.append(epoch_approx_mean)
            if args.target_kl is not None and epoch_approx_mean > 1.5 * args.target_kl:
                break

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 6) if xs else 0.0

    module_grad_norms: dict[str, float] = {
        g: round(math.sqrt(max(0.0, float(last_mod_grad_sq.get(g, 0.0)))), 6)
        for g in MODULE_DIAG_GROUPS
    }
    module_update_ratios: dict[str, float] = {}
    with torch.no_grad():
        diff_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
        base_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
        has_grp: dict[str, bool] = {g: False for g in MODULE_DIAG_GROUPS}
        for p_name, p in trainable_named:
            grp = _classify_param_module(p_name)
            has_grp[grp] = True
            wb = w_before[p_name]
            dw = p.detach().float() - wb.float()
            wf = wb.float()
            diff_sq[grp] += float(torch.sum(dw * dw).item())
            base_sq[grp] += float(torch.sum(wf * wf).item())
        for g in MODULE_DIAG_GROUPS:
            if has_grp[g]:
                ratio = math.sqrt(max(0.0, diff_sq[g])) / (
                    math.sqrt(max(0.0, base_sq[g])) + 1e-12
                )
                module_update_ratios[g] = float(f"{ratio:.6e}")
    del w_before

    if critic_warmup_frozen_now and not critic_only:
        set_cycle_trainable(
            model, critic_only=False, freeze_macro_trunk=freeze_macro_trunk
        )
        critic_warmup_frozen_now = False
    result = {
        "epochs_run": epochs_run,
        "critic_warmup_updates_remaining": int(critic_warmup_remaining),
        "policy_loss": _mean(policy_losses),
        "value_loss": _mean(value_losses),
        "val_calib_loss": _mean(val_calib_losses),
        "aux_survival_loss": _mean(aux_surv_losses),
        "p_win_loss": _mean(p_win_losses),
        "exit_ce": _mean(exit_ce_losses) if exit_ce_losses else 0.0,
        "exit_acc": _mean(exit_accs) if exit_accs else 0.0,
        "exit_beta": _mean(exit_eff_betas) if exit_eff_betas else 0.0,
        "entropy_loss": _mean(entropy_losses),
        "macro_entropy": _mean(macro_entropies),
        "shop_entropy": (
            round(shop_ent_weighted_sum / shop_ent_weighted_cnt, 6)
            if shop_ent_weighted_cnt > 0.0
            else None
        ),
        "pack_entropy": (
            round(pack_ent_weighted_sum / pack_ent_weighted_cnt, 6)
            if pack_ent_weighted_cnt > 0.0
            else None
        ),
        "module_grad_norms": module_grad_norms,
        "module_update_ratios": module_update_ratios,
        "teacher_kl_t1": _mean(teacher_kls_t1),
        "teacher_kl_temp": _mean(teacher_kls_temp),
        "teacher_kl_macro": _mean(teacher_kls_macro),
        "approx_kl": _mean(approx_kls),
        "epoch_approx_kl": [round(v, 6) for v in epoch_approx_kls],
        "clip_fraction": _mean(clip_fractions),
        "subset_entropy": _mean(subset_entropies),
        "subset_entropy_loss": round(-_mean(subset_entropies), 6),
        "grad_norm": round(float(last_grad_norm), 6),
        "freeze_macro_trunk": freeze_macro_trunk,
        "macro_entropy_in_loss": not bool(freeze_macro_trunk),
        "kl_scope": "macro_only",
        "ema_warmup_step": int(cur_ema_warmup_step),
    }
    if pointer_mode:
        result["type_entropy"] = _mean(macro_entropies)
        result["pointer_entropy"] = _mean(pointer_entropies)
        result["card_target_entropy"] = _mean(card_target_entropies)
    return result


def eval_pre_and_staleness(
    model: Any,
    buffer: TokenRolloutBuffer,
    targets_norm: np.ndarray,
    *,
    value_std: float,
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int = 8192,
    eval_temp: float = 1.5,
    amp_bf16: bool = False,
    staged: dict[str, Any] | None = None,
    has_teacher: bool = True,
    returns_t: torch.Tensor | None = None,
    old_log_probs_t: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fused single-pass pre-eval (`metrics_pre`) + sparse staleness KL."""
    n = int(buffer.size)
    if n <= 0:
        empty_metrics = PhaseMetrics().metrics(value_std=value_std)
        empty_metrics["value_buckets"] = ValueBucketMetrics().metrics(
            value_std=value_std, min_cell_count=50
        )
        return empty_metrics, {
            "staleness_kl": 0.0,
            "staleness_max_abs_logp_diff": 0.0,
            "staleness_clip_fraction": 0.0,
            "staleness_rows": 0,
        }
    use_subset = bool(
        getattr(args, "enable_subset_scorer", False)
        and getattr(model, "enable_subset_scorer", False)
    )
    use_priv = model_uses_privileged_inputs(model)
    pointer_mode = bool(
        getattr(buffer, "pointer_mode", False)
        or getattr(model, "policy_head_mode", "") == "pointer_v1"
    )
    ent_active_mask_all: np.ndarray | None = None
    card_active_mask_all: np.ndarray | None = None
    if pointer_mode:
        ent_active_mask_all, card_active_mask_all = _precompute_pointer_active_masks(
            buffer.actions[:n],
            buffer.card_active[:n],
            buffer.pointer_entity_slots[:n],
        )
    metrics = PhaseMetrics()
    use_dual_priv_eval = bool(
        getattr(model, "use_dual_privileged_critic", False) and use_priv
    )
    collect_pwin_eval = getattr(model, "p_win_calib_head", None) is not None
    pwin_parts: list[torch.Tensor] = []
    stacked_pub_parts: list[torch.Tensor] = []
    buckets = ValueBucketMetrics()
    logp_parts: list[torch.Tensor] = []
    old_parts: list[torch.Tensor] = []
    stacked_parts: list[torch.Tensor] = []
    was_training = bool(model.training)
    model.eval()
    bs = max(1, int(batch_size))
    try:
        with torch.inference_mode():
            for start in range(0, n, bs):
                end = min(n, start + bs)
                idx = np.arange(start, end, dtype=np.int64)
                if staged is not None:
                    batch = slice_staged_batch_contiguous(staged, start, end)
                    actions = batch["actions"]
                else:
                    batch = buffer.batch_tensors(
                        idx,
                        device=device,
                        include_subsets=False,
                        include_pointer=pointer_mode,
                        include_privileged=use_priv,
                        include_action_mask=not pointer_mode,
                    )
                    actions = torch.from_numpy(buffer.actions[idx]).long().to(device)
                priv = batch["privileged"] if use_priv else None
                model_forward_kwargs: dict[str, Any] = {"compute_aux_heads": False}
                if bool(getattr(model, "use_physics_skip", False)):
                    model_forward_kwargs["physics_summary"] = batch["physics_summary"]
                if pointer_mode:
                    assert ent_active_mask_all is not None and card_active_mask_all is not None
                    ent_active_idx = torch.from_numpy(
                        np.nonzero(ent_active_mask_all[idx])[0].astype(np.int64, copy=False)
                    ).to(device=device, dtype=torch.long)
                    card_active_idx = torch.from_numpy(
                        np.nonzero(card_active_mask_all[idx])[0].astype(np.int64, copy=False)
                    ).to(device=device, dtype=torch.long)
                    model_forward_kwargs.update(
                        {
                            "entity_mask": batch["entity_mask"],
                            "chosen_action_type": actions,
                            "chosen_entity_slot": batch["pointer_entity_slots"],
                            "target_hand_mask": batch["pointer_card_targets"],
                            "card_active": batch["card_active"],
                            "card_min": batch["card_min"],
                            "card_max": batch["card_max"],
                            "card_allowed": batch["card_allowed"],
                            "card_forced": batch["card_forced"],
                            "sparse_pointer_entity": True,
                            "pointer_entity_active_idx": ent_active_idx,
                            "card_active_idx": card_active_idx,
                        }
                    )
                if use_subset:
                    if staged is not None and "_subset_meta" in staged:
                        sub_act = slice_staged_subsets(
                            staged, idx, device=device
                        )
                    else:
                        sub_act = buffer.active_subset_batch(idx, device=device)
                else:
                    sub_act = None
                use_amp = bool(amp_bf16) and device.type in ("mps", "cuda")
                if use_amp:
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        out = model(
                            batch["global"],
                            batch["groups"],
                            batch["cat_ids"],
                            batch["pad_mask"],
                            privileged=priv,
                            **model_forward_kwargs,
                        )
                        if use_subset:
                            assert sub_act is not None
                            subset_lp, _sub_ent = _sparse_subset_log_prob_and_entropy(
                                model=model,
                                cls_out=out["features"],
                                hand_out=out["hand_out"],
                                hand_pad_mask=out["hand_pad_mask"],
                                actions=actions,
                                need_entropy=False,
                                **sub_act,
                            )
                else:
                    out = model(
                        batch["global"],
                        batch["groups"],
                        batch["cat_ids"],
                        batch["pad_mask"],
                        privileged=priv,
                        **model_forward_kwargs,
                    )
                    if use_subset:
                        assert sub_act is not None
                        subset_lp, _sub_ent = _sparse_subset_log_prob_and_entropy(
                            model=model,
                            cls_out=out["features"],
                            hand_out=out["hand_out"],
                            hand_pad_mask=out["hand_pad_mask"],
                            actions=actions,
                            need_entropy=False,
                            **sub_act,
                        )
                student_logits = out["policy_logits"]
                logits_f = student_logits.float()
                if pointer_mode:
                    action_mask = batch["action_type_mask"]
                    log_probs, probs = masked_distribution(logits_f, action_mask)
                    assert probs is not None
                    type_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    ent_logits_in = out.get("pointer_entity_selected_logits")
                    if ent_logits_in is None:
                        ent_logits_in = out["pointer_entity_logits"]
                    ent_lp, _ent_ent, _use_ent = pointer_entity_log_prob_and_entropy(
                        ent_logits_in,
                        batch["entity_mask"],
                        actions,
                        batch["pointer_entity_slots"],
                        active_idx=ent_active_idx,
                    )
                    card_lp = out.get("card_target_log_prob")
                    if card_lp is None:
                        raise RuntimeError(
                            "pointer_v1 forward did not return card-target terms"
                        )
                    logp_macro = type_logp + ent_lp + card_lp.float()
                    s_ent = -(probs * log_probs).sum(dim=-1)
                    if has_teacher:
                        teacher_log_probs = (
                            batch["teacher_type_log_probs"]
                            if staged is not None and "teacher_type_log_probs" in batch
                            else torch.from_numpy(buffer.teacher_type_log_probs[idx]).to(
                                device
                            )
                        )
                        kl1 = masked_type_teacher_kl(
                            logits_f,
                            teacher_log_probs,
                            action_mask,
                            temperature=1.0,
                        )
                        kl15 = masked_type_teacher_kl(
                            logits_f,
                            teacher_log_probs,
                            action_mask,
                            temperature=eval_temp,
                        )
                        t_logp = F.log_softmax(
                            teacher_log_probs.float().masked_fill(~action_mask, -1e9),
                            dim=-1,
                        )
                        t_ent = -(t_logp.exp() * t_logp).sum(dim=-1)
                        s_argmax = logits_f.masked_fill(~action_mask, -1e9).argmax(
                            dim=-1
                        )
                        t_argmax = teacher_log_probs.masked_fill(
                            ~action_mask, -1e9
                        ).argmax(dim=-1)
                        top1 = (s_argmax == t_argmax).float()
                    else:
                        z = logits_f.new_zeros(logits_f.shape[0])
                        kl1 = z
                        kl15 = z
                        t_ent = z
                        top1 = z
                else:
                    action_mask = batch["action_mask"]
                    log_probs, probs = masked_distribution(logits_f, action_mask)
                    assert probs is not None
                    logp_macro = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    s_ent = -(probs * log_probs).sum(dim=-1)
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
                            logits_f,
                            teacher_logits,
                            action_mask,
                            temperature=eval_temp,
                        )
                        t_ent = masked_entropy(teacher_logits, action_mask)
                        s_argmax = logits_f.masked_fill(~action_mask, -1e9).argmax(
                            dim=-1
                        )
                        t_argmax = teacher_logits.masked_fill(
                            ~action_mask, -1e9
                        ).argmax(dim=-1)
                        top1 = (s_argmax == t_argmax).float()
                    else:
                        z = logits_f.new_zeros(logits_f.shape[0])
                        kl1 = z
                        kl15 = z
                        t_ent = z
                        top1 = z
                logp_act = logp_macro + subset_lp if use_subset else logp_macro
                old = (
                    old_log_probs_t[start:end]
                    if old_log_probs_t is not None
                    else torch.from_numpy(buffer.log_probs[idx].astype(np.float32)).to(
                        device
                    )
                )
                logp_parts.append(logp_act.detach().float())
                old_parts.append(old.detach().float())

                values = out["value"].reshape(-1)
                target_t = (
                    returns_t[start:end]
                    if returns_t is not None
                    else torch.from_numpy(
                        np.asarray(targets_norm[idx], dtype=np.float32)
                    ).to(device)
                )
                stacked_parts.append(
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
                    ).detach()
                )
                if use_dual_priv_eval and "value_pub" in out:
                    stacked_pub_parts.append(
                        out["value_pub"].reshape(-1).detach().float()
                    )
                if collect_pwin_eval and "p_win_prob" in out:
                    pwin_parts.append(
                        out["p_win_prob"].reshape(-1).detach().float()
                    )
    finally:
        if was_training:
            model.train()
    stacked_all = torch.cat(stacked_parts, dim=0).cpu().numpy()
    metrics.update_batch(
        buffer.phase_idx[:n],
        kl1=stacked_all[:, 0],
        kl15=stacked_all[:, 1],
        top1=stacked_all[:, 2],
        teacher_ent=stacked_all[:, 4],
        student_ent=stacked_all[:, 3],
        target_value=stacked_all[:, 6],
        pred_value=stacked_all[:, 5],
        actions=buffer.actions[:n],
    )
    buckets.update_batch(
        buffer.ante[:n],
        buffer.dollars[:n],
        target_value=stacked_all[:, 6],
        pred_value=stacked_all[:, 5],
    )
    logp_all = torch.cat(logp_parts)
    old_all = torch.cat(old_parts)
    log_ratio = logp_all - old_all
    clip_range = float(getattr(args, "clip_range", 0.2))
    staleness_stacked = torch.stack(
        [
            ((torch.exp(log_ratio) - 1.0) - log_ratio).mean().float(),
            log_ratio.abs().max().float(),
            (torch.abs(torch.exp(log_ratio) - 1.0) > clip_range).float().mean(),
        ]
    ).cpu()
    result = metrics.metrics(value_std=value_std)
    result["value_buckets"] = buckets.metrics(value_std=value_std, min_cell_count=50)
    if use_dual_priv_eval and stacked_pub_parts:
        pred_priv_np = stacked_all[:, 5]
        pred_pub_np = torch.cat(stacked_pub_parts, dim=0).cpu().numpy()
        target_np = stacked_all[:, 6]
        ph_np = buffer.phase_idx[:n]

        def _ev_masked(mask: np.ndarray, pred: np.ndarray) -> float | None:
            if not np.any(mask):
                return None
            y = target_np[mask].astype(np.float64)
            p = pred[mask].astype(np.float64)
            var_y = float(np.var(y))
            if var_y <= 1e-12:
                return None
            return float(1.0 - float(np.var(y - p)) / var_y)

        blind_mask = ph_np == 1
        shop_mask = (ph_np == 3) | (ph_np == 4)
        result["pre_ev_blind_priv"] = _ev_masked(blind_mask, pred_priv_np)
        result["pre_ev_shop_priv"] = _ev_masked(shop_mask, pred_priv_np)
        result["pre_ev_blind_pub"] = _ev_masked(blind_mask, pred_pub_np)
        result["pre_ev_shop_pub"] = _ev_masked(shop_mask, pred_pub_np)
    if collect_pwin_eval and pwin_parts:
        result["pre_p_win_probs"] = torch.cat(pwin_parts, dim=0)
    staleness = {
        "staleness_kl": float(staleness_stacked[0].item()),
        "staleness_max_abs_logp_diff": float(staleness_stacked[1].item()),
        "staleness_clip_fraction": float(staleness_stacked[2].item()),
        "staleness_rows": int(n),
    }
    return result, staleness


def compute_policy_staleness_kl(
    model: Any,
    buffer: TokenRolloutBuffer,
    *,
    device: torch.device,
    args: argparse.Namespace,
    batch_size: int = 4096,
    amp_bf16: bool = False,
) -> dict[str, float]:
    """Measure KL(current theta_t || behavior theta_{t-1}) before epoch 1.

    ``buffer.log_probs`` is the producer-recorded behavior log-probability and is never
    recomputed.  Only the current policy logprob is evaluated here (no_grad).
    """
    n = int(buffer.size)
    if n <= 0:
        return {
            "staleness_kl": 0.0,
            "staleness_max_abs_logp_diff": 0.0,
            "staleness_clip_fraction": 0.0,
            "staleness_rows": 0,
        }
    use_subset = bool(
        getattr(args, "enable_subset_scorer", False)
        and getattr(model, "enable_subset_scorer", False)
    )
    pointer_mode = bool(getattr(model, "policy_head_mode", "") == "pointer_v1")
    was_training = bool(model.training)
    model.eval()
    logp_parts: list[torch.Tensor] = []
    old_parts: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    try:
        with torch.no_grad():
            for start in range(0, n, bs):
                end = min(n, start + bs)
                idx = np.arange(start, end, dtype=np.int64)
                batch = buffer.batch_tensors(idx, device=device)
                priv = (
                    batch["privileged"]
                    if model_uses_privileged_inputs(model)
                    else None
                )
                subset_model_kwargs: dict[str, Any] = {}
                if use_subset:
                    subset_model_kwargs = {
                        "play_masks": batch["subset_masks"],
                        "play_feats": batch["subset_feats"],
                        "play_counts": batch["subset_counts"],
                        "disc_masks": batch["subset_masks"],
                        "disc_feats": batch["subset_feats"],
                        "disc_counts": batch["subset_counts"],
                    }
                actions = torch.from_numpy(buffer.actions[idx]).long().to(device)
                model_forward_kwargs: dict[str, Any] = dict(subset_model_kwargs)
                if bool(getattr(model, "use_physics_skip", False)):
                    model_forward_kwargs["physics_summary"] = batch["physics_summary"]
                if pointer_mode:
                    model_forward_kwargs.update(
                        {
                            "entity_mask": batch["entity_mask"],
                            "chosen_action_type": actions,
                            "chosen_entity_slot": batch["pointer_entity_slots"],
                            "target_hand_mask": batch["pointer_card_targets"],
                            "card_active": batch["card_active"],
                            "card_min": batch["card_min"],
                            "card_max": batch["card_max"],
                            "card_allowed": batch["card_allowed"],
                            "card_forced": batch["card_forced"],
                        }
                    )
                use_amp = bool(amp_bf16) and device.type in ("mps", "cuda")
                if use_amp:
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16
                    ):
                        out = model(
                            batch["global"],
                            batch["groups"],
                            batch["cat_ids"],
                            batch["pad_mask"],
                            privileged=priv,
                            **model_forward_kwargs,
                        )
                else:
                    out = model(
                        batch["global"],
                        batch["groups"],
                        batch["cat_ids"],
                        batch["pad_mask"],
                        privileged=priv,
                        **model_forward_kwargs,
                    )
                logits = out["policy_logits"].float()
                if pointer_mode:
                    log_probs, _probs = masked_distribution(
                        logits, batch["action_type_mask"]
                    )
                    type_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    ent_lp, _ent_ent, _use_ent = pointer_entity_log_prob_and_entropy(
                        out["pointer_entity_logits"],
                        batch["entity_mask"],
                        actions,
                        batch["pointer_entity_slots"],
                    )
                    card_lp = out.get("card_target_log_prob")
                    if card_lp is None:
                        raise RuntimeError(
                            "pointer_v1 forward did not return card-target terms"
                        )
                    logp_macro = type_logp + ent_lp + card_lp.float()
                else:
                    log_probs, _probs = masked_distribution(
                        logits, batch["action_mask"]
                    )
                    logp_macro = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                if use_subset:
                    subset_lp = subset_select_log_prob(
                        out["play_subset_logits"].float(),
                        out["disc_subset_logits"].float(),
                        actions,
                        batch["subset_chosen"],
                        batch["subset_counts"],
                        batch["subset_counts"],
                    )
                    logp_act = logp_macro + subset_lp
                else:
                    logp_act = logp_macro
                old = torch.from_numpy(
                    buffer.log_probs[idx].astype(np.float32)
                ).to(device)
                logp_parts.append(logp_act.detach().float().cpu())
                old_parts.append(old.detach().float().cpu())
    finally:
        if was_training:
            model.train()
    logp_all = torch.cat(logp_parts)
    old_all = torch.cat(old_parts)
    log_ratio = logp_all - old_all
    approx_kl = ((torch.exp(log_ratio) - 1.0) - log_ratio).mean()
    clip_range = float(getattr(args, "clip_range", 0.2))
    clip_frac = (
        torch.abs(torch.exp(log_ratio) - 1.0) > clip_range
    ).float().mean()
    return {
        "staleness_kl": float(approx_kl.item()),
        "staleness_max_abs_logp_diff": float(log_ratio.abs().max().item()),
        "staleness_clip_fraction": float(clip_frac.item()),
        "staleness_rows": int(n),
    }


def run_dryrun(
    args: argparse.Namespace,
    *,
    device: torch.device,
    reward_cfg: dict[str, float],
) -> None:
    requested_head_mode = str(getattr(args, "policy_head_mode", "phase_multi"))
    if requested_head_mode == "pointer_v1":
        raise RuntimeError(
            "dryrun stage uses the legacy 36-macro env step; pointer_v1 evaluation "
            "must use eval_token_transformer.py or the native ppo/critic stages"
        )
    model, _cfg, stats, value_mean, value_std, _online_state = load_token_checkpoint(
        args.checkpoint,
        device=device,
        dropout=0.0,
        policy_head_mode=requested_head_mode,
    )
    requested_version = normalize_obs_version(getattr(args, "obs_version", "v7"))
    ensure_obs_version_match(_cfg, requested_version, source=str(args.checkpoint))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    teacher_policy = make_teacher(args, torch.device(getattr(args, "teacher_device", "cpu")))
    teacher_device = torch.device(getattr(args, "teacher_device", "cpu"))

    before_hash = weights_hash(model)
    reset_truncation_counters()
    env = make_env(args, reward_cfg)
    metrics = PhaseMetrics()
    outcomes: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    wins = 0
    ante_sum = 0.0
    steps_total = 0
    refused_total = 0
    truncated_total = 0
    phase_names_counter: collections.Counter[str] = collections.Counter()
    t0 = time.monotonic()

    try:
        for g in range(args.games):
            seed = args.seed_start + g
            env.reset(seed=seed)
            done = False
            steps = 0
            while not done:
                state = env._state
                snap = state["snapshot"]
                obs_vec, amask = encode_hybrid_obs_and_mask(
                    snap, state["mask"], state.get("combat")
                )
                obs_arr = np.asarray(obs_vec, dtype=np.float32)
                tokens, mask_arr = encode_step(
                    snap,
                    obs_vec,
                    amask,
                    state.get("combat"),
                    _boss_impact_for_snapshot(snap),
                    obs_version=requested_version,
                )
                phase_idx = phase_index_from_global(tokens["global"])
                phase_names_counter[str(snap.get("phase"))] += 1

                g_t, groups_t, cats_t, pad_t = single_token_tensors(tokens, device)
                mask_t = torch.from_numpy(mask_arr).unsqueeze(0).to(device)

                t_dec = time.perf_counter()
                with torch.no_grad():
                    out = model(g_t, groups_t, cats_t, pad_t)
                    s_logits = out["policy_logits"].float()
                    s_masked = s_logits.masked_fill(~mask_t, -1e9)
                    action = int(s_masked.argmax(dim=-1).item())
                    s_value_norm = float(out["value"].reshape(-1)[0].item())
                latencies_ms.append((time.perf_counter() - t_dec) * 1000.0)

                t_logits_np, t_value_raw = _teacher_step(teacher_policy, obs_arr, teacher_device)
                t_value_norm = (t_value_raw - value_mean) / value_std
                t_logits = torch.from_numpy(t_logits_np).unsqueeze(0).to(
                    device=device, dtype=torch.float32
                )
                t_masked = t_logits.masked_fill(~mask_t, -1e9)
                kl1 = masked_teacher_kl(s_logits, t_logits, mask_t, temperature=1.0)
                kl15 = masked_teacher_kl(s_logits, t_logits, mask_t, temperature=1.5)
                top1 = (s_masked.argmax(dim=-1) == t_masked.argmax(dim=-1)).float()
                metrics.update(
                    phase_idx,
                    kl1=float(kl1.item()),
                    kl15=float(kl15.item()),
                    top1=float(top1.item()),
                    teacher_ent=float(masked_entropy(t_logits, mask_t).item()),
                    student_ent=float(masked_entropy(s_logits, mask_t).item()),
                    target_value=t_value_norm,
                    pred_value=s_value_norm,
                    action=action,
                )

                _, _, terminated, truncated, info = env.step(action)
                steps += 1
                refused_total += 1 if info.get("refused") else 0
                truncated_total += 1 if truncated else 0
                done = bool(terminated or truncated)

            final_snap = env._state.get("snapshot") or {}
            ante = int(env._state.get("ante", final_snap.get("ante", 1)))
            won = bool(env._state.get("won", final_snap.get("won", False)))
            ante_sum += ante
            wins += 1 if won else 0
            steps_total += steps
            outcomes.append(
                {
                    "seed": f"{args.seed_prefix}{seed}",
                    "won": won,
                    "ante": ante,
                    "steps": steps,
                }
            )
            if (g + 1) % 10 == 0 or (g + 1) == args.games:
                print(
                    f"[dryrun] {args.seed_start}+{g + 1}/{args.games} wins={wins} "
                    f"ante_avg={ante_sum / (g + 1):.3f} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
    finally:
        env.close()

    after_hash = weights_hash(model)
    lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    metric_report = metrics.metrics(value_std=value_std)
    summary = {
        "stage": "dryrun",
        "checkpoint": str(args.checkpoint),
        "teacher": str(getattr(args, "teacher", "artifacts/mlp_v2_pbt_champion.zip")),
        "infer_bin": str(getattr(args, "infer_bin", "")),
        "seed_prefix": args.seed_prefix,
        "seed_start": args.seed_start,
        "games": int(getattr(args, "games", 100)),
        "stake": args.stake,
        "max_steps": args.max_steps,
        "value_mean": value_mean,
        "value_std": value_std,
        "wins": wins,
        "win_rate_pct": round(100.0 * wins / max(1, args.games), 2),
        "mean_ante": round(ante_sum / max(1, args.games), 3),
        "mean_steps": round(steps_total / max(1, args.games), 2),
        "refused_actions": refused_total,
        "truncated_games": truncated_total,
        "phase_names_counter": dict(phase_names_counter),
        "metrics": metric_report,
        "phase_stats_raw": metrics.to_state(),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 4),
        "weights_hash_before": before_hash,
        "weights_hash_after": after_hash,
        "weights_unchanged": before_hash == after_hash,
        "truncation": truncation_counters(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "outcomes": outcomes,
    }
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    atomic_write_json(summary_path, summary)
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in ("outcomes", "phase_stats_raw", "metrics")
            },
            indent=2,
        ),
        flush=True,
    )
    print(json.dumps(metric_report, indent=2), flush=True)


def _checkpoint_stats_scale_bits(stats: dict[str, Any]) -> tuple[str, str]:
    """Return IEEE-754 hex bits of the distilled value scale metadata."""
    distill = dict(stats.get("distill") or {})
    value_mean = float(distill.get("value_mean", stats.get("value_mean", 0.0)))
    value_std = float(distill.get("value_std", stats.get("value_std", 1.0)))
    return value_mean.hex(), value_std.hex()


def _save_cycle_checkpoint(
    args: argparse.Namespace,
    model: Any,
    cfg: dict[str, Any],
    stats: dict[str, Any],
    online_state: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer,
    cycle: int,
    global_cycle: int,
    obs_version: str,
    milestone_state: dict[str, Any],
    ckpt_saver: AsyncCheckpointSaver | None = None,
    model_state_dict_cpu: dict[str, Any] | None = None,
    ema_state_dict: dict[str, Any] | None = None,
    force: bool = False,
) -> Path | None:
    """Atomic latest checkpoint + optional time/cycle milestone save/prune."""
    save_interval = max(1, int(getattr(args, "checkpoint_save_interval", 1) or 1))
    keep = int(getattr(args, "milestone_keep", 3) or 0)
    interval_sec = float(getattr(args, "milestone_interval_sec", 1800) or 0)
    interval_cycles = int(getattr(args, "milestone_interval_cycles", 120) or 0)
    now = time.monotonic()
    due = keep > 0 and (
        (
            interval_cycles > 0
            and int(global_cycle) - int(milestone_state.get("last_cycle", 0)) >= interval_cycles
        )
        or (
            interval_sec > 0
            and now - float(milestone_state.get("last_time", now)) >= interval_sec
        )
    )
    should_save_latest = bool(force) or due or (int(global_cycle) % save_interval == 0)
    if not should_save_latest:
        return None
    save_kwargs = {
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": capture_rng_state(),
        "cycle": int(cycle),
        "global_cycle": int(global_cycle),
        "obs_version": obs_version,
    }
    if ckpt_saver is not None:
        ckpt_saver.submit(
            args.out,
            model,
            cfg,
            stats,
            online_state,
            model_state_dict_cpu=model_state_dict_cpu,
            ema_state_dict=ema_state_dict,
            **save_kwargs,
        )
    else:
        save_token_checkpoint(
            args.out,
            model,
            cfg,
            stats,
            online_state,
            ema_state_dict=ema_state_dict,
            **save_kwargs,
        )
    if not due:
        return None
    if ckpt_saver is not None:
        ckpt_saver.wait()
    mpath = milestone_checkpoint_path(args.out, int(global_cycle))
    save_token_checkpoint(
        mpath,
        model,
        cfg,
        stats,
        online_state,
        ema_state_dict=ema_state_dict,
        **save_kwargs,
    )
    kept = prune_milestone_checkpoints(args.out, keep)
    milestone_state["last_time"] = now
    milestone_state["last_cycle"] = int(global_cycle)
    milestone_state["last_path"] = str(mpath)
    print(
        f"[milestone] saved {mpath.name} global_cycle={global_cycle} kept={len(kept)}/{keep}",
        flush=True,
    )
    return mpath


def _collect_value_support_probe_batch(
    *,
    model: Any,
    args: argparse.Namespace,
    device: torch.device,
    reward_cfg: dict[str, float],
    requested_version: str,
    pointer_mode: bool,
    probe_prefix: str,
    stake_mixture: list[tuple[int, float]] | None,
    probe_seed: int,
) -> dict[str, Any]:
    """Collect a tiny discarded public-state probe batch before first training rollout.

    Only observations are retained for HL-Gauss value-head reprojection; the probe
    state/actions/GAE are never fed into training or online_state.
    """
    probe_n_envs = max(1, min(int(getattr(args, "n_envs", 1) or 1), 16))
    target_steps = 1024
    requested_rollout = int(getattr(args, "rollout_steps", target_steps) or target_steps)
    probe_rollout_steps = max(probe_n_envs, min(requested_rollout, target_steps))
    model_use_skip = bool(getattr(model, "use_physics_skip", False))
    physics_dim = int(getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM)
    probe_state = NativeTokenRolloutState(
        n_envs=probe_n_envs,
        n_threads=int(getattr(args, "n_threads", None) or 4),
        stake=int(getattr(args, "stake", 1) or 1),
        seed_prefix=probe_prefix,
        max_steps=int(getattr(args, "max_steps", 2000) or 2000),
        reward_mode=str(getattr(args, "reward_mode", "pure_win")),
        reward_cfg=reward_cfg,
        hard_seeds=None,
        stop_on_win=bool(getattr(args, "stop_on_win", False)),
        stake_mixture=stake_mixture,
        enable_subset_scorer=bool(
            getattr(args, "enable_subset_scorer", False) or pointer_mode
        ),
        pointer_mode=bool(pointer_mode),
        optimize_order=bool(getattr(args, "optimize_order", False)),
        obs_version=requested_version,
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
        fdr_mix_ratio=0.0,
        use_physics_skip=model_use_skip,
        physics_skip_dim=physics_dim if model_use_skip else PHYSICS_SUMMARY_DIM,
    )
    try:
        from balatro_fsd.training import native_collector as _probe_native

        generator = torch.Generator().manual_seed(int(probe_seed))
        buffer, _advantages, _returns, _info = _probe_native.collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=device,
            teacher_device=torch.device("cpu"),
            n_envs=probe_n_envs,
            n_threads=int(getattr(args, "n_threads", None) or 4),
            rollout_steps=probe_rollout_steps,
            cycle_prefix=probe_prefix,
            stake=int(getattr(args, "stake", 1) or 1),
            max_steps=int(getattr(args, "max_steps", 2000) or 2000),
            reward_mode=str(getattr(args, "reward_mode", "pure_win")),
            reward_cfg=reward_cfg,
            action_mode="sample",
            generator=generator,
            value_std=1.0,
            gamma=float(getattr(args, "gamma", 0.99) or 0.99),
            gae_lambda=float(getattr(args, "gae_lambda", 0.95) or 0.95),
            hard_seeds=None,
            state=probe_state,
            stop_on_win=bool(getattr(args, "stop_on_win", False)),
            stake_mixture=stake_mixture,
            pin_buffer=False,
            enable_subset_scorer=bool(
                getattr(args, "enable_subset_scorer", False) or pointer_mode
            ),
            pointer_mode=bool(pointer_mode),
            plr_manager=None,
            optimize_order=bool(getattr(args, "optimize_order", False)),
            obs_version=requested_version,
            deck=str(getattr(args, "deck", "b_red") or "b_red"),
            back=getattr(args, "back", None),
            value_std_state=None,
            defer_gae=True,
            profile_collector=False,
            use_physics_skip=model_use_skip,
            physics_skip_dim=physics_dim if model_use_skip else None,
        )
        n = int(buffer.size)
        if n <= 0:
            raise RuntimeError("value-support probe rollout produced 0 transitions")
        probe_n = min(2048, n)
        probe_idx = np.linspace(0, n - 1, probe_n).astype(np.int64)
        return buffer.batch_tensors(
            probe_idx,
            device=device,
            include_subsets=False,
            include_pointer=False,
            include_privileged=False,
        )
    finally:
        try:
            probe_state.env.close()
        except Exception:
            pass


def _reproject_pending_value_support(
    *,
    model: Any,
    online_state: dict[str, Any] | None,
    transition_meta: dict[str, Any],
    pending: bool,
    probe_batch: dict[str, Any],
    device: torch.device,
    steps: int,
    lr: float,
    log_label: str,
) -> tuple[bool, dict[str, Any]]:
    """Safely distill old-support V(s) into the new HL-Gauss support before rollout."""
    if not pending:
        return False, transition_meta
    if not isinstance(probe_batch, dict) or not probe_batch:
        raise RuntimeError(
            "HL-Gauss value support transition pending but probe batch is empty"
        )
    old_ref_model = clone_model_with_value_support(
        model,
        float(transition_meta.get("old_v_min", 0.0)),
        float(transition_meta.get("old_v_max", 1.0)),
    )
    reproj = reproject_hl_gauss_value_head(
        old_ref_model,
        model,
        probe_batch,
        device=device,
        steps=int(steps),
        lr=float(lr),
        eval_batch=probe_batch,
        max_samples=2048,
    )
    print(
        f"[value-support] {log_label} mae={reproj.get('mae'):.6g} "
        f"max_abs_diff={reproj.get('max_abs_diff'):.6g} "
        f"steps={reproj.get('steps_run')} "
        f"old=[{reproj.get('old_v_min')},{reproj.get('old_v_max')}] "
        f"new=[{reproj.get('new_v_min')},{reproj.get('new_v_max')}]",
        flush=True,
    )
    new_meta = dict(transition_meta)
    new_meta["pending"] = False
    new_meta["reprojection"] = dict(reproj)
    if isinstance(online_state, dict):
        online_state["value_support_transition"] = dict(new_meta)
    old_ref_model = None
    return False, new_meta


def run_critic(
    args: argparse.Namespace,
    *,
    device: torch.device,
    reward_cfg: dict[str, float],
    ppo_cfg: dict[str, Any],
) -> None:
    want_priv = True if bool(getattr(args, "use_privileged_critic", False)) else None
    requested_head_mode = str(getattr(args, "policy_head_mode", "phase_multi"))
    if requested_head_mode not in ("phase_multi", "pointer_v1"):
        raise ValueError(
            f"Unsupported --policy-head-mode {requested_head_mode!r}; "
            "expected 'phase_multi' or 'pointer_v1'"
        )
    value_v_min_arg = getattr(args, "value_v_min", None)
    if value_v_min_arg is not None:
        value_v_min_arg = float(value_v_min_arg)
        if not math.isfinite(value_v_min_arg) or value_v_min_arg >= 1.0:
            raise ValueError(
                f"--value-v-min must be finite and < 1.0, got {value_v_min_arg}"
            )
    critic_warmup_total = int(getattr(args, "critic_warmup_updates", 0) or 0)
    if critic_warmup_total < 0:
        raise ValueError(
            f"--critic-warmup-updates must be >= 0, got {critic_warmup_total}"
        )
    if requested_head_mode == "pointer_v1" and not bool(
        getattr(args, "enable_subset_scorer", False)
    ):
        args.enable_subset_scorer = True
    requested_version = normalize_obs_version(getattr(args, "obs_version", "v7"))
    allow_v8_to_v9 = bool(getattr(args, "allow_v8_to_v9_warmstart", False))
    model, cfg, stats, value_mean, value_std, online_state = load_token_checkpoint(
        args.checkpoint,
        device=device,
        dropout=0.0,
        use_privileged_critic=want_priv,
        enable_subset_scorer=(
            True
            if bool(getattr(args, "enable_subset_scorer", False))
            or requested_head_mode == "pointer_v1"
            else None
        ),
        policy_head_mode=requested_head_mode,
        allow_v8_to_v9_warmstart=allow_v8_to_v9,
        target_obs_version=requested_version,
        use_physics_skip=(
            True if bool(getattr(args, "use_physics_skip", False)) else None
        ),
        physics_skip_dim=(
            int(getattr(args, "physics_skip_dim", PHYSICS_SUMMARY_DIM) or PHYSICS_SUMMARY_DIM)
            if bool(getattr(args, "use_physics_skip", False))
            else None
        ),
        value_v_min=value_v_min_arg,
        allow_value_support_transition=True,
    )
    pointer_mode = bool(getattr(model, "policy_head_mode", "") == "pointer_v1")
    if pointer_mode != bool(requested_head_mode == "pointer_v1"):
        raise RuntimeError(
            f"policy_head_mode mismatch: model is {getattr(model, 'policy_head_mode', None)!r} "
            f"but requested {requested_head_mode!r}"
        )
    if pointer_mode:
        cfg["policy_head_mode"] = "pointer_v1"
        cfg["enable_subset_scorer"] = True
    ensure_obs_version_match(
        cfg,
        requested_version,
        source=str(args.checkpoint),
        allow_v8_to_v9_warmstart=allow_v8_to_v9,
    )
    cfg["deck"] = str(getattr(args, "deck", "b_red") or "b_red")
    cfg["back"] = getattr(args, "back", None)
    cfg["use_physics_skip"] = bool(getattr(model, "use_physics_skip", False))
    cfg["physics_skip_dim"] = int(getattr(model, "physics_skip_dim", 0) or 0)
    cfg["critic_vmin"] = float(getattr(model, "critic_vmin", 0.0))
    cfg["critic_vmax"] = float(getattr(model, "critic_vmax", 1.0))
    cfg["value_v_min"] = cfg["critic_vmin"]
    cfg["value_v_max"] = cfg["critic_vmax"]
    critic_value_transition_meta = (
        dict(online_state.get("value_support_transition") or {})
        if isinstance(online_state, dict)
        else {}
    )
    critic_value_transition_pending = bool(
        critic_value_transition_meta.get("pending", False)
        and getattr(model, "critic_mode", "scalar") == "hl_gauss"
    )
    warm_start_meta = online_state.get("warm_start")
    if getattr(args, "value_mean_override", None) is not None:
        value_mean = float(args.value_mean_override)
    if getattr(args, "value_std_override", None) is not None:
        value_std = float(args.value_std_override)
        if not math.isfinite(value_std) or abs(value_std) < 1e-6:
            raise ValueError(f"invalid --value-std-override: {value_std}")
    if model.use_privileged_critic:
        cfg["use_privileged_critic"] = True
        cfg["priv_dim"] = int(model.priv_dim)
        cfg["critic_hidden_dim"] = int(model.critic_hidden_dim)
    stats_snapshot = json.dumps(stats, sort_keys=True)
    scale_before = _checkpoint_stats_scale_bits(stats)
    teacher_device = torch.device(getattr(args, "teacher_device", "cpu"))
    kl_anchor_checkpoint = getattr(args, "kl_anchor_checkpoint", None)
    if kl_anchor_checkpoint is not None:
        anchor_model, _a_cfg, _a_stats, _am, _av, _ast = load_token_checkpoint(
            Path(kl_anchor_checkpoint), device=device, dropout=0.0
        )
        if bool(getattr(anchor_model, "use_physics_skip", False)) and not bool(
            getattr(model, "use_physics_skip", False)
        ):
            raise ValueError(
                "--kl-anchor-checkpoint uses use_physics_skip=True but learner model does "
                "not; rollout physics_summary layout would be missing"
            )
        ensure_obs_version_match(
            _a_cfg, requested_version, source=str(kl_anchor_checkpoint)
        )
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
    else:
        # Critic warm-up freezes the policy, so the current policy is an exact self-anchor.
        # No obs_v4 MLP teacher dependency is needed.
        anchor_model = model
    teacher_policy = None
    hard_seeds = load_hard_seeds(getattr(args, "hard_seeds", None))
    stake_mixture = parse_stake_mixture(getattr(args, "stake_mixture", None))

    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(CRITIC_HEAD_PREFIXES))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(getattr(args, "critic_lr", 3e-4)),
        weight_decay=0.0,
        fused=(device.type in ("mps", "cuda")),
    )
    resume_cycle_base = 0
    if bool(getattr(args, "resume_partial", False)) and Path(args.checkpoint).exists():
        resume_meta = load_training_resume_state(args.checkpoint)
        if resume_meta.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resume_meta["optimizer_state_dict"])
            print("[resume-partial] restored optimizer_state_dict (critic)", flush=True)
        if restore_rng_state(resume_meta.get("rng_state")):
            print("[resume-partial] restored rng_state (critic)", flush=True)
        if resume_meta.get("cycle") is not None:
            resume_cycle_base = max(0, int(resume_meta["cycle"]))
        if "critic_cycle" not in online_state and resume_meta.get("global_cycle") is not None:
            online_state["critic_cycle"] = int(resume_meta["global_cycle"])
        if "ppo_cycle" not in online_state and resume_meta.get("global_cycle") is not None:
            online_state["ppo_cycle"] = int(resume_meta["global_cycle"])
    effective_cycles = max(
        0,
        int(args.cycles) - resume_cycle_base
        if bool(getattr(args, "resume_partial", False))
        else int(args.cycles),
    )
    if resume_cycle_base > 0 and effective_cycles != int(args.cycles):
        print(
            f"[resume-partial] critic cycle={resume_cycle_base}/{args.cycles}; "
            f"running remaining {effective_cycles} cycles",
            flush=True,
        )

    critic_cycle = int(online_state.get("critic_cycle", 0))
    ppo_cycle = int(online_state.get("ppo_cycle", 0))
    next_seed = int(
        args.seed_start if args.reset_seed else online_state.get("next_seed", args.seed_start)
    )
    hashes_prev = model_weight_hashes(model)
    actor_before_all = hashes_prev["actor"]
    gae_lambda_combat = getattr(args, "gae_lambda_combat", None)
    gae_lambda_macro = getattr(args, "gae_lambda_macro", None)
    records: list[dict[str, Any]] = []
    t0 = time.monotonic()
    milestone_state: dict[str, Any] = {
        "last_time": time.monotonic(),
        "last_cycle": int(ppo_cycle),
    }
    env_prefix = f"{args.seed_prefix}C{critic_cycle}_"
    run_hard_seeds = (
        rotate_hard_seeds(hard_seeds, critic_cycle, int(args.n_envs)) if hard_seeds else None
    )
    if critic_value_transition_pending:
        probe_batch = _collect_value_support_probe_batch(
            model=model,
            args=args,
            device=device,
            reward_cfg=reward_cfg,
            requested_version=requested_version,
            pointer_mode=bool(pointer_mode),
            probe_prefix=f"{env_prefix}VSPROBE_",
            stake_mixture=stake_mixture,
            probe_seed=int(getattr(args, "seed", 0) or 0) + 930_000 + int(critic_cycle),
        )
        critic_value_transition_pending, critic_value_transition_meta = (
            _reproject_pending_value_support(
                model=model,
                online_state=online_state,
                transition_meta=critic_value_transition_meta,
                pending=critic_value_transition_pending,
                probe_batch=probe_batch,
                device=device,
                steps=400,
                lr=1.0e-2,
                log_label="critic_safe_reprojection",
            )
        )
    rollout_state = NativeTokenRolloutState(
        n_envs=int(args.n_envs),
        n_threads=int(args.n_threads),
        stake=int(args.stake),
        seed_prefix=env_prefix,
        max_steps=int(args.max_steps),
        reward_mode=str(args.reward_mode),
        reward_cfg=reward_cfg,
        hard_seeds=run_hard_seeds,
        stop_on_win=bool(args.stop_on_win),
        stake_mixture=stake_mixture,
        enable_subset_scorer=bool(
            getattr(args, "enable_subset_scorer", False) or pointer_mode
        ),
        pointer_mode=bool(pointer_mode),
        optimize_order=bool(getattr(args, "optimize_order", False)),
        obs_version=requested_version,
        deck=str(getattr(args, "deck", "b_red") or "b_red"),
        back=getattr(args, "back", None),
        fdr_mix_ratio=float(getattr(args, "fdr_mix_ratio", 0.0)),
        fdr_min_ante=int(getattr(args, "fdr_min_ante", 2)),
        fdr_max_ante=int(getattr(args, "fdr_max_ante", 5)),
        fdr_ring_cap=int(getattr(args, "fdr_ring_cap", 512)),
        fdr_max_replays=int(getattr(args, "fdr_max_replays", 4)),
        use_physics_skip=bool(getattr(model, "use_physics_skip", False)),
        physics_skip_dim=int(
            getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
        ),
    )

    for local_cycle in range(effective_cycles):
        cycle_global = critic_cycle + local_cycle
        generator = torch.Generator().manual_seed(int(args.seed) + cycle_global)
        buffer, advantages, returns, rollout_info = collect_rollout_native(
            model=model,
            teacher_policy=teacher_policy,
            device=device,
            teacher_device=teacher_device,
            n_envs=int(args.n_envs),
            n_threads=int(args.n_threads),
            rollout_steps=args.rollout_steps,
            cycle_prefix=env_prefix,
            stake=int(args.stake),
            max_steps=int(args.max_steps),
            reward_mode=str(args.reward_mode),
            reward_cfg=reward_cfg,
            action_mode=getattr(args, "critic_action_mode", "sample"),
            generator=generator,
            value_std=value_std,
            obs_version=requested_version,
            gamma=float(args.gamma),
            gae_lambda=float(args.gae_lambda),
            gae_lambda_combat=gae_lambda_combat,
            gae_lambda_macro=gae_lambda_macro,
            hard_seeds=run_hard_seeds,
            state=rollout_state,
            stop_on_win=bool(args.stop_on_win),
            stake_mixture=stake_mixture,
            enable_subset_scorer=bool(
                getattr(args, "enable_subset_scorer", False) or pointer_mode
            ),
            pointer_mode=bool(pointer_mode),
            optimize_order=bool(getattr(args, "optimize_order", False)),
        )
        next_seed += 1
        fill_anchor_logits(
            anchor_model,
            buffer,
            device=device,
            batch_size=int(args.eval_batch_size),
        )
        actor_before = hashes_prev["actor"]
        critic_before = hashes_prev["critic"]
        metrics_pre = evaluate_buffer(
            model,
            buffer,
            returns,
            value_std=value_std,
            device=device,
            batch_size=args.eval_batch_size,
        )

        model.eval()
        losses: list[float] = []
        n = buffer.size
        for _epoch in range(int(getattr(args, "critic_epochs", 4))):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, args.minibatch_size):
                mb_idx = perm[start : start + args.minibatch_size]
                idx_np = mb_idx.detach().cpu().numpy()
                batch = buffer.batch_tensors(idx_np, device=device)
                priv = (
                    batch["privileged"]
                    if model_uses_privileged_inputs(model)
                    else None
                )
                critic_fwd: dict[str, Any] = {"privileged": priv}
                if bool(getattr(model, "use_physics_skip", False)):
                    critic_fwd["physics_summary"] = batch["physics_summary"]
                out = model(
                    batch["global"],
                    batch["groups"],
                    batch["cat_ids"],
                    batch["pad_mask"],
                    **critic_fwd,
                )
                values = out["value"].reshape(-1)
                target = torch.from_numpy(returns[idx_np].astype(np.float32)).to(device)
                loss = F.mse_loss(values, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite critic loss: {float(loss.item())}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.item()))

        metrics_post = evaluate_buffer(
            model,
            buffer,
            returns,
            value_std=value_std,
            device=device,
            batch_size=args.eval_batch_size,
        )
        hashes_after = model_weight_hashes(model)
        actor_after = hashes_after["actor"]
        critic_after = hashes_after["critic"]
        if actor_after != actor_before:
            raise RuntimeError("Critic warm-up modified trunk/policy weights")
        record = {
            "stage": "critic",
            "cycle": cycle_global + 1,
            "beta": 0.0,
            "rollout": rollout_info,
            "critic_loss": round(float(np.mean(losses)), 6) if losses else 0.0,
            "metrics_pre": metrics_pre,
            "metrics_post": metrics_post,
            "cell_weighted_ev_pre": metrics_pre["value_buckets"]["cell_weighted_ev"],
            "cell_weighted_ev_post": metrics_post["value_buckets"]["cell_weighted_ev"],
            "actor_hash_unchanged": actor_before == actor_after,
            "critic_hash_before": critic_before,
            "critic_hash_after": critic_after,
            "stop_on_win": bool(args.stop_on_win),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        records.append(record)
        print(
            f"[critic] cycle={cycle_global + 1} episodes={rollout_info['episodes_completed']} "
            f"pre_ev={metrics_pre['overall']['value_ev']:.4f} "
            f"post_ev={metrics_post['overall']['value_ev']:.4f} "
            f"pre_mse={metrics_pre['overall']['value_mse_norm']:.4f} "
            f"post_mse={metrics_post['overall']['value_mse_norm']:.4f} "
            f"loss={record['critic_loss']:.4f}",
            flush=True,
        )
        print(
            "  phase post EV/MSE: "
            + " ".join(
                f"{name}={m['value_ev']:.3f}/{m['value_mse_norm']:.4f}"
                for name, m in metrics_post["per_phase"].items()
            ),
            flush=True,
        )
        print(
            "  cell weighted EV pre/post: "
            f"{metrics_pre['value_buckets']['cell_weighted_ev']['ev']:.4f}"
            f"/{metrics_post['value_buckets']['cell_weighted_ev']['ev']:.4f}"
            "  ante pre->post: "
            + " ".join(
                f"{k}={metrics_pre['value_buckets']['by_ante'].get(k, {}).get('value_ev', float('nan')):.3f}"
                f"->{m['value_ev']:.3f}"
                for k, m in metrics_post["value_buckets"]["by_ante"].items()
            ),
            flush=True,
        )

        online_state = {
            "stage": "critic",
            "critic_cycle": cycle_global + 1,
            "ppo_cycle": ppo_cycle,
            "next_seed": next_seed,
            "actor_hash": actor_after,
            "critic_hash": critic_after,
            "last_metrics": {
                "value_ev": metrics_post["overall"]["value_ev"],
                "value_mse_norm": metrics_post["overall"]["value_mse_norm"],
                "cell_weighted_ev": metrics_post["value_buckets"]["cell_weighted_ev"]["ev"],
            },
        }
        if warm_start_meta:
            online_state["warm_start"] = warm_start_meta
        if critic_value_transition_meta:
            online_state["value_support_transition"] = dict(
                critic_value_transition_meta
            )
        _save_cycle_checkpoint(
            args,
            model,
            cfg,
            stats,
            online_state,
            optimizer=optimizer,
            cycle=resume_cycle_base + local_cycle + 1,
            global_cycle=cycle_global + 1,
            obs_version=requested_version,
            milestone_state=milestone_state,
        )
        hashes_prev = hashes_after

    actor_after_all = hashes_prev["actor"]
    if actor_after_all != actor_before_all:
        raise RuntimeError("Critic warm-up modified trunk/policy weights (final check)")
    if json.dumps(stats, sort_keys=True) != stats_snapshot:
        raise RuntimeError("Critic warm-up modified in-memory stats metadata")
    saved = torch.load(args.out, map_location="cpu", weights_only=True)
    saved_stats = dict(saved.get("stats") or {})
    if json.dumps(saved_stats, sort_keys=True) != stats_snapshot:
        raise RuntimeError("Critic warm-up modified checkpoint stats metadata")
    scale_after = _checkpoint_stats_scale_bits(saved_stats)
    if scale_after != scale_before:
        raise RuntimeError(
            "Critic warm-up modified value_mean/value_std bits: "
            f"{scale_before} -> {scale_after}"
        )
    summary = {
        "stage": "critic",
        "checkpoint_in": str(args.checkpoint),
        "checkpoint_out": str(args.out),
        "rollout_steps": args.rollout_steps,
        "obs_version": requested_version,
        "warm_start": warm_start_meta,
        "stop_on_win": bool(args.stop_on_win),
        "policy_head_mode": requested_head_mode,
        "cycles": records,
        "actor_hash_before": actor_before_all,
        "actor_hash_after": actor_after_all,
        "actor_unchanged": actor_before_all == actor_after_all,
        "value_mean": value_mean,
        "value_std": value_std,
        "stats_scale_bit_identical": True,
        "value_mean_bits_before": scale_before[0],
        "value_mean_bits_after": scale_after[0],
        "value_std_bits_before": scale_before[1],
        "value_std_bits_after": scale_after[1],
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    atomic_write_json(summary_path, summary)


def fresh_token_config(
    *,
    num_layers: int = 4,
    d_model: int = 256,
    nhead: int = 4,
    dim_feedforward: int = 1024,
    enable_subset_scorer: bool = False,
    use_privileged_critic: bool = False,
    obs_version: str = "v7",
    policy_head_mode: str = "phase_multi",
    play_score_prior_init: float = 0.0,
    critic_mode: str = "scalar",
    critic_num_bins: int = 51,
    critic_sigma_ratio: float = 0.75,
    critic_vmin: float = 0.0,
    critic_vmax: float = 1.0,
    use_post_readout_queries: bool = False,
    num_readout_queries: int = 4,
    use_split_phase_heads: bool = False,
    readout_fuse_mode: str = "add",
    use_physics_skip: bool = False,
    physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    separate_physics_skip_heads: bool = False,
    use_nonlinear_physics_skip: bool = False,
    use_context_conditioned_physics_skip: bool = False,
    use_aux_survival_head: bool = False,
    use_p_win_head: bool = False,
    p_win_trunk_grad_scale: float = 1.0,
    use_mean_pool_readout_skip: bool = False,
    use_l2_readout_skip: bool = False,
    use_dual_privileged_critic: bool = False,
) -> dict[str, Any]:
    """Canonical fresh-init config for the current entity-token layout."""
    version = normalize_obs_version(obs_version)
    is_v9 = version == OBS_VERSION_V9
    is_v8 = version == OBS_VERSION_V8 or is_v9
    saved_version = (
        OBS_VERSION_V9
        if is_v9
        else (OBS_VERSION_V8 if is_v8 else OBS_VERSION)
    )
    group_dims = GROUP_DIMS_V8 if is_v8 else GROUP_DIMS
    if is_v9:
        global_dim = GLOBAL_TOKEN_DIM_V9
    elif is_v8:
        global_dim = GLOBAL_TOKEN_DIM_V8
    else:
        global_dim = GLOBAL_TOKEN_DIM
    return {
        "d_model": int(d_model),
        "nhead": int(nhead),
        "num_layers": int(num_layers),
        "dim_feedforward": int(dim_feedforward),
        "dropout": 0.0,
        "num_actions": NUM_MACRO_ACTIONS,
        "use_bf16_autocast": True,
        "use_pos_embedding": True,
        "use_catalog_embeddings": True,
        "policy_head_mode": str(policy_head_mode),
        "detach_value_trunk": False,
        "obs_version": saved_version,
        "context_key_visible": bool(is_v8),
        "token_seq_len": TOKEN_SEQ_LEN,
        "group_dims": dict(group_dims),
        "group_max_slots": dict(GROUP_MAX_SLOTS),
        "cat_fields": list(CAT_FIELDS),
        "token_groups": list(TOKEN_GROUPS),
        "context_groups": list(CONTEXT_GROUPS),
        "global_token_dim": global_dim,
        "use_privileged_critic": bool(use_privileged_critic),
        "priv_dim": PRIV_DIM,
        "critic_hidden_dim": 256,
        "enable_subset_scorer": bool(enable_subset_scorer),
        "play_score_prior_init": float(play_score_prior_init),
        "critic_mode": str(critic_mode or "scalar"),
        "critic_num_bins": int(critic_num_bins),
        "critic_vmin": float(critic_vmin),
        "critic_vmax": float(critic_vmax),
        "value_v_min": float(critic_vmin),
        "value_v_max": float(critic_vmax),
        "critic_sigma_ratio": float(critic_sigma_ratio),
        "use_post_readout_queries": bool(use_post_readout_queries),
        "num_readout_queries": int(num_readout_queries),
        "use_split_phase_heads": bool(use_split_phase_heads),
        "readout_fuse_mode": str(readout_fuse_mode or "add"),
        "use_physics_skip": bool(use_physics_skip),
        "physics_skip_dim": int(physics_skip_dim),
        "separate_physics_skip_heads": bool(separate_physics_skip_heads),
        "use_nonlinear_physics_skip": bool(use_nonlinear_physics_skip),
        "use_context_conditioned_physics_skip": bool(
            use_context_conditioned_physics_skip
        ),
        "use_aux_survival_head": bool(use_aux_survival_head),
        "use_p_win_head": bool(use_p_win_head),
        "p_win_trunk_grad_scale": float(p_win_trunk_grad_scale),
        "use_mean_pool_readout_skip": bool(use_mean_pool_readout_skip),
        "use_l2_readout_skip": bool(use_l2_readout_skip),
        "use_dual_privileged_critic": bool(use_dual_privileged_critic),
    }


def init_fresh_token_model(
    *,
    device: torch.device,
    enable_subset_scorer: bool = False,
    use_privileged_critic: bool = False,
    num_layers: int = 4,
    obs_version: str = "v7",
    policy_head_mode: str = "phase_multi",
    play_score_prior_init: float = 0.0,
    critic_mode: str = "scalar",
    critic_num_bins: int = 51,
    critic_sigma_ratio: float = 0.75,
    critic_vmin: float = 0.0,
    critic_vmax: float = 1.0,
    use_post_readout_queries: bool = False,
    num_readout_queries: int = 4,
    use_split_phase_heads: bool = False,
    readout_fuse_mode: str = "add",
    use_physics_skip: bool = False,
    physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    separate_physics_skip_heads: bool = False,
    use_nonlinear_physics_skip: bool = False,
    use_context_conditioned_physics_skip: bool = False,
    use_aux_survival_head: bool = False,
    use_p_win_head: bool = False,
    p_win_trunk_grad_scale: float = 1.0,
    use_mean_pool_readout_skip: bool = False,
    use_l2_readout_skip: bool = False,
    use_dual_privileged_critic: bool = False,
) -> tuple[BalatroEntityTokenTransformer, dict[str, Any], dict[str, Any], float, float, dict[str, Any]]:
    """Create a fresh random-init 4L entity-token model (no teacher checkpoint)."""
    if str(policy_head_mode) == "pointer_v1":
        enable_subset_scorer = True
    cfg = fresh_token_config(
        num_layers=num_layers,
        enable_subset_scorer=enable_subset_scorer,
        use_privileged_critic=use_privileged_critic,
        obs_version=obs_version,
        policy_head_mode=policy_head_mode,
        play_score_prior_init=play_score_prior_init,
        critic_mode=critic_mode,
        critic_num_bins=critic_num_bins,
        critic_sigma_ratio=critic_sigma_ratio,
        critic_vmin=critic_vmin,
        critic_vmax=critic_vmax,
        use_post_readout_queries=use_post_readout_queries,
        num_readout_queries=num_readout_queries,
        use_split_phase_heads=use_split_phase_heads,
        readout_fuse_mode=readout_fuse_mode,
        use_physics_skip=use_physics_skip,
        physics_skip_dim=physics_skip_dim,
        separate_physics_skip_heads=separate_physics_skip_heads,
        use_nonlinear_physics_skip=use_nonlinear_physics_skip,
        use_context_conditioned_physics_skip=use_context_conditioned_physics_skip,
        use_aux_survival_head=use_aux_survival_head,
        use_p_win_head=use_p_win_head,
        p_win_trunk_grad_scale=p_win_trunk_grad_scale,
        use_mean_pool_readout_skip=use_mean_pool_readout_skip,
        use_l2_readout_skip=use_l2_readout_skip,
        use_dual_privileged_critic=use_dual_privileged_critic,
    )
    kwargs = model_kwargs_from_config(cfg, dropout=0.0)
    model = BalatroEntityTokenTransformer(**kwargs)
    model.to(device)
    model.eval()
    stats: dict[str, Any] = {"init": "fresh_random"}
    return model, cfg, stats, 0.0, 1.0, {}


def resolve_input_checkpoint(args: argparse.Namespace) -> Path | None:
    init_ckpt = getattr(args, "init_checkpoint", None)
    if init_ckpt is not None:
        return Path(init_ckpt)
    ckpt = getattr(args, "checkpoint", None)
    return Path(ckpt) if ckpt is not None else None


def build_infer_snapshot_model(model: Any, cfg: dict[str, Any], device: torch.device) -> Any:
    """Build a separate CPU inference snapshot for pipelined rollout collection."""
    kwargs = model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
    kwargs["enable_subset_scorer"] = bool(
        getattr(model, "enable_subset_scorer", False)
    )
    kwargs["use_privileged_critic"] = bool(
        getattr(model, "use_privileged_critic", False)
    )
    kwargs["priv_dim"] = int(getattr(model, "priv_dim", PRIV_DIM))
    kwargs["critic_hidden_dim"] = int(getattr(model, "critic_hidden_dim", 256))
    kwargs["play_score_prior_init"] = float(
        getattr(model, "play_score_prior_init", 0.0)
    )
    kwargs["use_post_readout_queries"] = bool(
        getattr(model, "use_post_readout_queries", False)
    )
    kwargs["num_readout_queries"] = int(
        getattr(model, "num_readout_queries", 4)
    )
    kwargs["use_split_phase_heads"] = bool(
        getattr(model, "use_split_phase_heads", False)
    )
    kwargs["readout_fuse_mode"] = str(getattr(model, "readout_fuse_mode", "add"))
    kwargs["use_physics_skip"] = bool(getattr(model, "use_physics_skip", False))
    kwargs["physics_skip_dim"] = int(getattr(model, "physics_skip_dim", 0) or 0)
    infer = BalatroEntityTokenTransformer(**kwargs)
    if hasattr(model, "detach_value_trunk"):
        infer.detach_value_trunk = bool(model.detach_value_trunk)
    infer.to(device)
    infer.eval()
    for p in infer.parameters():
        p.requires_grad_(False)
    return infer


def sync_infer_snapshot(infer_model: Any, model: Any) -> None:
    """Copy the current training model weights into the CPU inference snapshot."""
    cpu_state = {
        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
    }
    with torch.no_grad():
        infer_model.load_state_dict(cpu_state)
    infer_model.eval()


def run_ppo(
    args: argparse.Namespace,
    *,
    device: torch.device,
    reward_cfg: dict[str, float],
    ppo_cfg: dict[str, Any],
) -> None:
    requested_version = normalize_obs_version(getattr(args, "obs_version", "v7"))
    requested_head_mode = str(getattr(args, "policy_head_mode", "phase_multi"))
    if requested_head_mode not in ("phase_multi", "pointer_v1"):
        raise ValueError(
            f"Unsupported --policy-head-mode {requested_head_mode!r}; "
            "expected 'phase_multi' or 'pointer_v1'"
        )
    value_v_min_arg = getattr(args, "value_v_min", None)
    if value_v_min_arg is not None:
        value_v_min_arg = float(value_v_min_arg)
        if not math.isfinite(value_v_min_arg) or value_v_min_arg >= 1.0:
            raise ValueError(
                f"--value-v-min must be finite and < 1.0, got {value_v_min_arg}"
            )
    critic_warmup_total = int(getattr(args, "critic_warmup_updates", 0) or 0)
    if critic_warmup_total < 0:
        raise ValueError(
            f"--critic-warmup-updates must be >= 0, got {critic_warmup_total}"
        )
    if requested_head_mode == "pointer_v1" and not bool(
        getattr(args, "enable_subset_scorer", False)
    ):
        # Pointer_v1 always uses the physics subset scorer for Play/Discard; keep the
        # explicit CLI flag but normalize it here so all downstream checks agree.
        args.enable_subset_scorer = True
        print(
            "[config] policy_head_mode=pointer_v1 implies enable_subset_scorer=True",
            flush=True,
        )
    want_priv = True if bool(getattr(args, "use_privileged_critic", False)) else None
    want_subset = (
        True if bool(getattr(args, "enable_subset_scorer", False)) else None
    )
    reward_mode = str(args.reward_mode)
    shop_ent_mult = float(args.shop_ent_mult)
    combat_ent_mult = float(args.combat_ent_mult)
    if not math.isfinite(shop_ent_mult) or shop_ent_mult < 0.0:
        raise ValueError(f"--shop-ent-mult must be finite and >= 0, got {shop_ent_mult}")
    if not math.isfinite(combat_ent_mult) or combat_ent_mult < 0.0:
        raise ValueError(f"--combat-ent-mult must be finite and >= 0, got {combat_ent_mult}")
    if reward_mode in ("pure_progress_win", "convex_progress_win") and shop_ent_mult > 1.0:
        raise ValueError(
            f"--reward-mode {reward_mode} requires --shop-ent-mult <= 1.0 "
            f"(got {shop_ent_mult})"
        )
    freeze_macro_trunk = bool(getattr(args, "freeze_macro_trunk", False))
    if freeze_macro_trunk and not bool(getattr(args, "enable_subset_scorer", False)):
        raise ValueError(
            "--freeze-macro-trunk requires --enable-subset-scorer (subset heads are the only actor parameters unfrozen after burn-in)"
        )
    print(
        f"[config] reward_mode={reward_mode} shop_ent_mult={shop_ent_mult:.6g} "
        f"combat_ent_mult={combat_ent_mult:.6g} "
        f"subset_ent_coef={float(getattr(args, 'subset_ent_coef', 0.0)):.6g} "
        f"policy_head_mode={requested_head_mode} "
        f"enable_subset_scorer={bool(getattr(args, 'enable_subset_scorer', False))} "
        f"freeze_macro_trunk={freeze_macro_trunk} "
        f"amp_bf16={bool(getattr(args, 'amp_bf16', False))} "
        f"pipelined_rollout={bool(getattr(args, 'pipelined_rollout', False))} "
        f"play_score_prior_init={float(getattr(args, 'play_score_prior_init', 0.0)):.6g}",
        flush=True,
    )
    input_checkpoint = resolve_input_checkpoint(args)
    play_score_prior_init = float(getattr(args, "play_score_prior_init", 0.0))
    if not math.isfinite(play_score_prior_init) or play_score_prior_init < 0.0:
        raise ValueError(
            f"--play-score-prior-init must be finite and >= 0, got {play_score_prior_init}"
        )
    want_post_readout = bool(getattr(args, "use_post_readout_queries", False))
    want_num_queries = int(getattr(args, "num_readout_queries", 4) or 4)
    want_split_heads = bool(getattr(args, "use_split_phase_heads", False))
    want_readout_fuse = getattr(args, "readout_fuse_mode", None)
    want_physics_skip = bool(getattr(args, "use_physics_skip", False))
    want_physics_skip_dim = int(
        getattr(args, "physics_skip_dim", PHYSICS_SUMMARY_DIM) or PHYSICS_SUMMARY_DIM
    )
    want_nonlinear_skip = bool(getattr(args, "use_nonlinear_physics_skip", False))
    want_ctx_cond_skip = bool(
        getattr(args, "use_context_conditioned_physics_skip", False)
    )
    want_aux_surv = bool(getattr(args, "use_aux_survival_head", False))
    want_p_win_head = bool(getattr(args, "use_p_win_head", False))
    if (
        want_p_win_head
        and float(getattr(args, "p_win_coef", 0.0) or 0.0) > 0.0
        and not bool(getattr(args, "stop_on_win", False))
        and not bool(getattr(args, "allow_endless_pwin_label", False))
    ):
        raise ValueError(
            "--use-p-win-head with --p-win-coef > 0 requires --stop-on-win "
            "(to prevent Endless deaths from mislabeling Ante-8 wins as 0); "
            "pass --allow-endless-pwin-label to override explicitly."
        )
    if bool(getattr(args, "init_from_ema", False)) and bool(
        getattr(args, "resume_partial", False)
    ):
        raise ValueError("--init-from-ema and --resume-partial cannot be used together.")
    want_p_win_grad_scale = float(
        getattr(args, "p_win_trunk_grad_scale", 1.0)
        if getattr(args, "p_win_trunk_grad_scale", None) is not None
        else 1.0
    )
    want_mean_pool_skip = bool(getattr(args, "use_mean_pool_readout_skip", False))
    want_l2_skip = bool(getattr(args, "use_l2_readout_skip", False))
    p_win_lr_mult = float(getattr(args, "p_win_lr_mult", 1.0) or 1.0)
    skip_lr_mult = float(getattr(args, "skip_lr_mult", 1.0) or 1.0)
    skip_weight_decay_arg = getattr(args, "skip_weight_decay", None)
    want_separate_skip = bool(
        want_physics_skip
        and (abs(skip_lr_mult - 1.0) > 1e-12 or skip_weight_decay_arg is not None)
    )
    want_dual_priv = bool(getattr(args, "use_dual_privileged_critic", False))
    if want_physics_skip or want_dual_priv:
        want_split_heads = True
    if input_checkpoint is None:
        model, cfg, stats, value_mean, value_std, online_state = init_fresh_token_model(
            device=device,
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False)),
            use_privileged_critic=bool(getattr(args, "use_privileged_critic", False)),
            num_layers=4,
            obs_version=requested_version,
            policy_head_mode=requested_head_mode,
            play_score_prior_init=play_score_prior_init,
            critic_mode=str(getattr(args, "critic_mode", "scalar") or "scalar"),
            critic_num_bins=int(getattr(args, "critic_num_bins", 51) or 51),
            critic_sigma_ratio=float(getattr(args, "critic_sigma_ratio", 0.75) or 0.75),
            critic_vmin=(0.0 if value_v_min_arg is None else float(value_v_min_arg)),
            critic_vmax=1.0,
            use_post_readout_queries=want_post_readout,
            num_readout_queries=want_num_queries,
            use_split_phase_heads=want_split_heads,
            readout_fuse_mode=str(want_readout_fuse or "add"),
            use_physics_skip=want_physics_skip,
            physics_skip_dim=want_physics_skip_dim,
            separate_physics_skip_heads=want_separate_skip,
            use_nonlinear_physics_skip=want_nonlinear_skip,
            use_context_conditioned_physics_skip=want_ctx_cond_skip,
            use_aux_survival_head=want_aux_surv,
            use_p_win_head=want_p_win_head,
            p_win_trunk_grad_scale=want_p_win_grad_scale,
            use_mean_pool_readout_skip=want_mean_pool_skip,
            use_l2_readout_skip=want_l2_skip,
            use_dual_privileged_critic=want_dual_priv,
        )
        print(
            f"[init] fresh random-init entity_token {requested_version} "
            f"num_layers={cfg.get('num_layers')} d_model={cfg.get('d_model')} "
            f"policy_head_mode={cfg.get('policy_head_mode')} "
            f"critic_mode={cfg.get('critic_mode')} "
            f"enable_subset_scorer={cfg.get('enable_subset_scorer')} "
            f"play_score_prior_init={cfg.get('play_score_prior_init')}",
            flush=True,
        )
    else:
        allow_v8_to_v9 = bool(getattr(args, "allow_v8_to_v9_warmstart", False))
        model, cfg, stats, value_mean, value_std, online_state = load_token_checkpoint(
            input_checkpoint,
            device=device,
            dropout=0.0,
            use_privileged_critic=want_priv,
            enable_subset_scorer=want_subset,
            policy_head_mode=requested_head_mode,
            play_score_prior_init=(
                play_score_prior_init if play_score_prior_init > 0.0 else None
            ),
            allow_v8_to_v9_warmstart=allow_v8_to_v9,
            target_obs_version=requested_version,
            use_post_readout_queries=True if want_post_readout else None,
            num_readout_queries=want_num_queries if want_post_readout else None,
            use_split_phase_heads=True if want_split_heads else None,
            readout_fuse_mode=(
                str(want_readout_fuse) if want_readout_fuse is not None else None
            ),
            use_physics_skip=True if want_physics_skip else None,
            physics_skip_dim=(
                want_physics_skip_dim if want_physics_skip else None
            ),
            separate_physics_skip_heads=True if want_separate_skip else None,
            use_nonlinear_physics_skip=True if want_nonlinear_skip else None,
            use_context_conditioned_physics_skip=(
                True if want_ctx_cond_skip else None
            ),
            use_aux_survival_head=True if want_aux_surv else None,
            use_p_win_head=True if want_p_win_head else None,
            p_win_trunk_grad_scale=(
                want_p_win_grad_scale
                if getattr(args, "p_win_trunk_grad_scale", None) is not None
                else None
            ),
            use_mean_pool_readout_skip=True if want_mean_pool_skip else None,
            use_l2_readout_skip=True if want_l2_skip else None,
            use_dual_privileged_critic=True if want_dual_priv else None,
            value_v_min=value_v_min_arg,
            allow_value_support_transition=True,
            use_ema=bool(getattr(args, "init_from_ema", False)),
        )
        ensure_obs_version_match(
            cfg,
            requested_version,
            source=str(input_checkpoint),
            allow_v8_to_v9_warmstart=allow_v8_to_v9,
        )
        warm_info = apply_warmstart_shrink_perturb(
            model,
            alpha=float(getattr(args, "warmstart_shrink_alpha", 1.0)),
            perturb_std=float(getattr(args, "warmstart_perturb_std", 0.0)),
            seed=int(getattr(args, "warmstart_perturb_seed", 0)),
        )
        if (
            float(getattr(args, "warmstart_shrink_alpha", 1.0)) != 1.0
            or float(getattr(args, "warmstart_perturb_std", 0.0)) > 0.0
        ):
            print(
                f"[init] warmstart shrink={float(getattr(args, 'warmstart_shrink_alpha', 1.0))} "
                f"perturb_std={float(getattr(args, 'warmstart_perturb_std', 0.0))} "
                f"modified={warm_info['modified_weights']} "
                f"protected={warm_info['protected_weights']}",
                flush=True,
            )
    cfg["use_physics_skip"] = bool(getattr(model, "use_physics_skip", False))
    cfg["physics_skip_dim"] = int(getattr(model, "physics_skip_dim", 0) or 0)
    cfg["separate_physics_skip_heads"] = bool(
        getattr(model, "separate_physics_skip_heads", False)
    )
    cfg["use_nonlinear_physics_skip"] = bool(
        getattr(model, "use_nonlinear_physics_skip", False)
    )
    cfg["use_context_conditioned_physics_skip"] = bool(
        getattr(model, "use_context_conditioned_physics_skip", False)
    )
    cfg["use_aux_survival_head"] = bool(
        getattr(model, "use_aux_survival_head", False)
    )
    cfg["use_p_win_head"] = bool(getattr(model, "use_p_win_head", False))
    cfg["p_win_trunk_grad_scale"] = float(
        getattr(model, "p_win_trunk_grad_scale", 1.0)
    )
    cfg["use_mean_pool_readout_skip"] = bool(
        getattr(model, "use_mean_pool_readout_skip", False)
    )
    cfg["use_l2_readout_skip"] = bool(
        getattr(model, "use_l2_readout_skip", False)
    )
    cfg["use_dual_privileged_critic"] = bool(
        getattr(model, "use_dual_privileged_critic", False)
    )
    if bool(getattr(model, "use_dual_privileged_critic", False)):
        cfg["priv_dim"] = int(getattr(model, "priv_dim", PRIV_DIM))
    cfg["deck"] = str(getattr(args, "deck", "b_red") or "b_red")
    cfg["back"] = getattr(args, "back", None)
    cfg["critic_vmin"] = float(getattr(model, "critic_vmin", 0.0))
    cfg["critic_vmax"] = float(getattr(model, "critic_vmax", 1.0))
    cfg["value_v_min"] = cfg["critic_vmin"]
    cfg["value_v_max"] = cfg["critic_vmax"]
    value_transition_meta: dict[str, Any] = (
        dict(online_state.get("value_support_transition") or {})
        if isinstance(online_state, dict)
        else {}
    )
    value_transition_pending = bool(
        value_transition_meta.get("pending", False)
        and getattr(model, "critic_mode", "scalar") == "hl_gauss"
    )
    if value_transition_meta:
        print(
            f"[value-support] transition_pending={value_transition_pending} "
            f"old=[{value_transition_meta.get('old_v_min')},{value_transition_meta.get('old_v_max')}] "
            f"new=[{value_transition_meta.get('new_v_min')},{value_transition_meta.get('new_v_max')}] "
            f"source={value_transition_meta.get('checkpoint_support_source')}",
            flush=True,
        )
    pointer_mode = bool(getattr(model, "policy_head_mode", "") == "pointer_v1")
    if pointer_mode != bool(requested_head_mode == "pointer_v1"):
        raise RuntimeError(
            f"policy_head_mode mismatch: model is {getattr(model, 'policy_head_mode', None)!r} "
            f"but requested {requested_head_mode!r}"
        )
    if pointer_mode:
        if not bool(getattr(model, "enable_subset_scorer", False)):
            raise RuntimeError("pointer_v1 model requires enable_subset_scorer=True")
        cfg["policy_head_mode"] = "pointer_v1"
        cfg["enable_subset_scorer"] = True
    # Training precision is controlled explicitly by --amp-bf16 (default fp32).
    # Disable the config-level encoder autocast so rollout/GAE stay fp32 and only
    # PPO minibatch forward/loss uses autocast(bfloat16) when requested.
    if hasattr(model, "use_bf16_autocast"):
        model.use_bf16_autocast = False
    if bool(getattr(args, "enable_subset_scorer", False)):
        if not model.enable_subset_scorer:
            raise RuntimeError("--enable-subset-scorer requested but model has no subset scorer")
        cfg["enable_subset_scorer"] = True
    warm_start_meta = online_state.get("warm_start")
    if bool(getattr(args, "reset_online_state", False)):
        online_state = {}
    value_scale_before = (float(value_mean), float(value_std))
    value_std_override_arg = getattr(args, "value_std_override", None)
    value_mean_override_arg = getattr(args, "value_mean_override", None)
    if value_mean_override_arg is not None:
        value_mean = float(value_mean_override_arg)
    if value_std_override_arg is not None:
        value_std = float(value_std_override_arg)
        if not math.isfinite(value_std) or abs(value_std) < 1e-6:
            raise ValueError(f"invalid --value-std-override: {value_std}")
    value_std_dynamic = False
    value_std_state: dict[str, Any] | None = None
    if value_std_override_arg is None:
        if input_checkpoint is None:
            # Fresh random critic: adapt reward normalization to the observed raw
            # discounted-return std instead of freezing an arbitrary unit scale.
            value_std_dynamic = True
            value_std_state = {}
        elif isinstance(online_state, dict) and bool(
            online_state.get("value_std_dynamic", False)
        ):
            saved_state = online_state.get("value_std_state")
            if isinstance(saved_state, dict):
                value_std_dynamic = True
                value_std_state = {
                    str(k): float(v)
                    for k, v in saved_state.items()
                    if isinstance(v, (int, float))
                }
                saved_std = value_std_state.get("std")
                if (
                    saved_std is not None
                    and math.isfinite(float(saved_std))
                    and float(saved_std) >= 1.0e-3
                ):
                    value_std = float(saved_std)
    if getattr(model, "critic_mode", "scalar") == "hl_gauss":
        # HL-Gauss predicts win probability directly in [0, 1]; never standardize targets.
        value_std_dynamic = False
        value_std_state = None
        value_mean = 0.0
        value_std = 1.0
        print(
            f"[value-scale] critic_mode=hl_gauss bins={model.critic_num_bins} "
            f"support=[{model.critic_vmin},{model.critic_vmax}] "
            f"sigma_ratio={model.critic_sigma_ratio} value_mean=0 value_std=1",
            flush=True,
        )
    elif value_std_dynamic:
        print(
            f"[value-scale] dynamic_return_std=True value_std={value_std:.6g} "
            f"value_mean={value_mean:.6g} min_std=0.001",
            flush=True,
        )
    elif (float(value_mean), float(value_std)) != value_scale_before:
        print(
            f"[value-scale] override mean/std {value_scale_before[0]:.6g}/"
            f"{value_scale_before[1]:.6g} -> {value_mean:.6g}/{value_std:.6g}",
            flush=True,
        )
    if model.use_privileged_critic:
        cfg["use_privileged_critic"] = True
        cfg["priv_dim"] = int(model.priv_dim)
        cfg["critic_hidden_dim"] = int(model.critic_hidden_dim)
    if bool(args.detach_value_trunk):
        model.detach_value_trunk = True
        cfg["detach_value_trunk"] = True
    reset_critic_head_requested = bool(getattr(args, "reset_critic_head", False))
    if reset_critic_head_requested:
        reset_critic_head(model)
        print(
            "[critic-reset] reinitialized value_head"
            + (" + critic_mlp" if model.critic_mlp is not None else "")
            + " only; encoder/policy/subset weights untouched",
            flush=True,
        )
    burnin_cycles = int(getattr(args, "critic_burnin_cycles", 0) or 0)
    if burnin_cycles < 0:
        raise ValueError(f"--critic-burnin-cycles must be >= 0, got {burnin_cycles}")
    critic_warmup_done = int(
        online_state.get("critic_warmup_updates_done", 0)
        if isinstance(online_state, dict)
        else 0
    )
    critic_warmup_remaining = max(0, int(critic_warmup_total) - int(critic_warmup_done))
    if critic_warmup_total > 0:
        print(
            f"[critic-warmup] updates_total={critic_warmup_total} "
            f"remaining={critic_warmup_remaining}",
            flush=True,
        )
    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = build_ppo_optimizer(
        model,
        lr=float(args.lr),
        device=device,
        skip_lr_mult=skip_lr_mult,
        skip_weight_decay=skip_weight_decay_arg,
        p_win_lr_mult=p_win_lr_mult,
        base_weight_decay=0.0,
    )
    if len(optimizer.param_groups) > 1:
        grp_desc = " ".join(
            f"g{gi}(lr={g['lr']:.3e},mult={float(g.get('lr_mult', 1.0)):g},wd={float(g['weight_decay']):g},n={len(g['params'])})"
            for gi, g in enumerate(optimizer.param_groups)
        )
        print(
            f"[optimizer] split param_groups={len(optimizer.param_groups)} {grp_desc}",
            flush=True,
        )
    resume_cycle_base = 0
    if bool(getattr(args, "resume_partial", False)) and input_checkpoint is not None and input_checkpoint.exists():
        resume_meta = load_training_resume_state(input_checkpoint)
        if resume_meta.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(resume_meta["optimizer_state_dict"])
                print("[resume-partial] restored optimizer_state_dict", flush=True)
            except Exception as exc:
                print(
                    f"[resume-partial] optimizer_state_dict ignored: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        if restore_rng_state(resume_meta.get("rng_state")):
            print("[resume-partial] restored rng_state", flush=True)
        if resume_meta.get("cycle") is not None:
            resume_cycle_base = max(0, int(resume_meta["cycle"]))
        if "ppo_cycle" not in online_state and resume_meta.get("global_cycle") is not None:
            online_state["ppo_cycle"] = int(resume_meta["global_cycle"])
        if "ppo_cycle" not in online_state and resume_meta.get("cycle") is not None:
            online_state["ppo_cycle"] = int(resume_meta["cycle"])
    effective_cycles = max(
        0,
        int(args.cycles) - resume_cycle_base
        if bool(getattr(args, "resume_partial", False))
        else int(args.cycles),
    )
    if resume_cycle_base > 0 and effective_cycles != int(args.cycles):
        print(
            f"[resume-partial] cycle={resume_cycle_base}/{args.cycles}; "
            f"running remaining {effective_cycles} cycles",
            flush=True,
        )
    runtime_cfg = resolve_runtime_microbatch(model=model, args=args, device=device)
    runtime_cfg["auto_hw"] = getattr(args, "_auto_hw_record", None)
    use_pinned_rollout = bool(runtime_cfg["pin_memory"])
    print(
        "[runtime] "
        f"device={runtime_cfg['device']} "
        f"free_vram_gb={runtime_cfg['free_vram_gb']} "
        f"total_vram_gb={runtime_cfg['total_vram_gb']} "
        f"microbatch_size={runtime_cfg['microbatch_size']} "
        f"accum_steps={runtime_cfg['accum_steps']} "
        f"rollout_buffer={runtime_cfg['rollout_buffer']} "
        f"non_blocking_staging={runtime_cfg['non_blocking_staging']} "
        f"bf16_autocast={runtime_cfg['bf16_autocast']} "
        f"cuda_mem_fraction={runtime_cfg['cuda_mem_fraction']}",
        flush=True,
    )
    if runtime_cfg["probe"]:
        print(f"[runtime] microbatch_probe={runtime_cfg['probe']}", flush=True)
    teacher_device = torch.device(getattr(args, "teacher_device", "cpu"))
    kl_anchor_checkpoint = getattr(args, "kl_anchor_checkpoint", None)
    anchor_model = None
    if kl_anchor_checkpoint is not None:
        anchor_model, _anchor_cfg, _anchor_stats, _am, _av, _ast = load_token_checkpoint(
            Path(kl_anchor_checkpoint), device=device, dropout=0.0
        )
        if bool(getattr(anchor_model, "use_physics_skip", False)) and not bool(
            getattr(model, "use_physics_skip", False)
        ):
            raise ValueError(
                "--kl-anchor-checkpoint uses use_physics_skip=True but learner model does "
                "not; rollout physics_summary layout would be missing"
            )
        ensure_obs_version_match(
            _anchor_cfg, requested_version, source=str(kl_anchor_checkpoint)
        )
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)
        teacher_policy = None
        full_head_kl = bool(
            getattr(anchor_model, "enable_subset_scorer", False)
            and getattr(model, "enable_subset_scorer", False)
        )
        kl_target_desc = (
            "macro+play_subset+disc_subset+pointer_entity"
            if (
                full_head_kl
                and getattr(anchor_model, "policy_head_mode", "") == "pointer_v1"
                and getattr(model, "policy_head_mode", "") == "pointer_v1"
            )
            else (
                "macro+play_subset+disc_subset"
                if full_head_kl
                else "36-macro policy_logits only"
            )
        )
        print(
            f"[kl-anchor] asymmetric_macro_kl_only={not full_head_kl} "
            f"full_head_kl={full_head_kl} "
            f"anchor={Path(kl_anchor_checkpoint)} kl_beta0={float(args.kl_beta0):.6g} "
            f"kl_target={kl_target_desc} subset_scorer_kl={full_head_kl} "
            "mlp_teacher_loaded=False",
            flush=True,
        )
    else:
        # PureWin / zero-KL PPO does not need MLP teacher logits; skip teacher loading.
        teacher_policy = (
            None
            if float(getattr(args, "kl_beta0", 0.0)) <= 0.0
            else make_teacher(args, teacher_device)
        )
    asymmetric_macro_kl_only = bool(
        anchor_model is not None
        and not (
            getattr(anchor_model, "enable_subset_scorer", False)
            and getattr(model, "enable_subset_scorer", False)
        )
    )
    mlp_teacher_loaded = bool(teacher_policy is not None)
    hard_seeds = load_hard_seeds(getattr(args, "hard_seeds", None))
    stake_mixture = parse_stake_mixture(getattr(args, "stake_mixture", None))
    plr_manager = None
    plr_restored = False
    if bool(getattr(args, "enable_plr", False)):
        from balatro_fsd.training.plr import PLRBatchManager, PrioritizedLevelReplayBuffer

        if hard_seeds:
            raise ValueError(
                "--enable-plr schedules explicit (seed, stake) resets and is "
                "incompatible with --hard-seeds"
            )
        plr_seed_prefix = str(getattr(args, "seed_prefix", ""))
        effective_stake_mixture = (
            list(stake_mixture)
            if stake_mixture
            else [(int(args.stake), 1.0)]
        )
        plr_capacity_arg = getattr(args, "plr_capacity", None)
        plr_effective_capacity = int(
            plr_capacity_arg
            if plr_capacity_arg is not None
            else getattr(args, "plr_buffer_size", 4096)
        )
        plr_temp_alias = getattr(args, "plr_temp", None)
        plr_effective_temperature = float(
            plr_temp_alias
            if plr_temp_alias is not None
            else getattr(args, "plr_temperature", 1.0)
        )
        plr_warmup_arg = getattr(args, "plr_warmup_seeds", None)
        plr_effective_warmup = int(
            plr_warmup_arg
            if plr_warmup_arg is not None
            else getattr(args, "plr_ready_size", 512)
        )
        plr_stratified = bool(getattr(args, "plr_stratified", False))
        plr_max_replays = int(getattr(args, "plr_max_replays", 8))
        plr_score_mode = str(getattr(args, "plr_score_mode", "abs_gae"))
        plr_buffer = PrioritizedLevelReplayBuffer(
            capacity=plr_effective_capacity,
            staleness_coef=float(getattr(args, "plr_staleness_coef", 0.30)),
            temperature=plr_effective_temperature,
            ready_size=plr_effective_warmup,
            allowed_prefix=plr_seed_prefix,
            max_replays=plr_max_replays,
        )
        plr_manager = PLRBatchManager(
            buffer=plr_buffer,
            seed_prefix=plr_seed_prefix,
            stake_mixture=effective_stake_mixture,
            replay_prob=float(getattr(args, "plr_replay_prob", 0.30)),
            seed=int(args.seed) + 7919,
            stratified=plr_stratified,
            capacity=plr_effective_capacity,
            warmup_seeds=plr_effective_warmup,
            max_replays=plr_max_replays,
            score_mode=plr_score_mode,
        )
        if online_state.get("plr"):
            plr_manager.load_state_dict(online_state["plr"])
            plr_restored = True
        plr_per_stake_cap = (
            max(1, plr_effective_capacity // len(plr_manager.buffers))
            if plr_manager.buffers is not None and plr_manager.buffers
            else plr_effective_capacity
        )
        plr_per_stake_warmup = (
            max(1, plr_effective_warmup // len(plr_manager.buffers))
            if plr_manager.buffers is not None and plr_manager.buffers
            else plr_effective_warmup
        )
        print(
            "[plr] "
            f"enabled=True restored={plr_restored} seed_prefix={plr_seed_prefix} "
            f"stratified={plr_stratified} score_mode={plr_score_mode} "
            f"max_replays={plr_max_replays} "
            f"buffer={plr_manager.total_buffer_size}/{plr_manager.total_capacity} "
            f"per_stake_capacity={plr_per_stake_cap} "
            f"ready_size={plr_manager.total_ready_size} "
            f"per_stake_warmup={plr_per_stake_warmup} "
            f"replay_prob={plr_manager.replay_prob:.3g} "
            f"staleness_coef={plr_buffer.staleness_coef:.3g} "
            f"temp={plr_buffer.temperature:.3g} "
            f"stake_mix={plr_manager.stake_mixture} "
            f"next_seed_counter={plr_manager.next_seed_counter}",
            flush=True,
        )

    warm_start_meta = online_state.get("warm_start")
    critic_cycle = int(online_state.get("critic_cycle", 0))
    ppo_cycle = int(online_state.get("ppo_cycle", 0))
    next_seed = int(
        args.seed_start if args.reset_seed else online_state.get("next_seed", args.seed_start)
    )
    schedule = TeacherKlSchedule(
        beta0=float(args.kl_beta0),
        decay_fraction=float(args.kl_decay_fraction),
        hard_cutoff=float(args.kl_hard_cutoff),
        stable_approx_kl=float(args.kl_stable_approx_kl),
        stable_ev=float(args.kl_stable_ev),
        min_beta=float(getattr(args, "kl_min_beta", 0.0) or 0.0),
    )
    if online_state.get("schedule"):
        old = TeacherKlSchedule.from_state_dict(online_state["schedule"])
        schedule.decay_started = old.decay_started
        schedule.decay_start_progress = old.decay_start_progress
    kl_kickstart_steps = int(getattr(args, "kl_kickstart_steps", 0) or 0)
    kl_kickstart_steps_done = int(online_state.get("kl_kickstart_steps_done", 0) or 0)
    shop_ent_target = float(getattr(args, "shop_ent_target", 0.0) or 0.0)
    shop_ent_lr = float(getattr(args, "shop_ent_lr", 0.25) or 0.25)
    base_shop_ent_mult = float(getattr(args, "shop_ent_mult", 1.0))
    shop_ent_mult_max = max(
        base_shop_ent_mult, float(getattr(args, "shop_ent_mult_max", 6.0) or 6.0)
    )
    effective_shop_ent_mult = (
        min(
            shop_ent_mult_max,
            max(
                base_shop_ent_mult,
                float(online_state.get("effective_shop_ent_mult", base_shop_ent_mult)),
            ),
        )
        if shop_ent_target > 0.0
        else base_shop_ent_mult
    )
    sub_ent_target_floor = max(
        float(getattr(args, "sub_ent_target_floor", 0.0) or 0.0),
        float(getattr(args, "subset_ent_floor", 0.0) or 0.0),
    )
    sub_ent_boost = float(getattr(args, "subset_ent_boost", 1.0) or 1.0)
    sub_ent_target_ceil = float(getattr(args, "sub_ent_target_ceil", 0.0) or 0.0)
    sub_ent_lr = float(getattr(args, "sub_ent_lr", 0.15) or 0.15)
    base_sub_ent_coef = float(getattr(args, "subset_ent_coef", 0.002))
    sub_ent_band_active = sub_ent_target_floor > 0.0 or sub_ent_target_ceil > 0.0
    if sub_ent_target_ceil > 0.0:
        sub_ent_coef_min = max(0.0, 0.05 * base_sub_ent_coef)
        boost_scale = 15.0 * (sub_ent_boost / 2.0) if sub_ent_boost > 1.0 else 3.0
        sub_ent_coef_max = min(
            float(getattr(args, "sub_ent_coef_max", 0.02) or 0.02),
            max(base_sub_ent_coef, boost_scale * base_sub_ent_coef),
        )
    else:
        sub_ent_coef_min = base_sub_ent_coef
        sub_ent_coef_max = max(
            base_sub_ent_coef, float(getattr(args, "sub_ent_coef_max", 0.02) or 0.02)
        )
    effective_subset_ent_coef = (
        min(
            sub_ent_coef_max,
            max(
                sub_ent_coef_min,
                float(online_state.get("effective_subset_ent_coef", base_sub_ent_coef)),
            ),
        )
        if sub_ent_band_active
        else base_sub_ent_coef
    )
    ema_decay = float(getattr(args, "ema_decay", 0.0) or 0.0)
    if not (0.0 <= ema_decay < 1.0):
        raise ValueError(f"--ema-decay must be in [0.0, 1.0), got {ema_decay}")
    ema_state_dict: dict[str, torch.Tensor] | None = None
    ema_warmup_keys: set[str] = set()
    ema_warmup_step = int(online_state.get("ema_warmup_step", 0) or 0)
    if ema_decay > 0.0:
        loaded_ema: dict[str, torch.Tensor] | None = None
        if input_checkpoint is not None and input_checkpoint.exists():
            raw_ckpt_ema = torch.load(
                input_checkpoint, map_location="cpu", weights_only=True
            )
            model_sd = model.state_dict()
            ref_sd = (
                raw_ckpt_ema.get("ema_state_dict")
                if bool(getattr(args, "init_from_ema", False))
                and isinstance(raw_ckpt_ema.get("ema_state_dict"), dict)
                else raw_ckpt_ema.get("state_dict")
            )
            if isinstance(ref_sd, dict):
                ema_warmup_keys = {k for k in model_sd.keys() if k not in ref_sd}
                if ema_warmup_keys:
                    ema_warmup_step = 0
                    print(
                        f"[ema-warmup] detected {len(ema_warmup_keys)} newly initialized "
                        f"tensors (fast warmup ramp active): {sorted(ema_warmup_keys)[:6]}",
                        flush=True,
                    )
            if (
                not bool(getattr(args, "reset_online_state", False))
                and not bool(getattr(args, "init_from_ema", False))
            ):
                cand_ema = raw_ckpt_ema.get("ema_state_dict")
                if (
                    isinstance(cand_ema, dict)
                    and set(cand_ema.keys()) == set(model_sd.keys())
                    and all(
                        isinstance(cand_ema[k], torch.Tensor)
                        and tuple(cand_ema[k].shape) == tuple(model_sd[k].shape)
                        for k in model_sd
                    )
                ):
                    loaded_ema = {
                        k: cand_ema[k].detach().to(device=device, dtype=model_sd[k].dtype).clone()
                        for k in model_sd
                    }
            del raw_ckpt_ema
        if loaded_ema is not None:
            ema_state_dict = loaded_ema
        else:
            ema_state_dict = {
                k: v.detach().to(device=device).clone()
                for k, v in model.state_dict().items()
            }
        prev_warm_keys = online_state.get("ema_warmup_keys")
        if not ema_warmup_keys and isinstance(prev_warm_keys, list) and ema_warmup_step < 5000:
            ema_warmup_keys = {str(k) for k in prev_warm_keys if str(k) in ema_state_dict}
    exit_dataset_path = getattr(args, "exit_dataset", None)
    _exit_c0_raw = getattr(args, "exit_coef", None)
    _exit_cf_raw = getattr(args, "exit_coef_final", None)
    _exit_wu_raw = getattr(args, "exit_warmup_cycles", None)
    _exit_an_raw = getattr(args, "exit_anneal_cycles", None)
    _exit_bs_raw = getattr(args, "exit_batch_size", None)
    exit_coef_0 = float(0.0 if _exit_c0_raw is None else _exit_c0_raw)
    exit_coef_final = float(0.04 if _exit_cf_raw is None else _exit_cf_raw)
    exit_warmup_cycles = int(10 if _exit_wu_raw is None else _exit_wu_raw)
    exit_anneal_cycles = int(1200 if _exit_an_raw is None else _exit_an_raw)
    exit_batch_cfg = int(256 if _exit_bs_raw is None else _exit_bs_raw)
    exit_dataset: ExitDistillationDataset | None = None
    if bool(getattr(args, "reset_exit_schedule", False)):
        exit_cycle_idx = 0
        prev_exit_acc = 0.0
        prev_sub_ent = None
        print(
            "[exit-distill] reset_exit_schedule=True (exit_cycle_idx=0, prev_exit_acc=0.0, prev_sub_ent=None)",
            flush=True,
        )
    else:
        exit_cycle_idx = int(
            0
            if online_state.get("exit_cycle_idx") is None
            else online_state["exit_cycle_idx"]
        )
        prev_exit_acc = (
            float(online_state["prev_exit_acc"])
            if online_state.get("prev_exit_acc") is not None
            else None
        )
        prev_sub_ent = (
            float(online_state["prev_sub_ent"])
            if online_state.get("prev_sub_ent") is not None
            else None
        )
    _exit_rng_seed = (
        int(getattr(args, "seed", 0) or 0)
        + 38001
        + int(online_state.get("ppo_cycle", 0) or 0) * 997
        + int(exit_cycle_idx) * 31
    )
    exit_rng = np.random.default_rng(_exit_rng_seed)
    if exit_dataset_path and exit_coef_0 > 0.0:
        exit_seed_max_raw = getattr(
            args, "exit_seed_max_index", EXIT_TRAIN_MAX_INDEX
        )
        exit_seed_max_index = (
            EXIT_TRAIN_MAX_INDEX
            if exit_seed_max_raw is None
            else int(exit_seed_max_raw)
        )
        exit_dataset = ExitDistillationDataset(
            exit_dataset_path,
            weights=getattr(args, "exit_dataset_weights", None),
            recent_k=getattr(args, "exit_dataset_recent_k", None),
            balanced_sampling=bool(
                getattr(args, "exit_balanced_sampling", False)
            ),
            exit_seed_max_index=exit_seed_max_index,
        )
        source_label = (
            ",".join(p.name for p in exit_dataset.npz_paths)
            if len(exit_dataset.npz_paths) > 1
            else exit_dataset.npz_path.name
        )
        print(
            f"[exit-distill] loaded n={exit_dataset.size} path={source_label} "
            f"sources={len(exit_dataset.npz_paths)} "
            f"balanced={bool(exit_dataset.balanced_sampling)} "
            f"beta={exit_coef_0:g}->{exit_coef_final:g} warmup={exit_warmup_cycles} "
            f"anneal={exit_anneal_cycles} batch={exit_batch_cfg} "
            f"resume_cycle={exit_cycle_idx} rng_seed={_exit_rng_seed}",
            flush=True,
        )
    gae_lambda_combat = getattr(args, "gae_lambda_combat", None)
    gae_lambda_macro = getattr(args, "gae_lambda_macro", None)
    ppo_last_metrics = online_state.get("ppo_last_metrics")
    hashes_prev = model_weight_hashes(model)
    actor_before_all = hashes_prev["actor"]
    gae_lambda_combat = getattr(args, "gae_lambda_combat", None)
    gae_lambda_macro = getattr(args, "gae_lambda_macro", None)
    macro_trunk_hash_before_all = hashes_prev["macro_trunk"]
    subset_hash_before_all = hashes_prev["subset"]
    records: list[dict[str, Any]] = []
    t0 = time.monotonic()
    milestone_state: dict[str, Any] = {
        "last_time": time.monotonic(),
        "last_cycle": int(ppo_cycle),
    }
    env_prefix = f"{args.seed_prefix}C{ppo_cycle}_"
    run_hard_seeds = (
        rotate_hard_seeds(hard_seeds, ppo_cycle, int(args.n_envs)) if hard_seeds else None
    )
    steering_log_path = Path(
        args.steering_log
        if getattr(args, "steering_log", None) is not None
        else args.out.with_suffix(".steering.jsonl")
    )
    steering_log_path.parent.mkdir(parents=True, exist_ok=True)
    prev_stake_totals = _empty_stake_bucket_totals()

    if value_transition_pending:
        probe_batch = _collect_value_support_probe_batch(
            model=model,
            args=args,
            device=device,
            reward_cfg=reward_cfg,
            requested_version=requested_version,
            pointer_mode=bool(pointer_mode),
            probe_prefix=f"{env_prefix}VSPROBE_",
            stake_mixture=stake_mixture,
            probe_seed=int(getattr(args, "seed", 0) or 0) + 930_000 + int(ppo_cycle),
        )
        value_transition_pending, value_transition_meta = (
            _reproject_pending_value_support(
                model=model,
                online_state=online_state,
                transition_meta=value_transition_meta,
                pending=value_transition_pending,
                probe_batch=probe_batch,
                device=device,
                steps=200,
                lr=5.0e-3,
                log_label="safe_reprojection",
            )
        )

    async_requested = bool(getattr(args, "async_ring_buffer", False))
    async_fallback_reason: str | None = None
    if async_requested:
        if plr_manager is not None:
            async_fallback_reason = "plr_enabled"
        elif teacher_policy is not None:
            async_fallback_reason = "teacher_policy_enabled"
    async_active = bool(async_requested and async_fallback_reason is None)
    pipeline_requested = bool(getattr(args, "pipelined_rollout", False))
    pipeline_fallback_reason: str | None = None
    if pipeline_requested:
        if async_active:
            pipeline_fallback_reason = "async_ring_buffer_active"
        elif plr_manager is not None:
            pipeline_fallback_reason = "plr_enabled"
        elif teacher_policy is not None:
            pipeline_fallback_reason = "teacher_policy_enabled"
    pipeline_active = bool(
        pipeline_requested
        and not async_active
        and pipeline_fallback_reason is None
    )

    rollout_state: NativeTokenRolloutState | None = None
    if not async_active:
        rollout_state = NativeTokenRolloutState(
            n_envs=int(args.n_envs),
            n_threads=int(args.n_threads),
            stake=int(args.stake),
            seed_prefix=env_prefix,
            max_steps=int(args.max_steps),
            reward_mode=str(args.reward_mode),
            reward_cfg=reward_cfg,
            hard_seeds=run_hard_seeds,
            stop_on_win=bool(args.stop_on_win),
            stake_mixture=stake_mixture,
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False)),
            pointer_mode=bool(pointer_mode),
            plr_manager=plr_manager,
            optimize_order=bool(getattr(args, "optimize_order", False)),
            obs_version=requested_version,
            deck=str(getattr(args, "deck", "b_red") or "b_red"),
            back=getattr(args, "back", None),
            fdr_mix_ratio=float(getattr(args, "fdr_mix_ratio", 0.0)),
            fdr_min_ante=int(getattr(args, "fdr_min_ante", 2)),
            fdr_max_ante=int(getattr(args, "fdr_max_ante", 5)),
            fdr_ring_cap=int(getattr(args, "fdr_ring_cap", 512)),
            fdr_max_replays=int(getattr(args, "fdr_max_replays", 4)),
            use_physics_skip=bool(getattr(model, "use_physics_skip", False)),
            physics_skip_dim=int(
                getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
            ),
        )
    infer_device = torch.device("cpu")
    infer_model: Any | None = None
    pipeline_executor: ThreadPoolExecutor | None = None
    if pipeline_active:
        infer_model = build_infer_snapshot_model(model, cfg, infer_device)
        sync_infer_snapshot(infer_model, model)
        pipeline_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ppo-rollout"
        )
    steps_per_env_async = max(1, int(args.rollout_steps) // max(1, int(args.n_envs)))
    total_steps_async = int(steps_per_env_async) * max(1, int(args.n_envs))
    async_producer_device_arg = getattr(args, "async_producer_device", None)
    if async_producer_device_arg in (None, "", "auto"):
        async_producer_device = device.type
    else:
        async_producer_device = str(async_producer_device_arg)
    runtime_cfg["amp_bf16_requested"] = bool(getattr(args, "amp_bf16", False))
    runtime_cfg["amp_bf16_active"] = bool(runtime_cfg.get("bf16_autocast", False))
    runtime_cfg["pipelined_rollout_requested"] = pipeline_requested
    runtime_cfg["pipelined_rollout_active"] = pipeline_active
    runtime_cfg["pipeline_fallback_reason"] = pipeline_fallback_reason
    runtime_cfg["pipeline_infer_device"] = (
        infer_device.type if pipeline_active else None
    )
    runtime_cfg["async_ring_buffer_requested"] = async_requested
    runtime_cfg["async_ring_buffer_active"] = async_active
    runtime_cfg["async_fallback_reason"] = async_fallback_reason
    runtime_cfg["async_producer_device"] = (
        async_producer_device if async_active else None
    )
    runtime_cfg["async_torch_threads"] = (
        int(args.torch_threads) if async_active else None
    )
    runtime_cfg["async_env_n_threads"] = int(args.n_threads) if async_active else None
    runtime_cfg["async_policy_lag_cycles"] = 1 if async_active else 0
    print(
        f"[pipeline] requested={pipeline_requested} active={pipeline_active} "
        f"fallback_reason={pipeline_fallback_reason} "
        f"infer_device={infer_device.type if pipeline_active else None}",
        flush=True,
    )
    print(
        f"[async-ring] requested={async_requested} active={async_active} "
        f"fallback_reason={async_fallback_reason} "
        f"producer_device={async_producer_device if async_active else None} "
        f"learner_device={device.type}",
        flush=True,
    )

    def collect_cycle_rollout(
        *,
        cycle_idx: int,
        rollout_model: Any,
        rollout_device: torch.device,
        generator: torch.Generator,
        slot_name: str = "sync",
        value_std_value: float | None = None,
        value_std_state_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        buffer_c, advantages_c, returns_c, info_c = collect_rollout_native(
            model=rollout_model,
            teacher_policy=teacher_policy,
            device=rollout_device,
            teacher_device=teacher_device,
            n_envs=int(args.n_envs),
            n_threads=int(args.n_threads),
            rollout_steps=args.rollout_steps,
            cycle_prefix=env_prefix,
            stake=int(args.stake),
            max_steps=int(args.max_steps),
            reward_mode=str(args.reward_mode),
            reward_cfg=reward_cfg,
            action_mode="sample",
            generator=generator,
            value_std=(
                float(value_std) if value_std_value is None else float(value_std_value)
            ),
            obs_version=requested_version,
            gamma=float(args.gamma),
            gae_lambda=float(args.gae_lambda),
            gae_lambda_combat=gae_lambda_combat,
            gae_lambda_macro=gae_lambda_macro,
            hard_seeds=run_hard_seeds,
            state=rollout_state,
            stop_on_win=bool(args.stop_on_win),
            stake_mixture=stake_mixture,
            pin_buffer=bool(use_pinned_rollout and rollout_device.type == "cuda"),
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False)),
            pointer_mode=bool(pointer_mode),
            plr_manager=plr_manager,
            optimize_order=bool(getattr(args, "optimize_order", False)),
            value_std_state=value_std_state_snapshot,
        )
        # Snapshot cumulative steering on the collector side before any next
        # pipelined collection mutates the env.
        steering_snapshot = json.loads(
            rollout_state.env.steering_metrics_json()
        )
        info_c["steering"] = steering_snapshot
        return {
            "buffer": buffer_c,
            "advantages": advantages_c,
            "returns": returns_c,
            "info": info_c,
            "steering": steering_snapshot,
            "cycle_idx": int(cycle_idx),
            "pipeline_slot": slot_name,
        }

    rollout_slots: dict[str, dict[str, Any] | None] = {"A": None, "B": None}
    pending_future: Any | None = None
    pending_slot: str | None = None
    next_slot_name = "A"

    def submit_pipelined_rollout(cycle_idx: int, slot_name: str) -> Any:
        if pipeline_executor is None or infer_model is None:
            raise RuntimeError("pipeline executor/infer snapshot is not initialized")
        generator = torch.Generator().manual_seed(
            int(args.seed) + 10_000 + int(cycle_idx)
        )
        return pipeline_executor.submit(
            collect_cycle_rollout,
            cycle_idx=int(cycle_idx),
            rollout_model=infer_model,
            rollout_device=infer_device,
            generator=generator,
            slot_name=slot_name,
            value_std_value=float(value_std),
            value_std_state_snapshot=(
                dict(value_std_state) if value_std_state is not None else None
            ),
        )

    def adopt_rollout_value_scale(payload: dict[str, Any]) -> None:
        nonlocal value_std, value_std_state
        if not value_std_dynamic:
            return
        info_p = payload.get("info") or {}
        used = info_p.get("value_std_used")
        if used is not None:
            used_f = float(used)
            if math.isfinite(used_f) and used_f >= 1.0e-3:
                value_std = used_f
        state_p = info_p.get("value_std_state")
        if isinstance(state_p, dict):
            value_std_state = {
                str(k): float(v)
                for k, v in state_p.items()
                if isinstance(v, (int, float))
            }

    # Async ring-buffer state (spawned producer + 3 POSIX shared-memory blocks).
    async_storage: RolloutRingStorage | None = None
    async_session: AsyncRingSession | None = None
    async_weight_layout: dict[str, Any] | None = None
    async_main_buffers: dict[str, TokenRolloutBuffer] = {}
    async_latest_generation = 1
    async_cleanup: dict[str, Any] | None = None
    async_producer_pid: int | None = None
    last_steering_final: dict[str, Any] | None = None
    completed_all_cycles = False

    if async_active:
        async_weight_layout = build_weight_layout(dict(model.state_dict()))
        async_storage = RolloutRingStorage(
            slot_capacity=int(total_steps_async),
            enable_subset_scorer=bool(
                getattr(args, "enable_subset_scorer", False)
            ),
            pointer_mode=bool(pointer_mode),
            obs_version=requested_version,
            weight_layout=async_weight_layout,
            use_physics_skip=bool(getattr(model, "use_physics_skip", False)),
            physics_skip_dim=int(
                getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
            ),
            pid=os.getpid(),
        )
        try:
            # Fresh shared slots must behave bit-identically to zero-initialized buffers.
            for slot_idx, slot_key in enumerate(("A", "B")):
                main_buf = TokenRolloutBuffer(
                    int(total_steps_async),
                    pin_memory=False,
                    enable_subset_scorer=bool(
                        getattr(args, "enable_subset_scorer", False)
                    ),
                    pointer_mode=bool(pointer_mode),
                    obs_version=requested_version,
                    shared_memory=async_storage.slots[slot_idx],
                    use_physics_skip=bool(getattr(model, "use_physics_skip", False)),
                    physics_skip_dim=int(
                        getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
                    ),
                )
                main_buf.zero_in_place()
                async_main_buffers[slot_key] = main_buf
            write_state_dict_to_shared(
                async_storage.weights,
                async_weight_layout,
                dict(model.state_dict()),
                generation=int(async_latest_generation),
            )
            async_shared_report = async_storage.report()
            runtime_cfg["async_shared_memory"] = async_shared_report
            model_flags = {
                "enable_subset_scorer": bool(
                    getattr(model, "enable_subset_scorer", False)
                ),
                "use_privileged_critic": bool(
                    getattr(model, "use_privileged_critic", False)
                ),
                "priv_dim": int(getattr(model, "priv_dim", PRIV_DIM)),
                "critic_hidden_dim": int(getattr(model, "critic_hidden_dim", 256)),
                "play_score_prior_init": float(
                    getattr(model, "play_score_prior_init", 0.0)
                ),
                "policy_head_mode": str(
                    getattr(model, "policy_head_mode", requested_head_mode)
                ),
                "detach_value_trunk": bool(
                    getattr(model, "detach_value_trunk", False)
                ),
                "use_post_readout_queries": bool(
                    getattr(model, "use_post_readout_queries", False)
                ),
                "num_readout_queries": int(
                    getattr(model, "num_readout_queries", 4)
                ),
                "use_split_phase_heads": bool(
                    getattr(model, "use_split_phase_heads", False)
                ),
                "readout_fuse_mode": str(
                    getattr(model, "readout_fuse_mode", "add")
                ),
                "use_physics_skip": bool(
                    getattr(model, "use_physics_skip", False)
                ),
                "physics_skip_dim": int(
                    getattr(model, "physics_skip_dim", 0) or 0
                ),
                "separate_physics_skip_heads": bool(
                    getattr(model, "separate_physics_skip_heads", False)
                ),
                "use_nonlinear_physics_skip": bool(
                    getattr(model, "use_nonlinear_physics_skip", False)
                ),
                "use_context_conditioned_physics_skip": bool(
                    getattr(model, "use_context_conditioned_physics_skip", False)
                ),
                "use_aux_survival_head": bool(
                    getattr(model, "use_aux_survival_head", False)
                ),
                "use_p_win_head": bool(
                    getattr(model, "use_p_win_head", False)
                ),
                "p_win_trunk_grad_scale": float(
                    getattr(model, "p_win_trunk_grad_scale", 1.0)
                ),
                "use_mean_pool_readout_skip": bool(
                    getattr(model, "use_mean_pool_readout_skip", False)
                ),
                "use_l2_readout_skip": bool(
                    getattr(model, "use_l2_readout_skip", False)
                ),
                "use_dual_privileged_critic": bool(
                    getattr(model, "use_dual_privileged_critic", False)
                ),
            }
            async_child_config = {
                "collector_script": str(Path(__file__).resolve()),
                "producer_device": str(async_producer_device),
                "producer_bf16": bool(getattr(args, "producer_bf16", True)),
                "producer_pingpong": bool(getattr(args, "producer_pingpong", False)),
                "producer_compile": bool(getattr(args, "producer_compile", False)),
                "profile_collector": bool(getattr(args, "profile_collector", False)),
                "torch_threads": int(args.torch_threads),
                "model_cfg": dict(cfg),
                "model_flags": model_flags,
                "weight_name": async_storage.names["weights"],
                "slot_names": [
                    async_storage.names["slot_a"],
                    async_storage.names["slot_b"],
                ],
                "weight_layout": async_weight_layout,
                "initial_generation": int(async_latest_generation),
                "slot_capacity": int(total_steps_async),
                "slot_layout_kwargs": {
                    "pin_memory": False,
                    "enable_subset_scorer": bool(
                        getattr(args, "enable_subset_scorer", False)
                    ),
                    "pointer_mode": bool(pointer_mode),
                    "obs_version": requested_version,
                    "use_physics_skip": bool(
                        getattr(model, "use_physics_skip", False)
                    ),
                    "physics_skip_dim": int(
                        getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
                    ),
                },
                "n_envs": max(1, int(args.n_envs)),
                "env_n_threads": int(args.n_threads),
                "stake": int(args.stake),
                "env_prefix": env_prefix,
                "max_steps": int(args.max_steps),
                "reward_mode": str(args.reward_mode),
                "reward_cfg": dict(reward_cfg),
                "hard_seeds": run_hard_seeds,
                "stop_on_win": bool(args.stop_on_win),
                "stake_mixture": stake_mixture,
                "enable_subset_scorer": bool(
                    getattr(args, "enable_subset_scorer", False)
                ),
                "pointer_mode": bool(pointer_mode),
                "optimize_order": bool(getattr(args, "optimize_order", False)),
                "use_physics_skip": bool(
                    getattr(model, "use_physics_skip", False)
                ),
                "physics_skip_dim": int(
                    getattr(model, "physics_skip_dim", 0) or PHYSICS_SUMMARY_DIM
                ),
                "obs_version": requested_version,
                "deck": str(getattr(args, "deck", "b_red") or "b_red"),
                "back": getattr(args, "back", None),
                "fdr_mix_ratio": float(getattr(args, "fdr_mix_ratio", 0.0)),
                "fdr_min_ante": int(getattr(args, "fdr_min_ante", 2)),
                "fdr_max_ante": int(getattr(args, "fdr_max_ante", 5)),
                "fdr_ring_cap": int(getattr(args, "fdr_ring_cap", 512)),
                "fdr_max_replays": int(getattr(args, "fdr_max_replays", 4)),
                "rollout_steps": int(args.rollout_steps),
                "gamma": float(args.gamma),
                "gae_lambda": float(args.gae_lambda),
            }
            async_ctx = multiprocessing.get_context("spawn")
            async_session = AsyncRingSession(
                storage=async_storage,
                ctx=async_ctx,
                target=async_producer_process,
                target_args=(async_child_config,),
            )
            try:
                async_session.start()
                ready = recv_async_message(
                    async_session, expected_type="ready", timeout_s=300.0
                )
                async_producer_pid = int(ready[1])
                print(
                    f"[async-ring] producer ready pid={async_producer_pid} "
                    f"device={async_producer_device} "
                    f"shm_total_mb={async_shared_report['total_shm_mb']:.3f} "
                    f"slot_mb={async_shared_report['slot_size_mb']:.3f} "
                    f"weights_mb={async_shared_report['weight_size_mb']:.3f} "
                    f"blocks={async_shared_report['names']}",
                    flush=True,
                )
                if int(effective_cycles) > 0:
                    prime_seed = int(args.seed) + 10_000 + int(ppo_cycle)
                    async_session.conn.send(
                        (
                            "collect",
                            int(ppo_cycle),
                            0,
                            int(async_latest_generation),
                            int(prime_seed),
                        )
                    )
                    print(
                        f"[async-ring] primed slot=A cycle={ppo_cycle + 1} "
                        f"generation={async_latest_generation}",
                        flush=True,
                    )
            except BaseException:
                try:
                    async_session.close(graceful_timeout=0.2)
                finally:
                    async_cleanup = async_session.cleanup_report()
                raise
        except BaseException:
            if async_session is not None:
                try:
                    async_session.close(graceful_timeout=0.2)
                except Exception:
                    pass
                async_cleanup = async_session.cleanup_report()
            elif async_storage is not None:
                async_storage.cleanup()
                async_cleanup = {
                    "child_started": False,
                    "child_joined": False,
                    "child_terminated": False,
                    "child_killed": False,
                    "child_exitcode": None,
                    "shm_cleaned": True,
                    "signals_restored": False,
                }
            raise

    if pipeline_active:
        # Prime the pipeline: cycle 0 rollout uses the initial synchronized snapshot.
        pending_slot = "A"
        next_slot_name = "B"
        pending_future = submit_pipelined_rollout(ppo_cycle, pending_slot)
        print(
            f"[pipeline] primed slot={pending_slot} cycle={ppo_cycle + 1} "
            f"infer_device={infer_device.type}",
            flush=True,
        )

    ckpt_saver = AsyncCheckpointSaver()
    try:
        for local_cycle in range(effective_cycles):
            cycle_t0 = time.monotonic()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cycle_global = ppo_cycle + local_cycle
            total_cycles = max(1, int(args.ppo_total_cycles))
            if (
                local_cycle == 0
                and cycle_global >= total_cycles
                and (
                    float(getattr(args, "lr_min_frac", 1.0)) < 1.0
                    or float(getattr(args, "kl_beta0", 0.0)) > 0.0
                )
            ):
                print(
                    f"[warn] global_cycle={cycle_global} >= ppo_total_cycles={total_cycles}; "
                    f"LR/KL schedule is clamped at final value "
                    f"(lr_min_frac={float(getattr(args, 'lr_min_frac', 1.0)):g}, "
                    f"kl_beta0={float(getattr(args, 'kl_beta0', 0.0)):g}).",
                    flush=True,
                )
            progress = float(cycle_global) / float(total_cycles)
            prev_approx = (
                float(ppo_last_metrics["approx_kl"])
                if ppo_last_metrics and ppo_last_metrics.get("approx_kl") is not None
                else None
            )
            prev_ev = (
                float(ppo_last_metrics["value_ev"])
                if ppo_last_metrics and ppo_last_metrics.get("value_ev") is not None
                else None
            )
            if kl_kickstart_steps > 0:
                beta = kl_kickstart_beta(
                    kl_kickstart_steps_done,
                    beta0=float(args.kl_beta0),
                    kickstart_steps=kl_kickstart_steps,
                )
            else:
                beta = schedule.beta(progress, approx_kl=prev_approx, explained_variance=prev_ev)
            critic_only_cycle = local_cycle < burnin_cycles
            if critic_only_cycle:
                set_cycle_trainable(
                    model, critic_only=True, freeze_macro_trunk=freeze_macro_trunk
                )
                # Dedicated critic warm-up LR while only value_head/critic_mlp train.
                lr_now = float(getattr(args, "critic_lr", args.lr))
            else:
                set_cycle_trainable(
                    model, critic_only=False, freeze_macro_trunk=freeze_macro_trunk
                )
                lr_factor = linear_lr_factor(progress, float(getattr(args, "lr_min_frac", 1.0)))
                warmup_mult = lr_warmup_factor(
                    local_cycle, int(getattr(args, "lr_warmup_cycles", 0) or 0)
                )
                lr_now = float(args.lr) * lr_factor * warmup_mult
            for group in optimizer.param_groups:
                group["lr"] = lr_now * float(group.get("lr_mult", 1.0))
            print(
                f"[ppo] cycle={cycle_global + 1}/{total_cycles} progress={progress:.3f} "
                f"beta={beta:.5f} lr={lr_now:.3e} decay_started={schedule.decay_started} "
                f"prev_approx_kl={prev_approx} prev_ev={prev_ev} "
                f"critic_burnin={critic_only_cycle} freeze_macro_trunk={freeze_macro_trunk}",
                flush=True,
            )

            if async_active:
                if async_session is None or async_storage is None:
                    raise RuntimeError("async ring session is not initialized")
                collected_msg = recv_async_message(
                    async_session, expected_type="collected", timeout_s=900.0
                )
                (
                    _msg_type,
                    got_cycle,
                    slot_idx_raw,
                    weight_generation_raw,
                    async_info,
                    async_steering,
                ) = collected_msg
                got_cycle = int(got_cycle)
                slot_idx = int(slot_idx_raw)
                weight_generation = int(weight_generation_raw)
                if got_cycle != int(cycle_global):
                    raise RuntimeError(
                        f"async ring cycle mismatch: expected {cycle_global + 1}, "
                        f"got {got_cycle + 1}"
                    )
                if slot_idx not in (0, 1):
                    raise RuntimeError(f"invalid async slot index {slot_idx}")
                slot_name = "A" if slot_idx == 0 else "B"
                buffer = async_main_buffers[slot_name]
                buffer.size = int(total_steps_async)
                bootstrap = async_info.pop("_bootstrap_values", None)
                if bootstrap is None:
                    raise RuntimeError(
                        "async producer payload missing deferred bootstrap values"
                    )
                # Launch cycle t+1 collection (latest synchronized weights) on the
                # opposite shared-memory slot before main performs GAE + PPO update.
                prefetch_slot: str | None = None
                prefetch_generation: int | None = None
                if local_cycle + 1 < int(effective_cycles):
                    next_cycle = int(cycle_global) + 1
                    opposite_slot = 1 - int(slot_idx)
                    prefetch_slot = "A" if opposite_slot == 0 else "B"
                    prefetch_generation = int(async_latest_generation)
                    next_cycle_seed = int(args.seed) + 10_000 + int(next_cycle)
                    async_session.conn.send(
                        (
                            "collect",
                            int(next_cycle),
                            int(opposite_slot),
                            int(prefetch_generation),
                            int(next_cycle_seed),
                        )
                    )
                advantages, returns, adv_stats = finalize_rollout_gae(
                    buffer,
                    n_envs=max(1, int(args.n_envs)),
                    steps_per_env=int(steps_per_env_async),
                    bootstrap=np.asarray(bootstrap, dtype=np.float32),
                    gamma=float(args.gamma),
                    gae_lambda=float(args.gae_lambda),
                    gae_lambda_combat=gae_lambda_combat,
                    gae_lambda_macro=gae_lambda_macro,
                    value_std=float(value_std),
                    value_std_state=(
                        dict(value_std_state) if value_std_state is not None else None
                    ),
                    value_std_min=1.0e-3,
                )
                async_info.update(adv_stats)
                adopt_rollout_value_scale({"info": async_info})
                policy_lag_cycles = 0 if local_cycle == 0 else 1
                async_info["async_ring"] = {
                    "slot": slot_name,
                    "slot_index": int(slot_idx),
                    "behavior_weight_generation": int(weight_generation),
                    "policy_lag_cycles": int(policy_lag_cycles),
                    "prefetch_slot": prefetch_slot,
                    "prefetch_weight_generation": prefetch_generation,
                }
                current_rollout = {
                    "buffer": buffer,
                    "advantages": advantages,
                    "returns": returns,
                    "info": async_info,
                    "steering": async_steering,
                    "cycle_idx": int(got_cycle),
                    "pipeline_slot": f"async_{slot_name}",
                }
                pipeline_slot = f"async_{slot_name}"
                pipeline_policy_lag = int(policy_lag_cycles)
            elif pipeline_active:
                if pending_future is None or pending_slot is None:
                    raise RuntimeError("pipeline lost pending rollout future")
                current_rollout = pending_future.result()
                adopt_rollout_value_scale(current_rollout)
                collected_slot = pending_slot
                pending_future = None
                pending_slot = None
                got_cycle = int(current_rollout.get("cycle_idx", -1))
                if got_cycle != int(cycle_global):
                    raise RuntimeError(
                        f"pipeline cycle mismatch: expected {cycle_global + 1}, "
                        f"got {got_cycle + 1}"
                    )
                # Keep exactly two buffer sets live: the current slot being
                # updated and the alternate slot being collected by the worker.
                other_slot = "B" if collected_slot == "A" else "A"
                rollout_slots[other_slot] = None
                rollout_slots[collected_slot] = current_rollout
                # Launch cycle t+1 collection from current pre-update weights while
                # this main thread performs the cycle-t PPO update on the training model.
                if local_cycle + 1 < int(effective_cycles):
                    sync_infer_snapshot(infer_model, model)
                    pending_slot = next_slot_name
                    next_slot_name = "B" if next_slot_name == "A" else "A"
                    pending_future = submit_pipelined_rollout(
                        cycle_global + 1, pending_slot
                    )
                    current_rollout["info"]["pipeline_next_slot"] = pending_slot
                pipeline_slot = collected_slot
                pipeline_policy_lag = 0 if local_cycle == 0 else 1
            else:
                generator = torch.Generator().manual_seed(
                    int(args.seed) + 10_000 + cycle_global
                )
                current_rollout = collect_cycle_rollout(
                    cycle_idx=cycle_global,
                    rollout_model=model,
                    rollout_device=device,
                    generator=generator,
                    slot_name="sync",
                    value_std_value=float(value_std),
                    value_std_state_snapshot=(
                        dict(value_std_state) if value_std_state is not None else None
                    ),
                )
                adopt_rollout_value_scale(current_rollout)
                pipeline_slot = "sync"
                pipeline_policy_lag = 0
            if current_rollout is None:
                raise RuntimeError("missing rollout payload")
            buffer = current_rollout["buffer"]
            advantages = current_rollout["advantages"]
            returns = current_rollout["returns"]
            rollout_info = current_rollout["info"]
            rollout_info["pipeline_slot"] = pipeline_slot
            rollout_info["pipeline_policy_lag"] = pipeline_policy_lag
            col_prof = rollout_info.get("collector_profile")
            if isinstance(col_prof, dict):
                print(
                    f"[collector-profile] cycle={cycle_global + 1} "
                    f"t_rust_step={col_prof['t_rust_step']:.4f} "
                    f"t_h2d_pack={col_prof['t_h2d_pack']:.4f} "
                    f"t_gpu_fwd={col_prof['t_gpu_fwd']:.4f} "
                    f"t_card_targets={col_prof['t_card_targets']:.4f} "
                    f"t_d2h_shm={col_prof['t_d2h_shm']:.4f} "
                    f"total={col_prof['total']:.4f}",
                    flush=True,
                )
            steering_now = current_rollout["steering"]
            last_steering_final = steering_now
            next_seed += 1
            curr_stake_totals = _stake_bucket_totals(steering_now)
            stake_telemetry = _stake_cycle_telemetry(prev_stake_totals, curr_stake_totals)
            prev_stake_totals = curr_stake_totals
            if anchor_model is not None and float(beta) > 0.0:
                fill_anchor_logits(
                    anchor_model,
                    buffer,
                    device=device,
                    batch_size=int(args.eval_batch_size),
                )
            else:
                buffer.teacher_has_subset_kl = False
                buffer.teacher_has_pointer_entity_kl = False
            has_teacher_cycle = bool(
                teacher_policy is not None
                or (anchor_model is not None and float(beta) > 0.0)
            )
            staged_cycle = buffer.stage_compact_tensors(
                device=device,
                non_blocking=bool(runtime_cfg["non_blocking_staging"]),
                include_privileged=model_uses_privileged_inputs(model),
                include_teacher=has_teacher_cycle,
                include_subsets=bool(
                    getattr(args, "enable_subset_scorer", False)
                    and getattr(model, "enable_subset_scorer", False)
                ),
                play_scorer=getattr(model, "play_scorer", None),
                disc_scorer=getattr(model, "disc_scorer", None),
                precompute_phys_dtype=(
                    torch.float16
                    if bool(runtime_cfg.get("bf16_autocast", False))
                    and device.type in ("mps", "cuda")
                    else torch.float32
                ),
            )
            returns_t_cycle = torch.from_numpy(returns.astype(np.float32)).to(device)
            old_lp_t_cycle = torch.from_numpy(
                buffer.log_probs[: buffer.size].astype(np.float32)
            ).to(device)
            actor_before = hashes_prev["actor"]
            critic_before = hashes_prev["critic"]
            macro_trunk_before_cycle = hashes_prev["macro_trunk"]
            subset_before_cycle = hashes_prev["subset"]
            staleness_stats: dict[str, Any] | None = None
            if async_active:
                metrics_pre, staleness_stats = eval_pre_and_staleness(
                    model,
                    buffer,
                    returns,
                    value_std=value_std,
                    device=device,
                    args=args,
                    batch_size=int(getattr(args, "eval_batch_size", 8192)),
                    # Match producer autocast precision to avoid fp32/bf16 drift and overhead.
                    amp_bf16=bool(runtime_cfg.get("bf16_autocast", False))
                    and bool(getattr(args, "producer_bf16", True)),
                    staged=staged_cycle,
                    has_teacher=has_teacher_cycle,
                    returns_t=returns_t_cycle,
                    old_log_probs_t=old_lp_t_cycle,
                )
                rollout_info["staleness_kl"] = staleness_stats["staleness_kl"]
                rollout_info["staleness_max_abs_logp_diff"] = staleness_stats[
                    "staleness_max_abs_logp_diff"
                ]
                rollout_info["staleness_clip_fraction"] = staleness_stats[
                    "staleness_clip_fraction"
                ]
                rollout_info["staleness_rows"] = staleness_stats["staleness_rows"]
                print(
                    f"[async-ring] cycle={cycle_global + 1} "
                    f"staleness_kl={staleness_stats['staleness_kl']:.6f} "
                    f"max_abs_logp_diff={staleness_stats['staleness_max_abs_logp_diff']:.6f} "
                    f"clip_frac={staleness_stats['staleness_clip_fraction']:.4f}",
                    flush=True,
                )
            else:
                metrics_pre = evaluate_buffer(
                    model,
                    buffer,
                    returns,
                    value_std=value_std,
                    device=device,
                    batch_size=args.eval_batch_size,
                    staged=staged_cycle,
                )
            pre_p_win_probs_cycle = metrics_pre.pop("pre_p_win_probs", None)
            exit_beta_now = (
                compute_exit_beta(
                    exit_cycle_idx,
                    beta_0=exit_coef_0,
                    beta_final=exit_coef_final,
                    warmup_cycles=exit_warmup_cycles,
                    anneal_cycles=exit_anneal_cycles,
                    prev_exit_acc=prev_exit_acc,
                    prev_sub_ent=prev_sub_ent,
                )
                if exit_dataset is not None and not critic_only_cycle
                else 0.0
            )
            ppo_stats = ppo_update(
                model=model,
                optimizer=optimizer,
                buffer=buffer,
                returns=returns,
                advantages=advantages,
                beta=beta,
                args=args,
                device=device,
                non_blocking_staging=bool(runtime_cfg["non_blocking_staging"]),
                critic_only=critic_only_cycle,
                critic_warmup_updates_remaining=critic_warmup_remaining,
                amp_bf16=bool(runtime_cfg.get("bf16_autocast", False)),
                staged=staged_cycle,
                shop_ent_mult_override=(
                    effective_shop_ent_mult if shop_ent_target > 0.0 else None
                ),
                subset_ent_coef_override=(
                    effective_subset_ent_coef if sub_ent_band_active else None
                ),
                ema_state_dict=ema_state_dict,
                ema_decay=ema_decay,
                ema_warmup_keys=ema_warmup_keys,
                ema_warmup_step=ema_warmup_step,
                has_teacher=has_teacher_cycle,
                returns_t=returns_t_cycle,
                old_log_probs_t=old_lp_t_cycle,
                pre_p_win_probs=pre_p_win_probs_cycle,
                exit_dataset=exit_dataset,
                exit_beta=exit_beta_now,
                exit_rng=exit_rng,
            )
            ema_warmup_step = int(ppo_stats.get("ema_warmup_step", ema_warmup_step))
            if critic_warmup_total > 0:
                critic_warmup_remaining = int(
                    ppo_stats.get(
                        "critic_warmup_updates_remaining", critic_warmup_remaining
                    )
                )
                if isinstance(online_state, dict):
                    online_state["critic_warmup_updates_done"] = int(
                        critic_warmup_total - critic_warmup_remaining
                    )
            if exit_dataset is not None and not critic_only_cycle:
                exit_cycle_idx += 1
                prev_exit_acc = float(ppo_stats.get("exit_acc", 0.0))
                if ppo_stats.get("subset_entropy") is not None:
                    prev_sub_ent = float(ppo_stats["subset_entropy"])
            if kl_kickstart_steps > 0:
                kl_kickstart_steps_done += int(buffer.size)
            if shop_ent_target > 0.0:
                effective_shop_ent_mult = update_adaptive_shop_ent_mult(
                    effective_shop_ent_mult,
                    ppo_stats.get("shop_entropy"),
                    target_entropy=shop_ent_target,
                    base_mult=base_shop_ent_mult,
                    max_mult=shop_ent_mult_max,
                    ent_lr=shop_ent_lr,
                )
            if sub_ent_band_active:
                effective_subset_ent_coef = update_adaptive_sub_ent_coef(
                    effective_subset_ent_coef,
                    ppo_stats.get("subset_entropy"),
                    target_floor=sub_ent_target_floor,
                    target_ceil=sub_ent_target_ceil,
                    base_coef=base_sub_ent_coef,
                    min_coef=sub_ent_coef_min,
                    max_coef=sub_ent_coef_max,
                    ent_lr=sub_ent_lr,
                )
                if sub_ent_boost > 1.0 and sub_ent_target_floor > 0.0:
                    effective_subset_ent_coef = apply_subset_ent_floor_boost(
                        effective_subset_ent_coef,
                        ppo_stats.get("subset_entropy"),
                        floor=sub_ent_target_floor,
                        base_coef=base_sub_ent_coef,
                        max_coef=sub_ent_coef_max,
                        boost=sub_ent_boost,
                    )
            post_eval_interval = max(1, int(getattr(args, "post_eval_interval", 1)))
            run_post_eval = (
                post_eval_interval == 1
                or (local_cycle + 1) % post_eval_interval == 0
                or local_cycle == int(effective_cycles) - 1
            )
            metrics_post = (
                evaluate_buffer(
                    model,
                    buffer,
                    returns,
                    value_std=value_std,
                    device=device,
                    batch_size=args.eval_batch_size,
                    staged=staged_cycle,
                )
                if run_post_eval
                else None
            )
            del staged_cycle
            finite_keys = [
                "policy_loss",
                "value_loss",
                "entropy_loss",
                "macro_entropy",
                "approx_kl",
                "teacher_kl_temp",
            ]
            if bool(getattr(args, "enable_subset_scorer", False)):
                finite_keys.extend(["subset_entropy", "grad_norm"])
            if pointer_mode:
                finite_keys.extend(
                    ["type_entropy", "pointer_entropy", "card_target_entropy"]
                )
            if not all(math.isfinite(float(ppo_stats[k])) for k in finite_keys):
                raise RuntimeError(f"Non-finite PPO stats: {ppo_stats}")
            cpu_sd_cycle: dict[str, Any] | None = None
            if async_active:
                if async_storage is None or async_weight_layout is None:
                    raise RuntimeError("async ring weight block is not initialized")
                async_latest_generation += 1
                sd_now = dict(model.state_dict())
                cpu_sd_cycle = write_state_dict_to_shared(
                    async_storage.weights,
                    async_weight_layout,
                    sd_now,
                    generation=int(async_latest_generation),
                    return_cpu_dict=True,
                )
                hashes_after_cycle = model_weight_hashes_from_shared(
                    async_storage.weights,
                    async_weight_layout,
                    key_order=list(sd_now.keys()),
                )
                async_ring_info = rollout_info.get("async_ring")
                if isinstance(async_ring_info, dict):
                    async_ring_info["post_update_weight_generation"] = int(
                        async_latest_generation
                    )
            else:
                hashes_after_cycle = model_weight_hashes(model)
            actor_after = hashes_after_cycle["actor"]
            critic_after = hashes_after_cycle["critic"]
            macro_trunk_after_cycle = hashes_after_cycle["macro_trunk"]
            subset_after_cycle = hashes_after_cycle["subset"]
            macro_trunk_hash_changed_cycle = (
                macro_trunk_before_cycle != macro_trunk_after_cycle
            )
            subset_hash_changed_cycle = subset_before_cycle != subset_after_cycle
            if critic_only_cycle and actor_after != actor_before:
                raise RuntimeError(
                    "Critic burn-in modified encoder/actor/subset weights "
                    f"(cycle {cycle_global + 1})"
                )
            if freeze_macro_trunk and macro_trunk_hash_changed_cycle:
                raise RuntimeError(
                    "--freeze-macro-trunk violated: encoder/36-macro weights changed "
                    f"(cycle {cycle_global + 1})"
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            cycle_elapsed_s = round(time.monotonic() - cycle_t0, 2)
            record = {
                "stage": "ppo",
                "cycle": cycle_global + 1,
                "progress": round(progress, 6),
                "beta": round(float(beta), 8),
                "lr": round(lr_now, 10),
                "critic_burnin_cycle": bool(critic_only_cycle),
                "freeze_macro_trunk": bool(freeze_macro_trunk),
                "asymmetric_macro_kl_only": bool(asymmetric_macro_kl_only),
                "reward_mode": reward_mode,
                "shop_ent_mult": round(float(effective_shop_ent_mult), 6),
                "shop_entropy": ppo_stats.get("shop_entropy"),
                "kl_kickstart_steps_done": int(kl_kickstart_steps_done),
                "macro_entropy": float(ppo_stats.get("macro_entropy", 0.0)),
                "subset_entropy": float(ppo_stats.get("subset_entropy", 0.0)),
                "policy_head_mode": requested_head_mode,
                "stake_telemetry": stake_telemetry,
                "kl_anchor_checkpoint": (
                    str(kl_anchor_checkpoint) if kl_anchor_checkpoint is not None else None
                ),
                "stop_on_win": bool(args.stop_on_win),
                "schedule": schedule.state_dict(),
                "rollout": rollout_info,
                "ppo": ppo_stats,
                "metrics_pre": metrics_pre,
                "metrics_post": metrics_post,
                "cell_weighted_ev_pre": metrics_pre["value_buckets"]["cell_weighted_ev"],
                "cell_weighted_ev_post": (
                    metrics_post["value_buckets"]["cell_weighted_ev"]
                    if metrics_post is not None
                    else None
                ),
                "post_eval_skipped": metrics_post is None,
                "actor_hash_changed": actor_before != actor_after,
                "critic_hash_changed": critic_before != critic_after,
                "macro_trunk_hash_changed": bool(macro_trunk_hash_changed_cycle),
                "subset_hash_changed": bool(subset_hash_changed_cycle),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "cycle_elapsed_s": cycle_elapsed_s,
                "cuda_peak_allocated_mb": (
                    round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
                    if device.type == "cuda"
                    else None
                ),
            }
            if pointer_mode:
                record["type_entropy"] = float(
                    ppo_stats.get("type_entropy", ppo_stats.get("macro_entropy", 0.0))
                )
                record["pointer_entropy"] = float(
                    ppo_stats.get("pointer_entropy", 0.0)
                )
                record["card_target_entropy"] = float(
                    ppo_stats.get("card_target_entropy", 0.0)
                )
            if async_active:
                record["async_ring"] = dict(rollout_info.get("async_ring") or {})
                record["staleness_kl"] = (
                    float(staleness_stats["staleness_kl"])
                    if staleness_stats is not None
                    else 0.0
                )
                record["staleness_max_abs_logp_diff"] = (
                    float(staleness_stats["staleness_max_abs_logp_diff"])
                    if staleness_stats is not None
                    else 0.0
                )
                record["staleness_clip_fraction"] = (
                    float(staleness_stats["staleness_clip_fraction"])
                    if staleness_stats is not None
                    else 0.0
                )
            if plr_manager is not None:
                plr_now = rollout_info.get("plr") or plr_manager.telemetry()
                record["plr"] = plr_now
                for key in (
                    "plr_buffer_size",
                    "plr_unique_seeds_seen",
                    "plr_replay_fraction",
                    "plr_mean_score",
                ):
                    record[key] = plr_now[key]
            records.append(record)
            print(
                f"[ppo] cycle={cycle_global + 1} beta={beta:.5f} "
                f"pre_ev={metrics_pre['overall']['value_ev']:.4f} "
                f"pre_mse={metrics_pre['overall']['value_mse_norm']:.4f} "
                f"val_mean={metrics_pre['overall']['pred_mean_norm']:.4f} "
                f"approx_kl={ppo_stats['approx_kl']:.4f} "
                f"clip={ppo_stats['clip_fraction']:.3f} "
                f"pg={ppo_stats['policy_loss']:.4f} vf={ppo_stats['value_loss']:.4f} "
                + (
                    f"val_calib={ppo_stats.get('val_calib_loss', 0.0):.4f} "
                    if float(getattr(args, "val_calib_coef", 0.0) or 0.0) > 0.0
                    else ""
                )
                + (
                    f"aux_surv={ppo_stats.get('aux_survival_loss', 0.0):.4f} "
                    if float(getattr(args, "aux_survival_coef", 0.0) or 0.0) > 0.0
                    else ""
                )
                + (
                    f"p_win={ppo_stats.get('p_win_loss', 0.0):.4f} "
                    if float(getattr(args, "p_win_coef", 0.0) or 0.0) > 0.0
                    else ""
                )
                + (
                    f"exit_ce={ppo_stats.get('exit_ce', 0.0):.4f} "
                    f"exit_acc={ppo_stats.get('exit_acc', 0.0):.3f} "
                    f"exit_beta={ppo_stats.get('exit_beta', 0.0):.4f} "
                    if exit_dataset is not None
                    else ""
                )
                + f"kl_t1={ppo_stats['teacher_kl_t1']:.4f} "
                f"kl_t15={ppo_stats['teacher_kl_temp']:.4f} epochs={ppo_stats['epochs_run']} "
                f"macro_ent={ppo_stats.get('macro_entropy', 0.0):.4f}"
                + (
                    f" ptr_ent={ppo_stats.get('pointer_entropy', 0.0):.4f}"
                    f" card_ent={ppo_stats.get('card_target_entropy', 0.0):.4f}"
                    if pointer_mode
                    else ""
                )
                + (
                    f" sub_ent={ppo_stats.get('subset_entropy', 0.0):.4f}"
                    f" gnorm={ppo_stats.get('grad_norm', 0.0):.3f}"
                    if bool(getattr(args, "enable_subset_scorer", False))
                    else ""
                ),
                flush=True,
            )
            print(
                "  phase pre top1/kl1/ev: "
                + " ".join(
                    f"{name}={m['top1_match']:.3f}/{m['kl_t1']:.3f}/{m['value_ev']:.3f}"
                    for name, m in metrics_pre["per_phase"].items()
                ),
                flush=True,
            )
            if os.environ.get("BFSD_LOG_MEM_STATS") == "1":
                def _rss_mb(pid: int) -> float:
                    try:
                        out_s = subprocess.check_output(
                            ["ps", "-o", "rss=", "-p", str(pid)], text=True
                        ).strip()
                        return float(out_s) / 1024.0 if out_s else 0.0
                    except Exception:
                        return 0.0

                l_rss = _rss_mb(os.getpid())
                p_rss = rollout_info.get("producer_rss_mb", -1.0)
                p_drv = rollout_info.get("producer_mps_drv_mb", -1.0)
                mps_cur = (
                    torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
                    if device.type == "mps"
                    else 0.0
                )
                mps_drv = (
                    torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
                    if device.type == "mps"
                    else 0.0
                )
                print(
                    f"[mem-stats] cycle={cycle_global + 1} "
                    f"learner_rss_mb={l_rss:.1f} producer_rss_mb={float(p_rss):.1f} "
                    f"mps_cur_mb={mps_cur:.1f} mps_drv_mb={mps_drv:.1f} "
                    f"producer_mps_drv_mb={float(p_drv):.1f}",
                    flush=True,
                )
            steering_line = {
                "cycle": cycle_global + 1,
                "progress": round(progress, 6),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "collect_elapsed_s": rollout_info.get("collect_elapsed_s"),
                "macro_entropy": float(ppo_stats.get("macro_entropy", 0.0)),
                "subset_entropy": float(ppo_stats.get("subset_entropy", 0.0)),
                "stake_telemetry": stake_telemetry,
                "steering": steering_now,
            }
            if async_active and staleness_stats is not None:
                steering_line["staleness_kl"] = float(
                    staleness_stats["staleness_kl"]
                )
                steering_line["async_ring"] = dict(
                    rollout_info.get("async_ring") or {}
                )
            if plr_manager is not None:
                plr_now = rollout_info.get("plr") or plr_manager.telemetry()
                steering_line["plr"] = plr_now
                for key in (
                    "plr_buffer_size",
                    "plr_unique_seeds_seen",
                    "plr_replay_fraction",
                    "plr_mean_score",
                ):
                    steering_line[key] = plr_now[key]
            fdr_ep_now = int(rollout_info.get("fdr_episodes_completed", 0) or 0)
            fdr_wins_now = int(rollout_info.get("fdr_wins", 0) or 0)
            fdr_wr_now = float(rollout_info.get("fdr_win_rate", 0.0) or 0.0)
            fdr_active_log = (
                float(getattr(args, "fdr_mix_ratio", 0.0) or 0.0) > 0.0
                or fdr_ep_now > 0
            )
            if fdr_active_log:
                steering_line["fdr_episodes_completed"] = fdr_ep_now
                steering_line["fdr_wins"] = fdr_wins_now
                steering_line["fdr_win_rate"] = fdr_wr_now
                if isinstance(rollout_info.get("fdr"), dict):
                    steering_line["fdr"] = dict(rollout_info["fdr"])
            with steering_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(steering_line) + "\n")
            print(
                "  steering: "
                f"episodes={steering_now['episodes_finished']} "
                f"losses={steering_now['losses']} "
                f"near_loss={steering_now['near_loss_rate_pct']:.1f}% "
                f"boss_share={steering_now['boss_death_share_pct']:.1f}% "
                f"reroll_boss_used_when_avail="
                f"{steering_now['reroll_boss_used_when_available_rate_pct']:.1f}% "
                f"oneshot_on_loss={steering_now['missed_oneshot_clear_on_loss_rate_pct']:.1f}% "
                + " ".join(
                    f"{bucket}:ep={m['episodes']}/win={m['win_rate_pct']:.1f}%/ante={m['mean_ante']:.2f}"
                    for bucket, m in (steering_now.get("by_stake_bucket") or {}).items()
                )
                + (
                    f" fdr_ep={fdr_ep_now} fdr_wins={fdr_wins_now} "
                    f"fdr_win_rate={fdr_wr_now * 100.0:.2f}%"
                    if fdr_active_log
                    else ""
                ),
                flush=True,
            )
            print(
                "  cycle_stake: "
                + " ".join(
                    f"{bucket}:ep={m['episodes']}/win={m['win_rate_pct']:.1f}%/ante={m['mean_ante']:.2f}"
                    for bucket, m in stake_telemetry.items()
                )
                + f" macro_ent={float(ppo_stats.get('macro_entropy', 0.0)):.4f}"
                + f" sub_ent={float(ppo_stats.get('subset_entropy', 0.0)):.4f}",
                flush=True,
            )

            per_phase_pre = metrics_pre.get("per_phase") or {}
            pre_ev_blind_val = (
                per_phase_pre.get("selecting_hand", {}).get("value_ev")
                if isinstance(per_phase_pre.get("selecting_hand"), dict)
                else None
            )
            sp_num = 0.0
            sp_den = 0.0
            for ph_name in ("shop", "pack_opening"):
                ph_m = per_phase_pre.get(ph_name)
                if isinstance(ph_m, dict) and ph_m.get("value_ev") is not None:
                    cnt = float(ph_m.get("count", 0) or 0)
                    ev_v = float(ph_m["value_ev"])
                    if cnt > 0.0 and math.isfinite(ev_v):
                        sp_num += ev_v * cnt
                        sp_den += cnt
            pre_ev_shop_val = round(sp_num / sp_den, 6) if sp_den > 0.0 else None
            pre_ev_blind_val = (
                round(float(pre_ev_blind_val), 6)
                if pre_ev_blind_val is not None and math.isfinite(float(pre_ev_blind_val))
                else None
            )
            mod_upd_now = ppo_stats.get("module_update_ratios") or {}
            mod_gn_now = ppo_stats.get("module_grad_norms") or {}
            skip_l2_now = compute_skip_l2_ratios(model)
            mlp_l2_now = compute_mlp_l2_ratios(model)
            ro_skip_l2_now = compute_readout_skip_l2_ratios(model)
            l2_skip_l2_now = compute_l2_readout_skip_l2_ratios(model)
            def _opt_round(v: Any) -> float | None:
                if v is None:
                    return None
                fv = float(v)
                return round(fv, 6) if math.isfinite(fv) else None

            pre_ev_blind_priv = _opt_round(metrics_pre.get("pre_ev_blind_priv"))
            pre_ev_shop_priv = _opt_round(metrics_pre.get("pre_ev_shop_priv"))
            pre_ev_blind_pub = _opt_round(metrics_pre.get("pre_ev_blind_pub"))
            pre_ev_shop_pub = _opt_round(metrics_pre.get("pre_ev_shop_pub"))
            dual_ev_txt = ""
            if pre_ev_blind_priv is not None or pre_ev_blind_pub is not None:
                dual_ev_txt = (
                    f" evB_priv={pre_ev_blind_priv:.3f}" if pre_ev_blind_priv is not None else " evB_priv=-"
                ) + (
                    f" evS_priv={pre_ev_shop_priv:.3f}" if pre_ev_shop_priv is not None else " evS_priv=-"
                ) + (
                    f" evB_pub={pre_ev_blind_pub:.3f}" if pre_ev_blind_pub is not None else " evB_pub=-"
                ) + (
                    f" evS_pub={pre_ev_shop_pub:.3f}" if pre_ev_shop_pub is not None else " evS_pub=-"
                )
            skip_txt = (
                " skip_l2=["
                + " ".join(f"{k}={v:.4f}" for k, v in skip_l2_now.items())
                + "]"
                if skip_l2_now
                else ""
            ) + (
                " mlp_l2=["
                + " ".join(f"{k}={v:.4f}" for k, v in mlp_l2_now.items())
                + "]"
                if mlp_l2_now
                else ""
            ) + (
                " ro_skip_l2=["
                + " ".join(f"{k}={v:.4f}" for k, v in ro_skip_l2_now.items())
                + "]"
                if ro_skip_l2_now
                else ""
            ) + (
                " l2_skip_l2=["
                + " ".join(f"{k}={v:.4f}" for k, v in l2_skip_l2_now.items())
                + "]"
                if l2_skip_l2_now
                else ""
            )
            print(
                "  mod_upd: "
                + " ".join(
                    f"{k}={mod_upd_now[k]:.2e}" for k in mod_upd_now
                )
                + (
                    f" evB={pre_ev_blind_val:.3f}"
                    if pre_ev_blind_val is not None
                    else " evB=-"
                )
                + (
                    f" evS={pre_ev_shop_val:.3f}"
                    if pre_ev_shop_val is not None
                    else " evS=-"
                )
                + dual_ev_txt
                + skip_txt,
                flush=True,
            )

            ppo_last_metrics = {
                "approx_kl": ppo_stats["approx_kl"],
                "value_ev": metrics_pre["overall"]["value_ev"],
                "pre_ev_blind": pre_ev_blind_val,
                "pre_ev_shop": pre_ev_shop_val,
                "pre_ev_blind_priv": pre_ev_blind_priv,
                "pre_ev_shop_priv": pre_ev_shop_priv,
                "pre_ev_blind_pub": pre_ev_blind_pub,
                "pre_ev_shop_pub": pre_ev_shop_pub,
                "skip_l2_ratios": skip_l2_now or None,
                "mlp_l2_ratios": mlp_l2_now or None,
                "ro_skip_l2_ratios": ro_skip_l2_now or None,
                "l2_skip_l2_ratios": l2_skip_l2_now or None,
                "val_calib_loss": ppo_stats.get("val_calib_loss", 0.0),
                "aux_survival_loss": ppo_stats.get("aux_survival_loss", 0.0),
                "p_win_loss": ppo_stats.get("p_win_loss", 0.0),
                "exit_ce": ppo_stats.get("exit_ce", 0.0),
                "exit_acc": ppo_stats.get("exit_acc", 0.0),
                "exit_beta": ppo_stats.get("exit_beta", 0.0),
                "value_mse_norm": metrics_pre["overall"]["value_mse_norm"],
                "beta": beta,
                "progress": progress,
                "clip_fraction": ppo_stats["clip_fraction"],
                "teacher_kl_t1": ppo_stats["teacher_kl_t1"],
                "teacher_kl_temp": ppo_stats["teacher_kl_temp"],
                "shop_entropy": ppo_stats.get("shop_entropy"),
                "pack_entropy": ppo_stats.get("pack_entropy"),
                "module_grad_norms": mod_gn_now,
                "module_update_ratios": mod_upd_now,
            }
            online_state = {
                "stage": "ppo",
                "critic_cycle": critic_cycle,
                "ppo_cycle": cycle_global + 1,
                "next_seed": next_seed,
                "schedule": schedule.state_dict(),
                "kl_anchor_checkpoint": (
                    str(kl_anchor_checkpoint) if kl_anchor_checkpoint is not None else None
                ),
                "ppo_last_metrics": ppo_last_metrics,
                "actor_hash": actor_after,
                "critic_hash": critic_after,
            }
            if value_std_dynamic:
                online_state["value_std_dynamic"] = True
                online_state["value_std_state"] = (
                    {k: float(v) for k, v in value_std_state.items()}
                    if value_std_state is not None
                    else {}
                )
            if plr_manager is not None:
                online_state["plr"] = plr_manager.state_dict()
            if warm_start_meta:
                online_state["warm_start"] = warm_start_meta
            if value_transition_meta:
                online_state["value_support_transition"] = dict(
                    value_transition_meta
                )
            if kl_kickstart_steps > 0:
                online_state["kl_kickstart_steps_done"] = int(kl_kickstart_steps_done)
            if shop_ent_target > 0.0:
                online_state["effective_shop_ent_mult"] = float(effective_shop_ent_mult)
            if sub_ent_band_active:
                online_state["effective_subset_ent_coef"] = float(
                    effective_subset_ent_coef
                )
            if ema_decay > 0.0:
                online_state["ema_decay"] = float(ema_decay)
                online_state["ema_warmup_step"] = int(ema_warmup_step)
                if ema_warmup_keys and ema_warmup_step < 5000:
                    online_state["ema_warmup_keys"] = sorted(ema_warmup_keys)
            if exit_dataset is not None:
                online_state["exit_cycle_idx"] = int(exit_cycle_idx)
                if prev_exit_acc is not None:
                    online_state["prev_exit_acc"] = float(prev_exit_acc)
                if prev_sub_ent is not None:
                    online_state["prev_sub_ent"] = float(prev_sub_ent)
            _save_cycle_checkpoint(
                args,
                model,
                cfg,
                stats,
                online_state,
                optimizer=optimizer,
                cycle=resume_cycle_base + local_cycle + 1,
                global_cycle=cycle_global + 1,
                obs_version=requested_version,
                milestone_state=milestone_state,
                ckpt_saver=ckpt_saver,
                model_state_dict_cpu=cpu_sd_cycle,
                ema_state_dict=ema_state_dict,
                force=(local_cycle == int(effective_cycles) - 1),
            )
            hashes_prev = hashes_after_cycle
        completed_all_cycles = True
    finally:
        ckpt_saver.close()
        if pipeline_executor is not None:
            if pending_future is not None:
                try:
                    pending_future.result()
                except Exception:
                    pass
            pipeline_executor.shutdown(wait=True, cancel_futures=True)
        if async_session is not None:
            try:
                if completed_all_cycles:
                    async_session.graceful_stop(graceful_timeout=5.0)
                else:
                    async_session.close(graceful_timeout=0.2)
            except Exception as exc:
                async_cleanup = {
                    "cleanup_error": f"{type(exc).__name__}: {exc}"
                }
            finally:
                session_cleanup = async_session.cleanup_report()
                if async_cleanup:
                    session_cleanup = {**session_cleanup, **async_cleanup}
                async_cleanup = session_cleanup
                runtime_cfg["async_cleanup"] = dict(async_cleanup)
                if async_storage is not None:
                    runtime_cfg["async_shared_memory"] = {
                        **async_storage.report(),
                        "cleanup": dict(async_cleanup),
                    }
                print(
                    f"[async-ring] cleanup child_joined="
                    f"{async_cleanup.get('child_joined')} "
                    f"exitcode={async_cleanup.get('child_exitcode')} "
                    f"terminated={async_cleanup.get('child_terminated')} "
                    f"shm_cleaned={async_cleanup.get('shm_cleaned')}",
                    flush=True,
                )

    actor_after_all = hashes_prev["actor"]
    macro_trunk_hash_after_all = hashes_prev["macro_trunk"]
    subset_hash_after_all = hashes_prev["subset"]
    macro_trunk_hash_changed = macro_trunk_hash_before_all != macro_trunk_hash_after_all
    if freeze_macro_trunk and macro_trunk_hash_changed:
        raise RuntimeError(
            "--freeze-macro-trunk violated: encoder/36-macro weights changed during training"
        )
    summary = {
        "stage": "ppo",
        "runtime_config": runtime_cfg,
        "checkpoint_in": (
            str(input_checkpoint) if input_checkpoint is not None else "fresh_random_init"
        ),
        "checkpoint_out": str(args.out),
        "fresh_init": bool(input_checkpoint is None),
        "obs_version": requested_version,
        "warm_start": warm_start_meta,
        "resume_partial_requested": bool(getattr(args, "resume_partial", False)),
        "optimize_order": bool(getattr(args, "optimize_order", False)),
        "rollout_steps": args.rollout_steps,
        "cycles": records,
        "actor_hash_before": actor_before_all,
        "actor_hash_after": actor_after_all,
        "macro_trunk_hash_before": macro_trunk_hash_before_all,
        "macro_trunk_hash_after": macro_trunk_hash_after_all,
        "macro_trunk_hash_changed": bool(macro_trunk_hash_changed),
        "subset_hash_before": subset_hash_before_all,
        "subset_hash_after": subset_hash_after_all,
        "subset_hash_changed": bool(subset_hash_before_all != subset_hash_after_all),
        "freeze_macro_trunk": bool(freeze_macro_trunk),
        "asymmetric_macro_kl_only": bool(asymmetric_macro_kl_only),
        "mlp_teacher_loaded": bool(mlp_teacher_loaded),
        "kl_anchor_checkpoint": (
            str(kl_anchor_checkpoint) if kl_anchor_checkpoint is not None else None
        ),
        "value_mean": value_mean,
        "value_std": value_std,
        "value_std_dynamic": bool(value_std_dynamic),
        "value_std_state": (
            {k: float(v) for k, v in value_std_state.items()}
            if value_std_state is not None
            else None
        ),
        "play_score_prior_init": play_score_prior_init,
        "reward_mode": reward_mode,
        "shop_ent_mult": shop_ent_mult,
        "combat_ent_mult": combat_ent_mult,
        "macro_entropy_mean": (
            round(
                float(
                    np.mean(
                        [float(r.get("macro_entropy", 0.0)) for r in records]
                    )
                ),
                6,
            )
            if records
            else 0.0
        ),
        "subset_entropy_mean": (
            round(
                float(
                    np.mean(
                        [float(r.get("subset_entropy", 0.0)) for r in records]
                    )
                ),
                6,
            )
            if records
            else 0.0
        ),
        "policy_head_mode": requested_head_mode,
        "enable_subset_scorer": bool(getattr(args, "enable_subset_scorer", False)),
        "subset_ent_coef": float(getattr(args, "subset_ent_coef", 0.0)),
        "value_scale_before": {
            "value_mean": float(value_scale_before[0]),
            "value_std": float(value_scale_before[1]),
        },
        "value_scale_overridden": bool(
            value_std_override_arg is not None or value_mean_override_arg is not None
        ),
        "stop_on_win": bool(args.stop_on_win),
        "reset_critic_head": bool(reset_critic_head_requested),
        "critic_burnin_cycles": int(burnin_cycles),
        "critic_warmup_updates": int(critic_warmup_total),
        "value_v_min": float(cfg.get("value_v_min", getattr(model, "critic_vmin", 0.0))),
        "value_v_max": float(cfg.get("value_v_max", getattr(model, "critic_vmax", 1.0))),
        "critic_burnin_lr": float(getattr(args, "critic_lr", args.lr)),
        "detach_value_trunk": bool(getattr(model, "detach_value_trunk", False)),
        "steering_log": str(steering_log_path),
        "steering_final": (
            dict(last_steering_final)
            if async_active and last_steering_final is not None
            else (
                json.loads(rollout_state.env.steering_metrics_json())
                if rollout_state is not None
                else {}
            )
        ),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if async_requested:
        staleness_values = [
            float(r.get("staleness_kl", 0.0)) for r in records if "staleness_kl" in r
        ]
        summary["async_ring_buffer"] = {
            "requested": bool(async_requested),
            "active": bool(async_active),
            "fallback_reason": async_fallback_reason,
            "producer_device": async_producer_device if async_active else None,
            "producer_pid": async_producer_pid,
            "policy_lag_cycles": 1 if async_active else 0,
            "slot_capacity": int(total_steps_async) if async_active else None,
            "steps_per_env": int(steps_per_env_async) if async_active else None,
            "shared_memory": (
                dict(runtime_cfg.get("async_shared_memory") or {})
                if async_active
                else None
            ),
            "weight_layout": (
                {
                    "field_count": len(async_weight_layout["fields"]),
                    "used_bytes": int(async_weight_layout["used_bytes"]),
                    "total_bytes": int(async_weight_layout["total_bytes"]),
                    "initial_generation": 1,
                    "final_generation": int(async_latest_generation),
                }
                if async_active and async_weight_layout is not None
                else None
            ),
            "cleanup": dict(async_cleanup) if async_cleanup is not None else None,
            "staleness_kl_mean": (
                round(float(np.mean(staleness_values)), 8)
                if staleness_values
                else None
            ),
            "staleness_kl_max": (
                round(float(np.max(staleness_values)), 8)
                if staleness_values
                else None
            ),
            "staleness_kl_by_cycle": [
                round(float(v), 8) for v in staleness_values
            ],
        }
    if plr_manager is not None:
        summary["plr"] = {
            "enabled": True,
            "restored_from_checkpoint": bool(plr_restored),
            "seed_prefix": str(getattr(args, "seed_prefix", "")),
            "replay_prob": float(getattr(args, "plr_replay_prob", 0.30)),
            "buffer_size": int(plr_effective_capacity),
            "capacity": int(plr_effective_capacity),
            "per_stake_capacity": int(plr_per_stake_cap),
            "staleness_coef": float(getattr(args, "plr_staleness_coef", 0.30)),
            "temperature": float(plr_effective_temperature),
            "ready_size": int(plr_effective_warmup),
            "per_stake_warmup": int(plr_per_stake_warmup),
            "stratified": bool(plr_stratified),
            "max_replays": int(plr_max_replays),
            "score_mode": str(plr_score_mode),
            "stake_mixture": [
                [int(s), float(w)] for s, w in plr_manager.stake_mixture
            ],
            "final": plr_manager.telemetry(),
        }
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    atomic_write_json(summary_path, summary)


