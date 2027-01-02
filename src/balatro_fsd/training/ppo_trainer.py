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
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from balatro_fsd.training.encoder import (
    NUM_MACRO_ACTIONS,
)
from balatro_fsd.training.obs_versions import (
    CONTEXT_GROUPS,
    DEFAULT_OBS_VERSION,
    GROUP_MAX_SLOTS,
    OBS_VERSION,
    OBS_VERSION_V7,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    normalize_obs_version,
    obs_layout_for_version,
)
from balatro_fsd.training.token_encoder import (
    CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_LEGACY,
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
    V41_DEFAULT_CLS_READOUT_INIT_STD,
    V41_DEFAULT_NEW_FEATURE_INIT_STD,
    V42_DEFAULT_READOUT_GATE_INIT,
    V42_DEFAULT_READOUT_MODE,
    compute_l2_readout_skip_l2_ratios,
    compute_mlp_l2_ratios,
    compute_readout_skip_l2_ratios,
    compute_skip_l2_ratios,
    model_kwargs_from_config,
    model_uses_privileged_inputs,
    normalize_v42_readout_mode,
)
from balatro_fsd.review.postgame_review import EXIT_TRAIN_MAX_INDEX
from balatro_fsd.training.exit_distill import (
    ExitDistillationDataset,
    compute_exit_beta,
    compute_exit_ce_loss_and_acc,
)
from balatro_fsd.training.run_foresight import (
    RunForesightHead,
    RunForesightLossWeights,
    compute_run_foresight_targets,
)
from balatro_fsd.training.pwin_calibrator import compute_game_weighted_ece
from balatro_fsd.training.resource_monitor import (
    LightweightTBLogger,
    ResourceMonitor,
    cleanup_segment_boundary,
    format_resource_progress_entry,
)
from balatro_fsd.training.policy_math import (
    PwinEpisodeTracker,
    PwinReplayCache,
    _uniform_subsample_indices,
    compute_aux_econ_targets_2d,
    compute_aux_survival_targets_2d,
    compute_undiscounted_win_targets_2d,
    finalize_rollout_gae_arrays,
    physical_return_value_support,
    public_private_consistency_loss,
    slice_token_inputs_for_model,
    value_support_covers_physical_returns,
)
from balatro_fsd.diagnostics.repr_health import (
    PWIN_CALIB_HIGH_ECE_THRESHOLD,
    binary_calibration_metrics,
    format_token_truncation_warning,
    pwin_advantage_gate_passed,
    token_truncation_delta,
    token_truncation_snapshot,
)
from balatro_fsd.diagnostics.telemetry_sanity import telemetry_sanity_check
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
    subset_select_log_prob,
    update_adaptive_shop_ent_mult,
    update_running_std,
    weights_hash,
)
from balatro_fsd.training.checkpoint import (
    CRITIC_PARAM_PREFIXES,
    clone_model_with_value_support,
    reproject_hl_gauss_value_head,
)
from balatro_fsd.training.policy_math import (
    safe_masked_teacher_kl,
    update_adaptive_sub_ent_coef,
)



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
    NativeTokenRolloutState,
    _empty_stake_bucket_totals,
    _stake_bucket_totals,
    _stake_cycle_telemetry,
    collect_rollout_native,
    finalize_rollout_gae,
    load_config_file,
    load_hard_seeds,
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
# Calibration heads that may be reinitialized independently of the critic.
CALIBRATION_HEAD_PREFIXES: tuple[str, ...] = (
    "p_win_calib_head.",
    "aux_survival_head.",
)
# Allowed trainable prefixes when the policy/encoder is frozen for a whole run.
# Kept separate from CRITIC_HEAD_PREFIXES so --critic-warmup-updates N semantics
# (including aux_survival_head freeze behavior) remain unchanged when the new
# --freeze-policy-encoder flag is False.
FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES: tuple[str, ...] = tuple(
    dict.fromkeys((*CRITIC_HEAD_PREFIXES, *CALIBRATION_HEAD_PREFIXES))
)
_CALIBRATION_RESET_SEED_PWIN = 40_101
_CALIBRATION_RESET_SEED_AUX = 40_102
SUBSET_HEAD_PREFIXES: tuple[str, ...] = ("play_scorer.", "disc_scorer.")
V41_ADAPTER_PARAM_PREFIXES: tuple[str, ...] = (
    "v41_cls_readout_ln.",
    "v41_cls_readout_proj.",
    "pol_readout_proj.",
    "val_readout_proj.",
    "v42_layer_mix_logits",
    "v42_pol_pma_",
    "v42_val_pma_",
    "v43_pol_pma_",
    "v42_readout_gate",
    "v42_pol_readout_gate",
    "v42_val_readout_gate",
    "new_feat_global_proj.",
    "new_feat_group_projs.",
)
V42_GATE_PARAM_NAMES: tuple[str, ...] = (
    "v42_readout_gate",
    "v42_pol_readout_gate",
    "v42_val_readout_gate",
)
MACRO_GATE_LR_PREFIXES: tuple[str, ...] = (
    "v43_combat_macro_gate.", "v43_combat_macro_gate_scale", "pointer_type_skip_mlp_combat."
)
V42_BACKBONE_PARAM_PREFIXES: tuple[str, ...] = (
    "encoder.",
    "global_proj.",
    "group_projs.",
    "type_embedding.",
    "pos_embeddings.",
    "cat_embeddings.",
)
V42_HEAD_PARAM_PREFIXES: tuple[str, ...] = (
    "pointer_type_head",
    "pointer_type_embed",
    "pointer_type_skip_",
    "pointer_entity",
    "pointer_card_",
    "policy_head.",
    "blind_head.",
    "combat_head.",
    "shop_head.",
    "pack_head.",
    "action_net.",
    "play_scorer.",
    "disc_scorer.",
    "subset_scorer",
    "value_head",
    "value_skip_",
    "value_priv_",
    "aux_survival_head.",
    "p_win_head.",
    "ante_head.",
)


def parse_deck_mixture(spec: str | None) -> list[tuple[str, float]] | None:
    """Parse ``--deck-mixture`` like ``"b_red:0.4,b_blue:0.15,..."``.

    Validates non-empty deck keys and positive finite numeric weights; rejects
    booleans, negative/zero/NaN/Inf weights, and malformed pairs. Returns ``None``
    when omitted or empty/whitespace-only.
    """
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError(f"--deck-mixture must be a string or None, got {spec!r}")
    raw_spec = str(spec).strip()
    if not raw_spec:
        return None
    entries: list[tuple[str, float]] = []
    for raw in raw_spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"invalid deck mixture entry {item!r} (expected deck:weight)"
            )
        deck_raw, weight_raw = item.split(":", 1)
        deck_key = deck_raw.strip()
        weight_str = weight_raw.strip()
        if not deck_key:
            raise ValueError(
                f"invalid deck mixture entry {item!r}: deck key must be non-empty"
            )
        if not weight_str or weight_str.lower() in ("true", "false"):
            raise ValueError(
                f"invalid deck mixture weight {weight_raw!r} for deck {deck_key!r}"
            )
        try:
            weight = float(weight_str)
        except ValueError as exc:
            raise ValueError(
                f"invalid deck mixture weight {weight_raw!r} for deck {deck_key!r}"
            ) from exc
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"deck mixture weight must be finite and > 0, got {weight!r} for {deck_key!r}"
            )
        entries.append((deck_key, float(weight)))
    if not entries:
        raise ValueError(
            f"invalid deck mixture {spec!r}: no valid deck:weight entries found"
        )
    return entries


def compute_fdr_deck_priorities(
    by_deck_stake: dict[str, Any] | None,
) -> dict[str, float]:
    """Compute per-deck PLR/FDR priorities from steering ``by_deck_stake`` metrics.

    Aggregates completed episodes and wins across stakes per deck (key prefix
    before ``:s``) and maps lower win rates to higher priorities in ``[1.0, 2.0]``:
    ``priority = 1.0 + (1.0 - win_rate)``.
    """
    if not isinstance(by_deck_stake, dict) or not by_deck_stake:
        return {}
    totals: dict[str, list[float]] = {}
    for key, metric in by_deck_stake.items():
        if not isinstance(key, str) or not isinstance(metric, dict):
            continue
        deck = key.split(":s", 1)[0].strip()
        if not deck:
            continue
        ep_raw = metric.get("episodes", 0)
        wins_raw = metric.get("wins", 0)
        if isinstance(ep_raw, bool) or isinstance(wins_raw, bool):
            continue
        try:
            episodes = float(ep_raw or 0.0)
            wins = float(wins_raw or 0.0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(episodes) or not math.isfinite(wins) or episodes <= 0.0:
            continue
        acc = totals.setdefault(deck, [0.0, 0.0])
        acc[0] += episodes
        acc[1] += max(0.0, min(wins, episodes))
    priorities: dict[str, float] = {}
    for deck, (episodes, wins) in sorted(totals.items()):
        if episodes <= 0.0:
            continue
        win_rate = max(0.0, min(1.0, wins / episodes))
        priorities[deck] = round(1.0 + (1.0 - win_rate), 6)
    return priorities


def _validate_lr_mult(value: Any, name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        mult = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(mult):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if mult < 0.0:
            raise ValueError(f"{name} must be >= 0.0, got {mult!r}")
    elif mult <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {mult!r}")
    return mult
MODULE_DIAG_GROUPS: tuple[str, ...] = (
    "encoder",
    "readout",
    "macro_head",
    "subset_head",
    "value_head",
)


def _validate_v42_gate_lr(value: Any, *, name: str = "--v42-gate-lr") -> float | None:
    """Validate opt-in absolute LR for V42 readout gate parameters (None = disabled)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    try:
        gate_lr = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a finite number >= 0, got {value!r}"
        ) from exc
    if not math.isfinite(gate_lr) or gate_lr < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return gate_lr


def validate_v42_gate_lr_arg(args: Any) -> float | None:
    """Validate CLI ``--v42-gate-lr`` (default None preserves legacy grouping)."""
    return _validate_v42_gate_lr(getattr(args, "v42_gate_lr", None))


def _validate_base_weight_decay(value: Any) -> float:
    """Validate opt-in AdamW base weight decay (default 0.0 legacy)."""
    if isinstance(value, bool):
        raise ValueError(f"--weight-decay must be finite and >= 0, got {value!r}")
    try:
        wd = float(0.0 if value is None else value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"--weight-decay must be finite and >= 0, got {value!r}"
        ) from exc
    if not math.isfinite(wd) or wd < 0.0:
        raise ValueError(f"--weight-decay must be finite and >= 0, got {value!r}")
    return wd


def validate_weight_decay_arg(args: Any) -> float:
    """Validate CLI ``--weight-decay`` (default 0.0 preserves legacy AdamW)."""
    return _validate_base_weight_decay(getattr(args, "weight_decay", 0.0))


def _validate_l2_init_coef(value: Any) -> float:
    """Validate opt-in decoupled L2-Init coefficient (default 0.0 = OFF)."""
    if isinstance(value, bool):
        raise ValueError(f"--l2-init-coef must be finite and >= 0, got {value!r}")
    try:
        coef = float(0.0 if value is None else value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"--l2-init-coef must be finite and >= 0, got {value!r}"
        ) from exc
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"--l2-init-coef must be finite and >= 0, got {value!r}")
    return coef


def validate_l2_init_coef_arg(args: Any) -> float:
    """Validate CLI ``--l2-init-coef`` (default 0.0 = exact 0-ULP no-op)."""
    return _validate_l2_init_coef(getattr(args, "l2_init_coef", 0.0))


def validate_readout_cov_coef_arg(args: Any) -> float:
    """Validate CLI ``--readout-cov-coef`` (default 0.0 = exact 0-ULP no-op)."""
    value = getattr(args, "readout_cov_coef", 0.0)
    if isinstance(value, bool):
        raise ValueError(f"--readout-cov-coef must be finite and >= 0, got {value!r}")
    try:
        coef = float(0.0 if value is None else value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"--readout-cov-coef must be finite and >= 0, got {value!r}") from exc
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"--readout-cov-coef must be finite and >= 0, got {value!r}")
    return coef


def validate_macro_gate_lr_mult_arg(args: Any) -> float:
    raw = getattr(args, "macro_gate_lr_mult", 1.0)
    return _validate_lr_mult(
        1.0 if raw is None else raw, "--macro-gate-lr-mult", allow_zero=False
    )


def validate_query_readout_cov_coef_arg(args: Any) -> float:
    raw = getattr(args, "query_readout_cov_coef", 0.0)
    return _validate_lr_mult(
        0.0 if raw is None else raw, "--query-readout-cov-coef", allow_zero=True
    )


def compute_readout_cov_loss(readout: torch.Tensor) -> torch.Tensor:
    """VICReg variance + off-diagonal covariance penalty in fp32 (no-op if B < 8)."""
    if readout.ndim != 2 or readout.shape[0] < 8 or readout.shape[1] < 2:
        return readout.new_zeros((), dtype=torch.float32)
    with torch.amp.autocast(device_type=readout.device.type, enabled=False):
        h = readout.float()
        h_c = h - h.mean(dim=0, keepdim=True)
        var_loss = F.relu(1.0 - torch.sqrt(h_c.var(dim=0, unbiased=False) + 1e-4)).mean()
        cov = (h_c.T @ h_c) / float(h.shape[0] - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        return var_loss + 0.04 * (off_diag.pow(2).sum() / float(h.shape[1]))


def load_l2_init_anchor_state_dict(
    anchor_path: str | Path,
) -> dict[str, torch.Tensor]:
    """Safely load a fixed-origin L2-Init anchor checkpoint state dict on CPU.

    Prefers ``ema_state_dict`` when present and shape-compatible with
    ``model_state_dict``; falls back to ``model_state_dict``.
    """
    path = Path(anchor_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"L2-Init anchor checkpoint {path} is not a mapping")
    model_sd = payload.get("state_dict")
    if not isinstance(model_sd, Mapping):
        model_sd = payload.get("model_state_dict")
    if not isinstance(model_sd, Mapping):
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            return {str(k): v.detach() for k, v in payload.items()}
        raise ValueError(
            f"L2-Init anchor checkpoint {path} missing 'state_dict' / 'model_state_dict'"
        )
    ema_sd = payload.get("ema_state_dict")
    out: dict[str, torch.Tensor] = {str(k): v.detach() for k, v in model_sd.items()}
    if isinstance(ema_sd, Mapping):
        for k, v in ema_sd.items():
            sk = str(k)
            if (
                sk in out
                and isinstance(v, torch.Tensor)
                and tuple(v.shape) == tuple(out[sk].shape)
            ):
                out[sk] = v.detach()
    return out


def snapshot_l2_init_params(
    model: torch.nn.Module,
    anchor_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> dict[int, torch.Tensor]:
    """Snapshot trainable non-excluded weights for decoupled L2-Init.

    When ``anchor_state_dict`` is supplied, each tracked weight anchors to the
    fixed origin tensor from that checkpoint (falling back to the current param
    only if absent). Kept strictly outside ``nn.Module`` buffers so
    ``state_dict`` keys are 100% unchanged. Excludes LayerNorm, Embedding, bias,
    <2D, gate, ``p_win_calib_head``, and ``deck_stake_film``.
    """
    no_wd_ids = _no_weight_decay_param_ids(model)
    snap: dict[int, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "p_win_calib_head" in name or "deck_stake_film" in name:
            continue
        if _is_weight_decay_excluded(name, param, no_wd_ids):
            continue
        anchor_t = anchor_state_dict.get(name) if anchor_state_dict is not None else None
        if (
            isinstance(anchor_t, torch.Tensor)
            and tuple(anchor_t.shape) == tuple(param.shape)
        ):
            snap[id(param)] = anchor_t.detach().to(
                device=param.device, dtype=param.dtype
            ).clone()
        else:
            snap[id(param)] = param.detach().clone()
    return snap


def compute_l2_init_effective_shrink(
    base_lr: float, l2_init_coef: float, steps_per_seg: int
) -> float:
    """Return cumulative 1-segment contraction toward ``theta_init``."""
    coef = float(l2_init_coef)
    lr = float(base_lr)
    steps = max(0, int(steps_per_seg))
    if coef <= 0.0 or lr <= 0.0 or steps <= 0:
        return 0.0
    alpha = min(0.5, lr * coef)
    return float(1.0 - (1.0 - alpha) ** steps)


def apply_decoupled_l2_init_step(
    optimizer: torch.optim.Optimizer,
    l2_init_params: Mapping[int, torch.Tensor] | None,
    l2_init_coef: float,
    base_lr: float,
) -> int:
    """Apply ``p <- p + alpha * (theta_init - p)`` to tracked trainable weights.

    Returns the number of parameters updated. Exact 0-ULP no-op when
    ``l2_init_coef <= 0.0`` or ``l2_init_params`` is empty.
    """
    coef = float(l2_init_coef)
    lr = float(base_lr)
    if coef <= 0.0 or lr <= 0.0 or not l2_init_params:
        return 0
    alpha = min(0.5, lr * coef)
    updated = 0
    with torch.no_grad():
        for group in optimizer.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                theta0 = l2_init_params.get(id(p))
                if theta0 is None:
                    continue
                p.add_(theta0 - p, alpha=alpha)
                updated += 1
    return updated


def _no_weight_decay_param_ids(model: torch.nn.Module) -> set[int]:
    """Return ids of parameters owned directly by LayerNorm or Embedding modules."""
    ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (torch.nn.LayerNorm, torch.nn.Embedding)):
            for p in module.parameters(recurse=False):
                ids.add(id(p))
    return ids


def _is_weight_decay_excluded(
    name: str,
    param: torch.nn.Parameter,
    no_wd_module_param_ids: set[int],
) -> bool:
    """True for LayerNorm, Embedding, bias, and <2D params (always wd=0.0)."""
    if id(param) in no_wd_module_param_ids:
        return True
    if param.ndim < 2:
        return True
    lower = name.lower()
    if lower.endswith(".bias") or lower == "bias":
        return True
    tokens = [tok for part in lower.split(".") for tok in part.split("_")]
    return any(
        tok in ("norm", "ln", "emb", "embed", "embedding", "gate")
        for tok in tokens
    )


def _adamw_fused_enabled(
    device: torch.device, params: list[torch.nn.Parameter]
) -> bool:
    """Enable fused AdamW on CUDA or on MPS when all trainable params are fp32/fp16."""
    if device.type == "cuda":
        return True
    if device.type == "mps":
        return all(p.dtype in (torch.float32, torch.float16) for p in params)
    return False


def _safe_approx_kl_and_ratio_m1(
    log_ratio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute overflow-safe ``(approx_kl, expm1(safe_log_ratio))`` for telemetry."""
    safe_lr = log_ratio.clamp(-20.0, 20.0)
    ratio_m1 = torch.expm1(safe_lr)
    approx_kl = (ratio_m1 - safe_lr).mean()
    return approx_kl, ratio_m1


def _mps_memory_stats_mb(device: torch.device) -> dict[str, float | None]:
    """Return MPS allocated/driver memory in MB, or None values on non-MPS devices."""
    if (
        device.type != "mps"
        or not hasattr(torch, "mps")
        or not hasattr(torch, "backends")
        or not hasattr(torch.backends, "mps")
        or not torch.backends.mps.is_available()
    ):
        return {
            "mps_allocated_mb": None,
            "mps_driver_allocated_mb": None,
        }
    cur_fn = getattr(torch.mps, "current_allocated_memory", None)
    drv_fn = getattr(torch.mps, "driver_allocated_memory", None)
    return {
        "mps_allocated_mb": (
            round(float(cur_fn()) / (1024.0 * 1024.0), 1)
            if callable(cur_fn)
            else None
        ),
        "mps_driver_allocated_mb": (
            round(float(drv_fn()) / (1024.0 * 1024.0), 1)
            if callable(drv_fn)
            else None
        ),
    }


def _resolve_critic_warmup_updates_done(
    *,
    prev_online_state: dict[str, Any] | None = None,
    critic_warmup_total: int = 0,
    critic_warmup_remaining: int = 0,
    critic_warmup_done: int = 0,
) -> int:
    """Resolve persisted critic_warmup_updates_done without regressing on reassignment."""
    prev_done = 0
    if isinstance(prev_online_state, dict):
        raw = prev_online_state.get("critic_warmup_updates_done", 0)
        if raw is not None:
            prev_done = int(raw)
    done = max(prev_done, int(critic_warmup_done))
    total = int(critic_warmup_total)
    if total > 0:
        done = max(done, total - int(critic_warmup_remaining))
    return max(0, done)


def validate_run_foresight_args(args: argparse.Namespace) -> tuple[float, float]:
    """Fail fast on invalid ``--run-foresight-coef`` or ``--run-foresight-trunk-grad-scale``."""
    raw_coef = getattr(args, "run_foresight_coef", 0.0)
    if raw_coef is None:
        coef = 0.0
    elif isinstance(raw_coef, bool) or not math.isfinite(float(raw_coef)) or float(raw_coef) < 0.0:
        raise ValueError(f"--run-foresight-coef must be finite and >= 0, got {raw_coef!r}")
    else:
        coef = float(raw_coef)
    raw_scale = getattr(args, "run_foresight_trunk_grad_scale", 0.15)
    if raw_scale is None:
        scale = 0.15
    elif isinstance(raw_scale, bool) or not math.isfinite(float(raw_scale)) or float(raw_scale) < 0.0:
        raise ValueError(
            f"--run-foresight-trunk-grad-scale must be finite and >= 0, got {raw_scale!r}"
        )
    else:
        scale = float(raw_scale)
    return coef, scale


def compute_episode_length_weights_2d(
    dones_2d: np.ndarray,
    truncated_2d: np.ndarray | None = None,
) -> np.ndarray:
    """Per-step ``1.0 / ep_len`` weights over ``[n_envs, steps]`` completed episodes.

    Unresolved rollout tails and truncated episodes receive ``0.0`` so every
    complete non-truncated episode contributes equal total weight ``1.0``.
    """
    dones = np.asarray(dones_2d, dtype=bool)
    if dones.ndim != 2:
        raise ValueError(f"dones_2d must be 2D [n_envs, steps], got {dones.shape}")
    truncated = (
        np.asarray(truncated_2d, dtype=bool) if truncated_2d is not None else None
    )
    if truncated is not None and truncated.shape != dones.shape:
        raise ValueError(
            f"truncated_2d shape {truncated.shape} != dones_2d shape {dones.shape}"
        )
    n_envs, steps = dones.shape
    weights = np.zeros((n_envs, steps), dtype=np.float32)
    for e in range(n_envs):
        start = 0
        for t in range(steps):
            if dones[e, t]:
                is_trunc = bool(truncated[e, t]) if truncated is not None else False
                if not is_trunc:
                    ep_len = t - start + 1
                    weights[e, start : t + 1] = np.float32(1.0 / float(ep_len))
                start = t + 1
    return weights


def compute_fresh_episode_stats(
    episodes_finished: int,
    wins: int,
    fdr_episodes_completed: int,
    fdr_wins: int,
) -> dict[str, int | float]:
    """Additive split of fresh (non-FDR) completed episodes and wins."""
    total_ep = max(0, int(episodes_finished or 0))
    total_w = max(0, int(wins or 0))
    fdr_ep = max(0, int(fdr_episodes_completed or 0))
    fdr_w = max(0, int(fdr_wins or 0))
    fresh_ep = max(0, total_ep - fdr_ep)
    fresh_w = max(0, min(fresh_ep, total_w - fdr_w))
    fresh_wr_pct = round(100.0 * fresh_w / fresh_ep, 2) if fresh_ep > 0 else 0.0
    return {
        "fresh_episodes": int(fresh_ep),
        "fresh_wins": int(fresh_w),
        "fresh_win_rate_pct": float(fresh_wr_pct),
    }


def accumulate_fdr_cumulative_totals(
    cumulative_episodes_completed: int,
    cumulative_wins: int,
    cycle_episodes_completed: int,
    cycle_wins: int,
) -> tuple[int, int]:
    """Add one cycle's per-cycle FDR counts to segment cumulative totals."""
    return (
        max(0, int(cumulative_episodes_completed or 0))
        + max(0, int(cycle_episodes_completed or 0)),
        max(0, int(cumulative_wins or 0)) + max(0, int(cycle_wins or 0)),
    )


def build_fdr_steering_cycle_fields(
    *,
    cumulative_episodes_completed: int,
    cumulative_wins: int,
    cycle_episodes_completed: int,
    cycle_wins: int,
    episodes_finished: int,
    wins: int,
    cycle_win_rate: float,
) -> tuple[dict[str, int | float], int, int]:
    """Build per-cycle steering FDR/fresh fields and updated cumulative totals.

    Per-cycle ``fdr_episodes_completed``/``fdr_wins`` stay per-cycle for
    backward compatibility with cumulative JSONL parsers; the fresh split uses
    cumulative FDR totals against cumulative segment episodes/wins.
    """
    cum_ep, cum_w = accumulate_fdr_cumulative_totals(
        cumulative_episodes_completed,
        cumulative_wins,
        cycle_episodes_completed,
        cycle_wins,
    )
    fields: dict[str, int | float] = {
        "fdr_episodes_completed": int(max(0, int(cycle_episodes_completed or 0))),
        "fdr_wins": int(max(0, int(cycle_wins or 0))),
        "fdr_win_rate": float(cycle_win_rate),
    }
    fields.update(
        compute_fresh_episode_stats(episodes_finished, wins, cum_ep, cum_w)
    )
    return fields, cum_ep, cum_w


def apply_fdr_final_summary_fields(
    steering_final: dict[str, Any],
    *,
    fdr_episodes_completed: int,
    fdr_wins: int,
) -> dict[str, Any]:
    """Write cumulative FDR totals + fresh split into final steering summary."""
    ep_final = int(steering_final.get("episodes_finished", 0) or 0)
    if "wins" in steering_final and steering_final.get("wins") is not None:
        wins_final = int(steering_final["wins"])
    else:
        losses_final = int(steering_final.get("losses", 0) or 0)
        wins_final = max(0, ep_final - losses_final)
    fdr_ep = max(0, int(fdr_episodes_completed or 0))
    fdr_w = max(0, int(fdr_wins or 0))
    steering_final["fdr_episodes_completed"] = fdr_ep
    steering_final["fdr_wins"] = fdr_w
    steering_final.update(
        compute_fresh_episode_stats(ep_final, wins_final, fdr_ep, fdr_w)
    )
    return steering_final


def _safe_masked_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    temperature: float = 1.0,
    is_log_probs: bool = False,
) -> torch.Tensor:
    """Delegate to unified ``policy_math.safe_masked_teacher_kl``."""
    return safe_masked_teacher_kl(
        student_logits,
        teacher_logits,
        action_mask,
        temperature=temperature,
        is_log_probs=is_log_probs,
    )


def build_ppo_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    device: torch.device,
    skip_lr_mult: float = 1.0,
    macro_gate_lr_mult: float = 1.0,
    skip_weight_decay: float | None = None,
    p_win_lr_mult: float = 1.0,
    v41_adapter_lr_mult: float = 1.0,
    v42_backbone_lr_mult: float = 1.0,
    v42_head_lr_mult: float = 1.0,
    v42_gate_lr: float | None = None,
    base_weight_decay: float = 0.0,
) -> torch.optim.AdamW:
    """Create AdamW with optional physics-skip, p_win_calib_head, V41 adapter, and V42 differential LR/WD groups."""
    base_weight_decay = _validate_base_weight_decay(base_weight_decay)
    v42_backbone_lr_mult = _validate_lr_mult(
        v42_backbone_lr_mult, "--v42-backbone-lr-mult", allow_zero=True
    )
    v42_head_lr_mult = _validate_lr_mult(
        v42_head_lr_mult, "--v42-head-lr-mult", allow_zero=False
    )
    v42_gate_lr = _validate_v42_gate_lr(v42_gate_lr)
    macro_gate_lr_mult = _validate_lr_mult(
        macro_gate_lr_mult, "--macro-gate-lr-mult", allow_zero=False
    )
    split_macro_gate = abs(macro_gate_lr_mult - 1.0) > 1e-12
    split_pwin = abs(float(p_win_lr_mult) - 1.0) > 1e-12
    split_v41_adapter = abs(float(v41_adapter_lr_mult) - 1.0) > 1e-12
    split_v42_backbone = abs(v42_backbone_lr_mult - 1.0) > 1e-12
    split_v42_head = abs(v42_head_lr_mult - 1.0) > 1e-12
    split_v42_gate = v42_gate_lr is not None
    use_split = (
        abs(float(skip_lr_mult) - 1.0) > 1e-12
        or skip_weight_decay is not None
        or split_pwin
        or split_v41_adapter
        or split_v42_backbone
        or split_v42_head
        or split_v42_gate
        or base_weight_decay > 0.0
        or split_macro_gate
    )
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    fused = _adamw_fused_enabled(device, trainable_params)
    if not use_split:
        return torch.optim.AdamW(
            trainable_params,
            lr=float(lr),
            weight_decay=float(base_weight_decay),
            fused=fused,
        )
    no_wd_ids = _no_weight_decay_param_ids(model)
    buckets: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "base": [],
        "skip": [],
        "pwin": [],
        "v41_adapter": [],
        "v42_backbone": [],
        "v42_head": [],
        "v42_gate": [],
        "macro_gate": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if split_pwin and name.startswith(("p_win_calib_head.", "aux_econ_head.")):
            buckets["pwin"].append((name, param))
        elif split_macro_gate and name.startswith(MACRO_GATE_LR_PREFIXES):
            buckets["macro_gate"].append((name, param))
        elif name.startswith(PHYSICS_SKIP_PARAM_PREFIXES) and (
            abs(float(skip_lr_mult) - 1.0) > 1e-12 or skip_weight_decay is not None
        ):
            buckets["skip"].append((name, param))
        elif split_v42_gate and name.startswith(V42_GATE_PARAM_NAMES):
            buckets["v42_gate"].append((name, param))
        elif split_v41_adapter and name.startswith(V41_ADAPTER_PARAM_PREFIXES):
            buckets["v41_adapter"].append((name, param))
        elif split_v42_backbone and name.startswith(V42_BACKBONE_PARAM_PREFIXES):
            buckets["v42_backbone"].append((name, param))
        elif split_v42_head and name.startswith(V42_HEAD_PARAM_PREFIXES):
            buckets["v42_head"].append((name, param))
        else:
            buckets["base"].append((name, param))

    groups: list[dict[str, Any]] = []

    def _append_bucket(
        items: list[tuple[str, torch.nn.Parameter]],
        *,
        lr_mult: float,
        weight_decay: float,
    ) -> None:
        if not items:
            return
        eff_lr = float(lr) * float(lr_mult)
        eff_wd = float(weight_decay)
        if eff_wd <= 0.0:
            groups.append(
                {
                    "params": [p for _, p in items],
                    "lr": eff_lr,
                    "weight_decay": 0.0,
                    "lr_mult": float(lr_mult),
                }
            )
            return
        decay_params: list[torch.nn.Parameter] = []
        nodecay_params: list[torch.nn.Parameter] = []
        for pname, p in items:
            if _is_weight_decay_excluded(pname, p, no_wd_ids):
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        if decay_params:
            groups.append(
                {
                    "params": decay_params,
                    "lr": eff_lr,
                    "weight_decay": eff_wd,
                    "lr_mult": float(lr_mult),
                }
            )
        if nodecay_params:
            groups.append(
                {
                    "params": nodecay_params,
                    "lr": eff_lr,
                    "weight_decay": 0.0,
                    "lr_mult": float(lr_mult),
                }
            )

    _append_bucket(buckets["base"], lr_mult=1.0, weight_decay=float(base_weight_decay))
    if not groups and not any(
        buckets[k]
        for k in (
            "skip", "macro_gate", "pwin", "v41_adapter", "v42_backbone", "v42_head", "v42_gate"
        )
    ):
        groups.append(
            {
                "params": [],
                "lr": float(lr),
                "weight_decay": float(base_weight_decay),
                "lr_mult": 1.0,
            }
        )
    if buckets["macro_gate"]:
        _append_bucket(
            buckets["macro_gate"],
            lr_mult=float(macro_gate_lr_mult),
            weight_decay=0.0,
        )
    if buckets["skip"]:
        eff_skip_wd = (
            float(skip_weight_decay)
            if skip_weight_decay is not None
            else float(base_weight_decay)
        )
        _append_bucket(buckets["skip"], lr_mult=float(skip_lr_mult), weight_decay=eff_skip_wd)
    if buckets["pwin"]:
        _append_bucket(buckets["pwin"], lr_mult=float(p_win_lr_mult), weight_decay=0.0)
    if buckets["v41_adapter"]:
        _append_bucket(
            buckets["v41_adapter"],
            lr_mult=float(v41_adapter_lr_mult),
            weight_decay=float(base_weight_decay),
        )
    if buckets["v42_backbone"]:
        _append_bucket(
            buckets["v42_backbone"],
            lr_mult=float(v42_backbone_lr_mult),
            weight_decay=(0.0 if v42_backbone_lr_mult == 0.0 else float(base_weight_decay)),
        )
    if buckets["v42_head"]:
        _append_bucket(
            buckets["v42_head"],
            lr_mult=float(v42_head_lr_mult),
            weight_decay=float(base_weight_decay),
        )
    if buckets["v42_gate"]:
        assert v42_gate_lr is not None
        base_lr_for_mult = float(lr)
        gate_lr_mult = (
            float(v42_gate_lr) / base_lr_for_mult
            if math.isfinite(base_lr_for_mult) and base_lr_for_mult > 0.0
            else 1.0
        )
        groups.append(
            {
                "params": [p for _, p in buckets["v42_gate"]],
                "lr": float(v42_gate_lr),
                "weight_decay": 0.0,
                "lr_mult": float(gate_lr_mult),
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


V42_SP_L0_2_PREFIXES: tuple[str, ...] = (
    "encoder.layers.0.",
    "encoder.layers.1.",
    "encoder.layers.2.",
    "global_proj.",
    "group_projs.",
    "new_feat_global_proj.",
    "new_feat_group_projs.",
)

V42_SP_L3_VAL_PREFIXES: tuple[str, ...] = (
    "encoder.layers.3.",
    "val_readout_proj.",
    "v42_val_pma_",
    "value_head",
    "value_skip_",
    "value_priv_",
    "critic_mlp.",
    "mean_pool_val_skip.",
    "l2_pool_val_skip.",
    "phase_readout_val_",
)


def v42_sp_layer_prefixes(num_layers: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return dynamic S&P ``(lower_and_input_prefixes, final_layer_and_val_prefixes)``.

    For 4L models this matches ``V42_SP_L0_2_PREFIXES`` (L0..L2) and
    ``V42_SP_L3_VAL_PREFIXES`` (L3). For 6L+ models it keeps L0..L{N-2} in the
    lower/backbone tier and maps L{N-1} to the final/value tier so no layers are
    dropped from Shrink-and-Perturb.
    """
    n_layers = max(1, int(num_layers))
    lower_non_layer = tuple(
        p for p in V42_SP_L0_2_PREFIXES if not p.startswith("encoder.layers.")
    )
    final_non_layer = tuple(
        p for p in V42_SP_L3_VAL_PREFIXES if not p.startswith("encoder.layers.")
    )
    lower_layers = tuple(
        f"encoder.layers.{i}." for i in range(max(1, n_layers - 1))
    )
    final_layer = (
        (f"encoder.layers.{n_layers - 1}.",) if n_layers >= 2 else ()
    )
    return (lower_layers + lower_non_layer, final_layer + final_non_layer)

V42_SP_POL_PREFIXES: tuple[str, ...] = (
    "pol_readout_proj.",
    "v41_cls_readout_proj.",
    "v42_pol_pma_",
    "readout_attn.",
    "readout_proj.",
    "context_fuse.",
    "pointer_",
    "policy_head.",
    "blind_head.",
    "combat_head.",
    "shop_head.",
    "pack_head.",
    "action_net.",
    "play_scorer.",
    "disc_scorer.",
    "subset_scorer",
    "mean_pool_pol_skip.",
    "l2_pool_pol_skip.",
    "phase_readout_pol_",
)


def _validate_sp_lambda(value: Any, name: str) -> float:
    lam = float(value)
    if not math.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    return lam


def apply_asymmetric_shrink_perturb(
    model: Any,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    ema_state_dict: dict[str, torch.Tensor] | None = None,
    l0_2_lambda: float = 1.0,
    l3_val_lambda: float = 0.75,
    pol_lambda: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """V42-R2 3-tier asymmetric Shrink-and-Perturb with safety guards.

    Formula: ``w <- lam * w + (1 - lam) * w_init``, where ``w_init`` is sampled
    deterministically on CPU using standard module init distributions and cast to
    ``(param.device, param.dtype)``.

    Explicit blacklist (unconditionally ``lam=1.0``, 0 bits modified):
      * ``nn.LayerNorm`` params & names containing ``norm`` / ``_ln`` / ``.ln``
      * Positional/Token embeddings (``pos_embeddings``, ``type_embedding``,
        ``cat_embeddings``, any ``nn.Embedding``, or ``"embed"`` in lowercase name)
      * ``p_win_calib_head.``
      * All ``.bias`` parameters
      * All ``< 2D`` tensors (including scalar/1D gates)
      * Non-floating-point tensors

    Safety guards when any parameter is perturbed (``lam < 1.0``):
      1. Partial Adam state reset (delete ``optimizer.state[p]`` ONLY for perturbed params)
      2. EMA sync (re-clone all ``model.state_dict()`` tensors into ``ema_state_dict``)
      3. Critic warmup minimum of 3 updates (returned as ``critic_warmup_min_updates``)
    """
    lam_l0_2 = _validate_sp_lambda(l0_2_lambda, "l0_2_lambda")
    lam_l3_val = _validate_sp_lambda(l3_val_lambda, "l3_val_lambda")
    lam_pol = _validate_sp_lambda(pol_lambda, "pol_lambda")

    blacklist_param_ids: set[int] = set()
    mha_in_proj_ids: set[int] = set()
    linear_weight_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (torch.nn.LayerNorm, torch.nn.Embedding)):
            for p in mod.parameters(recurse=False):
                blacklist_param_ids.add(id(p))
        elif isinstance(mod, torch.nn.MultiheadAttention):
            if mod.in_proj_weight is not None:
                mha_in_proj_ids.add(id(mod.in_proj_weight))
        elif isinstance(mod, torch.nn.Linear):
            linear_weight_ids.add(id(mod.weight))

    tier_lams: dict[str, float] = {
        "l0_2": lam_l0_2,
        "l3_val": lam_l3_val,
        "pol": lam_pol,
    }
    tier_counts: dict[str, int] = {"l0_2": 0, "l3_val": 0, "pol": 0}
    tier_sq_before: dict[str, float] = {"l0_2": 0.0, "l3_val": 0.0, "pol": 0.0}
    tier_sq_after: dict[str, float] = {"l0_2": 0.0, "l3_val": 0.0, "pol": 0.0}

    applied_count = 0
    excluded_count = 0
    blacklist_count = 0
    preserved_count = 0
    perturbed_params: list[torch.Tensor] = []

    enc_mod = getattr(model, "encoder", None)
    enc_layers = getattr(enc_mod, "layers", None) if enc_mod is not None else None
    n_layers = len(enc_layers) if enc_layers is not None else int(getattr(model, "num_layers", 4))
    sp_lower_prefixes, sp_final_val_prefixes = v42_sp_layer_prefixes(n_layers)

    with torch.no_grad():
        for idx, (name, param) in enumerate(model.named_parameters()):
            if not param.is_floating_point():
                excluded_count += 1
                continue
            lower = name.lower()
            is_blacklisted = (
                id(param) in blacklist_param_ids
                or "norm" in lower
                or "_ln" in lower
                or ".ln" in lower
                or "pos_embeddings" in name
                or "type_embedding" in name
                or "cat_embeddings" in name
                or "embed" in lower
                or name.startswith("p_win_calib_head.")
                or name.endswith(".bias")
                or param.ndim < 2
            )
            if is_blacklisted:
                blacklist_count += 1
                excluded_count += 1
                continue

            if name.startswith(sp_lower_prefixes):
                tier = "l0_2"
            elif name.startswith(sp_final_val_prefixes):
                tier = "l3_val"
            elif name.startswith(V42_SP_POL_PREFIXES):
                tier = "pol"
            else:
                preserved_count += 1
                excluded_count += 1
                continue

            lam = tier_lams[tier]
            tier_counts[tier] += 1
            before_f = param.detach().float()
            sq_b = float(torch.sum(before_f * before_f).item())
            tier_sq_before[tier] += sq_b

            if lam >= 1.0:
                tier_sq_after[tier] += sq_b
                continue

            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) + int(idx))
            w_init_cpu = torch.empty(
                tuple(param.shape),
                dtype=torch.float32,
                device="cpu",
            )
            if id(param) in mha_in_proj_ids or name.endswith("in_proj_weight"):
                torch.nn.init.xavier_uniform_(w_init_cpu, generator=gen)
            elif id(param) in linear_weight_ids or param.ndim == 2:
                torch.nn.init.kaiming_uniform_(
                    w_init_cpu, a=math.sqrt(5), generator=gen
                )
            else:
                torch.nn.init.kaiming_uniform_(
                    w_init_cpu, a=math.sqrt(5), generator=gen
                )
            w_init = w_init_cpu.to(device=param.device, dtype=param.dtype)
            param.data.mul_(lam).add_(w_init, alpha=1.0 - lam)
            after_f = param.detach().float()
            tier_sq_after[tier] += float(torch.sum(after_f * after_f).item())
            perturbed_params.append(param)
            applied_count += 1

    triggered = bool(applied_count > 0)
    adam_reset_count = 0
    if triggered and optimizer is not None:
        for p in perturbed_params:
            if p in optimizer.state:
                del optimizer.state[p]
                adam_reset_count += 1

    ema_synced = False
    if triggered and ema_state_dict is not None:
        for k, v in model.state_dict().items():
            target_dev = ema_state_dict[k].device if k in ema_state_dict else v.device
            ema_state_dict[k] = (
                v.detach().to(device=target_dev, dtype=v.dtype).clone()
            )
        ema_synced = True

    return {
        "triggered": triggered,
        "applied_count": int(applied_count),
        "excluded_count": int(excluded_count),
        "blacklist_count": int(blacklist_count),
        "preserved_count": int(preserved_count),
        "adam_reset_count": int(adam_reset_count),
        "ema_synced": bool(ema_synced),
        "critic_warmup_min_updates": 3 if triggered else 0,
        "seed": int(seed),
        "tiers": {
            tier: {
                "count": int(tier_counts[tier]),
                "lambda": float(tier_lams[tier]),
                "l2_norm_before": float(math.sqrt(max(0.0, tier_sq_before[tier]))),
                "l2_norm_after": float(math.sqrt(max(0.0, tier_sq_after[tier]))),
            }
            for tier in ("l0_2", "l3_val", "pol")
        },
    }


def _classify_param_module(name: str) -> str:
    """Classify a parameter name into one of 5 lightweight diagnostic groups."""
    if name.startswith(
        (
            *CRITIC_PARAM_PREFIXES,
            *CRITIC_HEAD_PREFIXES,
            *CALIBRATION_HEAD_PREFIXES,
            "value_head_priv_",
            "value_skip_",
            "value_priv_",
        )
    ):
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
            "mean_pool_",
            "l2_pool_",
            "phase_readout_",
            "v41_cls_readout_ln.",
            "v41_cls_readout_proj.",
            "pol_readout_proj.",
            "val_readout_proj.",
            "v42_layer_mix_logits",
            "v42_pol_pma_",
            "v42_val_pma_",
            "v43_pol_pma_",
            "deck_stake_film.",
            "v42_readout_gate",
            "v42_pol_readout_gate",
            "v42_val_readout_gate",
            "norm.",
        )
    ):
        return "readout"
    # Direct new-feature adapters belong to the input encoder path so they never
    # mask a frozen readout group in module_update_ratios.
    if name.startswith(("new_feat_group_projs.", "new_feat_global_proj.")):
        return "encoder"
    if name.startswith(
        (
            "pointer_",
            "v43_combat_macro_gate",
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


def _module_grad_sq_stats(
    trainable_named: list[tuple[str, torch.Tensor]],
) -> dict[str, float]:
    """Per-module gradient squared norms with a single consolidated device sync."""
    g_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
    terms: list[torch.Tensor] = []
    groups: list[str] = []
    for p_name, p in trainable_named:
        if p.grad is None:
            continue
        grp = _classify_param_module(p_name)
        gv = p.grad.detach().float()
        terms.append(torch.sum(gv * gv))
        groups.append(grp)
    if terms:
        values = torch.stack(terms).cpu().tolist()
        for grp, value in zip(groups, values):
            g_sq[grp] += float(value)
    return g_sq


def _snapshot_trainable_params(
    trainable_named: list[tuple[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Snapshot trainable params with one flat copy per dtype (few allocations)."""
    by_dtype: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for name, p in trainable_named:
        by_dtype.setdefault(p.dtype, []).append((name, p))
    snapshot: dict[str, torch.Tensor] = {}
    for entries in by_dtype.values():
        if len(entries) == 1:
            name, p = entries[0]
            snapshot[name] = p.detach().clone()
            continue
        flat = torch.cat([p.detach().reshape(-1) for _, p in entries], dim=0)
        offset = 0
        for name, p in entries:
            numel = int(p.numel())
            snapshot[name] = flat[offset : offset + numel].view(p.shape)
            offset += numel
    return snapshot


def _module_update_sq_stats(
    trainable_named: list[tuple[str, torch.Tensor]],
    w_before: dict[str, torch.Tensor],
) -> tuple[dict[str, float], dict[str, float], dict[str, bool]]:
    """Per-module weight-delta/base squared norms with one consolidated sync."""
    diff_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
    base_sq: dict[str, float] = {g: 0.0 for g in MODULE_DIAG_GROUPS}
    has_grp: dict[str, bool] = {g: False for g in MODULE_DIAG_GROUPS}
    terms: list[torch.Tensor] = []
    meta: list[tuple[str, bool]] = []
    for p_name, p in trainable_named:
        grp = _classify_param_module(p_name)
        has_grp[grp] = True
        wb = w_before[p_name]
        dw = p.detach().float() - wb.float()
        wf = wb.float()
        terms.append(torch.sum(dw * dw))
        terms.append(torch.sum(wf * wf))
        meta.append((grp, True))
        meta.append((grp, False))
    if terms:
        values = torch.stack(terms).cpu().tolist()
        for (grp, is_diff), value in zip(meta, values):
            if is_diff:
                diff_sq[grp] += float(value)
            else:
                base_sq[grp] += float(value)
    return diff_sq, base_sq, has_grp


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


_EMA_FOREACH_DTYPES = (torch.float32, torch.float64)
_EMA_FOREACH_DEVICE_SUPPORT: dict[str, bool] = {}


def _ema_foreach_supported(device: torch.device) -> bool:
    """Probe once per device type whether batched scalar foreach ops are usable."""
    key = device.type
    cached = _EMA_FOREACH_DEVICE_SUPPORT.get(key)
    if cached is not None:
        return cached
    ok = hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_")
    if ok:
        try:
            with torch.no_grad():
                probe_a = torch.ones((1,), dtype=torch.float32, device=device)
                probe_b = torch.ones((2,), dtype=torch.float32, device=device)
                torch._foreach_mul_([probe_a, probe_b], 0.9)
                torch._foreach_add_([probe_a, probe_b], [probe_a, probe_b], alpha=0.1)
        except (RuntimeError, NotImplementedError, TypeError):
            ok = False
    _EMA_FOREACH_DEVICE_SUPPORT[key] = ok
    return ok


def _build_ema_update_plan(
    ema_state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    *,
    warmup_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Capture source/EMA parameter pairs once for repeated shadow updates.

    The plan keeps the exact per-parameter ``mul_(d).add_(src, alpha=1-d)``
    arithmetic. Homogeneous contiguous float32/float64 tensors on one device are
    grouped into batched ``_foreach_mul_``/``_foreach_add_`` calls (bit-identical
    to the scalar ops on CPU); float16/bfloat16, non-contiguous, mismatched
    device/dtype tensors and aliased state fall back to the exact scalar path.
    """
    normal_groups: dict[
        tuple[torch.device, torch.dtype],
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ] = {}
    warm_groups: dict[
        tuple[torch.device, torch.dtype],
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ] = {}
    fallback: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
    copy_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    legacy_entries: list[tuple[torch.Tensor, torch.Tensor, bool, bool]] = []
    storage_ptrs: set[int] = set()
    aliased = False
    with torch.no_grad():
        for key, param in model.state_dict().items():
            ema_t = ema_state_dict.get(key)
            if ema_t is None:
                # Let the exact legacy loop perform clone-and-skip semantics.
                return {"incomplete": True}
            src = param.detach()
            for tensor in (ema_t, src):
                try:
                    ptr = int(tensor.untyped_storage().data_ptr())
                except (AttributeError, RuntimeError):
                    ptr = 0
                if ptr != 0:
                    if ptr in storage_ptrs:
                        aliased = True
                    else:
                        storage_ptrs.add(ptr)
            is_warm = bool(warmup_keys and key in warmup_keys)
            is_float = bool(ema_t.is_floating_point())
            legacy_entries.append((ema_t, src, is_warm, is_float))
            if not is_float:
                copy_pairs.append((ema_t, src))
                continue
            if (
                ema_t.layout == torch.strided
                and src.layout == torch.strided
                and ema_t.device == src.device
                and ema_t.dtype == src.dtype
                and ema_t.dtype in _EMA_FOREACH_DTYPES
                and ema_t.shape == src.shape
                and ema_t.is_contiguous()
                and src.is_contiguous()
            ):
                target_groups = warm_groups if is_warm else normal_groups
                bucket = target_groups.setdefault((ema_t.device, ema_t.dtype), ([], []))
                bucket[0].append(ema_t)
                bucket[1].append(src)
            else:
                fallback.append((ema_t, src, is_warm))
    if aliased:
        return {
            "legacy": True,
            "entries": legacy_entries,
        }
    for groups, is_warm in ((normal_groups, False), (warm_groups, True)):
        if not groups:
            continue
        device = next(iter(groups))[0]
        if not _ema_foreach_supported(device):
            for emas, srcs in groups.values():
                fallback.extend(
                    (ema, src, is_warm)
                    for ema, src in zip(emas, srcs, strict=False)
                )
            groups.clear()
    return {
        "normal_groups": normal_groups,
        "warm_groups": warm_groups,
        "fallback": fallback,
        "copy_pairs": copy_pairs,
    }


def _apply_ema_update_plan(
    plan: dict[str, Any],
    d: float,
    d_warm: float,
    *,
    use_warmup: bool,
) -> None:
    with torch.no_grad():
        if plan.get("legacy"):
            for ema_t, src, is_warm, is_float in plan["entries"]:
                if src.device != ema_t.device:
                    src = src.to(device=ema_t.device)
                if is_float:
                    eff_d = d_warm if (use_warmup and is_warm) else d
                    ema_t.mul_(eff_d).add_(src, alpha=1.0 - eff_d)
                else:
                    ema_t.copy_(src)
            return
        for groups, eff_d in (
            (plan["normal_groups"], d),
            (plan["warm_groups"], d_warm if use_warmup else d),
        ):
            alpha = 1.0 - eff_d
            for emas, srcs in groups.values():
                if len(emas) == 1:
                    emas[0].mul_(eff_d).add_(srcs[0], alpha=alpha)
                else:
                    torch._foreach_mul_(emas, eff_d)
                    torch._foreach_add_(emas, srcs, alpha=alpha)
        for ema_t, src, is_warm in plan["fallback"]:
            if src.device != ema_t.device:
                src = src.to(device=ema_t.device)
            eff_d = d_warm if (use_warmup and is_warm) else d
            ema_t.mul_(eff_d).add_(src, alpha=1.0 - eff_d)
        for ema_t, src in plan["copy_pairs"]:
            if src.device != ema_t.device:
                src = src.to(device=ema_t.device)
            ema_t.copy_(src)


def _update_ema_state_dict_legacy(
    ema_state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    d: float,
    d_warm: float,
    *,
    warmup_keys: set[str] | frozenset[str] | None,
    use_warmup: bool,
) -> None:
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
                eff_d = (
                    d_warm
                    if (use_warmup and warmup_keys and key in warmup_keys)
                    else d
                )
                ema_t.mul_(eff_d).add_(src, alpha=1.0 - eff_d)
            else:
                ema_t.copy_(src)


def update_ema_state_dict(
    ema_state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    decay: float,
    *,
    warmup_keys: set[str] | frozenset[str] | None = None,
    warmup_step: int | None = None,
    plan: dict[str, Any] | None = None,
) -> None:
    """In-place exponential moving average update of shadow eval weights.

    When ``warmup_keys`` and ``warmup_step`` are supplied, newly initialized
    parameters use the standard warmup ramp ``min(decay, (1 + step) / (10 + step))``
    to eliminate cold-start lag while preserving ``decay`` for pretrained weights.
    ``plan`` may be prebuilt once with ``_build_ema_update_plan`` to avoid a
    ``model.state_dict()`` rebuild on every minibatch; behavior is identical.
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
    if plan is None:
        plan = _build_ema_update_plan(
            ema_state_dict, model, warmup_keys=warmup_keys
        )
    if plan.get("incomplete"):
        _update_ema_state_dict_legacy(
            ema_state_dict,
            model,
            d,
            d_warm,
            warmup_keys=warmup_keys,
            use_warmup=use_warmup,
        )
        return
    _apply_ema_update_plan(plan, d, d_warm, use_warmup=use_warmup)


def _init_value_linear(layer: torch.nn.Linear) -> None:
    """Initialize a public/privileged value projection near a small PureWin prior."""
    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
    if layer.bias is not None:
        if layer.out_features > 1:
            nn.init.zeros_(layer.bias)
        else:
            nn.init.constant_(layer.bias, 0.15)


def _reset_physics_skip_mlp(mod: Any) -> None:
    """Reinitialize a PhysicsSkipResidualMLP to its step-0 zero-output residual state."""
    fc1 = getattr(mod, "fc1", None)
    if isinstance(fc1, torch.nn.Linear):
        fc1.reset_parameters()
    ln = getattr(mod, "ln", None)
    if isinstance(ln, torch.nn.LayerNorm):
        ln.reset_parameters()
    ctx_film = getattr(mod, "ctx_film", None)
    if isinstance(ctx_film, torch.nn.Linear):
        nn.init.zeros_(ctx_film.weight)
        if ctx_film.bias is not None:
            nn.init.zeros_(ctx_film.bias)
    fc2 = getattr(mod, "fc2", None)
    if isinstance(fc2, torch.nn.Linear):
        nn.init.zeros_(fc2.weight)
        if fc2.bias is not None:
            nn.init.zeros_(fc2.bias)


def reset_critic_head(model: Any) -> list[str]:
    """Reinitialize all present value/critic heads (legacy, split-phase, dual-privileged).

    Shared encoder/trunk, readout/adapters, 36-macro policy heads, calibration heads,
    and the play/discard subset scorers are left bit-identical.  Returns the exact list
    of head attribute names that were actually reset.
    """
    reset_names: list[str] = []
    with torch.no_grad():
        vh = getattr(model, "value_head", None)
        if isinstance(vh, torch.nn.Linear):
            _init_value_linear(vh)
            reset_names.append("value_head")

        critic = getattr(model, "critic_mlp", None)
        if critic is not None:
            base = getattr(critic, "base", None)
            if isinstance(base, torch.nn.Linear):
                if isinstance(vh, torch.nn.Linear) and base.weight.shape == vh.weight.shape:
                    base.weight.copy_(vh.weight)
                    if base.bias is not None and vh.bias is not None:
                        base.bias.copy_(vh.bias)
                else:
                    _init_value_linear(base)
            residual = getattr(critic, "residual", None)
            if residual is not None:
                for layer in residual:
                    if not isinstance(layer, torch.nn.Linear):
                        continue
                    if layer.out_features == 1:
                        nn.init.zeros_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)
                    else:
                        nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
                        if layer.bias is not None:
                            bound = 1.0 / math.sqrt(max(1, layer.in_features))
                            nn.init.uniform_(layer.bias, -bound, bound)
            reset_names.append("critic_mlp")

        for attr in ("value_head_combat", "value_head_shop"):
            head = getattr(model, attr, None)
            if isinstance(head, torch.nn.Linear):
                _init_value_linear(head)
                reset_names.append(attr)

        for attr in ("value_skip_combat", "value_skip_shop"):
            skip = getattr(model, attr, None)
            if isinstance(skip, torch.nn.Linear):
                nn.init.zeros_(skip.weight)
                if skip.bias is not None:
                    nn.init.zeros_(skip.bias)
                reset_names.append(attr)

        for priv_attr, pub_attr in (
            ("value_head_priv_combat", "value_head_combat"),
            ("value_head_priv_shop", "value_head_shop"),
        ):
            priv_head = getattr(model, priv_attr, None)
            if not isinstance(priv_head, torch.nn.Linear):
                continue
            pub_head = getattr(model, pub_attr, None)
            if (
                isinstance(pub_head, torch.nn.Linear)
                and priv_head.out_features == pub_head.out_features
                and priv_head.in_features >= pub_head.in_features
            ):
                pub_in = pub_head.in_features
                priv_head.weight[:, :pub_in].copy_(pub_head.weight)
                if priv_head.in_features > pub_in:
                    priv_head.weight[:, pub_in:].zero_()
                if priv_head.bias is not None and pub_head.bias is not None:
                    priv_head.bias.copy_(pub_head.bias)
            else:
                _init_value_linear(priv_head)
            reset_names.append(priv_attr)

        for priv_attr, pub_attr in (
            ("value_priv_skip_combat", "value_skip_combat"),
            ("value_priv_skip_shop", "value_skip_shop"),
        ):
            priv_skip = getattr(model, priv_attr, None)
            if not isinstance(priv_skip, torch.nn.Linear):
                continue
            pub_skip = getattr(model, pub_attr, None)
            if (
                isinstance(pub_skip, torch.nn.Linear)
                and priv_skip.weight.shape == pub_skip.weight.shape
            ):
                priv_skip.weight.copy_(pub_skip.weight)
            else:
                nn.init.zeros_(priv_skip.weight)
            if priv_skip.bias is not None:
                nn.init.zeros_(priv_skip.bias)
            reset_names.append(priv_attr)

        for attr in ("value_priv_extra_combat", "value_priv_extra_shop"):
            extra = getattr(model, attr, None)
            if isinstance(extra, torch.nn.Linear):
                nn.init.zeros_(extra.weight)
                if extra.bias is not None:
                    nn.init.zeros_(extra.bias)
                reset_names.append(attr)

        for attr in (
            "value_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
            "value_priv_skip_mlp_shop",
        ):
            mlp = getattr(model, attr, None)
            if mlp is not None:
                _reset_physics_skip_mlp(mlp)
                reset_names.append(attr)

    return reset_names


def set_critic_only_trainable(model: Any, critic_only: bool) -> None:
    for name, p in model.named_parameters():
        if critic_only:
            p.requires_grad_(name.startswith(CRITIC_HEAD_PREFIXES))
        else:
            p.requires_grad_(True)


def _deterministic_sample_tensor(
    shape: tuple[int, ...] | torch.Size,
    *,
    generator: torch.Generator,
    low: float = 0.0,
    high: float = 1.0,
    mean: float = 0.0,
    std: float = 1.0,
    normal: bool = False,
) -> torch.Tensor:
    sample = torch.empty(tuple(shape), dtype=torch.float32, device="cpu")
    if normal:
        return sample.normal_(mean=float(mean), std=float(std), generator=generator)
    return sample.uniform_(float(low), float(high), generator=generator)


def _reset_p_win_calib_head_deterministic(head: Any) -> None:
    """Reinitialize ``p_win_calib_head`` matching its fresh constructor.

    Hidden Linear/LayerNorm layers get deterministic Kaiming-uniform/identity
    initialization so gradients flow on the first update; the final Linear is
    zeroed so the reset head emits a neutral ``p_win_prob == 0.5`` prior.
    A CPU-local generator is used so the global RNG stream is untouched and
    repeated resets are bit-identical.
    """
    leaves = [m for m in head.modules() if len(list(m.children())) == 0]
    linear_leaves = [m for m in leaves if isinstance(m, nn.Linear)]
    last_linear = linear_leaves[-1] if linear_leaves else None
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_CALIBRATION_RESET_SEED_PWIN)
    for module in leaves:
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                module.weight.fill_(1.0)
            if module.bias is not None:
                module.bias.zero_()
        elif isinstance(module, nn.Linear):
            if module is last_linear:
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                continue
            bound = 1.0 / math.sqrt(max(1, int(module.in_features)))
            sample_w = _deterministic_sample_tensor(
                module.weight.shape,
                generator=gen,
                low=-bound,
                high=bound,
            )
            module.weight.copy_(
                sample_w.to(device=module.weight.device, dtype=module.weight.dtype)
            )
            if module.bias is not None:
                sample_b = _deterministic_sample_tensor(
                    module.bias.shape,
                    generator=gen,
                    low=-bound,
                    high=bound,
                )
                module.bias.copy_(
                    sample_b.to(device=module.bias.device, dtype=module.bias.dtype)
                )


def _reset_aux_survival_head_deterministic(head: Any) -> None:
    """Reinitialize ``aux_survival_head`` with the constructor's N(0, 0.01) prior."""
    leaves = [m for m in head.modules() if len(list(m.children())) == 0]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_CALIBRATION_RESET_SEED_AUX)
    for module in leaves:
        if isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                module.weight.fill_(1.0)
            if module.bias is not None:
                module.bias.zero_()
        elif isinstance(module, nn.Linear):
            sample_w = _deterministic_sample_tensor(
                module.weight.shape,
                generator=gen,
                mean=0.0,
                std=0.01,
                normal=True,
            )
            module.weight.copy_(
                sample_w.to(device=module.weight.device, dtype=module.weight.dtype)
            )
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def reset_calibration_heads(model: Any) -> list[str]:
    """Reinitialize only ``p_win_calib_head`` and ``aux_survival_head``.

    Returns the list of head attribute names actually reset (empty if neither
    calibration head exists on ``model``). Encoder, policy, readout, subset,
    value/critic, production/auxiliary policy heads, and all buffers are left
    bit-identical. Deterministic CPU-local RNG keeps global RNG untouched.
    """
    reset_heads: list[str] = []
    with torch.no_grad():
        p_win_head = getattr(model, "p_win_calib_head", None)
        if p_win_head is not None:
            _reset_p_win_calib_head_deterministic(p_win_head)
            reset_heads.append("p_win_calib_head")
        aux_head = getattr(model, "aux_survival_head", None)
        if aux_head is not None:
            _reset_aux_survival_head_deterministic(aux_head)
            reset_heads.append("aux_survival_head")
    return reset_heads


def set_policy_encoder_frozen(model: Any) -> list[str]:
    """Freeze all params except critic/calibration heads; return trainable names.

    Allowed prefixes are ``FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES`` (the
    existing critic/calibration prefix set plus ``aux_survival_head.``).
    """
    trainable: list[str] = []
    for name, param in model.named_parameters():
        allowed = name.startswith(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)
        param.requires_grad_(allowed)
        if allowed:
            trainable.append(name)
    return trainable


def set_update_trainable(
    model: Any,
    *,
    critic_only: bool,
    freeze_policy_encoder: bool = False,
) -> None:
    """Apply the requires_grad mask for the current optimizer update phase.

    When ``freeze_policy_encoder`` is True the policy/encoder stays frozen for
    the entire run regardless of critic-warmup state. Otherwise this is an
    exact pass-through to the legacy ``set_critic_only_trainable`` behavior.
    """
    if freeze_policy_encoder:
        set_policy_encoder_frozen(model)
    else:
        set_critic_only_trainable(model, critic_only=critic_only)


def apply_head_reset_flags(model: Any, args: Any) -> dict[str, Any]:
    """Apply --reset-critic-head / --reset-calibration-heads before optimizer creation."""
    reset_critic_head_requested = bool(getattr(args, "reset_critic_head", False))
    reset_calibration_heads_requested = bool(
        getattr(args, "reset_calibration_heads", False)
    )
    freeze_policy_encoder_requested = bool(
        getattr(args, "freeze_policy_encoder", False)
    )
    critic_heads_reset: list[str] = []
    if reset_critic_head_requested:
        critic_heads_reset = reset_critic_head(model)
        if critic_heads_reset:
            print(
                "[critic-reset] reinitialized "
                + " + ".join(critic_heads_reset)
                + " only; encoder/policy/subset weights untouched",
                flush=True,
            )
        else:
            print(
                "[critic-reset] requested but model has no critic heads to reset; "
                "nothing reset",
                flush=True,
            )
    calibration_heads_reset: list[str] = []
    if reset_calibration_heads_requested:
        calibration_heads_reset = reset_calibration_heads(model)
        if calibration_heads_reset:
            print(
                "[calibration-reset] reinitialized "
                + " + ".join(calibration_heads_reset)
                + " only; encoder/policy/readout/subset/value weights untouched",
                flush=True,
            )
        else:
            print(
                "[calibration-reset] requested but model has no "
                "p_win_calib_head or aux_survival_head; nothing reset",
                flush=True,
            )
    return {
        "reset_critic_head": reset_critic_head_requested,
        "reset_calibration_heads": reset_calibration_heads_requested,
        "freeze_policy_encoder": freeze_policy_encoder_requested,
        "critic_heads_reset": critic_heads_reset,
        "calibration_heads_reset": calibration_heads_reset,
    }


def record_trainer_reset_metadata(
    cfg: dict[str, Any] | None,
    online_state: dict[str, Any] | None,
    reset_meta: dict[str, Any],
) -> dict[str, Any]:
    """Persist reset/freeze audit flags into checkpoint config + online_state."""
    payload = {
        "reset_critic_head": bool(reset_meta.get("reset_critic_head", False)),
        "reset_calibration_heads": bool(
            reset_meta.get("reset_calibration_heads", False)
        ),
        "freeze_policy_encoder": bool(
            reset_meta.get("freeze_policy_encoder", False)
        ),
        "critic_heads_reset": list(reset_meta.get("critic_heads_reset", [])),
        "calibration_heads_reset": list(
            reset_meta.get("calibration_heads_reset", [])
        ),
    }
    if isinstance(cfg, dict):
        cfg.update(payload)
    if isinstance(online_state, dict):
        online_state.update(payload)
    return payload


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


_MPS_GRAD_NORM_CHUNK_NUMEL = 4_194_304


def _chunked_grad_norm(
    grads: list[torch.Tensor],
    *,
    chunk_numel: int = _MPS_GRAD_NORM_CHUNK_NUMEL,
) -> torch.Tensor:
    """L2 norm over gradients using bounded flat chunks (no full-gradient cat).

    Mathematically ``||concat(g_i)||_2``; chunks avoid allocating a single
    parameter-sized fp32 copy on MPS while keeping the vectorized reduction.
    """
    chunk_limit = max(1, int(chunk_numel))
    pending: list[torch.Tensor] = []
    pending_numel = 0
    sq_sum: torch.Tensor | None = None

    def _accumulate(gf: torch.Tensor) -> None:
        nonlocal sq_sum
        norm = torch.linalg.vector_norm(gf, ord=2.0)
        sq = norm * norm
        sq_sum = sq if sq_sum is None else sq_sum + sq

    def _flush() -> None:
        nonlocal pending, pending_numel
        if not pending:
            return
        chunk = pending[0] if len(pending) == 1 else torch.cat(pending, dim=0)
        _accumulate(chunk)
        pending = []
        pending_numel = 0

    for g in grads:
        gf = g.detach().float().reshape(-1)
        n = int(gf.numel())
        if n <= 0:
            continue
        if n >= chunk_limit:
            _flush()
            _accumulate(gf)
            continue
        if pending and pending_numel + n > chunk_limit:
            _flush()
        pending.append(gf)
        pending_numel += n
    _flush()
    if sq_sum is None:
        fallback_device = grads[0].device if grads else torch.device("cpu")
        return torch.zeros((), dtype=torch.float32, device=fallback_device)
    return torch.sqrt(sq_sum)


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
        total_norm = _chunked_grad_norm(grads)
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


PUBLIC_BASELINE_SOURCES = ("collector", "learner")
DEFAULT_PUBLIC_BASELINE_SOURCE = "collector"


def _public_value_baseline_enabled(model: Any, args: Any) -> bool:
    """Use public-state V_pub(s) as the GAE baseline for privileged critics."""
    return bool(
        model_uses_privileged_inputs(model)
        and bool(getattr(args, "public_value_baseline", True))
    )


def validate_public_baseline_source_args(args: Any) -> str:
    """Validate ``--public-baseline-source`` (collector reuse vs learner forward)."""
    raw = getattr(args, "public_baseline_source", DEFAULT_PUBLIC_BASELINE_SOURCE)
    source = DEFAULT_PUBLIC_BASELINE_SOURCE if raw in (None, "") else str(raw)
    if source not in PUBLIC_BASELINE_SOURCES:
        raise ValueError(
            "--public-baseline-source must be one of "
            f"{list(PUBLIC_BASELINE_SOURCES)}, got {raw!r}"
        )
    return source


def apply_async_public_baseline_telemetry(
    async_ring_info: dict[str, Any],
    *,
    public_baseline_active: bool,
    behavior_weight_generation: int,
    latest_published_generation: int,
    policy_lag_cycles: int,
    rollout_info: dict[str, Any] | None,
) -> None:
    """Populate public V_pub baseline telemetry on an async-ring cycle record.

    With collector reuse, both the row V_pub baseline and the producer public
    tail bootstrap come from the same behavior generation N, so the public
    baseline lag offset is exactly 0 even when the actor policy lag is 1.
    Learner-forward fallback preserves the legacy offset == policy_lag_cycles.
    """
    if not public_baseline_active:
        async_ring_info["public_bootstrap_behavior_weight_generation"] = None
        async_ring_info["public_baseline_learner_weight_generation"] = None
        async_ring_info["public_baseline_weight_generation"] = None
        async_ring_info["public_baseline_source"] = None
        async_ring_info["public_baseline_skipped_forward"] = False
        async_ring_info["public_bootstrap_lag_offset_cycles"] = None
        return
    info = rollout_info or {}
    source = info.get("public_baseline_source")
    if source not in ("collector_reused", "learner_forward"):
        source = "learner_forward"
    skipped = bool(info.get("public_baseline_skipped_forward", False))
    reused = source == "collector_reused"
    async_ring_info["public_bootstrap_behavior_weight_generation"] = int(
        behavior_weight_generation
    )
    async_ring_info["public_baseline_learner_weight_generation"] = int(
        latest_published_generation
    )
    async_ring_info["public_baseline_weight_generation"] = (
        int(behavior_weight_generation)
        if reused
        else int(latest_published_generation)
    )
    async_ring_info["public_baseline_source"] = source
    async_ring_info["public_baseline_skipped_forward"] = skipped
    async_ring_info["public_bootstrap_lag_offset_cycles"] = (
        0 if reused else int(policy_lag_cycles)
    )


def validate_wth_cli_args(args: Any) -> None:
    """Fail-fast validation for WT-H public-baseline/p_win replay CLI knobs."""
    consistency_raw = getattr(args, "public_private_consistency_coef", 0.0)
    consistency = 0.0 if consistency_raw is None else float(consistency_raw)
    if not math.isfinite(consistency) or consistency < 0.0:
        raise ValueError(
            "--public-private-consistency-coef must be finite and >= 0, "
            f"got {consistency_raw}"
        )
    max_ece_raw = getattr(args, "mc_pwin_adv_max_ece", None)
    if max_ece_raw is not None:
        max_ece = float(max_ece_raw)
        if not math.isfinite(max_ece) or max_ece < 0.0 or max_ece > 1.0:
            raise ValueError(
                "--mc-pwin-adv-max-ece must be finite and in [0, 1], "
                f"got {max_ece_raw}"
            )
    min_valid_raw = getattr(args, "mc_pwin_adv_min_valid", None)
    if min_valid_raw is not None:
        min_valid = int(min_valid_raw)
        if min_valid < 1:
            raise ValueError(
                f"--mc-pwin-adv-min-valid must be >= 1, got {min_valid_raw}"
            )
    max_pending_raw = getattr(args, "pwin_replay_max_pending_per_env", 512)
    max_pending = 512 if max_pending_raw is None else int(max_pending_raw)
    if max_pending < 1:
        raise ValueError(
            "--pwin-replay-max-pending-per-env must be >= 1, "
            f"got {max_pending_raw}"
        )
    max_rows_raw = getattr(args, "pwin_replay_max_rows", 4096)
    max_rows = 4096 if max_rows_raw is None else int(max_rows_raw)
    if max_rows < 1:
        raise ValueError(
            f"--pwin-replay-max-rows must be >= 1, got {max_rows_raw}"
        )
    validate_public_baseline_source_args(args)


def collect_public_value_baseline(
    model: Any,
    buffer: TokenRolloutBuffer,
    *,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Evaluate public-state-only critic baseline ``V_pub(s)`` for every buffer row.

    Always calls the model with ``privileged=None`` so privileged critic features
    never enter the GAE baseline. For dual privileged critics this is the same
    ``value_pub`` head used at inference; for legacy privileged critics it is the
    public ``value_head`` path.
    """
    n = int(buffer.size)
    out = np.zeros(n, dtype=np.float32)
    if n <= 0:
        return out
    was_training = bool(model.training)
    has_bf16_attr = hasattr(model, "use_bf16_autocast")
    prev_bf16 = getattr(model, "use_bf16_autocast", None)
    model.eval()
    if has_bf16_attr:
        model.use_bf16_autocast = False
    bs = max(1, int(batch_size))
    try:
        with torch.no_grad():
            for start in range(0, n, bs):
                end = min(n, start + bs)
                idx = np.arange(start, end, dtype=np.int64)
                batch = buffer.batch_tensors(
                    idx,
                    device=device,
                    include_subsets=False,
                    include_pointer=False,
                    include_privileged=False,
                    include_action_mask=False,
                )
                fwd_kwargs: dict[str, Any] = {
                    "privileged": None,
                    "compute_aux_heads": False,
                }
                if getattr(model, "policy_head_mode", "") == "pointer_v1":
                    fwd_kwargs["compute_pointer_entity"] = False
                if bool(getattr(model, "use_physics_skip", False)):
                    fwd_kwargs["physics_summary"] = batch.get("physics_summary")
                res = model(
                    batch["global"],
                    batch["groups"],
                    batch["cat_ids"],
                    batch["pad_mask"],
                    **fwd_kwargs,
                )
                v = res.get("value_pub", res["value"]).reshape(-1).float()
                out[start:end] = v.detach().cpu().numpy().astype(np.float32, copy=False)
    finally:
        if has_bf16_attr:
            model.use_bf16_autocast = prev_bf16
        if was_training:
            model.train()
    return out


def _collector_value_pub_baseline(
    buffer: Any, n: int
) -> np.ndarray | None:
    """Return collector-captured ``V_pub(s)`` rows when complete and finite.

    Returns ``None`` (learner safe fallback) for legacy buffers lacking the
    fields, opt-out/legacy-privileged rows marked invalid, non-finite rows, or
    row-count/layout mismatches. Never returns private ``buffer.values``.
    """
    values_raw = getattr(buffer, "value_pub", None)
    valid_raw = getattr(buffer, "value_pub_valid", None)
    if values_raw is None or valid_raw is None:
        return None
    try:
        values = np.asarray(values_raw[:n], dtype=np.float32).reshape(-1)
        valid = np.asarray(valid_raw[:n], dtype=bool).reshape(-1)
    except Exception:
        return None
    if values.shape[0] != n or valid.shape[0] != n:
        return None
    if not bool(valid.all()):
        return None
    if not bool(np.isfinite(values).all()):
        return None
    return np.ascontiguousarray(values, dtype=np.float32)


def _collect_public_bootstrap_value(
    model: Any,
    rollout_state: Any,
    *,
    device: torch.device,
) -> np.ndarray | None:
    """Compute public ``V_pub(s')`` for rollout-tail env buffers when in-process."""
    if rollout_state is None:
        return None
    for attr in ("global_buf", "group_buf", "cat_buf", "pad_buf"):
        if not hasattr(rollout_state, attr):
            return None
    try:
        g, groups, cats, pad = native_token_tensors(
            rollout_state.global_buf,
            rollout_state.group_buf,
            rollout_state.cat_buf,
            rollout_state.pad_buf,
            device=device,
            obs_version=str(getattr(rollout_state, "obs_version", DEFAULT_OBS_VERSION)),
        )
        fwd_kwargs: dict[str, Any] = {
            "privileged": None,
            "compute_aux_heads": False,
        }
        if getattr(model, "policy_head_mode", "") == "pointer_v1":
            fwd_kwargs["compute_pointer_entity"] = False
        if bool(getattr(model, "use_physics_skip", False)):
            ps_buf = getattr(rollout_state, "physics_summary_buf", None)
            if ps_buf is None:
                return None
            fwd_kwargs["physics_summary"] = torch.from_numpy(
                np.ascontiguousarray(ps_buf, dtype=np.float32)
            ).to(device)
        was_training = bool(model.training)
        has_bf16_attr = hasattr(model, "use_bf16_autocast")
        prev_bf16 = getattr(model, "use_bf16_autocast", None)
        model.eval()
        if has_bf16_attr:
            model.use_bf16_autocast = False
        try:
            with torch.no_grad():
                res = model(g, groups, cats, pad, **fwd_kwargs)
                v = res.get("value_pub", res["value"]).reshape(-1).float()
                return v.detach().cpu().numpy().astype(np.float32, copy=False)
        finally:
            if has_bf16_attr:
                model.use_bf16_autocast = prev_bf16
            if was_training:
                model.train()
    except Exception:
        return None


def finalize_rollout_gae_public(
    buffer: Any,
    info: dict[str, Any],
    *,
    model: Any,
    args: Any,
    value_std: float,
    value_std_state: dict[str, Any] | None,
    rollout_state: Any | None = None,
    device: torch.device,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Finalize rollout GAE in the learner with public baseline and action-class lambda.

    - For privileged critics, ``V_pub(s)`` (``privileged=None``) replaces the
      rollout's private ``buffer.values`` as the GAE baseline when
      ``_public_value_baseline_enabled`` is true (default ON for privileged
      critics; set ``args.public_value_baseline=False`` to keep legacy private V).
    - Two-timescale lambda splitting uses the hand-consumption transition class:
      PlayHand (action 3) -> combat lambda; all other actions (including
      selecting-hand SellJoker/Discard/consumables) -> macro/long-horizon lambda.
    - Legacy/trivial configurations route to the exact same array math as the
      collector finalizer (bit-compatible default path).
    """
    n = int(buffer.size)
    if "_bootstrap_values" not in info:
        raise RuntimeError(
            "rollout payload missing deferred bootstrap values; "
            "collect_rollout_native must run with defer_gae=True"
        )
    bootstrap = np.asarray(info.pop("_bootstrap_values"), dtype=np.float32).reshape(-1)
    public_bootstrap_payload = info.pop("_bootstrap_values_public", None)
    public_baseline = _public_value_baseline_enabled(model, args)
    requested_public_source = validate_public_baseline_source_args(args)
    n_envs = int(getattr(args, "n_envs", 0) or 0)
    steps_per_env = n // n_envs if n_envs > 0 and n % n_envs == 0 else 0
    if n_envs <= 0 or steps_per_env <= 0:
        raise ValueError(
            f"GAE finalize layout mismatch: n={n} n_envs={n_envs}"
        )
    bootstrap_public: np.ndarray | None = None
    bootstrap_public_source: str | None = None
    public_baseline_source: str | None = None
    public_baseline_skipped_forward = False
    if public_baseline:
        collector_values: np.ndarray | None = None
        if requested_public_source == "collector":
            collector_values = _collector_value_pub_baseline(buffer, n)
        if collector_values is not None:
            # Zero-extra-forward reuse: row V_pub was captured from the existing
            # collector action forward (same behavior weights generation as the
            # producer public tail bootstrap when async).
            baseline_values = collector_values
            public_baseline_source = "collector_reused"
            public_baseline_skipped_forward = True
        else:
            baseline_values = collect_public_value_baseline(
                model, buffer, device=device, batch_size=batch_size
            )
            public_baseline_source = "learner_forward"
            public_baseline_skipped_forward = False
        bootstrap_public = _collect_public_bootstrap_value(
            model, rollout_state, device=device
        )
        if bootstrap_public is not None:
            bootstrap_public_source = "rollout_state"
        elif public_bootstrap_payload is not None:
            bootstrap_public = np.asarray(
                public_bootstrap_payload, dtype=np.float32
            ).reshape(-1)
            if bootstrap_public.shape[0] != n_envs:
                raise ValueError(
                    "public bootstrap length mismatch: "
                    f"got {bootstrap_public.shape[0]}, expected {n_envs}"
                )
            bootstrap_public_source = "producer"
        if bootstrap_public is None:
            raise RuntimeError(
                "public value baseline is enabled but no public bootstrap values "
                "are available (in-process rollout_state missing and rollout payload "
                "lacked producer _bootstrap_values_public); refusing to mix V_priv "
                "tail bootstrap with V_pub baseline"
            )
        if bootstrap_public.shape[0] != n_envs:
            raise ValueError(
                "public bootstrap length mismatch: "
                f"got {bootstrap_public.shape[0]}, expected {n_envs}"
            )
    else:
        baseline_values = np.asarray(buffer.values[:n], dtype=np.float32)
        public_baseline_source = None
        public_baseline_skipped_forward = False
    bootstrap_used = (
        bootstrap_public if bootstrap_public is not None else bootstrap
    )
    truncated_raw = getattr(buffer, "truncated", None)
    truncated_arr = (
        np.asarray(truncated_raw[:n], dtype=bool).reshape(-1)
        if truncated_raw is not None
        else None
    )
    truncated_values_raw = getattr(buffer, "truncated_values", None)
    truncated_values_arr = (
        np.asarray(truncated_values_raw[:n], dtype=np.float32).reshape(-1)
        if truncated_values_raw is not None
        else None
    )
    truncated_values_valid_raw = getattr(buffer, "truncated_values_valid", None)
    truncated_values_valid_arr = (
        np.asarray(truncated_values_valid_raw[:n], dtype=bool).reshape(-1)
        if truncated_values_valid_raw is not None
        else None
    )
    phase_raw = getattr(buffer, "phase_idx", None)
    phase_arr = (
        np.asarray(phase_raw[:n], dtype=np.int64).reshape(-1)
        if phase_raw is not None
        else None
    )
    actions_raw = getattr(buffer, "actions", None)
    actions_arr = (
        np.asarray(actions_raw[:n], dtype=np.int64).reshape(-1)
        if actions_raw is not None
        else None
    )
    gae_lambda_combat = getattr(args, "gae_lambda_combat", None)
    gae_lambda_macro = getattr(args, "gae_lambda_macro", None)
    transition_split = bool(
        actions_arr is not None
        and (gae_lambda_combat is not None or gae_lambda_macro is not None)
    )
    if (
        not public_baseline
        and not transition_split
        and gae_lambda_combat is None
        and gae_lambda_macro is None
    ):
        # Exact legacy path (collector finalizer) when no new behavior is requested.
        adv, ret, stats = finalize_rollout_gae(
            buffer,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=bootstrap_used,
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
    else:
        adv, ret, stats = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=baseline_values,
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=truncated_arr,
            truncated_values=truncated_values_arr,
            truncated_values_valid=truncated_values_valid_arr,
            phase_idx=phase_arr,
            actions=actions_arr,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=bootstrap_used,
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
    info.update(stats)
    info["public_value_baseline"] = bool(public_baseline)
    info["public_bootstrap_baseline"] = bool(bootstrap_public is not None)
    info["public_bootstrap_source"] = bootstrap_public_source
    info["public_baseline_source"] = public_baseline_source
    info["public_baseline_skipped_forward"] = bool(public_baseline_skipped_forward)
    info["public_baseline_source_requested"] = requested_public_source
    info["transition_class_lambda"] = bool(transition_split)
    return adv, ret


def _extract_pwin_pending_blocks(
    buffer: Any,
    unresolved_mask: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    """Copy public-state feature rows for unresolved episodes from the rollout buffer."""
    mask = np.asarray(unresolved_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"unresolved_mask must be 2D, got shape {mask.shape}")
    n_envs, steps = int(mask.shape[0]), int(mask.shape[1])
    blocks: dict[int, dict[str, np.ndarray]] = {}
    for env in range(n_envs):
        ts = np.nonzero(mask[env])[0]
        if ts.size == 0:
            continue
        rows = env * steps + ts.astype(np.int64, copy=False)
        # Integer fancy indexing already returns a fresh writable copy per key;
        # only dtype conversion may allocate again.
        block: dict[str, np.ndarray] = {
            "global": np.asarray(buffer.global_feats[rows], dtype=np.float32),
            "cat_ids": np.asarray(buffer.cat_ids[rows], dtype=np.int32),
            "pad_mask": np.asarray(buffer.pad_mask[rows], dtype=bool),
        }
        for name in TOKEN_GROUPS:
            groups = getattr(buffer, "groups", None)
            if groups is not None and name in groups:
                block[f"group.{name}"] = np.asarray(
                    groups[name][rows], dtype=np.float32
                )
        phys = getattr(buffer, "physics_summary", None)
        if phys is not None:
            block["physics_summary"] = np.asarray(
                phys[rows], dtype=np.float32
            )
        blocks[int(env)] = block
    return blocks


def _pwin_fdr_done_flags_2d(
    outcomes: Any,
    dones: Any,
    n_envs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Map per-episode collector ``is_fdr_restart`` flags onto the done grid.

    Rollout buffer rows are env-major (``env * steps + t``) while
    ``rollout_info["outcomes"]`` appends one outcome per done in step-major,
    env-minor order (matching the native collector loop). Unknown/missing
    outcomes are conservatively treated as non-FDR.
    """
    n_env_i = int(n_envs)
    dones_arr = np.asarray(dones, dtype=bool).reshape(-1)
    n = int(dones_arr.shape[0])
    if n_env_i <= 0 or n <= 0 or n % n_env_i != 0:
        empty = np.zeros((max(0, n_env_i), 0), dtype=bool)
        return empty, empty.copy()
    steps = n // n_env_i
    dones_2d = dones_arr.reshape(n_env_i, steps)
    done_fdr = np.zeros_like(dones_2d, dtype=bool)
    outcome_list = list(outcomes) if isinstance(outcomes, (list, tuple)) else []
    oi = 0
    for t in range(steps):
        for e in range(n_env_i):
            if not bool(dones_2d[e, t]):
                continue
            if oi >= len(outcome_list):
                continue
            out = outcome_list[oi]
            oi += 1
            done_fdr[e, t] = bool(
                out.get("is_fdr_restart", False) if isinstance(out, dict) else False
            )
    return dones_2d, done_fdr


def derive_pwin_fdr_replay_mask_from_outcomes(
    outcomes: Any,
    dones: Any,
    n_envs: int,
) -> np.ndarray:
    """Return a flat env-major bool mask marking rows of FDR replay episodes.

    Rows before each done belong to the episode ending at that done (matching
    ``compute_undiscounted_win_targets_2d``); rows after the last done in the
    chunk are unresolved tails (invalid p_win labels) and stay False.
    """
    dones_2d, done_fdr = _pwin_fdr_done_flags_2d(outcomes, dones, n_envs)
    if dones_2d.size == 0:
        return np.zeros(0, dtype=bool)
    n_env_i, steps = dones_2d.shape
    mask = np.zeros_like(dones_2d, dtype=bool)
    for e in range(n_env_i):
        current = False
        for t in range(steps - 1, -1, -1):
            if bool(dones_2d[e, t]):
                current = bool(done_fdr[e, t])
            mask[e, t] = current
    return mask.reshape(-1)


def derive_pwin_fdr_first_done_by_env(
    outcomes: Any,
    dones: Any,
    n_envs: int,
) -> dict[int, bool]:
    """Return ``{env: is_fdr_restart}`` for each env's first done in the chunk.

    The first done in a chunk settles any pending prior-chunk rows replayed by
    :class:`PwinReplayCache` for that env, so this flag labels those replay rows.
    """
    dones_2d, done_fdr = _pwin_fdr_done_flags_2d(outcomes, dones, n_envs)
    if dones_2d.size == 0:
        return {}
    first: dict[int, bool] = {}
    for e in range(dones_2d.shape[0]):
        ts = np.nonzero(dones_2d[e])[0]
        if ts.size > 0:
            first[int(e)] = bool(done_fdr[e, int(ts[0])])
    return first


def pwin_calib_fdr_replay_weights(
    fdr_replay_mask: Any,
    *,
    fdr_mix_ratio: float = 0.0,
) -> np.ndarray:
    """Sampling-probability weights for ``p_win_calib_head`` calibration BCE.

    FDR restarts replace fresh resets with replay episodes with probability
    ``q = fdr_mix_ratio``; non-replay episodes are sampled with ``1 - q``. To
    recover the natural (non-replay) label distribution, replay rows receive
    weight ``0`` and non-replay rows receive inverse sampling probability
    ``1 / (1 - q)``. Because the BCE is a weighted mean, the constant
    ``1 / (1 - q)`` cancels in normalization while documenting the exact
    importance-weighting derivation; no heuristic labels are used.
    """
    mask = np.asarray(fdr_replay_mask, dtype=bool).reshape(-1)
    q = float(fdr_mix_ratio) if fdr_mix_ratio is not None else 0.0
    if not math.isfinite(q):
        q = 0.0
    q = min(max(q, 0.0), 1.0)
    non_replay_w = 1.0 if q >= 1.0 - 1.0e-12 else 1.0 / (1.0 - q)
    weights = np.where(mask, 0.0, non_replay_w)
    return np.ascontiguousarray(weights, dtype=np.float32)


def pwin_replay_emitted_weights(
    pwin_replay_cache: Any,
    settled_envs: Any,
    first_done_fdr_by_env: dict[int, bool],
    *,
    fdr_mix_ratio: float = 0.0,
) -> np.ndarray | None:
    """Return per-row weights aligned with ``PwinReplayCache.consume_chunk`` output.

    Must be called before ``consume_chunk`` clears the settled envs' pending
    blocks. Mirrors the cache's uniform ``max_replay_rows`` subsampling so the
    emitted row order/count matches exactly.
    """
    s_envs = np.asarray(settled_envs, dtype=np.int64).reshape(-1)
    if s_envs.size == 0:
        return None
    pending = getattr(pwin_replay_cache, "_pending", None)
    max_rows = int(getattr(pwin_replay_cache, "max_replay_rows", 0) or 0)
    n_envs_cache = int(getattr(pwin_replay_cache, "n_envs", 0) or 0)
    env_ids: list[int] = []
    raw_counts: list[int] = []
    seen_envs: set[int] = set()
    if isinstance(pending, list):
        for e_raw in s_envs:
            e = int(e_raw)
            if e in seen_envs:
                continue
            seen_envs.add(e)
            blocks = (
                pending[e] if 0 <= e < min(n_envs_cache, len(pending)) else []
            )
            n_rows = int(
                sum(PwinReplayCache._row_count(block) for block in blocks)
            )
            if n_rows > 0:
                env_ids.append(e)
                raw_counts.append(n_rows)
    total = int(sum(raw_counts))
    if total <= 0:
        return None
    if max_rows > 0 and total > max_rows:
        idx = _uniform_subsample_indices(total, max_rows)
        emitted: list[int] = []
        offset = 0
        for n_rows in raw_counts:
            next_offset = offset + n_rows
            start = int(np.searchsorted(idx, offset, side="left"))
            end = int(np.searchsorted(idx, next_offset, side="left"))
            emitted.append(max(0, end - start))
            offset = next_offset
    else:
        emitted = list(raw_counts)
    mask = np.zeros(int(sum(emitted)), dtype=bool)
    pos = 0
    for e, count in zip(env_ids, emitted, strict=False):
        if count > 0 and bool(first_done_fdr_by_env.get(int(e), False)):
            mask[pos : pos + count] = True
        pos += int(count)
    return pwin_calib_fdr_replay_weights(mask, fdr_mix_ratio=fdr_mix_ratio)


def _prepare_pwin_replay_batch_cpu(
    replay_np: dict[str, np.ndarray],
    model: Any,
    *,
    row_weights: Any | None = None,
) -> dict[str, Any]:
    """Convert cached public-state replay arrays into CPU tensors for PPO updates."""
    if "targets" not in replay_np:
        raise ValueError("pwin replay batch requires targets")
    targets = np.asarray(replay_np["targets"], dtype=np.float32).reshape(-1)
    n = int(targets.shape[0])
    if n <= 0:
        raise ValueError("pwin replay batch is empty")
    global_t = torch.from_numpy(
        np.ascontiguousarray(replay_np["global"], dtype=np.float32)
    )
    groups: list[torch.Tensor] = []
    for name in model.token_groups:
        key = f"group.{name}"
        if key not in replay_np:
            raise ValueError(f"pwin replay batch missing public group {name!r}")
        groups.append(
            torch.from_numpy(np.ascontiguousarray(replay_np[key], dtype=np.float32))
        )
    cat_t = torch.from_numpy(
        np.ascontiguousarray(replay_np["cat_ids"], dtype=np.int64)
    )
    pad_t = torch.from_numpy(
        np.ascontiguousarray(replay_np["pad_mask"], dtype=bool)
    )
    global_t, groups, cat_t, pad_t = slice_token_inputs_for_model(
        model, global_t, groups, cat_t, pad_t
    )
    out: dict[str, Any] = {
        "global": global_t,
        "groups": list(groups),
        "cat_ids": cat_t,
        "pad_mask": pad_t,
        "targets": torch.from_numpy(targets),
    }
    if row_weights is not None:
        weights = np.asarray(row_weights, dtype=np.float32).reshape(-1)
        if weights.shape[0] != n:
            raise ValueError(
                f"pwin replay row_weights length {weights.shape[0]} != targets {n}"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("pwin replay row_weights must be finite and >= 0")
        out["weights"] = torch.from_numpy(np.ascontiguousarray(weights))
    if bool(getattr(model, "use_physics_skip", False)):
        phys = replay_np.get("physics_summary")
        if phys is None:
            raise ValueError("pwin replay batch missing physics_summary for skip model")
        out["physics_summary"] = torch.from_numpy(
            np.ascontiguousarray(phys, dtype=np.float32)
        )
    return out


def _stage_pwin_replay_batch_to_device(
    replay_batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Stage CPU replay tensors once per cycle so microbatches slice on-device."""
    out: dict[str, Any] = {
        "global": replay_batch["global"].to(device=device, dtype=torch.float32),
        "groups": [
            g.to(device=device, dtype=torch.float32)
            for g in replay_batch["groups"]
        ],
        "cat_ids": replay_batch["cat_ids"].to(device=device, dtype=torch.long),
        "pad_mask": replay_batch["pad_mask"].to(device=device, dtype=torch.bool),
        "targets": replay_batch["targets"].to(device=device, dtype=torch.float32),
    }
    if replay_batch.get("weights") is not None:
        out["weights"] = replay_batch["weights"].to(
            device=device, dtype=torch.float32
        )
    if replay_batch.get("physics_summary") is not None:
        out["physics_summary"] = replay_batch["physics_summary"].to(
            device=device, dtype=torch.float32
        )
    return out


def _slice_pwin_replay_batch(
    replay_batch: dict[str, Any] | None,
    *,
    start: int,
    end: int,
    offset: int,
    device: torch.device,
) -> dict[str, torch.Tensor] | None:
    if replay_batch is None or end <= start:
        return None
    targets = replay_batch["targets"]
    total = int(targets.shape[0])
    if total <= 0:
        return None
    idx = (
        torch.arange(
            int(start),
            int(end),
            dtype=torch.long,
            device=targets.device,
        )
        + int(offset)
    ) % total
    out: dict[str, torch.Tensor] = {
        "global": replay_batch["global"].index_select(0, idx).to(
            device=device, dtype=torch.float32
        ),
        "groups": [
            g.index_select(0, idx).to(device=device, dtype=torch.float32)
            for g in replay_batch["groups"]
        ],
        "cat_ids": replay_batch["cat_ids"].index_select(0, idx).to(
            device=device, dtype=torch.long
        ),
        "pad_mask": replay_batch["pad_mask"].index_select(0, idx).to(
            device=device, dtype=torch.bool
        ),
        "targets": targets.index_select(0, idx).to(
            device=device, dtype=torch.float32
        ),
    }
    if replay_batch.get("weights") is not None:
        out["weights"] = replay_batch["weights"].index_select(0, idx).to(
            device=device, dtype=torch.float32
        )
    if replay_batch.get("physics_summary") is not None:
        out["physics_summary"] = replay_batch["physics_summary"].index_select(
            0, idx
        ).to(device=device, dtype=torch.float32)
    return out


def _pwin_replay_logits(
    model: Any,
    micro: dict[str, torch.Tensor],
    *,
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    fwd_kwargs: dict[str, Any] = {
        "privileged": None,
        "compute_aux_heads": False,
    }
    if getattr(model, "policy_head_mode", "") == "pointer_v1":
        fwd_kwargs["compute_pointer_entity"] = False
    if bool(getattr(model, "use_physics_skip", False)):
        fwd_kwargs["physics_summary"] = micro.get("physics_summary")
    if use_amp:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(
                micro["global"],
                micro["groups"],
                micro["cat_ids"],
                micro["pad_mask"],
                **fwd_kwargs,
            )
    else:
        out = model(
            micro["global"],
            micro["groups"],
            micro["cat_ids"],
            micro["pad_mask"],
            **fwd_kwargs,
        )
    return out["p_win_calib_logit"].float().reshape(-1)


def snapshot_ppg_cycle_slice(
    buffer: TokenRolloutBuffer,
    returns: np.ndarray | torch.Tensor,
    *,
    samples_per_cycle: int,
    pointer_mode: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Subsample one completed rollout cycle into detached CPU tensors for PPG aux."""
    n_total = int(buffer.size)
    if n_total <= 0:
        raise ValueError("Cannot snapshot PPG slice from empty rollout buffer")
    k = min(n_total, max(1, int(samples_per_cycle)))
    if k < n_total:
        idx_np = np.sort(rng.choice(n_total, size=k, replace=False).astype(np.int64))
    else:
        idx_np = np.arange(n_total, dtype=np.int64)
    batch_cpu = buffer.batch_tensors(
        idx_np,
        device=torch.device("cpu"),
        non_blocking=False,
        include_subsets=False,
        include_pointer=bool(pointer_mode),
        include_privileged=False,
        include_action_mask=not bool(pointer_mode),
    )
    mask_t = (
        batch_cpu["action_type_mask"]
        if bool(pointer_mode)
        else batch_cpu["action_mask"]
    )
    if isinstance(returns, torch.Tensor):
        ret_cpu = returns.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        ret_slice = ret_cpu.index_select(0, torch.from_numpy(idx_np)).clone()
    else:
        ret_np = np.asarray(returns, dtype=np.float32).reshape(-1)[idx_np]
        ret_slice = torch.from_numpy(np.ascontiguousarray(ret_np))
    out: dict[str, Any] = {
        "global": batch_cpu["global"].detach().clone(),
        "groups": [g.detach().clone() for g in batch_cpu["groups"]],
        "cat_ids": batch_cpu["cat_ids"].detach().clone(),
        "pad_mask": batch_cpu["pad_mask"].detach().clone(),
        "mask": mask_t.detach().to(dtype=torch.bool).clone(),
        "returns": ret_slice,
    }
    if "physics_summary" in batch_cpu and batch_cpu["physics_summary"] is not None:
        out["physics_summary"] = batch_cpu["physics_summary"].detach().clone()
    return out


def run_ppg_aux_phase(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ppg_buffer: list[dict[str, Any]],
    device: torch.device,
    aux_epochs: int = 2,
    beta_clone: float = 1.0,
    aux_lr_mult: float = 0.5,
    minibatch_size: int = 4096,
    microbatch_size: int | None = None,
    max_grad_norm: float = 0.5,
    amp_bf16: bool = False,
    rng: torch.Generator | None = None,
) -> dict[str, float]:
    """Run one opt-in PPG auxiliary value + fp32 policy-cloning phase and clear buffer.

    Optimizes ``L_value_hl_gauss(V_pub, returns) + beta_clone * KL(pi_old || pi_cur)``
    with ``pi_old`` precomputed in fp32 under ``torch.no_grad()``. Temporarily sets
    ``model.v43_val_l3_grad_scale = 1.0`` and scales optimizer param-group LRs by
    ``aux_lr_mult``, restoring both unconditionally in ``finally`` and clearing
    ``ppg_buffer`` to keep host RAM flat.
    """
    t0 = time.monotonic()
    if not ppg_buffer:
        return {"ppg_aux_val_loss": 0.0, "ppg_aux_kl": 0.0, "ppg_aux_s": 0.0}
    has_phys = all("physics_summary" in s for s in ppg_buffer)
    global_all = torch.cat([s["global"] for s in ppg_buffer], dim=0)
    num_groups = len(ppg_buffer[0]["groups"])
    groups_all = [
        torch.cat([s["groups"][gi] for s in ppg_buffer], dim=0)
        for gi in range(num_groups)
    ]
    cat_ids_all = torch.cat([s["cat_ids"] for s in ppg_buffer], dim=0)
    pad_mask_all = torch.cat([s["pad_mask"] for s in ppg_buffer], dim=0)
    mask_all = torch.cat([s["mask"] for s in ppg_buffer], dim=0).to(dtype=torch.bool)
    returns_all = torch.cat([s["returns"] for s in ppg_buffer], dim=0).float()
    phys_all = (
        torch.cat([s["physics_summary"] for s in ppg_buffer], dim=0)
        if has_phys and bool(getattr(model, "use_physics_skip", False))
        else None
    )
    n = int(global_all.shape[0])
    mb_size = max(1, min(int(minibatch_size), n))
    micro_size = max(1, min(int(microbatch_size or mb_size), mb_size))
    use_hl_gauss = getattr(model, "critic_mode", "scalar") == "hl_gauss"
    hl_targets_all = (
        hl_gauss_target_probs(
            returns_all,
            num_bins=int(getattr(model, "critic_num_bins", 51)),
            vmin=float(getattr(model, "critic_vmin", 0.0)),
            vmax=float(getattr(model, "critic_vmax", 1.0)),
            sigma_ratio=float(getattr(model, "critic_sigma_ratio", 0.75)),
        ).cpu()
        if use_hl_gauss
        else None
    )
    use_amp = bool(amp_bf16) and device.type in ("mps", "cuda")
    was_training = bool(model.training)
    has_val_l3_attr = hasattr(model, "v43_val_l3_grad_scale")
    orig_val_l3_scale = getattr(model, "v43_val_l3_grad_scale", None)
    orig_lrs = [float(pg["lr"]) for pg in optimizer.param_groups]
    val_losses: list[float] = []
    kl_losses: list[float] = []
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def _slice_forward(idx_cpu: torch.Tensor) -> dict[str, torch.Tensor]:
        g_mb = global_all.index_select(0, idx_cpu).to(device=device)
        gr_mb = [gr.index_select(0, idx_cpu).to(device=device) for gr in groups_all]
        c_mb = cat_ids_all.index_select(0, idx_cpu).to(device=device)
        p_mb = pad_mask_all.index_select(0, idx_cpu).to(device=device)
        fk: dict[str, Any] = {
            "compute_pointer_entity": False,
            "compute_aux_heads": False,
        }
        if phys_all is not None:
            fk["physics_summary"] = phys_all.index_select(0, idx_cpu).to(device=device)
        return model(g_mb, gr_mb, c_mb, p_mb, privileged=None, **fk)

    try:
        # Step 1: Precompute pi_old macro logits strictly in fp32 under no_grad.
        model.eval()
        pi_old_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, n, micro_size):
                end = min(n, start + micro_size)
                idx_cpu = torch.arange(start, end, dtype=torch.long)
                out_old = _slice_forward(idx_cpu)
                pi_old_chunks.append(out_old["policy_logits"].detach().float().cpu())
        pi_old_all = torch.cat(pi_old_chunks, dim=0)
        del pi_old_chunks

        # Step 2: Unfreeze L3 value gradient path and scale optimizer LRs.
        if has_val_l3_attr:
            model.v43_val_l3_grad_scale = 1.0  # type: ignore[assignment]
        for pg, orig_lr in zip(optimizer.param_groups, orig_lrs):
            pg["lr"] = float(orig_lr) * float(aux_lr_mult)

        model.train(True)
        for _ep in range(max(1, int(aux_epochs))):
            perm_cpu = torch.randperm(n, generator=rng)
            for start in range(0, n, mb_size):
                end = min(n, start + mb_size)
                mb_idx = perm_cpu[start:end]
                mb_count = int(mb_idx.numel())
                if mb_count <= 0:
                    continue
                optimizer.zero_grad(set_to_none=True)
                mb_val_acc = 0.0
                mb_kl_acc = 0.0
                for micro_start in range(0, mb_count, micro_size):
                    micro_end = min(mb_count, micro_start + micro_size)
                    micro_n = micro_end - micro_start
                    micro_weight = float(micro_n) / float(mb_count)
                    sub_cpu = mb_idx[micro_start:micro_end]
                    mask_mb = mask_all.index_select(0, sub_cpu).to(device=device)
                    pi_old_mb = pi_old_all.index_select(0, sub_cpu).to(device=device)
                    if use_amp:
                        with torch.amp.autocast(
                            device_type=device.type, dtype=torch.bfloat16
                        ):
                            out = _slice_forward(sub_cpu)
                    else:
                        out = _slice_forward(sub_cpu)
                    # Keep HL-Gauss value loss and cloning KL strictly in fp32.
                    if hl_targets_all is not None:
                        v_logits = (
                            out["value_logits_pub"]
                            if "value_logits_pub" in out
                            else out["value_logits"]
                        ).float()
                        tgt_mb = hl_targets_all.index_select(0, sub_cpu).to(device=device)
                        val_loss = -(
                            tgt_mb * F.log_softmax(v_logits, dim=-1)
                        ).sum(dim=-1).mean()
                    else:
                        v_pred = (
                            out["value_pub"] if "value_pub" in out else out["value"]
                        ).float().reshape(-1)
                        ret_mb = returns_all.index_select(0, sub_cpu).to(device=device)
                        val_loss = F.mse_loss(v_pred, ret_mb)
                    kl_loss = masked_teacher_kl(
                        out["policy_logits"],
                        pi_old_mb,
                        mask_mb,
                        temperature=1.0,
                    ).mean()
                    loss = val_loss + float(beta_clone) * kl_loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(
                            f"Non-finite PPG aux loss: val={val_loss.item()} kl={kl_loss.item()}"
                        )
                    (loss * micro_weight).backward()
                    mb_val_acc += float(val_loss.detach().item()) * micro_weight
                    mb_kl_acc += float(kl_loss.detach().item()) * micro_weight
                if trainable_params and float(max_grad_norm) > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, float(max_grad_norm)
                    )
                optimizer.step()
                val_losses.append(mb_val_acc)
                kl_losses.append(mb_kl_acc)
        del pi_old_all
    finally:
        if has_val_l3_attr:
            model.v43_val_l3_grad_scale = orig_val_l3_scale  # type: ignore[assignment]
        for pg, orig_lr in zip(optimizer.param_groups, orig_lrs):
            pg["lr"] = orig_lr
        model.train(was_training)
        ppg_buffer.clear()

    elapsed_s = max(0.0, float(time.monotonic() - t0))
    return {
        "ppg_aux_val_loss": round(float(np.mean(val_losses)), 6) if val_losses else 0.0,
        "ppg_aux_kl": round(float(np.mean(kl_losses)), 6) if kl_losses else 0.0,
        "ppg_aux_s": round(elapsed_s, 4),
    }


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
    critic_warmup_updates_remaining: int = 0,
    critic_warmup_updates_done_before: int = 0,
    amp_bf16: bool = False,
    staged: dict[str, Any] | None = None,
    shop_ent_mult_override: float | None = None,
    subset_ent_coef_override: float | None = None,
    ema_state_dict: dict[str, torch.Tensor] | None = None,
    ema_decay: float = 0.0,
    ema_warmup_keys: set[str] | frozenset[str] | None = None,
    ema_warmup_step: int = 0,
    ema_update_plan: dict[str, Any] | None = None,
    has_teacher: bool = True,
    returns_t: torch.Tensor | None = None,
    old_log_probs_t: torch.Tensor | None = None,
    pre_p_win_probs: torch.Tensor | None = None,
    p_win_targets_override: torch.Tensor | None = None,
    p_win_valid_override: torch.Tensor | None = None,
    p_win_replay_batch: dict[str, Any] | None = None,
    p_win_fdr_replay_mask: Any | None = None,
    exit_dataset: ExitDistillationDataset | None = None,
    exit_beta: float = 0.0,
    exit_rng: np.random.Generator | None = None,
    l2_init_params: Mapping[int, torch.Tensor] | None = None,
    l2_init_coef: float = 0.0,
    l2_init_base_lr: float | None = None,
    readout_cov_coef: float = 0.0,
    query_readout_cov_coef: float = 0.0,
    run_foresight_head: RunForesightHead | None = None,
    run_foresight_optimizer: torch.optim.Optimizer | None = None,
    run_foresight_coef: float = 0.0,
) -> dict[str, Any]:
    n = buffer.size
    minibatch_size = int(args.minibatch_size)
    microbatch_size = int(getattr(args, "microbatch_size", None) or minibatch_size)
    if microbatch_size <= 0 or microbatch_size > minibatch_size:
        raise ValueError(
            f"microbatch_size must be in 1..minibatch_size, got {microbatch_size} "
            f"(minibatch_size={minibatch_size})"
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
    kl_active = float(beta) > 0.0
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
    value_losses_priv: list[float] = []
    value_losses_pub: list[float] = []
    val_calib_losses: list[float] = []
    aux_surv_losses: list[float] = []
    p_win_losses: list[float] = []
    exit_ce_losses: list[float] = []
    exit_accs: list[float] = []
    exit_eff_betas: list[float] = []
    exit_active = bool(
        exit_dataset is not None and float(exit_beta) > 0.0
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
        w_before: dict[str, torch.Tensor] = _snapshot_trainable_params(
            trainable_named
        )
    last_mod_grad_sq: dict[str, float] = {}

    aux_surv_coef = float(getattr(args, "aux_survival_coef", 0.0) or 0.0)
    aux_surv_active = bool(
        aux_surv_coef > 0.0
        and getattr(model, "aux_survival_head", None) is not None
    )
    aux_surv_targets_t: torch.Tensor | None = None
    aux_surv_valid_t: torch.Tensor | None = None
    aux_econ_coef = float(getattr(args, "aux_econ_coef", 0.0) or 0.0)
    ae_act = bool(aux_econ_coef > 0.0 and getattr(model, "aux_econ_head", None) is not None)
    ae_tgt = ae_msk = None
    ae_sum = torch.zeros((), dtype=torch.float32, device=device)
    if aux_surv_active or ae_act:
        n_envs_aux = int(getattr(args, "n_envs", 0) or 0)
        if n_envs_aux > 0 and n % n_envs_aux == 0:
            steps_aux = n // n_envs_aux
            trunc_aux_raw = getattr(buffer, "truncated", None)
            trunc_aux_2d = (
                np.asarray(trunc_aux_raw[:n], dtype=bool).reshape(
                    n_envs_aux, steps_aux
                )
                if trunc_aux_raw is not None
                else None
            )
            if aux_surv_active:
                t_np, v_np = compute_aux_survival_targets_2d(
                    buffer.global_feats[:n].reshape(n_envs_aux, steps_aux, -1),
                    buffer.dones[:n].reshape(n_envs_aux, steps_aux),
                    buffer.rewards[:n].reshape(n_envs_aux, steps_aux),
                    truncated_2d=trunc_aux_2d,
                )
                aux_surv_targets_t = torch.from_numpy(
                    t_np.reshape(n, 2)
                ).to(device=device, dtype=torch.float32)
                aux_surv_valid_t = torch.from_numpy(
                    v_np.reshape(n, 2)
                ).to(device=device, dtype=torch.float32)
            if ae_act:
                et, ev = compute_aux_econ_targets_2d(
                    buffer.global_feats[:n].reshape(n_envs_aux, steps_aux, -1),
                    buffer.dones[:n].reshape(n_envs_aux, steps_aux),
                    buffer.rewards[:n].reshape(n_envs_aux, steps_aux), truncated=trunc_aux_2d)
                ae_tgt = torch.from_numpy(et.reshape(n, 3)).to(device)
                ae_msk = torch.from_numpy(ev.reshape(n, 3)).to(device)
        else:
            aux_surv_active = False
            ae_act = False

    run_foresight_coef_f = float(run_foresight_coef or 0.0)
    run_foresight_active = bool(
        run_foresight_coef_f > 0.0 and run_foresight_head is not None
    )
    katago_t_flat: dict[str, torch.Tensor] | None = None
    katago_v_flat: dict[str, torch.Tensor] | None = None
    katago_weights: RunForesightLossWeights | None = None
    run_foresight_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    run_foresight_loss_steps = 0
    if run_foresight_active:
        n_envs_k = int(getattr(args, "n_envs", 0) or 0)
        if n_envs_k > 0 and n % n_envs_k == 0:
            steps_k = n // n_envs_k
            gf_k = buffer.global_feats[:n].reshape(n_envs_k, steps_k, -1)
            trunc_k_raw = getattr(buffer, "truncated", None)
            trunc_k_t = (
                np.asarray(trunc_k_raw[:n], dtype=bool).reshape(n_envs_k, steps_k).T
                if trunc_k_raw is not None
                else None
            )
            k_targets = compute_run_foresight_targets(
                antes=np.rint(gf_k[:, :, 6] * 8.0).astype(np.int32).T,
                rounds=np.rint(gf_k[:, :, 7] * 24.0).astype(np.int32).T,
                dones=buffer.dones[:n].reshape(n_envs_k, steps_k).T,
                rewards=buffer.rewards[:n].reshape(n_envs_k, steps_k).T,
                truncated=trunc_k_t,
                money=(gf_k[:, :, 9] * 25.0).T,
                is_boss=(gf_k[:, :, 78] > 0.5).T,
                hands_left=np.rint(gf_k[:, :, 10] * 6.0).astype(np.int32).T,
                in_combat=(gf_k[:, :, 1] > 0.5).T,
                required_chips=np.expm1(np.clip(gf_k[:, :, 13], 0.0, 3.0) * 16.0).T,
            )
            katago_t_flat, katago_v_flat = k_targets.to_torch_flat(device=device)
            katago_weights = RunForesightLossWeights(
                surv_ante_1=0.0 if aux_surv_active else 1.0,
                boss_clear=0.0 if aux_surv_active else 1.0,
            )
        else:
            run_foresight_active = False

    p_win_coef = float(getattr(args, "p_win_coef", 0.0) or 0.0)
    p_win_head_present = getattr(model, "p_win_calib_head", None) is not None
    p_win_active = bool(p_win_coef > 0.0 and p_win_head_present)
    use_mc_pwin_adv = bool(
        bool(getattr(args, "use_mc_pwin_advantage", False))
        and p_win_head_present
    )
    p_win_targets_t: torch.Tensor | None = None
    p_win_valid_t: torch.Tensor | None = None
    if p_win_active or use_mc_pwin_adv:
        if (
            p_win_targets_override is not None
            and p_win_valid_override is not None
            and int(p_win_targets_override.numel()) == int(n)
            and int(p_win_valid_override.numel()) == int(n)
        ):
            p_win_targets_t = p_win_targets_override.detach().to(
                device=device, dtype=torch.float32
            ).reshape(n)
            p_win_valid_t = p_win_valid_override.detach().to(
                device=device, dtype=torch.float32
            ).reshape(n)
        else:
            n_envs_pw = int(getattr(args, "n_envs", 0) or 0)
            if n_envs_pw > 0 and n % n_envs_pw == 0:
                steps_pw = n // n_envs_pw
                trunc_pw_raw = getattr(buffer, "truncated", None)
                trunc_pw_2d = (
                    np.asarray(trunc_pw_raw[:n], dtype=bool).reshape(n_envs_pw, steps_pw)
                    if trunc_pw_raw is not None
                    else None
                )
                pw_t_np, pw_v_np = compute_undiscounted_win_targets_2d(
                    buffer.dones[:n].reshape(n_envs_pw, steps_pw),
                    buffer.rewards[:n].reshape(n_envs_pw, steps_pw),
                    truncated_2d=trunc_pw_2d,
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

    pwin_fdr_mask_enabled = bool(
        getattr(args, "pwin_calib_mask_fdr_replay", False)
    )
    pwin_fdr_weights_t: torch.Tensor | None = None
    pwin_fdr_mask_rows = 0
    pwin_fdr_valid_rows = 0
    if pwin_fdr_mask_enabled:
        if p_win_fdr_replay_mask is not None:
            mask_np = np.asarray(p_win_fdr_replay_mask, dtype=bool).reshape(-1)
            if int(mask_np.shape[0]) != int(n):
                raise ValueError(
                    "p_win_fdr_replay_mask length mismatch: "
                    f"got {int(mask_np.shape[0])}, expected {int(n)}"
                )
        else:
            mask_np = np.zeros(int(n), dtype=bool)
        pwin_fdr_mask_rows = int(mask_np.sum())
        if p_win_valid_t is not None:
            valid_np = (
                p_win_valid_t.detach().float().cpu().numpy().reshape(-1) > 0.5
            )
            pwin_fdr_valid_rows = int((mask_np & valid_np).sum())
        weights_np = pwin_calib_fdr_replay_weights(
            mask_np,
            fdr_mix_ratio=float(getattr(args, "fdr_mix_ratio", 0.0) or 0.0),
        )
        pwin_fdr_weights_t = torch.from_numpy(weights_np).to(
            device=device, dtype=torch.float32
        )

    pwin_game_weighted = bool(getattr(args, "pwin_game_weighted", False))
    pwin_game_weights_t: torch.Tensor | None = None
    pwin_game_weights_np: np.ndarray | None = None
    if pwin_game_weighted and (p_win_active or use_mc_pwin_adv):
        n_envs_gw = int(getattr(args, "n_envs", 0) or 0)
        if n_envs_gw > 0 and n % n_envs_gw == 0:
            steps_gw = n // n_envs_gw
            trunc_gw_raw = getattr(buffer, "truncated", None)
            trunc_gw_2d = (
                np.asarray(trunc_gw_raw[:n], dtype=bool).reshape(n_envs_gw, steps_gw)
                if trunc_gw_raw is not None
                else None
            )
            pwin_game_weights_np = compute_episode_length_weights_2d(
                buffer.dones[:n].reshape(n_envs_gw, steps_gw),
                truncated_2d=trunc_gw_2d,
            ).reshape(n)
            pwin_game_weights_t = torch.from_numpy(pwin_game_weights_np).to(
                device=device, dtype=torch.float32
            )

    mc_adv_valid_t: torch.Tensor | None = None
    mc_pwin_adv_enabled = False
    pwin_calib_ece: float | None = None
    pwin_calib_ece_g: float | None = None
    pwin_calib_valid = 0
    if (
        (p_win_active or use_mc_pwin_adv)
        and p_win_targets_t is not None
        and p_win_valid_t is not None
    ):
        pw_targets_np = p_win_targets_t.detach().float().cpu().numpy()
        pw_valid_np = p_win_valid_t.detach().float().cpu().numpy() > 0.5
        if pwin_fdr_mask_enabled and pwin_fdr_weights_t is not None:
            pw_fdr_w_np = (
                pwin_fdr_weights_t.detach().float().cpu().numpy().reshape(-1)
            )
            pw_valid_tel_np = pw_valid_np & (pw_fdr_w_np > 0.0)
        else:
            pw_valid_tel_np = pw_valid_np
        need_pw_probs = bool(use_mc_pwin_adv or pw_valid_tel_np.any())
        p_win_probs_t: torch.Tensor | None = None
        if need_pw_probs:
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
                            pw_parts.append(
                                out_pw["p_win_prob"].detach().float().reshape(-1)
                            )
                finally:
                    if was_train_pw:
                        model.train()
                p_win_probs_t = torch.cat(pw_parts, dim=0)
        if p_win_probs_t is not None:
            pw_probs_np = p_win_probs_t.detach().float().cpu().numpy()
            # Calibration telemetry excludes FDR hard-replay rows when FDR masking
            # is enabled so pwin_calib_ece tracks the natural episode distribution.
            calib_tel = binary_calibration_metrics(
                pw_probs_np,
                pw_targets_np,
                valid_mask=pw_valid_tel_np,
                num_bins=10,
            )
            pwin_calib_ece = calib_tel["ece"]
            pwin_calib_valid = int(calib_tel["n_valid"])
            if pwin_game_weights_np is not None and pw_valid_tel_np.any():
                pwin_calib_ece_g = compute_game_weighted_ece(
                    pw_probs_np[pw_valid_tel_np],
                    pw_targets_np[pw_valid_tel_np],
                    sample_weights=pwin_game_weights_np[pw_valid_tel_np],
                    n_bins=10,
                )
            if use_mc_pwin_adv:
                # Preserve exact pre-existing MC advantage gate mask (zero RL-math change).
                calib_gate = (
                    binary_calibration_metrics(
                        pw_probs_np,
                        pw_targets_np,
                        valid_mask=pw_valid_np,
                        num_bins=10,
                    )
                    if (pwin_fdr_mask_enabled and pwin_fdr_weights_t is not None)
                    else calib_tel
                )
                _thr_raw = getattr(args, "mc_pwin_adv_max_ece", None)
                _gate_threshold = (
                    PWIN_CALIB_HIGH_ECE_THRESHOLD
                    if _thr_raw is None
                    else float(_thr_raw)
                )
                _min_valid_raw = getattr(args, "mc_pwin_adv_min_valid", None)
                _min_valid = 1 if _min_valid_raw is None else int(_min_valid_raw)
                if pwin_advantage_gate_passed(
                    calib_gate["ece"],
                    threshold=_gate_threshold,
                    n_valid=int(calib_gate["n_valid"]),
                    min_valid=_min_valid,
                ):
                    # Phantom-free undiscounted MC advantage: strictly <= 0 on losing runs, 0 on tails.
                    mc_adv_valid_t = p_win_valid_t.float()
                    adv_t = (
                        p_win_targets_t.float()
                        - p_win_probs_t.detach().float().clamp(0.0, 1.0)
                    ) * mc_adv_valid_t
                    mc_pwin_adv_enabled = True
    cur_ema_warmup_step = int(ema_warmup_step)
    if (
        ema_update_plan is None
        and ema_state_dict is not None
        and float(ema_decay) > 0.0
    ):
        ema_update_plan = _build_ema_update_plan(
            ema_state_dict, model, warmup_keys=ema_warmup_keys
        )
    freeze_policy_encoder = bool(getattr(args, "freeze_policy_encoder", False))
    critic_warmup_start_remaining = max(0, int(critic_warmup_updates_remaining))
    critic_warmup_remaining = critic_warmup_start_remaining
    critic_warmup_frozen_now = False
    ran_any_minibatch = False
    p_win_replay_batch_device: dict[str, Any] | None = None
    from balatro_fsd.diagnostics.repr_health import (
        NEURAL_UTILIZATION_MIN_BLOCK_UTIL,
    )
    from balatro_fsd.training.token_model import (
        v41_new_feature_block_specs,
    )

    _v41_util_specs = v41_new_feature_block_specs(model)
    _v41_util_params = dict(model.named_parameters()) if _v41_util_specs else {}
    _v41_util_acc: dict[str, dict[str, Any]] = {}
    _v41_util_mb_count = 0
    if _v41_util_specs:
        for _spec in _v41_util_specs:
            _bname = str(_spec["name"])
            _start = int(_spec["start"])
            _end = int(_spec["end"])
            _slices: list[tuple[str, torch.nn.Parameter, int | None, int | None]] = []
            for _role, _key in (
                ("projection", _spec.get("param")),
                ("adapter", _spec.get("adapter_param")),
            ):
                if not isinstance(_key, str):
                    continue
                _param = _v41_util_params.get(_key)
                if _param is None or _param.ndim != 2:
                    continue
                if _role == "projection":
                    if int(_param.shape[1]) < _end:
                        continue
                    _slices.append((_key, _param, _start, _end))
                else:
                    _slices.append((_key, _param, None, None))
            _numel = 0
            for _role_key, _p, _s, _e in _slices:
                if _s is not None and _e is not None:
                    _numel += int(_p.shape[0]) * (int(_e) - int(_s))
                else:
                    _numel += int(_p.numel())
            _v41_util_acc[_bname] = {
                "slices": _slices,
                "has_grad": False,
                "grad_mb_count": 0,
                "wg_sum": torch.zeros((), dtype=torch.float32, device=device),
                "grad_sq_sum": torch.zeros((), dtype=torch.float32, device=device),
                "numel": int(_numel),
            }

    for _epoch in range(args.n_epochs):
        # Generate permutation on CPU to avoid a GPU->CPU sync per epoch.
        perm_cpu = torch.randperm(n)
        perm_np = perm_cpu.numpy()
        perm = perm_cpu.to(device=device)
        epoch_stat_rows: list[torch.Tensor] = []
        epoch_grad_norms: list[torch.Tensor] = []
        epoch_finite_flags: list[torch.Tensor] = []
        epoch_exit_betas: list[float | None] = []
        for start in range(0, n, minibatch_size):
            end = min(n, start + minibatch_size)
            mb_idx = perm[start:end]
            mb_count = int(mb_idx.numel())
            if mb_count <= 0:
                continue
            warmup_active = bool(critic_warmup_remaining > 0)
            if warmup_active:
                set_update_trainable(
                    model,
                    critic_only=True,
                    freeze_policy_encoder=freeze_policy_encoder,
                )
                critic_warmup_frozen_now = True
            elif critic_warmup_frozen_now:
                set_update_trainable(
                    model,
                    critic_only=False,
                    freeze_policy_encoder=freeze_policy_encoder,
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
            if run_foresight_active and run_foresight_optimizer is not None:
                run_foresight_optimizer.zero_grad(set_to_none=True)
            stat_sums: dict[str, torch.Tensor] = {}
            kl_temp_parts: list[torch.Tensor] = []
            phase_parts: list[torch.Tensor] = []
            logp_parts: list[torch.Tensor] = []
            old_lp_parts: list[torch.Tensor] = []
            mb_finite = torch.ones((), dtype=torch.bool, device=device)
            shop_kl_mult = float(getattr(args, "shop_kl_mult", 1.0))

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
                model_forward_kwargs: dict = {"compute_aux_heads": aux_surv_active or ae_act}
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
                consistency_coef = float(
                    getattr(args, "public_private_consistency_coef", 0.0) or 0.0
                )
                val_calib_loss = values.new_zeros(())
                vf_loss_priv_log = values.new_zeros(())
                has_dual_vf_log = values.new_zeros(())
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
                        vf_loss_priv_log = vf_loss_priv.detach()
                        vf_loss_pub_log = vf_loss_pub.detach()
                        has_dual_vf_log = values.new_ones(())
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
                        if consistency_coef > 0.0:
                            consistency_loss = public_private_consistency_loss(
                                out["value_priv"], out["value_pub"]
                            )
                            val_calib_loss = val_calib_loss + consistency_loss
                            value_loss = (
                                value_loss + consistency_coef * consistency_loss
                            )
                    else:
                        log_probs_v = F.log_softmax(out["value_logits"].float(), dim=-1)
                        value_loss = -(hl_targets_all[sub_idx] * log_probs_v).sum(dim=-1).mean()
                        if val_calib_coef > 0.0:
                            ret_f = returns_t[sub_idx].float().reshape(-1)
                            val_calib_loss = F.smooth_l1_loss(
                                values, ret_f, beta=0.5
                            )
                            value_loss = value_loss + val_calib_coef * val_calib_loss
                        vf_loss_pub_log = value_loss.detach()
                elif "value_priv" in out and "value_pub" in out:
                    vf_loss_priv = clipped_value_loss(
                        out["value_priv"].float().reshape(-1),
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    )
                    vf_loss_pub = clipped_value_loss(
                        out["value_pub"].float().reshape(-1),
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    )
                    vf_loss_priv_log = vf_loss_priv.detach()
                    vf_loss_pub_log = vf_loss_pub.detach()
                    has_dual_vf_log = values.new_ones(())
                    value_loss = vf_loss_priv + vf_loss_pub
                    if consistency_coef > 0.0:
                        consistency_loss = public_private_consistency_loss(
                            out["value_priv"], out["value_pub"]
                        )
                        val_calib_loss = val_calib_loss + consistency_loss
                        value_loss = value_loss + consistency_coef * consistency_loss
                else:
                    value_loss = clipped_value_loss(
                        values,
                        old_values_t[sub_idx],
                        returns_t[sub_idx],
                        float(getattr(args, "value_clip", 0.0)),
                    )
                    vf_loss_pub_log = value_loss.detach()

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
                    (not warmup_active) and (float(beta) != 0.0)
                )
                if compute_kl:
                    kl_ctx = (
                        torch.enable_grad() if kl_needs_grad else torch.no_grad()
                    )
                    with kl_ctx:
                        if pointer_mode:
                            assert teacher_type_log_probs_all is not None
                            t_type_log_probs = teacher_type_log_probs_all[sub_idx]
                            kl_temp_samples = _safe_masked_teacher_kl(
                                logits,
                                t_type_log_probs,
                                mask,
                                temperature=args.kl_temp,
                                is_log_probs=True,
                            )
                            kl_t1_samples = (
                                kl_temp_samples
                                if float(args.kl_temp) == 1.0
                                else _safe_masked_teacher_kl(
                                    logits,
                                    t_type_log_probs,
                                    mask,
                                    temperature=1.0,
                                    is_log_probs=True,
                                )
                            )
                        else:
                            assert teacher_logits_all is not None
                            t_logits = teacher_logits_all[sub_idx]
                            kl_temp_samples = _safe_masked_teacher_kl(
                                logits,
                                t_logits,
                                mask,
                                temperature=args.kl_temp,
                                is_log_probs=False,
                            )
                            kl_t1_samples = (
                                kl_temp_samples
                                if float(args.kl_temp) == 1.0
                                else _safe_masked_teacher_kl(
                                    logits,
                                    t_logits,
                                    mask,
                                    temperature=1.0,
                                    is_log_probs=False,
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
                    if shop_kl_mult != 1.0:
                        w_shop = batch["global"][:, 3].to(kl_temp_samples.dtype)
                        kl_samples_weighted = kl_temp_samples * (
                            1.0 + (shop_kl_mult - 1.0) * w_shop
                        )
                        kl_temp_for_loss = kl_samples_weighted.mean()
                    else:
                        kl_temp_for_loss = kl_temp_samples.mean()
                    kl_temp = kl_temp_for_loss
                    kl_t1 = kl_t1_samples.mean()
                else:
                    kl_temp_samples = logits.new_zeros(logits.shape[0])
                    kl_t1_samples = kl_temp_samples
                    kl_temp = logits.new_zeros(())
                    kl_t1 = kl_temp

                eff_sub_ent_coef = (
                    float(subset_ent_coef_override)
                    if subset_ent_coef_override is not None
                    else float(getattr(args, "subset_ent_coef", 0.002))
                )
                if warmup_active:
                    # Actor/encoder/subset are frozen during critic warm-up and only the
                    # PureWin critic objective contributes to the loss.
                    loss_raw = float(args.vf_coef) * value_loss
                else:
                    loss_raw = (
                        policy_loss
                        + float(args.vf_coef) * value_loss
                        + float(args.ent_coef) * entropy_loss
                        + float(beta) * kl_temp
                    )
                    if use_subset:
                        loss_raw = loss_raw + eff_sub_ent_coef * subset_entropy_loss
                    if readout_cov_coef > 0.0 and "features" in out:
                        loss_raw = loss_raw + float(readout_cov_coef) * compute_readout_cov_loss(
                            out["features"]
                        )
                    if query_readout_cov_coef > 0.0 and out.get("query_readout") is not None:
                        loss_raw = loss_raw + float(query_readout_cov_coef) * (
                            compute_readout_cov_loss(out["query_readout"])
                        )
                aux_surv_loss = logits.new_zeros(())
                if (
                    aux_surv_active
                    and not warmup_active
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
                ae_loss = logits.new_zeros(())
                if (ae_act and not warmup_active and ae_tgt is not None
                        and ae_msk is not None and "aux_econ_logits" in out):
                    ae_bce = F.binary_cross_entropy_with_logits(
                        out["aux_econ_logits"].float(), ae_tgt[sub_idx], reduction="none")
                    ae_m = ae_msk[sub_idx]
                    ae_loss = ((ae_bce * ae_m).sum(dim=0) / ae_m.sum(dim=0).clamp(min=1.0)).mean()
                    loss_raw = loss_raw + aux_econ_coef * ae_loss
                    ae_sum = ae_sum + ae_loss.detach()
                if (
                    run_foresight_active
                    and not warmup_active
                    and run_foresight_head is not None
                    and katago_t_flat is not None
                    and katago_v_flat is not None
                ):
                    k_loss, _ = run_foresight_head.compute_loss(
                        out["features"],
                        {k: v[sub_idx] for k, v in katago_t_flat.items()},
                        {k: v[sub_idx] for k, v in katago_v_flat.items()},
                        weights=katago_weights,
                    )
                    loss_raw = loss_raw + run_foresight_coef_f * k_loss
                    run_foresight_loss_sum = run_foresight_loss_sum + k_loss.detach()
                    run_foresight_loss_steps += 1
                p_win_loss = logits.new_zeros(())
                if (
                    p_win_active
                    and not warmup_active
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
                    if pwin_fdr_weights_t is not None:
                        pw_mask = pw_mask * pwin_fdr_weights_t[sub_idx]
                    if pwin_game_weights_t is not None:
                        pw_mask = pw_mask * pwin_game_weights_t[sub_idx]
                    pw_loss_sum = (pw_bce * pw_mask).sum()
                    pw_loss_weight = pw_mask.sum()
                    replay_total_n = (
                        int(p_win_replay_batch["targets"].shape[0])
                        if p_win_replay_batch is not None
                        else 0
                    )
                    if replay_total_n > 0:
                        n_mb = max(1, (int(n) + minibatch_size - 1) // minibatch_size)
                        mb_ord = int(start) // minibatch_size
                        mb_r_start = (mb_ord * replay_total_n) // n_mb
                        mb_r_end = ((mb_ord + 1) * replay_total_n) // n_mb
                        n_micro = max(
                            1, (mb_count + microbatch_size - 1) // microbatch_size
                        )
                        micro_ord = int(micro_start) // microbatch_size
                        micro_r_start = mb_r_start + (
                            micro_ord * (mb_r_end - mb_r_start)
                        ) // n_micro
                        micro_r_end = mb_r_start + (
                            (micro_ord + 1) * (mb_r_end - mb_r_start)
                        ) // n_micro
                        replay_offset = (
                            int(_epoch) * replay_total_n
                        ) // max(1, int(args.n_epochs))
                        if p_win_replay_batch_device is None:
                            p_win_replay_batch_device = (
                                _stage_pwin_replay_batch_to_device(
                                    p_win_replay_batch, device
                                )
                            )
                        rep_micro = _slice_pwin_replay_batch(
                            p_win_replay_batch_device,
                            start=micro_r_start,
                            end=micro_r_end,
                            offset=replay_offset,
                            device=device,
                        )
                        if rep_micro is not None:
                            rep_logits = _pwin_replay_logits(
                                model,
                                rep_micro,
                                device=device,
                                use_amp=use_amp,
                            )
                            rep_bce = F.binary_cross_entropy_with_logits(
                                rep_logits,
                                rep_micro["targets"],
                                reduction="none",
                            )
                            rep_weights = rep_micro.get("weights")
                            if rep_weights is not None:
                                rep_loss_sum = (rep_bce * rep_weights).sum()
                                rep_loss_weight = rep_weights.sum()
                            else:
                                rep_loss_sum = rep_bce.sum()
                                rep_loss_weight = rep_bce.new_tensor(
                                    float(rep_micro["targets"].shape[0])
                                )
                            pw_loss_sum = pw_loss_sum + rep_loss_sum
                            pw_loss_weight = pw_loss_weight + rep_loss_weight
                    p_win_loss = pw_loss_sum / pw_loss_weight.clamp(min=1.0)
                    loss_raw = loss_raw + p_win_coef * p_win_loss
                # Track finiteness on device and raise at epoch sync to avoid per-microbatch stalls.
                mb_finite = mb_finite & torch.isfinite(loss_raw.detach())

                # Scale by microbatch share so the accumulated gradient equals the
                # mean loss gradient over the full logical minibatch.
                (loss_raw * grad_weight).backward()

                micro_stats: dict[str, torch.Tensor] = {
                    "policy": policy_loss.detach(),
                    "value": value_loss.detach(),
                    "value_priv": vf_loss_priv_log,
                    "value_pub": vf_loss_pub_log,
                    "has_dual_vf": has_dual_vf_log,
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

            exit_row_ce = zero_s
            exit_row_acc = zero_s
            exit_row_present = zero_s
            exit_row_beta: float | None = None
            if (
                exit_active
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
                eff_exit_beta = float(exit_beta)
                exit_row_ce = exit_ce_t.detach().float()
                exit_row_acc = exit_acc_t.detach().float()
                exit_row_present = torch.ones(
                    (), dtype=torch.float32, device=device
                )
                exit_row_beta = eff_exit_beta
                (eff_exit_beta * exit_ce_t).backward()

            grad_norm_t = _fast_clip_grad_norm_(
                model.parameters(), args.max_grad_norm, device=device
            ).detach()
            if _v41_util_acc:
                _v41_util_mb_count += 1
                with torch.no_grad():
                    for _binfo in _v41_util_acc.values():
                        _slices = _binfo["slices"]
                        _mb_numel = int(_binfo["numel"])
                        if not _slices or _mb_numel <= 0:
                            continue
                        _mb_has_grad = False
                        _mb_abs_sum = torch.zeros(
                            (), dtype=torch.float32, device=device
                        )
                        _mb_grad_sq = torch.zeros(
                            (), dtype=torch.float32, device=device
                        )
                        for _key, _param, _s, _e in _slices:
                            if _s is not None and _e is not None:
                                _w = _param[:, _s:_e].detach().float()
                                _g = (
                                    _param.grad[:, _s:_e].detach().float()
                                    if _param.grad is not None
                                    else None
                                )
                            else:
                                _w = _param.detach().float()
                                _g = (
                                    _param.grad.detach().float()
                                    if _param.grad is not None
                                    else None
                                )
                            if _g is not None:
                                _mb_has_grad = True
                                _mb_grad_sq = _mb_grad_sq + torch.sum(_g * _g)
                                _mb_abs_sum = _mb_abs_sum + torch.sum(
                                    (_w * _g).abs()
                                )
                        if _mb_has_grad:
                            _binfo["has_grad"] = True
                            _binfo["grad_mb_count"] += 1
                            _binfo["wg_sum"] = _binfo["wg_sum"] + (
                                _mb_abs_sum / float(_mb_numel)
                            )
                            _binfo["grad_sq_sum"] = _binfo["grad_sq_sum"] + _mb_grad_sq
            optimizer.step()
            if run_foresight_active and run_foresight_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(
                    run_foresight_head.parameters(), float(args.max_grad_norm)
                )
                run_foresight_optimizer.step()
            if l2_init_coef > 0.0 and l2_init_params:
                _l2_step_lr = (
                    float(l2_init_base_lr)
                    if l2_init_base_lr is not None
                    else float(optimizer.param_groups[0]["lr"])
                )
                apply_decoupled_l2_init_step(
                    optimizer, l2_init_params, l2_init_coef, _l2_step_lr
                )
            ran_any_minibatch = True
            if warmup_active:
                critic_warmup_remaining -= 1
                if critic_warmup_remaining <= 0:
                    if critic_warmup_frozen_now:
                        set_update_trainable(
                            model,
                            critic_only=False,
                            freeze_policy_encoder=freeze_policy_encoder,
                        )
                        critic_warmup_frozen_now = False
            if ema_state_dict is not None and float(ema_decay) > 0.0:
                update_ema_state_dict(
                    ema_state_dict,
                    model,
                    float(ema_decay),
                    warmup_keys=ema_warmup_keys,
                    warmup_step=cur_ema_warmup_step,
                    plan=ema_update_plan,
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
                approx_kl, ratio_m1 = _safe_approx_kl_and_ratio_m1(log_ratio)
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
                    exit_row_ce.float(),
                    exit_row_acc.float(),
                    exit_row_present.float(),
                    stat_sums.get("value_priv", zero_s).float(),
                    stat_sums.get("value_pub", zero_s).float(),
                    stat_sums.get("has_dual_vf", zero_s).float(),
                ]
            )
            epoch_stat_rows.append(row_t)
            epoch_grad_norms.append(grad_norm_t.float())
            epoch_finite_flags.append(mb_finite)
            epoch_exit_betas.append(exit_row_beta)

        # Single device->host sync per epoch (stats + exit scalars + grad norms + finite flag).
        if epoch_stat_rows:
            epoch_stats_t = torch.stack(epoch_stat_rows, dim=0)
            epoch_gnorms_t = torch.stack(epoch_grad_norms, dim=0).unsqueeze(1)
            epoch_fin_t = torch.stack(epoch_finite_flags, dim=0).float().unsqueeze(1)
            packed_np = (
                torch.cat([epoch_stats_t, epoch_gnorms_t, epoch_fin_t], dim=1)
                .cpu()
                .numpy()
            )
            stats_np = packed_np[:, :19]
            exit_ce_np = packed_np[:, 19]
            exit_acc_np = packed_np[:, 20]
            exit_present_np = packed_np[:, 21]
            vf_priv_np = packed_np[:, 22]
            vf_pub_np = packed_np[:, 23]
            has_dual_vf_np = packed_np[:, 24]
            gnorms_np = packed_np[:, -2]
            finite_ok = bool((packed_np[:, -1] > 0.5).all())
            if not finite_ok:
                raise RuntimeError("Non-finite PPO loss detected in epoch")
            last_grad_norm = float(gnorms_np[-1])
            for row_i, r in enumerate(stats_np):
                policy_losses.append(float(r[0]))
                value_losses.append(float(r[1]))
                value_losses_pub.append(float(vf_pub_np[row_i]))
                if float(has_dual_vf_np[row_i]) > 0.5:
                    value_losses_priv.append(float(vf_priv_np[row_i]))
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
                if exit_present_np[row_i] > 0.5:
                    exit_ce_losses.append(float(exit_ce_np[row_i]))
                    exit_accs.append(float(exit_acc_np[row_i]))
                    row_beta = epoch_exit_betas[row_i]
                    exit_eff_betas.append(
                        float(row_beta) if row_beta is not None else 0.0
                    )
            epoch_approx = [float(r[10]) for r in stats_np]
        else:
            epoch_approx = []

        epochs_run += 1
        if epoch_approx:
            epoch_approx_mean = float(np.mean(epoch_approx))
            epoch_approx_kls.append(epoch_approx_mean)
            if args.target_kl is not None and epoch_approx_mean > 1.5 * args.target_kl:
                break

    # Report cycle-level pre-step gradient utilization accumulated across all
    # executed minibatches (eliminates final-minibatch flicker on sparse blocks).
    new_feature_block_utilization: dict[str, Any] | None = None
    if ran_any_minibatch:
        with torch.no_grad():
            last_mod_grad_sq = _module_grad_sq_stats(trainable_named)
            if _v41_util_acc and _v41_util_mb_count > 0:
                min_util = float(NEURAL_UTILIZATION_MIN_BLOCK_UTIL)
                active_blocks: list[str] = []
                dead_blocks: list[str] = []
                missing_blocks: list[str] = []
                blocks_out: dict[str, dict[str, Any]] = {}
                # Consolidate all per-block scalar reductions into a single D2H sync.
                _scalar_tensors: list[torch.Tensor] = []
                _block_entries: list[
                    tuple[str, int | None, int | None, int | None, bool, int]
                ] = []
                for bname, binfo in _v41_util_acc.items():
                    slices = binfo["slices"]
                    if not slices:
                        missing_blocks.append(bname)
                        _block_entries.append((bname, None, None, None, False, 0))
                        continue
                    _w_sq_terms: list[torch.Tensor] = []
                    for _key, _param, _s, _e in slices:
                        _w = (
                            _param[:, _s:_e].detach().float()
                            if (_s is not None and _e is not None)
                            else _param.detach().float()
                        )
                        _w_sq_terms.append(torch.sum(_w * _w))
                    _w_sq_t = (
                        _w_sq_terms[0]
                        if len(_w_sq_terms) == 1
                        else torch.stack(_w_sq_terms).sum()
                    )
                    _idx_w = len(_scalar_tensors)
                    _scalar_tensors.append(_w_sq_t.detach())
                    _idx_wg = len(_scalar_tensors)
                    _scalar_tensors.append(binfo["wg_sum"].detach().float())
                    _idx_gsq = len(_scalar_tensors)
                    _scalar_tensors.append(binfo["grad_sq_sum"].detach().float())
                    _block_entries.append(
                        (
                            bname,
                            _idx_w,
                            _idx_wg,
                            _idx_gsq,
                            bool(binfo["has_grad"]),
                            int(binfo["grad_mb_count"]),
                        )
                    )
                _scalar_vals = (
                    torch.stack(_scalar_tensors).cpu().tolist()
                    if _scalar_tensors
                    else []
                )
                for bname, idx_w, idx_wg, idx_gsq, has_grad, grad_mb_cnt in _block_entries:
                    if idx_w is None or idx_wg is None or idx_gsq is None:
                        blocks_out[bname] = {
                            "status": "missing",
                            "weight_l2": 0.0,
                            "grad_l2": 0.0,
                            "weight_grad_mean_abs": 0.0,
                            "has_grad": False,
                        }
                        continue
                    weight_sq = float(_scalar_vals[idx_w])
                    wg_mean = (
                        float(_scalar_vals[idx_wg]) / float(_v41_util_mb_count)
                        if has_grad
                        else 0.0
                    )
                    grad_l2 = (
                        math.sqrt(
                            max(0.0, float(_scalar_vals[idx_gsq]) / float(grad_mb_cnt))
                        )
                        if grad_mb_cnt > 0
                        else 0.0
                    )
                    is_active = wg_mean > min_util
                    if is_active:
                        active_blocks.append(bname)
                    else:
                        dead_blocks.append(bname)
                    blocks_out[bname] = {
                        "status": "active" if is_active else "dead",
                        "weight_l2": round(math.sqrt(max(0.0, weight_sq)), 6),
                        "grad_l2": round(grad_l2, 6),
                        "weight_grad_mean_abs": float(f"{wg_mean:.6e}"),
                        "has_grad": has_grad,
                    }
                if missing_blocks:
                    overall_status = "warn"
                elif not dead_blocks:
                    overall_status = "pass"
                elif len(dead_blocks) == len(_v41_util_acc):
                    overall_status = "fail"
                else:
                    overall_status = "warn"
                new_feature_block_utilization = {
                    "status": overall_status,
                    "num_blocks": len(_v41_util_acc),
                    "active_blocks": active_blocks,
                    "dead_blocks": dead_blocks,
                    "missing_blocks": missing_blocks,
                    "min_utilization": min_util,
                    "blocks": blocks_out,
                }

    def _mean(xs: list[float]) -> float:
        return round(float(np.mean(xs)), 6) if xs else 0.0

    module_grad_norms: dict[str, float] = {
        g: round(math.sqrt(max(0.0, float(last_mod_grad_sq.get(g, 0.0)))), 6)
        for g in MODULE_DIAG_GROUPS
    }
    module_update_ratios: dict[str, float] = {}
    with torch.no_grad():
        diff_sq, base_sq, has_grp = _module_update_sq_stats(
            trainable_named, w_before
        )
        for g in MODULE_DIAG_GROUPS:
            if has_grp[g]:
                ratio = math.sqrt(max(0.0, diff_sq[g])) / (
                    math.sqrt(max(0.0, base_sq[g])) + 1e-12
                )
                module_update_ratios[g] = float(f"{ratio:.6e}")
    del w_before

    if critic_warmup_frozen_now:
        set_update_trainable(
            model,
            critic_only=False,
            freeze_policy_encoder=freeze_policy_encoder,
        )
        critic_warmup_frozen_now = False
    pwin_replay_zero_rows = 0
    if p_win_replay_batch is not None and p_win_replay_batch.get("weights") is not None:
        _rw = p_win_replay_batch["weights"]
        if isinstance(_rw, torch.Tensor):
            _rw_np = _rw.detach().float().cpu().numpy().reshape(-1)
        else:
            _rw_np = np.asarray(_rw, dtype=np.float32).reshape(-1)
        pwin_replay_zero_rows = int((_rw_np <= 0.0).sum())
    critic_warmup_done_out = int(
        max(0, int(critic_warmup_updates_done_before))
        + max(0, critic_warmup_start_remaining - critic_warmup_remaining)
    )
    result = {
        "epochs_run": epochs_run,
        "critic_warmup_updates_remaining": int(critic_warmup_remaining),
        "critic_warmup_updates_done": critic_warmup_done_out,
        "policy_loss": _mean(policy_losses),
        "value_loss": _mean(value_losses),
        "value_loss_priv": (
            _mean(value_losses_priv) if value_losses_priv else None
        ),
        "value_loss_pub": (
            _mean(value_losses_pub) if value_losses_pub else None
        ),
        "val_calib_loss": _mean(val_calib_losses),
        "aux_survival_loss": _mean(aux_surv_losses),
        "aux_econ_loss": float(ae_sum.item()) if ae_act else 0.0,
        "run_foresight_loss": (
            float(run_foresight_loss_sum.item()) / float(run_foresight_loss_steps)
            if run_foresight_active and run_foresight_loss_steps > 0
            else 0.0
        ),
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
        "new_feature_block_utilization": new_feature_block_utilization,
        "teacher_kl_t1": _mean(teacher_kls_t1),
        "teacher_kl_temp": _mean(teacher_kls_temp),
        "teacher_kl_macro": _mean(teacher_kls_macro),
        "approx_kl": _mean(approx_kls),
        "epoch_approx_kl": [round(v, 6) for v in epoch_approx_kls],
        "clip_fraction": _mean(clip_fractions),
        "subset_entropy": _mean(subset_entropies),
        "subset_entropy_loss": round(-_mean(subset_entropies), 6),
        "grad_norm": round(float(last_grad_norm), 6),
        "kl_scope": "macro_only",
        "ema_warmup_step": int(cur_ema_warmup_step),
        "mc_pwin_adv_enabled": bool(mc_pwin_adv_enabled),
        "pwin_calib_ece": pwin_calib_ece,
        "pwin_calib_ece_g": pwin_calib_ece_g,
        "pwin_game_weighted": bool(pwin_game_weighted),
        "pwin_calib_valid": int(pwin_calib_valid),
        "p_win_replay_rows": (
            int(p_win_replay_batch["targets"].shape[0])
            if p_win_replay_batch is not None
            else 0
        ),
        "pwin_calib_fdr_mask_enabled": bool(pwin_fdr_mask_enabled),
        "pwin_calib_fdr_replay_rows": int(pwin_fdr_mask_rows),
        "pwin_calib_fdr_replay_valid_rows": int(pwin_fdr_valid_rows),
        "pwin_calib_fdr_replay_zero_weight_rows": int(pwin_replay_zero_rows),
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
    compute_staleness: bool = True,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fused single-pass pre-eval (`metrics_pre`) + optional sparse staleness KL.

    When ``compute_staleness=False`` (e.g. ``metrics_post`` or non-async
    ``metrics_pre``), skips pointer-entity/subset forward work and dual-priv
    ``pre_ev_*`` keys while keeping ``has_teacher`` gating and
    ``_safe_masked_teacher_kl`` active.
    """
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
    want_staleness = bool(compute_staleness)
    use_subset = bool(
        want_staleness
        and getattr(args, "enable_subset_scorer", False)
        and getattr(model, "enable_subset_scorer", False)
    )
    use_priv = model_uses_privileged_inputs(model)
    pointer_mode = bool(
        getattr(buffer, "pointer_mode", False)
        or getattr(model, "policy_head_mode", "") == "pointer_v1"
    )
    ent_active_mask_all: np.ndarray | None = None
    card_active_mask_all: np.ndarray | None = None
    if pointer_mode and want_staleness:
        ent_active_mask_all, card_active_mask_all = _precompute_pointer_active_masks(
            buffer.actions[:n],
            buffer.card_active[:n],
            buffer.pointer_entity_slots[:n],
        )
    metrics = PhaseMetrics()
    use_dual_priv_eval = bool(
        want_staleness
        and getattr(model, "use_dual_privileged_critic", False)
        and use_priv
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
                ent_active_idx: torch.Tensor | None = None
                if pointer_mode:
                    if want_staleness:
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
                    elif getattr(model, "policy_head_mode", "") == "pointer_v1":
                        model_forward_kwargs["compute_pointer_entity"] = False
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
                    if want_staleness:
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
                    else:
                        logp_macro = None
                    s_ent = -(probs * log_probs).sum(dim=-1)
                    if has_teacher:
                        teacher_log_probs = (
                            batch["teacher_type_log_probs"]
                            if staged is not None and "teacher_type_log_probs" in batch
                            else torch.from_numpy(buffer.teacher_type_log_probs[idx]).to(
                                device
                            )
                        )
                        kl1 = _safe_masked_teacher_kl(
                            logits_f,
                            teacher_log_probs,
                            action_mask,
                            temperature=1.0,
                            is_log_probs=True,
                        )
                        kl15 = _safe_masked_teacher_kl(
                            logits_f,
                            teacher_log_probs,
                            action_mask,
                            temperature=eval_temp,
                            is_log_probs=True,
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
                    log_probs, probs = masked_distribution(logits_f, action_mask)
                    assert probs is not None
                    logp_macro = (
                        log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                        if want_staleness
                        else None
                    )
                    s_ent = -(probs * log_probs).sum(dim=-1)
                    if has_teacher:
                        teacher_logits = (
                            batch["teacher_logits"]
                            if staged is not None and "teacher_logits" in batch
                            else torch.from_numpy(buffer.teacher_logits[idx]).to(device)
                        )
                        kl1 = _safe_masked_teacher_kl(
                            logits_f,
                            teacher_logits,
                            action_mask,
                            temperature=1.0,
                            is_log_probs=False,
                        )
                        kl15 = _safe_masked_teacher_kl(
                            logits_f,
                            teacher_logits,
                            action_mask,
                            temperature=eval_temp,
                            is_log_probs=False,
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
                if want_staleness:
                    assert logp_macro is not None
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
    if want_staleness:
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
        staleness = {
            "staleness_kl": float(staleness_stacked[0].item()),
            "staleness_max_abs_logp_diff": float(staleness_stacked[1].item()),
            "staleness_clip_fraction": float(staleness_stacked[2].item()),
            "staleness_rows": int(n),
        }
    else:
        staleness = {
            "staleness_kl": 0.0,
            "staleness_max_abs_logp_diff": 0.0,
            "staleness_clip_fraction": 0.0,
            "staleness_rows": 0,
        }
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
    approx_kl, ratio_m1 = _safe_approx_kl_and_ratio_m1(log_ratio)
    clip_range = float(getattr(args, "clip_range", 0.2))
    clip_frac = (ratio_m1.abs() > clip_range).float().mean()
    return {
        "staleness_kl": float(approx_kl.item()),
        "staleness_max_abs_logp_diff": float(log_ratio.abs().max().item()),
        "staleness_clip_fraction": float(clip_frac.item()),
        "staleness_rows": int(n),
    }


def attach_training_aux_econ_head(model, device):
    head = nn.Sequential(nn.Linear(int(model.d_model), 64), nn.GELU(), nn.Linear(64, 3))
    for lin in (head[0], head[2]):
        nn.init.normal_(lin.weight, 0.0, 0.01)
        nn.init.zeros_(lin.bias)
    model.aux_econ_head = head.to(device)

    def _drop(_m, sd, _p, _meta):
        [sd.pop(k, None) for k in list(sd) if k.startswith("aux_econ_head.")]

    model.register_state_dict_post_hook(_drop)


def optimizer_state_dict_without_prefix(optimizer, model, prefix="aux_econ_head."):
    sd = optimizer.state_dict()
    aux = {id(p) for n, p in model.named_parameters() if n.startswith(prefix)}
    flat = [p for g in optimizer.param_groups for p in g["params"]]
    mp = {old: new for new, old in enumerate(i for i, p in enumerate(flat) if id(p) not in aux)}
    for g in sd["param_groups"]:
        g["params"] = [mp[i] for i in g["params"] if i in mp]
    sd["state"] = {mp[k]: v for k, v in sd["state"].items() if k in mp}
    return sd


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
        "optimizer_state_dict": optimizer_state_dict_without_prefix(optimizer, model),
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
    requested_version = normalize_obs_version(getattr(args, "obs_version", DEFAULT_OBS_VERSION))
    allow_v8_to_v9 = bool(getattr(args, "allow_v8_to_v9_warmstart", False))
    allow_v9_to_v10 = bool(getattr(args, "allow_v9_to_v10_warmstart", False))
    allow_v9_to_v11 = bool(getattr(args, "allow_v9_to_v11_warmstart", False))
    allow_v10_to_v11 = bool(getattr(args, "allow_v10_to_v11_warmstart", False))
    raw_ps_version = getattr(args, "physics_summary_version", None)
    want_ps_version = (
        int(raw_ps_version)
        if raw_ps_version is not None
        else PHYSICS_SUMMARY_VERSION_LEGACY
    )
    allow_ps_upgrade = bool(
        getattr(args, "allow_physics_summary_v1_to_v2_warmstart", False)
    )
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
        allow_v9_to_v10_warmstart=allow_v9_to_v10,
        allow_v9_to_v11_warmstart=allow_v9_to_v11,
        allow_v10_to_v11_warmstart=allow_v10_to_v11,
        target_obs_version=requested_version,
        use_physics_skip=(
            True if bool(getattr(args, "use_physics_skip", False)) else None
        ),
        physics_skip_dim=(
            int(getattr(args, "physics_skip_dim", PHYSICS_SUMMARY_DIM) or PHYSICS_SUMMARY_DIM)
            if bool(getattr(args, "use_physics_skip", False))
            else None
        ),
        physics_summary_version=want_ps_version,
        allow_physics_summary_v1_to_v2_warmstart=allow_ps_upgrade,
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
        allow_v9_to_v10_warmstart=allow_v9_to_v10,
        allow_v9_to_v11_warmstart=allow_v9_to_v11,
        allow_v10_to_v11_warmstart=allow_v10_to_v11,
    )
    cfg["deck"] = str(getattr(args, "deck", "b_red") or "b_red")
    cfg["back"] = getattr(args, "back", None)
    cfg["use_physics_skip"] = bool(getattr(model, "use_physics_skip", False))
    cfg["physics_skip_dim"] = int(getattr(model, "physics_skip_dim", 0) or 0)
    cfg["physics_summary_version"] = int(
        getattr(model, "physics_summary_version", want_ps_version)
    )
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
    reset_meta = apply_head_reset_flags(model, args)
    reset_meta = record_trainer_reset_metadata(cfg, online_state, reset_meta)
    freeze_policy_encoder_requested = bool(reset_meta["freeze_policy_encoder"])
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
    deck_mixture = parse_deck_mixture(getattr(args, "deck_mixture", None))
    fdr_weighted_selection = bool(getattr(args, "fdr_weighted_selection", False))

    if freeze_policy_encoder_requested:
        frozen_policy_trainable = set_policy_encoder_frozen(model)
        print(
            f"[freeze-policy-encoder] trainable_params={len(frozen_policy_trainable)} "
            f"allowed_prefixes={list(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)}",
            flush=True,
        )
    else:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith(CRITIC_HEAD_PREFIXES))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=3e-4,
        weight_decay=0.0,
        fused=_adamw_fused_enabled(device, trainable),
    )
    resume_cycle_base = 0
    if bool(getattr(args, "resume_partial", False)) and Path(args.checkpoint).exists():
        resume_meta = load_training_resume_state(args.checkpoint)
        if resume_meta.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(resume_meta["optimizer_state_dict"])
                print(
                    "[resume-partial] restored optimizer_state_dict (critic)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[resume-partial] optimizer_state_dict ignored: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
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
        deck_mixture=deck_mixture,
        fdr_weighted_selection=fdr_weighted_selection,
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
            defer_gae=True,
        )
        advantages, returns = finalize_rollout_gae_public(
            buffer,
            rollout_info,
            model=model,
            args=args,
            value_std=float(value_std),
            value_std_state=None,
            rollout_state=rollout_state,
            device=device,
            batch_size=int(getattr(args, "eval_batch_size", 4096) or 4096),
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

        prev_critic_warmup_done = _resolve_critic_warmup_updates_done(
            prev_online_state=online_state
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
            **reset_meta,
        }
        if prev_critic_warmup_done > 0:
            online_state["critic_warmup_updates_done"] = prev_critic_warmup_done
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
        "reset_critic_head": bool(reset_meta["reset_critic_head"]),
        "reset_calibration_heads": bool(reset_meta["reset_calibration_heads"]),
        "freeze_policy_encoder": bool(reset_meta["freeze_policy_encoder"]),
        "critic_heads_reset": list(reset_meta["critic_heads_reset"]),
        "calibration_heads_reset": list(reset_meta["calibration_heads_reset"]),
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
    obs_version: str = DEFAULT_OBS_VERSION,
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
    physics_summary_version: int = PHYSICS_SUMMARY_VERSION_LEGACY,
    separate_physics_skip_heads: bool = False,
    use_nonlinear_physics_skip: bool = False,
    use_context_conditioned_physics_skip: bool = False,
    use_aux_survival_head: bool = False,
    use_p_win_head: bool = False,
    p_win_trunk_grad_scale: float = 1.0,
    use_mean_pool_readout_skip: bool = False,
    use_l2_readout_skip: bool = False,
    use_phase_readout_adapter: bool = False,
    use_dual_privileged_critic: bool = False,
    use_v41_new_feature_adapter: bool = False,
    v41_new_feature_init_std: float = V41_DEFAULT_NEW_FEATURE_INIT_STD,
    use_v41_cls_readout: bool = False,
    v41_cls_readout_init_std: float = V41_DEFAULT_CLS_READOUT_INIT_STD,
    v42_readout_mode: str = V42_DEFAULT_READOUT_MODE,
    v42_readout_gate_init: float = V42_DEFAULT_READOUT_GATE_INIT,
    use_v42_decoupled_readout: bool = False,
    use_v42_layer_fused_pma: bool = False,
    v42_pma_pol_queries: int = 4,
    v42_pma_val_queries: int = 4,
    v43_val_l3_grad_scale: float = 1.0,
    use_v43_phase_routed_pma: bool = False,
    use_v43_combat_macro_gate: bool = False,
    use_deck_stake_film: bool = False,
    checkpoint_schema_version: int = 1,
) -> dict[str, Any]:
    """Canonical fresh-init config for the current entity-token layout."""
    layout = obs_layout_for_version(obs_version)
    version = layout.version
    is_v8 = version != OBS_VERSION_V7
    saved_version = OBS_VERSION if version == OBS_VERSION_V7 else version
    group_dims = layout.group_dims
    global_dim = layout.global_token_dim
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
        "physics_summary_version": int(physics_summary_version),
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
        "use_phase_readout_adapter": bool(use_phase_readout_adapter),
        "use_dual_privileged_critic": bool(use_dual_privileged_critic),
        "use_v41_new_feature_adapter": bool(use_v41_new_feature_adapter),
        "v41_new_feature_init_std": float(v41_new_feature_init_std),
        "use_v41_cls_readout": bool(use_v41_cls_readout),
        "v41_cls_readout_init_std": float(v41_cls_readout_init_std),
        "v42_readout_mode": normalize_v42_readout_mode(v42_readout_mode),
        "v42_readout_gate_init": float(v42_readout_gate_init),
        "use_v42_decoupled_readout": bool(use_v42_decoupled_readout),
        "use_v42_layer_fused_pma": bool(use_v42_layer_fused_pma),
        "v42_pma_pol_queries": int(v42_pma_pol_queries),
        "v42_pma_val_queries": int(v42_pma_val_queries),
        "v43_val_l3_grad_scale": float(v43_val_l3_grad_scale),
        "use_v43_phase_routed_pma": bool(use_v43_phase_routed_pma),
        "use_v43_combat_macro_gate": bool(use_v43_combat_macro_gate),
        "use_deck_stake_film": bool(use_deck_stake_film),
        "checkpoint_schema_version": int(checkpoint_schema_version),
    }


def init_fresh_token_model(
    *,
    device: torch.device,
    enable_subset_scorer: bool = False,
    use_privileged_critic: bool = False,
    num_layers: int = 4,
    d_model: int = 256,
    nhead: int = 4,
    dim_feedforward: int = 1024,
    checkpoint_schema_version: int = 1,
    obs_version: str = DEFAULT_OBS_VERSION,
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
    physics_summary_version: int = PHYSICS_SUMMARY_VERSION_LEGACY,
    separate_physics_skip_heads: bool = False,
    use_nonlinear_physics_skip: bool = False,
    use_context_conditioned_physics_skip: bool = False,
    use_aux_survival_head: bool = False,
    use_p_win_head: bool = False,
    p_win_trunk_grad_scale: float = 1.0,
    use_mean_pool_readout_skip: bool = False,
    use_l2_readout_skip: bool = False,
    use_phase_readout_adapter: bool = False,
    use_dual_privileged_critic: bool = False,
    use_v41_new_feature_adapter: bool = False,
    v41_new_feature_init_std: float = V41_DEFAULT_NEW_FEATURE_INIT_STD,
    use_v41_cls_readout: bool = False,
    v41_cls_readout_init_std: float = V41_DEFAULT_CLS_READOUT_INIT_STD,
    v42_readout_mode: str = V42_DEFAULT_READOUT_MODE,
    v42_readout_gate_init: float = V42_DEFAULT_READOUT_GATE_INIT,
    use_v42_decoupled_readout: bool = False,
    use_v42_layer_fused_pma: bool = False,
    v42_pma_pol_queries: int = 4,
    v42_pma_val_queries: int = 4,
    v43_val_l3_grad_scale: float = 1.0,
    use_v43_phase_routed_pma: bool = False,
    use_v43_combat_macro_gate: bool = False,
    use_deck_stake_film: bool = False,
) -> tuple[BalatroEntityTokenTransformer, dict[str, Any], dict[str, Any], float, float, dict[str, Any]]:
    """Create a fresh random-init 4L entity-token model (no teacher checkpoint)."""
    if str(policy_head_mode) == "pointer_v1":
        enable_subset_scorer = True
    cfg = fresh_token_config(
        num_layers=num_layers,
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=dim_feedforward,
        checkpoint_schema_version=checkpoint_schema_version,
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
        physics_summary_version=physics_summary_version,
        separate_physics_skip_heads=separate_physics_skip_heads,
        use_nonlinear_physics_skip=use_nonlinear_physics_skip,
        use_context_conditioned_physics_skip=use_context_conditioned_physics_skip,
        use_aux_survival_head=use_aux_survival_head,
        use_p_win_head=use_p_win_head,
        p_win_trunk_grad_scale=p_win_trunk_grad_scale,
        use_mean_pool_readout_skip=use_mean_pool_readout_skip,
        use_l2_readout_skip=use_l2_readout_skip,
        use_phase_readout_adapter=use_phase_readout_adapter,
        use_dual_privileged_critic=use_dual_privileged_critic,
        use_v41_new_feature_adapter=use_v41_new_feature_adapter,
        v41_new_feature_init_std=v41_new_feature_init_std,
        use_v41_cls_readout=use_v41_cls_readout,
        v41_cls_readout_init_std=v41_cls_readout_init_std,
        v42_readout_mode=v42_readout_mode,
        v42_readout_gate_init=v42_readout_gate_init,
        use_v42_decoupled_readout=use_v42_decoupled_readout,
        use_v42_layer_fused_pma=use_v42_layer_fused_pma,
        v42_pma_pol_queries=v42_pma_pol_queries,
        v42_pma_val_queries=v42_pma_val_queries,
        v43_val_l3_grad_scale=v43_val_l3_grad_scale,
        use_v43_phase_routed_pma=use_v43_phase_routed_pma,
        use_v43_combat_macro_gate=use_v43_combat_macro_gate,
        use_deck_stake_film=use_deck_stake_film,
    )
    kwargs = model_kwargs_from_config(cfg, dropout=0.0)
    model = BalatroEntityTokenTransformer(**kwargs)
    model.to(device)
    model.eval()
    stats: dict[str, Any] = {"init": "fresh_random"}
    return model, cfg, stats, 0.0, 1.0, {}


def resolve_input_checkpoint(args: argparse.Namespace) -> Path | None:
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
    kwargs["physics_summary_version"] = int(
        getattr(
            model,
            "physics_summary_version",
            PHYSICS_SUMMARY_VERSION_LEGACY,
        )
    )
    kwargs["use_dual_privileged_critic"] = bool(
        getattr(model, "use_dual_privileged_critic", False)
    )
    kwargs["use_v41_cls_readout"] = bool(
        getattr(model, "use_v41_cls_readout", False)
    )
    kwargs["v41_cls_readout_init_std"] = float(
        getattr(model, "v41_cls_readout_init_std", V41_DEFAULT_CLS_READOUT_INIT_STD)
    )
    kwargs["use_v41_new_feature_adapter"] = bool(
        getattr(model, "use_v41_new_feature_adapter", False)
    )
    kwargs["v41_new_feature_init_std"] = float(
        getattr(model, "v41_new_feature_init_std", V41_DEFAULT_NEW_FEATURE_INIT_STD)
    )
    kwargs["use_v42_decoupled_readout"] = bool(
        getattr(model, "use_v42_decoupled_readout", False)
    )
    kwargs["use_v42_layer_fused_pma"] = bool(
        getattr(model, "use_v42_layer_fused_pma", False)
    )
    kwargs["v42_pma_pol_queries"] = int(
        getattr(model, "v42_pma_pol_queries", 4)
    )
    kwargs["v42_pma_val_queries"] = int(
        getattr(model, "v42_pma_val_queries", 4)
    )
    kwargs["v43_val_l3_grad_scale"] = float(
        getattr(model, "v43_val_l3_grad_scale", 1.0)
    )
    kwargs["use_v43_phase_routed_pma"] = bool(
        getattr(model, "use_v43_phase_routed_pma", False)
    )
    kwargs["use_v43_combat_macro_gate"] = bool(
        getattr(model, "use_v43_combat_macro_gate", False)
    )
    kwargs["use_deck_stake_film"] = bool(
        getattr(model, "use_deck_stake_film", False)
    )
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


DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES = 2
ASYNC_PREFETCH_MODES = ("lag0", "lag1")
DEFAULT_ASYNC_PREFETCH_MODE = "lag0"


def validate_async_prefetch_args(args: Any) -> str:
    """Fail-fast validation for async-ring prefetch mode and lag guard config."""
    mode = str(
        getattr(args, "async_prefetch_mode", DEFAULT_ASYNC_PREFETCH_MODE)
        or DEFAULT_ASYNC_PREFETCH_MODE
    )
    if mode not in ASYNC_PREFETCH_MODES:
        raise ValueError(
            "--async-prefetch-mode must be one of "
            f"{list(ASYNC_PREFETCH_MODES)}, got {mode!r}"
        )
    max_lag = int(
        getattr(
            args,
            "async_max_policy_lag_cycles",
            DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES,
        )
    )
    if max_lag < 0:
        raise ValueError(
            f"--async-max-policy-lag-cycles must be >= 0, got {max_lag}"
        )
    if mode == "lag1":
        if not bool(getattr(args, "async_ring_buffer", False)):
            raise ValueError(
                "--async-prefetch-mode lag1 requires --async-ring-buffer"
            )
        if max_lag < 1:
            raise ValueError(
                "--async-prefetch-mode lag1 requires "
                f"--async-max-policy-lag-cycles >= 1, got {max_lag} "
                "(lag1 prefetches with the currently published generation while "
                "the learner publishes the next generation, so steady-state true "
                "policy_lag_cycles == 1)"
            )
    return mode


def compute_async_lag1_overlap_saved_s(
    *,
    prefetch_send_t: float,
    update_start_t: float,
    update_end_t: float,
    collect_elapsed_s: float,
    receive_t: float | None = None,
) -> float:
    """Estimate actual overlap (seconds) between lag1 collection and update/publish.

    Formula (monotonic timestamps on the learner plus the producer-reported
    ``collect_elapsed_s`` duration of ``collect_rollout_native``):

        update_s = max(0, update_end_t - update_start_t)
        collect_s = clamp(collect_elapsed_s, 0, receive_t - prefetch_send_t)
        overlap = max(0, min(update_end_t, prefetch_send_t + collect_s)
                         - max(update_start_t, prefetch_send_t))
        overlap_saved_s = min(overlap, update_s, collect_s)

    The collection interval is anchored at the prefetch send timestamp (the
    producer starts collecting only after receiving the command and applying/
    confirming weights, so this is a tight upper bound capped by both the
    update/publish duration and the reported collection duration). lag0 never
    overlaps update/publish because prefetch is sent after publish completes, so
    lag0 always records exactly 0.0.
    """
    send_t = float(prefetch_send_t)
    update_start = float(update_start_t)
    update_end = float(update_end_t)
    update_s = max(0.0, update_end - update_start)
    collect_s = max(0.0, float(collect_elapsed_s))
    if receive_t is not None:
        collect_s = min(collect_s, max(0.0, float(receive_t) - send_t))
    if update_s <= 0.0 or collect_s <= 0.0:
        return 0.0
    overlap = max(
        0.0,
        min(update_end, send_t + collect_s) - max(update_start, send_t),
    )
    return max(0.0, min(overlap, update_s, collect_s))


def compute_policy_lag_cycles(
    behavior_weight_generation: int, latest_published_generation: int
) -> int:
    """Return true learner weight-generation lag of a rollout's behavior policy.

    Weight generations increment by exactly one per completed learner PPO update
    (``write_state_dict_to_shared`` publish), so
    ``max(0, latest_published_generation - behavior_weight_generation)`` equals the
    number of policy updates between the weights used for collection and the latest
    weights published by the learner when the rollout is consumed.
    """
    behavior = int(behavior_weight_generation)
    latest = int(latest_published_generation)
    if behavior <= 0 or latest <= 0:
        raise ValueError(
            "weight generations must be positive integers: "
            f"behavior={behavior} latest={latest}"
        )
    return max(0, latest - behavior)


def enforce_async_policy_lag_bound(
    *,
    behavior_weight_generation: int,
    latest_published_generation: int,
    max_policy_lag_cycles: int,
    cycle: int,
) -> int:
    """Validate true async policy lag against the configured freshness bound.

    Returns the computed lag. Raises ``RuntimeError`` with actionable diagnostics when
    the rollout is staler than ``max_policy_lag_cycles`` so stale data can never be
    silently consumed or hang the ring producer.
    """
    max_lag = int(max_policy_lag_cycles)
    if max_lag < 0:
        raise ValueError(
            f"--async-max-policy-lag-cycles must be >= 0, got {max_lag}"
        )
    lag = compute_policy_lag_cycles(
        behavior_weight_generation, latest_published_generation
    )
    if lag > max_lag:
        raise RuntimeError(
            "async ring policy staleness guard triggered: "
            f"cycle={int(cycle)} "
            f"behavior_weight_generation={int(behavior_weight_generation)} "
            f"latest_published_generation={int(latest_published_generation)} "
            f"policy_lag_cycles={lag} > max_policy_lag_cycles={max_lag}; "
            "refusing stale rollout (increase --async-max-policy-lag-cycles or "
            "investigate shared-weight generation sync)"
        )
    return lag


def consume_async_weights_applied_ack(
    session: Any,
    *,
    expected_generation: int,
    timeout_s: float = 120.0,
) -> int:
    """Consume/verify a lag1 producer ``weights_applied`` ack message.

    The producer sends this ack only when ``ack_weights_applied`` is enabled
    (lag1) and always sends it after verifying/applying the requested shared
    weight generation and BEFORE starting rollout collection. Consuming it for
    both the initial prime collect and every later prefetch guarantees the
    learner never overwrites shared weights with N+1 while the producer is still
    reading generation N.
    """
    ack_msg = recv_async_message(
        session, expected_type="weights_applied", timeout_s=float(timeout_s)
    )
    ack_generation = int(ack_msg[1])
    if ack_generation != int(expected_generation):
        raise RuntimeError(
            "async producer weight-apply ack generation mismatch: "
            f"expected {int(expected_generation)}, got {ack_generation}"
        )
    return ack_generation


def publish_weights_and_prefetch_async(
    *,
    storage: Any,
    weight_layout: dict[str, Any],
    state_dict: dict[str, Any],
    latest_published_generation: int,
    session: Any | None = None,
    next_cycle: int | None = None,
    prefetch_slot_idx: int | None = None,
    next_cycle_seed: int | None = None,
) -> tuple[int, dict[str, Any] | None, dict[str, str], str | None, int | None]:
    """Publish updated weights, then prefetch the next rollout on the opposite slot.

    Ordering contract: call this only AFTER the learner PPO update finishes. Shared
    weights are written and their generation header increments to ``N + 1`` BEFORE the
    ``collect`` command is sent with generation ``N + 1``, so the producer always
    collects cycle ``t + 1`` with the freshly published weights. When ``next_cycle`` is
    ``None`` (final cycle) only the weight publish occurs.
    """
    new_generation = int(latest_published_generation) + 1
    cpu_sd = write_state_dict_to_shared(
        storage.weights,
        weight_layout,
        state_dict,
        generation=new_generation,
        return_cpu_dict=True,
    )
    prefetch_slot: str | None = None
    prefetch_generation: int | None = None
    if next_cycle is not None:
        if session is None or prefetch_slot_idx is None or next_cycle_seed is None:
            raise ValueError(
                "prefetch requires session, prefetch_slot_idx, and next_cycle_seed"
            )
        if int(prefetch_slot_idx) not in (0, 1):
            raise ValueError(f"invalid prefetch slot index {prefetch_slot_idx}")
        prefetch_slot = "A" if int(prefetch_slot_idx) == 0 else "B"
        prefetch_generation = int(new_generation)
        session.conn.send(
            (
                "collect",
                int(next_cycle),
                int(prefetch_slot_idx),
                int(prefetch_generation),
                int(next_cycle_seed),
            )
        )
    hashes = model_weight_hashes_from_shared(
        storage.weights,
        weight_layout,
        key_order=list(state_dict.keys()),
    )
    return (
        new_generation,
        cpu_sd,
        hashes,
        prefetch_slot,
        prefetch_generation,
    )


def run_ppo(
    args: argparse.Namespace,
    *,
    device: torch.device,
    reward_cfg: dict[str, float],
    ppo_cfg: dict[str, Any],
) -> None:
    requested_version = normalize_obs_version(getattr(args, "obs_version", DEFAULT_OBS_VERSION))
    base_weight_decay = validate_weight_decay_arg(args)
    l2_init_coef = validate_l2_init_coef_arg(args)
    readout_cov_coef = validate_readout_cov_coef_arg(args)
    if readout_cov_coef > 0.0:
        print(f"[readout-cov] coef={readout_cov_coef:g}", flush=True)
    macro_gate_lr_mult = validate_macro_gate_lr_mult_arg(args)
    query_readout_cov_coef = validate_query_readout_cov_coef_arg(args)
    print(f"[w10] gate_mult={macro_gate_lr_mult:g} qcov={query_readout_cov_coef:g}", flush=True)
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
    validate_wth_cli_args(args)
    async_prefetch_mode = validate_async_prefetch_args(args)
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
    print(
        f"[config] reward_mode={reward_mode} shop_ent_mult={shop_ent_mult:.6g} "
        f"combat_ent_mult={combat_ent_mult:.6g} "
        f"subset_ent_coef={float(getattr(args, 'subset_ent_coef', 0.0)):.6g} "
        f"policy_head_mode={requested_head_mode} "
        f"enable_subset_scorer={bool(getattr(args, 'enable_subset_scorer', False))} "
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
    want_phase_readout_adapter = bool(
        getattr(args, "use_phase_readout_adapter", False)
    )
    want_v41_cls_readout = bool(getattr(args, "use_v41_cls_readout", False))
    want_v41_cls_readout_init_std = getattr(args, "v41_cls_readout_init_std", None)
    want_v41_new_feat_adapter = bool(
        getattr(args, "use_v41_new_feature_adapter", False)
    )
    want_v41_new_feat_init_std = getattr(args, "v41_new_feature_init_std", None)
    raw_v42_readout_mode = getattr(args, "v42_readout_mode", None)
    want_v42_readout_mode = (
        normalize_v42_readout_mode(raw_v42_readout_mode)
        if raw_v42_readout_mode is not None
        else None
    )
    raw_v42_gate_init = getattr(args, "v42_readout_gate_init", None)
    want_v42_gate_init = (
        float(raw_v42_gate_init) if raw_v42_gate_init is not None else None
    )
    want_v42_decoupled = bool(getattr(args, "v42_decoupled_readout", False))
    want_v42_layer_fused_pma = bool(getattr(args, "use_v42_layer_fused_pma", False))
    want_v42_pma_pol_queries = int(getattr(args, "v42_pma_pol_queries", 4) or 4)
    want_v42_pma_val_queries = int(getattr(args, "v42_pma_val_queries", 4) or 4)
    raw_v43_val_l3_scale = getattr(args, "v43_val_l3_grad_scale", None)
    want_v43_val_l3_scale = (
        float(raw_v43_val_l3_scale) if raw_v43_val_l3_scale is not None else 1.0
    )
    want_v43_phase_routed_pma = bool(
        getattr(args, "use_v43_phase_routed_pma", False)
    )
    want_v43_combat_macro_gate = bool(
        getattr(args, "use_v43_combat_macro_gate", False)
    )
    want_deck_stake_film = bool(getattr(args, "use_deck_stake_film", False))
    raw_p_win_lr_mult = getattr(args, "p_win_lr_mult", None)
    p_win_lr_mult = 1.0 if raw_p_win_lr_mult is None else float(raw_p_win_lr_mult)
    raw_skip_lr_mult = getattr(args, "skip_lr_mult", None)
    skip_lr_mult = 1.0 if raw_skip_lr_mult is None else float(raw_skip_lr_mult)
    raw_v41_adapter_lr_mult = getattr(args, "v41_adapter_lr_mult", None)
    v41_adapter_lr_mult = (
        1.0 if raw_v41_adapter_lr_mult is None else float(raw_v41_adapter_lr_mult)
    )
    v42_gate_lr = validate_v42_gate_lr_arg(args)
    raw_v42_backbone_lr_mult = getattr(args, "v42_backbone_lr_mult", 1.0)
    v42_backbone_lr_mult = _validate_lr_mult(
        1.0 if raw_v42_backbone_lr_mult is None else raw_v42_backbone_lr_mult,
        "--v42-backbone-lr-mult",
        allow_zero=True,
    )
    raw_v42_head_lr_mult = getattr(args, "v42_head_lr_mult", 1.0)
    v42_head_lr_mult = _validate_lr_mult(
        1.0 if raw_v42_head_lr_mult is None else raw_v42_head_lr_mult,
        "--v42-head-lr-mult",
        allow_zero=False,
    )
    skip_weight_decay_arg = getattr(args, "skip_weight_decay", None)
    want_separate_skip = bool(
        want_physics_skip
        and (abs(skip_lr_mult - 1.0) > 1e-12 or skip_weight_decay_arg is not None)
    )
    want_dual_priv = bool(getattr(args, "use_dual_privileged_critic", False))
    raw_ps_version = getattr(args, "physics_summary_version", None)
    want_ps_version = (
        int(raw_ps_version)
        if raw_ps_version is not None
        else PHYSICS_SUMMARY_VERSION_LEGACY
    )
    allow_ps_upgrade = bool(
        getattr(args, "allow_physics_summary_v1_to_v2_warmstart", False)
    )
    warm_info: dict[str, int] = {"modified_weights": 0, "protected_weights": 0, "skipped_weights": 0}
    if want_physics_skip or want_dual_priv:
        want_split_heads = True
    if input_checkpoint is None:
        fresh_num_layers = int(getattr(args, "num_layers", 4) or 4)
        fresh_d_model = int(getattr(args, "d_model", 256) or 256)
        fresh_nhead = int(getattr(args, "nhead", 4) or 4)
        fresh_dim_ff = int(getattr(args, "dim_feedforward", 1024) or 1024)
        fresh_schema_version = int(getattr(args, "checkpoint_schema_version", 1) or 1)
        model, cfg, stats, value_mean, value_std, online_state = init_fresh_token_model(
            device=device,
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False)),
            use_privileged_critic=bool(getattr(args, "use_privileged_critic", False)),
            num_layers=fresh_num_layers,
            d_model=fresh_d_model,
            nhead=fresh_nhead,
            dim_feedforward=fresh_dim_ff,
            checkpoint_schema_version=fresh_schema_version,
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
            physics_summary_version=want_ps_version,
            separate_physics_skip_heads=want_separate_skip,
            use_nonlinear_physics_skip=want_nonlinear_skip,
            use_context_conditioned_physics_skip=want_ctx_cond_skip,
            use_aux_survival_head=want_aux_surv,
            use_p_win_head=want_p_win_head,
            p_win_trunk_grad_scale=want_p_win_grad_scale,
            use_mean_pool_readout_skip=want_mean_pool_skip,
            use_l2_readout_skip=want_l2_skip,
            use_phase_readout_adapter=want_phase_readout_adapter,
            use_v41_cls_readout=want_v41_cls_readout,
            **(
                {"v41_cls_readout_init_std": float(want_v41_cls_readout_init_std)}
                if want_v41_cls_readout_init_std is not None
                else {}
            ),
            use_v41_new_feature_adapter=want_v41_new_feat_adapter,
            **(
                {"v41_new_feature_init_std": float(want_v41_new_feat_init_std)}
                if want_v41_new_feat_init_std is not None
                else {}
            ),
            use_dual_privileged_critic=want_dual_priv,
            v42_readout_mode=(
                want_v42_readout_mode
                if want_v42_readout_mode is not None
                else V42_DEFAULT_READOUT_MODE
            ),
            v42_readout_gate_init=(
                want_v42_gate_init
                if want_v42_gate_init is not None
                else V42_DEFAULT_READOUT_GATE_INIT
            ),
            use_v42_decoupled_readout=want_v42_decoupled,
            use_v42_layer_fused_pma=want_v42_layer_fused_pma,
            v42_pma_pol_queries=want_v42_pma_pol_queries,
            v42_pma_val_queries=want_v42_pma_val_queries,
            v43_val_l3_grad_scale=want_v43_val_l3_scale,
            use_v43_phase_routed_pma=want_v43_phase_routed_pma,
            use_v43_combat_macro_gate=want_v43_combat_macro_gate,
            use_deck_stake_film=want_deck_stake_film,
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
        allow_v9_to_v10 = bool(getattr(args, "allow_v9_to_v10_warmstart", False))
        allow_v9_to_v11 = bool(getattr(args, "allow_v9_to_v11_warmstart", False))
        allow_v10_to_v11 = bool(getattr(args, "allow_v10_to_v11_warmstart", False))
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
            allow_v9_to_v10_warmstart=allow_v9_to_v10,
            allow_v9_to_v11_warmstart=allow_v9_to_v11,
            allow_v10_to_v11_warmstart=allow_v10_to_v11,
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
            physics_summary_version=(
                int(raw_ps_version) if raw_ps_version is not None else None
            ),
            allow_physics_summary_v1_to_v2_warmstart=allow_ps_upgrade,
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
            use_phase_readout_adapter=(
                True if want_phase_readout_adapter else None
            ),
            use_v41_cls_readout=(True if want_v41_cls_readout else None),
            v41_cls_readout_init_std=(
                float(want_v41_cls_readout_init_std)
                if want_v41_cls_readout_init_std is not None
                else None
            ),
            use_v41_new_feature_adapter=(
                True if want_v41_new_feat_adapter else None
            ),
            v41_new_feature_init_std=(
                float(want_v41_new_feat_init_std)
                if want_v41_new_feat_init_std is not None
                else None
            ),
            v42_readout_mode=want_v42_readout_mode,
            v42_readout_gate_init=want_v42_gate_init,
            use_v42_decoupled_readout=(True if want_v42_decoupled else None),
            use_v42_layer_fused_pma=(True if want_v42_layer_fused_pma else None),
            v42_pma_pol_queries=(
                want_v42_pma_pol_queries if want_v42_layer_fused_pma else None
            ),
            v42_pma_val_queries=(
                want_v42_pma_val_queries if want_v42_layer_fused_pma else None
            ),
            v43_val_l3_grad_scale=(
                want_v43_val_l3_scale
                if raw_v43_val_l3_scale is not None
                else None
            ),
            use_v43_phase_routed_pma=(
                True if want_v43_phase_routed_pma else None
            ),
            use_v43_combat_macro_gate=(
                True if want_v43_combat_macro_gate else None
            ),
            use_deck_stake_film=(True if want_deck_stake_film else None),
            reinit_v42_readout=bool(getattr(args, "reinit_v42_readout", False)),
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
            allow_v9_to_v10_warmstart=allow_v9_to_v10,
            allow_v9_to_v11_warmstart=allow_v9_to_v11,
            allow_v10_to_v11_warmstart=allow_v10_to_v11,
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
    cfg["physics_summary_version"] = int(
        getattr(model, "physics_summary_version", want_ps_version)
    )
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
    cfg["use_phase_readout_adapter"] = bool(
        getattr(model, "use_phase_readout_adapter", False)
    )
    cfg["use_v41_cls_readout"] = bool(
        getattr(model, "use_v41_cls_readout", False)
    )
    if want_v41_cls_readout_init_std is not None or bool(
        getattr(model, "use_v41_cls_readout", False)
    ):
        cfg["v41_cls_readout_init_std"] = float(
            getattr(model, "v41_cls_readout_init_std", 0.0)
        )
    cfg["use_v41_new_feature_adapter"] = bool(
        getattr(model, "use_v41_new_feature_adapter", False)
    )
    if want_v41_new_feat_init_std is not None or bool(
        getattr(model, "use_v41_new_feature_adapter", False)
    ):
        cfg["v41_new_feature_init_std"] = float(
            getattr(model, "v41_new_feature_init_std", 0.0)
        )
    cfg["v42_readout_mode"] = normalize_v42_readout_mode(
        getattr(model, "v42_readout_mode", V42_DEFAULT_READOUT_MODE)
    )
    cfg["v42_readout_gate_init"] = float(
        getattr(model, "v42_readout_gate_init", V42_DEFAULT_READOUT_GATE_INIT)
    )
    cfg["use_v42_decoupled_readout"] = bool(
        getattr(model, "use_v42_decoupled_readout", False)
    )
    cfg["use_v42_layer_fused_pma"] = bool(
        getattr(model, "use_v42_layer_fused_pma", False)
    )
    cfg["v42_pma_pol_queries"] = int(getattr(model, "v42_pma_pol_queries", 4))
    cfg["v42_pma_val_queries"] = int(getattr(model, "v42_pma_val_queries", 4))
    cfg["v43_val_l3_grad_scale"] = float(
        getattr(model, "v43_val_l3_grad_scale", 1.0)
    )
    cfg["use_v43_phase_routed_pma"] = bool(
        getattr(model, "use_v43_phase_routed_pma", False)
    )
    cfg["use_v43_combat_macro_gate"] = bool(
        getattr(model, "use_v43_combat_macro_gate", False)
    )
    cfg["use_deck_stake_film"] = bool(
        getattr(model, "use_deck_stake_film", False)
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
        _term_coef = float(
            getattr(args, "loss_terminal_score_coef", 0.0) or 0.0
        )
        _phys_lo, _phys_hi = physical_return_value_support(_term_coef)
        _support_ok = value_support_covers_physical_returns(
            model.critic_vmin, model.critic_vmax, _term_coef
        )
        if not _support_ok:
            print(
                f"[value-support] WARNING critic support "
                f"[{model.critic_vmin},{model.critic_vmax}] does not cover "
                f"physical return range [{_phys_lo:.6g},{_phys_hi:.6g}]; "
                "use metadata-safe --value-v-min transition + reprojection",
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
    reset_meta = apply_head_reset_flags(model, args)
    reset_meta = record_trainer_reset_metadata(cfg, online_state, reset_meta)
    freeze_policy_encoder_requested = bool(reset_meta["freeze_policy_encoder"])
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
    if freeze_policy_encoder_requested:
        frozen_policy_trainable = set_policy_encoder_frozen(model)
        print(
            f"[freeze-policy-encoder] trainable_params={len(frozen_policy_trainable)} "
            f"allowed_prefixes={list(FREEZE_POLICY_ENCODER_ALLOWED_PREFIXES)}",
            flush=True,
        )
    else:
        for p in model.parameters():
            p.requires_grad_(True)
    aux_econ_coef = float(getattr(args, "aux_econ_coef", 0.0) or 0.0)
    if aux_econ_coef > 0.0:
        attach_training_aux_econ_head(model, device)
        print(f"[aux-econ] coef={aux_econ_coef:g} head=d->64->3 training-only stripped", flush=True)
    run_foresight_coef, run_foresight_trunk_grad_scale = validate_run_foresight_args(args)
    run_foresight_head: RunForesightHead | None = None
    run_foresight_optimizer: torch.optim.Optimizer | None = None
    if run_foresight_coef > 0.0:
        run_foresight_head = RunForesightHead(
            d_model=int(getattr(model, "d_model", 256)),
            detach_input=(run_foresight_trunk_grad_scale == 0.0),
            trunk_grad_scale=run_foresight_trunk_grad_scale,
        ).to(device)
        run_foresight_optimizer = torch.optim.AdamW(
            run_foresight_head.parameters(), lr=3.0e-4
        )
        print(
            f"[run-foresight] coef={run_foresight_coef:g} "
            f"trunk_grad_scale={run_foresight_trunk_grad_scale:g} "
            "standalone_sidecar=True model_keys_added=0",
            flush=True,
        )
    optimizer = build_ppo_optimizer(
        model,
        lr=float(args.lr),
        device=device,
        skip_lr_mult=skip_lr_mult,
        macro_gate_lr_mult=macro_gate_lr_mult,
        skip_weight_decay=skip_weight_decay_arg,
        p_win_lr_mult=p_win_lr_mult,
        v41_adapter_lr_mult=v41_adapter_lr_mult,
        v42_backbone_lr_mult=v42_backbone_lr_mult,
        v42_head_lr_mult=v42_head_lr_mult,
        v42_gate_lr=v42_gate_lr,
        base_weight_decay=base_weight_decay,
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
    l2_init_params: dict[int, torch.Tensor] | None = None
    if l2_init_coef > 0.0:
        anchor_ckpt_raw = getattr(args, "l2_init_anchor_checkpoint", None)
        anchor_sd: dict[str, torch.Tensor] | None = None
        anchor_label = "self"
        if anchor_ckpt_raw not in (None, ""):
            anchor_sd = load_l2_init_anchor_state_dict(str(anchor_ckpt_raw))
            anchor_label = Path(str(anchor_ckpt_raw)).name
        l2_init_params = snapshot_l2_init_params(model, anchor_state_dict=anchor_sd)
        _mb_per_epoch = max(
            1, math.ceil(int(args.rollout_steps) / max(1, int(args.minibatch_size)))
        )
        _steps_per_seg = int(args.cycles) * int(args.n_epochs) * _mb_per_epoch
        _eff_shrink = compute_l2_init_effective_shrink(
            float(args.lr), l2_init_coef, _steps_per_seg
        )
        print(
            f"[l2-init] coef={l2_init_coef:g} anchor={anchor_label} "
            f"params={len(l2_init_params)} "
            f"base_lr={float(args.lr):.3e} steps_per_seg={_steps_per_seg} "
            f"effective_shrink_per_seg={_eff_shrink:.6f} ({_eff_shrink * 100.0:.3f}%)",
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
    if kl_anchor_checkpoint is not None and float(getattr(args, "kl_beta0", 0.0)) > 0.0:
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
    deck_mixture = parse_deck_mixture(getattr(args, "deck_mixture", None))
    fdr_weighted_selection = bool(getattr(args, "fdr_weighted_selection", False))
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
    raw_shop_ent_lr = getattr(args, "shop_ent_lr", None)
    shop_ent_lr = 0.25 if raw_shop_ent_lr is None else float(raw_shop_ent_lr)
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
    raw_sub_ent_lr = getattr(args, "sub_ent_lr", None)
    sub_ent_lr = 0.15 if raw_sub_ent_lr is None else float(raw_sub_ent_lr)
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
    ema_update_plan: dict[str, Any] | None = None
    ema_warmup_keys: set[str] = set()
    ema_warmup_step = int(online_state.get("ema_warmup_step", 0) or 0)
    weights_mutated_at_startup = bool(
        warm_info.get("modified_weights", 0) > 0
        or bool(getattr(args, "reinit_v42_readout", False))
        or bool(reset_meta.get("reset_critic_head", False))
        or bool(reset_meta.get("reset_calibration_heads", False))
    )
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
                and not weights_mutated_at_startup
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
        if ema_state_dict is not None:
            ema_update_plan = _build_ema_update_plan(
                ema_state_dict, model, warmup_keys=ema_warmup_keys
            )
    v42_sp_summary: dict[str, Any] | None = None
    v42_sp_last_meta: dict[str, Any] | None = (
        dict(online_state["v42_asymmetric_sp_last"])
        if isinstance(online_state, dict)
        and isinstance(online_state.get("v42_asymmetric_sp_last"), dict)
        else None
    )
    if bool(getattr(args, "v42_apply_asymmetric_sp", False)):
        v42_sp_summary = apply_asymmetric_shrink_perturb(
            model,
            optimizer=optimizer,
            ema_state_dict=ema_state_dict,
            l0_2_lambda=float(getattr(args, "v42_sp_l0_2_lambda", 1.0)),
            l3_val_lambda=float(getattr(args, "v42_sp_l3_val_lambda", 0.75)),
            pol_lambda=float(getattr(args, "v42_sp_pol_lambda", 0.95)),
            seed=int(getattr(args, "v42_sp_seed", 0)),
        )
        if v42_sp_summary["triggered"]:
            v42_sp_last_meta = dict(v42_sp_summary)
            online_state["v42_asymmetric_sp_last"] = v42_sp_last_meta
            critic_warmup_min = int(v42_sp_summary["critic_warmup_min_updates"])
            if critic_warmup_min > 0:
                critic_warmup_total = max(int(critic_warmup_total), critic_warmup_min)
                online_state["critic_warmup_updates_done"] = 0
                critic_warmup_done = 0
                critic_warmup_remaining = int(critic_warmup_total)
            if ema_state_dict is not None:
                ema_update_plan = _build_ema_update_plan(
                    ema_state_dict, model, warmup_keys=ema_warmup_keys
                )
            print(
                f"[v42-asymmetric-sp] triggered=True "
                f"applied={v42_sp_summary['applied_count']} "
                f"blacklist={v42_sp_summary['blacklist_count']} "
                f"adam_reset={v42_sp_summary['adam_reset_count']} "
                f"ema_synced={v42_sp_summary['ema_synced']} "
                f"critic_warmup_total={critic_warmup_total} "
                f"lambdas=(l0_2={v42_sp_summary['tiers']['l0_2']['lambda']},"
                f"l3_val={v42_sp_summary['tiers']['l3_val']['lambda']},"
                f"pol={v42_sp_summary['tiers']['pol']['lambda']})",
                flush=True,
            )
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
    prev_truncation_snapshot = token_truncation_snapshot(
        {"counts": {}, "total": 0}
    )
    truncation_delta_total_sum = 0
    truncation_delta_counts_sum: dict[str, int] = {}
    truncation_cycles_with_events = 0
    truncation_warning_count = 0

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
        if ema_state_dict is not None:
            ema_state_dict = {
                k: v.detach().to(device=device).clone()
                for k, v in model.state_dict().items()
            }
            ema_update_plan = _build_ema_update_plan(
                ema_state_dict, model, warmup_keys=ema_warmup_keys
            )

    async_requested = bool(getattr(args, "async_ring_buffer", False))
    async_max_policy_lag_cycles = int(
        getattr(
            args,
            "async_max_policy_lag_cycles",
            DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES,
        )
    )
    if async_max_policy_lag_cycles < 0:
        raise ValueError(
            "--async-max-policy-lag-cycles must be >= 0, "
            f"got {async_max_policy_lag_cycles}"
        )
    async_fallback_reason: str | None = None
    if async_requested:
        if teacher_policy is not None:
            async_fallback_reason = "teacher_policy_enabled"
    async_active = bool(async_requested and async_fallback_reason is None)
    pipeline_requested = bool(getattr(args, "pipelined_rollout", False))
    pipeline_fallback_reason: str | None = None
    if pipeline_requested:
        if async_active:
            pipeline_fallback_reason = "async_ring_buffer_active"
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
            deck_mixture=deck_mixture,
            fdr_weighted_selection=fdr_weighted_selection,
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False)),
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
    runtime_cfg["reset_critic_head"] = bool(reset_meta["reset_critic_head"])
    runtime_cfg["reset_calibration_heads"] = bool(
        reset_meta["reset_calibration_heads"]
    )
    runtime_cfg["freeze_policy_encoder"] = bool(reset_meta["freeze_policy_encoder"])
    runtime_cfg["critic_heads_reset"] = list(reset_meta["critic_heads_reset"])
    runtime_cfg["calibration_heads_reset"] = list(
        reset_meta["calibration_heads_reset"]
    )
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
    runtime_cfg["async_policy_lag_cycles"] = 0
    runtime_cfg["async_max_policy_lag_cycles"] = (
        int(async_max_policy_lag_cycles) if async_active else None
    )
    runtime_cfg["async_prefetch_mode_requested"] = async_prefetch_mode
    runtime_cfg["async_prefetch_mode"] = (
        async_prefetch_mode if async_active else None
    )
    public_value_baseline_active = bool(_public_value_baseline_enabled(model, args))
    public_baseline_source_requested = validate_public_baseline_source_args(args)
    collector_capture_value_pub = bool(
        public_value_baseline_active
        and public_baseline_source_requested == "collector"
    )
    runtime_cfg["public_value_baseline"] = bool(public_value_baseline_active)
    runtime_cfg["public_baseline_source_requested"] = public_baseline_source_requested
    runtime_cfg["collector_capture_value_pub"] = bool(collector_capture_value_pub)
    runtime_cfg["async_public_value_bootstrap"] = (
        bool(public_value_baseline_active) if async_active else None
    )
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
        f"learner_device={device.type} "
        f"prefetch_mode={async_prefetch_mode if async_active else None} "
        f"max_policy_lag_cycles={async_max_policy_lag_cycles if async_active else None}",
        flush=True,
    )

    resource_monitor = ResourceMonitor(device=device)
    tb_logger = LightweightTBLogger(getattr(args, "tb_log_dir", None))
    resource_guard_mode = str(
        getattr(args, "resource_guard_mode", "off") or "off"
    ).lower()
    resource_guard_max_ram_pct = float(
        getattr(args, "resource_guard_max_ram_pct", 85.0)
    )
    resource_guard_max_swap_delta_gb = float(
        getattr(args, "resource_guard_max_swap_delta_gb", 2.0)
    )
    resource_guard_stopped = False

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
            optimize_order=bool(getattr(args, "optimize_order", False)),
            value_std_state=value_std_state_snapshot,
            defer_gae=True,
            capture_value_pub=bool(collector_capture_value_pub),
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

    def finalize_rollout_payload(payload: dict[str, Any]) -> None:
        buffer_p = payload["buffer"]
        info_p = payload["info"]
        adv_p, ret_p = finalize_rollout_gae_public(
            buffer_p,
            info_p,
            model=model,
            args=args,
            value_std=float(value_std),
            value_std_state=value_std_state,
            rollout_state=rollout_state,
            device=device,
            batch_size=int(getattr(args, "eval_batch_size", 4096) or 4096),
        )
        payload["advantages"] = adv_p
        payload["returns"] = ret_p
        adopt_rollout_value_scale(payload)

    pwin_head_present_run = getattr(model, "p_win_calib_head", None) is not None
    pwin_replay_active = bool(
        pwin_head_present_run
        and float(getattr(args, "p_win_coef", 0.0) or 0.0) > 0.0
        and int(getattr(args, "n_envs", 0) or 0) > 0
    )
    pwin_tracker: PwinEpisodeTracker | None = (
        PwinEpisodeTracker(int(args.n_envs)) if pwin_replay_active else None
    )
    pwin_replay_cache: PwinReplayCache | None = (
        PwinReplayCache(
            int(args.n_envs),
            max_pending_per_env=int(
                getattr(args, "pwin_replay_max_pending_per_env", 512) or 512
            ),
            max_replay_rows=int(
                getattr(args, "pwin_replay_max_rows", 4096) or 4096
            ),
        )
        if pwin_replay_active
        else None
    )

    # Async ring-buffer state (spawned producer + 3 POSIX shared-memory blocks).
    async_storage: RolloutRingStorage | None = None
    async_session: AsyncRingSession | None = None
    async_weight_layout: dict[str, Any] | None = None
    async_main_buffers: dict[str, TokenRolloutBuffer] = {}
    async_latest_generation = 1
    async_policy_lag_values: list[int] = []
    # Timestamp window of the previous cycle's lag1 prefetch/update-publish overlap.
    pending_lag1_prefetch: dict[str, Any] | None = None
    lag1_prefetch_info: dict[str, Any] | None = None
    async_cleanup: dict[str, Any] | None = None
    async_producer_pid: int | None = None
    last_steering_final: dict[str, Any] | None = None
    last_fdr_active = False
    # Cumulative FDR totals for this process/segment. Steering env episode
    # counters also restart at 0 on --resume-partial (only model/optimizer/RNG
    # state is restored), so fresh = cumulative episodes - cumulative FDR and
    # the per-cycle steering_line FDR fields stay mutually consistent.
    last_fdr_ep = 0
    last_fdr_wins = 0
    cum_fdr_episodes = 0
    cum_fdr_wins = 0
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
                "use_phase_readout_adapter": bool(
                    getattr(model, "use_phase_readout_adapter", False)
                ),
                "use_dual_privileged_critic": bool(
                    getattr(model, "use_dual_privileged_critic", False)
                ),
            }
            async_child_config = {
                "collector_script": str(Path(__file__).resolve()),
                "producer_device": str(async_producer_device),
                "producer_bf16": bool(getattr(args, "producer_bf16", True)),
                "profile_collector": bool(getattr(args, "profile_collector", False)),
                "public_value_bootstrap": bool(public_value_baseline_active),
                "capture_value_pub": bool(collector_capture_value_pub),
                "prefetch_mode": str(async_prefetch_mode),
                # lag1 requires a weights-applied ack from the producer before
                # the learner overwrites shared weights with the next generation.
                "ack_weights_applied": bool(async_prefetch_mode == "lag1"),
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
                "deck_mixture": deck_mixture,
                "fdr_weighted_selection": fdr_weighted_selection,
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
                    if async_prefetch_mode == "lag1":
                        # lag1: producer acks the prime collect's behavior
                        # generation before starting cycle-1 collection. Consume
                        # it now (generation-checked) so the first collected wait
                        # cannot desync on a pending weights_applied message.
                        consume_async_weights_applied_ack(
                            async_session,
                            expected_generation=int(async_latest_generation),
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

    ppg_enabled = bool(getattr(args, "enable_ppg_aux", False))
    ppg_n_pi = max(1, int(getattr(args, "ppg_n_pi", 8)))
    ppg_aux_epochs = max(1, int(getattr(args, "ppg_aux_epochs", 2)))
    ppg_beta_clone = float(getattr(args, "ppg_beta_clone", 1.0))
    ppg_samples_per_cycle = max(1, int(getattr(args, "ppg_samples_per_cycle", 4096)))
    ppg_aux_lr_mult = float(getattr(args, "ppg_aux_lr_mult", 0.5))
    ppg_buffer: list[dict[str, Any]] = []
    ppg_np_rng: np.random.Generator | None = (
        np.random.default_rng(int(args.seed) + 43_007) if ppg_enabled else None
    )
    ppg_torch_rng: torch.Generator | None = (
        torch.Generator().manual_seed(int(args.seed) + 43_011) if ppg_enabled else None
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
            set_update_trainable(
                model,
                critic_only=False,
                freeze_policy_encoder=freeze_policy_encoder_requested,
            )
            lr_factor = linear_lr_factor(
                progress, float(getattr(args, "lr_min_frac", 1.0))
            )
            warmup_mult = lr_warmup_factor(
                local_cycle, int(getattr(args, "lr_warmup_cycles", 0) or 0)
            )
            lr_now = float(args.lr) * lr_factor * warmup_mult
            for group in optimizer.param_groups:
                group["lr"] = lr_now * float(group.get("lr_mult", 1.0))
            print(
                f"[ppo] cycle={cycle_global + 1}/{total_cycles} progress={progress:.3f} "
                f"beta={beta:.5f} lr={lr_now:.3e} decay_started={schedule.decay_started} "
                f"prev_approx_kl={prev_approx} prev_ev={prev_ev}",
                flush=True,
            )

            if async_active:
                if async_session is None or async_storage is None:
                    raise RuntimeError("async ring session is not initialized")
                recv_wait_t0 = time.monotonic()
                collected_msg = recv_async_message(
                    async_session, expected_type="collected", timeout_s=900.0
                )
                recv_done_t = time.monotonic()
                learner_wait_s = max(0.0, float(recv_done_t - recv_wait_t0))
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
                if "_bootstrap_values" not in async_info:
                    raise RuntimeError(
                        "async producer payload missing deferred bootstrap values"
                    )
                if (
                    public_value_baseline_active
                    and "_bootstrap_values_public" not in async_info
                ):
                    raise RuntimeError(
                        "async producer payload missing public bootstrap values while "
                        "public value baseline is enabled (refusing V_priv/V_pub mixing)"
                    )
                # True policy lag: behavior weights vs learner's latest published
                # generation at rollout consumption (no hardcoded 0/1 assumption).
                policy_lag_cycles = enforce_async_policy_lag_bound(
                    behavior_weight_generation=weight_generation,
                    latest_published_generation=int(async_latest_generation),
                    max_policy_lag_cycles=int(async_max_policy_lag_cycles),
                    cycle=int(cycle_global) + 1,
                )
                async_policy_lag_values.append(int(policy_lag_cycles))
                # lag1 overlaps cycle t-1's learner update/publish with this
                # cycle's producer collection. Compute the truthful overlap from
                # monotonic timestamps + producer-reported collect_elapsed_s; lag0
                # prefetch is sent only after publish, so overlap is exactly 0.
                overlap_saved_s = 0.0
                if (
                    async_prefetch_mode == "lag1"
                    and pending_lag1_prefetch is not None
                ):
                    overlap_saved_s = compute_async_lag1_overlap_saved_s(
                        prefetch_send_t=float(pending_lag1_prefetch["send_t"]),
                        update_start_t=float(
                            pending_lag1_prefetch["update_start_t"]
                        ),
                        update_end_t=float(pending_lag1_prefetch["update_end_t"]),
                        collect_elapsed_s=float(
                            async_info.get("collect_elapsed_s", 0.0) or 0.0
                        ),
                        receive_t=float(recv_done_t),
                    )
                # Public V_pub tail bootstrap is computed by the producer under
                # the behavior generation. The learner row baseline source is
                # resolved during finalize_rollout_payload: collector reuse uses
                # the same behavior generation N (public offset 0 even at lag1);
                # learner-forward fallback preserves the legacy offset
                # policy_lag_cycles. Never mix V_priv into the public baseline.
                async_info["async_ring"] = {
                    "prefetch_mode": str(async_prefetch_mode),
                    "slot": slot_name,
                    "slot_index": int(slot_idx),
                    "behavior_weight_generation": int(weight_generation),
                    "latest_published_generation": int(async_latest_generation),
                    "post_update_weight_generation": None,
                    "policy_lag_cycles": int(policy_lag_cycles),
                    "max_allowed_policy_lag_cycles": int(
                        async_max_policy_lag_cycles
                    ),
                    "prefetch_slot": None,
                    "prefetch_weight_generation": None,
                    "overlap_saved_s": round(float(overlap_saved_s), 6),
                    "learner_wait_s": round(float(learner_wait_s), 6),
                    "public_bootstrap_behavior_weight_generation": None,
                    "public_baseline_learner_weight_generation": None,
                    "public_baseline_weight_generation": None,
                    "public_baseline_source": None,
                    "public_baseline_skipped_forward": False,
                    "public_bootstrap_lag_offset_cycles": None,
                }
                current_rollout = {
                    "buffer": buffer,
                    "advantages": np.zeros(0, dtype=np.float32),
                    "returns": np.zeros(0, dtype=np.float32),
                    "info": async_info,
                    "steering": async_steering,
                    "cycle_idx": int(got_cycle),
                    "pipeline_slot": f"async_{slot_name}",
                }
                lag1_prefetch_info = None
                if (
                    async_prefetch_mode == "lag1"
                    and local_cycle + 1 < int(effective_cycles)
                ):
                    # lag1 overlap ordering: launch cycle t+1 collection with the
                    # CURRENTLY published generation N BEFORE the learner PPO update
                    # (which later publishes N+1). The producer collects t+1 with
                    # gen N concurrently with finalize + update + publish; next
                    # cycle consumes behavior gen N against latest published N+1 ->
                    # true steady-state policy_lag_cycles == 1.
                    next_cycle_lag1 = int(cycle_global) + 1
                    opposite_slot_lag1 = 1 - int(slot_idx)
                    prefetch_seed_lag1 = int(args.seed) + 10_000 + next_cycle_lag1
                    prefetch_generation_lag1 = int(async_latest_generation)
                    prefetch_slot_lag1 = "A" if opposite_slot_lag1 == 0 else "B"
                    prefetch_send_t = time.monotonic()
                    async_session.conn.send(
                        (
                            "collect",
                            int(next_cycle_lag1),
                            int(opposite_slot_lag1),
                            int(prefetch_generation_lag1),
                            int(prefetch_seed_lag1),
                        )
                    )
                    lag1_prefetch_info = {
                        "send_t": prefetch_send_t,
                        "slot": prefetch_slot_lag1,
                        "slot_idx": int(opposite_slot_lag1),
                        "generation": int(prefetch_generation_lag1),
                    }
                    async_ring_info = async_info.get("async_ring")
                    if isinstance(async_ring_info, dict):
                        async_ring_info["prefetch_slot"] = prefetch_slot_lag1
                        async_ring_info["prefetch_weight_generation"] = int(
                            prefetch_generation_lag1
                        )
                pending_lag1_prefetch = None
                finalize_rollout_payload(current_rollout)
                async_ring_dict = async_info.get("async_ring")
                if isinstance(async_ring_dict, dict):
                    apply_async_public_baseline_telemetry(
                        async_ring_dict,
                        public_baseline_active=bool(public_value_baseline_active),
                        behavior_weight_generation=int(weight_generation),
                        latest_published_generation=int(async_latest_generation),
                        policy_lag_cycles=int(policy_lag_cycles),
                        rollout_info=async_info,
                    )
                pipeline_slot = f"async_{slot_name}"
                pipeline_policy_lag = int(policy_lag_cycles)
            elif pipeline_active:
                if pending_future is None or pending_slot is None:
                    raise RuntimeError("pipeline lost pending rollout future")
                current_rollout = pending_future.result()
                finalize_rollout_payload(current_rollout)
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
                finalize_rollout_payload(current_rollout)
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
            trunc_current = token_truncation_snapshot(
                rollout_info.get("token_truncation")
            )
            trunc_delta = token_truncation_delta(
                trunc_current, prev_truncation_snapshot
            )
            prev_truncation_snapshot = trunc_current
            trunc_warning = format_token_truncation_warning(
                trunc_delta,
                trunc_current,
                context=f"ppo cycle={cycle_global + 1}",
            )
            if trunc_warning:
                print(trunc_warning, flush=True)
                truncation_warning_count += 1
            if int(trunc_delta["total"]) > 0:
                truncation_cycles_with_events += 1
                truncation_delta_total_sum += int(trunc_delta["total"])
                for _tk, _tv in trunc_delta["counts"].items():
                    if int(_tv) > 0:
                        truncation_delta_counts_sum[str(_tk)] = (
                            truncation_delta_counts_sum.get(str(_tk), 0)
                            + int(_tv)
                        )
            cycle_token_truncation_telemetry = {
                "delta": trunc_delta,
                "cumulative": trunc_current,
                "delta_total": int(trunc_delta["total"]),
                "cumulative_total": int(trunc_current["total"]),
                "warning_emitted": trunc_warning is not None,
            }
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
                metrics_pre, _ = eval_pre_and_staleness(
                    model,
                    buffer,
                    returns,
                    value_std=value_std,
                    device=device,
                    args=args,
                    batch_size=int(args.eval_batch_size),
                    staged=staged_cycle,
                    has_teacher=has_teacher_cycle,
                    returns_t=returns_t_cycle,
                    old_log_probs_t=old_lp_t_cycle,
                    compute_staleness=False,
                )
            pre_p_win_probs_cycle = metrics_pre.pop("pre_p_win_probs", None)
            p_win_targets_override: torch.Tensor | None = None
            p_win_valid_override: torch.Tensor | None = None
            p_win_replay_batch: dict[str, Any] | None = None
            pwin_fdr_mask_requested = bool(
                getattr(args, "pwin_calib_mask_fdr_replay", False)
            )
            p_win_fdr_replay_mask_cycle: np.ndarray | None = None
            if pwin_fdr_mask_requested:
                _n_mask = int(buffer.size)
                p_win_fdr_replay_mask_cycle = (
                    derive_pwin_fdr_replay_mask_from_outcomes(
                        rollout_info.get("outcomes"),
                        np.asarray(buffer.dones[: _n_mask], dtype=bool),
                        int(getattr(args, "n_envs", 0) or 0),
                    )
                )
            if (
                pwin_replay_active
                and pwin_tracker is not None
                and pwin_replay_cache is not None
            ):
                n_pw = int(buffer.size)
                n_envs_pw = max(1, int(args.n_envs))
                if n_pw > 0 and n_pw % n_envs_pw == 0:
                    steps_pw = n_pw // n_envs_pw
                    trunc_pw_raw = getattr(buffer, "truncated", None)
                    trunc_pw_2d = (
                        np.asarray(
                            trunc_pw_raw[:n_pw], dtype=bool
                        ).reshape(n_envs_pw, steps_pw)
                        if trunc_pw_raw is not None
                        else None
                    )
                    chunk = pwin_tracker.observe_chunk(
                        buffer.dones[:n_pw].reshape(n_envs_pw, steps_pw),
                        buffer.rewards[:n_pw].reshape(n_envs_pw, steps_pw),
                        trunc_pw_2d,
                    )
                    new_blocks = _extract_pwin_pending_blocks(
                        buffer, chunk.unresolved_mask
                    )
                    replay_row_weights: np.ndarray | None = None
                    if pwin_fdr_mask_requested:
                        first_done_fdr = derive_pwin_fdr_first_done_by_env(
                            rollout_info.get("outcomes"),
                            np.asarray(buffer.dones[:n_pw], dtype=bool),
                            n_envs_pw,
                        )
                        replay_row_weights = pwin_replay_emitted_weights(
                            pwin_replay_cache,
                            chunk.settled_envs,
                            first_done_fdr,
                            fdr_mix_ratio=float(
                                getattr(args, "fdr_mix_ratio", 0.0) or 0.0
                            ),
                        )
                    replay_np = pwin_replay_cache.consume_chunk(
                        settled_envs=chunk.settled_envs,
                        settled_targets=chunk.settled_targets,
                        discarded_envs=chunk.discarded_envs,
                        new_env_blocks=new_blocks,
                    )
                    if replay_np is not None:
                        p_win_replay_batch = _prepare_pwin_replay_batch_cpu(
                            replay_np,
                            model,
                            row_weights=replay_row_weights,
                        )
                    p_win_targets_override = torch.from_numpy(
                        chunk.targets.reshape(n_pw)
                    ).to(device=device, dtype=torch.float32)
                    p_win_valid_override = torch.from_numpy(
                        chunk.valid.reshape(n_pw)
                    ).to(device=device, dtype=torch.float32)
                    rollout_info["pwin_full_episode"] = {
                        "settled_envs": int(chunk.settled_envs.shape[0]),
                        "settled_rows_prior": int(
                            sum(int(k.size) for k in chunk.settled_keys)
                        ),
                        "discarded_envs": int(chunk.discarded_envs.shape[0]),
                        "unresolved_rows_new": int(chunk.unresolved_mask.sum()),
                        "replay_rows": (
                            int(p_win_replay_batch["targets"].shape[0])
                            if p_win_replay_batch is not None
                            else 0
                        ),
                        "cache_pending_rows": int(pwin_replay_cache.pending_rows),
                    }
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
                if exit_dataset is not None
                else 0.0
            )
            update_phase_t0 = time.monotonic()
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
                critic_warmup_updates_remaining=critic_warmup_remaining,
                critic_warmup_updates_done_before=(
                    int(critic_warmup_total - critic_warmup_remaining)
                    if critic_warmup_total > 0
                    else int(critic_warmup_done)
                ),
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
                ema_update_plan=ema_update_plan,
                has_teacher=has_teacher_cycle,
                returns_t=returns_t_cycle,
                old_log_probs_t=old_lp_t_cycle,
                pre_p_win_probs=pre_p_win_probs_cycle,
                p_win_targets_override=p_win_targets_override,
                p_win_valid_override=p_win_valid_override,
                p_win_replay_batch=p_win_replay_batch,
                p_win_fdr_replay_mask=p_win_fdr_replay_mask_cycle,
                exit_dataset=exit_dataset,
                exit_beta=exit_beta_now,
                exit_rng=exit_rng,
                l2_init_params=l2_init_params,
                l2_init_coef=l2_init_coef,
                l2_init_base_lr=lr_now,
                readout_cov_coef=readout_cov_coef,
                query_readout_cov_coef=query_readout_cov_coef,
                run_foresight_head=run_foresight_head,
                run_foresight_optimizer=run_foresight_optimizer,
                run_foresight_coef=run_foresight_coef,
            )
            ema_warmup_step = int(ppo_stats.get("ema_warmup_step", ema_warmup_step))
            if ppg_enabled:
                assert ppg_np_rng is not None
                ppg_buffer.append(
                    snapshot_ppg_cycle_slice(
                        buffer,
                        returns,
                        samples_per_cycle=ppg_samples_per_cycle,
                        pointer_mode=pointer_mode,
                        rng=ppg_np_rng,
                    )
                )
                if (local_cycle + 1) % ppg_n_pi == 0:
                    ppg_stats = run_ppg_aux_phase(
                        model=model,
                        optimizer=optimizer,
                        ppg_buffer=ppg_buffer,
                        device=device,
                        aux_epochs=ppg_aux_epochs,
                        beta_clone=ppg_beta_clone,
                        aux_lr_mult=ppg_aux_lr_mult,
                        minibatch_size=int(args.minibatch_size),
                        microbatch_size=int(runtime_cfg["microbatch_size"]),
                        max_grad_norm=float(args.max_grad_norm),
                        amp_bf16=bool(runtime_cfg.get("bf16_autocast", False)),
                        rng=ppg_torch_rng,
                    )
                    if ema_state_dict is not None and float(ema_decay) > 0.0:
                        update_ema_state_dict(
                            ema_state_dict,
                            model,
                            float(ema_decay),
                            warmup_keys=ema_warmup_keys,
                            warmup_step=ema_warmup_step,
                            plan=ema_update_plan,
                        )
                        ema_warmup_step += 1
                    ppo_stats["ppg_aux_val_loss"] = float(ppg_stats["ppg_aux_val_loss"])
                    ppo_stats["ppg_aux_kl"] = float(ppg_stats["ppg_aux_kl"])
                    ppo_stats["ppg_aux_s"] = float(ppg_stats["ppg_aux_s"])
                    print(
                        f"[ppg-aux] cycle={cycle_global + 1} "
                        f"val_loss={ppg_stats['ppg_aux_val_loss']:.4f} "
                        f"kl={ppg_stats['ppg_aux_kl']:.6f} "
                        f"s={ppg_stats['ppg_aux_s']:.3f}",
                        flush=True,
                    )
            if critic_warmup_total > 0:
                critic_warmup_remaining = int(
                    ppo_stats.get(
                        "critic_warmup_updates_remaining", critic_warmup_remaining
                    )
                )
                critic_warmup_done_now = int(
                    max(
                        critic_warmup_done,
                        critic_warmup_total - critic_warmup_remaining,
                    )
                )
                if isinstance(online_state, dict):
                    online_state["critic_warmup_updates_done"] = critic_warmup_done_now
            else:
                critic_warmup_done_now = int(critic_warmup_done)
            ppo_stats["critic_warmup_updates_done"] = critic_warmup_done_now
            if exit_dataset is not None:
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
                eval_pre_and_staleness(
                    model,
                    buffer,
                    returns,
                    value_std=value_std,
                    device=device,
                    args=args,
                    batch_size=int(args.eval_batch_size),
                    staged=staged_cycle,
                    has_teacher=has_teacher_cycle,
                    returns_t=returns_t_cycle,
                    old_log_probs_t=old_lp_t_cycle,
                    compute_staleness=False,
                )[0]
                if run_post_eval
                else None
            )
            if metrics_post is not None:
                metrics_post.pop("pre_p_win_probs", None)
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
                if (
                    async_storage is None
                    or async_weight_layout is None
                    or async_session is None
                ):
                    raise RuntimeError("async ring weight block is not initialized")
                if async_prefetch_mode == "lag1":
                    # lag1 safety handshake: producer confirmed it already loaded
                    # (or was already current at) the behavior generation requested
                    # by this cycle's prefetch, so writing N+1 to shared weights
                    # can never race a producer weight copy (no half-written read).
                    if lag1_prefetch_info is not None:
                        consume_async_weights_applied_ack(
                            async_session,
                            expected_generation=int(
                                lag1_prefetch_info["generation"]
                            ),
                        )
                    # Prefetch was already launched before the PPO update with
                    # generation N; publishing N+1 here only writes shared weights
                    # and advances the generation header (no prefetch send).
                    next_cycle_global: int | None = None
                    opposite_slot: int | None = None
                    next_cycle_seed: int | None = None
                else:
                    # lag0 strict order: PPO update (already finished above) ->
                    # publish new generation N+1 -> prefetch cycle t+1 on the
                    # opposite slot using that freshly published generation.
                    next_cycle_global = (
                        int(cycle_global) + 1
                        if local_cycle + 1 < int(effective_cycles)
                        else None
                    )
                    opposite_slot = (
                        1 - int(slot_idx) if next_cycle_global is not None else None
                    )
                    next_cycle_seed = (
                        int(args.seed) + 10_000 + int(next_cycle_global)
                        if next_cycle_global is not None
                        else None
                    )
                sd_now = dict(model.state_dict())
                (
                    async_latest_generation,
                    cpu_sd_cycle,
                    hashes_after_cycle,
                    prefetch_slot,
                    prefetch_generation,
                ) = publish_weights_and_prefetch_async(
                    storage=async_storage,
                    weight_layout=async_weight_layout,
                    state_dict=sd_now,
                    latest_published_generation=int(async_latest_generation),
                    session=async_session,
                    next_cycle=next_cycle_global,
                    prefetch_slot_idx=opposite_slot,
                    next_cycle_seed=next_cycle_seed,
                )
                update_publish_end_t = time.monotonic()
                async_ring_info = rollout_info.get("async_ring")
                if isinstance(async_ring_info, dict):
                    async_ring_info["post_update_weight_generation"] = int(
                        async_latest_generation
                    )
                    if async_prefetch_mode == "lag0":
                        async_ring_info["prefetch_slot"] = prefetch_slot
                        async_ring_info["prefetch_weight_generation"] = (
                            prefetch_generation
                        )
                if async_prefetch_mode == "lag1" and lag1_prefetch_info is not None:
                    pending_lag1_prefetch = {
                        **lag1_prefetch_info,
                        "update_start_t": float(update_phase_t0),
                        "update_end_t": float(update_publish_end_t),
                    }
            else:
                update_publish_end_t = time.monotonic()
                hashes_after_cycle = model_weight_hashes(model)
            ppo_update_s = round(
                max(0.0, float(update_publish_end_t - update_phase_t0)), 4
            )
            ppo_stats["ppo_update_s"] = ppo_update_s
            actor_after = hashes_after_cycle["actor"]
            critic_after = hashes_after_cycle["critic"]
            macro_trunk_after_cycle = hashes_after_cycle["macro_trunk"]
            subset_after_cycle = hashes_after_cycle["subset"]
            macro_trunk_hash_changed_cycle = (
                macro_trunk_before_cycle != macro_trunk_after_cycle
            )
            subset_hash_changed_cycle = subset_before_cycle != subset_after_cycle
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            cycle_elapsed_exact_s = max(0.0, float(time.monotonic() - cycle_t0))
            cycle_elapsed_s = round(cycle_elapsed_exact_s, 2)
            async_ring_wait_ratio: float | None = None
            if async_active:
                async_ring_info_w = rollout_info.get("async_ring")
                if isinstance(async_ring_info_w, dict):
                    lws = float(async_ring_info_w.get("learner_wait_s", 0.0) or 0.0)
                    async_ring_wait_ratio = round(
                        max(0.0, min(1.0, lws / max(cycle_elapsed_exact_s, 1.0e-9))),
                        6,
                    )
                    async_ring_info_w["async_ring_wait_ratio"] = async_ring_wait_ratio
            mps_mem_stats = _mps_memory_stats_mb(device)
            res_metrics = resource_monitor.sample(device=device)
            res_guard: dict[str, Any] | None = None
            if resource_guard_mode != "off":
                res_guard = resource_monitor.check_guard(
                    res_metrics,
                    max_ram_pct=resource_guard_max_ram_pct,
                    max_swap_delta_gb=resource_guard_max_swap_delta_gb,
                )
            res_entry = format_resource_progress_entry(
                collect_s=rollout_info.get("collect_elapsed_s"),
                update_s=ppo_update_s,
                metrics=res_metrics,
                guard=res_guard,
            )
            record = {
                "stage": "ppo",
                "cycle": cycle_global + 1,
                "progress": round(progress, 6),
                "beta": round(float(beta), 8),
                "lr": round(lr_now, 10),
                "ppo_update_s": ppo_update_s,
                "resource": res_entry,
                "critic_warmup_updates_done": int(critic_warmup_done_now),
                "critic_warmup_updates_remaining": int(critic_warmup_remaining),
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
                "token_truncation": cycle_token_truncation_telemetry,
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
                **mps_mem_stats,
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
                if async_ring_wait_ratio is not None:
                    record["async_ring_wait_ratio"] = async_ring_wait_ratio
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
                    float(mps_mem_stats["mps_allocated_mb"])
                    if mps_mem_stats["mps_allocated_mb"] is not None
                    else 0.0
                )
                mps_drv = (
                    float(mps_mem_stats["mps_driver_allocated_mb"])
                    if mps_mem_stats["mps_driver_allocated_mb"] is not None
                    else 0.0
                )
                print(
                    f"[mem-stats] cycle={cycle_global + 1} "
                    f"learner_rss_mb={l_rss:.1f} producer_rss_mb={float(p_rss):.1f} "
                    f"mps_cur_mb={mps_cur:.1f} mps_drv_mb={mps_drv:.1f} "
                    f"producer_mps_drv_mb={float(p_drv):.1f}",
                    flush=True,
                )
            if res_guard is not None:
                record["resource_guard"] = res_guard
            print(
                f"[resmon] cycle={cycle_global + 1} "
                f"cpu={res_entry['cpu_pct']:.1f}% "
                f"rss={res_entry['rss_gb']:.3f}GB "
                f"ram={res_entry['host_ram_pct']:.1f}% "
                f"swap={res_entry['swap_gb']:.3f}GB "
                f"(d={res_entry['swap_delta_gb']:+.3f}GB) "
                f"dev={res_entry['device_mem_gb']:.3f}GB "
                f"collect_s={res_entry['collect_s']} "
                f"update_s={res_entry['update_s']}",
                flush=True,
            )
            if res_guard is not None and res_guard.get("triggered"):
                print(
                    f"[resmon-guard] mode={resource_guard_mode} "
                    f"cycle={cycle_global + 1} "
                    f"reasons={';'.join(res_guard.get('reasons') or [])}",
                    flush=True,
                )
            if tb_logger.enabled:
                tb_scalars: dict[str, float | int | None] = {
                    "train/pre_ev": metrics_pre["overall"].get("value_ev"),
                    "train/staleness_kl": (
                        float(staleness_stats["staleness_kl"])
                        if staleness_stats is not None
                        else 0.0
                    ),
                    "train/macro_ent": ppo_stats.get("macro_entropy"),
                    "train/sub_ent": ppo_stats.get("subset_entropy"),
                    "train/lr": lr_now,
                    "perf/s_per_cyc": cycle_elapsed_s,
                    "perf/collect_s": res_entry.get("collect_s"),
                    "perf/update_s": res_entry.get("update_s"),
                    "resmon/cpu_pct": res_entry.get("cpu_pct"),
                    "resmon/rss_gb": res_entry.get("rss_gb"),
                    "resmon/host_ram_pct": res_entry.get("host_ram_pct"),
                    "resmon/swap_used_gb": res_entry.get("swap_gb"),
                    "resmon/swap_delta_gb": res_entry.get("swap_delta_gb"),
                    "resmon/device_mem_gb": res_entry.get("device_mem_gb"),
                }
                if run_foresight_coef > 0.0:
                    tb_scalars["train/run_foresight_loss"] = ppo_stats.get(
                        "run_foresight_loss"
                    )
                tb_logger.log_scalars(tb_scalars, step=cycle_global + 1)
            steering_line = {
                "cycle": cycle_global + 1,
                "progress": round(progress, 6),
                "elapsed_s": round(time.monotonic() - t0, 2),
                "collect_elapsed_s": rollout_info.get("collect_elapsed_s"),
                "ppo_update_s": ppo_update_s,
                "resource": res_entry,
                "macro_entropy": float(ppo_stats.get("macro_entropy", 0.0)),
                "subset_entropy": float(ppo_stats.get("subset_entropy", 0.0)),
                "stake_telemetry": stake_telemetry,
                "token_truncation": cycle_token_truncation_telemetry,
                "steering": steering_now,
            }
            if async_active:
                if staleness_stats is not None:
                    steering_line["staleness_kl"] = float(
                        staleness_stats["staleness_kl"]
                    )
                steering_line["async_ring"] = dict(
                    rollout_info.get("async_ring") or {}
                )
                if async_ring_wait_ratio is not None:
                    steering_line["async_ring_wait_ratio"] = async_ring_wait_ratio
            steering_line["public_baseline_source"] = rollout_info.get(
                "public_baseline_source"
            )
            steering_line["public_baseline_skipped_forward"] = bool(
                rollout_info.get("public_baseline_skipped_forward", False)
            )
            fdr_ep_now = int(rollout_info.get("fdr_episodes_completed", 0) or 0)
            fdr_wins_now = int(rollout_info.get("fdr_wins", 0) or 0)
            fdr_wr_now = float(rollout_info.get("fdr_win_rate", 0.0) or 0.0)
            fdr_active_log = (
                float(getattr(args, "fdr_mix_ratio", 0.0) or 0.0) > 0.0
                or fdr_ep_now > 0
            )
            if fdr_active_log:
                if isinstance(rollout_info.get("fdr"), dict):
                    steering_line["fdr"] = dict(rollout_info["fdr"])
                ep_finished_now = int(steering_now.get("episodes_finished", 0) or 0)
                if "wins" in steering_now and steering_now.get("wins") is not None:
                    wins_now = int(steering_now["wins"])
                else:
                    losses_now = int(steering_now.get("losses", 0) or 0)
                    wins_now = max(0, ep_finished_now - losses_now)
                fdr_fields, cum_fdr_episodes, cum_fdr_wins = (
                    build_fdr_steering_cycle_fields(
                        cumulative_episodes_completed=cum_fdr_episodes,
                        cumulative_wins=cum_fdr_wins,
                        cycle_episodes_completed=fdr_ep_now,
                        cycle_wins=fdr_wins_now,
                        episodes_finished=ep_finished_now,
                        wins=wins_now,
                        cycle_win_rate=fdr_wr_now,
                    )
                )
                steering_line.update(fdr_fields)
                last_fdr_active = True
                last_fdr_ep = cum_fdr_episodes
                last_fdr_wins = cum_fdr_wins
            by_deck_stake_now = steering_now.get("by_deck_stake")
            if isinstance(by_deck_stake_now, dict) and by_deck_stake_now:
                steering_line["by_deck_stake"] = dict(by_deck_stake_now)
                if fdr_weighted_selection:
                    prio_updates = compute_fdr_deck_priorities(by_deck_stake_now)
                    if prio_updates:
                        fdr_target = (
                            rollout_state.env
                            if rollout_state is not None
                            else async_session
                        )
                        set_prio_fn = (
                            getattr(fdr_target, "set_fdr_priority", None)
                            if fdr_target is not None
                            else None
                        )
                        if callable(set_prio_fn):
                            for deck_key, prio_val in prio_updates.items():
                                set_prio_fn(prio_val, deck=deck_key)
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
                "aux_econ_loss": ppo_stats.get("aux_econ_loss", 0.0),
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
                "new_feature_block_utilization": ppo_stats.get(
                    "new_feature_block_utilization"
                ),
            }
            prev_critic_warmup_done = (
                int(online_state.get("critic_warmup_updates_done", 0) or 0)
                if isinstance(online_state, dict)
                else 0
            )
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
            if warm_start_meta:
                online_state["warm_start"] = warm_start_meta
            if value_transition_meta:
                online_state["value_support_transition"] = dict(
                    value_transition_meta
                )
            if kl_kickstart_steps > 0:
                online_state["kl_kickstart_steps_done"] = int(kl_kickstart_steps_done)
            if critic_warmup_total > 0:
                online_state["critic_warmup_updates_done"] = int(
                    max(
                        prev_critic_warmup_done,
                        critic_warmup_done,
                        critic_warmup_total - critic_warmup_remaining,
                    )
                )
            elif critic_warmup_done > 0:
                online_state["critic_warmup_updates_done"] = int(
                    max(prev_critic_warmup_done, critic_warmup_done)
                )
            elif prev_critic_warmup_done > 0:
                online_state["critic_warmup_updates_done"] = int(
                    prev_critic_warmup_done
                )
            if v42_sp_last_meta is not None:
                online_state["v42_asymmetric_sp_last"] = dict(v42_sp_last_meta)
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
            online_state.update(reset_meta)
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
            if (
                resource_guard_mode == "stop"
                and res_guard is not None
                and res_guard.get("triggered")
            ):
                resource_guard_stopped = True
                break
        completed_all_cycles = not resource_guard_stopped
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
        tracked_pids = (
            [int(async_producer_pid)]
            if async_producer_pid is not None
            else []
        )
        boundary_cleanup = cleanup_segment_boundary(
            os.getpid(),
            tracked_child_pids=tracked_pids,
            device=device,
        )
        runtime_cfg["boundary_cleanup"] = boundary_cleanup
        tb_logger.close()

    if async_active:
        runtime_cfg["async_policy_lag_cycles"] = (
            int(max(async_policy_lag_values)) if async_policy_lag_values else 0
        )
    if records:
        last_rollout_info = records[-1].get("rollout") or {}
        runtime_cfg["public_baseline_source"] = last_rollout_info.get(
            "public_baseline_source"
        )
        runtime_cfg["public_baseline_skipped_forward"] = bool(
            last_rollout_info.get("public_baseline_skipped_forward", False)
        )
    else:
        runtime_cfg["public_baseline_source"] = None
        runtime_cfg["public_baseline_skipped_forward"] = False
    actor_after_all = hashes_prev["actor"]
    macro_trunk_hash_after_all = hashes_prev["macro_trunk"]
    subset_hash_after_all = hashes_prev["subset"]
    macro_trunk_hash_changed = macro_trunk_hash_before_all != macro_trunk_hash_after_all
    mps_mem_summary = _mps_memory_stats_mb(device)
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
        "public_baseline_source_requested": public_baseline_source_requested,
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
        "reset_critic_head": bool(reset_meta["reset_critic_head"]),
        "reset_calibration_heads": bool(reset_meta["reset_calibration_heads"]),
        "freeze_policy_encoder": bool(reset_meta["freeze_policy_encoder"]),
        "critic_heads_reset": list(reset_meta["critic_heads_reset"]),
        "calibration_heads_reset": list(reset_meta["calibration_heads_reset"]),
        "critic_warmup_updates": int(critic_warmup_total),
        "critic_warmup_updates_done": int(
            max(critic_warmup_done, critic_warmup_total - critic_warmup_remaining)
            if critic_warmup_total > 0
            else critic_warmup_done
        ),
        **mps_mem_summary,
        "value_v_min": float(cfg.get("value_v_min", getattr(model, "critic_vmin", 0.0))),
        "value_v_max": float(cfg.get("value_v_max", getattr(model, "critic_vmax", 1.0))),
        "detach_value_trunk": bool(getattr(model, "detach_value_trunk", False)),
        "steering_log": str(steering_log_path),
        "token_truncation": {
            "cumulative": prev_truncation_snapshot,
            "cumulative_total": int(prev_truncation_snapshot["total"]),
            "delta_total": int(truncation_delta_total_sum),
            "delta_counts": {
                k: int(v) for k, v in sorted(truncation_delta_counts_sum.items())
            },
            "cycles_with_events": int(truncation_cycles_with_events),
            "warning_count": int(truncation_warning_count),
        },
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
    if v42_sp_summary is not None:
        summary["v42_asymmetric_sp"] = dict(v42_sp_summary)
    if async_requested:
        staleness_values = [
            float(r.get("staleness_kl", 0.0)) for r in records if "staleness_kl" in r
        ]
        lag_values = [
            int(r["async_ring"]["policy_lag_cycles"])
            for r in records
            if isinstance(r.get("async_ring"), dict)
            and r["async_ring"].get("policy_lag_cycles") is not None
        ]
        overlap_values = [
            float(r["async_ring"].get("overlap_saved_s", 0.0))
            for r in records
            if isinstance(r.get("async_ring"), dict)
        ]
        summary["async_ring_buffer"] = {
            "requested": bool(async_requested),
            "active": bool(async_active),
            "fallback_reason": async_fallback_reason,
            "prefetch_mode": async_prefetch_mode if async_active else None,
            "prefetch_mode_requested": async_prefetch_mode,
            "producer_device": async_producer_device if async_active else None,
            "producer_pid": async_producer_pid,
            "policy_lag_cycles": (max(lag_values) if lag_values else 0),
            "policy_lag_cycles_mean": (
                round(float(np.mean(lag_values)), 6) if lag_values else None
            ),
            "policy_lag_cycles_max": max(lag_values) if lag_values else None,
            "policy_lag_cycles_by_cycle": list(lag_values),
            "max_allowed_policy_lag_cycles": (
                int(async_max_policy_lag_cycles) if async_active else None
            ),
            "overlap_saved_s_mean": (
                round(float(np.mean(overlap_values)), 6)
                if overlap_values
                else None
            ),
            "overlap_saved_s_sum": (
                round(float(np.sum(overlap_values)), 6)
                if overlap_values
                else 0.0
            ),
            "overlap_saved_s_max": (
                round(float(np.max(overlap_values)), 6)
                if overlap_values
                else None
            ),
            "overlap_saved_s_by_cycle": [
                round(float(v), 6) for v in overlap_values
            ],
            "public_value_bootstrap": (
                bool(public_value_baseline_active) if async_active else None
            ),
            "public_baseline_source_requested": public_baseline_source_requested,
            "public_baseline_source_by_cycle": [
                (r.get("rollout") or {}).get("public_baseline_source")
                for r in records
            ],
            "public_baseline_skipped_forward_by_cycle": [
                bool(
                    (r.get("rollout") or {}).get(
                        "public_baseline_skipped_forward", False
                    )
                )
                for r in records
            ],
            "public_bootstrap_lag_offset_cycles_by_cycle": [
                (r.get("async_ring") or {}).get(
                    "public_bootstrap_lag_offset_cycles"
                )
                for r in records
            ],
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
    steering_final_out = summary.get("steering_final")
    if isinstance(steering_final_out, dict) and last_fdr_active:
        apply_fdr_final_summary_fields(
            steering_final_out,
            fdr_episodes_completed=last_fdr_ep,
            fdr_wins=last_fdr_wins,
        )
    sanity_report = telemetry_sanity_check(summary, kind="train_summary")
    summary["telemetry_sanity"] = sanity_report
    if sanity_report["status"] == "WARN":
        print(
            f"[telemetry-sanity] WARN ({len(sanity_report['warnings'])}): "
            + "; ".join(sanity_report["warnings"][:5]),
            flush=True,
        )
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    atomic_write_json(summary_path, summary)


