"""Extracted PPO helper module: ``ppo_eval_telemetry`` (re-exported by ``ppo_trainer``)."""


import argparse
import logging
import os
import time
from typing import Any

from balatro_fsd.training.metrics import ValueBucketMetrics
from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    _sparse_subset_log_prob_and_entropy,
)
from balatro_fsd.training.rollout_buffer import (
    slice_staged_batch_contiguous,
    slice_staged_subsets,
)

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from balatro_fsd.training.checkpoint import (  # noqa: E402
    CRITIC_PARAM_PREFIXES,
)
from balatro_fsd.training.policy_math import (  # noqa: E402
    safe_masked_teacher_kl,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_CARD_ENTITIES,
    model_uses_privileged_inputs,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    PhaseMetrics,
    TokenRolloutBuffer,
    hl_gauss_target_probs,
    masked_distribution,
    masked_entropy,
    masked_teacher_kl,
    pointer_entity_log_prob_and_entropy,
    subset_select_log_prob,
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
    "v43_combat_macro_gate.",
    "v43_combat_macro_gate_scale",
    "pointer_type_skip_mlp_combat.",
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



MODULE_DIAG_GROUPS: tuple[str, ...] = (
    "encoder",
    "readout",
    "macro_head",
    "subset_head",
    "value_head",
)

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

_EMA_FOREACH_DTYPES = (torch.float32, torch.float64)

_EMA_FOREACH_DEVICE_SUPPORT: dict[str, bool] = {}

_MPS_GRAD_NORM_CHUNK_NUMEL = 4_194_304

PUBLIC_BASELINE_SOURCES = ("collector", "learner")

DEFAULT_PUBLIC_BASELINE_SOURCE = "collector"

DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES = 2

ASYNC_PREFETCH_MODES = ("lag0", "lag1")

DEFAULT_ASYNC_PREFETCH_MODE = "lag0"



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
            round(float(cur_fn()) / (1024.0 * 1024.0), 1) if callable(cur_fn) else None
        ),
        "mps_driver_allocated_mb": (
            round(float(drv_fn()) / (1024.0 * 1024.0), 1) if callable(drv_fn) else None
        ),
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
        for grp, value in zip(groups, values, strict=False):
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
        for (grp, is_diff), value in zip(meta, values, strict=False):
            if is_diff:
                diff_sq[grp] += float(value)
            else:
                base_sq[grp] += float(value)
    return diff_sq, base_sq, has_grp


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
    mask_t = batch_cpu["action_type_mask"] if bool(pointer_mode) else batch_cpu["action_mask"]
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
        torch.cat([s["groups"][gi] for s in ppg_buffer], dim=0) for gi in range(num_groups)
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
        for pg, orig_lr in zip(optimizer.param_groups, orig_lrs, strict=False):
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
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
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
                        val_loss = -(tgt_mb * F.log_softmax(v_logits, dim=-1)).sum(dim=-1).mean()
                    else:
                        v_pred = (
                            (out["value_pub"] if "value_pub" in out else out["value"])
                            .float()
                            .reshape(-1)
                        )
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
                    torch.nn.utils.clip_grad_norm_(trainable_params, float(max_grad_norm))
                optimizer.step()
                val_losses.append(mb_val_acc)
                kl_losses.append(mb_kl_acc)
        del pi_old_all
    finally:
        if has_val_l3_attr:
            model.v43_val_l3_grad_scale = orig_val_l3_scale  # type: ignore[assignment]
        for pg, orig_lr in zip(optimizer.param_groups, orig_lrs, strict=False):
            pg["lr"] = orig_lr
        model.train(was_training)
        ppg_buffer.clear()

    elapsed_s = max(0.0, float(time.monotonic() - t0))
    return {
        "ppg_aux_val_loss": round(float(np.mean(val_losses)), 6) if val_losses else 0.0,
        "ppg_aux_kl": round(float(np.mean(kl_losses)), 6) if kl_losses else 0.0,
        "ppg_aux_s": round(elapsed_s, 4),
    }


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
        want_staleness and getattr(model, "use_dual_privileged_critic", False) and use_priv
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
                        sub_act = slice_staged_subsets(staged, idx, device=device)
                    else:
                        sub_act = buffer.active_subset_batch(idx, device=device)
                else:
                    sub_act = None
                use_amp = bool(amp_bf16) and device.type in ("mps", "cuda")
                if use_amp:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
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
                            else torch.from_numpy(buffer.teacher_type_log_probs[idx]).to(device)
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
                        else torch.from_numpy(buffer.log_probs[idx].astype(np.float32)).to(device)
                    )
                    logp_parts.append(logp_act.detach().float())
                    old_parts.append(old.detach().float())

                values = out["value"].reshape(-1)
                target_t = (
                    returns_t[start:end]
                    if returns_t is not None
                    else torch.from_numpy(np.asarray(targets_norm[idx], dtype=np.float32)).to(
                        device
                    )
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
                    stacked_pub_parts.append(out["value_pub"].reshape(-1).detach().float())
                if collect_pwin_eval and "p_win_prob" in out:
                    pwin_parts.append(out["p_win_prob"].reshape(-1).detach().float())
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
                priv = batch["privileged"] if model_uses_privileged_inputs(model) else None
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
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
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
                    log_probs, _probs = masked_distribution(logits, batch["action_type_mask"])
                    type_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                    ent_lp, _ent_ent, _use_ent = pointer_entity_log_prob_and_entropy(
                        out["pointer_entity_logits"],
                        batch["entity_mask"],
                        actions,
                        batch["pointer_entity_slots"],
                    )
                    card_lp = out.get("card_target_log_prob")
                    if card_lp is None:
                        raise RuntimeError("pointer_v1 forward did not return card-target terms")
                    logp_macro = type_logp + ent_lp + card_lp.float()
                else:
                    log_probs, _probs = masked_distribution(logits, batch["action_mask"])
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
                old = torch.from_numpy(buffer.log_probs[idx].astype(np.float32)).to(device)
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



def _safe_approx_kl_and_ratio_m1(
    log_ratio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute overflow-safe ``(approx_kl, expm1(safe_log_ratio))`` for telemetry."""
    safe_lr = log_ratio.clamp(-20.0, 20.0)
    ratio_m1 = torch.expm1(safe_lr)
    approx_kl = (ratio_m1 - safe_lr).mean()
    return approx_kl, ratio_m1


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
        type_ok = (atype == POINTER_ACT_PICK_PACK_ITEM) | (atype == POINTER_ACT_USE_CONSUMABLE)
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

