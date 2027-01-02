"""Extracted PPO helper module: ``ppo_ckpt_ops`` (re-exported by ``ppo_trainer``)."""

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any


def _resolve_facade(name: str, fallback: Any) -> Any:
    import sys

    facade = sys.modules.get("balatro_fsd.training.ppo_trainer")
    return getattr(facade, name, fallback) if facade is not None else fallback


from balatro_fsd.training.shared_ring import model_weight_hashes_from_shared  # noqa: E402

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from balatro_fsd.training.checkpoint import (  # noqa: E402
    clone_model_with_value_support,
    reproject_hl_gauss_value_head,
)
from balatro_fsd.training.encoder import (  # noqa: E402
    NUM_MACRO_ACTIONS,
)
from balatro_fsd.training.native_collector import (  # noqa: E402
    NativeTokenRolloutState,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    CONTEXT_GROUPS,
    DEFAULT_OBS_VERSION,
    GROUP_MAX_SLOTS,
    OBS_VERSION,
    OBS_VERSION_V7,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    obs_layout_for_version,
)
from balatro_fsd.training.shared_ring import (  # noqa: E402
    recv_async_message,
    write_state_dict_to_shared,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_LEGACY,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    PRIV_DIM,
    V41_DEFAULT_CLS_READOUT_INIT_STD,
    V41_DEFAULT_NEW_FEATURE_INIT_STD,
    V42_DEFAULT_READOUT_GATE_INIT,
    V42_DEFAULT_READOUT_MODE,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    normalize_v42_readout_mode,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    AsyncCheckpointSaver,
    capture_rng_state,
    milestone_checkpoint_path,
    prune_milestone_checkpoints,
    save_token_checkpoint,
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
        or (interval_sec > 0 and now - float(milestone_state.get("last_time", now)) >= interval_sec)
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
        enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False) or pointer_mode),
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
            enable_subset_scorer=bool(getattr(args, "enable_subset_scorer", False) or pointer_mode),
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
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L5515: %s", _exc)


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
        raise RuntimeError("HL-Gauss value support transition pending but probe batch is empty")
    old_ref_model = _resolve_facade(
        "clone_model_with_value_support", clone_model_with_value_support
    )(
        model,
        float(transition_meta.get("old_v_min", 0.0)),
        float(transition_meta.get("old_v_max", 1.0)),
    )
    reproj = _resolve_facade("reproject_hl_gauss_value_head", reproject_hl_gauss_value_head)(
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
        "use_context_conditioned_physics_skip": bool(use_context_conditioned_physics_skip),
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
) -> tuple[
    BalatroEntityTokenTransformer, dict[str, Any], dict[str, Any], float, float, dict[str, Any]
]:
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
    kwargs["enable_subset_scorer"] = bool(getattr(model, "enable_subset_scorer", False))
    kwargs["use_privileged_critic"] = bool(getattr(model, "use_privileged_critic", False))
    kwargs["priv_dim"] = int(getattr(model, "priv_dim", PRIV_DIM))
    kwargs["critic_hidden_dim"] = int(getattr(model, "critic_hidden_dim", 256))
    kwargs["play_score_prior_init"] = float(getattr(model, "play_score_prior_init", 0.0))
    kwargs["use_post_readout_queries"] = bool(getattr(model, "use_post_readout_queries", False))
    kwargs["num_readout_queries"] = int(getattr(model, "num_readout_queries", 4))
    kwargs["use_split_phase_heads"] = bool(getattr(model, "use_split_phase_heads", False))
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
    kwargs["use_dual_privileged_critic"] = bool(getattr(model, "use_dual_privileged_critic", False))
    kwargs["use_v41_cls_readout"] = bool(getattr(model, "use_v41_cls_readout", False))
    kwargs["v41_cls_readout_init_std"] = float(
        getattr(model, "v41_cls_readout_init_std", V41_DEFAULT_CLS_READOUT_INIT_STD)
    )
    kwargs["use_v41_new_feature_adapter"] = bool(
        getattr(model, "use_v41_new_feature_adapter", False)
    )
    kwargs["v41_new_feature_init_std"] = float(
        getattr(model, "v41_new_feature_init_std", V41_DEFAULT_NEW_FEATURE_INIT_STD)
    )
    kwargs["use_v42_decoupled_readout"] = bool(getattr(model, "use_v42_decoupled_readout", False))
    kwargs["use_v42_layer_fused_pma"] = bool(getattr(model, "use_v42_layer_fused_pma", False))
    kwargs["v42_pma_pol_queries"] = int(getattr(model, "v42_pma_pol_queries", 4))
    kwargs["v42_pma_val_queries"] = int(getattr(model, "v42_pma_val_queries", 4))
    kwargs["v43_val_l3_grad_scale"] = float(getattr(model, "v43_val_l3_grad_scale", 1.0))
    kwargs["use_v43_phase_routed_pma"] = bool(getattr(model, "use_v43_phase_routed_pma", False))
    kwargs["use_v43_combat_macro_gate"] = bool(getattr(model, "use_v43_combat_macro_gate", False))
    kwargs["use_deck_stake_film"] = bool(getattr(model, "use_deck_stake_film", False))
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
    cpu_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    with torch.no_grad():
        infer_model.load_state_dict(cpu_state)
    infer_model.eval()


def validate_async_prefetch_args(args: Any) -> str:
    """Fail-fast validation for async-ring prefetch mode and lag guard config."""
    mode = str(
        getattr(args, "async_prefetch_mode", DEFAULT_ASYNC_PREFETCH_MODE)
        or DEFAULT_ASYNC_PREFETCH_MODE
    )
    if mode not in ASYNC_PREFETCH_MODES:
        raise ValueError(
            f"--async-prefetch-mode must be one of {list(ASYNC_PREFETCH_MODES)}, got {mode!r}"
        )
    max_lag = int(
        getattr(
            args,
            "async_max_policy_lag_cycles",
            DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES,
        )
    )
    if max_lag < 0:
        raise ValueError(f"--async-max-policy-lag-cycles must be >= 0, got {max_lag}")
    if mode == "lag1":
        if not bool(getattr(args, "async_ring_buffer", False)):
            raise ValueError("--async-prefetch-mode lag1 requires --async-ring-buffer")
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
            f"weight generations must be positive integers: behavior={behavior} latest={latest}"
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
        raise ValueError(f"--async-max-policy-lag-cycles must be >= 0, got {max_lag}")
    lag = compute_policy_lag_cycles(behavior_weight_generation, latest_published_generation)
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
    ack_msg = _resolve_facade("recv_async_message", recv_async_message)(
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
    cpu_sd = _resolve_facade("write_state_dict_to_shared", write_state_dict_to_shared)(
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
            raise ValueError("prefetch requires session, prefetch_slot_idx, and next_cycle_seed")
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
    hashes = _resolve_facade("model_weight_hashes_from_shared", model_weight_hashes_from_shared)(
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
