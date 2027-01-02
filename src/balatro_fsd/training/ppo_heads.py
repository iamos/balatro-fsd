"""Extracted PPO helper module: ``ppo_heads`` (re-exported by ``ppo_trainer``)."""


import logging
import math
import os
from typing import Any

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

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
            module.weight.copy_(sample_w.to(device=module.weight.device, dtype=module.weight.dtype))
            if module.bias is not None:
                sample_b = _deterministic_sample_tensor(
                    module.bias.shape,
                    generator=gen,
                    low=-bound,
                    high=bound,
                )
                module.bias.copy_(sample_b.to(device=module.bias.device, dtype=module.bias.dtype))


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
            module.weight.copy_(sample_w.to(device=module.weight.device, dtype=module.weight.dtype))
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
    reset_calibration_heads_requested = bool(getattr(args, "reset_calibration_heads", False))
    freeze_policy_encoder_requested = bool(getattr(args, "freeze_policy_encoder", False))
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
                "[critic-reset] requested but model has no critic heads to reset; nothing reset",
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
        "reset_calibration_heads": bool(reset_meta.get("reset_calibration_heads", False)),
        "freeze_policy_encoder": bool(reset_meta.get("freeze_policy_encoder", False)),
        "critic_heads_reset": list(reset_meta.get("critic_heads_reset", [])),
        "calibration_heads_reset": list(reset_meta.get("calibration_heads_reset", [])),
    }
    if isinstance(cfg, dict):
        cfg.update(payload)
    if isinstance(online_state, dict):
        online_state.update(payload)
    return payload


def attach_training_aux_econ_head(model, device):
    head = nn.Sequential(nn.Linear(int(model.d_model), 64), nn.GELU(), nn.Linear(64, 3))
    for lin in (head[0], head[2]):
        nn.init.normal_(lin.weight, 0.0, 0.01)
        nn.init.zeros_(lin.bias)
    model.aux_econ_head = head.to(device)

    def _drop(_m, sd, _p, _meta):
        [sd.pop(k, None) for k in list(sd) if k.startswith("aux_econ_head.")]

    model.register_state_dict_post_hook(_drop)

