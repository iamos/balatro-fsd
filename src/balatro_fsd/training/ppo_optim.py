"""Extracted PPO helper module: ``ppo_optim`` (re-exported by ``ppo_trainer``)."""


import logging
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _resolve_facade(name: str, fallback: Any) -> Any:
    import sys

    facade = sys.modules.get("balatro_fsd.training.ppo_trainer")
    return getattr(facade, name, fallback) if facade is not None else fallback

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from balatro_fsd.training.token_model import (  # noqa: E402
    PHYSICS_SKIP_PARAM_PREFIXES,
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


def _validate_gate_lr(value: Any, *, name: str = "--v42-gate-lr") -> float | None:
    """Validate opt-in absolute LR for readout gate parameters (None = disabled)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    try:
        gate_lr = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}") from exc
    if not math.isfinite(gate_lr) or gate_lr < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return gate_lr


_validate_v42_gate_lr = _validate_gate_lr


def validate_gate_lr_arg(args: Any) -> float | None:
    """Validate CLI ``--v42-gate-lr`` (default None preserves legacy grouping)."""
    return _validate_gate_lr(getattr(args, "v42_gate_lr", None))


def _validate_base_weight_decay(value: Any) -> float:
    """Validate opt-in AdamW base weight decay (default 0.0 legacy)."""
    if isinstance(value, bool):
        raise ValueError(f"--weight-decay must be finite and >= 0, got {value!r}")
    try:
        wd = float(0.0 if value is None else value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"--weight-decay must be finite and >= 0, got {value!r}") from exc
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
        raise ValueError(f"--l2-init-coef must be finite and >= 0, got {value!r}") from exc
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
    return _validate_lr_mult(1.0 if raw is None else raw, "--macro-gate-lr-mult", allow_zero=False)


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
            if sk in out and isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(out[sk].shape):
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
        if isinstance(anchor_t, torch.Tensor) and tuple(anchor_t.shape) == tuple(param.shape):
            snap[id(param)] = anchor_t.detach().to(device=param.device, dtype=param.dtype).clone()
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
    return any(tok in ("norm", "ln", "emb", "embed", "embedding", "gate") for tok in tokens)


def _adamw_fused_enabled(device: torch.device, params: list[torch.nn.Parameter]) -> bool:
    """Enable fused AdamW on CUDA or on MPS when all trainable params are fp32/fp16."""
    if device.type == "cuda":
        return True
    if device.type == "mps":
        return all(p.dtype in (torch.float32, torch.float16) for p in params)
    return False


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
    """Create AdamW with optional physics-skip, p_win_calib_head, V41 adapter, and V42 differential LR/WD groups."""  # noqa: E501
    base_weight_decay = _validate_base_weight_decay(base_weight_decay)
    v42_backbone_lr_mult = _validate_lr_mult(
        v42_backbone_lr_mult, "--v42-backbone-lr-mult", allow_zero=True
    )
    v42_head_lr_mult = _validate_lr_mult(v42_head_lr_mult, "--v42-head-lr-mult", allow_zero=False)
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
            "skip",
            "macro_gate",
            "pwin",
            "v41_adapter",
            "v42_backbone",
            "v42_head",
            "v42_gate",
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
            float(skip_weight_decay) if skip_weight_decay is not None else float(base_weight_decay)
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


def asymmetric_sp_layer_prefixes(num_layers: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return dynamic S&P ``(lower_and_input_prefixes, final_layer_and_val_prefixes)``.

    For 4L models this matches ``V42_SP_L0_2_PREFIXES`` (L0..L2) and
    ``V42_SP_L3_VAL_PREFIXES`` (L3). For 6L+ models it keeps L0..L{N-2} in the
    lower/backbone tier and maps L{N-1} to the final/value tier so no layers are
    dropped from Shrink-and-Perturb.
    """
    n_layers = max(1, int(num_layers))
    lower_non_layer = tuple(p for p in V42_SP_L0_2_PREFIXES if not p.startswith("encoder.layers."))
    final_non_layer = tuple(
        p for p in V42_SP_L3_VAL_PREFIXES if not p.startswith("encoder.layers.")
    )
    lower_layers = tuple(f"encoder.layers.{i}." for i in range(max(1, n_layers - 1)))
    final_layer = (f"encoder.layers.{n_layers - 1}.",) if n_layers >= 2 else ()
    return (lower_layers + lower_non_layer, final_layer + final_non_layer)


v42_sp_layer_prefixes = asymmetric_sp_layer_prefixes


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
                torch.nn.init.kaiming_uniform_(w_init_cpu, a=math.sqrt(5), generator=gen)
            else:
                torch.nn.init.kaiming_uniform_(w_init_cpu, a=math.sqrt(5), generator=gen)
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
            ema_state_dict[k] = v.detach().to(device=target_dev, dtype=v.dtype).clone()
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


def lr_warmup_factor(local_cycle: int, warmup_cycles: int, min_frac: float = 0.1) -> float:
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
        except RuntimeError, NotImplementedError, TypeError:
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
                except AttributeError, RuntimeError:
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
        if not _resolve_facade("_ema_foreach_supported", _ema_foreach_supported)(device):
            for emas, srcs in groups.values():
                fallback.extend((ema, src, is_warm) for ema, src in zip(emas, srcs, strict=False))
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
                eff_d = d_warm if (use_warmup and warmup_keys and key in warmup_keys) else d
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
        plan = _build_ema_update_plan(ema_state_dict, model, warmup_keys=warmup_keys)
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

