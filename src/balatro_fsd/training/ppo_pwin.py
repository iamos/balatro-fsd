"""Extracted PPO helper module: ``ppo_pwin`` (re-exported by ``ppo_trainer``)."""


import logging
import math
import os
from typing import Any

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from balatro_fsd.training.obs_versions import (  # noqa: E402
    TOKEN_GROUPS,
)
from balatro_fsd.training.policy_math import (  # noqa: E402
    PwinReplayCache,
    _uniform_subsample_indices,
    slice_token_inputs_for_model,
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
                block[f"group.{name}"] = np.asarray(groups[name][rows], dtype=np.float32)
        phys = getattr(buffer, "physics_summary", None)
        if phys is not None:
            block["physics_summary"] = np.asarray(phys[rows], dtype=np.float32)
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
            blocks = pending[e] if 0 <= e < min(n_envs_cache, len(pending)) else []
            n_rows = int(sum(PwinReplayCache._row_count(block) for block in blocks))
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
    global_t = torch.from_numpy(np.ascontiguousarray(replay_np["global"], dtype=np.float32))
    groups: list[torch.Tensor] = []
    for name in model.token_groups:
        key = f"group.{name}"
        if key not in replay_np:
            raise ValueError(f"pwin replay batch missing public group {name!r}")
        groups.append(torch.from_numpy(np.ascontiguousarray(replay_np[key], dtype=np.float32)))
    cat_t = torch.from_numpy(np.ascontiguousarray(replay_np["cat_ids"], dtype=np.int64))
    pad_t = torch.from_numpy(np.ascontiguousarray(replay_np["pad_mask"], dtype=bool))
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
            raise ValueError(f"pwin replay row_weights length {weights.shape[0]} != targets {n}")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("pwin replay row_weights must be finite and >= 0")
        out["weights"] = torch.from_numpy(np.ascontiguousarray(weights))
    if bool(getattr(model, "use_physics_skip", False)):
        phys = replay_np.get("physics_summary")
        if phys is None:
            raise ValueError("pwin replay batch missing physics_summary for skip model")
        out["physics_summary"] = torch.from_numpy(np.ascontiguousarray(phys, dtype=np.float32))
    return out


def _stage_pwin_replay_batch_to_device(
    replay_batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Stage CPU replay tensors once per cycle so microbatches slice on-device."""
    out: dict[str, Any] = {
        "global": replay_batch["global"].to(device=device, dtype=torch.float32),
        "groups": [g.to(device=device, dtype=torch.float32) for g in replay_batch["groups"]],
        "cat_ids": replay_batch["cat_ids"].to(device=device, dtype=torch.long),
        "pad_mask": replay_batch["pad_mask"].to(device=device, dtype=torch.bool),
        "targets": replay_batch["targets"].to(device=device, dtype=torch.float32),
    }
    if replay_batch.get("weights") is not None:
        out["weights"] = replay_batch["weights"].to(device=device, dtype=torch.float32)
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
        "global": replay_batch["global"]
        .index_select(0, idx)
        .to(device=device, dtype=torch.float32),
        "groups": [
            g.index_select(0, idx).to(device=device, dtype=torch.float32)
            for g in replay_batch["groups"]
        ],
        "cat_ids": replay_batch["cat_ids"].index_select(0, idx).to(device=device, dtype=torch.long),
        "pad_mask": replay_batch["pad_mask"]
        .index_select(0, idx)
        .to(device=device, dtype=torch.bool),
        "targets": targets.index_select(0, idx).to(device=device, dtype=torch.float32),
    }
    if replay_batch.get("weights") is not None:
        out["weights"] = (
            replay_batch["weights"].index_select(0, idx).to(device=device, dtype=torch.float32)
        )
    if replay_batch.get("physics_summary") is not None:
        out["physics_summary"] = (
            replay_batch["physics_summary"]
            .index_select(0, idx)
            .to(device=device, dtype=torch.float32)
        )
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

