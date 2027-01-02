"""Extracted PPO helper module: ``ppo_gae`` (re-exported by ``ppo_trainer``)."""


import logging
import math
import os
from typing import Any


def _resolve_facade(name: str, fallback: Any) -> Any:
    import sys

    facade = sys.modules.get("balatro_fsd.training.ppo_trainer")
    return getattr(facade, name, fallback) if facade is not None else fallback

_LOG = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from balatro_fsd.training.native_collector import (  # noqa: E402
    finalize_rollout_gae,
)
from balatro_fsd.training.obs_versions import (  # noqa: E402
    DEFAULT_OBS_VERSION,
)
from balatro_fsd.training.policy_math import (  # noqa: E402
    finalize_rollout_gae_arrays,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    model_uses_privileged_inputs,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    TokenRolloutBuffer,
    native_token_tensors,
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
        except TypeError, ValueError:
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
    truncated = np.asarray(truncated_2d, dtype=bool) if truncated_2d is not None else None
    if truncated is not None and truncated.shape != dones.shape:
        raise ValueError(f"truncated_2d shape {truncated.shape} != dones_2d shape {dones.shape}")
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
    fields.update(compute_fresh_episode_stats(episodes_finished, wins, cum_ep, cum_w))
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
    steering_final.update(compute_fresh_episode_stats(ep_final, wins_final, fdr_ep, fdr_w))
    return steering_final


def _public_value_baseline_enabled(model: Any, args: Any) -> bool:
    """Use public-state V_pub(s) as the GAE baseline for privileged critics."""
    return bool(
        model_uses_privileged_inputs(model) and bool(getattr(args, "public_value_baseline", True))
    )


def validate_public_baseline_source_args(args: Any) -> str:
    """Validate ``--public-baseline-source`` (collector reuse vs learner forward)."""
    raw = getattr(args, "public_baseline_source", DEFAULT_PUBLIC_BASELINE_SOURCE)
    source = DEFAULT_PUBLIC_BASELINE_SOURCE if raw in (None, "") else str(raw)
    if source not in PUBLIC_BASELINE_SOURCES:
        raise ValueError(
            f"--public-baseline-source must be one of {list(PUBLIC_BASELINE_SOURCES)}, got {raw!r}"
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
    async_ring_info["public_bootstrap_behavior_weight_generation"] = int(behavior_weight_generation)
    async_ring_info["public_baseline_learner_weight_generation"] = int(latest_published_generation)
    async_ring_info["public_baseline_weight_generation"] = (
        int(behavior_weight_generation) if reused else int(latest_published_generation)
    )
    async_ring_info["public_baseline_source"] = source
    async_ring_info["public_baseline_skipped_forward"] = skipped
    async_ring_info["public_bootstrap_lag_offset_cycles"] = 0 if reused else int(policy_lag_cycles)


def validate_wth_cli_args(args: Any) -> None:
    """Fail-fast validation for WT-H public-baseline/p_win replay CLI knobs."""
    consistency_raw = getattr(args, "public_private_consistency_coef", 0.0)
    consistency = 0.0 if consistency_raw is None else float(consistency_raw)
    if not math.isfinite(consistency) or consistency < 0.0:
        raise ValueError(
            f"--public-private-consistency-coef must be finite and >= 0, got {consistency_raw}"
        )
    max_ece_raw = getattr(args, "mc_pwin_adv_max_ece", None)
    if max_ece_raw is not None:
        max_ece = float(max_ece_raw)
        if not math.isfinite(max_ece) or max_ece < 0.0 or max_ece > 1.0:
            raise ValueError(
                f"--mc-pwin-adv-max-ece must be finite and in [0, 1], got {max_ece_raw}"
            )
    min_valid_raw = getattr(args, "mc_pwin_adv_min_valid", None)
    if min_valid_raw is not None:
        min_valid = int(min_valid_raw)
        if min_valid < 1:
            raise ValueError(f"--mc-pwin-adv-min-valid must be >= 1, got {min_valid_raw}")
    max_pending_raw = getattr(args, "pwin_replay_max_pending_per_env", 512)
    max_pending = 512 if max_pending_raw is None else int(max_pending_raw)
    if max_pending < 1:
        raise ValueError(f"--pwin-replay-max-pending-per-env must be >= 1, got {max_pending_raw}")
    max_rows_raw = getattr(args, "pwin_replay_max_rows", 4096)
    max_rows = 4096 if max_rows_raw is None else int(max_rows_raw)
    if max_rows < 1:
        raise ValueError(f"--pwin-replay-max-rows must be >= 1, got {max_rows_raw}")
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


def _collector_value_pub_baseline(buffer: Any, n: int) -> np.ndarray | None:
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
        raise ValueError(f"GAE finalize layout mismatch: n={n} n_envs={n_envs}")
    bootstrap_public: np.ndarray | None = None
    bootstrap_public_source: str | None = None
    public_baseline_source: str | None = None
    public_baseline_skipped_forward = False
    if public_baseline:
        collector_values: np.ndarray | None = None
        if requested_public_source == "collector":
            collector_values = _resolve_facade(
                "_collector_value_pub_baseline", _collector_value_pub_baseline
            )(buffer, n)
        if collector_values is not None:
            # Zero-extra-forward reuse: row V_pub was captured from the existing
            # collector action forward (same behavior weights generation as the
            # producer public tail bootstrap when async).
            baseline_values = collector_values
            public_baseline_source = "collector_reused"
            public_baseline_skipped_forward = True
        else:
            baseline_values = _resolve_facade(
                "collect_public_value_baseline", collect_public_value_baseline
            )(
                model, buffer, device=device, batch_size=batch_size
            )
            public_baseline_source = "learner_forward"
            public_baseline_skipped_forward = False
        bootstrap_public = _resolve_facade(
            "_collect_public_bootstrap_value", _collect_public_bootstrap_value
        )(model, rollout_state, device=device)
        if bootstrap_public is not None:
            bootstrap_public_source = "rollout_state"
        elif public_bootstrap_payload is not None:
            bootstrap_public = np.asarray(public_bootstrap_payload, dtype=np.float32).reshape(-1)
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
    bootstrap_used = bootstrap_public if bootstrap_public is not None else bootstrap
    truncated_raw = getattr(buffer, "truncated", None)
    truncated_arr = (
        np.asarray(truncated_raw[:n], dtype=bool).reshape(-1) if truncated_raw is not None else None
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
        np.asarray(phase_raw[:n], dtype=np.int64).reshape(-1) if phase_raw is not None else None
    )
    actions_raw = getattr(buffer, "actions", None)
    actions_arr = (
        np.asarray(actions_raw[:n], dtype=np.int64).reshape(-1) if actions_raw is not None else None
    )
    gae_lambda_combat = getattr(args, "gae_lambda_combat", None)
    gae_lambda_macro = getattr(args, "gae_lambda_macro", None)
    transition_split = bool(
        actions_arr is not None and (gae_lambda_combat is not None or gae_lambda_macro is not None)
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
            value_std_state=(dict(value_std_state) if value_std_state is not None else None),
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
            value_std_state=(dict(value_std_state) if value_std_state is not None else None),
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

