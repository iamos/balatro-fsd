"""Native Rust rollout collection, stake-bucket telemetry, and GAE finalization."""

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

from balatro_fsd._native import NativeHybridVecEnv
from balatro_fsd.env.hybrid_env import DEFAULT_REWARD_CONFIG
from balatro_fsd.training.encoder import (
    HYBRID_OBS_DIM,
    NUM_MACRO_ACTIONS,
)
from balatro_fsd.training.obs_versions import (
    DEFAULT_OBS_VERSION,
    ENTITY_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_dims_for_version,
    group_flat_dim_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (
    POINTER_ACT_PICK_PACK_ITEM,
    POINTER_ACT_USE_CONSUMABLE,
    POINTER_CARD_ENTITY_SLOTS,
    POINTER_CARD_MAX_STEPS,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    PRIV_DIM,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    model_uses_privileged_inputs,
)

# Pointer action types that select an entity slot (used for O(1) count rollup).
_POINTER_ENTITY_ACTION_TYPES: tuple[int, ...] = (5, 6, 7, 8, 11, 13, 14, 15)
_CARD_HAND_BIT_WEIGHTS: np.ndarray = (
    np.uint32(1) << np.arange(16, dtype=np.uint32)
)
_CARD_ENTITY_ACTION_TYPES: tuple[int, ...] = tuple(
    POINTER_ACT_USE_CONSUMABLE if idx < 4 else POINTER_ACT_PICK_PACK_ITEM
    for idx in range(POINTER_NUM_CARD_ENTITIES)
)


def _sanitize_unsatisfiable_card_entity_masks(
    action_type_mask_buf: np.ndarray,
    entity_mask_buf: np.ndarray,
    card_active_buf: np.ndarray,
    card_min_buf: np.ndarray,
    card_max_buf: np.ndarray,
    card_allowed_buf: np.ndarray,
    card_forced_buf: np.ndarray,
    *,
    pad_buf: np.ndarray | None = None,
) -> int:
    """Mask out pointer card-target entities whose target constraints are unsatisfiable.

    In Rust (`crates/balatro-core/src/pointer.rs::fill_card_meta`), cards such as Aura
    under Cerulean Bell (when the forced card already has an edition) or when no valid
    editionless targets remain can emit ``card_active=1``, ``card_min=1``, ``card_max=1``,
    and ``card_allowed_mask=0``. Rust's ``validated_pointer_card_targets`` unconditionally
    rejects every target mask for such an entity (including ``0``), crashing the batch
    step with ``ValueError: pointer card target count 0 outside 1..=1``.

    This helper preserves exact Pure-RL semantics: valid choices are never altered; only
    mathematically unsatisfiable ``(action_type, entity_slot)`` bits are cleared from
    ``entity_mask_buf`` (and from ``action_type_mask_buf`` if no entity remains for that
    action type), guarded so a row's overall action mask is never emptied. Because the
    sanitized masks are passed to both sampling and ``buffer.write_native_pointer_at``,
    collector and learner evaluate the identical masked distribution.
    """
    n_envs = int(card_active_buf.shape[0])
    if n_envs == 0:
        return 0
    active_bool = card_active_buf != 0
    if not active_bool.any():
        return 0

    if pad_buf is not None and pad_buf.ndim == 2 and pad_buf.shape[1] >= 17:
        hv_bool = pad_buf[:, 1:17] == 0
        hand_valid = (
            hv_bool.astype(np.uint32) * _CARD_HAND_BIT_WEIGHTS[None, :]
        ).sum(axis=1, dtype=np.uint32)
    else:
        hand_valid = np.full(n_envs, 0xFFFF, dtype=np.uint32)

    allowed = (card_allowed_buf & np.uint32(0xFFFF)) & hand_valid[:, None]
    forced = card_forced_buf & np.uint32(0xFFFF)
    min_k = card_min_buf
    max_k = card_max_buf
    selectable_cnt = np.bitwise_count(allowed)
    forced_cnt = np.bitwise_count(forced)
    unsat = active_bool & (
        (min_k > max_k)
        | (selectable_cnt < min_k)
        | ((forced & (~allowed)) != 0)
        | (forced_cnt > max_k)
    )
    if not unsat.any():
        return 0

    bad_rows, bad_meta = np.nonzero(unsat)
    masked_count = 0
    for row_i, meta_i in zip(bad_rows.tolist(), bad_meta.tolist(), strict=True):
        at = _CARD_ENTITY_ACTION_TYPES[meta_i]
        slot = POINTER_CARD_ENTITY_SLOTS[meta_i]
        ent_bit = np.uint64(1) << np.uint64(slot)
        cur_ent = np.uint64(entity_mask_buf[row_i, at])
        if (cur_ent & ent_bit) == 0:
            continue
        new_ent = cur_ent & (~ent_bit)
        cur_at = np.uint32(action_type_mask_buf[row_i])
        new_at = cur_at & (~(np.uint32(1) << np.uint32(at))) if new_ent == 0 else cur_at
        if new_at == 0:
            continue
        entity_mask_buf[row_i, at] = new_ent
        if new_at != cur_at:
            action_type_mask_buf[row_i] = new_at
        masked_count += 1
    return masked_count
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
    subset_entropy,
    subset_select_log_prob,
    teacher_logits_and_value,
    update_running_std,
    weights_hash,
)



from balatro_fsd.training.policy_math import (
    _score_and_select_active_subsets,
    compute_gae_2d,
)
from balatro_fsd.training.hardware import (
    apply_auto_hw_profile,
    detect_hardware_profile,
    finalize_hardware_args,
    resolve_auto_hw_profile,
)

def parse_stake_mixture(spec: str | None) -> list[tuple[int, float]] | None:
    """Parse ``--stake-mixture`` like ``"1:0.30,2-7:0.50,8:0.20"``.

    Each comma-separated entry is ``stake_or_range:weight``; a range ``a-b`` splits its
    weight evenly across stakes ``a..=b`` (all stakes must lie in ``1..=8``). Returns
    ``None`` when omitted/empty (fixed stake).
    """
    if spec is None or not str(spec).strip():
        return None
    entries: list[tuple[int, float]] = []
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid stake mixture entry {item!r} (expected stake:weight)")
        stake_spec, weight_spec = item.split(":", 1)
        weight = float(weight_spec)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"stake mixture weight must be > 0, got {weight} for {item!r}")
        stake_spec = stake_spec.strip()
        if "-" in stake_spec:
            lo_s, hi_s = stake_spec.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if not (1 <= lo <= hi <= 8):
                raise ValueError(f"stake range out of bounds in {item!r} (must be within 1..8)")
            stakes = list(range(lo, hi + 1))
        else:
            lo = hi = int(stake_spec)
            if not (1 <= lo <= 8):
                raise ValueError(f"stake out of bounds in {item!r} (must be within 1..8)")
            stakes = [lo]
        share = weight / float(len(stakes))
        for stake in stakes:
            entries.append((int(stake), float(share)))
    if not entries:
        return None
    total = sum(w for _, w in entries)
    if total <= 0.0:
        raise ValueError("stake mixture weights must sum to > 0")
    return entries


_STAKE_BUCKET_KEYS = ("white_1", "mid_2_7", "gold_8")


def _empty_stake_bucket_totals() -> dict[str, dict[str, float]]:
    return {
        key: {"episodes": 0.0, "wins": 0.0, "ante_sum": 0.0}
        for key in _STAKE_BUCKET_KEYS
    }


def _stake_bucket_totals(steering: dict[str, Any]) -> dict[str, dict[str, float]]:
    buckets = steering.get("by_stake_bucket") or {}
    totals: dict[str, dict[str, float]] = {}
    for key in _STAKE_BUCKET_KEYS:
        metric = buckets.get(key) or {}
        episodes = float(metric.get("episodes", 0.0) or 0.0)
        wins = float(metric.get("wins", 0.0) or 0.0)
        mean_ante = float(metric.get("mean_ante", 0.0) or 0.0)
        totals[key] = {
            "episodes": episodes,
            "wins": wins,
            "ante_sum": mean_ante * episodes,
        }
    return totals


def _stake_cycle_telemetry(
    prev: dict[str, dict[str, float]],
    curr: dict[str, dict[str, float]],
) -> dict[str, dict[str, Any]]:
    """Per-cycle White/Mid/Gold deltas from the env's cumulative steering counters."""
    out: dict[str, dict[str, Any]] = {}
    for key in _STAKE_BUCKET_KEYS:
        c = curr[key]
        p = prev[key]
        episodes = max(0.0, c["episodes"] - p["episodes"])
        wins = max(0.0, c["wins"] - p["wins"])
        ante_sum = max(0.0, c["ante_sum"] - p["ante_sum"])
        out[key] = {
            "episodes": int(round(episodes)),
            "wins": int(round(wins)),
            "win_rate_pct": round(100.0 * wins / episodes, 3) if episodes > 0 else 0.0,
            "mean_ante": round(ante_sum / episodes, 3) if episodes > 0 else 0.0,
        }
    return out


def load_config_file(path: Path | None) -> tuple[dict[str, float], dict[str, Any]]:
    """Load an optional reward/PPO JSON config file.

    ``None`` or a missing path keeps the documented optional-file semantics and
    returns ``({}, {})``. Existing files with corrupt JSON, a non-object root,
    malformed ``reward_config``/``ppo`` sections, or non-finite reward numbers
    fail fast with a file-context ``ValueError``.
    """
    if path is None:
        return {}, {}
    p = Path(path)
    if not p.exists():
        return {}, {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"invalid config JSON {p.name}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            f"invalid config JSON {p.name}: root must be an object, "
            f"got {type(raw).__name__}"
        )
    if "reward_config" in raw and raw["reward_config"] is not None:
        reward = raw["reward_config"]
        if not isinstance(reward, dict):
            raise ValueError(
                f"invalid config JSON {p.name}: 'reward_config' must be an object, "
                f"got {type(reward).__name__}"
            )
    else:
        reward = raw.get("reward_config")
        if not isinstance(reward, dict):
            reward = raw
    ppo_raw = raw.get("ppo")
    if ppo_raw is None:
        ppo: dict[str, Any] = {}
    elif isinstance(ppo_raw, dict):
        ppo = ppo_raw
    else:
        raise ValueError(
            f"invalid config JSON {p.name}: 'ppo' must be an object, "
            f"got {type(ppo_raw).__name__}"
        )
    reward_out: dict[str, float] = {}
    for key, value in reward.items():
        if isinstance(value, (int, float)):
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"invalid config JSON {p.name}: reward_config[{key!r}] must be "
                    f"finite, got {value!r}"
                )
            reward_out[str(key)] = numeric
    return reward_out, ppo


def load_hard_seeds(path: Path | None) -> list[str] | None:
    if path is None or not Path(path).exists():
        return None
    seeds = [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    return seeds or None


def rotate_hard_seeds(
    hard_seeds: list[str] | None,
    cycle_global: int,
    n_envs: int,
) -> list[str] | None:
    """Rotate the hard-seed order once per persistent rollout env run.

    A persistent native vector env keeps incrementing `episode_counter` across cycles,
    so the hard-seed index advances continuously through the whole pool. Rotating by
    `cycle_global * n_envs` at creation time keeps resumed runs on a fresh slice.
    """
    if not hard_seeds:
        return hard_seeds
    offset = (int(cycle_global) * max(1, int(n_envs))) % len(hard_seeds)
    if offset == 0:
        return list(hard_seeds)
    return list(hard_seeds[offset:]) + list(hard_seeds[:offset])


def native_outcome_seed(
    cycle_prefix: str,
    env_rank: int,
    episode_counter: int,
    hard_seeds: list[str] | None,
) -> str:
    """Mirror Rust `HybridVecEnvCore::reset` seed selection for outcome labels.

    The Rust vector env offsets hard-seed slots by environment rank so only 1/4 of
    concurrent envs replay a hard seed on any given episode and hard-seed indices stay
    distinct across ranks.
    """
    hard_pos = episode_counter + env_rank
    if hard_seeds and hard_pos % 4 == 0:
        return hard_seeds[((hard_pos // 4) + env_rank) % len(hard_seeds)]
    return f"{cycle_prefix}W{env_rank}_{episode_counter}"


def make_teacher(args: argparse.Namespace, device: torch.device) -> Any:
    from sb3_contrib import MaskablePPO

    teacher = MaskablePPO.load(str(getattr(args, "teacher", "artifacts/mlp_v2_pbt_champion.zip")), device=device)
    teacher.policy.eval()
    for p in teacher.policy.parameters():
        p.requires_grad_(False)
    return teacher.policy


class NativeTokenRolloutState:
    """Persistent native vector-env + zero-copy buffers shared across PPO cycles.

    Recreating `NativeHybridVecEnv` (or calling `reset_all_tokens_into`) every rollout
    cycle discards every unfinished episode after 128 steps, so PPO never observes full
    games, terminal win rewards, or late-ante states. Keeping this state alive lets the
    Rust auto-reset continue each environment's game exactly like a standard VecEnv.
    """

    def __init__(
        self,
        *,
        n_envs: int,
        n_threads: int,
        stake: int,
        seed_prefix: str,
        max_steps: int,
        reward_mode: str,
        reward_cfg: dict[str, float],
        hard_seeds: list[str] | None,
        stop_on_win: bool = False,
        stake_mixture: list[tuple[int, float]] | None = None,
        enable_subset_scorer: bool = False,
        pointer_mode: bool = False,
        optimize_order: bool = False,
        obs_version: str = DEFAULT_OBS_VERSION,
        deck: str = "b_red",
        back: str | None = None,
        fdr_mix_ratio: float = 0.0,
        fdr_min_ante: int = 2,
        fdr_max_ante: int = 5,
        fdr_ring_cap: int = 512,
        fdr_max_replays: int = 4,
        deck_mixture: list[tuple[str, float]] | None = None,
        fdr_weighted_selection: bool = False,
        use_physics_skip: bool = False,
        physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    ) -> None:
        self.obs_version = normalize_obs_version(obs_version)
        self.use_physics_skip = bool(use_physics_skip)
        self.physics_skip_dim = (
            int(physics_skip_dim) if self.use_physics_skip else 0
        )
        if self.use_physics_skip and self.physics_skip_dim != PHYSICS_SUMMARY_DIM:
            raise ValueError(
                f"NativeHybridVecEnv physics_summary requires physics_skip_dim=="
                f"{PHYSICS_SUMMARY_DIM}, got {self.physics_skip_dim}"
            )
        self.deck = str(deck or "b_red")
        self.back = None if back is None else str(back)
        self.fdr_mix_ratio = float(fdr_mix_ratio)
        self.fdr_min_ante = int(fdr_min_ante)
        self.fdr_max_ante = int(fdr_max_ante)
        self.fdr_ring_cap = int(fdr_ring_cap)
        self.fdr_max_replays = int(fdr_max_replays)
        self.deck_mixture = (
            [(str(k), float(w)) for k, w in deck_mixture] if deck_mixture else None
        )
        self.fdr_weighted_selection = bool(fdr_weighted_selection)
        self.global_token_dim = global_token_dim_for_version(self.obs_version)
        self.group_dims = group_dims_for_version(self.obs_version)
        self.group_flat_dim = group_flat_dim_for_version(self.obs_version)
        self.n_envs = max(1, int(n_envs))
        self.env_prefix = str(seed_prefix)
        self.hard_seeds = list(hard_seeds) if hard_seeds else None
        self.stop_on_win = bool(stop_on_win)
        self.stake_mixture = list(stake_mixture) if stake_mixture else None
        self.enable_subset_scorer = bool(enable_subset_scorer)
        self.pointer_mode = bool(pointer_mode)
        if self.pointer_mode and not self.enable_subset_scorer:
            raise ValueError("pointer_mode requires enable_subset_scorer")
        self.optimize_order = bool(optimize_order)
        self.obs = np.empty((self.n_envs, HYBRID_OBS_DIM), dtype=np.float32)
        self.masks = np.empty((self.n_envs, NUM_MACRO_ACTIONS), dtype=np.uint8)
        self.rewards = np.empty((self.n_envs,), dtype=np.float32)
        self.dones = np.empty((self.n_envs,), dtype=np.uint8)
        self.global_buf = np.empty((self.n_envs, self.global_token_dim), dtype=np.float32)
        self.group_buf = np.empty((self.n_envs, self.group_flat_dim), dtype=np.float32)
        self.cat_buf = np.empty(
            (self.n_envs, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64
        )
        self.pad_buf = np.empty((self.n_envs, TOKEN_SEQ_LEN), dtype=np.uint8)
        # Training-only asymmetric critic buffer (never fed to the actor).
        self.priv_buf = np.empty((self.n_envs, PRIV_DIM), dtype=np.float32)
        if self.use_physics_skip:
            self.physics_summary_buf = np.zeros(
                (self.n_envs, self.physics_skip_dim), dtype=np.float32
            )
        if self.enable_subset_scorer:
            self.play_masks = np.empty((self.n_envs, SUBSET_MAX), dtype=np.uint16)
            self.play_feats = np.empty(
                (self.n_envs, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
            )
            self.play_counts = np.empty((self.n_envs,), dtype=np.int32)
            self.disc_masks = np.empty((self.n_envs, SUBSET_MAX), dtype=np.uint16)
            self.disc_feats = np.empty(
                (self.n_envs, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
            )
            self.disc_counts = np.empty((self.n_envs,), dtype=np.int32)
        if self.pointer_mode:
            self.action_type_mask_buf = np.empty((self.n_envs,), dtype=np.uint32)
            self.entity_mask_buf = np.empty(
                (self.n_envs, POINTER_NUM_ACTION_TYPES), dtype=np.uint64
            )
            self.card_active_buf = np.zeros(
                (self.n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
            )
            self.card_min_buf = np.zeros(
                (self.n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
            )
            self.card_max_buf = np.zeros(
                (self.n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
            )
            self.card_allowed_buf = np.zeros(
                (self.n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32
            )
            self.card_forced_buf = np.zeros(
                (self.n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32
            )
        self.episode_counters = np.zeros(self.n_envs, dtype=np.int64)
        self.env = NativeHybridVecEnv(
            n_envs=self.n_envs,
            n_threads=int(n_threads),
            stake=int(stake),
            seed_prefix=self.env_prefix,
            max_steps=int(max_steps),
            reward_mode=reward_mode,
            reward_config_json=json.dumps(reward_cfg or DEFAULT_REWARD_CONFIG),
            hard_seeds=self.hard_seeds,
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=self.stop_on_win,
            stake_mixture=[(int(s), float(w)) for s, w in (self.stake_mixture or [])] or None,
            optimize_order=self.optimize_order,
            obs_version=self.obs_version,
            deck=self.deck,
            back=self.back,
            fdr_mix_ratio=self.fdr_mix_ratio,
            fdr_min_ante=self.fdr_min_ante,
            fdr_max_ante=self.fdr_max_ante,
            fdr_ring_cap=self.fdr_ring_cap,
            fdr_max_replays=self.fdr_max_replays,
            deck_mixture=self.deck_mixture,
            fdr_weighted_selection=self.fdr_weighted_selection,
        )
        if hasattr(self.env, "reset_all_priv_into"):
            reset_kwargs: dict[str, Any] = {}
            if self.use_physics_skip:
                reset_kwargs["physics_summary"] = self.physics_summary_buf
            self.env.reset_all_priv_into(
                self.obs,
                self.masks,
                self.global_buf,
                self.group_buf,
                self.cat_buf.reshape(self.n_envs, -1),
                self.pad_buf,
                self.priv_buf,
                **reset_kwargs,
            )
        else:
            self.env.reset_all_tokens_into(
                self.obs,
                self.masks,
                self.global_buf,
                self.group_buf,
                self.cat_buf.reshape(self.n_envs, -1),
                self.pad_buf,
            )


def finalize_rollout_gae(
    buffer: TokenRolloutBuffer,
    *,
    n_envs: int,
    steps_per_env: int,
    bootstrap: np.ndarray,
    gamma: float,
    gae_lambda: float,
    gae_lambda_combat: float | None = None,
    gae_lambda_macro: float | None = None,
    value_std: float = 1.0,
    value_std_state: dict[str, Any] | None = None,
    value_std_min: float = 1.0e-3,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute MC-return scale update + GAE from raw transitions on the learner side."""
    env_n = int(n_envs)
    steps = int(steps_per_env)
    n = int(buffer.size)
    if env_n <= 0 or steps <= 0 or n != env_n * steps:
        raise ValueError(
            f"GAE layout mismatch: size={n} n_envs={env_n} steps_per_env={steps}"
        )
    boot = np.asarray(bootstrap, dtype=np.float32).reshape(-1)
    if boot.shape[0] != env_n:
        raise ValueError(
            f"bootstrap length mismatch: got {boot.shape[0]}, expected {env_n}"
        )
    values = buffer.values[:n].astype(np.float32)
    dones_bool = buffer.dones[:n].astype(bool, copy=False)
    truncated_attr = getattr(buffer, "truncated", None)
    if truncated_attr is not None:
        truncated_bool = np.asarray(truncated_attr[:n], dtype=bool)
        if truncated_bool.shape != dones_bool.shape:
            raise ValueError(
                f"truncated mask shape {truncated_bool.shape} != dones shape "
                f"{dones_bool.shape}"
            )
    else:
        # Backward compatibility for legacy buffers without per-step truncation.
        truncated_bool = np.zeros(n, dtype=bool)
    values_2d = values.reshape(env_n, steps)
    dones_2d = dones_bool.reshape(env_n, steps)
    truncated_2d = truncated_bool.reshape(env_n, steps)
    # TimeLimit truncation is not a true terminal: bootstrap V(s') from the next
    # recorded value (or rollout-tail bootstrap) instead of zeroing the TD target.
    # Episode-boundary recursion is still cut at every done/truncated step because the
    # next row belongs to a new auto-reset episode.
    terminal_2d = dones_2d & ~truncated_2d
    next_2d = np.zeros_like(values_2d)
    if steps > 1:
        next_2d[:, :-1] = np.where(terminal_2d[:, :-1], 0.0, values_2d[:, 1:])
    next_2d[:, -1] = np.where(terminal_2d[:, -1], 0.0, boot)
    if truncated_2d.any():
        trunc_vals_attr = getattr(buffer, "truncated_values", None)
        if trunc_vals_attr is not None:
            trunc_vals = np.asarray(trunc_vals_attr[:n], dtype=np.float32)
            if trunc_vals.shape != dones_bool.shape:
                raise ValueError(
                    f"truncated_values shape {trunc_vals.shape} != dones shape "
                    f"{dones_bool.shape}"
                )
            trunc_vals_2d = trunc_vals.reshape(env_n, steps)
            use_trunc_val = truncated_2d & np.isfinite(trunc_vals_2d)
            trunc_valid_attr = getattr(buffer, "truncated_values_valid", None)
            if trunc_valid_attr is not None:
                trunc_valid = np.asarray(trunc_valid_attr[:n], dtype=bool)
                if trunc_valid.shape != dones_bool.shape:
                    raise ValueError(
                        f"truncated_values_valid shape {trunc_valid.shape} != dones shape "
                        f"{dones_bool.shape}"
                    )
                use_trunc_val = use_trunc_val & trunc_valid.reshape(env_n, steps)
            if use_trunc_val.any():
                next_2d = np.where(use_trunc_val, trunc_vals_2d, next_2d)
    gae_dones = dones_2d.copy()
    gae_dones[:, -1] = True
    value_std_used = float(value_std)
    mc_return_std: float | None = None
    if value_std_state is not None:
        # Estimate the raw (un-normalized) discounted-return scale with a
        # zero-bootstrap Monte-Carlo return so a fresh random critic cannot
        # contaminate the reward scale with untrained value noise.
        raw_rewards = buffer.rewards[:n].astype(np.float32, copy=False)
        mc_returns = np.zeros(n, dtype=np.float32)
        future = np.zeros(env_n, dtype=np.float32)
        env_rows = np.arange(env_n, dtype=np.int64) * steps
        for t in range(steps - 1, -1, -1):
            idx_t = env_rows + t
            g_t = raw_rewards[idx_t] + np.where(
                dones_2d[:, t], 0.0, float(gamma) * future
            )
            mc_returns[idx_t] = g_t
            future = g_t.astype(np.float32, copy=False)
        mc_return_std = float(np.std(mc_returns))
        value_std_used = update_running_std(
            value_std_state, mc_returns, min_std=float(value_std_min)
        )
    rewards_norm = (buffer.rewards[:n] / float(value_std_used)).astype(np.float32)
    split_phase_idx = (
        buffer.phase_idx[:n].reshape(n_envs, steps_per_env)
        if (gae_lambda_combat is not None or gae_lambda_macro is not None)
        else None
    )
    adv_2d, ret_2d = compute_gae_2d(
        rewards_norm.reshape(n_envs, steps_per_env),
        values.reshape(n_envs, steps_per_env),
        gae_dones,
        next_2d.astype(np.float32, copy=False),
        gamma=gamma,
        gae_lambda=gae_lambda,
        phase_idx=split_phase_idx,
        gae_lambda_combat=gae_lambda_combat,
        gae_lambda_macro=gae_lambda_macro,
    )
    advantages = adv_2d.reshape(-1)
    returns = ret_2d.reshape(-1)
    stats: dict[str, Any] = {
        "returns_mean_norm": round(float(np.mean(returns)), 6) if n else 0.0,
        "returns_std_norm": round(float(np.std(returns)), 6) if n else 0.0,
        "value_std_used": round(float(value_std_used), 9),
        "mc_return_std": (
            round(float(mc_return_std), 9) if mc_return_std is not None else None
        ),
        "value_std_state": (
            {k: float(v) for k, v in value_std_state.items()}
            if value_std_state is not None
            else None
        ),
    }
    return advantages, returns, stats


def _decode_terminal_token_batch(
    payloads: list[dict[str, Any]],
    *,
    obs_version: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    str,
]:
    """Decode Rust ``info["terminal_token_obs"]`` raw byte dicts into contiguous arrays."""
    if not payloads:
        raise ValueError("payloads must be non-empty")
    first_ver = normalize_obs_version(payloads[0].get("obs_version", obs_version))
    expected_g_dim = global_token_dim_for_version(first_ver)
    expected_grp_dim = group_flat_dim_for_version(first_ver)
    expected_cat_count = ENTITY_SLOTS * NUM_CAT_FIELDS

    globals_list: list[np.ndarray] = []
    groups_list: list[np.ndarray] = []
    cats_list: list[np.ndarray] = []
    pads_list: list[np.ndarray] = []
    phys_list: list[np.ndarray] = []
    priv_list: list[np.ndarray] = []
    all_have_priv = True

    for p in payloads:
        ver = normalize_obs_version(p.get("obs_version", first_ver))
        if ver != first_ver:
            raise ValueError(
                f"mixed terminal_token_obs versions in batch: {ver!r} != {first_ver!r}"
            )
        p_g_dim = int(p.get("global_dim", expected_g_dim))
        p_grp_dim = int(p.get("group_flat_dim", expected_grp_dim))
        if p_g_dim != expected_g_dim or p_grp_dim != expected_grp_dim:
            raise ValueError(
                f"terminal_token_obs dims mismatch for {first_ver!r}: "
                f"got ({p_g_dim}, {p_grp_dim}), expected ({expected_g_dim}, {expected_grp_dim})"
            )
        g_arr = np.frombuffer(p["global"], dtype=np.float32)
        if g_arr.shape != (expected_g_dim,):
            raise ValueError(
                f"terminal_token_obs global shape {g_arr.shape} != ({expected_g_dim},)"
            )
        grp_arr = np.frombuffer(p["group_feats"], dtype=np.float32)
        if grp_arr.shape != (expected_grp_dim,):
            raise ValueError(
                f"terminal_token_obs group_feats shape {grp_arr.shape} != ({expected_grp_dim},)"
            )
        cat_arr = np.frombuffer(p["cat_ids"], dtype=np.int64)
        if cat_arr.shape != (expected_cat_count,):
            raise ValueError(
                f"terminal_token_obs cat_ids shape {cat_arr.shape} != ({expected_cat_count},)"
            )
        pad_arr = np.frombuffer(p["pad_mask"], dtype=np.uint8)
        if pad_arr.shape != (TOKEN_SEQ_LEN,):
            raise ValueError(
                f"terminal_token_obs pad_mask shape {pad_arr.shape} != ({TOKEN_SEQ_LEN},)"
            )
        phys_raw = p.get("physics_summary")
        if phys_raw is None:
            phys_arr = np.zeros((PHYSICS_SUMMARY_DIM,), dtype=np.float32)
        else:
            phys_arr = np.frombuffer(phys_raw, dtype=np.float32)
            if phys_arr.shape != (PHYSICS_SUMMARY_DIM,):
                raise ValueError(
                    f"terminal_token_obs physics_summary shape {phys_arr.shape} "
                    f"!= ({PHYSICS_SUMMARY_DIM},)"
                )
        priv_raw = p.get("privileged")
        if priv_raw is None:
            all_have_priv = False
        elif all_have_priv:
            priv_arr = np.frombuffer(priv_raw, dtype=np.float32)
            if priv_arr.shape != (PRIV_DIM,):
                raise ValueError(
                    f"terminal_token_obs privileged shape {priv_arr.shape} != ({PRIV_DIM},)"
                )
            priv_list.append(priv_arr)

        globals_list.append(g_arr)
        groups_list.append(grp_arr)
        cats_list.append(cat_arr.reshape(ENTITY_SLOTS, NUM_CAT_FIELDS))
        pads_list.append(pad_arr)
        phys_list.append(phys_arr)

    return (
        np.stack(globals_list, axis=0),
        np.stack(groups_list, axis=0),
        np.stack(cats_list, axis=0),
        np.stack(pads_list, axis=0),
        np.stack(phys_list, axis=0),
        np.stack(priv_list, axis=0) if (all_have_priv and len(priv_list) == len(payloads)) else None,
        first_ver,
    )


def _evaluate_truncated_token_values(
    *,
    model: nn.Module,
    captures: list[tuple[int, dict[str, Any]]],
    total_steps: int,
    device: torch.device,
    obs_version: str,
    use_priv: bool,
    public_value_bootstrap: bool,
    model_use_skip: bool,
) -> np.ndarray:
    """Evaluate fp32 critic V(s_final_truncated) for captured pre-reset token payloads."""
    truncated_values = np.full(int(total_steps), np.nan, dtype=np.float32)
    if not captures:
        return truncated_values
    need_priv_input = bool(use_priv and not public_value_bootstrap)
    if need_priv_input:
        valid_captures = [
            (row_idx, payload)
            for row_idx, payload in captures
            if payload.get("privileged") is not None
        ]
    else:
        valid_captures = captures
    if not valid_captures:
        return truncated_values

    row_indices = np.fromiter(
        (row_idx for row_idx, _ in valid_captures),
        dtype=np.int64,
        count=len(valid_captures),
    )
    payloads = [payload for _, payload in valid_captures]
    g_np, grp_np, cat_np, pad_np, phys_np, priv_np, tok_ver = (
        _decode_terminal_token_batch(payloads, obs_version=obs_version)
    )
    g_t, groups_t, cats_t, pad_t = native_token_tensors(
        g_np,
        grp_np,
        cat_np,
        pad_np,
        device=device,
        obs_version=tok_ver,
    )
    kwargs: dict[str, Any] = {
        "privileged": (
            torch.from_numpy(np.ascontiguousarray(priv_np, dtype=np.float32)).to(device)
            if (need_priv_input and priv_np is not None)
            else None
        ),
        "compute_aux_heads": False,
    }
    if getattr(model, "policy_head_mode", "") == "pointer_v1":
        kwargs["compute_pointer_entity"] = False
    if model_use_skip:
        kwargs["physics_summary"] = torch.from_numpy(
            np.ascontiguousarray(phys_np, dtype=np.float32)
        ).to(device)

    was_training = bool(getattr(model, "training", False))
    has_bf16_attr = hasattr(model, "use_bf16_autocast")
    prev_bf16 = getattr(model, "use_bf16_autocast", None)
    model.eval()
    if has_bf16_attr:
        model.use_bf16_autocast = False
    try:
        with torch.no_grad():
            out = model(g_t, groups_t, cats_t, pad_t, **kwargs)
            val_t = (
                out.get("value_pub", out["value"])
                if public_value_bootstrap
                else out["value"]
            )
            vals_np = (
                val_t.reshape(-1).float().detach().cpu().numpy().astype(np.float32, copy=False)
            )
    finally:
        if has_bf16_attr:
            model.use_bf16_autocast = prev_bf16
        if was_training:
            model.train()

    truncated_values[row_indices] = vals_np
    return truncated_values


def _fuse_int_float_d2h(
    int_tensors: list[torch.Tensor],
    flt_tensors: list[torch.Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Fused one-sync D2H for bounded int rows + float32 rows.

    Int rows (entity slots, card masks, subset indices) are all <= 2**24 so
    they are represented exactly in float32; stacking all rows as float32 gives
    one D2H sync and preserves float32 rows value-exactly without device dtype
    views. Int rows are cast back to int64 on CPU.
    """
    int_rows = len(int_tensors)
    parts = [t.float().reshape(-1) for t in int_tensors]
    parts.extend(t.float().reshape(-1) for t in flt_tensors)
    fused_np = torch.stack(parts, dim=0).detach().cpu().numpy()
    int_np = fused_np[:int_rows].astype(np.int64)
    flt_np = fused_np[int_rows:].astype(np.float32, copy=False)
    return int_np, flt_np


def _extract_public_value_for_capture(
    out: dict[str, Any], *, privileged_passed: bool
) -> torch.Tensor | None:
    """Return public V_pub from an already-computed action forward, or None.

    - Dual privileged critics expose ``out["value_pub"]`` (computed from the
      public features/head only, regardless of whether ``privileged`` was passed).
    - Only when the forward received ``privileged=None`` is ``out["value"]``
      guaranteed public; a legacy privileged critic forward with privileged
      features passed returns private ``out["value"]`` and MUST NOT be captured.
    """
    value_pub = out.get("value_pub")
    if value_pub is not None:
        return value_pub
    if not privileged_passed:
        value = out.get("value")
        if value is not None:
            return value
    return None


def collect_rollout_native(
    *,
    model: Any,
    teacher_policy: Any | None,
    device: torch.device,
    teacher_device: torch.device,
    n_envs: int,
    n_threads: int,
    rollout_steps: int,
    cycle_prefix: str,
    stake: int,
    max_steps: int,
    reward_mode: str,
    reward_cfg: dict[str, float],
    action_mode: str,
    generator: torch.Generator,
    value_std: float,
    gamma: float,
    gae_lambda: float,
    gae_lambda_combat: float | None = None,
    gae_lambda_macro: float | None = None,
    hard_seeds: list[str] | None = None,
    state: NativeTokenRolloutState | None = None,
    stop_on_win: bool = False,
    stake_mixture: list[tuple[int, float]] | None = None,
    pin_buffer: bool = False,
    enable_subset_scorer: bool = False,
    pointer_mode: bool = False,
    optimize_order: bool = False,
    obs_version: str = DEFAULT_OBS_VERSION,
    deck: str = "b_red",
    back: str | None = None,
    value_std_state: dict[str, Any] | None = None,
    value_std_min: float = 1.0e-3,
    buffer_override: TokenRolloutBuffer | None = None,
    defer_gae: bool = False,
    public_value_bootstrap: bool = False,
    capture_value_pub: bool = False,
    profile_collector: bool = False,
    fixed_buckets: bool = False,
    fdr_mix_ratio: float = 0.0,
    fdr_min_ante: int = 2,
    fdr_max_ante: int = 5,
    fdr_ring_cap: int = 512,
    fdr_max_replays: int = 4,
    deck_mixture: list[tuple[str, float]] | None = None,
    fdr_weighted_selection: bool = False,
    use_physics_skip: bool | None = None,
    physics_skip_dim: int | None = None,
) -> tuple[TokenRolloutBuffer, np.ndarray, np.ndarray, dict[str, Any]]:
    """Parallel token rollout collector backed by `NativeHybridVecEnv` zero-copy buffers.

    Rows are written env-major (`idx = env * steps_per_env + t`) so each environment's
    transitions are contiguous for GAE; the native Rust pool fills `obs_v4`, masks, token
    features/catalog IDs/pad mask and rewards/dones for all envs in one call per step.
    Pass a persistent ``state`` from the trainer loop so unfinished episodes continue
    across rollout cycles; without it a fresh env is created and reset (one-shot use).
    """
    model_use_skip = bool(getattr(model, "use_physics_skip", False))
    if use_physics_skip is not None and bool(use_physics_skip) != model_use_skip:
        raise ValueError(
            "use_physics_skip does not match model.use_physics_skip"
        )
    model_skip_dim = (
        int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
        if model_use_skip
        else 0
    )
    if physics_skip_dim is not None and model_use_skip and int(physics_skip_dim) != model_skip_dim:
        raise ValueError(
            f"physics_skip_dim mismatch: requested {physics_skip_dim}, model {model_skip_dim}"
        )
    if state is None:
        state = NativeTokenRolloutState(
            n_envs=n_envs,
            n_threads=n_threads,
            stake=stake,
            seed_prefix=cycle_prefix,
            max_steps=max_steps,
            reward_mode=reward_mode,
            reward_cfg=reward_cfg,
            hard_seeds=hard_seeds,
            stop_on_win=stop_on_win,
            stake_mixture=stake_mixture,
            enable_subset_scorer=enable_subset_scorer,
            pointer_mode=pointer_mode,
            optimize_order=optimize_order,
            obs_version=obs_version,
            deck=deck,
            back=back,
            fdr_mix_ratio=fdr_mix_ratio,
            fdr_min_ante=fdr_min_ante,
            fdr_max_ante=fdr_max_ante,
            fdr_ring_cap=fdr_ring_cap,
            fdr_max_replays=fdr_max_replays,
            deck_mixture=deck_mixture,
            fdr_weighted_selection=fdr_weighted_selection,
            use_physics_skip=model_use_skip,
            physics_skip_dim=model_skip_dim or PHYSICS_SUMMARY_DIM,
        )
    elif normalize_obs_version(state.obs_version) != normalize_obs_version(obs_version):
        raise RuntimeError(
            f"obs_version mismatch: rollout state uses {state.obs_version!r} but "
            f"collector requested {normalize_obs_version(obs_version)!r}"
        )
    if bool(getattr(state, "use_physics_skip", False)) != model_use_skip:
        raise RuntimeError(
            "rollout state use_physics_skip does not match model.use_physics_skip"
        )
    if model_use_skip and int(getattr(state, "physics_skip_dim", 0)) != model_skip_dim:
        raise RuntimeError(
            "rollout state physics_skip_dim does not match model.physics_skip_dim"
        )
    use_subset = bool(enable_subset_scorer or state.enable_subset_scorer)
    use_pointer = bool(pointer_mode or getattr(state, "pointer_mode", False))
    if use_pointer and not use_subset:
        raise ValueError("pointer rollout collection requires enable_subset_scorer")
    if model_use_skip and not use_pointer:
        raise ValueError("use_physics_skip requires pointer rollout collection")
    n_envs = state.n_envs
    steps_per_env = max(1, int(rollout_steps) // n_envs)
    total_steps = steps_per_env * n_envs
    if buffer_override is not None:
        buffer = buffer_override
        if int(buffer.capacity) < int(total_steps):
            raise ValueError(
                f"shared rollout slot capacity {buffer.capacity} < total_steps {total_steps}"
            )
        if (
            bool(buffer.enable_subset_scorer) != bool(use_subset)
            or bool(buffer.pointer_mode) != bool(use_pointer)
            or normalize_obs_version(buffer.obs_version)
            != normalize_obs_version(obs_version)
            or bool(getattr(buffer, "use_physics_skip", False)) != model_use_skip
            or (model_use_skip and int(getattr(buffer, "physics_skip_dim", 0)) != model_skip_dim)
        ):
            raise ValueError("shared rollout slot layout flags/version mismatch")
        buffer.size = 0
    else:
        buffer = TokenRolloutBuffer(
            total_steps,
            pin_memory=bool(pin_buffer and device.type == "cuda"),
            enable_subset_scorer=use_subset,
            pointer_mode=use_pointer,
            obs_version=normalize_obs_version(obs_version),
            use_physics_skip=model_use_skip,
            physics_skip_dim=model_skip_dim or PHYSICS_SUMMARY_DIM,
        )

    env = state.env
    obs = state.obs
    masks = state.masks
    rewards = state.rewards
    dones = state.dones
    global_buf = state.global_buf
    group_buf = state.group_buf
    cat_buf = state.cat_buf
    pad_buf = state.pad_buf
    priv_buf = state.priv_buf
    phys_summary_buf = (
        getattr(state, "physics_summary_buf", None) if model_use_skip else None
    )
    use_priv = model_uses_privileged_inputs(model)
    has_priv_env = hasattr(env, "step_batch_priv_into")
    episode_counters = state.episode_counters
    env_prefix = state.env_prefix
    run_hard_seeds = state.hard_seeds
    idx_grid = np.arange(n_envs, dtype=np.int64)[:, None] * steps_per_env + np.arange(
        steps_per_env, dtype=np.int64
    )[None, :]
    outcomes: list[dict[str, Any]] = []
    truncated_captures: list[tuple[int, dict[str, Any]]] = []
    latencies_ms: list[float] = []
    refused = 0
    truncated = 0
    episodes_completed = 0
    fdr_episodes_completed = 0
    fdr_wins = 0
    subset_play_steps = 0
    subset_discard_steps = 0
    subset_play_nonzero = 0
    subset_discard_nonzero = 0
    subset_missing = 0
    pointer_type_counts = [0] * POINTER_NUM_ACTION_TYPES
    pointer_entity_decisions = 0
    pointer_card_decisions = 0
    pointer_card_selected_total = 0
    pointer_card_max_selected = 0
    value_pub_captured_rows = 0
    if use_subset:
        play_m = state.play_masks
        play_f = state.play_feats
        play_c = state.play_counts
        disc_m = state.disc_masks
        disc_f = state.disc_feats
        disc_c = state.disc_counts
    at_bits = (
        np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32) if use_pointer else None
    )
    ent_shifts = (
        np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64) if use_pointer else None
    )
    actions_u8_buf = np.empty(n_envs, dtype=np.uint8) if use_pointer else None
    entity_slots_u8_buf = np.empty(n_envs, dtype=np.uint8) if use_pointer else None
    card_targets_u32_buf = np.empty(n_envs, dtype=np.uint32) if use_pointer else None
    card_masks_np = np.zeros(n_envs, dtype=np.uint32)
    if use_pointer:
        _ent_cols = int(state.entity_mask_buf.shape[1])
        ent_u64_tmp_buf: np.ndarray | None = np.empty(
            (n_envs, _ent_cols, POINTER_ENTITY_SEQ_LEN), dtype=np.uint64
        )
        ent_bool_buf: np.ndarray | None = np.empty(
            (n_envs, _ent_cols, POINTER_ENTITY_SEQ_LEN), dtype=bool
        )
    else:
        ent_u64_tmp_buf = None
        ent_bool_buf = None
    use_fused_pointer = bool(
        use_pointer and hasattr(env, "step_batch_pointer_full_zero_copy")
    )
    need_full_infos = bool(
        reward_mode == "v2" and reward_cfg.get("ante_advance") is not None
    )
    prof_on = bool(profile_collector)
    prof_rust = 0.0
    prof_h2d = 0.0
    prof_fwd = 0.0
    prof_card = 0.0
    prof_d2h = 0.0
    device_generator: torch.Generator | None = None
    if device.type != "cpu":
        try:
            dev_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
            device_generator = torch.Generator(device=device).manual_seed(dev_seed)
        except Exception:
            device_generator = None

    def _prof_sync() -> None:
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    for step in range(steps_per_env):
        idx = idx_grid[:, step]
        if prof_on:
            _t_h2d0 = time.perf_counter()
        g, groups, cats, pad = native_token_tensors(
            global_buf,
            group_buf,
            cat_buf,
            pad_buf,
            device=device,
            obs_version=state.obs_version,
        )
        priv_t = (
            torch.from_numpy(np.ascontiguousarray(priv_buf, dtype=np.float32)).to(device)
            if use_priv
            else None
        )
        phys_t = (
            torch.from_numpy(
                np.ascontiguousarray(phys_summary_buf, dtype=np.float32)
            ).to(device)
            if model_use_skip
            else None
        )
        mask_t = (
            None
            if (use_pointer and teacher_policy is None)
            else torch.from_numpy(masks.view(np.bool_)).to(device)
        )
        if use_subset and (not use_fused_pointer or step == 0):
            if prof_on:
                _t_init0 = time.perf_counter()
            env.write_combat_subsets_into(
                play_m, play_f, play_c, disc_m, disc_f, disc_c
            )
            if prof_on:
                prof_rust += time.perf_counter() - _t_init0
        pointer_tensors: dict[str, Any] = {}
        any_card_active = False
        if use_pointer:
            if not use_fused_pointer or step == 0:
                if prof_on:
                    _t_init1 = time.perf_counter()
                env.write_pointer_masks_into(
                    state.action_type_mask_buf,
                    state.entity_mask_buf,
                    state.card_active_buf,
                    state.card_min_buf,
                    state.card_max_buf,
                    state.card_allowed_buf,
                    state.card_forced_buf,
                )
                if prof_on:
                    prof_rust += time.perf_counter() - _t_init1
            assert at_bits is not None and ent_shifts is not None
            any_card_active = bool(state.card_active_buf.any())
            if any_card_active:
                _sanitize_unsatisfiable_card_entity_masks(
                    state.action_type_mask_buf,
                    state.entity_mask_buf,
                    state.card_active_buf,
                    state.card_min_buf,
                    state.card_max_buf,
                    state.card_allowed_buf,
                    state.card_forced_buf,
                    pad_buf=pad_buf,
                )
            at_u32 = state.action_type_mask_buf
            at_bool = ((at_u32[:, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
            pointer_tensors = {
                "action_type_mask": torch.from_numpy(at_bool).to(device),
                # Keep card buffers on CPU until sample_pointer_policy checks whether
                # any env actually sampled PickPackItem (11) or UseConsumable (15).
                "card_active": state.card_active_buf if any_card_active else None,
                "card_min": state.card_min_buf if any_card_active else None,
                "card_max": state.card_max_buf if any_card_active else None,
                "card_allowed": state.card_allowed_buf if any_card_active else None,
                "card_forced": state.card_forced_buf if any_card_active else None,
            }
        if prof_on:
            _prof_sync()
            prof_h2d += time.perf_counter() - _t_h2d0
        t_dec = time.perf_counter()
        card_timer_step: list[float] | None = [] if prof_on else None
        with torch.inference_mode():
            forward_kwargs: dict[str, Any] = {"compute_aux_heads": False}
            if use_pointer:
                forward_kwargs["compute_pointer_entity"] = False
            if model_use_skip:
                forward_kwargs["physics_summary"] = phys_t
            out = model(
                g, groups, cats, pad, privileged=priv_t, **forward_kwargs
            )
            pointer_sample: dict[str, torch.Tensor] | None = None
            if use_pointer:
                pointer_sample = sample_pointer_policy(
                    model,
                    out,
                    action_type_mask=pointer_tensors["action_type_mask"],
                    entity_mask=None,
                    entity_mask_packed=state.entity_mask_buf,
                    pad_mask=pad,
                    card_active=pointer_tensors["card_active"],
                    card_min=pointer_tensors["card_min"],
                    card_max=pointer_tensors["card_max"],
                    card_allowed=pointer_tensors["card_allowed"],
                    card_forced=pointer_tensors["card_forced"],
                    action_mode=action_mode,
                    generator=generator,
                    device_generator=device_generator,
                    need_entropy=False,
                    card_timer_out=card_timer_step,
                    has_any_card_active=any_card_active,
                )
                cached_cpu = pointer_sample.get("action_types_cpu")
                actions_cpu = (
                    cached_cpu
                    if cached_cpu is not None
                    else pointer_sample["action_types"].detach().cpu()
                )
                logp_act = None
            else:
                assert mask_t is not None
                log_probs, probs = masked_distribution(out["policy_logits"], mask_t)
                if action_mode == "argmax":
                    actions_cpu = log_probs.detach().cpu().argmax(dim=-1)
                else:
                    actions_cpu = torch.multinomial(
                        probs.detach().cpu(), num_samples=1, generator=generator
                    ).squeeze(1)
                actions_dev = actions_cpu.to(device)
                logp_act = log_probs.gather(1, actions_dev.unsqueeze(1)).squeeze(1)
            values_t = out["value"].reshape(-1).float()
            value_pub_t: torch.Tensor | None = None
            if capture_value_pub:
                # Reuse the already-computed action forward output (zero extra
                # model calls); stored below as fp32 even under producer bf16.
                value_pub_t = _extract_public_value_for_capture(
                    out, privileged_passed=priv_t is not None
                )
            if use_subset:
                subset_idx_dev, subset_logp_dev = _score_and_select_active_subsets(
                    model=model,
                    cls_out=out["features"],
                    hand_out=out["hand_out"],
                    hand_pad_mask=out["hand_pad_mask"],
                    actions_cpu=actions_cpu,
                    play_masks_np=play_m,
                    play_feats_np=play_f,
                    play_counts_np=play_c,
                    disc_masks_np=disc_m,
                    disc_feats_np=disc_f,
                    disc_counts_np=disc_c,
                    action_mode=action_mode,
                    generator=generator,
                    device=device,
                    device_generator=device_generator,
                    return_device_tensors=(device.type != "cpu"),
                    fixed_buckets=(fixed_buckets or device.type != "cpu"),
                )
            else:
                subset_idx_dev = None
                subset_logp_dev = None
        if prof_on:
            _prof_sync()
            _card_s = sum(card_timer_step) if card_timer_step else 0.0
            prof_card += _card_s
            prof_fwd += max(0.0, (time.perf_counter() - t_dec) - _card_s)
            _t_d2h0 = time.perf_counter()
        batch_ms = (time.perf_counter() - t_dec) * 1000.0
        latencies_ms.append(batch_ms / max(1, n_envs))
        actions_np = actions_cpu.numpy().astype(np.int64, copy=False)
        value_pub_np: np.ndarray | None = None
        if pointer_sample is not None and device.type != "cpu":
            # Single fused D2H: pack ints and float32 bit patterns into one int64
            # transfer (plus optional captured public value row) to avoid 2-3 syncs.
            base_lp_dev = (
                pointer_sample["type_logp"]
                + pointer_sample["entity_logp"]
                + pointer_sample["card_logp"]
            ).float()
            cached_ent_cpu = pointer_sample.get("entity_slots_cpu")
            int_parts: list[torch.Tensor] = []
            slot_row: int | None = None
            if cached_ent_cpu is None:
                slot_row = len(int_parts)
                int_parts.append(pointer_sample["entity_slots"].long())
            card_row = len(int_parts)
            int_parts.append(pointer_sample["card_targets"].long())
            subset_row: int | None = None
            if use_subset and isinstance(subset_idx_dev, torch.Tensor) and isinstance(subset_logp_dev, torch.Tensor):
                subset_row = len(int_parts)
                int_parts.append(subset_idx_dev.long())
                total_lp_dev = base_lp_dev + subset_logp_dev.float()
            else:
                subset_idx_np = np.zeros(n_envs, dtype=np.int64)
                total_lp_dev = base_lp_dev
            flt_parts: list[torch.Tensor] = [total_lp_dev, values_t]
            value_pub_fused = False
            if capture_value_pub and value_pub_t is not None:
                vp_flat = value_pub_t.detach().reshape(-1).float()
                if int(vp_flat.shape[0]) == n_envs:
                    flt_parts.append(vp_flat)
                    value_pub_fused = True
            int_np, flt_np = _fuse_int_float_d2h(int_parts, flt_parts)
            if slot_row is not None:
                entity_slots_np = int_np[slot_row]
            else:
                assert cached_ent_cpu is not None
                entity_slots_np = (
                    cached_ent_cpu.numpy().astype(np.int64, copy=False).reshape(-1)
                )
            card_targets_np = int_np[card_row]
            if subset_row is not None:
                subset_idx_np = int_np[subset_row]
            logp_np = flt_np[0].astype(np.float32, copy=True)
            values_np = flt_np[1].astype(np.float32, copy=False)
            if value_pub_fused:
                value_pub_np = flt_np[2].astype(np.float32, copy=False)
        else:
            if pointer_sample is not None:
                entity_slots_np = (
                    pointer_sample["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=False)
                )
                card_targets_np = (
                    pointer_sample["card_targets"].detach().cpu().numpy().astype(np.int64, copy=False)
                )
                logp_np = (
                    pointer_sample["type_logp"]
                    + pointer_sample["entity_logp"]
                    + pointer_sample["card_logp"]
                ).detach().cpu().float().numpy().astype(np.float32, copy=True)
            else:
                entity_slots_np = np.zeros(n_envs, dtype=np.int64)
                card_targets_np = np.zeros(n_envs, dtype=np.int64)
                assert logp_act is not None
                logp_np = (
                    logp_act.detach().cpu().float().numpy().astype(np.float32, copy=True)
                )
            if use_subset:
                assert subset_idx_dev is not None and subset_logp_dev is not None
                subset_idx_np = (
                    subset_idx_dev.detach().cpu().numpy().astype(np.int64, copy=False)
                    if isinstance(subset_idx_dev, torch.Tensor)
                    else subset_idx_dev
                )
                logp_np = logp_np + subset_logp_dev.detach().float().cpu().numpy().astype(
                    np.float32, copy=False
                )
            else:
                subset_idx_np = np.zeros(n_envs, dtype=np.int64)
            values_np = values_t.detach().cpu().numpy().astype(np.float32, copy=False)
        if use_pointer:
            bc = np.bincount(actions_np, minlength=POINTER_NUM_ACTION_TYPES)
            for at_val in range(POINTER_NUM_ACTION_TYPES):
                pointer_type_counts[at_val] += int(bc[at_val])
            pointer_entity_decisions += sum(
                int(bc[at_val]) for at_val in _POINTER_ENTITY_ACTION_TYPES
            )
            card_target_bits = card_targets_np & 0xFFFF
            card_rows = card_target_bits != 0
            pointer_card_decisions += int(card_rows.sum())
            if card_rows.any():
                counts = np.bitwise_count(card_target_bits[card_rows].astype(np.uint32))
                pointer_card_selected_total += int(counts.sum())
                pointer_card_max_selected = max(
                    pointer_card_max_selected, int(counts.max())
                )
        card_masks_np.fill(0)
        if use_subset:
            play_rows = np.nonzero(actions_np == 3)[0]
            if play_rows.size:
                play_valid = play_c[play_rows] > 0
                subset_missing += int((~play_valid).sum())
                rv = play_rows[play_valid]
                sv = np.clip(subset_idx_np[rv], 0, SUBSET_MAX - 1)
                card_masks_np[rv] = play_m[rv, sv].astype(np.uint32)
                subset_play_steps += int(rv.size)
                subset_play_nonzero += int((sv != 0).sum())
            disc_rows = np.nonzero(actions_np == 4)[0]
            if disc_rows.size:
                disc_valid = disc_c[disc_rows] > 0
                subset_missing += int((~disc_valid).sum())
                rv = disc_rows[disc_valid]
                sv = np.clip(subset_idx_np[rv], 0, SUBSET_MAX - 1)
                card_masks_np[rv] = disc_m[rv, sv].astype(np.uint32)
                subset_discard_steps += int(rv.size)
                subset_discard_nonzero += int((sv != 0).sum())

        teacher_logits_np: np.ndarray | None = None
        teacher_values_np: np.ndarray | None = None
        if teacher_policy is not None:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs.copy()).to(teacher_device)
                t_logits, t_values = teacher_logits_and_value(teacher_policy, obs_t)
            teacher_logits_np = (
                t_logits.float().detach().cpu().numpy().astype(np.float32, copy=False)
            )
            teacher_values_np = (
                t_values.float().detach().cpu().reshape(-1).numpy().astype(np.float32, copy=False)
            )

        phase_idx_np = global_buf[:, :6].argmax(axis=1).astype(np.int64, copy=False)
        ante_np = (global_buf[:, 6].astype(np.float64) * 8.0).astype(np.float32)
        dollars_np = (global_buf[:, 9].astype(np.float64) * 25.0).astype(np.float32)

        buffer.write_native_observations_at(
            idx,
            global_buf=global_buf,
            group_buf=group_buf,
            cat_buf=cat_buf,
            pad_buf=pad_buf,
            action_mask=masks,
            privileged_buf=priv_buf if (use_priv and has_priv_env) else None,
            physics_summary_buf=phys_summary_buf if model_use_skip else None,
        )
        if use_subset:
            buffer.write_native_subsets_at(
                idx,
                actions=actions_np,
                play_masks=play_m,
                play_feats=play_f,
                play_counts=play_c,
                disc_masks=disc_m,
                disc_feats=disc_f,
                disc_counts=disc_c,
                chosen_idx=subset_idx_np,
            )
        if use_pointer:
            ent_u64 = state.entity_mask_buf
            assert ent_u64_tmp_buf is not None and ent_bool_buf is not None
            np.right_shift(
                ent_u64[:, :, None], ent_shifts[None, None, :], out=ent_u64_tmp_buf
            )
            np.bitwise_and(ent_u64_tmp_buf, np.uint64(1), out=ent_u64_tmp_buf)
            np.not_equal(ent_u64_tmp_buf, np.uint64(0), out=ent_bool_buf)
            buffer.write_native_pointer_at(
                idx,
                action_type_mask_bool=at_bool,
                entity_mask_bool=ent_bool_buf,
                card_active=state.card_active_buf,
                card_min=state.card_min_buf,
                card_max=state.card_max_buf,
                card_allowed=state.card_allowed_buf,
                card_forced=state.card_forced_buf,
                entity_slots=entity_slots_np,
                card_targets=card_targets_np,
            )
        buffer.actions[idx] = actions_np
        buffer.log_probs[idx] = logp_np
        buffer.values[idx] = values_np
        if capture_value_pub and value_pub_t is not None:
            if value_pub_np is None:
                value_pub_np = (
                    value_pub_t.detach()
                    .reshape(-1)
                    .float()
                    .cpu()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
            if value_pub_np.shape[0] == n_envs:
                value_pub_valid_np = np.isfinite(value_pub_np)
                buffer.value_pub[idx] = value_pub_np
                buffer.value_pub_valid[idx] = value_pub_valid_np
                value_pub_captured_rows += int(value_pub_valid_np.sum())
            else:
                buffer.value_pub[idx] = 0.0
                buffer.value_pub_valid[idx] = False
        else:
            buffer.value_pub[idx] = 0.0
            buffer.value_pub_valid[idx] = False
        buffer.phase_idx[idx] = phase_idx_np
        buffer.ante[idx] = ante_np
        buffer.dollars[idx] = dollars_np
        if teacher_logits_np is not None and teacher_values_np is not None:
            buffer.teacher_logits[idx] = teacher_logits_np
            buffer.teacher_values[idx] = teacher_values_np
            if use_pointer:
                t_lp = macro_teacher_to_pointer_log_probs(
                    torch.from_numpy(teacher_logits_np).to(device),
                    mask_t,
                )
                buffer.teacher_type_log_probs[idx] = (
                    t_lp.detach().cpu().numpy().astype(np.float32, copy=False)
                )

        if use_fused_pointer:
            if prof_on:
                prof_d2h += time.perf_counter() - _t_d2h0
                _t_rust0 = time.perf_counter()
            assert (
                actions_u8_buf is not None
                and entity_slots_u8_buf is not None
                and card_targets_u32_buf is not None
            )
            np.copyto(actions_u8_buf, actions_np, casting="unsafe")
            np.copyto(entity_slots_u8_buf, entity_slots_np, casting="unsafe")
            np.copyto(card_targets_u32_buf, card_targets_np, casting="unsafe")
            step_kwargs: dict[str, Any] = {"full_infos": need_full_infos}
            if model_use_skip:
                step_kwargs["physics_summary"] = phys_summary_buf
            infos = env.step_batch_pointer_full_zero_copy(
                actions_u8_buf,
                entity_slots_u8_buf,
                card_masks_np,
                card_targets_u32_buf,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                priv_buf,
                play_m,
                play_f,
                play_c,
                disc_m,
                disc_f,
                disc_c,
                state.action_type_mask_buf,
                state.entity_mask_buf,
                state.card_active_buf,
                state.card_min_buf,
                state.card_max_buf,
                state.card_allowed_buf,
                state.card_forced_buf,
                **step_kwargs,
            )
            if prof_on:
                prof_rust += time.perf_counter() - _t_rust0
        elif use_pointer:
            if prof_on:
                prof_d2h += time.perf_counter() - _t_d2h0
                _t_rust0 = time.perf_counter()
            assert (
                actions_u8_buf is not None
                and entity_slots_u8_buf is not None
                and card_targets_u32_buf is not None
            )
            np.copyto(actions_u8_buf, actions_np, casting="unsafe")
            np.copyto(entity_slots_u8_buf, entity_slots_np, casting="unsafe")
            np.copyto(card_targets_u32_buf, card_targets_np, casting="unsafe")
            step_kwargs = {"full_infos": True}
            if model_use_skip:
                step_kwargs["physics_summary"] = phys_summary_buf
            infos = env.step_batch_pointer_zero_copy_tokens_priv(
                actions_u8_buf,
                entity_slots_u8_buf,
                card_masks_np,
                card_targets_u32_buf,
                obs,
                masks,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                priv_buf,
                **step_kwargs,
            )
            if prof_on:
                prof_rust += time.perf_counter() - _t_rust0
        elif (
            use_subset
            and use_priv
            and hasattr(env, "step_batch_zero_copy_tokens_priv_with_cards")
        ):
            infos = env.step_batch_zero_copy_tokens_priv_with_cards(
                actions_np,
                card_masks_np,
                obs,
                masks,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                priv_buf,
                full_infos=True,
            )
        elif (
            use_subset
            and hasattr(env, "step_batch_zero_copy_tokens_with_cards")
        ):
            infos = env.step_batch_zero_copy_tokens_with_cards(
                actions_np,
                card_masks_np,
                obs,
                masks,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                full_infos=True,
            )
        elif use_subset:
            raise RuntimeError(
                "subset scorer PPO requires a native env binding with card masks"
            )
        elif has_priv_env:
            infos = env.step_batch_priv_into(
                actions_np,
                obs,
                masks,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                priv_buf,
                full_infos=True,
            )
        else:
            infos = env.step_batch_zero_copy_tokens(
                actions_np,
                obs,
                masks,
                rewards,
                dones,
                global_buf,
                group_buf,
                cat_buf.reshape(n_envs, -1),
                pad_buf,
                full_infos=True,
            )
        # Optional config-only override of the native hard-coded v2 ante multiplier
        # (`2.5 * new_ante * delta_ante`). Native Rust is untouched; when the reward
        # config omits `ante_advance` this branch is skipped and behavior is unchanged.
        ante_advance = reward_cfg.get("ante_advance") if reward_mode == "v2" else None
        if ante_advance is not None:
            pre_ante = np.rint(buffer.ante[idx]).astype(np.int64)
            post_ante = np.fromiter(
                (int(info.get("ante", pre_ante[i])) for i, info in enumerate(infos)),
                dtype=np.int64,
                count=n_envs,
            )
            d_ante = post_ante - pre_ante
            if np.any(d_ante > 0):
                rewards += (
                    (float(ante_advance) - 2.5) * post_ante * d_ante
                ).astype(np.float32)
        buffer.rewards[idx] = rewards
        buffer.dones[idx] = dones.astype(bool, copy=False)
        truncated_step = np.zeros(n_envs, dtype=bool)
        info_rows = (
            ((int(info["_env_index"]), info) for info in infos)
            if (use_fused_pointer and not need_full_infos)
            else enumerate(infos)
        )
        for i, info in info_rows:
            refused += 1 if info.get("refused") else 0
            if dones[i]:
                is_truncated = bool(info.get("TimeLimit.truncated", False))
                truncated_step[i] = is_truncated
                truncated += 1 if is_truncated else 0
                if is_truncated:
                    term_tok = info.get("terminal_token_obs")
                    if term_tok is not None:
                        truncated_captures.append((int(idx[i]), term_tok))
                won_episode = bool(info.get("won", False))
                is_fdr_restart = bool(info.get("is_fdr_restart", False))
                fdr_source_ante = int(info.get("fdr_source_ante", 0))
                if is_fdr_restart:
                    fdr_episodes_completed += 1
                    if won_episode:
                        fdr_wins += 1
                else:
                    episodes_completed += 1
                outcomes.append(
                    {
                        "seed": native_outcome_seed(
                            env_prefix,
                            i,
                            int(episode_counters[i]),
                            run_hard_seeds,
                        ),
                        "won": won_episode,
                        "ante": int(info.get("ante", 1)),
                        "steps": int(info.get("steps", 0)),
                        "truncated": is_truncated,
                        "is_fdr_restart": is_fdr_restart,
                        "fdr_source_ante": fdr_source_ante,
                    }
                )
                episode_counters[i] += 1
        buffer.truncated[idx] = truncated_step

    # Bootstrap values for each environment's unfinished rollout tail (current buffers
    # hold the post-last-step state, automatically reset for envs that ended).
    g, groups, cats, pad = native_token_tensors(
        global_buf,
        group_buf,
        cat_buf,
        pad_buf,
        device=device,
        obs_version=state.obs_version,
    )
    priv_bootstrap = (
        torch.from_numpy(np.ascontiguousarray(priv_buf, dtype=np.float32)).to(device)
        if use_priv
        else None
    )
    bootstrap_kwargs: dict[str, Any] = {
        "privileged": priv_bootstrap,
        "compute_pointer_entity": False,
    }
    bootstrap_physics: torch.Tensor | None = None
    if model_use_skip:
        bootstrap_physics = torch.from_numpy(
            np.ascontiguousarray(phys_summary_buf, dtype=np.float32)
        ).to(device)
        bootstrap_kwargs["physics_summary"] = bootstrap_physics
    with torch.inference_mode():
        bootstrap = (
            model(
                g,
                groups,
                cats,
                pad,
                **bootstrap_kwargs,
            )["value"]
            .reshape(-1)
            .float()
            .detach()
            .cpu()
            .numpy()
        ).astype(np.float32, copy=False)

    bootstrap_public: np.ndarray | None = None
    if public_value_bootstrap:
        # Public V_pub(s') tail bootstrap for privileged critics: matches the
        # learner-side `_collect_public_bootstrap_value` semantics (privileged=None,
        # eval/fp32 public head, no aux/pointer-entity work) so async payloads
        # never mix V_priv tail bootstraps with V_pub row baselines.
        public_bootstrap_kwargs: dict[str, Any] = {
            "privileged": None,
            "compute_aux_heads": False,
        }
        if getattr(model, "policy_head_mode", "") == "pointer_v1":
            public_bootstrap_kwargs["compute_pointer_entity"] = False
        if model_use_skip:
            public_bootstrap_kwargs["physics_summary"] = bootstrap_physics
        was_training = bool(getattr(model, "training", False))
        has_bf16_attr = hasattr(model, "use_bf16_autocast")
        prev_bf16 = getattr(model, "use_bf16_autocast", None)
        model.eval()
        if has_bf16_attr:
            model.use_bf16_autocast = False
        try:
            with torch.no_grad():
                public_out = model(g, groups, cats, pad, **public_bootstrap_kwargs)
                public_value = public_out.get("value_pub", public_out["value"])
                bootstrap_public = (
                    public_value.reshape(-1).float().detach().cpu().numpy()
                ).astype(np.float32, copy=False)
        finally:
            if has_bf16_attr:
                model.use_bf16_autocast = prev_bf16
            if was_training:
                model.train()

    n = buffer.size
    has_shm_trunc_vals = (
        hasattr(buffer, "truncated_values")
        and hasattr(buffer, "truncated_values_valid")
        and isinstance(getattr(buffer, "truncated_values", None), np.ndarray)
        and isinstance(getattr(buffer, "truncated_values_valid", None), np.ndarray)
    )
    if truncated_captures:
        trunc_values_arr = _evaluate_truncated_token_values(
            model=model,
            captures=truncated_captures,
            total_steps=int(n),
            device=device,
            obs_version=state.obs_version,
            use_priv=use_priv,
            public_value_bootstrap=public_value_bootstrap,
            model_use_skip=model_use_skip,
        )
        if has_shm_trunc_vals:
            tv_valid = np.isfinite(trunc_values_arr)
            buffer.truncated_values[:n] = np.where(
                tv_valid, trunc_values_arr, np.float32(0.0)
            )
            buffer.truncated_values_valid[:n] = tv_valid
        else:
            setattr(buffer, "truncated_values", trunc_values_arr)
    elif has_shm_trunc_vals:
        buffer.truncated_values[:n] = 0.0
        buffer.truncated_values_valid[:n] = False
    elif hasattr(buffer, "truncated_values"):
        setattr(buffer, "truncated_values", None)
    dones_bool = buffer.dones[:n].astype(bool, copy=False)
    if defer_gae:
        advantages = np.zeros(0, dtype=np.float32)
        returns = np.zeros(0, dtype=np.float32)
        adv_stats: dict[str, Any] = {
            "_bootstrap_values": np.ascontiguousarray(bootstrap, dtype=np.float32)
        }
        if bootstrap_public is not None:
            adv_stats["_bootstrap_values_public"] = np.ascontiguousarray(
                bootstrap_public, dtype=np.float32
            )
    else:
        advantages, returns, adv_stats = finalize_rollout_gae(
            buffer,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=(
                bootstrap_public if bootstrap_public is not None else bootstrap
            ),
            gamma=gamma,
            gae_lambda=gae_lambda,
            gae_lambda_combat=gae_lambda_combat,
            gae_lambda_macro=gae_lambda_macro,
            value_std=float(value_std),
            value_std_state=value_std_state,
            value_std_min=float(value_std_min),
        )
    trunc_raw = [int(v) for v in env.token_truncation_totals()]
    trunc_counts = {name: trunc_raw[i] for i, name in enumerate(TOKEN_GROUPS)}
    trunc_counts["total"] = sum(trunc_raw)
    elapsed = max(1e-9, time.perf_counter() - t0)
    fdr_win_rate = (
        round(float(fdr_wins) / float(fdr_episodes_completed), 6)
        if fdr_episodes_completed > 0
        else 0.0
    )
    info = {
        "outcomes": outcomes,
        "episodes_completed": episodes_completed,
        "fdr_episodes_completed": int(fdr_episodes_completed),
        "fdr_wins": int(fdr_wins),
        "fdr_win_rate": fdr_win_rate,
        "refused_actions": refused,
        "truncated_games": truncated,
        "stop_on_win": bool(state.stop_on_win),
        "unfinished_at_cycle_end": bool(not bool(dones_bool[-1]) if n else False),
        "unfinished_envs_at_cycle_end": int(
            n_envs - int(dones.astype(bool, copy=False).sum())
        ),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 4) if latencies_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0,
        "rollout_reward_mean": round(float(np.mean(buffer.rewards[:n])), 6) if n else 0.0,
        "rollout_reward_std": round(float(np.std(buffer.rewards[:n])), 6) if n else 0.0,
        **adv_stats,
        "n_envs": n_envs,
        "n_threads": int(n_threads),
        "steps_per_env": steps_per_env,
        "total_steps": n,
        "collect_elapsed_s": round(elapsed, 4),
        "throughput_steps_per_s": round(float(n) / elapsed, 1),
        "token_truncation": {"counts": trunc_counts, "total": trunc_counts["total"]},
        "capture_value_pub": bool(capture_value_pub),
    }
    if capture_value_pub:
        info["value_pub_captured_rows"] = int(value_pub_captured_rows)
    if use_subset:
        info["subset_rollout"] = {
            "play_steps": int(subset_play_steps),
            "discard_steps": int(subset_discard_steps),
            "play_nonzero_slot": int(subset_play_nonzero),
            "discard_nonzero_slot": int(subset_discard_nonzero),
            "missing": int(subset_missing),
        }
        info["subset_batch_decision_ms"] = round(
            float(np.mean(latencies_ms)) if latencies_ms else 0.0, 4
        )
    if use_pointer:
        info["pointer_rollout"] = {
            "action_type_counts": {
                str(i): int(v) for i, v in enumerate(pointer_type_counts) if v > 0
            },
            "entity_decisions": int(pointer_entity_decisions),
            "card_decisions": int(pointer_card_decisions),
            "card_selected_total": int(pointer_card_selected_total),
            "card_max_selected": int(pointer_card_max_selected),
            "card_max_steps": int(POINTER_CARD_MAX_STEPS),
        }
    if prof_on:
        info["collector_profile"] = {
            "t_rust_step": round(float(prof_rust), 4),
            "t_h2d_pack": round(float(prof_h2d), 4),
            "t_gpu_fwd": round(float(prof_fwd), 4),
            "t_card_targets": round(float(prof_card), 4),
            "t_d2h_shm": round(float(prof_d2h), 4),
            "total": round(float(elapsed), 4),
        }
    if float(getattr(state, "fdr_mix_ratio", 0.0)) > 0.0 and hasattr(env, "fdr_stats_json"):
        info["fdr"] = json.loads(env.fdr_stats_json())
    return buffer, advantages, returns, info

