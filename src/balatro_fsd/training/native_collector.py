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
    model_kwargs_from_config,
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
    update_running_std,
    weights_hash,
)



from balatro_fsd.training.policy_math import (
    _sample_categorical_from_log_probs,
    _score_and_select_active_subsets,
    compute_gae_2d,
    flat_group_arrays,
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
    if path is None or not path.exists():
        return {}, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}, {}
    reward = raw.get("reward_config")
    if not isinstance(reward, dict):
        reward = raw
    ppo = raw.get("ppo")
    if not isinstance(ppo, dict):
        ppo = {}
    return {str(k): float(v) for k, v in reward.items() if isinstance(v, (int, float))}, ppo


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


def make_env(args: argparse.Namespace, reward_cfg: dict[str, float]) -> BalatroHybridEnv:
    return BalatroHybridEnv(
        infer_bin=args.infer_bin,
        stake=args.stake,
        seed_prefix=args.seed_prefix,
        max_steps=args.max_steps,
        reward_mode=args.reward_mode,
        reward_config=reward_cfg or DEFAULT_REWARD_CONFIG,
    )


def make_teacher(args: argparse.Namespace, device: torch.device) -> Any:
    from sb3_contrib import MaskablePPO

    teacher = MaskablePPO.load(str(args.teacher), device=device)
    teacher.policy.eval()
    for p in teacher.policy.parameters():
        p.requires_grad_(False)
    return teacher.policy


def _teacher_step(
    teacher_policy: Any,
    obs_vec: np.ndarray,
    teacher_device: torch.device,
) -> tuple[np.ndarray, float]:
    with torch.no_grad():
        obs_t = torch.from_numpy(np.asarray(obs_vec, dtype=np.float32)).unsqueeze(0).to(teacher_device)
        logits, values = teacher_logits_and_value(teacher_policy, obs_t)
    return (
        logits.detach().cpu().numpy().reshape(-1).astype(np.float32),
        float(values.detach().cpu().reshape(-1)[0].item()),
    )


def _boss_impact_for_snapshot(snap: dict[str, Any]) -> dict[str, Any] | None:
    """Compute the v6 public-state boss-impact hint via the canonical Rust estimator."""
    try:
        return json.loads(estimate_boss_impact_json(json.dumps(snap)))
    except Exception:
        return None


def _bootstrap_value(
    model: Any,
    env: BalatroHybridEnv,
    device: torch.device,
) -> float:
    state = env._state
    snap = state["snapshot"]
    obs_vec, amask = encode_hybrid_obs_and_mask(
        snap, state["mask"], state.get("combat")
    )
    tokens, _ = encode_step(
        snap,
        obs_vec,
        amask,
        state.get("combat"),
        _boss_impact_for_snapshot(snap),
        obs_version=getattr(model, "obs_version", "v7"),
    )
    g, groups, cats, pad = single_token_tensors(tokens, device)
    with torch.no_grad():
        out = model(g, groups, cats, pad)
    return float(out["value"].reshape(-1)[0].item())


def collect_rollout(
    *,
    env: BalatroHybridEnv,
    model: Any,
    teacher_policy: Any,
    device: torch.device,
    teacher_device: torch.device,
    rollout_steps: int,
    next_seed: int,
    seed_prefix: str,
    action_mode: str,
    generator: torch.Generator,
    value_std: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[TokenRolloutBuffer, np.ndarray, np.ndarray, int, dict[str, Any]]:
    """Collect ``rollout_steps`` transitions and compute GAE returns (normalized units)."""
    buffer = TokenRolloutBuffer(
        rollout_steps, obs_version=getattr(model, "obs_version", "v7")
    )
    outcomes: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    refused = 0
    truncated = 0
    episodes_completed = 0
    unfinished_at_end = False

    env.reset(seed=next_seed)
    next_seed += 1
    current_seed = next_seed - 1
    ep_steps = 0

    for step in range(rollout_steps):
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
            obs_version=getattr(model, "obs_version", "v7"),
        )
        phase_idx = phase_index_from_global(tokens["global"])
        ante_now = float(snap.get("ante", state.get("ante", 1)))
        dollars_now = float(snap.get("dollars", 0.0))

        g, groups, cats, pad = single_token_tensors(tokens, device)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0).to(device)

        t_dec = time.perf_counter()
        with torch.no_grad():
            out = model(g, groups, cats, pad)
            log_probs, probs = masked_distribution(out["policy_logits"], mask_t)
            if action_mode == "argmax":
                action = int(log_probs.argmax(dim=-1).item())
            else:
                action = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
            log_prob = float(log_probs[0, action].item())
            value = float(out["value"].reshape(-1)[0].item())
        latencies_ms.append((time.perf_counter() - t_dec) * 1000.0)

        teacher_logits_np: np.ndarray | None = None
        teacher_value = 0.0
        if teacher_policy is not None:
            teacher_logits_np, teacher_value = _teacher_step(teacher_policy, obs_arr, teacher_device)

        _obs, reward, terminated, truncated_flag, info = env.step(action)
        refused += 1 if info.get("refused") else 0
        truncated += 1 if truncated_flag else 0
        done = bool(terminated or truncated_flag)
        ep_steps += 1

        buffer.add(
            tokens,
            mask_arr,
            action=action,
            log_prob=log_prob,
            value=value,
            reward=reward,
            done=done,
            teacher_logits=teacher_logits_np,
            teacher_value=teacher_value,
            phase_idx=phase_idx,
            ante=ante_now,
            dollars=dollars_now,
        )

        if done:
            final_snap = env._state.get("snapshot") or {}
            ante = int(env._state.get("ante", final_snap.get("ante", 1)))
            won = bool(env._state.get("won", final_snap.get("won", False)))
            outcomes.append(
                {
                    "seed": f"{seed_prefix}{current_seed}",
                    "won": won,
                    "ante": ante,
                    "steps": ep_steps,
                    "truncated": bool(truncated_flag),
                }
            )
            episodes_completed += 1
            if step < rollout_steps - 1:
                env.reset(seed=next_seed)
                next_seed += 1
                current_seed = next_seed - 1
                ep_steps = 0
            else:
                unfinished_at_end = False
        elif step == rollout_steps - 1:
            unfinished_at_end = True

    n = buffer.size
    values = buffer.values[:n].astype(np.float32)
    dones = buffer.dones[:n]
    next_values = np.zeros(n, dtype=np.float32)
    for t in range(n - 1):
        if not dones[t]:
            next_values[t] = values[t + 1]
    if n > 0 and not dones[n - 1]:
        next_values[n - 1] = _bootstrap_value(model, env, device)

    rewards_norm = (buffer.rewards[:n] / float(value_std)).astype(np.float32)
    advantages, returns = compute_gae(
        rewards_norm,
        values,
        dones,
        next_values,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    info = {
        "outcomes": outcomes,
        "episodes_completed": episodes_completed,
        "refused_actions": refused,
        "truncated_games": truncated,
        "unfinished_at_cycle_end": unfinished_at_end,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 4) if latencies_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0,
        "rollout_reward_mean": round(float(np.mean(buffer.rewards[:n])), 6) if n else 0.0,
        "rollout_reward_std": round(float(np.std(buffer.rewards[:n])), 6) if n else 0.0,
        "returns_mean_norm": round(float(np.mean(returns)), 6) if n else 0.0,
        "returns_std_norm": round(float(np.std(returns)), 6) if n else 0.0,
    }
    return buffer, advantages, returns, next_seed, info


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
        plr_manager: Any | None = None,
        optimize_order: bool = False,
        obs_version: str = "v7",
        deck: str = "b_red",
        back: str | None = None,
        fdr_mix_ratio: float = 0.0,
        fdr_min_ante: int = 2,
        fdr_max_ante: int = 5,
        fdr_ring_cap: int = 512,
        fdr_max_replays: int = 4,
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
        self.global_token_dim = global_token_dim_for_version(self.obs_version)
        self.group_dims = group_dims_for_version(self.obs_version)
        self.group_flat_dim = sum(
            GROUP_MAX_SLOTS[name] * self.group_dims[name] for name in TOKEN_GROUPS
        )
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
        self.plr_manager = plr_manager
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
        )
        if plr_manager is not None:
            if not hasattr(self.env, "push_reset_seed"):
                raise RuntimeError(
                    "--enable-plr requires a native env binding with push_reset_seed"
                )
            initial_tasks = plr_manager.initialize_envs(self.n_envs)
            for env_idx, (seed_i, stake_i) in enumerate(initial_tasks):
                self.env.push_reset_seed(env_idx, str(seed_i), int(stake_i))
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
        if plr_manager is not None:
            # Initial tasks were consumed by reset_all_*; arm one pending reset per env.
            plr_manager.ensure_pending(self.env)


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
    values_2d = values.reshape(env_n, steps)
    dones_2d = dones_bool.reshape(env_n, steps)
    next_2d = np.zeros_like(values_2d)
    if steps > 1:
        next_2d[:, :-1] = np.where(dones_2d[:, :-1], 0.0, values_2d[:, 1:])
    next_2d[:, -1] = np.where(dones_2d[:, -1], 0.0, boot)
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
    plr_manager: Any | None = None,
    optimize_order: bool = False,
    obs_version: str = "v7",
    deck: str = "b_red",
    back: str | None = None,
    value_std_state: dict[str, Any] | None = None,
    value_std_min: float = 1.0e-3,
    buffer_override: TokenRolloutBuffer | None = None,
    defer_gae: bool = False,
    profile_collector: bool = False,
    forward_fn: Any | None = None,
    fixed_buckets: bool = False,
    fdr_mix_ratio: float = 0.0,
    fdr_min_ante: int = 2,
    fdr_max_ante: int = 5,
    fdr_ring_cap: int = 512,
    fdr_max_replays: int = 4,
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
            plr_manager=plr_manager,
            optimize_order=optimize_order,
            obs_version=obs_version,
            deck=deck,
            back=back,
            fdr_mix_ratio=fdr_mix_ratio,
            fdr_min_ante=fdr_min_ante,
            fdr_max_ante=fdr_max_ante,
            fdr_ring_cap=fdr_ring_cap,
            fdr_max_replays=fdr_max_replays,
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
    if plr_manager is None:
        plr_manager = state.plr_manager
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
    use_priv = bool(getattr(model, "use_privileged_critic", False))
    has_priv_env = hasattr(env, "step_batch_priv_into")
    episode_counters = state.episode_counters
    env_prefix = state.env_prefix
    run_hard_seeds = state.hard_seeds
    idx_grid = np.arange(n_envs, dtype=np.int64)[:, None] * steps_per_env + np.arange(
        steps_per_env, dtype=np.int64
    )[None, :]
    outcomes: list[dict[str, Any]] = []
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
    use_plr = plr_manager is not None
    row_task_ids: np.ndarray | None = None
    plr_active_ids: np.ndarray | None = None
    plr_ended_events: list[tuple[int, int, Any]] = []
    if use_plr:
        plr_manager.begin_cycle()
        row_task_ids = np.zeros(total_steps, dtype=np.int64)
        plr_active_ids = np.fromiter(
            plr_manager.active_episode_ids(), dtype=np.int64, count=n_envs
        )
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
        if use_plr:
            row_task_ids[idx] = plr_active_ids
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
            at_u32 = state.action_type_mask_buf
            at_bool = ((at_u32[:, None] >> at_bits[None, :]) & np.uint32(1)).astype(bool)
            any_card_active = bool(state.card_active_buf.any())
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
            out = (forward_fn or model)(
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
        if pointer_sample is not None and device.type != "cpu":
            # Fused D2H: 1 int64 transfer + 1 float32 transfer instead of 6 separate syncs.
            base_lp_dev = (
                pointer_sample["type_logp"]
                + pointer_sample["entity_logp"]
                + pointer_sample["card_logp"]
            ).float()
            if use_subset and isinstance(subset_idx_dev, torch.Tensor) and isinstance(subset_logp_dev, torch.Tensor):
                int_pack = torch.stack(
                    [
                        pointer_sample["entity_slots"].long(),
                        pointer_sample["card_targets"].long(),
                        subset_idx_dev.long(),
                    ],
                    dim=0,
                ).detach().cpu().numpy()
                entity_slots_np = int_pack[0]
                card_targets_np = int_pack[1]
                subset_idx_np = int_pack[2]
                total_lp_dev = base_lp_dev + subset_logp_dev.float()
            else:
                int_pack = torch.stack(
                    [
                        pointer_sample["entity_slots"].long(),
                        pointer_sample["card_targets"].long(),
                    ],
                    dim=0,
                ).detach().cpu().numpy()
                entity_slots_np = int_pack[0]
                card_targets_np = int_pack[1]
                subset_idx_np = np.zeros(n_envs, dtype=np.int64)
                total_lp_dev = base_lp_dev
            flt_pack = torch.stack([total_lp_dev, values_t], dim=0).detach().cpu().numpy()
            logp_np = flt_pack[0].astype(np.float32, copy=True)
            values_np = flt_pack[1].astype(np.float32, copy=False)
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
            active_entity_rows = np.isin(
                actions_np, np.array([5, 6, 7, 8, 11, 13, 14, 15], dtype=np.int64)
            )
            pointer_entity_decisions += int(active_entity_rows.sum())
            card_target_bits = card_targets_np & 0xFFFF
            card_rows = card_target_bits != 0
            pointer_card_decisions += int(card_rows.sum())
            if card_rows.any():
                counts = np.bitwise_count(card_target_bits[card_rows].astype(np.uint32))
                pointer_card_selected_total += int(counts.sum())
                pointer_card_max_selected = max(
                    pointer_card_max_selected, int(counts.max())
                )
        card_masks_np = np.zeros(n_envs, dtype=np.uint32)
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
            ent_bool = (
                (ent_u64[:, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)
            ).astype(bool)
            buffer.write_native_pointer_at(
                idx,
                action_type_mask_bool=at_bool,
                entity_mask_bool=ent_bool,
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
            step_kwargs: dict[str, Any] = {"full_infos": need_full_infos}
            if model_use_skip:
                step_kwargs["physics_summary"] = phys_summary_buf
            infos = env.step_batch_pointer_full_zero_copy(
                actions_np.astype(np.uint8),
                entity_slots_np.astype(np.uint8),
                np.ascontiguousarray(card_masks_np, dtype=np.uint32),
                np.ascontiguousarray(card_targets_np.astype(np.uint32)),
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
            step_kwargs = {"full_infos": True}
            if model_use_skip:
                step_kwargs["physics_summary"] = phys_summary_buf
            infos = env.step_batch_pointer_zero_copy_tokens_priv(
                actions_np.astype(np.uint8),
                entity_slots_np.astype(np.uint8),
                np.ascontiguousarray(card_masks_np, dtype=np.uint32),
                np.ascontiguousarray(card_targets_np.astype(np.uint32)),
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
        info_rows = (
            ((int(info["_env_index"]), info) for info in infos)
            if (use_fused_pointer and not need_full_infos)
            else enumerate(infos)
        )
        for i, info in info_rows:
            refused += 1 if info.get("refused") else 0
            if dones[i]:
                is_truncated = bool(info.get("TimeLimit.truncated", False))
                truncated += 1 if is_truncated else 0
                won_episode = bool(info.get("won", False))
                is_fdr_restart = bool(info.get("is_fdr_restart", False))
                fdr_source_ante = int(info.get("fdr_source_ante", 0))
                if is_fdr_restart:
                    fdr_episodes_completed += 1
                    if won_episode:
                        fdr_wins += 1
                else:
                    episodes_completed += 1
                if use_plr:
                    ended_task = plr_manager.active_tasks[i]
                    reported_seed = str(info.get("run_seed", ""))
                    reported_stake = int(info.get("stake", -1))
                    if (
                        reported_seed != str(ended_task.seed)
                        or reported_stake != int(ended_task.stake)
                    ):
                        raise RuntimeError(
                            "PLR reset-queue desync: env "
                            f"{i} ended seed/stake {reported_seed!r}/{reported_stake} "
                            f"but active task is {ended_task.seed!r}/{ended_task.stake}"
                        )
                    plr_manager.on_env_done(
                        env=env,
                        env_idx=i,
                        ended_task=ended_task,
                        row_idx=int(idx[i]),
                        ended_events=plr_ended_events,
                    )
                    plr_active_ids[i] = int(plr_manager.active_tasks[i].episode_id)
                    outcomes.append(
                        {
                            "seed": str(ended_task.seed),
                            "stake": int(ended_task.stake),
                            "replay": bool(ended_task.is_replay),
                            "won": won_episode,
                            "ante": int(info.get("ante", 1)),
                            "steps": int(info.get("steps", 0)),
                            "truncated": is_truncated,
                            "is_fdr_restart": is_fdr_restart,
                            "fdr_source_ante": fdr_source_ante,
                        }
                    )
                else:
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
    if model_use_skip:
        bootstrap_kwargs["physics_summary"] = torch.from_numpy(
            np.ascontiguousarray(phys_summary_buf, dtype=np.float32)
        ).to(device)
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

    n = buffer.size
    dones_bool = buffer.dones[:n].astype(bool, copy=False)
    if defer_gae:
        if use_plr:
            raise RuntimeError("defer_gae is incompatible with PLR")
        advantages = np.zeros(0, dtype=np.float32)
        returns = np.zeros(0, dtype=np.float32)
        adv_stats: dict[str, Any] = {
            "_bootstrap_values": np.ascontiguousarray(bootstrap, dtype=np.float32)
        }
    else:
        advantages, returns, adv_stats = finalize_rollout_gae(
            buffer,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=bootstrap,
            gamma=gamma,
            gae_lambda=gae_lambda,
            gae_lambda_combat=gae_lambda_combat,
            gae_lambda_macro=gae_lambda_macro,
            value_std=float(value_std),
            value_std_state=value_std_state,
            value_std_min=float(value_std_min),
        )
    plr_telemetry: dict[str, Any] | None = None
    if use_plr:
        plr_manager.consume_advantages(advantages, row_task_ids, plr_ended_events)
        plr_telemetry = plr_manager.telemetry()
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
    }
    if plr_telemetry is not None:
        info["plr"] = plr_telemetry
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


class _FixedDeviceStepBuffers:
    """One disjoint pre-allocated host/device staging buffer set (zero aliasing)."""

    def __init__(
        self,
        batch_size: int,
        *,
        obs_version: str,
        device: torch.device,
        use_physics_skip: bool = False,
        physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    ) -> None:
        self.batch_size = int(batch_size)
        self.obs_version = normalize_obs_version(obs_version)
        self.device = device
        self.use_physics_skip = bool(use_physics_skip)
        self.physics_skip_dim = (
            int(physics_skip_dim) if self.use_physics_skip else 0
        )
        g_dim = global_token_dim_for_version(self.obs_version)
        dims = group_dims_for_version(self.obs_version)
        # Host staging arrays (unique per instance)
        self.at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        self.ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        self.at_bool_np = np.empty(
            (self.batch_size, POINTER_NUM_ACTION_TYPES), dtype=bool
        )
        self.ent_bool_np = np.empty(
            (self.batch_size, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            dtype=bool,
        )
        self.card_masks_np = np.zeros(self.batch_size, dtype=np.uint32)
        self.card_targets_u32_np = np.zeros(self.batch_size, dtype=np.uint32)
        self.action_types_u8_np = np.zeros(self.batch_size, dtype=np.uint8)
        self.entity_slots_u8_np = np.zeros(self.batch_size, dtype=np.uint8)
        # Device input tensors (unique storage per instance; never shared between A and B)
        self.g = torch.empty((self.batch_size, g_dim), dtype=torch.float32, device=device)
        self.groups = [
            torch.empty(
                (self.batch_size, GROUP_MAX_SLOTS[name], dims[name]),
                dtype=torch.float32,
                device=device,
            )
            for name in TOKEN_GROUPS
        ]
        self.cats = torch.empty(
            (self.batch_size, ENTITY_SLOTS, NUM_CAT_FIELDS),
            dtype=torch.int64,
            device=device,
        )
        self.pad = torch.empty(
            (self.batch_size, TOKEN_SEQ_LEN), dtype=torch.bool, device=device
        )
        self.at_mask = torch.empty(
            (self.batch_size, POINTER_NUM_ACTION_TYPES), dtype=torch.bool, device=device
        )
        self.ent_mask = torch.empty(
            (self.batch_size, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            dtype=torch.bool,
            device=device,
        )
        self.priv = torch.empty(
            (self.batch_size, PRIV_DIM), dtype=torch.float32, device=device
        )
        self.physics_summary = (
            torch.empty(
                (self.batch_size, self.physics_skip_dim),
                dtype=torch.float32,
                device=device,
            )
            if self.use_physics_skip
            else None
        )
        self.card_active_dev = None
        self.card_min_dev = None
        self.card_max_dev = None
        self.card_allowed_dev = None
        self.card_forced_dev = None

    def copy_from_state(self, state: NativeTokenRolloutState, *, use_priv: bool) -> bool:
        """Copy host Rust obs/masks into this buffer's disjoint device storage."""
        self.g.copy_(
            torch.from_numpy(np.ascontiguousarray(state.global_buf, dtype=np.float32))
        )
        arrs = flat_group_arrays(
            np.ascontiguousarray(state.group_buf, dtype=np.float32),
            obs_version=self.obs_version,
        )
        for dst, src in zip(self.groups, arrs):
            dst.copy_(torch.from_numpy(src))
        self.cats.copy_(
            torch.from_numpy(
                np.ascontiguousarray(state.cat_buf, dtype=np.int64).reshape(
                    self.batch_size, ENTITY_SLOTS, NUM_CAT_FIELDS
                )
            )
        )
        self.pad.copy_(
            torch.from_numpy(
                np.ascontiguousarray(state.pad_buf, dtype=np.uint8).view(np.bool_)
            )
        )
        if use_priv:
            self.priv.copy_(
                torch.from_numpy(np.ascontiguousarray(state.priv_buf, dtype=np.float32))
            )
        if self.use_physics_skip and self.physics_summary is not None:
            self.physics_summary.copy_(
                torch.from_numpy(
                    np.ascontiguousarray(state.physics_summary_buf, dtype=np.float32)
                )
            )
        self.at_bool_np[...] = (
            (state.action_type_mask_buf[:, None] >> self.at_bits[None, :])
            & np.uint32(1)
        ) != 0
        self.ent_bool_np[...] = (
            (state.entity_mask_buf[:, :, None] >> self.ent_shifts[None, None, :])
            & np.uint64(1)
        ) != 0
        self.at_mask.copy_(torch.from_numpy(self.at_bool_np))
        self.ent_mask.copy_(torch.from_numpy(self.ent_bool_np))
        any_card = bool(state.card_active_buf.any())
        return any_card

    def storage_ptrs(self) -> set[int]:
        """Return device storage pointers (used by unit tests to prove zero aliasing)."""
        ptrs = {
            int(self.g.data_ptr()),
            int(self.cats.data_ptr()),
            int(self.pad.data_ptr()),
            int(self.at_mask.data_ptr()),
            int(self.ent_mask.data_ptr()),
            int(self.priv.data_ptr()),
        }
        ptrs.update(int(t.data_ptr()) for t in self.groups)
        if self.physics_summary is not None:
            ptrs.add(int(self.physics_summary.data_ptr()))
        return ptrs


def _sum_counter_dict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, int]:
    keys = set(a.keys()) | set(b.keys())
    return {k: int(a.get(k, 0) or 0) + int(b.get(k, 0) or 0) for k in sorted(keys)}


def _merge_economy_block(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ra = int(a.get("runs", 0) or 0)
    rb = int(b.get("runs", 0) or 0)
    runs = ra + rb
    sa = int(a.get("shop_exit_samples", 0) or 0)
    sb = int(b.get("shop_exit_samples", 0) or 0)
    se = sa + sb
    aa = int(a.get("ante4_joker_samples", 0) or 0)
    ab = int(b.get("ante4_joker_samples", 0) or 0)
    a4 = aa + ab

    def _wmean(key: str, wa: int, wb: int, tot: int) -> float:
        if tot <= 0:
            return 0.0
        return (
            float(a.get(key, 0.0) or 0.0) * wa + float(b.get(key, 0.0) or 0.0) * wb
        ) / float(tot)

    return {
        "ante4_joker_samples": a4,
        "buy_and_use_share_of_shop_actions_pct": _wmean(
            "buy_and_use_share_of_shop_actions_pct", sa, sb, se
        ),
        "mean_buy_and_use_per_run": _wmean("mean_buy_and_use_per_run", ra, rb, runs),
        "mean_dollars_at_shop_exit": _wmean("mean_dollars_at_shop_exit", sa, sb, se),
        "mean_jokers_at_ante4": _wmean("mean_jokers_at_ante4", aa, ab, a4),
        "mean_jokers_at_end": _wmean("mean_jokers_at_end", ra, rb, runs),
        "mean_rerolls_per_run": _wmean("mean_rerolls_per_run", ra, rb, runs),
        "pct_rounds_at_interest_cap_25": _wmean(
            "pct_rounds_at_interest_cap_25", sa, sb, se
        ),
        "runs": runs,
        "shop_exit_samples": se,
    }


def merge_steering_metrics(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge two cumulative Rust `steering_metrics_json()` dicts accurately."""
    if not a:
        return dict(b)
    if not b:
        return dict(a)
    ep = int(a.get("episodes_finished", 0) or 0) + int(b.get("episodes_finished", 0) or 0)
    wins = int(a.get("wins", 0) or 0) + int(b.get("wins", 0) or 0)
    losses = int(a.get("losses", 0) or 0) + int(b.get("losses", 0) or 0)
    boss_deaths_by_name = _sum_counter_dict(
        a.get("boss_deaths_by_name") or {}, b.get("boss_deaths_by_name") or {}
    )
    boss_deaths_total = int(a.get("boss_deaths_total", 0) or 0) + int(
        b.get("boss_deaths_total", 0) or 0
    )
    death_ante_buckets = _sum_counter_dict(
        a.get("death_ante_buckets") or {}, b.get("death_ante_buckets") or {}
    )
    death_share = {
        k: (100.0 * v / losses) if losses > 0 else 0.0
        for k, v in death_ante_buckets.items()
    }
    by_stake_bucket: dict[str, dict[str, Any]] = {}
    for bk in ("gold_8", "mid_2_7", "white_1"):
        ba = (a.get("by_stake_bucket") or {}).get(bk) or {}
        bb = (b.get("by_stake_bucket") or {}).get(bk) or {}
        ea = int(ba.get("episodes", 0) or 0)
        eb = int(bb.get("episodes", 0) or 0)
        et = ea + eb
        wt = int(ba.get("wins", 0) or 0) + int(bb.get("wins", 0) or 0)
        ma = (
            (
                float(ba.get("mean_ante", 0.0) or 0.0) * ea
                + float(bb.get("mean_ante", 0.0) or 0.0) * eb
            )
            / float(et)
            if et > 0
            else 0.0
        )
        by_stake_bucket[bk] = {
            "episodes": et,
            "mean_ante": ma,
            "win_rate_pct": (100.0 * wt / et) if et > 0 else 0.0,
            "wins": wt,
        }
    top_killers = [
        {"boss": name, "deaths": cnt}
        for name, cnt in sorted(
            boss_deaths_by_name.items(), key=lambda kv: (-kv[1], kv[0])
        )[:3]
    ]
    near_loss = int(a.get("near_loss_count", 0) or 0) + int(
        b.get("near_loss_count", 0) or 0
    )
    missed_opps = int(a.get("missed_oneshot_clear_on_loss_lost_opportunities", 0) or 0) + int(
        b.get("missed_oneshot_clear_on_loss_lost_opportunities", 0) or 0
    )
    missed_clears = int(a.get("missed_oneshot_clear_on_loss_missed_clears", 0) or 0) + int(
        b.get("missed_oneshot_clear_on_loss_missed_clears", 0) or 0
    )
    rb_avail_dec = int(a.get("reroll_boss_available_decisions", 0) or 0) + int(
        b.get("reroll_boss_available_decisions", 0) or 0
    )
    rb_avail_lost = int(a.get("reroll_boss_available_lost_runs", 0) or 0) + int(
        b.get("reroll_boss_available_lost_runs", 0) or 0
    )
    rb_avail_runs = int(a.get("reroll_boss_available_runs", 0) or 0) + int(
        b.get("reroll_boss_available_runs", 0) or 0
    )
    rb_unused_lost = int(a.get("reroll_boss_available_unused_lost_runs", 0) or 0) + int(
        b.get("reroll_boss_available_unused_lost_runs", 0) or 0
    )
    rb_bd_avail = int(a.get("reroll_boss_boss_deaths_available", 0) or 0) + int(
        b.get("reroll_boss_boss_deaths_available", 0) or 0
    )
    rb_bd_unused = int(a.get("reroll_boss_boss_deaths_available_unused", 0) or 0) + int(
        b.get("reroll_boss_boss_deaths_available_unused", 0) or 0
    )
    rb_used_dec = int(a.get("reroll_boss_used_decisions", 0) or 0) + int(
        b.get("reroll_boss_used_decisions", 0) or 0
    )
    rb_used_lost = int(a.get("reroll_boss_used_lost_runs", 0) or 0) + int(
        b.get("reroll_boss_used_lost_runs", 0) or 0
    )
    rb_used_runs = int(a.get("reroll_boss_used_runs", 0) or 0) + int(
        b.get("reroll_boss_used_runs", 0) or 0
    )
    return {
        "boss_death_share_pct": (100.0 * boss_deaths_total / losses) if losses > 0 else 0.0,
        "boss_deaths_by_name": boss_deaths_by_name,
        "boss_deaths_total": boss_deaths_total,
        "by_stake_bucket": by_stake_bucket,
        "death_ante_bucket_share_pct": death_share,
        "death_ante_buckets": death_ante_buckets,
        "economy_lost": _merge_economy_block(
            a.get("economy_lost") or {}, b.get("economy_lost") or {}
        ),
        "economy_won": _merge_economy_block(
            a.get("economy_won") or {}, b.get("economy_won") or {}
        ),
        "episodes_finished": ep,
        "hands_left_at_death": _sum_counter_dict(
            a.get("hands_left_at_death") or {}, b.get("hands_left_at_death") or {}
        ),
        "losses": losses,
        "lost_runs_with_missed_oneshot_clear_rate_pct": (
            (
                float(a.get("lost_runs_with_missed_oneshot_clear_rate_pct", 0.0) or 0.0)
                * int(a.get("losses", 0) or 0)
                + float(b.get("lost_runs_with_missed_oneshot_clear_rate_pct", 0.0) or 0.0)
                * int(b.get("losses", 0) or 0)
            )
            / float(losses)
            if losses > 0
            else 0.0
        ),
        "missed_oneshot_clear_on_loss_lost_opportunities": missed_opps,
        "missed_oneshot_clear_on_loss_missed_clears": missed_clears,
        "missed_oneshot_clear_on_loss_rate_pct": (
            100.0 * missed_clears / missed_opps if missed_opps > 0 else 0.0
        ),
        "near_loss_count": near_loss,
        "near_loss_rate_pct": (100.0 * near_loss / losses) if losses > 0 else 0.0,
        "reroll_boss_available_decisions": rb_avail_dec,
        "reroll_boss_available_lost_runs": rb_avail_lost,
        "reroll_boss_available_runs": rb_avail_runs,
        "reroll_boss_available_unused_lost_rate_pct": (
            100.0 * rb_unused_lost / rb_avail_lost if rb_avail_lost > 0 else 0.0
        ),
        "reroll_boss_available_unused_lost_runs": rb_unused_lost,
        "reroll_boss_boss_deaths_available": rb_bd_avail,
        "reroll_boss_boss_deaths_available_unused": rb_bd_unused,
        "reroll_boss_boss_deaths_available_unused_rate_pct": (
            100.0 * rb_bd_unused / rb_bd_avail if rb_bd_avail > 0 else 0.0
        ),
        "reroll_boss_used_decisions": rb_used_dec,
        "reroll_boss_used_lost_runs": rb_used_lost,
        "reroll_boss_used_runs": rb_used_runs,
        "reroll_boss_used_when_available_rate_pct": (
            100.0 * rb_used_dec / rb_avail_dec if rb_avail_dec > 0 else 0.0
        ),
        "reroll_boss_used_when_available_run_rate_pct": (
            100.0 * rb_used_runs / rb_avail_runs if rb_avail_runs > 0 else 0.0
        ),
        "scope": "episode_end_rollout_counters",
        "score_ratio_buckets": _sum_counter_dict(
            a.get("score_ratio_buckets") or {}, b.get("score_ratio_buckets") or {}
        ),
        "top_killer_bosses": top_killers,
        "truncated": int(a.get("truncated", 0) or 0) + int(b.get("truncated", 0) or 0),
        "upstream_panic_resets": int(a.get("upstream_panic_resets", 0) or 0)
        + int(b.get("upstream_panic_resets", 0) or 0),
        "win_rate_pct": (100.0 * wins / ep) if ep > 0 else 0.0,
        "wins": wins,
    }


class _MergedEnvProxy:
    """Thin read-only facade merging telemetry across two ping-pong NativeHybridVecEnv halves."""

    def __init__(self, env_a: Any, env_b: Any) -> None:
        self._env_a = env_a
        self._env_b = env_b

    def steering_metrics_json(self) -> str:
        ma = json.loads(self._env_a.steering_metrics_json())
        mb = json.loads(self._env_b.steering_metrics_json())
        return json.dumps(merge_steering_metrics(ma, mb))

    def token_truncation_totals(self) -> list[int]:
        ta = [int(v) for v in self._env_a.token_truncation_totals()]
        tb = [int(v) for v in self._env_b.token_truncation_totals()]
        return [a + b for a, b in zip(ta, tb)]

    def card_mask_attempts(self) -> int:
        return int(self._env_a.card_mask_attempts()) + int(
            self._env_b.card_mask_attempts()
        )

    def card_mask_fallbacks(self) -> int:
        return int(self._env_a.card_mask_fallbacks()) + int(
            self._env_b.card_mask_fallbacks()
        )

    def fdr_stats_json(self) -> str:
        a = json.loads(self._env_a.fdr_stats_json())
        b = json.loads(self._env_b.fdr_stats_json())
        out = dict(a)
        for key in (
            "ring_len",
            "captured",
            "sampled",
            "expired",
            "evicted",
            "discarded_wins",
            "discarded_truncated",
        ):
            out[key] = int(a.get(key, 0) or 0) + int(b.get(key, 0) or 0)
        out["ring_cap"] = int(a.get("ring_cap", 0) or 0) + int(b.get("ring_cap", 0) or 0)
        out["enabled"] = bool(a.get("enabled") or b.get("enabled"))
        return json.dumps(out)


class NativePingPongRolloutState:
    """Two disjoint half-sized persistent native VecEnvs for A/B ping-pong overlap."""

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
        obs_version: str = "v7",
        deck: str = "b_red",
        back: str | None = None,
        fdr_mix_ratio: float = 0.0,
        fdr_min_ante: int = 2,
        fdr_max_ante: int = 5,
        fdr_ring_cap: int = 512,
        fdr_max_replays: int = 4,
        use_physics_skip: bool = False,
        physics_skip_dim: int = PHYSICS_SUMMARY_DIM,
    ) -> None:
        if int(n_envs) < 2 or int(n_envs) % 2 != 0:
            raise ValueError(
                f"NativePingPongRolloutState requires even n_envs >= 2, got {n_envs}"
            )
        self.n_envs = int(n_envs)
        self.half = self.n_envs // 2
        self.env_prefix = str(seed_prefix)
        self.hard_seeds = list(hard_seeds) if hard_seeds else None
        self.stop_on_win = bool(stop_on_win)
        self.enable_subset_scorer = bool(enable_subset_scorer)
        self.pointer_mode = bool(pointer_mode)
        self.obs_version = normalize_obs_version(obs_version)
        self.use_physics_skip = bool(use_physics_skip)
        self.physics_skip_dim = (
            int(physics_skip_dim) if self.use_physics_skip else 0
        )
        self.fdr_mix_ratio = float(fdr_mix_ratio)
        self.fdr_min_ante = int(fdr_min_ante)
        self.fdr_max_ante = int(fdr_max_ante)
        self.fdr_ring_cap = int(fdr_ring_cap)
        self.fdr_max_replays = int(fdr_max_replays)
        self.state_a = NativeTokenRolloutState(
            n_envs=self.half,
            n_threads=int(n_threads),
            stake=stake,
            seed_prefix=self.env_prefix,
            max_steps=max_steps,
            reward_mode=reward_mode,
            reward_cfg=reward_cfg,
            hard_seeds=self.hard_seeds,
            stop_on_win=stop_on_win,
            stake_mixture=stake_mixture,
            enable_subset_scorer=enable_subset_scorer,
            pointer_mode=pointer_mode,
            plr_manager=None,
            optimize_order=optimize_order,
            obs_version=self.obs_version,
            deck=deck,
            back=back,
            fdr_mix_ratio=self.fdr_mix_ratio,
            fdr_min_ante=self.fdr_min_ante,
            fdr_max_ante=self.fdr_max_ante,
            fdr_ring_cap=self.fdr_ring_cap,
            fdr_max_replays=self.fdr_max_replays,
            use_physics_skip=self.use_physics_skip,
            physics_skip_dim=self.physics_skip_dim or PHYSICS_SUMMARY_DIM,
        )
        self.state_b = NativeTokenRolloutState(
            n_envs=self.half,
            n_threads=int(n_threads),
            stake=stake,
            seed_prefix=f"{self.env_prefix}B_",
            max_steps=max_steps,
            reward_mode=reward_mode,
            reward_cfg=reward_cfg,
            hard_seeds=self.hard_seeds,
            stop_on_win=stop_on_win,
            stake_mixture=stake_mixture,
            enable_subset_scorer=enable_subset_scorer,
            pointer_mode=pointer_mode,
            plr_manager=None,
            optimize_order=optimize_order,
            obs_version=self.obs_version,
            deck=deck,
            back=back,
            fdr_mix_ratio=self.fdr_mix_ratio,
            fdr_min_ante=self.fdr_min_ante,
            fdr_max_ante=self.fdr_max_ante,
            fdr_ring_cap=self.fdr_ring_cap,
            fdr_max_replays=self.fdr_max_replays,
            use_physics_skip=self.use_physics_skip,
            physics_skip_dim=self.physics_skip_dim or PHYSICS_SUMMARY_DIM,
        )
        self.env = _MergedEnvProxy(self.state_a.env, self.state_b.env)
        self._buf_cache: dict[str, tuple[_FixedDeviceStepBuffers, _FixedDeviceStepBuffers]] = {}

    def device_buffers(
        self, device: torch.device
    ) -> tuple[_FixedDeviceStepBuffers, _FixedDeviceStepBuffers]:
        key = str(device)
        pair = self._buf_cache.get(key)
        if pair is None:
            pair = (
                _FixedDeviceStepBuffers(
                    self.half,
                    obs_version=self.obs_version,
                    device=device,
                    use_physics_skip=self.use_physics_skip,
                    physics_skip_dim=self.physics_skip_dim or PHYSICS_SUMMARY_DIM,
                ),
                _FixedDeviceStepBuffers(
                    self.half,
                    obs_version=self.obs_version,
                    device=device,
                    use_physics_skip=self.use_physics_skip,
                    physics_skip_dim=self.physics_skip_dim or PHYSICS_SUMMARY_DIM,
                ),
            )
            self._buf_cache[key] = pair
        return pair


def collect_rollout_native_pingpong(
    *,
    model: Any,
    device: torch.device,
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
    state: NativePingPongRolloutState,
    obs_version: str = "v7",
    value_std_state: dict[str, Any] | None = None,
    value_std_min: float = 1.0e-3,
    buffer_override: TokenRolloutBuffer | None = None,
    defer_gae: bool = False,
    profile_collector: bool = False,
    forward_fn: Any | None = None,
    fixed_buckets: bool = True,
) -> tuple[TokenRolloutBuffer, np.ndarray, np.ndarray, dict[str, Any]]:
    """Double-buffered A/B ping-pong rollout collector (N/2 + N/2, zero Speed Bias).

    Strictly overlaps ``Forward(X)`` (async GPU enqueue, zero ``.cpu()`` sync) with
    ``Step_Rust(Y)`` (GIL released via ``py.detach``). Each half owns completely disjoint
    host/device staging buffers and only reuses them after its own D2H sync finishes,
    guaranteeing zero buffer aliasing across CPU, MPS, and CUDA.
    """
    if not state.pointer_mode or not state.enable_subset_scorer:
        raise ValueError("collect_rollout_native_pingpong requires pointer_mode + subset_scorer")
    if normalize_obs_version(state.obs_version) != normalize_obs_version(obs_version):
        raise RuntimeError(
            f"obs_version mismatch: {state.obs_version!r} vs {normalize_obs_version(obs_version)!r}"
        )
    model_use_skip = bool(getattr(model, "use_physics_skip", False))
    model_skip_dim = (
        int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
        if model_use_skip
        else 0
    )
    if bool(getattr(state, "use_physics_skip", False)) != model_use_skip:
        raise RuntimeError(
            "pingpong state use_physics_skip does not match model.use_physics_skip"
        )
    if model_use_skip and int(getattr(state, "physics_skip_dim", 0)) != model_skip_dim:
        raise RuntimeError(
            "pingpong state physics_skip_dim does not match model.physics_skip_dim"
        )
    half = state.half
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
            bool(getattr(buffer, "use_physics_skip", False)) != model_use_skip
            or (model_use_skip and int(getattr(buffer, "physics_skip_dim", 0)) != model_skip_dim)
        ):
            raise ValueError("shared rollout slot physics_skip layout mismatch")
        buffer.size = 0
    else:
        buffer = TokenRolloutBuffer(
            total_steps,
            pin_memory=False,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version=normalize_obs_version(obs_version),
            use_physics_skip=model_use_skip,
            physics_skip_dim=model_skip_dim or PHYSICS_SUMMARY_DIM,
        )
    buf_a, buf_b = state.device_buffers(device)
    state_a, state_b = state.state_a, state.state_b
    use_priv = bool(getattr(model, "use_privileged_critic", False))
    need_full_infos = bool(
        reward_mode == "v2" and reward_cfg.get("ante_advance") is not None
    )
    use_fused_pointer = bool(
        hasattr(state_a.env, "step_batch_pointer_full_zero_copy")
        and hasattr(state_b.env, "step_batch_pointer_full_zero_copy")
    )
    if not use_fused_pointer:
        raise RuntimeError(
            "collect_rollout_native_pingpong requires step_batch_pointer_full_zero_copy"
        )
    idx_grid = np.arange(n_envs, dtype=np.int64)[:, None] * steps_per_env + np.arange(
        steps_per_env, dtype=np.int64
    )[None, :]
    idx_a_grid = idx_grid[:half]
    idx_b_grid = idx_grid[half:]

    outcomes: list[dict[str, Any]] = []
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

    fwd_callable = forward_fn or model

    def _prime_masks(st: NativeTokenRolloutState) -> None:
        st.env.write_combat_subsets_into(
            st.play_masks, st.play_feats, st.play_counts,
            st.disc_masks, st.disc_feats, st.disc_counts,
        )
        st.env.write_pointer_masks_into(
            st.action_type_mask_buf,
            st.entity_mask_buf,
            st.card_active_buf,
            st.card_min_buf,
            st.card_max_buf,
            st.card_allowed_buf,
            st.card_forced_buf,
        )

    def _enqueue_half(
        st: NativeTokenRolloutState,
        dbuf: _FixedDeviceStepBuffers,
    ) -> dict[str, Any]:
        nonlocal prof_h2d, prof_fwd
        if prof_on:
            _t0 = time.perf_counter()
        any_card = dbuf.copy_from_state(st, use_priv=use_priv)
        if prof_on:
            prof_h2d += time.perf_counter() - _t0
            _t1 = time.perf_counter()
        t_dec = time.perf_counter()
        with torch.inference_mode():
            fwd_extra: dict[str, Any] = {
                "privileged": dbuf.priv if use_priv else None,
                "compute_pointer_entity": False,
                "compute_aux_heads": False,
            }
            if model_use_skip:
                fwd_extra["physics_summary"] = dbuf.physics_summary
            out = fwd_callable(
                dbuf.g,
                dbuf.groups,
                dbuf.cats,
                dbuf.pad,
                **fwd_extra,
            )
            type_logits = out["policy_logits"].float()
            logp_type, _ = masked_distribution(type_logits, dbuf.at_mask)
            action_types = _sample_categorical_from_log_probs(
                logp_type,
                dbuf.at_mask,
                action_mode=action_mode,
                generator=generator,
                device_generator=device_generator,
            ).to(device=device, dtype=torch.long)
            type_logp = logp_type.gather(1, action_types.unsqueeze(1)).squeeze(1)
            values_t = out["value"].reshape(-1).float()
        if prof_on:
            prof_fwd += time.perf_counter() - _t1
        return {
            "out": out,
            "action_types": action_types,
            "type_logp": type_logp,
            "values_t": values_t,
            "any_card": any_card,
            "t_dec": t_dec,
        }

    def _finish_half_and_write(
        st: NativeTokenRolloutState,
        dbuf: _FixedDeviceStepBuffers,
        pending: dict[str, Any],
        idx: np.ndarray,
    ) -> np.ndarray:
        nonlocal prof_fwd, prof_card, prof_d2h
        nonlocal subset_play_steps, subset_discard_steps
        nonlocal subset_play_nonzero, subset_discard_nonzero, subset_missing
        nonlocal pointer_entity_decisions, pointer_card_decisions
        nonlocal pointer_card_selected_total, pointer_card_max_selected
        out = pending["out"]
        any_card = bool(pending["any_card"])
        card_timer_step: list[float] | None = [] if prof_on else None
        _t_fin0 = time.perf_counter()
        with torch.inference_mode():
            pointer_sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=dbuf.at_mask,
                entity_mask=dbuf.ent_mask,
                pad_mask=dbuf.pad,
                card_active=st.card_active_buf if any_card else None,
                card_min=st.card_min_buf if any_card else None,
                card_max=st.card_max_buf if any_card else None,
                card_allowed=st.card_allowed_buf if any_card else None,
                card_forced=st.card_forced_buf if any_card else None,
                action_mode=action_mode,
                generator=generator,
                device_generator=device_generator,
                need_entropy=False,
                card_timer_out=card_timer_step,
                has_any_card_active=any_card,
                precomputed_action_types=pending["action_types"],
                precomputed_type_logp=pending["type_logp"],
            )
            actions_cpu = pointer_sample.get("action_types_cpu")
            if actions_cpu is None:
                actions_cpu = pointer_sample["action_types"].detach().cpu()
            subset_idx_dev, subset_logp_dev = _score_and_select_active_subsets(
                model=model,
                cls_out=out["features"],
                hand_out=out["hand_out"],
                hand_pad_mask=out["hand_pad_mask"],
                actions_cpu=actions_cpu,
                play_masks_np=st.play_masks,
                play_feats_np=st.play_feats,
                play_counts_np=st.play_counts,
                disc_masks_np=st.disc_masks,
                disc_feats_np=st.disc_feats,
                disc_counts_np=st.disc_counts,
                action_mode=action_mode,
                generator=generator,
                device=device,
                device_generator=device_generator,
                return_device_tensors=(device.type != "cpu"),
                fixed_buckets=fixed_buckets,
            )
        if prof_on:
            _prof_sync()
            _card_s = sum(card_timer_step) if card_timer_step else 0.0
            prof_card += _card_s
            prof_fwd += max(0.0, (time.perf_counter() - _t_fin0) - _card_s)
            _t_d2h0 = time.perf_counter()
        latencies_ms.append(((time.perf_counter() - pending["t_dec"]) * 1000.0) / max(1, half))
        actions_np = actions_cpu.numpy().astype(np.int64, copy=False)
        if device.type != "cpu":
            base_lp_dev = (
                pointer_sample["type_logp"]
                + pointer_sample["entity_logp"]
                + pointer_sample["card_logp"]
            ).float()
            int_pack = torch.stack(
                [
                    pointer_sample["entity_slots"].long(),
                    pointer_sample["card_targets"].long(),
                    subset_idx_dev.long(),
                ],
                dim=0,
            ).detach().cpu().numpy()
            entity_slots_np = int_pack[0]
            card_targets_np = int_pack[1]
            subset_idx_np = int_pack[2]
            flt_pack = torch.stack(
                [base_lp_dev + subset_logp_dev.float(), pending["values_t"]], dim=0
            ).detach().cpu().numpy()
            logp_np = flt_pack[0].astype(np.float32, copy=True)
            values_np = flt_pack[1].astype(np.float32, copy=False)
        else:
            entity_slots_np = pointer_sample["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=False)
            card_targets_np = pointer_sample["card_targets"].detach().cpu().numpy().astype(np.int64, copy=False)
            subset_idx_np = (
                subset_idx_dev.detach().cpu().numpy().astype(np.int64, copy=False)
                if isinstance(subset_idx_dev, torch.Tensor)
                else subset_idx_dev
            )
            logp_np = (
                (
                    pointer_sample["type_logp"]
                    + pointer_sample["entity_logp"]
                    + pointer_sample["card_logp"]
                    + subset_logp_dev.float()
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=True)
            )
            values_np = pending["values_t"].detach().cpu().numpy().astype(np.float32, copy=False)

        bc = np.bincount(actions_np, minlength=POINTER_NUM_ACTION_TYPES)
        for at_val in range(POINTER_NUM_ACTION_TYPES):
            pointer_type_counts[at_val] += int(bc[at_val])
        active_entity_rows = np.isin(
            actions_np, np.array([5, 6, 7, 8, 11, 13, 14, 15], dtype=np.int64)
        )
        pointer_entity_decisions += int(active_entity_rows.sum())
        card_target_bits = card_targets_np & 0xFFFF
        card_rows = card_target_bits != 0
        pointer_card_decisions += int(card_rows.sum())
        if card_rows.any():
            counts = np.bitwise_count(card_target_bits[card_rows].astype(np.uint32))
            pointer_card_selected_total += int(counts.sum())
            pointer_card_max_selected = max(pointer_card_max_selected, int(counts.max()))

        dbuf.card_masks_np.fill(0)
        play_rows = np.nonzero(actions_np == 3)[0]
        if play_rows.size:
            play_valid = st.play_counts[play_rows] > 0
            subset_missing += int((~play_valid).sum())
            rv = play_rows[play_valid]
            sv = np.clip(subset_idx_np[rv], 0, SUBSET_MAX - 1)
            dbuf.card_masks_np[rv] = st.play_masks[rv, sv].astype(np.uint32)
            subset_play_steps += int(rv.size)
            subset_play_nonzero += int((sv != 0).sum())
        disc_rows = np.nonzero(actions_np == 4)[0]
        if disc_rows.size:
            disc_valid = st.disc_counts[disc_rows] > 0
            subset_missing += int((~disc_valid).sum())
            rv = disc_rows[disc_valid]
            sv = np.clip(subset_idx_np[rv], 0, SUBSET_MAX - 1)
            dbuf.card_masks_np[rv] = st.disc_masks[rv, sv].astype(np.uint32)
            subset_discard_steps += int(rv.size)
            subset_discard_nonzero += int((sv != 0).sum())

        phase_idx_np = st.global_buf[:, :6].argmax(axis=1).astype(np.int64, copy=False)
        ante_np = (st.global_buf[:, 6].astype(np.float64) * 8.0).astype(np.float32)
        dollars_np = (st.global_buf[:, 9].astype(np.float64) * 25.0).astype(np.float32)

        buffer.write_native_observations_at(
            idx,
            global_buf=st.global_buf,
            group_buf=st.group_buf,
            cat_buf=st.cat_buf,
            pad_buf=st.pad_buf,
            action_mask=st.masks,
            privileged_buf=st.priv_buf if use_priv else None,
            physics_summary_buf=(
                st.physics_summary_buf if model_use_skip else None
            ),
        )
        buffer.write_native_subsets_at(
            idx,
            actions=actions_np,
            play_masks=st.play_masks,
            play_feats=st.play_feats,
            play_counts=st.play_counts,
            disc_masks=st.disc_masks,
            disc_feats=st.disc_feats,
            disc_counts=st.disc_counts,
            chosen_idx=subset_idx_np,
        )
        buffer.write_native_pointer_at(
            idx,
            action_type_mask_bool=dbuf.at_bool_np,
            entity_mask_bool=dbuf.ent_bool_np,
            card_active=st.card_active_buf,
            card_min=st.card_min_buf,
            card_max=st.card_max_buf,
            card_allowed=st.card_allowed_buf,
            card_forced=st.card_forced_buf,
            entity_slots=entity_slots_np,
            card_targets=card_targets_np,
        )
        buffer.actions[idx] = actions_np
        buffer.log_probs[idx] = logp_np
        buffer.values[idx] = values_np
        buffer.phase_idx[idx] = phase_idx_np
        buffer.ante[idx] = ante_np
        buffer.dollars[idx] = dollars_np

        np.copyto(dbuf.action_types_u8_np, actions_np.astype(np.uint8, copy=False))
        np.copyto(dbuf.entity_slots_u8_np, entity_slots_np.astype(np.uint8, copy=False))
        np.copyto(dbuf.card_targets_u32_np, card_targets_np.astype(np.uint32, copy=False))
        if prof_on:
            prof_d2h += time.perf_counter() - _t_d2h0
        return idx

    def _step_rust(
        st: NativeTokenRolloutState,
        dbuf: _FixedDeviceStepBuffers,
        idx: np.ndarray,
    ) -> None:
        nonlocal prof_rust, refused, truncated, episodes_completed
        nonlocal fdr_episodes_completed, fdr_wins
        if prof_on:
            _t0 = time.perf_counter()
        step_kwargs: dict[str, Any] = {"full_infos": need_full_infos}
        if model_use_skip:
            step_kwargs["physics_summary"] = st.physics_summary_buf
        infos = st.env.step_batch_pointer_full_zero_copy(
            dbuf.action_types_u8_np,
            dbuf.entity_slots_u8_np,
            dbuf.card_masks_np,
            dbuf.card_targets_u32_np,
            st.rewards,
            st.dones,
            st.global_buf,
            st.group_buf,
            st.cat_buf.reshape(half, -1),
            st.pad_buf,
            st.priv_buf,
            st.play_masks,
            st.play_feats,
            st.play_counts,
            st.disc_masks,
            st.disc_feats,
            st.disc_counts,
            st.action_type_mask_buf,
            st.entity_mask_buf,
            st.card_active_buf,
            st.card_min_buf,
            st.card_max_buf,
            st.card_allowed_buf,
            st.card_forced_buf,
            **step_kwargs,
        )
        if prof_on:
            prof_rust += time.perf_counter() - _t0
        buffer.rewards[idx] = st.rewards
        buffer.dones[idx] = st.dones.astype(bool, copy=False)
        info_rows = (
            enumerate(infos)
            if need_full_infos
            else ((int(info["_env_index"]), info) for info in infos)
        )
        for i, info in info_rows:
            refused += 1 if info.get("refused") else 0
            if st.dones[i]:
                is_truncated = bool(info.get("TimeLimit.truncated", False))
                truncated += 1 if is_truncated else 0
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
                            st.env_prefix, i, int(st.episode_counters[i]), st.hard_seeds
                        ),
                        "won": won_episode,
                        "ante": int(info.get("ante", 1)),
                        "steps": int(info.get("steps", 0)),
                        "truncated": is_truncated,
                        "is_fdr_restart": is_fdr_restart,
                        "fdr_source_ante": fdr_source_ante,
                    }
                )
                st.episode_counters[i] += 1

    t0 = time.perf_counter()
    _prime_masks(state_a)
    _prime_masks(state_b)
    # Prime Group A async forward before entering the ping-pong loop.
    pending_a = _enqueue_half(state_a, buf_a)
    idx_b_prev: np.ndarray | None = None
    for step in range(steps_per_env):
        if idx_b_prev is not None:
            # Overlaps with pending_a GPU forward!
            _step_rust(state_b, buf_b, idx_b_prev)
        idx_a_cur = _finish_half_and_write(state_a, buf_a, pending_a, idx_a_grid[:, step])
        pending_b = _enqueue_half(state_b, buf_b)
        # Overlaps with pending_b GPU forward!
        _step_rust(state_a, buf_a, idx_a_cur)
        idx_b_prev = _finish_half_and_write(state_b, buf_b, pending_b, idx_b_grid[:, step])
        if step < steps_per_env - 1:
            pending_a = _enqueue_half(state_a, buf_a)
    if idx_b_prev is not None:
        _step_rust(state_b, buf_b, idx_b_prev)

    # Bootstrap values for both halves using their disjoint device buffers.
    def _bootstrap_half(st: NativeTokenRolloutState, dbuf: _FixedDeviceStepBuffers) -> np.ndarray:
        dbuf.copy_from_state(st, use_priv=use_priv)
        with torch.inference_mode():
            fwd_extra: dict[str, Any] = {
                "privileged": dbuf.priv if use_priv else None,
                "compute_pointer_entity": False,
                "compute_aux_heads": False,
            }
            if model_use_skip:
                fwd_extra["physics_summary"] = dbuf.physics_summary
            return (
                fwd_callable(
                    dbuf.g,
                    dbuf.groups,
                    dbuf.cats,
                    dbuf.pad,
                    **fwd_extra,
                )["value"]
                .reshape(-1)
                .float()
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )

    bootstrap = np.concatenate(
        [_bootstrap_half(state_a, buf_a), _bootstrap_half(state_b, buf_b)], axis=0
    ).astype(np.float32, copy=False)

    n = buffer.size
    dones_bool = buffer.dones[:n].astype(bool, copy=False)
    if defer_gae:
        advantages = np.zeros(0, dtype=np.float32)
        returns = np.zeros(0, dtype=np.float32)
        adv_stats: dict[str, Any] = {
            "_bootstrap_values": np.ascontiguousarray(bootstrap, dtype=np.float32)
        }
    else:
        advantages, returns, adv_stats = finalize_rollout_gae(
            buffer,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=bootstrap,
            gamma=gamma,
            gae_lambda=gae_lambda,
            gae_lambda_combat=gae_lambda_combat,
            gae_lambda_macro=gae_lambda_macro,
            value_std=float(value_std),
            value_std_state=value_std_state,
            value_std_min=float(value_std_min),
        )
    trunc_raw = [int(v) for v in state.env.token_truncation_totals()]
    trunc_counts = {name: trunc_raw[i] for i, name in enumerate(TOKEN_GROUPS)}
    trunc_counts["total"] = sum(trunc_raw)
    elapsed = max(1e-9, time.perf_counter() - t0)
    unfinished_cnt = int(
        (half - int(state_a.dones.astype(bool, copy=False).sum()))
        + (half - int(state_b.dones.astype(bool, copy=False).sum()))
    )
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
        "unfinished_envs_at_cycle_end": unfinished_cnt,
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
        "subset_rollout": {
            "play_steps": int(subset_play_steps),
            "discard_steps": int(subset_discard_steps),
            "play_nonzero_slot": int(subset_play_nonzero),
            "discard_nonzero_slot": int(subset_discard_nonzero),
            "missing": int(subset_missing),
        },
        "subset_batch_decision_ms": round(
            float(np.mean(latencies_ms)) if latencies_ms else 0.0, 4
        ),
        "pointer_rollout": {
            "action_type_counts": {
                str(i): int(v) for i, v in enumerate(pointer_type_counts) if v > 0
            },
            "entity_decisions": int(pointer_entity_decisions),
            "card_decisions": int(pointer_card_decisions),
            "card_selected_total": int(pointer_card_selected_total),
            "card_max_selected": int(pointer_card_max_selected),
            "card_max_steps": int(POINTER_CARD_MAX_STEPS),
        },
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
    if float(getattr(state, "fdr_mix_ratio", 0.0)) > 0.0 and hasattr(
        state.env, "fdr_stats_json"
    ):
        info["fdr"] = json.loads(state.env.fdr_stats_json())
    return buffer, advantages, returns, info


