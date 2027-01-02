"""Detached training-only KataGo multi-horizon auxiliary targets module.

This standalone module implements the KataGo-style auxiliary prediction pillar
described in ``MASTER_PLAN.md`` §9.2 without modifying the base policy/value
model or adding any keys to its 285-key inference ``state_dict``.

Design Guarantees
-----------------
1. **Pure RL Guardrail**: Base PPO reward remains pure win/loss (+1/0). Zero
   inference-time heuristics, zero action overrides, and zero arbitrary
   reward-shaping penalties.
2. **0-Key Inference Separation**: ``RunForesightHead`` is a standalone
   ``nn.Module`` persisted in a separate sidecar ``state_dict``. During live
   inference it is never instantiated or called (0 overhead, 0 checkpoint keys).
3. **AGENTS.md §3.2 Red-Team Compliance**:
   - No denominator-shrinking reward hacking: every target is derived strictly
     from forward trajectory outcomes and blind-entry / public snapshots.
   - Strict ``truncated``-tail masking: episodes terminated by truncation (or
     cut off at the rollout horizon) mask out unresolved future horizons to
     ``valid = 0.0`` and never leak across episode resets.
   - Public-State-Only contract: zero hidden RNG, future draw order, or
     unrevealed shop state inputs.
4. **Strict fp32 Numerical Safety**: All head forward passes and BCE/Huber
   losses cast inputs/targets to ``float32`` with finite-target masking,
   ``nan_to_num`` sanitization, and empty-mask safety (returns finite ``0.0``
   preserving autograd connectivity).

Concise Trainer Integration Snippet (<= 30 lines in ``ppo_trainer.py``)
-----------------------------------------------------------------------
```python
from balatro_fsd.training.run_foresight import (
    RunForesightHead,
    RunForesightLossWeights,
    compute_run_foresight_targets,
)

# Setup (once before training loop; separate from model optimizer/state_dict)
aux_head = RunForesightHead(d_model=model.d_model, detach_input=True).to(device)
aux_opt = torch.optim.AdamW(aux_head.parameters(), lr=3e-4)
aux_weights = RunForesightLossWeights()

# Per rollout update (convert [N, T] buffers -> [T, N] time-major layout)
aux_targets = compute_run_foresight_targets(
    antes=antes_nt.T,
    rounds=rounds_nt.T,
    dones=buffer.dones[:n].reshape(n_envs, steps).T,
    rewards=buffer.rewards[:n].reshape(n_envs, steps).T,
    truncated=trunc_nt.T,
    money=money_nt.T,
    is_boss=is_boss_nt.T,
    hands_left=hands_left_nt.T,
    in_combat=in_combat_nt.T,
    required_chips=required_chips_nt.T,
)
t_flat, v_flat = aux_targets.to_torch_flat(device=device)

# Per minibatch (using out["features"] from model forward; 0 keys added)
aux_loss, aux_metrics = aux_head.compute_loss(
    out["features"],
    {k: v[sub_idx] for k, v in t_flat.items()},
    {k: v[sub_idx] for k, v in v_flat.items()},
    weights=aux_weights,
)
# Detached mode: step aux_opt independently so base trunk is untouched.
# Coupled mode (detach_input=False, trunk_grad_scale > 0): add aux_loss.
```
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RUN_FORESIGHT_SCHEMA_VERSION = "run_foresight_v1"

SURVIVAL_TARGET_NAMES: tuple[str, ...] = (
    "surv_ante_1",
    "surv_ante_2",
    "surv_ante_3",
)
BOSS_TARGET_NAMES: tuple[str, ...] = ("boss_clear",)
ECON_BINARY_TARGET_NAMES: tuple[str, ...] = ("econ_interest_25",)
ECON_REGRESS_TARGET_NAMES: tuple[str, ...] = ("econ_delta_norm",)
COMBAT_TARGET_NAMES: tuple[str, ...] = ("oneshot_kill", "hl1_fatal_risk")

BINARY_TARGET_NAMES: tuple[str, ...] = (
    SURVIVAL_TARGET_NAMES
    + BOSS_TARGET_NAMES
    + ECON_BINARY_TARGET_NAMES
    + COMBAT_TARGET_NAMES
)
REGRESS_TARGET_NAMES: tuple[str, ...] = ECON_REGRESS_TARGET_NAMES
ALL_TARGET_NAMES: tuple[str, ...] = BINARY_TARGET_NAMES + REGRESS_TARGET_NAMES


def _to_numpy_2d(
    arr: np.ndarray | torch.Tensor,
    *,
    dtype: Any,
    name: str,
) -> np.ndarray:
    out = (
        arr.detach().cpu().numpy()
        if isinstance(arr, torch.Tensor)
        else np.asarray(arr)
    )
    if out.ndim != 2:
        raise ValueError(f"{name} must be 2D [T, N], got shape {out.shape}")
    return np.asarray(out, dtype=dtype)


def _scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity in forward; multiplies backward gradient by ``scale``."""
    s = float(scale)
    return x * s + x.detach() * (1.0 - s)


@dataclass(frozen=True)
class RunForesightLossWeights:
    """Per-target loss weights for ``RunForesightHead.compute_loss``."""

    surv_ante_1: float = 0.25
    surv_ante_2: float = 0.20
    surv_ante_3: float = 0.15
    boss_clear: float = 0.20
    econ_interest_25: float = 0.15
    econ_delta_norm: float = 0.10
    oneshot_kill: float = 0.15
    hl1_fatal_risk: float = 0.20

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in ALL_TARGET_NAMES}


@dataclass
class RunForesightTargets:
    """Time-major ``[T, N]`` auxiliary targets and validity masks.

    Each entry in ``targets`` and ``valid`` is a ``float32`` NumPy array of
    shape ``[T, N]``. Entries with ``valid == 0.0`` are strictly excluded from
    loss and gradient computation.
    """

    targets: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        first = self.targets[ALL_TARGET_NAMES[0]]
        return (int(first.shape[0]), int(first.shape[1]))

    def to_torch(
        self,
        device: torch.device | str | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Convert ``[T, N]`` targets and masks to ``float32`` tensors."""
        t_out = {
            k: torch.from_numpy(v).to(device=device, dtype=torch.float32)
            for k, v in self.targets.items()
        }
        v_out = {
            k: torch.from_numpy(v).to(device=device, dtype=torch.float32)
            for k, v in self.valid.items()
        }
        return t_out, v_out

    def to_torch_flat(
        self,
        device: torch.device | str | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Flatten ``[T, N]`` arrays to ``[T*N]`` ``float32`` tensors."""
        t_out = {
            k: torch.from_numpy(v.reshape(-1)).to(
                device=device, dtype=torch.float32
            )
            for k, v in self.targets.items()
        }
        v_out = {
            k: torch.from_numpy(v.reshape(-1)).to(
                device=device, dtype=torch.float32
            )
            for k, v in self.valid.items()
        }
        return t_out, v_out


def compute_run_foresight_targets(
    *,
    antes: np.ndarray | torch.Tensor,
    rounds: np.ndarray | torch.Tensor,
    dones: np.ndarray | torch.Tensor,
    rewards: np.ndarray | torch.Tensor,
    truncated: np.ndarray | torch.Tensor | None = None,
    money: np.ndarray | torch.Tensor | None = None,
    is_boss: np.ndarray | torch.Tensor | None = None,
    hands_left: np.ndarray | torch.Tensor | None = None,
    in_combat: np.ndarray | torch.Tensor | None = None,
    required_chips: np.ndarray | torch.Tensor | None = None,
    econ_horizon_rounds: int = 2,
    econ_interest_threshold: float = 25.0,
    econ_delta_scale: float = 25.0,
) -> RunForesightTargets:
    """Compute public-state-only ``[T, N]`` multi-horizon auxiliary targets.

    All inputs are time-major ``[T, N]`` (``T`` rollout steps, ``N`` envs).
    Episodes are segmented strictly at ``dones[t, e] == True`` so labels never
    leak across episode resets. Episodes ending in ``truncated == True`` or cut
    off at the rollout boundary (``dones[T-1, e] == False``) mask out all
    unresolved future horizons with ``valid = 0.0``.

    Target Groups
    -------------
    (a) ``surv_ante_1``, ``surv_ante_2``, ``surv_ante_3``: binary probability
        of reaching ``ante + k`` (or winning the run) within the episode.
    (b) ``boss_clear``: binary probability of clearing the current boss blind
        (computed only on steps where ``is_boss`` is ``True``).
    (c) ``econ_interest_25``: binary probability of reaching
        ``money >= econ_interest_threshold`` within the next
        ``econ_horizon_rounds`` rounds; ``econ_delta_norm``: clipped dollar
        change ``clip((money_future - money_now) / econ_delta_scale, -1, 1)``
        measured at the exact horizon round boundary.
    (d) ``oneshot_kill``: binary indicator that the current combat blind clears
        using at most 1 played hand (discards allowed); ``hl1_fatal_risk``:
        binary indicator that a ``hands_left == 1`` combat state loses the
        blind.
    """
    if econ_horizon_rounds < 1:
        raise ValueError(
            f"econ_horizon_rounds must be >= 1, got {econ_horizon_rounds}"
        )
    if not np.isfinite(econ_delta_scale) or econ_delta_scale <= 0.0:
        raise ValueError(
            f"econ_delta_scale must be finite and > 0, got {econ_delta_scale}"
        )

    antes_arr = _to_numpy_2d(antes, dtype=np.int32, name="antes")
    t_steps, n_envs = antes_arr.shape
    expected_shape = (t_steps, n_envs)

    rounds_arr = _to_numpy_2d(rounds, dtype=np.int32, name="rounds")
    dones_arr = _to_numpy_2d(dones, dtype=bool, name="dones")
    rewards_arr = _to_numpy_2d(rewards, dtype=np.float32, name="rewards")

    for name, arr in (
        ("rounds", rounds_arr),
        ("dones", dones_arr),
        ("rewards", rewards_arr),
    ):
        if arr.shape != expected_shape:
            raise ValueError(
                f"{name} shape {arr.shape} != antes shape {expected_shape}"
            )

    trunc_arr: np.ndarray | None = None
    if truncated is not None:
        trunc_arr = _to_numpy_2d(truncated, dtype=bool, name="truncated")
        if trunc_arr.shape != expected_shape:
            raise ValueError(
                f"truncated shape {trunc_arr.shape} != {expected_shape}"
            )

    money_arr: np.ndarray | None = None
    if money is not None:
        money_arr = _to_numpy_2d(money, dtype=np.float32, name="money")
        if money_arr.shape != expected_shape:
            raise ValueError(f"money shape {money_arr.shape} != {expected_shape}")

    boss_arr: np.ndarray | None = None
    if is_boss is not None:
        boss_arr = _to_numpy_2d(is_boss, dtype=bool, name="is_boss")
        if boss_arr.shape != expected_shape:
            raise ValueError(
                f"is_boss shape {boss_arr.shape} != {expected_shape}"
            )

    hands_arr: np.ndarray | None = None
    if hands_left is not None:
        hands_arr = _to_numpy_2d(hands_left, dtype=np.int32, name="hands_left")
        if hands_arr.shape != expected_shape:
            raise ValueError(
                f"hands_left shape {hands_arr.shape} != {expected_shape}"
            )

    combat_arr: np.ndarray | None = None
    if in_combat is not None:
        combat_arr = _to_numpy_2d(in_combat, dtype=bool, name="in_combat")
        if combat_arr.shape != expected_shape:
            raise ValueError(
                f"in_combat shape {combat_arr.shape} != {expected_shape}"
            )
    elif hands_arr is not None:
        combat_arr = hands_arr > 0

    req_chips_arr: np.ndarray | None = None
    if required_chips is not None:
        req_chips_arr = _to_numpy_2d(
            required_chips, dtype=np.float32, name="required_chips"
        )
        if req_chips_arr.shape != expected_shape:
            raise ValueError(
                f"required_chips shape {req_chips_arr.shape} != {expected_shape}"
            )

    targets = {
        name: np.zeros(expected_shape, dtype=np.float32)
        for name in ALL_TARGET_NAMES
    }
    valid = {
        name: np.zeros(expected_shape, dtype=np.float32)
        for name in ALL_TARGET_NAMES
    }

    horizon = int(econ_horizon_rounds)
    threshold = float(econ_interest_threshold)
    delta_scale = float(econ_delta_scale)

    for e in range(n_envs):
        t_start = 0
        while t_start < t_steps:
            # Find inclusive end index of the current episode segment.
            t_end = t_start
            while t_end < t_steps - 1 and not dones_arr[t_end, e]:
                t_end += 1

            is_done = bool(dones_arr[t_end, e])
            is_trunc_flag = (
                bool(trunc_arr[t_end, e]) if trunc_arr is not None else False
            )
            if not is_done or is_trunc_flag:
                ep_truncated = True
                ep_won = False
                ep_lost = False
            else:
                ep_truncated = False
                ep_won = bool(
                    np.isfinite(rewards_arr[t_end, e])
                    and rewards_arr[t_end, e] > 0.5
                )
                ep_lost = not ep_won

            seg_antes = antes_arr[t_start : t_end + 1, e]
            seg_rounds = rounds_arr[t_start : t_end + 1, e]
            seg_len = t_end - t_start + 1

            # Suffix maxima for strict forward reachability within segment.
            suffix_max_ante = np.maximum.accumulate(seg_antes[::-1])[::-1]
            suffix_max_round = np.maximum.accumulate(seg_rounds[::-1])[::-1]

            # (a) Upcoming 1-3 Ante survival targets
            for offset in range(seg_len):
                t = t_start + offset
                a_t = int(seg_antes[offset])
                max_a = int(suffix_max_ante[offset])
                for k, name in enumerate(SURVIVAL_TARGET_NAMES, start=1):
                    if ep_won or max_a >= a_t + k:
                        targets[name][t, e] = 1.0
                        valid[name][t, e] = 1.0
                    elif ep_lost:
                        targets[name][t, e] = 0.0
                        valid[name][t, e] = 1.0
                    # else ep_truncated -> remain (0.0, 0.0)

            # (b) Boss blind clear probability
            if boss_arr is not None:
                for offset in range(seg_len):
                    t = t_start + offset
                    if not boss_arr[t, e]:
                        continue
                    a_t = int(seg_antes[offset])
                    r_t = int(seg_rounds[offset])
                    cleared = (
                        ep_won
                        or int(suffix_max_ante[offset]) > a_t
                        or int(suffix_max_round[offset]) > r_t
                    )
                    if cleared:
                        targets["boss_clear"][t, e] = 1.0
                        valid["boss_clear"][t, e] = 1.0
                    elif ep_lost:
                        targets["boss_clear"][t, e] = 0.0
                        valid["boss_clear"][t, e] = 1.0
                    # else ep_truncated -> remain (0.0, 0.0)

            # (c) Economy targets: $25 interest reach + bounded dollar growth
            if money_arr is not None:
                seg_money = money_arr[t_start : t_end + 1, e]
                for offset in range(seg_len):
                    t = t_start + offset
                    m_t = float(seg_money[offset])
                    if not np.isfinite(m_t):
                        continue
                    r_t = int(seg_rounds[offset])
                    r_goal = r_t + horizon

                    # Scan strictly forward within this episode segment.
                    hit_25 = False
                    reached_goal = False
                    goal_money: float | None = None
                    for u_off in range(offset + 1, seg_len):
                        r_u = int(seg_rounds[u_off])
                        m_u = float(seg_money[u_off])
                        if r_u <= r_t:
                            continue
                        if r_u <= r_goal and np.isfinite(m_u) and m_u >= threshold:
                            hit_25 = True
                        if r_u >= r_goal:
                            reached_goal = True
                            if np.isfinite(m_u):
                                goal_money = m_u
                            break

                    if hit_25:
                        targets["econ_interest_25"][t, e] = 1.0
                        valid["econ_interest_25"][t, e] = 1.0
                    elif reached_goal or ep_lost:
                        targets["econ_interest_25"][t, e] = 0.0
                        valid["econ_interest_25"][t, e] = 1.0
                    # else unresolved (truncated/horizon) -> remain (0.0, 0.0)

                    if reached_goal and goal_money is not None:
                        delta_norm = float(
                            np.clip(
                                (goal_money - m_t) / delta_scale, -1.0, 1.0
                            )
                        )
                        targets["econ_delta_norm"][t, e] = delta_norm
                        valid["econ_delta_norm"][t, e] = 1.0
                    # else exact horizon unobserved -> remain (0.0, 0.0)

            # (d) Combat blind-level targets: oneshot_kill & hl1_fatal_risk
            if combat_arr is not None and hands_arr is not None:
                seg_combat = combat_arr[t_start : t_end + 1, e]
                seg_hands = hands_arr[t_start : t_end + 1, e]
                offset = 0
                while offset < seg_len:
                    if not seg_combat[offset]:
                        offset += 1
                        continue
                    # Contiguous combat blind sharing (ante, round).
                    a_b = int(seg_antes[offset])
                    r_b = int(seg_rounds[offset])
                    b_start = offset
                    b_end = offset
                    while (
                        b_end + 1 < seg_len
                        and seg_combat[b_end + 1]
                        and int(seg_antes[b_end + 1]) == a_b
                        and int(seg_rounds[b_end + 1]) == r_b
                    ):
                        b_end += 1

                    # Determine blind outcome strictly within this episode.
                    next_off = b_end + 1
                    if next_off < seg_len:
                        blind_cleared = (
                            int(seg_rounds[next_off]) > r_b
                            or int(seg_antes[next_off]) > a_b
                            or int(suffix_max_round[next_off]) > r_b
                        )
                        blind_lost = ep_lost and not blind_cleared
                        blind_unresolved = not (blind_cleared or blind_lost)
                    else:
                        blind_cleared = ep_won
                        blind_lost = ep_lost
                        blind_unresolved = ep_truncated

                    if not blind_unresolved:
                        start_hands = int(seg_hands[b_start])
                        end_hands = int(seg_hands[b_end])
                        # Discards keep hands_left constant; playing >1 hand
                        # decrements hands_left before the final blind step.
                        is_oneshot = blind_cleared and (
                            start_hands - end_hands <= 0
                        )
                        for u_off in range(b_start, b_end + 1):
                            t = t_start + u_off
                            req_ok = True
                            if req_chips_arr is not None:
                                rc = float(req_chips_arr[t, e])
                                req_ok = np.isfinite(rc) and rc > 0.0
                            if req_ok:
                                targets["oneshot_kill"][t, e] = (
                                    1.0 if is_oneshot else 0.0
                                )
                                valid["oneshot_kill"][t, e] = 1.0
                            if int(seg_hands[u_off]) == 1:
                                targets["hl1_fatal_risk"][t, e] = (
                                    1.0 if blind_lost else 0.0
                                )
                                valid["hl1_fatal_risk"][t, e] = 1.0

                    offset = b_end + 1

            t_start = t_end + 1

    meta: dict[str, Any] = {
        "schema_version": RUN_FORESIGHT_SCHEMA_VERSION,
        "shape": expected_shape,
        "econ_horizon_rounds": horizon,
        "econ_interest_threshold": threshold,
        "econ_delta_scale": delta_scale,
    }
    return RunForesightTargets(targets=targets, valid=valid, meta=meta)


class RunForesightHead(nn.Module):
    """Detached training-only auxiliary prediction head (0 inference keys).

    Lives completely outside the base ``EntityTokenTransformer`` ``state_dict``
    so the production 285-key inference checkpoint and live latency are
    unaffected.

    Parameters
    ----------
    d_model:
        Width of the trunk representation vector (e.g. ``out["features"]``).
    hidden_dim:
        Hidden width of the shared 2-layer auxiliary MLP.
    detach_input:
        If ``True`` (default), input features are strictly detached so zero
        gradients enter the base policy/value trunk.
    trunk_grad_scale:
        Optional gradient multiplier when ``detach_input=False``. Values ``> 0``
        scale gradients flowing into the trunk; ``0.0`` detaches completely.
    huber_delta:
        Delta parameter for ``econ_delta_norm`` Smooth L1 / Huber loss.
    """

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 128,
        *,
        detach_input: bool = True,
        trunk_grad_scale: float = 0.0,
        huber_delta: float = 0.5,
    ) -> None:
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError(
                f"d_model ({d_model}) and hidden_dim ({hidden_dim}) must be > 0"
            )
        if not np.isfinite(trunk_grad_scale) or trunk_grad_scale < 0.0:
            raise ValueError(
                f"trunk_grad_scale must be finite and >= 0, got {trunk_grad_scale}"
            )
        if not np.isfinite(huber_delta) or huber_delta <= 0.0:
            raise ValueError(
                f"huber_delta must be finite and > 0, got {huber_delta}"
            )

        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.detach_input = bool(detach_input)
        self.trunk_grad_scale = float(trunk_grad_scale)
        self.huber_delta = float(huber_delta)

        self.proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.hidden_dim),
            nn.GELU(),
        )
        self.binary_heads = nn.ModuleDict(
            {name: nn.Linear(self.hidden_dim, 1) for name in BINARY_TARGET_NAMES}
        )
        self.regress_heads = nn.ModuleDict(
            {name: nn.Linear(self.hidden_dim, 1) for name in REGRESS_TARGET_NAMES}
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for head in (*self.binary_heads.values(), *self.regress_heads.values()):
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.zeros_(head.bias)

    def _prepare_input(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[-1] != self.d_model:
            raise ValueError(
                f"features must have shape [B, {self.d_model}], got {tuple(features.shape)}"
            )
        x = features.float()
        if self.detach_input or self.trunk_grad_scale == 0.0:
            return x.detach()
        if self.trunk_grad_scale != 1.0:
            return _scale_gradient(x, self.trunk_grad_scale)
        return x

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return strictly ``float32`` predictions ``[B]`` for all 8 targets."""
        h = self.proj(self._prepare_input(features))
        preds: dict[str, torch.Tensor] = {}
        for name, head in self.binary_heads.items():
            preds[name] = head(h).squeeze(-1).float()
        for name, head in self.regress_heads.items():
            preds[name] = head(h).squeeze(-1).float()
        return preds

    def compute_loss(
        self,
        features: torch.Tensor,
        targets: dict[str, torch.Tensor] | RunForesightTargets,
        valid_masks: dict[str, torch.Tensor] | None = None,
        weights: RunForesightLossWeights | dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute masked ``float32`` multi-horizon auxiliary loss and metrics.

        Returns ``(total_loss, metrics_dict)``. Empty / all-masked batches
        return a finite ``0.0`` ``float32`` scalar connected to the head graph
        so ``loss.backward()`` is always safe.
        """
        if isinstance(targets, RunForesightTargets):
            t_dict, v_dict = targets.to_torch_flat(device=features.device)
        else:
            t_dict = targets
            v_dict = valid_masks or {}

        if weights is None:
            w_dict = RunForesightLossWeights().as_dict()
        elif isinstance(weights, RunForesightLossWeights):
            w_dict = weights.as_dict()
        else:
            w_dict = {
                name: float(weights.get(name, 0.0)) for name in ALL_TARGET_NAMES
            }

        preds = self.forward(features)
        zero_anchor = sum((p.sum() * 0.0 for p in preds.values()), preds[ALL_TARGET_NAMES[0]].new_zeros(()))
        total_loss = zero_anchor.float()
        metrics: dict[str, float] = {}

        batch_size = int(features.shape[0])
        total_weight_used = 0.0

        for name in ALL_TARGET_NAMES:
            pred = preds[name].float()
            w = w_dict.get(name, 0.0)
            if name not in t_dict or not np.isfinite(w) or w <= 0.0 or batch_size == 0:
                metrics[f"aux_{name}_loss"] = 0.0
                metrics[f"aux_{name}_valid_frac"] = 0.0
                continue

            raw_t = t_dict[name].to(device=pred.device, dtype=torch.float32).reshape(-1)
            if raw_t.shape != pred.shape:
                raise ValueError(
                    f"target '{name}' shape {tuple(raw_t.shape)} != pred shape {tuple(pred.shape)}"
                )
            if name in v_dict:
                raw_v = (
                    v_dict[name]
                    .to(device=pred.device, dtype=torch.float32)
                    .reshape(-1)
                )
                if raw_v.shape != pred.shape:
                    raise ValueError(
                        f"valid mask '{name}' shape {tuple(raw_v.shape)} != pred shape {tuple(pred.shape)}"
                    )
            else:
                raw_v = torch.ones_like(pred)

            finite_mask = torch.isfinite(raw_t) & torch.isfinite(raw_v) & torch.isfinite(pred)
            eff_valid = torch.where(
                finite_mask,
                (raw_v > 0.5).to(dtype=torch.float32),
                torch.zeros_like(raw_v),
            )
            safe_t = torch.nan_to_num(raw_t, nan=0.0, posinf=0.0, neginf=0.0)
            safe_pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

            valid_count = eff_valid.sum()
            valid_frac = float((valid_count / max(1, batch_size)).item())
            metrics[f"aux_{name}_valid_frac"] = valid_frac

            if float(valid_count.item()) <= 0.0:
                metrics[f"aux_{name}_loss"] = 0.0
                continue

            if name in BINARY_TARGET_NAMES:
                safe_t = safe_t.clamp(0.0, 1.0)
                elem_loss = F.binary_cross_entropy_with_logits(
                    safe_pred, safe_t, reduction="none"
                )
            else:
                safe_t = safe_t.clamp(-1.0, 1.0)
                elem_loss = F.smooth_l1_loss(
                    safe_pred, safe_t, beta=self.huber_delta, reduction="none"
                )

            masked_loss = (elem_loss * eff_valid).sum() / valid_count.clamp(min=1.0)
            total_loss = total_loss + w * masked_loss
            total_weight_used += w
            metrics[f"aux_{name}_loss"] = float(masked_loss.detach().item())

        metrics["aux_total_loss"] = float(total_loss.detach().item())
        metrics["aux_active_weight"] = float(total_weight_used)
        return total_loss.float(), metrics

    def export_config(self) -> dict[str, Any]:
        """Return JSON-serializable head config for sidecar checkpoints."""
        return {
            "schema_version": RUN_FORESIGHT_SCHEMA_VERSION,
            "d_model": self.d_model,
            "hidden_dim": self.hidden_dim,
            "detach_input": self.detach_input,
            "trunk_grad_scale": self.trunk_grad_scale,
            "huber_delta": self.huber_delta,
            "binary_targets": list(BINARY_TARGET_NAMES),
            "regress_targets": list(REGRESS_TARGET_NAMES),
        }

    def sidecar_state_dict(self) -> dict[str, Any]:
        """Package head weights separately from the 285-key model checkpoint."""
        return {
            "schema_version": RUN_FORESIGHT_SCHEMA_VERSION,
            "config": self.export_config(),
            "state_dict": self.state_dict(),
        }

    def load_sidecar_state_dict(self, payload: dict[str, Any]) -> None:
        """Load weights from a ``sidecar_state_dict`` payload."""
        version = payload.get("schema_version")
        if version != RUN_FORESIGHT_SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema_version {RUN_FORESIGHT_SCHEMA_VERSION!r}, got {version!r}"
            )
        self.load_state_dict(payload["state_dict"], strict=True)


__all__ = [
    "ALL_TARGET_NAMES",
    "BINARY_TARGET_NAMES",
    "BOSS_TARGET_NAMES",
    "COMBAT_TARGET_NAMES",
    "ECON_BINARY_TARGET_NAMES",
    "ECON_REGRESS_TARGET_NAMES",
    "RUN_FORESIGHT_SCHEMA_VERSION",
    "RunForesightHead",
    "RunForesightLossWeights",
    "RunForesightTargets",
    "REGRESS_TARGET_NAMES",
    "SURVIVAL_TARGET_NAMES",
    "compute_run_foresight_targets",
]
