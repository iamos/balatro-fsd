"""Tests for per-step TimeLimit truncation mask wiring (GAE/aux/collector)."""

from __future__ import annotations

import importlib.util
import types
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_trunc_test", REPO_ROOT / "scripts" / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _manual_gae_env(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    next_values: list[float],
    *,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    """fp64 recurrence matching compute_gae_2d -> float32 advantages."""
    r = np.asarray(rewards, dtype=np.float32).astype(np.float64)
    v = np.asarray(values, dtype=np.float32).astype(np.float64)
    nv = np.asarray(next_values, dtype=np.float32).astype(np.float64)
    adv = np.zeros(len(rewards), dtype=np.float32)
    last = 0.0
    gl = float(gamma) * float(gae_lambda)
    for t in range(len(rewards) - 1, -1, -1):
        delta = r[t] + float(gamma) * nv[t] - v[t]
        last = delta if bool(dones[t]) else delta + gl * last
        adv[t] = np.float32(last)
    return adv


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestTruncatedGaeAndAux(unittest.TestCase):
    def _buf(self, n_envs: int, steps: int, **fields):
        from balatro_fsd.training.token_online import TokenRolloutBuffer

        n = n_envs * steps
        buf = TokenRolloutBuffer(n, obs_version="v7")
        buf.size = n
        for key, value in fields.items():
            getattr(buf, key)[:n] = value
        return buf

    def test_gae_truncated_bootstraps_instead_of_terminal_zero(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae

        steps = 4
        values = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        rewards = np.array([0.0, 0.5, 0.0, 0.0], dtype=np.float32)
        dones = np.array([False, True, False, False], dtype=bool)
        trunc = np.array([False, False, False, False], dtype=bool)
        buf = self._buf(
            2,
            steps,
            values=np.concatenate([values, values]),
            rewards=np.concatenate([rewards, rewards]),
            dones=np.concatenate([dones, dones]),
            # Env 0: terminal at t=1. Env 1: TimeLimit truncated at t=1.
            truncated=np.concatenate([trunc, [False, True, False, False]]),
        )
        bootstrap = np.array([0.9, 0.9], dtype=np.float32)
        gamma, lam = 0.9, 0.8
        adv, ret, _stats = finalize_rollout_gae(
            buf,
            n_envs=2,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=gamma,
            gae_lambda=lam,
            value_std=1.0,
        )
        adj = adv.reshape(2, steps)
        ret2d = ret.reshape(2, steps)
        # Terminal env zeroes next value at t=1; truncated env bootstraps from
        # the next recorded value V(s') = values[2] = 0.3.
        exp_terminal = _manual_gae_env(
            rewards.tolist(),
            values.tolist(),
            dones.tolist(),
            [0.2, 0.0, 0.4, 0.9],
            gamma=gamma,
            gae_lambda=lam,
        )
        exp_truncated = _manual_gae_env(
            rewards.tolist(),
            values.tolist(),
            dones.tolist(),
            [0.2, 0.3, 0.4, 0.9],
            gamma=gamma,
            gae_lambda=lam,
        )
        np.testing.assert_allclose(adj[0], exp_terminal, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(adj[1], exp_truncated, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(
            ret2d[0], exp_terminal + values, rtol=0.0, atol=1e-7
        )
        np.testing.assert_allclose(
            ret2d[1], exp_truncated + values, rtol=0.0, atol=1e-7
        )
        self.assertNotAlmostEqual(float(adj[0, 1]), float(adj[1, 1]), places=4)
        self.assertAlmostEqual(float(adj[0, 1]), 0.3, places=6)
        self.assertAlmostEqual(float(adj[1, 1]), 0.57, places=6)

    def test_gae_truncated_last_step_uses_rollout_bootstrap(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae

        values = np.array([0.1, 0.2], dtype=np.float32)
        rewards = np.array([0.0, 0.4], dtype=np.float32)
        dones = np.array([False, True], dtype=bool)
        buf = self._buf(
            1,
            2,
            values=values,
            rewards=rewards,
            dones=dones,
            truncated=np.array([False, True], dtype=bool),
        )
        bootstrap = np.array([0.7], dtype=np.float32)
        gamma, lam = 0.9, 0.8
        adv, _ret, _stats = finalize_rollout_gae(
            buf,
            n_envs=1,
            steps_per_env=2,
            bootstrap=bootstrap,
            gamma=gamma,
            gae_lambda=lam,
            value_std=1.0,
        )
        exp = _manual_gae_env(
            rewards.tolist(),
            values.tolist(),
            dones.tolist(),
            [0.2, 0.7],
            gamma=gamma,
            gae_lambda=lam,
        )
        np.testing.assert_allclose(adv, exp, rtol=0.0, atol=1e-7)
        self.assertAlmostEqual(float(adv[1]), 0.83, places=6)

    def test_gae_no_truncation_bit_exact_and_legacy_absent_attr(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae

        rng = np.random.default_rng(7)
        n_envs, steps = 3, 5
        n = n_envs * steps
        buf = self._buf(
            n_envs,
            steps,
            values=rng.normal(size=n).astype(np.float32),
            rewards=rng.normal(size=n).astype(np.float32),
            dones=rng.random(n) < 0.25,
            truncated=np.zeros(n, dtype=bool),
            phase_idx=np.tile(np.arange(steps, dtype=np.int64), n_envs),
        )
        # Truncated bit set only where done (as collector guarantees).
        buf.truncated[:] = False
        bootstrap = rng.normal(size=n_envs).astype(np.float32)
        kw = dict(
            n_envs=n_envs,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
        )
        adv_new, ret_new, _ = finalize_rollout_gae(buf, **kw)
        legacy = types.SimpleNamespace(
            size=buf.size,
            values=buf.values,
            rewards=buf.rewards,
            dones=buf.dones,
            phase_idx=buf.phase_idx,
        )
        adv_old, ret_old, _ = finalize_rollout_gae(legacy, **kw)
        self.assertTrue(
            np.array_equal(adv_new.view(np.uint32), adv_old.view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_new.view(np.uint32), ret_old.view(np.uint32))
        )

    def test_aux_survival_targets_mask_truncated_episode(self) -> None:
        from balatro_fsd.training.policy_math import (
            compute_aux_survival_targets_2d,
        )

        gf = np.zeros((2, 4, 8), dtype=np.float32)
        dones = np.zeros((2, 4), dtype=bool)
        rewards = np.zeros((2, 4), dtype=np.float32)
        trunc = np.zeros((2, 4), dtype=bool)
        # Env 0: true terminal loss at t=2 (no progress).
        dones[0, 2] = True
        # Env 1: win at t=1 (rewards=1), then a new episode truncated at t=3.
        dones[1, 1] = True
        rewards[1, 1] = 1.0
        dones[1, 3] = True
        trunc[1, 3] = True
        gf[:, :, 6] = 1.0 / 8.0
        gf[:, :, 7] = 1.0 / 24.0

        t, v = compute_aux_survival_targets_2d(
            gf, dones, rewards, truncated_2d=trunc
        )
        # Env 0 terminal loss: t=0..2 labeled as loss (valid=1), t=3 tail unknown.
        np.testing.assert_array_equal(t[0], np.zeros((4, 2), dtype=np.float32))
        np.testing.assert_array_equal(v[0, :3], np.ones((3, 2), dtype=np.float32))
        np.testing.assert_array_equal(v[0, 3], np.zeros((2,), dtype=np.float32))
        # Env 1: t=0..1 valid win; truncated episode t=2..3 masked (valid=0).
        np.testing.assert_array_equal(t[1, :2], np.ones((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(v[1, :2], np.ones((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(t[1, 2:], np.zeros((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(v[1, 2:], np.zeros((2, 2), dtype=np.float32))

        # Without the truncated mask the truncated episode is mislabeled as a loss.
        t_legacy, v_legacy = compute_aux_survival_targets_2d(gf, dones, rewards)
        np.testing.assert_array_equal(
            v_legacy[1, 2:], np.ones((2, 2), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            t_legacy[1, 2:], np.zeros((2, 2), dtype=np.float32)
        )
        with self.assertRaises(ValueError):
            compute_aux_survival_targets_2d(
                gf, dones, rewards, truncated_2d=trunc[:1]
            )

    def test_layout_includes_truncated_field(self) -> None:
        from balatro_fsd.training.rollout_buffer import rollout_buffer_field_specs

        names = [spec[0] for spec in rollout_buffer_field_specs(4)]
        self.assertIn("dones", names)
        self.assertIn("truncated", names)

    def test_native_collector_propagates_per_step_truncated_mask(self) -> None:
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
        )

        mod = _load_train_module()
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
            use_bf16_autocast=False,
        )
        model.eval()
        n_envs = 2
        rollout_steps = 8  # steps_per_env = 4 when n_envs = 2
        buffer, _adv, _ret, info = mod.collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=n_envs,
            n_threads=2,
            rollout_steps=rollout_steps,
            cycle_prefix="TRUNC_COLLECT_",
            stake=1,
            max_steps=2,
            reward_mode="pure_win",
            reward_cfg={},
            action_mode="sample",
            generator=torch.Generator().manual_seed(3),
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
        )
        steps_per_env = int(info["steps_per_env"])
        n = int(buffer.size)
        self.assertEqual(n, n_envs * steps_per_env)
        trunc = np.asarray(buffer.truncated[:n], dtype=bool)
        dones = np.asarray(buffer.dones[:n], dtype=bool)
        self.assertEqual(trunc.shape, (n,))
        # Truncated implies done; max_steps=2 forces TimeLimit truncation quickly.
        self.assertTrue(bool(np.all(~trunc | dones)))
        self.assertGreaterEqual(int(trunc.sum()), n_envs)
        trunc_2d = trunc.reshape(n_envs, steps_per_env)
        self.assertTrue(bool(trunc_2d[:, 1].all()))
        outcome_trunc = sum(1 for o in info["outcomes"] if bool(o["truncated"]))
        self.assertEqual(outcome_trunc, int(trunc.sum()))


if __name__ == "__main__":
    unittest.main()
