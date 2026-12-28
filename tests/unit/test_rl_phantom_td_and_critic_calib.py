"""CPU-only unit tests for full-episode p_win propagation, critic calibration alignment,
hand-consumption transition-class GAE, and value-support metadata safety.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _manual_gae_trajectory(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
    lambda_by_step: np.ndarray | None = None,
) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float32).astype(np.float64)
    v = np.asarray(values, dtype=np.float32).astype(np.float64)
    nv = np.asarray(next_values, dtype=np.float32).astype(np.float64)
    adv = np.zeros(len(rewards), dtype=np.float32)
    last = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        delta = r[t] + float(gamma) * nv[t] - v[t]
        lam_t = (
            float(gae_lambda)
            if lambda_by_step is None
            else float(lambda_by_step[t])
        )
        last = (
            delta
            if bool(dones[t])
            else delta + float(gamma) * lam_t * last
        )
        adv[t] = np.float32(last)
    return adv


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestFullEpisodePwinPropagation(unittest.TestCase):
    @staticmethod
    def _blocks_from_tracker(chunk):
        blocks = {}
        for env in range(chunk.unresolved_mask.shape[0]):
            keys = chunk.row_keys[env][chunk.unresolved_mask[env]]
            if keys.size == 0:
                continue
            blocks[int(env)] = {
                "global": keys.astype(np.float32).reshape(-1, 1).copy(),
                "pad_mask": np.zeros((keys.size, 3), dtype=bool),
            }
        return blocks

    def test_multi_chunk_long_win_and_short_loss_propagation(self) -> None:
        from balatro_fsd.training.policy_math import (
            PwinEpisodeTracker,
            PwinReplayCache,
        )

        tracker = PwinEpisodeTracker(n_envs=2)
        cache = PwinReplayCache(
            n_envs=2, max_pending_per_env=16, max_replay_rows=16
        )
        # Env 0: long winning episode spanning chunks 0..2 (3 rows per chunk).
        # Env 1 chunk 0: short loss ends at t=1; t=2 starts next episode.
        dones0 = np.array(
            [[False, False, False], [False, True, False]], dtype=bool
        )
        rewards0 = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32
        )
        c0 = tracker.observe_chunk(dones0, rewards0)
        # Short loss labelled inside chunk; long win is still unresolved.
        np.testing.assert_array_equal(c0.targets[1, :2], [0.0, 0.0])
        np.testing.assert_array_equal(c0.valid[1, :2], [1.0, 1.0])
        np.testing.assert_array_equal(c0.valid[0], [0.0, 0.0, 0.0])
        self.assertEqual(c0.valid[1, 2], 0.0)
        np.testing.assert_array_equal(
            c0.unresolved_mask,
            [[True, True, True], [False, False, True]],
        )
        c0_settled = c0.settled_envs.tolist()
        self.assertEqual(c0_settled, [])
        r0 = cache.consume_chunk(
            settled_envs=c0.settled_envs,
            settled_targets=c0.settled_targets,
            discarded_envs=c0.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c0),
        )
        self.assertIsNone(r0)
        self.assertEqual(cache.pending_rows, 4)  # 3 env0 + 1 env1
        c0_env0_keys = c0.row_keys[0, :].copy()
        c0_env1_tail_key = int(c0.row_keys[1, 2])

        # Chunk 1: env0 still ongoing; env1 wins at t=2 (episode started chunk0 t=2).
        dones1 = np.array(
            [[False, False, False], [False, False, True]], dtype=bool
        )
        rewards1 = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
        )
        c1 = tracker.observe_chunk(dones1, rewards1)
        self.assertEqual(c1.settled_envs.tolist(), [1])
        self.assertEqual(c1.settled_targets.tolist(), [1.0])
        self.assertEqual(
            [arr.tolist() for arr in c1.settled_keys], [[c0_env1_tail_key]]
        )
        np.testing.assert_array_equal(c1.valid[1], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(c1.targets[1], [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(c1.unresolved_mask[0], [True, True, True])
        np.testing.assert_array_equal(c1.unresolved_mask[1], [False, False, False])
        r1 = cache.consume_chunk(
            settled_envs=c1.settled_envs,
            settled_targets=c1.settled_targets,
            discarded_envs=c1.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c1),
        )
        assert r1 is not None
        self.assertEqual(r1["targets"].tolist(), [1.0])
        self.assertEqual(r1["global"].reshape(-1).tolist(), [float(c0_env1_tail_key)])
        self.assertNotIn("privileged", r1)
        c1_env0_keys = c1.row_keys[0, :].copy()

        # Chunk 2: env0 long win terminates at t=1; t=2 starts a new unresolved episode.
        dones2 = np.array(
            [[False, True, False], [False, False, False]], dtype=bool
        )
        rewards2 = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32
        )
        c2 = tracker.observe_chunk(dones2, rewards2)
        self.assertEqual(c2.settled_envs.tolist(), [0])
        self.assertEqual(c2.settled_targets.tolist(), [1.0])
        settled_keys = c2.settled_keys[0]
        expected_prior = np.concatenate([c0_env0_keys, c1_env0_keys])
        np.testing.assert_array_equal(settled_keys, expected_prior)
        np.testing.assert_array_equal(c2.valid[0, :2], [1.0, 1.0])
        np.testing.assert_array_equal(c2.targets[0, :2], [1.0, 1.0])
        self.assertEqual(c2.valid[0, 2], 0.0)
        r2 = cache.consume_chunk(
            settled_envs=c2.settled_envs,
            settled_targets=c2.settled_targets,
            discarded_envs=c2.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c2),
        )
        assert r2 is not None
        self.assertEqual(int(r2["targets"].shape[0]), 6)
        np.testing.assert_array_equal(r2["targets"], np.ones(6, dtype=np.float32))
        # Every long-win episode row (env0) is covered exactly once across
        # replay labels + terminal-chunk labels, all target=1.
        long_win_covered = np.concatenate(
            [
                r2["global"].reshape(-1).astype(np.int64),
                c2.row_keys[0, :2],
            ]
        )
        expected_episode_rows = np.concatenate(
            [c0_env0_keys, c1_env0_keys, c2.row_keys[0, :2]]
        )
        np.testing.assert_array_equal(
            np.sort(long_win_covered), np.sort(expected_episode_rows)
        )
        # Env1 mid-chunk win episode is covered by replay key + chunk1 labels.
        env1_episode_covered = np.concatenate(
            [
                r1["global"].reshape(-1).astype(np.int64),
                c1.row_keys[1, :],
            ]
        )
        np.testing.assert_array_equal(
            np.sort(env1_episode_covered),
            np.sort(np.concatenate([[c0_env1_tail_key], c1.row_keys[1, :]])),
        )
        # Cache retains unresolved rows from chunk 2: env0 t=2 + env1 t=0..2.
        self.assertEqual(cache.pending_rows, 4)

    def test_truncated_episode_spans_chunks_masked_and_discarded(self) -> None:
        from balatro_fsd.training.policy_math import (
            PwinEpisodeTracker,
            PwinReplayCache,
        )

        tracker = PwinEpisodeTracker(n_envs=1)
        cache = PwinReplayCache(n_envs=1, max_pending_per_env=8, max_replay_rows=8)
        c0 = tracker.observe_chunk(
            np.array([[False, False, False]], dtype=bool),
            np.zeros((1, 3), dtype=np.float32),
        )
        cache.consume_chunk(
            settled_envs=c0.settled_envs,
            settled_targets=c0.settled_targets,
            discarded_envs=c0.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c0),
        )
        self.assertEqual(cache.pending_rows, 3)
        prior_keys = c0.row_keys[0].copy()

        dones1 = np.array([[False, True, False]], dtype=bool)
        rewards1 = np.zeros((1, 3), dtype=np.float32)
        trunc1 = np.array([[False, True, False]], dtype=bool)
        c1 = tracker.observe_chunk(dones1, rewards1, trunc1)
        self.assertEqual(c1.settled_envs.tolist(), [])
        self.assertEqual(c1.discarded_envs.tolist(), [0])
        np.testing.assert_array_equal(c1.discarded_keys[0], prior_keys)
        # Truncated episode is never labelled as a loss (valid=0 everywhere in chunk).
        np.testing.assert_array_equal(c1.valid[0], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(c1.targets[0], [0.0, 0.0, 0.0])
        # Only t=2 (next ongoing episode) remains unresolved.
        np.testing.assert_array_equal(c1.unresolved_mask[0], [False, False, True])
        r1 = cache.consume_chunk(
            settled_envs=c1.settled_envs,
            settled_targets=c1.settled_targets,
            discarded_envs=c1.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c1),
        )
        self.assertIsNone(r1)
        self.assertEqual(cache.pending_rows, 1)

    def test_replay_cache_bounds_and_rejects_privileged(self) -> None:
        from balatro_fsd.training.policy_math import PwinReplayCache

        cache = PwinReplayCache(n_envs=1, max_pending_per_env=4, max_replay_rows=2)
        cache.append_env(
            0, {"global": np.arange(6, dtype=np.float32).reshape(-1, 1)}
        )
        self.assertEqual(cache.pending_rows, 4)
        out = cache.consume_chunk(
            settled_envs=np.array([0], dtype=np.int64),
            settled_targets=np.array([0.0], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
        )
        assert out is not None
        self.assertEqual(int(out["targets"].shape[0]), 2)
        np.testing.assert_array_equal(out["targets"], [0.0, 0.0])
        # Subsampled subset of original rows with deterministic spacing.
        vals = out["global"].reshape(-1)
        self.assertTrue(np.all(vals >= 0.0) and np.all(vals <= 5.0))
        self.assertEqual(cache.pending_rows, 0)
        with self.assertRaises(ValueError):
            cache.append_env(
                0,
                {
                    "global": np.zeros((1, 2), dtype=np.float32),
                    "privileged": np.ones((1, 2), dtype=np.float32),
                },
            )

    def test_default_pending_cap_keeps_long_win_rows_without_subsampling(
        self,
    ) -> None:
        from balatro_fsd.training.policy_math import (
            PwinEpisodeTracker,
            PwinReplayCache,
        )

        # Default cap covers typical 150-250+ step Gold Stake wins entirely.
        cache = PwinReplayCache(n_envs=1)
        self.assertEqual(cache.max_pending_per_env, 512)
        self.assertEqual(cache.max_replay_rows, 4096)
        rows = np.arange(300, dtype=np.float32).reshape(-1, 1)
        cache.append_env(0, {"global": rows})
        self.assertEqual(cache.pending_rows, 300)
        out = cache.consume_chunk(
            settled_envs=np.array([0], dtype=np.int64),
            settled_targets=np.array([1.0], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
        )
        assert out is not None
        # All 300 rows replayed in order (no subsampling; earliest row preserved).
        np.testing.assert_array_equal(
            out["global"].reshape(-1), np.arange(300, dtype=np.float32)
        )
        np.testing.assert_array_equal(
            out["targets"], np.ones(300, dtype=np.float32)
        )
        self.assertEqual(cache.pending_rows, 0)

        # Multi-chunk (128 + 128 + 44 = 300) tracker integration: no thinning
        # after the 128-step boundary, earliest Ante-1 row kept with win label.
        tracker = PwinEpisodeTracker(n_envs=1)
        multi_cache = PwinReplayCache(n_envs=1)
        c0 = tracker.observe_chunk(
            np.zeros((1, 128), dtype=bool),
            np.zeros((1, 128), dtype=np.float32),
        )
        multi_cache.consume_chunk(
            settled_envs=c0.settled_envs,
            settled_targets=c0.settled_targets,
            discarded_envs=c0.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c0),
        )
        self.assertEqual(multi_cache.pending_rows, 128)
        c1 = tracker.observe_chunk(
            np.zeros((1, 128), dtype=bool),
            np.zeros((1, 128), dtype=np.float32),
        )
        multi_cache.consume_chunk(
            settled_envs=c1.settled_envs,
            settled_targets=c1.settled_targets,
            discarded_envs=c1.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c1),
        )
        self.assertEqual(multi_cache.pending_rows, 256)
        dones2 = np.zeros((1, 44), dtype=bool)
        rewards2 = np.zeros((1, 44), dtype=np.float32)
        dones2[0, -1] = True
        rewards2[0, -1] = 1.0
        c2 = tracker.observe_chunk(dones2, rewards2)
        self.assertEqual(c2.settled_envs.tolist(), [0])
        self.assertEqual(c2.settled_targets.tolist(), [1.0])
        expected_prior = np.concatenate([c0.row_keys[0], c1.row_keys[0]])
        np.testing.assert_array_equal(c2.settled_keys[0], expected_prior)
        np.testing.assert_array_equal(c2.targets[0], np.ones(44, dtype=np.float32))
        r2 = multi_cache.consume_chunk(
            settled_envs=c2.settled_envs,
            settled_targets=c2.settled_targets,
            discarded_envs=c2.discarded_envs,
            new_env_blocks=self._blocks_from_tracker(c2),
        )
        assert r2 is not None
        replay_keys = r2["global"].reshape(-1).astype(np.int64)
        np.testing.assert_array_equal(replay_keys, expected_prior)
        self.assertEqual(int(replay_keys[0]), 0)
        np.testing.assert_array_equal(r2["targets"], np.ones(256, dtype=np.float32))
        self.assertEqual(multi_cache.pending_rows, 0)
        covered_keys = np.concatenate([replay_keys, c2.row_keys[0]])
        np.testing.assert_array_equal(
            np.sort(covered_keys), np.arange(300, dtype=np.int64)
        )

    def test_replay_cache_above_cap_small_override_bounded_uniform(self) -> None:
        from balatro_fsd.training.policy_math import PwinReplayCache

        cache = PwinReplayCache(
            n_envs=1, max_pending_per_env=8, max_replay_rows=4096
        )
        cache.append_env(
            0, {"global": np.arange(20, dtype=np.float32).reshape(-1, 1)}
        )
        self.assertEqual(cache.pending_rows, 8)
        expected_idx = np.unique(
            np.rint(np.linspace(0.0, 19.0, 8)).astype(np.int64)
        )
        out = cache.consume_chunk(
            settled_envs=np.array([0], dtype=np.int64),
            settled_targets=np.array([0.0], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
        )
        assert out is not None
        np.testing.assert_array_equal(
            out["global"].reshape(-1), expected_idx.astype(np.float32)
        )
        self.assertEqual(int(out["global"].reshape(-1)[0]), 0)
        self.assertEqual(int(out["global"].reshape(-1)[-1]), 19)

        # Repeated chunk appends still stay bounded and uniformly spread across
        # the merged history (not oldest-only eviction).
        multi = PwinReplayCache(
            n_envs=1, max_pending_per_env=8, max_replay_rows=4096
        )
        multi.append_env(
            0, {"global": np.arange(10, dtype=np.float32).reshape(-1, 1)}
        )
        multi.append_env(
            0, {"global": np.arange(10, 20, dtype=np.float32).reshape(-1, 1)}
        )
        self.assertEqual(multi.pending_rows, 8)
        out_multi = multi.consume_chunk(
            settled_envs=np.array([0], dtype=np.int64),
            settled_targets=np.array([1.0], dtype=np.float32),
            discarded_envs=np.array([], dtype=np.int64),
        )
        assert out_multi is not None
        vals = out_multi["global"].reshape(-1)
        self.assertEqual(int(vals.shape[0]), 8)
        self.assertIn(0, vals.astype(np.int64).tolist())
        self.assertIn(19, vals.astype(np.int64).tolist())

    def test_extract_pending_blocks_public_state_only(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _extract_pwin_pending_blocks,
        )
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(4, obs_version="v7")
        buf.size = 4
        rng = np.random.default_rng(3)
        buf.global_feats[:] = rng.normal(size=buf.global_feats.shape).astype(np.float32)
        for name in buf.groups:
            buf.groups[name][:] = rng.normal(size=buf.groups[name].shape).astype(
                np.float32
            )
        buf.cat_ids[:] = 1
        buf.pad_mask[:] = False
        buf.privileged[:] = rng.normal(size=buf.privileged.shape).astype(np.float32)
        mask = np.array([[False, True], [True, True]], dtype=bool)
        blocks = _extract_pwin_pending_blocks(buf, mask)
        self.assertEqual(sorted(blocks.keys()), [0, 1])
        self.assertNotIn("privileged", blocks[0])
        self.assertNotIn("privileged", blocks[1])
        self.assertEqual(int(blocks[0]["global"].shape[0]), 1)
        self.assertEqual(int(blocks[1]["global"].shape[0]), 2)
        # Row 1 (env0 t=1) and rows 2,3 (env1 t=0,1) copied exactly.
        np.testing.assert_array_equal(
            blocks[0]["global"][0], buf.global_feats[1]
        )
        np.testing.assert_array_equal(
            blocks[1]["global"], buf.global_feats[2:4]
        )


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPwinCalibrationGateAndReplay(unittest.TestCase):
    def test_binary_calibration_metrics_and_gate_thresholds(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            PWIN_CALIB_HIGH_ECE_THRESHOLD,
            binary_calibration_metrics,
            pwin_advantage_gate_passed,
        )

        m = binary_calibration_metrics(
            np.asarray([0.9, 0.9, 0.1, 0.5], dtype=np.float32),
            np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        self.assertAlmostEqual(m["ece"], 0.20, places=6)
        self.assertAlmostEqual(m["brier"], 0.07, places=6)
        self.assertEqual(m["n_valid"], 4)
        self.assertAlmostEqual(m["mean_pred"], 0.6, places=6)
        self.assertAlmostEqual(m["mean_target"], 0.5, places=6)
        m_masked = binary_calibration_metrics(
            np.asarray([0.9, 0.9, 0.1, 0.5], dtype=np.float32),
            np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
            valid_mask=np.asarray([True, True, False, False]),
        )
        self.assertEqual(m_masked["n_valid"], 2)
        self.assertAlmostEqual(m_masked["ece"], 0.1, places=6)
        m_empty = binary_calibration_metrics(
            [0.5], [1.0], valid_mask=[False]
        )
        self.assertIsNone(m_empty["ece"])
        self.assertEqual(m_empty["n_valid"], 0)

        self.assertAlmostEqual(PWIN_CALIB_HIGH_ECE_THRESHOLD, 0.08)
        self.assertTrue(pwin_advantage_gate_passed(0.0, n_valid=4))
        self.assertTrue(pwin_advantage_gate_passed(0.08, n_valid=4))
        self.assertFalse(pwin_advantage_gate_passed(0.0801, n_valid=4))
        self.assertFalse(pwin_advantage_gate_passed(None, n_valid=4))
        self.assertFalse(pwin_advantage_gate_passed(float("nan"), n_valid=4))
        self.assertFalse(pwin_advantage_gate_passed(float("inf"), n_valid=4))
        self.assertFalse(pwin_advantage_gate_passed(0.0, n_valid=0))
        self.assertFalse(
            pwin_advantage_gate_passed(0.0, n_valid=5, min_valid=10)
        )
        self.assertTrue(
            pwin_advantage_gate_passed(0.12, threshold=0.15, n_valid=5)
        )

    @staticmethod
    def _make_buffer(
        n: int = 4, *, with_pwin: bool = False
    ):
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(n, pointer_mode=False, obs_version="v7")
        buf.size = n
        buf.global_feats[:] = 0.0
        buf.global_feats[:, 3] = 1.0  # shop phase
        buf.pad_mask[:] = False
        buf.action_mask[:] = False
        buf.action_mask[:, 0] = True
        buf.action_mask[:, 1] = True
        buf.actions[:] = 0
        buf.log_probs[:] = -math.log(2.0)
        buf.values[:] = 0.2
        buf.rewards[:] = 0.0
        buf.dones[:] = False
        buf.truncated[:] = False
        buf.phase_idx[:] = 3
        # Loss episode ends at t=2 on env 0; t=3 is an unresolved tail.
        buf.dones[2] = True
        buf.rewards[2] = 0.0
        return buf

    @staticmethod
    def _make_args(**overrides):
        defaults = dict(
            n_epochs=1,
            minibatch_size=4,
            microbatch_size=4,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            subset_ent_coef=0.0,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            kl_temp=1.0,
            max_grad_norm=10.0,
            target_kl=None,
            enable_subset_scorer=False,
            value_clip=0.0,
            shop_kl_mult=1.0,
            n_envs=1,
            use_mc_pwin_advantage=False,
            p_win_coef=0.0,
            eval_batch_size=8,
            p_win_lr_mult=1.0,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    @staticmethod
    def _make_model(*, use_p_win_head: bool = True):
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(5)
        return BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="phase_multi",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_p_win_head=use_p_win_head,
            use_bf16_autocast=False,
        )

    def test_ppo_update_mc_pwin_advantage_calibration_gate(self) -> None:
        from balatro_fsd.training.ppo_trainer import ppo_update

        buf = self._make_buffer(4)
        # Vary behavior log-probs so nonzero GAE advantages yield nonzero policy loss.
        buf.log_probs[:] = np.asarray(
            [-0.30, -0.55, -0.80, -1.05], dtype=np.float32
        )
        model = self._make_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        returns = np.zeros(4, dtype=np.float32)
        adv = np.asarray([1.0, 0.5, -0.5, -1.0], dtype=np.float32)
        args = self._make_args(use_mc_pwin_advantage=True)
        # Miscalibrated p_win=0.5 on loss-labelled rows -> ECE=0.5 > 0.08 -> GAE.
        st_bad = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
            pre_p_win_probs=torch.full((4,), 0.5, dtype=torch.float32),
        )
        self.assertFalse(st_bad["mc_pwin_adv_enabled"])
        self.assertAlmostEqual(float(st_bad["pwin_calib_ece"]), 0.5, places=5)
        self.assertEqual(int(st_bad["pwin_calib_valid"]), 3)
        self.assertGreater(float(st_bad["policy_loss"]), 0.0)

        # Perfectly calibrated p_win=0.0 on all valid loss rows -> ECE=0 -> MC adv.
        calibrated = torch.tensor([0.0, 0.0, 0.0, 0.5], dtype=torch.float32)
        st_ok = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
            pre_p_win_probs=calibrated,
        )
        self.assertTrue(st_ok["mc_pwin_adv_enabled"])
        self.assertAlmostEqual(float(st_ok["pwin_calib_ece"]), 0.0, places=6)
        self.assertAlmostEqual(float(st_ok["policy_loss"]), 0.0, places=6)

    def test_ppo_update_public_private_consistency_loss_wiring(self) -> None:
        from balatro_fsd.training.ppo_trainer import ppo_update
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(41)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_split_phase_heads=True,
            use_dual_privileged_critic=True,
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_bf16_autocast=False,
        )
        with torch.no_grad():
            ramp = torch.linspace(
                -0.5, 0.5, int(model.critic_num_bins), dtype=torch.float32
            ).unsqueeze(1)
            model.value_head_priv_combat.weight[:, model.head_in_dim :] = ramp
            model.value_head_priv_shop.weight[:, model.head_in_dim :] = -ramp
        n = 2
        buf = TokenRolloutBuffer(
            n,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v7",
        )
        buf.size = n
        rng = np.random.default_rng(43)
        buf.global_feats[:] = 0.0
        buf.global_feats[:, 3] = 1.0  # shop
        for name in buf.groups:
            buf.groups[name][:] = rng.normal(
                0.0, 0.2, size=buf.groups[name].shape
            ).astype(np.float32)
        buf.cat_ids[:] = 0
        buf.pad_mask[:] = False
        buf.privileged[:] = rng.normal(0.0, 1.0, size=buf.privileged.shape).astype(
            np.float32
        )
        buf.action_type_mask[:] = False
        buf.action_type_mask[:, 0] = True
        buf.entity_mask[:] = False
        buf.actions[:] = 0
        buf.log_probs[:] = -math.log(2.0)
        buf.values[:] = 0.0
        buf.rewards[:] = 0.0
        buf.dones[:] = False
        buf.truncated[:] = False
        buf.phase_idx[:] = 3
        buf.subset_counts[:] = 0
        buf.pointer_entity_slots[:] = 0
        buf.pointer_card_targets[:] = 0
        base_args = dict(
            n_epochs=1,
            minibatch_size=n,
            microbatch_size=n,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            subset_ent_coef=0.0,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            kl_temp=1.0,
            max_grad_norm=10.0,
            target_kl=None,
            enable_subset_scorer=True,
            value_clip=0.0,
            shop_kl_mult=1.0,
            n_envs=1,
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        st_no_cons = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(n, dtype=np.float32),
            advantages=np.zeros(n, dtype=np.float32),
            beta=0.0,
            args=SimpleNamespace(**base_args),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        st_cons = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(n, dtype=np.float32),
            advantages=np.zeros(n, dtype=np.float32),
            beta=0.0,
            args=SimpleNamespace(
                **base_args, public_private_consistency_coef=0.25
            ),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        self.assertEqual(float(st_no_cons["val_calib_loss"]), 0.0)
        self.assertGreater(float(st_cons["val_calib_loss"]), 0.0)
        self.assertGreater(float(st_cons["value_loss"]), float(st_no_cons["value_loss"]))

    def test_ppo_update_public_replay_adds_loss_without_privileged(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _prepare_pwin_replay_batch_cpu,
            ppo_update,
        )

        buf = self._make_buffer(4)
        rng = np.random.default_rng(9)
        model = self._make_model()
        buf.global_feats[:] = rng.normal(0.0, 0.2, size=buf.global_feats.shape).astype(
            np.float32
        )
        for name in buf.groups:
            buf.groups[name][:] = rng.normal(
                0.0, 0.2, size=buf.groups[name].shape
            ).astype(np.float32)
        buf.privileged[:] = rng.normal(0.0, 1.0, size=buf.privileged.shape).astype(
            np.float32
        )
        # Keep buffer p_win labels invalid so only replay contributes p_win loss.
        targets_override = torch.zeros(4, dtype=torch.float32)
        valid_override = torch.zeros(4, dtype=torch.float32)
        replay_np = {
            "global": buf.global_feats[:2].copy(),
            "cat_ids": buf.cat_ids[:2].astype(np.int32).copy(),
            "pad_mask": buf.pad_mask[:2].copy(),
            "targets": np.asarray([1.0, 0.0], dtype=np.float32),
        }
        for name in buf.groups:
            replay_np[f"group.{name}"] = buf.groups[name][:2].copy()
        self.assertNotIn("privileged", replay_np)
        replay_batch = _prepare_pwin_replay_batch_cpu(replay_np, model)
        self.assertNotIn("privileged", replay_batch)
        args = self._make_args(p_win_coef=1.0)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        model.p_win_calib_head[-1].bias.grad = None

        # Spy on replay-side forward kwargs to prove privileged=None is always used.
        recorded_kwargs = []
        orig_forward = model.forward

        def _spy_forward(*a, **kw):
            if len(a) >= 4 and hasattr(a[0], "shape") and int(a[0].shape[0]) == 2:
                recorded_kwargs.append(dict(kw))
            return orig_forward(*a, **kw)

        model.forward = _spy_forward  # type: ignore[method-assign]
        st = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(4, dtype=np.float32),
            advantages=np.zeros(4, dtype=np.float32),
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
            p_win_targets_override=targets_override,
            p_win_valid_override=valid_override,
            p_win_replay_batch=replay_batch,
        )
        model.forward = orig_forward  # type: ignore[method-assign]
        self.assertEqual(int(st["p_win_replay_rows"]), 2)
        self.assertGreater(float(st["p_win_loss"]), 0.0)
        self.assertTrue(recorded_kwargs)
        for kw in recorded_kwargs:
            self.assertIsNone(kw.get("privileged"))
            self.assertFalse(bool(kw.get("compute_aux_heads", True)))

        # Without replay the same invalid-mask batch has zero p_win loss.
        st_no_replay = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(4, dtype=np.float32),
            advantages=np.zeros(4, dtype=np.float32),
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
            p_win_targets_override=targets_override,
            p_win_valid_override=valid_override,
            p_win_replay_batch=None,
        )
        self.assertEqual(int(st_no_replay["p_win_replay_rows"]), 0)
        self.assertEqual(float(st_no_replay["p_win_loss"]), 0.0)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestTransitionClassGaeAndPublicBaseline(unittest.TestCase):
    def test_compute_gae_2d_transition_class_action_agnostic_exact(self) -> None:
        from balatro_fsd.training.policy_math import compute_gae_2d

        rng = np.random.default_rng(17)
        n_envs, steps = 2, 6
        rewards = rng.normal(size=(n_envs, steps)).astype(np.float32)
        values = rng.uniform(0.0, 1.0, size=(n_envs, steps)).astype(np.float32)
        dones = rng.random((n_envs, steps)) < 0.15
        next_values = np.where(
            dones, 0.0, rng.uniform(0.0, 1.0, size=(n_envs, steps))
        ).astype(np.float32)
        phase_idx = np.ones((n_envs, steps), dtype=np.int64)
        # Env 0 stays in selecting_hand with SellJoker/Discard/Consumable/PlayHand.
        # Env 1 has macro phases mixed in.
        actions = np.array(
            [
                [13, 4, 15, 3, 13, 3],
                [5, 3, 0, 13, 3, 4],
            ],
            dtype=np.int64,
        )
        gamma, lam, lam_c, lam_m = 0.996, 0.96, 0.88, 0.975
        adv, ret = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=lam,
            phase_idx=phase_idx,
            actions_2d=actions,
            gae_lambda_combat=lam_c,
            gae_lambda_macro=lam_m,
        )
        exp = np.zeros_like(adv)
        for e in range(n_envs):
            lam_by_step = np.where(
                actions[e] == 3, lam_c, lam_m
            )
            exp[e] = _manual_gae_trajectory(
                rewards[e],
                values[e],
                dones[e],
                next_values[e],
                gamma=gamma,
                gae_lambda=lam,
                lambda_by_step=lam_by_step,
            )
        self.assertTrue(np.array_equal(adv.view(np.uint32), exp.view(np.uint32)))
        self.assertTrue(
            np.array_equal(ret.view(np.uint32), (exp + values).view(np.uint32))
        )
        # Explicit hand_consuming_2d produces identical bits.
        adv_hc, ret_hc = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=lam,
            hand_consuming_2d=actions == 3,
            gae_lambda_combat=lam_c,
            gae_lambda_macro=lam_m,
        )
        self.assertTrue(np.array_equal(adv.view(np.uint32), adv_hc.view(np.uint32)))
        self.assertTrue(np.array_equal(ret.view(np.uint32), ret_hc.view(np.uint32)))
        # Legacy phase-only split treated all selecting_hand rows as combat, so
        # non-hand-consuming SellJoker/Discard/Consumable rows differ.
        adv_phase, _ = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=lam,
            phase_idx=phase_idx,
            gae_lambda_combat=lam_c,
            gae_lambda_macro=lam_m,
        )
        self.assertGreater(
            abs(float(adv[0, 1] - adv_phase[0, 1])),
            1e-4,
        )
        # Backward compatibility: no split lambdas -> uniform scalar GAE.
        adv_scalar, ret_scalar = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=lam,
            actions_2d=actions,
        )
        adv_ref, ret_ref = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=lam,
        )
        self.assertTrue(
            np.array_equal(adv_scalar.view(np.uint32), adv_ref.view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_scalar.view(np.uint32), ret_ref.view(np.uint32))
        )
        with self.assertRaises(ValueError):
            compute_gae_2d(
                rewards,
                values,
                dones,
                next_values,
                gamma=gamma,
                gae_lambda=lam,
                actions_2d=actions[:1],
                gae_lambda_combat=lam_c,
                gae_lambda_macro=lam_m,
            )

    def test_finalize_rollout_gae_arrays_default_bit_exact_and_public_baseline(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae
        from balatro_fsd.training.policy_math import (
            compute_gae_2d,
            finalize_rollout_gae_arrays,
        )
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        rng = np.random.default_rng(21)
        n_envs, steps = 3, 4
        n = n_envs * steps
        buf = TokenRolloutBuffer(n, obs_version="v7")
        buf.size = n
        buf.rewards[:] = rng.normal(size=n).astype(np.float32)
        buf.values[:] = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        dones = rng.random(n) < 0.3
        trunc = np.zeros(n, dtype=bool)
        trunc[np.nonzero(dones)[0][::3]] = True
        buf.dones[:] = dones
        buf.truncated[:] = trunc
        buf.phase_idx[:] = rng.integers(0, 5, size=n)
        buf.actions[:] = rng.choice(
            np.asarray([3, 4, 13, 15, 5], dtype=np.int64), size=n
        )
        bootstrap = rng.uniform(0.0, 1.0, size=n_envs).astype(np.float32)

        state_native: dict[str, float] = {}
        adv_n, ret_n, stats_n = finalize_rollout_gae(
            buf,
            n_envs=n_envs,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.94,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=state_native,
        )
        state_arr: dict[str, float] = {}
        adv_a, ret_a, stats_a = finalize_rollout_gae_arrays(
            rewards_raw=buf.rewards[:n],
            values_baseline=buf.values[:n],
            dones=buf.dones[:n],
            truncated=buf.truncated[:n],
            phase_idx=buf.phase_idx[:n],
            actions=None,
            n_envs=n_envs,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.94,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=state_arr,
        )
        self.assertTrue(np.array_equal(adv_n.view(np.uint32), adv_a.view(np.uint32)))
        self.assertTrue(np.array_equal(ret_n.view(np.uint32), ret_a.view(np.uint32)))
        self.assertEqual(stats_n, stats_a)
        self.assertEqual(state_native, state_arr)

        # Public-baseline + action-class path: returns are anchored to public V_pub.
        public_values = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        adv_p, ret_p, _ = finalize_rollout_gae_arrays(
            rewards_raw=buf.rewards[:n],
            values_baseline=public_values,
            dones=buf.dones[:n],
            truncated=buf.truncated[:n],
            phase_idx=buf.phase_idx[:n],
            actions=buf.actions[:n],
            n_envs=n_envs,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.94,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=None,
        )
        dones_2d = buf.dones[:n].reshape(n_envs, steps)
        trunc_2d = buf.truncated[:n].reshape(n_envs, steps)
        vpub_2d = public_values.reshape(n_envs, steps)
        terminal_2d = dones_2d & ~trunc_2d
        next_2d = np.zeros_like(vpub_2d)
        next_2d[:, :-1] = np.where(terminal_2d[:, :-1], 0.0, vpub_2d[:, 1:])
        next_2d[:, -1] = np.where(
            terminal_2d[:, -1], 0.0, bootstrap
        )
        exp_adv, exp_ret = compute_gae_2d(
            buf.rewards[:n].reshape(n_envs, steps),
            vpub_2d,
            dones_2d,
            next_2d.astype(np.float32),
            gamma=0.99,
            gae_lambda=0.94,
            phase_idx=buf.phase_idx[:n].reshape(n_envs, steps),
            actions_2d=buf.actions[:n].reshape(n_envs, steps),
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
        )
        self.assertTrue(
            np.array_equal(adv_p.view(np.uint32), exp_adv.reshape(-1).view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_p.view(np.uint32), exp_ret.reshape(-1).view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(
                ret_p.view(np.uint32), (adv_p + public_values).view(np.uint32)
            )
        )

        # Backward compat: non-privileged model uses legacy private buffer values path.
        from balatro_fsd.training.ppo_trainer import finalize_rollout_gae_public

        simple_model = SimpleNamespace(
            use_privileged_critic=False, use_dual_privileged_critic=False
        )
        args_legacy = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.94,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
        )
        info_legacy = {
            "_bootstrap_values": bootstrap.astype(np.float32),
        }
        adv_l, ret_l = finalize_rollout_gae_public(
            buf,
            info_legacy,
            model=simple_model,
            args=args_legacy,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
        )
        adv_ref, ret_ref, _ = finalize_rollout_gae(
            buf,
            n_envs=n_envs,
            steps_per_env=steps,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.94,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertTrue(
            np.array_equal(adv_l.view(np.uint32), adv_ref.view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_l.view(np.uint32), ret_ref.view(np.uint32))
        )
        self.assertFalse(info_legacy["public_value_baseline"])
        self.assertFalse(info_legacy["public_bootstrap_baseline"])
        self.assertFalse(info_legacy["transition_class_lambda"])

    def test_public_baseline_helper_consistency_and_finalize_flags(self) -> None:
        from balatro_fsd.training.policy_math import (
            public_private_consistency_loss,
        )
        from balatro_fsd.training.ppo_trainer import (
            _public_value_baseline_enabled,
            collect_public_value_baseline,
            finalize_rollout_gae_public,
        )
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        rng = np.random.default_rng(31)
        n_envs, steps = 2, 2
        n = n_envs * steps
        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_split_phase_heads=True,
            use_dual_privileged_critic=True,
            critic_mode="scalar",
            use_bf16_autocast=False,
        )
        # Ensure the private head actually depends on privileged inputs.
        with torch.no_grad():
            model.value_head_priv_combat.weight[:, model.head_in_dim :] = 0.5
            model.value_head_priv_shop.weight[:, model.head_in_dim :] = -0.5
        buf = TokenRolloutBuffer(
            n,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v7",
        )
        buf.size = n
        buf.global_feats[:] = rng.normal(0.0, 0.2, size=buf.global_feats.shape).astype(
            np.float32
        )
        buf.global_feats[:, :6] = 0.0
        buf.global_feats[:, 1] = 1.0
        for name in buf.groups:
            buf.groups[name][:] = rng.normal(
                0.0, 0.2, size=buf.groups[name].shape
            ).astype(np.float32)
        buf.cat_ids[:] = 0
        buf.pad_mask[:] = False
        buf.privileged[:] = rng.normal(0.0, 1.0, size=buf.privileged.shape).astype(
            np.float32
        )
        buf.action_type_mask[:] = False
        buf.action_type_mask[:, 0] = True
        buf.actions[:] = 0
        buf.log_probs[:] = -math.log(2.0)
        buf.rewards[:] = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        buf.dones[:] = np.asarray([False, True, False, True], dtype=bool)
        buf.truncated[:] = False
        buf.phase_idx[:] = 1
        buf.values[:] = 0.25  # stale/private baseline placeholder

        args = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.9,
            gae_lambda=0.8,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            public_value_baseline=True,
        )
        self.assertTrue(_public_value_baseline_enabled(model, args))
        args_off = SimpleNamespace(**vars(args))
        args_off.public_value_baseline = False
        self.assertFalse(_public_value_baseline_enabled(model, args_off))
        simple_model = SimpleNamespace(
            use_privileged_critic=False, use_dual_privileged_critic=False
        )
        self.assertFalse(_public_value_baseline_enabled(simple_model, args))

        pub_vals = collect_public_value_baseline(
            model, buf, device=torch.device("cpu"), batch_size=2
        )
        # Changing privileged inputs must not change public baseline at all.
        priv_snapshot = buf.privileged.copy()
        buf.privileged[:] = -buf.privileged - 3.0
        pub_vals_2 = collect_public_value_baseline(
            model, buf, device=torch.device("cpu"), batch_size=2
        )
        np.testing.assert_array_equal(pub_vals, pub_vals_2)
        buf.privileged[:] = priv_snapshot
        # Batch-size invariance within GEMM reduction tolerance.
        pub_vals_b3 = collect_public_value_baseline(
            model, buf, device=torch.device("cpu"), batch_size=3
        )
        np.testing.assert_allclose(pub_vals, pub_vals_b3, atol=1.0e-6, rtol=0.0)

        # Manual public value check matches privileged=None forward exactly.
        idx = np.arange(n)
        batch = buf.batch_tensors(
            idx,
            device=torch.device("cpu"),
            include_subsets=False,
            include_pointer=False,
            include_privileged=False,
            include_action_mask=False,
        )
        model.eval()
        with torch.no_grad():
            out_pub = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                privileged=None,
                compute_pointer_entity=False,
                compute_aux_heads=False,
            )
            out_priv = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                privileged=torch.from_numpy(buf.privileged),
                compute_pointer_entity=False,
                compute_aux_heads=False,
            )
        np.testing.assert_allclose(
            pub_vals,
            out_pub["value_pub"].float().numpy(),
            atol=1.0e-6,
            rtol=0.0,
        )
        self.assertGreater(
            float((out_priv["value_priv"] - out_pub["value_pub"]).abs().max()),
            0.0,
        )

        # Public baseline enabled without in-process rollout_state or a producer
        # public bootstrap payload must fail fast instead of mixing V_priv tail
        # bootstrap with V_pub row baseline.
        info_missing = {
            "_bootstrap_values": np.zeros(n_envs, dtype=np.float32),
        }
        with self.assertRaises(RuntimeError):
            finalize_rollout_gae_public(
                buf,
                info_missing,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        info = {
            "_bootstrap_values": np.zeros(n_envs, dtype=np.float32),
            "_bootstrap_values_public": np.asarray(
                [0.1, -0.1], dtype=np.float32
            ),
        }
        adv, ret = finalize_rollout_gae_public(
            buf,
            info,
            model=model,
            args=args,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        self.assertTrue(info["public_value_baseline"])
        self.assertTrue(info["public_bootstrap_baseline"])
        self.assertEqual(info["public_bootstrap_source"], "producer")
        self.assertTrue(info["transition_class_lambda"])
        self.assertNotIn("_bootstrap_values", info)
        self.assertNotIn("_bootstrap_values_public", info)
        np.testing.assert_array_equal(
            ret.view(np.uint32), (adv + pub_vals).view(np.uint32)
        )

        # Consistency loss pulls private V toward detached public V only.
        v_priv = torch.tensor([0.2, 0.8], dtype=torch.float32, requires_grad=True)
        v_pub = torch.tensor([0.5, 0.4], dtype=torch.float32, requires_grad=True)
        loss = public_private_consistency_loss(v_priv, v_pub)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(loss).item()))
        loss.backward()
        self.assertIsNotNone(v_priv.grad)
        self.assertGreater(float(v_priv.grad.abs().max().item()), 0.0)
        self.assertIsNone(v_pub.grad)
        equal_loss = public_private_consistency_loss(
            torch.tensor([0.3]), torch.tensor([0.3])
        )
        self.assertEqual(float(equal_loss.item()), 0.0)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestHLGaussSupportAndReprojection(unittest.TestCase):
    def test_physical_return_support_helpers(self) -> None:
        from balatro_fsd.training.policy_math import (
            physical_return_value_support,
            value_support_covers_physical_returns,
        )

        self.assertEqual(physical_return_value_support(0.01), (-0.01, 1.0))
        self.assertEqual(physical_return_value_support(0.0), (-0.0, 1.0))
        with self.assertRaises(ValueError):
            physical_return_value_support(-0.01)
        with self.assertRaises(ValueError):
            physical_return_value_support(float("nan"))
        with self.assertRaises(ValueError):
            physical_return_value_support(0.5, v_max=-0.5)
        self.assertTrue(
            value_support_covers_physical_returns(-0.1, 1.0, 0.01)
        )
        self.assertTrue(
            value_support_covers_physical_returns(-0.01, 1.0, 0.01)
        )
        self.assertFalse(
            value_support_covers_physical_returns(0.0, 1.0, 0.01)
        )
        self.assertFalse(
            value_support_covers_physical_returns(-0.01, 0.99, 0.01)
        )
        self.assertFalse(
            value_support_covers_physical_returns(1.0, 0.0, 0.01)
        )
        # Default FIGHTING_SPIRIT preset support covers physical returns.
        from balatro_fsd.cli_presets import FIGHTING_SPIRIT_DEFAULTS

        coef = float(FIGHTING_SPIRIT_DEFAULTS["loss_terminal_score_coef"])
        vmin = float(FIGHTING_SPIRIT_DEFAULTS["value_v_min"])
        self.assertEqual(coef, 0.01)
        self.assertTrue(value_support_covers_physical_returns(vmin, 1.0, coef))

    def test_hl_gauss_support_transition_metadata_safe_reprojection(self) -> None:
        from balatro_fsd.training.checkpoint import (
            checkpoint_value_support,
            evaluate_hl_gauss_value_support_shift,
            load_token_checkpoint,
            reproject_hl_gauss_value_head,
            save_token_checkpoint,
        )
        from balatro_fsd.training.ppo_trainer import fresh_token_config
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            obs_version="v7",
            policy_head_mode="phase_multi",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            critic_vmin=-0.1,
            critic_vmax=1.0,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(13)
        model = BalatroEntityTokenTransformer(**kwargs)
        model.eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "hl_gauss_support.pt"
            save_token_checkpoint(ckpt, model, cfg, {}, {})
            raw = torch.load(ckpt, map_location="cpu", weights_only=True)
            support = checkpoint_value_support(raw)
            self.assertTrue(support["explicit"])
            self.assertAlmostEqual(support["old_v_min"], -0.1)
            self.assertAlmostEqual(support["old_v_max"], 1.0)

            model_default, cfg_def, _, _, _, online_def = load_token_checkpoint(
                ckpt, device="cpu"
            )
            self.assertAlmostEqual(model_default.critic_vmin, -0.1)
            self.assertAlmostEqual(model_default.critic_vmax, 1.0)
            self.assertNotIn("value_support_transition", online_def)
            self.assertAlmostEqual(cfg_def["value_v_min"], -0.1)

            # Silent support transition is blocked.
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    ckpt, device="cpu", value_v_min=-0.01
                )
            new_model, cfg_new, _, _, _, online_new = load_token_checkpoint(
                ckpt,
                device="cpu",
                value_v_min=-0.01,
                allow_value_support_transition=True,
            )
            self.assertAlmostEqual(new_model.critic_vmin, -0.01)
            self.assertAlmostEqual(new_model.critic_vmax, 1.0)
            self.assertAlmostEqual(cfg_new["value_v_min"], -0.01)
            trans = online_new["value_support_transition"]
            self.assertTrue(trans["pending"])
            self.assertAlmostEqual(trans["old_v_min"], -0.1)
            self.assertAlmostEqual(trans["new_v_min"], -0.01)
            self.assertEqual(trans["checkpoint_support_source"], "top_level_value_v")

            # Reprojection trains only public HL-Gauss head params, preserving actor.
            rng = torch.Generator().manual_seed(23)
            n_batch = 48
            g = torch.randn(n_batch, model.global_token_dim, generator=rng)
            g[:, :6] = 0.0
            g[:, 3] = 1.0
            groups = [
                torch.randn(
                    n_batch,
                    model.group_max_slots[name],
                    model.group_dims[name],
                    generator=rng,
                )
                for name in model.token_groups
            ]
            seq_len = 1 + sum(model.group_max_slots[name] for name in model.token_groups)
            cats = torch.zeros(
                n_batch, seq_len - 1, len(model.cat_fields), dtype=torch.long
            )
            pad = torch.zeros(n_batch, seq_len, dtype=torch.bool)
            batch = {
                "global": g,
                "groups": groups,
                "cat_ids": cats,
                "pad_mask": pad,
            }
            before_non_value = {
                k: v.detach().clone()
                for k, v in new_model.state_dict().items()
                if not k.startswith(
                    (
                        "value_head.",
                        "value_head_combat.",
                        "value_head_shop.",
                        "value_skip_combat.",
                        "value_skip_shop.",
                    )
                )
            }
            direct = evaluate_hl_gauss_value_support_shift(
                model_default, new_model, batch, device="cpu"
            )
            self.assertGreater(direct["mae"], 0.0)
            reproj = reproject_hl_gauss_value_head(
                model_default,
                new_model,
                batch,
                device="cpu",
                steps=400,
                lr=1.0e-2,
                eval_batch=batch,
                max_samples=48,
                tol=1.0e-5,
            )
            self.assertTrue(math.isfinite(float(reproj["mae"])))
            self.assertAlmostEqual(reproj["old_v_min"], -0.1)
            self.assertAlmostEqual(reproj["new_v_min"], -0.01)
            self.assertLess(float(reproj["mae"]), float(direct["mae"]) * 0.5)
            after = new_model.state_dict()
            for key, val in before_non_value.items():
                self.assertTrue(torch.equal(val, after[key]), key)


if __name__ == "__main__":
    unittest.main()
