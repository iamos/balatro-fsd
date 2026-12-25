"""Unit tests for Rust-internal Failure-Driven Restart (FDR) binding and counters."""

from __future__ import annotations

import importlib.util
import json
import unittest

HAS_DEPS = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("torch") is not None
)


@unittest.skipUnless(HAS_DEPS, "numpy + torch required")
class TestRustFdr(unittest.TestCase):
    def _env(self, **kwargs):
        from balatro_fsd._native import NativeHybridVecEnv

        defaults = dict(
            n_envs=2,
            n_threads=1,
            stake=8,
            seed_prefix="FDR_PY_",
            max_steps=200,
            reward_mode="pure_win",
            optimize_order=False,
            obs_version="v9_all_deck",
        )
        defaults.update(kwargs)
        return NativeHybridVecEnv(**defaults)

    def test_constructor_validation_stats_and_default_off(self) -> None:
        env = self._env(
            fdr_mix_ratio=0.25,
            fdr_min_ante=2,
            fdr_max_ante=5,
            fdr_ring_cap=8,
            fdr_max_replays=2,
        )
        stats = json.loads(env.fdr_stats_json())
        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["mix_ratio"], 0.25)
        self.assertEqual((stats["min_ante"], stats["max_ante"]), (2, 5))
        self.assertEqual(stats["ring_cap"], 8)
        self.assertEqual(stats["max_replays"], 2)
        self.assertEqual(stats["ring_len"], 0)
        self.assertEqual(stats["sampled"], 0)

        off = self._env()
        off_stats = json.loads(off.fdr_stats_json())
        self.assertFalse(off_stats["enabled"])
        self.assertEqual(off_stats["mix_ratio"], 0.0)
        self.assertEqual(off_stats["ring_len"], 0)

        with self.assertRaises(ValueError):
            self._env(fdr_mix_ratio=1.5)
        with self.assertRaises(ValueError):
            self._env(fdr_min_ante=5, fdr_max_ante=2)
        with self.assertRaises(ValueError):
            self._env(fdr_mix_ratio=0.25, fdr_ring_cap=0)
        with self.assertRaises(ValueError):
            self._env(fdr_mix_ratio=0.25, fdr_max_replays=0)

    def test_fdr_restart_exposes_info_flags_and_tracks_replays(self) -> None:
        import numpy as np

        env = self._env(
            n_envs=1,
            n_threads=1,
            max_steps=200,
            fdr_mix_ratio=1.0,
            fdr_min_ante=1,
            fdr_max_ante=8,
            fdr_ring_cap=8,
            fdr_max_replays=2,
        )
        _obs, masks = env.reset_all()
        mask_dim = env.num_macro_actions
        saw_restart = False
        prev_done = False
        for _ in range(300):
            m = np.frombuffer(bytes(masks), dtype=np.uint8).reshape(1, mask_dim)[0]
            legal = [i for i in range(mask_dim) if m[i]]
            self.assertTrue(legal)
            if 0 in legal:
                action = 0
            elif 3 in legal:
                action = 3
            elif 19 in legal:
                action = 19
            else:
                action = legal[0]
            _obs_b, masks_b, _rewards, dones, infos = env.step_batch([int(action)])
            info = infos[0]
            self.assertFalse(info.get("refused"), info)
            self.assertIn("is_fdr_restart", info)
            self.assertIn("fdr_source_ante", info)
            if prev_done and info.get("is_fdr_restart"):
                saw_restart = True
                self.assertGreaterEqual(int(info["fdr_source_ante"]), 1)
                break
            prev_done = bool(dones[0])
            masks = masks_b
        self.assertTrue(saw_restart, "expected an FDR restart episode flag after a loss")
        stats = json.loads(env.fdr_stats_json())
        self.assertGreaterEqual(int(stats["sampled"]), 1)
        self.assertLessEqual(int(stats["sampled"]), 2)
        self.assertGreaterEqual(int(stats["captured"]), 1)

    def test_native_state_forwards_fdr_args_and_collector_win_rate_fields(self) -> None:
        import torch

        from balatro_fsd.training.native_collector import (
            NativeTokenRolloutState,
            collect_rollout_native,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        state = NativeTokenRolloutState(
            n_envs=1,
            n_threads=1,
            stake=8,
            seed_prefix="FDR_COLLECT_",
            max_steps=200,
            reward_mode="pure_win",
            reward_cfg={},
            hard_seeds=None,
            fdr_mix_ratio=0.25,
            fdr_min_ante=2,
            fdr_max_ante=5,
            fdr_ring_cap=16,
            fdr_max_replays=3,
        )
        stats = json.loads(state.env.fdr_stats_json())
        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["mix_ratio"], 0.25)
        self.assertEqual(stats["ring_cap"], 16)
        self.assertEqual(stats["max_replays"], 3)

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
        _buf, _adv, _ret, info = collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=1,
            n_threads=1,
            rollout_steps=16,
            cycle_prefix="FDR_COLLECT_",
            stake=8,
            max_steps=200,
            reward_mode="pure_win",
            reward_cfg={},
            action_mode="argmax",
            generator=torch.Generator().manual_seed(3),
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
            state=state,
        )
        self.assertIn("fdr_episodes_completed", info)
        self.assertIn("fdr_wins", info)
        self.assertIn("fdr_win_rate", info)
        self.assertIn("fdr", info)
        for outcome in info["outcomes"]:
            self.assertIn("is_fdr_restart", outcome)
            self.assertIn("fdr_source_ante", outcome)


if __name__ == "__main__":
    unittest.main()
