"""Unit tests for double-buffered A/B ping-pong rollout & fixed staging buffers."""

from __future__ import annotations

import unittest

try:
    import numpy as np
    import torch

    from balatro_fsd.env.hybrid_env import DEFAULT_REWARD_CONFIG
    from balatro_fsd.training.native_collector import (
        NativePingPongRolloutState,
        NativeTokenRolloutState,
        _FixedDeviceStepBuffers,
        collect_rollout_native,
        collect_rollout_native_pingpong,
        merge_steering_metrics,
    )
    from balatro_fsd.training.policy_math import _score_and_select_active_subsets
    from balatro_fsd.training.token_model import (
        SUBSET_FEAT_DIM,
        SUBSET_MAX,
        BalatroEntityTokenTransformer,
    )

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "requires torch + numpy + native extension")
class TestProducerPingPong(unittest.TestCase):
    def _make_model(self) -> BalatroEntityTokenTransformer:
        torch.manual_seed(123)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            obs_version="v9_all_deck",
            critic_mode="hl_gauss",
            critic_num_bins=51,
            critic_sigma_ratio=0.75,
        )
        model.eval()
        return model

    def test_fixed_device_buffers_disjoint_zero_aliasing(self) -> None:
        buf_a = _FixedDeviceStepBuffers(8, obs_version="v9_all_deck", device=torch.device("cpu"))
        buf_b = _FixedDeviceStepBuffers(8, obs_version="v9_all_deck", device=torch.device("cpu"))
        self.assertEqual(len(buf_a.storage_ptrs() & buf_b.storage_ptrs()), 0)
        self.assertIsNot(buf_a.at_bool_np, buf_b.at_bool_np)
        self.assertIsNot(buf_a.ent_bool_np, buf_b.ent_bool_np)
        self.assertIsNot(buf_a.card_masks_np, buf_b.card_masks_np)
        self.assertNotEqual(buf_a.at_bool_np.ctypes.data, buf_b.at_bool_np.ctypes.data)
        self.assertNotEqual(buf_a.ent_bool_np.ctypes.data, buf_b.ent_bool_np.ctypes.data)

    def test_merge_steering_metrics(self) -> None:
        a = {
            "episodes_finished": 10,
            "wins": 2,
            "losses": 8,
            "boss_deaths_total": 5,
            "boss_deaths_by_name": {"The Wall": 3, "The Hook": 2},
            "death_ante_buckets": {"ante_1_3": 4, "ante_4_5": 3, "ante_6_7": 1},
            "by_stake_bucket": {
                "gold_8": {"episodes": 8, "wins": 1, "mean_ante": 3.0, "win_rate_pct": 12.5},
                "mid_2_7": {"episodes": 1, "wins": 0, "mean_ante": 4.0, "win_rate_pct": 0.0},
                "white_1": {"episodes": 1, "wins": 1, "mean_ante": 8.0, "win_rate_pct": 100.0},
            },
            "economy_lost": {"runs": 8, "shop_exit_samples": 16, "ante4_joker_samples": 4, "mean_dollars_at_shop_exit": 10.0, "mean_jokers_at_ante4": 3.0},
            "economy_won": {"runs": 2, "shop_exit_samples": 10, "ante4_joker_samples": 2, "mean_dollars_at_shop_exit": 20.0, "mean_jokers_at_ante4": 5.0},
            "hands_left_at_death": {"0": 8},
            "score_ratio_buckets": {"lt_0.5": 5, "0.5_to_0.8": 3},
            "truncated": 0,
        }
        b = {
            "episodes_finished": 10,
            "wins": 4,
            "losses": 6,
            "boss_deaths_total": 3,
            "boss_deaths_by_name": {"The Wall": 2, "The Eye": 1},
            "death_ante_buckets": {"ante_1_3": 2, "ante_4_5": 2, "ante_6_7": 2},
            "by_stake_bucket": {
                "gold_8": {"episodes": 2, "wins": 1, "mean_ante": 5.0, "win_rate_pct": 50.0},
                "mid_2_7": {"episodes": 4, "wins": 1, "mean_ante": 5.0, "win_rate_pct": 25.0},
                "white_1": {"episodes": 4, "wins": 2, "mean_ante": 6.0, "win_rate_pct": 50.0},
            },
            "economy_lost": {"runs": 6, "shop_exit_samples": 4, "ante4_joker_samples": 2, "mean_dollars_at_shop_exit": 20.0, "mean_jokers_at_ante4": 6.0},
            "economy_won": {"runs": 4, "shop_exit_samples": 10, "ante4_joker_samples": 2, "mean_dollars_at_shop_exit": 30.0, "mean_jokers_at_ante4": 3.0},
            "hands_left_at_death": {"0": 5, "1": 1},
            "score_ratio_buckets": {"lt_0.5": 3, "0.5_to_0.8": 3},
            "truncated": 1,
        }
        m = merge_steering_metrics(a, b)
        self.assertEqual(m["episodes_finished"], 20)
        self.assertEqual(m["wins"], 6)
        self.assertAlmostEqual(m["win_rate_pct"], 30.0)
        self.assertEqual(m["boss_deaths_by_name"]["The Wall"], 5)
        self.assertEqual(m["top_killer_bosses"][0]["boss"], "The Wall")
        self.assertAlmostEqual(m["by_stake_bucket"]["gold_8"]["mean_ante"], 3.4)
        self.assertAlmostEqual(m["economy_lost"]["mean_dollars_at_shop_exit"], 12.0)
        self.assertEqual(m["truncated"], 1)

    def test_pingpong_greedy_equivalence(self) -> None:
        model = self._make_model()
        device = torch.device("cpu")
        n_envs = 8
        half = 4
        steps_per_env = 4
        rollout_steps = n_envs * steps_per_env
        prefix = "PP_TEST_"

        pp_state = NativePingPongRolloutState(
            n_envs=n_envs,
            n_threads=2,
            stake=8,
            seed_prefix=prefix,
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            hard_seeds=None,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        # Disjoint device buffer check
        ba, bb = pp_state.device_buffers(device)
        self.assertEqual(len(ba.storage_ptrs() & bb.storage_ptrs()), 0)

        pp_buf, pp_adv, pp_ret, pp_info = collect_rollout_native_pingpong(
            model=model,
            device=device,
            n_envs=n_envs,
            n_threads=2,
            rollout_steps=rollout_steps,
            cycle_prefix=prefix,
            stake=8,
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            action_mode="argmax",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.996,
            gae_lambda=0.96,
            state=pp_state,
            obs_version="v9_all_deck",
        )

        # Reference: run standard collector on each half independently with identical seeds.
        ref_a = NativeTokenRolloutState(
            n_envs=half,
            n_threads=2,
            stake=8,
            seed_prefix=prefix,
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            hard_seeds=None,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        ref_b = NativeTokenRolloutState(
            n_envs=half,
            n_threads=2,
            stake=8,
            seed_prefix=f"{prefix}B_",
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            hard_seeds=None,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        buf_a, adv_a, ret_a, _ = collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=device,
            teacher_device=device,
            n_envs=half,
            n_threads=2,
            rollout_steps=half * steps_per_env,
            cycle_prefix=prefix,
            stake=8,
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            action_mode="argmax",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.996,
            gae_lambda=0.96,
            state=ref_a,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        buf_b, adv_b, ret_b, _ = collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=device,
            teacher_device=device,
            n_envs=half,
            n_threads=2,
            rollout_steps=half * steps_per_env,
            cycle_prefix=f"{prefix}B_",
            stake=8,
            max_steps=500,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            action_mode="argmax",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.996,
            gae_lambda=0.96,
            state=ref_b,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )

        self.assertEqual(pp_buf.size, rollout_steps)
        half_steps = half * steps_per_env
        np.testing.assert_array_equal(pp_buf.actions[:half_steps], buf_a.actions[:half_steps])
        np.testing.assert_array_equal(pp_buf.actions[half_steps:rollout_steps], buf_b.actions[:half_steps])
        np.testing.assert_array_equal(pp_buf.pointer_entity_slots[:half_steps], buf_a.pointer_entity_slots[:half_steps])
        np.testing.assert_array_equal(pp_buf.pointer_entity_slots[half_steps:rollout_steps], buf_b.pointer_entity_slots[:half_steps])
        np.testing.assert_array_equal(pp_buf.pointer_card_targets[:half_steps], buf_a.pointer_card_targets[:half_steps])
        np.testing.assert_array_equal(pp_buf.pointer_card_targets[half_steps:rollout_steps], buf_b.pointer_card_targets[:half_steps])
        np.testing.assert_array_equal(pp_buf.rewards[:half_steps], buf_a.rewards[:half_steps])
        np.testing.assert_array_equal(pp_buf.rewards[half_steps:rollout_steps], buf_b.rewards[:half_steps])
        np.testing.assert_allclose(pp_buf.log_probs[:half_steps], buf_a.log_probs[:half_steps], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_buf.log_probs[half_steps:rollout_steps], buf_b.log_probs[:half_steps], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_buf.values[:half_steps], buf_a.values[:half_steps], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_buf.values[half_steps:rollout_steps], buf_b.values[:half_steps], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_adv[:half_steps], adv_a, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_adv[half_steps:], adv_b, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_ret[:half_steps], ret_a, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(pp_ret[half_steps:], ret_b, atol=1e-5, rtol=1e-5)
        self.assertEqual(pp_info["refused_actions"], 0)
        self.assertEqual(pp_info["n_envs"], n_envs)

    def test_subset_fixed_buckets_equivalence(self) -> None:
        model = self._make_model()
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model.to(device)
        bsz = 10
        cls_out = torch.randn(bsz, 64, device=device)
        hand_out = torch.randn(bsz, 16, 64, device=device)
        hand_pad = torch.zeros(bsz, 16, dtype=torch.bool, device=device)
        actions = torch.tensor([3, 3, 3, 4, 4, 0, 3, 3, 4, 0], dtype=torch.long)
        pm = np.ones((bsz, SUBSET_MAX), dtype=np.uint16)
        pf = np.random.default_rng(0).standard_normal((bsz, SUBSET_MAX, SUBSET_FEAT_DIM)).astype(np.float32)
        pc = np.full(bsz, 5, dtype=np.int32)
        dm = np.ones((bsz, SUBSET_MAX), dtype=np.uint16)
        df = np.random.default_rng(1).standard_normal((bsz, SUBSET_MAX, SUBSET_FEAT_DIM)).astype(np.float32)
        dc = np.full(bsz, 4, dtype=np.int32)
        with torch.inference_mode():
            i0, lp0 = _score_and_select_active_subsets(
                model=model, cls_out=cls_out, hand_out=hand_out, hand_pad_mask=hand_pad,
                actions_cpu=actions, play_masks_np=pm, play_feats_np=pf, play_counts_np=pc,
                disc_masks_np=dm, disc_feats_np=df, disc_counts_np=dc,
                action_mode="argmax", generator=None, device=device,
                return_device_tensors=(device.type != "cpu"), fixed_buckets=False,
            )
            i1, lp1 = _score_and_select_active_subsets(
                model=model, cls_out=cls_out, hand_out=hand_out, hand_pad_mask=hand_pad,
                actions_cpu=actions, play_masks_np=pm, play_feats_np=pf, play_counts_np=pc,
                disc_masks_np=dm, disc_feats_np=df, disc_counts_np=dc,
                action_mode="argmax", generator=None, device=device,
                return_device_tensors=(device.type != "cpu"), fixed_buckets=True,
            )
        t_i0 = i0.cpu() if isinstance(i0, torch.Tensor) else torch.from_numpy(i0)
        t_i1 = i1.cpu() if isinstance(i1, torch.Tensor) else torch.from_numpy(i1)
        self.assertTrue(torch.equal(t_i0, t_i1))
        self.assertTrue(torch.allclose(lp0.cpu(), lp1.cpu(), atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
