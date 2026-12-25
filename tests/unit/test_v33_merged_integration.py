"""Merged v33a + v33b integration tests (non-contaminated FDR steering/counters)."""

from __future__ import annotations

import importlib.util
import json
import unittest

HAS_DEPS = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("torch") is not None
)


@unittest.skipUnless(HAS_DEPS, "numpy + torch required")
class TestV33MergedIntegration(unittest.TestCase):
    def test_v33a_model_with_rust_fdr_excludes_restarts_from_normal_counters(
        self,
    ) -> None:
        import torch

        from balatro_fsd.training.native_collector import (
            NativeTokenRolloutState,
            collect_rollout_native,
        )
        from balatro_fsd.training.policy_math import update_adaptive_sub_ent_coef
        from balatro_fsd.training.ppo_trainer import update_ema_state_dict
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
        )
        model.eval()
        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

        state = NativeTokenRolloutState(
            n_envs=4,
            n_threads=2,
            stake=8,
            seed_prefix="V33_MERGE_",
            max_steps=120,
            reward_mode="pure_win",
            reward_cfg={},
            hard_seeds=None,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
            fdr_mix_ratio=1.0,
            fdr_min_ante=1,
            fdr_max_ante=8,
            fdr_ring_cap=16,
            fdr_max_replays=4,
        )
        total_normal = 0
        total_fdr = 0
        saw_fdr_outcome = False
        saw_normal_outcome = False
        for cyc in range(6):
            _buf, adv, ret, info = collect_rollout_native(
                model=model,
                teacher_policy=None,
                device=torch.device("cpu"),
                teacher_device=torch.device("cpu"),
                n_envs=4,
                n_threads=2,
                rollout_steps=512,
                cycle_prefix=f"V33_MERGE_C{cyc}_",
                stake=8,
                max_steps=120,
                reward_mode="pure_win",
                reward_cfg={},
                action_mode="sample",
                generator=torch.Generator().manual_seed(100 + cyc),
                value_std=1.0,
                gamma=0.996,
                gae_lambda=0.96,
                gae_lambda_combat=0.88,
                gae_lambda_macro=0.975,
                state=state,
                enable_subset_scorer=True,
                pointer_mode=True,
                obs_version="v9_all_deck",
            )
            self.assertEqual(adv.shape[0], 512)
            self.assertEqual(ret.shape[0], 512)
            self.assertTrue(all(torch.isfinite(torch.from_numpy(adv))))
            self.assertTrue(all(torch.isfinite(torch.from_numpy(ret))))

            outcomes = info["outcomes"]
            n_norm = sum(1 for o in outcomes if not o.get("is_fdr_restart", False))
            n_fdr = sum(1 for o in outcomes if o.get("is_fdr_restart", False))
            self.assertEqual(info["episodes_completed"], n_norm)
            self.assertEqual(info["fdr_episodes_completed"], n_fdr)
            total_normal += n_norm
            total_fdr += n_fdr
            saw_fdr_outcome = saw_fdr_outcome or (n_fdr > 0)
            saw_normal_outcome = saw_normal_outcome or (n_norm > 0)

            steering = json.loads(state.env.steering_metrics_json())
            self.assertEqual(steering["episodes_finished"], total_normal)
            if total_fdr > 0 and saw_normal_outcome:
                break

        self.assertTrue(saw_normal_outcome, "expected at least 1 normal episode")
        self.assertTrue(saw_fdr_outcome, "expected at least 1 FDR restart episode")
        self.assertGreater(total_fdr, 0)
        steering_final = json.loads(state.env.steering_metrics_json())
        self.assertEqual(steering_final["episodes_finished"], total_normal)
        self.assertNotEqual(
            steering_final["episodes_finished"], total_normal + total_fdr
        )

        # Smoke-check v33a EMA & adaptive sub_ent helpers remain live together.
        update_ema_state_dict(ema_sd, model, 0.9985)
        nxt = update_adaptive_sub_ent_coef(
            0.002, 0.60, target_floor=0.85, base_coef=0.002, max_coef=0.02
        )
        self.assertGreater(nxt, 0.002)


if __name__ == "__main__":
    unittest.main()
