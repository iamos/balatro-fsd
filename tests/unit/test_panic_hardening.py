"""Regression tests for Rust/PyO3 panic-recovery and deadlock-free worker shutdown."""

from __future__ import annotations

import gc
import json
import unittest

try:
    import numpy as np
    from balatro_fsd._native import NativeEvalArena, NativeHybridVecEnv

    HAS_NATIVE = True
except Exception:
    HAS_NATIVE = False


@unittest.skipUnless(HAS_NATIVE, "balatro_fsd._native / numpy not available")
class TestPanicHardening(unittest.TestCase):
    def test_vec_env_steering_counter_and_rapid_drop_no_hang(self) -> None:
        g_dim, grp_dim, cat_dim, seq_len = 211, 825, 336, 49
        priv_dim, phys_dim, sub_max, sub_feat_dim = 32, 64, 256, 10
        num_at, num_card_ent = 17, 9
        n_envs = 8

        for trial in range(5):
            env = NativeHybridVecEnv(
                n_envs=n_envs,
                n_threads=4,
                stake=8,
                seed_prefix=f"HARDEN_PY_{trial}_",
                max_steps=100,
                reward_mode="pure_win",
                optimize_order=False,
                obs_version="v9_all_deck",
                fdr_mix_ratio=0.25,
                fdr_min_ante=2,
                fdr_max_ante=5,
                fdr_ring_cap=64,
                fdr_max_replays=2,
            )
            rewards = np.zeros(n_envs, dtype=np.float32)
            dones = np.zeros(n_envs, dtype=np.uint8)
            g = np.zeros((n_envs, g_dim), dtype=np.float32)
            grp = np.zeros((n_envs, grp_dim), dtype=np.float32)
            cat = np.zeros((n_envs, cat_dim), dtype=np.int64)
            pad = np.zeros((n_envs, seq_len), dtype=np.uint8)
            priv = np.zeros((n_envs, priv_dim), dtype=np.float32)
            phys = np.zeros((n_envs, phys_dim), dtype=np.float32)
            pm = np.zeros((n_envs, sub_max), dtype=np.uint16)
            pf = np.zeros((n_envs, sub_max, sub_feat_dim), dtype=np.float32)
            pc = np.zeros(n_envs, dtype=np.int32)
            dm = np.zeros((n_envs, sub_max), dtype=np.uint16)
            df = np.zeros((n_envs, sub_max, sub_feat_dim), dtype=np.float32)
            dc = np.zeros(n_envs, dtype=np.int32)
            atm = np.zeros(n_envs, dtype=np.uint32)
            em = np.zeros((n_envs, num_at), dtype=np.uint64)
            ca = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
            cmin = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
            cmax = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
            call = np.zeros((n_envs, num_card_ent), dtype=np.uint32)
            cfrc = np.zeros((n_envs, num_card_ent), dtype=np.uint32)

            env.write_pointer_masks_into(atm, em, ca, cmin, cmax, call, cfrc)
            env.write_combat_subsets_into(pm, pf, pc, dm, df, dc)
            at = np.zeros(n_envs, dtype=np.uint8)
            es = np.zeros(n_envs, dtype=np.uint8)
            cm = np.zeros(n_envs, dtype=np.uint32)
            tm = np.zeros(n_envs, dtype=np.uint32)
            env.step_batch_pointer_full_zero_copy(
                at,
                es,
                cm,
                tm,
                rewards,
                dones,
                g,
                grp,
                cat,
                pad,
                priv,
                pm,
                pf,
                pc,
                dm,
                df,
                dc,
                atm,
                em,
                ca,
                cmin,
                cmax,
                call,
                cfrc,
                physics_summary=phys,
            )
            steering = json.loads(env.steering_metrics_json())
            self.assertIn("upstream_panic_resets", steering)
            self.assertEqual(steering["upstream_panic_resets"], 0)
            del env
            gc.collect()

    def test_eval_arena_exposes_upstream_panic_resets_counter(self) -> None:
        arena = NativeEvalArena(
            n_games=2,
            seed_offset=0,
            seed_prefix="HARDEN_ARENA_",
            stake=8,
            n_slots=2,
            n_threads=2,
            max_steps=100,
            obs_version="v9_all_deck",
        )
        summary = json.loads(arena.summary_json())
        self.assertIn("upstream_panic_resets", summary)
        self.assertEqual(summary["upstream_panic_resets"], 0)
        del arena
        gc.collect()


if __name__ == "__main__":
    unittest.main()
