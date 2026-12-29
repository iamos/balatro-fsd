"""V42 Rust multi-deck mixture, reset_queue deck dimension, FDR PLR metadata tests."""

from __future__ import annotations

import importlib.util
import inspect
import json
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class V42MultiDeckPLRTest(unittest.TestCase):
    def _env(self, **kwargs):
        from balatro_fsd._native import NativeHybridVecEnv

        defaults = dict(
            n_envs=1,
            n_threads=1,
            stake=8,
            seed_prefix="V42_MD_",
            max_steps=1,
            reward_mode="pure_win",
            obs_version="v9_all_deck",
        )
        defaults.update(kwargs)
        return NativeHybridVecEnv(**defaults)

    @staticmethod
    def _first_legal_actions(masks_bytes, n_envs: int, n_actions: int) -> list[int]:
        import numpy as np

        masks = np.frombuffer(masks_bytes, dtype=np.uint8).reshape(n_envs, n_actions)
        out = []
        for row in range(n_envs):
            legal = np.nonzero(masks[row])[0]
            out.append(int(legal[0]) if len(legal) else 0)
        return out

    def _one_ended_episode(self, env, n_envs: int):
        _obs, masks = env.reset_all()
        m = env.num_macro_actions
        for _ in range(4):
            actions = self._first_legal_actions(masks, n_envs, m)
            _obs, masks, _rewards, dones, infos = env.step_batch(actions)
            ended = [
                (bool(dones[i]), infos[i])
                for i in range(n_envs)
                if bool(dones[i])
            ]
            if ended:
                return ended
        self.fail("expected at least one episode to end within 4 steps")

    def test_deck_mixture_rollout_emits_deck_and_by_deck_stake_metadata(self) -> None:
        env = self._env(
            n_envs=2,
            n_threads=1,
            max_steps=1,
            seed_prefix="V42_DECKMIX_",
            deck_mixture=[("b_red", 0.5), ("b_plasma", 0.5)],
        )
        ended = self._one_ended_episode(env, 2)
        decks = set()
        for _done, info in ended:
            self.assertIn("deck", info)
            decks.add(str(info["deck"]))
        self.assertTrue(decks)
        for deck in decks:
            self.assertIn(deck, {"b_red", "b_plasma"})
        steering = json.loads(env.steering_metrics_json())
        self.assertIn("by_deck_stake", steering)
        self.assertTrue(steering["by_deck_stake"])
        for key, bucket in steering["by_deck_stake"].items():
            deck, _, stake_s = key.rpartition(":s")
            self.assertIn(deck, {"b_red", "b_plasma"})
            self.assertEqual(bucket["deck"], deck)
            self.assertEqual(int(bucket["stake"]), int(stake_s))
            self.assertGreaterEqual(int(bucket["episodes"]), 1)
            self.assertIn("death_ante_buckets", bucket)

        # Legacy default single-red run keeps info/steering serialization unchanged.
        legacy = self._env(n_envs=1, n_threads=1, max_steps=1, seed_prefix="V42_LEGACY_")
        ended_legacy = self._one_ended_episode(legacy, 1)
        for _done, info in ended_legacy:
            self.assertNotIn("deck", info)
        legacy_steering = json.loads(legacy.steering_metrics_json())
        self.assertNotIn("by_deck_stake", legacy_steering)

    def test_deck_mixture_is_reproducible_and_rejects_invalid_decks(self) -> None:
        kwargs = dict(
            n_envs=2,
            n_threads=1,
            max_steps=1,
            seed_prefix="V42_DET_",
            deck_mixture=[("b_red", 0.3), ("b_blue", 0.2), ("b_erratic", 0.5)],
        )
        def rollout_decks():
            env = self._env(**kwargs)
            ended = self._one_ended_episode(env, 2)
            return [str(info["deck"]) for _done, info in ended]

        self.assertEqual(rollout_decks(), rollout_decks())
        with self.assertRaises(ValueError):
            self._env(deck_mixture=[("not_a_deck", 1.0)])
        with self.assertRaises(ValueError):
            self._env(deck_mixture=[("b_challenge", 1.0)])

    def test_reset_queue_accepts_optional_deck_and_legacy_signature(self) -> None:
        env = self._env(
            n_envs=1,
            n_threads=1,
            max_steps=1,
            seed_prefix="V42_Q_",
            deck_mixture=[("b_red", 1.0)],
        )
        env.push_reset_seed(0, "V42_Q_EXPLICIT", 6, "b_blue")
        ended = self._one_ended_episode(env, 1)
        _done, info = ended[0]
        self.assertEqual(info.get("deck"), "b_blue")
        self.assertEqual(int(info["stake"]), 6)
        self.assertEqual(str(info.get("run_seed")), "V42_Q_EXPLICIT")
        steering = json.loads(env.steering_metrics_json())
        self.assertIn("b_blue:s6", steering["by_deck_stake"])

        legacy = self._env(n_envs=1, n_threads=1, max_steps=1, seed_prefix="V42_Q2_")
        legacy.push_reset_seed(0, "V42_Q2_LEGACY", 5)
        ended_legacy = self._one_ended_episode(legacy, 1)
        _done, legacy_info = ended_legacy[0]
        self.assertEqual(int(legacy_info["stake"]), 5)
        self.assertEqual(str(legacy_info.get("run_seed")), "V42_Q2_LEGACY")
        with self.assertRaises(ValueError):
            legacy.push_reset_seed(0, "V42_Q2_BAD", 5, "b_challenge")

    def test_fdr_weighted_flag_and_priority_setter_binding(self) -> None:
        off = self._env(fdr_mix_ratio=0.25)
        off_stats = json.loads(off.fdr_stats_json())
        self.assertFalse(off_stats["weighted_selection"])
        self.assertEqual(off_stats["default_priority"], 1.0)

        env = self._env(
            fdr_mix_ratio=0.25,
            fdr_ring_cap=8,
            fdr_max_replays=2,
            fdr_weighted_selection=True,
        )
        stats = json.loads(env.fdr_stats_json())
        self.assertTrue(stats["weighted_selection"])
        self.assertEqual(stats["deck_priorities"], {})
        updated = env.set_fdr_priority(3.0, "b_red")
        self.assertEqual(int(updated), 0)
        updated = env.set_fdr_priority(2.0)
        self.assertEqual(int(updated), 0)
        stats = json.loads(env.fdr_stats_json())
        self.assertEqual(float(stats["default_priority"]), 2.0)
        self.assertEqual(float(stats["deck_priorities"]["b_red"]), 3.0)
        with self.assertRaises(ValueError):
            env.set_fdr_priority(float("nan"))
        with self.assertRaises(ValueError):
            env.set_fdr_priority(1.0, "not_a_deck")

    @unittest.skipUnless(HAS_TORCH, "torch required for collector state import")
    def test_collector_forwards_opt_in_deck_mixture_and_fdr_weighted_flag(self) -> None:
        from balatro_fsd.training import native_collector as mod

        sig = inspect.signature(mod.collect_rollout_native)
        self.assertIn("deck_mixture", sig.parameters)
        self.assertIn("fdr_weighted_selection", sig.parameters)
        state = mod.NativeTokenRolloutState(
            n_envs=1,
            n_threads=1,
            stake=8,
            seed_prefix="V42_COLLECT_",
            max_steps=1,
            reward_mode="pure_win",
            reward_cfg={},
            hard_seeds=None,
            deck_mixture=[("b_red", 0.5), ("b_yellow", 0.5)],
            fdr_weighted_selection=True,
            fdr_mix_ratio=0.25,
            fdr_ring_cap=8,
        )
        stats = json.loads(state.env.fdr_stats_json())
        self.assertTrue(stats["weighted_selection"])
        self.assertEqual(state.deck_mixture, [("b_red", 0.5), ("b_yellow", 0.5)])


if __name__ == "__main__":
    unittest.main()
