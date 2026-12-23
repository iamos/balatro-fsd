"""Unit tests for Prioritized Level Replay (PLR) training infrastructure."""

from __future__ import annotations

import importlib.util
import math
import random
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

from balatro_fsd.training.plr import (
    DEFAULT_SEED_PREFIX,
    PLRBatchManager,
    PrioritizedLevelReplayBuffer,
    V25B_SEED_PREFIX,
    validate_training_seed,
)


class _FakeEnv:
    def __init__(self) -> None:
        self.pushed: list[tuple[int, str, int]] = []

    def push_reset_seed(self, env_idx: int, seed: str, stake: int) -> int:
        self.pushed.append((int(env_idx), str(seed), int(stake)))
        return sum(1 for idx, _, _ in self.pushed if idx == env_idx)

    def pending_for(self, env_idx: int) -> int:
        return sum(1 for idx, _, _ in self.pushed if idx == env_idx)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class PLRBufferTest(unittest.TestCase):
    def test_seed_namespace_guard_rejects_eval_and_sealed_prefixes(self) -> None:
        seed = validate_training_seed(DEFAULT_SEED_PREFIX + "0")
        self.assertEqual(seed, DEFAULT_SEED_PREFIX + "0")
        for bad in (
            "",
            "TOKEN_TRAIN_V25_PLR_",
            "GOLD_BENCH_0",
            "STAKE_DIAG_0",
            "DIAG_PROBE_W_0",
            "GOLD_HOLDOUT1_0",
            "SEALED_HOLDOUT2_0",
            "TOKEN_TRAIN_0",
        ):
            with self.assertRaises(ValueError):
                validate_training_seed(bad)
        buf = PrioritizedLevelReplayBuffer()
        for bad in ("GOLD_BENCH_0", "STAKE_DIAG_1", "SEALED_HOLDOUT2_4"):
            with self.assertRaises(ValueError):
                buf.update(bad, 5, 1.0)
        with self.assertRaises(ValueError):
            PLRBatchManager(
                PrioritizedLevelReplayBuffer(),
                seed_prefix="GOLD_BENCH_",
                stake_mixture=[(8, 1.0)],
            )

    def test_update_capacity_and_episode_counts(self) -> None:
        buf = PrioritizedLevelReplayBuffer(capacity=3)
        buf.update("TOKEN_TRAIN_V25_PLR_0", 5, 1.0)
        buf.update("TOKEN_TRAIN_V25_PLR_1", 6, 5.0)
        buf.update("TOKEN_TRAIN_V25_PLR_2", 7, 3.0)
        entry = buf.update("TOKEN_TRAIN_V25_PLR_0", 5, 2.0)
        self.assertEqual(entry.episodes_played, 2)
        self.assertEqual(entry.score, 2.0)
        self.assertEqual(len(buf), 3)
        self.assertEqual(buf.unique_seeds_in_buffer, 3)
        # New entry evicts the lowest-score entry (score 2.0, seed 0).
        buf.update("TOKEN_TRAIN_V25_PLR_3", 8, 9.0)
        self.assertEqual(len(buf), 3)
        seeds = {e.seed for e in buf.entries}
        self.assertNotIn("TOKEN_TRAIN_V25_PLR_0", seeds)
        self.assertEqual(buf.unique_seeds_in_buffer, 3)
        self.assertAlmostEqual(buf.mean_score, (5.0 + 3.0 + 9.0) / 3.0)

    def test_rank_and_staleness_mix_distributions(self) -> None:
        buf = PrioritizedLevelReplayBuffer(
            capacity=16, staleness_coef=0.30, temperature=0.10
        )
        buf.update("TOKEN_TRAIN_V25_PLR_0", 5, 1.0)
        buf.update("TOKEN_TRAIN_V25_PLR_1", 5, 10.0)
        buf.update("TOKEN_TRAIN_V25_PLR_2", 5, 5.0)
        # Make ages [9, 8, 0] with clock = 10.
        buf.entries[0].last_seen = 1
        buf.entries[1].last_seen = 2
        buf.entries[2].last_seen = 10
        buf.clock = 10
        ps = buf.scoring_distribution()
        pc = buf.staleness_distribution()
        pm = buf.sampling_distribution()
        self.assertAlmostEqual(sum(ps), 1.0)
        self.assertAlmostEqual(sum(pc), 1.0)
        self.assertAlmostEqual(sum(pm), 1.0)
        # Highest score is rank 1 and dominates low-temperature power law.
        self.assertGreater(ps[1], ps[2])
        self.assertGreater(ps[2], ps[0])
        self.assertAlmostEqual(ps[1], 1.0 / (1.0 + 2.0 ** (-10) + 3.0 ** (-10)))
        # Oldest entry (index 0, age 9) has highest staleness probability.
        self.assertEqual(int(np.argmax(pc)), 0)
        self.assertAlmostEqual(pc[0], 9.0 / 17.0)
        for i in range(3):
            self.assertAlmostEqual(pm[i], 0.70 * ps[i] + 0.30 * pc[i])

    def test_sampling_rank_priorities_high_scores(self) -> None:
        buf = PrioritizedLevelReplayBuffer(temperature=0.25, staleness_coef=0.0)
        for i, score in enumerate((0.1, 9.0, 1.0, 5.0)):
            buf.update(f"TOKEN_TRAIN_V25_PLR_{i}", 5, score)
        rng = random.Random(7)
        counts = {i: 0 for i in range(4)}
        for _ in range(5000):
            entry = buf.sample_replay(rng)
            counts[int(entry.seed.rsplit("_", 1)[1])] += 1
        self.assertGreater(counts[1], 4500)
        self.assertGreater(counts[3], counts[2])
        self.assertGreater(counts[2], counts[0])
        self.assertEqual(sum(counts.values()), 5000)

    def test_state_dict_roundtrip_and_restore_guard(self) -> None:
        buf = PrioritizedLevelReplayBuffer(capacity=8, ready_size=2)
        buf.update("TOKEN_TRAIN_V25_PLR_0", 5, 2.0)
        buf.update("TOKEN_TRAIN_V25_PLR_1", 8, 4.0)
        state = buf.state_dict()
        restored = PrioritizedLevelReplayBuffer.from_state_dict(state)
        self.assertEqual([e.as_dict() for e in restored.entries], state["entries"])
        self.assertEqual(restored.clock, buf.clock)
        self.assertTrue(restored.ready)
        # Tampered state with an eval seed must be rejected on batch-manager restore.
        tampered = {
            "buffer": {
                **state,
                "entries": [
                    {
                        "seed": "GOLD_BENCH_0",
                        "stake": 8,
                        "score": 1.0,
                        "last_seen": 1,
                        "episodes_played": 1,
                    }
                ],
            }
        }
        mgr = PLRBatchManager(
            PrioritizedLevelReplayBuffer(allowed_prefix="TOKEN_TRAIN_V25_PLR_TEST_"),
            seed_prefix="TOKEN_TRAIN_V25_PLR_TEST_",
            stake_mixture=[(8, 1.0)],
        )
        with self.assertRaises(ValueError):
            mgr.load_state_dict(tampered)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class PLRBatchManagerTest(unittest.TestCase):
    def test_warmup_replay_probability_and_telemetry(self) -> None:
        prefix = DEFAULT_SEED_PREFIX
        buf = PrioritizedLevelReplayBuffer(capacity=64, ready_size=4)
        mgr = PLRBatchManager(
            buf,
            seed_prefix=prefix,
            stake_mixture=[(5, 0.15), (6, 0.25), (7, 0.30), (8, 0.30)],
            replay_prob=0.50,
            seed=11,
        )
        env = _FakeEnv()
        initial = mgr.initialize_envs(3)
        self.assertEqual(len(initial), 3)
        for idx, (seed, stake) in enumerate(initial):
            self.assertTrue(seed.startswith(prefix))
            self.assertIn(stake, (5, 6, 7, 8))
            env.push_reset_seed(idx, seed, stake)
        env.pushed.clear()
        mgr.ensure_pending(env)
        for _ in range(3):
            mgr.ensure_pending(env)
        for i in range(3):
            self.assertEqual(env.pending_for(i), 1)
        # Buffer below ready size: 100% new tasks.
        seen_prefix = prefix
        for _ in range(100):
            task = mgr._draw_task()
            self.assertFalse(task.is_replay)
            self.assertTrue(task.seed.startswith(seen_prefix))
        # Populate buffer to ready.
        for i in range(4):
            buf.update(f"{prefix}{i}", 5, float(i + 1))
        self.assertTrue(buf.ready)
        replay_count = 0
        draws = 4000
        mgr.replay_prob = 0.50
        for _ in range(draws):
            task = mgr._draw_task()
            if task.is_replay:
                replay_count += 1
                self.assertIn(task.seed, {f"{prefix}{i}" for i in range(4)})
        frac = replay_count / draws
        self.assertGreater(frac, 0.46)
        self.assertLess(frac, 0.54)
        self.assertEqual(
            [s for s, _ in mgr.stake_mixture], [5, 6, 7, 8]
        )
        self.assertAlmostEqual(mgr.stake_mixture[0][1], 0.15)
        self.assertAlmostEqual(mgr.stake_mixture[3][1], 0.30)

    def test_env_done_promotes_pending_and_accumulates_advantages(self) -> None:
        buf = PrioritizedLevelReplayBuffer(capacity=16, ready_size=512)
        mgr = PLRBatchManager(
            buf,
            seed_prefix=DEFAULT_SEED_PREFIX,
            stake_mixture=[(8, 1.0)],
            replay_prob=0.50,
            seed=5,
        )
        env = _FakeEnv()
        mgr.initialize_envs(2)
        mgr.ensure_pending(env)
        env.pushed.clear()
        ended = mgr.active_tasks[0]
        pending_before = mgr.pending_tasks[0]
        events: list[tuple[int, int, object]] = []
        mgr.on_env_done(
            env=env,
            env_idx=0,
            ended_task=ended,
            row_idx=7,
            ended_events=events,
        )
        self.assertEqual(mgr.active_tasks[0], pending_before)
        self.assertEqual(mgr.active_tasks[0].episode_id, pending_before.episode_id)
        self.assertNotEqual(mgr.active_tasks[0].episode_id, ended.episode_id)
        self.assertIsNotNone(mgr.pending_tasks[0])
        self.assertEqual(len(env.pushed), 1)
        self.assertEqual(
            env.pushed[0],
            (
                0,
                mgr.pending_tasks[0].seed,
                int(mgr.pending_tasks[0].stake),
            ),
        )
        self.assertEqual(events, [(7, ended.episode_id, ended)])
        # Accumulate |GAE| across two calls for the same episode, plus one ended event.
        mgr.begin_cycle()
        mgr.consume_advantages(
            np.array([1.0, -2.0, 4.0], dtype=np.float32),
            np.array([ended.episode_id, ended.episode_id, 999], dtype=np.int64),
            [],
        )
        # Episode score completes only when the episode appears in ended_events.
        self.assertEqual(len(buf), 0)
        mgr.consume_advantages(
            np.array([3.0], dtype=np.float32),
            np.array([ended.episode_id], dtype=np.int64),
            events,
        )
        self.assertEqual(len(buf), 1)
        entry = buf.entries[0]
        self.assertEqual(entry.seed, ended.seed)
        self.assertAlmostEqual(entry.score, (1.0 + 2.0 + 3.0) / 3.0)
        tel = mgr.telemetry()
        self.assertEqual(tel["plr_buffer_size"], 1)
        self.assertEqual(tel["plr_cycle_episodes_new"], 1)
        self.assertEqual(tel["plr_cycle_episodes_replay"], 0)
        self.assertTrue(math.isfinite(tel["plr_mean_score"]))

    def test_checkpoint_roundtrip_preserves_counter_and_buffer(self) -> None:
        prefix = DEFAULT_SEED_PREFIX
        buf = PrioritizedLevelReplayBuffer(capacity=8, ready_size=2)
        mgr = PLRBatchManager(
            buf,
            seed_prefix=prefix,
            stake_mixture=[(5, 1.0)],
            replay_prob=0.50,
            seed=3,
        )
        env = _FakeEnv()
        mgr.initialize_envs(2)
        mgr.ensure_pending(env)
        ended = mgr.active_tasks[0]
        events: list[tuple[int, int, object]] = []
        mgr.begin_cycle()
        mgr.consume_advantages(
            np.array([2.0]), np.array([ended.episode_id]), []
        )
        mgr.on_env_done(
            env=env, env_idx=0, ended_task=ended, row_idx=0, ended_events=events
        )
        mgr.consume_advantages(
            np.array([2.0]), np.array([ended.episode_id]), events
        )
        state = mgr.state_dict()
        restored = PLRBatchManager(
            PrioritizedLevelReplayBuffer(capacity=8, ready_size=2),
            seed_prefix=prefix,
            stake_mixture=[(5, 1.0)],
            replay_prob=0.50,
            seed=999,
        )
        restored.load_state_dict(state)
        self.assertEqual(restored.next_seed_counter, mgr.next_seed_counter)
        self.assertEqual(restored.unique_seeds_seen, mgr.unique_seeds_seen)
        self.assertEqual(len(restored.buffer), len(mgr.buffer))
        self.assertEqual(
            restored.buffer.entries[0].as_dict(), mgr.buffer.entries[0].as_dict()
        )
        env2 = _FakeEnv()
        new_tasks = restored.initialize_envs(1)
        self.assertEqual(
            new_tasks[0][0], f"{prefix}{mgr.next_seed_counter}"
        )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class PLRV25BHotfixTest(unittest.TestCase):
    def test_temperature_1_top1_sampling_mass_below_15pct_on_1024_buffer(self) -> None:
        buf = PrioritizedLevelReplayBuffer(
            capacity=1024,
            staleness_coef=0.30,
            temperature=1.0,
            ready_size=512,
        )
        rng = random.Random(123)
        for i in range(1024):
            stake = (5, 6, 7, 8)[i % 4]
            buf.update(
                f"{DEFAULT_SEED_PREFIX}{i}",
                stake,
                float(rng.random() * 10.0),
            )
        self.assertEqual(len(buf), 1024)
        scoring = buf.scoring_distribution()
        self.assertAlmostEqual(sum(scoring), 1.0)
        self.assertLess(max(scoring), 0.15)
        self.assertAlmostEqual(buf.top_k_scoring_mass(1), max(scoring))
        sampling = buf.sampling_distribution()
        self.assertAlmostEqual(sum(sampling), 1.0)
        self.assertLess(max(sampling), 0.15)
        self.assertAlmostEqual(buf.top_k_sampling_mass(1), max(sampling))

    def test_stratified_per_stake_layout_and_target_mix(self) -> None:
        template = PrioritizedLevelReplayBuffer(
            capacity=4096,
            ready_size=512,
            temperature=1.0,
            staleness_coef=0.30,
        )
        mgr = PLRBatchManager(
            template,
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(5, 0.15), (6, 0.25), (7, 0.30), (8, 0.30)],
            replay_prob=0.30,
            seed=17,
            stratified=True,
            capacity=4096,
            warmup_seeds=512,
            max_replays=8,
            score_mode="pvl",
        )
        self.assertIsNotNone(mgr.buffers)
        assert mgr.buffers is not None
        self.assertEqual(sorted(mgr.buffers), [5, 6, 7, 8])
        for stake, buf in mgr.buffers.items():
            self.assertEqual(buf.capacity, 1024)
            self.assertEqual(buf.ready_size, 128)
            self.assertEqual(buf.temperature, 1.0)
            self.assertEqual(buf.max_replays, 8)
            for i in range(128):
                buf.update(f"{V25B_SEED_PREFIX}s{stake}_{i}", stake, float(i % 17))
            self.assertTrue(buf.ready)
        # Allocate fresh seeds above existing buffer seeds so updates do not collide.
        mgr.next_seed_counter = 10000
        mgr.unique_seeds_seen = 10000
        draws = 20000
        stake_counts = {5: 0, 6: 0, 7: 0, 8: 0}
        for _ in range(draws):
            task = mgr._draw_task()
            stake_counts[task.stake] += 1
            if task.is_replay:
                # Replay must stay inside the stake buffer selected by stake-mix.
                owner = [
                    s
                    for s, buf in mgr.buffers.items()
                    if any(e.seed == task.seed for e in buf.entries)
                    or (task.seed, s) in buf.evicted
                ]
                self.assertEqual(len(owner), 1)
                self.assertEqual(owner[0], task.stake)
        target = {5: 0.15, 6: 0.25, 7: 0.30, 8: 0.30}
        for stake, want in target.items():
            got = stake_counts[stake] / draws
            self.assertLessEqual(
                abs(got - want),
                0.03,
                msg=f"stake {stake} mix {got:.4f} drifted from {want:.4f}",
            )

    def test_stratified_below_warmup_falls_back_to_fresh(self) -> None:
        template = PrioritizedLevelReplayBuffer(
            capacity=4096,
            ready_size=512,
            temperature=1.0,
            staleness_coef=0.30,
        )
        mgr = PLRBatchManager(
            template,
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(5, 0.15), (6, 0.25), (7, 0.30), (8, 0.30)],
            replay_prob=1.0,
            seed=9,
            stratified=True,
            capacity=4096,
            warmup_seeds=512,
            max_replays=8,
            score_mode="pvl",
        )
        assert mgr.buffers is not None
        for _ in range(200):
            task = mgr._draw_task()
            self.assertFalse(task.is_replay)
        # Warm up only stake 5; other stakes still fall back to fresh.
        for i in range(128):
            mgr.buffers[5].update(f"{V25B_SEED_PREFIX}warm_{i}", 5, float(i))
        mgr.next_seed_counter = 5000
        mgr.unique_seeds_seen = 5000
        replay_stakes = set()
        for _ in range(500):
            task = mgr._draw_task()
            if task.is_replay:
                replay_stakes.add(task.stake)
                self.assertEqual(task.stake, 5)
        self.assertEqual(replay_stakes, {5})

    def test_max_replays_8_evicts_and_yields_zero_replays_beyond_8(self) -> None:
        # Buffer-level eviction and re-entry block.
        buf = PrioritizedLevelReplayBuffer(
            capacity=16, ready_size=1, temperature=1.0, max_replays=8
        )
        seed = f"{V25B_SEED_PREFIX}evict"
        buf.update(seed, 8, 1.0)
        rng = random.Random(3)
        for i in range(1, 9):
            entry = buf.sample_replay(rng)
            self.assertEqual(entry.replay_count, i)
        self.assertEqual(len(buf), 0)
        self.assertIn((seed, 8), buf.evicted_keys)
        with self.assertRaises(IndexError):
            buf.sample_replay(rng)
        self.assertIsNone(buf.update(seed, 8, 5.0))
        self.assertEqual(len(buf), 0)

        # Manager-level: exactly 8 replay tasks for the single cached seed, then fresh.
        mgr = PLRBatchManager(
            PrioritizedLevelReplayBuffer(capacity=64, ready_size=1, temperature=1.0),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(8, 1.0)],
            replay_prob=1.0,
            seed=4,
            stratified=False,
            max_replays=8,
            score_mode="pvl",
        )
        mgr.buffer.update(f"{V25B_SEED_PREFIX}cached", 8, 2.0)
        replays = 0
        fresh = 0
        for _ in range(100):
            task = mgr._draw_task()
            if task.is_replay:
                replays += 1
                self.assertEqual(task.seed, f"{V25B_SEED_PREFIX}cached")
            else:
                fresh += 1
        self.assertEqual(replays, 8)
        self.assertEqual(fresh, 92)
        self.assertEqual(mgr.max_replays_observed, 8)
        self.assertLessEqual(mgr.max_replays_observed, 8)

    def test_capacity_eviction_preserves_replay_count_for_inflight_completion(
        self,
    ) -> None:
        seed = f"{V25B_SEED_PREFIX}inflight"
        stake = 6
        other = f"{V25B_SEED_PREFIX}other"
        buf = PrioritizedLevelReplayBuffer(
            capacity=1,
            ready_size=1,
            staleness_coef=0.0,
            temperature=1.0,
            max_replays=8,
        )
        buf.update(seed, stake, 1.0)
        rng = random.Random(17)
        # Three in-flight replay tasks are scheduled before capacity eviction.
        for expected in (1, 2, 3):
            entry = buf.sample_replay(rng)
            self.assertEqual(entry.seed, seed)
            self.assertEqual(entry.replay_count, expected)
        # A new high-score episode evicts the target by capacity before its
        # in-flight replay completions arrive.
        buf.update(other, stake, 9.0)
        self.assertEqual([e.seed for e in buf.entries], [other])
        self.assertNotIn((seed, stake), buf.evicted)
        self.assertEqual(buf.replay_counts[(seed, stake)], 3)
        # In-flight completion re-enters with cumulative replay_count preserved.
        reentered = buf.update(seed, stake, 2.0)
        self.assertIsNotNone(reentered)
        assert reentered is not None
        self.assertEqual(reentered.replay_count, 3)
        self.assertEqual([e.seed for e in buf.entries], [seed])
        # Mid-way checkpoint roundtrip preserves cumulative counts.
        entry = buf.sample_replay(rng)
        self.assertEqual(entry.replay_count, 4)
        snapshot = buf.state_dict()
        self.assertTrue(
            any(int(r["replay_count"]) == 4 for r in snapshot["replay_counts"])
        )
        restored = PrioritizedLevelReplayBuffer.from_state_dict(snapshot)
        self.assertEqual(restored.replay_counts[(seed, stake)], 4)
        # Only 4 additional replay draws remain: total 3 + 1 + 4 = 8, never > 8.
        for expected in (5, 6, 7, 8):
            self.assertEqual(restored.sample_replay(rng).replay_count, expected)
        self.assertEqual(len(restored), 0)
        self.assertIn((seed, stake), restored.evicted_keys)
        self.assertEqual(restored.max_replay_count_ever, 8)
        self.assertLessEqual(restored.max_replay_count_ever, 8)
        # Late in-flight completions cannot re-enter past the cap.
        self.assertIsNone(restored.update(seed, stake, 5.0))
        self.assertIsNone(restored.update(seed, stake, 6.0))
        self.assertEqual(restored.max_replay_count_ever, 8)
        self.assertEqual(restored.replay_counts[(seed, stake)], 8)
        # Full state roundtrip retains the permanent eviction block.
        restored2 = PrioritizedLevelReplayBuffer.from_state_dict(
            restored.state_dict()
        )
        self.assertIsNone(restored2.update(seed, stake, 7.0))
        self.assertIn((seed, stake), restored2.evicted_keys)

    def test_manager_inflight_completion_after_capacity_eviction_cannot_exceed_cap(
        self,
    ) -> None:
        mgr = PLRBatchManager(
            PrioritizedLevelReplayBuffer(
                capacity=1,
                ready_size=1,
                temperature=1.0,
                staleness_coef=0.0,
            ),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(6, 1.0)],
            replay_prob=1.0,
            seed=3,
            stratified=False,
            max_replays=8,
            score_mode="pvl",
        )
        target = f"{V25B_SEED_PREFIX}inflight_mgr"
        other = f"{V25B_SEED_PREFIX}other_mgr"
        mgr.buffer.update(target, 6, 0.5)
        # Draw 3 replay tasks (representing in-flight episodes).
        for _ in range(3):
            task = mgr._draw_task()
            self.assertTrue(task.is_replay)
            self.assertEqual(task.seed, target)
        # Capacity eviction by another buffered episode completion.
        mgr._update_buffer_for_stake(other, 6, 9.0)
        self.assertNotIn(target, {e.seed for e in mgr.buffer.entries})
        # In-flight completion arrives through the manager update path.
        mgr._update_buffer_for_stake(target, 6, 1.0)
        entry = next(e for e in mgr.buffer.entries if e.seed == target)
        self.assertEqual(entry.replay_count, 3)
        # Continue drawing replay tasks until the cap blocks re-entry.
        replay_draws = 0
        for _ in range(50):
            task = mgr._draw_task()
            if task.is_replay and task.seed == target:
                replay_draws += 1
        self.assertEqual(replay_draws, 5)
        self.assertLessEqual(mgr.max_replays_observed, 8)
        self.assertEqual(mgr.max_replays_observed, 8)
        self.assertIn((target, 6), mgr.buffer.evicted_keys)

    def test_pvl_exact_score_is_mean_of_positive_gae(self) -> None:
        mgr = PLRBatchManager(
            PrioritizedLevelReplayBuffer(capacity=16, ready_size=64),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(8, 1.0)],
            replay_prob=0.30,
            seed=2,
            score_mode="pvl",
        )
        mgr.initialize_envs(1)
        task = mgr.active_tasks[0]
        self.assertIsNotNone(task)
        assert task is not None
        mgr.begin_cycle()
        mgr.consume_advantages(
            np.array([1.0, -2.0, 4.0], dtype=np.float32),
            np.array([task.episode_id] * 3, dtype=np.int64),
            [],
        )
        mgr.consume_advantages(
            np.array([], dtype=np.float32),
            np.array([], dtype=np.int64),
            [(0, task.episode_id, task)],
        )
        self.assertEqual(len(mgr.buffer), 1)
        self.assertAlmostEqual(mgr.buffer.entries[0].score, (1.0 + 0.0 + 4.0) / 3.0)
        # Negative-only GAE episode has PVL score exactly 0.
        mgr2 = PLRBatchManager(
            PrioritizedLevelReplayBuffer(capacity=16, ready_size=64),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(8, 1.0)],
            replay_prob=0.30,
            seed=2,
            score_mode="pvl",
        )
        mgr2.initialize_envs(1)
        t2 = mgr2.active_tasks[0]
        assert t2 is not None
        mgr2.begin_cycle()
        mgr2.consume_advantages(
            np.array([-1.0, -2.0], dtype=np.float32),
            np.array([t2.episode_id] * 2, dtype=np.int64),
            [(0, t2.episode_id, t2)],
        )
        self.assertAlmostEqual(mgr2.buffer.entries[0].score, 0.0)
        # Legacy abs_gae remains mean(|GAE|).
        mgr3 = PLRBatchManager(
            PrioritizedLevelReplayBuffer(capacity=16, ready_size=64),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(8, 1.0)],
            replay_prob=0.30,
            seed=2,
            score_mode="abs_gae",
        )
        mgr3.initialize_envs(1)
        t3 = mgr3.active_tasks[0]
        assert t3 is not None
        mgr3.begin_cycle()
        mgr3.consume_advantages(
            np.array([1.0, -2.0, 4.0], dtype=np.float32),
            np.array([t3.episode_id] * 3, dtype=np.int64),
            [(0, t3.episode_id, t3)],
        )
        self.assertAlmostEqual(mgr3.buffer.entries[0].score, 7.0 / 3.0)

    def test_checkpoint_roundtrip_preserves_stratified_buffers_replay_counts_and_evicted(
        self,
    ) -> None:
        stake_mix = [(5, 0.15), (6, 0.25), (7, 0.30), (8, 0.30)]
        template = PrioritizedLevelReplayBuffer(
            capacity=8, ready_size=8, temperature=1.0, staleness_coef=0.30
        )
        mgr = PLRBatchManager(
            template,
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=stake_mix,
            replay_prob=0.30,
            seed=11,
            stratified=True,
            capacity=8,
            warmup_seeds=8,
            max_replays=2,
            score_mode="pvl",
        )
        assert mgr.buffers is not None
        rng = random.Random(5)
        for stake, buf in mgr.buffers.items():
            self.assertEqual(buf.capacity, 2)
            self.assertEqual(buf.ready_size, 2)
            buf.update(f"{V25B_SEED_PREFIX}{stake}_a", stake, float(stake))
            buf.update(f"{V25B_SEED_PREFIX}{stake}_b", stake, float(stake) + 0.5)
        # Stake 5 hits max_replays=2 and is evicted; other stakes keep replay_count=1.
        mgr.buffers[5].sample_replay(rng)
        mgr.buffers[5].sample_replay(rng)
        for stake in (6, 7, 8):
            mgr.buffers[stake].sample_replay(rng)
        mgr.next_seed_counter = 42
        mgr.unique_seeds_seen = 42
        mgr.total_episodes_new = 5
        mgr.total_episodes_replay = 3
        state = mgr.state_dict()
        self.assertIn("buffers", state)
        restored = PLRBatchManager(
            PrioritizedLevelReplayBuffer(
                capacity=8, ready_size=8, temperature=1.0, staleness_coef=0.30
            ),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=stake_mix,
            replay_prob=0.30,
            seed=999,
            stratified=True,
            capacity=8,
            warmup_seeds=8,
            max_replays=2,
            score_mode="pvl",
        )
        restored.load_state_dict(state)
        assert restored.buffers is not None
        for stake in (5, 6, 7, 8):
            a = mgr.buffers[stake]
            b = restored.buffers[stake]
            self.assertEqual(
                [e.as_dict() for e in b.entries],
                [e.as_dict() for e in a.entries],
            )
            self.assertEqual(
                [e.replay_count for e in b.entries],
                [e.replay_count for e in a.entries],
            )
            self.assertEqual(b.clock, a.clock)
            self.assertEqual(b.max_replay_count_ever, a.max_replay_count_ever)
            self.assertEqual(b.max_replays, a.max_replays)
            self.assertEqual(b.evicted, a.evicted)
        self.assertTrue(restored.buffers[5].evicted_keys)
        evicted_seed, evicted_stake = next(iter(restored.buffers[5].evicted_keys))
        self.assertEqual(evicted_stake, 5)
        self.assertIsNone(
            restored.buffers[5].update(evicted_seed, 5, 9.0)
        )
        self.assertEqual(restored.next_seed_counter, 42)
        self.assertEqual(restored.total_episodes_new, 5)
        self.assertEqual(restored.total_episodes_replay, 3)
        self.assertEqual(restored.max_replays_observed, 2)
        # Restored manager continues fresh seeds from the preserved counter.
        task = restored._draw_task()
        self.assertFalse(task.is_replay)
        self.assertEqual(task.seed, f"{V25B_SEED_PREFIX}42")

    def test_eval_and_sealed_prefix_guard_intact_for_v25b_and_stratified(self) -> None:
        seed = validate_training_seed(V25B_SEED_PREFIX + "0")
        self.assertEqual(seed, V25B_SEED_PREFIX + "0")
        for bad in (
            "GOLD_BENCH_0",
            "STAKE_DIAG_0",
            "DIAG_PROBE_W_0",
            "GOLD_HOLDOUT1_0",
            "SEALED_HOLDOUT2_0",
            V25B_SEED_PREFIX,
        ):
            with self.assertRaises(ValueError):
                validate_training_seed(bad, V25B_SEED_PREFIX)
        mgr = PLRBatchManager(
            PrioritizedLevelReplayBuffer(
                capacity=8, ready_size=4, temperature=1.0, allowed_prefix=V25B_SEED_PREFIX
            ),
            seed_prefix=V25B_SEED_PREFIX,
            stake_mixture=[(5, 0.15), (6, 0.25), (7, 0.30), (8, 0.30)],
            stratified=True,
            capacity=8,
            warmup_seeds=4,
            max_replays=8,
        )
        assert mgr.buffers is not None
        for stake, buf in mgr.buffers.items():
            for bad in ("GOLD_BENCH_0", "STAKE_DIAG_1", "SEALED_HOLDOUT2_4"):
                with self.assertRaises(ValueError):
                    buf.update(bad, stake, 1.0)
        # Tampered restored stratified buffer with an eval seed is rejected.
        state = mgr.state_dict()
        tampered = {
            **state,
            "buffers": {
                **state["buffers"],
                "5": {
                    **state["buffers"]["5"],
                    "entries": [
                        {
                            "seed": "GOLD_BENCH_0",
                            "stake": 5,
                            "score": 1.0,
                            "last_seen": 1,
                            "episodes_played": 1,
                            "replay_count": 0,
                        }
                    ],
                },
            },
        }
        with self.assertRaises(ValueError):
            mgr.load_state_dict(tampered)
        with self.assertRaises(ValueError):
            PLRBatchManager(
                PrioritizedLevelReplayBuffer(),
                seed_prefix="GOLD_BENCH_",
                stake_mixture=[(8, 1.0)],
                stratified=True,
            )


if __name__ == "__main__":
    unittest.main()
