"""Unit tests for the fixed-capacity closed-loop pool and batched replay path."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import (
    ReviewConfig,
    _allocate_pool_action_buffers,
    _allocate_pool_obs_buffers,
    _pool_obs_args,
    load_exit_dataset,
    run_postgame_review,
)

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None


def _make_checkpoint(path: Path) -> Path:
    from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

    ckpt = _make_tiny_checkpoint(path)
    if torch is not None:
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        for key, value in list(payload["state_dict"].items()):
            if "p_win_calib_head" in key and key.endswith("bias"):
                payload["state_dict"][key] = torch.ones_like(value) * 1.0
        torch.save(payload, ckpt)
    return ckpt


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestClosedLoopPoolNative(unittest.TestCase):
    def _arena_with_task(self):
        from balatro_fsd._native import NativeEvalArena

        arena = NativeEvalArena(
            n_games=2,
            seed_prefix="EXIT_TRAIN_",
            seed_offset=0,
            stake=8,
            n_slots=2,
            n_threads=1,
            max_steps=100,
            num_macro_actions=36,
            stop_on_win=True,
            optimize_order=False,
            obs_version="v9_all_deck",
            deck="b_red",
            hard_seeds=["EXIT_TRAIN_7", "EXIT_TRAIN_13"],
        )
        pm = np.zeros((2,), dtype=np.uint32)
        em = np.zeros((2, 17), dtype=np.uint64)
        ca = np.zeros((2, 9), dtype=np.uint8)
        cmin = np.zeros((2, 9), dtype=np.uint8)
        cmax = np.zeros((2, 9), dtype=np.uint8)
        call = np.zeros((2, 9), dtype=np.uint32)
        cfor = np.zeros((2, 9), dtype=np.uint32)
        arena.write_pointer_mask_batch_into(pm, em, ca, cmin, cmax, call, cfor)
        return arena, pm

    def test_hard_seed_arena_replays_exact_subset(self) -> None:
        arena, _pm = self._arena_with_task()
        self.assertEqual(
            sorted(arena.active_seeds()), ["EXIT_TRAIN_13", "EXIT_TRAIN_7"]
        )

    def test_pool_free_rows_dummy_mask_and_stale_action_guard(self) -> None:
        from balatro_fsd._native import NativeClosedLoopPool

        arena, pm = self._arena_with_task()
        bits = int(pm[0])
        at = next(t for t in range(17) if bits & (1 << t))
        task = arena.create_closed_loop_task(
            0,
            "combat",
            np.asarray([at], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            2,
            4,
            32,
            60000.0,
            7,
            0,
            0,
        )
        pool = NativeClosedLoopPool(4, "v9_all_deck", 1, 1999)
        self.assertEqual(pool.enqueue_task(task), 0)
        obs = _allocate_pool_obs_buffers(4, "v9_all_deck")
        report = pool.initial_fill(*_pool_obs_args(obs))
        self.assertEqual(int(report.active_slots), 2)
        self.assertEqual(obs["slot_state"].tolist()[:2] != [0, 0], True)
        free_rows = np.flatnonzero(obs["slot_state"] == 0)
        self.assertEqual(free_rows.size, 2)
        # Every FREE row must carry the dummy legal action-type 0 bit.
        self.assertTrue(np.all(obs["at_mask"][free_rows, 0] == 1))
        # Forged/stale generation must not advance RUNNING worlds.
        actions = _allocate_pool_action_buffers(4)
        p_win = np.zeros((4,), dtype=np.float32)
        step = pool.step_and_refill(
            *_pool_obs_args(obs),
            actions["action_types"],
            actions["entity_slots"],
            actions["card_masks"],
            actions["target_masks"],
            actions["action_gen"],
            p_win,
        )
        self.assertEqual(int(step.stale_actions), 2)
        self.assertEqual(int(step.active_slots), 2)
        self.assertEqual(list(pool.active_slot_states()).count(1), 2)

    def test_pool_seed_max_index_u32_and_guard_counter_exposed(self) -> None:
        from balatro_fsd._native import NativeClosedLoopPool

        arena, pm = self._arena_with_task()
        bits = int(pm[0])
        at = next(t for t in range(17) if bits & (1 << t))
        good = arena.create_closed_loop_task(
            0,
            "combat",
            np.asarray([at], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            1,
            4,
            32,
            60000.0,
            9000,
            0,
            0,
        )
        pool = NativeClosedLoopPool(2, "v9_all_deck", 1, 9999)
        self.assertEqual(pool.enqueue_task(good), 0)
        obs = _allocate_pool_obs_buffers(2, "v9_all_deck")
        report = pool.initial_fill(*_pool_obs_args(obs))
        self.assertEqual(int(report.guard_overrides), 0)
        self.assertEqual(int(report.active_slots), 1)

        bad = arena.create_closed_loop_task(
            0,
            "combat",
            np.asarray([at], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            1,
            4,
            32,
            60000.0,
            2000,
            0,
            0,
        )
        default_pool = NativeClosedLoopPool(2, "v9_all_deck", 1, 1999)
        with self.assertRaises(ValueError):
            default_pool.enqueue_task(bad)

    def test_pool_rejects_bad_shape_noncontiguous_and_bad_seed(self) -> None:
        from balatro_fsd._native import NativeClosedLoopPool

        arena, pm = self._arena_with_task()
        bits = int(pm[0])
        at = next(t for t in range(17) if bits & (1 << t))
        pool = NativeClosedLoopPool(2, "v9_all_deck", 1, 1999)

        obs = _allocate_pool_obs_buffers(2, "v9_all_deck")
        obs_bad = dict(obs)
        obs_bad["global"] = np.zeros((2, 999), dtype=np.float32)
        with self.assertRaises(ValueError):
            pool.initial_fill(*_pool_obs_args(obs_bad))

        obs_noncontig = dict(obs)
        obs_noncontig["global"] = np.zeros((2, 400), dtype=np.float32)[:, :211]
        with self.assertRaises(ValueError):
            pool.initial_fill(*_pool_obs_args(obs_noncontig))

        bad_task = arena.create_closed_loop_task(
            0,
            "combat",
            np.asarray([at], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            1,
            4,
            32,
            60000.0,
            2000,
            0,
            0,
        )
        with self.assertRaises(ValueError):
            pool.enqueue_task(bad_task)
        # A task object is single-use.
        good_task = arena.create_closed_loop_task(
            0,
            "combat",
            np.asarray([at], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            1,
            4,
            32,
            60000.0,
            0,
            0,
            0,
        )
        pool.enqueue_task(good_task)
        with self.assertRaises(ValueError):
            pool.enqueue_task(good_task)

    def test_pool_engine_matches_legacy_and_replay_chunking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            base = dict(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
            )
            legacy = run_postgame_review(
                config=ReviewConfig(**base, rollout_engine="legacy"),
                checkpoint=ckpt,
                out_dataset=tmp / "legacy.jsonl",
                out_report=tmp / "legacy.json",
            )
            pooled = run_postgame_review(
                config=ReviewConfig(
                    **base,
                    rollout_engine="pool",
                    replay_slots=4,
                    pool_slots=8,
                    rayon_threads=2,
                ),
                checkpoint=ckpt,
                out_dataset=tmp / "pooled.jsonl",
                out_report=tmp / "pooled.json",
            )
            pooled_chunk1 = run_postgame_review(
                config=ReviewConfig(
                    **base,
                    rollout_engine="pool",
                    replay_slots=1,
                    pool_slots=8,
                    rayon_threads=2,
                ),
                checkpoint=ckpt,
                out_dataset=tmp / "pooled1.jsonl",
                out_report=tmp / "pooled1.json",
            )
            self.assertGreater(int(legacy["inflections"]["total"]), 0)
            for key in ("episodes", "inflections", "reviews"):
                self.assertEqual(legacy[key], pooled[key], f"legacy vs pool {key}")
                self.assertEqual(
                    legacy[key], pooled_chunk1[key], f"legacy vs pool chunk1 {key}"
                )
            self.assertEqual(
                legacy["config"]["rollout_engine"], "legacy"
            )
            self.assertEqual(pooled["config"]["rollout_engine"], "pool")
            self.assertEqual(int(pooled["config"]["pool_slots"]), 8)
            legacy_ds = load_exit_dataset(tmp / "legacy.jsonl")
            pooled_ds = load_exit_dataset(tmp / "pooled.jsonl")
            self.assertEqual(legacy_ds["records"], pooled_ds["records"])
            for key in legacy_ds["arrays"]:
                if key == "schema":
                    continue
                np.testing.assert_array_equal(
                    np.asarray(legacy_ds["arrays"][key]),
                    np.asarray(pooled_ds["arrays"][key]),
                )

    def test_pool_adaptive_explicit_posthoc_and_drop_filters_dataset(self) -> None:
        import warnings

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            base = dict(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
                rollout_engine="pool",
                replay_slots=4,
                pool_slots=8,
                rayon_threads=2,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                adaptive = run_postgame_review(
                    config=ReviewConfig(
                        **base,
                        adaptive_rollout_z=3.0,
                        adaptive_min_rollouts=2,
                    ),
                    checkpoint=ckpt,
                    out_dataset=tmp / "adaptive.jsonl",
                    out_report=tmp / "adaptive.json",
                )
            self.assertTrue(
                any(
                    issubclass(w.category, RuntimeWarning)
                    and "post-hoc prefix selection" in str(w.message)
                    for w in caught
                )
            )
            adaptive_stats = adaptive.get("adaptive_rollout") or {}
            self.assertEqual(adaptive_stats.get("backend"), "pool")
            self.assertFalse(bool(adaptive_stats.get("actual_early_stop")))
            self.assertIn("post-hoc", str(adaptive_stats.get("note", "")))
            self.assertEqual(
                adaptive.get("config", {}).get("pwin_floor_eps"), 0.05
            )

            # Default floor does not over-drop 0/4; high floor forces the drop
            # branch and verifies pool reviews flow through write_exit_dataset.
            keep = run_postgame_review(
                config=ReviewConfig(
                    **base,
                    drop_unsolvable_exit_rows=True,
                    pwin_floor_eps=0.05,
                    save_all_candidates=True,
                ),
                checkpoint=ckpt,
                out_dataset=tmp / "keep.jsonl",
                out_report=tmp / "keep.json",
            )
            self.assertGreater(int(keep["unsolvable_exit_drop"]["analyzed_rows"]), 0)
            self.assertEqual(
                int(keep["unsolvable_exit_drop"]["dropped_unsolvable_rows"]), 0
            )
            dropped = run_postgame_review(
                config=ReviewConfig(
                    **base,
                    drop_unsolvable_exit_rows=True,
                    pwin_floor_eps=0.75,
                    save_all_candidates=True,
                ),
                checkpoint=ckpt,
                out_dataset=tmp / "drop.jsonl",
                out_report=tmp / "drop.json",
            )
            drop_stats = dropped["unsolvable_exit_drop"]
            self.assertGreater(int(drop_stats["analyzed_rows"]), 0)
            self.assertEqual(
                int(drop_stats["dropped_unsolvable_rows"]),
                int(drop_stats["analyzed_rows"]),
            )
            self.assertEqual(int(drop_stats["kept_rows"]), 0)
            self.assertEqual(
                dropped["exit_distillation_contract"]["records"], 0
            )
            self.assertEqual(
                dropped["exit_distillation_contract"]["unsolvable_dropped"],
                int(drop_stats["analyzed_rows"]),
            )
            ds = load_exit_dataset(tmp / "drop.jsonl")
            self.assertEqual(len(ds["records"]), 0)

    def test_rayon_threads_1_4_8_have_exact_same_schedule_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            base = dict(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
                rollout_engine="pool",
                replay_slots=4,
                pool_slots=8,
            )
            reports = []
            for rayon_threads in (1, 4, 8):
                report = run_postgame_review(
                    config=ReviewConfig(**base, rayon_threads=rayon_threads),
                    checkpoint=ckpt,
                    out_dataset=tmp / f"pool_r{rayon_threads}.jsonl",
                    out_report=tmp / f"pool_r{rayon_threads}.json",
                )
                reports.append(report)
            baseline = reports[0]
            self.assertGreater(int(baseline["inflections"]["total"]), 0)
            for report in reports[1:]:
                for key in ("episodes", "inflections", "reviews"):
                    self.assertEqual(baseline[key], report[key], key)
                arrays_a = load_exit_dataset(
                    tmp / "pool_r1.jsonl"
                )["arrays"]
                arrays_b = load_exit_dataset(
                    tmp / f"pool_r{report['config']['rayon_threads']}.jsonl"
                )["arrays"]
                for key in arrays_a:
                    if key == "schema":
                        continue
                    np.testing.assert_array_equal(
                        np.asarray(arrays_a[key]), np.asarray(arrays_b[key])
                    )

    def test_pooled_replay_repeated_runs_memory_plateau(self) -> None:
        import gc
        import tracemalloc

        from balatro_fsd.review.postgame_review import (
            _replay_lost_seeds_pooled,
            _run_seed_outcomes,
            load_review_model,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            cfg = ReviewConfig(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
                rollout_engine="pool",
                replay_slots=4,
                pool_slots=8,
                rayon_threads=4,
            )
            cfg.validate()
            model, _, obs_version, physics_skip, physics_skip_dim = load_review_model(
                ckpt, use_ema=False, device="cpu"
            )
            model.eval()
            outcomes = _run_seed_outcomes(
                model=model,
                cfg=cfg,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                device=torch.device("cpu"),
            )
            lost = [row for row in outcomes if not bool(row.get("won", False))]
            self.assertGreater(len(lost), 0)
            tracemalloc.start()
            try:
                for _ in range(2):
                    reviews = _replay_lost_seeds_pooled(
                        model=model,
                        cfg=cfg,
                        lost_rows=lost,
                        obs_version=obs_version,
                        physics_skip=physics_skip,
                        physics_skip_dim=physics_skip_dim,
                        device=torch.device("cpu"),
                    )
                    self.assertGreater(len(reviews), 0)
                    del reviews
                gc.collect()
                baseline, _ = tracemalloc.get_traced_memory()
                for _ in range(4):
                    reviews = _replay_lost_seeds_pooled(
                        model=model,
                        cfg=cfg,
                        lost_rows=lost,
                        obs_version=obs_version,
                        physics_skip=physics_skip,
                        physics_skip_dim=physics_skip_dim,
                        device=torch.device("cpu"),
                    )
                    self.assertGreater(len(reviews), 0)
                    del reviews
                gc.collect()
                after, _ = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # Plateau: Python live allocations must not grow linearly with repeated runs.
            self.assertLess(
                after - baseline,
                2 * 1024 * 1024,
                f"python tracemalloc grew by {after - baseline} bytes",
            )

    def test_split_pool_k2_k3_matches_single_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            base = dict(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
                rollout_engine="pool",
                replay_slots=4,
                pool_slots=8,
                rayon_threads=2,
            )
            reports = []
            timings = []
            metrics_list: list[dict[str, float]] = []
            for subpools in (1, 2, 3):
                timing: dict[str, float] = {}
                metrics: dict[str, float] = {}
                report = run_postgame_review(
                    config=ReviewConfig(
                        **base, pool_subpools=subpools
                    ),
                    checkpoint=ckpt,
                    out_dataset=tmp / f"split_{subpools}.jsonl",
                    out_report=tmp / f"split_{subpools}.json",
                    timing_out=timing,
                    metrics_out=metrics,
                )
                reports.append(report)
                timings.append(timing)
                metrics_list.append(metrics)
            self.assertGreater(int(reports[0]["inflections"]["total"]), 0)
            for idx, report in enumerate(reports[1:], start=2):
                for key in ("episodes", "inflections", "reviews"):
                    self.assertEqual(
                        reports[0][key], report[key], f"K={idx} {key}"
                    )
                ds0 = load_exit_dataset(tmp / "split_1.jsonl")["arrays"]
                dsx = load_exit_dataset(tmp / f"split_{idx}.jsonl")["arrays"]
                for key in ds0:
                    if key == "schema":
                        continue
                    np.testing.assert_array_equal(
                        np.asarray(ds0[key]), np.asarray(dsx[key])
                    )
            for timing in timings:
                for key in (
                    "phase1_eval_s",
                    "replay_extract_s",
                    "pool_driver_s",
                    "rust_step_s",
                    "h2d_s",
                    "forward_s",
                    "d2h_s",
                    "decode_s",
                ):
                    self.assertIn(key, timing)
                    self.assertGreaterEqual(float(timing[key]), 0.0)
            self.assertGreater(float(timings[1]["forward_s"]), 0.0)
            self.assertGreater(float(timings[1]["rust_step_s"]), 0.0)
            for subpools, metrics in zip((1, 2, 3), metrics_list, strict=True):
                self.assertEqual(
                    int(metrics["pool_total_capacity"]), 8 * subpools
                )
                self.assertGreater(
                    float(metrics["pool_avg_slot_occupancy_pct"]), 0.0
                )
                self.assertLessEqual(
                    float(metrics["pool_avg_slot_occupancy_pct"]), 100.0
                )
                self.assertLessEqual(
                    int(metrics["pool_peak_active_slots"]), 8 * subpools
                )
                assigned_total = sum(
                    int(metrics.get(f"pool_{idx}_assigned_tasks", 0.0))
                    for idx in range(subpools)
                )
                self.assertEqual(
                    assigned_total, int(reports[subpools - 1]["inflections"]["total"])
                )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestClosedLoopPoolConfig(unittest.TestCase):
    def test_config_validation_and_cli_flags(self) -> None:
        ReviewConfig(rollout_engine="pool", replay_slots=256, pool_slots=4096).validate()
        for bad in (
            dict(rollout_engine="bogus"),
            dict(replay_slots=0),
            dict(replay_slots=257),
            dict(pool_slots=0),
            dict(pool_slots=4097),
            dict(pool_subpools=0),
            dict(pool_subpools=4),
            dict(rayon_threads=0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ReviewConfig(**bad).validate()

        import sys

        repo = Path(__file__).resolve().parents[2]
        if str(repo / "scripts") not in sys.path:
            sys.path.insert(0, str(repo / "scripts"))
        import review_lost_games  # type: ignore[import-not-found]

        parser = review_lost_games.build_parser()
        cfg = review_lost_games.args_to_config(
            parser.parse_args(
                [
                    "--checkpoint",
                    "artifacts/dummy.pt",
                    "--rollout-engine",
                    "pool",
                    "--replay-slots",
                    "64",
                    "--pool-slots",
                    "512",
                    "--pool-subpools",
                    "3",
                    "--cuda-copy-stream",
                    "--rayon-threads",
                    "6",
                    "--n-slots",
                    "128",
                    "--no-pool-finite-check",
                ]
            )
        )
        cfg.validate()
        self.assertEqual(cfg.rollout_engine, "pool")
        self.assertEqual(cfg.replay_slots, 64)
        self.assertEqual(cfg.pool_slots, 512)
        self.assertEqual(cfg.pool_subpools, 3)
        self.assertTrue(cfg.cuda_copy_stream)
        self.assertEqual(cfg.rayon_threads, 6)
        self.assertEqual(cfg.n_slots, 128)
        self.assertFalse(cfg.pool_obs_check_finite)


if __name__ == "__main__":
    unittest.main()
