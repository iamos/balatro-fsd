"""Unit tests for the dedicated UNSEEN seed namespace and window registry."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from balatro_fsd import cli_presets
from balatro_fsd.review import seed_registry as sr


class TestUnseenSeedParsing(unittest.TestCase):
    def test_canonical_constants_and_official_window(self) -> None:
        self.assertEqual(sr.UNSEEN_PREFIX, "UNSEEN_")
        self.assertEqual(sr.UNSEEN_OFFICIAL_START, 20000)
        self.assertEqual(sr.UNSEEN_OFFICIAL_NUM_SEEDS, 500)
        self.assertEqual(sr.UNSEEN_OFFICIAL_END, 20499)
        self.assertEqual(sr.UNSEEN_PROMOTION_MIN_GAMES, 500)
        self.assertEqual(sr.HISTORICAL_UNSEEN_START, 16000)
        self.assertEqual(sr.HISTORICAL_UNSEEN_END, 16499)

        for idx in (0, 1, 20000, 20499):
            seed = sr.format_unseen_seed(idx)
            self.assertEqual(seed, f"UNSEEN_{idx}")
            self.assertEqual(sr.parse_unseen_seed(seed), idx)
            self.assertEqual(sr.validate_unseen_seed(seed), seed)

        seeds = sr.unseen_seeds(20000, 500)
        self.assertEqual(len(seeds), 500)
        self.assertEqual(seeds[0], "UNSEEN_20000")
        self.assertEqual(seeds[-1], "UNSEEN_20499")
        self.assertEqual(
            sorted(set(seeds)), sorted(seeds), "unseen seeds must be unique"
        )

    def test_strict_rejections(self) -> None:
        for bad in (
            "",
            "UNSEEN_",
            "UNSEEN_00",
            "UNSEEN_01",
            "UNSEEN_-1",
            "UNSEEN_1.0",
            "UNSEEN_abc",
            "unseen_20000",
            "EXIT_TRAIN_20000",
            "GOLD_BENCH_0",
            "WHITE_BENCH_0",
            "SEALED_HOLDOUT2_0",
            "GOLD_HOLDOUT1_0",
            "UNSEEN_SEALED_HOLDOUT_0",
            "UNSEEN_GOLD_BENCH_0",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sr.parse_unseen_seed(bad)
        with self.assertRaises(ValueError):
            sr.parse_unseen_seed(123)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            sr.validate_unseen_seed("UNSEEN_20500", max_index=20499)
        with self.assertRaises(ValueError):
            sr.validate_unseen_seed("UNSEEN_0", check_registry=True)
        self.assertEqual(
            sr.validate_unseen_seed("UNSEEN_20000", check_registry=True),
            "UNSEEN_20000",
        )
        with self.assertRaises(ValueError):
            sr.validate_unseen_seed_ids(["UNSEEN_20000", "GOLD_BENCH_0"])
        sr.validate_unseen_seed_ids(["UNSEEN_20000", "UNSEEN_20001"])

    def test_invalid_ranges(self) -> None:
        for kwargs in (
            {"seeds_start": -1, "num_seeds": 10},
            {"seeds_start": 0, "num_seeds": 0},
            {"seeds_start": 0, "num_seeds": -5},
            {"seeds_start": True, "num_seeds": 10},
            {"seeds_start": 0, "num_seeds": 10.5},
            {"seeds_start": sr.UNSEEN_INDEX_CEILING, "num_seeds": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sr.unseen_seeds(**kwargs)


class TestUnseenWindowRegistry(unittest.TestCase):
    def test_default_registry_contains_protected_and_historical_windows(self) -> None:
        reg = sr.default_registry()
        self.assertIsInstance(reg, sr.SeedWindowRegistry)
        historical = sr.lookup_seed_window(sr.HISTORICAL_UNSEEN_WINDOW_NAME)
        self.assertIsNotNone(historical)
        assert historical is not None
        self.assertEqual(historical["seed_prefix"], "EXIT_TRAIN_")
        self.assertEqual(historical["start"], 16000)
        self.assertEqual(historical["end"], 16499)
        self.assertEqual(historical["status"], "retired")

        official = sr.lookup_seed_window(sr.UNSEEN_OFFICIAL_WINDOW_NAME)
        self.assertIsNotNone(official)
        assert official is not None
        self.assertEqual(official["seed_prefix"], "UNSEEN_")
        self.assertEqual(official["start"], sr.UNSEEN_OFFICIAL_START)
        self.assertEqual(official["end"], sr.UNSEEN_OFFICIAL_END)
        self.assertEqual(official["status"], "reserved")

        for name, prefix, start, end in (
            ("v39c_exit_train", "EXIT_TRAIN_", 18000, 19999),
            ("v39a_exit_train", "EXIT_TRAIN_", 6000, 7999),
            ("gold_bench_500", "GOLD_BENCH_", 0, 499),
            ("white_bench_100", "WHITE_BENCH_", 0, 99),
            ("gold_holdout1", "GOLD_HOLDOUT1_", 0, 999),
            ("sealed_holdout2", "SEALED_HOLDOUT2_", 0, 999),
        ):
            entry = sr.lookup_seed_window(name)
            self.assertIsNotNone(entry, name)
            assert entry is not None
            self.assertEqual(entry["seed_prefix"], prefix, name)
            self.assertEqual((entry["start"], entry["end"]), (start, end), name)

        # Registry mirrors the v39c reserved EXIT_TRAIN windows.
        exit_entries = {
            (e["start"], e["end"])
            for e in sr.list_seed_windows(seed_prefix="EXIT_TRAIN_")
        }
        for window in cli_presets.V39C_RESERVED_SEED_WINDOWS:
            self.assertIn((int(window["start"]), int(window["end"])), exit_entries)

    def test_lookup_and_find_window_for_seed(self) -> None:
        self.assertEqual(
            sr.find_window_for_seed("UNSEEN_20000")["name"],
            sr.UNSEEN_OFFICIAL_WINDOW_NAME,
        )
        self.assertEqual(
            sr.find_window_for_seed("EXIT_TRAIN_16000")["name"],
            sr.HISTORICAL_UNSEEN_WINDOW_NAME,
        )
        self.assertIsNone(sr.find_window_for_seed("UNKNOWN_PREFIX_1"))

    def test_validate_window_rejects_cross_namespace_overlap_and_reuse(self) -> None:
        reg = sr.new_registry()
        self.assertEqual(
            reg.validate_unseen_window(
                sr.UNSEEN_OFFICIAL_START, sr.UNSEEN_OFFICIAL_NUM_SEEDS
            ),
            (sr.UNSEEN_OFFICIAL_START, sr.UNSEEN_OFFICIAL_NUM_SEEDS),
        )
        # Sub-window of the reserved official window is allowed.
        self.assertEqual(
            reg.validate_unseen_window(sr.UNSEEN_OFFICIAL_START, 2),
            (sr.UNSEEN_OFFICIAL_START, 2),
        )
        for start, count, needle in (
            (0, 500, "overlaps"),
            (18000, 500, "overlaps"),
            (16000, 500, "overlaps"),
            (sr.UNSEEN_OFFICIAL_START, sr.UNSEEN_OFFICIAL_NUM_SEEDS + 1, "overlaps"),
            (sr.UNSEEN_OFFICIAL_START, 0, "num_seeds"),
        ):
            with self.subTest(start=start, count=count):
                with self.assertRaises(ValueError) as ctx:
                    reg.validate_unseen_window(start, count)
                self.assertIn(needle, str(ctx.exception))

        with self.assertRaisesRegex(ValueError, "not registered"):
            reg.validate_unseen_window(20500, 500, require_registered=True)

    def test_reserve_lookup_mark_used_and_next_window(self) -> None:
        reg = sr.new_registry()
        self.assertEqual(sr.next_unseen_window(500, registry=reg), (20500, 500))
        reserved = sr.reserve_unseen_window(
            "v40_unseen_500", 20500, 500, reason="test window", registry=reg
        )
        self.assertEqual(reserved["start"], 20500)
        self.assertEqual(reserved["end"], 20999)
        self.assertEqual(reserved["status"], "reserved")
        self.assertEqual(sr.lookup_seed_window("v40_unseen_500", registry=reg), reserved)
        self.assertEqual(
            reg.validate_unseen_window(20500, 500, require_registered=True),
            (20500, 500),
        )
        self.assertEqual(sr.next_unseen_window(500, registry=reg), (21000, 500))

        for name, start, count in (
            ("v40_unseen_500", 21000, 500),  # duplicate name
            ("overlap", 20800, 500),  # overlaps 20500..20999
            ("protected_overlap", 18000, 500),  # overlaps EXIT_TRAIN v39c
        ):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    sr.reserve_unseen_window(name, start, count, registry=reg)

        with self.assertRaisesRegex(ValueError, "only UNSEEN_"):
            reg.reserve(
                "wrong_namespace",
                21000,
                500,
                seed_prefix="EXIT_TRAIN_",
            )

        used = sr.mark_seed_window_used("v40_unseen_500", registry=reg)
        self.assertEqual(used["status"], "used")
        with self.assertRaisesRegex(ValueError, "overlaps/reuses used window"):
            reg.validate_unseen_window(20500, 500)
        self.assertEqual(
            reg.validate_unseen_window(20500, 500, allow_used=True),
            (20500, 500),
        )

    def test_promotion_and_eval_validation_migration(self) -> None:
        self.assertEqual(
            sr.validate_promotion_seed_window(
                "UNSEEN_",
                sr.UNSEEN_OFFICIAL_START,
                sr.UNSEEN_OFFICIAL_NUM_SEEDS,
            ),
            (sr.UNSEEN_OFFICIAL_START, sr.UNSEEN_OFFICIAL_NUM_SEEDS),
        )
        sr.validate_eval_seed_window("UNSEEN_", sr.UNSEEN_OFFICIAL_START, 500)

        with self.assertRaises(ValueError):
            sr.validate_eval_seed_window("UNSEEN_", 0, 500)
        # Strict official promotion: only exact registered UNSEEN_ window.
        for prefix, start, count, needle in (
            ("", 20000, 500, "dedicated UNSEEN_"),
            ("TEST_CMP_", 20000, 500, "dedicated UNSEEN_"),
            ("GOLD_BENCH_", 0, 500, "dedicated UNSEEN_"),
            ("EXIT_TRAIN_", 6000, 500, "dedicated UNSEEN_"),
            ("EXIT_TRAIN_", 16000, 500, "retired|Migrate"),
            ("SEALED_HOLDOUT2_", 0, 500, "dedicated UNSEEN_"),
            ("UNSEEN_", 20000, 100, "exactly match"),
            ("UNSEEN_", 20500, 500, "not registered"),
            ("UNSEEN_", 18000, 500, "overlaps"),
            ("UNSEEN_", 0, 500, "overlaps"),
        ):
            with self.subTest(prefix=prefix, start=start, count=count):
                with self.assertRaisesRegex(ValueError, needle):
                    sr.validate_promotion_seed_window(prefix, start, count)
        with self.assertRaisesRegex(ValueError, "exactly match|overlaps"):
            sr.validate_promotion_seed_window("UNSEEN_", 20000, 501)
        # Non-promotion eval paths stay backward compatible.
        sr.validate_eval_seed_window("GOLD_BENCH_", 0, 500)
        sr.validate_eval_seed_window("EXIT_TRAIN_", 16000, 500)
        sr.validate_eval_seed_window("TEST_SMOKE_", 0, 10)

    def test_persistent_registry_state_flow_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state = tmp / "unseen_registry_state.json"
            reg = sr.load_registry_state(state)
            self.assertEqual(
                reg.lookup(sr.UNSEEN_OFFICIAL_WINDOW_NAME)["status"], "reserved"
            )
            self.assertFalse(state.exists())

            reserved = sr.reserve_unseen_window_in_state(
                state,
                "unseen_500_v2",
                20500,
                500,
                reason="next official window",
            )
            self.assertEqual(reserved["status"], "reserved")
            self.assertTrue(state.exists())
            payload = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], sr.SEED_REGISTRY_STATE_SCHEMA)
            self.assertEqual(
                {w["name"] for w in payload["windows"]}, {"unseen_500_v2"}
            )

            reg = sr.load_registry_state(state)
            self.assertEqual(
                reg.lookup(sr.UNSEEN_OFFICIAL_WINDOW_NAME)["status"],
                "reserved",
            )
            self.assertEqual(reg.lookup("unseen_500_v2")["start"], 20500)
            sr.validate_promotion_seed_window(
                "UNSEEN_", 20000, 500, registry=reg
            )
            sr.validate_promotion_seed_window(
                "UNSEEN_", 20500, 500, registry=reg
            )

            updated = sr.record_unseen_window_used_in_state(
                state, seeds_start=20000, num_seeds=500
            )
            self.assertEqual(updated["status"], "used")
            reg2 = sr.load_registry_state(state)
            self.assertEqual(
                reg2.lookup(sr.UNSEEN_OFFICIAL_WINDOW_NAME)["status"], "used"
            )
            self.assertEqual(reg2.lookup("unseen_500_v2")["status"], "reserved")
            saved_names = {
                w["name"]
                for w in json.loads(state.read_text(encoding="utf-8"))["windows"]
            }
            self.assertEqual(
                saved_names,
                {sr.UNSEEN_OFFICIAL_WINDOW_NAME, "unseen_500_v2"},
            )
            with self.assertRaisesRegex(ValueError, "overlaps/reuses used"):
                sr.validate_promotion_seed_window(
                    "UNSEEN_", 20000, 500, registry=reg2
                )
            sr.validate_promotion_seed_window(
                "UNSEEN_", 20500, 500, registry=reg2
            )
            updated2 = sr.record_unseen_window_used_in_state(
                state, seeds_start=20500, num_seeds=500
            )
            self.assertEqual(updated2["status"], "used")

            before = state.read_bytes()
            with self.assertRaisesRegex(ValueError, "status=used"):
                sr.record_unseen_window_used_in_state(
                    state, seeds_start=20500, num_seeds=500
                )
            self.assertEqual(state.read_bytes(), before)

            # Defaults are never mutated by loading/recording persisted state.
            self.assertEqual(
                sr.lookup_seed_window(sr.UNSEEN_OFFICIAL_WINDOW_NAME)["status"],
                "reserved",
            )
            self.assertIsNone(sr.lookup_seed_window("unseen_500_v2"))

            # Invalid state files fail fast and are never overwritten.
            invalid_cases = (
                ("{bad", "invalid JSON"),
                (
                    json.dumps({"schema": "wrong", "windows": []}),
                    "unsupported schema",
                ),
                (
                    json.dumps(
                        {
                            "schema": sr.SEED_REGISTRY_STATE_SCHEMA,
                            "windows": [
                                {
                                    "name": sr.UNSEEN_OFFICIAL_WINDOW_NAME,
                                    "seed_prefix": "UNSEEN_",
                                    "start": 20500,
                                    "end": 20999,
                                    "status": "reserved",
                                }
                            ],
                        }
                    ),
                    "conflicts with registered range",
                ),
                (
                    json.dumps(
                        {
                            "schema": sr.SEED_REGISTRY_STATE_SCHEMA,
                            "windows": [
                                {
                                    "name": "overlap_official",
                                    "seed_prefix": "UNSEEN_",
                                    "start": 20000,
                                    "end": 20499,
                                    "status": "reserved",
                                }
                            ],
                        }
                    ),
                    "overlaps registered window",
                ),
            )
            for idx, (content, needle) in enumerate(invalid_cases):
                bad = tmp / f"bad_state_{idx}.json"
                bad.write_text(content, encoding="utf-8")
                with self.subTest(idx=idx):
                    with self.assertRaisesRegex(ValueError, needle):
                        sr.load_registry_state(bad)
                    with self.assertRaises(ValueError):
                        sr.record_unseen_window_used_in_state(
                            bad, seeds_start=20000, num_seeds=500
                        )
                    self.assertEqual(bad.read_text(encoding="utf-8"), content)

    def test_review_package_exports(self) -> None:
        import balatro_fsd.review as review

        for name in (
            "UNSEEN_PREFIX",
            "UNSEEN_OFFICIAL_START",
            "UNSEEN_OFFICIAL_NUM_SEEDS",
            "UNSEEN_PROMOTION_MIN_GAMES",
            "SeedWindowRegistry",
            "parse_unseen_seed",
            "format_unseen_seed",
            "unseen_seeds",
            "validate_unseen_window",
            "reserve_unseen_window",
            "lookup_seed_window",
            "find_window_for_seed",
            "list_seed_windows",
            "load_registry_state",
            "save_registry_state",
            "reserve_unseen_window_in_state",
            "record_unseen_window_used_in_state",
            "SEED_REGISTRY_STATE_SCHEMA",
            "validate_eval_seed_window",
            "validate_promotion_seed_window",
        ):
            self.assertTrue(hasattr(review, name), name)


if __name__ == "__main__":
    unittest.main()
