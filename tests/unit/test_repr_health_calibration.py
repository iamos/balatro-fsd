"""Unit tests for PWIN_CALIB_HIGH flag and game-weighted calibration metrics."""

from __future__ import annotations

import math
import unittest


class TestPwinCalibHighFlag(unittest.TestCase):
    def test_threshold_boundary_presence_and_absence(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            PWIN_CALIB_HIGH_ECE_THRESHOLD,
            compute_eval_diagnostic_flags,
        )

        self.assertAlmostEqual(PWIN_CALIB_HIGH_ECE_THRESHOLD, 0.08)
        # Absent metric -> no flag.
        self.assertEqual(
            compute_eval_diagnostic_flags(games=100, repr_health={}), []
        )
        # At threshold (not exceeding) -> no flag.
        self.assertNotIn(
            "PWIN_CALIB_HIGH",
            compute_eval_diagnostic_flags(
                games=100, repr_health={"val_ece_pwin": 0.08}
            ),
        )
        # Strictly above threshold -> flag.
        self.assertIn(
            "PWIN_CALIB_HIGH",
            compute_eval_diagnostic_flags(
                games=100, repr_health={"val_ece_pwin": 0.0801}
            ),
        )
        # None / non-finite values are ignored defensively.
        for bad in (None, float("nan"), float("inf")):
            self.assertNotIn(
                "PWIN_CALIB_HIGH",
                compute_eval_diagnostic_flags(
                    games=100, repr_health={"val_ece_pwin": bad}
                ),
            )

    def test_preset_flags_preserved_alongside_pwin_flag(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            compute_eval_diagnostic_flags,
        )

        flags = compute_eval_diagnostic_flags(
            games=500,
            repr_health={
                "n_blind": 10,
                "n_shop_pack": 10,
                "final_cls_e90": 8,
                "cls_to_pool_ratio": 0.50,
                "dormant_pct_mean": 0.25,
                "val_ece_pwin": 0.12,
            },
        )
        self.assertEqual(
            flags, ["CLS_COLLAPSE", "DORMANT_HIGH", "PWIN_CALIB_HIGH"]
        )


class TestValueCalibrationMetrics(unittest.TestCase):
    def test_game_weighted_vs_step_weighted_exact_values(self) -> None:
        import numpy as np

        from balatro_fsd.diagnostics.repr_health import ValueCalibrationTracker

        tracker = ValueCalibrationTracker(num_bins=10)
        # Variable-length games: g1 (win) has 2 recorded steps, g2 (loss) 1 step.
        tracker.record_batch(
            ["g1", "g1", "g2"],
            np.asarray([0.9, 0.9, 0.5], dtype=np.float32),
        )
        # A prediction for a seed without an outcome must be ignored.
        tracker.record_batch(["unknown"], np.asarray([0.0], dtype=np.float32))
        outcomes = [
            {"seed": "g1", "won": True},
            {"seed": "g2", "won": False},
        ]
        metrics = tracker.finalize_metrics(outcomes)
        # Step-weighted: bin 9 (2 steps, err 0.1) weight 2/3; bin 5 (1 step,
        # err 0.5) weight 1/3 -> (2/3)*0.1 + (1/3)*0.5 = 0.233333...
        self.assertAlmostEqual(metrics["ece"], 0.2333, places=4)
        # Step-weighted Brier = (2*0.1^2 + 0.5^2) / 3 = 0.09.
        self.assertAlmostEqual(metrics["brier"], 0.09, places=4)
        # Game-weighted: each game has total weight 0.5.
        # ECE_game = 0.5*0.1 + 0.5*0.5 = 0.30.
        self.assertAlmostEqual(metrics["ece_game_weighted"], 0.30, places=4)
        # Brier_game = 0.5*(0.1^2) + 0.5*(0.5^2) = 0.13.
        self.assertAlmostEqual(metrics["brier_game_weighted"], 0.13, places=4)
        # Legacy finalize() still returns the step-weighted ECE only.
        self.assertEqual(tracker.finalize(outcomes), metrics["ece"])

    def test_empty_tracker_returns_none_metrics(self) -> None:
        from balatro_fsd.diagnostics.repr_health import ValueCalibrationTracker

        tracker = ValueCalibrationTracker(num_bins=10)
        metrics = tracker.finalize_metrics([{"seed": "g1", "won": True}])
        self.assertIsNone(metrics["ece"])
        self.assertIsNone(metrics["ece_game_weighted"])
        self.assertIsNone(metrics["brier"])
        self.assertIsNone(metrics["brier_game_weighted"])
        self.assertIsNone(tracker.finalize([{"seed": "g1", "won": True}]))

    def test_backward_compatible_ece_exact_legacy_case(self) -> None:
        import numpy as np

        from balatro_fsd.diagnostics.repr_health import ValueCalibrationTracker

        vct = ValueCalibrationTracker(num_bins=10)
        vct.record_batch(
            ["s1", "s2", "s3"],
            np.array([0.85, 0.85, 0.15], dtype=np.float32),
        )
        ece = vct.finalize(
            [
                {"seed": "s1", "won": True},
                {"seed": "s2", "won": False},
                {"seed": "s3", "won": False},
            ]
        )
        self.assertTrue(math.isfinite(float(ece)))
        self.assertAlmostEqual(float(ece), 0.2833, places=4)


if __name__ == "__main__":
    unittest.main()
