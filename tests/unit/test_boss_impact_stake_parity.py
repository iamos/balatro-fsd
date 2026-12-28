"""Stake-scaled live boss impact target parity tests (Rust `rules.rs` reference)."""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.strategy.combat_physics import (
    _blind_amount,
    _boss_chip_mult,
    _stake_scaling_level,
    _upcoming_boss_target_chips,
    estimate_boss_impact_py,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"

# Independent reference values from `jackdaw_data::blind_amount(scaling, ante)`.
REFERENCE_BLIND_AMOUNT: dict[int, dict[int, float]] = {
    1: {
        1: 300.0,
        2: 800.0,
        3: 2000.0,
        4: 5000.0,
        5: 11000.0,
        6: 20000.0,
        7: 35000.0,
        8: 50000.0,
    },
    2: {
        1: 300.0,
        2: 900.0,
        3: 2600.0,
        4: 8000.0,
        5: 20000.0,
        6: 36000.0,
        7: 60000.0,
        8: 100000.0,
    },
    3: {
        1: 300.0,
        2: 1000.0,
        3: 3200.0,
        4: 9000.0,
        5: 25000.0,
        6: 60000.0,
        7: 110000.0,
        8: 200000.0,
    },
}

REFERENCE_STAKE_SCALING = {
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 2,
    6: 3,
    7: 3,
    8: 3,
}

MAJOR_BOSS_KEYS = ("bl_final_vessel", "bl_wall", "bl_needle")
STANDARD_BOSS_KEYS = ("bl_goad", "bl_hook", "bl_arm", "bl_flint")


def _reference_boss_mult(key: str) -> float:
    if key == "bl_wall":
        return 4.0
    if key == "bl_final_vessel":
        return 6.0
    if key == "bl_needle":
        return 1.0
    return 2.0


def _base_snapshot() -> dict[str, Any]:
    payload = json.loads((FIXTURES / "selecting_hand.json").read_text(encoding="utf-8"))
    return copy.deepcopy(payload["snapshot"])


def _upcoming_snapshot(
    *,
    stake: int,
    ante: int,
    boss_key: str,
    ante_scaling: float | None = 1.0,
) -> dict[str, Any]:
    snap = _base_snapshot()
    snap["blind"] = None
    snap["upcoming_boss_key"] = boss_key
    snap["stake"] = stake
    snap["ante"] = ante
    snap["hands_left"] = 4
    snap["jokers"] = []
    if ante_scaling is None:
        snap.pop("ante_scaling", None)
    else:
        snap["ante_scaling"] = ante_scaling
    return snap


def _expected_target(
    stake: int, ante: int, boss_key: str, ante_scaling: float = 1.0
) -> float:
    scaling = REFERENCE_STAKE_SCALING[stake]
    base = REFERENCE_BLIND_AMOUNT[scaling][ante]
    return base * _reference_boss_mult(boss_key) * ante_scaling


def _expected_hands_ratio(detail: dict[str, float]) -> float:
    if detail["under_boss_score"] <= 0.0:
        return 4.0
    if detail["chips_target"] <= 0.0:
        return 0.0
    raw = (
        detail["chips_target"]
        / detail["under_boss_score"]
        / detail["available_hands"]
    )
    return max(0.0, min(4.0, raw))


class BossImpactStakeParityTest(unittest.TestCase):
    def test_stake_scaling_levels_white_through_gold(self) -> None:
        for stake in range(1, 9):
            self.assertEqual(
                _stake_scaling_level(stake),
                REFERENCE_STAKE_SCALING[stake],
                f"stake {stake} scaling level",
            )
        self.assertEqual(_stake_scaling_level(0), 1)

    def test_blind_amount_matches_rust_canonical_table(self) -> None:
        for scaling, row in REFERENCE_BLIND_AMOUNT.items():
            for ante, expected in row.items():
                self.assertEqual(
                    _blind_amount(scaling, ante),
                    expected,
                    f"blind_amount(scaling={scaling}, ante={ante})",
                )
        # Rust `jackdaw_data::blind_amount` reference edge cases.
        self.assertEqual(_blind_amount(1, 0), 100.0)
        self.assertEqual(_blind_amount(1, 9), 110000.0)
        self.assertTrue(math.isnan(_blind_amount(1, 39)))
        self.assertEqual(_blind_amount(0, 1), _blind_amount(1, 1))
        self.assertEqual(_blind_amount(4, 1), _blind_amount(3, 1))

    def test_boss_chip_mult_matches_rust_canonical(self) -> None:
        for key in BOSS_BLIND_KEYS:
            self.assertEqual(
                _boss_chip_mult(key),
                _reference_boss_mult(key),
                f"boss chip mult for {key}",
            )
        for key in MAJOR_BOSS_KEYS:
            self.assertIn(key, BOSS_BLIND_KEYS)
        for key in STANDARD_BOSS_KEYS:
            self.assertIn(key, BOSS_BLIND_KEYS)

    def test_all_stakes_antes_bosses_and_plasma_targets(self) -> None:
        for stake in range(1, 9):
            for ante in range(1, 9):
                for boss_key in BOSS_BLIND_KEYS:
                    for ante_scaling in (1.0, 2.0):
                        snap = _upcoming_snapshot(
                            stake=stake,
                            ante=ante,
                            boss_key=boss_key,
                            ante_scaling=ante_scaling,
                        )
                        hint, detail = estimate_boss_impact_py(snap)
                        expected = _expected_target(
                            stake, ante, boss_key, ante_scaling
                        )
                        self.assertEqual(
                            detail["chips_target"],
                            expected,
                            "stake/ante/boss/ante_scaling="
                            f"{stake}/{ante}/{boss_key}/{ante_scaling}",
                        )
                        expected_hands = 1.0 if boss_key == "bl_needle" else 4.0
                        self.assertEqual(detail["available_hands"], expected_hands)
                        self.assertEqual(
                            hint["boss_expected_hands_ratio"],
                            _expected_hands_ratio(detail),
                        )
                        if detail["under_boss_score"] > 0.0:
                            expected_score_ratio = max(
                                0.0,
                                min(
                                    2.0,
                                    detail["under_boss_score"]
                                    / detail["unrestricted_score"],
                                ),
                            )
                            self.assertEqual(
                                hint["boss_score_ratio"], expected_score_ratio
                            )

    def test_plasma_ante_scaling_two_doubles_white_and_gold_targets(self) -> None:
        for stake in (1, 3, 6, 8):
            for ante in (1, 4, 8):
                for boss_key in MAJOR_BOSS_KEYS:
                    normal = estimate_boss_impact_py(
                        _upcoming_snapshot(
                            stake=stake,
                            ante=ante,
                            boss_key=boss_key,
                            ante_scaling=1.0,
                        )
                    )[1]["chips_target"]
                    plasma = estimate_boss_impact_py(
                        _upcoming_snapshot(
                            stake=stake,
                            ante=ante,
                            boss_key=boss_key,
                            ante_scaling=2.0,
                        )
                    )[1]["chips_target"]
                    self.assertEqual(plasma, normal * 2.0)
                    self.assertEqual(
                        plasma,
                        _expected_target(stake, ante, boss_key, 2.0),
                    )
        gold_vessel_plasma = estimate_boss_impact_py(
            _upcoming_snapshot(
                stake=8, ante=8, boss_key="bl_final_vessel", ante_scaling=2.0
            )
        )[1]["chips_target"]
        self.assertEqual(gold_vessel_plasma, 200000.0 * 6.0 * 2.0)

    def test_old_bug_gold_stake_differs_from_white_and_matches_scaled(self) -> None:
        # White Stake (scaling 1) and Gold Stake (scaling 3) at ante 8, The Wall.
        white = estimate_boss_impact_py(
            _upcoming_snapshot(stake=1, ante=8, boss_key="bl_wall")
        )[1]
        gold = estimate_boss_impact_py(
            _upcoming_snapshot(stake=8, ante=8, boss_key="bl_wall")
        )[1]
        self.assertEqual(white["chips_target"], 50000.0 * 4.0)
        self.assertEqual(gold["chips_target"], 200000.0 * 4.0)
        self.assertNotEqual(gold["chips_target"], white["chips_target"])
        self.assertEqual(gold["chips_target"], 4.0 * white["chips_target"])

        # Violet Vessel at ante 8: Gold target is 4x White target too.
        white_vessel = estimate_boss_impact_py(
            _upcoming_snapshot(stake=1, ante=8, boss_key="bl_final_vessel")
        )[1]["chips_target"]
        gold_vessel = estimate_boss_impact_py(
            _upcoming_snapshot(stake=8, ante=8, boss_key="bl_final_vessel")
        )[1]["chips_target"]
        self.assertEqual(white_vessel, 50000.0 * 6.0)
        self.assertEqual(gold_vessel, 200000.0 * 6.0)
        self.assertNotEqual(gold_vessel, white_vessel)

    def test_needle_one_x_and_default_ante_scaling(self) -> None:
        detail = estimate_boss_impact_py(
            _upcoming_snapshot(
                stake=8, ante=8, boss_key="bl_needle", ante_scaling=None
            )
        )[1]
        self.assertEqual(detail["chips_target"], 200000.0)
        self.assertEqual(detail["available_hands"], 1.0)

    def test_upcoming_target_nonfinite_and_out_of_range_ante(self) -> None:
        snap = _upcoming_snapshot(stake=8, ante=8, boss_key="bl_wall")
        self.assertEqual(_upcoming_boss_target_chips(snap, 8, "bl_wall"), 800000.0)
        snap_nan = dict(snap, ante_scaling=float("nan"))
        self.assertEqual(_upcoming_boss_target_chips(snap_nan, 8, "bl_wall"), 0.0)
        self.assertEqual(_upcoming_boss_target_chips(snap, 39, "bl_wall"), 0.0)

    def test_active_boss_chips_required_and_return_schema_preserved(self) -> None:
        snap = _upcoming_snapshot(stake=8, ante=8, boss_key="bl_wall")
        snap["blind"] = {
            "key": "bl_wall",
            "name": "The Wall",
            "slot": "Boss",
            "chips_required": 123456.0,
            "is_boss": True,
            "disabled": False,
        }
        snap["blind_chips"] = 123456.0
        hint, detail = estimate_boss_impact_py(snap)
        self.assertEqual(detail["chips_target"], 123456.0)
        self.assertEqual(
            set(hint),
            {"boss_score_ratio", "boss_expected_hands_ratio"},
        )
        self.assertEqual(
            set(detail),
            {
                "unrestricted_score",
                "under_boss_score",
                "chips_target",
                "available_hands",
                "rounds_until_boss",
                "joker_chips",
                "joker_mult",
                "joker_x_mult",
                "joker_count",
            },
        )


if __name__ == "__main__":
    unittest.main()
