"""Tests for default-on cSell breakdown telemetry and dignity-aware BEST guard."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "run_v32a_converge.py"


def _load_driver():
    spec = importlib.util.spec_from_file_location("run_v32a_converge_v39d_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _combat_batch(rows: list[dict]) -> dict:
    """Build record_batch kwargs from compact row dicts (all phase=1 combat sells)."""
    n = len(rows)
    seeds = [str(r["seed"]) for r in rows]
    phases = np.asarray([int(r.get("phase", 1)) for r in rows], dtype=np.int64)
    actions = np.asarray(
        [int(r.get("action", 13)) for r in rows], dtype=np.int64
    )
    play_feats = np.zeros((n, 2, 10), dtype=np.float32)
    play_counts = np.asarray([int(r.get("play_count", 0)) for r in rows], dtype=np.int64)
    hands = np.asarray([int(r.get("hands_left", 2)) for r in rows], dtype=np.int64)
    verdant = np.asarray(
        [bool(r.get("verdant", False)) for r in rows], dtype=bool
    )
    out = {
        "seeds": seeds,
        "phases_np": phases,
        "play_feats_np": play_feats,
        "play_counts_np": play_counts,
        "actions_np": actions,
        "chosen_play_slot_by_row": {},
        "hands_left_np": hands,
        "is_verdant_leaf": verdant,
    }
    if any("ante" in r for r in rows):
        out["ante_np"] = np.asarray(
            [r.get("ante", 0) for r in rows], dtype=np.int64
        )
    if any("dollars" in r for r in rows):
        out["dollars_np"] = np.asarray(
            [r.get("dollars", 0) for r in rows], dtype=np.int64
        )
    if any("boss" in r for r in rows):
        out["is_boss_blind"] = np.asarray(
            [bool(r.get("boss", False)) for r in rows], dtype=bool
        )
    return out


def _healthy_modern_metrics() -> dict:
    return {
        "games": 500,
        "csell_events": 417,
        "csell_runs": 178,
        "csell_run_ratio": 0.356,
        "csell_events_per_game": 0.834,
        "effort_metrics": {
            "final_blind_score_ratio": {
                "count": 300,
                "mean": 0.9,
                "median": 0.9,
                "lt_0.5_ratio": 0.1,
            },
            "final_hand_effort_current": {
                "count": 300,
                "mean": 0.95,
                "median": 0.95,
                "lt_0.5_ratio": 0.1,
            },
            "final_hand_effort_retained": {
                "count": 300,
                "mean": 1.245,
                "median": 1.24,
                "lt_0.5_ratio": 0.05,
            },
            "joker_count_drop": {
                "count": 300,
                "mean": 0.51,
                "median": 0.5,
                "lt_0.5_ratio": 0.4,
            },
        },
        "missing_metrics": [],
        "available": True,
    }


def _v39b_seg5_modern_metrics() -> dict:
    return {
        "games": 500,
        "csell_events": 618,
        "csell_runs": 259,
        "csell_run_ratio": 0.518,
        "csell_events_per_game": 1.236,
        "effort_metrics": {
            "final_blind_score_ratio": {
                "count": 300,
                "mean": 0.88,
                "median": 0.88,
                "lt_0.5_ratio": 0.1,
            },
            "final_hand_effort_current": {
                "count": 300,
                "mean": 0.80,
                "median": 0.80,
                "lt_0.5_ratio": 0.1,
            },
            "final_hand_effort_retained": {
                "count": 300,
                "mean": 0.986,
                "median": 0.986,
                "lt_0.5_ratio": 0.1,
            },
            "joker_count_drop": {
                "count": 300,
                "mean": 1.041,
                "median": 1.0,
                "lt_0.5_ratio": 0.2,
            },
        },
        "missing_metrics": [],
        "available": True,
    }


def _write_eval_json(
    path: Path,
    *,
    win_rate_pct: float = 39.2,
    mean_ante: float = 5.542,
    games: int = 500,
    missed: dict | None = None,
    effort_metrics: dict | None = None,
    effort_summary: dict | None = None,
) -> None:
    student: dict = {
        "games": games,
        "wins": int(round(games * win_rate_pct / 100.0)),
        "win_rate_pct": win_rate_pct,
        "mean_ante": mean_ante,
        "refused_actions": 0,
        "softlocks": 0,
        "nan_count": 0,
        "inf_count": 0,
        "outcomes": [],
        "repr_health": {
            "final_cls_e90": 120,
            "cls_to_pool_ratio": 0.9,
            "val_ece": 0.1,
        },
    }
    if missed is not None:
        student["missed_oneshot_audit"] = missed
    if effort_metrics is not None:
        student["effort_metrics"] = effort_metrics
    if effort_summary is not None:
        student["effort_summary"] = effort_summary
    path.write_text(
        json.dumps({"results": {"student": student}}), encoding="utf-8"
    )


class TestCSellBreakdownTelemetry(unittest.TestCase):
    def test_bucket_boundaries_blind_hands_outcomes_and_dollar_stats(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        rows = [
            {
                "seed": "a1",
                "ante": 3,
                "dollars": 0,
                "hands_left": 1,
                "boss": False,
            },
            {
                "seed": "a2",
                "ante": 4,
                "dollars": 5,
                "hands_left": 2,
                "boss": False,
            },
            {
                "seed": "a3",
                "ante": 5,
                "dollars": 10,
                "hands_left": 1,
                "boss": True,
            },
            {
                "seed": "a4",
                "ante": 6,
                "dollars": 20,
                "hands_left": 2,
                "boss": True,
            },
            {
                "seed": "a5",
                "ante": 7,
                "dollars": 30,
                "hands_left": 1,
                "boss": False,
            },
            {
                "seed": "a6",
                "ante": 8,
                "dollars": 50,
                "hands_left": 2,
                "boss": True,
            },
        ]
        tracker.record_batch(**_combat_batch(rows))
        res = tracker.finalize(
            [
                {"seed": "a1", "won": True},
                {"seed": "a2", "won": True},
                {"seed": "a3", "won": False},
                {"seed": "a4", "won": False},
                {"seed": "a5", "won": False},
                {"seed": "a6", "won": True},
            ]
        )
        self.assertEqual(res["combat_sell_joker_count"], 6)
        self.assertEqual(res["combat_sell_joker_runs"], 6)
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["total_events"], 6)
        self.assertEqual(bd["total_runs"], 6)
        self.assertEqual(
            bd["by_ante"]["1-3"], {"events": 1, "runs": 1}
        )
        self.assertEqual(
            bd["by_ante"]["4-5"], {"events": 2, "runs": 2}
        )
        self.assertEqual(
            bd["by_ante"]["6-7"], {"events": 2, "runs": 2}
        )
        self.assertEqual(
            bd["by_ante"]["8+"], {"events": 1, "runs": 1}
        )
        self.assertEqual(
            bd["by_ante"]["unknown"], {"events": 0, "runs": 0}
        )
        self.assertEqual(
            bd["by_blind"]["normal"], {"events": 3, "runs": 3}
        )
        self.assertEqual(bd["by_blind"]["boss"], {"events": 3, "runs": 3})
        self.assertEqual(
            bd["by_hands_left"]["hl1"], {"events": 3, "runs": 3}
        )
        self.assertEqual(
            bd["by_hands_left"]["hl_gt1"], {"events": 3, "runs": 3}
        )
        self.assertEqual(
            bd["by_outcome"]["won"], {"events": 3, "runs": 3}
        )
        self.assertEqual(
            bd["by_outcome"]["lost"], {"events": 3, "runs": 3}
        )
        ds = bd["dollars_at_sell"]
        self.assertEqual(ds["count"], 6)
        self.assertEqual(ds["missing_count"], 0)
        self.assertAlmostEqual(ds["sum"], 115.0, places=6)
        self.assertAlmostEqual(ds["mean"], 19.166667, places=5)
        self.assertAlmostEqual(ds["median"], 15.0, places=6)
        self.assertAlmostEqual(ds["p10"], 2.5, places=6)
        self.assertAlmostEqual(ds["p90"], 40.0, places=6)
        self.assertAlmostEqual(ds["min"], 0.0, places=6)
        self.assertAlmostEqual(ds["max"], 50.0, places=6)
        self.assertEqual(
            ds["buckets"],
            {
                "<0": 0,
                "0": 1,
                "1-4": 0,
                "5-9": 1,
                "10-19": 1,
                "20-29": 1,
                "30-39": 1,
                "40-49": 0,
                "50+": 1,
                "unknown": 0,
            },
        )
        self.assertEqual(ds["feature_index"], 9)
        json.dumps(res, allow_nan=False)

    def test_multiple_events_per_seed_won_lost_unknown_attribution(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        rows = [
            {"seed": "w", "ante": 4, "hands_left": 1, "dollars": 5},
            {"seed": "w", "ante": 5, "hands_left": 2, "dollars": 10},
            {"seed": "l", "ante": 6, "hands_left": 1, "dollars": 15},
            {"seed": "u", "ante": 7, "hands_left": 2, "dollars": 20},
        ]
        tracker.record_batch(**_combat_batch(rows))
        res = tracker.finalize(
            [{"seed": "w", "won": True}, {"seed": "l", "won": False}]
        )
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["total_events"], 4)
        self.assertEqual(bd["total_runs"], 3)
        self.assertEqual(bd["by_outcome"]["won"], {"events": 2, "runs": 1})
        self.assertEqual(bd["by_outcome"]["lost"], {"events": 1, "runs": 1})
        self.assertEqual(bd["by_outcome"]["unknown"], {"events": 1, "runs": 1})
        self.assertEqual(res["combat_sell_joker_count"], 4)
        self.assertEqual(res["combat_sell_joker_runs"], 3)
        self.assertEqual(bd["by_ante"]["4-5"], {"events": 2, "runs": 1})
        self.assertEqual(bd["by_ante"]["6-7"], {"events": 2, "runs": 2})

    def test_per_phase_sell_joker_counts_and_verdant_separation(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        rows = [
            {"seed": "s0", "phase": 0, "hands_left": 2},
            {"seed": "s1", "phase": 1, "hands_left": 2},
            {"seed": "s2", "phase": 2, "hands_left": 2},
            {"seed": "s3", "phase": 3, "hands_left": 0},
            {"seed": "s4", "phase": 4, "hands_left": 0},
            {"seed": "s5", "phase": 5, "hands_left": 0},
            {"seed": "sv", "phase": 1, "hands_left": 2, "verdant": True},
            {"seed": "sx", "phase": 7, "hands_left": 0},
        ]
        tracker.record_batch(**_combat_batch(rows))
        res = tracker.finalize(
            [{"seed": "s1", "won": False}, {"seed": "sv", "won": False}]
        )
        by_phase = res["sell_joker_by_phase"]
        self.assertEqual(by_phase["blind_select"], 1)
        self.assertEqual(by_phase["selecting_hand"], 2)
        self.assertEqual(by_phase["round_eval"], 1)
        self.assertEqual(by_phase["shop"], 1)
        self.assertEqual(by_phase["pack_opening"], 1)
        self.assertEqual(by_phase["game_over"], 1)
        self.assertEqual(by_phase["unknown"], 1)
        self.assertEqual(by_phase["total"], 8)
        self.assertEqual(by_phase["combat_events"], 1)
        self.assertEqual(by_phase["noncombat_events"], 7)
        self.assertEqual(by_phase["verdant_leaf_selecting_hand_events"], 1)
        # Aggregate cSell excludes Verdant Leaf selecting_hand sells.
        self.assertEqual(res["combat_sell_joker_count"], 1)
        self.assertEqual(res["combat_sell_joker_runs"], 1)
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["verdant_leaf_excluded"], {"events": 1, "runs": 1})
        self.assertEqual(bd["total_events"], 1)
        json.dumps(res, allow_nan=False)

    def test_backward_compatible_old_style_call_and_aggregate_invariance(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        # Old-style call: no ante/dollars/boss optional arrays.
        tracker.record_batch(
            ["s1", "s2", "s3"],
            np.asarray([1, 1, 3], dtype=np.int64),
            np.zeros((3, 2, 4), dtype=np.float32),
            np.asarray([0, 0, 0], dtype=np.int64),
            np.asarray([13, 13, 13], dtype=np.int64),
            {},
            np.asarray([1, 2, 0], dtype=np.int64),
            is_verdant_leaf=np.asarray([False, True, False], dtype=bool),
        )
        res = tracker.finalize(
            [{"seed": "s1", "won": False}, {"seed": "s2", "won": True}]
        )
        # Existing aggregate keys/values remain exact.
        self.assertEqual(res["missed_oneshot_opp_turns"], 0)
        self.assertEqual(res["missed_oneshot_total"], 0)
        self.assertEqual(res["missed_oneshot_macro_discard"], 0)
        self.assertEqual(res["missed_oneshot_macro_sell_joker"], 0)
        self.assertEqual(res["missed_oneshot_macro_other"], 0)
        self.assertEqual(res["missed_oneshot_subset"], 0)
        self.assertEqual(res["missed_oneshot_hl1_fatal"], 0)
        self.assertEqual(res["macro_miss_share"], 0.0)
        self.assertEqual(res["hl1_fatal_rate"], 0.0)
        self.assertEqual(res["combat_sell_joker_count"], 1)
        self.assertEqual(res["combat_sell_joker_runs"], 1)
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["total_events"], 1)
        self.assertEqual(bd["total_runs"], 1)
        self.assertEqual(
            bd["by_ante"]["unknown"], {"events": 1, "runs": 1}
        )
        self.assertEqual(
            bd["by_blind"]["unknown"], {"events": 1, "runs": 1}
        )
        self.assertEqual(
            bd["by_hands_left"]["hl1"], {"events": 1, "runs": 1}
        )
        self.assertEqual(bd["dollars_at_sell"]["count"], 0)
        self.assertEqual(bd["dollars_at_sell"]["missing_count"], 1)
        self.assertEqual(bd["dollars_at_sell"]["buckets"]["unknown"], 1)
        self.assertIsNone(bd["dollars_at_sell"]["mean"])
        self.assertEqual(
            bd["verdant_leaf_excluded"], {"events": 1, "runs": 1}
        )
        by_phase = res["sell_joker_by_phase"]
        self.assertEqual(by_phase["selecting_hand"], 2)
        self.assertEqual(by_phase["shop"], 1)
        self.assertEqual(by_phase["combat_events"], 1)
        self.assertEqual(by_phase["noncombat_events"], 2)
        json.dumps(res, allow_nan=False)

    def test_nonfinite_optional_metadata_stays_json_safe(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        tracker.record_batch(
            ["s1"],
            np.asarray([1], dtype=np.int64),
            np.zeros((1, 2, 4), dtype=np.float32),
            np.asarray([0], dtype=np.int64),
            np.asarray([13], dtype=np.int64),
            {},
            np.asarray([np.nan], dtype=np.float64),
            ante_np=np.asarray([np.nan], dtype=np.float64),
            dollars_np=np.asarray([np.nan], dtype=np.float64),
            is_boss_blind=None,
        )
        res = tracker.finalize([{"seed": "s1", "won": False}])
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["by_ante"]["unknown"]["events"], 1)
        self.assertEqual(bd["by_blind"]["unknown"]["events"], 1)
        self.assertEqual(bd["by_hands_left"]["unknown"]["events"], 1)
        self.assertEqual(bd["dollars_at_sell"]["missing_count"], 1)
        json.dumps(res, allow_nan=False)

    def test_public_metadata_extraction_and_default_on_emission(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            BOSS_TOKEN_IS_BOSS_FEAT_INDEX,
            GLOBAL_ANTE_FEAT_INDEX,
            GLOBAL_DOLLARS_FEAT_INDEX,
            MissedOneshotTracker,
            extract_csell_public_metadata,
        )

        k = 4
        global_f = np.zeros((k, 211), dtype=np.float32)
        group_f = np.zeros((k, 70), dtype=np.float32)
        boss_offset = 4
        antes = [3, 4, 7, 12]
        dollars = [0, 7, 25, 50]
        boss_flags = [False, True, False, True]
        for i in range(k):
            global_f[i, GLOBAL_ANTE_FEAT_INDEX] = antes[i] / 8.0
            global_f[i, GLOBAL_DOLLARS_FEAT_INDEX] = dollars[i] / 25.0
            group_f[i, boss_offset + BOSS_TOKEN_IS_BOSS_FEAT_INDEX] = (
                1.0 if boss_flags[i] else 0.0
            )
        meta = extract_csell_public_metadata(
            global_f, group_f, k, boss_group_offset=boss_offset
        )
        self.assertEqual(meta["ante_np"].tolist(), antes)
        self.assertEqual(meta["dollars_np"].tolist(), dollars)
        self.assertEqual(meta["is_boss_blind_np"].tolist(), boss_flags)
        missing_boss = extract_csell_public_metadata(
            global_f, group_f, k, boss_group_offset=-1
        )
        self.assertIsNone(missing_boss["is_boss_blind_np"])

        # Default-on emission: no opt-in flag, metadata wired exactly as eval call site.
        tracker = MissedOneshotTracker()
        tracker.record_batch(
            ["a1", "a2", "a3", "a4"],
            np.asarray([1, 1, 1, 1], dtype=np.int64),
            np.zeros((k, 2, 4), dtype=np.float32),
            np.asarray([0, 0, 0, 0], dtype=np.int64),
            np.asarray([13, 13, 13, 13], dtype=np.int64),
            {},
            np.asarray([1, 2, 1, 2], dtype=np.int64),
            is_verdant_leaf=np.zeros((k,), dtype=bool),
            ante_np=meta["ante_np"],
            dollars_np=meta["dollars_np"],
            is_boss_blind=meta["is_boss_blind_np"],
        )
        res = tracker.finalize(
            [
                {"seed": "a1", "won": True},
                {"seed": "a2", "won": False},
                {"seed": "a3", "won": False},
                {"seed": "a4", "won": True},
            ]
        )
        self.assertIn("combat_sell_joker_breakdown", res)
        self.assertIn("sell_joker_by_phase", res)
        bd = res["combat_sell_joker_breakdown"]
        self.assertEqual(bd["by_ante"]["1-3"]["events"], 1)
        self.assertEqual(bd["by_ante"]["4-5"]["events"], 1)
        self.assertEqual(bd["by_ante"]["6-7"]["events"], 1)
        self.assertEqual(bd["by_ante"]["8+"]["events"], 1)
        self.assertEqual(bd["by_blind"]["normal"]["events"], 2)
        self.assertEqual(bd["by_blind"]["boss"]["events"], 2)
        self.assertAlmostEqual(bd["dollars_at_sell"]["sum"], 82.0, places=6)
        json.dumps(res, allow_nan=False)

    def test_eval_script_call_site_wires_default_on_metadata(self) -> None:
        src = (ROOT / "scripts" / "eval_token_transformer.py").read_text(
            encoding="utf-8"
        )
        for token in (
            "extract_csell_public_metadata(",
            "ante_np=csell_meta[\"ante_np\"]",
            "dollars_np=csell_meta[\"dollars_np\"]",
            "is_boss_blind=csell_meta[\"is_boss_blind_np\"]",
            "\"missed_oneshot_audit\": missed_oneshot_audit",
        ):
            self.assertIn(token, src)


class TestDignityBestSelectionGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_driver()

    def _conv(self, argv: list[str] | None = None) -> dict:
        args = self.mod.build_parser().parse_args(argv or [])
        return self.mod.initial_v32a_convergence_state(args)

    def test_v39a_safe_candidate_promoted_and_v39b_seg5_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            v39a = td_p / "v39a_seg4.json"
            v39b = td_p / "v39b_seg5.json"
            _write_eval_json(
                v39a,
                win_rate_pct=39.2,
                mean_ante=5.542,
                missed={
                    "combat_sell_joker_count": 417,
                    "combat_sell_joker_runs": 178,
                },
                effort_metrics=_healthy_modern_metrics()["effort_metrics"],
            )
            _write_eval_json(
                v39b,
                win_rate_pct=39.8,
                mean_ante=5.61,
                missed={
                    "combat_sell_joker_count": 618,
                    "combat_sell_joker_runs": 259,
                },
                effort_metrics=_v39b_seg5_modern_metrics()["effort_metrics"],
            )
            m39a = self.mod.extract_dignity_metrics(v39a)
            m39b = self.mod.extract_dignity_metrics(v39b)
            self.assertEqual(m39a["csell_events"], 417)
            self.assertEqual(m39a["csell_runs"], 178)
            self.assertAlmostEqual(m39a["csell_run_ratio"], 0.356)
            self.assertEqual(m39b["csell_events"], 618)
            self.assertEqual(m39b["csell_runs"], 259)
            self.assertAlmostEqual(m39b["csell_run_ratio"], 0.518)
            self.assertAlmostEqual(
                m39b["effort_metrics"]["joker_count_drop"]["mean"], 1.041
            )

            conv = self._conv(["--dignity-guard-mode", "block"])
            d2 = self.mod.advance_v32a_convergence(
                conv,
                seg_num=2,
                checkpoint_rel="artifacts/seg2.pt",
                gold_win_pct=35.0,
                gold_mean_ante=5.0,
                white_win_pct=90.0,
                dignity_metrics=m39a,
            )
            self.assertTrue(d2["warmup_deferred"])
            d3 = self.mod.advance_v32a_convergence(
                conv,
                seg_num=3,
                checkpoint_rel="artifacts/seg3.pt",
                gold_win_pct=39.2,
                gold_mean_ante=5.542,
                white_win_pct=94.0,
                dignity_metrics=m39a,
            )
            self.assertTrue(d3["promoted_to_best"], d3)
            self.assertFalse(d3["dignity_blocked"])
            self.assertEqual(conv["best_segment"], 3)

            # v39b Seg5-like: higher Gold win rate, but dignity collapse -> blocked.
            d4 = self.mod.advance_v32a_convergence(
                conv,
                seg_num=4,
                checkpoint_rel="artifacts/seg4.pt",
                gold_win_pct=39.8,
                gold_mean_ante=5.61,
                white_win_pct=94.0,
                dignity_metrics=m39b,
            )
            self.assertFalse(d4["promoted_to_best"])
            self.assertTrue(d4["dignity_blocked"])
            self.assertEqual(d4["dignity_guard"]["status"], "fail")
            reasons = " | ".join(d4["dignity_guard"]["reasons"])
            self.assertIn("csell_run_ratio_abs", reasons)
            self.assertIn("joker_count_drop_abs", reasons)
            self.assertIn("joker_count_drop_delta", reasons)
            self.assertIn("final_hand_effort_retained", reasons)
            # Previous BEST is preserved; blocked candidate is recorded.
            self.assertEqual(conv["best_segment"], 3)
            self.assertAlmostEqual(conv["best_gold_win_pct"], 39.2)
            self.assertEqual(conv["no_improve_streak"], 1)
            blocked = conv["dignity_blocked_candidates"]
            self.assertEqual(len(blocked), 1)
            self.assertEqual(blocked[0]["segment"], 4)
            self.assertTrue(
                any(e.get("action") == "dignity_blocked" for e in conv["events"])
            )
            self.assertTrue(
                any("DIGNITY_BLOCKED" in w for w in conv["warnings"])
            )

            # A later safe candidate with higher win rate may still promote.
            m_safe = dict(_healthy_modern_metrics())
            m_safe["csell_events"] = 430
            m_safe["csell_runs"] = 185
            m_safe["csell_run_ratio"] = 0.370
            m_safe["csell_events_per_game"] = 0.860
            d5 = self.mod.advance_v32a_convergence(
                conv,
                seg_num=5,
                checkpoint_rel="artifacts/seg5.pt",
                gold_win_pct=40.1,
                gold_mean_ante=5.65,
                white_win_pct=94.0,
                dignity_metrics=m_safe,
            )
            self.assertTrue(d5["promoted_to_best"], d5)
            self.assertFalse(d5["dignity_blocked"])
            self.assertEqual(conv["best_segment"], 5)

    def test_legacy_seg5_csell_only_blocked_by_absolute_cap_and_relative_delta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base = td_p / "base.json"
            cand = td_p / "cand.json"
            _write_eval_json(
                base,
                win_rate_pct=36.0,
                mean_ante=5.4,
                missed={
                    "combat_sell_joker_count": 355,
                    "combat_sell_joker_runs": 153,
                },
            )
            _write_eval_json(
                cand,
                win_rate_pct=39.8,
                mean_ante=5.61,
                missed={
                    "combat_sell_joker_count": 618,
                    "combat_sell_joker_runs": 259,
                },
            )
            mb = self.mod.extract_dignity_metrics(base)
            mc = self.mod.extract_dignity_metrics(cand)
            g = self.mod.evaluate_dignity_guard(mc, mb, config={"mode": "block"})
            self.assertTrue(g["blocked"])
            self.assertIn("csell_run_ratio_abs", " ".join(g["reasons"]))
            self.assertIn("csell_run_ratio_delta", " ".join(g["reasons"]))
            # Partial metrics (legacy cSell only) are marked missing but do not
            # block a healthy candidate.
            g_base = self.mod.evaluate_dignity_guard(
                mb, config={"mode": "block"}
            )
            self.assertFalse(g_base["blocked"])
            self.assertIn("final_hand_effort_retained", g_base["missing_metrics"])

    def test_missing_metrics_fail_closed_and_opt_out_promotes(self) -> None:
        conv = self._conv(["--dignity-guard-mode", "block"])
        d3_missing = self.mod.advance_v32a_convergence(
            conv,
            seg_num=3,
            checkpoint_rel="artifacts/seg3.pt",
            gold_win_pct=50.0,
            gold_mean_ante=6.5,
            white_win_pct=95.0,
            dignity_metrics={},
        )
        self.assertFalse(d3_missing["promoted_to_best"])
        self.assertTrue(d3_missing["dignity_blocked"])
        self.assertEqual(d3_missing["dignity_guard"]["status"], "missing")
        self.assertIn(
            "csell_run_ratio unavailable",
            " ".join(d3_missing["dignity_guard"]["reasons"]),
        )
        self.assertIsNone(conv["best_segment"])

        # Opt-out flag disables the guard and promotes the same candidate.
        conv_off = self._conv(["--no-dignity-guard"])
        self.assertFalse(conv_off["dignity_guard_enabled"])
        d3_off = self.mod.advance_v32a_convergence(
            conv_off,
            seg_num=3,
            checkpoint_rel="artifacts/seg3.pt",
            gold_win_pct=50.0,
            gold_mean_ante=6.5,
            white_win_pct=95.0,
            dignity_metrics=_v39b_seg5_modern_metrics(),
        )
        self.assertTrue(d3_off["promoted_to_best"])
        self.assertFalse(d3_off["dignity_blocked"])
        self.assertEqual(d3_off["dignity_guard"]["status"], "disabled")
        self.assertEqual(conv_off["best_segment"], 3)

    def test_thresholds_configurable_via_cli_and_override(self) -> None:
        args = self.mod.build_parser().parse_args(
            [
                "--dignity-csell-run-ratio-cap",
                "0.60",
                "--dignity-csell-events-per-game-cap",
                "2.0",
                "--dignity-csell-fail-delta",
                "0.10",
                "--dignity-effort-fail-drop",
                "0.10",
                "--dignity-joker-drop-fail-delta",
                "0.20",
                "--dignity-joker-drop-cap",
                "1.20",
            ]
        )
        cfg = self.mod._dignity_guard_config_from_args(args)
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["mode"], "warn")
        self.assertAlmostEqual(cfg["csell_run_ratio_cap"], 0.60)
        self.assertAlmostEqual(cfg["csell_fail_delta"], 0.10)
        self.assertAlmostEqual(cfg["effort_fail_drop"], 0.10)
        self.assertAlmostEqual(cfg["joker_drop_fail_delta"], 0.20)
        self.assertAlmostEqual(cfg["joker_drop_cap"], 1.20)

        conv = self.mod.initial_v32a_convergence_state(args)
        # v39b legacy metrics now pass absolute caps (0.518 < 0.60, 1.236 < 2.0).
        d3 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=3,
            checkpoint_rel="artifacts/seg3.pt",
            gold_win_pct=39.8,
            gold_mean_ante=5.61,
            white_win_pct=94.0,
            dignity_metrics={
                "games": 500,
                "csell_events": 618,
                "csell_runs": 259,
                "csell_run_ratio": 0.518,
                "csell_events_per_game": 1.236,
            },
        )
        self.assertTrue(d3["promoted_to_best"], d3)
        self.assertEqual(d3["dignity_guard"]["status"], "warn")

        # Direct override config wins over stored conv thresholds.
        conv2 = self._conv()
        g = self.mod.evaluate_dignity_guard(
            _v39b_seg5_modern_metrics(),
            _healthy_modern_metrics(),
            config={"csell_run_ratio_cap": 0.60, "csell_events_per_game_cap": 2.0,
                    "csell_fail_delta": 0.30, "joker_drop_cap": 1.20,
                    "joker_drop_fail_delta": 0.80, "effort_fail_drop": 0.30},
        )
        self.assertFalse(g["blocked"], g)
        self.assertAlmostEqual(conv2["dignity_thresholds"]["csell_run_ratio_cap"], 0.45)

    def test_default_warn_mode_promotes_seg5_like_with_dignity_warn_telemetry(self) -> None:
        conv = self._conv()
        self.assertEqual(conv["dignity_guard_mode"], "warn")
        self.assertTrue(conv["dignity_guard_enabled"])
        healthy = _healthy_modern_metrics()
        d3 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=3,
            checkpoint_rel="artifacts/seg3.pt",
            gold_win_pct=39.2,
            gold_mean_ante=5.542,
            white_win_pct=94.0,
            dignity_metrics=healthy,
        )
        self.assertTrue(d3["promoted_to_best"], d3)
        self.assertEqual(d3["dignity_guard"]["status"], "pass")
        self.assertFalse(d3["dignity_warned"])

        warnish = _v39b_seg5_modern_metrics()
        d4 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=4,
            checkpoint_rel="artifacts/seg4.pt",
            gold_win_pct=39.8,
            gold_mean_ante=5.61,
            white_win_pct=94.0,
            dignity_metrics=warnish,
        )
        # Default warn mode: dignity failures are telemetry only -> promotes.
        self.assertTrue(d4["promoted_to_best"], d4)
        self.assertFalse(d4["dignity_blocked"])
        self.assertTrue(d4["dignity_warned"])
        self.assertEqual(d4["dignity_mode"], "warn")
        guard = d4["dignity_guard"]
        self.assertEqual(guard["mode"], "warn")
        self.assertEqual(guard["status"], "warn")
        self.assertEqual(guard["raw_status"], "fail")
        self.assertFalse(guard["blocked"])
        self.assertTrue(guard["would_block"])
        self.assertTrue(guard["enabled"])
        reasons = " | ".join(guard["reasons"])
        for needle in (
            "csell_run_ratio_abs",
            "joker_count_drop_abs",
            "joker_count_drop_delta",
            "final_hand_effort_retained",
        ):
            self.assertIn(needle, reasons)
        self.assertTrue(guard["checks"])
        self.assertAlmostEqual(guard["metrics"]["csell_run_ratio"], 0.518)
        self.assertAlmostEqual(
            guard["baseline_metrics"]["csell_run_ratio"], 0.356
        )
        self.assertEqual(conv["best_segment"], 4)
        self.assertAlmostEqual(conv["best_gold_win_pct"], 39.8)
        self.assertEqual(conv["no_improve_streak"], 0)
        self.assertEqual(conv["dignity_blocked_candidates"], [])
        self.assertTrue(
            any("DIGNITY_WARN" in w and "mode=warn" in w for w in conv["warnings"])
        )
        self.assertFalse(any("DIGNITY_BLOCKED" in w for w in conv["warnings"]))
        new_best_events = [e for e in conv["events"] if e.get("action") == "new_best"]
        self.assertEqual(new_best_events[-1]["segment"], 4)
        self.assertEqual(new_best_events[-1]["dignity_guard_status"], "warn")
        self.assertEqual(new_best_events[-1]["dignity_guard_mode"], "warn")
        self.assertTrue(new_best_events[-1]["dignity_warning"])

        # White guard still blocks independently in warn mode.
        d5 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=5,
            checkpoint_rel="artifacts/seg5.pt",
            gold_win_pct=45.0,
            gold_mean_ante=6.0,
            white_win_pct=80.0,
            dignity_metrics=healthy,
        )
        self.assertTrue(d5["white_blocked"])
        self.assertFalse(d5["promoted_to_best"])
        self.assertEqual(conv["best_segment"], 4)
        self.assertEqual(conv["no_improve_streak"], 1)

    def test_block_and_off_modes_explicit_and_legacy_aliases(self) -> None:
        block_conv = self._conv(["--dignity-guard"])
        self.assertEqual(block_conv["dignity_guard_mode"], "block")
        self.assertTrue(block_conv["dignity_guard_enabled"])
        d_block = self.mod.advance_v32a_convergence(
            block_conv,
            seg_num=3,
            checkpoint_rel="artifacts/seg3.pt",
            gold_win_pct=39.8,
            gold_mean_ante=5.61,
            white_win_pct=94.0,
            dignity_metrics=_v39b_seg5_modern_metrics(),
        )
        self.assertTrue(d_block["dignity_blocked"])
        self.assertFalse(d_block["promoted_to_best"])
        self.assertEqual(d_block["dignity_guard"]["mode"], "block")
        self.assertEqual(d_block["dignity_guard"]["status"], "fail")
        self.assertTrue(d_block["dignity_guard"]["blocked"])

        for argv in (
            ["--no-dignity-guard"],
            ["--dignity-guard-mode", "off"],
        ):
            with self.subTest(argv=argv):
                off_conv = self._conv(argv)
                self.assertEqual(off_conv["dignity_guard_mode"], "off")
                self.assertFalse(off_conv["dignity_guard_enabled"])
                d_off = self.mod.advance_v32a_convergence(
                    off_conv,
                    seg_num=3,
                    checkpoint_rel="artifacts/seg3.pt",
                    gold_win_pct=39.8,
                    gold_mean_ante=5.61,
                    white_win_pct=94.0,
                    dignity_metrics=_v39b_seg5_modern_metrics(),
                )
                self.assertTrue(d_off["promoted_to_best"])
                self.assertFalse(d_off["dignity_blocked"])
                self.assertFalse(d_off["dignity_warned"])
                self.assertEqual(d_off["dignity_guard"]["status"], "disabled")
                self.assertEqual(d_off["dignity_guard"]["mode"], "off")
                self.assertFalse(d_off["dignity_guard"]["blocked"])

        warn_conv = self._conv(["--dignity-guard-mode", "warn"])
        self.assertEqual(warn_conv["dignity_guard_mode"], "warn")
        self.assertTrue(warn_conv["dignity_guard_enabled"])

    def test_run_driver_default_warn_promotes_seg5_like_with_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            start_ckpt = td_p / "entity_token_v32a_seg1.pt"
            start_ckpt.write_bytes(b"ckpt1")
            args = self.mod.build_parser().parse_args(
                [
                    "--start-segment",
                    "2",
                    "--end-segment",
                    "4",
                    "--start-checkpoint",
                    str(start_ckpt),
                    "--segments-dir",
                    str(td_p),
                    "--progress-out",
                    str(td_p / "progress.json"),
                    "--steering-report-out",
                    str(td_p / "steering.txt"),
                ]
            )
            eval_payloads = {
                2: {
                    "win_rate_pct": 35.0,
                    "mean_ante": 5.0,
                    "missed": {
                        "combat_sell_joker_count": 300,
                        "combat_sell_joker_runs": 150,
                    },
                },
                3: {
                    "win_rate_pct": 39.2,
                    "mean_ante": 5.542,
                    "missed": {
                        "combat_sell_joker_count": 417,
                        "combat_sell_joker_runs": 178,
                    },
                },
                4: {
                    "win_rate_pct": 39.8,
                    "mean_ante": 5.61,
                    "missed": {
                        "combat_sell_joker_count": 618,
                        "combat_sell_joker_runs": 259,
                    },
                    "effort_metrics": _v39b_seg5_modern_metrics()[
                        "effort_metrics"
                    ],
                },
            }

            def fake_train(spec, **_kw):
                spec.checkpoint_out.write_bytes(b"ckpt")
                spec.train_log.write_text("", encoding="utf-8")
                spec.steering_out.write_text("", encoding="utf-8")
                return {"ok": True}

            def fake_eval(spec, *, which, **_kw):
                payload = eval_payloads[spec.segment_index]
                if which == "white":
                    return {
                        "win_rate_pct": 94.0,
                        "mean_ante": 8.0,
                        "nan_count": 0,
                        "inf_count": 0,
                    }
                _write_eval_json(
                    spec.eval_gold_out,
                    win_rate_pct=payload["win_rate_pct"],
                    mean_ante=payload["mean_ante"],
                    missed=payload["missed"],
                    effort_metrics=payload.get("effort_metrics"),
                    effort_summary=(
                        {"enabled": True, "available": True}
                        if payload.get("effort_metrics")
                        else None
                    ),
                )
                return {
                    "win_rate_pct": payload["win_rate_pct"],
                    "mean_ante": payload["mean_ante"],
                    "nan_count": 0,
                    "inf_count": 0,
                    "effort_metrics": payload.get("effort_metrics"),
                }

            with mock.patch.object(
                self.mod, "read_checkpoint_online_state", return_value={}
            ):
                result = self.mod.run_driver(
                    args,
                    progress_path=Path(args.progress_out),
                    report_path=Path(args.steering_report_out),
                    segments_dir=td_p,
                    train_fn=fake_train,
                    eval_fn=fake_eval,
                    log_fn=lambda _m: None,
                )
            self.assertEqual(result["convergence"]["best_segment"], 4)
            self.assertAlmostEqual(
                result["convergence"]["best_gold_win_pct"], 39.8
            )
            self.assertEqual(result["convergence"]["dignity_blocked_candidates"], [])
            seg4 = result["segments"]["seg4"]
            self.assertTrue(seg4["promoted_to_best"])
            self.assertFalse(seg4["dignity_blocked"])
            self.assertTrue(seg4["dignity_warned"])
            self.assertEqual(seg4["dignity_guard_mode"], "warn")
            self.assertEqual(seg4["dignity_guard"]["status"], "warn")
            self.assertEqual(seg4["dignity_guard"]["mode"], "warn")
            self.assertFalse(seg4["dignity_guard"]["blocked"])
            self.assertIn("DIGNITY_WARN", seg4["steering_flags"])
            self.assertIn(
                "csell_run_ratio_abs",
                " ".join(seg4["dignity_guard"]["reasons"]),
            )
            self.assertTrue(
                any("DIGNITY_WARN" in w for w in result["convergence"]["warnings"])
            )
            report = Path(args.steering_report_out).read_text(encoding="utf-8")
            self.assertIn("Dignity Guard", report)
            self.assertIn("mode=warn", report)
            self.assertIn("csell_run_ratio_abs", report)
            self.assertIn("DIGNITY_WARN", report)
            self.assertNotIn("Blocked candidates", report)
            self.assertNotIn("/Users/", report)

    def test_run_driver_wiring_blocks_seg5_like_and_writes_telemetry_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            start_ckpt = td_p / "entity_token_v32a_seg1.pt"
            start_ckpt.write_bytes(b"ckpt1")
            args = self.mod.build_parser().parse_args(
                [
                    "--start-segment",
                    "2",
                    "--end-segment",
                    "4",
                    "--start-checkpoint",
                    str(start_ckpt),
                    "--segments-dir",
                    str(td_p),
                    "--progress-out",
                    str(td_p / "progress.json"),
                    "--steering-report-out",
                    str(td_p / "steering.txt"),
                    "--dignity-guard-mode",
                    "block",
                ]
            )
            eval_payloads = {
                2: {
                    "win_rate_pct": 35.0,
                    "mean_ante": 5.0,
                    "missed": {
                        "combat_sell_joker_count": 300,
                        "combat_sell_joker_runs": 150,
                    },
                },
                3: {
                    "win_rate_pct": 39.2,
                    "mean_ante": 5.542,
                    "missed": {
                        "combat_sell_joker_count": 417,
                        "combat_sell_joker_runs": 178,
                    },
                },
                4: {
                    "win_rate_pct": 39.8,
                    "mean_ante": 5.61,
                    "missed": {
                        "combat_sell_joker_count": 618,
                        "combat_sell_joker_runs": 259,
                    },
                    "effort_metrics": _v39b_seg5_modern_metrics()[
                        "effort_metrics"
                    ],
                },
            }

            def fake_train(spec, **_kw):
                spec.checkpoint_out.write_bytes(b"ckpt")
                spec.train_log.write_text("", encoding="utf-8")
                spec.steering_out.write_text("", encoding="utf-8")
                return {"ok": True}

            def fake_eval(spec, *, which, **_kw):
                payload = eval_payloads[spec.segment_index]
                if which == "white":
                    return {
                        "win_rate_pct": 94.0,
                        "mean_ante": 8.0,
                        "nan_count": 0,
                        "inf_count": 0,
                    }
                _write_eval_json(
                    spec.eval_gold_out,
                    win_rate_pct=payload["win_rate_pct"],
                    mean_ante=payload["mean_ante"],
                    missed=payload["missed"],
                    effort_metrics=payload.get("effort_metrics"),
                    effort_summary=(
                        {"enabled": True, "available": True}
                        if payload.get("effort_metrics")
                        else None
                    ),
                )
                return {
                    "win_rate_pct": payload["win_rate_pct"],
                    "mean_ante": payload["mean_ante"],
                    "nan_count": 0,
                    "inf_count": 0,
                    "effort_metrics": payload.get("effort_metrics"),
                }

            with mock.patch.object(
                self.mod, "read_checkpoint_online_state", return_value={}
            ):
                result = self.mod.run_driver(
                    args,
                    progress_path=Path(args.progress_out),
                    report_path=Path(args.steering_report_out),
                    segments_dir=td_p,
                    train_fn=fake_train,
                    eval_fn=fake_eval,
                    log_fn=lambda _m: None,
                )
            self.assertEqual(result["convergence"]["best_segment"], 3)
            self.assertAlmostEqual(
                result["convergence"]["best_gold_win_pct"], 39.2
            )
            seg4 = result["segments"]["seg4"]
            self.assertFalse(seg4["promoted_to_best"])
            self.assertTrue(seg4["dignity_blocked"])
            self.assertTrue(seg4["dignity_guard"]["blocked"])
            self.assertIn(
                "csell_run_ratio_abs",
                " ".join(seg4["dignity_guard"]["reasons"]),
            )
            self.assertEqual(
                result["convergence"]["dignity_blocked_candidates"][0]["segment"],
                4,
            )
            report = Path(args.steering_report_out).read_text(encoding="utf-8")
            self.assertIn("Dignity Guard", report)
            self.assertIn("seg 4", report)
            self.assertIn("csell_run_ratio_abs", report)
            self.assertIn("Blocked candidates", report)
            self.assertNotIn("/Users/", report)

    def test_report_renders_dignity_status_without_guard_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report_path = Path(td) / "report.txt"
            progress = {
                "status": "running",
                "updated": "2026-12-28 00:00:00",
                "segments": {
                    "seg5": {
                        "segment": 5,
                        "white_win_pct": 94.0,
                        "white_mean_ante": 8.0,
                        "gold_win_pct": 39.8,
                        "gold_mean_ante": 5.61,
                        "deaths": {},
                        "health": {},
                        "speed": {},
                        "steering_flags": [],
                        "promoted_to_best": False,
                        "dignity_guard": {
                            "status": "fail",
                            "blocked": True,
                            "reasons": ["csell_run_ratio_abs 0.5180 >= cap 0.4500"],
                            "warnings": [],
                            "metrics": {
                                "csell_run_ratio": 0.518,
                                "csell_events_per_game": 1.236,
                                "effort_means": {"joker_count_drop": 1.041},
                            },
                        },
                    }
                },
                "convergence": {
                    "best_segment": 3,
                    "best_gold_win_pct": 39.2,
                    "dignity_blocked_candidates": [
                        {
                            "segment": 5,
                            "reasons": [
                                "csell_run_ratio_abs 0.5180 >= cap 0.4500"
                            ],
                        }
                    ],
                },
            }
            self.mod.write_steering_report_txt(report_path, progress)
            text = report_path.read_text(encoding="utf-8")
            self.assertIn("Dignity Guard", text)
            self.assertIn("status=fail blocked=True", text)
            self.assertIn("Blocked candidates", text)
            self.assertIn("csell_run_ratio_abs", text)
            self.assertIn("fail!", text)


class TestOfflineV39ArtifactsIfPresent(unittest.TestCase):
    @staticmethod
    def _find_artifact(rel: str) -> Path | None:
        candidates = [
            ROOT / rel,
            ROOT.parent / "balatro-fsd" / rel,
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return None

    def test_offline_v39a_seg4_vs_v39b_seg5_simulation(self) -> None:
        v39a = self._find_artifact(
            "artifacts/v39a/eval_entity_token_v39a_seg4_gold500.json"
        )
        v39b = self._find_artifact(
            "artifacts/v39b/eval_entity_token_v39b_seg5_gold500.json"
        )
        if v39a is None or v39b is None:
            self.skipTest("v39a/v39b eval artifacts not present")
        mod = _load_driver()
        m39a = mod.extract_dignity_metrics(v39a)
        m39b = mod.extract_dignity_metrics(v39b)
        self.assertEqual(m39a["csell_events"], 417)
        self.assertEqual(m39a["csell_runs"], 178)
        self.assertEqual(m39b["csell_events"], 618)
        self.assertEqual(m39b["csell_runs"], 259)
        g39a = mod.evaluate_dignity_guard(m39a, config={"mode": "block"})
        g39b = mod.evaluate_dignity_guard(m39b, config={"mode": "block"})
        self.assertFalse(g39a["blocked"])
        self.assertTrue(g39b["blocked"])
        self.assertIn("csell_run_ratio_abs", " ".join(g39b["reasons"]))
        g_rel = mod.evaluate_dignity_guard(m39b, m39a, config={"mode": "block"})
        self.assertTrue(g_rel["blocked"])
        self.assertIn("csell_run_ratio_delta", " ".join(g_rel["reasons"]))


if __name__ == "__main__":
    unittest.main()
