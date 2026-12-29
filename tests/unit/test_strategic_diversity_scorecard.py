"""Unit tests for the read-only Strategic Diversity Scorecard."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_run_v41():
    path = ROOT / "scripts" / "run_v41.py"
    spec = importlib.util.spec_from_file_location("_test_run_v41_sd_mod", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _joker_entry(
    *, seen: int = 0, wins: int = 0, picks: int = 0, used: int = 0, offers: int = 0
) -> dict[str, int | str]:
    return {
        "name": "J",
        "offers": offers,
        "picks": picks,
        "seen_runs": seen,
        "win_runs": wins,
        "used": used,
    }


def _consumable_entry(
    *, offers: int = 0, picks: int = 0, used: int = 0, seen: int = 0
) -> dict[str, int | str]:
    return {
        "name": "C",
        "offers": offers,
        "picks": picks,
        "seen_runs": seen,
        "win_runs": 0,
        "used": used,
    }


class TestStrategicDiversityScorecard(unittest.TestCase):
    def test_mono_build_warns_low_entropy_and_does_not_touch_gate_flags(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            compute_eval_diagnostic_flags,
        )
        from balatro_fsd.diagnostics.strategic_diversity import (
            MONO_BUILD_WARN,
            compute_strategic_diversity_scorecard,
        )

        student = {
            "games": 3,
            "diagnostic_flags": ["OK"],
            "outcomes": [
                {"seed": "s0", "won": True, "hand_type_counts": {"Pair": 90, "Flush": 10}},
                {"seed": "s1", "won": True, "hand_type_counts": {"Pair": 80, "Two Pair": 20}},
                {"seed": "s2", "won": False, "hand_type_counts": {"Flush": 100}},
            ],
        }
        sd = compute_strategic_diversity_scorecard(student)
        hands = sd["winning_hands"]
        self.assertTrue(hands["available"])
        self.assertEqual(hands["total_hands"], 200)
        # Losing run hands are excluded.
        self.assertEqual(hands["counts"], {"Pair": 170, "Two Pair": 20, "Flush": 10})
        self.assertAlmostEqual(hands["top1_hand_share"], 0.85, places=6)
        self.assertEqual(hands["top1_hand_type"], "Pair")
        self.assertLess(hands["normalized_entropy"], 0.5)
        self.assertIn(MONO_BUILD_WARN, sd["diagnostic_flags"])
        self.assertTrue(sd["mono_build_warn"])
        # Scorecard-local flag only; input and existing gate flags are untouched.
        self.assertEqual(student["diagnostic_flags"], ["OK"])
        self.assertNotIn(
            MONO_BUILD_WARN,
            compute_eval_diagnostic_flags(games=3, missed_oneshot_audit={}, repr_health={}),
        )

    def test_diverse_build_no_warning_higher_entropy(self) -> None:
        from balatro_fsd.diagnostics.strategic_diversity import (
            MONO_BUILD_WARN,
            compute_strategic_diversity_scorecard,
        )

        mono = compute_strategic_diversity_scorecard(
            {"won_hand_type_counts": {"Pair": 95, "Flush": 5}, "games": 1}
        )
        diverse = compute_strategic_diversity_scorecard(
            {
                "games": 4,
                "hand_telemetry": {
                    "won_hand_type_counts": {
                        "High Card": 10,
                        "Pair": 20,
                        "Two Pair": 20,
                        "Three of a Kind": 15,
                        "Straight": 15,
                        "Flush": 15,
                        "Full House": 5,
                    }
                },
            }
        )
        self.assertNotIn(MONO_BUILD_WARN, diverse["diagnostic_flags"])
        self.assertFalse(diverse["mono_build_warn"])
        self.assertGreater(
            diverse["winning_hands"]["normalized_entropy"],
            mono["winning_hands"]["normalized_entropy"],
        )
        self.assertLess(diverse["winning_hands"]["top1_hand_share"], 0.80)
        self.assertTrue(diverse["winning_hands"]["available"])
        self.assertEqual(diverse["winning_hands"]["source"], "hand_telemetry.won_hand_type_counts")

    def test_joker_and_consumable_aggregation(self) -> None:
        from balatro_fsd.diagnostics.strategic_diversity import (
            compute_strategic_diversity_scorecard,
        )

        jokers = {
            "j_blackboard": _joker_entry(seen=10, wins=4, picks=12),
            "j_baron": _joker_entry(seen=5, wins=2, picks=6),
            # 10 single-seen jokers (5 + 10 = 15; plus blackboard 10 => 25).
            **{f"j_fill_{i:02d}": _joker_entry(seen=1, picks=1) for i in range(10)},
            "j_pick_only": _joker_entry(seen=0, wins=0, picks=2, used=1),
        }
        consumables = {
            "c_familiar": _consumable_entry(offers=4, picks=2, used=1, seen=2),
            "c_mercury": _consumable_entry(offers=10, picks=5, used=4, seen=4),
            "c_fool": _consumable_entry(offers=5, picks=5, used=2, seen=3),
            "c_base": _consumable_entry(offers=1, picks=1),
        }
        student = {
            "games": 4,
            "card_telemetry": {"jokers": jokers, "consumables": consumables},
        }
        sd = compute_strategic_diversity_scorecard(student)
        jk = sd["jokers"]
        self.assertTrue(jk["available"])
        self.assertEqual(jk["total_joker_run_holdings"], 25)
        self.assertEqual(jk["unique_jokers_used"], 13)
        self.assertEqual(jk["unique_jokers_in_wins"], 2)
        # Top-10 seen_runs: blackboard 10 + baron 5 + 8 single-seen fillers = 23.
        self.assertAlmostEqual(jk["top10_joker_share"], 23.0 / 25.0, places=6)
        self.assertEqual(jk["top_jokers"][0]["key"], "j_blackboard")
        self.assertEqual(jk["top_jokers"][0]["seen_runs"], 10)
        self.assertAlmostEqual(jk["top_jokers"][0]["share"], 10.0 / 25.0, places=6)
        self.assertGreater(jk["joker_entropy_bits"], 0.0)

        cons = sd["consumables"]
        self.assertTrue(cons["available"])
        self.assertEqual(cons["unclassified_keys"], 1)
        spectral = cons["groups"]["Spectral"]
        planet = cons["groups"]["Planet"]
        tarot = cons["groups"]["Tarot"]
        self.assertEqual(spectral["offers"], 4)
        self.assertEqual(spectral["picks"], 2)
        self.assertEqual(spectral["used"], 1)
        self.assertEqual(spectral["unique_cards_picked"], 1)
        self.assertEqual(spectral["unique_cards_used"], 1)
        self.assertAlmostEqual(spectral["offer_pick_rate_pct"], 50.0)
        self.assertAlmostEqual(spectral["use_rate_pct"], 50.0)
        self.assertAlmostEqual(planet["offer_pick_rate_pct"], 50.0)
        self.assertAlmostEqual(planet["use_rate_pct"], 80.0)
        self.assertAlmostEqual(planet["avg_uses_per_run"], 1.0)
        self.assertAlmostEqual(planet["avg_picks_per_run"], 1.25)
        self.assertAlmostEqual(planet["avg_actions_per_run"], 2.25)
        self.assertAlmostEqual(tarot["offer_pick_rate_pct"], 100.0)
        self.assertAlmostEqual(tarot["use_rate_pct"], 40.0)
        self.assertAlmostEqual(tarot["avg_uses_per_run"], 0.5)

    def test_spectator_combat_sell_ratio_prefers_existing_audit(self) -> None:
        from balatro_fsd.diagnostics.strategic_diversity import (
            compute_strategic_diversity_scorecard,
        )

        with_audit = compute_strategic_diversity_scorecard(
            {
                "games": 8,
                "missed_oneshot_audit": {
                    "combat_sell_joker_runs": 2,
                    "combat_sell_joker_count": 3,
                },
                "effort_summary": {"csell_runs": 5, "csell_events": 9},
            }
        )
        spec = with_audit["spectator_quality"]
        self.assertTrue(spec["available"])
        self.assertEqual(spec["source"], "missed_oneshot_audit")
        self.assertEqual(spec["runs_with_combat_sell"], 2)
        self.assertEqual(spec["combat_sell_events"], 3)
        self.assertEqual(spec["total_runs"], 8)
        self.assertAlmostEqual(spec["combat_sell_run_ratio"], 0.25)
        self.assertAlmostEqual(spec["combat_sell_run_pct"], 25.0)

        fallback = compute_strategic_diversity_scorecard(
            {
                "games": 4,
                "effort_summary": {"csell_runs": 3, "csell_events": 5},
            }
        )
        spec2 = fallback["spectator_quality"]
        self.assertEqual(spec2["source"], "effort_summary")
        self.assertAlmostEqual(spec2["combat_sell_run_ratio"], 0.75)
        self.assertEqual(spec2["combat_sell_events"], 5)

    def test_missing_telemetry_availability_and_markdown_fallback(self) -> None:
        from balatro_fsd.diagnostics.strategic_diversity import (
            combine_strategic_diversity_payloads,
            compute_strategic_diversity_scorecard,
            extract_strategic_diversity_scorecard,
            merge_strategic_diversity_inputs,
            render_strategic_diversity_markdown,
        )

        legacy_student = {
            "games": 5,
            "outcomes": [{"seed": "s0", "won": True, "ante": 8}],
            "diagnostic_flags": [],
        }
        sd = compute_strategic_diversity_scorecard(legacy_student)
        self.assertFalse(sd["available"])
        self.assertFalse(sd["winning_hands"]["available"])
        self.assertIsNone(sd["winning_hands"]["normalized_entropy"])
        self.assertFalse(sd["jokers"]["available"])
        self.assertIsNone(sd["jokers"]["unique_jokers_used"])
        self.assertFalse(sd["consumables"]["available"])
        # Unavailable telemetry must not fabricate numeric zeros.
        self.assertIsNone(sd["consumables"]["groups"]["Spectral"]["offers"])
        self.assertIsNone(sd["consumables"]["groups"]["Spectral"]["avg_uses_per_run"])
        self.assertFalse(sd["spectator_quality"]["available"])
        self.assertEqual(sd["diagnostic_flags"], [])

        # Empty but present telemetry is available with genuine zeros.
        present = compute_strategic_diversity_scorecard(
            {
                "games": 2,
                "card_telemetry": {"jokers": {}, "consumables": {}},
                "missed_oneshot_audit": {
                    "combat_sell_joker_runs": 0,
                    "combat_sell_joker_count": 0,
                },
            }
        )
        self.assertTrue(present["jokers"]["available"])
        self.assertEqual(present["jokers"]["unique_jokers_used"], 0)
        self.assertTrue(present["consumables"]["available"])
        self.assertEqual(present["consumables"]["groups"]["Planet"]["used"], 0)
        self.assertIsNone(present["consumables"]["groups"]["Planet"]["use_rate_pct"])
        self.assertTrue(present["spectator_quality"]["available"])
        self.assertEqual(present["spectator_quality"]["combat_sell_run_ratio"], 0.0)

        payload = {"results": {"student": legacy_student}}
        extracted = extract_strategic_diversity_scorecard(payload)
        self.assertFalse(extracted["available"])
        wrapped = {"results": {"student": {**legacy_student, "strategic_diversity": sd}}}
        self.assertEqual(
            extract_strategic_diversity_scorecard(wrapped)["schema"], sd["schema"]
        )

        stage1 = {
            "results": {
                "student": {
                    "games": 3,
                    "outcomes": [{"seed": "a", "won": True, "winning_hand_types": ["Pair"]}],
                    "card_telemetry": {
                        "jokers": {"j_baron": _joker_entry(seen=2, wins=1, picks=2)},
                        "consumables": {
                            "c_mercury": _consumable_entry(offers=4, picks=2, used=1)
                        },
                    },
                    "missed_oneshot_audit": {
                        "combat_sell_joker_runs": 1,
                        "combat_sell_joker_count": 1,
                    },
                }
            }
        }
        stage2 = {
            "results": {
                "student": {
                    "games": 2,
                    "outcomes": [{"seed": "b", "won": True, "winning_hand_types": ["Flush"]}],
                    "card_telemetry": {
                        "jokers": {"j_baron": _joker_entry(seen=1, wins=1, picks=1)},
                        "consumables": {
                            "c_mercury": _consumable_entry(offers=6, picks=3, used=2)
                        },
                    },
                    "missed_oneshot_audit": {
                        "combat_sell_joker_runs": 0,
                        "combat_sell_joker_count": 0,
                    },
                }
            }
        }
        merged_raw = merge_strategic_diversity_inputs([stage1, stage2])
        self.assertEqual(merged_raw["games"], 5)
        self.assertEqual(len(merged_raw["outcomes"]), 2)
        merged = combine_strategic_diversity_payloads([stage1, stage2])
        self.assertEqual(merged["winning_hands"]["total_hands"], 2)
        self.assertEqual(merged["jokers"]["total_joker_run_holdings"], 3)
        self.assertEqual(merged["jokers"]["unique_jokers_in_wins"], 1)
        self.assertEqual(merged["consumables"]["groups"]["Planet"]["offers"], 10)
        self.assertEqual(merged["consumables"]["groups"]["Planet"]["picks"], 5)
        self.assertEqual(merged["consumables"]["groups"]["Planet"]["used"], 3)
        self.assertAlmostEqual(
            merged["spectator_quality"]["combat_sell_run_ratio"], 1.0 / 5.0
        )

        lines = "\n".join(render_strategic_diversity_markdown(sd))
        self.assertIn("## Strategic Diversity Scorecard", lines)
        self.assertIn("warn-only", lines)
        self.assertIn("| Winning hands | available | False |", lines)

    def test_v41_report_integration_additive_and_backward_compatible(self) -> None:
        run_v41 = _load_run_v41()
        from balatro_fsd.diagnostics.strategic_diversity import (
            MONO_BUILD_WARN,
            compute_strategic_diversity_scorecard,
        )

        metrics = {
            "final_cls_e90": 24,
            "cls_to_pool_ratio": 0.78,
            "active_blocks": "5/5",
            "h3_masked_decision_tv": 0.019,
            "missed_oneshot_total": 2000,
            "hl1_fatal": 210,
            "discard_share": 0.75,
            "d1_3_death_pct": 23.0,
            "mean_ante": 5.81,
            "val_ece_pwin_g": 0.036,
            "gold_bench_500_win_pct": 28.4,
        }
        mono = compute_strategic_diversity_scorecard(
            {"games": 1, "won_hand_type_counts": {"Pair": 100}}
        )
        self.assertIn(MONO_BUILD_WARN, mono["diagnostic_flags"])
        with tempfile.TemporaryDirectory() as tmp:
            pilot_dir = Path(tmp) / "pilot"
            summary_p, report_p = run_v41._write_pilot_reports(
                pilot_dir,
                max_segments=2,
                metrics=metrics,
                strategic_diversity=mono,
            )
            report = report_p.read_text(encoding="utf-8")
            self.assertIn("# V41 Pilot Summary (`seg2`)", report)
            self.assertIn("| 1 | `final_cls_e90` | `24` |", report)
            self.assertIn("## Strategic Diversity Scorecard", report)
            self.assertIn("MONO_BUILD_WARN", report)
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            self.assertEqual(summary["schema"], "v41_pilot_summary_v1")
            self.assertIn("strategic_diversity", summary)

            # Legacy call without scorecard preserves previous report shape.
            summary_old, report_old = run_v41._write_pilot_reports(
                Path(tmp) / "pilot_old", max_segments=2, metrics=metrics
            )
            old_text = report_old.read_text(encoding="utf-8")
            self.assertNotIn("Strategic Diversity Scorecard", old_text)
            self.assertNotIn(
                "strategic_diversity",
                json.loads(summary_old.read_text(encoding="utf-8")),
            )

            unseen_dir = Path(tmp) / "eval_unseen"
            unseen_summary = {
                "schema": "v41_unseen_eval_v1",
                "metrics": {"win_rate_pct": 28.0, "mean_ante": 5.8},
                "promotion": {"verdict": "HOLD", "failed_gates": ["mean_ante"]},
            }
            out = run_v41._write_unseen_report(
                unseen_dir, summary=unseen_summary, scorecard=mono
            )
            text = out.read_text(encoding="utf-8")
            self.assertIn("# V41 Unseen Evaluation Report", text)
            self.assertIn("HOLD", text)
            self.assertIn("## Strategic Diversity Scorecard", text)
            self.assertIn("MONO_BUILD_WARN", text)

        # Promotion gate input/verdict ignores additive scorecard fields.
        base_metrics = {
            "win_rate_pct": 28.5,
            "mcnemar_p_vs_v39d": 1e-12,
            "mean_ante": 5.82,
            "d1_3_death_pct": 22.5,
            "val_ece_pwin_g": 0.032,
            "neural_utilization_gate_status": "pass",
            "nan_count": 0,
            "inf_count": 0,
            "refused_actions": 0,
            "softlocks": 0,
            "sla_pass": True,
        }
        base_verdict = run_v41.evaluate_v41_promotion(base_metrics)
        with_sd = run_v41.evaluate_v41_promotion(
            {**base_metrics, "strategic_diversity": mono}
        )
        self.assertEqual(base_verdict, with_sd)
        self.assertEqual(base_verdict["verdict"], "PROMOTE")

    def test_eval_script_attaches_scorecard_result_key(self) -> None:
        source = (ROOT / "scripts" / "eval_token_transformer.py").read_text(
            encoding="utf-8"
        )
        self.assertEqual(
            source.count(
                'result["strategic_diversity"] = compute_strategic_diversity_scorecard(result)'
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
