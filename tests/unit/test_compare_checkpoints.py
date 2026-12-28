"""Unit tests for standard defaults/overrides and the compare_checkpoints scorecard."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from balatro_fsd import cli_presets
from balatro_fsd.diagnostics.eval_diversity import (
    EvalDiversityTracker,
    summarize_diversity,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_cmp_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestStandardDefaults(unittest.TestCase):
    def test_single_source_defaults_and_fighting_spirit_values(self) -> None:
        std = cli_presets.STANDARD_DEFAULTS
        self.assertEqual(std["num_layers"], 4)
        self.assertEqual(std["d_model"], 256)
        self.assertEqual(std["nhead"], 4)
        self.assertEqual(std["policy_head_mode"], "pointer_v1")
        self.assertTrue(std["enable_subset_scorer"])
        self.assertTrue(std["amp_bf16"])
        self.assertEqual(std["gae_lambda_combat"], 0.88)
        self.assertEqual(std["gae_lambda_macro"], 0.975)
        self.assertEqual(std["fdr_mix_ratio"], 0.25)
        self.assertTrue(std["balanced_extraction"])
        self.assertTrue(std["ante_stratified_noncombat"])
        self.assertTrue(std["noncombat_exploration_injection"])
        self.assertEqual(std["noncombat_candidates_m"], 8)
        self.assertTrue(std["pwin_tie_score_ratio"])
        self.assertTrue(std["cps_single_blind_aux"])
        self.assertTrue(std["audit_exit_dataset"])
        self.assertTrue(std["audit_exit_dataset_must_pass"])
        self.assertEqual(
            cli_presets.FIGHTING_SPIRIT_DEFAULTS,
            {
                "loss_terminal_score_coef": 0.01,
                "value_v_min": -0.1,
                "critic_warmup_updates": 2,
                "score_ratio_tie_tau": 0.03,
            },
        )
        for key, value in cli_presets.FIGHTING_SPIRIT_DEFAULTS.items():
            self.assertEqual(std[key], value)

    def test_train_parser_uses_fighting_spirit_defaults_and_opt_out(self) -> None:
        train = _load_script("train_token_ppo")
        parser = train.build_parser()
        args = parser.parse_args(["--stage", "ppo"])
        self.assertEqual(args.stage, "ppo")
        self.assertEqual(
            args.loss_terminal_score_coef,
            cli_presets.FIGHTING_SPIRIT_DEFAULTS["loss_terminal_score_coef"],
        )
        self.assertEqual(
            args.value_v_min,
            cli_presets.FIGHTING_SPIRIT_DEFAULTS["value_v_min"],
        )
        self.assertEqual(
            args.critic_warmup_updates,
            cli_presets.FIGHTING_SPIRIT_DEFAULTS["critic_warmup_updates"],
        )
        self.assertEqual(
            args.score_ratio_tie_tau,
            cli_presets.FIGHTING_SPIRIT_DEFAULTS["score_ratio_tie_tau"],
        )
        self.assertTrue(args.pwin_tie_score_ratio)
        opt_out = parser.parse_args(["--stage", "ppo", "--no-pwin-tie-score-ratio"])
        self.assertFalse(opt_out.pwin_tie_score_ratio)

    def test_pipeline_defaults_and_cli_override_plan(self) -> None:
        pipeline = _load_script("run_v38_pipeline")
        self.assertIs(pipeline.STANDARD_DEFAULTS, cli_presets.STANDARD_DEFAULTS)
        self.assertIs(
            pipeline.FIGHTING_SPIRIT_DEFAULTS, cli_presets.FIGHTING_SPIRIT_DEFAULTS
        )
        plan = pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            gen_tag="v39a",
            preset="v38c-cpu",
            seeds_start=6000,
            num_seeds=2000,
            exit_seed_max_index=7999,
            prev_exit_dataset="artifacts/prev_exit.npz",
            end_segment=6,
            loss_terminal_score_coef=0.01,
            value_v_min=-0.1,
            critic_warmup_updates=2,
            score_ratio_tie_tau=0.03,
            audit_exit_dataset=True,
        )
        self.assertEqual(plan["gen_tag"], "v39a")
        self.assertEqual(plan["parent_ckpt"], "artifacts/parent.pt")
        self.assertEqual(
            plan["paths"]["grvc_train_npz"],
            "artifacts/v39a/grvc_train_6000_7799.npz",
        )
        self.assertEqual(
            plan["paths"]["grvc_val_npz"],
            "artifacts/v39a/grvc_val_7800_7999.npz",
        )
        resolved = plan["resolved"]
        self.assertEqual(resolved["architecture"]["num_layers"], 4)
        self.assertEqual(resolved["architecture"]["d_model"], 256)
        self.assertEqual(resolved["architecture"]["nhead"], 4)
        self.assertEqual(resolved["policy_head_mode"], "pointer_v1")
        self.assertTrue(resolved["amp_bf16"])
        self.assertEqual(resolved["gae_lambda_combat"], 0.88)
        self.assertEqual(resolved["gae_lambda_macro"], 0.975)
        self.assertEqual(resolved["fdr_mix_ratio"], 0.25)
        self.assertTrue(resolved["audit_exit_dataset_must_pass"])
        self.assertTrue(resolved["ante_stratified_noncombat"])
        self.assertTrue(resolved["noncombat_exploration_injection"])
        self.assertEqual(resolved["noncombat_candidates_m"], 8)
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertIn("--ante-stratified-noncombat", review_cmd)
        self.assertIn("--noncombat-exploration-injection", review_cmd)
        self.assertEqual(
            review_cmd[review_cmd.index("--noncombat-candidates-m") + 1], "8"
        )
        self.assertEqual(resolved["end_segment"], 6)
        self.assertEqual(resolved["prev_exit_dataset"], "artifacts/prev_exit.npz")
        self.assertEqual(resolved["loss_terminal_score_coef"], 0.01)
        self.assertEqual(resolved["value_v_min"], -0.1)
        self.assertEqual(resolved["critic_warmup_updates"], 2)
        self.assertEqual(resolved["score_ratio_tie_tau"], 0.03)
        train_cmd = plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(train_cmd[1], "scripts/run_v32a_converge.py")
        self.assertEqual(train_cmd[train_cmd.index("--end-segment") + 1], "6")
        self.assertIn("--extra-train-flag=--loss-terminal-score-coef", train_cmd)
        self.assertIn("--extra-train-flag=0.01", train_cmd)
        self.assertIn(
            "--extra-train-flag=artifacts/prev_exit.npz,"
            "artifacts/v39a/v39a_exit_all_candidates.jsonl",
            train_cmd,
        )
        opt_plan = pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            preset="v38c-cpu",
            ante_stratified_noncombat=False,
            noncombat_exploration_injection=False,
            noncombat_candidates_m=6,
        )
        self.assertFalse(opt_plan["resolved"]["ante_stratified_noncombat"])
        self.assertFalse(opt_plan["resolved"]["noncombat_exploration_injection"])
        self.assertEqual(opt_plan["resolved"]["noncombat_candidates_m"], 6)
        opt_review = opt_plan["stages"][1]["commands"][0]["command"]
        self.assertIn("--no-ante-stratified-noncombat", opt_review)
        self.assertIn("--no-noncombat-exploration-injection", opt_review)
        self.assertEqual(
            opt_review[opt_review.index("--noncombat-candidates-m") + 1], "6"
        )
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", noncombat_candidates_m=1
            )
        # Invalid Fighting-Spirit override values fail fast at plan time.
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", loss_terminal_score_coef=1.0
            )
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", value_v_min=1.0
            )
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", critic_warmup_updates=-1
            )
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", score_ratio_tie_tau=0.0
            )


class TestCompareCheckpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cmp = _load_script("compare_checkpoints")

    def test_parser_defaults_are_cpu_50_games(self) -> None:
        args = self.cmp.build_parser().parse_args(
            ["--baseline-ckpt", "a.pt", "--candidate-ckpt", "b.pt"]
        )
        self.assertEqual(args.seed_prefix, "GOLD_BENCH_")
        self.assertEqual(args.seeds_start, 0)
        self.assertEqual(args.num_seeds, 50)
        self.assertEqual(args.device, "cpu")
        self.assertTrue(args.stop_on_win)
        self.assertFalse(args.promotion_gate)
        self.assertFalse(args.pure_win_promotion)
        self.assertIsNone(args.exit_audit_json)
        self.assertIsNone(args.steering_report)

    def test_diversity_four_metrics_and_tracker(self) -> None:
        summary = summarize_diversity({3: 3, 4: 1}, {1: 2, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1})
        self.assertEqual(summary["unique_jokers_held"], 6)
        self.assertAlmostEqual(summary["top5_joker_share"], 6.0 / 7.0, places=5)
        self.assertAlmostEqual(
            summary["joker_entropy_bits"],
            -(2 / 7 * math.log2(2 / 7) + 5 * (1 / 7 * math.log2(1 / 7))),
            places=5,
        )
        self.assertAlmostEqual(
            summary["action_type_entropy_bits"],
            -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)),
            places=5,
        )
        # End-to-end tracker with synthetic token slots: 2 completed episodes.
        slots = 2
        cat_f = np.zeros((slots, 48 * 7), dtype=np.int64)
        pad_f = np.ones((slots, 49), dtype=np.uint8)
        # Seed 0 sees jokers 11 and 12; seed 1 sees joker 11 only.
        for row, joker_ids in enumerate(((11, 12), (11,))):
            for j, jid in enumerate(joker_ids):
                token = 1 + 16 + j
                pad_f[row, token] = 0
                cat_f[row, 16 * 7 + j * 7] = jid
        tracker = EvalDiversityTracker()
        tracker.record_batch(
            ["GOLD_BENCH_0", "GOLD_BENCH_1"],
            np.asarray([3, 4], dtype=np.int64),
            cat_f=cat_f,
            pad_f=pad_f,
        )
        tracker.record_batch(
            ["GOLD_BENCH_0", "GOLD_BENCH_1"],
            np.asarray([3, 4], dtype=np.int64),
            cat_f=cat_f,
            pad_f=pad_f,
        )
        div = tracker.finalize(
            [
                {"seed": "GOLD_BENCH_0", "won": False, "ante": 2},
                {"seed": "GOLD_BENCH_1", "won": False, "ante": 3},
            ]
        )
        self.assertTrue(div["available"])
        self.assertEqual(div["unique_jokers_held"], 2)
        self.assertAlmostEqual(div["top5_joker_share"], 1.0, places=6)
        self.assertAlmostEqual(div["joker_entropy_bits"], 0.918296, places=5)
        self.assertAlmostEqual(div["action_type_entropy_bits"], 1.0, places=6)
        # Incomplete seeds are excluded by completed-episode filtering.
        tracker2 = EvalDiversityTracker()
        tracker2.record_batch(
            ["GOLD_BENCH_0", "GOLD_BENCH_1"],
            np.asarray([3, 4], dtype=np.int64),
            cat_f=cat_f,
            pad_f=pad_f,
        )
        partial = tracker2.finalize([{"seed": "GOLD_BENCH_0", "won": False}])
        self.assertEqual(partial["action_count_total"], 1)
        self.assertEqual(partial["unique_jokers_held"], 2)

    def _gate_result(
        self,
        *,
        win_rate_pct: float,
        mean_ante: float = 5.0,
        effort_retained: float = 0.5,
        joker_drop: float = 0.2,
        csell_ratio: float = 0.1,
        unique_jokers: int = 10,
        joker_entropy: float = 2.5,
        top5_share: float = 0.5,
        action_entropy: float = 3.0,
        games: int = 500,
        seed_prefix: str = "TEST_CMP_",
        wins: int | None = None,
    ) -> dict[str, object]:
        n_wins = (
            int(wins)
            if wins is not None
            else int(round(win_rate_pct * games / 100.0))
        )
        seed_outcomes = [
            {
                "seed": f"{seed_prefix}{idx}",
                "won": idx < n_wins,
                "ante": 8.0 if idx < n_wins else 2.0,
            }
            for idx in range(games)
        ]
        safety = {
            "refused_actions": 0,
            "softlocks": 0,
            "truncated_games": 0,
            "nan_count": 0,
            "inf_count": 0,
            "guard_overrides": 0,
            "latency_p95_ms": 5.0,
            "sla": {
                "name": "latency_p95_ms",
                "budget_ms": 100.0,
                "observed_ms": 5.0,
                "passed": True,
            },
            "sla_passed": True,
        }
        return {
            "games": games,
            "wins": n_wins,
            "losses": games - n_wins,
            "win_rate_pct": win_rate_pct,
            "mean_ante": mean_ante,
            "d1_3_count": 10,
            "d1_3_ratio": 0.2,
            "d1_3_pct": 20.0,
            "csell_events": 5,
            "csell_runs": 5,
            "csell_run_ratio": csell_ratio,
            "csell_run_pct": csell_ratio * 100.0,
            "effort_metrics": {
                "final_blind_score_ratio": {
                    "count": 300,
                    "mean": 0.5,
                    "median": 0.5,
                    "lt_0.5_ratio": 0.5,
                },
                "final_hand_effort_current": {
                    "count": 300,
                    "mean": 0.5,
                    "median": 0.5,
                    "lt_0.5_ratio": 0.5,
                },
                "final_hand_effort_retained": {
                    "count": 300,
                    "mean": effort_retained,
                    "median": effort_retained,
                    "lt_0.5_ratio": 0.5,
                },
                "joker_count_drop": {
                    "count": 300,
                    "mean": joker_drop,
                    "median": joker_drop,
                    "lt_0.5_ratio": 0.5,
                },
            },
            "diversity": {
                "available": True,
                "unique_jokers_held": unique_jokers,
                "joker_entropy_bits": joker_entropy,
                "top5_joker_share": top5_share,
                "action_type_entropy_bits": action_entropy,
            },
            "seed_outcomes": seed_outcomes,
            "safety": safety,
            **safety,
        }

    def test_promotion_gate_promote_hold_reject(self) -> None:
        base = self._gate_result(win_rate_pct=40.0)
        promote_cand = self._gate_result(
            win_rate_pct=42.0,
            mean_ante=5.1,
            effort_retained=0.52,
            joker_drop=0.18,
            csell_ratio=0.09,
            unique_jokers=10,
            joker_entropy=2.6,
            top5_share=0.48,
        )
        promote = self.cmp.evaluate_promotion_gate(base, promote_cand)
        self.assertEqual(promote["verdict"], "PROMOTE", promote)
        axes = {axis["axis"] for axis in promote["axes"]}
        self.assertTrue(
            {"growth", "statistics", "dignity", "diversity", "safety"} <= axes
        )
        table = self.cmp.format_promotion_gate(promote)
        self.assertIn("Promotion Gate", table)
        self.assertIn("PROMOTE", table)
        self.assertIn("PASS", table)
        self.assertIn("Exact paired McNemar", table)
        self.assertIn("Wilson 95% CI", table)
        stats = promote["statistics"]
        self.assertTrue(stats["sample_size_ok"])
        self.assertTrue(stats["paired_mcnemar"]["available"])
        self.assertEqual(stats["paired_mcnemar"]["discordant_pairs"], 10)
        self.assertAlmostEqual(
            stats["paired_mcnemar"]["exact_p_value"], 0.001953125, places=9
        )
        self.assertTrue(stats["wilson_95"]["available"])

        hold_cand = self._gate_result(win_rate_pct=38.5, mean_ante=5.0)
        hold = self.cmp.evaluate_promotion_gate(base, hold_cand)
        self.assertEqual(hold["verdict"], "HOLD", hold)
        self.assertTrue(
            any(c["status"] == "WARN" for c in hold["axes"][0]["checks"])
        )

        reject_cand = self._gate_result(
            win_rate_pct=30.0,
            mean_ante=4.9,
            unique_jokers=4,
            joker_entropy=1.0,
            top5_share=0.9,
        )
        reject = self.cmp.evaluate_promotion_gate(base, reject_cand)
        self.assertEqual(reject["verdict"], "REJECT", reject)
        self.assertTrue(
            any(
                c["status"] == "FAIL"
                for axis in reject["axes"]
                for c in axis["checks"]
            )
        )

        # Dignity/diversity-only failure also rejects even with growing win rate.
        collapse_cand = self._gate_result(
            win_rate_pct=45.0,
            effort_retained=0.30,
            csell_ratio=0.30,
            unique_jokers=5,
            joker_entropy=1.2,
        )
        collapse = self.cmp.evaluate_promotion_gate(base, collapse_cand)
        self.assertEqual(collapse["verdict"], "REJECT", collapse)

    def test_pure_win_promotion_downgrades_dignity_to_diagnostic(self) -> None:
        base = self._gate_result(win_rate_pct=40.0)
        v39b_like = self._gate_result(
            win_rate_pct=42.0,
            mean_ante=5.1,
            effort_retained=0.30,
            joker_drop=1.041,
            csell_ratio=0.518,
            unique_jokers=10,
            joker_entropy=2.6,
            top5_share=0.48,
        )
        strict = self.cmp.evaluate_promotion_gate(base, v39b_like)
        self.assertEqual(strict["verdict"], "REJECT", strict)
        self.assertFalse(strict["pure_win_promotion"])
        self.assertEqual(strict["diagnostic_checks"], 0)
        strict_dignity = next(
            a for a in strict["axes"] if a["axis"] == "dignity"
        )
        self.assertEqual(strict_dignity["status"], "FAIL")
        self.assertFalse(strict_dignity["diagnostic_only"])
        self.assertTrue(
            any(c["status"] == "FAIL" for c in strict_dignity["checks"])
        )

        pure = self.cmp.evaluate_promotion_gate(
            base, v39b_like, pure_win_promotion=True
        )
        self.assertEqual(pure["verdict"], "PROMOTE", pure)
        self.assertTrue(pure["pure_win_promotion"])
        self.assertGreater(pure["diagnostic_checks"], 0)
        self.assertTrue(pure["diagnostic_reasons"])
        dignity = next(a for a in pure["axes"] if a["axis"] == "dignity")
        self.assertEqual(dignity["status"], "DIAGNOSTIC")
        self.assertTrue(dignity["diagnostic_only"])
        self.assertTrue(dignity["pure_win_promotion"])
        non_pass = [
            c for c in dignity["checks"] if c["status"] != "PASS"
        ]
        self.assertTrue(non_pass)
        for check in non_pass:
            self.assertEqual(check["status"], "DIAGNOSTIC")
            self.assertEqual(check["raw_status"], "FAIL")
            self.assertTrue(check["diagnostic_only"])
            self.assertIn("[pure-win diagnostic-only]", check["reason"])
        named = {c["name"]: c for c in dignity["checks"]}
        for name in (
            "final_hand_effort_retained",
            "joker_count_drop",
            "csell_run_ratio",
        ):
            self.assertEqual(named[name]["status"], "DIAGNOSTIC")
        table = self.cmp.format_promotion_gate(pure)
        self.assertIn("Pure-win promotion: **ON**", table)
        self.assertIn("DIAGNOSTIC", table)
        self.assertIn("diagnostic:", table)

        # Missing effort metrics are also diagnostic-only under pure-win.
        missing_effort = dict(v39b_like)
        missing_effort["effort_metrics"] = {}
        self.assertEqual(
            self.cmp.evaluate_promotion_gate(base, missing_effort)["verdict"],
            "REJECT",
        )
        pure_missing = self.cmp.evaluate_promotion_gate(
            base, missing_effort, pure_win_promotion=True
        )
        self.assertEqual(pure_missing["verdict"], "PROMOTE", pure_missing)
        pure_dignity_missing = next(
            a for a in pure_missing["axes"] if a["axis"] == "dignity"
        )
        self.assertTrue(
            all(
                c["status"] == "DIAGNOSTIC"
                for c in pure_dignity_missing["checks"]
                if c["name"] != "csell_run_ratio"
            )
        )

        # Safety remains a hard fail even with --pure-win-promotion.
        bad_safe = dict(v39b_like)
        safety = dict(v39b_like["safety"])
        safety["softlocks"] = 1
        safety["truncated_games"] = 1
        bad_safe["safety"] = safety
        bad_safe["softlocks"] = 1
        bad_safe["truncated_games"] = 1
        pure_safety_fail = self.cmp.evaluate_promotion_gate(
            base, bad_safe, pure_win_promotion=True
        )
        self.assertEqual(pure_safety_fail["verdict"], "REJECT", pure_safety_fail)
        safety_axis = next(
            a for a in pure_safety_fail["axes"] if a["axis"] == "safety"
        )
        self.assertEqual(safety_axis["status"], "FAIL")

        # Other axes (growth/diversity) still reject even with pure-win flag.
        low_growth = self._gate_result(
            win_rate_pct=30.0,
            effort_retained=0.30,
            joker_drop=1.041,
            csell_ratio=0.518,
        )
        self.assertEqual(
            self.cmp.evaluate_promotion_gate(
                base, low_growth, pure_win_promotion=True
            )["verdict"],
            "REJECT",
        )
        low_diversity = self._gate_result(
            win_rate_pct=45.0,
            effort_retained=0.30,
            joker_drop=1.041,
            csell_ratio=0.518,
            unique_jokers=4,
            joker_entropy=1.0,
            top5_share=0.9,
        )
        self.assertEqual(
            self.cmp.evaluate_promotion_gate(
                base, low_diversity, pure_win_promotion=True
            )["verdict"],
            "REJECT",
        )

        # CLI flag wiring: strict rejects (exit 3), pure-win promotes (exit 0).
        argv = [
            "--baseline-ckpt",
            "base.pt",
            "--candidate-ckpt",
            "cand.pt",
            "--seed-prefix",
            "UNSEEN_",
            "--seeds-start",
            "20000",
            "--num-seeds",
            "500",
            "--promotion-gate",
            "--json",
        ]
        with mock.patch.object(
            self.cmp, "evaluate_checkpoint", side_effect=[base, v39b_like]
        ):
            strict_buf = io.StringIO()
            with contextlib.redirect_stdout(strict_buf):
                rc_strict = self.cmp.main(argv)
        self.assertEqual(rc_strict, 3)
        strict_payload = json.loads(strict_buf.getvalue())
        self.assertEqual(strict_payload["promotion_gate"]["verdict"], "REJECT")
        self.assertFalse(strict_payload["promotion_gate"]["pure_win_promotion"])
        with mock.patch.object(
            self.cmp, "evaluate_checkpoint", side_effect=[base, v39b_like]
        ):
            pure_buf = io.StringIO()
            with contextlib.redirect_stdout(pure_buf):
                rc_pure = self.cmp.main([*argv, "--pure-win-promotion"])
        self.assertEqual(rc_pure, 0)
        pure_payload = json.loads(pure_buf.getvalue())
        self.assertEqual(pure_payload["promotion_gate"]["verdict"], "PROMOTE")
        self.assertTrue(pure_payload["promotion_gate"]["pure_win_promotion"])
        self.assertEqual(
            pure_payload["promotion_gate"]["diagnostic_checks"],
            pure["diagnostic_checks"],
        )

    def test_wilson_and_paired_mcnemar_numerical_correctness(self) -> None:
        ci = self.cmp.wilson_confidence_interval(40, 100)
        self.assertAlmostEqual(ci["proportion"], 0.4, places=6)
        self.assertAlmostEqual(ci["low"], 0.3094012864, places=6)
        self.assertAlmostEqual(ci["high"], 0.4979974132, places=6)
        self.assertAlmostEqual(ci["low_pct"], 30.9401, places=3)
        self.assertAlmostEqual(ci["high_pct"], 49.7997, places=3)
        ci500 = self.cmp.wilson_confidence_interval(200, 500)
        self.assertAlmostEqual(ci500["low_pct"], 35.7979, places=3)
        self.assertAlmostEqual(ci500["high_pct"], 44.3546, places=3)
        ci_edge = self.cmp.wilson_confidence_interval(0, 500)
        self.assertEqual(ci_edge["low"], 0.0)
        self.assertAlmostEqual(ci_edge["high_pct"], 0.7624, places=3)

        self.assertEqual(self.cmp.mcnemar_exact_p_value(0, 0), 1.0)
        self.assertAlmostEqual(
            self.cmp.mcnemar_exact_p_value(1, 9), 22.0 / 1024.0, places=9
        )
        self.assertAlmostEqual(
            self.cmp.mcnemar_exact_p_value(2, 0), 0.5, places=9
        )
        self.assertEqual(self.cmp.mcnemar_exact_p_value(5, 5), 1.0)
        # Discordant totals >= 1024 must not overflow float(2**total).
        self.assertEqual(self.cmp.mcnemar_exact_p_value(512, 512), 1.0)
        self.assertEqual(self.cmp.mcnemar_exact_p_value(600, 600), 1.0)
        self.assertEqual(self.cmp.mcnemar_exact_p_value(1000, 1000), 1.0)
        for b, c in ((1200, 0), (100, 1100), (900, 300), (1024, 1)):
            with self.subTest(b=b, c=c):
                p = self.cmp.mcnemar_exact_p_value(b, c)
                self.assertIsInstance(p, float)
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

        base = self._gate_result(win_rate_pct=40.0)
        cand = self._gate_result(win_rate_pct=42.0)
        stats = self.cmp.compute_promotion_statistics(base, cand)
        mcn = stats["paired_mcnemar"]
        self.assertEqual(mcn["n11_both_win"], 200)
        self.assertEqual(mcn["n01_baseline_loss_candidate_win"], 10)
        self.assertEqual(mcn["n10_baseline_win_candidate_loss"], 0)
        self.assertEqual(mcn["n00_both_lose"], 290)
        self.assertEqual(mcn["discordant_pairs"], 10)
        delta = stats["wilson_95"]["paired_delta"]
        self.assertAlmostEqual(delta["delta_pp"], 2.0, places=4)
        self.assertLessEqual(delta["low"], delta["proportion"])
        self.assertGreaterEqual(delta["high"], delta["proportion"])
        self.assertAlmostEqual(delta["low_pp"], 0.7712, places=3)
        self.assertAlmostEqual(delta["high_pp"], 3.2314, places=3)

    def test_promotion_gate_requires_500_games_and_rejects_missing_metrics(self) -> None:
        base = self._gate_result(win_rate_pct=40.0)
        cand = self._gate_result(win_rate_pct=42.0)
        small_base = self._gate_result(win_rate_pct=40.0, games=50)
        small_cand = self._gate_result(win_rate_pct=42.0, games=50)
        small_gate = self.cmp.evaluate_promotion_gate(small_base, small_cand)
        self.assertEqual(small_gate["verdict"], "REJECT", small_gate)
        sample_check = next(
            c
            for axis in small_gate["axes"]
            for c in axis["checks"]
            if c["name"] == "sample_size_min_500"
        )
        self.assertEqual(sample_check["status"], "FAIL")

        # CLI fail-fast rejects <500 games before any checkpoint evaluation.
        with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = self.cmp.main(
                    [
                        "--baseline-ckpt",
                        "base.pt",
                        "--candidate-ckpt",
                        "cand.pt",
                        "--seed-prefix",
                        "UNSEEN_",
                        "--seeds-start",
                        "20000",
                        "--num-seeds",
                        "499",
                        "--promotion-gate",
                    ]
                )
        self.assertEqual(rc, 2)
        eval_mock.assert_not_called()
        self.assertIn("500", err.getvalue())

        # Missing effort/dignity metrics -> hard REJECT (not WARN/SKIP).
        missing_effort = dict(cand)
        missing_effort["effort_metrics"] = {}
        gate = self.cmp.evaluate_promotion_gate(base, missing_effort)
        self.assertEqual(gate["verdict"], "REJECT", gate)
        dignity = next(a for a in gate["axes"] if a["axis"] == "dignity")
        effort_checks = {
            c["name"]: c["status"]
            for c in dignity["checks"]
            if c["name"] != "csell_run_ratio"
        }
        self.assertEqual(set(effort_checks), set(self.cmp.EFFORT_METRICS))
        self.assertTrue(all(s == "FAIL" for s in effort_checks.values()))
        # Missing csell_run_ratio is also hard FAIL.
        missing_csell_base = dict(base)
        missing_csell_cand = dict(cand)
        missing_csell_base.pop("csell_run_ratio", None)
        missing_csell_cand.pop("csell_run_ratio", None)
        csell_gate = self.cmp.evaluate_promotion_gate(
            missing_csell_base, missing_csell_cand
        )
        self.assertEqual(csell_gate["verdict"], "REJECT", csell_gate)
        csell_check = next(
            c
            for a in csell_gate["axes"]
            if a["axis"] == "dignity"
            for c in a["checks"]
            if c["name"] == "csell_run_ratio"
        )
        self.assertEqual(csell_check["status"], "FAIL")

        partial_effort = dict(cand)
        partial_metrics = dict(cand["effort_metrics"])
        partial_metrics["final_hand_effort_retained"] = {
            "count": 0,
            "mean": None,
            "median": None,
            "lt_0.5_ratio": None,
        }
        partial_effort["effort_metrics"] = partial_metrics
        gate = self.cmp.evaluate_promotion_gate(base, partial_effort)
        self.assertEqual(gate["verdict"], "REJECT", gate)
        retained = next(
            c
            for a in gate["axes"]
            if a["axis"] == "dignity"
            for c in a["checks"]
            if c["name"] == "final_hand_effort_retained"
        )
        self.assertEqual(retained["status"], "FAIL")

        # Missing safety metrics -> hard REJECT.
        for field in (
            "refused_actions",
            "softlocks",
            "truncated_games",
            "nan_count",
            "inf_count",
        ):
            with self.subTest(field=field):
                no_safety = dict(cand)
                safety = dict(cand["safety"])
                drop_fields = (
                    ("softlocks", "truncated_games")
                    if field in ("softlocks", "truncated_games")
                    else (field,)
                )
                for drop in drop_fields:
                    safety.pop(drop, None)
                    no_safety.pop(drop, None)
                no_safety["safety"] = safety
                gate = self.cmp.evaluate_promotion_gate(base, no_safety)
                self.assertEqual(gate["verdict"], "REJECT", gate)
                safety_axis = next(
                    a for a in gate["axes"] if a["axis"] == "safety"
                )
                self.assertTrue(
                    any(c["status"] == "FAIL" for c in safety_axis["checks"])
                )

        # Alias bypass forbidden: leaving one softlocks/truncated alias is not enough.
        for missing_alias, kept_alias in (
            ("softlocks", "truncated_games"),
            ("truncated_games", "softlocks"),
        ):
            with self.subTest(missing_alias=missing_alias):
                no_alias = dict(cand)
                safety = dict(cand["safety"])
                safety.pop(missing_alias, None)
                no_alias["safety"] = safety
                no_alias.pop(missing_alias, None)
                self.assertIn(kept_alias, safety)
                gate = self.cmp.evaluate_promotion_gate(base, no_alias)
                self.assertEqual(gate["verdict"], "REJECT", gate)
                check = next(
                    c
                    for a in gate["axes"]
                    if a["axis"] == "safety"
                    for c in a["checks"]
                    if c["name"] == "softlocks_truncated"
                )
                self.assertEqual(check["status"], "FAIL")
                self.assertIn("alias bypass", check["reason"])

        # Nonzero safety values -> hard REJECT.
        for field, value in (
            ("refused_actions", 1),
            ("softlocks", 1),
            ("truncated_games", 1),
            ("nan_count", 1),
            ("inf_count", 1),
        ):
            with self.subTest(field=field, value=value):
                bad_safety = dict(cand)
                safety = dict(cand["safety"])
                safety[field] = value
                bad_safety["safety"] = safety
                bad_safety[field] = value
                gate = self.cmp.evaluate_promotion_gate(base, bad_safety)
                self.assertEqual(gate["verdict"], "REJECT", gate)
                safety_axis = next(
                    a for a in gate["axes"] if a["axis"] == "safety"
                )
                self.assertTrue(
                    any(c["status"] == "FAIL" for c in safety_axis["checks"])
                )

        # SLA failure where fields exist -> FAIL.
        for field, value in (
            ("sla_passed", False),
            ("latency_p95_ms", 150.0),
            ("sla", {"name": "latency_p95_ms", "budget_ms": 100.0,
                     "observed_ms": 150.0, "passed": False}),
        ):
            with self.subTest(field=field, value=value):
                bad_sla = dict(cand)
                safety = dict(cand["safety"])
                safety[field] = value
                bad_sla["safety"] = safety
                gate = self.cmp.evaluate_promotion_gate(base, bad_sla)
                self.assertEqual(gate["verdict"], "REJECT", gate)
                sla_check = next(
                    c
                    for a in gate["axes"]
                    if a["axis"] == "safety"
                    for c in a["checks"]
                    if c["name"] == "sla"
                )
                self.assertEqual(sla_check["status"], "FAIL")

        # Missing required latency SLA must hard FAIL, never SKIP/PROMOTE.
        def _without_fields(result, *fields):
            out = dict(result)
            safety = dict(result["safety"])
            for key in fields:
                safety.pop(key, None)
                out.pop(key, None)
            out["safety"] = safety
            return out

        for fields in (
            ("latency_p95_ms",),
            ("latency_p95_ms", "sla", "sla_passed"),
        ):
            with self.subTest(missing_fields=fields):
                no_sla = _without_fields(cand, *fields)
                gate = self.cmp.evaluate_promotion_gate(base, no_sla)
                self.assertEqual(gate["verdict"], "REJECT", gate)
                sla_check = next(
                    c
                    for a in gate["axes"]
                    if a["axis"] == "safety"
                    for c in a["checks"]
                    if c["name"] == "sla"
                )
                self.assertEqual(sla_check["status"], "FAIL")
                self.assertNotEqual(sla_check["status"], "SKIP")
                self.assertIn("missing", sla_check["reason"])

        safe_gate = self.cmp.evaluate_promotion_gate(base, cand)
        safety_axis = next(
            a for a in safe_gate["axes"] if a["axis"] == "safety"
        )
        self.assertTrue(
            all(c["status"] in ("PASS", "FAIL") for c in safety_axis["checks"])
        )

    def test_promotion_gate_aux_files_and_main_output(self) -> None:
        base = self._gate_result(win_rate_pct=40.0)
        cand = self._gate_result(win_rate_pct=41.0)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            audit_path = tmp / "exit_audit.json"
            audit_path.write_text(
                json.dumps(
                    {
                        "status": "PASS",
                        "checks": {
                            "teacher_student_gap": {
                                "available": True,
                                "mean_pwin_gain": 0.05,
                                "non_top1_override_rate": 0.8,
                            }
                        },
                        "warnings": [],
                    }
                ),
                encoding="utf-8",
            )
            steering_path = tmp / "steering_report.txt"
            steering_path.write_text(
                "\n".join(
                    [
                        "=== v32a Convergence Steering Report ===",
                        (
                            "Seg | BEST | White% (Ante) | Gold%  (Ante) | "
                            "D1-3% D4-5% D6-7% A7->W% | mEnt sEnt pEnt shM "
                            "shopEnt packEnt | m1sM% hl1F cSell clsE90 polE90 "
                            "valE90 clsR bsCos | dorm% evB evS valECE valECEp | "
                            "fdrEp fdrW% | beta lr kl1 preEV vf valM | s/cyc "
                            "col_s | Flags"
                        ),
                        (
                            "  2 |  *   |  90.0% (8.10) |  35.0% (5.50) | "
                            "20.0 20.0 10.0 90.0 | 0.3 1.0 0.08 1.5 0.50 0.20 | "
                            "93.0 200 500 9 18 20 0.47 0.87 | 1.0 0.92 0.91 "
                            "0.18 0.21 | 7000 15.0 | 0.0000 1.00e-05 0.000 0.92 "
                            "4.3 0.32 | 8.0 6.7 | CLS_COLLAPSE"
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            gate = self.cmp.evaluate_promotion_gate(
                base,
                cand,
                exit_audit_json=audit_path,
                steering_report=steering_path,
            )
            self.assertEqual(gate["verdict"], "PROMOTE", gate)
            aux_axis = gate["axes"][-1]
            self.assertEqual(aux_axis["axis"], "aux_health")
            self.assertEqual(aux_axis["status"], "PASS")
            # Corrupt / fail audit turns auxiliary axis FAIL -> REJECT.
            audit_path.write_text(
                json.dumps({"status": "FAIL", "checks": {}, "warnings": []}),
                encoding="utf-8",
            )
            bad = self.cmp.evaluate_promotion_gate(
                base,
                cand,
                exit_audit_json=audit_path,
                steering_report=steering_path,
            )
            self.assertEqual(bad["verdict"], "REJECT", bad)
            # main() --promotion-gate JSON path prints gate payload and returns 3.
            with mock.patch.object(
                self.cmp, "evaluate_checkpoint", side_effect=[base, cand]
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = self.cmp.main(
                        [
                            "--baseline-ckpt",
                            "base.pt",
                            "--candidate-ckpt",
                            "cand.pt",
                            "--seed-prefix",
                            "UNSEEN_",
                            "--seeds-start",
                            "20000",
                            "--num-seeds",
                            "500",
                            "--promotion-gate",
                            "--exit-audit-json",
                            str(audit_path),
                            "--json",
                        ]
                    )
            self.assertEqual(rc, 3)
            payload = json.loads(buf.getvalue())
            self.assertIn("promotion_gate", payload)
            self.assertEqual(payload["promotion_gate"]["verdict"], "REJECT")
            self.assertIn("statistics", payload["promotion_gate"])

    def test_promotion_gate_exit_codes_and_seed_registry_wiring(self) -> None:
        base = self._gate_result(win_rate_pct=40.0)
        promote_cand = self._gate_result(
            win_rate_pct=42.0,
            mean_ante=5.1,
            effort_retained=0.52,
            joker_drop=0.18,
            csell_ratio=0.09,
            unique_jokers=10,
            joker_entropy=2.6,
            top5_share=0.48,
        )
        hold_cand = self._gate_result(win_rate_pct=38.5, mean_ante=5.0)
        argv = [
            "--baseline-ckpt",
            "base.pt",
            "--candidate-ckpt",
            "cand.pt",
            "--seed-prefix",
            "UNSEEN_",
            "--seeds-start",
            "20000",
            "--num-seeds",
            "500",
            "--promotion-gate",
        ]
        with mock.patch.object(
            self.cmp, "evaluate_checkpoint", side_effect=[base, promote_cand]
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_promote = self.cmp.main(argv)
        self.assertEqual(rc_promote, 0)
        self.assertIn("PROMOTE", buf.getvalue())
        with mock.patch.object(
            self.cmp, "evaluate_checkpoint", side_effect=[base, hold_cand]
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_hold = self.cmp.main([*argv, "--json"])
        self.assertEqual(rc_hold, 3)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["promotion_gate"]["verdict"], "HOLD")

        # Retired historical EXIT_TRAIN_16000..16499 unseen window is rejected.
        with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc_hist = self.cmp.main(
                    [
                        "--baseline-ckpt",
                        "base.pt",
                        "--candidate-ckpt",
                        "cand.pt",
                        "--seed-prefix",
                        "EXIT_TRAIN_",
                        "--seeds-start",
                        "16000",
                        "--num-seeds",
                        "500",
                        "--promotion-gate",
                    ]
                )
        self.assertEqual(rc_hist, 2)
        eval_mock.assert_not_called()
        self.assertIn("UNSEEN_", err.getvalue())

        # UNSEEN_ window overlapping reserved EXIT_TRAIN range is rejected.
        with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc_overlap = self.cmp.main(
                    [
                        "--baseline-ckpt",
                        "base.pt",
                        "--candidate-ckpt",
                        "cand.pt",
                        "--seed-prefix",
                        "UNSEEN_",
                        "--seeds-start",
                        "0",
                        "--num-seeds",
                        "500",
                        "--promotion-gate",
                    ]
                )
        self.assertEqual(rc_overlap, 2)
        eval_mock.assert_not_called()
        self.assertIn("overlaps", err.getvalue())

    def test_promotion_gate_strict_namespace_and_persistent_state(self) -> None:
        from balatro_fsd.review.seed_registry import (
            UNSEEN_OFFICIAL_WINDOW_NAME,
            lookup_seed_window,
            reserve_unseen_window_in_state,
        )

        base = self._gate_result(win_rate_pct=40.0)
        promote_cand = self._gate_result(
            win_rate_pct=42.0,
            mean_ante=5.1,
            effort_retained=0.52,
            joker_drop=0.18,
            csell_ratio=0.09,
            unique_jokers=10,
            joker_entropy=2.6,
            top5_share=0.48,
        )
        base_argv = [
            "--baseline-ckpt",
            "base.pt",
            "--candidate-ckpt",
            "cand.pt",
            "--num-seeds",
            "500",
            "--promotion-gate",
        ]

        # Gate-time strict namespace/window contract rejects legacy/arbitrary/
        # unregistered/sub-window/reserved-overlap selections before eval.
        for prefix, start, needle in (
            ("", 20000, "dedicated UNSEEN_"),
            ("TEST_CMP_", 20000, "dedicated UNSEEN_"),
            ("GOLD_BENCH_", 0, "dedicated UNSEEN_"),
            ("EXIT_TRAIN_", 6000, "dedicated UNSEEN_"),
            ("UNSEEN_", 20500, "not registered"),
            ("UNSEEN_", 18000, "overlaps"),
            ("UNSEEN_", 0, "overlaps"),
        ):
            with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = self.cmp.main(
                        [
                            *base_argv,
                            "--seed-prefix",
                            prefix,
                            "--seeds-start",
                            str(start),
                        ]
                    )
            with self.subTest(prefix=prefix, start=start):
                self.assertEqual(rc, 2)
                eval_mock.assert_not_called()
                self.assertIn(needle, err.getvalue())

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state = tmp / "unseen_registry_state.json"
            argv = [
                *base_argv,
                "--seed-prefix",
                "UNSEEN_",
                "--seeds-start",
                "20000",
                "--unseen-registry-state",
                str(state),
            ]
            with mock.patch.object(
                self.cmp, "evaluate_checkpoint", side_effect=[base, promote_cand]
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = self.cmp.main([*argv, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["promotion_gate"]["verdict"], "PROMOTE")
            self.assertEqual(
                payload["promotion_gate"]["registry_state"]["window"],
                UNSEEN_OFFICIAL_WINDOW_NAME,
            )
            self.assertTrue(state.exists())
            state_payload = json.loads(state.read_text(encoding="utf-8"))
            used_names = {
                w["name"]
                for w in state_payload["windows"]
                if w["status"] == "used"
            }
            self.assertEqual(used_names, {UNSEEN_OFFICIAL_WINDOW_NAME})
            # Default in-code registry is never mutated by CLI state runs.
            self.assertEqual(
                lookup_seed_window(UNSEEN_OFFICIAL_WINDOW_NAME)["status"],
                "reserved",
            )

            # Reusing the used official window in same state file fails fast.
            before = state.read_bytes()
            with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_reuse = self.cmp.main([*argv, "--json"])
            self.assertEqual(rc_reuse, 2)
            eval_mock.assert_not_called()
            self.assertIn("used", err.getvalue())
            self.assertEqual(state.read_bytes(), before)

            # Reserve next fresh UNSEEN window in persistent state; existing
            # used official entry is preserved (no-clobber) and new window runs.
            reserve_unseen_window_in_state(
                state, "unseen_500_v2", 20500, 500, reason="v2"
            )
            argv_v2 = [
                "--baseline-ckpt",
                "base.pt",
                "--candidate-ckpt",
                "cand.pt",
                "--seed-prefix",
                "UNSEEN_",
                "--seeds-start",
                "20500",
                "--num-seeds",
                "500",
                "--promotion-gate",
                "--unseen-registry-state",
                str(state),
                "--json",
            ]
            with mock.patch.object(
                self.cmp, "evaluate_checkpoint", side_effect=[base, promote_cand]
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc_v2 = self.cmp.main(argv_v2)
            self.assertEqual(rc_v2, 0)
            state_payload2 = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(
                {
                    w["name"]
                    for w in state_payload2["windows"]
                    if w["status"] == "used"
                },
                {UNSEEN_OFFICIAL_WINDOW_NAME, "unseen_500_v2"},
            )

            # Failed evaluation does not create/mutate state file.
            fresh_state = tmp / "failed_state.json"
            with mock.patch.object(
                self.cmp,
                "evaluate_checkpoint",
                side_effect=ValueError("simulated eval failure"),
            ):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_fail = self.cmp.main(
                        [
                            *base_argv,
                            "--seed-prefix",
                            "UNSEEN_",
                            "--seeds-start",
                            "20000",
                            "--unseen-registry-state",
                            str(fresh_state),
                        ]
                    )
            self.assertEqual(rc_fail, 2)
            self.assertFalse(fresh_state.exists())

            # Invalid state file rejected and never overwritten.
            bad_state = tmp / "bad_state.json"
            bad_state.write_text("{bad-json", encoding="utf-8")
            with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc_bad = self.cmp.main(
                        [
                            *base_argv,
                            "--seed-prefix",
                            "UNSEEN_",
                            "--seeds-start",
                            "20000",
                            "--unseen-registry-state",
                            str(bad_state),
                        ]
                    )
            self.assertEqual(rc_bad, 2)
            eval_mock.assert_not_called()
            self.assertEqual(bad_state.read_text(encoding="utf-8"), "{bad-json")

        # Non-promotion legacy comparisons stay backward compatible.
        for prefix, start in (
            ("GOLD_BENCH_", 0),
            ("TEST_CMP_", 0),
            ("EXIT_TRAIN_", 16000),
            ("UNSEEN_", 20000),
        ):
            with self.subTest(non_promotion_prefix=prefix):
                with mock.patch.object(
                    self.cmp,
                    "evaluate_checkpoint",
                    side_effect=[base, promote_cand],
                ) as eval_mock:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = self.cmp.main(
                            [
                                "--baseline-ckpt",
                                "base.pt",
                                "--candidate-ckpt",
                                "cand.pt",
                                "--seed-prefix",
                                prefix,
                                "--seeds-start",
                                str(start),
                                "--num-seeds",
                                "50",
                            ]
                        )
                self.assertEqual(rc, 0)
                self.assertEqual(eval_mock.call_count, 2)

    def test_holdout_prefixes_are_blocked(self) -> None:
        for bad in (
            "SEALED_HOLDOUT2_",
            "sealed_holdout9_",
            "GOLD_HOLDOUT1_",
            "gold_holdout7_",
        ):
            with self.assertRaises(ValueError):
                self.cmp.validate_compare_seed_prefix(bad)
        for good in ("FSD_BENCH_", "GOLD_BENCH_", "EXIT_TRAIN_", "TEST_SMOKE_"):
            self.assertEqual(self.cmp.validate_compare_seed_prefix(good), good)

    def test_summarize_and_format_scorecard(self) -> None:
        outcomes = [
            {"seed": "GOLD_BENCH_0", "won": True, "ante": 8},
            {"seed": "GOLD_BENCH_1", "won": False, "ante": 2},
            {"seed": "GOLD_BENCH_2", "won": False, "ante": 3},
            {"seed": "GOLD_BENCH_3", "won": False, "ante": 5},
        ]
        records = [
            {
                "seed": "GOLD_BENCH_1",
                "won": False,
                "final_blind_score_ratio": 0.4,
                "final_hand_effort_current": 0.2,
                "final_hand_effort_retained": 0.6,
                "joker_count_drop": 0,
            },
            {
                "seed": "GOLD_BENCH_2",
                "won": False,
                "final_blind_score_ratio": 0.8,
                "final_hand_effort_current": 0.7,
                "final_hand_effort_retained": 0.4,
                "joker_count_drop": 1,
            },
            {
                "seed": "GOLD_BENCH_0",
                "won": True,
                "final_blind_score_ratio": 0.1,
                "final_hand_effort_current": 0.1,
                "final_hand_effort_retained": 0.1,
                "joker_count_drop": 0,
            },
        ]
        result = self.cmp.summarize_checkpoint_result(
            outcomes, records, csell_events=3, csell_runs=2
        )
        self.assertEqual(result["games"], 4)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 3)
        self.assertEqual(result["win_rate_pct"], 25.0)
        self.assertEqual(result["mean_ante"], 4.5)
        self.assertEqual(result["d1_3_count"], 2)
        self.assertEqual(result["d1_3_ratio"], 0.5)
        self.assertEqual(result["d1_3_pct"], 50.0)
        self.assertEqual(result["csell_events"], 3)
        self.assertEqual(result["csell_runs"], 2)
        self.assertEqual(result["csell_run_ratio"], 0.5)
        ratio = result["effort_metrics"]["final_blind_score_ratio"]
        self.assertEqual(ratio["count"], 2)
        self.assertAlmostEqual(ratio["mean"], 0.6, places=6)
        self.assertAlmostEqual(ratio["median"], 0.6, places=6)
        self.assertAlmostEqual(ratio["lt_0.5_ratio"], 0.5, places=6)
        drop = result["effort_metrics"]["joker_count_drop"]
        self.assertAlmostEqual(drop["mean"], 0.5, places=6)
        self.assertAlmostEqual(drop["lt_0.5_ratio"], 0.5, places=6)
        safety_result = self.cmp.summarize_checkpoint_result(
            outcomes,
            records,
            safety={
                "refused_actions": 0,
                "softlocks": 0,
                "truncated_games": 0,
                "nan_count": 0,
                "inf_count": 0,
                "latency_p95_ms": 5.0,
                "sla": {"passed": True},
                "sla_passed": True,
            },
        )
        for key in (
            "refused_actions",
            "softlocks",
            "truncated_games",
            "nan_count",
            "inf_count",
            "latency_p95_ms",
            "sla",
            "sla_passed",
        ):
            self.assertIn(key, safety_result)
        self.assertIs(safety_result["sla_passed"], True)
        self.assertEqual(safety_result["refused_actions"], 0)
        # Holdout seeds are rejected even if passed through synthetic records.
        with self.assertRaises(ValueError):
            self.cmp.summarize_checkpoint_result(
                [{"seed": "GOLD_HOLDOUT1_0", "won": False, "ante": 2}],
                [],
            )
        candidate = dict(result)
        candidate["wins"] = 2
        candidate["win_rate_pct"] = 50.0
        text = self.cmp.format_scorecard(result, candidate)
        for needle in (
            "Wins / N",
            "Mean Ante",
            "D1-3 ratio",
            "cSell events",
            "cSell runs",
            "cSell run ratio",
            "final_blind_score_ratio mean",
            "final_hand_effort_current median",
            "final_hand_effort_retained <0.5 ratio",
            "joker_count_drop",
            "unique_jokers_held",
            "joker_entropy_bits",
            "top5_joker_share",
            "action_type_entropy_bits",
        ):
            self.assertIn(needle, text)

    def test_main_one_shot_calls_both_checkpoints_and_blocks_holdout(self) -> None:
        base = {
            "games": 2,
            "wins": 1,
            "losses": 1,
            "win_rate_pct": 50.0,
            "mean_ante": 5.0,
            "d1_3_count": 1,
            "d1_3_ratio": 0.5,
            "d1_3_pct": 50.0,
            "csell_events": 1,
            "csell_runs": 1,
            "csell_run_ratio": 0.5,
            "csell_run_pct": 50.0,
            "effort_metrics": {
                m: {"count": 1, "mean": 0.5, "median": 0.5, "lt_0.5_ratio": 0.0}
                for m in (
                    "final_blind_score_ratio",
                    "final_hand_effort_current",
                    "final_hand_effort_retained",
                    "joker_count_drop",
                )
            },
        }
        with mock.patch.object(
            self.cmp, "evaluate_checkpoint", side_effect=[base, base]
        ) as eval_mock:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = self.cmp.main(
                    [
                        "--baseline-ckpt",
                        "base.pt",
                        "--candidate-ckpt",
                        "cand.pt",
                        "--seed-prefix",
                        "TEST_CMP_",
                        "--num-seeds",
                        "2",
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertEqual(eval_mock.call_count, 2)
        self.assertIn("Checkpoint Comparison Scorecard", buf.getvalue())
        with mock.patch.object(self.cmp, "evaluate_checkpoint") as eval_mock:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc_bad = self.cmp.main(
                    [
                        "--baseline-ckpt",
                        "base.pt",
                        "--candidate-ckpt",
                        "cand.pt",
                        "--seed-prefix",
                        "SEALED_HOLDOUT2_",
                    ]
                )
        self.assertEqual(rc_bad, 2)
        eval_mock.assert_not_called()
        self.assertIn("sealed holdout", buf.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
