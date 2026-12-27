"""Unit tests for standard defaults/overrides and the compare_checkpoints scorecard."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from balatro_fsd import cli_presets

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
        self.assertTrue(std["pwin_tie_score_ratio"])
        self.assertTrue(std["cps_single_blind_aux"])
        self.assertTrue(std["audit_exit_dataset"])
        self.assertTrue(std["audit_exit_dataset_must_pass"])
        self.assertEqual(
            cli_presets.FIGHTING_SPIRIT_DEFAULTS,
            {
                "loss_terminal_score_coef": 0.0,
                "value_v_min": None,
                "critic_warmup_updates": 0,
                "score_ratio_tie_tau": None,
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
