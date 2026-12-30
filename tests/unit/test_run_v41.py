"""Unit tests for scripts/run_v41.py."""

from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_train_option_strings() -> set[str]:
    """Return all CLI option strings accepted by train_token_ppo.build_parser()."""
    try:
        train_ppo = _load_module("_test_train_ppo_mod", "scripts/train_token_ppo.py")
        parser = train_ppo.build_parser()
        return {opt for action in parser._actions for opt in action.option_strings}
    except ModuleNotFoundError as exc:
        if exc.name != "balatro_fsd._native":
            raise
    # Shared worktrees may not contain the gitignored compiled _native extension.
    # Extract every parser.add_argument("--...") option directly via AST.
    src = (ROOT / "scripts/train_token_ppo.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="scripts/train_token_ppo.py")
    opts: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if (
                    isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str)
                    and arg.value.startswith("-")
                ):
                    opts.add(arg.value)
    return opts


run_v41 = _load_module("_test_run_v41_mod", "scripts/run_v41.py")
run_v32a = _load_module("_test_run_v32a_mod", "scripts/run_v32a_converge.py")


def _flag_value(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def _extra_train_tokens(cmd: list[str]) -> list[str]:
    prefix = "--extra-train-flag="
    return [tok[len(prefix) :] for tok in cmd if tok.startswith(prefix)]


class TestRunV41Commands(unittest.TestCase):
    def test_build_pilot_cmd_contains_required_flags(self) -> None:
        cmd = run_v41.build_pilot_cmd(
            base_checkpoint="artifacts/v40_true_win/phase3_vsr_exit/V40_CANDIDATE.pt",
            out_dir="artifacts/v41_test",
            python_exe="python3",
        )
        self.assertEqual(_flag_value(cmd, "--start-segment"), "1")
        self.assertEqual(_flag_value(cmd, "--end-segment"), "2")
        self.assertEqual(_flag_value(cmd, "--obs-version"), "v11_zero_drop_p2")
        self.assertEqual(_flag_value(cmd, "--physics-summary-version"), "2")
        self.assertIn("--use-v41-cls-readout", cmd)
        self.assertEqual(float(_flag_value(cmd, "--v41-cls-readout-init-std")), 0.0)
        self.assertIn("--use-v41-new-feature-adapter", cmd)
        self.assertEqual(float(_flag_value(cmd, "--v41-new-feature-init-std")), 0.01)
        self.assertEqual(_flag_value(cmd, "--neural-gate-mode"), "warn")
        self.assertEqual(float(_flag_value(cmd, "--kl-beta0")), 0.02)
        kick_steps = int(_flag_value(cmd, "--kl-kickstart-steps"))
        self.assertGreater(kick_steps, 0)
        self.assertLessEqual(kick_steps, 200 * 32768)

        extra = _extra_train_tokens(cmd)
        self.assertEqual(_flag_value(extra, "--fdr-min-ante"), "1")
        self.assertEqual(_flag_value(extra, "--fdr-max-ante"), "5")
        self.assertEqual(float(_flag_value(extra, "--fdr-mix-ratio")), 0.25)
        self.assertEqual(_flag_value(extra, "--fdr-ring-cap"), "512")
        self.assertEqual(_flag_value(extra, "--fdr-max-replays"), "4")
        self.assertIn("--pwin-calib-mask-fdr-replay", extra)
        self.assertEqual(float(_flag_value(extra, "--v41-adapter-lr-mult")), 5.0)
        self.assertEqual(float(_flag_value(extra, "--exit-coef")), 0.0)
        self.assertEqual(float(_flag_value(extra, "--exit-coef-final")), 0.0)

    def test_build_main_cmd_enforces_block_and_kl_zero(self) -> None:
        cmd = run_v41.build_main_cmd(
            out_dir="artifacts/v41_test",
            python_exe="python3",
        )
        self.assertEqual(_flag_value(cmd, "--neural-gate-mode"), "block")
        self.assertEqual(float(_flag_value(cmd, "--kl-beta0")), 0.0)
        self.assertEqual(_flag_value(cmd, "--kl-kickstart-steps"), "0")
        self.assertEqual(_flag_value(cmd, "--start-segment"), "1")
        self.assertEqual(_flag_value(cmd, "--end-segment"), "10")
        extra = _extra_train_tokens(cmd)
        self.assertEqual(float(_flag_value(extra, "--v41-adapter-lr-mult")), 5.0)
        self.assertEqual(float(_flag_value(extra, "--exit-coef")), 0.0)
        self.assertEqual(float(_flag_value(extra, "--exit-coef-final")), 0.0)

        cmd_warn = run_v41.build_main_cmd(
            out_dir="artifacts/v41_test",
            max_segments=4,
            neural_gate_mode="warn",
            python_exe="python3",
        )
        self.assertEqual(_flag_value(cmd_warn, "--neural-gate-mode"), "warn")
        self.assertEqual(_flag_value(cmd_warn, "--end-segment"), "4")

        parser = run_v41.build_parser()
        parsed_default = parser.parse_args(["--mode", "main"])
        self.assertIsNone(parsed_default.neural_gate_mode)
        parsed_warn = parser.parse_args(
            ["--mode", "main", "--neural-gate-mode", "warn", "--max-segments", "4"]
        )
        self.assertEqual(parsed_warn.neural_gate_mode, "warn")
        self.assertEqual(parsed_warn.max_segments, 4)

    def test_all_emitted_flags_accepted_by_real_parsers(self) -> None:
        converge_parser = run_v32a.build_parser()
        known_train_opts = _load_train_option_strings()

        for cmd in (
            run_v41.build_pilot_cmd(python_exe="python3"),
            run_v41.build_main_cmd(python_exe="python3"),
        ):
            argv = cmd[cmd.index("scripts/run_v32a_converge.py") + 1 :]
            parsed = converge_parser.parse_args(argv)
            self.assertEqual(parsed.obs_version, "v11_zero_drop_p2")
            for tok in _extra_train_tokens(cmd):
                if tok.startswith("--"):
                    self.assertIn(
                        tok.split("=", 1)[0],
                        known_train_opts,
                        f"unsupported train flag: {tok}",
                    )


class TestRunV41ValidationAndMetrics(unittest.TestCase):
    def test_verify_file_sha256_fails_closed_on_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ckpt.pt"
            p.write_bytes(b"v41-test-bytes")
            with self.assertRaises(ValueError):
                run_v41.verify_file_sha256(p, "0" * 64)

    def test_validate_seed_window_rejects_holdouts_and_v40_ref(self) -> None:
        for prefix, start, games in (
            ("GOLD_HOLDOUT1_", 0, 500),
            ("SEALED_HOLDOUT2_", 0, 500),
            ("UNSEEN_", 20000, 1500),
            ("UNSEEN_", 20500, 100),
        ):
            with self.assertRaises(ValueError):
                run_v41.validate_seed_window(prefix, start, games)

        # Primary V41 unseen window must pass cleanly.
        run_v41.validate_seed_window("UNSEEN_V41_", 21500, 500)
        run_v41.validate_seed_window("UNSEEN_V41_", 22000, 1000)

    def test_extract_pilot_11_metrics(self) -> None:
        eval_payload = {
            "results": {
                "student": {
                    "games": 500,
                    "win_rate_pct": 28.4,
                    "mean_ante": 5.81,
                    "val_ece_pwin_g": 0.036,
                    "repr_health": {
                        "final_cls_e90": 24,
                        "cls_to_pool_ratio": 0.78,
                    },
                    "counterfactual_tv": {
                        "new_features": 0.041,
                        "h3_slots": 0.019,
                    },
                    "missed_oneshot_audit": {
                        "missed_oneshot_total": 2000,
                        "missed_oneshot_macro_discard": 1500,
                        "missed_oneshot_hl1_fatal": 210,
                    },
                    "failure_telemetry": {
                        "death_breakdown": {
                            "death_ante_buckets": {"ante_1_3": 115},
                        }
                    },
                }
            }
        }
        prog_payload = {
            "segments": {
                "seg2": {
                    "health": {
                        "new_feature_block_utilization": {
                            "active_blocks": ["b0", "b1", "b2", "b3", "b4"],
                            "num_blocks": 5,
                        }
                    }
                }
            }
        }
        m = run_v41.extract_pilot_11_metrics(
            eval_payload, prog_payload, seg_key="seg2"
        )
        self.assertEqual(set(m.keys()), set(run_v41.PILOT_11_METRIC_KEYS))
        self.assertEqual(m["final_cls_e90"], 24)
        self.assertAlmostEqual(m["cls_to_pool_ratio"], 0.78)
        self.assertEqual(m["active_blocks"], "5/5")
        self.assertAlmostEqual(m["h3_masked_decision_tv"], 0.019)
        self.assertEqual(m["missed_oneshot_total"], 2000)
        self.assertEqual(m["hl1_fatal"], 210)
        self.assertAlmostEqual(m["discard_share"], 0.75)
        self.assertAlmostEqual(m["d1_3_death_pct"], 23.0)
        self.assertAlmostEqual(m["mean_ante"], 5.81)
        self.assertAlmostEqual(m["val_ece_pwin_g"], 0.036)
        self.assertAlmostEqual(m["gold_bench_500_win_pct"], 28.4)

    def test_evaluate_v41_promotion_promote_and_hold(self) -> None:
        passing = {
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
        res_ok = run_v41.evaluate_v41_promotion(passing)
        self.assertEqual(res_ok["verdict"], "PROMOTE")
        self.assertEqual(res_ok["failed_gates"], [])

        for key, bad_val, expected_gate in (
            ("mean_ante", 5.754, "mean_ante"),
            ("d1_3_death_pct", 24.1, "d1_3_death_pct"),
            ("val_ece_pwin_g", 0.05, "val_ece_pwin_g"),
            ("neural_utilization_gate_status", "fail", "neural_utilization_gate"),
        ):
            case = dict(passing)
            case[key] = bad_val
            res = run_v41.evaluate_v41_promotion(case)
            self.assertEqual(res["verdict"], "HOLD", f"expected HOLD for {key}={bad_val}")
            self.assertIn(expected_gate, res["failed_gates"])

    def test_build_eval_unseen_cmd_uses_ema_eval(self) -> None:
        cmd = run_v41.build_eval_unseen_cmd(
            checkpoint="artifacts/v41_test/main/ckpt.pt",
            prefix="UNSEEN_V41_",
            seed_start=21500,
            games=500,
            out_json="artifacts/v41_test/eval_unseen/s1.json",
            python_exe="python3",
        )
        self.assertIn("--use-ema-eval", cmd)

    def test_extract_sla_pass_fail_closed(self) -> None:
        self.assertFalse(run_v41._extract_sla_pass({}))
        self.assertFalse(run_v41._extract_sla_pass({"sla": {}}))
        self.assertFalse(run_v41._extract_sla_pass({"sla": {"passed": False}}))
        self.assertTrue(run_v41._extract_sla_pass({"sla": {"passed": True}}))
        self.assertFalse(run_v41._extract_sla_pass({"sla_pass": True}))
        # Contradictory individual SLA metrics must fail closed even if passed=True.
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "softlocks": 1}})
        )
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "refused_actions": 1}})
        )
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "max_logit_diff": 1e-5}})
        )
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "latency_p95_ms": 100.1}})
        )
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "nan_count": 1}})
        )
        self.assertFalse(
            run_v41._extract_sla_pass({"sla": {"passed": True, "inf_count": 1}})
        )

    def test_merge_sla_reports_and_build_sla_report(self) -> None:
        eval_mod_path = ROOT / "scripts" / "eval_token_transformer.py"
        self.assertTrue(eval_mod_path.exists())
        s1_sla = {
            "passed": True,
            "softlocks": 0,
            "refused_actions": 0,
            "max_logit_diff": 0.0,
            "latency_p95_ms": 12.5,
            "nan_count": 0,
            "inf_count": 0,
        }
        s2_sla = {
            "passed": True,
            "softlocks": 0,
            "refused_actions": 0,
            "max_logit_diff": 0.0,
            "latency_p95_ms": 18.0,
            "nan_count": 0,
            "inf_count": 0,
        }
        merged_ok = run_v41._merge_sla_reports([{"sla": s1_sla}, {"sla": s2_sla}])
        self.assertTrue(merged_ok["passed"])
        self.assertEqual(merged_ok["latency_p95_ms"], 18.0)
        self.assertEqual(merged_ok["max_logit_diff"], 0.0)
        self.assertEqual(merged_ok["softlocks"], 0)

        # Missing sla in one stage must fail closed.
        merged_missing = run_v41._merge_sla_reports([{"sla": s1_sla}, {}])
        self.assertFalse(merged_missing["passed"])

        # Latency breach in stage 2 must fail closed.
        bad_s2 = dict(s2_sla)
        bad_s2["latency_p95_ms"] = 120.0
        merged_lat = run_v41._merge_sla_reports([{"sla": s1_sla}, {"sla": bad_s2}])
        self.assertFalse(merged_lat["passed"])
        self.assertEqual(merged_lat["latency_p95_ms"], 120.0)

    def test_compute_mcnemar_p_vs_v39d(self) -> None:
        self.assertIsNone(run_v41.compute_mcnemar_p_vs_v39d({}, {}))
        cand = {f"UNSEEN_V41_{i}": (1 if i < 20 else 0) for i in range(100)}
        base = {f"UNSEEN_V41_{i}": 0 for i in range(100)}
        p_val = run_v41.compute_mcnemar_p_vs_v39d(cand, base)
        self.assertIsNotNone(p_val)
        assert p_val is not None
        self.assertLess(p_val, 1e-4)

        same_p = run_v41.compute_mcnemar_p_vs_v39d(base, base)
        self.assertEqual(same_p, 1.0)

    def test_dedupe_cli_flags_last_wins(self) -> None:
        tokens = [
            "--fdr-min-ante",
            "2",
            "--fdr-max-ante",
            "5",
            "--exit-coef",
            "0.12",
            "--pwin-calib-mask-fdr-replay",
            "--fdr-min-ante",
            "1",
            "--fdr-max-ante",
            "5",
            "--exit-coef",
            "0.0",
        ]
        deduped = run_v32a._dedupe_cli_flags(tokens)
        self.assertEqual(deduped.count("--fdr-min-ante"), 1)
        self.assertEqual(_flag_value(deduped, "--fdr-min-ante"), "1")
        self.assertEqual(deduped.count("--fdr-max-ante"), 1)
        self.assertEqual(deduped.count("--exit-coef"), 1)
        self.assertEqual(_flag_value(deduped, "--exit-coef"), "0.0")
        self.assertIn("--pwin-calib-mask-fdr-replay", deduped)


if __name__ == "__main__":
    unittest.main()
