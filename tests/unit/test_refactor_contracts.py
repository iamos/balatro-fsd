"""Contract tests guarding the Phase 1-3 Python refactoring invariants."""

from __future__ import annotations

import ast
import inspect
import tempfile
import unittest
from pathlib import Path

from balatro_fsd.eval.deck_spec import (
    ALL_15_DECKS,
    CANONICAL_STAKES,
    format_deck_mixture,
    parse_deck_mixture,
)
from balatro_fsd.eval.reporting import (
    read_jsonl,
    summarize_multi_deck_results,
    write_jsonl,
)
from balatro_fsd.training import (
    cli_parser,
    exit_distill,
    exit_distill_guards,
    exit_distill_losses,
    ppo_ckpt_ops,
    ppo_eval_telemetry,
    ppo_gae,
    ppo_heads,
    ppo_optim,
    ppo_pwin,
    ppo_trainer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestRefactorContracts(unittest.TestCase):
    def test_ppo_trainer_facade_reexports_all_submodules(self) -> None:
        checks = [
            (ppo_optim, "build_ppo_optimizer"),
            (ppo_optim, "apply_asymmetric_shrink_perturb"),
            (ppo_optim, "asymmetric_sp_layer_prefixes"),
            (ppo_optim, "update_ema_state_dict"),
            (ppo_heads, "reset_critic_head"),
            (ppo_heads, "reset_calibration_heads"),
            (ppo_heads, "apply_head_reset_flags"),
            (ppo_gae, "collect_public_value_baseline"),
            (ppo_gae, "finalize_rollout_gae_public"),
            (ppo_gae, "compute_fdr_deck_priorities"),
            (ppo_pwin, "pwin_calib_fdr_replay_weights"),
            (ppo_pwin, "pwin_replay_emitted_weights"),
            (ppo_eval_telemetry, "eval_pre_and_staleness"),
            (ppo_eval_telemetry, "compute_policy_staleness_kl"),
            (ppo_eval_telemetry, "run_ppg_aux_phase"),
            (ppo_ckpt_ops, "init_fresh_token_model"),
            (ppo_ckpt_ops, "fresh_token_config"),
            (ppo_ckpt_ops, "publish_weights_and_prefetch_async"),
        ]
        for mod, sym in checks:
            self.assertTrue(hasattr(mod, sym), f"{mod.__name__} missing {sym}")
            self.assertIs(
                getattr(ppo_trainer, sym),
                getattr(mod, sym),
                f"ppo_trainer.{sym} does not re-export {mod.__name__}.{sym}",
            )

    def test_exit_distill_facade_reexports(self) -> None:
        for mod, sym in [
            (exit_distill_guards, "compute_exit_beta"),
            (exit_distill_guards, "compute_positive_curriculum"),
            (exit_distill_guards, "_validate_exit_array"),
            (exit_distill_losses, "compute_gise_soft_target"),
            (exit_distill_losses, "compute_exit_ce_loss_and_acc"),
        ]:
            self.assertIs(getattr(exit_distill, sym), getattr(mod, sym))

    def test_ppo_update_minibatch_loop_zero_host_sync(self) -> None:
        src = (REPO_ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ppo_fn = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ppo_update"
        )
        sync_hits: list[tuple[int, str]] = []
        for node in ast.walk(ppo_fn):
            if isinstance(node, ast.For):
                target = ast.unparse(node.target)
                if "start" in target and "range" in ast.unparse(node.iter):
                    for sub in ast.walk(node):
                        if (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr in ("item", "cpu", "numpy")
                        ):
                            sync_hits.append((sub.lineno, sub.func.attr))
        self.assertEqual(sync_hits, [], f"Host sync found in minibatch loop: {sync_hits}")

    def test_compute_game_weighted_ece_call_contract(self) -> None:
        src = (REPO_ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        found = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "compute_game_weighted_ece"
            ):
                found += 1
                kw_names = {kw.arg for kw in node.keywords if kw.arg}
                self.assertIn("sample_weights", kw_names)
                self.assertIn("n_bins", kw_names)
                self.assertNotIn("weights", kw_names)
                self.assertNotIn("num_bins", kw_names)
        self.assertGreaterEqual(found, 1)

    def test_katago_aux_cli_alias_parity(self) -> None:
        parser = cli_parser.build_parser()
        a_old = parser.parse_args(
            ["--katago-aux-coef", "0.10", "--katago-aux-trunk-grad-scale", "0.15"]
        )
        a_new = parser.parse_args(
            ["--run-foresight-coef", "0.10", "--run-foresight-trunk-grad-scale", "0.15"]
        )
        self.assertEqual(a_old.run_foresight_coef, a_new.run_foresight_coef)
        self.assertEqual(
            a_old.run_foresight_trunk_grad_scale, a_new.run_foresight_trunk_grad_scale
        )

    def test_ssot_deck_spec_and_reporting(self) -> None:
        self.assertEqual(len(ALL_15_DECKS), 15)
        self.assertEqual(len(CANONICAL_STAKES), 8)
        self.assertIsNone(parse_deck_mixture(None))
        self.assertIsNone(parse_deck_mixture("   "))
        entries = parse_deck_mixture("b_red:2,b_blue:1")
        self.assertEqual(entries, [("b_red", 2.0), ("b_blue", 1.0)])
        self.assertEqual(format_deck_mixture(entries or []), "b_red:2,b_blue:1")
        with self.assertRaises(ValueError):
            parse_deck_mixture("b_red")
        with self.assertRaises(ValueError):
            parse_deck_mixture("b_red:-1")

        summary = summarize_multi_deck_results(
            [
                {"deck": "b_red", "n_games": 100, "wins": 30, "avg_ante": 6.0},
                {"deck": "b_black", "n_games": 100, "wins": 10, "avg_ante": 4.0},
            ],
            checkpoint="dummy.pt",
        )
        self.assertEqual(summary["total_games"], 200)
        self.assertEqual(summary["total_wins"], 40)
        self.assertAlmostEqual(summary["avg_ante"], 5.0)
        self.assertEqual(summary["weak3"][0]["deck"], "b_black")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rows.jsonl"
            self.assertEqual(write_jsonl(p, [{"a": 1}, {"b": 2}]), 2)
            self.assertEqual(read_jsonl(p), [{"a": 1}, {"b": 2}])

    def test_role_based_aliases_point_to_same_function(self) -> None:
        self.assertIs(ppo_trainer.asymmetric_sp_layer_prefixes, ppo_trainer.v42_sp_layer_prefixes)
        self.assertIs(ppo_trainer.validate_gate_lr_arg, ppo_trainer.validate_v42_gate_lr_arg)
        # Ensure signature inspection works on extracted modules
        self.assertIn("device", inspect.signature(ppo_ckpt_ops.init_fresh_token_model).parameters)


if __name__ == "__main__":
    unittest.main()
