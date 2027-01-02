"""Regression tests for CLI cleanup, v43 Pure-RL preset, and CLI arg bug fixes."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from balatro_fsd import cli_presets  # noqa: E402
from balatro_fsd.training import ppo_trainer, segment_runner  # noqa: E402


def _load_script(name: str, filename: str):
    path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestCliArgBugsAndV43Preset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_mod = _load_script("_test_train_token_ppo", "train_token_ppo.py")
        cls.conv_mod = _load_script("_test_run_v32a_converge", "run_v32a_converge.py")
        cls.v31c_mod = _load_script("_test_run_v31c_converge", "run_v31c_converge.py")
        cls.v42_mod = _load_script("_test_run_v42", "run_v42.py")

    def test_removed_dead_flags_absent(self) -> None:
        train_opts = {
            opt
            for action in self.train_mod.build_parser()._actions
            for opt in action.option_strings
        }
        for dead in (
            "--init-checkpoint",
            "--value-mean-override",
            "--value-std-override",
            "--pipelined-rollout",
        ):
            self.assertNotIn(dead, train_opts)

        v31c_opts = {
            opt
            for action in self.v31c_mod._build_parser()._actions
            for opt in action.option_strings
        }
        self.assertNotIn("--resume", v31c_opts)
        self.assertNotIn("--plan-only", v31c_opts)

    def test_v43_presets_validate_and_resolve_in_converge(self) -> None:
        train_parser = self.train_mod.build_parser()
        for preset_name in ("v43-auto", "v43-mps", "v43-cuda", "v43-cpu"):
            preset = cli_presets.get_preset("train_token_ppo.py", preset_name)
            cli_presets.validate_preset_keys(
                "train_token_ppo.py", preset_name, preset, train_parser
            )
            self.assertEqual(preset["obs_version"], "v11_zero_drop_p2")
            self.assertEqual(preset["physics_summary_version"], 2)
            self.assertEqual(preset["v42_readout_mode"], "replace")
            self.assertTrue(preset["use_v42_layer_fused_pma"])
            self.assertEqual(preset["v43_val_l3_grad_scale"], 0.0)
            self.assertTrue(preset["use_v43_phase_routed_pma"])
            self.assertTrue(preset["use_v43_combat_macro_gate"])
            self.assertEqual(preset["exit_coef"], 0.0)
            self.assertFalse(preset["init_from_ema"])

        args = self.conv_mod.parse_converge_args(
            [
                "--preset",
                "v43-cpu",
                "--cycles-per-segment",
                "250",
                "--start-segment",
                "2",
                "--end-segment",
                "2",
            ]
        )
        self.assertEqual(args.obs_version, "v11_zero_drop_p2")
        self.assertEqual(args.cycles_per_segment, 250)
        self.assertEqual(args.v42_readout_mode, "replace")
        self.assertTrue(args.use_v42_layer_fused_pma)
        self.assertEqual(args.v43_val_l3_grad_scale, 0.0)
        self.assertTrue(args.use_v43_phase_routed_pma)
        self.assertTrue(args.use_v43_combat_macro_gate)
        # Ensure post_eval_interval is handled and not injected via preset extras.
        self.assertNotIn("--post-eval-interval", args._preset_extra_train_flags)
        spec = self.conv_mod.build_v32a_segment_spec(
            args,
            seg_num=2,
            lr=3e-6,
            lr_min_frac=1.0,
            segments_dir=Path("artifacts/tmp_seg"),
        )
        cmd = segment_runner.build_train_cmd(spec, root=REPO_ROOT, python="python")
        post_eval_indices = [i for i, tok in enumerate(cmd) if tok == "--post-eval-interval"]
        self.assertEqual(len(post_eval_indices), 1)
        self.assertEqual(cmd[post_eval_indices[0] + 1], "250")

    def test_build_train_cmd_no_duplicate_physics_or_v41_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            spec = segment_runner.SegmentSpec(
                segment_index=1,
                checkpoint_in=None,
                checkpoint_out=d / "out.pt",
                summary_out=d / "out.summary.json",
                steering_out=d / "out.steering.jsonl",
                train_log=d / "train.log",
                eval_white_out=d / "w.json",
                eval_white_log=d / "w.log",
                eval_gold_out=d / "g.json",
                eval_gold_log=d / "g.log",
                obs_version="v11_zero_drop_p2",
                deck="b_red",
                reward_config="configs/reward_default.json",
                reward_mode="pure_win",
                stake_mix="8:1.0",
                seed_prefix="TEST_",
                lr=3e-6,
                lr_min_frac=1.0,
                kl_beta0=0.0,
                gamma=0.996,
                gae_lambda=0.96,
                shop_ent_mult=1.0,
                n_envs=16,
                rollout_steps=1024,
                minibatch_size=256,
                n_epochs=1,
                target_kl=0.03,
                cycles=1,
                ppo_total_cycles=10,
                physics_summary_version=2,
                use_v41_cls_readout=True,
                v41_cls_readout_init_std=0.02,
                use_v41_new_feature_adapter=True,
                v41_new_feature_init_std=0.02,
            )
            cmd = segment_runner.build_train_cmd(spec, root=REPO_ROOT, python="python")
            for flag in (
                "--physics-summary-version",
                "--use-v41-cls-readout",
                "--v41-cls-readout-init-std",
                "--use-v41-new-feature-adapter",
                "--v41-new-feature-init-std",
            ):
                self.assertEqual(cmd.count(flag), 1, f"{flag} emitted {cmd.count(flag)}x")

    def test_partial_resume_strips_oneshot_startup_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ckpt = d / "seg1.pt"
            ckpt.write_bytes(b"partial")
            spec = segment_runner.SegmentSpec(
                segment_index=1,
                checkpoint_in=None,
                checkpoint_out=ckpt,
                summary_out=d / "seg1.summary.json",
                steering_out=d / "seg1.steering.jsonl",
                train_log=d / "train.log",
                eval_white_out=d / "w.json",
                eval_white_log=d / "w.log",
                eval_gold_out=d / "g.json",
                eval_gold_log=d / "g.log",
                obs_version="v11_zero_drop_p2",
                deck="b_red",
                reward_config="configs/reward_default.json",
                reward_mode="pure_win",
                stake_mix="8:1.0",
                seed_prefix="TEST_",
                lr=3e-6,
                lr_min_frac=1.0,
                kl_beta0=0.0,
                gamma=0.996,
                gae_lambda=0.96,
                shop_ent_mult=1.0,
                n_envs=16,
                rollout_steps=1024,
                minibatch_size=256,
                n_epochs=1,
                target_kl=0.03,
                cycles=100,
                ppo_total_cycles=1000,
                reinit_v42_readout=True,
                v42_apply_asymmetric_sp=True,
                extra_train_flags=[
                    "--init-from-ema",
                    "--reset-exit-schedule",
                    "--combat-ent-mult",
                    "0.0",
                ],
            )
            captured_cmd: list[str] = []

            def fake_run_cmd(cmd, **kwargs):
                captured_cmd.extend(cmd)
                spec.summary_out.write_text("{}", encoding="utf-8")
                return mock.Mock(elapsed_s=1.0)

            with mock.patch.object(segment_runner, "run_cmd", side_effect=fake_run_cmd):
                segment_runner.run_train_segment(spec, root=REPO_ROOT, python="python")

            self.assertFalse(spec.reinit_v42_readout)
            self.assertFalse(spec.v42_apply_asymmetric_sp)
            self.assertNotIn("--init-from-ema", captured_cmd)
            self.assertNotIn("--reset-exit-schedule", captured_cmd)
            self.assertNotIn("--reinit-v42-readout", captured_cmd)
            self.assertNotIn("--v42-apply-asymmetric-sp", captured_cmd)
            self.assertIn("--resume-partial", captured_cmd)

    def test_no_init_from_ema_overrides_v39c_preset(self) -> None:
        args = cli_presets.parse_args_with_preset(
            self.train_mod.build_parser(),
            "train_token_ppo.py",
            ["--preset", "v39c-cpu", "--no-init-from-ema", "--resume-partial"],
        )
        self.assertFalse(args.init_from_ema)
        self.assertTrue(args.resume_partial)

    def test_resume_preserving_none_defaults_in_train_parser(self) -> None:
        args = self.train_mod.build_parser().parse_args([])
        self.assertIsNone(args.v43_val_l3_grad_scale)
        self.assertIsNone(args.p_win_trunk_grad_scale)
        self.assertIsNone(args.physics_summary_version)

    def test_v43_prefixes_in_differential_lr_groups(self) -> None:
        from balatro_fsd.training.token_model import PHYSICS_SKIP_PARAM_PREFIXES

        self.assertIn("v43_pol_pma_", ppo_trainer.V41_ADAPTER_PARAM_PREFIXES)
        self.assertIn("v43_combat_macro_gate.", PHYSICS_SKIP_PARAM_PREFIXES)
        self.assertIn("v43_combat_macro_gate_scale", PHYSICS_SKIP_PARAM_PREFIXES)
        self.assertNotIn("v43_combat_macro_gate", ppo_trainer.V42_HEAD_PARAM_PREFIXES)

    def test_progress_json_resume_honors_explicit_cli_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "progress.json"
            p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "converged_stop",
                        "segments": {},
                        "convergence": {
                            "base_lr": 3e-6,
                            "lr_min_frac": 1.0,
                            "lr_floor": 4.5e-7,
                            "lr_decay_patience": 2,
                            "stop_patience": 2,
                            "no_improve_streak": 2,
                            "warmup_segments": 1,
                            "white_guard_pct": 82.0,
                            "status": "converged_stop",
                        },
                    }
                ),
                encoding="utf-8",
            )
            args = self.conv_mod.parse_converge_args(
                [
                    "--lr-min-frac",
                    "0.3",
                    "--white-guard-pct",
                    "75.0",
                    "--stop-patience",
                    "4",
                ]
            )
            loaded = self.conv_mod._load_or_init_progress(args, p)
            conv = loaded["convergence"]
            self.assertEqual(conv["lr_min_frac"], 0.3)
            self.assertEqual(conv["white_guard_pct"], 75.0)
            self.assertEqual(conv["stop_patience"], 4)
            # Non-explicit base_lr remains preserved from progress.json.
            self.assertEqual(conv["base_lr"], 3e-6)
            self.assertEqual(conv["status"], "running")

    def test_run_v42_omits_dead_v41_cls_and_zero_kl_anchor(self) -> None:
        cmd, _meta = self.v42_mod.build_readout_ab_command(
            arm="direct_pool_replace",
            start_checkpoint="artifacts/start.pt",
            out_dir="artifacts/out",
            segments=2,
            cycles_per_segment=100,
            python="python",
            use_v42_layer_fused_pma=True,
        )
        self.assertNotIn("--use-v41-cls-readout", cmd)
        self.assertNotIn("--kl-anchor-checkpoint", cmd)

        cmd_no_pma, _ = self.v42_mod.build_readout_ab_command(
            arm="direct_pool_replace",
            start_checkpoint="artifacts/start.pt",
            out_dir="artifacts/out",
            segments=2,
            cycles_per_segment=100,
            python="python",
            use_v42_layer_fused_pma=False,
        )
        self.assertIn("--use-v41-cls-readout", cmd_no_pma)
        self.assertNotIn("--kl-anchor-checkpoint", cmd_no_pma)


if __name__ == "__main__":
    unittest.main()
