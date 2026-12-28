"""CPU-only tests for WT-H CLI option exposure and unchanged defaults."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch  # noqa: F401
except Exception:  # pragma: no cover
    HAS_TORCH = False
else:
    HAS_TORCH = True

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_wth_cli_test",
        REPO_ROOT / "scripts" / "train_token_ppo.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestWthCliOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        cls.parser = cls.train.build_parser()
        from balatro_fsd import cli_presets
        from balatro_fsd.training.ppo_trainer import (
            _public_value_baseline_enabled,
            validate_wth_cli_args,
        )

        cls.cli_presets = cli_presets
        cls._public_value_baseline_enabled = staticmethod(
            _public_value_baseline_enabled
        )
        cls.validate_wth_cli_args = staticmethod(validate_wth_cli_args)

    def test_parser_defaults_match_wth_getattr_defaults(self) -> None:
        args = self.parser.parse_args(["--stage", "ppo"])
        legacy = SimpleNamespace()
        self.assertEqual(
            args.public_value_baseline,
            getattr(legacy, "public_value_baseline", True),
        )
        self.assertEqual(
            args.public_private_consistency_coef,
            getattr(legacy, "public_private_consistency_coef", 0.0),
        )
        self.assertEqual(
            args.mc_pwin_adv_max_ece,
            getattr(legacy, "mc_pwin_adv_max_ece", None),
        )
        self.assertEqual(
            args.mc_pwin_adv_min_valid,
            getattr(legacy, "mc_pwin_adv_min_valid", None),
        )
        self.assertEqual(
            args.pwin_replay_max_pending_per_env,
            getattr(legacy, "pwin_replay_max_pending_per_env", 512),
        )
        self.assertEqual(
            args.pwin_replay_max_rows,
            getattr(legacy, "pwin_replay_max_rows", 4096),
        )
        self.assertTrue(args.public_value_baseline)
        self.assertEqual(args.public_private_consistency_coef, 0.0)
        self.assertIsNone(args.mc_pwin_adv_max_ece)
        self.assertIsNone(args.mc_pwin_adv_min_valid)
        self.assertEqual(args.pwin_replay_max_pending_per_env, 512)
        self.assertEqual(args.pwin_replay_max_rows, 4096)
        # Legacy namespaces without the new attributes and parsed defaults agree.
        self.validate_wth_cli_args(args)
        self.validate_wth_cli_args(legacy)
        privileged_model = SimpleNamespace(
            use_privileged_critic=True, use_dual_privileged_critic=False
        )
        self.assertEqual(
            self._public_value_baseline_enabled(privileged_model, args),
            self._public_value_baseline_enabled(privileged_model, legacy),
        )
        self.assertTrue(self._public_value_baseline_enabled(privileged_model, args))

    def test_parser_accepts_all_new_flags_and_maps_attributes(self) -> None:
        args = self.parser.parse_args(
            [
                "--stage",
                "ppo",
                "--no-public-value-baseline",
                "--public-private-consistency-coef",
                "0.25",
                "--mc-pwin-adv-max-ece",
                "0.12",
                "--mc-pwin-adv-min-valid",
                "5",
                "--pwin-replay-max-pending-per-env",
                "64",
                "--pwin-replay-max-rows",
                "2048",
            ]
        )
        self.assertFalse(args.public_value_baseline)
        self.assertEqual(args.public_private_consistency_coef, 0.25)
        self.assertEqual(args.mc_pwin_adv_max_ece, 0.12)
        self.assertEqual(args.mc_pwin_adv_min_valid, 5)
        self.assertEqual(args.pwin_replay_max_pending_per_env, 64)
        self.assertEqual(args.pwin_replay_max_rows, 2048)
        self.validate_wth_cli_args(args)
        privileged_model = SimpleNamespace(
            use_privileged_critic=True, use_dual_privileged_critic=False
        )
        self.assertFalse(self._public_value_baseline_enabled(privileged_model, args))
        args_on = self.parser.parse_args(
            ["--stage", "ppo", "--public-value-baseline"]
        )
        self.assertTrue(args_on.public_value_baseline)
        self.assertTrue(self._public_value_baseline_enabled(privileged_model, args_on))
        # Boundary values accepted.
        boundaries = self.parser.parse_args(
            [
                "--stage",
                "ppo",
                "--public-private-consistency-coef",
                "0.0",
                "--mc-pwin-adv-max-ece",
                "0.0",
                "--mc-pwin-adv-min-valid",
                "1",
                "--pwin-replay-max-pending-per-env",
                "1",
                "--pwin-replay-max-rows",
                "1",
            ]
        )
        self.validate_wth_cli_args(boundaries)
        boundaries_hi = self.parser.parse_args(
            ["--stage", "ppo", "--mc-pwin-adv-max-ece", "1.0"]
        )
        self.validate_wth_cli_args(boundaries_hi)

    def test_preset_merge_and_effective_config_propagate(self) -> None:
        base = self.cli_presets.parse_args_with_preset(
            self.parser,
            self.cli_presets.TRAIN_SCRIPT,
            ["--stage", "ppo", "--preset", "v38c-cpu"],
            physical_cores=8,
        )
        self.assertTrue(base.public_value_baseline)
        self.assertEqual(base.public_private_consistency_coef, 0.0)
        self.assertIsNone(base.mc_pwin_adv_max_ece)
        self.assertIsNone(base.mc_pwin_adv_min_valid)
        self.assertEqual(base.pwin_replay_max_pending_per_env, 512)
        self.assertEqual(base.pwin_replay_max_rows, 4096)
        merged = self.cli_presets.parse_args_with_preset(
            self.parser,
            self.cli_presets.TRAIN_SCRIPT,
            [
                "--stage",
                "ppo",
                "--preset",
                "v38c-cpu",
                "--no-public-value-baseline",
                "--public-private-consistency-coef",
                "0.5",
                "--mc-pwin-adv-max-ece",
                "0.15",
                "--mc-pwin-adv-min-valid",
                "8",
                "--pwin-replay-max-pending-per-env",
                "32",
                "--pwin-replay-max-rows",
                "512",
            ],
            physical_cores=8,
        )
        self.assertFalse(merged.public_value_baseline)
        self.assertEqual(merged.public_private_consistency_coef, 0.5)
        self.assertEqual(merged.mc_pwin_adv_max_ece, 0.15)
        self.assertEqual(merged.mc_pwin_adv_min_valid, 8)
        self.assertEqual(merged.pwin_replay_max_pending_per_env, 32)
        self.assertEqual(merged.pwin_replay_max_rows, 512)
        cfg = json.loads(self.cli_presets.effective_config_json(merged))
        self.assertFalse(cfg["public_value_baseline"])
        self.assertEqual(cfg["public_private_consistency_coef"], 0.5)
        self.assertEqual(cfg["mc_pwin_adv_max_ece"], 0.15)
        self.assertEqual(cfg["mc_pwin_adv_min_valid"], 8)
        self.assertEqual(cfg["pwin_replay_max_pending_per_env"], 32)
        self.assertEqual(cfg["pwin_replay_max_rows"], 512)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.train.main(
                [
                    "--stage",
                    "ppo",
                    "--preset",
                    "v38c-cpu",
                    "--public-private-consistency-coef",
                    "0.75",
                    "--print-effective-config",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["public_private_consistency_coef"], 0.75)
        self.assertEqual(payload["pwin_replay_max_pending_per_env"], 512)
        self.assertEqual(payload["pwin_replay_max_rows"], 4096)
        self.assertTrue(payload["public_value_baseline"])

    def test_invalid_values_fail_fast_via_parser_and_main(self) -> None:
        bad_cases = [
            (["--public-private-consistency-coef", "-0.1"], "consistency-coef"),
            (["--public-private-consistency-coef", "nan"], "consistency-coef"),
            (["--public-private-consistency-coef", "inf"], "consistency-coef"),
            (["--mc-pwin-adv-max-ece", "-0.01"], "mc-pwin-adv-max-ece"),
            (["--mc-pwin-adv-max-ece", "1.01"], "mc-pwin-adv-max-ece"),
            (["--mc-pwin-adv-max-ece", "nan"], "mc-pwin-adv-max-ece"),
            (["--mc-pwin-adv-min-valid", "0"], "mc-pwin-adv-min-valid"),
            (["--mc-pwin-adv-min-valid", "-2"], "mc-pwin-adv-min-valid"),
            (
                ["--pwin-replay-max-pending-per-env", "0"],
                "pwin-replay-max-pending-per-env",
            ),
            (
                ["--pwin-replay-max-pending-per-env", "-1"],
                "pwin-replay-max-pending-per-env",
            ),
            (["--pwin-replay-max-rows", "0"], "pwin-replay-max-rows"),
            (["--pwin-replay-max-rows", "-4"], "pwin-replay-max-rows"),
        ]
        for extra, needle in bad_cases:
            with self.subTest(extra=extra):
                args = self.parser.parse_args(["--stage", "ppo", *extra])
                with self.assertRaises(ValueError) as ctx:
                    self.validate_wth_cli_args(args)
                self.assertIn(needle, str(ctx.exception))
                with self.assertRaises(ValueError) as ctx_main:
                    self.train.main(["--stage", "ppo", *extra])
                self.assertIn(needle, str(ctx_main.exception))
        # Argparse rejects type errors before validation.
        for extra in (
            ["--pwin-replay-max-rows", "abc"],
            ["--mc-pwin-adv-min-valid", "1.5"],
            ["--public-private-consistency-coef", "not-a-float"],
        ):
            with self.subTest(type_error=extra):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        self.parser.parse_args(["--stage", "ppo", *extra])


if __name__ == "__main__":
    unittest.main()
