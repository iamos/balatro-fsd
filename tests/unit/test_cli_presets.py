"""Unit tests for CLI presets, 2-pass argparse, effective config, and pipeline plan."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd import cli_presets

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH_AND_NUMPY = torch is not None and np is not None

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class _FakeMpsBackend:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _FakeCuda:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


def _fake_torch(*, mps: bool = False, cuda: bool = False) -> Any:
    return types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=_FakeMpsBackend(mps)),
        cuda=_FakeCuda(cuda),
    )


def _ensure_native_stub() -> None:
    """Allow importing train_token_ppo for parser tests when worktree has no _native."""
    try:
        import balatro_fsd._native  # noqa: F401
        return
    except Exception:
        pass
    mod = types.ModuleType("balatro_fsd._native")

    class _Dummy:
        pass

    for name in ("NativeHybridVecEnv", "NativeEvalArena", "NativeClosedLoopRollout"):
        setattr(mod, name, _Dummy)
    for name in (
        "encode_hybrid_obs_and_mask_json",
        "encode_entity_tokens_json",
        "estimate_boss_impact_json",
        "physics_summary_json",
        "load_warmstart_jsonl",
    ):
        setattr(mod, name, lambda *_a, **_k: "{}")
    mod.hybrid_obs_dim = lambda: 1
    mod.num_macro_actions = lambda: 36
    sys.modules["balatro_fsd._native"] = mod


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parse(parser, argv: list[str], script: str, *, torch_module=None, physical_cores=8):
    return cli_presets.parse_args_with_preset(
        parser,
        script,
        argv,
        torch_module=torch_module,
        physical_cores=physical_cores,
    )


def _without_preset_fields(ns: Any) -> dict[str, Any]:
    data = dict(vars(ns))
    data.pop("preset", None)
    data.pop("print_effective_config", None)
    return data


class TestReviewPresetValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.review = _load_script("review_lost_games")

    def test_review_preset_keys_match_real_parser_dests(self) -> None:
        review_parser = self.review.build_parser()
        for name in cli_presets.REVIEW_PRESET_NAMES:
            preset = cli_presets.get_preset(
                cli_presets.REVIEW_SCRIPT,
                name,
                torch_module=_fake_torch(mps=True),
                physical_cores=8,
            )
            cli_presets.validate_preset_keys(
                cli_presets.REVIEW_SCRIPT, name, preset, review_parser
            )

    def test_review_unknown_preset_key_raises_value_error(self) -> None:
        review_parser = self.review.build_parser()
        preset = cli_presets.get_preset(
            cli_presets.REVIEW_SCRIPT, "v38c-mps", physical_cores=8
        )
        bad = dict(preset)
        bad["rollout_enigne"] = "pool"
        with self.assertRaises(ValueError):
            cli_presets.validate_preset_keys(
                cli_presets.REVIEW_SCRIPT, "v38c-mps", bad, review_parser
            )
        with self.assertRaises(ValueError):
            cli_presets.get_preset(cli_presets.REVIEW_SCRIPT, "does-not-exist")

    def test_auto_device_and_safe_rayon_detection(self) -> None:
        self.assertEqual(
            cli_presets.resolve_auto_device(_fake_torch(mps=True, cuda=True)), "mps"
        )
        self.assertEqual(
            cli_presets.resolve_auto_device(_fake_torch(cuda=True)), "cuda"
        )
        self.assertEqual(cli_presets.resolve_auto_device(_fake_torch()), "cpu")
        self.assertEqual(cli_presets.detect_safe_rayon_threads(2), 1)
        self.assertEqual(cli_presets.detect_safe_rayon_threads(8), 4)
        self.assertEqual(cli_presets.detect_safe_rayon_threads(24), 8)
        self.assertEqual(cli_presets.detect_safe_rayon_threads(64), 8)

    def test_should_force_cpu_only_guard_matrix(self) -> None:
        script = cli_presets.CALIBRATE_SCRIPT
        for preset, expected_cpu_only in (
            ("v38c-auto", False),
            ("v39c-auto", False),
            ("v38c-cuda", False),
            ("v39c-cuda", False),
            ("v38c-cpu", True),
            ("v39c-cpu", True),
            ("v38c-mps", True),
            ("v39c-mps", True),
        ):
            with self.subTest(preset=preset):
                self.assertIs(
                    cli_presets.should_force_cpu_only(
                        script, ["collect", "--preset", preset]
                    ),
                    expected_cpu_only,
                )
                # --preset=value form and preset before subcommand.
                self.assertIs(
                    cli_presets.should_force_cpu_only(
                        script, ["--preset", preset, "collect"]
                    ),
                    expected_cpu_only,
                )
                self.assertIs(
                    cli_presets.should_force_cpu_only(
                        script, ["collect", f"--preset={preset}"]
                    ),
                    expected_cpu_only,
                )
        # No preset/no explicit device defaults to CPU-only.
        self.assertTrue(cli_presets.should_force_cpu_only(script, ["collect"]))
        # Explicit --device overrides preset values.
        self.assertTrue(
            cli_presets.should_force_cpu_only(
                script,
                ["collect", "--preset", "v39c-auto", "--device", "cpu"],
            )
        )
        self.assertFalse(
            cli_presets.should_force_cpu_only(
                script,
                ["collect", "--preset", "v39c-cpu", "--device", "cuda"],
            )
        )
        self.assertFalse(
            cli_presets.should_force_cpu_only(
                script,
                ["collect", "--preset", "v39c-cpu", "--device=auto"],
            )
        )
        for cuda_device in ("cuda", "cuda:0", "cuda:1", "cuda:12", "CUDA:0"):
            with self.subTest(cuda_device=cuda_device):
                self.assertTrue(cli_presets.is_cuda_device_token(cuda_device))
                self.assertFalse(
                    cli_presets.should_force_cpu_only(
                        script,
                        [
                            "collect",
                            "--preset",
                            "v39c-cpu",
                            "--device",
                            cuda_device,
                        ],
                    )
                )
                self.assertFalse(
                    cli_presets.should_force_cpu_only(
                        script,
                        ["collect", f"--device={cuda_device}"],
                    )
                )
        for not_cuda in ("cuda:", "cuda:abc", "cuda0", "xcuda", "mps", "cpu"):
            with self.subTest(not_cuda=not_cuda):
                self.assertFalse(cli_presets.is_cuda_device_token(not_cuda))
                self.assertTrue(
                    cli_presets.should_force_cpu_only(
                        script, ["collect", "--device", not_cuda]
                    )
                )
        env_cuda = {"CUDA_VISIBLE_DEVICES": "0"}
        self.assertFalse(
            cli_presets.configure_cuda_visibility_for_argv(
                script, ["collect", "--device", "cuda:0"], environ=env_cuda
            )
        )
        self.assertEqual(env_cuda["CUDA_VISIBLE_DEVICES"], "0")
        self.assertFalse(
            cli_presets.configure_cuda_visibility_for_argv(
                script, ["collect", "--preset", "v39c-auto"], environ=env_cuda
            )
        )
        self.assertEqual(env_cuda["CUDA_VISIBLE_DEVICES"], "0")
        env_cpu = {"CUDA_VISIBLE_DEVICES": "0"}
        self.assertFalse(
            cli_presets.configure_cuda_visibility_for_argv(
                script,
                ["collect", "--preset", "v39c-cpu", "--device", "cuda:0"],
                environ=env_cpu,
            )
        )
        self.assertEqual(env_cpu["CUDA_VISIBLE_DEVICES"], "0")
        env_cpu2 = {"CUDA_VISIBLE_DEVICES": "0"}
        self.assertTrue(
            cli_presets.configure_cuda_visibility_for_argv(
                script, ["collect", "--preset", "v39c-cpu"], environ=env_cpu2
            )
        )
        self.assertEqual(env_cpu2["CUDA_VISIBLE_DEVICES"], "")
        # Exact option parsing ignores CUDA-like substrings in unrelated paths.
        self.assertTrue(
            cli_presets.should_force_cpu_only(
                script,
                [
                    "collect",
                    "--preset",
                    "v38c-cpu",
                    "--out",
                    "artifacts/cuda/run.npz",
                ],
            )
        )
        self.assertTrue(
            cli_presets.should_force_cpu_only(
                script,
                [
                    "collect",
                    "--preset",
                    "v39c-cpu",
                    "--checkpoint",
                    "models/v39c-cuda-backup.pt",
                ],
            )
        )
        self.assertEqual(
            cli_presets.preset_device_token(script, "v39c-auto"), "auto"
        )
        self.assertEqual(
            cli_presets.preset_device_token(script, "v39c-cuda"), "cuda"
        )
        self.assertEqual(
            cli_presets.preset_device_token(cli_presets.REVIEW_SCRIPT, "legacy"),
            "cpu",
        )
        self.assertTrue(
            cli_presets.should_force_cpu_only(
                cli_presets.REVIEW_SCRIPT, ["--preset", "legacy"]
            )
        )
        with self.assertRaises(ValueError):
            cli_presets.preset_device_token(script, "not-a-preset")


class TestReviewPresetArgparse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.review = _load_script("review_lost_games")

    def test_no_preset_equals_legacy_and_legacy_defaults_unchanged(self) -> None:
        p1 = self.review.build_parser()
        a1 = p1.parse_args(["--checkpoint", "ckpt.pt"])
        self.assertEqual(_without_preset_fields(a1)["device"], "cpu")
        self.assertEqual(_without_preset_fields(a1)["rollout_engine"], "pool")
        self.assertTrue(_without_preset_fields(a1)["balanced_extraction"])
        self.assertTrue(_without_preset_fields(a1)["pwin_tie_score_ratio"])
        self.assertTrue(_without_preset_fields(a1)["cps_single_blind_aux"])
        self.assertEqual(_without_preset_fields(a1)["pool_subpools"], 1)
        self.assertEqual(_without_preset_fields(a1)["pool_slots"], 1024)
        self.assertEqual(_without_preset_fields(a1)["replay_slots"], 1)
        self.assertEqual(_without_preset_fields(a1)["n_slots"], 4)
        self.assertEqual(_without_preset_fields(a1)["candidates_m"], 4)
        self.assertEqual(_without_preset_fields(a1)["rollouts_k"], 32)
        self.assertEqual(_without_preset_fields(a1)["max_inflections_per_seed"], 8)
        self.assertFalse(_without_preset_fields(a1)["save_all_candidates"])
        self.assertEqual(
            _without_preset_fields(a1),
            _without_preset_fields(
                _parse(
                    self.review.build_parser(),
                    ["--checkpoint", "ckpt.pt"],
                    cli_presets.REVIEW_SCRIPT,
                )
            ),
        )
        a_legacy = _parse(
            self.review.build_parser(),
            ["--checkpoint", "ckpt.pt", "--preset", "legacy"],
            cli_presets.REVIEW_SCRIPT,
        )
        self.assertEqual(_without_preset_fields(a1), _without_preset_fields(a_legacy))

    def test_v38c_device_presets_and_explicit_override(self) -> None:
        expected = {
            "v38c-mps": ("mps", 2, 1024, False, 256, 24, 24),
            "v38c-cuda": ("cuda", 3, 512, True, 64, 4, 4),
            "v38c-cpu": ("cpu", 1, 1024, False, 64, 4, 4),
        }
        for preset, (dev, k, s, stream, replay, n_threads, rayon) in expected.items():
            ns = _parse(
                self.review.build_parser(),
                ["--checkpoint", "ckpt.pt", "--preset", preset],
                cli_presets.REVIEW_SCRIPT,
                physical_cores=8,
            )
            self.assertEqual(ns.device, dev)
            self.assertEqual(ns.rollout_engine, "pool")
            self.assertEqual(ns.pool_subpools, k)
            self.assertEqual(ns.pool_slots, s)
            self.assertEqual(ns.cuda_copy_stream, stream)
            self.assertEqual(ns.replay_slots, replay)
            self.assertEqual(ns.n_slots, 128)
            self.assertEqual(ns.n_threads, n_threads)
            self.assertEqual(ns.rayon_threads, rayon)
            self.assertEqual(ns.candidates_m, 6)
            self.assertEqual(ns.rollouts_k, 32)
            self.assertEqual(ns.max_inflections_per_seed, 16)
            self.assertEqual(ns.sell_multi_round_blinds, 2)
            self.assertTrue(ns.save_all_candidates)
            self.assertTrue(ns.use_ema)
        # explicit flags win over preset
        ns = _parse(
            self.review.build_parser(),
            [
                "--checkpoint",
                "ckpt.pt",
                "--preset",
                "v38c-mps",
                "--device",
                "cpu",
                "--pool-slots",
                "256",
                "--pool-subpools",
                "1",
                "--no-balanced-extraction",
                "--no-pwin-tie-score-ratio",
                "--no-cps-single-blind-aux",
                "--candidates-m",
                "2",
                "--rayon-threads",
                "3",
            ],
            cli_presets.REVIEW_SCRIPT,
            physical_cores=8,
        )
        self.assertEqual(ns.device, "cpu")
        self.assertEqual(ns.pool_slots, 256)
        self.assertEqual(ns.pool_subpools, 1)
        self.assertFalse(ns.balanced_extraction)
        self.assertFalse(ns.pwin_tie_score_ratio)
        self.assertFalse(ns.cps_single_blind_aux)
        self.assertEqual(ns.candidates_m, 2)
        self.assertEqual(ns.rayon_threads, 3)
        # auto preset resolves mocked devices
        for torch_mod, dev, k, s, stream, replay, n_threads, rayon in (
            (_fake_torch(mps=True), "mps", 2, 1024, False, 256, 24, 24),
            (_fake_torch(cuda=True), "cuda", 3, 512, True, 64, 4, 8),
            (_fake_torch(), "cpu", 1, 1024, False, 64, 4, 8),
        ):
            auto = _parse(
                self.review.build_parser(),
                ["--checkpoint", "ckpt.pt", "--preset", "v38c-auto"],
                cli_presets.REVIEW_SCRIPT,
                torch_module=torch_mod,
                physical_cores=24,
            )
            self.assertEqual(auto.device, dev)
            self.assertEqual(auto.pool_subpools, k)
            self.assertEqual(auto.pool_slots, s)
            self.assertEqual(auto.cuda_copy_stream, stream)
            self.assertEqual(auto.replay_slots, replay)
            self.assertEqual(auto.n_threads, n_threads)
            self.assertEqual(auto.rayon_threads, rayon)

    def test_review_print_effective_config(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.review.main(
                [
                    "--checkpoint",
                    "ckpt.pt",
                    "--preset",
                    "v38c-cpu",
                    "--print-effective-config",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(list(payload.keys()), sorted(payload.keys()))
        self.assertEqual(payload["device"], "cpu")
        self.assertEqual(payload["pool_subpools"], 1)
        self.assertEqual(payload["candidates_m"], 6)


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestPresetValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_native_stub()
        cls.review = _load_script("review_lost_games")
        cls.train = _load_script("train_token_ppo")
        cls.calibrate = _load_script("calibrate_pwin_grvc")

    def test_all_preset_keys_match_real_parser_dests(self) -> None:
        review_parser = self.review.build_parser()
        for name in cli_presets.REVIEW_PRESET_NAMES:
            preset = cli_presets.get_preset(
                cli_presets.REVIEW_SCRIPT,
                name,
                torch_module=_fake_torch(mps=True),
                physical_cores=8,
            )
            cli_presets.validate_preset_keys(
                cli_presets.REVIEW_SCRIPT, name, preset, review_parser
            )
        train_parser = self.train.build_parser()
        for name in cli_presets.TRAIN_PRESET_NAMES:
            preset = cli_presets.get_preset(
                cli_presets.TRAIN_SCRIPT,
                name,
                torch_module=_fake_torch(mps=True),
                physical_cores=8,
            )
            cli_presets.validate_preset_keys(
                cli_presets.TRAIN_SCRIPT, name, preset, train_parser
            )
        cal_parser = self.calibrate.build_parser()
        subs = cli_presets._subparsers(cal_parser)  # noqa: SLF001
        for sub in ("collect", "train"):
            preset = cli_presets.get_preset(
                cli_presets.CALIBRATE_SCRIPT,
                "v38c-auto",
                subcommand=sub,
                torch_module=_fake_torch(mps=True),
                physical_cores=8,
            )
            cli_presets.validate_preset_keys(
                cli_presets.CALIBRATE_SCRIPT,
                "v38c-auto",
                preset,
                subs[sub],
                subcommand=sub,
            )

    def test_unknown_preset_key_raises_value_error(self) -> None:
        train_parser = self.train.build_parser()
        tbad = dict(cli_presets.get_preset(cli_presets.TRAIN_SCRIPT, "legacy"))
        tbad["gise_tauu"] = 0.15
        with self.assertRaises(ValueError):
            cli_presets.validate_preset_keys(
                cli_presets.TRAIN_SCRIPT, "legacy", tbad, train_parser
            )
        cal_parser = self.calibrate.build_parser()
        csubs = cli_presets._subparsers(cal_parser)  # noqa: SLF001
        cbad = dict(
            cli_presets.get_preset(
                cli_presets.CALIBRATE_SCRIPT, "v38c-auto", subcommand="collect"
            )
        )
        cbad["max_sample_per_seed"] = 32
        with self.assertRaises(ValueError):
            cli_presets.validate_preset_keys(
                cli_presets.CALIBRATE_SCRIPT,
                "v38c-auto",
                cbad,
                csubs["collect"],
                subcommand="collect",
            )


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestTrainPresetArgparse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_native_stub()
        cls.train = _load_script("train_token_ppo")

    def test_train_legacy_defaults_and_v38c_auto_override(self) -> None:
        base = self.train.build_parser().parse_args(["--stage", "ppo"])
        base_cfg = _without_preset_fields(base)
        self.assertEqual(base_cfg["exit_loss_mode"], "hard_ce")
        self.assertFalse(base_cfg["gise_se_weight"])
        self.assertFalse(base_cfg["stop_on_win"])
        self.assertEqual(base_cfg["warmstart_shrink_alpha"], 1.0)
        self.assertEqual(base_cfg["warmstart_perturb_std"], 0.0)
        legacy = _parse(
            self.train.build_parser(),
            ["--stage", "ppo", "--preset", "legacy"],
            cli_presets.TRAIN_SCRIPT,
        )
        self.assertEqual(base_cfg, _without_preset_fields(legacy))
        auto = _parse(
            self.train.build_parser(),
            ["--stage", "ppo", "--preset", "v38c-auto"],
            cli_presets.TRAIN_SCRIPT,
            torch_module=_fake_torch(mps=True),
            physical_cores=8,
        )
        self.assertEqual(auto.device, "mps")
        self.assertEqual(auto.exit_loss_mode, "gise_soft_kl")
        self.assertEqual(auto.gise_tau, 0.15)
        self.assertEqual(auto.gise_hard_anchor_coef, 0.25)
        self.assertTrue(auto.gise_se_weight)
        self.assertTrue(auto.stop_on_win)
        self.assertEqual(auto.warmstart_shrink_alpha, 1.0)
        self.assertEqual(auto.warmstart_perturb_std, 0.0)
        self.assertTrue(auto.init_from_ema)
        self.assertEqual(auto.obs_version, "v9_all_deck")
        self.assertEqual(auto.policy_head_mode, "pointer_v1")
        self.assertTrue(auto.enable_subset_scorer)
        self.assertEqual(auto.exit_coef, 0.12)
        self.assertTrue(auto.amp_bf16)
        self.assertIs(cli_presets.STANDARD_DEFAULTS["amp_bf16"], True)
        merged = _parse(
            self.train.build_parser(),
            [
                "--stage",
                "ppo",
                "--preset",
                "v38c-auto",
                "--device",
                "cpu",
                "--exit-loss-mode",
                "hard_ce",
                "--gise-tau",
                "0.3",
                "--gise-hard-anchor-coef",
                "0.5",
                "--warmstart-shrink-alpha",
                "0.99",
                "--warmstart-perturb-std",
                "0.001",
            ],
            cli_presets.TRAIN_SCRIPT,
            torch_module=_fake_torch(mps=True),
            physical_cores=8,
        )
        self.assertEqual(merged.device, "cpu")
        self.assertEqual(merged.exit_loss_mode, "hard_ce")
        self.assertEqual(merged.gise_tau, 0.3)
        self.assertEqual(merged.gise_hard_anchor_coef, 0.5)
        self.assertEqual(merged.warmstart_shrink_alpha, 0.99)
        self.assertEqual(merged.warmstart_perturb_std, 0.001)

    def test_train_print_effective_config(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.train.main(
                [
                    "--stage",
                    "ppo",
                    "--preset",
                    "v38c-auto",
                    "--device",
                    "cpu",
                    "--print-effective-config",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(list(payload.keys()), sorted(payload.keys()))
        self.assertEqual(payload["device"], "cpu")
        self.assertEqual(payload["exit_loss_mode"], "gise_soft_kl")
        self.assertEqual(payload["gise_tau"], 0.15)


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestCalibratePresetArgparse(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.calibrate = _load_script("calibrate_pwin_grvc")

    def test_calibrate_defaults_and_v38c_auto(self) -> None:
        p = self.calibrate.build_parser()
        base = p.parse_args(
            ["collect", "--checkpoint", "ckpt.pt", "--out", "out.npz"]
        )
        self.assertEqual(base.device, "cpu")
        self.assertEqual(base.seeds_start, 0)
        self.assertEqual(base.num_seeds, 50)
        self.assertEqual(base.n_slots, 128)
        self.assertEqual(base.max_samples_per_seed, 64)
        self.assertFalse(base.use_ema)
        for torch_mod, dev in (
            (_fake_torch(mps=True), "mps"),
            (_fake_torch(cuda=True), "cuda"),
            (_fake_torch(), "cpu"),
        ):
            ns = _parse(
                self.calibrate.build_parser(),
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v38c-auto",
                ],
                cli_presets.CALIBRATE_SCRIPT,
                torch_module=torch_mod,
                physical_cores=8,
            )
            self.assertEqual(ns.device, dev)
            self.assertTrue(ns.use_ema)
            self.assertEqual(ns.seeds_start, 0)
            self.assertEqual(ns.num_seeds, 1800)
            self.assertEqual(ns.n_slots, 128)
            self.assertEqual(ns.n_threads, 24 if dev == "mps" else 4)
            self.assertEqual(ns.max_samples_per_seed, 32)
        # val split + explicit overrides win over preset
        ns = _parse(
            self.calibrate.build_parser(),
            [
                "collect",
                "--checkpoint",
                "ckpt.pt",
                "--out",
                "val.npz",
                "--preset",
                "v38c-auto",
                "--device",
                "cpu",
                "--seeds-start",
                "1800",
                "--num-seeds",
                "200",
                "--n-slots",
                "64",
            ],
            cli_presets.CALIBRATE_SCRIPT,
            torch_module=_fake_torch(mps=True),
            physical_cores=8,
        )
        self.assertEqual(ns.device, "cpu")
        self.assertEqual(ns.seeds_start, 1800)
        self.assertEqual(ns.num_seeds, 200)
        self.assertEqual(ns.n_slots, 64)
        self.assertEqual(ns.max_samples_per_seed, 32)
        # train subcommand
        tr = _parse(
            self.calibrate.build_parser(),
            [
                "train",
                "--checkpoint",
                "ckpt.pt",
                "--train-data",
                "tr.npz",
                "--val-data",
                "va.npz",
                "--out-checkpoint",
                "out.pt",
                "--preset",
                "v38c-auto",
            ],
            cli_presets.CALIBRATE_SCRIPT,
            torch_module=_fake_torch(mps=True),
            physical_cores=8,
        )
        self.assertEqual(tr.device, "mps")
        self.assertTrue(tr.use_ema)
        self.assertEqual(tr.epochs, 20)
        self.assertEqual(tr.lr, 1.0e-3)
        self.assertEqual(tr.batch_size, 512)
        tr2 = _parse(
            self.calibrate.build_parser(),
            [
                "train",
                "--checkpoint",
                "ckpt.pt",
                "--train-data",
                "tr.npz",
                "--val-data",
                "va.npz",
                "--out-checkpoint",
                "out.pt",
                "--preset",
                "v38c-auto",
                "--epochs",
                "5",
                "--lr",
                "0.002",
            ],
            cli_presets.CALIBRATE_SCRIPT,
            torch_module=_fake_torch(mps=True),
            physical_cores=8,
        )
        self.assertEqual(tr2.epochs, 5)
        self.assertEqual(tr2.lr, 0.002)

    def test_calibrate_v39c_auto_and_invalid_window_guard(self) -> None:
        cal_parser = self.calibrate.build_parser()
        subs = cli_presets._subparsers(cal_parser)  # noqa: SLF001
        for sub in ("collect", "train"):
            preset = cli_presets.get_preset(
                cli_presets.CALIBRATE_SCRIPT,
                "v39c-auto",
                subcommand=sub,
                torch_module=_fake_torch(mps=True),
                physical_cores=8,
            )
            cli_presets.validate_preset_keys(
                cli_presets.CALIBRATE_SCRIPT,
                "v39c-auto",
                preset,
                subs[sub],
                subcommand=sub,
            )
        for torch_mod, dev in (
            (_fake_torch(mps=True), "mps"),
            (_fake_torch(cuda=True), "cuda"),
            (_fake_torch(), "cpu"),
        ):
            ns = _parse(
                self.calibrate.build_parser(),
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-auto",
                ],
                cli_presets.CALIBRATE_SCRIPT,
                torch_module=torch_mod,
                physical_cores=8,
            )
            self.assertEqual(ns.device, dev)
            self.assertEqual(ns.seeds_start, 18000)
            self.assertEqual(ns.num_seeds, 2000)
            self.assertEqual(ns.exit_seed_max_index, 19999)

        # Direct CLI invalid v39c windows fail fast before collection/training.
        invalid_cases = (
            [
                "collect",
                "--checkpoint",
                "ckpt.pt",
                "--out",
                "out.npz",
                "--preset",
                "v39c-cpu",
                "--seeds-start",
                "0",
                "--num-seeds",
                "2000",
                "--exit-seed-max-index",
                "1999",
            ],
            [
                "collect",
                "--checkpoint",
                "ckpt.pt",
                "--out",
                "out.npz",
                "--preset",
                "v39c-cpu",
                "--seeds-start",
                "16000",
                "--num-seeds",
                "500",
                "--exit-seed-max-index",
                "16499",
            ],
            [
                "train",
                "--checkpoint",
                "ckpt.pt",
                "--train-data",
                "tr.npz",
                "--val-data",
                "va.npz",
                "--out-checkpoint",
                "out.pt",
                "--preset",
                "v39c-cpu",
                "--exit-seed-max-index",
                "1999",
            ],
        )
        with mock.patch.object(
            self.calibrate,
            "collect_greedy_calibration",
            return_value={"ok": True},
        ) as collect_mock, mock.patch.object(
            self.calibrate,
            "calibrate_pwin_head",
            return_value={"ok": True},
        ) as train_mock:
            for argv in invalid_cases:
                with self.subTest(argv=argv):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = self.calibrate.main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn("[grvc] rejected", err.getvalue())
            collect_mock.assert_not_called()
            train_mock.assert_not_called()

            # Valid v39c preset paths reach the underlying functions with guard ON.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_collect = self.calibrate.main(
                    [
                        "collect",
                        "--checkpoint",
                        "ckpt.pt",
                        "--out",
                        "out.npz",
                        "--preset",
                        "v39c-cpu",
                    ]
                )
            self.assertEqual(rc_collect, 0)
            self.assertTrue(
                collect_mock.call_args.kwargs.get("v39c_guard") is True
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_train = self.calibrate.main(
                    [
                        "train",
                        "--checkpoint",
                        "ckpt.pt",
                        "--train-data",
                        "tr.npz",
                        "--val-data",
                        "va.npz",
                        "--out-checkpoint",
                        "out.pt",
                        "--preset",
                        "v39c-cpu",
                    ]
                )
            self.assertEqual(rc_train, 0)
            self.assertTrue(
                train_mock.call_args.kwargs.get("v39c_guard") is True
            )

    def test_calibrate_v39c_grvc_collect_and_train_subwindows(self) -> None:
        with mock.patch.object(
            self.calibrate,
            "collect_greedy_calibration",
            return_value={"ok": True},
        ) as collect_mock, mock.patch.object(
            self.calibrate,
            "calibrate_pwin_head",
            return_value={"ok": True},
        ) as train_mock:
            # Allowed GRVC sub-windows with pure v39c-mps preset (no workaround).
            for start, count in (
                (18000, 1600),
                (19600, 400),
                (18000, 1800),
                (19800, 200),
                (18000, 2000),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = self.calibrate.main(
                        [
                            "collect",
                            "--checkpoint",
                            "ckpt.pt",
                            "--out",
                            "out.npz",
                            "--preset",
                            "v39c-mps",
                            "--seeds-start",
                            str(start),
                            "--num-seeds",
                            str(count),
                            "--exit-seed-max-index",
                            "19999",
                        ]
                    )
                self.assertEqual(rc, 0, (start, count))
                kwargs = collect_mock.call_args.kwargs
                self.assertTrue(kwargs["v39c_guard"])
                self.assertEqual(kwargs["seeds_start"], start)
                self.assertEqual(kwargs["num_seeds"], count)
                self.assertEqual(kwargs["exit_seed_max_index"], 19999)

            # v39c GRVC train contract: full-window max-index check passes with
            # preset default 19999 (dataset sub-windows validated on load).
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_train = self.calibrate.main(
                    [
                        "train",
                        "--checkpoint",
                        "ckpt.pt",
                        "--train-data",
                        "tr.npz",
                        "--val-data",
                        "va.npz",
                        "--out-checkpoint",
                        "out.pt",
                        "--preset",
                        "v39c-mps",
                    ]
                )
            self.assertEqual(rc_train, 0)
            self.assertTrue(train_mock.call_args.kwargs["v39c_guard"])
            self.assertEqual(
                train_mock.call_args.kwargs["exit_seed_max_index"], 19999
            )

            collect_mock.reset_mock()
            train_mock.reset_mock()
            invalid_cases = (
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "17999",
                    "--num-seeds",
                    "2",
                    "--exit-seed-max-index",
                    "19999",
                ],
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "18000",
                    "--num-seeds",
                    "2001",
                    "--exit-seed-max-index",
                    "19999",
                ],
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "18000",
                    "--num-seeds",
                    "1600",
                    "--exit-seed-max-index",
                    "18999",
                ],
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "0",
                    "--num-seeds",
                    "2000",
                    "--exit-seed-max-index",
                    "1999",
                ],
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "14000",
                    "--num-seeds",
                    "2000",
                    "--exit-seed-max-index",
                    "19999",
                ],
                [
                    "collect",
                    "--checkpoint",
                    "ckpt.pt",
                    "--out",
                    "out.npz",
                    "--preset",
                    "v39c-mps",
                    "--seeds-start",
                    "18000",
                    "--num-seeds",
                    "0",
                    "--exit-seed-max-index",
                    "19999",
                ],
                [
                    "train",
                    "--checkpoint",
                    "ckpt.pt",
                    "--train-data",
                    "tr.npz",
                    "--val-data",
                    "va.npz",
                    "--out-checkpoint",
                    "out.pt",
                    "--preset",
                    "v39c-mps",
                    "--exit-seed-max-index",
                    "19998",
                ],
            )
            for argv in invalid_cases:
                with self.subTest(argv=argv):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        rc = self.calibrate.main(argv)
                    self.assertEqual(rc, 2)
                    self.assertIn("[grvc] rejected", err.getvalue())
            collect_mock.assert_not_called()
            train_mock.assert_not_called()

    def test_calibrate_main_cuda_device_prefix_guard_env(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = self.calibrate.main(
                    [
                        "collect",
                        "--checkpoint",
                        "ckpt.pt",
                        "--out",
                        "out.npz",
                        "--device",
                        "cuda:0",
                        "--print-effective-config",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "3")
            self.assertEqual(json.loads(buf.getvalue())["device"], "cuda:0")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_cpu = self.calibrate.main(
                    [
                        "collect",
                        "--checkpoint",
                        "ckpt.pt",
                        "--out",
                        "out.npz",
                        "--preset",
                        "v39c-cpu",
                        "--print-effective-config",
                    ]
                )
            self.assertEqual(rc_cpu, 0)
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "")

    def test_grvc_v39c_dataset_guard_rejects_out_of_window_seeds(self) -> None:
        import numpy as np

        from balatro_fsd.review.grvc_calibration import load_grvc_dataset

        def _write(
            path: Path,
            seeds: list[str],
            *,
            seeds_start: int | None = None,
            num_seeds: int | None = None,
        ) -> Path:
            n = len(seeds)
            payload = dict(
                global_obs=np.zeros((n, 211), dtype=np.float32),
                group_obs=np.zeros((n, 825), dtype=np.float32),
                cat_ids=np.zeros((n, 336), dtype=np.int64),
                pad_mask=np.zeros((n, 49), dtype=np.uint8),
                physics_summary=np.zeros((n, 64), dtype=np.float32),
                terminal_win=np.zeros((n,), dtype=np.uint8),
                ante=np.ones((n,), dtype=np.int16),
                phase_idx=np.zeros((n,), dtype=np.int16),
                seed_ids=np.asarray(seeds, dtype=str),
                decision_indices=np.zeros((n,), dtype=np.int32),
            )
            if seeds_start is not None:
                payload["seeds_start"] = np.asarray(seeds_start, dtype=np.int32)
            if num_seeds is not None:
                payload["num_seeds"] = np.asarray(num_seeds, dtype=np.int32)
            np.savez_compressed(path, **payload)
            return path

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            valid = _write(tmp / "valid.npz", ["EXIT_TRAIN_18000"])
            loaded = load_grvc_dataset(
                valid, exit_seed_max_index=19999, v39c_guard=True
            )
            self.assertEqual(list(loaded["seed_ids"]), ["EXIT_TRAIN_18000"])
            # Sub-window datasets (1600/400 and 1800/200 splits) pass without
            # covering all 2000 seeds, including persisted metadata.
            for start, count, seeds in (
                (18000, 1600, ["EXIT_TRAIN_18000", "EXIT_TRAIN_19599"]),
                (19600, 400, ["EXIT_TRAIN_19600", "EXIT_TRAIN_19999"]),
                (18000, 1800, ["EXIT_TRAIN_18000", "EXIT_TRAIN_19799"]),
                (19800, 200, ["EXIT_TRAIN_19800", "EXIT_TRAIN_19999"]),
                (18000, 2000, ["EXIT_TRAIN_18000"]),
            ):
                sub = _write(
                    tmp / f"sub_{start}_{count}.npz",
                    seeds,
                    seeds_start=start,
                    num_seeds=count,
                )
                loaded_sub = load_grvc_dataset(
                    sub, exit_seed_max_index=19999, v39c_guard=True
                )
                self.assertEqual(len(loaded_sub["seed_ids"]), len(seeds))
            for bad_seed in (
                "EXIT_TRAIN_0",
                "EXIT_TRAIN_16000",
                "EXIT_TRAIN_17999",
                "EXIT_TRAIN_20000",
                "GOLD_BENCH_0",
                "GOLD_HOLDOUT1_0",
                "SEALED_HOLDOUT2_0",
                "EXIT_TRAIN_018000",
            ):
                bad = _write(tmp / f"bad_{bad_seed}.npz", [bad_seed])
                with self.subTest(seed=bad_seed):
                    with self.assertRaises((ValueError, TypeError)):
                        load_grvc_dataset(
                            bad, exit_seed_max_index=19999, v39c_guard=True
                        )
            # Out-of-window metadata is rejected even if sample ids are in-window.
            for start, count in ((14000, 2000), (0, 2000), (17999, 2), (18000, 2001)):
                bad_meta = _write(
                    tmp / f"bad_meta_{start}_{count}.npz",
                    ["EXIT_TRAIN_18000"],
                    seeds_start=start,
                    num_seeds=count,
                )
                with self.subTest(meta=(start, count)):
                    with self.assertRaises(ValueError):
                        load_grvc_dataset(
                            bad_meta, exit_seed_max_index=19999, v39c_guard=True
                        )
            # Seed outside declared sub-window metadata is rejected.
            inconsistent = _write(
                tmp / "inconsistent.npz",
                ["EXIT_TRAIN_19999"],
                seeds_start=18000,
                num_seeds=1600,
            )
            with self.assertRaises(ValueError):
                load_grvc_dataset(
                    inconsistent, exit_seed_max_index=19999, v39c_guard=True
                )
            # Wrong max-index contract rejected even with valid sub-window seeds.
            with self.assertRaises(ValueError):
                load_grvc_dataset(valid, exit_seed_max_index=19998, v39c_guard=True)

    def test_calibrate_print_effective_config_both_positions(self) -> None:
        for argv in (
            [
                "collect",
                "--checkpoint",
                "ckpt.pt",
                "--out",
                "out.npz",
                "--preset",
                "v38c-auto",
                "--device",
                "cpu",
                "--print-effective-config",
            ],
            [
                "--preset",
                "v38c-auto",
                "collect",
                "--checkpoint",
                "ckpt.pt",
                "--out",
                "out.npz",
                "--device",
                "cpu",
                "--print-effective-config",
            ],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = self.calibrate.main(argv)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(list(payload.keys()), sorted(payload.keys()))
            self.assertEqual(payload["command"], "collect")
            self.assertEqual(payload["num_seeds"], 1800)
            self.assertEqual(payload["max_samples_per_seed"], 32)


class TestPipelineDryRunAndGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = _load_script("run_v38_pipeline")

    def test_dry_run_plan_mps_cuda_cpu_and_auto_mock(self) -> None:
        for preset, dev in (
            ("v38c-mps", "mps"),
            ("v38c-cuda", "cuda"),
            ("v38c-cpu", "cpu"),
        ):
            plan = self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/entity_token_v38b_seg2.pt",
                run_name="v38c",
                preset=preset,
            )
            self.assertEqual(plan["resolved_device"], dev)
            gate = plan["stages"][0]["gate"]
            self.assertEqual(gate["val_ece_lt"], 0.08)
            self.assertEqual(gate["abs_train_val_ece_lte"], 0.025)
            self.assertEqual(
                [s["name"] for s in plan["stages"]],
                ["grvc", "reanalyze", "audit_exit_dataset", "train"],
            )
            grvc_cmds = [c["command"] for c in plan["stages"][0]["commands"]]
            expected_python = self.pipeline._resolve_python_executable()
            self.assertEqual(len(grvc_cmds), 3)
            self.assertTrue(all(c[0] == expected_python for c in grvc_cmds))
            self.assertTrue(
                all(c[c.index("--preset") + 1] == preset for c in grvc_cmds)
            )
            self.assertIn("--device", grvc_cmds[0])
            self.assertEqual(grvc_cmds[0][grvc_cmds[0].index("--device") + 1], dev)
            self.assertEqual(
                grvc_cmds[0][grvc_cmds[0].index("--seeds-start") + 1], "0"
            )
            self.assertEqual(
                grvc_cmds[0][grvc_cmds[0].index("--num-seeds") + 1], "1800"
            )
            self.assertEqual(
                grvc_cmds[1][grvc_cmds[1].index("--seeds-start") + 1], "1800"
            )
            self.assertEqual(
                grvc_cmds[1][grvc_cmds[1].index("--num-seeds") + 1], "200"
            )
            review_cmd = plan["stages"][1]["commands"][0]["command"]
            self.assertEqual(review_cmd[1], "scripts/review_lost_games.py")
            self.assertEqual(
                review_cmd[review_cmd.index("--preset") + 1], preset
            )
            self.assertEqual(
                review_cmd[review_cmd.index("--num-seeds") + 1], "2000"
            )
            self.assertIn("--balanced-extraction", review_cmd)
            self.assertIn("--pwin-tie-score-ratio", review_cmd)
            self.assertIn("--cps-single-blind-aux", review_cmd)
            self.assertNotIn("--save-all-candidates", review_cmd)
            audit_stage = plan["stages"][2]
            self.assertEqual(audit_stage["name"], "audit_exit_dataset")
            self.assertTrue(audit_stage["gate"]["must_pass"])
            train_cmd = plan["stages"][3]["commands"][0]["command"]
            self.assertEqual(train_cmd[1], "scripts/train_token_ppo.py")
            self.assertEqual(train_cmd[train_cmd.index("--stage") + 1], "ppo")
            self.assertEqual(train_cmd[train_cmd.index("--preset") + 1], preset)
            self.assertEqual(train_cmd[train_cmd.index("--device") + 1], dev)
            self.assertEqual(
                train_cmd[train_cmd.index("--exit-seed-max-index") + 1], "1999"
            )
            self.assertIn("--amp-bf16", train_cmd)
            self.assertIn("--policy-head-mode", train_cmd)
            self.assertEqual(
                train_cmd[train_cmd.index("--policy-head-mode") + 1], "pointer_v1"
            )
            self.assertEqual(
                train_cmd[train_cmd.index("--gae-lambda-combat") + 1], "0.88"
            )
            self.assertEqual(
                train_cmd[train_cmd.index("--gae-lambda-macro") + 1], "0.975"
            )
            self.assertEqual(
                train_cmd[train_cmd.index("--fdr-mix-ratio") + 1], "0.25"
            )
            for cmd in (grvc_cmds[0], grvc_cmds[1], grvc_cmds[2], review_cmd, train_cmd):
                self.assertEqual(
                    cmd[cmd.index("--exit-seed-max-index") + 1], "1999"
                )
            self.assertIn("artifacts/v38c/entity_token_v38c_final.pt", plan["expected_outputs"])
            self.assertIn(
                "artifacts/v38c/v38c_grvc_calibrated.pt", plan["expected_outputs"]
            )
            self.assertIn(
                "artifacts/v38c/v38c_exit_all_candidates.jsonl", plan["expected_outputs"]
            )
        for torch_mod, dev in (
            (_fake_torch(mps=True), "mps"),
            (_fake_torch(cuda=True), "cuda"),
            (_fake_torch(), "cpu"),
        ):
            plan = self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="run",
                preset="v38c-auto",
                torch_module=torch_mod,
            )
            self.assertEqual(plan["resolved_device"], dev)
            self.assertTrue(
                all(
                    "--preset" in c["command"]
                    for s in plan["stages"]
                    if s["name"] != "audit_exit_dataset"
                    for c in s["commands"]
                )
            )

    def test_from_step_and_cli_dry_run(self) -> None:
        plan_re = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v38c",
            preset="v38c-cpu",
            from_step="reanalyze",
        )
        self.assertEqual(
            [s["name"] for s in plan_re["stages"]],
            ["reanalyze", "audit_exit_dataset", "train"],
        )
        review_cmd = plan_re["stages"][0]["commands"][0]["command"]
        self.assertIn("artifacts/v38c/v38c_grvc_calibrated.pt", review_cmd)
        plan_tr = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v38c",
            preset="v38c-cpu",
            from_step="train",
        )
        self.assertEqual(
            [s["name"] for s in plan_tr["stages"]],
            ["audit_exit_dataset", "train"],
        )
        train_cmd = plan_tr["stages"][-1]["commands"][0]["command"]
        self.assertIn("artifacts/v38c/v38c_grvc_calibrated.pt", train_cmd)
        self.assertIn("artifacts/v38c/v38c_exit_all_candidates.jsonl", train_cmd)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.pipeline.main(
                [
                    "--checkpoint",
                    "artifacts/ckpt.pt",
                    "--run-name",
                    "v38c",
                    "--preset",
                    "v38c-cuda",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["resolved_device"], "cuda")
        self.assertEqual(len(payload["stages"]), 4)
        self.assertIn("resolved", payload)
        self.assertEqual(payload["resolved"]["resolved_device"], "cuda")
        self.assertEqual(
            payload["stages"][0]["commands"][0]["command"][0],
            self.pipeline._resolve_python_executable(),
        )
        for stage in payload["stages"]:
            if stage["name"] == "audit_exit_dataset":
                continue
            for entry in stage["commands"]:
                cmd = entry["command"]
                self.assertEqual(cmd[cmd.index("--preset") + 1], "v38c-cuda")

    def test_pipeline_v39c_mps_grvc_commands_pass_subwindow_guards(self) -> None:
        calibrate = _load_script("calibrate_pwin_grvc")
        plan = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/does-not-matter.pt",
            run_name="v39c-pre",
            preset="v39c-mps",
        )
        self.assertEqual(plan["resolved_device"], "mps")
        grvc_cmds = [c["command"] for c in plan["stages"][0]["commands"]]
        self.assertEqual(len(grvc_cmds), 3)
        for cmd in grvc_cmds:
            argv = list(cmd[2:])
            args = cli_presets.parse_args_with_preset(
                calibrate.build_parser(),
                cli_presets.CALIBRATE_SCRIPT,
                argv,
            )
            self.assertTrue(
                calibrate.validate_v39c_cli_args(args),
                (args.command, args),
            )
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertEqual(
            review_cmd[review_cmd.index("--preset") + 1], "v39c-mps"
        )
        audit_cmd = plan["stages"][2]["commands"][0]["command"]
        self.assertEqual(
            audit_cmd[audit_cmd.index("--exit-seed-max-index") + 1], "19999"
        )

    def test_seed_window_dynamic_paths_gate_and_torch_py(self) -> None:
        plan = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v38g",
            preset="v38c-cpu",
            seeds_start=6000,
            num_seeds=2000,
            exit_seed_max_index=7999,
            audit_exit_dataset=True,
        )
        self.assertEqual(plan["seeds_start"], 6000)
        self.assertEqual(plan["num_seeds"], 2000)
        self.assertEqual(plan["exit_seed_max_index"], 7999)
        self.assertEqual(
            plan["paths"]["grvc_train_npz"],
            "artifacts/v38g/grvc_train_6000_7799.npz",
        )
        self.assertEqual(
            plan["paths"]["grvc_val_npz"],
            "artifacts/v38g/grvc_val_7800_7999.npz",
        )
        grvc_cmds = [c["command"] for c in plan["stages"][0]["commands"]]
        self.assertEqual(
            grvc_cmds[0][grvc_cmds[0].index("--seeds-start") + 1], "6000"
        )
        self.assertEqual(
            grvc_cmds[0][grvc_cmds[0].index("--num-seeds") + 1], "1800"
        )
        self.assertEqual(
            grvc_cmds[1][grvc_cmds[1].index("--seeds-start") + 1], "7800"
        )
        self.assertEqual(
            grvc_cmds[1][grvc_cmds[1].index("--num-seeds") + 1], "200"
        )
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertEqual(
            review_cmd[review_cmd.index("--seeds-start") + 1], "6000"
        )
        self.assertEqual(
            review_cmd[review_cmd.index("--num-seeds") + 1], "2000"
        )
        self.assertEqual(
            review_cmd[review_cmd.index("--exit-seed-max-index") + 1], "7999"
        )
        audit_stage = plan["stages"][2]
        self.assertEqual(audit_stage["name"], "audit_exit_dataset")
        self.assertTrue(audit_stage["gate"]["must_pass"])
        audit_cmd = audit_stage["commands"][0]["command"]
        self.assertIn("--fail-on-warn", audit_cmd)
        self.assertEqual(
            audit_cmd[audit_cmd.index("--exit-seed-max-index") + 1], "7999"
        )
        train_cmd = plan["stages"][3]["commands"][0]["command"]
        self.assertEqual(
            train_cmd[train_cmd.index("--exit-seed-max-index") + 1], "7999"
        )
        for stage in plan["stages"]:
            if stage["name"] == "audit_exit_dataset":
                continue
            for entry in stage["commands"]:
                cmd = entry["command"]
                self.assertEqual(cmd[cmd.index("--preset") + 1], "v38c-cpu")
                self.assertEqual(
                    cmd[0], self.pipeline._resolve_python_executable()
                )

        default_plan = self.pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt", run_name="v38c"
        )
        self.assertEqual(
            default_plan["paths"]["grvc_train_npz"],
            "artifacts/v38c/grvc_train_0_1799.npz",
        )
        self.assertEqual(
            default_plan["paths"]["grvc_val_npz"],
            "artifacts/v38c/grvc_val_1800_1999.npz",
        )
        with self.assertRaises(ValueError):
            self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="bad",
                seeds_start=6000,
                num_seeds=2000,
                exit_seed_max_index=7000,
            )
        # Core generation overrides and single-source standard defaults.
        gen_plan = self.pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/v38h_seg12.pt",
            gen_tag="v39a",
            preset="v38c-cpu",
            seeds_start=6000,
            num_seeds=2000,
            exit_seed_max_index=7999,
            prev_exit_dataset="artifacts/v38h_exit.npz",
            end_segment=12,
            loss_terminal_score_coef=0.01,
            value_v_min=-0.1,
            critic_warmup_updates=2,
            score_ratio_tie_tau=0.03,
            balanced_extraction=False,
            pwin_tie_score_ratio=False,
            cps_single_blind_aux=False,
            audit_exit_dataset=True,
            amp_bf16=True,
            torch_module=_fake_torch(),
        )
        self.assertEqual(gen_plan["gen_tag"], "v39a")
        self.assertEqual(gen_plan["parent_ckpt"], "artifacts/v38h_seg12.pt")
        self.assertEqual(gen_plan["end_segment"], 12)
        self.assertEqual(gen_plan["prev_exit_dataset"], "artifacts/v38h_exit.npz")
        self.assertEqual(gen_plan["loss_terminal_score_coef"], 0.01)
        self.assertEqual(gen_plan["value_v_min"], -0.1)
        self.assertEqual(gen_plan["critic_warmup_updates"], 2)
        self.assertEqual(gen_plan["score_ratio_tie_tau"], 0.03)
        self.assertEqual(gen_plan["resolved"]["architecture"]["num_layers"], 4)
        self.assertEqual(gen_plan["resolved"]["architecture"]["d_model"], 256)
        self.assertEqual(gen_plan["resolved"]["architecture"]["nhead"], 4)
        self.assertTrue(gen_plan["resolved"]["amp_bf16"])
        self.assertEqual(gen_plan["resolved"]["gae_lambda_combat"], 0.88)
        self.assertEqual(gen_plan["resolved"]["gae_lambda_macro"], 0.975)
        self.assertEqual(gen_plan["resolved"]["fdr_mix_ratio"], 0.25)
        self.assertTrue(gen_plan["resolved"]["audit_exit_dataset_must_pass"])
        self.assertEqual(gen_plan["resolved"]["balanced_extraction"], False)
        self.assertEqual(gen_plan["resolved"]["pwin_tie_score_ratio"], False)
        self.assertEqual(gen_plan["resolved"]["cps_single_blind_aux"], False)
        self.assertIn("artifacts/v39a", gen_plan["paths"]["run_dir"])
        review = gen_plan["stages"][1]["commands"][0]["command"]
        self.assertIn("--no-balanced-extraction", review)
        self.assertIn("--no-pwin-tie-score-ratio", review)
        self.assertIn("--no-cps-single-blind-aux", review)
        train = gen_plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(train[1], "scripts/run_v32a_converge.py")
        self.assertEqual(train[train.index("--end-segment") + 1], "12")
        self.assertIn("--extra-train-flag=--loss-terminal-score-coef", train)
        self.assertIn("--extra-train-flag=0.01", train)
        self.assertIn("--extra-train-flag=--value-v-min", train)
        self.assertIn("--extra-train-flag=-0.1", train)
        self.assertIn("--extra-train-flag=--critic-warmup-updates", train)
        self.assertIn("--extra-train-flag=2", train)
        self.assertIn("--extra-train-flag=--score-ratio-tie-tau", train)
        self.assertIn("--extra-train-flag=0.03", train)
        self.assertIn(
            "--extra-train-flag=--exit-dataset", train
        )
        self.assertIn(
            "--extra-train-flag=artifacts/v38h_exit.npz,artifacts/v39a/v39a_exit_all_candidates.jsonl",
            train,
        )
        with self.assertRaises(ValueError):
            self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="bad",
                seeds_start=-1,
                num_seeds=2000,
            )
        with self.assertRaises(ValueError):
            self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="bad",
                num_seeds=1,
            )
        with mock.patch.dict(
            os.environ, {"TORCH_PY": "/fake/torch/python"}, clear=False
        ):
            plan_torch = self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt", run_name="v38c"
            )
            for stage in plan_torch["stages"]:
                for entry in stage["commands"]:
                    self.assertEqual(entry["command"][0], "/fake/torch/python")

    def test_grvc_gate_pass_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good = tmp / "good.json"
            good.write_text(
                json.dumps(
                    {
                        "val": {"after": {"valECE": 0.05}},
                        "train": {"after": {"valECE": 0.06}},
                        "policy_logits_max_abs_diff": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            ok, details = self.pipeline.check_grvc_gate(good)
            self.assertTrue(ok, details)
            for report in (
                {
                    "val": {"after": {"valECE": 0.09}},
                    "train": {"after": {"valECE": 0.09}},
                    "policy_logits_max_abs_diff": 0.0,
                },
                {
                    "val": {"after": {"valECE": 0.05}},
                    "train": {"after": {"valECE": 0.0751}},
                    "policy_logits_max_abs_diff": 0.0,
                },
                {
                    "val": {"after": {"valECE": 0.05}},
                    "train": {"after": {"valECE": 0.05}},
                    "policy_logits_max_abs_diff": 1.0e-6,
                },
            ):
                path = tmp / "bad.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                ok, _details = self.pipeline.check_grvc_gate(path)
                self.assertFalse(ok)
            ok, _details = self.pipeline.check_grvc_gate(tmp / "missing.json")
            self.assertFalse(ok)
            ok, details = self.pipeline.check_grvc_gate(
                {
                    "val_ece": 0.05,
                    "train_ece": 0.06,
                    "policy_logits_max_abs_diff": 0.0,
                }
            )
            self.assertTrue(ok, details)
            ok, _details = self.pipeline.check_grvc_gate(
                {
                    "valECE": 0.05,
                    "train": {"trainECE": 0.06},
                    "policy_logits": {"max_abs_diff": 0.0},
                }
            )
            self.assertTrue(ok)
            self.assertEqual(cli_presets.GRVC_GATE_VAL_ECE_MAX, 0.08)
            self.assertEqual(
                cli_presets.GRVC_GATE_ABS_TRAIN_VAL_ECE_GAP_MAX, 0.025
            )
            # val_ece is strict (< 0.08); train/val gap is inclusive (<= 0.025).
            ok, _details = self.pipeline.check_grvc_gate(
                {
                    "val_ece": 0.08,
                    "train_ece": 0.08,
                    "policy_logits_max_abs_diff": 0.0,
                }
            )
            self.assertFalse(ok)
            ok, details = self.pipeline.check_grvc_gate(
                {
                    "val_ece": 0.05,
                    "train_ece": 0.075,
                    "policy_logits_max_abs_diff": 0.0,
                }
            )
            self.assertTrue(ok, details)
            ok, _details = self.pipeline.check_grvc_gate(
                {
                    "val_ece": 0.05,
                    "train_ece": 0.0751,
                    "policy_logits_max_abs_diff": 0.0,
                }
            )
            self.assertFalse(ok)


class TestV39aMaxInflectionsDefaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = _load_script("run_v38_pipeline")
        cls.review = _load_script("review_lost_games")

    def test_standard_default_is_12000_and_reaches_review_command(self) -> None:
        self.assertEqual(cli_presets.STANDARD_DEFAULTS["max_inflections"], 12000)
        self.assertEqual(self.pipeline.DEFAULT_MAX_INFLECTIONS, 12000)
        self.assertEqual(
            self.pipeline.build_parser()
            .parse_args(["--checkpoint", "artifacts/ckpt.pt"])
            .max_inflections,
            12000,
        )
        plan = self.pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            gen_tag="v39a",
            preset="v38c-cpu",
        )
        self.assertEqual(plan["max_inflections"], 12000)
        self.assertEqual(plan["resolved"]["max_inflections"], 12000)
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertEqual(review_cmd[review_cmd.index("--max-inflections") + 1], "12000")

    def test_override_propagates_via_plan_and_cli_dry_run(self) -> None:
        plan = self.pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            gen_tag="v39a",
            preset="v38c-cpu",
            max_inflections=4321,
        )
        self.assertEqual(plan["max_inflections"], 4321)
        self.assertEqual(plan["resolved"]["max_inflections"], 4321)
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        self.assertEqual(review_cmd[review_cmd.index("--max-inflections") + 1], "4321")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.pipeline.main(
                [
                    "--checkpoint",
                    "artifacts/ckpt.pt",
                    "--run-name",
                    "v39a",
                    "--preset",
                    "v38c-cpu",
                    "--max-inflections",
                    "777",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["max_inflections"], 777)
        self.assertEqual(payload["resolved"]["max_inflections"], 777)
        cli_review_cmd = payload["stages"][1]["commands"][0]["command"]
        self.assertEqual(
            cli_review_cmd[cli_review_cmd.index("--max-inflections") + 1], "777"
        )
        with self.assertRaises(ValueError):
            self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="v39a",
                max_inflections=0,
            )

    def test_review_cli_default_matches_standard_default(self) -> None:
        parser = self.review.build_parser()
        args = parser.parse_args(["--checkpoint", "artifacts/ckpt.pt"])
        self.assertEqual(args.max_inflections, 12000)
        cfg = self.review.args_to_config(args)
        self.assertEqual(cfg.max_inflections, 12000)
        custom = parser.parse_args(
            ["--checkpoint", "artifacts/ckpt.pt", "--max-inflections", "999"]
        )
        self.assertEqual(self.review.args_to_config(custom).max_inflections, 999)


if __name__ == "__main__":
    unittest.main()
