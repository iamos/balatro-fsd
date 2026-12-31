"""Regression tests for v39 pipeline wiring P0/P1 fixes.

Covers P0-1 preset propagation, P0-4 pre-rollout value-support reprojection,
P1-1 default review categories, P1-2 GISE tie-break fail-fast, P1-3 JSONL
acceptance metadata, P1-4 large-scale truncation report gate, P1-5 canonical
amp_bf16=True, and P1-7 mandatory seed_ids metadata.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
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

HAS_NUMPY = np is not None
HAS_TORCH = torch is not None
HAS_TORCH_AND_NUMPY = HAS_TORCH and HAS_NUMPY

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_v39_wire_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_native_stub() -> None:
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


def _flag_value(cmd: list[str], flag: str) -> str:
    if flag not in cmd:
        raise AssertionError(f"missing flag {flag!r} in {cmd}")
    return cmd[cmd.index(flag) + 1]


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestP01PipelinePresetPropagation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _ensure_native_stub()
        cls.pipeline = _load_script("run_v38_pipeline")
        cls.converge = _load_script("run_v32a_converge")
        cls.train = _load_script("train_token_ppo")

    def _converge_args(self, tmp: Path, extra: list[str] | None = None):
        argv = [
            "--preset",
            "v38c-cpu",
            "--start-segment",
            "1",
            "--end-segment",
            "2",
            "--start-checkpoint",
            "artifacts/parent.pt",
            "--segments-dir",
            str(tmp),
            "--progress-out",
            str(tmp / "progress.json"),
            "--steering-report-out",
            str(tmp / "steering.txt"),
            *(extra or []),
        ]
        return self.converge.parse_converge_args(argv, physical_cores=8)

    def test_v38c_preset_propagates_to_converge_train_and_eval_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = self._converge_args(tmp)
            lr, min_frac = self.converge.compute_segment_lr_params(
                args.base_lr, args.lr_min_frac, args.lr_floor, 0
            )
            self.assertAlmostEqual(lr, 5.0e-6, places=12)
            self.assertAlmostEqual(min_frac, 1.0, places=12)
            spec1 = self.converge.build_v32a_segment_spec(
                args, seg_num=1, lr=lr, lr_min_frac=min_frac, segments_dir=tmp
            )
            cmd = self.converge.build_train_cmd(spec1, root=REPO)
            for flag, want in (
                ("--obs-version", "v9_all_deck"),
                ("--deck", "b_red"),
                ("--policy-head-mode", "pointer_v1"),
                ("--reward-mode", "pure_win"),
                ("--stake-mix", "8:0.75,7:0.15,6:0.05,1:0.05"),
                ("--seed-prefix", "TOKEN_TRAIN_V38C_"),
                ("--lr", "5e-06"),
                ("--lr-min-frac", "1.0"),
                ("--kl-beta0", "0.0"),
                ("--kl-kickstart-steps", "0"),
                ("--gamma", "0.996"),
                ("--gae-lambda", "0.96"),
                ("--shop-ent-mult", "1.0"),
                ("--play-score-prior-init", "10.0"),
                ("--shop-ent-target", "0.5"),
                ("--critic-mode", "hl_gauss"),
                ("--critic-num-bins", "51"),
                ("--critic-sigma-ratio", "0.75"),
                ("--n-envs", "256"),
                ("--rollout-steps", "32768"),
                ("--minibatch-size", "4096"),
                ("--n-epochs", "4"),
                ("--target-kl", "0.03"),
                ("--cycles", "100"),
                ("--ppo-total-cycles", "3056"),
                ("--ema-decay", "0.9985"),
                ("--exit-loss-mode", "gise_soft_kl"),
                ("--exit-coef", "0.12"),
                ("--exit-coef-final", "0.03"),
                ("--gise-tau", "0.15"),
                ("--gise-hard-anchor-coef", "0.25"),
                ("--p-win-coef", "1.0"),
                ("--p-win-lr-mult", "20.0"),
                ("--p-win-trunk-grad-scale", "0.15"),
                ("--aux-survival-coef", "0.08"),
                ("--physics-skip-dim", "64"),
                ("--num-readout-queries", "4"),
                ("--readout-fuse-mode", "concat"),
                ("--lr-warmup-cycles", "10"),
                ("--skip-lr-mult", "5.0"),
                ("--skip-weight-decay", "0.0"),
                ("--val-calib-coef", "0.0"),
                ("--subset-ent-floor", "0.85"),
                ("--subset-ent-boost", "2.0"),
                ("--subset-ent-coef", "0.0002"),
                ("--sub-ent-target-floor", "0.85"),
                ("--sub-ent-target-ceil", "1.05"),
                ("--exit-warmup-cycles", "10"),
                ("--exit-anneal-cycles", "1200"),
                ("--exit-batch-size", "256"),
                ("--torch-threads", "2"),
                ("--warmstart-shrink-alpha", "1.0"),
                ("--warmstart-perturb-std", "0.0"),
                ("--warmstart-perturb-seed", "0"),
            ):
                self.assertEqual(_flag_value(cmd, flag), want, flag)
            for bool_flag in (
                "--use-physics-skip",
                "--use-nonlinear-physics-skip",
                "--use-context-conditioned-physics-skip",
                "--use-aux-survival-head",
                "--use-p-win-head",
                "--use-mean-pool-readout-skip",
                "--use-l2-readout-skip",
                "--use-post-readout-queries",
                "--use-split-phase-heads",
                "--use-dual-privileged-critic",
                "--include-pack-in-shop-ent",
                "--fix-trailing-microbatch-weight",
                "--amp-bf16",
                "--init-from-ema",
                "--stop-on-win",
                "--gise-se-weight",
                "--async-ring-buffer",
                "--enable-subset-scorer",
            ):
                self.assertIn(bool_flag, cmd)
            self.assertNotIn("--kl-anchor-checkpoint", cmd)
            self.assertNotIn("--no-amp-bf16", cmd)
            # Parse the resolved child train command with the real train parser
            # to prove every rendered flag is accepted (no silent omission).
            tokens = cmd[cmd.index("scripts/train_token_ppo.py") + 1 :]
            parsed = self.train.build_parser().parse_args(tokens)
            self.assertEqual(parsed.lr, 5.0e-6)
            self.assertEqual(parsed.kl_beta0, 0.0)
            self.assertEqual(parsed.exit_loss_mode, "gise_soft_kl")
            self.assertEqual(parsed.exit_coef, 0.12)
            self.assertTrue(parsed.init_from_ema)
            self.assertEqual(parsed.ema_decay, 0.9985)
            self.assertTrue(parsed.use_physics_skip)
            self.assertTrue(parsed.use_p_win_head)
            self.assertTrue(parsed.amp_bf16)

            # Only the first segment warm-starts from EMA; later segments continue
            # online weights but keep eval EMA.
            spec2 = self.converge.build_v32a_segment_spec(
                args, seg_num=2, lr=lr, lr_min_frac=min_frac, segments_dir=tmp
            )
            cmd2 = self.converge.build_train_cmd(spec2, root=REPO)
            self.assertNotIn("--init-from-ema", cmd2)
            self.assertEqual(_flag_value(cmd2, "--ema-decay"), "0.9985")
            eval_cmd = self.converge.build_eval_cmd(spec1, which="white", root=REPO)
            self.assertIn("--use-ema-eval", eval_cmd)

    def test_pipeline_v10_obs_version_and_warmstart_propagation(self) -> None:
        for end_segment in (None, 2):
            plan = self.pipeline.build_pipeline_plan(
                parent_ckpt="artifacts/parent.pt",
                gen_tag="v39e",
                preset="v38c-cpu",
                end_segment=end_segment,
                obs_version="v10_zero_drop",
                allow_v9_to_v10_warmstart=True,
            )
            self.assertEqual(plan["obs_version"], "v10_zero_drop")
            self.assertTrue(plan["allow_v9_to_v10_warmstart"])
            self.assertEqual(plan["resolved_config"]["obs_version"], "v10_zero_drop")
            train_cmd = plan["stages"][-1]["commands"][0]["command"]
            self.assertEqual(_flag_value(train_cmd, "--obs-version"), "v10_zero_drop")
            self.assertIn("--allow-v9-to-v10-warmstart", train_cmd)
            if end_segment is None:
                tokens = train_cmd[train_cmd.index("scripts/train_token_ppo.py") + 1 :]
                parsed = self.train.build_parser().parse_args(tokens)
                self.assertEqual(parsed.obs_version, "v10_zero_drop")
                self.assertTrue(parsed.allow_v9_to_v10_warmstart)
            else:
                self.assertEqual(train_cmd[1], "scripts/run_v32a_converge.py")
                converge_argv = train_cmd[
                    train_cmd.index("scripts/run_v32a_converge.py") + 1 :
                ]
                args = self.converge.parse_converge_args(
                    converge_argv, physical_cores=8
                )
                self.assertEqual(args.obs_version, "v10_zero_drop")
                self.assertTrue(args.allow_v9_to_v10_warmstart)
                lr, min_frac = self.converge.compute_segment_lr_params(
                    args.base_lr, args.lr_min_frac, args.lr_floor, 0
                )
                spec = self.converge.build_v32a_segment_spec(
                    args,
                    seg_num=1,
                    lr=lr,
                    lr_min_frac=min_frac,
                    segments_dir=Path("artifacts/v39e"),
                )
                self.assertEqual(spec.obs_version, "v10_zero_drop")
                self.assertTrue(spec.allow_v9_to_v10_warmstart)
                cmd = self.converge.build_train_cmd(spec, root=REPO)
                self.assertEqual(_flag_value(cmd, "--obs-version"), "v10_zero_drop")
                self.assertIn("--allow-v9-to-v10-warmstart", cmd)

    def test_pipeline_v11_obs_version_and_warmstart_propagation(self) -> None:
        for end_segment in (None, 2):
            plan = self.pipeline.build_pipeline_plan(
                parent_ckpt="artifacts/parent.pt",
                gen_tag="v39f",
                preset="v38c-cpu",
                end_segment=end_segment,
                obs_version="v11_zero_drop_p2",
                allow_v9_to_v11_warmstart=True,
                allow_v10_to_v11_warmstart=True,
            )
            self.assertEqual(plan["obs_version"], "v11_zero_drop_p2")
            self.assertTrue(plan["allow_v9_to_v11_warmstart"])
            self.assertTrue(plan["allow_v10_to_v11_warmstart"])
            self.assertEqual(
                plan["resolved_config"]["obs_version"], "v11_zero_drop_p2"
            )
            train_cmd = plan["stages"][-1]["commands"][0]["command"]
            self.assertEqual(
                _flag_value(train_cmd, "--obs-version"), "v11_zero_drop_p2"
            )
            self.assertIn("--allow-v9-to-v11-warmstart", train_cmd)
            self.assertIn("--allow-v10-to-v11-warmstart", train_cmd)
            if end_segment is None:
                tokens = train_cmd[
                    train_cmd.index("scripts/train_token_ppo.py") + 1 :
                ]
                parsed = self.train.build_parser().parse_args(tokens)
                self.assertEqual(parsed.obs_version, "v11_zero_drop_p2")
                self.assertTrue(parsed.allow_v9_to_v11_warmstart)
                self.assertTrue(parsed.allow_v10_to_v11_warmstart)
            else:
                self.assertEqual(train_cmd[1], "scripts/run_v32a_converge.py")
                converge_argv = train_cmd[
                    train_cmd.index("scripts/run_v32a_converge.py") + 1 :
                ]
                args = self.converge.parse_converge_args(
                    converge_argv, physical_cores=8
                )
                self.assertEqual(args.obs_version, "v11_zero_drop_p2")
                self.assertTrue(args.allow_v9_to_v11_warmstart)
                self.assertTrue(args.allow_v10_to_v11_warmstart)
                lr, min_frac = self.converge.compute_segment_lr_params(
                    args.base_lr, args.lr_min_frac, args.lr_floor, 0
                )
                spec = self.converge.build_v32a_segment_spec(
                    args,
                    seg_num=1,
                    lr=lr,
                    lr_min_frac=min_frac,
                    segments_dir=Path("artifacts/v39f"),
                )
                self.assertEqual(spec.obs_version, "v11_zero_drop_p2")
                self.assertTrue(spec.allow_v9_to_v11_warmstart)
                self.assertTrue(spec.allow_v10_to_v11_warmstart)
                cmd = self.converge.build_train_cmd(spec, root=REPO)
                self.assertEqual(
                    _flag_value(cmd, "--obs-version"), "v11_zero_drop_p2"
                )
                self.assertIn("--allow-v9-to-v11-warmstart", cmd)
                self.assertIn("--allow-v10-to-v11-warmstart", cmd)

    def test_audit_scripts_decode_v10_layout_and_accept_v10_choice(self) -> None:
        from balatro_fsd.training.token_encoder import (
            GROUP_DIMS_V10,
            GROUP_FLAT_DIM_V10,
            GROUP_FLAT_OFFSETS_V10,
        )

        agl = _load_script("audit_gold_losses")
        acp = _load_script("audit_resolver_ceiling_pointer")
        row = np.zeros(GROUP_FLAT_DIM_V10, dtype=np.float32)
        joker_off = int(GROUP_FLAT_OFFSETS_V10[1])
        dim = int(GROUP_DIMS_V10["jokers"])
        row[joker_off] = 0.25
        row[joker_off + dim] = 0.5
        for fn in (agl._group_slots, acp._group_slots_v8):
            slots = fn(row, "jokers")
            self.assertEqual(tuple(slots.shape), (10, dim))
            self.assertAlmostEqual(float(slots[0, 0]), 0.25, places=6)
            self.assertAlmostEqual(float(slots[1, 0]), 0.5, places=6)
        import inspect

        from balatro_fsd.training.obs_versions import OBS_VERSION_V10

        self.assertIn("v10_zero_drop", OBS_VERSION_V10)
        self.assertIn("OBS_VERSION_AUTO_CHOICES", inspect.getsource(agl.main))
        self.assertIn("OBS_VERSION_AUTO_CHOICES", inspect.getsource(acp.main))
        self.assertIn("group_flat_dim_for_version", inspect.getsource(acp))

    def test_pipeline_segment_command_passes_preset_and_device_to_converge(self) -> None:
        plan = self.pipeline.build_pipeline_plan(
            parent_ckpt="artifacts/parent.pt",
            gen_tag="v39a",
            preset="v38c-cpu",
            end_segment=12,
        )
        train_cmd = plan["stages"][-1]["commands"][0]["command"]
        self.assertEqual(train_cmd[1], "scripts/run_v32a_converge.py")
        self.assertEqual(_flag_value(train_cmd, "--preset"), "v38c-cpu")
        self.assertEqual(_flag_value(train_cmd, "--device"), "cpu")
        # Resolve the planned converge invocation and inspect its child train cmd.
        converge_argv = train_cmd[train_cmd.index("scripts/run_v32a_converge.py") + 1 :]
        args = self.converge.parse_converge_args(converge_argv, physical_cores=8)
        self.assertEqual(args.base_lr, 5.0e-6)
        self.assertEqual(args.kl_beta0, 0.0)
        self.assertEqual(args.ema_decay, 0.9985)
        self.assertTrue(args.start_checkpoint_use_ema)
        self.assertTrue(args.use_ema_eval)
        self.assertEqual(args.seed_prefix, "TOKEN_TRAIN_V39A_")
        lr, min_frac = self.converge.compute_segment_lr_params(
            args.base_lr, args.lr_min_frac, args.lr_floor, 0
        )
        spec = self.converge.build_v32a_segment_spec(
            args,
            seg_num=1,
            lr=lr,
            lr_min_frac=min_frac,
            segments_dir=Path("artifacts/v39a"),
        )
        cmd = self.converge.build_train_cmd(spec, root=REPO)
        self.assertEqual(_flag_value(cmd, "--exit-loss-mode"), "gise_soft_kl")
        self.assertEqual(_flag_value(cmd, "--exit-coef"), "0.12")
        self.assertEqual(_flag_value(cmd, "--kl-beta0"), "0.0")
        self.assertEqual(_flag_value(cmd, "--lr"), "5e-06")
        self.assertEqual(_flag_value(cmd, "--ema-decay"), "0.9985")
        self.assertIn("--init-from-ema", cmd)
        self.assertEqual(_flag_value(cmd, "--exit-seed-max-index"), "1999")
        self.assertEqual(_flag_value(cmd, "--loss-terminal-score-coef"), "0.01")
        self.assertEqual(_flag_value(cmd, "--value-v-min"), "-0.1")
        self.assertEqual(_flag_value(cmd, "--seed-prefix"), "TOKEN_TRAIN_V39A_")
        self.assertIn("--amp-bf16", cmd)

    def test_explicit_converge_overrides_and_invalid_flags_fail_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            args = self._converge_args(
                tmp,
                [
                    "--base-lr",
                    "1e-5",
                    "--kl-beta0",
                    "0.02",
                    "--ema-decay",
                    "0.997",
                    "--no-use-ema-eval",
                    "--no-start-checkpoint-use-ema",
                    "--extra-train-flag=--exit-coef",
                    "--extra-train-flag=0.5",
                ],
            )
            lr, min_frac = self.converge.compute_segment_lr_params(
                args.base_lr, args.lr_min_frac, args.lr_floor, 0
            )
            spec = self.converge.build_v32a_segment_spec(
                args, seg_num=1, lr=lr, lr_min_frac=min_frac, segments_dir=tmp
            )
            cmd = self.converge.build_train_cmd(spec, root=REPO)
            self.assertEqual(_flag_value(cmd, "--lr"), "1e-05")
            self.assertEqual(_flag_value(cmd, "--kl-beta0"), "0.02")
            self.assertEqual(_flag_value(cmd, "--ema-decay"), "0.997")
            self.assertNotIn("--init-from-ema", cmd)
            eval_cmd = self.converge.build_eval_cmd(spec, which="white", root=REPO)
            self.assertNotIn("--use-ema-eval", eval_cmd)
            # Explicit extra flag wins over preset flag (last occurrence parsed).
            tokens = cmd[cmd.index("scripts/train_token_ppo.py") + 1 :]
            parsed = self.train.build_parser().parse_args(tokens)
            self.assertEqual(parsed.exit_coef, 0.5)

            with self.assertRaises(ValueError):
                self.converge.parse_converge_args(
                    [
                        "--preset",
                        "v38c-cpu",
                        "--extra-train-flag=--definitely-not-a-train-flag",
                    ]
                )
            with self.assertRaises(ValueError):
                self.converge.parse_converge_args(
                    ["--extra-train-flag=--definitely-not-a-train-flag"]
                )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.converge.parse_converge_args(["--preset", "not-a-preset"])
            with mock.patch.object(
                cli_presets, "get_preset", return_value={"not_a_parser_dest": 1}
            ):
                with self.assertRaises(ValueError):
                    self.converge.parse_converge_args(["--preset", "v38c-cpu"])
        with self.assertRaises(ValueError):
            self.pipeline.build_pipeline_plan(
                checkpoint="artifacts/parent.pt", preset="not-a-preset"
            )


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestP04ValueSupportReprojectionBeforeRollout(unittest.TestCase):
    def _make_hl_gauss_checkpoint(self, path: Path) -> Path:
        from balatro_fsd.training.checkpoint import save_token_checkpoint
        from balatro_fsd.training.ppo_trainer import fresh_token_config
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            obs_version="v9_all_deck",
            policy_head_mode="phase_multi",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            critic_sigma_ratio=0.75,
        )
        cfg["critic_vmin"] = 0.0
        cfg["critic_vmax"] = 1.0
        cfg["value_v_min"] = 0.0
        cfg["value_v_max"] = 1.0
        kwargs = model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(**kwargs)
        save_token_checkpoint(path, model, cfg, {}, {})
        return path

    def _run_path_with_spy(self, *, path: str) -> list[str]:
        import balatro_fsd.training.ppo_trainer as ppo
        train = _load_script("train_token_ppo")

        class _StopAfterFirstRollout(RuntimeError):
            pass

        events: list[str] = []

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = self._make_hl_gauss_checkpoint(tmp / "old_support.pt")
            out_ckpt = tmp / "out.pt"
            args = train.build_parser().parse_args(
                [
                    "--stage",
                    "ppo",
                    "--checkpoint",
                    str(ckpt),
                    "--out",
                    str(out_ckpt),
                    "--summary-out",
                    str(tmp / "summary.json"),
                    "--steering-log",
                    str(tmp / "steering.jsonl"),
                    "--cycles",
                    "1",
                    "--n-envs",
                    "1",
                    "--rollout-steps",
                    "8",
                    "--minibatch-size",
                    "4",
                    "--device",
                    "cpu",
                    "--n-threads",
                    "1",
                    "--torch-threads",
                    "1",
                    "--obs-version",
                    "v9_all_deck",
                    "--policy-head-mode",
                    "phase_multi",
                    "--no-enable-subset-scorer",
                    "--critic-mode",
                    "hl_gauss",
                    "--critic-num-bins",
                    "11",
                    "--value-v-min",
                    "-0.5",
                    "--kl-beta0",
                    "0.0",
                    "--no-amp-bf16",
                    "--no-pwin-tie-score-ratio",
                    "--max-steps",
                    "16",
                    "--seed-prefix",
                    "VALUE_SUPPORT_TEST_",
                ]
            )
            runtime_cfg = {
                "device": "cpu",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
                "microbatch_size": 4,
                "accum_steps": 1,
                "rollout_buffer": "cpu",
                "non_blocking_staging": False,
                "bf16_autocast": False,
                "cuda_mem_fraction": 0.0,
                "pin_memory": False,
                "probe": None,
            }

            def fake_probe(**kwargs):
                events.append("probe")
                probe_model = kwargs["model"]
                self.assertFalse(
                    bool(getattr(probe_model, "_reproject_before_rollout", False))
                )
                return {"global": torch.zeros((2, probe_model.global_token_dim))}

            def fake_reproject(old_ref, new_model, batch, **kwargs):
                events.append("reproject")
                new_model._reproject_before_rollout = True
                return {
                    "mae": 0.001,
                    "max_abs_diff": 0.004,
                    "steps_run": 3,
                    "old_v_min": 0.0,
                    "old_v_max": 1.0,
                    "new_v_min": -0.5,
                    "new_v_max": 1.0,
                }

            def fake_rollout_state(*a, **kwargs):
                events.append("rollout_state")
                return types.SimpleNamespace(
                    env=types.SimpleNamespace(
                        steering_metrics_json=lambda: "{}"
                    )
                )

            def fake_collect(*a, **kwargs):
                events.append("collect")
                rollout_model = kwargs.get("model")
                self.assertTrue(
                    bool(getattr(rollout_model, "_reproject_before_rollout", False)),
                    "main rollout started before value-head reprojection",
                )
                raise _StopAfterFirstRollout()

            class _FakeSaver:
                def close(self) -> None:
                    pass

            with (
                mock.patch.object(
                    ppo, "resolve_runtime_microbatch", return_value=runtime_cfg
                ),
                mock.patch.object(
                    ppo, "_collect_value_support_probe_batch", side_effect=fake_probe
                ),
                mock.patch.object(
                    ppo, "reproject_hl_gauss_value_head", side_effect=fake_reproject
                ),
                mock.patch.object(
                    ppo, "NativeTokenRolloutState", side_effect=fake_rollout_state
                ),
                mock.patch.object(
                    ppo, "collect_rollout_native", side_effect=fake_collect
                ),
                mock.patch.object(ppo, "AsyncCheckpointSaver", _FakeSaver),
                mock.patch.object(ppo, "finalize_rollout_gae") as gae_mock,
            ):
                with self.assertRaises(_StopAfterFirstRollout):
                    if path == "ppo":
                        ppo.run_ppo(
                            args,
                            device=torch.device("cpu"),
                            reward_cfg={},
                            ppo_cfg={},
                        )
                    else:
                        ppo.run_critic(
                            args,
                            device=torch.device("cpu"),
                            reward_cfg={},
                            ppo_cfg={},
                        )
                gae_mock.assert_not_called()
        return events

    def test_run_ppo_reprojects_before_first_rollout(self) -> None:
        events = self._run_path_with_spy(path="ppo")
        self.assertEqual(events[:3], ["probe", "reproject", "rollout_state"])
        self.assertEqual(events[-1], "collect")
        self.assertLess(events.index("reproject"), events.index("collect"))

    def test_run_critic_reprojects_before_first_rollout(self) -> None:
        events = self._run_path_with_spy(path="critic")
        self.assertEqual(events[:3], ["probe", "reproject", "rollout_state"])
        self.assertEqual(events[-1], "collect")
        self.assertLess(events.index("reproject"), events.index("collect"))

    def test_reproject_helper_noop_and_metadata_pending_cleared(self) -> None:
        import balatro_fsd.training.ppo_trainer as ppo
        from balatro_fsd.training.checkpoint import clone_model_with_value_support

        meta = {
            "pending": True,
            "old_v_min": 0.0,
            "old_v_max": 1.0,
            "new_v_min": -0.5,
            "new_v_max": 1.0,
        }
        with mock.patch.object(
            ppo, "clone_model_with_value_support"
        ) as clone_mock, mock.patch.object(
            ppo, "reproject_hl_gauss_value_head"
        ) as reproj_mock:
            online: dict[str, Any] = {}
            pending, out_meta = ppo._reproject_pending_value_support(
                model=object(),
                online_state=online,
                transition_meta=meta,
                pending=False,
                probe_batch={},
                device=torch.device("cpu"),
                steps=1,
                lr=1e-3,
                log_label="test",
            )
            self.assertFalse(pending)
            self.assertEqual(out_meta, meta)
            clone_mock.assert_not_called()
            reproj_mock.assert_not_called()

            reproj_mock.return_value = {
                "mae": 0.002,
                "max_abs_diff": 0.009,
                "steps_run": 2,
                "old_v_min": 0.0,
                "old_v_max": 1.0,
                "new_v_min": -0.5,
                "new_v_max": 1.0,
            }
            clone_mock.side_effect = lambda model, vmin, vmax: object()
            pending2, out_meta2 = ppo._reproject_pending_value_support(
                model=object(),
                online_state=online,
                transition_meta=meta,
                pending=True,
                probe_batch={"global": object()},
                device=torch.device("cpu"),
                steps=1,
                lr=1e-3,
                log_label="test",
            )
            self.assertFalse(pending2)
            self.assertFalse(out_meta2["pending"])
            self.assertEqual(out_meta2["reprojection"]["mae"], 0.002)
            self.assertEqual(online["value_support_transition"]["pending"], False)
            clone_mock.assert_called_once()
            reproj_mock.assert_called_once()
        _ = clone_model_with_value_support


class TestP11DefaultReviewCategories(unittest.TestCase):
    def test_pipeline_default_review_command_extracts_noncombat_categories(self) -> None:
        pipeline = _load_script("run_v38_pipeline")
        plan = pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v39a",
            preset="v38c-cpu",
        )
        review_cmd = plan["stages"][1]["commands"][0]["command"]
        cats_raw = _flag_value(review_cmd, "--categories")
        cats = {c for c in cats_raw.split(",") if c}
        self.assertIn("pack_opening", cats)
        self.assertIn("blind_select", cats)
        self.assertTrue({"shop_skip", "shop_decision"} & cats)
        self.assertEqual(set(plan["categories"]), cats)
        # CLI/plan override still works and validates unknown categories.
        override = pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v39a",
            preset="v38c-cpu",
            categories="combat_critical,pack_opening",
        )
        cmd_override = override["stages"][1]["commands"][0]["command"]
        self.assertEqual(
            _flag_value(cmd_override, "--categories"),
            "combat_critical,pack_opening",
        )
        with self.assertRaises(ValueError):
            pipeline.build_pipeline_plan(
                checkpoint="artifacts/ckpt.pt",
                run_name="v39a",
                categories="pack_opening,not_a_category",
            )

    def test_review_cli_default_extracts_pack_and_blind_and_matches_taxonomy(self) -> None:
        review = _load_script("review_lost_games")
        from balatro_fsd.review.postgame_review import (
            CATEGORIES,
            NONCOMBAT_EXPLORATION_CATEGORIES,
        )
        from balatro_fsd.review.exit_dataset_audit import NONCOMBAT_ANTE_CATEGORIES

        parser = review.build_parser()
        args = parser.parse_args(["--checkpoint", "artifacts/ckpt.pt"])
        cfg = review.args_to_config(args)
        cats = set(cfg.categories or ())
        self.assertIn("pack_opening", cats)
        self.assertIn("blind_select", cats)
        self.assertTrue({"shop_skip", "shop_decision"} & cats)
        for cat in cats:
            self.assertIn(cat, CATEGORIES)
        for cat in cats & NONCOMBAT_EXPLORATION_CATEGORIES:
            self.assertIn(cat, NONCOMBAT_ANTE_CATEGORIES)
        # Explicit CLI override can still narrow categories.
        narrowed = parser.parse_args(
            ["--checkpoint", "artifacts/ckpt.pt", "--categories", "pack_opening"]
        )
        self.assertEqual(review.args_to_config(narrowed).categories, ("pack_opening",))

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_default_categories_classify_pack_blind_and_shop_taxonomy(self) -> None:
        from balatro_fsd.review.postgame_review import (
            DEFAULT_REVIEW_CATEGORIES,
            NONCOMBAT_EXPLORATION_CATEGORIES,
            DecisionView,
            PointerAction,
            classify_inflection,
            make_public_obs,
        )
        from balatro_fsd.review.exit_dataset_audit import NONCOMBAT_ANTE_CATEGORIES

        def _view(phase_idx: int) -> DecisionView:
            g = np.zeros((211,), dtype=np.float32)
            g[phase_idx] = 1.0
            g[6] = 3.0 / 8.0
            g[8] = 1.0
            g[10] = 4.0 / 6.0
            obs = make_public_obs(global_obs=g, action_type_mask=1 << 3)
            return DecisionView(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=0,
                phase_idx=phase_idx,
                phase=("blind_select", "selecting_hand", "round_eval", "shop", "pack_opening", "game_over")[phase_idx],
                orig_action=PointerAction(3, 0, 0, 0),
                p_win_prob=0.5,
                prev_p_win_prob=0.5,
                public_obs=obs,
            )

        pack_cls = classify_inflection(_view(4), categories=DEFAULT_REVIEW_CATEGORIES)
        self.assertIsNotNone(pack_cls)
        assert pack_cls is not None
        self.assertEqual(pack_cls.category, "pack_opening")
        blind_cls = classify_inflection(_view(0), categories=DEFAULT_REVIEW_CATEGORIES)
        self.assertIsNotNone(blind_cls)
        assert blind_cls is not None
        self.assertEqual(blind_cls.category, "blind_select")
        # Default category list preserves the legacy shop_skip taxonomy and remains
        # accepted by audit/exploration noncombat sets.
        self.assertIn("shop_skip", DEFAULT_REVIEW_CATEGORIES)
        self.assertIn("shop_skip", NONCOMBAT_EXPLORATION_CATEGORIES)
        self.assertIn("shop_skip", NONCOMBAT_ANTE_CATEGORIES)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestP12GiseTieBreakFailFast(unittest.TestCase):
    def _batch(self, *, include_ratio=True, include_clear=False, categories=("combat_panic_sell",)):
        cand_at = torch.tensor([[13, 3]], dtype=torch.long)
        at_mask = torch.zeros((1, 17), dtype=torch.bool)
        at_mask[0, [3, 4, 13]] = True
        batch: dict[str, Any] = {
            "candidate_action_types": cand_at,
            "action_type_mask": at_mask,
            "candidate_valid_mask": torch.tensor([[True, True]], dtype=torch.bool),
            "candidate_count": torch.tensor([2], dtype=torch.long),
            "candidate_prior_logp": torch.tensor(
                [[-0.6931472, -0.6931472]], dtype=torch.float32
            ),
            "candidate_mean_pwin": torch.tensor([[0.0, 0.0]], dtype=torch.float32),
            "candidate_se_pwin": torch.tensor([[0.0, 0.0]], dtype=torch.float32),
        }
        if categories is not None:
            batch["categories"] = list(categories)
        if include_ratio:
            batch["candidate_final_score_ratio"] = torch.tensor(
                [[0.50, 0.70]], dtype=torch.float32
            )
        if include_clear:
            batch["candidate_clear_rate"] = torch.tensor(
                [[0.25, 0.50]], dtype=torch.float32
            )
        return batch

    def test_missing_tie_arrays_or_categories_raise_actionable_value_error(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        dev = torch.device("cpu")
        with self.assertRaisesRegex(ValueError, "candidate_final_score_ratio"):
            compute_gise_soft_target(
                self._batch(include_ratio=False),
                device=dev,
                pwin_tie_score_ratio=True,
            )
        with self.assertRaisesRegex(ValueError, "categories"):
            compute_gise_soft_target(
                self._batch(categories=None),
                device=dev,
                pwin_tie_score_ratio=True,
            )
        with self.assertRaisesRegex(ValueError, "candidate_clear_rate"):
            compute_gise_soft_target(
                self._batch(include_ratio=True, include_clear=False),
                device=dev,
                pwin_tie_score_ratio=True,
                pwin_tie_metric="clear_rate",
            )
        bad_shape = self._batch()
        bad_shape["candidate_final_score_ratio"] = torch.zeros((1, 3), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            compute_gise_soft_target(
                bad_shape, device=dev, pwin_tie_score_ratio=True
            )
        # Explicit opt-out preserves legacy behavior even without tie arrays/categories.
        pi, log_pi, q, _v = compute_gise_soft_target(
            self._batch(include_ratio=False, categories=None),
            device=dev,
            pwin_tie_score_ratio=False,
        )
        self.assertAlmostEqual(float(q[0, 0]), 0.0, places=6)
        self.assertTrue(bool(torch.isfinite(pi).all()))
        self.assertTrue(bool(torch.isfinite(log_pi).all()))


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestP13JsonlAcceptanceMetadata(unittest.TestCase):
    def _review(self, *, accepted: bool, seed_offset: int = 0):
        from balatro_fsd.review.postgame_review import (
            CandidateStat,
            InflectionReview,
            PointerAction,
            make_public_obs,
        )

        g = np.zeros((211,), dtype=np.float32)
        g[1] = 1.0
        g[6] = 0.375
        g[8] = 1.0
        g[10] = 1.0 / 6.0
        g = (g + float(seed_offset) * 0.001).astype(np.float32)
        obs = make_public_obs(
            global_obs=g,
            group_obs=np.zeros((825,), dtype=np.float32),
            cat_ids=np.zeros((336,), dtype=np.int64),
            pad_mask=np.zeros((49,), dtype=np.uint8),
            physics_summary=np.zeros((64,), dtype=np.float32),
            action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
            entity_mask=np.asarray([0] * 13 + [1, 0, 0, 0], dtype=np.uint64),
            play_masks=np.asarray([5, 0] + [0] * 254, dtype=np.uint16),
            play_feats=np.zeros((256, 10), dtype=np.float32),
            play_counts=1,
            disc_masks=np.asarray([3, 0] + [0] * 254, dtype=np.uint16),
            disc_feats=np.zeros((256, 10), dtype=np.float32),
            disc_counts=1,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        seeds = tuple(f"FRESH_{seed_offset}_{i}" for i in range(4))
        c0 = CandidateStat(
            action=PointerAction(13, 0, 0, 0),
            mean_pwin=0.2,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=0,
            n_lost=4,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=seeds,
            policy_logp=-0.5,
            is_original=True,
            valid=True,
            scores=(0.2,) * 4,
        )
        c1 = CandidateStat(
            action=PointerAction(3, 0, 5, 0),
            mean_pwin=0.7,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=1,
            n_lost=3,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=tuple(f"FRESH_{seed_offset}_b{i}" for i in range(4)),
            policy_logp=-0.8,
            is_original=False,
            valid=True,
            scores=(0.7,) * 4,
        )
        return InflectionReview(
            seed_id=f"EXIT_TRAIN_{seed_offset}",
            stake=8,
            decision_index=seed_offset + 1,
            phase="selecting_hand",
            category="combat_critical",
            triggers=("critical_combat",),
            orig_action=PointerAction(13, 0, 0, 0),
            best_action=PointerAction(3, 0, 5, 0),
            candidates=(c0, c1),
            best_index=1,
            delta_pwin=0.5,
            orig_mean_pwin=0.2,
            orig_se_pwin=0.05,
            best_mean_pwin=0.7,
            best_se_pwin=0.05,
            combined_se=0.07,
            z_score=4.0,
            accepted=accepted,
            reject_reason="accepted" if accepted else "below_z_threshold",
            meta={"phase": "selecting_hand"},
            public_obs=obs,
        )

    def test_non_save_all_candidates_jsonl_always_has_acceptance_fields(self) -> None:
        from balatro_fsd.review.postgame_review import (
            load_exit_dataset,
            write_exit_dataset,
        )

        accepted = self._review(accepted=True, seed_offset=0)
        rejected = self._review(accepted=False, seed_offset=1)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paths = write_exit_dataset(
                [accepted, rejected], tmp / "legacy_accepted.jsonl"
            )
            loaded = load_exit_dataset(tmp / "legacy_accepted.jsonl")
            self.assertEqual(len(loaded["records"]), 1)
            rec = loaded["records"][0]
            self.assertIs(rec["accepted"], True)
            self.assertIs(rec["is_accepted"], True)
            raw = [
                json.loads(line)
                for line in paths["jsonl"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertIs(raw[0]["accepted"], True)
            self.assertIs(raw[0]["is_accepted"], True)

            write_exit_dataset(
                [accepted, rejected],
                tmp / "legacy_all.jsonl",
                include_rejected=True,
            )
            loaded_all = load_exit_dataset(tmp / "legacy_all.jsonl")
            self.assertEqual(len(loaded_all["records"]), 2)
            self.assertEqual(
                [bool(r["accepted"]) for r in loaded_all["records"]], [True, False]
            )
            self.assertEqual(
                [bool(r["is_accepted"]) for r in loaded_all["records"]], [True, False]
            )

            # Legacy accepted-only JSONL without acceptance keys (pre-fix writer)
            # is still counted as accepted by the JSONL fallback audit path.
            legacy_jsonl = tmp / "pre_fix_legacy.jsonl"
            legacy_records = []
            for rec in loaded["records"]:
                stripped = dict(rec)
                stripped.pop("accepted", None)
                stripped.pop("is_accepted", None)
                legacy_records.append(stripped)
            legacy_jsonl.write_text(
                "\n".join(json.dumps(r) for r in legacy_records) + "\n",
                encoding="utf-8",
            )
            from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

            audit = audit_exit_dataset(legacy_jsonl)
            self.assertEqual(audit["summary"]["accepted"], 1)
            self.assertAlmostEqual(audit["summary"]["acceptance_rate"], 1.0, places=6)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestP14TruncationReportGate(unittest.TestCase):
    def _write_dataset(self, path: Path, *, n: int) -> Path:
        cycle_orig = [3, 4, 10, 12, 5]
        cycle_best = [3, 10, 4, 12, 5]
        payload: dict[str, Any] = {
            "schema": np.asarray("v38_exit_review_dataset_v1"),
            "n_records": np.asarray(n, dtype=np.int64),
            "seed_ids": np.asarray([f"EXIT_TRAIN_{i}" for i in range(n)], dtype=str),
            "phases": np.asarray(["selecting_hand"] * n, dtype=str),
            "categories": np.asarray(["boss_blunder"] * n, dtype=str),
            "orig_action_type": np.asarray(
                [cycle_orig[i % 5] for i in range(n)], dtype=np.uint8
            ),
            "best_action_type": np.asarray(
                [cycle_best[i % 5] for i in range(n)], dtype=np.uint8
            ),
            "accepted": np.ones((n,), dtype=np.uint8),
            "is_accepted": np.ones((n,), dtype=np.uint8),
            "delta_pwin": np.full((n,), 0.05, dtype=np.float64),
            "z_score": np.full((n,), 2.0, dtype=np.float64),
            "orig_se_pwin": np.full((n,), 0.01, dtype=np.float64),
            "best_se_pwin": np.full((n,), 0.02, dtype=np.float64),
            "global_obs": np.zeros((n, 4), dtype=np.float32),
            "candidate_count": np.full((n,), 2, dtype=np.int32),
            "candidate_action_types": np.tile(
                np.asarray([3, 4], dtype=np.uint8), (n, 1)
            ),
            "candidate_valid_mask": np.ones((n, 2), dtype=np.uint8),
            "candidate_prior_logp": np.tile(
                np.asarray([-0.4, -0.9], dtype=np.float32), (n, 1)
            ),
            "candidate_se_pwin": np.tile(
                np.asarray([0.01, 0.02], dtype=np.float32), (n, 1)
            ),
            "candidate_aborted_frac": np.zeros((n, 2), dtype=np.float32),
            "pool_guard_overrides": np.asarray(0.0, dtype=np.float64),
        }
        np.savez_compressed(path, **payload)
        return path

    def test_large_dataset_missing_invalid_or_stats_missing_report_fails(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing = self._write_dataset(tmp / "large_missing.npz", n=1000)
            report_missing = audit_exit_dataset(missing)
            self.assertEqual(report_missing["status"], "FAIL", report_missing)
            self.assertIn(
                "balanced_extraction_report_unavailable",
                [f["code"] for f in report_missing["failures"]],
            )

            malformed = self._write_dataset(tmp / "large_malformed.npz", n=1000)
            malformed.with_suffix(".review_report.json").write_text(
                "{not valid json", encoding="utf-8"
            )
            report_bad = audit_exit_dataset(malformed)
            self.assertEqual(report_bad["status"], "FAIL", report_bad)
            self.assertIn(
                "balanced_extraction_report_unavailable",
                [f["code"] for f in report_bad["failures"]],
            )

            no_stats = self._write_dataset(tmp / "large_no_stats.npz", n=1000)
            no_stats.with_suffix(".review_report.json").write_text(
                json.dumps(
                    {
                        "pool_metrics": {"pool_guard_overrides": 0},
                        "config": {"num_seeds": 2000, "balanced_extraction": True},
                    }
                ),
                encoding="utf-8",
            )
            report_no_stats = audit_exit_dataset(no_stats)
            self.assertEqual(report_no_stats["status"], "FAIL", report_no_stats)
            self.assertIn(
                "balanced_extraction_stats_unavailable",
                [f["code"] for f in report_no_stats["failures"]],
            )

            # Small-scale unit/smoke dataset stays compatible without a report.
            small = self._write_dataset(tmp / "small.npz", n=32)
            small.with_suffix(".review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            small_report = audit_exit_dataset(small)
            self.assertEqual(small_report["status"], "PASS", small_report)
            trunc = small_report["checks"]["balanced_extraction_truncation"]
            self.assertFalse(trunc["large_scale"])
            self.assertFalse(trunc["enforced"])


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestP15AmpBf16CanonicalTrue(unittest.TestCase):
    def test_standard_and_v38c_defaults_are_canonical_true(self) -> None:
        _ensure_native_stub()
        self.assertIs(cli_presets.STANDARD_DEFAULTS["amp_bf16"], True)
        preset = cli_presets.get_preset(
            cli_presets.TRAIN_SCRIPT,
            "v38c-cpu",
            physical_cores=8,
        )
        self.assertIs(preset["amp_bf16"], True)
        train = _load_script("train_token_ppo")
        args = cli_presets.parse_args_with_preset(
            train.build_parser(),
            cli_presets.TRAIN_SCRIPT,
            ["--stage", "ppo", "--preset", "v38c-auto"],
            torch_module=types.SimpleNamespace(
                backends=types.SimpleNamespace(
                    mps=types.SimpleNamespace(is_available=lambda: False)
                ),
                cuda=types.SimpleNamespace(is_available=lambda: False),
            ),
            physical_cores=8,
        )
        self.assertIs(args.amp_bf16, True)
        pipeline = _load_script("run_v38_pipeline")
        plan = pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v39a",
            preset="v38c-cpu",
        )
        self.assertIs(plan["resolved"]["amp_bf16"], True)
        train_cmd = plan["stages"][-1]["commands"][0]["command"]
        self.assertIn("--amp-bf16", train_cmd)
        self.assertNotIn("--no-amp-bf16", train_cmd)


@unittest.skipUnless(HAS_TORCH_AND_NUMPY, "torch+numpy required")
class TestP17SeedIdsMandatory(unittest.TestCase):
    def _write_exit_npz(
        self, path: Path, *, seed_ids: list[str] | None, n: int = 2
    ) -> Path:
        payload: dict[str, Any] = {
            "n_records": np.asarray(n, dtype=np.int64),
            "global_obs": np.zeros((n, 211), dtype=np.float32),
            "group_obs": np.zeros((n, 825), dtype=np.float32),
            "cat_ids": np.zeros((n, 336), dtype=np.int64),
            "pad_mask": np.zeros((n, 49), dtype=np.uint8),
            "physics_summary": np.zeros((n, 64), dtype=np.float32),
            "action_type_mask": np.asarray([1 << 3] * n, dtype=np.uint32),
            "entity_mask": np.zeros((n, 17), dtype=np.uint64),
            "card_active": np.zeros((n, 9), dtype=np.uint8),
            "card_min": np.zeros((n, 9), dtype=np.uint8),
            "card_max": np.zeros((n, 9), dtype=np.uint8),
            "card_allowed": np.zeros((n, 9), dtype=np.uint32),
            "card_forced": np.zeros((n, 9), dtype=np.uint32),
            "play_masks": np.zeros((n, 256), dtype=np.uint16),
            "play_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "play_counts": np.zeros((n,), dtype=np.int32),
            "disc_masks": np.zeros((n, 256), dtype=np.uint16),
            "disc_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "disc_counts": np.zeros((n,), dtype=np.int32),
            "orig_action_type": np.full((n,), 3, dtype=np.uint8),
            "best_action_type": np.full((n,), 3, dtype=np.uint8),
            "best_entity_slot": np.zeros((n,), dtype=np.uint8),
            "best_target_mask": np.zeros((n,), dtype=np.uint32),
            "phases": np.asarray(["selecting_hand"] * n, dtype=str),
            "categories": np.asarray(["boss_blunder"] * n, dtype=str),
            "accepted": np.ones((n,), dtype=np.uint8),
            "is_accepted": np.ones((n,), dtype=np.uint8),
        }
        if seed_ids is not None:
            payload["seed_ids"] = np.asarray(seed_ids, dtype=str)
        np.savez_compressed(path, **payload)
        return path

    def test_distill_requires_seed_ids_presence_and_length(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing = self._write_exit_npz(tmp / "missing.npz", seed_ids=None)
            with self.assertRaisesRegex(ValueError, "seed_ids"):
                ExitDistillationDataset(missing)
            mismatched = self._write_exit_npz(
                tmp / "mismatch.npz", seed_ids=["EXIT_TRAIN_0"]
            )
            with self.assertRaisesRegex(ValueError, "seed_ids length mismatch"):
                ExitDistillationDataset(mismatched)
            empty = self._write_exit_npz(tmp / "empty.npz", seed_ids=[])
            with self.assertRaisesRegex(ValueError, "seed_ids length mismatch"):
                ExitDistillationDataset(empty)
            valid = self._write_exit_npz(
                tmp / "valid.npz",
                seed_ids=["EXIT_TRAIN_0", "EXIT_TRAIN_1"],
            )
            ds = ExitDistillationDataset(valid)
            self.assertEqual(ds.seed_ids, ["EXIT_TRAIN_0", "EXIT_TRAIN_1"])

    def test_audit_missing_or_mismatched_seed_ids_fails(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing = self._write_exit_npz(tmp / "audit_missing.npz", seed_ids=None)
            missing.with_suffix(".review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            rep_missing = audit_exit_dataset(missing)
            self.assertEqual(rep_missing["status"], "FAIL", rep_missing)
            self.assertIn(
                "missing_seed_ids",
                [f["code"] for f in rep_missing["failures"]],
            )
            empty = self._write_exit_npz(tmp / "audit_empty.npz", seed_ids=[])
            empty.with_suffix(".review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            rep_empty = audit_exit_dataset(empty)
            self.assertEqual(rep_empty["status"], "FAIL", rep_empty)
            self.assertTrue(
                any(
                    f["code"] in ("empty_seed_ids", "row_count_mismatch")
                    for f in rep_empty["failures"]
                )
            )
            mismatched = self._write_exit_npz(
                tmp / "audit_mismatch.npz", seed_ids=["EXIT_TRAIN_0"]
            )
            mismatched.with_suffix(".review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            rep_mismatch = audit_exit_dataset(mismatched)
            self.assertEqual(rep_mismatch["status"], "FAIL", rep_mismatch)
            self.assertTrue(
                any(
                    f["code"] in ("seed_ids_row_mismatch", "row_count_mismatch")
                    for f in rep_mismatch["failures"]
                )
            )


if __name__ == "__main__":
    unittest.main()
