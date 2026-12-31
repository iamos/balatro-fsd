"""CPU-only tests for Track 2 Python training perf + CLI hygiene fixes."""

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
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _ensure_native_stub() -> None:
    try:
        import balatro_fsd._native  # noqa: F401
        return
    except Exception:
        pass
    mod = types.ModuleType("balatro_fsd._native")

    class _Dummy:
        def __init__(self, *args, **kwargs):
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


def _load_script(name: str, filename: str):
    _ensure_native_stub()
    path = SCRIPTS / filename
    spec = importlib.util.spec_from_file_location(f"_track2_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPerfHelpers(unittest.TestCase):
    def test_chunked_grad_norm_matches_full_cat_norm(self) -> None:
        from balatro_fsd.training.ppo_trainer import _chunked_grad_norm

        torch.manual_seed(17)
        grads = [torch.randn(13, 7), torch.randn(3), torch.randn(64, 32)]
        flat = torch.cat([g.detach().float().reshape(-1) for g in grads], dim=0)
        ref = torch.linalg.vector_norm(flat, ord=2.0)
        for chunk_numel in (1, 7, 32, 1024):
            got = _chunked_grad_norm(grads, chunk_numel=chunk_numel)
            self.assertTrue(torch.allclose(got, ref, atol=1e-5, rtol=1e-5))

    def test_snapshot_trainable_params_exact_and_grouped_storage(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _module_update_sq_stats,
            _snapshot_trainable_params,
        )

        torch.manual_seed(11)
        entries = [
            ("encoder.a.weight", torch.nn.Parameter(torch.randn(8, 6))),
            ("encoder.b.weight", torch.nn.Parameter(torch.randn(5))),
            ("value_head.weight", torch.nn.Parameter(torch.randn(3, 4))),
        ]
        ref = {name: p.detach().clone() for name, p in entries}
        snap = _snapshot_trainable_params(entries)
        for name, _p in entries:
            self.assertTrue(torch.equal(snap[name], ref[name]))
        self.assertEqual(
            snap["encoder.a.weight"].untyped_storage().data_ptr(),
            snap["encoder.b.weight"].untyped_storage().data_ptr(),
        )
        with torch.no_grad():
            for _name, p in entries:
                p.add_(torch.randn_like(p) * 0.01)
        got = _module_update_sq_stats(entries, snap)
        ref_stats = _module_update_sq_stats(entries, ref)
        self.assertEqual(got, ref_stats)

    def test_fuse_int_float_d2h_bit_exact(self) -> None:
        from balatro_fsd.training.native_collector import _fuse_int_float_d2h

        rng = np.random.default_rng(7)
        int_rows = torch.tensor(
            [[0, 1, 7, 65535], [-1, 5, 255, 3]], dtype=torch.int64
        )
        flt0 = torch.from_numpy(rng.standard_normal(4).astype(np.float32))
        flt1 = torch.tensor([0.0, -0.0, 1.0e-30, -3.5], dtype=torch.float32)
        flt2 = torch.tensor([1.0, float("inf"), -float("inf"), 7.25], dtype=torch.float32)
        int_np, flt_np = _fuse_int_float_d2h(
            [int_rows[0], int_rows[1]], [flt0, flt1, flt2]
        )
        self.assertTrue(np.array_equal(int_np, int_rows.numpy()))
        expected = np.stack([flt0.numpy(), flt1.numpy(), flt2.numpy()], axis=0)
        self.assertTrue(
            np.array_equal(flt_np.view(np.uint32), expected.view(np.uint32))
        )

    def test_ppo_update_v41_util_accum_report_cpu(self) -> None:
        from balatro_fsd.training import ppo_trainer as ppo
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(5)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v11_zero_drop_p2",
            policy_head_mode="phase_multi",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_v41_new_feature_adapter=True,
            use_bf16_autocast=False,
        )
        buf = TokenRolloutBuffer(
            4,
            enable_subset_scorer=False,
            pointer_mode=False,
            obs_version="v11_zero_drop_p2",
        )
        buf.size = 4
        buf.dones[:] = False
        buf.truncated[:] = False
        buf.phase_idx[:] = 3
        buf.action_mask[:] = True
        buf.log_probs[:] = -1.0
        args = SimpleNamespace(
            n_epochs=1,
            minibatch_size=4,
            microbatch_size=4,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            subset_ent_coef=0.0,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            kl_temp=1.0,
            max_grad_norm=10.0,
            target_kl=None,
            enable_subset_scorer=False,
            value_clip=0.0,
            shop_kl_mult=1.0,
            n_envs=1,
            use_mc_pwin_advantage=False,
            p_win_coef=0.0,
            eval_batch_size=8,
            p_win_lr_mult=1.0,
            p_win_trunk_grad_scale=0.0,
            pwin_calib_mask_fdr_replay=False,
            fdr_mix_ratio=0.25,
            policy_head_mode="phase_multi",
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        stats = ppo.ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(4, dtype=np.float32),
            advantages=np.zeros(4, dtype=np.float32),
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
        )
        util = stats["new_feature_block_utilization"]
        self.assertIsInstance(util, dict)
        self.assertGreater(len(util["blocks"]), 0)
        self.assertIn(util["status"], ("pass", "warn", "fail"))


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestTrainCliDefaultsAndLegacyStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_script("train_token_ppo", "train_token_ppo.py")
        cls.presets = sys.modules["balatro_fsd.cli_presets"]

    def test_defaults_match_standard_defaults_without_preset(self) -> None:
        parser = self.train.build_parser()
        args = parser.parse_args([])
        for key, value in self.presets.STANDARD_DEFAULTS.items():
            if hasattr(args, key):
                self.assertEqual(getattr(args, key), value, key)

    def test_stage_flag_suppressed_legacy_compat(self) -> None:
        parser = self.train.build_parser()
        stage_action = next(
            action
            for action in parser._actions
            if "--stage" in action.option_strings
        )
        self.assertIs(stage_action.help, self.train.argparse.SUPPRESS)
        self.assertEqual(parser.parse_args(["--stage", "ppo"]).stage, "ppo")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.train.main(
                [
                    "--stage",
                    "ppo",
                    "--device",
                    "cpu",
                    "--print-effective-config",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["stage"], "ppo")

    def test_infer_bin_flag_removed_from_eval_source(self) -> None:
        src = (SCRIPTS / "eval_token_transformer.py").read_text(encoding="utf-8")
        self.assertNotIn("--infer-bin", src)
        self.assertNotIn("args.infer_bin", src)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestEvalHoldoutGuardsAndFlags(unittest.TestCase):
    def test_sealed_holdout_prefix_rejected_in_both_eval_scripts(self) -> None:
        shop = _load_script("eval_shop_search", "eval_shop_search.py")
        closed = _load_script("eval_closed_loop_search", "eval_closed_loop_search.py")
        for mod, script_name in (
            (shop, "eval_shop_search.py"),
            (closed, "eval_closed_loop_search.py"),
        ):
            for prefix in ("SEALED_HOLDOUT2_", "GOLD_HOLDOUT1_"):
                with self.subTest(script=script_name, prefix=prefix):
                    with mock.patch.object(
                        sys, "argv", [script_name, "--seed-prefix", prefix, "--games", "1"]
                    ):
                        with self.assertRaisesRegex(ValueError, "--seed-prefix refused"):
                            mod.main()

    def test_shop_search_stop_on_win_can_be_disabled_and_constraints_clean(self) -> None:
        shop = _load_script("eval_shop_search", "eval_shop_search.py")
        fake_model = SimpleNamespace(
            policy_head_mode="pointer_v1",
            use_p_win_head=True,
            p_win_calib_head=torch.nn.Linear(4, 1),
        )
        dummy_result = {
            "wins": 1,
            "win_rate_pct": 100.0,
            "mean_ante": 8.0,
            "mean_steps": 100.0,
            "refused_actions": 0,
            "softlocks": 0,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.json"
            argv = [
                "eval_shop_search.py",
                "--device",
                "cpu",
                "--mode",
                "search",
                "--no-stop-on-win",
                "--out",
                str(out_path),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    shop, "_load_model", return_value=(fake_model, {})
                ),
                mock.patch.object(shop, "check_fixture_logit_parity", return_value=0.0),
                mock.patch.object(shop, "_run_eval", return_value=dummy_result) as ev,
            ):
                shop.main()
            self.assertFalse(ev.call_args.kwargs["args"].stop_on_win)
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertNotIn("sealed_holdouts_untouched", report["constraints"])


if __name__ == "__main__":
    unittest.main()
