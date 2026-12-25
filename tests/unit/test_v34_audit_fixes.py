"""Regression tests for v34 audit P0/P1 fixes (compat, telemetry, checkpoint adapters)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

REPO = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO / "tests" / "fixtures"


def _artifact_path(name: str) -> Path | None:
    candidates = [REPO / "artifacts" / name]
    env_dir = os.environ.get("BALATRO_FSD_ARTIFACTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = (REPO / common).resolve()
            candidates.append(common.parent / "artifacts" / name)
    except Exception:
        pass
    for path in candidates:
        if path.exists():
            return path
    return None


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV34AuditCompatFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v34_ckpt = _artifact_path("entity_token_v34_seg6.pt")
        fixture_path = FIXTURES_DIR / "selecting_hand.json"
        if fixture_path.exists():
            payload = json.loads(fixture_path.read_text(encoding="utf-8"))
            cls.snapshot = payload["snapshot"]
            cls.mask = payload["mask"]
        else:
            cls.snapshot = None
            cls.mask = None

    def test_rl_policy_v34_checkpoint_auto_detects_v9_and_physics_summary(self) -> None:
        if self.v34_ckpt is None or self.snapshot is None:
            self.skipTest("v34 checkpoint/fixture unavailable")
        from balatro_fsd.schema import OperationMode
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(self.v34_ckpt, device="cpu")
        self.assertEqual(policy.obs_version, "v9_all_deck")
        self.assertEqual(policy.global_token_dim, 211)
        self.assertTrue(policy.use_physics_skip)
        self.assertEqual(policy.physics_skip_dim, 64)
        decision = policy.decide(
            self.snapshot, self.mask, mode=OperationMode.FSD, combat=None
        )
        self.assertEqual(decision.source, policy.name)
        self.assertIsNotNone(decision.action)
        self.assertTrue(decision.proposals)
        self.assertEqual(decision.proposals[0].action, decision.action)
        self.assertTrue(decision.should_execute)
        self.assertGreaterEqual(decision.p_win, 0.0)
        self.assertLessEqual(decision.p_win, 1.0)

    def test_physics_summary_json_native_export_is_public_and_finite(self) -> None:
        if self.snapshot is None:
            self.skipTest("fixture unavailable")
        from balatro_fsd._native import physics_summary_json

        from balatro_fsd.training.token_encoder import (
            PHYSICS_SUMMARY_DIM,
            PHYSICS_SUMMARY_INDEX,
        )

        snap = dict(self.snapshot)
        snap["dollars"] = 37
        snap["interest_amount"] = 2
        values = physics_summary_json(json.dumps(snap), None)
        self.assertEqual(len(values), PHYSICS_SUMMARY_DIM)
        self.assertTrue(all(isinstance(v, float) for v in values))
        import math

        self.assertTrue(all(math.isfinite(v) for v in values))
        self.assertAlmostEqual(
            values[PHYSICS_SUMMARY_INDEX["dollars_100"]], 0.37, places=5
        )

    def test_probe_cuda_microbatch_passes_dummy_physics_summary(self) -> None:
        if self.v34_ckpt is None:
            self.skipTest("v34 checkpoint unavailable")
        import torch

        from balatro_fsd.training.checkpoint import load_token_checkpoint
        from balatro_fsd.training.hardware import _probe_cuda_microbatch

        model, _cfg, *_rest = load_token_checkpoint(self.v34_ckpt, device="cpu")
        self.assertTrue(model.use_physics_skip)
        device = torch.device("cpu")
        with (
            mock.patch.object(torch.cuda, "synchronize", return_value=None),
            mock.patch.object(torch.cuda, "empty_cache", return_value=None),
            mock.patch.object(torch.cuda, "reset_peak_memory_stats", return_value=None),
            mock.patch.object(torch.cuda, "max_memory_allocated", return_value=1234.0),
            mock.patch.object(torch.cuda, "max_memory_reserved", return_value=2345.0),
        ):
            allocated, reserved = _probe_cuda_microbatch(model, 1, device)
        self.assertEqual(allocated, 1234.0)
        self.assertEqual(reserved, 2345.0)

    def test_adapt_state_dict_infers_d_model_and_guards_missing_global_proj(self) -> None:
        import torch

        from balatro_fsd.training.checkpoint import adapt_state_dict_for_v33a_warmstart

        d_model = 16
        state = {
            "global_proj.0.weight": torch.randn(d_model, 211),
            "pointer_type_head.weight": torch.randn(17, d_model),
            "pointer_type_head.bias": torch.randn(17),
            "value_head.weight": torch.randn(1, d_model),
            "value_head.bias": torch.randn(1),
        }
        inferred = adapt_state_dict_for_v33a_warmstart(
            state,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            d_model=None,
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        explicit = adapt_state_dict_for_v33a_warmstart(
            state,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            d_model=d_model,
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        self.assertEqual(set(inferred), set(explicit))
        for key in inferred:
            self.assertTrue(torch.equal(inferred[key], explicit[key]), key)
        self.assertEqual(tuple(inferred["pointer_type_head_combat.weight"].shape), (17, 96))
        self.assertEqual(tuple(inferred["value_head_shop.weight"].shape), (1, 96))

        # Already-adapted concat+skip weights must be idempotent under d_model=None.
        again = adapt_state_dict_for_v33a_warmstart(
            inferred,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            d_model=None,
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        self.assertTrue(
            torch.equal(
                again["pointer_type_head_combat.weight"],
                inferred["pointer_type_head_combat.weight"],
            )
        )

        with self.assertRaises(ValueError):
            adapt_state_dict_for_v33a_warmstart(
                {"pointer_type_head.weight": torch.randn(17, d_model)},
                use_split_phase_heads=True,
                readout_fuse_mode="concat",
                d_model=None,
            )

    def test_shared_ring_compile_wrapper_aux_heads_consistent(self) -> None:
        src = (REPO / "src/balatro_fsd/training/shared_ring.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("compute_aux_heads=False,\n                ):", src)
        collector_src = (
            REPO / "src/balatro_fsd/training/native_collector.py"
        ).read_text(encoding="utf-8")
        bootstrap_start = collector_src.index("def _bootstrap_half")
        bootstrap_block = collector_src[bootstrap_start : bootstrap_start + 1200]
        self.assertIn('"compute_aux_heads": False', bootstrap_block)

    def test_merge_steering_metrics_and_proxy_card_mask_delegation(self) -> None:
        from balatro_fsd.training.native_collector import (
            _MergedEnvProxy,
            merge_steering_metrics,
        )

        a = {
            "episodes_finished": 10,
            "wins": 4,
            "losses": 6,
            "upstream_panic_resets": 2,
            "truncated": 1,
            "by_stake_bucket": {},
        }
        b = {
            "episodes_finished": 5,
            "wins": 1,
            "losses": 4,
            "upstream_panic_resets": 3,
            "truncated": 0,
            "by_stake_bucket": {},
        }
        merged = merge_steering_metrics(a, b)
        self.assertEqual(merged["upstream_panic_resets"], 5)
        merged2 = merge_steering_metrics(a, {})
        self.assertEqual(merged2["upstream_panic_resets"], 2)

        class _FakeEnv:
            def __init__(self, attempts: int, fallbacks: int) -> None:
                self._a = attempts
                self._f = fallbacks
                self._steer = {
                    "episodes_finished": 1,
                    "wins": 0,
                    "losses": 1,
                    "upstream_panic_resets": attempts,
                    "by_stake_bucket": {},
                }

            def steering_metrics_json(self) -> str:
                return json.dumps(self._steer)

            def token_truncation_totals(self) -> list[int]:
                return [1] * 10

            def fdr_stats_json(self) -> str:
                return json.dumps({"enabled": False, "ring_cap": 0})

            def card_mask_attempts(self) -> int:
                return self._a

            def card_mask_fallbacks(self) -> int:
                return self._f

        proxy = _MergedEnvProxy(_FakeEnv(4, 1), _FakeEnv(7, 3))
        self.assertEqual(proxy.card_mask_attempts(), 11)
        self.assertEqual(proxy.card_mask_fallbacks(), 4)
        merged_proxy = json.loads(proxy.steering_metrics_json())
        self.assertEqual(merged_proxy["upstream_panic_resets"], 11)

    def test_audit_scripts_support_v34_checkpoint_end_to_end(self) -> None:
        if self.v34_ckpt is None:
            self.skipTest("v34 checkpoint unavailable")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_gold = tmp / "gold.json"
            traces = tmp / "traces.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts/audit_gold_losses.py"),
                    "--checkpoint",
                    str(self.v34_ckpt),
                    "--out-report",
                    str(out_gold),
                    "--out-traces",
                    str(traces),
                    "--games",
                    "1",
                    "--pool",
                    "1",
                    "--max-steps",
                    "20",
                    "--device",
                    "cpu",
                    "--torch-threads",
                    "1",
                    "--n-traces",
                    "0",
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                proc.returncode, 0, f"audit_gold_losses failed:\n{proc.stderr[-2000:]}"
            )
            report = json.loads(out_gold.read_text(encoding="utf-8"))
            self.assertEqual(report["meta"]["config"]["obs_version"], "v9_all_deck")
            self.assertEqual(report["meta"]["config"]["policy_head_mode"], "pointer_v1")
            self.assertTrue(report["meta"]["config"]["use_physics_skip"])
            self.assertEqual(report["summary"]["games"], 1)

            out_res = tmp / "resolver.json"
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts/audit_resolver_ceiling_pointer.py"),
                    "--checkpoint",
                    str(self.v34_ckpt),
                    "--out",
                    str(out_res),
                    "--games",
                    "1",
                    "--pool",
                    "1",
                    "--max-steps",
                    "20",
                    "--device",
                    "cpu",
                    "--torch-threads",
                    "1",
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                proc2.returncode,
                0,
                f"audit_resolver_ceiling_pointer failed:\n{proc2.stderr[-2000:]}",
            )
            res = json.loads(out_res.read_text(encoding="utf-8"))
            self.assertEqual(res["meta"]["config"]["obs_version"], "v9_all_deck")
            self.assertEqual(res["meta"]["policy_head_mode"], "pointer_v1")


if __name__ == "__main__":
    unittest.main()
