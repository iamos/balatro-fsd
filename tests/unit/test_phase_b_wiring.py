"""Unit tests for Phase B minimal wiring: aux_econ bugfix, RunForesightHead sidecar, and 1/ep_len p_win weighting."""  # noqa: E501

from __future__ import annotations

import argparse
import sys
import types
import unittest

import numpy as np
import torch

if "balatro_fsd._native" not in sys.modules:
    try:
        import balatro_fsd._native  # type: ignore[import-not-found]  # noqa: F401
    except ModuleNotFoundError:
        _stub_native = types.ModuleType("balatro_fsd._native")
        _stub_native.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = _stub_native

from balatro_fsd.training.ppo_trainer import (
    compute_episode_length_weights_2d,
    validate_run_foresight_args,
)
from balatro_fsd.training.run_foresight import RunForesightHead, RunForesightLossWeights


class TestPhaseBWiring(unittest.TestCase):
    def test_validate_run_foresight_args(self) -> None:
        args = argparse.Namespace(run_foresight_coef=0.1, run_foresight_trunk_grad_scale=0.15)
        self.assertEqual(validate_run_foresight_args(args), (0.1, 0.15))

        args_zero = argparse.Namespace(run_foresight_coef=0.0, run_foresight_trunk_grad_scale=0.0)
        self.assertEqual(validate_run_foresight_args(args_zero), (0.0, 0.0))

        for bad_coef in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                validate_run_foresight_args(
                    argparse.Namespace(
                        run_foresight_coef=bad_coef, run_foresight_trunk_grad_scale=0.15
                    )
                )
        for bad_scale in (-0.01, float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                validate_run_foresight_args(
                    argparse.Namespace(
                        run_foresight_coef=0.1, run_foresight_trunk_grad_scale=bad_scale
                    )
                )

    def test_episode_length_weights_2d_exact_inverse(self) -> None:
        dones = np.array(
            [
                [False, False, True, False, True, False],  # ep1 len=3, ep2 len=2, tail len=1
                [False, True, False, False, True, False],  # ep1 len=2, ep2 trunc len=3, tail len=1
            ],
            dtype=bool,
        )
        truncated = np.array(
            [
                [False, False, False, False, False, False],
                [False, False, False, False, True, False],
            ],
            dtype=bool,
        )
        w = compute_episode_length_weights_2d(dones, truncated_2d=truncated)
        self.assertEqual(w.shape, (2, 6))
        self.assertEqual(w.dtype, np.float32)
        np.testing.assert_allclose(w[0, 0:3], 1.0 / 3.0, rtol=1e-6)
        np.testing.assert_allclose(w[0, 3:5], 0.5, rtol=1e-6)
        self.assertEqual(w[0, 5], 0.0)
        np.testing.assert_allclose(w[1, 0:2], 0.5, rtol=1e-6)
        np.testing.assert_allclose(w[1, 2:5], 0.0, rtol=1e-6)
        self.assertEqual(w[1, 5], 0.0)
        # Each completed non-truncated episode sums to 1.0.
        self.assertAlmostEqual(float(w[0, 0:3].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(w[0, 3:5].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(w[1, 0:2].sum()), 1.0, places=6)

    def test_run_foresight_trunk_grad_scale_and_duplicate_zeroing(self) -> None:
        torch.manual_seed(0)
        head_scaled = RunForesightHead(
            d_model=16, hidden_dim=8, detach_input=False, trunk_grad_scale=0.15
        )
        head_full = RunForesightHead(
            d_model=16, hidden_dim=8, detach_input=False, trunk_grad_scale=1.0
        )
        head_full.load_state_dict(head_scaled.state_dict())

        x1 = torch.randn(4, 16, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        weights = RunForesightLossWeights(surv_ante_1=0.0, boss_clear=0.0)
        targets = {
            k: torch.zeros(4)
            for k in ("surv_ante_1", "surv_ante_2", "boss_clear", "econ_interest_25")
        }
        valids = {k: torch.ones(4) for k in targets}

        l1, m1 = head_scaled.compute_loss(x1, targets, valids, weights=weights)
        l2, _ = head_full.compute_loss(x2, targets, valids, weights=weights)
        self.assertEqual(m1["aux_surv_ante_1_loss"], 0.0)
        self.assertEqual(m1["aux_boss_clear_loss"], 0.0)
        l1.backward()
        l2.backward()
        self.assertIsNotNone(x1.grad)
        self.assertIsNotNone(x2.grad)
        assert x1.grad is not None and x2.grad is not None
        self.assertTrue(torch.allclose(x1.grad, x2.grad * 0.15, atol=1e-6, rtol=1e-5))

    def test_aux_econ_runs_without_aux_survival(self) -> None:
        # Static regression check: ae_act target computation is no longer nested inside
        # aux_surv_active.
        from pathlib import Path

        src = Path("src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        self.assertIn("if aux_surv_active or ae_act:", src)
        self.assertIn("ae_act = False", src)

    def test_lightweight_tb_logger_noop_and_jsonl_fallback(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock

        from balatro_fsd.training.resource_monitor import LightweightTBLogger

        # Unset -> 0-ULP no-op
        noop = LightweightTBLogger(None)
        self.assertFalse(noop.enabled)
        noop.log_scalars({"train/pre_ev": 0.5}, step=1)
        noop.close()

        # Set with unavailable tensorboard -> safe metrics.jsonl fallback
        with tempfile.TemporaryDirectory() as tmp:
            tb_dir = Path(tmp) / "tb_test"
            with mock.patch.dict("sys.modules", {"torch.utils.tensorboard": None}):
                logger = LightweightTBLogger(tb_dir)
                self.assertTrue(logger.enabled)
                logger.log_scalars(
                    {"train/pre_ev": 0.25, "train/skip_none": None, "train/nan": float("nan")},
                    step=3,
                )
                logger.close()
            self.assertFalse(logger.enabled)
            jsonl = tb_dir / "metrics.jsonl"
            self.assertTrue(jsonl.is_file())
            row = json.loads(jsonl.read_text(encoding="utf-8").strip())
            self.assertEqual(row["step"], 3)
            self.assertEqual(row["scalars"], {"train/pre_ev": 0.25})


if __name__ == "__main__":
    unittest.main()
