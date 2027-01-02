"""Unit tests for opt-in VICReg readout covariance regularization."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from balatro_fsd.training.ppo_trainer import (
    compute_readout_cov_loss,
    validate_readout_cov_coef_arg,
)


def _load_script_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _off_diag_cov_energy(h: torch.Tensor) -> float:
    h_c = h.float() - h.float().mean(dim=0, keepdim=True)
    cov = (h_c.T @ h_c) / float(h.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return float(off.pow(2).sum().item() / float(h.shape[1]))


class TestReadoutCovReg(unittest.TestCase):
    def test_validate_readout_cov_coef_arg(self) -> None:
        self.assertEqual(validate_readout_cov_coef_arg(argparse.Namespace()), 0.0)
        self.assertEqual(
            validate_readout_cov_coef_arg(argparse.Namespace(readout_cov_coef=None)), 0.0
        )
        self.assertEqual(
            validate_readout_cov_coef_arg(argparse.Namespace(readout_cov_coef=0.0)), 0.0
        )
        self.assertAlmostEqual(
            validate_readout_cov_coef_arg(argparse.Namespace(readout_cov_coef=0.05)), 0.05
        )
        for bad in (-0.01, float("nan"), float("inf"), True, False, "bad"):
            with self.assertRaises(ValueError):
                validate_readout_cov_coef_arg(argparse.Namespace(readout_cov_coef=bad))

    def test_small_batch_is_exact_zero_and_fp32(self) -> None:
        h = torch.randn(7, 16, dtype=torch.float32, requires_grad=True)
        loss = compute_readout_cov_loss(h)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(float(loss.item()), 0.0)

    def test_zero_coef_noop_and_state_dict_invariant(self) -> None:
        torch.manual_seed(0)
        proj = nn.Linear(16, 16)
        keys_before = list(proj.state_dict().keys())
        x = torch.randn(32, 16)
        base = proj(x).pow(2).mean()
        coef = 0.0
        total = base if coef <= 0.0 else base + coef * compute_readout_cov_loss(proj(x))
        self.assertTrue(torch.equal(total, base))
        self.assertEqual(list(proj.state_dict().keys()), keys_before)

    def test_positive_coef_finite_grad_and_reduces_cov(self) -> None:
        torch.manual_seed(7)
        # Rank-1 correlated synthetic readout.
        z = torch.randn(64, 1)
        proj = nn.Linear(1, 16, bias=False)
        with torch.no_grad():
            proj.weight.fill_(0.5)
        opt = torch.optim.SGD(proj.parameters(), lr=0.1)

        h_before = proj(z).detach()
        cov_before = _off_diag_cov_energy(h_before)
        loss_before = compute_readout_cov_loss(proj(z))
        self.assertEqual(loss_before.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_before))
        loss_before.backward()
        self.assertIsNotNone(proj.weight.grad)
        self.assertGreater(float(proj.weight.grad.abs().sum().item()), 0.0)
        opt.step()

        # Free-tensor step on unit-std correlated readout strictly reduces off-diagonal cov.
        base = torch.randn(64, 1) * 0.9 + torch.randn(64, 16) * 0.45
        base = (base - base.mean(dim=0, keepdim=True)) / (base.std(dim=0, keepdim=True) + 1e-6) * 1.1
        h_param = base.detach().requires_grad_(True)
        cov_h0 = _off_diag_cov_energy(h_param.detach())
        l_h0 = compute_readout_cov_loss(h_param)
        l_h0.backward()
        assert h_param.grad is not None
        h_next = (h_param - 1.0 * h_param.grad).detach()
        cov_h1 = _off_diag_cov_energy(h_next)
        l_h1 = compute_readout_cov_loss(h_next)
        self.assertLess(cov_h1, cov_h0)
        self.assertLess(float(l_h1.item()), float(l_h0.item()))
        self.assertNotEqual(cov_before, _off_diag_cov_energy(proj(z).detach()))

    def test_cli_validation_and_converge_forwarding(self) -> None:
        train_mod = _load_script_module(
            "test_train_token_ppo_cov", "scripts/train_token_ppo.py"
        )
        conv_mod = _load_script_module(
            "test_run_v32a_converge_cov", "scripts/run_v32a_converge.py"
        )
        t_args = train_mod.build_parser().parse_args([])
        self.assertEqual(t_args.readout_cov_coef, 0.0)
        t_args2 = train_mod.build_parser().parse_args(["--readout-cov-coef", "0.05"])
        self.assertAlmostEqual(t_args2.readout_cov_coef, 0.05)

        c_args_off = conv_mod.build_parser().parse_args([])
        self.assertNotIn("--readout-cov-coef", conv_mod._extra_v32a_train_flags(c_args_off))
        c_args_on = conv_mod.build_parser().parse_args(["--readout-cov-coef", "0.05"])
        flags_on = conv_mod._extra_v32a_train_flags(c_args_on)
        idx = flags_on.index("--readout-cov-coef")
        self.assertEqual(float(flags_on[idx + 1]), 0.05)
        with self.assertRaises(ValueError):
            conv_mod.parse_converge_args(["--readout-cov-coef", "-0.1"])


if __name__ == "__main__":
    unittest.main()
