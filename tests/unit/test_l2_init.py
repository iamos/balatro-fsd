"""Unit tests for decoupled L2-Init anchor regularization (--l2-init-coef)."""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from balatro_fsd.training.ppo_trainer import (
    apply_decoupled_l2_init_step,
    compute_l2_init_effective_shrink,
    snapshot_l2_init_params,
    validate_l2_init_coef_arg,
)


def _load_script_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=True)
        self.frozen = nn.Linear(4, 4, bias=False)
        self.frozen.weight.requires_grad_(False)
        self.norm = nn.LayerNorm(4)
        self.embed = nn.Embedding(8, 4)
        self.macro_gate = nn.Linear(4, 4, bias=False)
        self.p_win_calib_head = nn.Linear(4, 1, bias=False)
        self.scale = nn.Parameter(torch.ones(4))


class TestDecoupledL2Init(unittest.TestCase):
    def test_validate_l2_init_coef_arg(self) -> None:
        self.assertEqual(validate_l2_init_coef_arg(argparse.Namespace()), 0.0)
        self.assertEqual(
            validate_l2_init_coef_arg(argparse.Namespace(l2_init_coef=None)), 0.0
        )
        self.assertEqual(
            validate_l2_init_coef_arg(argparse.Namespace(l2_init_coef=0.0)), 0.0
        )
        self.assertAlmostEqual(
            validate_l2_init_coef_arg(argparse.Namespace(l2_init_coef=1.5)), 1.5
        )
        for bad in (-0.1, float("nan"), float("inf"), True, False, "abc"):
            with self.assertRaises(ValueError):
                validate_l2_init_coef_arg(argparse.Namespace(l2_init_coef=bad))

    def test_effective_shrink_formula(self) -> None:
        self.assertEqual(compute_l2_init_effective_shrink(3e-6, 0.0, 3200), 0.0)
        self.assertEqual(compute_l2_init_effective_shrink(0.0, 1.5, 3200), 0.0)
        self.assertEqual(compute_l2_init_effective_shrink(3e-6, 1.5, 0), 0.0)
        got = compute_l2_init_effective_shrink(3e-6, 1.5, 3200)
        expected = 1.0 - (1.0 - 4.5e-6) ** 3200
        self.assertTrue(math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12))
        self.assertAlmostEqual(got, 0.014297, places=5)

    def test_zero_coef_is_exact_noop_and_state_dict_invariant(self) -> None:
        torch.manual_seed(0)
        model = _ToyModel()
        keys_before = list(model.state_dict().keys())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        with torch.no_grad():
            model.proj.weight.add_(0.5)
        w_before = model.proj.weight.detach().clone()
        snap = snapshot_l2_init_params(model)
        updated = apply_decoupled_l2_init_step(opt, snap, 0.0, 1e-3)
        self.assertEqual(updated, 0)
        self.assertTrue(torch.equal(model.proj.weight, w_before))
        self.assertEqual(list(model.state_dict().keys()), keys_before)

    def test_positive_coef_shrinks_only_tracked_weights_toward_init(self) -> None:
        torch.manual_seed(42)
        model = _ToyModel()
        keys_before = list(model.state_dict().keys())
        snap = snapshot_l2_init_params(model)
        # Only proj.weight should be tracked.
        self.assertEqual(set(snap.keys()), {id(model.proj.weight)})

        init_proj = model.proj.weight.detach().clone()
        delta = torch.full_like(model.proj.weight, 1.0)
        with torch.no_grad():
            model.proj.weight.add_(delta)
            model.proj.bias.add_(1.0)
            model.norm.weight.add_(1.0)
            model.embed.weight.add_(1.0)
            model.macro_gate.weight.add_(1.0)
            model.p_win_calib_head.weight.add_(1.0)
            model.scale.add_(1.0)

        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
        base_lr = 1e-2
        coef = 5.0
        alpha = base_lr * coef
        updated = apply_decoupled_l2_init_step(opt, snap, coef, base_lr)
        self.assertEqual(updated, 1)

        expected_proj = before["proj.weight"] + alpha * (
            init_proj - before["proj.weight"]
        )
        self.assertTrue(torch.allclose(model.proj.weight, expected_proj, atol=1e-7))
        # Distance to theta_init strictly decreased by factor (1 - alpha).
        dist_before = torch.norm(before["proj.weight"] - init_proj).item()
        dist_after = torch.norm(model.proj.weight - init_proj).item()
        self.assertAlmostEqual(dist_after / dist_before, 1.0 - alpha, places=6)

        for name, param in model.named_parameters():
            if name != "proj.weight":
                self.assertTrue(torch.equal(param, before[name]), msg=f"{name} mutated")
        # state_dict keys 100% invariant.
        self.assertEqual(list(model.state_dict().keys()), keys_before)

    def test_cli_parsers_accept_and_forward_l2_init_coef(self) -> None:
        train_mod = _load_script_module(
            "_test_train_l2_init", "scripts/train_token_ppo.py"
        )
        t_args = train_mod.build_parser().parse_args(["--l2-init-coef", "1.5"])
        self.assertAlmostEqual(t_args.l2_init_coef, 1.5)
        t_def = train_mod.build_parser().parse_args([])
        self.assertEqual(t_def.l2_init_coef, 0.0)

        conv_mod = _load_script_module(
            "_test_conv_l2_init", "scripts/run_v32a_converge.py"
        )
        c_args = conv_mod.parse_converge_args(["--l2-init-coef", "1.5"])
        flags = conv_mod._extra_v32a_train_flags(c_args)
        self.assertIn("--l2-init-coef", flags)
        idx = flags.index("--l2-init-coef")
        self.assertEqual(float(flags[idx + 1]), 1.5)

        c_def = conv_mod.parse_converge_args([])
        flags_def = conv_mod._extra_v32a_train_flags(c_def)
        self.assertNotIn("--l2-init-coef", flags_def)

        with self.assertRaises(ValueError):
            conv_mod.parse_converge_args(["--l2-init-coef", "-0.5"])


if __name__ == "__main__":
    unittest.main()
