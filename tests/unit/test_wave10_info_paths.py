"""Unit tests for Wave 10 information-path interventions (pure RL, 0 key changes)."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from balatro_fsd.training.ppo_trainer import (
    MACRO_GATE_LR_PREFIXES,
    build_ppo_optimizer,
    compute_readout_cov_loss,
    ppo_update,
    validate_macro_gate_lr_mult_arg,
    validate_query_readout_cov_coef_arg,
)


def _load_script_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[2] / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockInfoPathModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = nn.Linear(3, 3)
        self.v43_combat_macro_gate = nn.Sequential(
            nn.LayerNorm(4), nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 3)
        )
        self.v43_combat_macro_gate_scale = nn.Parameter(torch.ones(3))
        self.pointer_type_skip_mlp_combat = nn.Sequential(
            nn.Linear(4, 4), nn.Linear(4, 2, bias=False)
        )
        self.pointer_type_skip_mlp_shop = nn.Linear(4, 2)
        self.p_win_calib_head = nn.Linear(3, 1)


def _names(model: nn.Module, params: list[torch.nn.Parameter]) -> set[str]:
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    return {id_to_name[id(p)] for p in params}


class TestWave10Validators(unittest.TestCase):
    def test_macro_gate_lr_mult_validator(self) -> None:
        self.assertEqual(validate_macro_gate_lr_mult_arg(argparse.Namespace()), 1.0)
        self.assertEqual(
            validate_macro_gate_lr_mult_arg(argparse.Namespace(macro_gate_lr_mult=None)), 1.0
        )
        self.assertAlmostEqual(
            validate_macro_gate_lr_mult_arg(argparse.Namespace(macro_gate_lr_mult=10.0)), 10.0
        )
        for bad in (0.0, -1.0, float("nan"), float("inf"), True, False, "bad", object()):
            with self.assertRaises(ValueError):
                validate_macro_gate_lr_mult_arg(argparse.Namespace(macro_gate_lr_mult=bad))

    def test_query_readout_cov_coef_validator(self) -> None:
        self.assertEqual(validate_query_readout_cov_coef_arg(argparse.Namespace()), 0.0)
        self.assertEqual(
            validate_query_readout_cov_coef_arg(
                argparse.Namespace(query_readout_cov_coef=None)
            ),
            0.0,
        )
        self.assertEqual(
            validate_query_readout_cov_coef_arg(argparse.Namespace(query_readout_cov_coef=0.0)),
            0.0,
        )
        self.assertAlmostEqual(
            validate_query_readout_cov_coef_arg(
                argparse.Namespace(query_readout_cov_coef=0.005)
            ),
            0.005,
        )
        for bad in (-0.01, float("nan"), float("inf"), True, False, "bad", object()):
            with self.assertRaises(ValueError):
                validate_query_readout_cov_coef_arg(
                    argparse.Namespace(query_readout_cov_coef=bad)
                )


class TestWave10OptimizerSplit(unittest.TestCase):
    def _build(self, **kwargs):
        torch.manual_seed(0)
        model = _MockInfoPathModel()
        opt = build_ppo_optimizer(model, lr=7.5e-7, device=torch.device("cpu"), **kwargs)
        return model, opt

    def _macro_names(self, model: nn.Module) -> set[str]:
        return {n for n, _ in model.named_parameters() if n.startswith(MACRO_GATE_LR_PREFIXES)}

    def test_default_no_split_single_group(self) -> None:
        model, opt = self._build()
        self.assertEqual(len(opt.param_groups), 1)
        self.assertEqual(len(opt.param_groups[0]["params"]), len(list(model.parameters())))

    def test_legacy_skip_group_includes_macro_params(self) -> None:
        model, opt = self._build(
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
            p_win_lr_mult=20.0,
            base_weight_decay=1e-4,
        )
        self.assertEqual(len(opt.param_groups), 4)
        lrs = [g["lr"] for g in opt.param_groups]
        self.assertEqual(lrs[0], 7.5e-7)
        self.assertEqual(lrs[1], 7.5e-7)
        self.assertAlmostEqual(lrs[2], 3.75e-6)
        self.assertAlmostEqual(lrs[3], 1.5e-5)
        skip_names = _names(model, opt.param_groups[2]["params"])
        self.assertTrue(self._macro_names(model).issubset(skip_names))
        all_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(len(all_ids), len(list(model.parameters())))

    def test_macro_gate_lr_mult_10_isolates_macro_params(self) -> None:
        model, opt = self._build(
            skip_lr_mult=5.0,
            macro_gate_lr_mult=10.0,
            skip_weight_decay=0.0,
            p_win_lr_mult=20.0,
            base_weight_decay=1e-4,
        )
        self.assertEqual(len(opt.param_groups), 5)
        (g0, g1, g2, g3, g4) = opt.param_groups
        self.assertEqual((g0["lr"], g0["weight_decay"]), (7.5e-7, 1e-4))
        self.assertEqual((g1["lr"], g1["weight_decay"]), (7.5e-7, 0.0))
        self.assertAlmostEqual(g2["lr"], 7.5e-6)
        self.assertEqual(g2["lr_mult"], 10.0)
        self.assertEqual(g2["weight_decay"], 0.0)
        self.assertAlmostEqual(g3["lr"], 3.75e-6)
        self.assertEqual(g3["lr_mult"], 5.0)
        self.assertAlmostEqual(g4["lr"], 1.5e-5)
        macro_names = self._macro_names(model)
        self.assertEqual(len(macro_names), 10)
        self.assertEqual(_names(model, g2["params"]), macro_names)
        skip_names = _names(model, g3["params"])
        self.assertTrue(any(n.startswith("pointer_type_skip_mlp_shop.") for n in skip_names))
        self.assertTrue(macro_names.isdisjoint(skip_names))
        self.assertTrue(any(n.startswith("pointer_type_skip_mlp_combat.") for n in macro_names))
        all_ids = [id(p) for g in opt.param_groups for p in g["params"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(len(all_ids), len(list(model.parameters())))

    def test_macro_gate_lr_mult_invalid_rejected(self) -> None:
        for bad in (0.0, -2.0, float("nan"), True):
            with self.assertRaises(ValueError):
                self._build(macro_gate_lr_mult=bad)


class TestWave10QueryReadoutCov(unittest.TestCase):
    def test_bf16_and_fp32_query_readout_fp32_finite(self) -> None:
        torch.manual_seed(1)
        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn(16, 256, dtype=dtype, requires_grad=True)
            loss = compute_readout_cov_loss(q)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss).item())
            self.assertGreater(float(loss.item()), 0.0)
            loss.backward()
            self.assertTrue(torch.isfinite(q.grad).all().item())

    def test_zero_coef_noop_0ulp_and_state_dict_invariant(self) -> None:
        torch.manual_seed(2)
        proj = nn.Linear(256, 256)
        keys_before = list(proj.state_dict().keys())
        x = torch.randn(16, 256)
        out = {"query_readout": proj(x)}
        base = out["query_readout"].float().pow(2).mean()
        coef = 0.0
        total = base
        if coef > 0.0 and out.get("query_readout") is not None:
            total = total + coef * compute_readout_cov_loss(out["query_readout"])
        self.assertTrue(torch.equal(total, base))
        self.assertEqual(list(proj.state_dict().keys()), keys_before)

    def test_positive_coef_grad_and_injection_path(self) -> None:
        torch.manual_seed(3)
        proj = nn.Linear(64, 256, bias=False)
        x = torch.randn(16, 64)
        q = proj(x)
        base = q.float().pow(2).mean()
        coef = 0.005
        out = {"query_readout": q}
        loss = base
        if coef > 0.0 and out.get("query_readout") is not None:
            loss = loss + float(coef) * compute_readout_cov_loss(out["query_readout"])
        self.assertNotAlmostEqual(float(loss.item()), float(base.item()))
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        grad = proj.weight.grad
        self.assertIsNotNone(grad)
        assert grad is not None
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertGreater(float(grad.abs().sum().item()), 0.0)
        sig = inspect.signature(ppo_update)
        self.assertIn("query_readout_cov_coef", sig.parameters)
        self.assertEqual(sig.parameters["query_readout_cov_coef"].default, 0.0)


class TestWave10CliForwarding(unittest.TestCase):
    def test_train_parser_and_converge_extra_flags(self) -> None:
        train_mod = _load_script_module(
            "_test_wave10_train_token_ppo", "scripts/train_token_ppo.py"
        )
        conv_mod = _load_script_module(
            "_test_wave10_run_v32a_converge", "scripts/run_v32a_converge.py"
        )
        t_args = train_mod.build_parser().parse_args([])
        self.assertEqual(t_args.macro_gate_lr_mult, 1.0)
        self.assertEqual(t_args.query_readout_cov_coef, 0.0)
        t_args2 = train_mod.build_parser().parse_args(
            ["--macro-gate-lr-mult", "10", "--query-readout-cov-coef", "0.005"]
        )
        self.assertEqual(t_args2.macro_gate_lr_mult, 10.0)
        self.assertAlmostEqual(t_args2.query_readout_cov_coef, 0.005)
        train_opts = {
            opt
            for action in train_mod.build_parser()._actions
            for opt in action.option_strings
        }
        self.assertIn("--macro-gate-lr-mult", train_opts)
        self.assertIn("--query-readout-cov-coef", train_opts)

        argv = [
            "--preset",
            "v43-mps",
            "--extra-train-flag=--stake-mix",
            "--extra-train-flag=8:0.75,1:0.25",
            "--extra-train-flag=--macro-gate-lr-mult",
            "--extra-train-flag=10.0",
            "--extra-train-flag=--query-readout-cov-coef",
            "--extra-train-flag=0.005",
        ]
        c_args = conv_mod.parse_converge_args(argv)
        flags = conv_mod._extra_v32a_train_flags(c_args)
        tail = flags[-6:]
        self.assertEqual(
            tail,
            [
                "--stake-mix",
                "8:0.75,1:0.25",
                "--macro-gate-lr-mult",
                "10.0",
                "--query-readout-cov-coef",
                "0.005",
            ],
        )
        with self.assertRaises(ValueError):
            conv_mod.parse_converge_args(
                ["--preset", "v43-mps", "--extra-train-flag=--not-a-real-flag"]
            )


if __name__ == "__main__":
    unittest.main()
