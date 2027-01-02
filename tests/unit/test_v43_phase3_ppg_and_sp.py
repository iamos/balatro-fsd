"""Unit tests for v43 Phase 3A: combat_macro_gate skip-LR, periodic S&P, and opt-in PPG aux."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from balatro_fsd.training import ppo_trainer
from balatro_fsd.training.segment_runner import (
    V42_SP_MODES,
    should_trigger_v42_asymmetric_sp,
)
from balatro_fsd.training.token_model import (
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    OBS_VERSION_V11,
    PHYSICS_SKIP_PARAM_PREFIXES,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_H3,
    TOKEN_GROUPS,
    BalatroEntityTokenTransformer,
    obs_layout_for_version,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_small_v43_model(**overrides: object) -> BalatroEntityTokenTransformer:
    kwargs: dict[str, object] = {
        "d_model": 64,
        "nhead": 2,
        "num_layers": 4,
        "dim_feedforward": 128,
        "dropout": 0.0,
        "obs_version": OBS_VERSION_V11,
        "policy_head_mode": "pointer_v1",
        "use_split_phase_heads": True,
        "use_physics_skip": True,
        "physics_skip_dim": PHYSICS_SUMMARY_DIM,
        "physics_summary_version": PHYSICS_SUMMARY_VERSION_H3,
        "separate_physics_skip_heads": True,
        "use_nonlinear_physics_skip": True,
        "use_context_conditioned_physics_skip": True,
        "use_dual_privileged_critic": True,
        "use_p_win_head": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 11,
        "critic_vmin": -0.1,
        "critic_vmax": 1.0,
        "use_v42_layer_fused_pma": True,
        "v42_readout_mode": "replace",
        "v42_pma_pol_queries": 2,
        "v42_pma_val_queries": 2,
        "use_v43_phase_routed_pma": True,
        "v43_val_l3_grad_scale": 0.0,
        "use_v43_combat_macro_gate": True,
        "enable_subset_scorer": True,
    }
    kwargs.update(overrides)
    torch.manual_seed(123)
    return BalatroEntityTokenTransformer(**kwargs)


def _make_ppg_slice(batch_size: int = 8, seed: int = 7) -> dict[str, object]:
    g = torch.Generator().manual_seed(seed)
    layout = obs_layout_for_version(OBS_VERSION_V11)
    global_feats = torch.randn(batch_size, layout.global_token_dim, generator=g)
    global_feats[:, :6] = 0.0
    global_feats[: batch_size // 2, 1] = 1.0
    global_feats[batch_size // 2 :, 3] = 1.0
    group_feats = [
        torch.randn(batch_size, GROUP_MAX_SLOTS[name], layout.group_dims[name], generator=g)
        for name in TOKEN_GROUPS
    ]
    cat_ids = torch.zeros(
        batch_size,
        sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS),
        NUM_CAT_FIELDS,
        dtype=torch.long,
    )
    pad_mask = torch.zeros(
        batch_size,
        1 + sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS),
        dtype=torch.bool,
    )
    mask = torch.zeros(batch_size, 17, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 3] = True
    mask[:, 4] = True
    returns = torch.linspace(-0.05, 0.9, steps=batch_size, dtype=torch.float32)
    phys = torch.randn(batch_size, PHYSICS_SUMMARY_DIM, generator=g)
    return {
        "global": global_feats,
        "groups": group_feats,
        "cat_ids": cat_ids,
        "pad_mask": pad_mask,
        "mask": mask,
        "returns": returns,
        "physics_summary": phys,
    }


class TestCombatMacroGateSkipLr(unittest.TestCase):
    def test_gate_params_routed_to_skip_group_without_duplication(self) -> None:
        model = _build_small_v43_model()
        base_lr = 3.0e-6
        opt = ppo_trainer.build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
            v42_head_lr_mult=2.0,
            base_weight_decay=1.0e-4,
        )
        # Ensure prefixes are configured cleanly.
        self.assertIn("v43_combat_macro_gate.", PHYSICS_SKIP_PARAM_PREFIXES)
        self.assertIn("v43_combat_macro_gate_scale", PHYSICS_SKIP_PARAM_PREFIXES)
        self.assertNotIn("v43_combat_macro_gate", ppo_trainer.V42_HEAD_PARAM_PREFIXES)

        # Verify every parameter appears in exactly one param group.
        param_group_hits: dict[int, list[dict[str, object]]] = {}
        for pg in opt.param_groups:
            for p in pg["params"]:
                param_group_hits.setdefault(id(p), []).append(pg)

        gate_params = [
            (name, p)
            for name, p in model.named_parameters()
            if name.startswith(("v43_combat_macro_gate.", "v43_combat_macro_gate_scale"))
        ]
        self.assertGreater(len(gate_params), 0)
        for name, p in gate_params:
            hits = param_group_hits.get(id(p), [])
            self.assertEqual(len(hits), 1, f"{name} matched {len(hits)} optimizer groups")
            pg = hits[0]
            self.assertAlmostEqual(float(pg["lr"]), base_lr * 5.0, places=12, msg=name)
            self.assertEqual(float(pg["weight_decay"]), 0.0, msg=name)
            self.assertAlmostEqual(float(pg["lr_mult"]), 5.0, places=12, msg=name)


class TestPeriodicAsymmetricSPAndLambdaTelemetry(unittest.TestCase):
    def test_periodic_mode_trigger_schedule(self) -> None:
        self.assertIn("periodic", V42_SP_MODES)
        expected = {
            1: (True, "periodic"),
            2: (False, "periodic_wait"),
            3: (True, "periodic"),
            4: (False, "periodic_wait"),
            5: (True, "periodic"),
        }
        for seg, (want_trig, want_reason) in expected.items():
            got_trig, got_reason = should_trigger_v42_asymmetric_sp(
                "periodic",
                seg_num=seg,
                start_segment=1,
                segments_history={},
                sp_history=[],
                cooldown=2,
            )
            self.assertEqual((got_trig, got_reason), (want_trig, want_reason), f"seg={seg}")

    def test_converge_parser_accepts_periodic_and_resolves_extra_flag_lambdas(self) -> None:
        converge_mod = _load_script("run_v32a_converge_test_mod", "scripts/run_v32a_converge.py")
        parser = converge_mod.build_parser()
        args = parser.parse_args(
            [
                "--v42-sp-mode",
                "periodic",
                "--v42-sp-l0-2-lambda",
                "1.0",
                "--v42-sp-l3-val-lambda",
                "0.75",
                "--v42-sp-pol-lambda",
                "0.95",
                "--extra-train-flag=--v42-sp-l0-2-lambda=0.92",
                "--extra-train-flag=--v42-sp-l3-val-lambda",
                "--extra-train-flag=0.60",
                "--extra-train-flag=--v42-sp-pol-lambda=0.88",
            ]
        )
        self.assertEqual(args.v42_sp_mode, "periodic")
        resolved = converge_mod.resolve_v42_sp_lambdas(args)
        self.assertAlmostEqual(resolved["l0_2_lambda"], 0.92, places=8)
        self.assertAlmostEqual(resolved["l3_val_lambda"], 0.60, places=8)
        self.assertAlmostEqual(resolved["pol_lambda"], 0.88, places=8)

        # Later extra-train-flag overrides earlier one.
        args2 = SimpleNamespace(
            v42_sp_l0_2_lambda=1.0,
            v42_sp_l3_val_lambda=0.75,
            v42_sp_pol_lambda=0.95,
            _preset_extra_train_flags=["--v42-sp-pol-lambda", "0.91"],
            extra_train_flag=["--v42-sp-pol-lambda=0.83"],
        )
        resolved2 = converge_mod.resolve_v42_sp_lambdas(args2)
        self.assertAlmostEqual(resolved2["l0_2_lambda"], 1.0, places=8)
        self.assertAlmostEqual(resolved2["l3_val_lambda"], 0.75, places=8)
        self.assertAlmostEqual(resolved2["pol_lambda"], 0.83, places=8)


class TestPpgAuxPhase(unittest.TestCase):
    def test_train_cli_defaults_ppg_off(self) -> None:
        train_mod = _load_script("train_token_ppo_test_mod", "scripts/train_token_ppo.py")
        args = train_mod.build_parser().parse_args([])
        self.assertFalse(args.enable_ppg_aux)
        self.assertEqual(args.ppg_n_pi, 8)
        self.assertEqual(args.ppg_aux_epochs, 2)
        self.assertAlmostEqual(args.ppg_beta_clone, 1.0)
        self.assertEqual(args.ppg_samples_per_cycle, 4096)
        self.assertAlmostEqual(args.ppg_aux_lr_mult, 0.5)

    def test_ppg_aux_runs_restores_state_and_clears_buffer(self) -> None:
        model = _build_small_v43_model(v43_val_l3_grad_scale=0.0)
        orig_keys = list(model.state_dict().keys())
        opt = ppo_trainer.build_ppo_optimizer(
            model,
            lr=1.0e-3,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
        )
        orig_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        ppg_buffer = [_make_ppg_slice(batch_size=8, seed=1), _make_ppg_slice(batch_size=8, seed=2)]

        # Track that v43_val_l3_grad_scale is set to 1.0 and LR scaled during aux updates.
        seen_l3_scales: list[float] = []
        seen_lrs: list[list[float]] = []
        orig_step = opt.step

        def _wrapped_step(*args, **kwargs):
            seen_l3_scales.append(float(model.v43_val_l3_grad_scale))
            seen_lrs.append([float(pg["lr"]) for pg in opt.param_groups])
            return orig_step(*args, **kwargs)

        opt.step = _wrapped_step  # type: ignore[method-assign]

        stats = ppo_trainer.run_ppg_aux_phase(
            model=model,
            optimizer=opt,
            ppg_buffer=ppg_buffer,
            device=torch.device("cpu"),
            aux_epochs=2,
            beta_clone=1.0,
            aux_lr_mult=0.5,
            minibatch_size=8,
            microbatch_size=4,
            max_grad_norm=0.5,
            amp_bf16=False,
            rng=torch.Generator().manual_seed(99),
        )
        self.assertGreater(len(seen_l3_scales), 0)
        self.assertTrue(all(s == 1.0 for s in seen_l3_scales))
        for lr_vec in seen_lrs:
            for got, base in zip(lr_vec, orig_lrs, strict=False):
                self.assertAlmostEqual(got, base * 0.5, places=12)

        # Restored unconditionally after aux phase.
        self.assertEqual(float(model.v43_val_l3_grad_scale), 0.0)
        self.assertEqual([float(pg["lr"]) for pg in opt.param_groups], orig_lrs)
        self.assertEqual(list(model.state_dict().keys()), orig_keys)
        self.assertEqual(len(ppg_buffer), 0)
        self.assertTrue(math.isfinite(stats["ppg_aux_val_loss"]))
        self.assertTrue(math.isfinite(stats["ppg_aux_kl"]))
        self.assertGreaterEqual(stats["ppg_aux_kl"], 0.0)
        self.assertTrue(math.isfinite(stats["ppg_aux_s"]))

    def test_ppg_aux_off_empty_buffer_noop(self) -> None:
        model = _build_small_v43_model(v43_val_l3_grad_scale=0.0)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        buf: list[dict[str, object]] = []
        stats = ppo_trainer.run_ppg_aux_phase(
            model=model,
            optimizer=opt,
            ppg_buffer=buf,
            device=torch.device("cpu"),
        )
        self.assertEqual(stats, {"ppg_aux_val_loss": 0.0, "ppg_aux_kl": 0.0, "ppg_aux_s": 0.0})
        self.assertEqual(float(model.v43_val_l3_grad_scale), 0.0)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)

    def test_ppg_aux_restores_state_on_exception(self) -> None:
        model = _build_small_v43_model(v43_val_l3_grad_scale=0.0)
        opt = ppo_trainer.build_ppo_optimizer(
            model,
            lr=1.0e-3,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
        )
        orig_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        ppg_buffer = [_make_ppg_slice(batch_size=4, seed=5)]

        def _boom(*_args, **_kwargs):
            raise RuntimeError("boom")

        opt.step = _boom  # type: ignore[method-assign]
        with self.assertRaisesRegex(RuntimeError, "boom"):
            ppo_trainer.run_ppg_aux_phase(
                model=model,
                optimizer=opt,
                ppg_buffer=ppg_buffer,
                device=torch.device("cpu"),
                aux_epochs=1,
                aux_lr_mult=0.25,
                minibatch_size=4,
            )
        self.assertEqual(float(model.v43_val_l3_grad_scale), 0.0)
        self.assertEqual([float(pg["lr"]) for pg in opt.param_groups], orig_lrs)
        self.assertEqual(len(ppg_buffer), 0)

    def test_snapshot_ppg_cycle_slice_subsamples_deterministically(self) -> None:
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(
            capacity=10,
            obs_version=OBS_VERSION_V11,
            use_physics_skip=True,
            physics_skip_dim=PHYSICS_SUMMARY_DIM,
            pointer_mode=True,
            enable_subset_scorer=True,
        )
        buf.size = 10
        buf.global_feats[:10] = np.arange(10, dtype=np.float32)[:, None]
        buf.action_type_mask[:10, 0] = True
        returns = np.arange(10, dtype=np.float32) * 0.1
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        s1 = ppo_trainer.snapshot_ppg_cycle_slice(
            buf, returns, samples_per_cycle=4, pointer_mode=True, rng=rng1
        )
        s2 = ppo_trainer.snapshot_ppg_cycle_slice(
            buf, returns, samples_per_cycle=4, pointer_mode=True, rng=rng2
        )
        self.assertEqual(int(s1["global"].shape[0]), 4)
        self.assertTrue(torch.equal(s1["global"], s2["global"]))
        self.assertTrue(torch.equal(s1["returns"], s2["returns"]))
        self.assertEqual(tuple(s1["mask"].shape), (4, 17))
        self.assertIn("physics_summary", s1)


if __name__ == "__main__":
    unittest.main()
