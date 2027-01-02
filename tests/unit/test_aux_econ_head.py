"""Unit tests for the Wave 7 training-only auxiliary economy head."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training.checkpoint import load_token_checkpoint, save_token_checkpoint
from balatro_fsd.training.policy_math import compute_aux_econ_targets_2d
from balatro_fsd.training.ppo_trainer import (
    attach_training_aux_econ_head,
    build_ppo_optimizer,
    optimizer_state_dict_without_prefix,
)
from balatro_fsd.training.token_encoder import PHYSICS_SUMMARY_DIM
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _small_model() -> tuple[BalatroEntityTokenTransformer, dict]:
    torch.manual_seed(123)
    from balatro_fsd.training.ppo_trainer import fresh_token_config

    cfg = fresh_token_config(
        d_model=64,
        nhead=2,
        num_layers=2,
        dim_feedforward=128,
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
        critic_mode="hl_gauss",
        critic_num_bins=11,
        use_post_readout_queries=True,
        num_readout_queries=2,
        readout_fuse_mode="concat",
        use_split_phase_heads=True,
        use_physics_skip=True,
        physics_skip_dim=PHYSICS_SUMMARY_DIM,
        separate_physics_skip_heads=True,
        use_nonlinear_physics_skip=True,
        use_context_conditioned_physics_skip=True,
        use_aux_survival_head=True,
        use_p_win_head=True,
        use_mean_pool_readout_skip=True,
        use_l2_readout_skip=True,
        use_phase_readout_adapter=True,
        use_dual_privileged_critic=True,
        obs_version="v11_zero_drop_p2",
    )
    cfg["physics_summary_version"] = 2
    model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg, dropout=0.0))
    model.eval()
    return model, cfg


def _dummy_inputs(model: BalatroEntityTokenTransformer, batch: int = 8, seed: int = 77):
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(batch, model.global_token_dim, generator=gen)
    g[:, :6] = 0.0
    g[: batch // 2, 1] = 1.0
    g[batch // 2 :, 3] = 1.0
    groups = [
        torch.randn(batch, model.group_max_slots[name], model.group_dims[name], generator=gen)
        for name in model.token_groups
    ]
    seq_len = 1 + sum(model.group_max_slots[name] for name in model.token_groups)
    cats = torch.zeros(batch, seq_len - 1, len(model.cat_fields), dtype=torch.long)
    pad = torch.zeros(batch, seq_len, dtype=torch.bool)
    phys = torch.randn(batch, PHYSICS_SUMMARY_DIM, generator=gen)
    return g, groups, cats, pad, phys


def _forward(model: BalatroEntityTokenTransformer, inputs, **kwargs):
    g, groups, cats, pad, phys = inputs
    return model(
        g,
        groups,
        cats,
        pad,
        physics_summary=phys,
        privileged=None,
        **kwargs,
    )


class TestAuxEconTargets(unittest.TestCase):
    def _gf(self, e: int, t: int) -> np.ndarray:
        gf = np.zeros((e, t, 82), dtype=np.float32)
        gf[:, :, 6] = 1.0 / 8.0
        gf[:, :, 7] = 1.0 / 24.0
        return gf

    def test_shapes_dtype_finite_and_bounds(self) -> None:
        gf = self._gf(3, 6)
        gf[:, :, 78] = 1.0
        gf[:, :, 1] = 1.0
        gf[:, :, 7] = np.arange(1, 7, dtype=np.float32) / 24.0
        gf[:, 3, 9] = 0.2
        gf[:, 3, 12] = 1.5
        dones = np.zeros((3, 6), bool)
        rewards = np.zeros((3, 6), np.float32)
        t, v = compute_aux_econ_targets_2d(gf, dones, rewards)
        self.assertEqual(t.shape, (3, 6, 3))
        self.assertEqual(v.shape, (3, 6, 3))
        self.assertEqual(t.dtype, np.float32)
        self.assertEqual(v.dtype, np.float32)
        for arr in (t, v):
            self.assertTrue(np.isfinite(arr).all())
            self.assertTrue(((arr >= 0.0) & (arr <= 1.0)).all())

    def test_no_cross_episode_or_truncation_leak_and_masks(self) -> None:
        e, steps, horizon = 5, 5, 2
        gf = self._gf(e, steps)
        gf[:, :, 1] = 1.0
        for i in range(e):
            gf[i, :, 7] = np.arange(1, steps + 1, dtype=np.float32) / 24.0
        gf[:4, :, 7] = 1.0 / 24.0
        gf[:, :, 9] = np.array([0, 0, 10, 0, 0], np.float32) / 25.0
        gf[:, :, 12] = 0.0
        gf[:, 2, 12] = 1.5
        dones = np.zeros((e, steps), bool)
        dones[0, 1] = True
        trunc = np.zeros((e, steps), bool)
        trunc[1, 1] = True
        gf[4, :, 1] = 0.0
        gf[3, :, 7] = np.arange(1, steps + 1, dtype=np.float32) / 24.0
        t, v = compute_aux_econ_targets_2d(
            gf, dones, np.zeros_like(gf[:, :, 0]), truncated=trunc, horizon=horizon
        )
        # Done/truncated between t and t+h blocks future rows.
        self.assertEqual(float(t[0, 0, 1]), 0.0)
        self.assertEqual(float(t[1, 0, 1]), 0.0)
        self.assertEqual(float(t[0, 0, 2]), 0.0)
        self.assertEqual(float(t[1, 0, 2]), 0.0)
        # Same-episode environment sees the future dollars / lethal score.
        self.assertEqual(float(t[2, 0, 1]), 1.0)
        self.assertEqual(float(t[2, 0, 2]), 1.0)
        self.assertEqual(float(v[2, 0, 1]), 1.0)
        self.assertEqual(float(v[2, 0, 2]), 1.0)
        # Dollars gain is independent of same-round, but score_lethal requires it.
        self.assertEqual(float(t[3, 0, 1]), 1.0)
        self.assertEqual(float(t[3, 0, 2]), 0.0)
        self.assertEqual(float(v[3, 0, 2]), 0.0)
        # score_lethal valid mask requires selecting_hand (g[1] > 0.5).
        self.assertEqual(float(t[4, 0, 1]), 1.0)
        self.assertEqual(float(t[4, 0, 2]), 0.0)
        self.assertEqual(float(v[4, 0, 2]), 0.0)

    def test_horizon_boundary_and_boss_pass_mask(self) -> None:
        e, steps, horizon = 3, 4, 2
        gf = self._gf(e, steps)
        gf[0, :, 9] = np.array([0, 0, 0, 10], np.float32) / 25.0
        gf[0, :, 1] = np.array([0, 1, 1, 0], np.float32)
        gf[1, :, 12] = np.array([0, 0, 0, 1.5], np.float32)
        gf[1, :, 1] = np.array([1, 1, 1, 0], np.float32)
        gf[2, :, 78] = np.array([1, 0, 1, 1], np.float32)
        gf[2, :, 7] = np.arange(1, steps + 1, dtype=np.float32) / 24.0
        t, v = compute_aux_econ_targets_2d(
            gf,
            np.zeros((e, steps), bool),
            np.zeros((e, steps), np.float32),
            horizon=horizon,
        )
        self.assertEqual(t[0, :, 1].tolist(), [0.0, 1.0, 1.0, 0.0])
        self.assertEqual(v[0, :, 1].tolist(), [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(t[1, :, 2].tolist(), [0.0, 1.0, 1.0, 0.0])
        self.assertEqual(v[1, :, 2].tolist(), [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(t[:, :, 0][0].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(v[:, :, 0][0].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(t[2, :, 0].tolist(), [1.0, 0.0, 1.0, 0.0])
        self.assertEqual(v[2, :, 0].tolist(), [1.0, 0.0, 1.0, 0.0])


class TestAuxEconHeadAttachAndCheckpoint(unittest.TestCase):
    def test_state_dict_parity_optimizer_and_save_load(self) -> None:
        model, cfg = _small_model()
        base_sd = model.state_dict()
        base_keys = set(base_sd)
        base_sha = hashlib.sha256("\n".join(sorted(base_keys)).encode()).hexdigest()
        base_nparams = len(list(model.parameters()))
        inputs = _dummy_inputs(model)
        with torch.no_grad():
            out_before = _forward(model, inputs, compute_aux_heads=True)
        self.assertNotIn("aux_econ_logits", out_before)
        base_opt = build_ppo_optimizer(
            model, lr=1e-3, device=torch.device("cpu"), p_win_lr_mult=20.0
        )
        base_lens = [len(g["params"]) for g in base_opt.param_groups]
        attach_training_aux_econ_head(model, torch.device("cpu"))
        self.assertEqual(set(model.state_dict()), base_keys)
        self.assertFalse(any(k.startswith("aux_econ_head.") for k in model.state_dict()))
        after_sha = hashlib.sha256(
            "\n".join(sorted(set(model.state_dict()))).encode()
        ).hexdigest()
        self.assertEqual(after_sha, base_sha)
        self.assertEqual(len(list(model.parameters())), base_nparams + 4)
        self.assertIn("aux_econ_head.0.weight", dict(model.named_parameters()))
        with torch.no_grad():
            out_after = _forward(model, inputs, compute_aux_heads=True)
        for key in ("policy_logits", "value", "features"):
            diff = float((out_after[key] - out_before[key]).abs().max().item())
            self.assertEqual(diff, 0.0, key)
        self.assertEqual(tuple(out_after["aux_econ_logits"].shape), (8, 3))
        self.assertTrue(torch.isfinite(out_after["aux_econ_logits"]).all())
        ema_like = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.assertFalse(any(k.startswith("aux_econ_head.") for k in ema_like))

        opt = build_ppo_optimizer(
            model, lr=1e-3, device=torch.device("cpu"), p_win_lr_mult=20.0
        )
        self.assertEqual(
            sum(len(g["params"]) for g in opt.param_groups), base_nparams + 4
        )
        opt.zero_grad(set_to_none=True)
        out_grad = _forward(model, inputs, compute_aux_heads=True)
        logits = out_grad["aux_econ_logits"].float()
        tgt = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32).expand(8, 3)
        msk = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32).expand(8, 3)
        bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        loss = ((bce * msk).sum(dim=0) / msk.sum(dim=0).clamp(min=1.0)).mean()
        loss.backward()
        opt.step()
        stripped = optimizer_state_dict_without_prefix(opt, model)
        self.assertEqual([len(g["params"]) for g in stripped["param_groups"]], base_lens)
        self.assertEqual(sum(len(g["params"]) for g in stripped["param_groups"]), base_nparams)
        self.assertTrue(all(k < base_nparams for k in stripped["state"]))
        all_idx = [i for g in stripped["param_groups"] for i in g["params"]]
        self.assertEqual(sorted(all_idx), list(range(base_nparams)))

        with torch.no_grad():
            out_saved = _forward(model, inputs, compute_aux_heads=True)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "aux_econ.pt"
            save_token_checkpoint(
                ckpt,
                model,
                cfg,
                {"ok": 1.0},
                {"ppo_cycle": 1},
                optimizer_state_dict=stripped,
                ema_state_dict=model.state_dict(),
                rng_state={},
                cycle=1,
                global_cycle=1,
                obs_version="v11_zero_drop_p2",
            )
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.assertFalse(any(k.startswith("aux_econ_head.") for k in payload["state_dict"]))
            self.assertFalse(
                any(k.startswith("aux_econ_head.") for k in payload["ema_state_dict"])
            )
            self.assertEqual(
                [len(g["params"]) for g in payload["optimizer_state_dict"]["param_groups"]],
                base_lens,
            )
            m2, *_ = load_token_checkpoint(ckpt, device="cpu", use_ema=True)
            self.assertEqual(set(m2.state_dict()), base_keys)
            self.assertFalse(
                any(n.startswith("aux_econ_head.") for n, _ in m2.named_parameters())
            )
            with torch.no_grad():
                o2 = _forward(m2, inputs, compute_aux_heads=True)
            self.assertNotIn("aux_econ_logits", o2)
            for key in ("policy_logits", "value", "features"):
                diff = float((out_saved[key] - o2[key]).abs().max().item())
                self.assertEqual(diff, 0.0, key)

    def test_default_off_no_output_key_or_params(self) -> None:
        train_mod = _load_script_module(
            "test_train_token_ppo_aux_econ", "scripts/train_token_ppo.py"
        )
        args = train_mod.build_parser().parse_args([])
        self.assertEqual(args.aux_econ_coef, 0.0)
        args2 = train_mod.build_parser().parse_args(["--aux-econ-coef", "0.05"])
        self.assertAlmostEqual(args2.aux_econ_coef, 0.05)
        model, _cfg = _small_model()
        self.assertFalse(hasattr(model, "aux_econ_head"))
        out = _forward(model, _dummy_inputs(model), compute_aux_heads=True)
        self.assertNotIn("aux_econ_logits", out)
        self.assertFalse(
            any(n.startswith("aux_econ_head.") for n, _ in model.named_parameters())
        )


class TestAuxEconForwardBackward(unittest.TestCase):
    def _run_step(self, device: torch.device) -> int:
        model, _cfg = _small_model()
        model.to(device)
        attach_training_aux_econ_head(model, device)
        g, groups, cats, pad, phys = _dummy_inputs(model)
        inputs = (
            g.to(device),
            [x.to(device) for x in groups],
            cats.to(device),
            pad.to(device),
            phys.to(device),
        )
        opt = build_ppo_optimizer(
            model, lr=1e-3, device=device, p_win_lr_mult=20.0
        )
        opt.zero_grad(set_to_none=True)
        out = _forward(model, inputs, compute_aux_heads=True)
        logits = out["aux_econ_logits"].float()
        tgt = torch.tensor([1.0, 0.0, 1.0], device=device).expand(8, 3)
        msk = torch.tensor([1.0, 1.0, 0.5], device=device).expand(8, 3)
        bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        loss = ((bce * msk).sum(dim=0) / msk.sum(dim=0).clamp(min=1.0)).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        bad_grads = []
        aux_grad_sq = 0.0
        enc_grad_sq = 0.0
        readout_grad_sq = 0.0
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            if not torch.isfinite(param.grad).all():
                bad_grads.append(name)
            gsq = float(param.grad.detach().float().pow(2).sum().item())
            if name.startswith("aux_econ_head."):
                aux_grad_sq += gsq
            if name.startswith(("encoder.", "global_proj.")):
                enc_grad_sq += gsq
            if name.startswith(("readout", "context_fuse", "norm", "mean_pool")):
                readout_grad_sq += gsq
        self.assertEqual(bad_grads, [])
        self.assertGreater(aux_grad_sq, 0.0)
        self.assertGreater(enc_grad_sq, 0.0)
        self.assertGreater(readout_grad_sq, 0.0)
        opt.step()
        nonfinite = 0
        for param in model.parameters():
            if not torch.isfinite(param).all():
                nonfinite += 1
        for state in opt.state.values():
            for val in state.values():
                if isinstance(val, torch.Tensor) and not torch.isfinite(val).all():
                    nonfinite += 1
        return nonfinite

    def test_cpu_step_finite(self) -> None:
        self.assertEqual(self._run_step(torch.device("cpu")), 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    def test_mps_step_finite(self) -> None:
        self.assertEqual(self._run_step(torch.device("mps")), 0)


if __name__ == "__main__":
    unittest.main()
