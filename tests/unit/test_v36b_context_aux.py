"""Unit tests for v36b: context-conditioned physics MLP and auxiliary survival head."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    import torch.nn.functional as F

    from balatro_fsd.schema import OperationMode
    from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy
    from balatro_fsd.training.checkpoint import (
        load_token_checkpoint,
        save_token_checkpoint,
    )
    from balatro_fsd.training.policy_math import compute_aux_survival_targets_2d
    from balatro_fsd.training.ppo_trainer import build_ppo_optimizer
    from balatro_fsd.training.token_model import (
        PHYSICS_SKIP_PARAM_PREFIXES,
        PHYSICS_SUMMARY_DIM,
        PRIV_DIM,
        BalatroEntityTokenTransformer,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V36A_CKPT = REPO_ROOT / "artifacts" / "entity_token_v36a_seg6.pt"


def _make_dummy_inputs(
    model: BalatroEntityTokenTransformer, batch_size: int = 8, *, seed: int = 77
) -> tuple[
    torch.Tensor,
    list[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(batch_size, model.global_token_dim, generator=gen)
    g[:, :6] = 0.0
    g[: batch_size // 2, 1] = 1.0  # combat
    g[batch_size // 2 :, 3] = 1.0  # shop
    groups = [
        torch.randn(
            batch_size,
            model.group_max_slots[name],
            model.group_dims[name],
            generator=gen,
        )
        for name in model.token_groups
    ]
    seq_len = 1 + sum(model.group_max_slots[name] for name in model.token_groups)
    cats = torch.zeros(batch_size, seq_len - 1, len(model.cat_fields), dtype=torch.long)
    pad = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    phys = torch.randn(batch_size, PHYSICS_SUMMARY_DIM, generator=gen)
    priv = torch.randn(batch_size, PRIV_DIM, generator=gen)
    return g, groups, cats, pad, phys, priv


@unittest.skipIf(torch is None, "torch is required for v36b tests")
class TestV36bContextConditionedAndAuxSurvival(unittest.TestCase):
    def test_v36a_ema_warmstart_zero_ulp(self) -> None:
        if not V36A_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36A_CKPT}")
        m_v36a, _cfg0, _, _, _, _ = load_token_checkpoint(
            V36A_CKPT, device="cpu", use_ema=True
        )
        m_v36b, cfg1, _, _, _, _ = load_token_checkpoint(
            V36A_CKPT,
            device="cpu",
            use_ema=True,
            use_context_conditioned_physics_skip=True,
            use_aux_survival_head=True,
        )
        self.assertTrue(cfg1["use_context_conditioned_physics_skip"])
        self.assertTrue(cfg1["use_aux_survival_head"])
        self.assertTrue(m_v36b.use_context_conditioned_physics_skip)
        self.assertTrue(m_v36b.use_aux_survival_head)

        for mlp_name in (
            "pointer_type_skip_mlp_combat",
            "pointer_type_skip_mlp_shop",
            "value_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
            "value_priv_skip_mlp_shop",
        ):
            mlp = getattr(m_v36b, mlp_name)
            self.assertIsNotNone(mlp.ctx_film)
            self.assertEqual(float(mlp.ctx_film.weight.abs().max().item()), 0.0)
            self.assertEqual(float(mlp.ctx_film.bias.abs().max().item()), 0.0)

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m_v36a, batch_size=8)
        with torch.no_grad():
            o_a = m_v36a(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_b = m_v36b(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_ap = m_v36a(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            o_bp = m_v36b(g, groups, cats, pad, physics_summary=phys, privileged=priv)

        for key in ("features", "policy_logits", "value", "value_logits"):
            self.assertEqual(float((o_a[key] - o_b[key]).abs().max().item()), 0.0, key)
            self.assertEqual(float((o_ap[key] - o_bp[key]).abs().max().item()), 0.0, key)
        self.assertEqual(
            float((o_a["value"] - o_bp["value_pub"]).abs().max().item()), 0.0
        )
        self.assertIn("aux_survival_logits", o_b)
        self.assertEqual(tuple(o_b["aux_survival_logits"].shape), (8, 2))

    def test_public_state_only_and_zero_priv_grad_leak(self) -> None:
        if not V36A_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36A_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(
            V36A_CKPT,
            device="cpu",
            use_ema=True,
            use_context_conditioned_physics_skip=True,
            use_aux_survival_head=True,
        )
        # Activate FiLM gates so context conditioning path is exercised.
        with torch.no_grad():
            for mlp_name in (
                "pointer_type_skip_mlp_combat",
                "pointer_type_skip_mlp_shop",
                "value_skip_mlp_combat",
                "value_skip_mlp_shop",
                "value_priv_skip_mlp_combat",
                "value_priv_skip_mlp_shop",
            ):
                mlp = getattr(model, mlp_name)
                mlp.ctx_film.weight.fill_(0.005)
                mlp.fc2.weight.add_(0.01)

        g, groups, cats, pad, phys, priv_a = _make_dummy_inputs(model, batch_size=8, seed=9)
        priv_b = torch.randn_like(priv_a) * 4.0 - 2.0
        with torch.no_grad():
            o_eval = model(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_pa = model(g, groups, cats, pad, physics_summary=phys, privileged=priv_a)
            o_pb = model(g, groups, cats, pad, physics_summary=phys, privileged=priv_b)

        self.assertNotIn("value_priv", o_eval)
        for key in ("features", "policy_logits", "value_pub", "aux_survival_logits"):
            self.assertEqual(float((o_pa[key] - o_pb[key]).abs().max().item()), 0.0, key)

        model.zero_grad(set_to_none=True)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv_a)
        loss_priv = out["value_logits_priv"].float().pow(2).mean()
        loss_priv.backward()
        for name, p in model.named_parameters():
            if name.startswith(
                (
                    "encoder.",
                    "global_proj.",
                    "readout_",
                    "pointer_",
                    "aux_survival_head.",
                    "value_head_combat.",
                    "value_head_shop.",
                    "value_skip_mlp_combat.",
                    "value_skip_mlp_shop.",
                )
            ):
                if p.grad is not None:
                    self.assertEqual(
                        float(p.grad.abs().max().item()), 0.0, f"grad leaked into {name}"
                    )

    def test_ctx_film_group_and_aux_survival_grad_to_l3(self) -> None:
        if not V36A_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36A_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(
            V36A_CKPT,
            device="cpu",
            use_ema=True,
            use_context_conditioned_physics_skip=True,
            use_aux_survival_head=True,
        )
        opt = build_ppo_optimizer(
            model,
            lr=1.0e-5,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
        )
        skip_ids = {id(p) for p in opt.param_groups[1]["params"]}
        ctx_params = [
            (n, p) for n, p in model.named_parameters() if ".ctx_film." in n
        ]
        self.assertEqual(len(ctx_params), 12)  # 6 MLPs * (weight, bias)
        for name, p in ctx_params:
            self.assertIn(id(p), skip_ids, f"{name} missing from 5x skip group")
            self.assertTrue(name.startswith(PHYSICS_SKIP_PARAM_PREFIXES), name)

        # Ensure fc2 is nonzero so FiLM gate receives non-zero gradient on backward.
        with torch.no_grad():
            for mlp_name in (
                "pointer_type_skip_mlp_combat",
                "pointer_type_skip_mlp_shop",
                "value_skip_mlp_combat",
                "value_skip_mlp_shop",
                "value_priv_skip_mlp_combat",
                "value_priv_skip_mlp_shop",
            ):
                getattr(model, mlp_name).fc2.weight.add_(0.01)

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(model, batch_size=8, seed=17)
        model.zero_grad(set_to_none=True)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        loss = (
            out["policy_logits"].float().pow(2).mean()
            + out["value_logits_pub"].float().pow(2).mean()
            + out["value_logits_priv"].float().pow(2).mean()
        )
        loss.backward()
        for name, p in ctx_params:
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(float(p.grad.abs().max().item()), 0.0, name)

        # Verify aux_survival_head alone sends dense gradients into encoder layer 3.
        model.zero_grad(set_to_none=True)
        out_aux = model(
            g, groups, cats, pad, physics_summary=phys, privileged=None, compute_aux_heads=True
        )
        targets = torch.zeros(8, 2)
        targets[:4, 0] = 1.0
        targets[2:6, 1] = 1.0
        aux_loss = F.binary_cross_entropy_with_logits(
            out_aux["aux_survival_logits"].float(), targets
        )
        self.assertEqual(aux_loss.dtype, torch.float32)
        aux_loss.backward()
        l3_grad = model.encoder.layers[3].linear2.weight.grad
        self.assertIsNotNone(l3_grad)
        self.assertGreater(float(l3_grad.abs().max().item()), 0.0)

    def test_aux_survival_targets_exact_and_truncated_mask(self) -> None:
        # 3 envs x 5 steps:
        # Env 0: advances round 1->2 (ante 1->1), then ante 1->2 (round 2->4), dies at t=4
        # Env 1: wins at t=2, starts new episode at t=3..4 (truncated!)
        # Env 2: no progress, no done (entire rollout truncated!)
        gf = np.zeros((3, 5, 16), dtype=np.float32)
        dones = np.zeros((3, 5), dtype=bool)
        rewards = np.zeros((3, 5), dtype=np.float32)

        gf[0, :, 6] = np.array([1, 1, 1, 2, 2]) / 8.0
        gf[0, :, 7] = np.array([1, 2, 2, 4, 4]) / 24.0
        dones[0, 4] = True

        gf[1, :, 6] = np.array([8, 8, 8, 1, 1]) / 8.0
        gf[1, :, 7] = np.array([23, 24, 24, 1, 1]) / 24.0
        dones[1, 2] = True
        rewards[1, 2] = 1.0

        gf[2, :, 6] = np.array([1, 1, 1, 1, 1]) / 8.0
        gf[2, :, 7] = np.array([1, 1, 1, 1, 1]) / 24.0

        t, v = compute_aux_survival_targets_2d(gf, dones, rewards)
        # Env 0: t=0 cleared=1, ante=1; t=1..2 cleared=1, ante=1; t=3..4 died (0,0, valid=1,1)
        np.testing.assert_array_equal(t[0, :, 0], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(v[0, :, 0], [1, 1, 1, 1, 1])
        np.testing.assert_array_equal(t[0, :, 1], [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(v[0, :, 1], [1, 1, 1, 1, 1])
        # Env 1: t=0..2 won (1,1, valid=1,1); t=3..4 truncated (valid=0,0)
        np.testing.assert_array_equal(t[1, :3, 0], [1, 1, 1])
        np.testing.assert_array_equal(v[1, :3, 0], [1, 1, 1])
        np.testing.assert_array_equal(t[1, :3, 1], [1, 1, 1])
        np.testing.assert_array_equal(v[1, :3, 1], [1, 1, 1])
        np.testing.assert_array_equal(v[1, 3:, :], np.zeros((2, 2)))
        # Env 2: fully truncated (valid=0)
        np.testing.assert_array_equal(v[2], np.zeros((5, 2)))

    def test_checkpoint_roundtrip_and_rl_policy_load(self) -> None:
        if not V36A_CKPT.exists():
            self.skipTest(f"missing checkpoint {V36A_CKPT}")
        model, cfg, stats, _vm, _vs, online = load_token_checkpoint(
            V36A_CKPT,
            device="cpu",
            use_ema=True,
            use_context_conditioned_physics_skip=True,
            use_aux_survival_head=True,
        )
        with torch.no_grad():
            model.pointer_type_skip_mlp_combat.ctx_film.weight.fill_(0.01)
            model.aux_survival_head.weight.fill_(0.02)
        with tempfile.TemporaryDirectory() as td:
            out_pt = Path(td) / "v36b_rt.pt"
            save_token_checkpoint(
                out_pt,
                model,
                cfg,
                stats=stats,
                online_state=online,
            )
            pol = TokenTransformerPolicy(out_pt, device="cpu", use_ema=True)
            self.assertTrue(pol.use_context_conditioned_physics_skip)
            self.assertTrue(pol.use_aux_survival_head)
            fx = REPO_ROOT / "tests" / "fixtures" / "blind_select.json"
            if fx.exists():
                data = json.loads(fx.read_text(encoding="utf-8"))
                dec = pol.decide(
                    data.get("snapshot", data),
                    data.get("action_mask") or data.get("mask") or {},
                    mode=OperationMode.FSD,
                )
                self.assertIsNotNone(dec.action)


if __name__ == "__main__":
    unittest.main()
