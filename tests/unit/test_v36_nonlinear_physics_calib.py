"""Unit tests for v36a: nonlinear physics-skip residual MLP, fp32 value calibration loss, and LR warmup."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from balatro_fsd.diagnostics.repr_health import ReprHealthCollector
    from balatro_fsd.training.checkpoint import (
        CRITIC_PARAM_PREFIXES,
        load_token_checkpoint,
        save_token_checkpoint,
    )
    from balatro_fsd.training.ppo_trainer import (
        CRITIC_HEAD_PREFIXES,
        build_ppo_optimizer,
        lr_warmup_factor,
    )
    from balatro_fsd.training.token_model import (
        PHYSICS_SKIP_PARAM_PREFIXES,
        PHYSICS_SUMMARY_DIM,
        PRIV_DIM,
        BalatroEntityTokenTransformer,
        compute_mlp_l2_ratios,
        compute_skip_l2_ratios,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V35A_EXT_CKPT = REPO_ROOT / "artifacts" / "entity_token_v35a_ext_seg6.pt"


def _make_dummy_inputs(
    model: BalatroEntityTokenTransformer, batch_size: int = 8, *, seed: int = 42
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


@unittest.skipIf(torch is None, "torch is required for v36a tests")
class TestV36aNonlinearPhysicsSkipAndCalib(unittest.TestCase):
    def test_v35a_ema_warmstart_zero_ulp_and_preserves_linear_skip(self) -> None:
        if not V35A_EXT_CKPT.exists():
            self.skipTest(f"missing checkpoint {V35A_EXT_CKPT}")
        m_base, _cfg0, _, _, _, _ = load_token_checkpoint(
            V35A_EXT_CKPT, device="cpu", use_ema=True
        )
        m_v36, cfg1, _, _, _, _ = load_token_checkpoint(
            V35A_EXT_CKPT,
            device="cpu",
            use_ema=True,
            use_nonlinear_physics_skip=True,
        )
        self.assertTrue(cfg1["use_nonlinear_physics_skip"])
        self.assertTrue(m_v36.use_nonlinear_physics_skip)

        # Existing linear skip weights preserved bit-for-bit.
        for name in (
            "pointer_type_skip_combat",
            "pointer_type_skip_shop",
            "value_skip_combat",
            "value_skip_shop",
            "value_priv_skip_combat",
            "value_priv_skip_shop",
        ):
            w0 = getattr(m_base, name).weight
            w1 = getattr(m_v36, name).weight
            self.assertEqual(float((w0 - w1).abs().max().item()), 0.0, name)

        # All new MLP fc2 weights start at exact zero.
        for name in (
            "pointer_type_skip_mlp_combat",
            "pointer_type_skip_mlp_shop",
            "value_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
            "value_priv_skip_mlp_shop",
        ):
            mlp = getattr(m_v36, name)
            self.assertIsNotNone(mlp)
            self.assertEqual(float(mlp.fc2.weight.abs().max().item()), 0.0, name)

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m_base, batch_size=8, seed=11)
        with torch.no_grad():
            o_base = m_base(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_v36_pub = m_v36(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_base_priv = m_base(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            o_v36_priv = m_v36(g, groups, cats, pad, physics_summary=phys, privileged=priv)

        for key in ("features", "policy_logits", "value", "value_logits"):
            self.assertEqual(
                float((o_base[key] - o_v36_pub[key]).abs().max().item()), 0.0, key
            )
            self.assertEqual(
                float((o_base_priv[key] - o_v36_priv[key]).abs().max().item()), 0.0, key
            )
        self.assertEqual(
            float((o_base["value"] - o_v36_priv["value_pub"]).abs().max().item()), 0.0
        )
        self.assertEqual(
            float((o_base["value_logits"] - o_v36_priv["value_logits_pub"]).abs().max().item()),
            0.0,
        )
        # Step-0 MLP L2 ratios are exact zero; linear skip ratios match base.
        self.assertEqual(compute_skip_l2_ratios(m_base), compute_skip_l2_ratios(m_v36))
        mlp_ratios = compute_mlp_l2_ratios(m_v36)
        self.assertEqual(
            set(mlp_ratios.keys()),
            {"pol_combat", "pol_shop", "val_combat", "val_shop"},
        )
        for k, v in mlp_ratios.items():
            self.assertEqual(v, 0.0, k)

    def test_public_state_only_and_zero_priv_gradient_leak(self) -> None:
        if not V35A_EXT_CKPT.exists():
            self.skipTest(f"missing checkpoint {V35A_EXT_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(
            V35A_EXT_CKPT,
            device="cpu",
            use_ema=True,
            use_nonlinear_physics_skip=True,
        )
        # Activate nonlinear MLP weights slightly so nonzero residual paths are exercised.
        with torch.no_grad():
            for name in (
                "pointer_type_skip_mlp_combat",
                "pointer_type_skip_mlp_shop",
                "value_skip_mlp_combat",
                "value_skip_mlp_shop",
                "value_priv_skip_mlp_combat",
                "value_priv_skip_mlp_shop",
            ):
                getattr(model, name).fc2.weight.fill_(0.01)

        g, groups, cats, pad, phys, priv_a = _make_dummy_inputs(model, batch_size=8, seed=19)
        priv_b = torch.randn_like(priv_a) * 5.0 + 3.0
        with torch.no_grad():
            o_eval = model(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o_pa = model(g, groups, cats, pad, physics_summary=phys, privileged=priv_a)
            o_pb = model(g, groups, cats, pad, physics_summary=phys, privileged=priv_b)

        self.assertNotIn("value_priv", o_eval)
        self.assertNotIn("value_logits_priv", o_eval)
        for key in ("policy_logits", "value_pub", "value_logits_pub", "features"):
            self.assertEqual(float((o_pa[key] - o_pb[key]).abs().max().item()), 0.0, key)
        self.assertEqual(float((o_eval["value"] - o_pa["value_pub"]).abs().max().item()), 0.0)
        self.assertEqual(
            float((o_eval["policy_logits"] - o_pa["policy_logits"]).abs().max().item()), 0.0
        )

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
                    "value_head_combat.",
                    "value_head_shop.",
                    "value_skip_combat.",
                    "value_skip_shop.",
                    "value_skip_mlp_combat.",
                    "value_skip_mlp_shop.",
                )
            ):
                if p.grad is not None:
                    self.assertEqual(
                        float(p.grad.abs().max().item()), 0.0, f"grad leaked into {name}"
                    )

    def test_optimizer_group_assignment_and_nonzero_gradients(self) -> None:
        if not V35A_EXT_CKPT.exists():
            self.skipTest(f"missing checkpoint {V35A_EXT_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(
            V35A_EXT_CKPT,
            device="cpu",
            use_ema=True,
            use_nonlinear_physics_skip=True,
        )
        base_lr = 1.2e-5
        opt = build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
            base_weight_decay=0.0,
        )
        self.assertEqual(len(opt.param_groups), 2)
        skip_grp = opt.param_groups[1]
        self.assertAlmostEqual(skip_grp["lr_mult"], 5.0, places=9)
        self.assertAlmostEqual(skip_grp["lr"], base_lr * 5.0, places=12)
        self.assertEqual(skip_grp["weight_decay"], 0.0)

        skip_ids = {id(p) for p in skip_grp["params"]}
        expected_prefixes = (
            "pointer_type_skip_mlp_combat.",
            "pointer_type_skip_mlp_shop.",
            "value_skip_mlp_combat.",
            "value_skip_mlp_shop.",
            "value_priv_skip_mlp_combat.",
            "value_priv_skip_mlp_shop.",
            "value_priv_extra_combat.",
            "value_priv_extra_shop.",
        )
        matched = 0
        for name, p in model.named_parameters():
            if name.startswith(expected_prefixes):
                self.assertIn(id(p), skip_ids, f"{name} missing from 5x skip group")
                self.assertIn(
                    next(pref for pref in expected_prefixes if name.startswith(pref)),
                    PHYSICS_SKIP_PARAM_PREFIXES,
                )
                matched += 1
        self.assertGreater(matched, 0)

        for pref in (
            "value_skip_mlp_combat.",
            "value_skip_mlp_shop.",
            "value_priv_skip_mlp_combat.",
            "value_priv_skip_mlp_shop.",
        ):
            self.assertIn(pref, CRITIC_PARAM_PREFIXES)
            self.assertIn(pref, CRITIC_HEAD_PREFIXES)

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(model, batch_size=8, seed=29)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        loss = (
            out["policy_logits"].float().pow(2).mean()
            + out["value_logits_pub"].float().pow(2).mean()
            + out["value_logits_priv"].float().pow(2).mean()
        )
        loss.backward()
        for mod_name in (
            "pointer_type_skip_mlp_combat",
            "pointer_type_skip_mlp_shop",
            "value_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
            "value_priv_skip_mlp_shop",
        ):
            fc2_grad = getattr(model, mod_name).fc2.weight.grad
            self.assertIsNotNone(fc2_grad, mod_name)
            self.assertGreater(float(fc2_grad.abs().max().item()), 0.0, mod_name)
        for mod_name in ("value_priv_extra_combat", "value_priv_extra_shop"):
            g_ex = getattr(model, mod_name).weight.grad
            self.assertIsNotNone(g_ex, mod_name)
            self.assertGreater(float(g_ex.abs().max().item()), 0.0, mod_name)

        # After one step fc2 becomes non-zero so fc1 also receives gradient on step 2.
        opt.step()
        opt.zero_grad(set_to_none=True)
        out2 = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        loss2 = (
            out2["policy_logits"].float().pow(2).mean()
            + out2["value_logits_pub"].float().pow(2).mean()
            + out2["value_logits_priv"].float().pow(2).mean()
        )
        loss2.backward()
        for mod_name in (
            "pointer_type_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
        ):
            fc1_grad = getattr(model, mod_name).fc1.weight.grad
            self.assertIsNotNone(fc1_grad, mod_name)
            self.assertGreater(float(fc1_grad.abs().max().item()), 0.0, mod_name)

    def test_val_calib_loss_fp32_lr_warmup_and_checkpoint_roundtrip(self) -> None:
        if not V35A_EXT_CKPT.exists():
            self.skipTest(f"missing checkpoint {V35A_EXT_CKPT}")
        model, cfg, stats, vm, vs, online = load_token_checkpoint(
            V35A_EXT_CKPT,
            device="cpu",
            use_ema=True,
            use_nonlinear_physics_skip=True,
        )
        g, groups, cats, pad, phys, priv = _make_dummy_inputs(model, batch_size=8, seed=31)
        returns = torch.linspace(0.0, 1.0, steps=8, dtype=torch.float32)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        c_priv = F.smooth_l1_loss(
            out["value_priv"].float().reshape(-1), returns, beta=0.5
        )
        c_pub = F.smooth_l1_loss(
            out["value_pub"].float().reshape(-1), returns, beta=0.5
        )
        val_calib = c_priv + c_pub
        self.assertEqual(val_calib.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(val_calib).item()))

        # LR warmup curve ramps linearly 0.1 -> 1.0 across 10 cycles and stays 1.0 after.
        self.assertAlmostEqual(lr_warmup_factor(0, 10), 0.1, places=9)
        self.assertAlmostEqual(lr_warmup_factor(4, 10), 0.5, places=9)
        self.assertAlmostEqual(lr_warmup_factor(9, 10), 1.0, places=9)
        self.assertAlmostEqual(lr_warmup_factor(10, 10), 1.0, places=9)
        self.assertAlmostEqual(lr_warmup_factor(0, 0), 1.0, places=9)

        # Skip group scales proportionally with warmup factor.
        base_lr = 1.2e-5
        opt = build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            skip_lr_mult=5.0,
            skip_weight_decay=0.0,
        )
        w = lr_warmup_factor(0, 10)
        for grp in opt.param_groups:
            grp["lr"] = base_lr * w * float(grp.get("lr_mult", 1.0))
        self.assertAlmostEqual(opt.param_groups[0]["lr"], base_lr * 0.1, places=12)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], base_lr * 0.1 * 5.0, places=12)

        # Perturb MLP weights and verify save/reload checkpoint roundtrip is 0-ULP exact.
        with torch.no_grad():
            model.pointer_type_skip_mlp_combat.fc2.weight.fill_(0.025)
            model.value_skip_mlp_shop.fc2.weight.fill_(-0.015)
        with tempfile.TemporaryDirectory() as td:
            out_pt = Path(td) / "v36a_rt.pt"
            save_token_checkpoint(
                out_pt,
                model,
                cfg,
                stats=stats,
                online_state=online,
            )
            reloaded, r_cfg, _, _, _, _ = load_token_checkpoint(out_pt, device="cpu")
        self.assertTrue(r_cfg["use_nonlinear_physics_skip"])
        self.assertTrue(reloaded.use_nonlinear_physics_skip)
        with torch.no_grad():
            o1 = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            o2 = reloaded(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        for key in ("policy_logits", "value", "value_pub", "value_priv"):
            self.assertEqual(float((o1[key] - o2[key]).abs().max().item()), 0.0, key)

        # ReprHealthCollector populates policy_head_in_e90 / value_head_in_e90 via head_in fallback.
        rh = ReprHealthCollector(reloaded, max_blind=16, max_shop=16)
        try:
            with torch.no_grad():
                o_rh = reloaded(g, groups, cats, pad, physics_summary=phys, privileged=None)
            phases = np.asarray([1, 1, 1, 1, 3, 3, 3, 3], dtype=np.int64)
            rh.record_batch(o_rh, pad, phases)
            summary = rh.finalize()
        finally:
            rh.close()
        self.assertIsNotNone(summary.get("policy_head_in_e90"))
        self.assertIsNotNone(summary.get("value_head_in_e90"))


if __name__ == "__main__":
    unittest.main()
