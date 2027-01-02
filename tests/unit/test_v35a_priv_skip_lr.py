"""Unit tests for v35a: 10x physics-skip LR group and dual-head asymmetric privileged critic."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F

    from balatro_fsd.training.checkpoint import (
        CRITIC_PARAM_PREFIXES,
        load_token_checkpoint,
        save_token_checkpoint,
    )
    from balatro_fsd.training.ppo_trainer import (
        CRITIC_HEAD_PREFIXES,
        build_ppo_optimizer,
    )
    from balatro_fsd.training.token_model import (
        PHYSICS_SKIP_PARAM_PREFIXES,
        PHYSICS_SUMMARY_DIM,
        PRIV_DIM,
        BalatroEntityTokenTransformer,
        compute_skip_l2_ratios,
        model_uses_privileged_inputs,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V34_CKPT = REPO_ROOT / "artifacts" / "entity_token_v34_seg6.pt"


def _make_dummy_inputs(
    model: BalatroEntityTokenTransformer, batch_size: int = 8, *, seed: int = 123
) -> tuple[
    torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    g_gen = torch.Generator().manual_seed(seed)
    g = torch.randn(batch_size, model.global_token_dim, generator=g_gen)
    g[:, :6] = 0.0
    g[: batch_size // 2, 1] = 1.0  # combat
    g[batch_size // 2 :, 3] = 1.0  # shop
    groups = [
        torch.randn(
            batch_size,
            model.group_max_slots[name],
            model.group_dims[name],
            generator=g_gen,
        )
        for name in model.token_groups
    ]
    seq_len = 1 + sum(model.group_max_slots[name] for name in model.token_groups)
    cats = torch.zeros(batch_size, seq_len - 1, len(model.cat_fields), dtype=torch.long)
    pad = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    phys = torch.randn(batch_size, PHYSICS_SUMMARY_DIM, generator=g_gen)
    priv = torch.randn(batch_size, PRIV_DIM, generator=g_gen)
    return g, groups, cats, pad, phys, priv


@unittest.skipIf(torch is None, "torch is required for v35a tests")
class TestV35aSkipLrAndDualPrivilegedCritic(unittest.TestCase):
    def test_v34_warmstart_zero_ulp_and_public_state_only(self) -> None:
        if not V34_CKPT.exists():
            self.skipTest(f"missing checkpoint {V34_CKPT}")
        m_v34, _cfg0, _, _, _, _ = load_token_checkpoint(V34_CKPT, device="cpu", use_ema=True)
        m_v35, cfg1, _, _, _, _ = load_token_checkpoint(
            V34_CKPT,
            device="cpu",
            use_ema=True,
            separate_physics_skip_heads=True,
            use_dual_privileged_critic=True,
        )
        self.assertTrue(model_uses_privileged_inputs(m_v35))
        self.assertFalse(model_uses_privileged_inputs(m_v34))
        self.assertTrue(cfg1["separate_physics_skip_heads"])
        self.assertTrue(cfg1["use_dual_privileged_critic"])

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m_v34, batch_size=8, seed=7)
        with torch.no_grad():
            o34 = m_v34(g, groups, cats, pad, physics_summary=phys)
            o35_pub = m_v35(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o35_priv = m_v35(g, groups, cats, pad, physics_summary=phys, privileged=priv)

        for key in ("features", "policy_logits", "value", "value_logits"):
            diff_pub = float((o34[key] - o35_pub[key]).abs().max().item())
            diff_priv = float((o34[key] - o35_priv[key]).abs().max().item())
            self.assertEqual(diff_pub, 0.0, f"public {key} max_abs_diff={diff_pub}")
            self.assertEqual(diff_priv, 0.0, f"priv {key} max_abs_diff={diff_priv}")
        self.assertEqual(float((o34["value"] - o35_priv["value_pub"]).abs().max().item()), 0.0)
        self.assertEqual(
            float((o34["value_logits"] - o35_priv["value_logits_pub"]).abs().max().item()),
            0.0,
        )

        # Skip L2 ratios match bit-exact between merged [out,576] and separated skip layers.
        r34 = compute_skip_l2_ratios(m_v34)
        r35 = compute_skip_l2_ratios(m_v35)
        self.assertEqual(r34, r35)
        self.assertEqual(set(r35.keys()), {"pol_combat", "pol_shop", "val_combat", "val_shop"})

        # Perturb privileged heads non-uniformly across HL-Gauss bins: eval (privileged=None)
        # must remain 0-ULP identical while value_priv diverges clearly.
        with torch.no_grad():
            p_gen = torch.Generator().manual_seed(99)
            m_v35.value_head_priv_combat.weight.add_(
                torch.randn(m_v35.value_head_priv_combat.weight.shape, generator=p_gen) * 0.5
            )
            m_v35.value_head_priv_shop.weight.add_(
                torch.randn(m_v35.value_head_priv_shop.weight.shape, generator=p_gen) * 0.5
            )
            m_v35.value_priv_extra_combat.weight.copy_(
                torch.randn(m_v35.value_priv_extra_combat.weight.shape, generator=p_gen) * 0.5
            )
            m_v35.value_priv_extra_shop.weight.copy_(
                torch.randn(m_v35.value_priv_extra_shop.weight.shape, generator=p_gen) * 0.5
            )
            o35_pub_after = m_v35(g, groups, cats, pad, physics_summary=phys, privileged=None)
            o35_priv_after = m_v35(g, groups, cats, pad, physics_summary=phys, privileged=priv)

        for key in ("policy_logits", "value", "value_logits"):
            self.assertEqual(
                float((o35_pub[key] - o35_pub_after[key]).abs().max().item()),
                0.0,
            )
        self.assertGreater(
            float((o35_priv_after["value_priv"] - o35_priv_after["value_pub"]).abs().max().item()),
            0.01,
        )

    def test_no_privileged_gradient_leaks_to_encoder_or_policy(self) -> None:
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            obs_version="v9_all_deck",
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
            use_dual_privileged_critic=True,
        )
        g, groups, cats, pad, phys, priv = _make_dummy_inputs(model, batch_size=6, seed=9)
        out = model(g, groups, cats, pad, physics_summary=phys, privileged=priv)
        target = torch.zeros_like(out["value_logits_priv"])
        target[:, 5] = 1.0
        vf_priv = (
            -(target * F.log_softmax(out["value_logits_priv"].float(), dim=-1)).sum(dim=-1).mean()
        )
        model.zero_grad()
        vf_priv.backward()

        # Privileged extra heads must get non-zero gradients.
        self.assertGreater(float(model.value_priv_extra_combat.weight.grad.abs().max().item()), 0.0)
        self.assertGreater(float(model.value_priv_extra_shop.weight.grad.abs().max().item()), 0.0)
        # Shared trunk, policy, and public value heads must receive zero gradient from vf_priv.
        for name, param in model.named_parameters():
            if not name.startswith(
                (
                    "value_head_priv_",
                    "value_priv_skip_",
                    "value_priv_extra_",
                )
            ):
                self.assertIsNone(param.grad, f"unexpected grad leak into {name}")

        # Verify critic prefix registry includes all new critic parameters.
        for name, _p in model.named_parameters():
            if "value_head_priv_" in name or "value_priv_" in name or "value_skip_" in name:
                self.assertTrue(name.startswith(CRITIC_PARAM_PREFIXES), name)
                self.assertTrue(name.startswith(CRITIC_HEAD_PREFIXES), name)

    def test_skip_10x_lr_group_and_checkpoint_roundtrip(self) -> None:
        def _build():
            return BalatroEntityTokenTransformer(
                d_model=64,
                nhead=2,
                num_layers=1,
                dim_feedforward=128,
                obs_version="v9_all_deck",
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
                use_dual_privileged_critic=True,
            )

        m1 = _build()
        m10 = _build()
        m10.load_state_dict(m1.state_dict())

        opt1 = build_ppo_optimizer(
            m1, lr=1.5e-5, device=torch.device("cpu"), skip_lr_mult=1.0, skip_weight_decay=None
        )
        opt10 = build_ppo_optimizer(
            m10, lr=1.5e-5, device=torch.device("cpu"), skip_lr_mult=10.0, skip_weight_decay=0.0
        )
        self.assertEqual(len(opt1.param_groups), 1)
        self.assertEqual(len(opt10.param_groups), 2)
        self.assertAlmostEqual(opt10.param_groups[1]["lr"], 1.5e-4, places=10)
        self.assertEqual(opt10.param_groups[1]["weight_decay"], 0.0)
        self.assertEqual(opt10.param_groups[1]["lr_mult"], 10.0)
        skip_names = [
            n for n, _ in m10.named_parameters() if n.startswith(PHYSICS_SKIP_PARAM_PREFIXES)
        ]
        self.assertEqual(len(opt10.param_groups[1]["params"]), len(skip_names))

        g, groups, cats, pad, phys, priv = _make_dummy_inputs(m1, batch_size=6, seed=21)
        for m, opt in ((m1, opt1), (m10, opt10)):
            for _ in range(3):
                out = m(g, groups, cats, pad, physics_summary=phys, privileged=priv)
                loss = out["policy_logits"].pow(2).mean() + out["value_logits_pub"].pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        r1 = compute_skip_l2_ratios(m1)
        r10 = compute_skip_l2_ratios(m10)
        for k in ("pol_combat", "pol_shop", "val_combat", "val_shop"):
            self.assertGreater(r10[k], r1[k], f"{k}: {r10[k]} <= {r1[k]}")

        # Roundtrip checkpoint save/load preserves exact outputs.
        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 128,
            "obs_version": "v9_all_deck",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "critic_mode": "hl_gauss",
            "critic_num_bins": 11,
            "use_post_readout_queries": True,
            "num_readout_queries": 2,
            "readout_fuse_mode": "concat",
            "use_split_phase_heads": True,
            "use_physics_skip": True,
            "physics_skip_dim": PHYSICS_SUMMARY_DIM,
            "separate_physics_skip_heads": True,
            "use_dual_privileged_critic": True,
            "priv_dim": PRIV_DIM,
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v35a.pt"
            save_token_checkpoint(p, m10, cfg, {}, {})
            m_rt, cfg_rt, _, _, _, _ = load_token_checkpoint(p, device="cpu")
            self.assertTrue(cfg_rt["separate_physics_skip_heads"])
            self.assertTrue(cfg_rt["use_dual_privileged_critic"])
            m10.eval()
            with torch.no_grad():
                a = m10(g, groups, cats, pad, physics_summary=phys, privileged=priv)
                b = m_rt(g, groups, cats, pad, physics_summary=phys, privileged=priv)
            self.assertEqual(
                float((a["policy_logits"] - b["policy_logits"]).abs().max().item()), 0.0
            )
            self.assertEqual(float((a["value_pub"] - b["value_pub"]).abs().max().item()), 0.0)
            self.assertEqual(float((a["value_priv"] - b["value_priv"]).abs().max().item()), 0.0)

    def test_steering_report_renders_skip_l2_and_dual_ev(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "run_v32a_converge", REPO_ROOT / "scripts" / "run_v32a_converge.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        progress = {
            "status": "running",
            "updated": "2026-12-26 00:00:00",
            "convergence": {
                "best_segment": 1,
                "best_gold_win_pct": 29.2,
                "best_gold_mean_ante": 5.15,
                "no_improve_streak": 0,
                "stop_patience": 4,
                "lr": 1.5e-5,
                "lr_decay_count": 0,
            },
            "segments": {
                "seg1": {
                    "segment": 1,
                    "white_win_pct": 90.0,
                    "white_mean_ante": 8.1,
                    "gold_win_pct": 29.2,
                    "gold_mean_ante": 5.15,
                    "promoted_to_best": True,
                    "deaths": {},
                    "speed": {},
                    "flags": [],
                    "health": {
                        "layer_e90": [20, 24, 22, 10],
                        "query_readout_e90": 24,
                        "module_update_ratios": {"encoder": 5e-4},
                        "skip_l2_ratios": {
                            "pol_combat": 0.1234,
                            "pol_shop": 0.0987,
                            "val_combat": 0.2100,
                            "val_shop": 0.1500,
                        },
                        "pre_ev_blind_priv": 0.955,
                        "pre_ev_shop_priv": 0.948,
                        "pre_ev_blind_pub": 0.935,
                        "pre_ev_shop_pub": 0.922,
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "report.txt"
            mod.write_steering_report_txt(out_p, progress)
            txt = out_p.read_text(encoding="utf-8")
        self.assertIn(
            "skip_l2=[pol_combat=0.1234 pol_shop=0.0987 val_combat=0.2100 val_shop=0.1500]", txt
        )
        self.assertIn("ev_priv=[B=0.955 S=0.948] ev_pub=[B=0.935 S=0.922]", txt)


if __name__ == "__main__":
    unittest.main()
