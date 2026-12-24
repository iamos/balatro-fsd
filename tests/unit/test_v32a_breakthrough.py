"""Unit tests for v32a breakthrough components (HL-Gauss, KL kickstart, shop entropy floor)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

try:
    import torch

    HAS_TORCH_STACK = True
except ModuleNotFoundError:  # pragma: no cover - lightweight .venv without torch
    HAS_TORCH_STACK = False

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(HAS_TORCH_STACK, "requires torch")
class TestV32ABreakthrough(unittest.TestCase):
    def test_hl_gauss_target_normalization_and_expectation(self) -> None:
        from balatro_fsd.training.policy_math import (
            hl_gauss_bin_edges_and_centers,
            hl_gauss_cross_entropy_loss,
            hl_gauss_target_probs,
        )

        edges, centers = hl_gauss_bin_edges_and_centers(num_bins=51, vmin=0.0, vmax=1.0)
        self.assertEqual(tuple(edges.shape), (52,))
        self.assertEqual(tuple(centers.shape), (51,))

        targets = torch.tensor([0.0, 0.12, 0.5, 0.87, 1.0, -0.2, 1.4], dtype=torch.float32)
        probs = hl_gauss_target_probs(targets, num_bins=51, vmin=0.0, vmax=1.0, sigma_ratio=0.75)
        self.assertEqual(tuple(probs.shape), (7, 51))
        self.assertTrue(torch.all(torch.isfinite(probs)))
        self.assertTrue(torch.all(probs >= 0.0))
        row_sums = probs.sum(dim=-1)
        self.assertLess(float((row_sums - 1.0).abs().max().item()), 1e-6)

        # Interior targets reconstruct expectation accurately (boundary targets clip slightly inward).
        exp_val = (probs * centers.unsqueeze(0)).sum(dim=-1)
        interior_err = (exp_val[1:4] - targets[1:4]).abs().max().item()
        self.assertLess(float(interior_err), 1e-3)

        logits = torch.zeros((7, 51), dtype=torch.float32, requires_grad=True)
        loss = hl_gauss_cross_entropy_loss(logits, targets, num_bins=51, vmin=0.0, vmax=1.0, sigma_ratio=0.75)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))

    def test_hl_gauss_model_forward_and_legacy_state_dict_invariant(self) -> None:
        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            GLOBAL_TOKEN_DIM_V9,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        common = dict(
            d_model=256,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            global_token_dim=GLOBAL_TOKEN_DIM_V9,
        )
        # Legacy scalar model must keep exact state_dict key counts (165 / 166).
        legacy_0 = BalatroEntityTokenTransformer(**common, play_score_prior_init=0.0)
        self.assertEqual(len(legacy_0.state_dict()), 165)
        legacy_10 = BalatroEntityTokenTransformer(**common, play_score_prior_init=10.0)
        self.assertEqual(len(legacy_10.state_dict()), 166)

        # HL-Gauss 51-bin model outputs value in [0, 1] and value_logits (B, 51),
        # with `_hl_bin_centers` kept non-persistent.
        hl_model = BalatroEntityTokenTransformer(
            **common,
            critic_mode="hl_gauss",
            critic_num_bins=51,
            critic_vmin=0.0,
            critic_vmax=1.0,
            critic_sigma_ratio=0.75,
        )
        self.assertNotIn("_hl_bin_centers", hl_model.state_dict())
        self.assertEqual(hl_model.value_head.out_features, 51)

        bsz = 4
        g = torch.zeros((bsz, GLOBAL_TOKEN_DIM_V9), dtype=torch.float32)
        g[:, 3] = 1.0  # Shop phase
        groups = [
            torch.zeros((bsz, GROUP_MAX_SLOTS[k], GROUP_DIMS_V8[k]), dtype=torch.float32)
            for k in TOKEN_GROUPS
        ]
        cats = torch.zeros((bsz, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=torch.long)
        pad = torch.zeros((bsz, TOKEN_SEQ_LEN), dtype=torch.uint8)
        out = hl_model(g, groups, cats, pad, compute_pointer_entity=False)
        self.assertEqual(tuple(out["value_logits"].shape), (bsz, 51))
        self.assertEqual(tuple(out["value"].shape), (bsz,))
        self.assertTrue(torch.all(out["value"] >= 0.0))
        self.assertTrue(torch.all(out["value"] <= 1.0))

        # Round-trip kwargs via model_kwargs_from_config.
        cfg = {
            **common,
            "critic_mode": "hl_gauss",
            "critic_num_bins": 51,
            "critic_vmin": 0.0,
            "critic_vmax": 1.0,
            "critic_sigma_ratio": 0.75,
        }
        kw = model_kwargs_from_config(cfg)
        self.assertEqual(kw["critic_mode"], "hl_gauss")
        self.assertEqual(kw["critic_num_bins"], 51)
        self.assertEqual(model_kwargs_from_config(common)["critic_mode"], "scalar")

        # Compatible with eval_shop_search._public_values (returns scalar expectation).
        spec = importlib.util.spec_from_file_location(
            "eval_shop_search_hl_test", ROOT / "scripts" / "eval_shop_search.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        vals = mod._public_values(hl_model, out, "value_head")
        self.assertEqual(vals.shape, (bsz,))
        self.assertTrue((vals >= 0.0).all() and (vals <= 1.0).all())

    def test_kl_kickstart_beta_decay_and_zero_floor(self) -> None:
        from balatro_fsd.training.policy_math import kl_kickstart_beta

        self.assertAlmostEqual(
            kl_kickstart_beta(0, beta0=0.15, kickstart_steps=25_000_000), 0.15, places=8
        )
        self.assertAlmostEqual(
            kl_kickstart_beta(12_500_000, beta0=0.15, kickstart_steps=25_000_000), 0.075, places=8
        )
        self.assertEqual(
            kl_kickstart_beta(25_000_000, beta0=0.15, kickstart_steps=25_000_000), 0.0
        )
        self.assertEqual(
            kl_kickstart_beta(40_000_000, beta0=0.15, kickstart_steps=25_000_000), 0.0
        )
        self.assertEqual(kl_kickstart_beta(0, beta0=0.15, kickstart_steps=0), 0.0)

    def test_adaptive_shop_entropy_floor_and_mask(self) -> None:
        from balatro_fsd.training.policy_math import update_adaptive_shop_ent_mult

        # When shop entropy is below target, multiplier rises (clamped by max_mult).
        m_up = update_adaptive_shop_ent_mult(
            1.0, 0.25, target_entropy=0.50, base_mult=1.0, max_mult=6.0, ent_lr=0.5
        )
        self.assertGreater(m_up, 1.0)
        self.assertLessEqual(m_up, 6.0)

        # When shop entropy exceeds target, multiplier decays back down but never below base_mult.
        m_dn = update_adaptive_shop_ent_mult(
            m_up, 1.20, target_entropy=0.50, base_mult=1.0, max_mult=6.0, ent_lr=0.5
        )
        self.assertLess(m_dn, m_up)
        self.assertGreaterEqual(m_dn, 1.0)

        m_floor = update_adaptive_shop_ent_mult(
            1.0, 2.0, target_entropy=0.50, base_mult=1.0, max_mult=6.0, ent_lr=1.0
        )
        self.assertEqual(m_floor, 1.0)

        # Exact upper clamp.
        m_cap = update_adaptive_shop_ent_mult(
            5.5, 0.0, target_entropy=0.50, base_mult=1.0, max_mult=6.0, ent_lr=2.0
        )
        self.assertEqual(m_cap, 6.0)

        # Shop phase mask corresponds strictly to global[:, 3] > 0.5 (index 3 = shop).
        g = torch.zeros((4, 6), dtype=torch.float32)
        g[0, 1] = 1.0  # selecting_hand
        g[1, 3] = 1.0  # shop
        g[2, 4] = 1.0  # pack_opening
        g[3, 3] = 1.0  # shop
        shop_mask = g[:, 3] > 0.5
        self.assertEqual(shop_mask.tolist(), [False, True, False, True])


if __name__ == "__main__":
    unittest.main()
