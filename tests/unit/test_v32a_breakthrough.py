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

    def test_masked_row_teacher_kl_edge_cases(self) -> None:
        from balatro_fsd.training.policy_math import masked_row_teacher_kl

        # Empty batch returns empty float32 tensor without error.
        empty_s = torch.zeros((0, 8), dtype=torch.float32)
        empty_t = torch.zeros((0, 8), dtype=torch.float16)
        empty_m = torch.zeros((0, 8), dtype=torch.bool)
        empty_kl = masked_row_teacher_kl(empty_s, empty_t, empty_m)
        self.assertEqual(tuple(empty_kl.shape), (0,))
        self.assertEqual(empty_kl.dtype, torch.float32)

        # Mix of valid rows, single-valid row, and all-False mask row (no 0/0 NaN).
        valid_mask = torch.tensor(
            [
                [True, True, True, False],
                [True, False, False, False],
                [False, False, False, False],
            ],
            dtype=torch.bool,
        )
        t_logits = torch.tensor(
            [
                [1.5, -0.5, 0.2, 100.0],
                [2.0, -5.0, -5.0, -5.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        t_lp = torch.nn.functional.log_softmax(
            t_logits.masked_fill(~valid_mask, -1e9), dim=-1
        )
        t_lp = torch.where(valid_mask, t_lp, torch.full_like(t_lp, -10000.0)).to(
            torch.float16
        )
        s_logits = torch.tensor(
            [
                [0.3, 0.9, -0.4, -100.0],
                [-1.0, 3.0, 3.0, 3.0],
                [1.0, 2.0, 3.0, 4.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        kl = masked_row_teacher_kl(s_logits, t_lp, valid_mask, temperature=1.0)
        self.assertTrue(torch.all(torch.isfinite(kl)))
        # Row 0: exact KL(p_t || p_s) over first 3 entries.
        p_t0 = torch.softmax(t_logits[0, :3], dim=-1)
        log_pt0 = torch.log_softmax(t_logits[0, :3], dim=-1)
        log_ps0 = torch.log_softmax(s_logits.detach()[0, :3], dim=-1)
        exp_kl0 = (p_t0 * (log_pt0 - log_ps0)).sum()
        self.assertAlmostEqual(float(kl[0].item()), float(exp_kl0.item()), places=3)
        # Row 1 (single valid action) and Row 2 (all-False mask) must be 0.0.
        self.assertAlmostEqual(float(kl[1].item()), 0.0, places=6)
        self.assertEqual(float(kl[2].item()), 0.0)

        kl.sum().backward()
        assert s_logits.grad is not None
        self.assertTrue(torch.all(torch.isfinite(s_logits.grad)))
        self.assertTrue(torch.all(s_logits.grad[2] == 0.0))

    def test_full_head_teacher_kl_fill_update_and_beta_zero_skip(self) -> None:
        import argparse
        import numpy as np

        from balatro_fsd.training.ppo_trainer import ppo_update
        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            fill_anchor_logits,
        )
        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM_V9,
            OBS_VERSION_V9,
            TOKEN_GROUPS,
        )
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
        )

        torch.manual_seed(7)
        common = dict(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            obs_version=OBS_VERSION_V9,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            global_token_dim=GLOBAL_TOKEN_DIM_V9,
            critic_mode="hl_gauss",
            critic_num_bins=51,
            critic_vmin=0.0,
            critic_vmax=1.0,
            critic_sigma_ratio=0.75,
        )
        anchor = BalatroEntityTokenTransformer(**common)
        student = BalatroEntityTokenTransformer(**common, play_score_prior_init=10.0)
        # Ensure anchor and student differ so KL gradients are strictly non-zero.
        with torch.no_grad():
            for p in anchor.parameters():
                p.add_(0.05 * torch.randn_like(p))
        anchor.eval()

        n = 5
        buf = TokenRolloutBuffer(
            capacity=n,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version=OBS_VERSION_V9,
        )
        buf.size = n
        rng = np.random.default_rng(11)
        buf.global_feats[:] = rng.normal(0.0, 0.2, size=(n, GLOBAL_TOKEN_DIM_V9)).astype(
            np.float32
        )
        buf.global_feats[:, :6] = 0.0
        buf.global_feats[0, 1] = 1.0  # play
        buf.global_feats[1, 1] = 1.0  # discard
        buf.global_feats[2, 3] = 1.0  # shop pointer entity
        buf.global_feats[3, 0] = 1.0  # macro-only
        buf.global_feats[4, 3] = 1.0  # pointer edge case (all-False entity mask)
        for name in TOKEN_GROUPS:
            buf.groups[name][:] = rng.normal(
                0.0, 0.2, size=buf.groups[name].shape
            ).astype(np.float32)
        buf.pad_mask[:, :8] = False
        buf.pad_mask[:, 8:] = True
        buf.action_type_mask[:, :] = False
        buf.action_type_mask[0, 3] = True
        buf.action_type_mask[0, 4] = True
        buf.action_type_mask[1, 3] = True
        buf.action_type_mask[1, 4] = True
        buf.action_type_mask[2, 5] = True
        buf.action_type_mask[2, 10] = True
        buf.action_type_mask[3, 0] = True
        buf.action_type_mask[3, 1] = True
        buf.action_type_mask[4, 5] = True
        buf.action_type_mask[4, 10] = True
        buf.actions[:] = np.array([3, 4, 5, 0, 5], dtype=np.int64)
        buf.entity_mask[:] = False
        buf.entity_mask[2, 5, 0:4] = True  # valid pointer slots
        # Row 4 intentionally keeps all-False entity_mask for action 5.
        buf.pointer_entity_slots[:] = np.array([0, 0, 1, 0, 0], dtype=np.int64)
        buf.subset_counts[:] = np.array([4, 3, 0, 0, 0], dtype=np.int16)
        buf.subset_masks[0, :4] = np.array([1, 3, 7, 15], dtype=np.uint16)
        buf.subset_masks[1, :3] = np.array([1, 2, 6], dtype=np.uint16)
        buf.subset_feats[:] = rng.normal(0.0, 0.3, size=buf.subset_feats.shape).astype(
            np.float16
        )
        buf.subset_chosen[:] = np.array([1, 2, 0, 0, 0], dtype=np.int16)

        # Verify fp16 fill_anchor_logits has no NaN/Inf.
        fill_anchor_logits(anchor, buf, device=torch.device("cpu"), batch_size=3)
        self.assertTrue(buf.teacher_has_subset_kl)
        self.assertTrue(buf.teacher_has_pointer_entity_kl)
        assert buf.teacher_subset_log_probs is not None
        assert buf.teacher_pointer_entity_log_probs is not None
        self.assertEqual(buf.teacher_subset_log_probs.dtype, np.float16)
        self.assertEqual(buf.teacher_pointer_entity_log_probs.dtype, np.float16)
        self.assertEqual(
            buf.teacher_pointer_entity_log_probs.shape, (n, POINTER_ENTITY_SEQ_LEN)
        )
        self.assertTrue(np.isfinite(buf.teacher_subset_log_probs).all())
        self.assertTrue(np.isfinite(buf.teacher_pointer_entity_log_probs).all())
        self.assertEqual(buf.teacher_type_log_probs.shape, (n, POINTER_NUM_ACTION_TYPES))

        args = argparse.Namespace(
            minibatch_size=n,
            microbatch_size=n,
            n_epochs=1,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            subset_ent_coef=0.0,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            shop_kl_mult=1.0,
            phase_kl_mode="sample",
            kl_temp=1.0,
            max_grad_norm=10.0,
            target_kl=10.0,
            enable_subset_scorer=True,
            freeze_macro_trunk=False,
            value_clip=0.0,
        )
        returns = np.zeros(n, dtype=np.float32)
        advantages = np.zeros(n, dtype=np.float32)

        # With zero advantages, zero entropy, and zero vf_coef, ONLY Full-Head KL
        # drives gradients into play_scorer, disc_scorer, and pointer_entity_query.
        args_kl = argparse.Namespace(**vars(args))
        args_kl.vf_coef = 0.0
        opt = torch.optim.SGD(student.parameters(), lr=1e-2)
        play_w_before = student.play_scorer.out.weight.detach().clone()
        disc_w_before = student.disc_scorer.out.weight.detach().clone()
        ptr_w_before = student.pointer_entity_query.weight.detach().clone()
        stats_kl = ppo_update(
            model=student,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=advantages,
            beta=0.05,
            args=args_kl,
            device=torch.device("cpu"),
        )
        self.assertTrue(np.isfinite(stats_kl["teacher_kl_t1"]))
        self.assertGreater(float(stats_kl["teacher_kl_t1"]), 0.0)
        self.assertGreater(
            float((student.play_scorer.out.weight - play_w_before).abs().max()),
            0.0,
        )
        self.assertGreater(
            float((student.disc_scorer.out.weight - disc_w_before).abs().max()),
            0.0,
        )
        self.assertGreater(
            float((student.pointer_entity_query.weight - ptr_w_before).abs().max()),
            0.0,
        )

        # With beta=0.0 and flags disabled, active_subset_batch omits teacher keys
        # and ppo_update runs cleanly with zero subset/pointer KL updates.
        buf.teacher_has_subset_kl = False
        buf.teacher_has_pointer_entity_kl = False
        sub_b = buf.active_subset_batch(
            np.arange(n, dtype=np.int64),
            device=torch.device("cpu"),
            include_teacher_subset=True,
        )
        self.assertNotIn("play_teacher_lp_act", sub_b)
        self.assertNotIn("disc_teacher_lp_act", sub_b)

        play_w_z = student.play_scorer.out.weight.detach().clone()
        disc_w_z = student.disc_scorer.out.weight.detach().clone()
        ptr_w_z = student.pointer_entity_query.weight.detach().clone()
        stats_z = ppo_update(
            model=student,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=advantages,
            beta=0.0,
            args=args_kl,
            device=torch.device("cpu"),
        )
        self.assertTrue(np.isfinite(stats_z["policy_loss"]))
        self.assertEqual(
            float((student.play_scorer.out.weight - play_w_z).abs().max()), 0.0
        )
        self.assertEqual(
            float((student.disc_scorer.out.weight - disc_w_z).abs().max()), 0.0
        )
        self.assertEqual(
            float((student.pointer_entity_query.weight - ptr_w_z).abs().max()), 0.0
        )


if __name__ == "__main__":
    unittest.main()
