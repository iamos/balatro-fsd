"""CPU-only regression tests for Wave 2 math and library audit fixes."""

from __future__ import annotations

import unittest

import torch

from balatro_fsd.diagnostics.repr_health import svd_effective_rank
from balatro_fsd.training.policy_math import (
    POINTER_ENTITY_ACTION_TYPES,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    hl_gauss_bin_edges_and_centers,
    hl_gauss_target_probs,
    masked_distribution,
    masked_entropy,
    masked_teacher_kl,
    masked_type_teacher_kl,
    pointer_entity_log_prob_and_entropy,
)
from balatro_fsd.training.ppo_trainer import (
    _adamw_fused_enabled,
    _safe_approx_kl_and_ratio_m1,
)
from balatro_fsd.training.token_model import (
    POINTER_ACT_USE_CONSUMABLE,
    POINTER_NUM_CARD_ENTITIES,
    BalatroEntityTokenTransformer,
)


class TestMathLibAuditFixes(unittest.TestCase):
    def test_all_false_mask_returns_exact_zeros_and_zero_grad(self) -> None:
        mask = torch.tensor(
            [
                [True, False, True, False],
                [False, False, False, False],
            ],
            dtype=torch.bool,
        )
        logits = torch.tensor(
            [
                [1.0, float("nan"), -0.5, float("inf")],
                [float("nan"), float("inf"), float("-inf"), 2.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        teacher = torch.tensor(
            [
                [0.2, float("nan"), 0.8, 0.0],
                [float("nan"), 1.0, 2.0, float("inf")],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )

        logp, probs = masked_distribution(logits, mask)
        assert probs is not None
        self.assertTrue(torch.equal(logp[1], torch.zeros(4)))
        self.assertTrue(torch.equal(probs[1], torch.zeros(4)))
        self.assertTrue(bool(torch.isfinite(logp).all()))
        self.assertTrue(bool(torch.isfinite(probs).all()))
        (logp.sum() + probs.sum()).backward()
        assert logits.grad is not None
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertTrue(torch.equal(logits.grad[1], torch.zeros(4)))

        logits2 = logits.detach().clone().requires_grad_(True)
        ent = masked_entropy(logits2, mask)
        self.assertEqual(float(ent[1].item()), 0.0)
        self.assertTrue(bool(torch.isfinite(ent).all()))
        ent.sum().backward()
        assert logits2.grad is not None
        self.assertTrue(bool(torch.isfinite(logits2.grad).all()))
        self.assertTrue(torch.equal(logits2.grad[1], torch.zeros(4)))

        logits3 = logits.detach().clone().requires_grad_(True)
        teacher3 = teacher.detach().clone().requires_grad_(True)
        kl = masked_teacher_kl(logits3, teacher3, mask)
        self.assertEqual(float(kl[1].item()), 0.0)
        self.assertTrue(bool(torch.isfinite(kl).all()))
        kl.sum().backward()
        assert logits3.grad is not None and teacher3.grad is not None
        self.assertTrue(bool(torch.isfinite(logits3.grad).all()))
        self.assertTrue(bool(torch.isfinite(teacher3.grad).all()))
        self.assertTrue(torch.equal(logits3.grad[1], torch.zeros(4)))
        self.assertTrue(torch.equal(teacher3.grad[1], torch.zeros(4)))

        t_mask = torch.zeros((2, POINTER_NUM_ACTION_TYPES), dtype=torch.bool)
        t_mask[0, 0] = True
        t_mask[0, 3] = True
        s_type = torch.zeros(
            (2, POINTER_NUM_ACTION_TYPES), dtype=torch.float32, requires_grad=True
        )
        t_type = torch.full(
            (2, POINTER_NUM_ACTION_TYPES), float("nan"), dtype=torch.float32
        )
        t_type.detach()[0, 0] = -0.3
        t_type.detach()[0, 3] = -1.2
        kl_type = masked_type_teacher_kl(s_type, t_type, t_mask)
        self.assertEqual(float(kl_type[1].item()), 0.0)
        self.assertTrue(bool(torch.isfinite(kl_type).all()))
        kl_type.sum().backward()
        assert s_type.grad is not None
        self.assertTrue(bool(torch.isfinite(s_type.grad).all()))
        self.assertTrue(torch.equal(s_type.grad[1], torch.zeros(POINTER_NUM_ACTION_TYPES)))

    def test_pointer_entity_non_active_idx_nan_guard(self) -> None:
        entity_type = POINTER_ENTITY_ACTION_TYPES[0]
        # Row 0: active entity with valid mask
        # Row 1: inactive action type with NaN logits
        # Row 2: entity action type with all-False entity mask and NaN logits
        logits = torch.zeros(
            (3, POINTER_ENTITY_SEQ_LEN), dtype=torch.float32, requires_grad=True
        )
        with torch.no_grad():
            logits[0, 1] = 0.5
            logits[0, 2] = -0.5
            logits[1].fill_(float("nan"))
            logits[2].fill_(float("nan"))
        em = torch.zeros((3, POINTER_ENTITY_SEQ_LEN), dtype=torch.bool)
        em[0, 1] = True
        em[0, 2] = True
        em[1, 0] = True
        action_types = torch.tensor([entity_type, 0, entity_type], dtype=torch.long)
        slots = torch.tensor([1, 0, 0], dtype=torch.long)

        lp, ent, use_entity = pointer_entity_log_prob_and_entropy(
            logits, em, action_types, slots, active_idx=None
        )
        self.assertEqual(use_entity.tolist(), [True, False, True])
        self.assertTrue(bool(torch.isfinite(lp).all()))
        self.assertTrue(bool(torch.isfinite(ent).all()))
        self.assertEqual(float(lp[1].item()), 0.0)
        self.assertEqual(float(ent[1].item()), 0.0)
        self.assertEqual(float(lp[2].item()), 0.0)
        self.assertEqual(float(ent[2].item()), 0.0)

        (lp.sum() + ent.sum()).backward()
        assert logits.grad is not None
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertTrue(torch.equal(logits.grad[1], torch.zeros(POINTER_ENTITY_SEQ_LEN)))
        self.assertTrue(torch.equal(logits.grad[2], torch.zeros(POINTER_ENTITY_SEQ_LEN)))

    def test_pointer_card_log_prob_inactive_steps_finite(self) -> None:
        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            d_model=32,
            nhead=1,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
        )
        bsz = 2
        seq_len = 49
        encoded = torch.randn((bsz, seq_len, 32), dtype=torch.float32)
        pad_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        chosen_action_type = torch.tensor(
            [POINTER_ACT_USE_CONSUMABLE, 0], dtype=torch.long
        )
        chosen_entity_slot = torch.tensor([27, 0], dtype=torch.long)
        card_active = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long)
        card_min = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long)
        card_max = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long)
        card_allowed = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long)
        card_forced = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long)
        # Row 0: active card targeting with max_k=2, selecting only 1 card (remaining steps inactive).
        card_active[0, 0] = 1
        card_min[0, 0] = 1
        card_max[0, 0] = 2
        card_allowed[0, 0] = 0b111
        target_hand_mask = torch.tensor([0b001, 0], dtype=torch.long)

        # Inject NaN into inactive row encoded features to ensure zero NaN leakage.
        encoded[1].fill_(float("nan"))
        encoded.requires_grad_(True)
        hand_out = encoded[:, 1:17, :]
        out_lp, out_ent = model._pointer_card_target_terms(
            encoded,
            hand_out,
            pad_mask,
            chosen_action_type,
            chosen_entity_slot,
            target_hand_mask,
            card_active,
            card_min,
            card_max,
            card_allowed,
            card_forced,
        )
        self.assertTrue(bool(torch.isfinite(out_lp).all()))
        self.assertTrue(bool(torch.isfinite(out_ent).all()))
        self.assertEqual(float(out_lp[1].item()), 0.0)
        self.assertEqual(float(out_ent[1].item()), 0.0)
        (out_lp.sum() + out_ent.sum()).backward()
        assert encoded.grad is not None
        self.assertTrue(bool(torch.isfinite(encoded.grad[0]).all()))

    def test_hl_gauss_target_probs_rejects_non_finite(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                hl_gauss_target_probs(torch.tensor([0.2, bad], dtype=torch.float32))

        ys = torch.tensor([-0.05, 0.25, 0.75], dtype=torch.float32)
        probs = hl_gauss_target_probs(ys, num_bins=51, vmin=-0.1, vmax=1.0)
        _, centers = hl_gauss_bin_edges_and_centers(num_bins=51, vmin=-0.1, vmax=1.0)
        means = (probs * centers).sum(dim=-1)
        self.assertLess(float((means - ys).abs().max().item()), 1e-4)

    def test_svd_effective_rank_constant_large_matrix(self) -> None:
        const = torch.full((32, 64), 1000.0, dtype=torch.float32)
        stats = svd_effective_rank(const)
        self.assertEqual(stats["eff_rank_ctr"], 0.0)
        self.assertEqual(stats["e90"], 0)
        self.assertEqual(stats["e95"], 0)

        gen = torch.Generator().manual_seed(123)
        rand = torch.randn((32, 64), generator=gen, dtype=torch.float32)
        r_stats = svd_effective_rank(rand)
        xc = rand - rand.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xc).clamp(min=0.0)
        p = s / (s.sum() + 1e-12)
        ref_er = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()).item())
        self.assertAlmostEqual(r_stats["eff_rank_ctr"], round(ref_er, 2), places=2)
        self.assertGreater(r_stats["e90"], 1)

    def test_adamw_fused_enabled_mps_dtype_guard(self) -> None:
        mps = torch.device("mps")
        cpu = torch.device("cpu")
        cuda = torch.device("cuda")
        p_f32 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        p_f16 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float16))
        p_bf16 = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        p_f64 = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))

        self.assertTrue(_adamw_fused_enabled(mps, [p_f32, p_f16]))
        self.assertFalse(_adamw_fused_enabled(mps, [p_f32, p_bf16]))
        self.assertFalse(_adamw_fused_enabled(mps, [p_f64]))
        self.assertFalse(_adamw_fused_enabled(cpu, [p_f32]))
        self.assertTrue(_adamw_fused_enabled(cuda, [p_bf16]))

    def test_safe_approx_kl_clamps_extreme_log_ratio(self) -> None:
        extreme = torch.tensor([200.0, -200.0, 0.0, 0.1], dtype=torch.float32)
        approx_kl, ratio_m1 = _safe_approx_kl_and_ratio_m1(extreme)
        self.assertTrue(bool(torch.isfinite(approx_kl)))
        self.assertTrue(bool(torch.isfinite(ratio_m1).all()))
        expected_max = float(torch.expm1(torch.tensor(20.0)).item())
        self.assertAlmostEqual(float(ratio_m1[0].item()), expected_max, places=2)
        self.assertAlmostEqual(float(ratio_m1[2].item()), 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
