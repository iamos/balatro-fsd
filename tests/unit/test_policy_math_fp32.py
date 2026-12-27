"""CPU-only fp32 boundary regression tests for masked policy-math helpers.

AGENTS.md requires softmax / KL / entropy math to stay fp32 even when bf16
autocast is enabled for model forward passes. These tests verify the helpers
cast bf16 inputs to fp32 internally and preserve bit-exact fp32 results.
"""

from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from balatro_fsd.training.policy_math import (
    masked_distribution,
    masked_entropy,
    masked_teacher_kl,
)

HAS_TORCH = torch is not None
DEVICE = "cpu"


def _mask(rows: int, cols: int) -> "torch.Tensor":
    mask = torch.zeros((rows, cols), dtype=torch.bool)
    for row in range(rows):
        mask[row, row % cols] = True
        mask[row, (row + 2) % cols] = True
        if row % 2 == 0:
            mask[row, (row + 4) % cols] = True
    return mask


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestPolicyMathFp32(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261227)
        self.logits = torch.randn((6, 7), dtype=torch.float32) * 2.0
        self.teacher = torch.randn((6, 7), dtype=torch.float32) * 1.5
        self.mask = _mask(6, 7)

    def test_masked_distribution_fp32_path_bit_exact(self) -> None:
        logp, probs = masked_distribution(self.logits, self.mask)
        self.assertEqual(logp.dtype, torch.float32)
        self.assertIsNotNone(probs)
        assert probs is not None
        self.assertEqual(probs.dtype, torch.float32)
        ref_logp = F.log_softmax(
            self.logits.masked_fill(~self.mask, -1e9), dim=-1
        )
        self.assertTrue(torch.equal(logp, ref_logp))
        self.assertTrue(torch.equal(probs, ref_logp.exp()))

        logp_t, probs_t = masked_distribution(
            self.logits, self.mask, temperature=1.5, need_probs=False
        )
        self.assertIsNone(probs_t)
        self.assertEqual(logp_t.dtype, torch.float32)
        ref_t = F.log_softmax(
            self.logits.masked_fill(~self.mask, -1e9) / 1.5, dim=-1
        )
        self.assertTrue(torch.equal(logp_t, ref_t))

    def test_masked_teacher_kl_and_entropy_fp32_path_bit_exact(self) -> None:
        kl = masked_teacher_kl(self.logits, self.teacher, self.mask, temperature=1.0)
        ent = masked_entropy(self.logits, self.mask)
        self.assertEqual(kl.dtype, torch.float32)
        self.assertEqual(ent.dtype, torch.float32)
        ref_s = F.log_softmax(self.logits.masked_fill(~self.mask, -1e9), dim=-1)
        ref_t = F.log_softmax(self.teacher.masked_fill(~self.mask, -1e9), dim=-1)
        ref_kl = (ref_t.exp() * (ref_t - ref_s)).sum(dim=-1)
        ref_ent = -(ref_s.exp() * ref_s).sum(dim=-1)
        self.assertTrue(torch.equal(kl, ref_kl))
        self.assertTrue(torch.equal(ent, ref_ent))

    def test_bf16_inputs_under_autocast_stay_fp32_and_match_fp32_reference(self) -> None:
        logits_bf16 = self.logits.to(torch.bfloat16)
        teacher_bf16 = self.teacher.to(torch.bfloat16)
        fp32_logits = logits_bf16.float()
        fp32_teacher = teacher_bf16.float()

        with torch.amp.autocast(device_type=DEVICE, dtype=torch.bfloat16):
            logp, probs = masked_distribution(logits_bf16, self.mask)
            logp_t, probs_t = masked_distribution(
                logits_bf16, self.mask, temperature=1.25, need_probs=True
            )
            kl = masked_teacher_kl(logits_bf16, teacher_bf16, self.mask, temperature=1.0)
            kl_t = masked_teacher_kl(
                logits_bf16, teacher_bf16, self.mask, temperature=1.5
            )
            ent = masked_entropy(logits_bf16, self.mask)

        ref_logp, _ = masked_distribution(fp32_logits, self.mask)
        ref_logp_t, _ = masked_distribution(
            fp32_logits, self.mask, temperature=1.25, need_probs=True
        )
        ref_kl = masked_teacher_kl(fp32_logits, fp32_teacher, self.mask, temperature=1.0)
        ref_kl_t = masked_teacher_kl(
            fp32_logits, fp32_teacher, self.mask, temperature=1.5
        )
        ref_ent = masked_entropy(fp32_logits, self.mask)
        for tensor in (logp, probs, logp_t, probs_t, kl, kl_t, ent):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(tensor).all()))
        self.assertTrue(torch.equal(logp, ref_logp))
        self.assertIsNotNone(probs)
        assert probs is not None
        self.assertTrue(torch.equal(probs, ref_logp.exp()))
        self.assertTrue(torch.equal(logp_t, ref_logp_t))
        self.assertIsNotNone(probs_t)
        assert probs_t is not None
        self.assertTrue(torch.equal(probs_t, ref_logp_t.exp()))
        self.assertTrue(torch.equal(kl, ref_kl))
        self.assertTrue(torch.equal(kl_t, ref_kl_t))
        self.assertTrue(torch.equal(ent, ref_ent))

    def test_bf16_inputs_keep_fp32_gradients_under_autocast(self) -> None:
        logits_bf16 = self.logits.to(torch.bfloat16).requires_grad_(True)
        teacher_bf16 = self.teacher.to(torch.bfloat16)
        with torch.amp.autocast(device_type=DEVICE, dtype=torch.bfloat16):
            logp, probs = masked_distribution(logits_bf16, self.mask)
            assert probs is not None
            kl = masked_teacher_kl(logits_bf16, teacher_bf16, self.mask)
            ent = masked_entropy(logits_bf16, self.mask)
            loss = logp.sum() + probs.sum() + kl.sum() + ent.sum()
        loss.backward()
        self.assertIsNotNone(logits_bf16.grad)
        assert logits_bf16.grad is not None
        self.assertTrue(bool(torch.isfinite(logits_bf16.grad).all()))
        self.assertTrue(bool((logits_bf16.grad != 0).any()))


if __name__ == "__main__":
    unittest.main()
