"""CPU-only safety & equivalence tests for unified teacher KL helpers.

Covers:
1. Numerical equivalence on normal finite inputs (matching pre-change formula
   within 1e-6, and bit-exact at T=1.0).
2. Finite output and finite zero-NaN gradients when masked/invalid entries
   contain NaN, +inf, -inf, or -1e9 sentinels across all three policy_math
   functions (masked_type_teacher_kl, masked_row_teacher_kl, masked_teacher_kl)
   plus safe_masked_teacher_kl.
3. rollout_buffer.evaluate_buffer with has_teacher=False and a poisoned teacher
   buffer returning exact 0.0 teacher KL / entropy / top-1 match.
4. fp32 enforcement under bf16 and fp16 inputs.
"""

from __future__ import annotations

import unittest

try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from balatro_fsd.training.policy_math import (
    masked_row_teacher_kl,
    masked_teacher_kl,
    masked_type_teacher_kl,
    safe_masked_teacher_kl,
)

HAS_TORCH = torch is not None and np is not None


def _legacy_kl(
    s: "torch.Tensor",
    t: "torch.Tensor",
    mask: "torch.Tensor",
    temperature: float,
) -> "torch.Tensor":
    has_valid = mask.any(dim=-1)
    s_f = s.float()
    t_f = t.float()
    s_m = torch.where(mask, s_f, torch.full_like(s_f, -1.0e9))
    t_m = torch.where(mask, t_f, torch.full_like(t_f, -1.0e9))
    ls = F.log_softmax(s_m / float(temperature), dim=-1)
    lt = F.log_softmax(t_m / float(temperature), dim=-1)
    kl = (lt.exp() * (lt - ls)).sum(dim=-1) * (float(temperature) ** 2)
    return torch.where(has_valid, kl, torch.zeros_like(kl))


@unittest.skipUnless(HAS_TORCH, "torch/numpy required")
class TestPolicyMathTeacherKlSafety(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261230)
        self.s = torch.randn((8, 17), dtype=torch.float32) * 2.0
        self.t = torch.randn((8, 17), dtype=torch.float32) * 1.5
        self.mask = torch.rand((8, 17)) > 0.45
        # Ensure at least one all-False row and one multi-valid row.
        self.mask[0, :3] = True
        self.mask[1] = False

    def test_exact_equivalence_on_finite_inputs(self) -> None:
        t_lp = F.log_softmax(
            torch.where(self.mask, self.t, torch.full_like(self.t, -1.0e9)),
            dim=-1,
        )
        t_lp = torch.where(self.mask, t_lp, torch.full_like(t_lp, -1.0e9))

        for temp in (1.0, 1.5, 0.7):
            ref_logits = _legacy_kl(self.s, self.t, self.mask, temp)
            got_logits = masked_teacher_kl(self.s, self.t, self.mask, temperature=temp)
            self.assertEqual(got_logits.dtype, torch.float32)
            self.assertTrue(torch.allclose(got_logits, ref_logits, atol=1e-6))
            if temp == 1.0:
                self.assertTrue(torch.equal(got_logits, ref_logits))

            ref_lp = _legacy_kl(self.s, t_lp, self.mask, temp)
            got_type = masked_type_teacher_kl(self.s, t_lp, self.mask, temperature=temp)
            got_row = masked_row_teacher_kl(self.s, t_lp, self.mask, temperature=temp)
            self.assertTrue(torch.allclose(got_type, ref_lp, atol=1e-6))
            self.assertTrue(torch.allclose(got_row, ref_lp, atol=1e-6))
            if temp == 1.0:
                self.assertTrue(torch.equal(got_type, ref_lp))
                self.assertTrue(torch.equal(got_row, ref_lp))

    def test_poisoned_entries_finite_forward_and_zero_nan_backward(self) -> None:
        mask = torch.tensor(
            [
                [True, True, False, False, False, False],
                [True, True, True, False, False, False],
                [True, True, False, False, False, False],
                [False, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        base_s = torch.tensor(
            [
                [0.4, -0.8, 0.0, 0.0, 0.0, 0.0],
                [0.2, 1.1, -0.3, 0.0, 0.0, 0.0],
                [-2.0e9, -2.0e9 + 1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ],
            dtype=torch.float32,
        )
        base_t = torch.tensor(
            [
                [-0.3, -1.2, 0.0, 0.0, 0.0, 0.0],
                [-0.4, -1.1, -1.0e9, 0.0, 0.0, 0.0],
                [-2.0e9, -2.0e9 + 0.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        # Inject NaN, +inf, -inf, and -1e9 sentinels into masked/all-False slots.
        poison_s = base_s.clone()
        poison_s[0, 2:] = torch.tensor([float("nan"), float("inf"), -float("inf"), -1.0e9])
        poison_s[1, 3:] = torch.tensor([float("nan"), float("inf"), -float("inf")])
        poison_s[2, 2:] = torch.tensor([float("nan"), float("inf"), -float("inf"), -1.0e9])
        poison_s[3, :] = torch.tensor(
            [float("nan"), float("inf"), -float("inf"), -1.0e9, float("nan"), float("inf")]
        )

        poison_t = base_t.clone()
        poison_t[0, 2:] = torch.tensor([-float("inf"), float("nan"), float("inf"), -1.0e9])
        poison_t[1, 3:] = torch.tensor([float("inf"), -float("inf"), float("nan")])
        poison_t[2, 2:] = torch.tensor([float("inf"), float("nan"), -1.0e9, -float("inf")])
        poison_t[3, :] = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), -1.0e9, float("inf"), float("nan")]
        )

        for name, fn, expect_sentinel_excluded in (
            ("masked_type_teacher_kl", masked_type_teacher_kl, True),
            ("masked_row_teacher_kl", masked_row_teacher_kl, True),
            ("masked_teacher_kl", masked_teacher_kl, False),
        ):
            with self.subTest(fn=name):
                s = poison_s.clone().requires_grad_(True)
                t = poison_t.clone().requires_grad_(True)
                kl = fn(s, t, mask, temperature=1.5)
                self.assertEqual(kl.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(kl).all()))
                self.assertEqual(float(kl[3].item()), 0.0)
                if expect_sentinel_excluded:
                    # Row 1 has a -1e9 teacher sentinel inside mask; must be excluded.
                    self.assertLess(float(kl[1].item()), 5.0)
                    ref_r1 = _legacy_kl(
                        base_s[1:2, :2], base_t[1:2, :2], mask[1:2, :2], 1.5
                    )
                    self.assertTrue(torch.allclose(kl[1:2], ref_r1, atol=1e-6))

                kl.sum().backward()
                assert s.grad is not None and t.grad is not None
                self.assertTrue(bool(torch.isfinite(s.grad).all()))
                self.assertTrue(bool(torch.isfinite(t.grad).all()))
                self.assertTrue(bool((s.grad[~mask] == 0.0).all()))
                self.assertTrue(bool((t.grad[~mask] == 0.0).all()))
                self.assertTrue(bool((s.grad[3] == 0.0).all()))
                self.assertTrue(bool((t.grad[3] == 0.0).all()))
                if expect_sentinel_excluded:
                    self.assertEqual(float(s.grad[1, 2].item()), 0.0)
                    self.assertEqual(float(t.grad[1, 2].item()), 0.0)

        # Empty batch guard.
        empty_kl = safe_masked_teacher_kl(
            torch.zeros((0, 6), dtype=torch.float32),
            torch.zeros((0, 6), dtype=torch.float16),
            torch.zeros((0, 6), dtype=torch.bool),
            is_log_probs=True,
        )
        self.assertEqual(tuple(empty_kl.shape), (0,))
        self.assertEqual(empty_kl.dtype, torch.float32)

    def test_valid_nan_and_overflow_scaling_stay_finite(self) -> None:
        mask = torch.tensor([[True, True, True], [True, True, False]], dtype=torch.bool)
        s = torch.tensor(
            [[0.5, float("nan"), -0.5], [1.0e38, 0.0, 0.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        t = torch.tensor(
            [[0.2, 0.3, -0.1], [1.0, 0.0, 0.0]],
            dtype=torch.float32,
            requires_grad=True,
        )
        kl = safe_masked_teacher_kl(s, t, mask, temperature=1.0e-6)
        self.assertTrue(bool(torch.isfinite(kl).all()))
        kl.sum().backward()
        assert s.grad is not None and t.grad is not None
        self.assertTrue(bool(torch.isfinite(s.grad).all()))
        self.assertTrue(bool(torch.isfinite(t.grad).all()))
        self.assertEqual(float(s.grad[0, 1].item()), 0.0)
        self.assertEqual(float(t.grad[0, 1].item()), 0.0)

    def test_fp32_enforcement_under_bf16_and_fp16(self) -> None:
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                s_lo = self.s.to(dtype=dtype).requires_grad_(True)
                t_lo = self.t.to(dtype=dtype).requires_grad_(True)
                t_lp_lo = F.log_softmax(
                    torch.where(self.mask, self.t, torch.full_like(self.t, -1.0e9)),
                    dim=-1,
                )
                t_lp_lo = torch.where(
                    self.mask, t_lp_lo, torch.full_like(t_lp_lo, -1.0e4)
                ).to(dtype=dtype)

                kl_logits = masked_teacher_kl(s_lo, t_lo, self.mask, temperature=1.5)
                kl_type = masked_type_teacher_kl(s_lo, t_lp_lo, self.mask, temperature=1.5)
                kl_row = masked_row_teacher_kl(s_lo, t_lp_lo, self.mask, temperature=1.5)

                ref_logits = masked_teacher_kl(
                    s_lo.detach().float(), t_lo.detach().float(), self.mask, temperature=1.5
                )
                ref_lp = masked_type_teacher_kl(
                    s_lo.detach().float(), t_lp_lo.detach().float(), self.mask, temperature=1.5
                )

                for got, ref in (
                    (kl_logits, ref_logits),
                    (kl_type, ref_lp),
                    (kl_row, ref_lp),
                ):
                    self.assertEqual(got.dtype, torch.float32)
                    self.assertTrue(bool(torch.isfinite(got).all()))
                    self.assertTrue(torch.equal(got, ref))

                (kl_logits.sum() + kl_type.sum() + kl_row.sum()).backward()
                assert s_lo.grad is not None and t_lo.grad is not None
                self.assertTrue(bool(torch.isfinite(s_lo.grad).all()))
                self.assertTrue(bool(torch.isfinite(t_lo.grad).all()))

    def test_ppo_trainer_helper_delegates_to_policy_math(self) -> None:
        from balatro_fsd.training.ppo_trainer import _safe_masked_teacher_kl

        t_lp = F.log_softmax(
            torch.where(self.mask, self.t, torch.full_like(self.t, -1.0e9)),
            dim=-1,
        )
        t_lp = torch.where(self.mask, t_lp, torch.full_like(t_lp, -1.0e9))
        a = _safe_masked_teacher_kl(
            self.s, t_lp, self.mask, temperature=1.5, is_log_probs=True
        )
        b = safe_masked_teacher_kl(
            self.s, t_lp, self.mask, temperature=1.5, is_log_probs=True
        )
        self.assertTrue(torch.equal(a, b))

    def test_evaluate_buffer_has_teacher_false_ignores_poisoned_teacher(self) -> None:
        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            evaluate_buffer,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        for pointer_mode in (True, False):
            with self.subTest(pointer_mode=pointer_mode):
                torch.manual_seed(11)
                model = BalatroEntityTokenTransformer(
                    num_layers=1,
                    d_model=32,
                    nhead=1,
                    dim_feedforward=64,
                    dropout=0.0,
                    policy_head_mode="pointer_v1" if pointer_mode else "single",
                    enable_subset_scorer=pointer_mode,
                )
                buf = TokenRolloutBuffer(
                    capacity=4,
                    enable_subset_scorer=pointer_mode,
                    pointer_mode=pointer_mode,
                )
                buf.size = 4
                buf.global_feats[:4, 1] = 1.0
                buf.phase_idx[:4] = 1
                buf.actions[:4] = 0
                buf.ante[:4] = 1
                buf.dollars[:4] = 10
                if pointer_mode:
                    buf.action_type_mask[:4, :2] = True
                    buf.teacher_type_log_probs[:4] = -1.0e9
                    buf.teacher_type_log_probs[0, 0] = float("nan")
                    buf.teacher_type_log_probs[1, 1] = float("inf")
                    buf.teacher_type_log_probs[2, 0] = -float("inf")
                else:
                    buf.action_mask[:4, :2] = True
                    buf.teacher_logits[:4] = -1.0e9
                    buf.teacher_logits[0, 0] = float("nan")
                    buf.teacher_logits[1, 1] = float("inf")
                    buf.teacher_logits[2, 0] = -float("inf")

                targets = np.zeros(4, dtype=np.float32)
                metrics_off = evaluate_buffer(
                    model,
                    buf,
                    targets,
                    value_std=1.0,
                    device=torch.device("cpu"),
                    batch_size=4,
                    has_teacher=False,
                )
                overall = metrics_off["overall"]
                self.assertEqual(overall["kl_t1"], 0.0)
                self.assertEqual(overall["kl_t15"], 0.0)
                self.assertEqual(overall["teacher_entropy"], 0.0)
                self.assertEqual(overall["top1_match"], 0.0)

                # With has_teacher=True on the same poisoned buffer, KL stays finite.
                metrics_on = evaluate_buffer(
                    model,
                    buf,
                    targets,
                    value_std=1.0,
                    device=torch.device("cpu"),
                    batch_size=4,
                    has_teacher=True,
                )
                self.assertTrue(np.isfinite(metrics_on["overall"]["kl_t1"]))
                self.assertTrue(np.isfinite(metrics_on["overall"]["kl_t15"]))


if __name__ == "__main__":
    unittest.main()
