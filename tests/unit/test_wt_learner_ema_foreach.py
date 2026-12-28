"""CPU-only 0-ULP equivalence tests for batched EMA shadow updates."""

from __future__ import annotations

import unittest
from unittest import mock

try:
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _ref_update_ema_state_dict(
    ema_state_dict: dict[str, torch.Tensor],
    model: torch.nn.Module,
    decay: float,
    *,
    warmup_keys: set[str] | frozenset[str] | None = None,
    warmup_step: int | None = None,
) -> None:
    """Pre-optimization per-parameter reference implementation."""
    d = float(decay)
    if d <= 0.0:
        return
    use_warmup = bool(warmup_keys) and warmup_step is not None
    d_warm = (
        min(d, (1.0 + float(warmup_step)) / (10.0 + float(warmup_step)))
        if use_warmup and warmup_step is not None
        else d
    )
    with torch.no_grad():
        for key, param in model.state_dict().items():
            ema_t = ema_state_dict.get(key)
            if ema_t is None:
                ema_state_dict[key] = param.detach().clone()
                continue
            src = param.detach()
            if src.device != ema_t.device:
                src = src.to(device=ema_t.device)
            if ema_t.is_floating_point():
                eff_d = (
                    d_warm
                    if (use_warmup and warmup_keys and key in warmup_keys)
                    else d
                )
                ema_t.mul_(eff_d).add_(src, alpha=1.0 - eff_d)
            else:
                ema_t.copy_(src)


def _assert_state_dict_bitwise_equal(
    test: unittest.TestCase,
    got: dict[str, torch.Tensor],
    ref: dict[str, torch.Tensor],
) -> None:
    test.assertEqual(set(got.keys()), set(ref.keys()))
    for key in ref:
        g = got[key]
        r = ref[key]
        test.assertEqual(tuple(g.shape), tuple(r.shape), key)
        test.assertEqual(g.dtype, r.dtype, key)
        if g.dtype == torch.float32:
            test.assertTrue(
                torch.equal(g.view(torch.int32), r.view(torch.int32)), key
            )
        elif g.dtype == torch.float64:
            test.assertTrue(
                torch.equal(g.view(torch.int64), r.view(torch.int64)), key
            )
        elif g.dtype in (torch.float16, torch.bfloat16):
            test.assertTrue(
                torch.equal(g.view(torch.int16), r.view(torch.int16)), key
            )
        else:
            test.assertTrue(torch.equal(g, r), key)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestEmaForeachEquivalence(unittest.TestCase):
    def _mixed_model(self) -> torch.nn.Module:
        torch.manual_seed(17)

        class _Mixed(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.f32_a = torch.nn.Parameter(torch.randn(32, 16))
                self.f32_b = torch.nn.Parameter(torch.randn(8, 4))
                self.f64 = torch.nn.Parameter(
                    torch.randn(12, 7, dtype=torch.float64)
                )
                self.f16 = torch.nn.Parameter(
                    torch.randn(5, 3, dtype=torch.float16)
                )
                self.bf16 = torch.nn.Parameter(
                    torch.randn(4, 4, dtype=torch.bfloat16)
                )
                self.noncontig = torch.nn.Parameter(torch.randn(6, 4).t())
                self.register_buffer("int_buf", torch.arange(7, dtype=torch.int64))
                self.register_buffer(
                    "bool_buf", torch.tensor([True, False, True], dtype=torch.bool)
                )
                self.register_buffer(
                    "float_buf", torch.randn(5, dtype=torch.float32)
                )
                self.register_buffer(
                    "ignored_nonpersistent", torch.randn(3), persistent=False
                )

        return _Mixed()

    @staticmethod
    def _mutate_params(model: torch.nn.Module, step: int) -> None:
        with torch.no_grad():
            for idx, param in enumerate(model.parameters()):
                if param.is_floating_point():
                    scale = 0.05 * float((idx + 1 + step) % 7)
                    param.add_(scale).mul_(0.97 + 0.003 * float(step % 5))
            model.int_buf.add_(1)
            model.bool_buf[:] = ~model.bool_buf
            model.float_buf.add_(0.125 * float(step + 1))

    def test_mixed_dtypes_warmup_and_noncontiguous_bitwise_exact(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _build_ema_update_plan,
            update_ema_state_dict,
        )

        model = self._mixed_model()
        ref_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        got_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        warmup_keys = {"f64", "f16", "bf16"}
        plan = _build_ema_update_plan(
            got_ema, model, warmup_keys=warmup_keys
        )
        self.assertFalse(plan.get("legacy", False))
        self.assertFalse(plan.get("incomplete", False))
        for step in range(6):
            self._mutate_params(model, step)
            decay = 0.9 if step < 3 else 0.9985
            warmup_step = step if step < 4 else None
            _ref_update_ema_state_dict(
                ref_ema,
                model,
                decay,
                warmup_keys=warmup_keys,
                warmup_step=warmup_step,
            )
            update_ema_state_dict(
                got_ema,
                model,
                decay,
                warmup_keys=warmup_keys,
                warmup_step=warmup_step,
                plan=plan,
            )
            _assert_state_dict_bitwise_equal(self, got_ema, ref_ema)

    def test_public_update_without_prebuilt_plan_bitwise_exact(self) -> None:
        from balatro_fsd.training.ppo_trainer import update_ema_state_dict

        model = self._mixed_model()
        ref_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        got_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        warmup_keys = {"f32_b", "bf16"}
        for step in range(4):
            self._mutate_params(model, step + 10)
            _ref_update_ema_state_dict(
                ref_ema,
                model,
                0.95,
                warmup_keys=warmup_keys,
                warmup_step=step,
            )
            update_ema_state_dict(
                got_ema,
                model,
                0.95,
                warmup_keys=warmup_keys,
                warmup_step=step,
            )
            _assert_state_dict_bitwise_equal(self, got_ema, ref_ema)

    def test_missing_keys_and_zero_decay_reference_semantics(self) -> None:
        from balatro_fsd.training.ppo_trainer import update_ema_state_dict

        model = self._mixed_model()
        got_empty: dict[str, torch.Tensor] = {}
        ref_empty: dict[str, torch.Tensor] = {}
        update_ema_state_dict(got_empty, model, 0.9)
        _ref_update_ema_state_dict(ref_empty, model, 0.9)
        _assert_state_dict_bitwise_equal(self, got_empty, ref_empty)
        # First call clones without mixing; second call mixes the full state.
        self._mutate_params(model, 1)
        update_ema_state_dict(got_empty, model, 0.9)
        _ref_update_ema_state_dict(ref_empty, model, 0.9)
        _assert_state_dict_bitwise_equal(self, got_empty, ref_empty)

        snapshot = {k: v.clone() for k, v in got_empty.items()}
        update_ema_state_dict(got_empty, model, 0.0, warmup_keys={"f64"}, warmup_step=0)
        _assert_state_dict_bitwise_equal(self, got_empty, snapshot)

    def test_prebuilt_plan_avoids_state_dict_rebuild(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _build_ema_update_plan,
            update_ema_state_dict,
        )

        model = self._mixed_model()
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ref_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        plan = _build_ema_update_plan(ema, model)
        for step in range(5):
            self._mutate_params(model, step + 20)
            _ref_update_ema_state_dict(ref_ema, model, 0.99)
            with mock.patch.object(
                model, "state_dict", wraps=model.state_dict
            ) as state_dict_spy:
                update_ema_state_dict(ema, model, 0.99, plan=plan)
            self.assertEqual(state_dict_spy.call_count, 0)
            _assert_state_dict_bitwise_equal(self, ema, ref_ema)

    def test_tied_shared_storage_uses_exact_legacy_order(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _build_ema_update_plan,
            update_ema_state_dict,
        )

        torch.manual_seed(23)

        class _Tied(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin1 = torch.nn.Linear(4, 4)
                self.lin2 = torch.nn.Linear(4, 4)
                self.lin2.weight = self.lin1.weight

        model = _Tied()
        got_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ref_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        plan = _build_ema_update_plan(got_ema, model)
        self.assertTrue(plan.get("legacy"))
        for step in range(3):
            with torch.no_grad():
                model.lin1.weight.add_(0.1 * float(step + 1))
                model.lin1.bias.add_(0.2)
                model.lin2.bias.add_(0.3)
            update_ema_state_dict(got_ema, model, 0.8, plan=plan)
            _ref_update_ema_state_dict(ref_ema, model, 0.8)
            _assert_state_dict_bitwise_equal(self, got_ema, ref_ema)

    def test_foreach_unsupported_device_fallback_bitwise_exact(self) -> None:
        from balatro_fsd.training import ppo_trainer

        model = self._mixed_model()
        got_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ref_ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with mock.patch.object(
            ppo_trainer, "_ema_foreach_supported", return_value=False
        ):
            plan = ppo_trainer._build_ema_update_plan(got_ema, model)
            self.assertEqual(plan["normal_groups"], {})
            self.assertEqual(plan["warm_groups"], {})
            for step in range(2):
                self._mutate_params(model, step)
                ppo_trainer.update_ema_state_dict(
                    got_ema, model, 0.9, plan=plan
                )
                _ref_update_ema_state_dict(ref_ema, model, 0.9)
                _assert_state_dict_bitwise_equal(self, got_ema, ref_ema)


if __name__ == "__main__":
    unittest.main()
