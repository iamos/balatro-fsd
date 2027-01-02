"""Unit tests for Candidate B async producer optimizations."""

from __future__ import annotations

import unittest

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ModuleNotFoundError:  # pragma: no cover - lightweight .venv without torch
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestV32AProducerOpt(unittest.TestCase):
    def _make_model(self, *, use_bf16: bool = False):
        from balatro_fsd.training.token_encoder import GLOBAL_TOKEN_DIM_V9, OBS_VERSION_V9
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        return BalatroEntityTokenTransformer(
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
            use_bf16_autocast=use_bf16,
        )

    def _make_inputs(self, bsz: int, device: torch.device):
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
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
            POINTER_NUM_CARD_ENTITIES,
        )

        g_cpu = torch.Generator().manual_seed(123)
        g = torch.randn((bsz, GLOBAL_TOKEN_DIM_V9), generator=g_cpu).to(device)
        groups = [
            torch.randn((bsz, GROUP_MAX_SLOTS[k], GROUP_DIMS_V8[k]), generator=g_cpu).to(device)
            for k in TOKEN_GROUPS
        ]
        cats = torch.zeros((bsz, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=torch.long, device=device)
        pad = torch.ones((bsz, TOKEN_SEQ_LEN), dtype=torch.bool, device=device)
        pad[:, :10] = False  # CLS + 9 valid hand/entity slots
        at_mask = torch.zeros((bsz, POINTER_NUM_ACTION_TYPES), dtype=torch.bool, device=device)
        at_mask[:, 0] = True
        at_mask[:, 5] = True  # BuyCard (uses entity pointer)
        at_mask[:, 15] = True  # UseConsumable (may use card target)
        ent_mask = torch.zeros(
            (bsz, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            dtype=torch.bool,
            device=device,
        )
        ent_mask[:, 5, 0:4] = True
        ent_mask[:, 15, 27:29] = True
        card_active = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_min = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_max = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_allowed = torch.zeros(
            (bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device
        )
        card_forced = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        return (
            g,
            groups,
            cats,
            pad,
            at_mask,
            ent_mask,
            card_active,
            card_min,
            card_max,
            card_allowed,
            card_forced,
        )

    def test_sparse_pointer_entity_and_card_skip_exact_cpu_and_mps(self) -> None:
        from balatro_fsd.training.policy_math import sample_pointer_policy

        devices = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            devices.append(torch.device("mps"))

        for dev in devices:
            torch.manual_seed(17)
            model = self._make_model(use_bf16=False).to(dev).eval()
            (
                g,
                groups,
                cats,
                pad,
                at_mask,
                ent_mask,
                card_active,
                card_min,
                card_max,
                card_allowed,
                card_forced,
            ) = self._make_inputs(6, dev)
            # Row 2 triggers card_targets if action 15 + slot 27 are chosen.
            card_active[2, 0] = 1
            card_min[2, 0] = 1
            card_max[2, 0] = 2
            card_allowed[2, 0] = 0b111

            with torch.inference_mode():
                out_dense = model(
                    g, groups, cats, pad, entity_mask=ent_mask, compute_pointer_entity=True
                )
                out_sparse = model(
                    g, groups, cats, pad, entity_mask=ent_mask, compute_pointer_entity=False
                )
                self.assertNotIn("pointer_entity_logits", out_sparse)

                res_dense = sample_pointer_policy(
                    model,
                    out_dense,
                    action_type_mask=at_mask,
                    entity_mask=ent_mask,
                    pad_mask=pad,
                    card_active=card_active,
                    card_min=card_min,
                    card_max=card_max,
                    card_allowed=card_allowed,
                    card_forced=card_forced,
                    action_mode="argmax",
                    need_entropy=True,
                )
                res_sparse = sample_pointer_policy(
                    model,
                    out_sparse,
                    action_type_mask=at_mask,
                    entity_mask=ent_mask,
                    pad_mask=pad,
                    card_active=card_active,
                    card_min=card_min,
                    card_max=card_max,
                    card_allowed=card_allowed,
                    card_forced=card_forced,
                    action_mode="argmax",
                    need_entropy=True,
                )
            for k in (
                "action_types",
                "entity_slots",
                "card_targets",
            ):
                self.assertTrue(
                    torch.equal(res_dense[k].cpu(), res_sparse[k].cpu()),
                    f"mismatch {k} on {dev}",
                )
            for k in (
                "type_logp",
                "entity_logp",
                "card_logp",
                "type_entropy",
                "entity_entropy",
                "card_entropy",
            ):
                diff = float((res_dense[k].cpu() - res_sparse[k].cpu()).abs().max().item())
                tol = 1e-6 if dev.type == "cpu" else 1e-5
                self.assertLessEqual(diff, tol, f"diff {k}={diff} on {dev}")

            # 0-row fast skip with None tensors returns exact zeros.
            res_skip = sample_pointer_policy(
                model,
                out_sparse,
                action_type_mask=at_mask,
                entity_mask=ent_mask,
                pad_mask=pad,
                card_active=None,
                card_min=None,
                card_max=None,
                card_allowed=None,
                card_forced=None,
                action_mode="argmax",
                has_any_card_active=False,
            )
            self.assertTrue(torch.all(res_skip["card_targets"] == 0))
            self.assertTrue(torch.all(res_skip["card_logp"] == 0.0))

    def test_on_device_gumbel_max_distribution_and_mask(self) -> None:
        from balatro_fsd.training.policy_math import _sample_categorical_from_log_probs

        dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        logits = torch.tensor([[1.0, 0.0, -0.5, 100.0]], device=dev).expand(8000, -1)
        valid = torch.tensor([[True, True, True, False]], device=dev).expand(8000, -1)
        log_probs = F.log_softmax(logits.masked_fill(~valid, -1e9), dim=-1)
        true_probs = torch.softmax(logits[0, :3], dim=-1).cpu()

        dev_gen = torch.Generator(device=dev).manual_seed(42) if dev.type != "cpu" else None
        cpu_gen = torch.Generator().manual_seed(42)
        draws = _sample_categorical_from_log_probs(
            log_probs,
            valid,
            action_mode="sample",
            generator=cpu_gen,
            device_generator=dev_gen,
        ).cpu()
        # Masked index 3 must never be drawn.
        self.assertEqual(int((draws == 3).sum().item()), 0)
        emp = torch.bincount(draws, minlength=4)[:3].float() / float(draws.numel())
        max_err = float((emp - true_probs).abs().max().item())
        self.assertLess(max_err, 0.025)

    def test_producer_bf16_vs_fp32_parity(self) -> None:
        if not torch.backends.mps.is_available():
            self.skipTest("requires MPS")
        dev = torch.device("mps")
        torch.manual_seed(99)
        m_fp32 = self._make_model(use_bf16=False).to(dev).eval()
        m_bf16 = self._make_model(use_bf16=True).to(dev).eval()
        m_bf16.load_state_dict(m_fp32.state_dict())

        g, groups, cats, pad, at_mask, ent_mask, *_ = self._make_inputs(16, dev)
        with torch.inference_mode():
            out32 = m_fp32(g, groups, cats, pad, entity_mask=ent_mask, compute_pointer_entity=False)
            out16 = m_bf16(g, groups, cats, pad, entity_mask=ent_mask, compute_pointer_entity=False)
        lp32 = F.log_softmax(out32["policy_logits"].float().masked_fill(~at_mask, -1e9), dim=-1)
        lp16 = F.log_softmax(out16["policy_logits"].float().masked_fill(~at_mask, -1e9), dim=-1)
        self.assertTrue(torch.all(torch.isfinite(lp16)))
        self.assertTrue(torch.all(torch.isfinite(out16["value"])))
        valid_diff = (lp32[at_mask] - lp16[at_mask]).abs().max().item()
        self.assertLess(float(valid_diff), 0.15)


if __name__ == "__main__":
    unittest.main()
