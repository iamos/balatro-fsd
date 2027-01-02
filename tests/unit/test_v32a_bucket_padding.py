"""Unit tests proving mathematical equivalence of fixed-bucket padding (#181213 fix)."""

from __future__ import annotations

import unittest
from unittest import mock

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ModuleNotFoundError:  # pragma: no cover - lightweight .venv without torch
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestV32ABucketPadding(unittest.TestCase):
    def _make_model(self, device: torch.device):
        from balatro_fsd.training.token_encoder import GLOBAL_TOKEN_DIM_V9, OBS_VERSION_V9
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(2026)
        m = BalatroEntityTokenTransformer(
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
            play_score_prior_init=10.0,
        ).to(device)
        m.train()
        return m

    def _run_all_four_paths(self, model, device: torch.device, *, unpadded: bool):
        from balatro_fsd.training import policy_math, token_model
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
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
        )

        # Fixed non-bucket active counts: play=3, disc=2, pointer_entity=5, card_target=2.
        bsz = 11
        g_cpu = torch.Generator().manual_seed(77)
        g = torch.randn((bsz, GLOBAL_TOKEN_DIM_V9), generator=g_cpu).to(device)
        groups = [
            torch.randn((bsz, GROUP_MAX_SLOTS[k], GROUP_DIMS_V8[k]), generator=g_cpu).to(device)
            for k in TOKEN_GROUPS
        ]
        cats = torch.zeros((bsz, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=torch.long, device=device)
        pad = torch.ones((bsz, TOKEN_SEQ_LEN), dtype=torch.bool, device=device)
        pad[:, :10] = False

        actions = torch.tensor([3, 3, 3, 4, 4, 5, 5, 8, 15, 15, 0], dtype=torch.long, device=device)
        ent_slots = torch.tensor(
            [0, 0, 0, 0, 0, 1, 2, 0, 27, 28, 0], dtype=torch.long, device=device
        )
        tgt_hand = torch.tensor(
            [0, 0, 0, 0, 0, 0, 0, 0, 0b0011, 0b0101, 0], dtype=torch.long, device=device
        )

        ent_mask = torch.zeros(
            (bsz, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            dtype=torch.bool,
            device=device,
        )
        ent_mask[5:7, 5, 0:4] = True
        ent_mask[7, 8, 0:2] = True
        ent_mask[8:10, 15, 27:29] = True

        card_active = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_min = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_max = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_allowed = torch.zeros(
            (bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device
        )
        card_forced = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.long, device=device)
        card_active[8, 0] = 1
        card_min[8, 0] = 1
        card_max[8, 0] = 3
        card_allowed[8, 0] = 0b1111
        card_active[9, 1] = 1
        card_min[9, 1] = 1
        card_max[9, 1] = 2
        card_allowed[9, 1] = 0b0111

        sub_counts = torch.tensor(
            [5, 4, 3, 6, 2, 0, 0, 0, 0, 0, 0], dtype=torch.long, device=device
        )
        sub_chosen = torch.tensor(
            [1, 2, 0, 3, 1, 0, 0, 0, 0, 0, 0], dtype=torch.long, device=device
        )
        sub_masks = torch.randint(1, 31, (bsz, SUBSET_MAX), generator=g_cpu).to(device)
        sub_feats = torch.randn((bsz, SUBSET_MAX, SUBSET_FEAT_DIM), generator=g_cpu).to(device)
        t_sub_lp = F.log_softmax(torch.randn((bsz, SUBSET_MAX), generator=g_cpu), dim=-1).to(
            device=device, dtype=torch.float16
        )

        model.zero_grad(set_to_none=True)

        def ident(k, buckets=()):
            return int(k)

        with (
            mock.patch.object(
                token_model,
                "next_fixed_bucket",
                ident if unpadded else token_model.next_fixed_bucket,
            ),
            mock.patch.object(
                policy_math,
                "next_fixed_bucket",
                ident if unpadded else policy_math.next_fixed_bucket,
            ),
        ):
            out = model(
                g,
                groups,
                cats,
                pad,
                entity_mask=ent_mask,
                chosen_action_type=actions,
                chosen_entity_slot=ent_slots,
                target_hand_mask=tgt_hand,
                card_active=card_active,
                card_min=card_min,
                card_max=card_max,
                card_allowed=card_allowed,
                card_forced=card_forced,
                sparse_pointer_entity=True,
            )
            sub_lp, sub_ent, sub_kl = policy_math._sparse_subset_log_prob_and_entropy(
                model=model,
                cls_out=out["features"],
                hand_out=out["hand_out"],
                hand_pad_mask=out["hand_pad_mask"],
                actions=actions,
                subset_masks=sub_masks,
                subset_feats=sub_feats,
                subset_counts=sub_counts,
                subset_chosen=sub_chosen,
                play_idx=torch.tensor([0, 1, 2], dtype=torch.long, device=device),
                disc_idx=torch.tensor([3, 4], dtype=torch.long, device=device),
                play_teacher_lp_act=t_sub_lp[:3],
                disc_teacher_lp_act=t_sub_lp[3:5],
                kl_temperature=1.0,
                return_kl=True,
            )
            ent_sel = out["pointer_entity_selected_logits"].float()
            card_lp = out["card_target_log_prob"].float()
            card_ent = out["card_target_entropy"].float()
            loss = (
                sub_lp.sum()
                + sub_ent
                + sub_kl.sum()
                + ent_sel[ent_sel > -1e8].sum()
                + card_lp.sum()
                + card_ent.sum()
            )
            loss.backward()

        grads = {
            name: p.grad.detach().cpu().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        outputs = {
            "sub_lp": sub_lp.detach().cpu(),
            "sub_ent": sub_ent.detach().cpu(),
            "sub_kl": sub_kl.detach().cpu(),
            "ent_sel": ent_sel.detach().cpu(),
            "card_lp": card_lp.detach().cpu(),
            "card_ent": card_ent.detach().cpu(),
            "loss": loss.detach().cpu(),
        }
        return outputs, grads

    def test_fixed_bucket_exact_equivalence_cpu_and_mps(self) -> None:
        from balatro_fsd.training.token_model import next_fixed_bucket

        self.assertEqual(next_fixed_bucket(1), 16)
        self.assertEqual(next_fixed_bucket(16), 16)
        self.assertEqual(next_fixed_bucket(17), 32)
        self.assertEqual(next_fixed_bucket(4096), 4096)
        self.assertEqual(next_fixed_bucket(5000), 5000)

        devices = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            devices.append(torch.device("mps"))

        for dev in devices:
            model = self._make_model(dev)
            out_u, grad_u = self._run_all_four_paths(model, dev, unpadded=True)
            out_p, grad_p = self._run_all_four_paths(model, dev, unpadded=False)

            tol = 1e-6 if dev.type == "cpu" else 1e-4
            for k in out_u:
                self.assertTrue(torch.all(torch.isfinite(out_p[k])), f"non-finite {k} on {dev}")
                diff = float((out_u[k] - out_p[k]).abs().max().item())
                self.assertLessEqual(diff, tol, f"output mismatch {k}={diff} on {dev}")

            self.assertEqual(set(grad_u.keys()), set(grad_p.keys()))
            for name in grad_u:
                self.assertTrue(
                    torch.all(torch.isfinite(grad_p[name])),
                    f"non-finite grad {name} on {dev}",
                )
                gdiff = float((grad_u[name] - grad_p[name]).abs().max().item())
                self.assertLessEqual(gdiff, tol, f"grad mismatch {name}={gdiff} on {dev}")

    def test_subset_fixed_buckets_equivalence(self) -> None:
        import numpy as np

        from balatro_fsd.training.policy_math import _score_and_select_active_subsets
        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
            BalatroEntityTokenTransformer,
        )

        torch.manual_seed(123)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            obs_version="v9_all_deck",
            critic_mode="hl_gauss",
            critic_num_bins=51,
            critic_sigma_ratio=0.75,
        )
        model.eval()
        device = torch.device("cpu")
        bsz = 10
        cls_out = torch.randn(bsz, 64, device=device)
        hand_out = torch.randn(bsz, 16, 64, device=device)
        hand_pad = torch.zeros(bsz, 16, dtype=torch.bool, device=device)
        actions = torch.tensor([3, 3, 3, 4, 4, 0, 3, 3, 4, 0], dtype=torch.long)
        pm = np.ones((bsz, SUBSET_MAX), dtype=np.uint16)
        pf = (
            np.random.default_rng(0)
            .standard_normal((bsz, SUBSET_MAX, SUBSET_FEAT_DIM))
            .astype(np.float32)
        )
        pc = np.full(bsz, 5, dtype=np.int32)
        dm = np.ones((bsz, SUBSET_MAX), dtype=np.uint16)
        df = (
            np.random.default_rng(1)
            .standard_normal((bsz, SUBSET_MAX, SUBSET_FEAT_DIM))
            .astype(np.float32)
        )
        dc = np.full(bsz, 4, dtype=np.int32)
        with torch.inference_mode():
            i0, lp0 = _score_and_select_active_subsets(
                model=model,
                cls_out=cls_out,
                hand_out=hand_out,
                hand_pad_mask=hand_pad,
                actions_cpu=actions,
                play_masks_np=pm,
                play_feats_np=pf,
                play_counts_np=pc,
                disc_masks_np=dm,
                disc_feats_np=df,
                disc_counts_np=dc,
                action_mode="argmax",
                generator=None,
                device=device,
                return_device_tensors=False,
                fixed_buckets=False,
            )
            i1, lp1 = _score_and_select_active_subsets(
                model=model,
                cls_out=cls_out,
                hand_out=hand_out,
                hand_pad_mask=hand_pad,
                actions_cpu=actions,
                play_masks_np=pm,
                play_feats_np=pf,
                play_counts_np=pc,
                disc_masks_np=dm,
                disc_feats_np=df,
                disc_counts_np=dc,
                action_mode="argmax",
                generator=None,
                device=device,
                return_device_tensors=False,
                fixed_buckets=True,
            )
        t_i0 = i0.cpu() if isinstance(i0, torch.Tensor) else torch.from_numpy(i0)
        t_i1 = i1.cpu() if isinstance(i1, torch.Tensor) else torch.from_numpy(i1)
        self.assertTrue(torch.equal(t_i0, t_i1))
        self.assertTrue(torch.allclose(lp0.cpu(), lp1.cpu(), atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
