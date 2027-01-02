"""Unit tests for Step 1 Python Quick-Win optimizations (CPU-only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


@unittest.skipUnless(_has_torch(), "requires torch")
class TestStep1PythonOptimizations(unittest.TestCase):
    def test_subset_scorer_fused_bmm_matches_reference_fwd_and_bwd(self) -> None:
        import torch

        from balatro_fsd.training.token_model import SUBSET_FEAT_DIM, SubsetScorerHead

        torch.manual_seed(42)
        for is_play, prior_init in ((True, 0.0), (True, 10.0), (False, 0.0)):
            head = SubsetScorerHead(
                d_model=64, hidden_dim=32, is_play=is_play, play_score_prior_init=prior_init
            )
            b, h_slots, m = 5, 8, 12
            cls_ref = torch.randn(b, 64, requires_grad=True)
            hand_ref = torch.randn(b, h_slots, 64, requires_grad=True)
            cls_got = cls_ref.detach().clone().requires_grad_(True)
            hand_got = hand_ref.detach().clone().requires_grad_(True)
            hand_valid = torch.rand(b, h_slots) > 0.2
            masks = torch.randint(0, 1 << h_slots, (b, m), dtype=torch.long)
            feats = torch.randn(b, m, SUBSET_FEAT_DIM)
            counts = torch.tensor([0, 1, 5, m, 3], dtype=torch.long)

            # Reference 2-bmm implementation
            bit_pos = head._bit_pos[:h_slots]
            m_bin = ((masks.unsqueeze(-1) >> bit_pos) & 1).float()
            vh = hand_valid.float().unsqueeze(1)
            k_bin = vh * (1.0 - m_bin)
            sel_sum = torch.bmm(m_bin, head.sel_proj(hand_ref))
            keep_sum = torch.bmm(k_bin, head.keep_proj(hand_ref))
            ctx = head.cls_proj(cls_ref).unsqueeze(1)
            slot_idx = head._slot_idx[:, :m]
            counts_l = counts.reshape(-1, 1)
            valid_mask = slot_idx < counts_l
            col_max = feats.masked_fill(~valid_mask.unsqueeze(-1), -1.0e9).amax(dim=1, keepdim=True)
            col_max = torch.where((counts_l > 0).unsqueeze(-1), col_max, torch.zeros_like(col_max))
            diff = feats - col_max
            if is_play:
                diff = diff * head._play_scale
            rel_max = diff.clamp(-5.0, 0.0)
            is_col_max = ((feats >= col_max - 1.0e-6) & valid_mask.unsqueeze(-1)).float()
            phys = head.phys_proj(torch.cat([feats, rel_max, is_col_max], dim=-1))
            h = head.norm(sel_sum + keep_sum + ctx + phys)
            ref_logits = head.out(torch.nn.functional.gelu(head.ff(h))).squeeze(-1)
            if is_play and head.play_score_prior is not None:
                f0 = feats[..., 0]
                row_max = f0.masked_fill(~valid_mask, -1.0e9).amax(dim=1, keepdim=True)
                row_max = torch.where(
                    (counts_l > 0).reshape(-1, 1), row_max, torch.zeros_like(row_max)
                )
                sr = torch.exp((16.0 * (f0 - row_max)).clamp(min=-20.0, max=0.0))
                sr = torch.where(valid_mask, sr, torch.zeros_like(sr))
                ref_logits = ref_logits + head.play_score_prior * sr
            ref_logits = ref_logits.masked_fill(~valid_mask, -1.0e9)

            got_logits = head(cls_got, hand_got, hand_valid, masks, feats, counts)
            self.assertLessEqual(float((ref_logits - got_logits).abs().max().item()), 1e-5)

            w = torch.randn_like(ref_logits) * valid_mask.float()
            ref_loss = (ref_logits * w).sum()
            got_loss = (got_logits * w).sum()
            ref_params = list(head.parameters())
            ref_grads = torch.autograd.grad(
                ref_loss, [cls_ref, hand_ref, *ref_params], retain_graph=False
            )
            got_grads = torch.autograd.grad(
                got_loss, [cls_got, hand_got, *ref_params], retain_graph=False
            )
            for rg, gg in zip(ref_grads, got_grads, strict=False):
                self.assertLessEqual(float((rg - gg).abs().max().item()), 1e-5)

    def test_async_checkpoint_saver_serialized_atomic_roundtrip(self) -> None:
        import torch

        from balatro_fsd.training.checkpoint import (
            AsyncCheckpointSaver,
            load_token_checkpoint,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=64,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
        )
        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 64,
            "obs_version": "v9_all_deck",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
        }
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "ckpt.pt"
            saver = AsyncCheckpointSaver()
            try:
                saver.submit(
                    out_path, model, cfg, {"step": 1}, {"cycle": 1}, cycle=1, global_cycle=1
                )
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(1.0)
                        break
                saver.submit(
                    out_path, model, cfg, {"step": 2}, {"cycle": 2}, cycle=2, global_cycle=2
                )
            finally:
                saver.close()
            # No leftover temp files
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["ckpt.pt"])
            loaded_model, _lcfg, lstats, _vmean, _vstd, lostate = load_token_checkpoint(
                out_path, device=torch.device("cpu")
            )
            self.assertEqual(lstats["step"], 2)
            self.assertEqual(lostate["cycle"], 2)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v.cpu(), loaded_model.state_dict()[k].cpu()))

    def test_eval_pre_and_staleness_no_teacher_and_hl_gauss_parity(self) -> None:
        import numpy as np
        import torch
        import torch.nn.functional as F

        from balatro_fsd.training.policy_math import (
            hl_gauss_cross_entropy_loss,
            hl_gauss_target_probs,
        )
        from balatro_fsd.training.ppo_trainer import eval_pre_and_staleness
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )

        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=64,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            critic_num_bins=51,
        )
        bsz = 12
        buf = TokenRolloutBuffer(
            capacity=bsz, enable_subset_scorer=True, pointer_mode=True, obs_version="v9_all_deck"
        )
        buf.size = bsz
        buf.global_feats[:] = rng.standard_normal(buf.global_feats.shape).astype(np.float32)
        for name in buf.groups:
            buf.groups[name][:] = rng.standard_normal(buf.groups[name].shape).astype(np.float32)
        buf.cat_ids[:] = 0
        buf.pad_mask[:] = False
        buf.action_type_mask[:] = True
        buf.entity_mask[:] = True
        buf.actions[:] = np.array([3, 4, 5, 8, 0, 13] * 2, dtype=np.int64)
        buf.phase_idx[:] = np.array([1, 1, 3, 3, 0, 4] * 2, dtype=np.int64)
        buf.pointer_entity_slots[:] = rng.integers(0, POINTER_ENTITY_SEQ_LEN, size=bsz)
        buf.card_active[:] = 0
        buf.log_probs[:] = -2.0
        buf.subset_counts[:] = 4
        buf.subset_masks[:, :4] = np.array([1, 2, 4, 8], dtype=np.uint16)
        buf.subset_feats[:, :4, :] = rng.standard_normal((bsz, 4, SUBSET_FEAT_DIM)).astype(
            np.float16
        )
        buf.subset_chosen[:] = 1
        targets = rng.uniform(0.0, 1.0, size=bsz).astype(np.float32)
        args = SimpleNamespace(enable_subset_scorer=True, clip_range=0.2)
        dev = torch.device("cpu")
        staged = buf.stage_compact_tensors(
            device=dev, include_privileged=False, include_teacher=False
        )
        self.assertIsNotNone(staged)
        assert staged is not None
        self.assertNotIn("action_mask", staged)
        self.assertNotIn("teacher_type_log_probs", staged)
        m_no_t, s_no_t = eval_pre_and_staleness(
            model,
            buf,
            targets,
            value_std=1.0,
            device=dev,
            args=args,
            batch_size=5,
            staged=staged,
            has_teacher=False,
        )
        self.assertEqual(m_no_t["overall"]["kl_t1"], 0.0)
        self.assertEqual(m_no_t["overall"]["kl_t15"], 0.0)
        self.assertEqual(s_no_t["staleness_rows"], bsz)

        # HL-Gauss precomputed targets parity
        v_logits = torch.randn(bsz, 51)
        ret_t = torch.from_numpy(targets)
        ref_hl = hl_gauss_cross_entropy_loss(v_logits, ret_t, num_bins=51)
        hl_all = hl_gauss_target_probs(ret_t, num_bins=51)
        got_hl = -(hl_all * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1).mean()
        self.assertLessEqual(float((ref_hl - got_hl).abs().item()), 1e-6)

    def test_native_token_tensors_single_h2d_matches_flat_group_arrays(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.policy_math import flat_group_arrays, native_token_tensors
        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            GLOBAL_TOKEN_DIM_V9,
            GROUP_FLAT_DIM_V8,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        rng = np.random.default_rng(11)
        bsz = 6
        g_np = rng.standard_normal((bsz, GLOBAL_TOKEN_DIM_V9)).astype(np.float32)
        grp_np = rng.standard_normal((bsz, GROUP_FLAT_DIM_V8)).astype(np.float32)
        cat_np = rng.integers(0, 10, size=(bsz, ENTITY_SLOTS * NUM_CAT_FIELDS), dtype=np.int32)
        pad_np = rng.integers(0, 2, size=(bsz, TOKEN_SEQ_LEN), dtype=np.uint8)
        _g, groups, _cats, _pad = native_token_tensors(
            g_np, grp_np, cat_np, pad_np, device=torch.device("cpu"), obs_version="v9_all_deck"
        )
        ref_groups = flat_group_arrays(grp_np, obs_version="v9_all_deck")
        for ref, got in zip(ref_groups, groups, strict=False):
            self.assertTrue(np.array_equal(ref, got.numpy()))


if __name__ == "__main__":
    unittest.main()
