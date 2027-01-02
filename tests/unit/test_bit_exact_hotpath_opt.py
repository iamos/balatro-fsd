"""CPU-only equivalence and state_dict invariance tests for hot-path optimizations."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
NON_PERSISTENT_BUFFER_SUFFIXES = (
    "_bit_pos",
    "_slot_idx",
    "_play_scale",
    "_ctx_idx",
    "_card_bit_pos",
    "_hand_bit_weights",
)


def _reference_subset_forward(head, cls_out, hand_out, hand_valid, masks, feats, counts):
    import torch

    b, m, _ = feats.shape
    h_slots = hand_out.shape[1]
    dtype = hand_out.dtype
    device = hand_out.device
    masks_l = masks.to(device=device, dtype=torch.long)
    bit_pos = torch.arange(h_slots, device=device, dtype=torch.long)
    m_bin = ((masks_l.unsqueeze(-1) >> bit_pos) & 1).to(dtype=dtype)
    valid_hand = hand_valid.to(device=device, dtype=dtype).unsqueeze(1)
    k_bin = valid_hand * (1.0 - m_bin)
    hand_h = hand_out.to(dtype=dtype)
    sel_sum = torch.bmm(m_bin, head.sel_proj(hand_h))
    keep_sum = torch.bmm(k_bin, head.keep_proj(hand_h))
    ctx = head.cls_proj(cls_out.to(dtype=dtype)).unsqueeze(1)
    feats_d = feats.to(device=device, dtype=dtype)
    slot_idx = torch.arange(m, device=device).unsqueeze(0)
    counts_l = counts.to(device=device, dtype=torch.long).reshape(-1, 1)
    valid_mask = slot_idx < counts_l
    neg_fill = torch.finfo(dtype).min
    col_max = feats_d.masked_fill(~valid_mask.unsqueeze(-1), neg_fill).amax(dim=1, keepdim=True)
    col_max = torch.where(
        (counts_l > 0).unsqueeze(-1),
        col_max,
        torch.zeros_like(col_max),
    )
    diff = feats_d - col_max
    if head.is_play:
        scale = torch.ones(head.feat_dim, device=device, dtype=dtype)
        scale[0] = 20.0
        diff = diff * scale
    rel_max = diff.clamp(-5.0, 0.0)
    is_col_max = ((feats_d >= col_max - 1.0e-6) & valid_mask.unsqueeze(-1)).to(dtype=dtype)
    phys_in = torch.cat([feats_d, rel_max, is_col_max], dim=-1)
    phys = head.phys_proj(phys_in)
    h = head.norm(sel_sum + keep_sum + ctx + phys)
    logits = head.out(torch.nn.functional.gelu(head.ff(h))).squeeze(-1)
    if head.is_play and head.play_score_prior is not None:
        f0 = feats_d[..., 0].float()
        row_max = f0.masked_fill(~valid_mask, -1.0e9).amax(dim=1, keepdim=True)
        row_max = torch.where(
            (counts_l > 0).reshape(-1, 1),
            row_max,
            torch.zeros_like(row_max),
        )
        score_ratio = torch.exp((16.0 * (f0 - row_max)).clamp(min=-20.0, max=0.0))
        score_ratio = torch.where(valid_mask, score_ratio, torch.zeros_like(score_ratio))
        logits = logits + (head.play_score_prior.float() * score_ratio).to(
            device=logits.device, dtype=logits.dtype
        )
    return logits.masked_fill(~valid_mask, -1.0e9)


def _reference_card_target_terms(
    model,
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
):
    import torch
    import torch.nn.functional as F

    from balatro_fsd.training.token_model import (
        POINTER_CARD_MAX_STEPS,
        POINTER_CARD_STOP_INDEX,
    )

    device = encoded.device
    bsz = encoded.shape[0]
    active, allowed, forced, min_k, max_k, q_base, hand_key, hand_val = model._pointer_card_meta(
        encoded,
        hand_out,
        chosen_action_type,
        chosen_entity_slot,
        card_active,
        card_min,
        card_max,
        card_allowed,
        card_forced,
    )
    hand_valid_bits = model._hand_valid_bits(pad_mask, model._hand_start, 16)
    target_bits = target_hand_mask.to(device=device, dtype=torch.long).reshape(-1) & 0xFFFF
    target_bits = torch.where(active, target_bits, torch.zeros_like(target_bits))

    bit_pos = torch.arange(16, dtype=torch.long, device=device)
    selected_mat = ((target_bits.unsqueeze(1) >> bit_pos.unsqueeze(0)) & 1) == 1
    count_raw = selected_mat.long().sum(dim=1)
    forced_slot = torch.full((bsz,), -1, dtype=torch.long, device=device)
    for i in range(16):
        forced_slot = torch.where(
            (forced & (1 << i)) != 0,
            torch.full_like(forced_slot, i),
            forced_slot,
        )
    forced_safe = forced_slot.clamp(0, 15)
    has_forced = (forced_slot >= 0) & (
        (target_bits & torch.bitwise_left_shift(torch.ones_like(target_bits), forced_safe)) != 0
    )
    slots = torch.full(
        (bsz, POINTER_CARD_MAX_STEPS),
        POINTER_CARD_STOP_INDEX,
        dtype=torch.long,
        device=device,
    )
    if bool(has_forced.any()):
        slots[has_forced, 0] = forced_slot[has_forced]
    first_mat = has_forced.unsqueeze(1) & (bit_pos.unsqueeze(0) == forced_safe.unsqueeze(1))
    others = selected_mat & ~first_mat
    rank = others.long().cumsum(dim=1) - 1 + has_forced.long().unsqueeze(1)
    for i in range(16):
        ok = others[:, i] & (rank[:, i] >= 0) & (rank[:, i] < POINTER_CARD_MAX_STEPS)
        if bool(ok.any()):
            slots[ok, rank[ok, i]] = i

    row_index = torch.arange(bsz, device=device)
    selected_bits = torch.zeros(bsz, dtype=torch.long, device=device)
    chosen_count = torch.zeros(bsz, dtype=torch.long, device=device)
    prev_sum = torch.zeros((bsz, model.d_model), dtype=q_base.dtype, device=device)
    total_logp = torch.zeros(bsz, dtype=torch.float32, device=device)
    total_ent = torch.zeros(bsz, dtype=torch.float32, device=device)
    for t in range(POINTER_CARD_MAX_STEPS):
        step_active = (
            active & (t < max_k) & ((t < count_raw) | ((t == count_raw) & (count_raw < max_k)))
        )
        choice_mask = model._pointer_card_choice_mask(
            selected_bits,
            chosen_count,
            allowed,
            forced,
            min_k,
            max_k,
            hand_valid_bits,
            step_active,
        )
        logits = model._pointer_card_step_logits(q_base, prev_sum, hand_key, t).float()
        logits = logits.masked_fill(~choice_mask, -1e9)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        tgt = slots[:, t].clamp(0, POINTER_CARD_STOP_INDEX)
        lp_t = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
        ent_t = -(probs * log_probs).sum(dim=-1)
        active_f = step_active.to(dtype=torch.float32)
        total_logp = total_logp + lp_t * active_f
        total_ent = total_ent + ent_t * active_f
        take_slot = step_active & (tgt < 16)
        bit = torch.bitwise_left_shift(torch.ones_like(tgt), tgt.clamp(0, 15))
        selected_bits = selected_bits | torch.where(take_slot, bit, torch.zeros_like(bit))
        chosen_count = chosen_count + take_slot.long()
        gathered = hand_val[row_index, tgt.clamp(0, 15)]
        prev_sum = prev_sum + torch.where(
            take_slot.unsqueeze(1), gathered.to(dtype=prev_sum.dtype), 0.0
        )
    return total_logp * active.float(), total_ent * active.float()


@unittest.skipUnless(HAS_TORCH, "torch required")
class BitExactHotpathOptTest(unittest.TestCase):
    def test_state_dict_keys_invariant_for_4l_pointer_v8(self) -> None:
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        m0 = BalatroEntityTokenTransformer(
            d_model=256,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=0.0,
            obs_version="v8_physics",
            use_privileged_critic=False,
        )
        m1 = BalatroEntityTokenTransformer(
            d_model=256,
            nhead=4,
            num_layers=4,
            dim_feedforward=1024,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=10.0,
            obs_version="v8_physics",
            use_privileged_critic=False,
        )
        keys0 = list(m0.state_dict().keys())
        keys1 = list(m1.state_dict().keys())
        self.assertEqual(len(keys0), 165)
        self.assertEqual(len(keys1), 166)
        self.assertEqual(set(keys1) - set(keys0), {"play_scorer.play_score_prior"})
        for key in keys0 + keys1:
            for suffix in NON_PERSISTENT_BUFFER_SUFFIXES:
                self.assertFalse(
                    key.endswith(suffix),
                    f"non-persistent buffer leaked into state_dict: {key}",
                )

    def test_cached_buffers_cpu_bit_exact_forward_and_grad(self) -> None:
        import copy

        import torch

        from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, TOKEN_SEQ_LEN
        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )

        torch.manual_seed(17)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=10.0,
            obs_version="v8_physics",
            use_privileged_critic=True,
        )
        ref_play = copy.deepcopy(model.play_scorer)
        ref_disc = copy.deepcopy(model.disc_scorer)
        use_priv = True
        bsz = 6
        m_slots = 12
        gen = torch.Generator(device="cpu").manual_seed(23)
        global_feats = torch.randn(bsz, model.global_token_dim, generator=gen)
        groups = [
            torch.randn(bsz, model.group_max_slots[name], model.group_dims[name], generator=gen)
            for name in model.token_groups
        ]
        cat_ids = torch.zeros(bsz, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
        pad = torch.ones(bsz, TOKEN_SEQ_LEN, dtype=torch.bool)
        pad[:, 0] = False
        pad[:, 1:6] = False
        pad[:, 27:29] = False
        pad[:, 39:41] = False
        priv = torch.randn(bsz, model.priv_dim, generator=gen) if use_priv else None
        masks = torch.randint(0, 31, (bsz, m_slots), generator=gen, dtype=torch.long)
        feats = torch.randn(bsz, m_slots, SUBSET_FEAT_DIM, generator=gen)
        counts = torch.tensor([0, 3, 12, 1, 7, 5], dtype=torch.long)

        # SubsetScorerHead exact parity vs reference (forward + backward).
        cls_out, hand_out, hand_pad_mask, _, _ = model.encode_hand_context(
            global_feats, groups, cat_ids, pad
        )
        hand_valid = ~hand_pad_mask
        cls_ref = cls_out.detach().clone().requires_grad_(True)
        hand_ref = hand_out.detach().clone().requires_grad_(True)
        cls_opt = cls_out.detach().clone().requires_grad_(True)
        hand_opt = hand_out.detach().clone().requires_grad_(True)

        p_ref = _reference_subset_forward(
            ref_play, cls_ref, hand_ref, hand_valid, masks, feats, counts
        )
        d_ref = _reference_subset_forward(
            ref_disc, cls_ref, hand_ref, hand_valid, masks, feats, counts
        )
        p_opt = model.play_scorer(cls_opt, hand_opt, hand_valid, masks, feats, counts)
        d_opt = model.disc_scorer(cls_opt, hand_opt, hand_valid, masks, feats, counts)

        self.assertLessEqual((p_opt - p_ref).abs().max().item(), 1e-5)
        self.assertLessEqual((d_opt - d_ref).abs().max().item(), 1e-5)

        valid_m = torch.arange(m_slots).unsqueeze(0) < counts.unsqueeze(1)
        (p_ref[valid_m].sum() + d_ref[valid_m].sum()).backward()
        (p_opt[valid_m].sum() + d_opt[valid_m].sum()).backward()
        self.assertLessEqual((cls_opt.grad - cls_ref.grad).abs().max().item(), 1e-5)
        self.assertLessEqual((hand_opt.grad - hand_ref.grad).abs().max().item(), 1e-5)
        for (n1, p1), (n2, p2) in zip(
            model.play_scorer.named_parameters(),
            ref_play.named_parameters(),
            strict=False,
        ):
            self.assertEqual(n1, n2)
            self.assertLessEqual((p1.grad - p2.grad).abs().max().item(), 1e-5)
        for (n1, p1), (n2, p2) in zip(
            model.disc_scorer.named_parameters(),
            ref_disc.named_parameters(),
            strict=False,
        ):
            self.assertEqual(n1, n2)
            self.assertLessEqual((p1.grad - p2.grad).abs().max().item(), 1e-5)

        # Full model forward+backward finite check with privileged critic=True.
        model.zero_grad(set_to_none=True)
        out = model(
            global_feats,
            groups,
            cat_ids,
            pad,
            privileged=priv,
            play_masks=masks,
            play_feats=feats,
            play_counts=counts,
            disc_masks=masks,
            disc_feats=feats,
            disc_counts=counts,
        )
        loss = (
            out["policy_logits"].sum()
            + out["value"].sum()
            + out["play_subset_logits"][valid_m].sum()
            + out["disc_subset_logits"][valid_m].sum()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())

    def test_cached_buffers_both_critic_modes_exact(self) -> None:
        import copy

        import torch

        from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, TOKEN_SEQ_LEN
        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )

        for use_priv in (False, True):
            torch.manual_seed(31)
            model = BalatroEntityTokenTransformer(
                d_model=64,
                nhead=2,
                num_layers=1,
                dim_feedforward=128,
                dropout=0.0,
                policy_head_mode="pointer_v1",
                enable_subset_scorer=True,
                play_score_prior_init=10.0,
                obs_version="v8_physics",
                use_privileged_critic=use_priv,
            )
            bsz = 4
            m_slots = 8
            gen = torch.Generator(device="cpu").manual_seed(37)
            global_feats = torch.randn(bsz, model.global_token_dim, generator=gen)
            groups = [
                torch.randn(
                    bsz,
                    model.group_max_slots[name],
                    model.group_dims[name],
                    generator=gen,
                )
                for name in model.token_groups
            ]
            cat_ids = torch.zeros(bsz, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
            pad = torch.ones(bsz, TOKEN_SEQ_LEN, dtype=torch.bool)
            pad[:, 0] = False
            pad[:, 1:6] = False
            masks = torch.randint(0, 31, (bsz, m_slots), generator=gen, dtype=torch.long)
            feats = torch.randn(bsz, m_slots, SUBSET_FEAT_DIM, generator=gen)
            counts = torch.tensor([0, 4, 8, 2], dtype=torch.long)
            ref_play = copy.deepcopy(model.play_scorer)
            cls_out, hand_out, hand_pad_mask, _, _ = model.encode_hand_context(
                global_feats, groups, cat_ids, pad
            )
            p_ref = _reference_subset_forward(
                ref_play, cls_out, hand_out, ~hand_pad_mask, masks, feats, counts
            )
            p_opt = model.play_scorer(cls_out, hand_out, ~hand_pad_mask, masks, feats, counts)
            self.assertLessEqual((p_opt - p_ref).abs().max().item(), 1e-5)

    def test_pointer_card_target_active_slice_and_zero_sync(self) -> None:
        import copy

        import torch

        from balatro_fsd.training.token_encoder import TOKEN_SEQ_LEN
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(41)
        model_opt = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
        )
        model_ref = copy.deepcopy(model_opt)

        bsz = 10
        gen = torch.Generator(device="cpu").manual_seed(43)
        encoded_base = torch.randn(bsz, TOKEN_SEQ_LEN, 64, generator=gen)
        hand_base = encoded_base[:, 1:17, :].contiguous()
        pad = torch.ones(bsz, TOKEN_SEQ_LEN, dtype=torch.bool)
        pad[:, 0] = False
        pad[:, 1:9] = False
        pad[:, 27:31] = False
        pad[:, 39:44] = False

        # Case (a): zero active rows -> exact 0.0.
        actions_zero = torch.full((bsz,), 3, dtype=torch.long)
        slots_zero = torch.zeros(bsz, dtype=torch.long)
        targets_zero = torch.zeros(bsz, dtype=torch.long)
        c_active = torch.zeros(bsz, 9, dtype=torch.long)
        c_min = torch.zeros(bsz, 9, dtype=torch.long)
        c_max = torch.zeros(bsz, 9, dtype=torch.long)
        c_allowed = torch.zeros(bsz, 9, dtype=torch.long)
        c_forced = torch.zeros(bsz, 9, dtype=torch.long)

        lp_o, ent_o = model_opt._pointer_card_target_terms(
            encoded_base,
            hand_base,
            pad,
            actions_zero,
            slots_zero,
            targets_zero,
            c_active,
            c_min,
            c_max,
            c_allowed,
            c_forced,
        )
        lp_r, ent_r = _reference_card_target_terms(
            model_ref,
            encoded_base,
            hand_base,
            pad,
            actions_zero,
            slots_zero,
            targets_zero,
            c_active,
            c_min,
            c_max,
            c_allowed,
            c_forced,
        )
        self.assertEqual((lp_o - lp_r).abs().max().item(), 0.0)
        self.assertEqual((ent_o - ent_r).abs().max().item(), 0.0)

        # Case (b): mixed active/inactive, forced single & multi-bit, 1/2/3-card & STOP.
        actions = torch.tensor([3, 15, 4, 11, 15, 5, 11, 15, 10, 15], dtype=torch.long)
        slots = torch.tensor([0, 27, 0, 39, 28, 31, 41, 30, 0, 29], dtype=torch.long)
        targets = torch.tensor(
            [0, 0b00110, 0, 0b0101, 0b10111, 0, 0b0001, 0b01100, 0, 0b00001], dtype=torch.long
        )

        # Row 1: slot 27 (meta 0), min=1, max=2, allowed 0..4, 2 cards -> no STOP
        c_active[1, 0], c_min[1, 0], c_max[1, 0], c_allowed[1, 0] = 1, 1, 2, 0b11111
        # Row 3: slot 39 (meta 4), forced bit 2, min=2, max=3, allowed 0..5, 2 cards -> STOP
        c_active[3, 4], c_min[3, 4], c_max[3, 4], c_allowed[3, 4], c_forced[3, 4] = (
            1,
            2,
            3,
            0b111111,
            0b00100,
        )
        # Row 4: slot 28 (meta 1), multi-bit forced (bits 1 and 4), min=2, max=4, 4 cards
        c_active[4, 1], c_min[4, 1], c_max[4, 1], c_allowed[4, 1], c_forced[4, 1] = (
            1,
            2,
            4,
            0b111111,
            0b10010,
        )
        # Row 6: slot 41 (meta 6), min=1, max=3, 1 card -> STOP
        c_active[6, 6], c_min[6, 6], c_max[6, 6], c_allowed[6, 6] = 1, 1, 3, 0b01111
        # Row 7: slot 30 (meta 3), min=2, max=2, 2 cards
        c_active[7, 3], c_min[7, 3], c_max[7, 3], c_allowed[7, 3] = 1, 2, 2, 0b111111
        # Row 9: slot 29 (meta 2), card_active=0 -> should stay inactive!
        c_active[9, 2] = 0

        enc_opt = encoded_base.clone().requires_grad_(True)
        hand_opt = hand_base.clone().requires_grad_(True)
        enc_ref = encoded_base.clone().requires_grad_(True)
        hand_ref = hand_base.clone().requires_grad_(True)

        lp_o, ent_o = model_opt._pointer_card_target_terms(
            enc_opt,
            hand_opt,
            pad,
            actions,
            slots,
            targets,
            c_active,
            c_min,
            c_max,
            c_allowed,
            c_forced,
        )
        lp_r, ent_r = _reference_card_target_terms(
            model_ref,
            enc_ref,
            hand_ref,
            pad,
            actions,
            slots,
            targets,
            c_active,
            c_min,
            c_max,
            c_allowed,
            c_forced,
        )
        self.assertTrue(torch.allclose(lp_o, lp_r, atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(ent_o, ent_r, atol=1e-6, rtol=1e-5))

        (lp_o.sum() + ent_o.sum()).backward()
        (lp_r.sum() + ent_r.sum()).backward()
        self.assertTrue(torch.allclose(enc_opt.grad, enc_ref.grad, atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(hand_opt.grad, hand_ref.grad, atol=1e-6, rtol=1e-5))
        for (n1, p1), (n2, p2) in zip(
            model_opt.named_parameters(),
            model_ref.named_parameters(),
            strict=False,
        ):
            self.assertEqual(n1, n2)
            self.assertEqual(p1.grad is None, p2.grad is None, f"grad mismatch for {n1}")
            if p1.grad is not None:
                self.assertTrue(
                    torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5),
                    f"grad diff for {n1}: {(p1.grad - p2.grad).abs().max().item()}",
                )

    def test_sparse_subset_log_prob_and_entropy_cpu(self) -> None:
        import copy

        import torch

        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )
        from balatro_fsd.training.token_online import (
            subset_entropy,
            subset_select_log_prob,
        )

        mod = _load_train_module()
        torch.manual_seed(53)
        model_opt = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=10.0,
            obs_version="v8_physics",
        )
        model_ref = copy.deepcopy(model_opt)

        bsz = 12
        m_slots = 16
        gen = torch.Generator(device="cpu").manual_seed(59)
        cls_base = torch.randn(bsz, 64, generator=gen)
        hand_base = torch.randn(bsz, 16, 64, generator=gen)
        hand_pad = torch.zeros(bsz, 16, dtype=torch.bool)
        hand_pad[:, 8:] = True
        actions = torch.tensor([3, 10, 4, 3, 5, 4, 15, 3, 4, 0, 11, 3], dtype=torch.long)
        masks = torch.randint(0, 255, (bsz, m_slots), generator=gen, dtype=torch.long)
        feats = torch.randn(bsz, m_slots, SUBSET_FEAT_DIM, generator=gen)
        counts = torch.tensor([6, 0, 10, 0, 5, 16, 4, 1, 8, 0, 3, 12], dtype=torch.long)
        chosen = torch.tensor([2, 0, 7, 0, 0, 15, 0, 0, 3, 0, 0, 5], dtype=torch.long)

        # Zero active edge case.
        no_combat = torch.full((bsz,), 10, dtype=torch.long)
        lp_z, ent_z = mod._sparse_subset_log_prob_and_entropy(
            model=model_opt,
            cls_out=cls_base,
            hand_out=hand_base,
            hand_pad_mask=hand_pad,
            actions=no_combat,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
        )
        self.assertEqual(lp_z.abs().max().item(), 0.0)
        self.assertEqual(ent_z.abs().item(), 0.0)

        # Mixed active/inactive case (forward + backward).
        cls_opt = cls_base.clone().requires_grad_(True)
        hand_opt = hand_base.clone().requires_grad_(True)
        cls_ref = cls_base.clone().requires_grad_(True)
        hand_ref = hand_base.clone().requires_grad_(True)

        lp_o, ent_o = mod._sparse_subset_log_prob_and_entropy(
            model=model_opt,
            cls_out=cls_opt,
            hand_out=hand_opt,
            hand_pad_mask=hand_pad,
            actions=actions,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
        )
        hv = ~hand_pad
        p_logits_r = model_ref.play_scorer(cls_ref, hand_ref, hv, masks, feats, counts).float()
        d_logits_r = model_ref.disc_scorer(cls_ref, hand_ref, hv, masks, feats, counts).float()
        lp_r = subset_select_log_prob(p_logits_r, d_logits_r, actions, chosen, counts, counts)
        p_ent = subset_entropy(p_logits_r, counts)
        d_ent = subset_entropy(d_logits_r, counts)
        row_ent = torch.where(
            actions == 3, p_ent, torch.where(actions == 4, d_ent, torch.zeros_like(p_ent))
        )
        active_rows = ((actions == 3) | (actions == 4)) & (counts > 0)
        ent_r = (row_ent * active_rows.to(row_ent.dtype)).sum() / (
            active_rows.to(row_ent.dtype).sum().clamp(min=1.0)
        )

        self.assertTrue(torch.allclose(lp_o, lp_r, atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(ent_o, ent_r, atol=1e-6, rtol=1e-5))

        (lp_o.sum() + 0.1 * ent_o).backward()
        (lp_r.sum() + 0.1 * ent_r).backward()
        self.assertTrue(torch.allclose(cls_opt.grad, cls_ref.grad, atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(hand_opt.grad, hand_ref.grad, atol=1e-6, rtol=1e-5))
        for (n1, p1), (n2, p2) in zip(
            model_opt.play_scorer.named_parameters(),
            model_ref.play_scorer.named_parameters(),
            strict=False,
        ):
            self.assertEqual(n1, n2)
            self.assertTrue(
                torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5),
                f"play_scorer grad diff {n1}: {(p1.grad - p2.grad).abs().max().item()}",
            )
        for (n1, p1), (n2, p2) in zip(
            model_opt.disc_scorer.named_parameters(),
            model_ref.disc_scorer.named_parameters(),
            strict=False,
        ):
            self.assertEqual(n1, n2)
            self.assertTrue(
                torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5),
                f"disc_scorer grad diff {n1}: {(p1.grad - p2.grad).abs().max().item()}",
            )

    def test_sparse_rollout_subset_sampling_matches_rng_order(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_model import (
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )
        from balatro_fsd.training.token_online import sample_subset_selection

        mod = _load_train_module()
        torch.manual_seed(61)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=10.0,
            obs_version="v8_physics",
        )
        model.eval()
        bsz = 10
        m_slots = 12
        gen_data = torch.Generator(device="cpu").manual_seed(67)
        cls_out = torch.randn(bsz, 64, generator=gen_data)
        hand_out = torch.randn(bsz, 16, 64, generator=gen_data)
        hand_pad = torch.zeros(bsz, 16, dtype=torch.bool)
        hand_pad[:, 7:] = True
        actions = torch.tensor([3, 10, 4, 3, 5, 4, 3, 0, 4, 3], dtype=torch.long)
        p_masks = np.random.default_rng(71).integers(0, 127, size=(bsz, m_slots), dtype=np.uint16)
        p_feats = (
            np.random.default_rng(73)
            .standard_normal((bsz, m_slots, SUBSET_FEAT_DIM))
            .astype(np.float32)
        )
        p_counts = np.array([6, 0, 4, 9, 0, 2, 0, 1, 5, 12], dtype=np.int32)
        d_masks = np.random.default_rng(79).integers(0, 127, size=(bsz, m_slots), dtype=np.uint16)
        d_feats = (
            np.random.default_rng(83)
            .standard_normal((bsz, m_slots, SUBSET_FEAT_DIM))
            .astype(np.float32)
        )
        d_counts = np.array([3, 0, 8, 2, 0, 5, 0, 1, 0, 4], dtype=np.int32)

        with torch.no_grad():
            g_ref = torch.Generator(device="cpu").manual_seed(999)
            g_opt = torch.Generator(device="cpu").manual_seed(999)
            p_logits = model.play_scorer(
                cls_out,
                hand_out,
                ~hand_pad,
                torch.from_numpy(p_masks.astype(np.int64)),
                torch.from_numpy(p_feats),
                torch.from_numpy(p_counts.astype(np.int64)),
            )
            d_logits = model.disc_scorer(
                cls_out,
                hand_out,
                ~hand_pad,
                torch.from_numpy(d_masks.astype(np.int64)),
                torch.from_numpy(d_feats),
                torch.from_numpy(d_counts.astype(np.int64)),
            )
            idx_r, lp_r = sample_subset_selection(
                play_logits=p_logits,
                disc_logits=d_logits,
                macro_actions=actions,
                play_counts=p_counts,
                disc_counts=d_counts,
                generator=g_ref,
            )
            idx_o, lp_o = mod._score_and_select_active_subsets(
                model=model,
                cls_out=cls_out,
                hand_out=hand_out,
                hand_pad_mask=hand_pad,
                actions_cpu=actions,
                play_masks_np=p_masks,
                play_feats_np=p_feats,
                play_counts_np=p_counts,
                disc_masks_np=d_masks,
                disc_feats_np=d_feats,
                disc_counts_np=d_counts,
                action_mode="sample",
                generator=g_opt,
                device=torch.device("cpu"),
            )
            np.testing.assert_array_equal(idx_o, idx_r)
            self.assertTrue(torch.allclose(lp_o, lp_r, atol=1e-6, rtol=1e-5))
            self.assertTrue(torch.equal(g_opt.get_state(), g_ref.get_state()))

            # Argmax mode parity.
            idx_arg_o, lp_arg_o = mod._score_and_select_active_subsets(
                model=model,
                cls_out=cls_out,
                hand_out=hand_out,
                hand_pad_mask=hand_pad,
                actions_cpu=actions,
                play_masks_np=p_masks,
                play_feats_np=p_feats,
                play_counts_np=p_counts,
                disc_masks_np=d_masks,
                disc_feats_np=d_feats,
                disc_counts_np=d_counts,
                action_mode="argmax",
                generator=None,
                device=torch.device("cpu"),
            )
            idx_arg_r = np.zeros(bsz, dtype=np.int64)
            for row in np.nonzero(actions.numpy() == 3)[0]:
                if p_counts[row] > 0:
                    idx_arg_r[row] = int(p_logits[row, : p_counts[row]].argmax())
            for row in np.nonzero(actions.numpy() == 4)[0]:
                if d_counts[row] > 0:
                    idx_arg_r[row] = int(d_logits[row, : d_counts[row]].argmax())
            np.testing.assert_array_equal(idx_arg_o, idx_arg_r)
            self.assertEqual(lp_arg_o.abs().max().item(), 0.0)

    def test_phase3a_sparse_pointer_entity_and_skip_cpu_and_mps(self) -> None:
        import torch

        from balatro_fsd.training.policy_math import pointer_entity_log_prob_and_entropy
        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM_V8,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
            BalatroEntityTokenTransformer,
        )

        devices = [torch.device("cpu")]
        if torch.backends.mps.is_available():
            devices.append(torch.device("mps"))

        torch.manual_seed(91)
        bsz = 16
        g_cpu = torch.randn(bsz, GLOBAL_TOKEN_DIM_V8)
        groups_cpu = [
            torch.randn(bsz, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name]) for name in TOKEN_GROUPS
        ]
        cats_cpu = torch.zeros(bsz, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
        pad_cpu = torch.zeros(bsz, TOKEN_SEQ_LEN, dtype=torch.bool)
        em_cpu = torch.ones(bsz, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN, dtype=torch.bool)
        at_cpu = torch.tensor(
            [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 8], dtype=torch.long
        )
        slot_cpu = torch.tensor([0, 0, 0, 1, 2, 3, 4, 0, 0, 5, 0, 6, 7, 8, 0, 2], dtype=torch.long)

        base = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
            use_privileged_critic=False,
        )
        base.eval()

        for dev in devices:
            model = base.to(dev)
            g = g_cpu.to(dev)
            groups = [x.to(dev) for x in groups_cpu]
            cats = cats_cpu.to(dev)
            pad = pad_cpu.to(dev)
            em = em_cpu.to(dev)
            at = at_cpu.to(dev)
            slot = slot_cpu.to(dev)
            with torch.no_grad():
                out_dense = model(g, groups, cats, pad, entity_mask=em)
                out_sparse = model(
                    g,
                    groups,
                    cats,
                    pad,
                    entity_mask=em,
                    chosen_action_type=at,
                    sparse_pointer_entity=True,
                )
                out_skip = model(g, groups, cats, pad, compute_pointer_entity=False)
            self.assertNotIn("pointer_entity_logits", out_skip)
            self.assertNotIn("pointer_entity_selected_logits", out_skip)
            tol = 1e-6 if dev.type == "cpu" else 1e-5
            self.assertLessEqual(
                (out_dense["policy_logits"] - out_skip["policy_logits"]).abs().max().item(),
                tol,
            )
            self.assertLessEqual((out_dense["value"] - out_skip["value"]).abs().max().item(), tol)
            lp_d, ent_d, use_d = pointer_entity_log_prob_and_entropy(
                out_dense["pointer_entity_logits"], em, at, slot
            )
            lp_s, ent_s, use_s = pointer_entity_log_prob_and_entropy(
                out_sparse["pointer_entity_selected_logits"], em, at, slot
            )
            self.assertTrue(torch.equal(use_d, use_s))
            self.assertLessEqual((lp_d - lp_s).abs().max().item(), tol)
            self.assertLessEqual((ent_d - ent_s).abs().max().item(), tol)
        base.to("cpu")

    def test_phase3a_gae_2d_phase_macro_mean_and_shared_hashes(self) -> None:
        import multiprocessing.shared_memory as shm_mod

        import numpy as np
        import torch

        from balatro_fsd.training.checkpoint import model_weight_hashes
        from balatro_fsd.training.policy_math import (
            compute_gae,
            compute_gae_2d,
            phase_macro_mean,
        )
        from balatro_fsd.training.shared_ring import (
            build_weight_layout,
            model_weight_hashes_from_shared,
            write_state_dict_to_shared,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        # L7: compute_gae_2d bit-exact vs scalar loop
        rng = np.random.default_rng(123)
        n_envs, steps = 16, 32
        rew = rng.standard_normal((n_envs, steps)).astype(np.float32)
        val = rng.standard_normal((n_envs, steps)).astype(np.float32)
        nval = rng.standard_normal((n_envs, steps)).astype(np.float32)
        done = rng.random((n_envs, steps)) < 0.1
        adv2, ret2 = compute_gae_2d(rew, val, done, nval, gamma=0.999, gae_lambda=0.95)
        for e in range(n_envs):
            a_ref, r_ref = compute_gae(
                rew[e], val[e], done[e], nval[e], gamma=0.999, gae_lambda=0.95
            )
            np.testing.assert_array_equal(adv2[e], a_ref)
            np.testing.assert_array_equal(ret2[e], r_ref)

        # L3: vectorized 6-phase phase_macro_mean vs unique reference
        torch.manual_seed(7)
        vals = torch.randn(64)
        phases = torch.tensor([0, 1, 3, 4] * 16, dtype=torch.long)
        got = phase_macro_mean(vals, phases)
        ref = torch.stack([vals[phases == p].mean() for p in (0, 1, 3, 4)]).mean()
        self.assertLessEqual((got - ref).abs().item(), 1e-6)

        # L6: model_weight_hashes_from_shared exact digest parity
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
            use_privileged_critic=False,
        )
        sd = dict(model.state_dict())
        layout = build_weight_layout(sd)
        shm = shm_mod.SharedMemory(create=True, size=int(layout["total_bytes"]))
        try:
            write_state_dict_to_shared(shm, layout, sd, generation=1)
            self.assertEqual(
                model_weight_hashes_from_shared(shm, layout, key_order=list(sd.keys())),
                model_weight_hashes(model),
            )
        finally:
            shm.close()
            shm.unlink()

    def test_phase3a_fused_eval_pre_and_staleness_matches_separate(self) -> None:
        from types import SimpleNamespace

        import numpy as np
        import torch

        from balatro_fsd.training.ppo_trainer import (
            compute_policy_staleness_kl,
            eval_pre_and_staleness,
        )
        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            evaluate_buffer,
        )
        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM_V8,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            TOKEN_GROUPS,
        )
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
            SUBSET_FEAT_DIM,
            BalatroEntityTokenTransformer,
        )

        torch.manual_seed(31)
        rng = np.random.default_rng(31)
        bsz = 16
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
            use_privileged_critic=False,
        )
        model.eval()
        buf = TokenRolloutBuffer(
            bsz,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v8_physics",
        )
        buf.size = bsz
        buf.global_feats[:] = rng.standard_normal((bsz, GLOBAL_TOKEN_DIM_V8)).astype(np.float32)
        for name in TOKEN_GROUPS:
            buf.groups[name][:] = rng.standard_normal(
                (bsz, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name])
            ).astype(np.float32)
        buf.cat_ids[:] = 0
        buf.pad_mask[:] = False
        buf.action_type_mask[:] = True
        buf.entity_mask[:] = True
        buf.actions[:] = np.array([3, 4, 5, 8, 0, 3, 4, 13] * 2, dtype=np.int64)
        buf.phase_idx[:] = np.array([1, 1, 3, 3, 0, 1, 1, 4] * 2, dtype=np.int64)
        buf.pointer_entity_slots[:] = rng.integers(0, POINTER_ENTITY_SEQ_LEN, size=bsz)
        buf.card_active[:] = 0
        buf.teacher_type_log_probs[:] = -np.log(POINTER_NUM_ACTION_TYPES)
        buf.log_probs[:] = -2.0
        buf.subset_counts[:] = 4
        buf.subset_masks[:, :4] = np.array([1, 2, 4, 8], dtype=np.uint16)
        buf.subset_feats[:, :4, :] = rng.standard_normal((bsz, 4, SUBSET_FEAT_DIM)).astype(
            np.float16
        )
        buf.subset_chosen[:] = 1
        targets = rng.standard_normal(bsz).astype(np.float32)
        args = SimpleNamespace(enable_subset_scorer=True, clip_range=0.2)
        dev = torch.device("cpu")
        staged = buf.stage_compact_tensors(device=dev, include_privileged=False)
        m_ref = evaluate_buffer(model, buf, targets, value_std=1.0, device=dev, batch_size=8)
        s_ref = compute_policy_staleness_kl(model, buf, device=dev, args=args, batch_size=8)
        m_got, s_got = eval_pre_and_staleness(
            model, buf, targets, value_std=1.0, device=dev, args=args, batch_size=8, staged=staged
        )
        self.assertEqual(m_got["overall"], m_ref["overall"])
        for k in ("staleness_kl", "staleness_max_abs_logp_diff", "staleness_clip_fraction"):
            self.assertAlmostEqual(s_got[k], s_ref[k], places=6)


def _load_train_module():

    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_hotpath_test", repo / "scripts" / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    unittest.main()
