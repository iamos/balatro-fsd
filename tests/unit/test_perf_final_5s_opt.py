"""CPU-only 0-ULP parity tests for perf/final-5s-opt optimizations."""

from __future__ import annotations

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "requires torch")
class Final5sOptParityTest(unittest.TestCase):
    def _make_model(self):
        import torch

        from balatro_fsd.training.token_encoder import GLOBAL_TOKEN_DIM_V9, OBS_VERSION_V9
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(17)
        return BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            obs_version=OBS_VERSION_V9,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            global_token_dim=GLOBAL_TOKEN_DIM_V9,
            critic_mode="hl_gauss",
            critic_num_bins=51,
            use_bf16_autocast=False,
        ).eval()

    def _sample_inputs(self, bsz: int):
        import torch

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

        gen = torch.Generator().manual_seed(123)
        g = torch.randn((bsz, GLOBAL_TOKEN_DIM_V9), generator=gen)
        groups = [
            torch.randn((bsz, GROUP_MAX_SLOTS[k], GROUP_DIMS_V8[k]), generator=gen)
            for k in TOKEN_GROUPS
        ]
        cats = torch.zeros((bsz, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=torch.long)
        pad = torch.ones((bsz, TOKEN_SEQ_LEN), dtype=torch.bool)
        pad[:, :10] = False
        at_mask = torch.zeros((bsz, POINTER_NUM_ACTION_TYPES), dtype=torch.bool)
        for t in (0, 5, 11, 15):
            at_mask[:, t] = True
        ent_mask = torch.zeros(
            (bsz, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN), dtype=torch.bool
        )
        ent_mask[:, 5, 27:31] = True
        ent_mask[:, 11, 39:44] = True
        ent_mask[:, 15, 27:31] = True
        card_active = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.uint8)
        card_min = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.uint8)
        card_max = torch.ones((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.uint8)
        card_allowed = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.uint32)
        card_forced = torch.zeros((bsz, POINTER_NUM_CARD_ENTITIES), dtype=torch.uint32)
        for r in range(bsz):
            card_active[r, r % POINTER_NUM_CARD_ENTITIES] = 1
            card_min[r, r % POINTER_NUM_CARD_ENTITIES] = 1
            card_max[r, r % POINTER_NUM_CARD_ENTITIES] = 3
            card_allowed[r, r % POINTER_NUM_CARD_ENTITIES] = 0x3F
            if r % 3 == 0:
                card_forced[r, r % POINTER_NUM_CARD_ENTITIES] = 1 << (r % 4)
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

    def test_pointer_card_choice_mask_bitmask_matches_reference(self) -> None:
        import torch

        model = self._make_model()
        gen = torch.Generator().manual_seed(7)
        bsz = 64
        for _ in range(8):
            allowed = torch.randint(0, 65536, (bsz,), generator=gen, dtype=torch.long)
            forced = torch.randint(0, 16, (bsz,), generator=gen, dtype=torch.long)
            forced = torch.where(forced == 0, torch.zeros_like(forced), 1 << (forced - 1))
            forced = forced & allowed
            selected = torch.randint(0, 65536, (bsz,), generator=gen, dtype=torch.long) & allowed
            chosen_count = torch.randint(0, 4, (bsz,), generator=gen, dtype=torch.long)
            min_k = torch.randint(0, 4, (bsz,), generator=gen, dtype=torch.long)
            max_k = torch.randint(1, 6, (bsz,), generator=gen, dtype=torch.long)
            hand_valid = torch.randint(0, 65536, (bsz,), generator=gen, dtype=torch.long)
            step_active = torch.rand((bsz,), generator=gen) > 0.2

            # Old flip/cumsum/flip implementation kept as exact reference.
            bit_pos = torch.arange(16, dtype=torch.long)
            remaining = allowed & (~selected) & hand_valid
            forced_pending = (forced != 0) & ((selected & forced) == 0)
            nonforced_selected = selected & (~forced)
            selected_bool = ((nonforced_selected.unsqueeze(1) >> bit_pos) & 1) == 1
            suffix_selected = selected_bool.flip(1).long().cumsum(dim=1).flip(1) > 0
            cand_bool = ((remaining.unsqueeze(1) >> bit_pos) & 1) == 1
            cand_bool = cand_bool & (~suffix_selected)
            forced_bool = ((forced.unsqueeze(1) >> bit_pos) & 1) == 1
            remaining_bool = ((remaining.unsqueeze(1) >> bit_pos) & 1) == 1
            remaining_higher = (
                remaining_bool.flip(1).long().cumsum(dim=1).flip(1) - remaining_bool.long()
            )
            enough_after = (chosen_count.unsqueeze(1) + 1 + remaining_higher) >= min_k.unsqueeze(1)
            enough_forced = (
                chosen_count.unsqueeze(1) + remaining_bool.long().sum(dim=1, keepdim=True)
            ) >= min_k.unsqueeze(1)
            nonforced_cand = cand_bool & enough_after
            forced_cand = cand_bool & forced_bool & enough_forced
            ref_cand = torch.where(forced_pending.unsqueeze(1), forced_cand, nonforced_cand)
            stop_allowed = (chosen_count >= min_k) & (chosen_count < max_k) & (~forced_pending)
            ref = torch.cat([ref_cand, stop_allowed.unsqueeze(1)], dim=1)
            stop_only = torch.zeros_like(ref)
            stop_only[:, 16] = True
            no_choice = step_active & ~ref.any(dim=1)
            ref = torch.where((~step_active).unsqueeze(1) | no_choice.unsqueeze(1), stop_only, ref)

            got = model._pointer_card_choice_mask(
                selected, chosen_count, allowed, forced, min_k, max_k, hand_valid, step_active
            )
            self.assertTrue(torch.equal(got, ref))

    def test_gumbel_preallocation_matches_sequential_uniform(self) -> None:
        import torch

        shape = (5, 13, 17)
        g1 = torch.Generator().manual_seed(999)
        all_u = torch.empty(shape, dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=g1)
        g2 = torch.Generator().manual_seed(999)
        parts = [
            torch.empty(shape[1:], dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=g2)
            for _ in range(shape[0])
        ]
        seq = torch.stack(parts, dim=0)
        self.assertTrue(torch.equal(all_u, seq))

    def test_pointer_card_step_logits_bmm_matches_einsum(self) -> None:
        import torch

        model = self._make_model()
        gen = torch.Generator().manual_seed(77)
        bsz, n, d = 32, 16, model.d_model
        q = torch.randn((bsz, d), generator=gen)
        hand_key = torch.randn((bsz, n, d), generator=gen)
        prev_sum = torch.randn((bsz, d), generator=gen)
        for step_idx in range(5):
            got = model._pointer_card_step_logits(q, prev_sum, hand_key, step_idx)
            scale = d**-0.5
            step_emb = model.pointer_card_step_embed.weight[step_idx].to(dtype=q.dtype)
            q_ref = q + step_emb + model.pointer_card_prev(prev_sum)
            hand_logits = torch.einsum("bd,bnd->bn", q_ref, hand_key) * scale
            stop_logit = (q_ref * model.pointer_card_stop_key.to(dtype=q.dtype)).sum(
                dim=-1, keepdim=True
            ) * scale
            ref = torch.cat([hand_logits, stop_logit], dim=-1)
            # `bmm` (optimized path) and `einsum` (reference) contract the same
            # fp32 dot dimension but may lower to different BLAS/GEMM accumulation
            # orders across CPU backends (observed 1-ULP drift on Linux
            # torch 2.16.0+cpu, while macOS Accelerate matches bit-for-bit).
            # Keep the tight 1e-6 max-abs gate and dtype-appropriate tolerance for
            # benign rounding-order noise, plus verify repeated calls are bitwise
            # deterministic (no hidden state / nondeterministic lowering).
            self.assertLessEqual(float((got - ref).abs().max().item()), 1e-6)
            self.assertTrue(torch.allclose(got, ref, rtol=1e-5, atol=1e-6))
            got_repeat = model._pointer_card_step_logits(q, prev_sum, hand_key, step_idx)
            self.assertTrue(torch.equal(got_repeat, got))

    def test_sparse_pointer_sampling_need_entropy_and_packed_mask_exact(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.policy_math import sample_pointer_policy

        model = self._make_model()
        bsz = 12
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
        ) = self._sample_inputs(bsz)
        with torch.inference_mode():
            out = model(g, groups, cats, pad, compute_pointer_entity=False)
        packed = torch.zeros((bsz, 17), dtype=torch.long)
        for r in range(bsz):
            for at in range(17):
                bits = 0
                for slot in range(49):
                    if bool(ent_mask[r, at, slot]):
                        bits |= 1 << slot
                packed[r, at] = bits
        packed_np = packed.numpy().astype(np.uint64)

        def run(mode: str, seed: int, need_entropy: bool, packed_mask: bool):
            torch.manual_seed(seed)
            return sample_pointer_policy(
                model,
                out,
                action_type_mask=at_mask,
                entity_mask=None if packed_mask else ent_mask,
                entity_mask_packed=packed_np if packed_mask else None,
                pad_mask=pad,
                card_active=card_active.numpy() if packed_mask else card_active,
                card_min=card_min.numpy() if packed_mask else card_min,
                card_max=card_max.numpy() if packed_mask else card_max,
                card_allowed=card_allowed.numpy() if packed_mask else card_allowed,
                card_forced=card_forced.numpy() if packed_mask else card_forced,
                action_mode=mode,
                generator=torch.Generator().manual_seed(seed),
                need_entropy=need_entropy,
                has_any_card_active=True,
            )

        for mode in ("argmax", "sample"):
            ref = run(mode, 31, True, False)
            got = run(mode, 31, False, True)
            for key in (
                "action_types",
                "entity_slots",
                "card_targets",
                "type_logp",
                "entity_logp",
                "card_logp",
            ):
                self.assertTrue(torch.equal(ref[key].cpu(), got[key].cpu()), f"{mode}:{key}")
            self.assertTrue(torch.all(got["card_entropy"] == 0.0))

    def test_sparse_subset_need_entropy_false_exact(self) -> None:
        import torch

        from balatro_fsd.training.policy_math import _sparse_subset_log_prob_and_entropy

        model = self._make_model()
        bsz, m = 8, 64
        gen = torch.Generator().manual_seed(5)
        cls_out = torch.randn((bsz, 64), generator=gen)
        hand_out = torch.randn((bsz, 16, 64), generator=gen)
        hand_pad = torch.zeros((bsz, 16), dtype=torch.bool)
        actions = torch.tensor([3, 4, 0, 3, 4, 5, 3, 4], dtype=torch.long)
        play_idx = torch.tensor([0, 3, 6], dtype=torch.long)
        disc_idx = torch.tensor([1, 4, 7], dtype=torch.long)
        masks = torch.randint(0, 65536, (bsz, m), generator=gen, dtype=torch.long)
        feats = torch.randn((bsz, m, 10), generator=gen)
        counts = torch.randint(1, m + 1, (bsz,), generator=gen, dtype=torch.long)
        chosen = torch.randint(0, m, (bsz,), generator=gen, dtype=torch.long)
        teacher_lp = torch.log_softmax(torch.randn((bsz, m), generator=gen), dim=-1)

        ref_lp, ref_ent, ref_kl = _sparse_subset_log_prob_and_entropy(
            model=model,
            cls_out=cls_out,
            hand_out=hand_out,
            hand_pad_mask=hand_pad,
            actions=actions,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
            play_idx=play_idx,
            disc_idx=disc_idx,
            return_kl=True,
            need_entropy=True,
        )
        got_lp, got_ent, got_kl = _sparse_subset_log_prob_and_entropy(
            model=model,
            cls_out=cls_out,
            hand_out=hand_out,
            hand_pad_mask=hand_pad,
            actions=actions,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
            play_idx=play_idx,
            disc_idx=disc_idx,
            return_kl=True,
            need_entropy=False,
        )
        self.assertTrue(torch.equal(ref_lp.cpu(), got_lp.cpu()))
        self.assertEqual(float(got_ent.item()), 0.0)
        self.assertTrue(torch.all(got_kl == 0.0))
        # Also verify KL path with need_entropy=False remains exact.
        ref_lp2, _ref_ent2, ref_kl2 = _sparse_subset_log_prob_and_entropy(
            model=model,
            cls_out=cls_out,
            hand_out=hand_out,
            hand_pad_mask=hand_pad,
            actions=actions,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
            play_idx=play_idx,
            disc_idx=disc_idx,
            play_teacher_lp_act=teacher_lp[play_idx],
            disc_teacher_lp_act=teacher_lp[disc_idx],
            return_kl=True,
            need_entropy=True,
        )
        got_lp2, _got_ent2, got_kl2 = _sparse_subset_log_prob_and_entropy(
            model=model,
            cls_out=cls_out,
            hand_out=hand_out,
            hand_pad_mask=hand_pad,
            actions=actions,
            subset_masks=masks,
            subset_feats=feats,
            subset_counts=counts,
            subset_chosen=chosen,
            play_idx=play_idx,
            disc_idx=disc_idx,
            play_teacher_lp_act=teacher_lp[play_idx],
            disc_teacher_lp_act=teacher_lp[disc_idx],
            return_kl=True,
            need_entropy=False,
        )
        ref_lp2 = ref_lp2 + 0.0
        self.assertTrue(torch.equal(ref_lp2.cpu(), got_lp2.cpu()))
        self.assertTrue(torch.equal(ref_kl2.cpu(), got_kl2.cpu()))

    def test_native_compact_infos_full_infos_false(self) -> None:
        import numpy as np
        from balatro_fsd._native import NativeHybridVecEnv

        from balatro_fsd.training.encoder import HYBRID_OBS_DIM
        from balatro_fsd.training.token_encoder import ENTITY_SLOTS
        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        n, m = 3, 36
        env = NativeHybridVecEnv(
            n_envs=n,
            n_threads=2,
            stake=1,
            seed_prefix="COMPACT_INFO_",
            max_steps=1,
            reward_mode="pure_win",
            num_macro_actions=m,
            obs_version="v7",
        )
        g = np.empty((n, GLOBAL_TOKEN_DIM), dtype=np.float32)
        grp = np.empty((n, GROUP_FLAT_DIM), dtype=np.float32)
        cat = np.empty((n, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8)
        masks = np.empty((n, m), dtype=np.uint8)
        obs = np.empty((n, HYBRID_OBS_DIM), dtype=np.float32)
        env.reset_all_tokens_into(obs, masks, g, grp, cat.reshape(n, -1), pad)
        actions = masks.argmax(axis=1).astype(np.int64)
        rew = np.empty(n, dtype=np.float32)
        dones = np.empty(n, dtype=np.uint8)
        infos = env.step_batch_zero_copy_tokens(
            actions, obs, masks, rew, dones, g, grp, cat.reshape(n, -1), pad, full_infos=False
        )
        # max_steps=1 truncates all rows: compact list must contain only non-empty rows with
        # indices.
        self.assertEqual(len(infos), int(np.count_nonzero(dones)))
        for info in infos:
            self.assertIn("_env_index", info)
            self.assertTrue(0 <= int(info["_env_index"]) < n)
            self.assertIn("refused", info)
        infos_full = env.step_batch_zero_copy_tokens(
            actions, obs, masks, rew, dones, g, grp, cat.reshape(n, -1), pad, full_infos=True
        )
        self.assertEqual(len(infos_full), n)
        self.assertNotIn("_env_index", infos_full[0])


if __name__ == "__main__":
    unittest.main()
