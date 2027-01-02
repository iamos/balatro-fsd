"""CPU-only parity tests for perf/learner-5s (#1-#8 and #9 PGO script syntax)."""

from __future__ import annotations

import ast
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class TestPerfLearner5sParity(unittest.TestCase):
    def _make_pointer_model(self, *, prior_init: float = 0.0) -> torch.nn.Module:
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(123)
        model = BalatroEntityTokenTransformer(
            d_model=128,
            nhead=4,
            num_layers=2,
            dim_feedforward=256,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v9_all_deck",
            play_score_prior_init=prior_init,
            use_bf16_autocast=False,
        )
        model.eval()
        return model

    def test_state_dict_keys_invariant_with_int32_buffers(self) -> None:
        m0 = self._make_pointer_model(prior_init=0.0)
        m1 = self._make_pointer_model(prior_init=10.0)
        # SubsetScorerHead buffers must stay non-persistent and not alter state_dict keys.
        self.assertNotIn("play_scorer._bit_pos", m0.state_dict())
        self.assertNotIn("play_scorer._slot_idx", m0.state_dict())
        self.assertEqual(m0.play_scorer._bit_pos.dtype, torch.int32)
        self.assertEqual(m0.play_scorer._slot_idx.dtype, torch.int32)
        self.assertIn("play_scorer.play_score_prior", m1.state_dict())
        self.assertNotIn("play_scorer.play_score_prior", m0.state_dict())
        self.assertEqual(len(m1.state_dict()) - len(m0.state_dict()), 1)

    def test_subset_scorer_precomputed_phys_parity(self) -> None:
        from balatro_fsd.training.token_model import SUBSET_FEAT_DIM, SUBSET_MAX

        model = self._make_pointer_model(prior_init=10.0)
        bsz, m = 8, 64
        torch.manual_seed(7)
        cls_out = torch.randn(bsz, 128)
        hand_out = torch.randn(bsz, 16, 128)
        hand_valid = torch.rand(bsz, 16) > 0.2
        masks = torch.randint(0, 65536, (bsz, m), dtype=torch.int32)
        feats = torch.randn(bsz, m, SUBSET_FEAT_DIM, dtype=torch.float32)
        counts = torch.randint(1, m + 1, (bsz,), dtype=torch.int32)

        for scorer in (model.play_scorer, model.disc_scorer):
            ref = scorer(cls_out, hand_out, hand_valid, masks, feats, counts)
            phys_in, score_ratio = scorer.precompute_static_phys(
                feats, counts, out_dtype=torch.float32
            )
            got = scorer(
                cls_out,
                hand_out,
                hand_valid,
                masks,
                feats,
                counts,
                precomputed_phys_in=phys_in,
                precomputed_score_ratio=score_ratio,
            )
            self.assertTrue(torch.allclose(ref, got, atol=1e-6, rtol=1e-6))
            self.assertEqual(float((ref - got).abs().max().item()), 0.0)

        # Also verify fp32 grad parity wrt cls_out.
        cls_a = cls_out.clone().requires_grad_(True)
        cls_b = cls_out.clone().requires_grad_(True)
        phys_in, score_ratio = model.play_scorer.precompute_static_phys(
            feats, counts, out_dtype=torch.float32
        )
        l_ref = model.play_scorer(cls_a, hand_out, hand_valid, masks, feats, counts).sum()
        l_got = model.play_scorer(
            cls_b,
            hand_out,
            hand_valid,
            masks,
            feats,
            counts,
            precomputed_phys_in=phys_in,
            precomputed_score_ratio=score_ratio,
        ).sum()
        l_ref.backward()
        l_got.backward()
        self.assertTrue(torch.allclose(cls_a.grad, cls_b.grad, atol=1e-6, rtol=1e-6))
        self.assertGreaterEqual(SUBSET_MAX, m)

    def test_staged_subsets_contiguous_and_int32_cat_parity(self) -> None:
        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            slice_staged_batch,
            slice_staged_batch_contiguous,
            slice_staged_subsets,
        )
        from balatro_fsd.training.token_encoder import (
            GLOBAL_TOKEN_DIM_V9,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            OBS_VERSION_V9,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
        )

        n = 24
        rng = np.random.default_rng(42)
        buf = TokenRolloutBuffer(
            n,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version=OBS_VERSION_V9,
        )
        buf.size = n
        buf.global_feats[:n] = rng.normal(size=(n, GLOBAL_TOKEN_DIM_V9)).astype(np.float32)
        for name in TOKEN_GROUPS:
            buf.groups[name][:n] = rng.normal(
                size=(n, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name])
            ).astype(np.float32)
        buf.cat_ids[:n] = rng.integers(
            0, 4, size=(n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=np.int64
        )
        buf.pad_mask[:n] = False
        buf.actions[:n] = rng.choice([0, 3, 4, 5, 11, 15], size=n).astype(np.int64)
        buf.phase_idx[:n] = rng.integers(0, 5, size=n, dtype=np.int64)
        buf.subset_counts[:n] = rng.integers(1, 32, size=n, dtype=np.int32)
        buf.subset_masks[:n] = rng.integers(0, 1024, size=(n, 256), dtype=np.uint16)
        buf.subset_feats[:n] = rng.normal(size=(n, 256, 10)).astype(np.float16)
        buf.subset_chosen[:n] = 0
        buf.action_type_mask[:n] = True
        buf.entity_mask[:n] = (
            rng.random(size=(n, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN)) > 0.3
        )
        for r in range(n):
            buf.entity_mask[r, buf.actions[r], 0] = True
        buf.pointer_entity_slots[:n] = 0
        buf.card_active[:n] = 0
        buf.card_min[:n] = 0
        buf.card_max[:n] = 1
        buf.card_allowed[:n] = 0x1F
        buf.card_forced[:n] = 0
        buf.teacher_has_subset_kl = True
        buf.teacher_subset_log_probs = rng.normal(size=(n, 256)).astype(np.float16)
        buf.teacher_type_log_probs[:n] = 0.0

        model = self._make_pointer_model(prior_init=10.0)
        dev = torch.device("cpu")
        staged = buf.stage_compact_tensors(
            device=dev,
            include_privileged=False,
            include_teacher=True,
            include_subsets=True,
            play_scorer=model.play_scorer,
            disc_scorer=model.disc_scorer,
            precompute_phys_dtype=torch.float32,
        )
        self.assertIsNotNone(staged)
        assert staged is not None
        self.assertEqual(staged["cat_ids"].dtype, torch.int32)
        self.assertEqual(staged["entity_mask"].shape, (n, POINTER_ENTITY_SEQ_LEN))

        # Contiguous slice vs index_select slice must be 0-ULP identical.
        s_a = slice_staged_batch(staged, torch.arange(4, 16, dtype=torch.long))
        s_b = slice_staged_batch_contiguous(staged, 4, 16)
        self.assertEqual(set(s_a.keys()), set(s_b.keys()))
        for k in s_a:
            if s_a[k] is None:
                self.assertIsNone(s_b[k])
            elif k == "groups":
                for ga, gb in zip(s_a[k], s_b[k], strict=False):
                    self.assertTrue(torch.equal(ga, gb))
            else:
                self.assertTrue(torch.equal(s_a[k], s_b[k]))

        # slice_staged_subsets vs active_subset_batch parity.
        idx_np = np.array([2, 5, 1, 12, 17, 0, 23, 8, 9], dtype=np.int64)
        ref_sub = buf.active_subset_batch(idx_np, device=dev, include_teacher_subset=True)
        got_sub = slice_staged_subsets(staged, idx_np, device=dev, include_teacher_subset=True)
        for k, rv in ref_sub.items():
            gv = got_sub[k]
            if k.endswith("_feats_act"):
                self.assertTrue(torch.equal(rv, gv.float()))
            else:
                self.assertTrue(torch.equal(rv.to(gv.dtype), gv))

        # Forward parity with int32 cat_ids + 2D entity_mask vs int64 cat_ids + 3D entity_mask.
        full_ref = buf.batch_tensors(
            np.arange(n, dtype=np.int64),
            device=dev,
            include_subsets=False,
            include_pointer=True,
            include_privileged=False,
            include_action_mask=False,
        )
        actions = torch.from_numpy(buf.actions[:n]).long()
        ent_idx = torch.from_numpy(
            np.nonzero(np.isin(buf.actions[:n], [5, 6, 7, 8, 11, 13, 14, 15]))[0].astype(np.int64)
        )
        with torch.no_grad():
            o_ref = model(
                full_ref["global"],
                full_ref["groups"],
                full_ref["cat_ids"],
                full_ref["pad_mask"],
                entity_mask=full_ref["entity_mask"],
                chosen_action_type=actions,
                chosen_entity_slot=full_ref["pointer_entity_slots"],
                target_hand_mask=full_ref["pointer_card_targets"],
                card_active=full_ref["card_active"],
                card_min=full_ref["card_min"],
                card_max=full_ref["card_max"],
                card_allowed=full_ref["card_allowed"],
                card_forced=full_ref["card_forced"],
                sparse_pointer_entity=True,
                pointer_entity_active_idx=ent_idx,
                card_active_idx=torch.empty(0, dtype=torch.long),
            )
            o_got = model(
                staged["global"],
                staged["groups"],
                staged["cat_ids"],
                staged["pad_mask"],
                entity_mask=staged["entity_mask"],
                chosen_action_type=staged["actions"],
                chosen_entity_slot=staged["pointer_entity_slots"],
                target_hand_mask=staged["pointer_card_targets"],
                card_active=staged["card_active"],
                card_min=staged["card_min"],
                card_max=staged["card_max"],
                card_allowed=staged["card_allowed"],
                card_forced=staged["card_forced"],
                sparse_pointer_entity=True,
                pointer_entity_active_idx=ent_idx,
                card_active_idx=torch.empty(0, dtype=torch.long),
            )
        self.assertTrue(torch.equal(o_ref["policy_logits"], o_got["policy_logits"]))
        self.assertTrue(
            torch.equal(
                o_ref["pointer_entity_selected_logits"],
                o_got["pointer_entity_selected_logits"],
            )
        )

    def test_active_only_pointer_entity_and_card_terms_parity(self) -> None:
        from balatro_fsd.training.policy_math import pointer_entity_log_prob_and_entropy
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
        )

        bsz = 16
        torch.manual_seed(99)
        logits_a = torch.randn(bsz, POINTER_ENTITY_SEQ_LEN, requires_grad=True)
        logits_b = logits_a.detach().clone().requires_grad_(True)
        em3 = torch.rand(bsz, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN) > 0.3
        actions = torch.tensor(
            [0, 3, 4, 5, 6, 7, 8, 11, 13, 14, 15, 0, 1, 2, 11, 4], dtype=torch.long
        )
        slots = torch.zeros(bsz, dtype=torch.long)
        for i in range(bsz):
            em3[i, actions[i], 0] = True
        em2 = em3[torch.arange(bsz), actions]
        act_idx = torch.nonzero(
            torch.isin(actions, torch.tensor([5, 6, 7, 8, 11, 13, 14, 15]))
        ).squeeze(1)

        lp_r, ent_r, use_r = pointer_entity_log_prob_and_entropy(logits_a, em3, actions, slots)
        lp_g, ent_g, use_g = pointer_entity_log_prob_and_entropy(
            logits_b, em2, actions, slots, active_idx=act_idx
        )
        self.assertTrue(torch.equal(use_r, use_g))
        self.assertTrue(torch.allclose(lp_r, lp_g, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.allclose(ent_r, ent_g, atol=1e-6, rtol=1e-6))
        (lp_r.sum() + ent_r.sum()).backward()
        (lp_g.sum() + ent_g.sum()).backward()
        self.assertTrue(torch.allclose(logits_a.grad, logits_b.grad, atol=1e-6, rtol=1e-6))

        # Active-row-only _pointer_card_target_terms parity.
        model = self._make_pointer_model()
        encoded = torch.randn(bsz, 49, 128)
        hand_out = torch.randn(bsz, 16, 128)
        pad_mask = torch.zeros(bsz, 49, dtype=torch.bool)
        at = torch.zeros(bsz, dtype=torch.long)
        at[2] = 11
        at[9] = 15
        es = torch.zeros(bsz, dtype=torch.long)
        es[2] = 39
        es[9] = 28
        ca = torch.zeros(bsz, 9, dtype=torch.uint8)
        ca[2, 4] = 1
        ca[9, 1] = 1
        cmin = torch.ones(bsz, 9, dtype=torch.uint8)
        cmax = torch.full((bsz, 9), 2, dtype=torch.uint8)
        callow = torch.full((bsz, 9), 0x1F, dtype=torch.int32)
        cforce = torch.zeros(bsz, 9, dtype=torch.int32)
        tgt = torch.zeros(bsz, dtype=torch.long)
        tgt[2] = 0b0011
        tgt[9] = 0b0001
        c_idx = torch.tensor([2, 9], dtype=torch.long)

        lp0, e0 = model._pointer_card_target_terms(
            encoded,
            hand_out,
            pad_mask,
            at,
            es,
            tgt,
            ca,
            cmin,
            cmax,
            callow,
            cforce,
            card_active_idx=None,
        )
        lp1, e1 = model._pointer_card_target_terms(
            encoded,
            hand_out,
            pad_mask,
            at,
            es,
            tgt,
            ca,
            cmin,
            cmax,
            callow,
            cforce,
            card_active_idx=c_idx,
        )
        self.assertTrue(torch.equal(lp0, lp1))
        self.assertTrue(torch.equal(e0, e1))

        # Empty active_idx fast return.
        lp2, e2 = model._pointer_card_target_terms(
            encoded,
            hand_out,
            pad_mask,
            torch.zeros(bsz, dtype=torch.long),
            torch.zeros(bsz, dtype=torch.long),
            tgt,
            torch.zeros(bsz, 9, dtype=torch.uint8),
            cmin,
            cmax,
            callow,
            cforce,
            card_active_idx=torch.empty(0, dtype=torch.long),
        )
        self.assertEqual(float(lp2.abs().sum().item()), 0.0)
        self.assertEqual(float(e2.abs().sum().item()), 0.0)

    def test_fast_clip_grad_norm_parity(self) -> None:
        from balatro_fsd.training.ppo_trainer import _fast_clip_grad_norm_

        torch.manual_seed(11)
        params_ref = [torch.nn.Parameter(torch.randn(16, 32)) for _ in range(8)]
        params_mps_sim = [torch.nn.Parameter(p.detach().clone()) for p in params_ref]
        for pr, pm in zip(params_ref, params_mps_sim, strict=False):
            g = torch.randn_like(pr) * 3.0
            pr.grad = g.clone()
            pm.grad = g.clone()

        norm_ref = torch.nn.utils.clip_grad_norm_(params_ref, 0.5, foreach=True)
        # Exercise the flat MPS vector_norm math directly on CPU tensors.
        grads = [p.grad for p in params_mps_sim if p.grad is not None]
        flat = torch.cat([g.detach().float().reshape(-1) for g in grads], dim=0)
        norm_flat = torch.linalg.vector_norm(flat, ord=2.0)
        clip_coef = (0.5 / (norm_flat + 1e-6)).clamp(max=1.0)
        for g in grads:
            g.mul_(clip_coef.to(dtype=g.dtype))

        self.assertTrue(torch.allclose(norm_ref, norm_flat, atol=1e-6, rtol=1e-5))
        for pr, pm in zip(params_ref, params_mps_sim, strict=False):
            self.assertTrue(torch.allclose(pr.grad, pm.grad, atol=1e-6, rtol=1e-5))

        norm_cpu = _fast_clip_grad_norm_(params_ref, 1.0, device=torch.device("cpu"))
        self.assertTrue(torch.isfinite(norm_cpu).item())

    def test_sample_pointer_card_exact_gating_parity(self) -> None:
        from balatro_fsd.training.policy_math import sample_pointer_policy

        model = self._make_pointer_model()
        bsz = 12
        torch.manual_seed(55)
        encoded = torch.randn(bsz, 49, 128)
        hand_out = torch.randn(bsz, 16, 128)
        pad_mask = torch.zeros(bsz, 49, dtype=torch.bool)
        at = torch.tensor([0, 3, 11, 15, 11, 15, 4, 1, 2, 11, 15, 0], dtype=torch.long)
        at_mask = torch.zeros(bsz, 17, dtype=torch.bool)
        for i in range(bsz):
            at_mask[i, at[i]] = True
        ent_mask = torch.zeros(bsz, 17, 49, dtype=torch.bool)
        # Rows 2,4,9 are PickPackItem(11); rows 3,5,10 are UseConsumable(15).
        # Only row 2 (slot 39 -> meta 4) and row 5 (slot 28 -> meta 1) actually have card_active=1.
        ent_mask[2, 11, 39] = True
        ent_mask[4, 11, 40] = True
        ent_mask[9, 11, 0] = True
        ent_mask[3, 15, 27] = True
        ent_mask[5, 15, 28] = True
        ent_mask[10, 15, 29] = True
        ent_logits = torch.randn(bsz, 17, 49)

        ca_np = np.zeros((bsz, 9), dtype=np.uint8)
        ca_np[2, 4] = 1
        ca_np[5, 1] = 1
        ca_np[4, 0] = 1  # Wrong entity slot for row 4 (slot 40 -> meta 5, not 0).
        cmin_np = np.ones((bsz, 9), dtype=np.uint8)
        cmax_np = np.full((bsz, 9), 2, dtype=np.uint8)
        callow_np = np.full((bsz, 9), 0x1F, dtype=np.uint32)
        cforce_np = np.zeros((bsz, 9), dtype=np.uint32)

        out = {
            "policy_logits": torch.zeros(bsz, 17),
            "pointer_entity_logits": ent_logits,
            "pointer_encoded": encoded,
            "pointer_hand_out": hand_out,
        }
        res_np = sample_pointer_policy(
            model,
            out,
            action_type_mask=at_mask,
            entity_mask=ent_mask,
            pad_mask=pad_mask,
            card_active=ca_np,
            card_min=cmin_np,
            card_max=cmax_np,
            card_allowed=callow_np,
            card_forced=cforce_np,
            action_mode="argmax",
            has_any_card_active=True,
        )
        res_full = sample_pointer_policy(
            model,
            out,
            action_type_mask=at_mask,
            entity_mask=ent_mask,
            pad_mask=pad_mask,
            card_active=torch.from_numpy(ca_np.astype(np.int64)),
            card_min=torch.from_numpy(cmin_np.astype(np.int64)),
            card_max=torch.from_numpy(cmax_np.astype(np.int64)),
            card_allowed=torch.from_numpy(callow_np.astype(np.int64)),
            card_forced=torch.from_numpy(cforce_np.astype(np.int64)),
            action_mode="argmax",
            has_any_card_active=True,
        )
        for key in ("action_types", "entity_slots", "card_targets", "card_logp", "card_entropy"):
            self.assertTrue(torch.equal(res_np[key], res_full[key]), f"mismatch on {key}")
        self.assertGreater(int(res_np["card_targets"][2].item()), 0)
        self.assertGreater(int(res_np["card_targets"][5].item()), 0)
        self.assertEqual(int(res_np["card_targets"][4].item()), 0)

    def test_checkpoint_snapshot_roundtrip_and_save_interval(self) -> None:
        from argparse import Namespace

        from balatro_fsd.training.checkpoint import AsyncCheckpointSaver, _snapshot_to_cpu
        from balatro_fsd.training.ppo_trainer import _save_cycle_checkpoint

        model = self._make_pointer_model(prior_init=10.0)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        snap = _snapshot_to_cpu(model.state_dict())
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, snap[k]))
            self.assertIsNot(v.data_ptr(), snap[k].data_ptr())

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "ckpt.pt"
            args = Namespace(
                out=out_path,
                milestone_keep=0,
                milestone_interval_sec=0,
                milestone_interval_cycles=0,
                checkpoint_save_interval=5,
            )
            saver = AsyncCheckpointSaver()
            try:
                _save_cycle_checkpoint(
                    args,
                    model,
                    {"obs_version": "v9_all_deck", "policy_head_mode": "pointer_v1"},
                    {},
                    {"stage": "ppo"},
                    optimizer=opt,
                    cycle=3,
                    global_cycle=3,
                    obs_version="v9_all_deck",
                    milestone_state={},
                    ckpt_saver=saver,
                )
                saver.wait()
                self.assertFalse(out_path.exists())
                _save_cycle_checkpoint(
                    args,
                    model,
                    {"obs_version": "v9_all_deck", "policy_head_mode": "pointer_v1"},
                    {},
                    {"stage": "ppo"},
                    optimizer=opt,
                    cycle=5,
                    global_cycle=5,
                    obs_version="v9_all_deck",
                    milestone_state={},
                    ckpt_saver=saver,
                )
                saver.wait()
                self.assertTrue(out_path.exists())
                loaded = torch.load(out_path, map_location="cpu", weights_only=True)
                self.assertEqual(loaded["global_cycle"], 5)
            finally:
                saver.close()

    def test_pgo_script_syntax_and_warmup_ast(self) -> None:
        script = Path(__file__).resolve().parents[2] / "scripts" / "build_native_pgo.sh"
        self.assertTrue(script.is_file())
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        text = script.read_text(encoding="utf-8")
        self.assertNotIn("enable_pointer=", text)
        self.assertNotIn("enable_subsets=", text)
        self.assertIn("optimize_order=True", text)
        self.assertIn("restore_on_error", text)
        self.assertIn("-C target-cpu=native", text)
        self.assertIn("TORCH_PY", text)
        self.assertNotIn("jackdaw-balatro/.venv", text)
        self.assertIn("$REPO_ROOT/.venv/bin/python", text)
        m = re.search(r"<<'PY'\n(.*?)\nPY", text, re.S)
        self.assertIsNotNone(m)
        assert m is not None
        tree = ast.parse(m.group(1))
        # Verify step_batch_pointer_full_zero_copy receives all 25 args (24 req + full_infos).
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "step_batch_pointer_full_zero_copy"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0].args), 25)
