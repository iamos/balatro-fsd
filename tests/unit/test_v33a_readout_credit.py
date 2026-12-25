"""Unit tests for v33a: C-query, C-heads, two-timescale GAE, EMA, adaptive sub_ent & bug fixes."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch

    from balatro_fsd.training.policy_math import (
        compute_gae_2d,
        update_adaptive_sub_ent_coef,
    )

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    compute_gae_2d = None  # type: ignore[assignment]
    update_adaptive_sub_ent_coef = None  # type: ignore[assignment]
    HAS_TORCH = False

V32B_CKPT = Path("artifacts/entity_token_v32b_seg16.pt")


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class TestV33ATwoTimescaleGae(unittest.TestCase):
    def test_equal_or_none_is_zero_ulp_identical(self) -> None:
        rng = np.random.default_rng(42)
        rewards = rng.standard_normal((4, 10)).astype(np.float32)
        values = rng.uniform(0.0, 1.0, size=(4, 10)).astype(np.float32)
        dones = rng.random((4, 10)) < 0.15
        next_values = np.where(dones, 0.0, rng.uniform(0.0, 1.0, size=(4, 10))).astype(
            np.float32
        )
        phase_idx = rng.integers(0, 5, size=(4, 10), dtype=np.int64)

        adv_ref, ret_ref = compute_gae_2d(
            rewards, values, dones, next_values, gamma=0.996, gae_lambda=0.96
        )
        for p_arg, lc, lm in (
            (None, 0.88, 0.975),
            (phase_idx, None, None),
            (phase_idx, 0.96, 0.96),
            (phase_idx, 0.96, None),
            (phase_idx, None, 0.96),
        ):
            adv, ret = compute_gae_2d(
                rewards,
                values,
                dones,
                next_values,
                gamma=0.996,
                gae_lambda=0.96,
                phase_idx=p_arg,
                gae_lambda_combat=lc,
                gae_lambda_macro=lm,
            )
            self.assertTrue(
                np.array_equal(adv.view(np.uint32), adv_ref.view(np.uint32))
            )
            self.assertTrue(
                np.array_equal(ret.view(np.uint32), ret_ref.view(np.uint32))
            )

    def test_split_lambda_hand_computed_reference(self) -> None:
        # Trajectory: Blind(1) -> Blind(1) -> Shop(3) -> Pack(4) -> Blind(1)
        rewards = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        values = np.array([[0.10, 0.20, 0.40, 0.50, 0.80]], dtype=np.float32)
        dones = np.array([[False, False, False, False, True]], dtype=bool)
        next_values = np.array([[0.20, 0.40, 0.50, 0.80, 0.0]], dtype=np.float32)
        phase_idx = np.array([[1, 1, 3, 4, 1]], dtype=np.int64)
        gamma = 0.996
        lam_c = 0.88
        lam_m = 0.975

        adv, ret = compute_gae_2d(
            rewards,
            values,
            dones,
            next_values,
            gamma=gamma,
            gae_lambda=0.96,
            phase_idx=phase_idx,
            gae_lambda_combat=lam_c,
            gae_lambda_macro=lam_m,
        )
        # Hand-compute backward recurrence in fp64.
        exp_adv = np.zeros_like(adv)
        last = 0.0
        for t in range(4, -1, -1):
            delta = (
                float(rewards[0, t])
                + gamma * float(next_values[0, t])
                - float(values[0, t])
            )
            lam_t = lam_c if phase_idx[0, t] == 1 else lam_m
            last = delta if dones[0, t] else delta + gamma * lam_t * last
            exp_adv[0, t] = np.float32(last)
        exp_ret = exp_adv + values
        self.assertTrue(np.array_equal(adv.view(np.uint32), exp_adv.view(np.uint32)))
        self.assertTrue(np.array_equal(ret.view(np.uint32), exp_ret.view(np.uint32)))

        # Verify distinct from uniform lambda=0.96 at step t=1 (Blind->Shop boundary).
        adv_uni, _ = compute_gae_2d(
            rewards, values, dones, next_values, gamma=gamma, gae_lambda=0.96
        )
        self.assertGreater(abs(float(adv[0, 1] - adv_uni[0, 1])), 1e-4)

    def test_finalize_rollout_gae_threads_phase_idx(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(
            4, enable_subset_scorer=True, pointer_mode=True, obs_version="v9_all_deck"
        )
        buf.size = 4
        buf.rewards[:4] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        buf.values[:4] = np.array([0.1, 0.2, 0.4, 0.8], dtype=np.float32)
        buf.dones[:4] = np.array([False, False, False, True], dtype=bool)
        buf.phase_idx[:4] = np.array([1, 1, 3, 1], dtype=np.int64)
        adv_split, ret_split, _ = finalize_rollout_gae(
            buf,
            n_envs=1,
            steps_per_env=4,
            bootstrap=np.array([0.0], dtype=np.float32),
            gamma=0.996,
            gae_lambda=0.96,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
        )
        adv_ref, ret_ref = compute_gae_2d(
            buf.rewards[:4].reshape(1, 4),
            buf.values[:4].reshape(1, 4),
            np.array([[False, False, False, True]], dtype=bool),
            np.array([[0.2, 0.4, 0.8, 0.0]], dtype=np.float32),
            gamma=0.996,
            gae_lambda=0.96,
            phase_idx=np.array([[1, 1, 3, 1]], dtype=np.int64),
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
        )
        self.assertTrue(
            np.array_equal(adv_split.view(np.uint32), adv_ref.reshape(-1).view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_split.view(np.uint32), ret_ref.reshape(-1).view(np.uint32))
        )


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class TestV33AReadoutAndHeads(unittest.TestCase):
    def test_legacy_default_off_state_dict_invariant(self) -> None:
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        m0 = BalatroEntityTokenTransformer(
            num_layers=4,
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=0.0,
            critic_mode="hl_gauss",
        )
        self.assertEqual(len(m0.state_dict()), 165)
        m1 = BalatroEntityTokenTransformer(
            num_layers=4,
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=10.0,
            critic_mode="hl_gauss",
        )
        self.assertEqual(len(m1.state_dict()), 166)

    def test_v32b_warmstart_zero_ulp_and_shared_ring_and_hooks(self) -> None:
        if not V32B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V32B_CKPT}")
        from balatro_fsd.diagnostics.repr_health import ReprHealthCollector
        from balatro_fsd.training.checkpoint import (
            CRITIC_PARAM_PREFIXES,
            actor_hash,
            critic_hash,
            load_token_checkpoint,
        )
        from balatro_fsd.training.shared_ring import (
            apply_weights_from_shared,
            build_weight_layout,
            write_state_dict_to_shared,
        )

        m_ref, cfg_ref, _, _, _, _ = load_token_checkpoint(
            V32B_CKPT, device="cpu", policy_head_mode="pointer_v1"
        )
        m_v33, cfg_v33, _, _, _, _ = load_token_checkpoint(
            V32B_CKPT,
            device="cpu",
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
        )
        self.assertTrue(cfg_v33["use_post_readout_queries"])
        self.assertEqual(cfg_v33["num_readout_queries"], 4)
        self.assertTrue(cfg_v33["use_split_phase_heads"])
        self.assertFalse(cfg_ref.get("use_post_readout_queries", False))

        n_ref = sum(p.numel() for p in m_ref.parameters())
        n_v33 = sum(p.numel() for p in m_v33.parameters())
        self.assertGreater(n_v33, n_ref)

        # Synthetic batch covering Blind(1), Shop(3), Pack(4), BlindSelect(0),
        # plus an all-padded entity row.
        torch.manual_seed(7)
        bsz = 5
        g_dim = int(m_ref.global_token_dim)
        g = torch.randn(bsz, g_dim)
        g[:, :6] = 0.0
        g[0, 1] = 1.0  # Blind
        g[1, 3] = 1.0  # Shop
        g[2, 4] = 1.0  # Pack
        g[3, 0] = 1.0  # BlindSelect
        g[4, 1] = 1.0  # Blind with all-padded entities
        groups = [
            torch.randn(bsz, m_ref.group_max_slots[n], m_ref.group_dims[n])
            for n in m_ref.token_groups
        ]
        cats = torch.zeros(
            bsz, m_ref.token_seq_len - 1, len(m_ref.cat_fields), dtype=torch.long
        )
        pad = torch.zeros(bsz, m_ref.token_seq_len, dtype=torch.bool)
        pad[4, 1:] = True
        play_masks = torch.full((bsz, 8), 1, dtype=torch.int32)
        play_feats = torch.randn(bsz, 8, 10)
        play_counts = torch.tensor([4, 0, 0, 0, 2], dtype=torch.int32)
        disc_masks = torch.full((bsz, 8), 2, dtype=torch.int32)
        disc_feats = torch.randn(bsz, 8, 10)
        disc_counts = torch.tensor([3, 0, 0, 0, 1], dtype=torch.int32)

        m_ref.use_bf16_autocast = False
        m_v33.use_bf16_autocast = False
        with torch.no_grad():
            out_ref = m_ref(
                g,
                groups,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
            out_v33 = m_v33(
                g,
                groups,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
        # Verify ReprHealthCollector hooks (incl. layer/FFN hooks) separately, since
        # forward hooks on TransformerEncoderLayer opt out of the fused C++ fast path.
        collector = ReprHealthCollector(m_v33, max_blind=8, max_shop=8)
        with torch.no_grad():
            out_hooked = m_v33(
                g,
                groups,
                cats,
                pad,
                play_masks=play_masks,
                play_feats=play_feats,
                play_counts=play_counts,
                disc_masks=disc_masks,
                disc_feats=disc_feats,
                disc_counts=disc_counts,
            )
        collector.record_batch(out_hooked, pad, np.array([1, 3, 4, 0, 1]))
        rh = collector.finalize()
        self.assertIn("policy_head_in_eff_rank_ctr", rh)
        self.assertIn("value_head_in_eff_rank_ctr", rh)
        self.assertIn("layer_eff_ranks", rh)
        self.assertIn("dormant_pct_mean", rh)

        for key in (
            "features",
            "policy_logits",
            "value",
            "value_logits",
            "pointer_entity_logits",
            "play_subset_logits",
            "disc_subset_logits",
        ):
            diff = float((out_v33[key].float() - out_ref[key].float()).abs().max().item())
            self.assertEqual(diff, 0.0, f"non-zero step-0 diff on {key}: {diff}")

        # Verify critic prefix separation.
        self.assertIn("value_head_combat.", CRITIC_PARAM_PREFIXES)
        self.assertIn("value_head_shop.", CRITIC_PARAM_PREFIXES)
        ah0, ch0 = actor_hash(m_v33), critic_hash(m_v33)
        with torch.no_grad():
            m_v33.value_head_shop.bias.add_(0.25)
        self.assertEqual(actor_hash(m_v33), ah0)
        self.assertNotEqual(critic_hash(m_v33), ch0)

        # Verify shared_ring weight layout & round-trip.
        layout = build_weight_layout(m_v33.state_dict())
        mock_shm = SimpleNamespace(buf=bytearray(int(layout["total_bytes"])))
        write_state_dict_to_shared(mock_shm, layout, m_v33.state_dict(), generation=9)
        m_v33_copy, _, _, _, _, _ = load_token_checkpoint(
            V32B_CKPT,
            device="cpu",
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
        )
        gen = apply_weights_from_shared(m_v33_copy, mock_shm, layout, expected_generation=9)
        self.assertEqual(gen, 9)
        self.assertEqual(critic_hash(m_v33_copy), critic_hash(m_v33))
        self.assertEqual(actor_hash(m_v33_copy), actor_hash(m_v33))


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class TestV33AEmaAndAdaptiveAndBugFixes(unittest.TestCase):
    def test_ema_shadow_update_and_checkpoint_roundtrip(self) -> None:
        from balatro_fsd.training.checkpoint import (
            AsyncCheckpointSaver,
            load_token_checkpoint,
            save_token_checkpoint,
        )
        from balatro_fsd.training.ppo_trainer import update_ema_state_dict
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=64,
            nhead=2,
            dim_feedforward=128,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
        )
        cfg = {
            "num_layers": 1,
            "d_model": 64,
            "nhead": 2,
            "dim_feedforward": 128,
            "obs_version": "v9_all_deck",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "critic_mode": "hl_gauss",
            "use_post_readout_queries": True,
            "num_readout_queries": 4,
            "use_split_phase_heads": True,
        }
        ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            orig_b = model.value_head_combat.bias.clone()
            model.value_head_combat.bias.add_(1.0)
            new_b = model.value_head_combat.bias.clone()
        decay = 0.9
        update_ema_state_dict(ema_sd, model, decay)
        expected_b = orig_b * decay + new_b * (1.0 - decay)
        self.assertTrue(
            torch.allclose(ema_sd["value_head_combat.bias"], expected_b, atol=1e-6)
        )

        with tempfile.TemporaryDirectory() as td:
            p_sync = Path(td) / "sync.pt"
            p_async = Path(td) / "async.pt"
            save_token_checkpoint(p_sync, model, cfg, {}, {}, ema_state_dict=ema_sd)
            saver = AsyncCheckpointSaver()
            saver.submit(p_async, model, cfg, {}, {}, ema_state_dict=ema_sd)
            saver.close()
            for p in (p_sync, p_async):
                m_on, _, _, _, _, _ = load_token_checkpoint(p, device="cpu", use_ema=False)
                m_em, _, _, _, _, _ = load_token_checkpoint(p, device="cpu", use_ema=True)
                self.assertTrue(torch.equal(m_on.value_head_combat.bias, new_b))
                self.assertTrue(
                    torch.allclose(m_em.value_head_combat.bias, expected_b, atol=1e-6)
                )
            p_no_ema = Path(td) / "no_ema.pt"
            save_token_checkpoint(p_no_ema, model, cfg, {}, {})
            with self.assertRaises(ValueError):
                load_token_checkpoint(p_no_ema, device="cpu", use_ema=True)

    def test_adaptive_sub_ent_floor(self) -> None:
        # Ramp up from 0.0 when below floor.
        c1 = update_adaptive_sub_ent_coef(
            0.0, 0.5, target_floor=0.85, base_coef=0.0, max_coef=0.02, ent_lr=0.15
        )
        self.assertGreater(c1, 0.0)
        self.assertLessEqual(c1, 0.02)
        # Increase when below floor.
        c2 = update_adaptive_sub_ent_coef(
            0.002, 0.5, target_floor=0.85, base_coef=0.002, max_coef=0.02, ent_lr=0.15
        )
        self.assertGreater(c2, 0.002)
        # Clamp back to base when above floor.
        c3 = update_adaptive_sub_ent_coef(
            0.005, 1.5, target_floor=0.85, base_coef=0.002, max_coef=0.02, ent_lr=0.15
        )
        self.assertLess(c3, 0.005)
        self.assertGreaterEqual(c3, 0.002)
        # Disabled when target_floor == 0.0.
        self.assertEqual(
            update_adaptive_sub_ent_coef(
                0.004, 0.1, target_floor=0.0, base_coef=0.002, max_coef=0.02
            ),
            0.004,
        )

    def test_bidirectional_sub_ent_band_and_concat_warmstart_zero_ulp(self) -> None:
        # Bidirectional band: base=0.0002, [0.05x=1e-5, 3.0x=6e-4], [0.85, 1.05].
        base = 0.0002
        c_up = update_adaptive_sub_ent_coef(
            base,
            0.60,
            target_floor=0.85,
            target_ceil=1.05,
            base_coef=base,
            min_coef=0.05 * base,
            max_coef=3.0 * base,
            ent_lr=0.15,
        )
        self.assertGreater(c_up, base)
        self.assertLessEqual(c_up, 3.0 * base)
        c_dn = update_adaptive_sub_ent_coef(
            base,
            1.60,
            target_floor=0.85,
            target_ceil=1.05,
            base_coef=base,
            min_coef=0.05 * base,
            max_coef=3.0 * base,
            ent_lr=0.15,
        )
        self.assertLess(c_dn, base)
        self.assertGreaterEqual(c_dn, 0.05 * base)
        c_hold = update_adaptive_sub_ent_coef(
            base,
            0.95,
            target_floor=0.85,
            target_ceil=1.05,
            base_coef=base,
            min_coef=0.05 * base,
            max_coef=3.0 * base,
            ent_lr=0.15,
        )
        self.assertEqual(c_hold, base)

        if not V32B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V32B_CKPT}")
        from balatro_fsd.diagnostics.repr_health import ReprHealthCollector
        from balatro_fsd.training.checkpoint import load_token_checkpoint
        from balatro_fsd.training.shared_ring import (
            apply_weights_from_shared,
            build_weight_layout,
            write_state_dict_to_shared,
        )

        m_ref, *_ = load_token_checkpoint(
            V32B_CKPT, device="cpu", policy_head_mode="pointer_v1"
        )
        m_cat, cfg_cat, *_ = load_token_checkpoint(
            V32B_CKPT,
            device="cpu",
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
        )
        self.assertEqual(cfg_cat["readout_fuse_mode"], "concat")
        self.assertEqual(m_cat.pointer_type_head_combat.in_features, 512)
        self.assertEqual(m_cat.value_head_combat.in_features, 512)
        self.assertGreater(float(m_cat.readout_proj.weight.abs().max().item()), 0.0)

        torch.manual_seed(17)
        bsz = 6
        g = torch.randn(bsz, m_ref.global_token_dim)
        g[:, :6] = 0.0
        g[0, 1] = g[1, 1] = g[2, 3] = g[3, 4] = g[4, 0] = g[5, 1] = 1.0
        groups = [
            torch.randn(bsz, m_ref.group_max_slots[n], m_ref.group_dims[n])
            for n in m_ref.token_groups
        ]
        cats = torch.zeros(
            bsz, m_ref.token_seq_len - 1, len(m_ref.cat_fields), dtype=torch.long
        )
        pad = torch.zeros(bsz, m_ref.token_seq_len, dtype=torch.bool)
        pad[5, 1:] = True
        play_masks = torch.full((bsz, 8), 1, dtype=torch.int32)
        play_feats = torch.randn(bsz, 8, 10)
        play_counts = torch.tensor([4, 3, 0, 0, 0, 2], dtype=torch.int32)
        disc_masks = torch.full((bsz, 8), 2, dtype=torch.int32)
        disc_feats = torch.randn(bsz, 8, 10)
        disc_counts = torch.tensor([2, 1, 0, 0, 0, 1], dtype=torch.int32)

        m_ref.use_bf16_autocast = False
        m_cat.use_bf16_autocast = False
        with torch.no_grad():
            o_ref = m_ref(
                g, groups, cats, pad,
                play_masks=play_masks, play_feats=play_feats, play_counts=play_counts,
                disc_masks=disc_masks, disc_feats=disc_feats, disc_counts=disc_counts,
            )
            o_cat = m_cat(
                g, groups, cats, pad,
                play_masks=play_masks, play_feats=play_feats, play_counts=play_counts,
                disc_masks=disc_masks, disc_feats=disc_feats, disc_counts=disc_counts,
            )
        for key in (
            "features",
            "policy_logits",
            "value",
            "value_logits",
            "pointer_entity_logits",
            "play_subset_logits",
            "disc_subset_logits",
        ):
            diff = float((o_cat[key].float() - o_ref[key].float()).abs().max().item())
            self.assertEqual(diff, 0.0, f"non-zero concat warm-start diff on {key}: {diff}")

        # Verify upper 256 cols receive non-zero gradient immediately at step 0.
        m_cat.zero_grad(set_to_none=True)
        o_grad = m_cat(g, groups, cats, pad)
        (o_grad["policy_logits"].sum() + o_grad["value"].sum()).backward()
        self.assertGreater(
            float(m_cat.pointer_type_head_combat.weight.grad[:, 256:].abs().max().item()),
            0.0,
        )
        self.assertGreater(
            float(m_cat.value_head_combat.weight.grad[:, 256:].abs().max().item()),
            0.0,
        )

        # Verify ReprHealthCollector on concat model records head-in & query_readout ranks.
        col = ReprHealthCollector(m_cat, max_blind=8, max_shop=8)
        with torch.no_grad():
            o_hk = m_cat(g, groups, cats, pad)
        col.record_batch(o_hk, pad, np.array([1, 1, 3, 4, 0, 1]))
        rh = col.finalize()
        for k in (
            "final_cls_e90",
            "policy_head_in_e90",
            "value_head_in_e90",
            "query_readout_e90",
            "layer_e90",
            "dormant_pct_mean",
        ):
            self.assertIn(k, rh)
            self.assertIsNotNone(rh[k])

        # Verify shared_ring weight layout round-trip.
        layout = build_weight_layout(m_cat.state_dict())
        shm = SimpleNamespace(buf=bytearray(int(layout["total_bytes"])))
        write_state_dict_to_shared(shm, layout, m_cat.state_dict(), generation=3)
        m_cat2, *_ = load_token_checkpoint(
            V32B_CKPT,
            device="cpu",
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
        )
        apply_weights_from_shared(m_cat2, shm, layout, expected_generation=3)
        self.assertTrue(
            torch.equal(
                m_cat2.pointer_type_head_combat.weight,
                m_cat.pointer_type_head_combat.weight,
            )
        )

    def test_include_pack_in_shop_ent_and_fix_trailing_microbatch_weight(self) -> None:
        from balatro_fsd.training.ppo_trainer import ppo_update
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        def _make_buf(n: int) -> tuple[TokenRolloutBuffer, np.ndarray, np.ndarray]:
            buf = TokenRolloutBuffer(
                n, enable_subset_scorer=True, pointer_mode=True, obs_version="v9_all_deck"
            )
            buf.size = n
            buf.global_feats[:n] = 0.0
            # Phases: 0=shop(3), 1=pack(4), 2=shop(3), 3=blind(1), 4=pack(4)
            phases = [3, 4, 3, 1, 4][:n]
            for i, ph in enumerate(phases):
                buf.global_feats[i, ph] = 1.0
                buf.phase_idx[i] = ph
            buf.pad_mask[:n] = False
            buf.action_type_mask[:n] = False
            buf.action_type_mask[:n, 0] = True
            buf.action_type_mask[:n, 1] = True
            buf.actions[:n] = 0
            buf.log_probs[:n] = -math.log(2.0)
            buf.values[:n] = 0.2
            buf.subset_counts[:n] = 0
            buf.entity_mask[:n] = False
            buf.entity_mask[:n, :, 0] = True
            returns = np.full(n, 0.4, dtype=np.float32)
            adv = np.linspace(-1.0, 1.0, n, dtype=np.float32)
            return buf, returns, adv

        def _make_args(
            *, include_pack: bool, fix_trailing: bool, mb_size: int, micro_size: int
        ) -> SimpleNamespace:
            return SimpleNamespace(
                n_epochs=1,
                minibatch_size=mb_size,
                microbatch_size=micro_size,
                clip_range=0.2,
                vf_coef=0.5,
                ent_coef=0.01,
                subset_ent_coef=0.002,
                shop_ent_mult=2.0,
                combat_ent_mult=1.0,
                kl_temp=1.0,
                max_grad_norm=10.0,
                target_kl=None,
                enable_subset_scorer=True,
                freeze_macro_trunk=False,
                value_clip=0.0,
                phase_kl_mode="sample",
                shop_kl_mult=1.0,
                include_pack_in_shop_ent=include_pack,
                fix_trailing_microbatch_weight=fix_trailing,
            )

        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=64,
            nhead=2,
            dim_feedforward=128,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            use_split_phase_heads=True,
        )
        # Make Shop(3) vs Pack(4) entropies distinguishable via logits.
        buf, rets, adv = _make_buf(5)
        with torch.no_grad():
            model.pointer_type_head_shop.bias.zero_()
        # First check include_pack_in_shop_ent=True vs False (with distinct masks on pack).
        buf.action_type_mask[1, 2] = True  # pack row has 3 valid actions -> ln(3)
        buf.action_type_mask[4, 2] = True  # pack row has 3 valid actions -> ln(3)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        st_no_pack = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=rets,
            advantages=adv,
            beta=0.0,
            args=_make_args(
                include_pack=False, fix_trailing=True, mb_size=5, micro_size=3
            ),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        st_with_pack = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=rets,
            advantages=adv,
            beta=0.0,
            args=_make_args(
                include_pack=True, fix_trailing=True, mb_size=5, micro_size=3
            ),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        self.assertIsNotNone(st_no_pack["shop_entropy"])
        self.assertIsNotNone(st_with_pack["shop_entropy"])
        self.assertGreater(st_with_pack["shop_entropy"], st_no_pack["shop_entropy"])
        # Expected: shop rows have 2 valid (ln 2), pack rows have 3 valid (ln 3).
        expected_shop_only = math.log(2.0)
        expected_shop_pack = (2.0 * math.log(2.0) + 2.0 * math.log(3.0)) / 4.0
        self.assertAlmostEqual(st_no_pack["shop_entropy"], expected_shop_only, places=4)
        self.assertAlmostEqual(st_with_pack["shop_entropy"], expected_shop_pack, places=4)

        # Verify trailing partial minibatch gradient scaling (n=5, mb=4, micro=4 -> trailing n=1).
        buf2, rets2, adv2 = _make_buf(1)
        torch.manual_seed(0)
        st_unfixed = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf2,
            returns=rets2,
            advantages=adv2,
            beta=0.0,
            args=_make_args(
                include_pack=False, fix_trailing=False, mb_size=4, micro_size=4
            ),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        torch.manual_seed(0)
        st_fixed = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf2,
            returns=rets2,
            advantages=adv2,
            beta=0.0,
            args=_make_args(
                include_pack=False, fix_trailing=True, mb_size=4, micro_size=4
            ),
            device=torch.device("cpu"),
            has_teacher=False,
        )
        self.assertAlmostEqual(
            st_fixed["grad_norm"], st_unfixed["grad_norm"] * 0.25, places=5
        )


if __name__ == "__main__":
    unittest.main()
