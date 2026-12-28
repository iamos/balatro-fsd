"""CPU-only exact-equivalence tests for Python hot-path safety optimizations (P1/P2/P3/P7/P9)."""

from __future__ import annotations

import math
import tracemalloc
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestP1ClassifyInflectionReuseDecodedMeta(unittest.TestCase):
    def _view(self, *, phase_idx: int, boss_key: str | None = None):
        from balatro_fsd.review.postgame_review import (
            DecisionView,
            PointerAction,
            make_public_obs,
        )
        from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

        g = np.zeros((211,), dtype=np.float32)
        g[phase_idx] = 1.0
        g[6] = 0.375
        g[8] = 1.0
        g[9] = 10.0 / 25.0
        g[10] = 1.0 / 6.0
        g[11] = 1.0
        if boss_key is not None:
            g[78] = 1.0
            g[50 + BOSS_BLIND_KEYS.index(boss_key)] = 1.0
        obs = make_public_obs(
            global_obs=g,
            action_type_mask=(1 << 3) | (1 << 4) | (1 << 5) | (1 << 10) | (1 << 13),
            entity_mask=np.asarray(
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                dtype=np.uint64,
            ),
        )
        return DecisionView(
            seed_id="EXIT_TRAIN_5",
            stake=8,
            decision_index=0,
            phase_idx=phase_idx,
            phase="",
            orig_action=PointerAction(13 if phase_idx == 1 else 10, 0, 0, 0),
            p_win_prob=0.40,
            prev_p_win_prob=0.60,
            public_obs=obs,
        )

    def test_predecoded_meta_matches_and_avoids_second_decode(self) -> None:
        import balatro_fsd.review.postgame_review as pr

        views = [
            self._view(phase_idx=1),
            self._view(phase_idx=1, boss_key="bl_club"),
            self._view(phase_idx=3),
            self._view(phase_idx=0),
        ]
        for view in views:
            with self.subTest(phase_idx=view.phase_idx):
                meta = pr.decode_global_features(view.public_obs.global_obs)
                meta_snapshot = dict(meta)
                baseline = pr.classify_inflection(view)
                with mock.patch.object(
                    pr,
                    "decode_global_features",
                    side_effect=AssertionError("duplicate decode"),
                ):
                    got = pr.classify_inflection(view, decoded_meta=meta)
                    got_alias = pr.detect_inflection(view, decoded_meta=meta)
                self.assertEqual(got, baseline)
                self.assertEqual(got_alias, baseline)
                if got is not None:
                    self.assertEqual(got.meta, baseline.meta)
                self.assertEqual(meta, meta_snapshot)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestP2MaskDecodeAndSoftmax(unittest.TestCase):
    def test_mask_decode_matches_scalar_reference(self) -> None:
        from balatro_fsd.review.postgame_review import (
            NUM_POINTER_ACTION_TYPES,
            POINTER_ENTITY_SEQ_LEN,
            _decode_action_type_mask,
            _decode_entity_masks,
        )

        rng = np.random.default_rng(2026)
        action_masks = [
            0,
            1,
            (1 << 3) | (1 << 10) | (1 << 13),
            (1 << NUM_POINTER_ACTION_TYPES) - 1,
            ((1 << 32) - 1),
            -1,
            -12345,
        ] + [int(x) for x in rng.integers(0, 1 << 32, size=32, dtype=np.uint64)]
        for bits in action_masks:
            ref = np.asarray(
                [bool(int(bits) & (1 << t)) for t in range(NUM_POINTER_ACTION_TYPES)],
                dtype=bool,
            )
            got = _decode_action_type_mask(bits)
            self.assertEqual(got.dtype, np.bool_)
            self.assertEqual(got.shape, (NUM_POINTER_ACTION_TYPES,))
            np.testing.assert_array_equal(got, ref)

        entity_specs = [
            np.zeros((NUM_POINTER_ACTION_TYPES,), dtype=np.uint64),
            np.full(
                (NUM_POINTER_ACTION_TYPES,),
                np.uint64((1 << POINTER_ENTITY_SEQ_LEN) - 1),
                dtype=np.uint64,
            ),
            np.full(
                (NUM_POINTER_ACTION_TYPES,),
                np.uint64((1 << 49) | (1 << 63)),
                dtype=np.uint64,
            ),
        ]
        entity_specs.extend(
            rng.integers(
                0,
                np.iinfo(np.uint64).max,
                size=(NUM_POINTER_ACTION_TYPES,),
                dtype=np.uint64,
            )
            for _ in range(32)
        )
        for ent in entity_specs:
            em = np.asarray(ent, dtype=np.uint64).reshape(NUM_POINTER_ACTION_TYPES)
            ref = np.zeros(
                (NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN), dtype=bool
            )
            for t in range(NUM_POINTER_ACTION_TYPES):
                word = int(em[t])
                if word == 0:
                    continue
                for s in range(POINTER_ENTITY_SEQ_LEN):
                    if (word >> s) & 1:
                        ref[t, s] = True
            got = _decode_entity_masks(ent)
            self.assertEqual(got.dtype, np.bool_)
            self.assertEqual(
                got.shape, (NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN)
            )
            np.testing.assert_array_equal(got, ref)

    def test_noncombat_injection_decodes_masks_once(self) -> None:
        import balatro_fsd.review.postgame_review as pr

        ent = np.zeros((17,), dtype=np.uint64)
        ent[5] = (1 << 0) | (1 << 1)
        ent[7] = 1 << 0
        ent[8] = 1 << 1
        at_mask = (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10)
        obs = pr.make_public_obs(
            global_obs=np.zeros((211,), dtype=np.float32),
            action_type_mask=at_mask,
            entity_mask=ent,
        )
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[5] = 5.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[5, 0] = 2.0
        lp_ent[5, 1] = 1.0
        orig_action_mask = pr._decode_action_type_mask
        orig_entity_masks = pr._decode_entity_masks
        counts = {"at": 0, "ent": 0}

        def counted_at(mask):
            counts["at"] += 1
            return orig_action_mask(mask)

        def counted_ent(mask):
            counts["ent"] += 1
            return orig_entity_masks(mask)

        with (
            mock.patch.object(pr, "_decode_action_type_mask", side_effect=counted_at),
            mock.patch.object(pr, "_decode_entity_masks", side_effect=counted_ent),
        ):
            injected = pr.build_policy_candidates(
                orig_action=pr.PointerAction(5, 0, 0, 0),
                lp_type=lp_type,
                lp_ent=lp_ent,
                play_logits=np.full((256,), -10.0, dtype=np.float64),
                play_masks=np.zeros((256,), dtype=np.uint16),
                play_count=0,
                disc_logits=np.full((256,), -10.0, dtype=np.float64),
                disc_masks=np.zeros((256,), dtype=np.uint16),
                disc_count=0,
                action_type_mask=at_mask,
                entity_mask=ent,
                candidates_m=2,
                noncombat_category="shop_decision",
                noncombat_candidates_m=8,
                noncombat_exploration_injection=True,
                public_obs=obs,
            )
        self.assertTrue({10, 9, 7, 5, 8}.issubset({c.action.action_type for c in injected}))
        self.assertEqual(counts, {"at": 1, "ent": 1})

    def test_masked_log_softmax_rows_bit_exact_and_nonfinite_safe(self) -> None:
        from balatro_fsd.review.postgame_review import (
            _masked_log_softmax_1d,
            _masked_log_softmax_rows,
        )

        rng = np.random.default_rng(7)
        logits = rng.normal(size=(8, 49)).astype(np.float64)
        mask = rng.random((8, 49)) < 0.35
        mask[0, :] = False
        mask[1, :] = False
        mask[1, 7] = True
        mask[2, :] = True
        mask[3, :] = False
        mask[3, 4] = True
        logits[3, 4] = np.nan
        mask[4, :] = False
        mask[4, 10] = True
        logits[4, 10] = np.inf
        mask[5, :] = False
        mask[5, 20] = True
        logits[5, 20] = -np.inf
        # Ensure a non-finite unused slot is ignored when all valid slots are finite.
        logits[6, 0] = np.nan
        mask[6, 0] = False
        mask[6, 1:] = True

        ref = np.full(logits.shape, -math.inf, dtype=np.float64)
        for row in range(logits.shape[0]):
            ref[row] = _masked_log_softmax_1d(logits[row], mask[row])
        got = _masked_log_softmax_rows(logits, mask)
        self.assertEqual(got.shape, logits.shape)
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_array_equal(got.view(np.uint64), ref.view(np.uint64))
        self.assertTrue(np.all(np.isneginf(got[0])))
        self.assertTrue(np.all(np.isneginf(got[3])))
        self.assertTrue(np.all(np.isneginf(got[4])))
        self.assertTrue(np.all(np.isneginf(got[5])))
        with self.assertRaises(ValueError):
            _masked_log_softmax_rows(np.zeros((2, 3)), np.zeros((2, 4), dtype=bool))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestP3PoolForwardDecode(unittest.TestCase):
    def _model(self):
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(
            d_model=32,
            nhead=1,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_p_win_head=True,
            obs_version="v9_all_deck",
            critic_mode="scalar",
        )
        model.eval()
        return model

    def _buffers(self):
        from balatro_fsd.review.postgame_review import _allocate_pool_obs_buffers

        buffers = _allocate_pool_obs_buffers(3, "v9_all_deck")
        buffers["global"][:, 1] = 1.0  # selecting_hand
        return buffers

    def _reference_decode(self, model, buffers):
        from balatro_fsd.review.postgame_review import (
            POINTER_DISCARD,
            POINTER_ENTITY_ACTION_TYPES,
            POINTER_PLAY,
            SUBSET_MAX,
            _forward_public_tokens,
            _pool_build_device_inputs,
        )
        from balatro_fsd.training.policy_math import sample_pointer_policy

        device = torch.device("cpu")
        capacity = int(buffers["global"].shape[0])
        inputs = _pool_build_device_inputs(
            buffers,
            version="v9_all_deck",
            capacity=capacity,
            device=device,
            physics_skip=False,
            physics_skip_dim=0,
            non_blocking_h2d=False,
            copy_stream=None,
        )
        subset_kwargs = {
            "play_masks": inputs["play_masks_t"],
            "play_feats": inputs["play_feats_t"],
            "play_counts": inputs["play_counts_t"],
            "disc_masks": inputs["disc_masks_t"],
            "disc_feats": inputs["disc_feats_t"],
            "disc_counts": inputs["disc_counts_t"],
        }
        with torch.no_grad():
            out = _forward_public_tokens(
                model,
                inputs["g_t"],
                inputs["groups"],
                inputs["cat_t"],
                inputs["pad_t"],
                physics_summary=inputs["ps_t"],
                entity_mask=inputs["ent_mask_t"],
                compute_pointer_entity=True,
                subset_kwargs=subset_kwargs,
            )
            ptr = sample_pointer_policy(
                model,
                out,
                action_type_mask=inputs["at_mask_t"],
                entity_mask=inputs["ent_mask_t"],
                pad_mask=inputs["pad_t"],
                card_active=inputs["card_active_t"],
                card_min=inputs["card_min_t"],
                card_max=inputs["card_max_t"],
                card_allowed=inputs["card_allowed_t"],
                card_forced=inputs["card_forced_t"],
                action_mode="argmax",
            )
            actions = ptr["action_types"].detach().cpu().numpy().astype(np.int64)
            slots = ptr["entity_slots"].detach().cpu().numpy().astype(np.int64)
            targets = (
                ptr["card_targets"].detach().cpu().numpy().astype(np.int64) & 0xFFFF
            )
            play_logits = out["play_subset_logits"].detach().float().cpu().numpy()
            disc_logits = out["disc_subset_logits"].detach().float().cpu().numpy()
            p_win = out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
        entity_slots = np.where(
            np.isin(actions, POINTER_ENTITY_ACTION_TYPES), slots, 0
        ).astype(np.int64)
        card_masks = np.zeros((capacity,), dtype=np.uint32)
        subset_slots = np.arange(SUBSET_MAX, dtype=np.int64)[None, :]
        play_rows = np.flatnonzero(
            (actions == POINTER_PLAY) & (buffers["play_counts"] > 0)
        )
        if play_rows.size:
            counts = np.minimum(buffers["play_counts"][play_rows], SUBSET_MAX)
            valid = subset_slots < counts.astype(np.int64)[:, None]
            masked = np.where(valid, play_logits[play_rows], -np.inf)
            choice = np.argmax(masked, axis=1)
            card_masks[play_rows] = buffers["play_masks"][play_rows, choice]
        disc_rows = np.flatnonzero(
            (actions == POINTER_DISCARD) & (buffers["disc_counts"] > 0)
        )
        if disc_rows.size:
            counts = np.minimum(buffers["disc_counts"][disc_rows], SUBSET_MAX)
            valid = subset_slots < counts.astype(np.int64)[:, None]
            masked = np.where(valid, disc_logits[disc_rows], -np.inf)
            choice = np.argmax(masked, axis=1)
            card_masks[disc_rows] = buffers["disc_masks"][disc_rows, choice]
        return {
            "actions": actions,
            "entity_slots": entity_slots,
            "card_masks": card_masks,
            "target_masks": targets.astype(np.uint32),
            "p_win": np.ascontiguousarray(p_win, dtype=np.float32),
        }

    def test_pool_forward_decode_exact_and_dtype_preserved(self) -> None:
        from balatro_fsd.review.postgame_review import _pool_forward_decode

        model = self._model()
        buffers = self._buffers()
        kwargs = dict(
            model=model,
            buffers=buffers,
            device=torch.device("cpu"),
            obs_version="v9_all_deck",
            physics_skip=False,
            physics_skip_dim=0,
        )
        got_checked = _pool_forward_decode(check_finite=True, **kwargs)
        got_unchecked = _pool_forward_decode(check_finite=False, **kwargs)
        ref = self._reference_decode(model, buffers)
        for key in ("actions", "entity_slots", "card_masks", "target_masks", "p_win"):
            np.testing.assert_array_equal(got_checked[key], ref[key])
            np.testing.assert_array_equal(got_unchecked[key], ref[key])
        self.assertEqual(got_checked["actions"].dtype, np.int64)
        self.assertEqual(got_checked["entity_slots"].dtype, np.int64)
        self.assertEqual(got_checked["card_masks"].dtype, np.uint32)
        self.assertEqual(got_checked["target_masks"].dtype, np.uint32)
        self.assertEqual(got_checked["p_win"].dtype, np.float32)

    def test_check_finite_reports_first_nonfinite_key(self) -> None:
        import balatro_fsd.review.postgame_review as pr

        model = self._model()
        buffers = self._buffers()

        def fake_forward(*_args, **_kwargs):
            return {
                "policy_logits": torch.zeros((3, 17)),
                "p_win_prob": torch.zeros((3,)),
                "play_subset_logits": torch.full((3, 4), float("nan")),
                "disc_subset_logits": torch.zeros((3, 4)),
                "pointer_entity_logits": torch.zeros((3, 17, 49)),
            }

        with (
            mock.patch.object(pr, "_forward_public_tokens", side_effect=fake_forward),
            self.assertRaisesRegex(
                RuntimeError, "non-finite pooled forward output: play_subset_logits"
            ),
        ):
            pr._pool_forward_decode(
                model,
                buffers,
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
                check_finite=True,
            )

        def fake_forward_two_bad(*_args, **_kwargs):
            return {
                "policy_logits": torch.full((3, 17), float("inf")),
                "p_win_prob": torch.zeros((3,)),
                "play_subset_logits": torch.full((3, 4), float("nan")),
                "disc_subset_logits": torch.zeros((3, 4)),
                "pointer_entity_logits": torch.zeros((3, 17, 49)),
            }

        with (
            mock.patch.object(
                pr, "_forward_public_tokens", side_effect=fake_forward_two_bad
            ),
            self.assertRaisesRegex(
                RuntimeError, "non-finite pooled forward output: policy_logits"
            ),
        ):
            pr._pool_forward_decode(
                model,
                buffers,
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
                check_finite=True,
            )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestP7ConsolidatedModuleStats(unittest.TestCase):
    def test_grad_and_update_stats_exact_vs_per_param_item(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            _classify_param_module,
            _module_grad_sq_stats,
            _module_update_sq_stats,
        )

        torch.manual_seed(11)
        shapes = {
            "encoder.proj.weight": (96, 64),
            "readout_proj.weight": (64, 32),
            "pointer_type_head.weight": (17, 32),
            "play_scorer.weight": (33, 32),
            "value_head.weight": (51, 32),
            "encoder.nograd.weight": (8, 8),
        }
        params: list[tuple[str, torch.Tensor]] = []
        for name, shape in shapes.items():
            p = torch.nn.Parameter(torch.randn(shape))
            if name.endswith("nograd.weight"):
                p.grad = None
            else:
                p.grad = torch.randn(shape)
            params.append((name, p))
        w_before = {
            name: p.detach().clone() for name, p in params
        }
        with torch.no_grad():
            for _name, p in params:
                p.add_(torch.randn_like(p) * 0.01)

        # Old per-parameter .item() reference logic (exact order preserved).
        ref_g: dict[str, float] = {}
        ref_diff: dict[str, float] = {}
        ref_base: dict[str, float] = {}
        ref_has: dict[str, bool] = {}
        for name, p in params:
            grp = _classify_param_module(name)
            ref_g.setdefault(grp, 0.0)
            ref_diff.setdefault(grp, 0.0)
            ref_base.setdefault(grp, 0.0)
            ref_has.setdefault(grp, False)
            if p.grad is not None:
                gv = p.grad.detach().float()
                ref_g[grp] += float(torch.sum(gv * gv).item())
            ref_has[grp] = True
            wb = w_before[name]
            dw = p.detach().float() - wb.float()
            wf = wb.float()
            ref_diff[grp] += float(torch.sum(dw * dw).item())
            ref_base[grp] += float(torch.sum(wf * wf).item())

        from balatro_fsd.training.ppo_trainer import MODULE_DIAG_GROUPS

        for grp in MODULE_DIAG_GROUPS:
            ref_g.setdefault(grp, 0.0)
            ref_diff.setdefault(grp, 0.0)
            ref_base.setdefault(grp, 0.0)
            ref_has.setdefault(grp, False)

        with torch.no_grad():
            got_g = _module_grad_sq_stats(params)
            got_diff, got_base, got_has = _module_update_sq_stats(
                params, w_before
            )
        self.assertEqual(got_g, ref_g)
        self.assertEqual(got_diff, ref_diff)
        self.assertEqual(got_base, ref_base)
        self.assertEqual(got_has, ref_has)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestP9SharedWeightHashNoCopy(unittest.TestCase):
    def test_model_weight_hashes_from_shared_matches_module_and_avoids_large_copy(self) -> None:
        import multiprocessing.shared_memory as shm_mod

        from balatro_fsd.training.checkpoint import model_weight_hashes
        from balatro_fsd.training.shared_ring import (
            build_weight_layout,
            model_weight_hashes_from_shared,
            write_state_dict_to_shared,
        )

        class _Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                torch.manual_seed(3)
                self.encoder = torch.nn.Linear(1024, 1024, bias=False)
                self.value_head = torch.nn.Linear(128, 128, bias=False)
                self.play_scorer = torch.nn.Linear(64, 64, bias=False)

        model = _Tiny()
        sd = dict(model.state_dict())
        layout = build_weight_layout(sd)
        shm = shm_mod.SharedMemory(create=True, size=int(layout["total_bytes"]))
        try:
            write_state_dict_to_shared(shm, layout, sd, generation=5)
            expected = model_weight_hashes(model)
            self.assertEqual(
                model_weight_hashes_from_shared(
                    shm, layout, key_order=list(sd.keys())
                ),
                expected,
            )
            # Warm up lazy imports before measuring allocation peak.
            model_weight_hashes_from_shared(shm, layout, key_order=list(sd.keys()))
            total_bytes = int(layout["used_bytes"])
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                got = model_weight_hashes_from_shared(
                    shm, layout, key_order=list(sd.keys())
                )
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(got, expected)
            # Legacy arr.tobytes() copies each tensor (largest > 4MB); zero-copy must
            # stay well below a quarter of the total serialized weight bytes.
            self.assertLess(peak, total_bytes // 4)
        finally:
            shm.close()
            shm.unlink()


if __name__ == "__main__":
    unittest.main()
