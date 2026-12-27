"""Focused tests for v38 loop fixes H1/H2/H5/H6/H7/H8 and M4 counters."""

from __future__ import annotations

import contextlib
import importlib.util
import tempfile
import time
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import (
    CATEGORY_BLIND_SELECT,
    CATEGORY_PACK_OPENING,
    CATEGORY_SHOP_DECISION,
    CL_ABORTED,
    CL_CLEARED,
    CL_LOST,
    CandidateRolloutResult,
    CandidateSpec,
    DecisionView,
    PointerAction,
    ReviewConfig,
    _action_policy_logp,
    _card_target_candidates_for_row,
    _select_rollout_mode_and_steps,
    build_policy_candidates,
    classify_inflection,
    exit_train_seeds,
    load_exit_dataset,
    make_public_obs,
    validate_exit_train_seed,
    validate_exit_train_seed_range,
    write_exit_dataset,
)

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]


def _load_eval_module():
    path = REPO / "scripts" / "eval_closed_loop_search.py"
    spec = importlib.util.spec_from_file_location("eval_closed_loop_search_fix_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_tiny_checkpoint(path: Path) -> Path:
    from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint as make_ckpt

    return make_ckpt(path)


def _global(phase_idx: int, *, dollars: int = 10, hands_left: int = 4) -> np.ndarray:
    g = np.zeros((211,), dtype=np.float32)
    g[phase_idx] = 1.0
    g[6] = 0.375
    g[8] = 1.0
    g[9] = dollars / 25.0
    g[10] = hands_left / 6.0
    return g


def _obs(phase_idx: int = 1, *, action_type_mask: int = (1 << 3) | (1 << 4)):
    return make_public_obs(
        global_obs=_global(phase_idx),
        group_obs=np.zeros((825,), dtype=np.float32),
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.zeros((64,), dtype=np.float32),
        action_type_mask=action_type_mask,
        entity_mask=np.zeros((17,), dtype=np.uint64),
        play_masks=np.asarray([3] + [0] * 255, dtype=np.uint16),
        play_feats=np.zeros((256, 10), dtype=np.float32),
        play_counts=1,
        disc_masks=np.asarray([1] + [0] * 255, dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=1,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


class TestSeedMaxIndexConfigurable(unittest.TestCase):
    def test_seed_validation_default_and_extended_bounds(self) -> None:
        self.assertEqual(
            validate_exit_train_seed("EXIT_TRAIN_1999"), "EXIT_TRAIN_1999"
        )
        with self.assertRaises(ValueError):
            validate_exit_train_seed("EXIT_TRAIN_2000")
        self.assertEqual(
            validate_exit_train_seed("EXIT_TRAIN_9999", max_index=9999),
            "EXIT_TRAIN_9999",
        )
        self.assertEqual(
            exit_train_seeds(9998, 2, max_index=9999),
            ["EXIT_TRAIN_9998", "EXIT_TRAIN_9999"],
        )
        self.assertEqual(
            validate_exit_train_seed_range(9000, 1000, max_index=9999),
            (9000, 1000),
        )
        with self.assertRaises(ValueError):
            validate_exit_train_seed_range(9000, 1001, max_index=9999)
        # Forbidden benchmark/sealed prefixes stay forbidden at any bound.
        for bad in (
            "GOLD_BENCH_0",
            "WHITE_BENCH_0",
            "GOLD_HOLDOUT1_0",
            "SEALED_HOLDOUT2_0",
            "DIAG_PROBE_W_0",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_exit_train_seed(bad, max_index=9999)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_review_config_extended_seed_range(self) -> None:
        ReviewConfig(
            seeds_start=9000,
            num_seeds=100,
            exit_seed_max_index=9999,
        ).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(seeds_start=9000, num_seeds=100).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(max_aborted_frac=1.1).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(max_aborted_frac=-0.1).validate()
        ReviewConfig(max_aborted_frac=0.0).validate()
        ReviewConfig(max_aborted_frac=1.0).validate()

    @unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
    def test_exit_dataset_high_seed_needs_matching_bound(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset
        from tests.unit.test_v38a_exit_training import _write_synthetic_exit_npz

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = tmp / "high.npz"
            _write_synthetic_exit_npz(p, n=2, seed_prefix="EXIT_TRAIN_")
            data = dict(np.load(p, allow_pickle=False))
            data["seed_ids"] = np.asarray(["EXIT_TRAIN_9998", "EXIT_TRAIN_9999"])
            np.savez_compressed(p, **data)
            try:
                ExitDistillationDataset(p)
                self.fail("default seed max index must reject EXIT_TRAIN_9999")
            except ValueError:
                pass
            ds = ExitDistillationDataset(p, exit_seed_max_index=9999)
            self.assertEqual(ds.size, 2)
            self.assertIn("EXIT_TRAIN_9999", ds.seed_ids)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestH1H5CategoriesAbortedGateAndModes(unittest.TestCase):
    def _view(self, phase_idx: int) -> DecisionView:
        obs = _obs(phase_idx, action_type_mask=(1 << 3) | (1 << 5) | (1 << 10))
        phase_names = (
            "blind_select",
            "selecting_hand",
            "round_eval",
            "shop",
            "pack_opening",
            "game_over",
        )
        return DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=0,
            phase_idx=phase_idx,
            phase=phase_names[phase_idx],
            orig_action=PointerAction(3, 0, 3, 0),
            p_win_prob=0.5,
            prev_p_win_prob=0.5,
            public_obs=obs,
        )

    def test_opt_in_shop_pack_blind_categories_and_legacy_default(self) -> None:
        shop_view = self._view(3)
        self.assertIsNone(classify_inflection(shop_view))
        cls = classify_inflection(shop_view, categories=(CATEGORY_SHOP_DECISION,))
        self.assertIsNotNone(cls)
        assert cls is not None
        self.assertEqual(cls.category, CATEGORY_SHOP_DECISION)
        self.assertIn("shop_decision", cls.triggers)

        pack_view = self._view(4)
        self.assertIsNone(classify_inflection(pack_view))
        cls_pack = classify_inflection(pack_view, categories=(CATEGORY_PACK_OPENING,))
        self.assertIsNotNone(cls_pack)
        assert cls_pack is not None
        self.assertEqual(cls_pack.category, CATEGORY_PACK_OPENING)

        blind_view = self._view(0)
        self.assertIsNone(classify_inflection(blind_view))
        cls_blind = classify_inflection(
            blind_view, categories=(CATEGORY_BLIND_SELECT,)
        )
        self.assertIsNotNone(cls_blind)
        assert cls_blind is not None
        self.assertEqual(cls_blind.category, CATEGORY_BLIND_SELECT)

    def test_mode_selection_for_pack_blind_shop_and_combat_unchanged(self) -> None:
        cfg = ReviewConfig(horizon_steps=57, sell_multi_round_blinds=2)
        cand = [CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True)]
        self.assertEqual(
            _select_rollout_mode_and_steps(4, cand, cfg), ("pack", 57)
        )
        self.assertEqual(
            _select_rollout_mode_and_steps(0, cand, cfg), ("blind", 57)
        )
        self.assertEqual(
            _select_rollout_mode_and_steps(3, cand, cfg), ("shop", 57)
        )
        self.assertEqual(
            _select_rollout_mode_and_steps(1, cand, cfg), ("combat", 57)
        )
        sell = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(13, 18, 0, 0)),
        ]
        self.assertEqual(
            _select_rollout_mode_and_steps(1, sell, cfg),
            ("combat_multi:2", max(57, 96)),
        )

    def test_sell_joker_noncombat_phases_route_to_combat_multi(self) -> None:
        cfg = ReviewConfig(horizon_steps=40, sell_multi_round_blinds=2)
        sell_cands = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(13, 18, 0, 0)),
        ]
        no_sell = [CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True)]
        for phase_idx, normal_mode in ((3, "shop"), (4, "pack"), (0, "blind")):
            self.assertEqual(
                _select_rollout_mode_and_steps(phase_idx, sell_cands, cfg),
                ("combat_multi:2", 96),
            )
            self.assertEqual(
                _select_rollout_mode_and_steps(phase_idx, no_sell, cfg),
                (normal_mode, 40),
            )
        cfg_single = ReviewConfig(horizon_steps=40, sell_multi_round_blinds=1)
        self.assertEqual(
            _select_rollout_mode_and_steps(3, sell_cands, cfg_single),
            ("shop", 40),
        )
        self.assertEqual(
            _select_rollout_mode_and_steps(4, sell_cands, cfg_single),
            ("pack", 40),
        )
        self.assertEqual(
            _select_rollout_mode_and_steps(0, sell_cands, cfg_single),
            ("blind", 40),
        )

    @unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
    def test_native_backend_noncombat_sell_routes_to_combat_multi(self) -> None:
        from balatro_fsd.review.postgame_review import NativeClosedLoopBackend

        obs = _obs(3)
        calls: list[tuple[str, int]] = []

        class FakeRollout:
            def __init__(self, world_count: int) -> None:
                self.world_count = world_count

            def write_obs(self, status, *rest) -> None:
                status[:] = CL_LOST

            def abort_running(self) -> None:
                pass

        class FakeArena:
            def start_closed_loop_rollout(
                self,
                mode,
                _row_indices,
                at_arr,
                slot_arr,
                cm_arr,
                tm_arr,
                counts,
                n_candidates,
                k_rollouts,
                horizon_play_actions,
                horizon_steps,
                budget_ms,
            ):
                calls.append((str(mode), int(horizon_steps)))
                return FakeRollout(int(n_candidates) * int(k_rollouts))

        cands = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(13, 18, 0, 0)),
        ]
        no_sell = [CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True)]
        for phase_idx, phase, normal_mode in (
            (3, "shop", "shop"),
            (4, "pack_opening", "pack"),
            (0, "blind_select", "blind"),
        ):
            view = DecisionView(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=0,
                phase_idx=phase_idx,
                phase=phase,
                orig_action=PointerAction(3, 0, 3, 0),
                p_win_prob=0.5,
                prev_p_win_prob=0.5,
                public_obs=obs,
            )
            backend = NativeClosedLoopBackend(
                arena=FakeArena(),
                row_index=0,
                model=None,
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
                sell_multi_round_blinds=2,
            )
            seeds = [[f"FRESH_{c}_{r}" for r in range(2)] for c in range(len(cands))]
            calls.clear()
            backend.simulate(
                view,
                cands,
                seeds,
                horizon_play_actions=8,
                horizon_steps=32,
                budget_ms=1000.0,
            )
            self.assertEqual(calls, [("combat_multi:2", 96)])
            calls.clear()
            backend.simulate(
                view,
                no_sell,
                [[f"FRESH_0_{r}" for r in range(2)]],
                horizon_play_actions=8,
                horizon_steps=32,
                budget_ms=1000.0,
            )
            self.assertEqual(calls, [(normal_mode, 32)])

    def test_max_aborted_frac_gate_and_candidate_recording(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator

        # Phase-1 critical combat trigger: hands_left <= 2.
        obs = make_public_obs(
            global_obs=_global(1, hands_left=1),
            group_obs=np.zeros((825,), dtype=np.float32),
            cat_ids=np.zeros((336,), dtype=np.int64),
            pad_mask=np.zeros((49,), dtype=np.uint8),
            physics_summary=np.zeros((64,), dtype=np.float32),
            action_type_mask=(1 << 3) | (1 << 4),
            entity_mask=np.zeros((17,), dtype=np.uint64),
            play_masks=np.asarray([3] + [0] * 255, dtype=np.uint16),
            play_feats=np.zeros((256, 10), dtype=np.float32),
            play_counts=1,
            disc_masks=np.asarray([1] + [0] * 255, dtype=np.uint16),
            disc_feats=np.zeros((256, 10), dtype=np.float32),
            disc_counts=1,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        view = DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=0,
            phase_idx=1,
            phase="selecting_hand",
            orig_action=PointerAction(3, 0, 3, 0),
            p_win_prob=0.5,
            prev_p_win_prob=0.5,
            public_obs=obs,
        )
        cands = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(4, 0, 1, 0)),
        ]

        class Backend:
            def __init__(self, orig_status: int) -> None:
                self.orig_status = orig_status

            def simulate(
                self,
                view,
                candidates,
                rollout_seed_ids,
                *,
                horizon_play_actions,
                horizon_steps,
                budget_ms,
            ):
                return [
                    CandidateRolloutResult(
                        action=candidates[0].action,
                        scores=np.asarray([0.2, 0.2, 0.2, 0.2], dtype=np.float64),
                        statuses=np.asarray(
                            [self.orig_status] * 4, dtype=np.uint8
                        ),
                        rollout_seed_ids=tuple(rollout_seed_ids[0]),
                    ),
                    CandidateRolloutResult(
                        action=candidates[1].action,
                        scores=np.asarray([0.8, 0.8, 0.8, 0.8], dtype=np.float64),
                        statuses=np.asarray([CL_CLEARED] * 4, dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[1]),
                    ),
                ]

        cfg = ReviewConfig(
            rollouts_k=4,
            min_delta_pwin=0.05,
            z_thresh=0.0,
            max_aborted_frac=0.5,
        )
        review = CounterfactualSimulator(Backend(CL_ABORTED), cfg).evaluate(
            view, cands
        )
        self.assertFalse(review.accepted)
        self.assertEqual(review.reject_reason, "aborted_frac_exceeded")
        self.assertAlmostEqual(review.candidates[0].aborted_frac, 1.0)
        self.assertAlmostEqual(review.candidates[1].aborted_frac, 0.0)

        cfg_off = ReviewConfig(rollouts_k=4, min_delta_pwin=0.05, z_thresh=0.0)
        review_off = CounterfactualSimulator(Backend(CL_ABORTED), cfg_off).evaluate(
            view, cands
        )
        self.assertTrue(review_off.accepted)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "aborted.jsonl"
            write_exit_dataset([review], out, save_all_candidates=True)
            loaded = load_exit_dataset(out)
            self.assertAlmostEqual(
                float(loaded["records"][0]["orig_aborted_frac"]), 1.0
            )
            self.assertAlmostEqual(
                float(loaded["arrays"]["candidate_aborted_frac"][0, 0]), 1.0
            )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestH2CardTargetCandidates(unittest.TestCase):
    def test_action_logp_and_candidate_use_card_target_lookup(self) -> None:
        at_mask = (1 << 3) | (1 << 15)
        ent = np.zeros((17,), dtype=np.uint64)
        ent[15] = np.uint64(1 << 27)
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[3] = 0.0
        lp_type[15] = 2.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[15, 27] = -0.5
        play_masks = np.asarray([3] + [0] * 255, dtype=np.uint16)
        play_logits = np.full((256,), -10.0, dtype=np.float64)
        play_logits[0] = 0.0
        lookup = {(15, 27): (0b101, -0.75)}
        cands = build_policy_candidates(
            orig_action=PointerAction(3, 0, 3, 0),
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_logits=play_logits,
            play_masks=play_masks,
            play_count=1,
            disc_logits=np.zeros((256,), dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
            disc_count=0,
            action_type_mask=at_mask,
            entity_mask=ent,
            candidates_m=3,
            card_target_lookup=lookup,
        )
        entity_cands = [c for c in cands if c.action.action_type == 15]
        self.assertEqual(len(entity_cands), 1)
        ec = entity_cands[0]
        self.assertEqual(ec.action.target_mask, 0b101)
        expected = 2.0 - 0.5 - 0.75
        self.assertAlmostEqual(float(ec.policy_logp), expected, places=6)
        orig_lp = _action_policy_logp(
            PointerAction(15, 27, 0, 0b101),
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_lp=np.zeros((0,), dtype=np.float64),
            play_masks=play_masks,
            disc_lp=np.zeros((0,), dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
            card_target_lookup=lookup,
        )
        self.assertAlmostEqual(float(orig_lp), expected, places=6)

    def test_card_target_helper_generates_legal_mask_from_model(self) -> None:
        from balatro_fsd.review.postgame_review import (
            _eval_batch,
            _run_obs_buffers,
            load_review_model,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_tiny_checkpoint(tmp / "tiny.pt")
            model, *_ = load_review_model(ckpt, use_ema=False, device="cpu")
            obs = make_public_obs(
                global_obs=_global(3),
                group_obs=np.zeros((825,), dtype=np.float32),
                cat_ids=np.zeros((336,), dtype=np.int64),
                pad_mask=np.zeros((49,), dtype=np.uint8),
                physics_summary=np.zeros((64,), dtype=np.float32),
                action_type_mask=(1 << 3) | (1 << 15),
                entity_mask=np.asarray(
                    [0] * 15 + [1 << 27, 0], dtype=np.uint64
                ),
                card_active=np.asarray([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
                card_min=np.asarray([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
                card_max=np.asarray([2, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8),
                card_allowed=np.asarray(
                    [0b1011, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint32
                ),
                card_forced=np.zeros((9,), dtype=np.uint32),
                play_masks=np.zeros((256,), dtype=np.uint16),
                play_feats=np.zeros((256, 10), dtype=np.float32),
                play_counts=0,
                disc_masks=np.zeros((256,), dtype=np.uint16),
                disc_feats=np.zeros((256, 10), dtype=np.float32),
                disc_counts=0,
                macro_action_mask=np.ones((36,), dtype=np.uint8),
            )
            buffers = _run_obs_buffers(1, "v9_all_deck")
            buffers["global"][0] = obs.global_obs
            buffers["group"][0] = obs.group_obs
            buffers["cat"][0] = obs.cat_ids
            buffers["pad"][0] = obs.pad_mask
            buffers["physics"][0] = obs.physics_summary
            buffers["at_mask"][0] = np.uint32(obs.action_type_mask)
            buffers["entity_mask"][0] = obs.entity_mask
            buffers["card_active"][0] = obs.card_active
            buffers["card_min"][0] = obs.card_min
            buffers["card_max"][0] = obs.card_max
            buffers["card_allowed"][0] = obs.card_allowed
            buffers["card_forced"][0] = obs.card_forced
            buffers["play_masks"][0] = obs.play_masks
            buffers["play_feats"][0] = obs.play_feats
            buffers["play_counts"][0] = obs.play_counts
            buffers["disc_masks"][0] = obs.disc_masks
            buffers["disc_feats"][0] = obs.disc_feats
            buffers["disc_counts"][0] = obs.disc_counts
            out_batch, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=1,
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
            )
            self.assertIn("pointer_encoded", out_batch)
            orig = PointerAction(
                action_type=int(decoded["actions"][0]),
                entity_slot=int(decoded["entity_slots"][0]),
                card_mask=int(decoded["card_masks"][0]),
                target_mask=int(decoded["target_masks"][0]) & 0xFFFF,
            )
            lookup, orig_card_logp = _card_target_candidates_for_row(
                model,
                out_batch,
                buffers,
                0,
                obs,
                orig,
                device=torch.device("cpu"),
            )
            self.assertIn((15, 27), lookup)
            target_mask, card_lp = lookup[(15, 27)]
            self.assertGreaterEqual(int(target_mask).bit_count(), 1)
            self.assertLessEqual(int(target_mask).bit_count(), 2)
            self.assertTrue(int(target_mask) & ~0b1011 == 0)
            self.assertTrue(np.isfinite(card_lp))
            # The helper's lookup is legal under the same card metadata as the
            # model teacher-forced card-target decoder.
            self.assertTrue(np.isfinite(orig_card_logp))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestH7ExitDatasetMixAndBalanced(unittest.TestCase):
    def _make_npz(self, path: Path, *, seed_offset: int, phases, categories) -> Path:
        from tests.unit.test_v38a_exit_training import _write_synthetic_exit_npz

        _write_synthetic_exit_npz(path, n=4)
        data = dict(np.load(path, allow_pickle=False))
        data["seed_ids"] = np.asarray(
            [f"EXIT_TRAIN_{seed_offset + i}" for i in range(4)]
        )
        data["phases"] = np.asarray(phases)
        data["categories"] = np.asarray(categories)
        np.savez_compressed(path, **data)
        return path

    def test_multi_generation_weights_recent_and_balanced(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            a = self._make_npz(
                tmp / "a.npz",
                seed_offset=0,
                phases=["selecting_hand"] * 4,
                categories=["combat_critical"] * 4,
            )
            b = self._make_npz(
                tmp / "b.npz",
                seed_offset=4,
                phases=["shop"] * 4,
                categories=["shop_decision"] * 4,
            )
            single = ExitDistillationDataset(a)
            self.assertEqual(single.size, 4)
            self.assertEqual(single.seed_ids, [f"EXIT_TRAIN_{i}" for i in range(4)])
            self.assertIsNone(single._sampling_weights)
            self.assertIsNone(single.sample_weights)
            self.assertEqual(single.phases, ["selecting_hand"] * 4)
            self.assertEqual(single.categories, ["combat_critical"] * 4)

            mixed = ExitDistillationDataset([a, b])
            self.assertEqual(mixed.size, 8)
            self.assertEqual(len(mixed.npz_paths), 2)
            self.assertEqual(len(mixed.phases), 8)
            self.assertEqual(mixed.phases[:4], ["selecting_hand"] * 4)
            self.assertEqual(mixed.phases[4:], ["shop"] * 4)
            self.assertEqual(mixed.categories[4:], ["shop_decision"] * 4)
            self.assertFalse(mixed.has_gise_candidates)
            self.assertAlmostEqual(float(mixed.sample_weights.sum()), 1.0, places=9)

            recent = ExitDistillationDataset(f"{a},{b}", recent_k=1)
            self.assertEqual(recent.size, 4)
            self.assertEqual(recent.seed_ids[0], "EXIT_TRAIN_4")
            self.assertEqual(recent.seed_ids[-1], "EXIT_TRAIN_7")

            combined = ExitDistillationDataset(
                f"{a},{b},{a}", recent_k=2, weights="0.1,0.7,0.2"
            )
            self.assertEqual(combined.size, 8)
            self.assertAlmostEqual(
                float(combined.sample_weights[:4].sum()), 0.7 / 0.9, places=9
            )
            self.assertAlmostEqual(
                float(combined.sample_weights[4:].sum()), 0.2 / 0.9, places=9
            )
            truncated_weights = ExitDistillationDataset(
                f"{a},{b}", recent_k=2, weights="0.7,0.2"
            )
            self.assertAlmostEqual(
                float(truncated_weights.sample_weights[:4].sum()),
                0.7 / 0.9,
                places=9,
            )

            weighted = ExitDistillationDataset(
                f"{a},{b}", weights="0.8,0.2"
            )
            w = weighted.sample_weights
            self.assertAlmostEqual(float(w[:4].sum()), 0.8, places=9)
            self.assertAlmostEqual(float(w[4:].sum()), 0.2, places=9)

            balanced = ExitDistillationDataset(
                f"{a},{b}", balanced_sampling=True
            )
            wb = balanced.sample_weights
            # Two equal-size, equal-weight sources with one group each -> exact
            # group balance (each group gets 0.5 total mass).
            self.assertAlmostEqual(float(wb[:4].sum()), 0.5, places=9)
            self.assertAlmostEqual(float(wb[4:].sum()), 0.5, places=9)
            self.assertTrue(bool(np.allclose(wb[:4], wb[:4][0])))
            self.assertTrue(bool(np.allclose(wb[4:], wb[4:][0])))

            with self.assertRaises(ValueError):
                ExitDistillationDataset(f"{a},{b}", weights="1,2,3")
            with self.assertRaises(ValueError):
                ExitDistillationDataset(f"{a},{b}", recent_k=0)
            with self.assertRaises(ValueError):
                ExitDistillationDataset(f"{a},{b}", weights="0,0")


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestH6SearchLeafAndGiseExport(unittest.TestCase):
    def test_aggregate_uses_pwin_aborted_leaf_scores(self) -> None:
        mod = _load_eval_module()
        scores = np.asarray([0.8, 0.4, 0.0, np.nan], dtype=np.float64)
        statuses = np.asarray(
            [CL_CLEARED, CL_ABORTED, CL_LOST, CL_ABORTED], dtype=np.uint8
        )
        # First three include calibrated p_win for aborted; last is legacy NaN.
        self.assertAlmostEqual(
            float(mod._aggregate_candidate_worlds(scores, statuses, 0, 3)),
            (0.8 + 0.4 + 0.0) / 3.0,
            places=6,
        )
        self.assertAlmostEqual(
            float(mod._aggregate_candidate_worlds(scores, statuses, 1, 3)),
            (0.4 + 0.0 + 0.0) / 3.0,
            places=6,
        )

    def test_evaluate_rollout_pwin_leaf_source(self) -> None:
        mod = _load_eval_module()

        class FakeRollout:
            world_count = 2

            def write_obs(self, status, *rest) -> None:
                status[:] = (CL_CLEARED, CL_CLEARED)
                for arr in rest:
                    if hasattr(arr, "fill"):
                        with contextlib.suppress(TypeError, ValueError):
                            arr.fill(0)

            def abort_running(self) -> None:
                pass

        original_forward = mod._forward_tokens
        mod._forward_tokens = lambda *args, **kwargs: {
            "p_win_prob": torch.tensor([0.25, 0.75], dtype=torch.float32)
        }
        try:
            scores, statuses = mod._evaluate_rollout(
                rollout=FakeRollout(),
                model=object(),
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
                budget_ms=1000.0,
                start_time=time.perf_counter(),
                max_iters=4,
                nan_counter=[0],
                leaf_value_source="p_win",
            )
        finally:
            mod._forward_tokens = original_forward
        self.assertEqual(statuses.tolist(), [CL_CLEARED, CL_CLEARED])
        self.assertAlmostEqual(float(scores[0]), 0.25, places=6)
        self.assertAlmostEqual(float(scores[1]), 0.75, places=6)

    def test_make_v38_gise_review_and_write_dataset(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        mod = _load_eval_module()
        obs = _obs(1)
        global_f = obs.global_obs[None, :]
        group_f = obs.group_obs[None, :]
        cat_f = obs.cat_ids[None, :]
        pad_f = obs.pad_mask[None, :]
        physics_f = obs.physics_summary[None, :]
        masks = np.ones((1, 36), dtype=np.uint8)
        at_buf = np.asarray([obs.action_type_mask], dtype=np.uint32)
        ent_buf = obs.entity_mask[None, :]
        card_active_buf = np.zeros((1, 9), dtype=np.uint8)
        card_min_buf = np.zeros((1, 9), dtype=np.uint8)
        card_max_buf = np.zeros((1, 9), dtype=np.uint8)
        card_allowed_buf = np.zeros((1, 9), dtype=np.uint32)
        card_forced_buf = np.zeros((1, 9), dtype=np.uint32)
        play_m = obs.play_masks[None, :]
        play_f = obs.play_feats[None, :, :]
        play_c = np.asarray([obs.play_counts], dtype=np.int32)
        disc_m = obs.disc_masks[None, :]
        disc_f = obs.disc_feats[None, :, :]
        disc_c = np.asarray([obs.disc_counts], dtype=np.int32)
        cands = [(3, 0, 3, 0), (4, 0, 1, 0)]
        scores = np.asarray([0.6, 0.5, 0.7, 0.8], dtype=np.float32)
        statuses = np.asarray([CL_CLEARED, CL_ABORTED, CL_LOST, CL_LOST], dtype=np.uint8)
        type_logp_row = np.full((17,), -np.log(17.0), dtype=np.float64)
        lp_ent_row = np.full((17, 49), -np.log(49.0), dtype=np.float64)
        play_logits_row = np.zeros((1, 256), dtype=np.float32)
        disc_logits_row = np.zeros((1, 256), dtype=np.float32)
        review = mod._make_v38_gise_review(
            kind="combat",
            seed="EXIT_TRAIN_0",
            stake=8,
            decision_index=3,
            phase="selecting_hand",
            obs_version="v9_all_deck",
            row=0,
            global_f=global_f,
            group_f=group_f,
            cat_f=cat_f,
            pad_f=pad_f,
            physics_f=physics_f,
            masks=masks,
            at_buf=at_buf,
            ent_buf=ent_buf,
            card_active_buf=card_active_buf,
            card_min_buf=card_min_buf,
            card_max_buf=card_max_buf,
            card_allowed_buf=card_allowed_buf,
            card_forced_buf=card_forced_buf,
            play_m=play_m,
            play_f=play_f,
            play_c=play_c,
            disc_m=disc_m,
            disc_f=disc_f,
            disc_c=disc_c,
            cands=cands,
            scores=scores,
            statuses=statuses,
            sel_pos=0,
            max_c=2,
            wpc=2,
            best_idx=1,
            override=True,
            confident_gain=True,
            type_logp_row=type_logp_row,
            lp_ent_row=lp_ent_row,
            play_logits_row=play_logits_row,
            disc_logits_row=disc_logits_row,
            exit_seed_max_index=9999,
        )
        self.assertIsNotNone(review)
        assert review is not None
        self.assertEqual(review.seed_id, "EXIT_TRAIN_0")
        self.assertEqual(review.category, "search_combat")
        self.assertTrue(review.accepted)
        self.assertAlmostEqual(review.candidates[0].aborted_frac, 0.5)
        self.assertAlmostEqual(review.candidates[1].aborted_frac, 0.0)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "search_gise.jsonl"
            paths = write_exit_dataset(
                [review], out, save_all_candidates=True, exit_seed_max_index=9999
            )
            self.assertTrue(paths["npz"].exists())
            loaded = load_exit_dataset(out)
            self.assertEqual(len(loaded["records"]), 1)
            self.assertEqual(
                str(loaded["arrays"]["phases"][0]), "selecting_hand"
            )
            self.assertEqual(str(loaded["arrays"]["categories"][0]), "search_combat")
            ds = ExitDistillationDataset(out, exit_seed_max_index=9999)
            self.assertEqual(ds.size, 1)
            self.assertTrue(ds.has_gise_candidates)


if __name__ == "__main__":
    unittest.main()
