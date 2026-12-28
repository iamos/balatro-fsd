"""Unit tests for the v38 public-state-only post-game review & ExIt pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from balatro_fsd.review.postgame_review import (
    EXIT_TRAIN_MAX_INDEX,
    REQUIRED_CATEGORIES,
    SCHEMA_EXIT_RECORD,
    SCHEMA_REPORT,
    CandidateRolloutResult,
    CandidateSpec,
    InflectionReview,
    PointerAction,
    ReviewConfig,
    build_autopsy_report,
    build_policy_candidates,
    build_rollout_seed_schedule,
    classify_inflection,
    evaluate_significance,
    exit_train_seeds,
    fresh_rollout_seed_ids,
    load_exit_dataset,
    make_public_obs,
    public_obs_digest,
    validate_exit_train_seed,
    validate_exit_train_seed_range,
    validate_fresh_rollout_seeds,
    write_exit_dataset,
)

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]


class TestV38SeedIsolation(unittest.TestCase):
    def test_exit_train_accepts_only_strict_range(self) -> None:
        self.assertEqual(validate_exit_train_seed("EXIT_TRAIN_0"), "EXIT_TRAIN_0")
        self.assertEqual(
            validate_exit_train_seed(f"EXIT_TRAIN_{EXIT_TRAIN_MAX_INDEX}"),
            f"EXIT_TRAIN_{EXIT_TRAIN_MAX_INDEX}",
        )
        seeds = exit_train_seeds(1998, 2)
        self.assertEqual(seeds, ["EXIT_TRAIN_1998", "EXIT_TRAIN_1999"])
        self.assertEqual(validate_exit_train_seed_range(0, 2000), (0, 2000))

    def test_rejects_benchmark_and_sealed_holdout_seeds(self) -> None:
        bad_seeds = (
            "GOLD_BENCH_0",
            "GOLD_BENCH_499",
            "WHITE_BENCH_0",
            "WHITE_BENCH_99",
            "GOLD_HOLDOUT1_0",
            "SEALED_HOLDOUT2_0",
            "SEALED_HOLDOUT2_999",
            "DIAG_PROBE_W_0",
            "STAKE_DIAG_0",
            "TOKEN_TRAIN_V37A_0",
            "EXIT_TRAIN_2000",
            "EXIT_TRAIN_-1",
            "EXIT_TRAIN_abc",
            "EXIT_TRAIN_000",
            "",
        )
        for seed in bad_seeds:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                validate_exit_train_seed(seed)
        for start, count in ((-1, 1), (0, 0), (1995, 10), (2000, 1), (0, 2001)):
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                validate_exit_train_seed_range(start, count)


class TestV38SignificanceFilter(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_accepts_clear_high_z_improvement(self) -> None:
        res = evaluate_significance(
            [0.2] * 16, [0.8] * 16, min_delta_pwin=0.05, z_thresh=1.645
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.reason, "accepted")
        self.assertAlmostEqual(res.delta_pwin, 0.6, places=9)
        self.assertGreaterEqual(res.z_score, 1.645)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_rejects_noisy_small_sample_fluke(self) -> None:
        orig = [0.2, 0.4, 0.2, 0.4]
        best = [0.9, 0.1, 0.8, 0.2]
        res = evaluate_significance(
            orig, best, min_delta_pwin=0.05, z_thresh=1.645
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "below_z_threshold")
        self.assertGreater(res.delta_pwin, 0.05)
        self.assertLess(res.z_score, 1.645)
        expected_se = (
            float(np.std(orig, ddof=1)) / 2.0
        ) ** 2 + (float(np.std(best, ddof=1)) / 2.0) ** 2
        self.assertAlmostEqual(res.combined_se, expected_se**0.5, places=9)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_rejects_small_delta_even_at_high_z(self) -> None:
        res = evaluate_significance(
            [0.50] * 16, [0.52] * 16, min_delta_pwin=0.05, z_thresh=1.645
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "below_min_delta")
        self.assertAlmostEqual(res.delta_pwin, 0.02, places=9)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_rejects_single_rollout_sample(self) -> None:
        res = evaluate_significance([0.2], [0.9], min_delta_pwin=0.05, z_thresh=1.645)
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "insufficient_rollouts")


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38FreshRngAndSimulator(unittest.TestCase):
    def _public_obs(self):
        g = np.zeros((211,), dtype=np.float32)
        g[1] = 1.0  # selecting_hand
        g[6] = 0.375  # ante 3
        g[8] = 1.0  # stake 8
        g[10] = 1.0 / 6.0  # hands_left 1
        g[78] = 0.0
        play_feats = np.zeros((256, 10), dtype=np.float32)
        play_feats[0, 2] = 1.0  # lethal PlayHand available
        obs = make_public_obs(
            global_obs=g,
            group_obs=np.linspace(0.0, 1.0, 825, dtype=np.float32),
            cat_ids=np.arange(336, dtype=np.int64) % 7,
            pad_mask=np.zeros((49,), dtype=np.uint8),
            physics_summary=np.linspace(0.0, 0.5, 64, dtype=np.float32),
            action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
            entity_mask=np.asarray(
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint64
            ),
            play_masks=np.asarray([3, 5] + [0] * 254, dtype=np.uint16),
            play_feats=play_feats,
            play_counts=2,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        return obs

    def test_fresh_rollout_seed_schedule_unique_and_never_episode_seed(self) -> None:
        obs = self._public_obs()
        digest = public_obs_digest(obs)
        schedule = build_rollout_seed_schedule(digest, 4, 16)
        self.assertEqual(len(schedule), 4)
        flat = [seed for grp in schedule for seed in grp]
        self.assertEqual(len(flat), 64)
        self.assertEqual(len(set(flat)), 64)
        self.assertNotIn("EXIT_TRAIN_0", flat)
        for seed in flat:
            self.assertTrue(seed.startswith("FRESH_RNG_"))
            self.assertIn(digest[:16], seed)
        again = build_rollout_seed_schedule(digest, 4, 16)
        self.assertEqual(schedule, again)
        other = build_rollout_seed_schedule("0" * 64, 4, 16)
        self.assertNotEqual(flat, [seed for grp in other for seed in grp])
        self.assertNotEqual(
            fresh_rollout_seed_ids(digest, 0, 4), fresh_rollout_seed_ids(digest, 1, 4)
        )
        validate_fresh_rollout_seeds("EXIT_TRAIN_0", flat)
        with self.assertRaises(ValueError):
            validate_fresh_rollout_seeds("EXIT_TRAIN_0", [flat[0], flat[0]])
        with self.assertRaises(ValueError):
            validate_fresh_rollout_seeds("EXIT_TRAIN_0", ["EXIT_TRAIN_0"])
        with self.assertRaises(ValueError):
            validate_fresh_rollout_seeds("EXIT_TRAIN_0", ["GOLD_BENCH_0"])

    def _make_view(self):
        from balatro_fsd.review.postgame_review import DecisionView

        obs = self._public_obs()
        return DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=7,
            phase_idx=1,
            phase="selecting_hand",
            orig_action=PointerAction(4, 0, 3, 0),
            p_win_prob=0.40,
            prev_p_win_prob=0.60,
            public_obs=obs,
        )

    def test_simulator_passes_unique_fresh_seeds_and_accepts_clear_gain(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator

        received: dict[str, object] = {}

        class FakeBackend:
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
                received["seeds"] = [list(x) for x in rollout_seed_ids]
                received["horizon"] = (horizon_play_actions, horizon_steps, budget_ms)
                return [
                    CandidateRolloutResult(
                        action=candidates[0].action,
                        scores=np.asarray([0.2] * 32, dtype=np.float64),
                        statuses=np.asarray([1] * 32, dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[0]),
                    ),
                    CandidateRolloutResult(
                        action=candidates[1].action,
                        scores=np.asarray([0.9, 0.8] * 16, dtype=np.float64),
                        statuses=np.asarray([1] * 32, dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[1]),
                    ),
                ]

        view = self._make_view()
        cands = [
            CandidateSpec(action=view.orig_action, is_original=True),
            CandidateSpec(action=PointerAction(3, 0, 5, 0)),
        ]
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=32,
            min_delta_pwin=0.05,
            z_thresh=1.645,
            horizon_play_actions=6,
            horizon_steps=40,
            budget_ms=1234.0,
        )
        review = CounterfactualSimulator(FakeBackend(), cfg).evaluate(view, cands)
        self.assertEqual(review.category, "missed_lethal_discard")
        self.assertTrue(review.accepted)
        self.assertAlmostEqual(review.delta_pwin, 0.65, places=9)
        self.assertEqual(review.best_action.action_type, 3)
        self.assertEqual(received["horizon"], (6, 40, 1234.0))
        self.assertEqual(received["seeds"][0], received["seeds"][1])
        world_seeds = received["seeds"][0]
        self.assertEqual(len(world_seeds), 32)
        self.assertEqual(len(set(world_seeds)), 32)
        self.assertNotIn("EXIT_TRAIN_0", world_seeds)

    def test_simulator_is_pure_significance_with_no_sell_heuristic(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator, DecisionView

        obs = self._public_obs()
        view = DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=9,
            phase_idx=1,
            phase="selecting_hand",
            orig_action=PointerAction(3, 0, 5, 0),
            p_win_prob=0.20,
            prev_p_win_prob=0.25,
            public_obs=obs,
        )

        class EqualClearSellBackend:
            def simulate(self, view, candidates, rollout_seed_ids, **kwargs):
                return [
                    CandidateRolloutResult(
                        action=candidates[0].action,
                        scores=np.asarray([0.20, 0.21] * 16, dtype=np.float64),
                        statuses=np.asarray([1] * 32, dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[0]),
                    ),
                    CandidateRolloutResult(
                        action=candidates[1].action,
                        scores=np.asarray([0.45, 0.46] * 16, dtype=np.float64),
                        statuses=np.asarray([1] * 32, dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[1]),
                    ),
                ]

        cands = [
            CandidateSpec(action=view.orig_action, is_original=True),
            CandidateSpec(action=PointerAction(13, 18, 0, 0)),
        ]
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=32,
            min_delta_pwin=0.05,
            z_thresh=1.645,
            sell_multi_round_blinds=2,
        )
        review = CounterfactualSimulator(EqualClearSellBackend(), cfg).evaluate(
            view, cands
        )
        self.assertTrue(review.accepted)
        self.assertEqual(review.reject_reason, "accepted")
        self.assertEqual(review.best_action.action_type, 13)

    def test_native_backend_uses_uniform_combat_multi_and_paired_tasks(self) -> None:
        from balatro_fsd.review.postgame_review import DecisionView, NativeClosedLoopBackend

        obs = self._public_obs()
        view = DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=10,
            phase_idx=1,
            phase="selecting_hand",
            orig_action=PointerAction(3, 0, 3, 0),
            p_win_prob=0.20,
            prev_p_win_prob=0.22,
            public_obs=obs,
        )

        calls: list[tuple[str, int, int, int]] = []

        class FakeRollout:
            def __init__(self, world_count: int) -> None:
                self.world_count = world_count

            def write_obs(self, status, *rest) -> None:
                status[:] = 2  # CL_LOST: stops loop immediately without model call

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
                **kwargs,
            ):
                calls.append(
                    (
                        str(mode),
                        int(horizon_steps),
                        int(n_candidates),
                        int(k_rollouts),
                    )
                )
                return FakeRollout(int(n_candidates) * int(k_rollouts))

        def _run(
            cands: list[CandidateSpec], blinds: int, horizon_steps: int = 32
        ) -> list[tuple[str, int, int, int]]:
            calls.clear()
            backend = NativeClosedLoopBackend(
                arena=FakeArena(),
                row_index=0,
                model=None,
                device=torch.device("cpu"),
                obs_version="v9_all_deck",
                physics_skip=False,
                physics_skip_dim=0,
                sell_multi_round_blinds=blinds,
            )
            seeds = [[f"FRESH_{c}_{r}" for r in range(2)] for c in range(len(cands))]
            backend.simulate(
                view,
                cands,
                seeds,
                horizon_play_actions=8,
                horizon_steps=horizon_steps,
                budget_ms=1000.0,
            )
            # One 1-candidate task per candidate (paired CRN k=rollout_k).
            self.assertEqual(len(calls), len(cands))
            self.assertTrue(all(c[2] == 1 for c in calls))
            return list(calls)

        cands_with_sell = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(13, 18, 0, 0)),
        ]
        cands_no_sell = [
            CandidateSpec(action=PointerAction(3, 0, 3, 0), is_original=True),
            CandidateSpec(action=PointerAction(4, 0, 5, 0)),
        ]

        calls = _run(cands_with_sell, blinds=2, horizon_steps=32)
        self.assertTrue(all(c[0] == "combat_multi:2" for c in calls))
        self.assertTrue(all(c[1] >= 96 for c in calls))
        calls = _run(cands_with_sell, blinds=3, horizon_steps=32)
        self.assertTrue(all(c[0] == "combat_multi:3" for c in calls))
        self.assertTrue(all(c[1] >= 144 for c in calls))
        # No SellJoker branch: non-sell candidates use identical uniform protocol.
        calls = _run(cands_no_sell, blinds=2, horizon_steps=32)
        self.assertTrue(all(c[0] == "combat_multi:2" for c in calls))
        self.assertTrue(all(c[1] >= 96 for c in calls))
        calls = _run(cands_with_sell, blinds=1, horizon_steps=32)
        self.assertTrue(all(c[0] == "combat_multi:1" for c in calls))
        self.assertTrue(all(c[1] == 48 for c in calls))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38InflectionAndCandidates(unittest.TestCase):
    def _view(
        self,
        *,
        global_obs,
        orig_action,
        pwin=0.5,
        prev_pwin=None,
        play_clear=False,
        action_type_mask=0,
        entity_mask=None,
        group_obs=None,
        cat_ids=None,
        pad_mask=None,
    ):
        from balatro_fsd.review.postgame_review import DecisionView

        play_masks = np.zeros((256,), dtype=np.uint16)
        play_feats = np.zeros((256, 10), dtype=np.float32)
        play_count = 0
        if play_clear:
            play_masks[0] = 3
            play_feats[0, 2] = 1.0
            play_count = 1
        obs = make_public_obs(
            global_obs=global_obs,
            group_obs=group_obs,
            cat_ids=cat_ids,
            pad_mask=pad_mask,
            action_type_mask=action_type_mask,
            entity_mask=entity_mask,
            play_masks=play_masks,
            play_feats=play_feats,
            play_counts=play_count,
        )
        phase_names = (
            "blind_select",
            "selecting_hand",
            "round_eval",
            "shop",
            "pack_opening",
            "game_over",
        )
        phase_idx = int(np.argmax(obs.global_obs[:6]))
        return DecisionView(
            seed_id="EXIT_TRAIN_5",
            stake=8,
            decision_index=0,
            phase_idx=phase_idx,
            phase=phase_names[phase_idx],
            orig_action=orig_action,
            p_win_prob=pwin,
            prev_p_win_prob=prev_pwin,
            public_obs=obs,
        )

    def _global(self, phase_idx=1, *, hands_left=4, dollars=10, is_boss=False, boss_key=None):
        from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

        g = np.zeros((211,), dtype=np.float32)
        g[phase_idx] = 1.0
        g[6] = 0.375  # ante 3
        g[8] = 1.0  # stake 8
        g[9] = dollars / 25.0
        g[10] = hands_left / 6.0
        g[11] = 1.0
        if is_boss:
            g[78] = 1.0
        if boss_key is not None:
            g[50 + BOSS_BLIND_KEYS.index(boss_key)] = 1.0
        return g

    def test_inflection_categories_and_triggers(self) -> None:
        # Sharp p_win drop on a non-combat phase.
        v_drop = self._view(
            global_obs=self._global(0, hands_left=4),
            orig_action=PointerAction(0, 0, 0, 0),
            pwin=0.44,
            prev_pwin=0.60,
        )
        cls = classify_inflection(v_drop)
        self.assertIsNotNone(cls)
        self.assertIn("pwin_drop", cls.triggers)
        self.assertEqual(cls.category, "other")
        v_no_drop = self._view(
            global_obs=self._global(0, hands_left=4),
            orig_action=PointerAction(0, 0, 0, 0),
            pwin=0.46,
            prev_pwin=0.60,
        )
        self.assertIsNone(classify_inflection(v_no_drop))

        # R2 action-agnostic extraction: SellJoker action alone is NOT a trigger.
        v_sell_calm = self._view(
            global_obs=self._global(1, hands_left=4, is_boss=False, boss_key="bl_club"),
            orig_action=PointerAction(13, 0, 0, 0),
        )
        self.assertIsNone(classify_inflection(v_sell_calm))

        # Critical combat triggers on public state, independent of orig action.
        v_sell_crit = self._view(
            global_obs=self._global(1, hands_left=1, is_boss=False, boss_key="bl_club"),
            orig_action=PointerAction(13, 0, 0, 0),
        )
        v_play_crit = self._view(
            global_obs=self._global(1, hands_left=1, is_boss=False, boss_key="bl_club"),
            orig_action=PointerAction(3, 0, 3, 0),
        )
        cls_sell = classify_inflection(v_sell_crit)
        cls_play = classify_inflection(v_play_crit)
        self.assertIsNotNone(cls_sell)
        self.assertIsNotNone(cls_play)
        assert cls_sell is not None and cls_play is not None
        self.assertEqual(cls_sell.triggers, cls_play.triggers)
        self.assertEqual(cls_sell.category, cls_play.category)
        self.assertEqual(cls_sell.category, "combat_critical")
        self.assertNotIn("combat_sell_joker", cls_sell.triggers)

        # Verdant Leaf boss row is labeled by public state (boss_blunder), not action.
        v_verdant = self._view(
            global_obs=self._global(
                1, hands_left=1, is_boss=True, boss_key="bl_final_leaf"
            ),
            orig_action=PointerAction(13, 0, 0, 0),
        )
        cls = classify_inflection(v_verdant)
        self.assertIsNotNone(cls)
        assert cls is not None
        self.assertNotIn("combat_sell_joker", cls.triggers)
        self.assertEqual(cls.category, "boss_blunder")

        # Critical combat + lethal PlayHand available -> missed_lethal_discard.
        v_disc = self._view(
            global_obs=self._global(1, hands_left=1, is_boss=False),
            orig_action=PointerAction(4, 0, 3, 0),
            play_clear=True,
        )
        cls = classify_inflection(v_disc)
        self.assertIsNotNone(cls)
        self.assertIn("critical_combat", cls.triggers)
        self.assertEqual(cls.category, "missed_lethal_discard")

        # Boss blind blunder.
        v_boss = self._view(
            global_obs=self._global(1, hands_left=4, is_boss=True, boss_key="bl_head"),
            orig_action=PointerAction(3, 0, 3, 0),
        )
        cls = classify_inflection(v_boss)
        self.assertIsNotNone(cls)
        self.assertEqual(cls.category, "boss_blunder")

        # High-leverage shop state with affordable joker.
        obs = make_public_obs(
            global_obs=self._global(3, dollars=10),
            action_type_mask=1 << 5,
            entity_mask=np.asarray(
                [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                dtype=np.uint64,
            ),
        )
        # Populate shop slot 0: cost=5, subtype=joker(1), pad_mask[31]=0 (present).
        from balatro_fsd.review.postgame_review import _group_flat_offsets

        offsets = _group_flat_offsets(obs.obs_version)
        shop_start = offsets[3]
        obs.group_obs[shop_start] = 5.0 / 15.0
        cats = obs.cat_ids.reshape(48, 7)
        cats[30, 1] = 1  # shop slot 0 subtype = joker
        from balatro_fsd.review.postgame_review import DecisionView

        v_shop = DecisionView(
            seed_id="EXIT_TRAIN_5",
            stake=8,
            decision_index=0,
            phase_idx=3,
            phase="shop",
            orig_action=PointerAction(10, 0, 0, 0),
            p_win_prob=0.5,
            prev_p_win_prob=0.5,
            public_obs=obs,
        )
        cls = classify_inflection(v_shop)
        self.assertIsNotNone(cls)
        self.assertIn("shop_high_leverage", cls.triggers)
        self.assertEqual(cls.category, "shop_skip")

    def test_noncombat_exploration_injection_reserves_legal_space(self) -> None:
        # Shop row: legal LeaveShop/reroll/voucher/buy_shop/buy_pack all exist,
        # but policy top-M only selects the high-probability buy_shop slot.
        ent = np.zeros((17,), dtype=np.uint64)
        ent[5] = (1 << 0) | (1 << 1)  # two legal buy_shop slots
        ent[7] = 1 << 0  # buy_voucher
        ent[8] = 1 << 1  # buy_pack
        at_mask = (1 << 5) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10)
        obs = make_public_obs(
            global_obs=np.zeros((211,), dtype=np.float32),
            action_type_mask=at_mask,
            entity_mask=ent,
        )
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[5] = 5.0
        lp_type[7] = -5.0
        lp_type[8] = -6.0
        lp_type[9] = -7.0
        lp_type[10] = -8.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[5, 0] = 2.0
        lp_ent[5, 1] = 1.0
        lp_ent[7, 0] = 0.0
        lp_ent[8, 1] = 0.0
        orig = PointerAction(5, 0, 0, 0)
        kwargs = dict(
            orig_action=orig,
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
        )
        base = build_policy_candidates(**kwargs, candidates_m=2)
        base_types = {c.action.action_type for c in base}
        self.assertFalse({10, 9, 7, 8}.issubset(base_types))
        injected = build_policy_candidates(
            **kwargs,
            candidates_m=2,
            noncombat_category="shop_decision",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        injected_types = {c.action.action_type for c in injected}
        self.assertTrue({10, 9, 7, 5, 8}.issubset(injected_types))
        self.assertTrue(injected[0].is_original)
        self.assertEqual(injected[0].action, orig)
        self.assertLessEqual(len(injected), 8)
        # orig + top policy candidate are kept before injected tail slots.
        self.assertEqual(injected[1].action.action_type, 5)
        self.assertTrue(all(c.policy_logp is not None for c in injected))

        # Non-combat exploration universe excludes SellJoker/SellConsumable even
        # when they rank high in the policy; original action is always retained.
        ent_sell = ent.copy()
        ent_sell[13] = 1 << 0  # SellJoker legal
        at_sell = at_mask | (1 << 13)
        obs_sell = make_public_obs(
            global_obs=np.zeros((211,), dtype=np.float32),
            action_type_mask=at_sell,
            entity_mask=ent_sell,
        )
        lp_type_sell = lp_type.copy()
        lp_type_sell[13] = 20.0
        lp_ent_sell = lp_ent.copy()
        lp_ent_sell[13, 0] = 10.0
        sell_kwargs = dict(kwargs)
        sell_kwargs.update(
            lp_type=lp_type_sell,
            lp_ent=lp_ent_sell,
            action_type_mask=at_sell,
            entity_mask=ent_sell,
        )
        sell_base = build_policy_candidates(**sell_kwargs, candidates_m=3)
        self.assertIn(13, {c.action.action_type for c in sell_base})
        sell_injected = build_policy_candidates(
            **sell_kwargs,
            candidates_m=2,
            noncombat_category="shop_decision",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs_sell,
        )
        self.assertNotIn(13, {c.action.action_type for c in sell_injected})
        self.assertTrue({10, 9, 7, 5, 8}.issubset({c.action.action_type for c in sell_injected}))
        orig_sell = PointerAction(13, 0, 0, 0)
        orig_sell_kwargs = dict(sell_kwargs)
        orig_sell_kwargs["orig_action"] = orig_sell
        sell_orig_kept = build_policy_candidates(
            **orig_sell_kwargs,
            candidates_m=2,
            noncombat_category="shop_decision",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs_sell,
        )
        self.assertEqual(sell_orig_kept[0].action, orig_sell)
        self.assertEqual(
            sum(1 for c in sell_orig_kept if int(c.action.action_type) == 13), 1
        )

        # Pack row: all legal pick_pack_item slots and skip_pack are injected.
        ent_pack = np.zeros((17,), dtype=np.uint64)
        ent_pack[11] = (1 << 0) | (1 << 1) | (1 << 2)
        at_pack = (1 << 11) | (1 << 12)
        obs_pack = make_public_obs(
            global_obs=np.zeros((211,), dtype=np.float32),
            action_type_mask=at_pack,
            entity_mask=ent_pack,
        )
        lp_type_pack = np.full((17,), -10.0, dtype=np.float64)
        lp_type_pack[11] = 2.0
        lp_type_pack[12] = -5.0
        lp_ent_pack = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent_pack[11, :3] = [0.0, -2.0, -4.0]
        pack_base = build_policy_candidates(
            orig_action=PointerAction(11, 0, 0, 0),
            lp_type=lp_type_pack,
            lp_ent=lp_ent_pack,
            play_logits=np.full((256,), -10.0, dtype=np.float64),
            play_masks=np.zeros((256,), dtype=np.uint16),
            play_count=0,
            disc_logits=np.full((256,), -10.0, dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
            disc_count=0,
            action_type_mask=at_pack,
            entity_mask=ent_pack,
            candidates_m=2,
        )
        self.assertNotIn(12, {c.action.action_type for c in pack_base})
        pack_injected = build_policy_candidates(
            orig_action=PointerAction(11, 0, 0, 0),
            lp_type=lp_type_pack,
            lp_ent=lp_ent_pack,
            play_logits=np.full((256,), -10.0, dtype=np.float64),
            play_masks=np.zeros((256,), dtype=np.uint16),
            play_count=0,
            disc_logits=np.full((256,), -10.0, dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
            disc_count=0,
            action_type_mask=at_pack,
            entity_mask=ent_pack,
            candidates_m=2,
            noncombat_category="pack_opening",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs_pack,
        )
        pick_slots = {
            int(c.action.entity_slot)
            for c in pack_injected
            if int(c.action.action_type) == 11
        }
        self.assertEqual(pick_slots, {0, 1, 2})
        self.assertIn(12, {c.action.action_type for c in pack_injected})

    def test_candidate_builder_is_action_agnostic_no_forcing(self) -> None:
        at_mask = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 13)
        ent = np.zeros((17,), dtype=np.uint64)
        ent[5] = 1 << 0  # BuyShop slot 0
        ent[13] = (1 << 0) | (1 << 1)  # SellJoker slots 0,1
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[3] = -2.0
        lp_type[4] = -5.0
        lp_type[5] = 0.0
        lp_type[13] = 5.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[13, 0] = 1.0
        lp_ent[13, 1] = 0.5
        lp_ent[5, 0] = 0.1
        play_masks = np.zeros((256,), dtype=np.uint16)
        play_masks[:3] = [3, 5, 9]
        play_logits = np.full((256,), -10.0, dtype=np.float64)
        play_logits[:3] = [2.0, 1.0, 0.5]
        disc_masks = np.zeros((256,), dtype=np.uint16)
        disc_logits = np.zeros((256,), dtype=np.float64)
        orig = PointerAction(13, 0, 0, 0)
        cands = build_policy_candidates(
            orig_action=orig,
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_logits=play_logits,
            play_masks=play_masks,
            play_count=3,
            disc_logits=disc_logits,
            disc_masks=disc_masks,
            disc_count=0,
            action_type_mask=at_mask,
            entity_mask=ent,
            candidates_m=2,
        )
        self.assertEqual(len(cands), 2)
        self.assertTrue(cands[0].is_original)
        self.assertEqual(cands[0].action, orig)
        # R2: no SellJoker-specific PlayHand forcing; pure top-M policy candidate.
        self.assertEqual(cands[1].action.action_type, 13)
        self.assertEqual(cands[1].action.entity_slot, 1)
        # Original Discard with high policy probability: no forced PlayHand either.
        orig_disc = PointerAction(4, 0, 1, 0)
        lp_type[4] = 5.0
        cands_disc = build_policy_candidates(
            orig_action=orig_disc,
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_logits=play_logits,
            play_masks=play_masks,
            play_count=3,
            disc_logits=disc_logits,
            disc_masks=np.asarray([1] + [0] * 255, dtype=np.uint16),
            disc_count=1,
            action_type_mask=at_mask,
            entity_mask=ent,
            candidates_m=2,
        )
        self.assertEqual(len(cands_disc), 2)
        self.assertTrue(cands_disc[0].is_original)
        self.assertEqual(cands_disc[0].action, orig_disc)
        self.assertEqual(cands_disc[1].action.action_type, 13)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38AutopsyAndDataset(unittest.TestCase):
    def _public_obs(self, seed_offset: int = 0):
        g = np.zeros((211,), dtype=np.float32)
        g[1] = 1.0
        g[6] = 0.375
        g[8] = 1.0
        g[9] = 12.0 / 25.0
        g[10] = 2.0 / 6.0
        g = (g + seed_offset * 0.001).astype(np.float32)
        return make_public_obs(
            global_obs=g,
            group_obs=np.arange(825, dtype=np.float32) * 0.01 + seed_offset,
            cat_ids=(np.arange(336, dtype=np.int64) + seed_offset) % 7,
            pad_mask=np.zeros((49,), dtype=np.uint8),
            physics_summary=np.arange(64, dtype=np.float32) * 0.02,
            action_type_mask=(1 << 3) | (1 << 4) | (1 << 5) | (1 << 13),
            entity_mask=np.asarray([1 if i in (5, 13) else 0 for i in range(17)], dtype=np.uint64),
            play_masks=np.asarray([3, 5] + [0] * 254, dtype=np.uint16),
            play_feats=np.zeros((256, 10), dtype=np.float32),
            play_counts=2,
            macro_action_mask=np.arange(36, dtype=np.uint8),
        )

    def _review(
        self,
        *,
        seed_id="EXIT_TRAIN_0",
        decision_index=5,
        category="combat_panic_sell",
        accepted=False,
        delta=0.0,
        z=0.0,
        orig=None,
        best=None,
        seed_offset=0,
    ):
        from balatro_fsd.review.postgame_review import CandidateStat

        orig = orig if orig is not None else PointerAction(13, 0, 0, 0)
        best = best if best is not None else PointerAction(3, 0, 5, 0)
        obs = self._public_obs(seed_offset)
        seed_ids = tuple(fresh_rollout_seed_ids(public_obs_digest(obs), 0, 4))
        cand = CandidateStat(
            action=orig,
            mean_pwin=0.2,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=1,
            n_lost=3,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=seed_ids,
            is_original=True,
            valid=True,
            scores=(0.2, 0.2, 0.2, 0.2),
        )
        cand_best = CandidateStat(
            action=best,
            mean_pwin=0.2 + delta,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=3,
            n_lost=1,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=tuple(fresh_rollout_seed_ids(public_obs_digest(obs), 1, 4)),
            valid=True,
            scores=(0.2 + delta,) * 4,
        )
        return InflectionReview(
            seed_id=seed_id,
            stake=8,
            decision_index=decision_index,
            phase="selecting_hand",
            category=category,
            triggers=("combat_sell_joker", "critical_combat"),
            orig_action=orig,
            best_action=best,
            candidates=(cand, cand_best),
            best_index=1 if accepted else 0,
            delta_pwin=delta,
            orig_mean_pwin=0.2,
            orig_se_pwin=0.05,
            best_mean_pwin=0.2 + delta,
            best_se_pwin=0.05,
            combined_se=0.07,
            z_score=z,
            accepted=accepted,
            reject_reason="accepted" if accepted else "below_z_threshold",
            meta={"phase": "selecting_hand"},
            public_obs=obs,
        )

    def test_failure_autopsy_aggregation(self) -> None:
        cfg = ReviewConfig(seeds_start=0, num_seeds=2, stake=8, rollouts_k=4)
        outcomes = [
            {"seed": "EXIT_TRAIN_0", "won": False, "ante": 5},
            {"seed": "EXIT_TRAIN_1", "won": True, "ante": 8},
        ]
        reviews = [
            self._review(
                seed_id="EXIT_TRAIN_0",
                category="combat_panic_sell",
                accepted=True,
                delta=0.5,
                z=4.0,
            ),
            self._review(
                seed_id="EXIT_TRAIN_0",
                category="shop_skip",
                accepted=False,
                delta=0.01,
                z=0.5,
                orig=PointerAction(10, 0, 0, 0),
                best=PointerAction(5, 0, 0, 0),
                seed_offset=1,
            ),
            self._review(
                seed_id="EXIT_TRAIN_0",
                category="boss_blunder",
                accepted=True,
                delta=0.3,
                z=3.0,
                orig=PointerAction(3, 0, 3, 0),
                best=PointerAction(3, 0, 5, 0),
                seed_offset=2,
            ),
        ]
        report = build_autopsy_report(
            config=cfg,
            outcomes=outcomes,
            reviews=reviews,
            checkpoint_name="private/should/not/leak/v38_test.pt",
            obs_version="v9_all_deck",
        )
        self.assertEqual(report["schema"], SCHEMA_REPORT)
        self.assertEqual(report["checkpoint"], "v38_test.pt")
        self.assertTrue(report["public_state_only"])
        self.assertEqual(report["episodes"]["won"], 1)
        self.assertEqual(report["episodes"]["lost"], 1)
        self.assertEqual(report["episodes"]["lost_seed_ids"], ["EXIT_TRAIN_0"])
        self.assertEqual(report["inflections"]["total"], 3)
        self.assertEqual(report["inflections"]["accepted"], 2)
        self.assertEqual(report["inflections"]["rejected"], 1)
        for cat in REQUIRED_CATEGORIES:
            self.assertIn(cat, report["inflections"]["by_category"])
        sell = report["inflections"]["by_category"]["combat_panic_sell"]
        self.assertEqual(sell["count"], 1)
        self.assertEqual(sell["accepted"], 1)
        self.assertAlmostEqual(sell["sum_accepted_delta_pwin"], 0.5, places=6)
        self.assertAlmostEqual(sell["win_rate_loss_attributed_pct"], 50.0, places=3)
        boss = report["inflections"]["by_category"]["boss_blunder"]
        self.assertAlmostEqual(boss["win_rate_loss_attributed_pct"], 30.0, places=3)
        shop = report["inflections"]["by_category"]["shop_skip"]
        self.assertEqual(shop["count"], 1)
        self.assertEqual(shop["accepted"], 0)
        rendered = json.dumps(report)
        self.assertNotIn(str(Path.home()), rendered)
        self.assertNotIn("private/should", rendered)

    def test_exit_dataset_serialization_round_trip(self) -> None:
        accepted = self._review(
            accepted=True, delta=0.7, z=6.0, seed_offset=0
        )
        rejected = self._review(
            accepted=False, delta=0.01, z=0.2, seed_offset=1
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            paths = write_exit_dataset([accepted, rejected], tmp / "exit.jsonl")
            self.assertTrue(paths["jsonl"].exists())
            self.assertTrue(paths["npz"].exists())
            loaded = load_exit_dataset(tmp / "exit.jsonl")
            records = loaded["records"]
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec["schema"], SCHEMA_EXIT_RECORD)
            self.assertEqual(rec["seed_id"], "EXIT_TRAIN_0")
            self.assertEqual(rec["phase"], "selecting_hand")
            self.assertEqual(rec["orig_action"], accepted.orig_action.to_dict())
            self.assertEqual(rec["best_action"], accepted.best_action.to_dict())
            self.assertAlmostEqual(rec["delta_pwin"], 0.7, places=6)
            self.assertAlmostEqual(rec["z_score"], 6.0, places=6)
            self.assertIn("legal_mask", rec)
            self.assertIn("public_obs", rec)
            obs = accepted.public_obs
            assert obs is not None
            import base64

            global_decoded = np.frombuffer(
                base64.b64decode(rec["public_obs"]["global_b64"]), dtype=np.float32
            )
            np.testing.assert_allclose(global_decoded, obs.global_obs)
            arrays = loaded["arrays"]
            self.assertEqual(int(arrays["n_records"]), 1)
            np.testing.assert_allclose(arrays["global_obs"][0], obs.global_obs)
            np.testing.assert_allclose(arrays["group_obs"][0], obs.group_obs)
            np.testing.assert_array_equal(arrays["cat_ids"][0], obs.cat_ids)
            np.testing.assert_array_equal(arrays["pad_mask"][0], obs.pad_mask)
            np.testing.assert_allclose(arrays["physics_summary"][0], obs.physics_summary)
            np.testing.assert_array_equal(arrays["entity_mask"][0], obs.entity_mask)
            self.assertEqual(int(arrays["action_type_mask"][0]), obs.action_type_mask)
            legal_mask = arrays["legal_action_mask"][0]
            self.assertEqual(int(legal_mask.sum()), int(obs.action_type_mask).bit_count())
            self.assertEqual(int(arrays["orig_action_type"][0]), 13)
            self.assertEqual(int(arrays["best_action_type"][0]), 3)
            self.assertAlmostEqual(float(arrays["delta_pwin"][0]), 0.7, places=6)
            self.assertAlmostEqual(float(arrays["z_score"][0]), 6.0, places=6)
            self.assertEqual(str(arrays["seed_ids"][0]), "EXIT_TRAIN_0")
            self.assertEqual(str(arrays["phases"][0]), "selecting_hand")
            # Empty dataset round-trip also works.
            empty_paths = write_exit_dataset([], tmp / "empty.jsonl")
            self.assertTrue(empty_paths["jsonl"].exists())
            empty = load_exit_dataset(tmp / "empty.jsonl")
            self.assertEqual(empty["records"], [])
            self.assertEqual(int(empty["arrays"]["n_records"]), 0)

    def test_no_hidden_privileged_or_absolute_paths_in_sources(self) -> None:
        module_src = (
            REPO / "src" / "balatro_fsd" / "review" / "postgame_review.py"
        ).read_text(encoding="utf-8")
        script_src = (REPO / "scripts" / "review_lost_games.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("privileged=", module_src)
        self.assertNotIn("privileged=", script_src)
        self.assertNotIn("CUDA_VISIBLE_DEVICES=\"0\"", script_src)
        self.assertIn("CUDA_VISIBLE_DEVICES", script_src)
        forbidden_home_fragments = ("/" + "Us" + "ers/", "/" + "hom" + "e/")
        for src in (module_src, script_src):
            for fragment in forbidden_home_fragments:
                self.assertNotIn(fragment, src)


def _make_tiny_checkpoint(path: Path) -> Path:
    """Create a tiny pointer_v1 + p_win checkpoint for CPU smoke tests."""
    from balatro_fsd.training.token_model import (
        BalatroEntityTokenTransformer,
        model_kwargs_from_config,
    )

    cfg = {
        "obs_version": "v9_all_deck",
        "global_token_dim": 211,
        "d_model": 32,
        "nhead": 1,
        "num_layers": 1,
        "dim_feedforward": 64,
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "use_p_win_head": True,
        "use_physics_skip": False,
        "critic_mode": "scalar",
        "num_actions": 36,
        "use_pos_embedding": True,
        "use_catalog_embeddings": True,
        "detach_value_trunk": False,
        "use_privileged_critic": False,
        "priv_dim": 32,
        "critic_hidden_dim": 64,
        "context_key_visible": True,
        "play_score_prior_init": 0.0,
        "critic_num_bins": 51,
        "critic_vmin": 0.0,
        "critic_vmax": 1.0,
        "critic_sigma_ratio": 0.75,
        "use_post_readout_queries": False,
        "num_readout_queries": 4,
        "use_split_phase_heads": False,
        "readout_fuse_mode": "add",
        "physics_skip_dim": 64,
        "separate_physics_skip_heads": False,
        "use_nonlinear_physics_skip": False,
        "use_context_conditioned_physics_skip": False,
        "use_aux_survival_head": False,
        "use_mean_pool_readout_skip": False,
        "use_dual_privileged_critic": False,
    }
    kwargs = model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
    torch.manual_seed(0)
    model = BalatroEntityTokenTransformer(**kwargs)
    with torch.no_grad():
        model.p_win_calib_head[-1].weight.normal_(0.0, 0.1)
        model.p_win_calib_head[-1].bias.zero_()
    torch.save(
        {
            "config": cfg,
            "state_dict": model.state_dict(),
            "stats": {},
            "online_state": {},
        },
        path,
    )
    return path


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38SmokeCLI(unittest.TestCase):
    def test_smoke_cli_cpu_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_tiny_checkpoint(tmp / "tiny.pt")
            out_dataset = tmp / "exit.jsonl"
            out_report = tmp / "report.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get(
                "PYTHONPATH", ""
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts" / "review_lost_games.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--smoke",
                    "--out-dataset",
                    str(out_dataset),
                    "--out-report",
                    str(out_report),
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"smoke CLI failed:\nstdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-3000:]}",
            )
            self.assertTrue(out_report.exists())
            self.assertTrue(out_dataset.exists())
            self.assertTrue(out_dataset.with_suffix(".npz").exists())
            report = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], SCHEMA_REPORT)
            self.assertTrue(report["public_state_only"])
            self.assertEqual(report["config"]["device"], "cpu")
            self.assertEqual(report["config"]["num_seeds"], 2)
            self.assertEqual(report["config"]["rollouts_k"], 4)
            self.assertEqual(report["episodes"]["seeds_requested"], 2)
            self.assertEqual(
                report["seed_isolation"]["requested_seed_ids"],
                ["EXIT_TRAIN_0", "EXIT_TRAIN_1"],
            )
            for cat in REQUIRED_CATEGORIES:
                self.assertIn(cat, report["inflections"]["by_category"])
            loaded = load_exit_dataset(out_dataset)
            for rec in loaded["records"]:
                self.assertEqual(rec["schema"], SCHEMA_EXIT_RECORD)
                self.assertTrue(rec["seed_id"].startswith("EXIT_TRAIN_"))
            rendered = out_report.read_text(encoding="utf-8") + out_dataset.read_text(
                encoding="utf-8"
            )
            for forbidden in (
                "GOLD_BENCH_0",
                "WHITE_BENCH_0",
                "SEALED_HOLDOUT2_0",
                "GOLD_HOLDOUT1_0",
                "EXIT_TRAIN_2000",
                str(Path.home()),
            ):
                self.assertNotIn(forbidden, rendered)
            for outcome in report["episodes"]["outcomes"]:
                self.assertTrue(str(outcome["seed"]).startswith("EXIT_TRAIN_"))
            for review in report["reviews"]:
                self.assertTrue(str(review["seed_id"]).startswith("EXIT_TRAIN_"))

    def test_cli_rejects_benchmark_range_and_non_cpu_device(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get(
            "PYTHONPATH", ""
        )
        script = str(REPO / "scripts" / "review_lost_games.py")
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--checkpoint",
                "artifacts/does-not-matter.pt",
                "--seeds-start",
                str(EXIT_TRAIN_MAX_INDEX),
                "--num-seeds",
                "2",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("EXIT_TRAIN", proc.stderr)
        proc2 = subprocess.run(
            [
                sys.executable,
                script,
                "--checkpoint",
                "artifacts/does-not-matter.pt",
                "--device",
                "tpu",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc2.returncode, 2)
        self.assertIn("device", proc2.stderr.lower())

    def test_config_per_seed_cap_categories_and_devices(self) -> None:
        from balatro_fsd.review.postgame_review import ReviewConfig

        for dev in ("cpu", "mps", "cuda"):
            cfg = ReviewConfig(
                seeds_start=0,
                num_seeds=10,
                max_inflections=100,
                max_inflections_per_seed=8,
                categories=("boss_blunder", "combat_critical"),
                device=dev,
            )
            cfg.validate()
        with self.assertRaises(ValueError):
            ReviewConfig(max_inflections_per_seed=0).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(categories=("not_a_real_category",)).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(categories=()).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(min_orig_pwin=-0.1).validate()
        ReviewConfig(min_orig_pwin=0.03).validate()

        # Verify per-seed cap and category filter actually wire through CLI args_to_config.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
        script = str(REPO / "scripts" / "review_lost_games.py")
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--checkpoint",
                "artifacts/does-not-matter.pt",
                "--categories",
                "boss_blunder,bogus_cat",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("bogus_cat", proc.stderr)

    def test_sell_multi_round_blinds_validation_and_cli_flags(self) -> None:
        from balatro_fsd.review.postgame_review import _passes_min_orig_pwin

        for bad in (0, -1, 9):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ReviewConfig(sell_multi_round_blinds=bad).validate()
        for ok in (1, 2, 3, 8):
            with self.subTest(ok=ok):
                ReviewConfig(sell_multi_round_blinds=ok).validate()

        # R2 action-agnostic extraction: panic-sell exemption neutralized.
        self.assertFalse(
            _passes_min_orig_pwin(
                0.005,
                0.01,
                "combat_panic_sell",
                min_orig_pwin=0.03,
                exempt_panic_sell_min_pwin=True,
            )
        )
        self.assertTrue(
            _passes_min_orig_pwin(
                0.005,
                0.04,
                "combat_panic_sell",
                min_orig_pwin=0.03,
                exempt_panic_sell_min_pwin=True,
            )
        )
        self.assertFalse(
            _passes_min_orig_pwin(
                0.005,
                0.01,
                "boss_blunder",
                min_orig_pwin=0.03,
                exempt_panic_sell_min_pwin=True,
            )
        )
        self.assertTrue(
            _passes_min_orig_pwin(
                0.005,
                0.04,
                "boss_blunder",
                min_orig_pwin=0.03,
                exempt_panic_sell_min_pwin=True,
            )
        )

        # CLI wiring (defaults: sell_multi_round_blinds=2, exempt_panic_sell_min_pwin=True).
        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import review_lost_games  # type: ignore[import-not-found]

        parser = review_lost_games.build_parser()
        cfg_default = review_lost_games.args_to_config(
            parser.parse_args(["--checkpoint", "artifacts/dummy.pt"])
        )
        self.assertEqual(cfg_default.sell_multi_round_blinds, 2)
        self.assertTrue(cfg_default.exempt_panic_sell_min_pwin)

        cfg_custom = review_lost_games.args_to_config(
            parser.parse_args(
                [
                    "--checkpoint",
                    "artifacts/dummy.pt",
                    "--sell-multi-round-blinds",
                    "3",
                    "--no-exempt-panic-sell-min-pwin",
                ]
            )
        )
        self.assertEqual(cfg_custom.sell_multi_round_blinds, 3)
        self.assertFalse(cfg_custom.exempt_panic_sell_min_pwin)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV39aPoolGuardOverridePersistence(unittest.TestCase):
    def _make_varied_review(self, idx: int) -> InflectionReview:
        from balatro_fsd.review.postgame_review import CandidateStat

        actions = (3, 4, 5, 10, 12)
        orig_action = PointerAction(actions[idx % len(actions)], 0, 0, 0)
        best_action = PointerAction(actions[(idx + 2) % len(actions)], 0, 0, 0)
        g = np.zeros((211,), dtype=np.float32)
        g[1] = 1.0
        g[6] = 0.375
        g[8] = 1.0
        g[9] = 3.0 / 25.0
        g[10] = float((idx % 6) + 1) / 6.0
        obs = make_public_obs(
            global_obs=g,
            group_obs=np.linspace(0.0, 1.0, 825, dtype=np.float32),
            cat_ids=(np.arange(336, dtype=np.int64) + idx) % 7,
            pad_mask=np.zeros((49,), dtype=np.uint8),
            physics_summary=np.linspace(0.0, 0.5, 64, dtype=np.float32),
            action_type_mask=sum(1 << a for a in actions),
            entity_mask=np.zeros((17,), dtype=np.uint64),
            play_masks=np.asarray([3, 5] + [0] * 254, dtype=np.uint16),
            play_feats=np.zeros((256, 10), dtype=np.float32),
            play_counts=2,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        digest = public_obs_digest(obs)
        cand_orig = CandidateStat(
            action=orig_action,
            mean_pwin=0.2,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=1,
            n_lost=3,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=tuple(fresh_rollout_seed_ids(digest, 0, 4)),
            policy_logp=-0.5,
            is_original=True,
            valid=True,
            scores=(0.2, 0.2, 0.2, 0.2),
        )
        cand_best = CandidateStat(
            action=best_action,
            mean_pwin=0.7,
            se_pwin=0.05,
            n_rollouts=4,
            n_cleared=3,
            n_lost=1,
            n_aborted=0,
            n_invalid=0,
            rollout_seed_ids=tuple(fresh_rollout_seed_ids(digest, 1, 4)),
            policy_logp=-0.8,
            valid=True,
            scores=(0.7, 0.7, 0.7, 0.7),
        )
        return InflectionReview(
            seed_id=f"EXIT_TRAIN_{idx}",
            stake=8,
            decision_index=idx + 1,
            phase="selecting_hand",
            category=("combat_critical" if idx % 2 == 0 else "boss_blunder"),
            triggers=("combat_sell_joker",),
            orig_action=orig_action,
            best_action=best_action,
            candidates=(cand_orig, cand_best),
            best_index=1,
            delta_pwin=0.5,
            orig_mean_pwin=0.2,
            orig_se_pwin=0.05,
            best_mean_pwin=0.7,
            best_se_pwin=0.05,
            combined_se=0.07,
            z_score=4.0,
            accepted=True,
            reject_reason="accepted",
            meta={"phase": "selecting_hand"},
            public_obs=obs,
        )

    def test_metrics_out_persists_report_npz_and_audit_passes(self) -> None:
        from unittest import mock

        from balatro_fsd.review import postgame_review as pg
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dataset = tmp / "exit.jsonl"
            out_report = tmp / "report.json"
            cfg = ReviewConfig(
                seeds_start=0,
                num_seeds=10,
                max_inflections=10,
                max_inflections_per_seed=4,
                candidates_m=2,
                rollouts_k=4,
                device="cpu",
                rollout_engine="pool",
                balanced_extraction=False,
                save_all_candidates=True,
                torch_threads=1,
            )
            metrics: dict[str, float] = {}

            def fake_outcomes(**_kwargs):
                return [
                    {"seed": f"EXIT_TRAIN_{i}", "won": False, "ante": 4}
                    for i in range(10)
                ]

            def fake_replay(**kwargs):
                replay_metrics = kwargs.get("metrics")
                self.assertIs(replay_metrics, metrics)
                replay_metrics["pool_total_capacity"] = 64.0
                replay_metrics["pool_rollout_worlds"] = 40.0
                return [self._make_varied_review(i) for i in range(10)]

            with (
                mock.patch.object(pg, "_require_torch_deps", lambda: None),
                mock.patch.object(
                    pg,
                    "load_review_model",
                    return_value=(object(), {}, "v9_all_deck", False, 0),
                ),
                mock.patch.object(pg, "_run_seed_outcomes", side_effect=fake_outcomes),
                mock.patch.object(
                    pg, "_replay_lost_seeds_pooled", side_effect=fake_replay
                ),
            ):
                report = pg.run_postgame_review(
                    config=cfg,
                    checkpoint="artifacts/dummy.pt",
                    out_dataset=out_dataset,
                    out_report=out_report,
                    metrics_out=metrics,
                )

            self.assertEqual(metrics["pool_guard_overrides"], 0.0)
            self.assertEqual(metrics["pool_rollout_worlds"], 40.0)
            on_disk = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["pool_metrics"]["pool_guard_overrides"], 0.0)
            self.assertEqual(on_disk["pool_metrics"]["pool_rollout_worlds"], 40.0)
            self.assertEqual(on_disk["pool_metrics"]["pool_total_capacity"], 64.0)
            self.assertEqual(report["pool_metrics"]["pool_guard_overrides"], 0.0)
            self.assertEqual(report["pool_metrics"]["pool_rollout_worlds"], 40.0)

            loaded = load_exit_dataset(out_dataset)
            self.assertIn("pool_guard_overrides", loaded["arrays"])
            guard_arr = np.asarray(loaded["arrays"]["pool_guard_overrides"])
            self.assertEqual(guard_arr.size, 1)
            self.assertEqual(float(guard_arr.reshape(-1)[0]), 0.0)
            self.assertIn("pool_rollout_worlds", loaded["arrays"])
            worlds_arr = np.asarray(loaded["arrays"]["pool_rollout_worlds"])
            self.assertEqual(worlds_arr.size, 1)
            self.assertEqual(float(worlds_arr.reshape(-1)[0]), 40.0)

            audit = audit_exit_dataset(out_dataset)
            self.assertEqual(audit["status"], "PASS", audit)
            self.assertEqual(audit["failures"], [])
            self.assertNotIn(
                "guard_overrides_unavailable",
                [w["code"] for w in audit["warnings"]],
            )
            self.assertEqual(audit["checks"]["guard_overrides"]["value"], 0)
            self.assertEqual(
                audit["checks"]["guard_overrides"]["source"],
                "npz:pool_guard_overrides",
            )
            self.assertEqual(audit["checks"]["guard_overrides"]["rollout_worlds"], 40.0)
            self.assertEqual(audit["checks"]["guard_overrides"]["criterion"], "rate")
            self.assertEqual(audit["checks"]["guard_overrides"]["rate"], 0.0)

            import contextlib
            import importlib.util
            import io

            audit_path = REPO / "scripts" / "audit_exit_dataset.py"
            spec = importlib.util.spec_from_file_location(
                "_test_v39a_audit_cli", audit_path
            )
            assert spec is not None and spec.loader is not None
            audit_script = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = audit_script
            spec.loader.exec_module(audit_script)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = audit_script.main(
                    [
                        str(out_dataset),
                        "--review-report",
                        str(out_report),
                        "--fail-on-warn",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc, 0)
            cli_payload = json.loads(buf.getvalue())
            self.assertEqual(cli_payload["status"], "PASS", cli_payload)
            self.assertNotIn(
                "guard_overrides_unavailable",
                [w["code"] for w in cli_payload["warnings"]],
            )

            # Backward compatibility: without pool_metrics the legacy schema is unchanged.
            legacy_out = tmp / "legacy.jsonl"
            old = self._make_varied_review(0)
            pg.write_exit_dataset([old], legacy_out, save_all_candidates=True)
            legacy_arrays = load_exit_dataset(legacy_out)["arrays"]
            self.assertNotIn("pool_guard_overrides", legacy_arrays)
            self.assertNotIn("pool_rollout_worlds", legacy_arrays)
            # Explicit zero pool metrics still persist both scalars.
            zero_out = tmp / "zero_metrics.jsonl"
            pg.write_exit_dataset(
                [old],
                zero_out,
                save_all_candidates=True,
                pool_metrics={"pool_guard_overrides": 0.0},
            )
            zero_arrays = load_exit_dataset(zero_out)["arrays"]
            self.assertEqual(
                float(np.asarray(zero_arrays["pool_guard_overrides"]).reshape(-1)[0]),
                0.0,
            )
            self.assertEqual(
                float(np.asarray(zero_arrays["pool_rollout_worlds"]).reshape(-1)[0]),
                0.0,
            )

    def test_positive_cluster_pruning_updates_telemetry_weights_and_audit(self) -> None:
        import contextlib
        import importlib.util
        import io
        from unittest import mock

        from balatro_fsd.review import postgame_review as pg
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dataset = tmp / "exit_positive.jsonl"
            out_report = tmp / "report_positive.json"
            cfg = ReviewConfig(
                seeds_start=18000,
                num_seeds=50,
                exit_seed_max_index=19999,
                max_inflections=10,
                max_inflections_per_seed=4,
                candidates_m=2,
                rollouts_k=4,
                device="cpu",
                rollout_engine="pool",
                balanced_extraction=False,
                save_all_candidates=True,
                positive_mining=True,
                torch_threads=1,
            )

            def _zero_guard() -> dict[str, int]:
                return {
                    "orig_guard_override": 0,
                    "best_guard_override": 0,
                    "accepted_guard_override": 0,
                    "init_guard_override": 0,
                    "total_guard_overrides": 0,
                    "evaluated_worlds": 0,
                }

            def _base_review(idx: int):
                rev = self._make_varied_review(idx)
                rev.seed_id = f"EXIT_TRAIN_{18000 + idx}"
                rev.paired_gate = {
                    "multiplicity": {"method": "holm"},
                    "fallback_used": False,
                }
                rev.guard_overrides = _zero_guard()
                return rev

            def _pos_review(
                seed_id: str,
                stratum: str,
                action_type: int,
                decision_index: int,
            ):
                rev = _base_review(decision_index)
                rev.seed_id = seed_id
                rev.decision_index = decision_index
                rev.phase = "shop"
                rev.category = "shop_decision"
                rev.triggers = ("positive_pivot", stratum)
                rev.orig_action = PointerAction(action_type, 0, 0, 0)
                rev.best_action = PointerAction(action_type, 0, 0, 0)
                rev.positive = True
                rev.positive_kind = "confirmed_original"
                rev.positive_provenance = {
                    "positive_mining": True,
                    "winning_seed": True,
                    "ante": 3,
                    "pivot_tags": [stratum],
                    "stratum": stratum,
                }
                rev.accepted = True
                rev.reject_reason = "positive_original_confirmed"
                rev.paired_gate = {
                    "multiplicity": {"method": "holm"},
                    "fallback_used": False,
                }
                rev.guard_overrides = _zero_guard()
                return rev

            nonpos_reviews = [_base_review(i) for i in range(40)]

            def _event(seed_index: int, stratum: str, action_type: int, didx: int):
                return {
                    "seed_id": f"EXIT_TRAIN_{seed_index}",
                    "seed_index": int(seed_index),
                    "decision_index": int(didx),
                    "phase": "shop",
                    "ante": 3,
                    "phi_start": {"phi_x": 0.0, "phi_s": 0.0, "phi_e": 0.0},
                    "phi_end": {"phi_x": 1.0, "phi_s": 1.0, "phi_e": 3.0},
                    "tags": [stratum],
                    "stratum": stratum,
                    "delta_phi_x": 1.0,
                    "delta_phi_s": 1.0,
                    "delta_phi_e": 3.0,
                    "window_decisions": 1,
                    "orig_action": PointerAction(action_type, 0, 0, 0),
                    "public_obs_digest": f"digest_{seed_index}",
                    "simhash": int(seed_index),
                }

            # Pre-gate clusters have 3 visits/3 seeds; eval accepts only 2 of
            # econ|action_13 (final audit fail) and all 3 of x_mult|action_10.
            events = [
                _event(18010, "econ", 13, 10),
                _event(18011, "econ", 13, 11),
                _event(18012, "econ", 13, 12),
                _event(18020, "x_mult", 10, 20),
                _event(18021, "x_mult", 10, 21),
                _event(18022, "x_mult", 10, 22),
            ]

            def fake_outcomes(**_kwargs):
                return [
                    {
                        "seed": f"EXIT_TRAIN_{18000 + i}",
                        "won": bool(i % 2 == 0),
                        "ante": 4,
                    }
                    for i in range(50)
                ]

            def fake_replay(**_kwargs):
                return list(nonpos_reviews)

            def fake_collect_pos(**_kwargs):
                return events, {
                    "winning_seeds_total": 25,
                    "replayed_seeds": 25,
                }

            def fake_eval_pos(*, selected_events, **_kwargs):
                self.assertEqual(len(selected_events), 6)
                accepted = [
                    _pos_review("EXIT_TRAIN_18010", "econ", 13, 10),
                    _pos_review("EXIT_TRAIN_18011", "econ", 13, 11),
                    _pos_review("EXIT_TRAIN_18020", "x_mult", 10, 20),
                    _pos_review("EXIT_TRAIN_18021", "x_mult", 10, 21),
                    _pos_review("EXIT_TRAIN_18022", "x_mult", 10, 22),
                ]
                return accepted, {
                    "selected_events": 6,
                    "evaluated_reviews": 6,
                    "accepted_positive": 5,
                    "discarded_positive": 1,
                }

            with (
                mock.patch.object(pg, "_require_torch_deps", lambda: None),
                mock.patch.object(
                    pg,
                    "load_review_model",
                    return_value=(object(), {}, "v9_all_deck", False, 0),
                ),
                mock.patch.object(pg, "_run_seed_outcomes", side_effect=fake_outcomes),
                mock.patch.object(
                    pg, "_replay_lost_seeds_pooled", side_effect=fake_replay
                ),
                mock.patch.object(
                    pg,
                    "_collect_winning_positive_events_pooled",
                    side_effect=fake_collect_pos,
                ),
                mock.patch.object(
                    pg, "_evaluate_positive_selected_pooled",
                    side_effect=fake_eval_pos,
                ),
            ):
                report = pg.run_postgame_review(
                    config=cfg,
                    checkpoint="artifacts/dummy.pt",
                    out_dataset=out_dataset,
                    out_report=out_report,
                    metrics_out={},
                )

            pm = report["positive_mining"]
            self.assertEqual(pm["selected_for_eval"], 6)
            self.assertEqual(pm["accepted_positive_pre_prune"], 5)
            self.assertEqual(pm["pruned_positive_rows"], 2)
            self.assertEqual(pm["accepted_positive"], 3)
            self.assertEqual(pm["final_positive_rows"], 3)
            self.assertEqual(pm["accepted_confirmed_original"], 3)
            self.assertEqual(pm["accepted_corrective"], 0)
            self.assertEqual(
                pm["prune_reasons"],
                {
                    "positive_cluster_visit_insufficient": 2,
                    "positive_seed_support_insufficient": 2,
                },
            )
            self.assertEqual(len(pm["pruned_clusters"]), 1)
            pc = pm["pruned_clusters"][0]
            self.assertEqual(pc["cluster"], "econ|action_13")
            self.assertEqual(pc["visit_count"], 2)
            self.assertEqual(pc["distinct_seed_support"], 2)
            self.assertEqual(pc["confirmed_seed_support"], 2)
            self.assertEqual(pc["pruned_rows"], 2)
            self.assertEqual(
                pc["reasons"],
                [
                    "positive_cluster_visit_insufficient",
                    "positive_seed_support_insufficient",
                ],
            )
            self.assertEqual(
                [c["cluster"] for c in pm["post_prune_clusters"]],
                ["x_mult|action_10"],
            )
            self.assertEqual(pm["post_prune_clusters"][0]["visit_count"], 3)
            self.assertEqual(pm["final_total_rows"], 43)
            self.assertAlmostEqual(pm["final_positive_row_share"], 3.0 / 43.0, places=6)
            self.assertEqual(report["paired_gate"]["positive_accepted"], 3)
            self.assertEqual(report["eb_weights"]["n_reviews"], 43)
            self.assertEqual(report["eb_weights"]["positive_rows"], 3)
            self.assertEqual(report["eb_weights"]["non_positive_rows"], 40)
            self.assertAlmostEqual(
                report["eb_weights"]["positive_row_share"], 3.0 / 43.0, places=6
            )
            self.assertLessEqual(
                report["eb_weights"]["positive_weight_share_after"],
                float(cfg.positive_weight_share_cap) + 1e-12,
            )
            self.assertEqual(report["exit_distillation_contract"]["records"], 43)
            self.assertEqual(report["exit_distillation_contract"]["total_records"], 43)
            self.assertEqual(report["dataset"]["records"], 43)

            loaded = load_exit_dataset(out_dataset)
            self.assertEqual(len(loaded["records"]), 43)
            pos_rows = [r for r in loaded["records"] if r.get("positive")]
            self.assertEqual(len(pos_rows), 3)
            self.assertEqual(
                {str(r["positive_provenance"]["stratum"]) for r in pos_rows},
                {"x_mult"},
            )
            self.assertEqual(
                {int(r["orig_action"]["action_type"]) for r in pos_rows}, {10}
            )
            nonpos_rows = [r for r in loaded["records"] if not r.get("positive")]
            self.assertEqual(len(nonpos_rows), 40)
            self.assertEqual(
                np.asarray(loaded["arrays"]["positive_row"], dtype=np.int64).sum(),
                3,
            )
            self.assertEqual(
                np.asarray(loaded["arrays"]["seed_ids"]).shape[0], 43
            )
            npz_pos = np.asarray(loaded["arrays"]["positive_row"], dtype=np.int64) != 0
            npz_pos_seeds = {
                str(x) for x in np.asarray(loaded["arrays"]["seed_ids"])[npz_pos]
            }
            self.assertTrue(
                npz_pos_seeds
                <= {
                    "EXIT_TRAIN_18020",
                    "EXIT_TRAIN_18021",
                    "EXIT_TRAIN_18022",
                }
            )
            # JSONL and NPZ positive subsets and records agree.
            jsonl_pos_seeds = {str(r["seed_id"]) for r in pos_rows}
            self.assertEqual(jsonl_pos_seeds, npz_pos_seeds)
            on_disk = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(
                on_disk["positive_mining"]["pruned_positive_rows"], 2
            )
            self.assertEqual(on_disk["positive_mining"]["final_positive_rows"], 3)
            self.assertEqual(on_disk["paired_gate"]["positive_accepted"], 3)

            audit = audit_exit_dataset(
                out_dataset,
                review_report=out_report,
                exit_seed_max_index=19999,
            )
            self.assertEqual(audit["status"], "PASS", audit)
            self.assertEqual(audit["failures"], [])
            pos_check = audit["checks"]["r2_gate"]["positive"]
            self.assertEqual(pos_check["positive_rows"], 3)
            self.assertEqual(
                pos_check["clusters"],
                [
                    {
                        "cluster": "x_mult|action_10",
                        "visit_count": 3,
                        "distinct_seed_support": 3,
                        "confirmed_seed_support": 3,
                    }
                ],
            )

            audit_path = REPO / "scripts" / "audit_exit_dataset.py"
            spec = importlib.util.spec_from_file_location(
                "_test_v39c_positive_audit_cli", audit_path
            )
            assert spec is not None and spec.loader is not None
            audit_script = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = audit_script
            spec.loader.exec_module(audit_script)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = audit_script.main(
                    [
                        str(out_dataset),
                        "--review-report",
                        str(out_report),
                        "--fail-on-warn",
                        "--exit-seed-max-index",
                        "19999",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc, 0, buf.getvalue())
            cli_payload = json.loads(buf.getvalue())
            self.assertEqual(cli_payload["status"], "PASS", cli_payload)
            self.assertEqual(cli_payload["failures"], [])


if __name__ == "__main__":
    unittest.main()
