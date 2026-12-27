"""Unit tests for the 0-Heuristic adaptive rollout early-stop prototype."""

from __future__ import annotations

import random
import unittest

from balatro_fsd.review.adaptive_rollout import (
    REASON_ALL_HOPELESS,
    REASON_CLEAR_WINNER,
    REASON_CONTINUE,
    REASON_MAX_ROLLOUTS,
    adaptive_prefix_plan,
    aggregate_adaptive_telemetry,
    bounded_upper,
    evaluate_early_stop,
    is_unsolvable_blind,
    sample_mean_se,
    wilson_upper,
)

try:
    import numpy as np
    import torch

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_NUMPY = False


class TestAdaptiveRolloutStats(unittest.TestCase):
    def test_clear_winner_all_hopeless_continue_and_max(self) -> None:
        clear = evaluate_early_stop(
            [
                [0.9, 0.8, 0.9, 0.8, 0.9, 0.8],
                [0.2, 0.1, 0.2, 0.1, 0.2, 0.1],
            ],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=16,
        )
        self.assertTrue(clear.stop)
        self.assertEqual(clear.reason, REASON_CLEAR_WINNER)
        self.assertTrue(clear.early_stopped)
        self.assertEqual(clear.top1_index, 0)
        self.assertEqual(clear.n_used, 6)
        self.assertGreater(clear.z_score or 0.0, 3.0)

        # Wald collapse bug: 0/4 must NOT be declared hopeless at the default 5%
        # floor (Wilson upper at 0/4, z=3 is ~0.692).
        collapse = evaluate_early_stop(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=16,
        )
        self.assertFalse(collapse.stop)
        self.assertEqual(collapse.reason, REASON_CONTINUE)
        self.assertGreater(collapse.upper_bound_max or 0.0, 0.5)
        # With an explicit high floor (or enough samples) Wilson can prove the floor.
        hopeless = evaluate_early_stop(
            [[0.0] * 4, [0.0] * 4],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=16,
            floor_eps=0.75,
        )
        self.assertTrue(hopeless.stop)
        self.assertEqual(hopeless.reason, REASON_ALL_HOPELESS)
        self.assertTrue(hopeless.early_stopped)
        enough = evaluate_early_stop(
            [[0.0] * 200, [0.0] * 200],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=200,
        )
        self.assertTrue(enough.stop)
        self.assertEqual(enough.reason, REASON_ALL_HOPELESS)
        self.assertLess(enough.upper_bound_max or 1.0, 0.05)

        # Degenerate se==0 clear winner cannot be declared from tiny n.
        degenerate_small = evaluate_early_stop(
            [[1.0] * 4, [0.0] * 4],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=4,
        )
        self.assertEqual(degenerate_small.reason, REASON_MAX_ROLLOUTS)
        degenerate_large = evaluate_early_stop(
            [[1.0] * 40, [0.0] * 40],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=40,
        )
        self.assertTrue(degenerate_large.early_stopped)
        self.assertEqual(degenerate_large.reason, REASON_CLEAR_WINNER)

        close = evaluate_early_stop(
            [
                [0.5, 0.55, 0.45, 0.5, 0.5, 0.45],
                [0.5, 0.45, 0.55, 0.5, 0.5, 0.55],
            ],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=16,
        )
        self.assertFalse(close.stop)
        self.assertEqual(close.reason, REASON_CONTINUE)

        maxed = evaluate_early_stop(
            [
                [0.5, 0.55, 0.45, 0.5],
                [0.5, 0.45, 0.55, 0.5],
            ],
            z_thresh=3.0,
            min_rollouts=2,
            max_rollouts=4,
        )
        self.assertTrue(maxed.stop)
        self.assertEqual(maxed.reason, REASON_MAX_ROLLOUTS)
        self.assertFalse(maxed.early_stopped)

        under_min = evaluate_early_stop(
            [[0.9], [0.1]], z_thresh=3.0, min_rollouts=2, max_rollouts=4
        )
        self.assertFalse(under_min.stop)
        self.assertEqual(under_min.reason, REASON_CONTINUE)

    def test_prefix_plan_savings_determinism_and_aggregate(self) -> None:
        sequences = [
            [0.9, 0.8, 0.9, 0.8] * 8,
            [0.2, 0.1, 0.2, 0.1] * 8,
            [0.2, 0.3, 0.2, 0.1] * 8,
        ]
        p1 = adaptive_prefix_plan(
            sequences, z_thresh=3.0, min_rollouts=4, max_rollouts=32
        )
        p2 = adaptive_prefix_plan(
            sequences, z_thresh=3.0, min_rollouts=4, max_rollouts=32
        )
        self.assertEqual(p1, p2)
        self.assertTrue(p1["early_stopped"])
        self.assertEqual(p1["reason"], REASON_CLEAR_WINNER)
        self.assertEqual(p1["top1_index"], 0)
        self.assertEqual(p1["n_used"], 4)
        self.assertEqual(p1["planned_rollouts"], 3 * 32)
        self.assertEqual(p1["used_rollouts"], 3 * 4)
        self.assertEqual(p1["saved_rollouts"], 3 * 28)
        self.assertAlmostEqual(p1["savings_pct"], 87.5, places=4)

        tel = aggregate_adaptive_telemetry(
            [
                p1,
                {
                    "reason": REASON_ALL_HOPELESS,
                    "early_stopped": True,
                    "planned_rollouts": 32,
                    "used_rollouts": 8,
                    "saved_rollouts": 24,
                },
                {
                    "reason": REASON_MAX_ROLLOUTS,
                    "early_stopped": False,
                    "planned_rollouts": 32,
                    "used_rollouts": 32,
                    "saved_rollouts": 0,
                },
            ]
        )
        self.assertEqual(tel["decisions"], 3)
        self.assertEqual(tel["early_stopped_decisions"], 2)
        self.assertEqual(tel["reason_counts"][REASON_CLEAR_WINNER], 1)
        self.assertEqual(tel["reason_counts"][REASON_ALL_HOPELESS], 1)
        self.assertEqual(tel["reason_counts"][REASON_MAX_ROLLOUTS], 1)
        self.assertEqual(tel["saved_rollouts"], 3 * 28 + 24)
        self.assertAlmostEqual(tel["mean_savings_pct"], (87.5 + 75.0 + 0.0) / 3, places=2)

    def test_unsolvable_blind_zero_clear_and_pwin_floor(self) -> None:
        # Wilson/CP fix: 0/4 and 0/8 zero-clear samples cannot prove hopeless at
        # the default 5% floor; the old exact-zero rule was a false-hopeless bug.
        for n in (4, 8):
            self.assertFalse(
                is_unsolvable_blind(
                    [
                        {
                            "n_cleared": 0,
                            "n_rollouts": n,
                            "mean_pwin": 0.0,
                            "se_pwin": 0.0,
                        },
                        {
                            "n_cleared": 0,
                            "n_rollouts": n,
                            "mean_pwin": 0.0,
                            "se_pwin": 0.0,
                        },
                    ],
                    z_thresh=3.0,
                    eps=0.05,
                )
            )
        # Enough samples with zero clears and zero p_win prove hopeless.
        self.assertTrue(
            is_unsolvable_blind(
                [
                    {"n_cleared": 0, "n_rollouts": 200, "mean_pwin": 0.0, "se_pwin": 0.0},
                    {"n_cleared": 0, "n_rollouts": 200, "mean_pwin": 0.0, "se_pwin": 0.0},
                ],
                z_thresh=3.0,
                eps=0.05,
            )
        )
        self.assertFalse(
            is_unsolvable_blind(
                [
                    {"n_cleared": 1, "n_rollouts": 8, "mean_pwin": 0.4, "se_pwin": 0.05},
                    {"n_cleared": 0, "n_rollouts": 8, "mean_pwin": 0.1, "se_pwin": 0.05},
                ]
            )
        )
        # Explicit high floor at n=4 triggers the pwin floor branch.
        self.assertTrue(
            is_unsolvable_blind(
                [
                    {"mean_pwin": 0.0, "se_pwin": 0.0, "n_rollouts": 4},
                    {"mean_pwin": 0.0, "se_pwin": 0.0, "n_rollouts": 4},
                ],
                z_thresh=3.0,
                eps=0.75,
            )
        )
        # Missing sample size is conservative: never proven unsolvable.
        self.assertFalse(
            is_unsolvable_blind(
                [
                    {"mean_pwin": 0.0, "se_pwin": 0.0},
                    {"mean_pwin": 0.0, "se_pwin": 0.0},
                ],
                z_thresh=3.0,
                eps=0.05,
            )
        )
        self.assertFalse(
            is_unsolvable_blind(
                [
                    {"mean_pwin": 0.5, "se_pwin": 0.01, "n_rollouts": 8},
                    {"mean_pwin": 0.1, "se_pwin": 0.01, "n_rollouts": 8},
                ],
                z_thresh=3.0,
            )
        )

    def test_wilson_false_hopeless_rate_true_p25_n4_n8(self) -> None:
        # Monte Carlo: true p_win / clear probability 0.25. Old Wald exact-zero
        # rule declared all-zero samples hopeless; Wilson bounds must keep the
        # false-hopeless rate near zero at n_min=4 and n_min=8.
        rng = random.Random(20261227)
        trials = 2000
        for m_candidates in (1, 4):
            for n in (4, 8):
                legacy_false = 0
                new_false = 0
                for _ in range(trials):
                    cands = []
                    legacy_hopeless = True
                    for _c in range(m_candidates):
                        vals = [1.0 if rng.random() < 0.25 else 0.0 for _ in range(n)]
                        cleared = int(sum(vals))
                        mean, se, count = sample_mean_se(vals)
                        assert mean is not None and se is not None
                        legacy_hopeless = legacy_hopeless and (mean + 3.0 * se < 0.05)
                        cands.append(
                            {
                                "n_cleared": cleared,
                                "n_rollouts": count,
                                "mean_pwin": mean,
                                "se_pwin": se,
                            }
                        )
                    if legacy_hopeless:
                        legacy_false += 1
                    if is_unsolvable_blind(cands, z_thresh=3.0, eps=0.05):
                        new_false += 1
                legacy_rate = legacy_false / trials
                new_rate = new_false / trials
                if m_candidates == 1:
                    # Exact-zero Wald false-hopeless is 0.75^n (31.6% / 10.0%).
                    self.assertGreater(legacy_rate, 0.05, (m_candidates, n))
                self.assertEqual(new_false, 0, (m_candidates, n))
                self.assertLessEqual(new_rate, 0.001)
                self.assertLess(new_rate, legacy_rate if legacy_false else 1.0)
                # Wilson upper at 0/n is strictly positive and above the floor.
                self.assertGreater(wilson_upper(0.0, n, 3.0), 0.05)
                self.assertGreater(bounded_upper(0.0, 0.0, n, 3.0), 0.05)


@unittest.skipUnless(HAS_NUMPY and torch is not None, "numpy+torch required")
class TestAdaptiveSimulatorIntegration(unittest.TestCase):
    def _view(self):
        from balatro_fsd.review.postgame_review import (
            DecisionView,
            PointerAction,
            make_public_obs,
        )

        obs = make_public_obs(global_obs=np.zeros((211,), dtype=np.float32))
        return DecisionView(
            seed_id="EXIT_TRAIN_0",
            stake=8,
            decision_index=0,
            phase_idx=1,
            phase="selecting_hand",
            orig_action=PointerAction(3, 0, 0x5, 0),
            p_win_prob=0.3,
            prev_p_win_prob=0.5,
            public_obs=obs,
        )

    def _backend(self, sequences):
        from balatro_fsd.review.postgame_review import (
            CL_CLEARED,
            CandidateRolloutResult,
        )

        class FakeBackend:
            def __init__(self) -> None:
                self.calls: list[list[int]] = []
                self.offsets = [0] * len(sequences)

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
                self.calls.append([len(grp) for grp in rollout_seed_ids])
                out = []
                for idx, spec in enumerate(candidates):
                    k = len(rollout_seed_ids[idx])
                    start = self.offsets[idx]
                    seq = sequences[idx][start : start + k]
                    self.offsets[idx] += k
                    out.append(
                        CandidateRolloutResult(
                            action=spec.action,
                            scores=np.asarray(seq, dtype=np.float64),
                            statuses=np.full((k,), CL_CLEARED, dtype=np.uint8),
                            rollout_seed_ids=tuple(rollout_seed_ids[idx]),
                        )
                    )
                return out

        return FakeBackend()

    def _candidates(self):
        from balatro_fsd.review.postgame_review import CandidateSpec, PointerAction

        return [
            CandidateSpec(action=PointerAction(3, 0, 0x5, 0), is_original=True),
            CandidateSpec(action=PointerAction(4, 0, 0x3, 0)),
        ]

    def test_off_adaptive_is_exact_legacy_single_full_call(self) -> None:
        from balatro_fsd.review.postgame_review import (
            CounterfactualSimulator,
            InflectionClassification,
            ReviewConfig,
        )

        sequences = [[0.9, 0.8] * 4, [0.2, 0.1] * 4]
        backend = self._backend(sequences)
        cfg = ReviewConfig(candidates_m=2, rollouts_k=8)
        cls = InflectionClassification(
            triggers=("pwin_drop",),
            category="combat_critical",
            delta_step_pwin=-0.2,
        )
        review = CounterfactualSimulator(backend, cfg).evaluate(
            self._view(), self._candidates(), classification=cls
        )
        self.assertEqual(backend.calls, [[8, 8]])
        self.assertIsNone(review.adaptive_rollout)
        self.assertEqual(review.candidates[0].n_rollouts, 8)
        self.assertEqual(review.candidates[1].n_rollouts, 8)

    def test_on_adaptive_stages_and_early_stops_with_savings(self) -> None:
        from balatro_fsd.review.postgame_review import (
            CounterfactualSimulator,
            InflectionClassification,
            ReviewConfig,
        )

        sequences = [[0.9, 0.8] * 4, [0.2, 0.1] * 4]
        backend = self._backend(sequences)
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=8,
            adaptive_rollout_z=3.0,
            adaptive_min_rollouts=2,
        )
        cls = InflectionClassification(
            triggers=("pwin_drop",),
            category="combat_critical",
            delta_step_pwin=-0.2,
        )
        review = CounterfactualSimulator(backend, cfg).evaluate(
            self._view(), self._candidates(), classification=cls
        )
        self.assertEqual(backend.calls, [[2, 2]])
        self.assertEqual(review.candidates[0].n_rollouts, 2)
        self.assertEqual(review.candidates[1].n_rollouts, 2)
        assert review.adaptive_rollout is not None
        self.assertTrue(review.adaptive_rollout["early_stopped"])
        self.assertEqual(review.adaptive_rollout["reason"], REASON_CLEAR_WINNER)
        self.assertEqual(review.adaptive_rollout["planned_rollouts"], 16)
        self.assertEqual(review.adaptive_rollout["used_rollouts"], 4)
        self.assertEqual(review.adaptive_rollout["saved_rollouts"], 12)
        self.assertAlmostEqual(review.adaptive_rollout["savings_pct"], 75.0, places=4)

    def test_on_adaptive_continues_until_max_for_close_race(self) -> None:
        from balatro_fsd.review.postgame_review import (
            CounterfactualSimulator,
            InflectionClassification,
            ReviewConfig,
        )

        sequences = [
            [0.50, 0.55, 0.45, 0.50, 0.50, 0.55, 0.45, 0.50],
            [0.50, 0.45, 0.55, 0.50, 0.50, 0.45, 0.55, 0.50],
        ]
        full_backend = self._backend(sequences)
        cls = InflectionClassification(
            triggers=("pwin_drop",),
            category="combat_critical",
            delta_step_pwin=-0.2,
        )
        off_cfg = ReviewConfig(candidates_m=2, rollouts_k=8)
        off_review = CounterfactualSimulator(full_backend, off_cfg).evaluate(
            self._view(), self._candidates(), classification=cls
        )
        adapt_backend = self._backend(sequences)
        on_cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=8,
            adaptive_rollout_z=3.0,
            adaptive_min_rollouts=2,
        )
        on_review = CounterfactualSimulator(adapt_backend, on_cfg).evaluate(
            self._view(), self._candidates(), classification=cls
        )
        self.assertEqual(adapt_backend.calls, [[2, 2], [2, 2], [2, 2], [2, 2]])
        assert on_review.adaptive_rollout is not None
        self.assertFalse(on_review.adaptive_rollout["early_stopped"])
        self.assertEqual(on_review.adaptive_rollout["reason"], REASON_MAX_ROLLOUTS)
        self.assertEqual(on_review.adaptive_rollout["saved_rollouts"], 0)
        self.assertEqual(
            on_review.best_index,
            off_review.best_index,
        )
        self.assertEqual(on_review.candidates[0].mean_pwin, off_review.candidates[0].mean_pwin)

    def test_unsolvable_blind_flag_and_exit_policy_partition(self) -> None:
        from balatro_fsd.review.postgame_review import (
            CL_LOST,
            CandidateRolloutResult,
            CounterfactualSimulator,
            InflectionClassification,
            ReviewConfig,
            partition_unsolvable_exit_reviews,
        )

        class AllLostBackend:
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
                out = []
                for idx, spec in enumerate(candidates):
                    k = len(rollout_seed_ids[idx])
                    out.append(
                        CandidateRolloutResult(
                            action=spec.action,
                            scores=np.zeros((k,), dtype=np.float64),
                            statuses=np.full((k,), CL_LOST, dtype=np.uint8),
                            rollout_seed_ids=tuple(rollout_seed_ids[idx]),
                        )
                    )
                return out

        cls = InflectionClassification(
            triggers=("pwin_drop",),
            category="combat_critical",
            delta_step_pwin=-0.2,
        )
        on_cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=4,
            adaptive_rollout_z=3.0,
            adaptive_min_rollouts=2,
            drop_unsolvable_exit_rows=True,
            pwin_floor_eps=0.75,
        )
        review = CounterfactualSimulator(
            AllLostBackend(), on_cfg
        ).evaluate(self._view(), self._candidates(), classification=cls)
        self.assertTrue(review.unsolvable_blind)
        assert review.adaptive_rollout is not None
        self.assertEqual(review.adaptive_rollout["reason"], REASON_ALL_HOPELESS)
        kept, dropped = partition_unsolvable_exit_reviews(
            [review], drop_unsolvable=True
        )
        self.assertEqual(kept, [])
        self.assertEqual(dropped, [review])
        kept_off, dropped_off = partition_unsolvable_exit_reviews(
            [review], drop_unsolvable=False
        )
        self.assertEqual(len(kept_off), 1)
        self.assertEqual(dropped_off, [])

        off_cfg = ReviewConfig(candidates_m=2, rollouts_k=4)
        off_review = CounterfactualSimulator(
            AllLostBackend(), off_cfg
        ).evaluate(self._view(), self._candidates(), classification=cls)
        self.assertIsNone(off_review.unsolvable_blind)

    def test_drop_unsolvable_is_combat_only_for_all_noncombat_categories(self) -> None:
        import dataclasses

        from balatro_fsd.review.postgame_review import (
            CL_LOST,
            CandidateRolloutResult,
            CounterfactualSimulator,
            DecisionView,
            InflectionClassification,
            PointerAction,
            ReviewConfig,
            make_public_obs,
            partition_unsolvable_exit_reviews,
        )

        class AllLostBackend:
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
                out = []
                for idx, spec in enumerate(candidates):
                    k = len(rollout_seed_ids[idx])
                    out.append(
                        CandidateRolloutResult(
                            action=spec.action,
                            scores=np.zeros((k,), dtype=np.float64),
                            statuses=np.full((k,), CL_LOST, dtype=np.uint8),
                            rollout_seed_ids=tuple(rollout_seed_ids[idx]),
                        )
                    )
                return out

        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=4,
            drop_unsolvable_exit_rows=True,
            pwin_floor_eps=0.75,
        )
        cases = [
            ("selecting_hand", 1, "combat_critical", True),
            ("selecting_hand", 1, "boss_blunder", True),
            ("selecting_hand", 1, "combat_panic_sell", True),
            ("selecting_hand", 1, "missed_lethal_discard", True),
            ("shop", 3, "shop_decision", False),
            ("shop", 3, "shop_skip", False),
            ("pack_opening", 4, "pack_opening", False),
            ("blind_select", 0, "blind_select", False),
        ]
        obs = make_public_obs(global_obs=np.zeros((211,), dtype=np.float32))
        for phase, phase_idx, category, should_drop in cases:
            view = DecisionView(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=0,
                phase_idx=phase_idx,
                phase=phase,
                orig_action=PointerAction(3, 0, 0x5, 0),
                p_win_prob=0.3,
                prev_p_win_prob=0.5,
                public_obs=obs,
            )
            cls = InflectionClassification(
                triggers=("pwin_drop",),
                category=category,
                delta_step_pwin=-0.2,
            )
            review = CounterfactualSimulator(AllLostBackend(), cfg).evaluate(
                view, self._candidates(), classification=cls
            )
            if should_drop:
                self.assertTrue(review.unsolvable_blind, category)
                kept, dropped = partition_unsolvable_exit_reviews(
                    [review], drop_unsolvable=True
                )
                self.assertEqual(kept, [], category)
                self.assertEqual(dropped, [review], category)
            else:
                self.assertIsNone(review.unsolvable_blind, category)
                kept, dropped = partition_unsolvable_exit_reviews(
                    [review], drop_unsolvable=True
                )
                self.assertEqual(kept, [review], category)
                self.assertEqual(dropped, [], category)
                # Even a forged stale flag must never drop a noncombat category.
                forged = dataclasses.replace(review, unsolvable_blind=True)
                kept2, dropped2 = partition_unsolvable_exit_reviews(
                    [forged], drop_unsolvable=True
                )
                self.assertEqual(kept2, [forged], category)
                self.assertEqual(dropped2, [], category)

    def test_finalize_pool_style_full_results_applies_prefix_plan(self) -> None:
        from balatro_fsd.review.postgame_review import (
            CounterfactualSimulator,
            InflectionClassification,
            ReviewConfig,
        )

        sequences = [[0.9, 0.8] * 4, [0.2, 0.1] * 4]
        backend = self._backend(sequences)
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=8,
            adaptive_rollout_z=3.0,
            adaptive_min_rollouts=2,
        )
        sim = CounterfactualSimulator(backend, cfg)
        view = self._view()
        cands = self._candidates()
        from balatro_fsd.review.postgame_review import build_rollout_seed_schedule

        digest = __import__(
            "balatro_fsd.review.postgame_review", fromlist=["public_obs_digest"]
        ).public_obs_digest(view.public_obs)
        schedule = build_rollout_seed_schedule(digest, len(cands), 8)
        results = backend.simulate(
            view,
            cands,
            schedule,
            horizon_play_actions=8,
            horizon_steps=96,
            budget_ms=60000.0,
        )
        cls = InflectionClassification(
            triggers=("pwin_drop",),
            category="combat_critical",
            delta_step_pwin=-0.2,
        )
        review = sim.finalize_results(
            view, cands, schedule, results, classification=cls
        )
        assert review.adaptive_rollout is not None
        self.assertTrue(review.adaptive_rollout["early_stopped"])
        self.assertEqual(review.adaptive_rollout["reason"], REASON_CLEAR_WINNER)
        self.assertEqual(review.candidates[0].n_rollouts, 2)
        self.assertEqual(review.adaptive_rollout["saved_rollouts"], 12)


if __name__ == "__main__":
    unittest.main()
