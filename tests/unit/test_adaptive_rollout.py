"""Unit tests for the 0-Heuristic adaptive rollout early-stop prototype."""

from __future__ import annotations

import unittest

from balatro_fsd.review.adaptive_rollout import (
    REASON_ALL_HOPELESS,
    REASON_CLEAR_WINNER,
    REASON_CONTINUE,
    REASON_MAX_ROLLOUTS,
    adaptive_prefix_plan,
    aggregate_adaptive_telemetry,
    evaluate_early_stop,
    is_unsolvable_blind,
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

        hopeless = evaluate_early_stop(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            z_thresh=3.0,
            min_rollouts=4,
            max_rollouts=16,
        )
        self.assertTrue(hopeless.stop)
        self.assertEqual(hopeless.reason, REASON_ALL_HOPELESS)
        self.assertTrue(hopeless.early_stopped)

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
        # All candidates have 0 blind clears -> unsolvable_blind.
        self.assertTrue(
            is_unsolvable_blind(
                [
                    {"n_cleared": 0, "n_rollouts": 8, "mean_pwin": 0.4, "se_pwin": 0.05},
                    {"n_cleared": 0, "n_rollouts": 8, "mean_pwin": 0.1, "se_pwin": 0.05},
                ]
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
        # Upper bounds below eps and near-zero gap -> unsolvable_blind.
        self.assertTrue(
            is_unsolvable_blind(
                [
                    {"mean_pwin": 0.0, "se_pwin": 0.0},
                    {"mean_pwin": 0.0, "se_pwin": 0.0},
                ],
                z_thresh=3.0,
                eps=1e-6,
            )
        )
        self.assertFalse(
            is_unsolvable_blind(
                [
                    {"mean_pwin": 0.5, "se_pwin": 0.01},
                    {"mean_pwin": 0.1, "se_pwin": 0.01},
                ],
                z_thresh=3.0,
            )
        )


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
