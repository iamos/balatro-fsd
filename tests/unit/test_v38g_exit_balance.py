"""Unit tests for v38g opt-in exit balance (P0-1/P0-2/P1-1) features."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import (
    CandidateRolloutResult,
    CandidateSpec,
    CandidateStat,
    DecisionView,
    InflectionClassification,
    InflectionReview,
    PointerAction,
    ReviewConfig,
    _select_balanced_global_events,
    _select_balanced_seed_events,
    build_rollout_seed_schedule,
    load_exit_dataset,
    make_public_obs,
    public_obs_digest,
    write_exit_dataset,
)

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]


def _public_obs_combat(seed_offset: int = 0):
    g = np.zeros((211,), dtype=np.float32)
    g[1] = 1.0  # selecting_hand
    g[6] = 0.375
    g[8] = 1.0
    g[10] = 1.0 / 6.0
    g = (g + float(seed_offset) * 0.001).astype(np.float32)
    return make_public_obs(
        global_obs=g,
        group_obs=np.linspace(0.0, 1.0, 825, dtype=np.float32) + float(seed_offset),
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.linspace(0.0, 0.5, 64, dtype=np.float32),
        action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
        entity_mask=np.asarray(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            dtype=np.uint64,
        ),
        play_masks=np.asarray([5, 0] + [0] * 254, dtype=np.uint16),
        play_feats=np.zeros((256, 10), dtype=np.float32),
        play_counts=1,
        disc_masks=np.asarray([3, 0] + [0] * 254, dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=1,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


def _cps_view(seed_offset: int = 0) -> DecisionView:
    obs = _public_obs_combat(seed_offset)
    return DecisionView(
        seed_id="EXIT_TRAIN_0",
        stake=8,
        decision_index=5,
        phase_idx=1,
        phase="selecting_hand",
        orig_action=PointerAction(13, 0, 0, 0),
        p_win_prob=0.0,
        prev_p_win_prob=0.0,
        public_obs=obs,
    )


def _event(
    seed_index: int,
    decision_index: int,
    category: str,
    *,
    lethal: bool = False,
    blind: int = 0,
    ante: int = 1,
) -> dict[str, object]:
    return {
        "seed_id": f"EXIT_TRAIN_{seed_index}",
        "seed_index": int(seed_index),
        "decision_index": int(decision_index),
        "category": category,
        "lethal_play_available": bool(lethal),
        "ante": int(ante),
        "round": int(blind),
        "is_boss": False,
        "boss_key": None,
    }


class TestV38gConfigAndCli(unittest.TestCase):
    def test_defaults_are_r2_action_agnostic(self) -> None:
        cfg = ReviewConfig()
        self.assertFalse(cfg.balanced_extraction)
        self.assertTrue(cfg.ante_stratified_noncombat)
        self.assertTrue(cfg.noncombat_exploration_injection)
        self.assertEqual(cfg.noncombat_candidates_m, 8)
        self.assertEqual(cfg.cps_max_per_blind, 0)
        self.assertEqual(cfg.cps_reserved_slots, 0)
        self.assertAlmostEqual(cfg.balanced_combat_frac, 0.5)
        # R2: action-agnostic tie-break default ON with explicit opt-out.
        self.assertTrue(cfg.pwin_tie_score_ratio)
        self.assertAlmostEqual(cfg.pwin_tie_eps, 1.0e-4)
        self.assertAlmostEqual(cfg.pwin_tie_se_mult, 1.0)
        self.assertEqual(cfg.pwin_tie_metric, "score_ratio")
        self.assertAlmostEqual(cfg.pwin_tie_clear_rate_min_delta, 0.0625)
        self.assertAlmostEqual(cfg.score_ratio_min_delta, 0.02)
        self.assertFalse(cfg.cps_single_blind_aux)
        self.assertAlmostEqual(cfg.cps_clear_rate_min_delta, 0.0625)
        self.assertAlmostEqual(cfg.cps_clear_rate_z, 1.645)
        # R2 paired CRN gate defaults.
        self.assertEqual(cfg.rollouts_k, 32)
        self.assertEqual(cfg.paired_gate_mode, "split_half")
        self.assertEqual(cfg.paired_min_pairs_fold, 8)
        self.assertEqual(cfg.paired_min_pairs_total, 16)
        self.assertEqual(cfg.paired_min_nonzero_pairs, 4)
        self.assertAlmostEqual(cfg.paired_delta_tie, 0.02)
        self.assertAlmostEqual(cfg.paired_max_invalid_pair_frac, 0.05)
        self.assertAlmostEqual(cfg.max_aborted_frac, 0.25)
        self.assertTrue(cfg.eb_shrinkage)
        self.assertEqual(cfg.eb_folds, 5)
        self.assertEqual(cfg.eb_min_rows_mom, 200)
        self.assertAlmostEqual(cfg.eb_tau0, 0.05)
        self.assertFalse(cfg.positive_mining)

    def test_validation_and_cli_wiring(self) -> None:
        with self.assertRaises(ValueError):
            ReviewConfig(balanced_extraction=True).validate()  # legacy default
        ReviewConfig(
            balanced_extraction=True, rollout_engine="pool"
        ).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(noncombat_candidates_m=1).validate()
        # Deprecated no-op CPS knobs are accepted without quota validation;
        # zero stays quiet, nonzero emits one UserWarning.
        ReviewConfig(cps_max_per_blind=0).validate()
        with self.assertWarns(UserWarning):
            ReviewConfig(cps_reserved_slots=-1).validate()
        with self.assertWarns(UserWarning):
            ReviewConfig(max_inflections=10, cps_reserved_slots=11).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(balanced_combat_frac=0.0).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(pwin_tie_eps=-1.0).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(pwin_tie_se_mult=-0.1).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(pwin_tie_metric="bogus").validate()
        with self.assertRaises(ValueError):
            ReviewConfig(pwin_tie_clear_rate_min_delta=-0.1).validate()
        with self.assertRaises(ValueError):
            ReviewConfig(score_ratio_min_delta=-0.1).validate()

        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import review_lost_games  # type: ignore[import-not-found]

        parser = review_lost_games.build_parser()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg_default = review_lost_games.args_to_config(
                parser.parse_args(["--checkpoint", "artifacts/dummy.pt"])
            )
        self.assertEqual(caught, [])
        self.assertEqual(cfg_default.cps_reserved_slots, 0)
        self.assertTrue(cfg_default.balanced_extraction)
        self.assertTrue(cfg_default.ante_stratified_noncombat)
        self.assertTrue(cfg_default.noncombat_exploration_injection)
        self.assertEqual(cfg_default.noncombat_candidates_m, 8)
        self.assertTrue(cfg_default.pwin_tie_score_ratio)
        self.assertAlmostEqual(cfg_default.pwin_tie_se_mult, 1.0)
        self.assertEqual(cfg_default.pwin_tie_metric, "score_ratio")
        self.assertAlmostEqual(cfg_default.pwin_tie_clear_rate_min_delta, 0.0625)
        self.assertTrue(cfg_default.cps_single_blind_aux)
        self.assertEqual(cfg_default.rollout_engine, "pool")
        self.assertEqual(cfg_default.cps_max_per_blind, 0)
        cfg_optout = review_lost_games.args_to_config(
            parser.parse_args(
                [
                    "--checkpoint",
                    "artifacts/dummy.pt",
                    "--no-balanced-extraction",
                    "--no-pwin-tie-score-ratio",
                    "--no-cps-single-blind-aux",
                ]
            )
        )
        self.assertFalse(cfg_optout.balanced_extraction)
        self.assertFalse(cfg_optout.pwin_tie_score_ratio)
        self.assertFalse(cfg_optout.cps_single_blind_aux)
        with self.assertWarnsRegex(UserWarning, "Deprecated no-op CPS"):
            cfg_custom = review_lost_games.args_to_config(
                parser.parse_args(
                    [
                        "--checkpoint",
                        "artifacts/dummy.pt",
                        "--balanced-extraction",
                        "--cps-max-per-blind",
                        "1",
                        "--cps-reserved-slots",
                        "30",
                        "--balanced-combat-frac",
                        "0.6",
                        "--pwin-tie-score-ratio",
                        "--pwin-tie-eps",
                        "1e-5",
                        "--pwin-tie-se-mult",
                        "1.5",
                        "--pwin-tie-metric",
                        "clear_rate",
                        "--pwin-tie-clear-rate-min-delta",
                        "0.08",
                        "--score-ratio-min-delta",
                        "0.03",
                        "--cps-single-blind-aux",
                        "--cps-clear-rate-min-delta",
                        "0.1",
                        "--cps-clear-rate-z",
                        "2.0",
                    ]
                )
            )
        self.assertTrue(cfg_custom.balanced_extraction)
        self.assertEqual(cfg_custom.rollout_engine, "pool")
        self.assertEqual(cfg_custom.cps_max_per_blind, 1)
        self.assertEqual(cfg_custom.cps_reserved_slots, 30)
        self.assertAlmostEqual(cfg_custom.balanced_combat_frac, 0.6)
        self.assertTrue(cfg_custom.pwin_tie_score_ratio)
        self.assertAlmostEqual(cfg_custom.pwin_tie_eps, 1.0e-5)
        self.assertAlmostEqual(cfg_custom.pwin_tie_se_mult, 1.5)
        self.assertEqual(cfg_custom.pwin_tie_metric, "clear_rate")
        self.assertAlmostEqual(cfg_custom.pwin_tie_clear_rate_min_delta, 0.08)
        self.assertAlmostEqual(cfg_custom.score_ratio_min_delta, 0.03)
        self.assertTrue(cfg_custom.cps_single_blind_aux)
        self.assertAlmostEqual(cfg_custom.cps_clear_rate_min_delta, 0.1)
        self.assertAlmostEqual(cfg_custom.cps_clear_rate_z, 2.0)
        cfg_optout_noncombat = review_lost_games.args_to_config(
            parser.parse_args(
                [
                    "--checkpoint",
                    "artifacts/dummy.pt",
                    "--no-ante-stratified-noncombat",
                    "--no-noncombat-exploration-injection",
                    "--noncombat-candidates-m",
                    "6",
                ]
            )
        )
        self.assertFalse(cfg_optout_noncombat.ante_stratified_noncombat)
        self.assertFalse(cfg_optout_noncombat.noncombat_exploration_injection)
        self.assertEqual(cfg_optout_noncombat.noncombat_candidates_m, 6)


class TestV38gBalancedExtraction(unittest.TestCase):
    def test_seed_balance_dedup_and_lethal_demotion(self) -> None:
        events = [
            _event(
                1,
                i,
                "shop_decision" if i % 2 == 0 else "blind_select",
            )
            for i in range(8)
        ]
        events.extend(
            [
                _event(1, 100, "combat_panic_sell", blind=2),
                _event(1, 101, "combat_panic_sell", blind=2),
                _event(1, 102, "combat_panic_sell", blind=2),
                _event(1, 50, "boss_blunder", blind=1),
                _event(1, 60, "combat_critical", blind=1),
                _event(1, 200, "combat_panic_sell", lethal=True, blind=3),
            ]
        )
        selected, stats = _select_balanced_seed_events(
            events,
            max_per_seed=6,
            combat_frac=0.5,
        )
        # Cleaned action-agnostic extraction: no CPS dedup stage/key exists.
        self.assertNotIn("cps_dedup_skipped", stats)
        self.assertEqual(stats["after_dedup"], stats["triggers"])
        self.assertEqual(stats["cps_lethal_events"], 1)
        cats = [e["category"] for e in selected]
        # R2: no CPS priority/quota; combat categories round-robin uniformly.
        self.assertEqual(cats.count("combat_panic_sell"), 1)
        self.assertNotIn(
            "combat_panic_sell",
            [
                e["category"]
                for e in selected
                if bool(e["lethal_play_available"])
            ],
        )
        self.assertIn("boss_blunder", cats)
        self.assertIn("combat_critical", cats)
        self.assertIn("shop_decision", cats)
        self.assertEqual(len(selected), 6)
        # Noncombat slots are balanced across categories too.
        self.assertIn("blind_select", cats)

    def test_ante_stratified_noncombat_round_robin_distribution(self) -> None:
        events: list[dict[str, object]] = []
        # Early Ante-1 events dominate decision order per non-combat category.
        decision = 0
        for layer in range(5):
            for cat in ("blind_select", "pack_opening", "shop_decision"):
                events.append(_event(1, decision, cat, ante=1))
                decision += 1
        # Sparse later-ante opportunities per category/bucket.
        for idx, cat in enumerate(("shop_decision", "pack_opening", "blind_select")):
            for ante in (3, 4, 5, 6):
                events.append(_event(1, 100 + idx * 10 + ante, cat, ante=ante))
        events.extend(
            [
                _event(1, 300, "combat_panic_sell", blind=1),
                _event(1, 301, "combat_critical", blind=2),
                _event(1, 302, "boss_blunder", blind=3),
                _event(1, 303, "missed_lethal_discard", blind=4),
            ]
        )
        selected_old, _ = _select_balanced_seed_events(
            events,
            max_per_seed=8,
            combat_frac=0.5,
            ante_stratified_noncombat=False,
        )
        _old_nc = [
            e for e in selected_old
            if e["category"] in ("blind_select", "pack_opening", "shop_decision")
        ]
        self.assertEqual(sum(1 for e in _old_nc if int(e["ante"]) >= 3), 0)
        selected_new, stats = _select_balanced_seed_events(
            events,
            max_per_seed=8,
            combat_frac=0.5,
            ante_stratified_noncombat=True,
        )
        new_nc = [
            e for e in selected_new
            if e["category"] in ("blind_select", "pack_opening", "shop_decision")
        ]
        self.assertEqual(len(new_nc), 4)
        self.assertGreaterEqual(sum(1 for e in new_nc if int(e["ante"]) >= 3), 3)
        self.assertGreaterEqual(
            len({int(e["ante"]) for e in new_nc if int(e["ante"]) >= 3}), 3
        )
        cats = {str(e["category"]) for e in new_nc}
        self.assertEqual(cats, {"shop_decision", "pack_opening", "blind_select"})
        combat_selected = [
            e for e in selected_new
            if e["category"] in ("combat_panic_sell", "combat_critical", "boss_blunder", "missed_lethal_discard")
        ]
        self.assertEqual(len(combat_selected), 4)
        self.assertEqual(sum(stats["selected_noncombat_ante_buckets"].values()), 4)

    def test_global_ante_rotation_spreads_late_ante_noncombat(self) -> None:
        per_seed: dict[int, dict[str, object]] = {}
        for si in range(4):
            evs = [
                _event(si, 10, "combat_critical"),
                _event(si, 20, "shop_decision", ante=1),
                _event(si, 21, "pack_opening", ante=3),
                _event(si, 22, "blind_select", ante=5),
            ]
            per_seed[si] = {"seed_id": f"EXIT_TRAIN_{si}", "events": evs}
        selected_old, _ = _select_balanced_global_events(
            per_seed,
            max_inflections=8,
            ante_stratified_noncombat=False,
        )
        old_nc = [
            e for e in selected_old
            if e["category"] in ("shop_decision", "pack_opening", "blind_select")
        ]
        self.assertEqual(sum(1 for e in old_nc if int(e["ante"]) >= 3), 0)
        selected_new, stats = _select_balanced_global_events(
            per_seed,
            max_inflections=8,
            ante_stratified_noncombat=True,
        )
        new_nc = [
            e for e in selected_new
            if e["category"] in ("shop_decision", "pack_opening", "blind_select")
        ]
        self.assertGreaterEqual(sum(1 for e in new_nc if int(e["ante"]) >= 3), 2)
        self.assertEqual(stats["seeds_with_selected"], 4)
        self.assertEqual(sum(stats["selected_noncombat_ante_buckets"].values()), len(new_nc))

    def test_global_round_robin_covers_all_seeds_and_cps_quota(self) -> None:
        per_seed: dict[int, dict[str, object]] = {}
        for si in range(10):
            evs = [
                _event(si, 5, "shop_decision", blind=1),
                _event(si, 80, "combat_panic_sell", blind=2),
                _event(si, 9, "blind_select", blind=1),
                _event(si, 95, "combat_panic_sell", lethal=True, blind=3),
            ]
            per_seed[si] = {
                "seed_id": f"EXIT_TRAIN_{si}",
                "events": evs,
            }
        with self.assertWarnsRegex(UserWarning, "Deprecated no-op CPS"):
            selected, stats = _select_balanced_global_events(
                per_seed,
                max_inflections=20,
                cps_reserved_slots=10,
            )
        self.assertEqual(stats["selected_rows"], 20)
        self.assertEqual(stats["seeds_with_selected"], 10)
        self.assertAlmostEqual(stats["covered_seed_pct"], 100.0)
        # Deprecated quota knobs are no-ops: telemetry truthfully reports 0
        # requested/selected and cps_selected equals actual selected rows.
        self.assertEqual(stats["cps_reserved_slots_requested"], 0)
        self.assertEqual(stats["cps_reserved_selected"], 0)
        self.assertEqual(
            stats["cps_selected"],
            stats["selected_by_category"].get("combat_panic_sell", 0),
        )
        self.assertEqual(
            stats["cps_lethal_selected"],
            sum(
                1
                for e in selected
                if e["category"] == "combat_panic_sell"
                and bool(e.get("lethal_play_available", False))
            ),
        )
        counts = {}
        for e in selected:
            counts[int(e["seed_index"])] = counts.get(int(e["seed_index"]), 0) + 1
        self.assertTrue(all(v == 2 for v in counts.values()))
        self.assertTrue(
            all(
                not bool(e["lethal_play_available"])
                for e in selected
                if e["category"] == "combat_panic_sell"
                and int(e["decision_index"]) == 80
            )
        )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38gSimulatorTieBreakAndAux(unittest.TestCase):
    K = 32

    def _sim_results(
        self,
        *,
        n_rollouts: int | None = None,
        orig_pwin: float | np.ndarray = 0.0,
        best_pwin: float | np.ndarray = 0.0,
        orig_ratio: float | np.ndarray = 0.50,
        best_ratio: float | np.ndarray = 0.70,
        orig_clear: int | np.ndarray = 0,
        best_clear: int | np.ndarray = 0,
    ):
        view = _cps_view()
        k = int(n_rollouts or self.K)

        def _arr(val, default=0.0):
            if isinstance(val, np.ndarray):
                return val.astype(np.float64)
            return np.full((k,), float(val), dtype=np.float64)

        def _clear(val):
            if isinstance(val, np.ndarray):
                return val.astype(np.uint8)
            out = np.zeros((k,), dtype=np.uint8)
            out[: min(k, int(val))] = 1
            return out

        class FakeBackend:
            def simulate(self, view, candidates, rollout_seed_ids, **kwargs):
                return [
                    CandidateRolloutResult(
                        action=candidates[0].action,
                        scores=_arr(orig_pwin),
                        statuses=np.ones((k,), dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[0]),
                        final_score_ratios=_arr(orig_ratio, 0.5),
                        single_blind_cleared=_clear(orig_clear),
                    ),
                    CandidateRolloutResult(
                        action=candidates[1].action,
                        scores=_arr(best_pwin),
                        statuses=np.ones((k,), dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[1]),
                        final_score_ratios=_arr(best_ratio, 0.7),
                        single_blind_cleared=_clear(best_clear),
                    ),
                ]

        return view, FakeBackend()

    def test_p0_2_review_ranking_tie_break_action_agnostic(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator

        view, backend = self._sim_results(
            orig_pwin=0.0,
            best_pwin=0.0,
            orig_ratio=0.50,
            best_ratio=0.70,
            orig_clear=0,
            best_clear=0,
        )
        cands = [
            CandidateSpec(action=view.orig_action, is_original=True),
            CandidateSpec(action=PointerAction(3, 0, 5, 0)),
        ]
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=self.K,
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        review = CounterfactualSimulator(backend, cfg).evaluate(view, cands)
        self.assertTrue(review.tie_break_applied)
        self.assertEqual(review.best_action.action_type, 3)
        # Confirmed tie-break emits the fair action-agnostic correction.
        self.assertTrue(review.accepted)
        self.assertEqual(review.reject_reason, "tie_break_accepted")
        self.assertAlmostEqual(
            float(review.candidates[1].final_score_ratio), 0.70, places=6
        )

        # Explicit opt-out keeps original p_win ordering (no tie-break).
        cfg_off = ReviewConfig(
            candidates_m=2,
            rollouts_k=self.K,
            pwin_tie_score_ratio=False,
        )
        review_off = CounterfactualSimulator(backend, cfg_off).evaluate(view, cands)
        self.assertFalse(review_off.tie_break_applied)
        self.assertEqual(review_off.best_action.action_type, 13)

        # R2 action-agnostic: non-combat shop category also gets equivalence tie-break.
        cls_shop = InflectionClassification(
            triggers=("shop_decision",),
            category="shop_decision",
            delta_step_pwin=None,
        )
        schedule = build_rollout_seed_schedule(
            public_obs_digest(view.public_obs), 2, self.K
        )
        results = [
            CandidateRolloutResult(
                action=cands[0].action,
                scores=np.zeros((self.K,), dtype=np.float64),
                statuses=np.ones((self.K,), dtype=np.uint8),
                rollout_seed_ids=tuple(schedule[0]),
                final_score_ratios=np.full((self.K,), 0.50, dtype=np.float64),
                single_blind_cleared=np.zeros((self.K,), dtype=np.uint8),
            ),
            CandidateRolloutResult(
                action=cands[1].action,
                scores=np.zeros((self.K,), dtype=np.float64),
                statuses=np.ones((self.K,), dtype=np.uint8),
                rollout_seed_ids=tuple(schedule[1]),
                final_score_ratios=np.full((self.K,), 0.70, dtype=np.float64),
                single_blind_cleared=np.zeros((self.K,), dtype=np.uint8),
            ),
        ]
        shop_review = CounterfactualSimulator(backend, cfg).finalize_results(
            view, cands, schedule, results, classification=cls_shop
        )
        self.assertTrue(shop_review.tie_break_applied)
        self.assertEqual(shop_review.best_action.action_type, 3)

    def test_p0_2_se_aware_tie_break_clear_rate_and_anti_hack(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator

        view = _cps_view()
        cands = [
            CandidateSpec(action=view.orig_action, is_original=True),
            CandidateSpec(action=PointerAction(3, 0, 5, 0)),
        ]
        k = self.K
        # Paired-equivalent primary (identical survival) + secondary gain.
        orig_scores = np.asarray([1.0] * 16 + [0.0] * 16, dtype=np.float64)
        play_scores = orig_scores.copy()
        orig_clear = np.zeros((k,), dtype=np.uint8)
        play_clear = np.ones((k,), dtype=np.uint8)

        class FakeBackend:
            def simulate(self, view, candidates, rollout_seed_ids, **kwargs):
                return [
                    CandidateRolloutResult(
                        action=candidates[0].action,
                        scores=orig_scores,
                        statuses=np.ones((k,), dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[0]),
                        final_score_ratios=np.full((k,), 0.50, dtype=np.float64),
                        single_blind_cleared=orig_clear,
                    ),
                    CandidateRolloutResult(
                        action=candidates[1].action,
                        scores=play_scores,
                        statuses=np.ones((k,), dtype=np.uint8),
                        rollout_seed_ids=tuple(rollout_seed_ids[1]),
                        final_score_ratios=np.full((k,), 0.70, dtype=np.float64),
                        single_blind_cleared=play_clear,
                    ),
                ]

        cfg_se = ReviewConfig(
            candidates_m=2,
            rollouts_k=k,
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            score_ratio_min_delta=0.02,
        )
        review_se = CounterfactualSimulator(FakeBackend(), cfg_se).evaluate(view, cands)
        self.assertTrue(review_se.tie_break_applied)
        self.assertEqual(review_se.best_action.action_type, 3)

        # clear_rate metric option uses fixed-denominator binary clear rate.
        cfg_clear = ReviewConfig(
            candidates_m=2,
            rollouts_k=k,
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            pwin_tie_metric="clear_rate",
            pwin_tie_clear_rate_min_delta=0.0625,
        )
        review_clear = CounterfactualSimulator(FakeBackend(), cfg_clear).evaluate(
            view, cands
        )
        self.assertTrue(review_clear.tie_break_applied)
        self.assertEqual(review_clear.best_action.action_type, 3)

        # Anti-hack: dollars/score-ratio ↑ but survival ↓ beyond delta_tie is rejected.
        view_hack, hack_backend = self._sim_results(
            orig_pwin=0.80,
            best_pwin=0.50,
            orig_ratio=0.40,
            best_ratio=0.95,
        )
        review_hack = CounterfactualSimulator(hack_backend, cfg_se).evaluate(
            view_hack, cands
        )
        self.assertFalse(review_hack.tie_break_applied)
        self.assertFalse(review_hack.accepted)
        self.assertEqual(review_hack.best_action.action_type, 13)

    def test_p1_1_aux_rescue_neutralized_action_agnostic(self) -> None:
        from balatro_fsd.review.postgame_review import CounterfactualSimulator

        view, backend = self._sim_results(
            orig_pwin=0.0,
            best_pwin=0.0,
            orig_ratio=0.60,
            best_ratio=0.85,
            orig_clear=0,
            best_clear=8,
        )
        cands = [
            CandidateSpec(action=view.orig_action, is_original=True),
            CandidateSpec(action=PointerAction(3, 0, 5, 0)),
        ]
        cfg = ReviewConfig(
            candidates_m=2,
            rollouts_k=self.K,
            cps_single_blind_aux=True,
            cps_clear_rate_min_delta=0.0625,
            cps_clear_rate_z=1.645,
        )
        review = CounterfactualSimulator(backend, cfg).evaluate(view, cands)
        # B1 aux clear-rate rescue removed; only action-agnostic tie-break may act.
        self.assertFalse(review.aux_accepted)
        self.assertTrue(review.accepted)
        self.assertTrue(review.tie_break_applied)
        self.assertEqual(review.best_action.action_type, 3)

        view2, backend2 = self._sim_results(
            orig_pwin=0.0,
            best_pwin=0.0,
            orig_ratio=0.60,
            best_ratio=0.61,
            orig_clear=32,
            best_clear=32,
        )
        review2 = CounterfactualSimulator(backend2, cfg).evaluate(view2, cands)
        self.assertFalse(review2.aux_accepted)
        self.assertFalse(review2.accepted)
        self.assertFalse(review2.tie_break_applied)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38gGiseTieBreakAndDataset(unittest.TestCase):
    def _gise_batch(self, *, category: str, ratios, pwin, se=None, clear_rates=None):
        cand_at = torch.tensor([[13, 3]], dtype=torch.long)
        at_mask = torch.zeros((1, 17), dtype=torch.bool)
        at_mask[0, [3, 4, 13]] = True
        batch = {
            "candidate_action_types": cand_at,
            "action_type_mask": at_mask,
            "candidate_valid_mask": torch.tensor([[True, True]], dtype=torch.bool),
            "candidate_count": torch.tensor([2], dtype=torch.long),
            "candidate_prior_logp": torch.tensor(
                [[-0.6931472, -0.6931472]], dtype=torch.float32
            ),
            "candidate_mean_pwin": torch.tensor([pwin], dtype=torch.float32),
            "candidate_final_score_ratio": torch.tensor(
                [ratios], dtype=torch.float32
            ),
            "categories": [category],
        }
        if se is not None:
            batch["candidate_se_pwin"] = torch.tensor([se], dtype=torch.float32)
        if clear_rates is not None:
            batch["candidate_clear_rate"] = torch.tensor(
                [clear_rates], dtype=torch.float32
            )
        return batch

    def test_gise_soft_target_combat_tie_only(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        batch = self._gise_batch(
            category="combat_panic_sell", ratios=[0.50, 0.70], pwin=[0.0, 0.0]
        )
        pi_off, _log_off, q_off, _v = compute_gise_soft_target(
            batch, device=torch.device("cpu")
        )
        self.assertAlmostEqual(float(q_off[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(pi_off[0, 0]), 0.5, places=5)
        pi_on, _log_on, q_on, _v_on = compute_gise_soft_target(
            batch,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        self.assertGreater(float(pi_on[0, 1]), float(pi_on[0, 0]))
        self.assertAlmostEqual(float(q_on[0, 0]), 0.50, places=5)
        self.assertAlmostEqual(float(q_on[0, 1]), 0.70, places=5)

        # R2 action-agnostic: non-combat shop rows also get equivalence tie-break.
        shop_batch = self._gise_batch(
            category="shop_decision", ratios=[0.50, 0.90], pwin=[0.0, 0.0]
        )
        pi_shop, _l, q_shop, _v = compute_gise_soft_target(
            shop_batch,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_shop[0, 0]), 0.50, places=5)
        self.assertAlmostEqual(float(q_shop[0, 1]), 0.90, places=5)
        self.assertGreater(float(pi_shop[0, 1]), float(pi_shop[0, 0]))

        # Non-tie p_win keeps legacy p_win ranking exactly.
        non_tie = self._gise_batch(
            category="combat_panic_sell", ratios=[0.50, 0.90], pwin=[0.20, 0.0]
        )
        pi_nt, _l, q_nt, _v = compute_gise_soft_target(
            non_tie,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_nt[0, 0]), 0.20, places=5)
        self.assertGreater(float(pi_nt[0, 0]), float(pi_nt[0, 1]))

        # Ratio gain below min_delta -> no tie-break.
        small_gain = self._gise_batch(
            category="combat_panic_sell", ratios=[0.50, 0.51], pwin=[0.0, 0.0]
        )
        pi_sg, _l, q_sg, _v = compute_gise_soft_target(
            small_gain,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_sg[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(pi_sg[0, 0]), 0.5, places=5)

    def test_gise_se_aware_pwin_tie_and_clear_rate_metric(self) -> None:
        from balatro_fsd.training.exit_distill import (
            _missed_lethal_noise_mask,
            compute_gise_soft_target,
            is_missed_lethal_hard_anchor,
        )

        # Hard-anchor H2 filter helper (offline target data quality only).
        self.assertTrue(is_missed_lethal_hard_anchor("missed_lethal_discard", 3))
        self.assertFalse(is_missed_lethal_hard_anchor("missed_lethal_discard", 4))
        self.assertFalse(is_missed_lethal_hard_anchor("missed_lethal_discard", 13))
        self.assertTrue(is_missed_lethal_hard_anchor("combat_critical", 4))
        noise = _missed_lethal_noise_mask(
            torch.tensor([3, 4, 13, 4], dtype=torch.long),
            [
                "missed_lethal_discard",
                "missed_lethal_discard",
                "missed_lethal_discard",
                "combat_panic_sell",
            ],
            bsz=4,
            device=torch.device("cpu"),
        )
        self.assertIsNotNone(noise)
        assert noise is not None
        self.assertEqual(noise.tolist(), [False, True, True, False])
        allowed = _missed_lethal_noise_mask(
            torch.tensor([3, 3], dtype=torch.long),
            ["missed_lethal_discard", "missed_lethal_discard"],
            bsz=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(allowed.tolist(), [False, False])
        self.assertIsNone(
            _missed_lethal_noise_mask(
                torch.tensor([4, 13], dtype=torch.long),
                ["combat_panic_sell", "shop_decision"],
                bsz=2,
                device=torch.device("cpu"),
            )
        )

        # spread 0.005 <= combined_se 0.02828: SE-aware tie-break applies.
        batch_se = self._gise_batch(
            category="missed_lethal_discard",
            ratios=[0.50, 0.70],
            pwin=[0.200, 0.205],
            se=[0.02, 0.02],
            clear_rates=[0.25, 0.50],
        )
        pi_old, _l, q_old, _v = compute_gise_soft_target(
            batch_se,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=0.0,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_old[0, 0]), 0.200, places=5)
        self.assertAlmostEqual(float(q_old[0, 1]), 0.205, places=5)
        pi_se, _l2, q_se, _v2 = compute_gise_soft_target(
            batch_se,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_se[0, 0]), 0.50, places=5)
        self.assertAlmostEqual(float(q_se[0, 1]), 0.70, places=5)
        self.assertGreater(float(pi_se[0, 1]), float(pi_se[0, 0]))
        self.assertGreater(float(pi_se[0, 1]), float(pi_old[0, 1]))

        # Conservative: meaningful p_win difference 0.20 > 1*combined_se 0.028
        # must not be overwritten.
        batch_wide = self._gise_batch(
            category="missed_lethal_discard",
            ratios=[0.50, 0.90],
            pwin=[0.20, 0.40],
            se=[0.02, 0.02],
        )
        _pi_w, _lw, q_wide, _vw = compute_gise_soft_target(
            batch_wide,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            score_ratio_min_delta=0.02,
        )
        self.assertAlmostEqual(float(q_wide[0, 0]), 0.20, places=5)
        self.assertAlmostEqual(float(q_wide[0, 1]), 0.40, places=5)

        # clear_rate tie-break metric option.
        pi_clear, _lc, q_clear, _vc = compute_gise_soft_target(
            batch_se,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            pwin_tie_metric="clear_rate",
            pwin_tie_clear_rate_min_delta=0.0625,
        )
        self.assertAlmostEqual(float(q_clear[0, 0]), 0.25, places=5)
        self.assertAlmostEqual(float(q_clear[0, 1]), 0.50, places=5)
        self.assertGreater(float(pi_clear[0, 1]), float(pi_clear[0, 0]))
        # Below clear-rate min_delta -> no tie-break.
        batch_small_clear = self._gise_batch(
            category="missed_lethal_discard",
            ratios=[0.50, 0.90],
            pwin=[0.200, 0.205],
            se=[0.02, 0.02],
            clear_rates=[0.25, 0.26],
        )
        _ps, _ls, q_small_clear, _vs = compute_gise_soft_target(
            batch_small_clear,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            pwin_tie_se_mult=1.0,
            pwin_tie_metric="clear_rate",
            pwin_tie_clear_rate_min_delta=0.0625,
        )
        self.assertAlmostEqual(float(q_small_clear[0, 0]), 0.200, places=5)
        self.assertAlmostEqual(float(q_small_clear[0, 1]), 0.205, places=5)

    def test_gise_score_ratio_tie_tau_default_exact_and_sharpening(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        batch = self._gise_batch(
            category="combat_panic_sell", ratios=[0.50, 0.70], pwin=[0.0, 0.0]
        )
        base = compute_gise_soft_target(
            batch,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
        )
        # Default None must be bit-identical to the legacy gise_tau path.
        default_none = compute_gise_soft_target(
            batch,
            device=torch.device("cpu"),
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
            score_ratio_tie_tau=None,
        )
        for a, b in zip(base, default_none, strict=True):
            self.assertTrue(torch.equal(a, b))
        explicit_same = compute_gise_soft_target(
            batch,
            device=torch.device("cpu"),
            gise_tau=0.15,
            pwin_tie_score_ratio=True,
            pwin_tie_eps=1.0e-4,
            score_ratio_min_delta=0.02,
            score_ratio_tie_tau=0.15,
        )
        self.assertTrue(torch.allclose(base[0], explicit_same[0], atol=1e-6))

        # Lower tie tau sharpens the ratio target onto the non-sell candidate.
        probs_by_tau = {}
        for tau in (0.15, 0.05, 0.03):
            pi, log_pi, q, _v = compute_gise_soft_target(
                batch,
                device=torch.device("cpu"),
                gise_tau=0.15,
                pwin_tie_score_ratio=True,
                pwin_tie_eps=1.0e-4,
                score_ratio_min_delta=0.02,
                score_ratio_tie_tau=tau,
            )
            probs_by_tau[tau] = float(pi[0, 1])
            self.assertAlmostEqual(float(q[0, 1]), 0.70, places=5)
            self.assertTrue(torch.isfinite(log_pi).all())
        self.assertGreater(probs_by_tau[0.05], probs_by_tau[0.15])
        self.assertGreater(probs_by_tau[0.03], probs_by_tau[0.05])

        # Invalid tau values are rejected.
        for bad_tau in (0.0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compute_gise_soft_target(
                    batch,
                    device=torch.device("cpu"),
                    pwin_tie_score_ratio=True,
                    score_ratio_tie_tau=bad_tau,
                )

    def test_gise_tiebreak_backward_suppresses_sell_and_boosts_play(self) -> None:
        from balatro_fsd.training.exit_distill import (
            ExitDistillationDataset,
            compute_exit_ce_loss_and_acc,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            from tests.unit.test_v38c_components import _tiny_checkpoint

            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            obs = _public_obs_combat()
            orig = PointerAction(13, 0, 0, 0)
            play = PointerAction(3, 0, 5, 0)
            seeds = tuple(
                f"FRESH_RNG_{i}" for i in range(5)
            )
            cand_orig = CandidateStat(
                action=orig,
                mean_pwin=0.0,
                se_pwin=0.0,
                n_rollouts=5,
                n_cleared=0,
                n_lost=5,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=seeds,
                policy_logp=-0.6931472,
                is_original=True,
                valid=True,
                scores=(0.0,) * 5,
                final_score_ratio=0.50,
                clear_rate=0.0,
            )
            cand_play = CandidateStat(
                action=play,
                mean_pwin=0.0,
                se_pwin=0.0,
                n_rollouts=5,
                n_cleared=0,
                n_lost=5,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=seeds,
                policy_logp=-0.6931472,
                is_original=False,
                valid=True,
                scores=(0.0,) * 5,
                final_score_ratio=0.75,
                clear_rate=0.4,
            )
            review = InflectionReview(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=5,
                phase="selecting_hand",
                category="combat_panic_sell",
                triggers=("combat_sell_joker",),
                orig_action=orig,
                best_action=orig,
                candidates=(cand_orig, cand_play),
                best_index=0,
                delta_pwin=0.0,
                orig_mean_pwin=0.0,
                orig_se_pwin=0.0,
                best_mean_pwin=0.0,
                best_se_pwin=0.0,
                combined_se=0.0,
                z_score=0.0,
                accepted=False,
                reject_reason="non_positive_delta",
                meta={},
                public_obs=obs,
            )
            path = tmp / "tie.jsonl"
            write_exit_dataset(
                [review],
                path,
                save_all_candidates=True,
                include_progress_metrics=True,
            )
            ds = ExitDistillationDataset(path)
            self.assertIsNotNone(ds.candidate_final_score_ratio)
            self.assertIsNotNone(ds.candidate_clear_rate)
            from balatro_fsd.training.token_online import load_token_checkpoint

            model, _cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                ckpt, device="cpu", dropout=0.0, use_p_win_head=True
            )
            model.train()
            batch = ds.sample_batch(
                1,
                device=torch.device("cpu"),
                rng=np.random.default_rng(0),
                model=model,
            )
            captured: dict[str, object] = {}

            def _hook(_module, _inp, out):
                if isinstance(out, dict) and "policy_logits" in out:
                    logits = out["policy_logits"]
                    if logits.requires_grad:
                        logits.retain_grad()
                        captured["logits"] = logits

            handle = model.register_forward_hook(_hook)
            try:
                loss, acc = compute_exit_ce_loss_and_acc(
                    model,
                    batch,
                    device=torch.device("cpu"),
                    loss_mode="gise_soft_kl",
                    gise_tau=0.15,
                    gise_hard_anchor_coef=0.0,
                    pwin_tie_score_ratio=True,
                    pwin_tie_eps=1.0e-4,
                    score_ratio_min_delta=0.02,
                )
                self.assertTrue(bool(torch.isfinite(loss)))
                model.zero_grad(set_to_none=True)
                loss.backward()
            finally:
                handle.remove()
            self.assertIn("logits", captured)
            logits = captured["logits"]
            assert torch.is_tensor(logits) and logits.grad is not None
            grad = logits.grad.detach().float()
            # KL grad wrt logits ~= pi_theta - pi_imp: descent suppresses SellJoker
            # (positive grad on 13) and boosts non-sell PlayHand (negative grad on 3).
            self.assertGreater(float(grad[0, 13].item()), 0.0)
            self.assertLess(float(grad[0, 3].item()), 0.0)
            self.assertTrue(bool(torch.isfinite(acc)))

    def test_progress_dataset_fields_and_audit_compat(self) -> None:
        from balatro_fsd.review.exit_dataset_audit import audit_exit_dataset

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            obs = _public_obs_combat()
            orig = PointerAction(13, 0, 0, 0)
            play = PointerAction(3, 0, 5, 0)
            cand_orig = CandidateStat(
                action=orig,
                mean_pwin=0.0,
                se_pwin=0.0,
                n_rollouts=4,
                n_cleared=0,
                n_lost=4,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=("FRESH_0",) * 4,
                policy_logp=-0.5,
                is_original=True,
                valid=True,
                scores=(0.0,) * 4,
                final_score_ratio=0.5,
                clear_rate=0.0,
            )
            cand_play = CandidateStat(
                action=play,
                mean_pwin=0.0,
                se_pwin=0.0,
                n_rollouts=4,
                n_cleared=0,
                n_lost=4,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=("FRESH_1",) * 4,
                policy_logp=-0.6,
                is_original=False,
                valid=True,
                scores=(0.0,) * 4,
                final_score_ratio=0.7,
                clear_rate=0.25,
            )
            review = InflectionReview(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=5,
                phase="selecting_hand",
                category="combat_panic_sell",
                triggers=("combat_sell_joker",),
                orig_action=orig,
                best_action=play,
                candidates=(cand_orig, cand_play),
                best_index=1,
                delta_pwin=0.0,
                orig_mean_pwin=0.0,
                orig_se_pwin=0.0,
                best_mean_pwin=0.0,
                best_se_pwin=0.0,
                combined_se=0.0,
                z_score=0.0,
                accepted=False,
                reject_reason="non_positive_delta",
                meta={},
                public_obs=obs,
                tie_break_applied=True,
            )
            path = tmp / "progress.jsonl"
            write_exit_dataset(
                [review],
                path,
                save_all_candidates=True,
                include_progress_metrics=True,
                include_aux_fields=True,
            )
            loaded = load_exit_dataset(path)
            arrays = loaded["arrays"]
            self.assertIn("candidate_final_score_ratio", arrays)
            self.assertIn("candidate_clear_rate", arrays)
            self.assertIn("aux_accepted", arrays)
            np.testing.assert_allclose(
                arrays["candidate_final_score_ratio"][0], [0.5, 0.7]
            )
            np.testing.assert_allclose(
                arrays["candidate_clear_rate"][0], [0.0, 0.25]
            )
            rec = loaded["records"][0]
            self.assertAlmostEqual(rec["candidates"][0]["final_score_ratio"], 0.5)
            self.assertAlmostEqual(rec["candidates"][1]["clear_rate"], 0.25)
            self.assertIn("aux_accepted", rec)
            audit = audit_exit_dataset(path)
            self.assertNotEqual(audit["status"], "FAIL", audit)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV38gLegacyOptOutDeterministic(unittest.TestCase):
    def test_explicit_legacy_opt_out_is_deterministic(self) -> None:
        from tests.unit.test_closed_loop_pool import _make_checkpoint

        def _canon(obj) -> str:
            return json.dumps(
                obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_checkpoint(tmp / "tiny.pt")
            cfg = ReviewConfig(
                seeds_start=0,
                num_seeds=4,
                stake=8,
                max_inflections=6,
                max_inflections_per_seed=4,
                candidates_m=3,
                rollouts_k=4,
                device="cpu",
                max_steps=160,
                horizon_play_actions=1,
                horizon_steps=4,
                n_slots=4,
                n_threads=2,
                torch_threads=1,
                rollout_engine="pool",
                replay_slots=4,
                pool_slots=8,
                rayon_threads=2,
                save_all_candidates=True,
                pwin_tie_score_ratio=False,
                eb_shrinkage=False,
            )
            from balatro_fsd.review.postgame_review import run_postgame_review

            report = run_postgame_review(
                config=cfg,
                checkpoint=ckpt,
                out_dataset=tmp / "e.jsonl",
                out_report=tmp / "r.json",
            )
            ds = load_exit_dataset(tmp / "e.jsonl")
            arr_hashes = {}
            for key, value in sorted(ds["arrays"].items()):
                if key == "schema":
                    continue
                arr = np.asarray(value)
                arr_hashes[key] = (
                    hashlib.sha256(arr.tobytes()).hexdigest()
                    + "|"
                    + str(arr.dtype)
                    + "|"
                    + str(arr.shape)
                )
            report_sha = hashlib.sha256(_canon(report).encode()).hexdigest()
            records_sha = hashlib.sha256(
                _canon(ds["records"]).encode()
            ).hexdigest()
            arrays_sha = hashlib.sha256(
                _canon(arr_hashes).encode()
            ).hexdigest()
            # v39b H3: physics_summary slots 50..63 are populated by native;
            # golden hashes below are regenerated on merged R2+H3 code with
            # explicit legacy opt-out so report/decision behavior stays fixed.
            # F1 (WT-F1-FIX): gating round-card extraction by visible face-up
            # joker refreshes snapshot-derived records/arrays hashes; report hash
            # is unchanged.
            # VSR replay parity: PhysicsPlanKey now includes ante/round/aux_hash so
            # cached probe plans cannot leak across public states; records/arrays
            # hashes are refreshed (report summary hash unchanged).
            # Physics parity fixes after the previous golden refresh (edition
            # double-count / lucky-retrigger / copier parity, truncated tail
            # evaluation) refresh all three deterministic hashes; behavior stays
            # fixed under the explicit legacy opt-out.
            self.assertEqual(
                report_sha,
                "db09b15673b53a928f7a980f095a0b4d532732132dbc9b5fefc3382f4f536289",
            )
            self.assertEqual(
                records_sha,
                "e2621ce526e3fed21d4a8e875f377bac466ce3432e80ff5553332372bf0fc387",
            )
            self.assertEqual(
                arrays_sha,
                "ae60d25c01699e68640cb9753ddd8af1b29c5db3eadf5d8bec2ec8fa1a17aada",
            )
            self.assertFalse(report["config"]["pwin_tie_score_ratio"])
            self.assertNotIn("balanced_extraction", report)
            self.assertNotIn("candidate_final_score_ratio", ds["arrays"])
            self.assertIn("paired_gate", report)
            self.assertEqual(report["paired_gate"]["gate_mode"], "split_half")
            self.assertEqual(report["config"]["rollouts_k"], 4)


if __name__ == "__main__":
    unittest.main()
