"""WT-G CPU-only tests: action-agnostic combat SellJoker ExIt reachability,
low-win fair tie-break, non-combat SellJoker structural exclusion, and weights.
"""

from __future__ import annotations

import inspect
import unittest
import warnings

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]

from balatro_fsd.review import postgame_review as pr

HAS_NUMPY = np is not None


def _global_obs(
    *,
    phase_idx: int = 1,
    hands_left: int = 4,
    dollars: int = 10,
    is_boss: bool = False,
    boss_key: str | None = None,
):
    from balatro_fsd.training.vocab import BOSS_BLIND_KEYS

    g = np.zeros((211,), dtype=np.float32)
    g[phase_idx] = 1.0
    g[6] = 0.375  # ante 3
    g[8] = 1.0  # stake 8
    g[9] = float(dollars) / 25.0
    g[10] = float(hands_left) / 6.0
    g[11] = 1.0
    if is_boss:
        g[78] = 1.0
    if boss_key is not None:
        g[50 + BOSS_BLIND_KEYS.index(boss_key)] = 1.0
    return g


def _combat_obs(*, boss_key: str | None = None, is_boss: bool = False):
    ent = np.zeros((17,), dtype=np.uint64)
    ent[13] = (1 << 0)  # legal SellJoker entity slot 0
    ent[3] = 0
    ent[4] = 0
    play_masks = np.zeros((256,), dtype=np.uint16)
    play_masks[0] = 5
    play_masks[1] = 3
    play_feats = np.zeros((256, 10), dtype=np.float32)
    play_feats[0, 0] = 0.9
    play_feats[1, 0] = 0.5
    return pr.make_public_obs(
        global_obs=_global_obs(
            phase_idx=1,
            hands_left=3,
            is_boss=is_boss,
            boss_key=boss_key,
        ),
        group_obs=np.zeros((825,), dtype=np.float32),
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.zeros((64,), dtype=np.float32),
        action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
        entity_mask=ent,
        play_masks=play_masks,
        play_feats=play_feats,
        play_counts=2,
        disc_masks=np.zeros((256,), dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=0,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


def _view(
    *,
    obs=None,
    orig_action=None,
    pwin: float = 0.02,
    prev_pwin: float | None = 0.05,
):
    return pr.DecisionView(
        seed_id="EXIT_TRAIN_0",
        stake=8,
        decision_index=4,
        phase_idx=1,
        phase="selecting_hand",
        orig_action=orig_action or pr.PointerAction(13, 0, 0, 0),
        p_win_prob=float(pwin),
        prev_p_win_prob=prev_pwin,
        public_obs=obs or _combat_obs(),
    )


class _FakeBackend:
    def __init__(self, orig_scores, alt_scores, *, orig_clear=None, alt_clear=None,
                 orig_ratio=None, alt_ratio=None):
        self.orig_scores = np.asarray(orig_scores, dtype=np.float64)
        self.alt_scores = np.asarray(alt_scores, dtype=np.float64)
        self.orig_clear = orig_clear
        self.alt_clear = alt_clear
        self.orig_ratio = orig_ratio
        self.alt_ratio = alt_ratio

    def simulate(self, view, candidates, rollout_seed_ids, **kwargs):
        k = len(self.orig_scores)
        out = []
        for ci, cand in enumerate(candidates):
            scores = self.orig_scores if ci == 0 else self.alt_scores
            clear = self.orig_clear if ci == 0 else self.alt_clear
            ratio = self.orig_ratio if ci == 0 else self.alt_ratio
            out.append(
                pr.CandidateRolloutResult(
                    action=cand.action,
                    scores=scores,
                    statuses=np.ones((k,), dtype=np.uint8),
                    rollout_seed_ids=tuple(rollout_seed_ids[ci]),
                    single_blind_cleared=(
                        np.asarray(clear, dtype=np.uint8)
                        if clear is not None
                        else None
                    ),
                    final_score_ratios=(
                        np.asarray(ratio, dtype=np.float64)
                        if ratio is not None
                        else None
                    ),
                )
            )
        return out


def _review_for_weights(seed: str, *, accepted: bool, delta: float, se: float):
    orig = pr.PointerAction(13, 0, 0, 0)
    best = pr.PointerAction(3, 0, 5, 0)
    return pr.InflectionReview(
        seed_id=seed,
        stake=8,
        decision_index=1,
        phase="selecting_hand",
        category="combat_panic_sell",
        triggers=("low_win_combat",),
        orig_action=orig,
        best_action=best,
        candidates=(),
        best_index=1 if accepted else 0,
        delta_pwin=float(delta),
        orig_mean_pwin=0.1,
        orig_se_pwin=se,
        best_mean_pwin=0.1 + float(delta),
        best_se_pwin=se,
        combined_se=float(se),
        z_score=0.0,
        accepted=accepted,
        reject_reason="accepted" if accepted else "below_min_delta",
        meta={},
    )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestWtGCombatSellReachability(unittest.TestCase):
    def test_low_win_combat_sell_reachable_and_action_agnostic(self) -> None:
        obs = _combat_obs()
        self.assertTrue(pr.has_legal_sell_joker(obs))
        cls_sell = pr.classify_inflection(
            _view(obs=obs, orig_action=pr.PointerAction(13, 0, 0, 0), pwin=0.03)
        )
        cls_play = pr.classify_inflection(
            _view(obs=obs, orig_action=pr.PointerAction(3, 0, 5, 0), pwin=0.03)
        )
        self.assertIsNotNone(cls_sell)
        self.assertIsNotNone(cls_play)
        assert cls_sell is not None and cls_play is not None
        self.assertEqual(cls_sell.triggers, ("low_win_combat",))
        self.assertEqual(cls_sell.triggers, cls_play.triggers)
        self.assertEqual(cls_sell.category, pr.CATEGORY_COMBAT_PANIC_SELL)
        # Action-agnostic category: same public state yields same label.
        self.assertEqual(cls_sell.category, cls_play.category)

        # High-p_win non-critical combat is not forced by orig SellJoker.
        calm = pr.classify_inflection(
            _view(
                obs=pr.make_public_obs(
                    global_obs=_global_obs(phase_idx=1, hands_left=4),
                    action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
                    entity_mask=np.asarray(
                        [0] * 13 + [1] + [0] * 3, dtype=np.uint64
                    ),
                    play_counts=0,
                ),
                orig_action=pr.PointerAction(13, 0, 0, 0),
                pwin=0.50,
                prev_pwin=0.50,
            )
        )
        self.assertIsNone(calm)

    def test_verdant_leaf_boss_fairness_and_original_retained(self) -> None:
        obs = _combat_obs(boss_key="bl_final_leaf", is_boss=True)
        view = _view(
            obs=obs,
            orig_action=pr.PointerAction(13, 0, 0, 0),
            pwin=0.02,
        )
        cls = pr.classify_inflection(view)
        self.assertIsNotNone(cls)
        assert cls is not None
        self.assertEqual(cls.category, pr.CATEGORY_BOSS_BLUNDER)
        cands = [
            pr.CandidateSpec(action=view.orig_action, is_original=True),
            pr.CandidateSpec(action=pr.PointerAction(3, 0, 5, 0)),
        ]
        backend = _FakeBackend(
            np.full(32, 0.20),
            np.full(32, 0.05),
        )
        cfg = pr.ReviewConfig(candidates_m=2, rollouts_k=32)
        review = pr.CounterfactualSimulator(backend, cfg).evaluate(
            view, cands, classification=cls
        )
        self.assertFalse(review.accepted)
        self.assertEqual(review.best_action, view.orig_action)
        self.assertEqual(review.category, pr.CATEGORY_BOSS_BLUNDER)

        # Non-Verdant SellJoker with no superior alternative is retained too.
        view2 = _view(pwin=0.02)
        review2 = pr.CounterfactualSimulator(backend, cfg).evaluate(view2, cands)
        self.assertFalse(review2.accepted)
        self.assertEqual(review2.best_action, view2.orig_action)

    def test_candidate_reachability_includes_play_alternative(self) -> None:
        obs = _combat_obs()
        orig = pr.PointerAction(13, 0, 0, 0)
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[13] = 5.0
        lp_type[3] = -2.0
        lp_type[4] = -3.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[13, 0] = 5.0
        lp_ent[13, 1] = 4.0
        play_logits = np.full((256,), -10.0, dtype=np.float64)
        play_logits[0] = 1.0
        play_logits[1] = 0.5
        decoded = {
            "logits": lp_type.reshape(1, -1),
            "entity_logits": lp_ent.reshape(1, 17, 49),
            "play_logits": play_logits.reshape(1, -1),
            "disc_logits": np.full((1, 256), -10.0, dtype=np.float64),
        }
        cfg = pr.ReviewConfig(candidates_m=2)
        cands = pr._build_review_candidates_for_row(
            obs,
            orig,
            decoded,
            0,
            phase_idx=1,
            phase="selecting_hand",
            cfg=cfg,
            category=pr.CATEGORY_COMBAT_PANIC_SELL,
        )
        tuples = [c.action.as_tuple() for c in cands]
        self.assertEqual(tuples[0], (13, 0, 0, 0))
        self.assertTrue(any(c.action.action_type == 3 for c in cands))
        # Original SellJoker is retained; no action-type ban/mask/penalty.
        self.assertTrue(any(c.is_original for c in cands))
        self.assertLessEqual(len(cands), 2)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestWtGLowWinTieBreak(unittest.TestCase):
    def test_combat_sell_alternative_accepted_when_superior(self) -> None:
        view = _view(pwin=0.02)
        cands = [
            pr.CandidateSpec(action=view.orig_action, is_original=True),
            pr.CandidateSpec(action=pr.PointerAction(3, 0, 5, 0)),
        ]
        backend = _FakeBackend(
            np.full(32, 0.05),
            np.full(32, 0.15),
        )
        cfg = pr.ReviewConfig(candidates_m=2, rollouts_k=32)
        review = pr.CounterfactualSimulator(backend, cfg).evaluate(view, cands)
        self.assertTrue(review.accepted)
        self.assertEqual(review.best_action.action_type, 3)
        self.assertEqual(review.category, pr.CATEGORY_COMBAT_PANIC_SELL)

    def test_low_win_score_ratio_and_clear_rate_fair_tie_break(self) -> None:
        view = _view(pwin=0.0, prev_pwin=0.0)
        cands = [
            pr.CandidateSpec(action=view.orig_action, is_original=True),
            pr.CandidateSpec(action=pr.PointerAction(3, 0, 5, 0)),
        ]
        # score_ratio tie-break (primary p_win exactly equivalent).
        backend_ratio = _FakeBackend(
            np.zeros(32),
            np.zeros(32),
            orig_ratio=np.full(32, 0.40),
            alt_ratio=np.full(32, 0.60),
            orig_clear=np.zeros(32),
            alt_clear=np.zeros(32),
        )
        cfg = pr.ReviewConfig(candidates_m=2, rollouts_k=32)
        review = pr.CounterfactualSimulator(backend_ratio, cfg).evaluate(
            view, cands
        )
        self.assertTrue(review.tie_break_applied)
        self.assertTrue(review.accepted)
        self.assertEqual(review.reject_reason, "tie_break_accepted")
        self.assertEqual(review.best_action.action_type, 3)
        self.assertEqual(review.paired_gate["tie_break"]["metric"], "score_ratio")

        # Configured score_ratio absent -> low-win clear_rate fair fallback.
        backend_clear = _FakeBackend(
            np.zeros(32),
            np.zeros(32),
            orig_ratio=np.full(32, 0.40),
            alt_ratio=np.full(32, 0.40),
            orig_clear=np.zeros(32),
            alt_clear=np.ones(32),
        )
        review_clear = pr.CounterfactualSimulator(backend_clear, cfg).evaluate(
            view, cands
        )
        self.assertTrue(review_clear.tie_break_applied)
        self.assertTrue(review_clear.accepted)
        self.assertEqual(review_clear.best_action.action_type, 3)
        tie = review_clear.paired_gate["tie_break"]
        self.assertEqual(tie["metric"], "clear_rate")
        self.assertEqual(tie.get("fallback_from_metric"), "score_ratio")
        self.assertTrue(tie.get("low_win_fair_fallback"))

    def test_low_win_primary_threshold_scaled_but_split_half_preserved(self) -> None:
        # orig pwin ~0.08: relative threshold 0.25*0.08 = 0.02; delta 0.03
        # accepted with fold-B LCB > 0 (no fixed 0.05 absolute cliff).
        orig = np.full(32, 0.08)
        alt = np.full(32, 0.11)
        scores = np.vstack([orig, alt])
        g = pr.paired_rollout_gate(
            scores, orig_index=0, public_digest="wtg_low_win_primary"
        )
        self.assertTrue(g["accepted_primary"])
        self.assertEqual(g["selected_index"], 1)
        self.assertEqual(len(g["fold_a_indices"]), 16)
        self.assertEqual(len(g["fold_b_indices"]), 16)

        # Split-half fairness: fold A selects the candidate (higher fold-A
        # delta), fold B confirms; a fold-B winner that loses fold A is not
        # selected/confirmed (no fold-B cherry-picking).
        digest = "wtg_split_half_fair"
        fold_a, fold_b = pr.split_world_folds(digest, 32)
        orig2 = np.full(32, 0.08)
        cand1 = orig2.copy()
        cand1[fold_a] += 0.03
        cand1[fold_b] -= 0.02
        cand2 = orig2.copy()
        cand2[fold_b] += 0.04
        g2 = pr.paired_rollout_gate(
            np.vstack([orig2, cand1, cand2]),
            orig_index=0,
            public_digest=digest,
        )
        self.assertFalse(g2["accepted_primary"])
        self.assertEqual(g2["selected_index"], 1)
        self.assertIn(g2["reason"], ("below_min_delta", "lcb_non_positive"))


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestWtGWeightsNoncombatGateInvariants(unittest.TestCase):
    def test_weights_restored_above_collapse_for_accepted_rows(self) -> None:
        reviews = [
            _review_for_weights(f"EXIT_TRAIN_{i}", accepted=True, delta=0.10, se=0.02)
            for i in range(20)
        ]
        reviews.extend(
            _review_for_weights(
                f"EXIT_TRAIN_{20 + i}", accepted=False, delta=0.0, se=0.0
            )
            for i in range(220)
        )
        out, summary = pr.assign_review_eb_and_row_weights(
            reviews,
            folds=5,
            min_rows_mom=200,
            tau0=0.05,
            seed_weight_cap=2.0,
        )
        accepted = [r for r in out if r.accepted]
        rejected = [r for r in out if not r.accepted]
        self.assertTrue(all(r.row_weight <= 1.0 + 1e-9 for r in out))
        for rev in accepted:
            wc = rev.weight_components
            self.assertIsNotNone(wc)
            assert wc is not None
            self.assertEqual(wc["w_gate"], 1.0)
            self.assertEqual(wc["w_eb"], 1.0)
            prod = (
                wc["w_kind"]
                * wc["w_gate"]
                * wc["w_eb"]
                * wc["w_seed"]
                * wc["w_source"]
                * wc["w_positive_cap"]
            )
            self.assertAlmostEqual(rev.row_weight, prod, places=9)
        mean_acc = sum(r.row_weight for r in accepted) / len(accepted)
        mean_rej = sum(r.row_weight for r in rejected) / len(rejected)
        self.assertGreater(mean_acc, 0.5)
        self.assertGreater(mean_acc, 2.0 * mean_rej)
        self.assertGreater(
            sum(r.row_weight for r in accepted) / summary["total_row_weight"],
            0.20,
        )

    def test_noncombat_never_induces_sell_joker(self) -> None:
        self.assertNotIn(13, pr.NONCOMBAT_EXPLORATION_ACTION_TYPES["shop_skip"])
        ent = np.zeros((17,), dtype=np.uint64)
        ent[13] = 1 << 0
        ent[5] = 1 << 0
        ent[8] = 1 << 0
        obs = pr.make_public_obs(
            global_obs=_global_obs(phase_idx=3, dollars=10),
            action_type_mask=(1 << 5) | (1 << 8) | (1 << 10) | (1 << 13),
            entity_mask=ent,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[13] = 20.0  # policy strongly prefers SellJoker
        lp_type[10] = 1.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[13, 0] = 20.0
        lp_ent[5, 0] = 1.0
        lp_ent[8, 0] = 1.0
        orig = pr.PointerAction(10, 0, 0, 0)  # non-sell original
        cands = pr.build_policy_candidates(
            orig_action=orig,
            lp_type=lp_type,
            lp_ent=lp_ent,
            play_logits=np.full((256,), -10.0, dtype=np.float64),
            play_masks=np.zeros((256,), dtype=np.uint16),
            play_count=0,
            disc_logits=np.full((256,), -10.0, dtype=np.float64),
            disc_masks=np.zeros((256,), dtype=np.uint16),
            disc_count=0,
            action_type_mask=int(obs.action_type_mask),
            entity_mask=ent,
            candidates_m=4,
            noncombat_category="shop_skip",
            noncombat_candidates_m=8,
            noncombat_exploration_injection=True,
            public_obs=obs,
        )
        self.assertEqual(cands[0].action, orig)
        self.assertTrue(cands[0].is_original)
        for cand in cands[1:]:
            self.assertIn(
                cand.action.action_type,
                pr.NONCOMBAT_EXPLORATION_ACTION_TYPES["shop_skip"],
            )
            self.assertNotIn(cand.action.action_type, (13, 14))


    def test_balanced_extraction_no_dead_cps_quota_or_misleading_telemetry(self) -> None:
        # Passing deprecated quota/dedup knobs must not change action-agnostic RR
        # selection or silently claim a reserved quota.
        events = []
        decision = 0
        for cat, n in (
            ("combat_panic_sell", 3),
            ("combat_critical", 2),
            ("boss_blunder", 2),
            ("shop_decision", 2),
            ("blind_select", 2),
        ):
            for i in range(n):
                events.append(
                    {
                        "seed_id": "EXIT_TRAIN_0",
                        "seed_index": 0,
                        "decision_index": decision,
                        "category": cat,
                        "lethal_play_available": (cat == "combat_panic_sell" and i == 2),
                        "ante": 1,
                        "round": 0,
                        "is_boss": False,
                        "boss_key": None,
                    }
                )
                decision += 1
        # Default/zero deprecated knobs are silent; ReviewConfig defaults are 0.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cfg_default = pr.ReviewConfig()
            cfg_zero = pr.ReviewConfig(
                cps_max_per_blind=0, cps_reserved_slots=0
            )
            sel_default, stats_default = pr._select_balanced_seed_events(
                events, max_per_seed=6, combat_frac=0.5
            )
            sel_zero, stats_zero = pr._select_balanced_seed_events(
                events,
                max_per_seed=6,
                combat_frac=0.5,
                cps_max_per_blind=0,
            )
        self.assertEqual(caught, [])
        self.assertEqual(cfg_default.cps_max_per_blind, 0)
        self.assertEqual(cfg_default.cps_reserved_slots, 0)
        self.assertEqual(cfg_zero.cps_max_per_blind, 0)
        self.assertEqual(sel_default, sel_zero)
        self.assertEqual(stats_default, stats_zero)

        # Nonzero deprecated values emit exactly one warning per construction/call.
        with warnings.catch_warnings(record=True) as caught_cfg:
            warnings.simplefilter("always")
            cfg_warn = pr.ReviewConfig(
                cps_max_per_blind=2, cps_reserved_slots=10
            )
        self.assertEqual(len(caught_cfg), 1)
        self.assertTrue(issubclass(caught_cfg[0].category, UserWarning))
        self.assertIn("Deprecated no-op CPS", str(caught_cfg[0].message))
        self.assertEqual(cfg_warn.cps_max_per_blind, 2)
        self.assertEqual(cfg_warn.cps_reserved_slots, 10)

        with warnings.catch_warnings(record=True) as caught_a:
            warnings.simplefilter("always")
            sel_a, stats_a = pr._select_balanced_seed_events(
                events,
                max_per_seed=6,
                combat_frac=0.5,
                cps_max_per_blind=1,
            )
        self.assertEqual(len(caught_a), 1)
        self.assertIn("cps_max_per_blind=1", str(caught_a[0].message))
        with warnings.catch_warnings(record=True) as caught_b:
            warnings.simplefilter("always")
            sel_b, stats_b = pr._select_balanced_seed_events(
                events,
                max_per_seed=6,
                combat_frac=0.5,
                cps_max_per_blind=999,
            )
        self.assertEqual(len(caught_b), 1)
        self.assertIn("cps_max_per_blind=999", str(caught_b[0].message))
        self.assertEqual(sel_a, sel_b)
        self.assertEqual(stats_a, stats_b)
        self.assertEqual(stats_a, stats_default)
        self.assertNotIn("cps_dedup_skipped", stats_a)
        self.assertEqual(stats_a["after_dedup"], stats_a["triggers"])
        self.assertEqual(stats_a["cps_lethal_events"], 1)

        per_seed = {
            si: {
                "seed_id": f"EXIT_TRAIN_{si}",
                "events": [
                    dict(events[0], seed_index=si, seed_id=f"EXIT_TRAIN_{si}", decision_index=10),
                    dict(events[1], seed_index=si, seed_id=f"EXIT_TRAIN_{si}", decision_index=20),
                    dict(events[3], seed_index=si, seed_id=f"EXIT_TRAIN_{si}", decision_index=30),
                ],
            }
            for si in range(6)
        }
        with warnings.catch_warnings(record=True) as caught_g0:
            warnings.simplefilter("always")
            selected_0, stats_0 = pr._select_balanced_global_events(
                per_seed, max_inflections=12, cps_reserved_slots=0
            )
        self.assertEqual(caught_g0, [])
        with warnings.catch_warnings(record=True) as caught_g10:
            warnings.simplefilter("always")
            selected_10, stats_10 = pr._select_balanced_global_events(
                per_seed, max_inflections=12, cps_reserved_slots=10
            )
        self.assertEqual(len(caught_g10), 1)
        self.assertIn("cps_reserved_slots=10", str(caught_g10[0].message))
        self.assertEqual(selected_0, selected_10)
        for stats in (stats_0, stats_10):
            self.assertEqual(stats["cps_reserved_slots_requested"], 0)
            self.assertEqual(stats["cps_reserved_selected"], 0)
            self.assertEqual(
                stats["cps_selected"],
                stats["selected_by_category"].get("combat_panic_sell", 0),
            )
        # No dead quota/dedup machinery or stale field in source.
        global_src = inspect.getsource(pr._select_balanced_global_events)
        seed_src = inspect.getsource(pr._select_balanced_seed_events)
        self.assertNotIn("_take_round_robin_cps", global_src)
        self.assertNotIn("cps_crisis", global_src)
        self.assertNotIn("cps_lethal =", global_src)
        self.assertNotIn("cps_lethal:", global_src)
        self.assertNotIn("cps_dedup_skipped", seed_src)

    def test_classification_label_comment_consistency(self) -> None:
        # Low-win combat SellJoker with lethal PlayHand available remains
        # combat_panic_sell; the legacy missed_lethal_discard label is only for
        # original Discard + public lethal play, with no gate/action exclusion.
        ent = np.zeros((17,), dtype=np.uint64)
        ent[13] = 1 << 0
        play_masks = np.zeros((256,), dtype=np.uint16)
        play_masks[0] = 5
        play_feats = np.zeros((256, 10), dtype=np.float32)
        play_feats[0, 2] = 1.0  # public lethal play available
        obs = pr.make_public_obs(
            global_obs=_global_obs(phase_idx=1, hands_left=3),
            action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
            entity_mask=ent,
            play_masks=play_masks,
            play_feats=play_feats,
            play_counts=1,
            macro_action_mask=np.ones((36,), dtype=np.uint8),
        )
        cls_sell = pr.classify_inflection(
            _view(obs=obs, orig_action=pr.PointerAction(13, 0, 0, 0), pwin=0.02)
        )
        self.assertIsNotNone(cls_sell)
        assert cls_sell is not None
        self.assertEqual(cls_sell.category, pr.CATEGORY_COMBAT_PANIC_SELL)
        cls_disc = pr.classify_inflection(
            _view(obs=obs, orig_action=pr.PointerAction(4, 0, 3, 0), pwin=0.02)
        )
        self.assertIsNotNone(cls_disc)
        assert cls_disc is not None
        self.assertEqual(cls_disc.category, pr.CATEGORY_MISSED_LETHAL_DISCARD)

    def test_autopsy_paired_gate_primary_excludes_tie_break(self) -> None:
        primary = _review_for_weights(
            "EXIT_TRAIN_0", accepted=True, delta=0.20, se=0.02
        )
        primary.reject_reason = "accepted"
        primary.paired_gate = {"fallback_used": False}
        tie = _review_for_weights(
            "EXIT_TRAIN_1", accepted=True, delta=0.0, se=0.0
        )
        tie.tie_break_applied = True
        tie.reject_reason = "tie_break_accepted"
        tie.paired_gate = {"fallback_used": False}
        report = pr.build_autopsy_report(
            config=pr.ReviewConfig(balanced_extraction=False, rollout_engine="pool"),
            outcomes=[{"seed": "EXIT_TRAIN_0", "won": False, "ante": 5}],
            reviews=[primary, tie],
            checkpoint_name="dummy.pt",
            obs_version="v9_all_deck",
        )
        gate = report["paired_gate"]
        self.assertEqual(gate["accepted_primary"], 1)
        self.assertEqual(gate["accepted_holm_fallback"], 0)
        self.assertEqual(gate["tie_break_applied"], 1)
        # Primary + fallback + tie-break = all accepted non-positive rows (no double count).
        self.assertEqual(
            gate["accepted_primary"] + gate["accepted_holm_fallback"] + gate["tie_break_applied"],
            2,
        )

    def test_action_agnostic_gate_unchanged_and_split_half_16_16(self) -> None:
        sig = inspect.signature(pr.paired_rollout_gate)
        self.assertNotIn("category", sig.parameters)
        self.assertNotIn("orig_action_type", sig.parameters)
        scores = np.vstack([np.full(32, 0.4), np.full(32, 0.6)])
        g1 = pr.paired_rollout_gate(
            scores, orig_index=0, public_digest="wtg_gate_invariance"
        )
        g2 = pr.paired_rollout_gate(
            scores, orig_index=0, public_digest="wtg_gate_invariance"
        )
        self.assertEqual(len(g1["fold_a_indices"]), 16)
        self.assertEqual(len(g1["fold_b_indices"]), 16)
        for key in ("accepted_primary", "reason", "selected_index", "delta_best", "lcb_best"):
            self.assertEqual(g1[key], g2[key])
        self.assertTrue(g1["accepted_primary"])


if __name__ == "__main__":
    unittest.main()
