"""Focused CPU-only tests for the R2 action-agnostic paired CRN ExIt signal upgrade."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.review import postgame_review as pr
from balatro_fsd.review.exit_dataset_audit import (
    ExitDatasetAuditThresholds,
    audit_exit_dataset,
)

HAS_NUMPY = np is not None
HAS_TORCH = torch is not None


def _obs(
    *,
    seed_offset: float = 0.0,
    phase_idx: int = 1,
    x_feat: float = 0.0,
    s_feat: float = 0.0,
    dollars: float = 10.0,
    action_mask: int | None = None,
):
    g = np.zeros((211,), dtype=np.float32)
    g[phase_idx] = 1.0
    g[6] = 0.375  # ante 3
    g[8] = 1.0
    g[9] = float(dollars) / 25.0
    g[10] = 1.0 / 6.0
    g = (g + float(seed_offset)).astype(np.float32)
    group = np.zeros((825,), dtype=np.float32)
    # jokers group starts after hand (16 slots * 8 dims = 128)
    j_start = 16 * 8
    if x_feat or s_feat:
        group[j_start + 2] = float(x_feat)
        group[j_start + 3] = 1.0 if s_feat else 0.0
        group[j_start + 4] = float(s_feat)
    if action_mask is None:
        action_mask = (1 << 3) | (1 << 4) | (1 << 13)
    return pr.make_public_obs(
        global_obs=g,
        group_obs=group,
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.zeros((64,), dtype=np.float32),
        action_type_mask=action_mask,
        entity_mask=np.asarray(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint64
        ),
        play_masks=np.asarray([5] + [0] * 255, dtype=np.uint16),
        play_feats=np.zeros((256, 10), dtype=np.float32),
        play_counts=1,
        disc_masks=np.asarray([3] + [0] * 255, dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=1,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


def _view(obs=None):
    obs = obs or _obs()
    return pr.DecisionView(
        seed_id="EXIT_TRAIN_0",
        stake=8,
        decision_index=3,
        phase_idx=1,
        phase="selecting_hand",
        orig_action=pr.PointerAction(13, 0, 0, 0),
        p_win_prob=0.4,
        prev_p_win_prob=0.5,
        public_obs=obs,
    )


def _cands(view):
    return [
        pr.CandidateSpec(action=view.orig_action, is_original=True, policy_logp=-0.6),
        pr.CandidateSpec(action=pr.PointerAction(3, 0, 5, 0), policy_logp=-0.5),
    ]


def _fixed_results(
    candidates,
    schedule,
    *,
    orig,
    alt,
    K=None,
    statuses=None,
    guard_orig=False,
    guard_alt=False,
    ratios_orig=None,
    ratios_alt=None,
    clears_orig=None,
    clears_alt=None,
):
    K = int(K or len(schedule[0]))
    o = np.asarray(orig, dtype=np.float64).reshape(-1)
    a = np.asarray(alt, dtype=np.float64).reshape(-1)
    st = np.ones((K,), dtype=np.uint8) if statuses is None else statuses
    out = []
    for ci, cand in enumerate(candidates):
        scores = o if ci == 0 else a
        flags = np.full((K,), bool(guard_orig if ci == 0 else guard_alt), dtype=bool)
        out.append(
            pr.CandidateRolloutResult(
                action=cand.action,
                scores=scores,
                statuses=st,
                rollout_seed_ids=tuple(schedule[ci]),
                final_score_ratios=np.asarray(
                    ratios_orig if ci == 0 else ratios_alt, dtype=np.float64
                )
                if (ratios_orig is not None or ratios_alt is not None)
                else None,
                single_blind_cleared=np.asarray(
                    clears_orig if ci == 0 else clears_alt, dtype=np.uint8
                )
                if (clears_orig is not None or clears_alt is not None)
                else None,
                init_guard_override=flags,
                guard_override_count=int(np.sum(flags)),
            )
        )
    return out


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestR2PairedStatsAndGate(unittest.TestCase):
    def test_student_t_and_paired_stats_lcb_zero_variance(self) -> None:
        self.assertAlmostEqual(pr.student_t_ppf(0.95, 15), 1.75305, places=4)
        self.assertAlmostEqual(pr.student_t_ppf(0.975, 7), 2.36462, places=4)
        z = pr.paired_delta_stats(np.full(32, 0.7), np.full(32, 0.4))
        self.assertAlmostEqual(z.mean, 0.3, places=9)
        self.assertTrue(z.zero_variance)
        self.assertEqual(z.se, 0.0)
        self.assertTrue(z.zero_variance_accept)
        self.assertLess(z.exact_sign_pvalue, 1e-6)
        zero = pr.paired_delta_stats(np.full(32, 0.5), np.full(32, 0.5))
        self.assertFalse(zero.zero_variance_accept)
        rng = np.random.default_rng(4)
        alt = np.clip(0.6 + rng.normal(0, 0.05, 32), 0, 1)
        orig = np.clip(0.4 + rng.normal(0, 0.05, 32), 0, 1)
        st = pr.paired_delta_stats(alt, orig)
        d = alt - orig
        se = float(np.std(d, ddof=1) / math.sqrt(32))
        self.assertAlmostEqual(st.mean, float(np.mean(d)), places=9)
        self.assertAlmostEqual(st.se, se, places=9)
        self.assertAlmostEqual(st.lcb, st.mean - st.t_crit * se, places=9)
        self.assertLess(st.lcb, st.mean)
        self.assertTrue(0.0 <= st.p_value <= 1.0)
        # NaN/Inf/out-of-range pairs are excluded; invalid frac is tracked.
        bad = alt.copy()
        bad[0] = np.nan
        bad[1] = np.inf
        bad[2] = 1.5
        bad_orig = orig.copy()
        bad_orig[3] = -0.1
        st_bad = pr.paired_delta_stats(bad, bad_orig)
        self.assertEqual(st_bad.n_pairs, 28)
        self.assertAlmostEqual(st_bad.invalid_pair_frac, 4 / 32)
        # Small-K zero-variance requires >=4 non-zero pairs.
        small = pr.paired_delta_stats(np.full(2, 0.8), np.full(2, 0.2), min_nonzero_pairs=4)
        self.assertFalse(small.zero_variance_accept)
        # Valid-mask (guard override / status) excludes worlds.
        mask = np.ones((32,), dtype=bool)
        mask[:2] = False
        st_mask = pr.paired_delta_stats(alt, orig, valid_alt=mask, valid_orig=mask)
        self.assertEqual(st_mask.n_pairs, 30)
        self.assertFalse(hasattr(pr, "ZERO_SE_Z_SENTINEL"))

    def test_split_half_accept_and_small_k_and_multiple_testing(self) -> None:
        K = 32
        orig = np.full(K, 0.4)
        alt = np.clip(0.55 + np.linspace(-0.02, 0.02, K), 0, 1)
        scores = np.vstack([orig, alt])
        g = pr.paired_rollout_gate(scores, orig_index=0, public_digest="digest_accept")
        self.assertTrue(g["accepted_primary"])
        self.assertEqual(g["selected_index"], 1)
        self.assertEqual(g["reason"], "accepted_split_half")
        self.assertEqual(len(g["fold_a_indices"]), 16)
        self.assertEqual(len(g["fold_b_indices"]), 16)
        # Action/category label invariance: gate uses scores/digest only.
        g_again = pr.paired_rollout_gate(scores, orig_index=0, public_digest="digest_accept")
        self.assertEqual(g["selected_index"], g_again["selected_index"])
        self.assertEqual(g["reason"], g_again["reason"])
        # Small K (< min_pairs_fold/total) rejects split-half but strong paired
        # effect passes full-K Holm when total pairs meets configured threshold.
        small_scores = np.vstack([np.full(8, 0.3), np.full(8, 0.6)])
        g_small = pr.paired_rollout_gate(small_scores, orig_index=0, public_digest="digest_small")
        self.assertFalse(g_small["accepted_primary"])
        self.assertEqual(g_small["reason"], "insufficient_pairs")
        g_holm = pr.paired_rollout_gate(
            small_scores,
            orig_index=0,
            public_digest="digest_small",
            gate_mode="full_k_holm",
            min_pairs_fold=4,
            min_pairs_total=8,
        )
        self.assertTrue(g_holm["accepted_primary"])
        self.assertEqual(g_holm["reason"], "accepted_holm_full_k")
        # Invalid-pair fraction > 5% rejects (NaN/Inf/out-of-range).
        bad = scores.copy()
        bad[1, :4] = np.nan
        g_bad = pr.paired_rollout_gate(bad, orig_index=0, public_digest="digest_accept")
        self.assertFalse(g_bad["accepted_primary"])
        # Zero-variance exact sign accepts only positive delta with >=4 nonzero.
        zv = np.vstack([np.full(32, 0.2), np.full(32, 0.5)])
        g_zv = pr.paired_rollout_gate(zv, orig_index=0, public_digest="digest_zv")
        self.assertTrue(g_zv["accepted_primary"])
        zneg = np.vstack([np.full(32, 0.5), np.full(32, 0.2)])
        g_zneg = pr.paired_rollout_gate(zneg, orig_index=0, public_digest="digest_zv")
        self.assertFalse(g_zneg["accepted_primary"])

    def test_split_half_monte_carlo_fpr_power_and_bias(self) -> None:
        K = 32
        M = 4
        rng = np.random.default_rng(20261228)
        fpr_split = 0
        fpr_holm = 0
        selected_b_means: list[float] = []
        power_hits = 0
        trials = 300
        for t in range(trials):
            mat = np.clip(0.5 + rng.normal(0, 0.12, (M, K)), 0.0, 1.0)
            digest = f"mc_null_{t}"
            g = pr.paired_rollout_gate(mat, orig_index=0, public_digest=digest)
            if g["accepted_primary"]:
                fpr_split += 1
            sel = g.get("selected_index")
            if sel is not None:
                sb = g["selected_fold_b_stats"]
                if sb is not None and math.isfinite(float(sb.get("mean", float("nan")))):
                    selected_b_means.append(float(sb["mean"]))
            gh = pr.paired_rollout_gate(
                mat,
                orig_index=0,
                public_digest=digest,
                gate_mode="full_k_holm",
            )
            if gh["accepted_primary"]:
                fpr_holm += 1
            # True treatment: paired world noise + delta 0.18.
            base = np.clip(0.5 + rng.normal(0, 0.08, K), 0.05, 0.95)
            alt = np.clip(base + 0.18 + rng.normal(0, 0.01, K), 0, 1)
            tmat = np.vstack([base, alt])
            gt = pr.paired_rollout_gate(tmat, orig_index=0, public_digest=f"mc_alt_{t}")
            if gt["accepted_primary"]:
                power_hits += 1
        self.assertLessEqual(fpr_split / trials, 0.09, f"split FPR={fpr_split}/{trials}")
        self.assertLessEqual(fpr_holm / trials, 0.09, f"holm FPR={fpr_holm}/{trials}")
        self.assertGreaterEqual(power_hits / trials, 0.95)
        # Selection on fold A is independent of fold B -> unbiased confirmation mean.
        mean_b = float(np.mean(selected_b_means)) if selected_b_means else 0.0
        self.assertLess(abs(mean_b), 0.05)

    def test_holm_bh_and_tie_break_anti_hack(self) -> None:
        self.assertEqual(
            [round(x, 6) for x in pr.holm_bonferroni_adjust([0.01, 0.04, 0.03])],
            [0.03, 0.06, 0.06],
        )
        self.assertEqual(
            [round(x, 6) for x in pr.benjamini_hochberg_qvalues([0.01, 0.04, 0.03])],
            [0.03, 0.04, 0.04],
        )
        K = 32
        # Tie-break action-agnostic: primary equivalent, score ratio +0.20.
        orig = np.full(K, 0.40)
        alt = orig.copy()
        scores = np.vstack([orig, alt])
        sec = np.vstack([np.full(K, 0.50), np.full(K, 0.70)])
        g = pr.paired_rollout_gate(
            scores,
            orig_index=0,
            public_digest="tie_ok",
            secondary_scores=sec,
        )
        self.assertFalse(g["accepted_primary"])
        self.assertTrue(g["tie_break"]["applied"])
        self.assertEqual(g["tie_break"]["candidate_index"], 1)
        # Anti-hack: SellJoker score ratio ↑ but survival ↓ beyond delta_tie -> reject.
        hack_scores = np.vstack([np.full(K, 0.80), np.full(K, 0.50)])
        hack_sec = np.vstack([np.full(K, 0.40), np.full(K, 0.95)])
        gh = pr.paired_rollout_gate(
            hack_scores,
            orig_index=0,
            public_digest="tie_hack",
            secondary_scores=hack_sec,
        )
        self.assertFalse(gh["tie_break"]["applied"])
        self.assertFalse(gh["accepted_primary"])
        # Equivalence margin must be tighter than secondary dominance margin.
        self.assertLess(0.02, 0.10)

    def test_guard_override_rejection_and_fixed_denominator(self) -> None:
        K = 32
        scores = np.vstack([np.full(K, 0.4), np.full(K, 0.7)])
        g = pr.paired_rollout_gate(
            scores,
            orig_index=0,
            public_digest="guard_orig",
            candidate_guard_override=[True, False],
        )
        self.assertFalse(g["accepted_primary"])
        self.assertEqual(g["reason"], "orig_guard_override")
        g2 = pr.paired_rollout_gate(
            scores,
            orig_index=0,
            public_digest="guard_alt",
            candidate_guard_override=[False, True],
        )
        self.assertFalse(g2["accepted_primary"])
        self.assertFalse(g2["candidates"][1]["eligible"])

    def test_simulator_guard_override_and_positive_repeat(self) -> None:
        view = _view()
        cands = _cands(view)
        schedule = pr.build_paired_rollout_seed_schedule(
            pr.public_obs_digest(view.public_obs), 2, 32
        )
        results = _fixed_results(
            cands,
            schedule,
            orig=np.full(32, 0.2),
            alt=np.full(32, 0.7),
            guard_orig=True,
        )
        cfg = pr.ReviewConfig(candidates_m=2, rollouts_k=32)
        sim = pr.CounterfactualSimulator(FakeBackend([]), cfg)
        cls = pr.InflectionClassification(
            triggers=("critical_combat",),
            category="combat_critical",
            delta_step_pwin=None,
        )
        rev = sim.finalize_results(view, cands, schedule, results, classification=cls)
        self.assertFalse(rev.accepted)
        self.assertEqual(rev.reject_reason, "orig_guard_override")
        self.assertEqual(rev.guard_overrides["orig_guard_override"], 1)
        self.assertEqual(rev.guard_overrides["evaluated_worlds"], 64)
        # Aggregate fallback (no per-world mask, nonzero count) conservatively rejects.
        results_agg = _fixed_results(cands, schedule, orig=np.full(32, 0.2), alt=np.full(32, 0.7))
        results_agg[0].init_guard_override = None
        results_agg[0].guard_override_count = 1
        rev_agg = sim.finalize_results(view, cands, schedule, results_agg, classification=cls)
        self.assertFalse(rev_agg.accepted)
        self.assertEqual(rev_agg.reject_reason, "guard_override_aggregate_fallback")
        # Positive gate: always collects repeat K_rep=16 worlds and intersects.
        pos_cls = pr.InflectionClassification(
            triggers=("positive_pivot", "econ"),
            category="shop_decision",
            delta_step_pwin=None,
            meta={"positive_mining": True, "stratum": "econ", "ante": 3},
        )
        K = 32 + 16
        pos_schedule = pr.build_paired_rollout_seed_schedule(
            pr.public_obs_digest(view.public_obs), 2, K
        )
        self.assertEqual(len(pos_schedule[0]), 48)
        # Corrective accepted on base+repeat.
        base_alt = np.clip(0.65 + np.linspace(-0.02, 0.02, 32), 0, 1)
        rep_alt = np.clip(0.65 + np.linspace(-0.02, 0.02, 16), 0, 1)
        pos_results = _fixed_results(
            cands,
            pos_schedule,
            orig=np.full(K, 0.40),
            alt=np.concatenate([base_alt, rep_alt]),
            K=K,
        )
        pos_rev = sim.finalize_results(
            view,
            cands,
            pos_schedule,
            pos_results,
            classification=pos_cls,
            repeat_k=16,
        )
        self.assertTrue(pos_rev.accepted)
        self.assertEqual(pos_rev.positive_kind, "corrective")
        self.assertTrue(pos_rev.positive)
        self.assertIsNotNone(pos_rev.repeat_paired_matrix)
        # Repeat confirmation failure discards the positive row.
        bad_rep = np.concatenate([base_alt, np.full(16, 0.30)])
        bad_results = _fixed_results(
            cands,
            pos_schedule,
            orig=np.full(K, 0.40),
            alt=bad_rep,
            K=K,
        )
        bad_rev = sim.finalize_results(
            view,
            cands,
            pos_schedule,
            bad_results,
            classification=pos_cls,
            repeat_k=16,
        )
        self.assertFalse(bad_rev.accepted)
        self.assertEqual(bad_rev.reject_reason, "positive_repeat_confirmation_failed")
        # Non-inferiority confirmed original (all alternatives within +0.02 margin).
        rng = np.random.default_rng(9)
        orig = np.clip(0.5 + rng.normal(0, 0.02, K), 0, 1)
        alt_equal = np.clip(orig + rng.normal(0, 0.003, K), 0, 1)
        ni_results = _fixed_results(cands, pos_schedule, orig=orig, alt=alt_equal, K=K)
        ni_rev = sim.finalize_results(
            view,
            cands,
            pos_schedule,
            ni_results,
            classification=pos_cls,
            repeat_k=16,
        )
        self.assertTrue(ni_rev.accepted)
        self.assertEqual(ni_rev.positive_kind, "confirmed_original")
        self.assertEqual(ni_rev.best_action, cands[0].action)
        # Simulator.evaluate requests base+repeat K_total=48 for positive rows.
        backend = FakeBackend(
            [
                pr.CandidateRolloutResult(
                    action=cands[0].action,
                    scores=np.full(48, 0.4),
                    statuses=np.ones(48, dtype=np.uint8),
                    rollout_seed_ids=tuple(pos_schedule[0]),
                ),
                pr.CandidateRolloutResult(
                    action=cands[1].action,
                    scores=np.concatenate([base_alt, rep_alt]),
                    statuses=np.ones(48, dtype=np.uint8),
                    rollout_seed_ids=tuple(pos_schedule[1]),
                ),
            ]
        )
        cfg_pos = pr.ReviewConfig(candidates_m=2, rollouts_k=32, positive_repeat_k=16)
        eval_rev = pr.CounterfactualSimulator(backend, cfg_pos).evaluate(
            view, cands, classification=pos_cls
        )
        self.assertEqual(backend.last_schedule_k, 48)
        self.assertTrue(eval_rev.accepted)


class FakeBackend:
    def __init__(self, results):
        self.results = results
        self.last_schedule_k = 0

    def simulate(self, view, candidates, rollout_seed_ids, **kwargs):
        self.last_schedule_k = len(rollout_seed_ids[0])
        if self.results:
            return list(self.results)
        K = len(rollout_seed_ids[0])
        return _fixed_results(
            candidates,
            rollout_seed_ids,
            orig=np.full(K, 0.2),
            alt=np.full(K, 0.7),
            K=K,
        )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestR2EBWeightsAndPositiveMining(unittest.TestCase):
    def test_seed_grouped_oof_eb_shrinkage(self) -> None:
        rows = [
            {"seed_id": "EXIT_TRAIN_0", "delta": 0.2, "se": 0.02},
            {"seed_id": "EXIT_TRAIN_1", "delta": -0.1, "se": 0.03},
            {"seed_id": "EXIT_TRAIN_2", "delta": 0.4, "se": 0.01},
        ]
        out, summary = pr.compute_seed_oof_eb_shrinkage(rows, folds=5, min_rows_mom=200, tau0=0.05)
        self.assertEqual(summary["method"], "tau0")
        self.assertEqual(len({r["fold"] for r in out if r["seed_id"] == "EXIT_TRAIN_0"}), 1)
        for r in out:
            expected = 0.05**2 / (0.05**2 + r["se"] ** 2)
            self.assertAlmostEqual(r["lambda"], expected, places=9)
            self.assertAlmostEqual(r["tilde_delta"], r["lambda"] * r["delta"], places=9)
            self.assertTrue(0.0 <= r["lambda"] <= 1.0)
        # tau0=0 yields lambda=0 and warning flag.
        zero_out, zero_sum = pr.compute_seed_oof_eb_shrinkage(rows, min_rows_mom=200, tau0=0.0)
        self.assertTrue(zero_sum["tau_zero_warning"])
        self.assertTrue(all(r["lambda"] == 0.0 for r in zero_out))
        # N>=200 uses seed-grouped method-of-moments out-of-fold estimates.
        rng = np.random.default_rng(3)
        big = []
        for s in range(8):
            base = float(rng.normal(0, 0.15))
            for _j in range(30):
                big.append(
                    {
                        "seed_id": f"EXIT_TRAIN_{s}",
                        "delta": base + float(rng.normal(0, 0.02)),
                        "se": 0.05,
                    }
                )
        out_big, sum_big = pr.compute_seed_oof_eb_shrinkage(
            big, folds=5, min_rows_mom=200, tau0=0.05
        )
        self.assertIn("method_of_moments", sum_big["method"])
        self.assertEqual(len(out_big), 240)
        self.assertTrue(any(r["tau2"] >= 0.0 for r in out_big))
        # Same seed -> same fold (seed-grouped folds).
        for s in range(8):
            folds = {r["fold"] for r in out_big if r["seed_id"] == f"EXIT_TRAIN_{s}"}
            self.assertEqual(len(folds), 1)

    def test_row_weights_seed_cap_and_positive_weight_share(self) -> None:
        def _mk(seed, accepted, delta, se, positive=False):
            cands = (
                pr.CandidateStat(
                    action=pr.PointerAction(3, 0, 5, 0),
                    mean_pwin=0.4,
                    se_pwin=0.1,
                    n_rollouts=32,
                    n_cleared=0,
                    n_lost=32,
                    n_aborted=0,
                    n_invalid=0,
                    rollout_seed_ids=(),
                    is_original=True,
                    valid=True,
                ),
                pr.CandidateStat(
                    action=pr.PointerAction(4, 0, 3, 0),
                    mean_pwin=0.4 + delta,
                    se_pwin=0.1,
                    n_rollouts=32,
                    n_cleared=0,
                    n_lost=32,
                    n_aborted=0,
                    n_invalid=0,
                    rollout_seed_ids=(),
                    valid=True,
                ),
            )
            return pr.InflectionReview(
                seed_id=seed,
                stake=8,
                decision_index=1,
                phase="shop",
                category="shop_decision",
                triggers=("positive_pivot",),
                orig_action=cands[0].action,
                best_action=cands[0].action if accepted else cands[1].action,
                candidates=cands,
                best_index=0 if accepted else 1,
                delta_pwin=delta,
                orig_mean_pwin=0.4,
                orig_se_pwin=0.1,
                best_mean_pwin=0.4 + delta,
                best_se_pwin=0.1,
                combined_se=0.05,
                z_score=delta / se if se > 0 else 0.0,
                accepted=accepted,
                reject_reason="accepted" if accepted else "rejected",
                meta={},
                positive=positive,
                positive_kind="confirmed_original" if positive else None,
                positive_provenance=(
                    {
                        "stratum": "econ",
                        "ante": 3,
                        "non_inferiority": {
                            "delta_ni": 0.02,
                            "max_alt_ucb": 0.0,
                        },
                        "repeat_confirmation": {"alternatives": []},
                    }
                    if positive
                    else None
                ),
            )

        reviews = [_mk("EXIT_TRAIN_0", True, 0.2, 0.02, False) for _ in range(3)]
        reviews += [_mk("EXIT_TRAIN_1", True, 0.2, 0.02, False) for _ in range(3)]
        reviews += [_mk(f"EXIT_TRAIN_{i}", True, 0.02, 0.01, True) for i in range(2, 5)]
        out, wsum = pr.assign_review_eb_and_row_weights(
            reviews,
            folds=5,
            min_rows_mom=200,
            tau0=0.05,
            seed_weight_cap=2.0,
            positive_weight_share_target=0.15,
            positive_weight_share_cap=0.25,
        )
        _active = 5
        for rev in out:
            wc = rev.weight_components
            prod = (
                wc["w_kind"]
                * wc["w_gate"]
                * wc["w_eb"]
                * wc["w_seed"]
                * wc["w_source"]
                * wc["w_positive_cap"]
            )
            self.assertAlmostEqual(rev.row_weight, prod, places=9)
        seed_mass = {}
        total = sum(r.row_weight for r in out)
        for rev in out:
            seed_mass[rev.seed_id] = seed_mass.get(rev.seed_id, 0.0) + rev.row_weight
        for sid, mass in seed_mass.items():
            self.assertLessEqual(mass, 2.0 + 1e-5, sid)
        pos = [r for r in out if r.positive]
        pos_share = sum(r.row_weight for r in pos) / total
        self.assertLessEqual(pos_share, 0.25 + 1e-9)
        self.assertAlmostEqual(pos_share, 0.15, places=3)
        self.assertTrue(all(r.row_weight <= 1.0 + 1e-9 for r in out))

    def test_public_phi_and_positive_pivot_strata_selection(self) -> None:
        obs = _obs(x_feat=0.5, s_feat=math.log1p(4.0) / 4.0, dollars=18)
        phi = pr.decode_public_joker_phi(obs)
        self.assertAlmostEqual(phi["phi_x"], 1.0, places=6)
        self.assertAlmostEqual(phi["phi_s"], 4.0, places=3)
        self.assertEqual(phi["phi_e"], 18.0)
        tags = pr.positive_pivot_tags(
            {"phi_x": 0.0, "phi_s": 0.0, "phi_e": 10.0},
            {"phi_x": math.log(1.25), "phi_s": 1.0, "phi_e": 12.0},
        )
        self.assertEqual(set(tags["tags"]), {"x_mult", "scaling", "econ"})
        self.assertEqual(tags["stratum"], "x_mult")
        # Build multi-seed multi-stratum events; per-seed cap and strata RR.
        events = []
        di = 0
        for si in range(6):
            for stratum, ante in (("x_mult", 2), ("scaling", 3), ("econ", 4), ("other", 5)):
                for _ in range(2):
                    events.append(
                        {
                            "seed_id": f"EXIT_TRAIN_{si}",
                            "seed_index": si,
                            "decision_index": di,
                            "stratum": stratum,
                            "tags": [stratum] if stratum != "other" else [],
                            "ante": ante,
                            "orig_action": pr.PointerAction(3, 0, 5, 0),
                        }
                    )
                    di += 1
        selected, stats = pr.select_positive_pivot_events(
            events, max_rows=8, per_seed_cap=2, ante_cap=0.6
        )
        self.assertEqual(len(selected), 8)
        per_seed = {}
        for ev in selected:
            per_seed[ev["seed_id"]] = per_seed.get(ev["seed_id"], 0) + 1
        self.assertTrue(all(v <= 2 for v in per_seed.values()))
        # Round-robin across strata: first layer hits all 4 strata.
        self.assertEqual(
            {ev["stratum"] for ev in selected[:4]},
            {"x_mult", "scaling", "econ", "other"},
        )
        # Ante stratum cap <=60%.
        ante_counts = {}
        for ev in selected:
            ante_counts[ev["ante"]] = ante_counts.get(ev["ante"], 0) + 1
        self.assertTrue(all(c / len(selected) <= 0.6 + 1e-9 for c in ante_counts.values()))
        # Non-EXIT_TRAIN seed rejected.
        bad_events = [dict(events[0], seed_id="GOLD_BENCH_0")]
        with self.assertRaises(ValueError):
            pr.select_positive_pivot_events(bad_events, max_rows=1)

    def test_positive_dedup_cross_gen_and_quality_gates(self) -> None:
        obs = _obs(seed_offset=0.0)
        obs_near = _obs(seed_offset=1e-7)
        obs_other = _obs(seed_offset=0.0)
        obs_other.group_obs[:] = np.linspace(0.0, 1.0, 825, dtype=np.float32)
        obs_other.play_feats[:] = np.linspace(0.0, 2.0, 2560, dtype=np.float32).reshape(256, 10)
        action = pr.PointerAction(3, 0, 5, 0)
        events = [
            {
                "seed_id": "EXIT_TRAIN_0",
                "decision_index": 1,
                "phase": "shop",
                "ante": 3,
                "public_obs": obs,
                "orig_action": action,
            },
            # exact decision dup
            {
                "seed_id": "EXIT_TRAIN_0",
                "decision_index": 1,
                "phase": "shop",
                "ante": 3,
                "public_obs": obs,
                "orig_action": action,
            },
            # same state digest different action/decision -> dropped by state digest
            {
                "seed_id": "EXIT_TRAIN_1",
                "decision_index": 2,
                "phase": "shop",
                "ante": 3,
                "public_obs": obs,
                "orig_action": pr.PointerAction(4, 0, 3, 0),
            },
            # near dup same bucket/action
            {
                "seed_id": "EXIT_TRAIN_2",
                "decision_index": 3,
                "phase": "shop",
                "ante": 3,
                "public_obs": obs_near,
                "orig_action": action,
            },
            # distinct state kept
            {
                "seed_id": "EXIT_TRAIN_3",
                "decision_index": 4,
                "phase": "shop",
                "ante": 3,
                "public_obs": obs_other,
                "orig_action": action,
            },
        ]
        kept, stats = pr.dedup_positive_events(events, near_dup_jaccard=0.85)
        self.assertEqual(len(kept), 2, stats)
        self.assertEqual(stats["dropped"]["per_seed_decision"], 1)
        self.assertGreaterEqual(stats["dropped"]["state_digest"], 1)
        # Cross-generation recent_k=2 replacement.
        rows = [
            {"decision_hash": "k", "generation": 1, "label": "old"},
            {"decision_hash": "k", "generation": 2, "label": "mid"},
            {"decision_hash": "k", "generation": 3, "label": "new"},
            {"decision_hash": "z", "generation": 1, "label": "z"},
        ]
        kept_gen, gen_stats = pr.cross_generation_replace_stale_labels(rows, recent_k=2)
        self.assertEqual(gen_stats["stale_rows_dropped"], 1)
        self.assertEqual([r["label"] for r in kept_gen], ["mid", "new", "z"])
        # Quality gates: cluster support >=3 seeds, visit>=3, confirmed seeds>=2.
        evs = []
        for si in range(3):
            for _k in range(1):
                evs.append(
                    {
                        "seed_id": f"EXIT_TRAIN_{si}",
                        "decision_index": si,
                        "stratum": "x_mult",
                        "ante": 3,
                        "orig_action": pr.PointerAction(3, 0, 5, 0),
                    }
                )

        class _R:
            def __init__(self, seed_id):
                self.seed_id = seed_id
                self.orig_action = pr.PointerAction(3, 0, 5, 0)
                self.positive_provenance = {"stratum": "x_mult", "ante": 3}

        kept_q, qstats = pr.apply_positive_quality_gates(
            evs,
            min_cluster_visit=3,
            min_distinct_seed_support=3,
            min_confirmed_seed_support=2,
            confirmed_reviews=[_R("EXIT_TRAIN_0"), _R("EXIT_TRAIN_1")],
        )
        self.assertEqual(len(kept_q), 3)
        self.assertEqual(qstats["clusters_failed"], 0)
        kept_q2, qstats2 = pr.apply_positive_quality_gates(
            evs[:2],
            min_cluster_visit=3,
            min_distinct_seed_support=3,
            min_confirmed_seed_support=2,
            confirmed_reviews=[_R("EXIT_TRAIN_0")],
        )
        self.assertEqual(kept_q2, [])
        self.assertGreaterEqual(qstats2["clusters_failed"], 1)
        # Positive non-inferiority helper: equivalent passes; clearly better alt fails.
        rng = np.random.default_rng(5)
        orig = np.clip(0.5 + rng.normal(0, 0.01, 32), 0, 1)
        alt = np.clip(orig + rng.normal(0, 0.002, 32), 0, 1)
        ni = pr.positive_non_inferiority_decision(np.vstack([orig, alt]), orig_index=0)
        self.assertTrue(ni["passed"])
        alt_better = np.clip(orig + 0.2, 0, 1)
        ni_bad = pr.positive_non_inferiority_decision(np.vstack([orig, alt_better]), orig_index=0)
        self.assertFalse(ni_bad["passed"])
        # Action-agnostic legal coverage candidates include legal SellJoker/Play etc.
        obs_cov = _obs(action_mask=(1 << 3) | (1 << 4) | (1 << 5) | (1 << 13))
        view_cov = _view(obs_cov)
        lp_type = np.full((17,), -10.0, dtype=np.float64)
        lp_type[13] = 5.0
        lp_type[3] = 4.0
        lp_type[5] = 3.0
        lp_ent = np.full((17, 49), -10.0, dtype=np.float64)
        lp_ent[13, 0] = 0.0
        lp_ent[5, 0] = 0.0
        decoded = {
            "logits": lp_type.reshape(1, -1),
            "entity_logits": lp_ent.reshape(1, 17, 49),
            "play_logits": np.zeros((1, 256), dtype=np.float64),
            "disc_logits": np.zeros((1, 256), dtype=np.float64),
        }
        cfg = pr.ReviewConfig(candidates_m=2, rollouts_k=32, positive_candidates_m=4)
        cands = pr._build_positive_candidates_for_row(
            obs_cov, view_cov.orig_action, decoded, 0, cfg=cfg
        )
        types = {int(c.action.action_type) for c in cands}
        self.assertTrue(cands[0].is_original)
        self.assertIn(13, types)
        self.assertIn(3, types)
        self.assertTrue(types.issubset({3, 4, 5, 13}))
        self.assertLessEqual(len(cands), 4)

    def test_audit_r2_gate_guard_and_positive_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # Minimal R2 audit dataset with one accepted positive row / 3 positive seeds.
            def _write(
                path: Path, *, accepted_init_guard=0, pos_rows=1, weights=None, eb_lambda=0.8
            ):
                n = max(
                    4,
                    len(weights) if weights is not None else 0,
                )
                seed_ids = [f"EXIT_TRAIN_{i}" for i in range(n)]
                phases = ["shop"] * n
                categories = ["shop_decision"] * n
                orig_at = np.full((n,), 3, dtype=np.uint8)
                best_at = np.full((n,), 3, dtype=np.uint8)
                accepted = np.zeros((n,), dtype=np.uint8)
                accepted[0] = 1
                pos = np.zeros((n,), dtype=np.uint8)
                pos[:pos_rows] = 1
                w = (
                    np.full((n,), float(eb_lambda), dtype=np.float32)
                    if weights is None
                    else np.asarray(weights, dtype=np.float32)
                )
                payload = {
                    "schema": np.asarray("v38_exit_review_dataset_v1"),
                    "n_records": np.asarray(n, dtype=np.int64),
                    "seed_ids": np.asarray(seed_ids, dtype=str),
                    "phases": np.asarray(phases, dtype=str),
                    "categories": np.asarray(categories, dtype=str),
                    "orig_action_type": orig_at,
                    "best_action_type": best_at,
                    "accepted": accepted,
                    "is_accepted": accepted,
                    "global_obs": np.zeros((n, 4), dtype=np.float32),
                    "candidate_count": np.full((n,), 1, dtype=np.int32),
                    "candidate_action_types": np.full((n, 1), 3, dtype=np.uint8),
                    "candidate_valid_mask": np.ones((n, 1), dtype=np.uint8),
                    "candidate_prior_logp": np.zeros((n, 1), dtype=np.float32),
                    "candidate_se_pwin": np.full((n, 1), 0.01, dtype=np.float32),
                    "candidate_aborted_frac": np.zeros((n, 1), dtype=np.float32),
                    "row_weight": w,
                    "w_kind": np.ones((n,), dtype=np.float32),
                    "w_gate": np.ones((n,), dtype=np.float32),
                    "w_eb": np.full((n,), eb_lambda, dtype=np.float32),
                    "w_seed": np.ones((n,), dtype=np.float32),
                    "w_source": np.ones((n,), dtype=np.float32),
                    "w_positive_cap": np.ones((n,), dtype=np.float32),
                    "eb_lambda": np.full((n,), eb_lambda, dtype=np.float32),
                    "eb_tau2": np.full((n,), 0.0025, dtype=np.float32),
                    "eb_fold": np.zeros((n,), dtype=np.int32),
                    "eb_tilde_delta": np.zeros((n,), dtype=np.float64),
                    "positive_row": pos,
                    "positive_kind": np.asarray(["confirmed_original"] * n, dtype=str),
                    "pivot_stratum": np.asarray(["econ"] * n, dtype=str),
                    "orig_init_guard_override": np.zeros((n,), dtype=np.uint8),
                    "best_init_guard_override": np.zeros((n,), dtype=np.uint8),
                    "accepted_init_guard_override": np.full(
                        (n,), accepted_init_guard, dtype=np.uint8
                    ),
                    "guard_override_total": np.zeros((n,), dtype=np.int32),
                    "guard_override_evaluated_worlds": np.full((n,), 32, dtype=np.int32),
                    "gate_best_p_holm": np.full((n,), 0.01, dtype=np.float32),
                    "gate_best_p_bh": np.full((n,), 0.01, dtype=np.float32),
                    "candidate_paired_delta_pwin": np.zeros((n, 1), dtype=np.float32),
                    "candidate_paired_se_pwin": np.full((n, 1), 0.01, dtype=np.float32),
                    "candidate_tilde_delta_pwin": np.zeros((n, 1), dtype=np.float32),
                    "candidate_eb_lambda": np.full((n, 1), eb_lambda, dtype=np.float32),
                    "candidate_init_guard_override": np.zeros((n, 1), dtype=np.uint8),
                    "candidate_fold_a_delta": np.zeros((n, 1), dtype=np.float32),
                    "candidate_fold_b_delta": np.zeros((n, 1), dtype=np.float32),
                    "candidate_lcb_fold_b": np.zeros((n, 1), dtype=np.float32),
                    "candidate_confirmed": np.ones((n, 1), dtype=np.uint8),
                    "candidate_p_holm": np.full((n, 1), 0.01, dtype=np.float32),
                }
                if weights is not None:
                    payload["w_eb"] = np.asarray(weights, dtype=np.float32) / np.maximum(
                        np.asarray(payload["w_kind"])
                        * np.asarray(payload["w_gate"])
                        * np.asarray(payload["w_seed"])
                        * np.asarray(payload["w_source"])
                        * np.asarray(payload["w_positive_cap"]),
                        1e-9,
                    )
                if accepted_init_guard:
                    payload["best_init_guard_override"] = np.full(
                        (n,), accepted_init_guard, dtype=np.uint8
                    )
                np.savez_compressed(path, **payload)
                report = {
                    "pool_metrics": {
                        "pool_guard_overrides": 0,
                        "pool_rollout_worlds": float(n * 32),
                    }
                }
                path.with_suffix(".review_report.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )
                return path

            # Thresholds relaxed for support in this tiny fixture.
            thr = ExitDatasetAuditThresholds(
                positive_min_cluster_visit=2,
                positive_min_distinct_seed_support=2,
                positive_min_confirmed_seed_support=1,
            )
            _clean = _write(tmp / "r2_clean.npz", pos_rows=1, weights=None)
            # positive row share with 1 positive / 3 rows would exceed 0.25 -> set 0 positive
            # via accepted non-positive row fixture separately.
            clean_nonpos = _write(tmp / "r2_nonpos.npz", pos_rows=0, weights=None)
            rep = audit_exit_dataset(clean_nonpos, thresholds=thr)
            self.assertNotEqual(rep["status"], "FAIL", rep)
            self.assertTrue(rep["checks"]["r2_gate"]["available"])
            # Accepted row with nonzero init_guard_override fails.
            bad_guard = _write(tmp / "r2_bad_guard.npz", accepted_init_guard=1, pos_rows=0)
            rep_bad = audit_exit_dataset(bad_guard, thresholds=thr)
            codes = [f["code"] for f in rep_bad["failures"]]
            self.assertIn("accepted_candidate_init_guard_override", codes)
            # Positive row share > cap fails when too many positives.
            pos_bad = _write(
                tmp / "r2_pos_bad.npz",
                pos_rows=3,
                weights=[1.0, 1.0, 1.0, 0.01],
            )
            rep_pos = audit_exit_dataset(pos_bad, thresholds=thr)
            self.assertIn(
                "positive_row_share_cap_exceeded",
                [f["code"] for f in rep_pos["failures"]],
            )
            # Zero tau with nonzero weight fails.
            eb_bad = _write(
                tmp / "r2_eb_bad.npz", pos_rows=0, eb_lambda=0.0, weights=[1.0, 1.0, 1.0, 1.0]
            )
            self.assertIn(
                "eb_tau_zero_nonzero_weight",
                [f["code"] for f in audit_exit_dataset(eb_bad, thresholds=thr)["failures"]],
            )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestR2GisePairedEBAndCurriculum(unittest.TestCase):
    def _batch(self, **extra):
        b = {
            "candidate_action_types": torch.tensor([[13, 3]], dtype=torch.long),
            "action_type_mask": torch.zeros((1, 17), dtype=torch.bool),
            "candidate_valid_mask": torch.tensor([[True, True]], dtype=torch.bool),
            "candidate_count": torch.tensor([2], dtype=torch.long),
            "candidate_prior_logp": torch.tensor([[-0.6931472, -0.6931472]], dtype=torch.float32),
            "candidate_mean_pwin": torch.tensor([[0.9, 0.1]], dtype=torch.float32),
            "candidate_se_pwin": torch.tensor([[0.02, 0.02]], dtype=torch.float32),
        }
        b["action_type_mask"][0, [3, 4, 13]] = True
        b.update(extra)
        return b

    def test_gise_paired_eb_center_fp32_and_row_weight(self) -> None:
        from balatro_fsd.training.exit_distill import (
            ExitDistillationDataset,
            compute_exit_ce_loss_and_acc,
            compute_gise_soft_target,
        )

        dev = torch.device("cpu")
        legacy = self._batch()
        _pi, _l, q_legacy, _v = compute_gise_soft_target(legacy, device=dev)
        self.assertAlmostEqual(float(q_legacy[0, 0]), 0.9, places=5)
        self.assertAlmostEqual(float(q_legacy[0, 1]), 0.1, places=5)
        paired = self._batch(
            candidate_tilde_delta_pwin=torch.tensor([[0.0, 0.05]], dtype=torch.float32),
            candidate_paired_delta_pwin=torch.tensor([[0.0, 0.05]], dtype=torch.float32),
            candidate_eb_lambda=torch.tensor([[1.0, 1.0]], dtype=torch.float32),
            orig_candidate_index=torch.tensor([0], dtype=torch.long),
            row_weight=torch.tensor([0.8], dtype=torch.float32),
        )
        pi_p, log_p, q_p, v_p = compute_gise_soft_target(paired, device=dev)
        self.assertEqual(pi_p.dtype, torch.float32)
        self.assertEqual(log_p.dtype, torch.float32)
        self.assertEqual(q_p.dtype, torch.float32)
        self.assertAlmostEqual(float(q_p[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(q_p[0, 1]), 0.05, places=6)
        self.assertGreater(float(pi_p[0, 1]), float(pi_p[0, 0]))
        self.assertTrue(bool(torch.isfinite(pi_p).all()))
        # Explicit opt-out returns legacy mean-pwin target.
        _pi_o, _l_o, q_o, _v_o = compute_gise_soft_target(
            paired, device=dev, gise_paired_eb_center=False
        )
        self.assertAlmostEqual(float(q_o[0, 0]), 0.9, places=5)
        # Missing arrays with explicit true raises actionable error.
        with self.assertRaises(ValueError):
            compute_gise_soft_target(legacy, device=dev, gise_paired_eb_center=True)
        # Dataset loads R2 row_weight/candidate arrays and batch carries row_weight.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            from tests.unit.test_v38c_components import _tiny_checkpoint

            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            obs = _obs()
            orig = pr.PointerAction(13, 0, 0, 0)
            play = pr.PointerAction(3, 0, 5, 0)
            from balatro_fsd.review.postgame_review import CandidateStat, InflectionReview

            c0 = CandidateStat(
                action=orig,
                mean_pwin=0.2,
                se_pwin=0.05,
                n_rollouts=4,
                n_cleared=0,
                n_lost=4,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=("FRESH_0",) * 4,
                policy_logp=-0.6,
                is_original=True,
                valid=True,
                scores=(0.2,) * 4,
            )
            c1 = CandidateStat(
                action=play,
                mean_pwin=0.5,
                se_pwin=0.05,
                n_rollouts=4,
                n_cleared=0,
                n_lost=4,
                n_aborted=0,
                n_invalid=0,
                rollout_seed_ids=("FRESH_1",) * 4,
                policy_logp=-0.5,
                is_original=False,
                valid=True,
                scores=(0.5,) * 4,
            )
            rev = InflectionReview(
                seed_id="EXIT_TRAIN_0",
                stake=8,
                decision_index=1,
                phase="selecting_hand",
                category="combat_critical",
                triggers=("critical_combat",),
                orig_action=orig,
                best_action=play,
                candidates=(c0, c1),
                best_index=1,
                delta_pwin=0.3,
                orig_mean_pwin=0.2,
                orig_se_pwin=0.05,
                best_mean_pwin=0.5,
                best_se_pwin=0.05,
                combined_se=0.05,
                z_score=6.0,
                accepted=True,
                reject_reason="accepted",
                meta={},
                public_obs=obs,
                paired_gate={
                    "gate_mode": "split_half",
                    "reason": "accepted_split_half",
                    "selected_index": 1,
                    "fallback_used": False,
                    "orig_index": 0,
                    "multiplicity": {"method": "full_k_holm"},
                    "candidates": [
                        {"candidate_index": 0, "delta_full": 0.0, "se_full": 0.0},
                        {"candidate_index": 1, "delta_full": 0.3, "se_full": 0.05},
                    ],
                },
                paired_matrix=[[0.2] * 32, [0.5] * 32],
            )
            revs, _ws = pr.assign_review_eb_and_row_weights([rev])
            path = tmp / "r2.jsonl"
            pr.write_exit_dataset(
                revs,
                path,
                save_all_candidates=True,
                include_progress_metrics=True,
                include_r2_fields=True,
            )
            ds = ExitDistillationDataset(path)
            self.assertIsNotNone(ds.row_weight)
            self.assertIsNotNone(ds.candidate_tilde_delta_pwin)
            self.assertIsNotNone(ds.candidate_paired_delta_pwin)
            from balatro_fsd.training.token_online import load_token_checkpoint

            model, *_ = load_token_checkpoint(ckpt, device="cpu", dropout=0.0, use_p_win_head=True)
            batch = ds.sample_batch(
                1, device=torch.device("cpu"), rng=np.random.default_rng(0), model=model
            )
            self.assertIn("row_weight", batch)
            self.assertIn("candidate_tilde_delta_pwin", batch)
            loss, acc = compute_exit_ce_loss_and_acc(
                model,
                batch,
                device=torch.device("cpu"),
                loss_mode="gise_soft_kl",
                gise_tau=0.15,
                gise_hard_anchor_coef=0.25,
            )
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(acc)))

    def test_positive_curriculum_and_weight_share(self) -> None:
        from balatro_fsd.training.exit_distill import (
            apply_positive_weight_share,
            compute_positive_curriculum,
        )

        gen1 = compute_positive_curriculum(1, 100)
        self.assertFalse(gen1["enabled"])
        self.assertEqual(gen1["rho"], 0.0)
        self.assertEqual(gen1["reason"], "gen1_positive_mining_off")
        warm = compute_positive_curriculum(2, 5)
        self.assertTrue(warm["enabled"])
        self.assertEqual(warm["rho"], 0.0)
        ramp = compute_positive_curriculum(2, 25)
        self.assertAlmostEqual(ramp["rho"], 0.15 * 0.5, places=9)
        full = compute_positive_curriculum(2, 40)
        self.assertAlmostEqual(full["rho"], 0.15, places=9)
        guarded = compute_positive_curriculum(2, 40, prev_sub_ent=0.79)
        self.assertAlmostEqual(guarded["rho"], 0.075, places=9)
        self.assertEqual(guarded["guard"], "halved_exit_acc_or_sub_ent")
        guarded2 = compute_positive_curriculum(2, 40, prev_exit_acc=0.96)
        self.assertAlmostEqual(guarded2["rho"], 0.075, places=9)
        w = np.asarray([1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        pos = np.asarray([True, True, False, False, False, False, False, False])
        w2, info = apply_positive_weight_share(w, pos, rho_target=0.15, cap=0.25)
        self.assertAlmostEqual(info["share_after"], 0.15, places=6)
        self.assertLessEqual(info["share_before"], 1.0)
        # Negatives are never upscaled.
        np.testing.assert_allclose(w2[~pos], w[~pos])


if __name__ == "__main__":
    unittest.main()
