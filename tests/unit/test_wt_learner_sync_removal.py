"""CPU-only equivalence tests for hidden sync removal in PPO/exit loops."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


def _simple_gise_batch(*, pwin_rows, ratios_rows, legal_rows=None):
    bsz = len(pwin_rows)
    m = len(pwin_rows[0])
    cand_at = torch.zeros((bsz, m), dtype=torch.long)
    for i in range(bsz):
        cand_at[i, :] = torch.tensor([13, 3][:m], dtype=torch.long)
    at_mask = torch.zeros((bsz, 17), dtype=torch.bool)
    at_mask[:, [3, 4, 13]] = True
    valid = torch.ones((bsz, m), dtype=torch.bool)
    if legal_rows is not None:
        valid = torch.tensor(legal_rows, dtype=torch.bool)
    batch = {
        "candidate_action_types": cand_at,
        "action_type_mask": at_mask,
        "candidate_valid_mask": valid,
        "candidate_count": torch.full((bsz,), m, dtype=torch.long),
        "candidate_prior_logp": torch.full((bsz, m), -0.6931472),
        "candidate_mean_pwin": torch.tensor(pwin_rows, dtype=torch.float32),
        "candidate_final_score_ratio": torch.tensor(
            ratios_rows, dtype=torch.float32
        ),
        "categories": ["combat_panic_sell"] * bsz,
    }
    return batch


def _legacy_gise_simple(
    batch,
    *,
    gise_tau=0.15,
    pwin_tie_score_ratio=False,
    pwin_tie_eps=1.0e-4,
    pwin_tie_se_mult=1.0,
    score_ratio_min_delta=0.02,
    score_ratio_tie_tau=None,
):
    """Pre-optimization branchy reference tail for simple (non-paired) batches."""
    device = torch.device("cpu")
    cand_at = batch["candidate_action_types"].to(device=device, dtype=torch.long)
    bsz, m = int(cand_at.shape[0]), int(cand_at.shape[1])
    at_mask = batch["action_type_mask"].to(device=device, dtype=torch.bool)
    legal = batch["candidate_valid_mask"].to(device=device, dtype=torch.bool)
    if "candidate_count" in batch:
        cnt = batch["candidate_count"].to(device=device, dtype=torch.long).reshape(-1)
        legal = legal & (
            torch.arange(m, device=device).unsqueeze(0) < cnt.unsqueeze(1)
        )
    n_types = int(at_mask.shape[-1])
    safe_at = cand_at.clamp(0, max(0, n_types - 1))
    row_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, m)
    legal = legal & at_mask[row_idx, safe_at]
    apply = None
    with torch.no_grad():
        prior = batch["candidate_prior_logp"].to(device=device, dtype=torch.float32)
        finite_legal = torch.isfinite(prior) & legal
        has_finite = finite_legal.any(dim=-1, keepdim=True)
        row_min_prior = torch.where(
            finite_legal, prior, torch.full_like(prior, float("inf"))
        ).amin(dim=-1, keepdim=True)
        fallback_prior = torch.where(
            has_finite, row_min_prior, torch.zeros_like(row_min_prior)
        )
        prior = torch.where(torch.isfinite(prior), prior, fallback_prior)
        log_prior = F.log_softmax(prior.masked_fill(~legal, -1.0e9), dim=-1)
        pi_prior = torch.exp(log_prior) * legal.float()
        pi_prior = pi_prior / pi_prior.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        q_vals = batch["candidate_mean_pwin"].to(device=device, dtype=torch.float32)
        q_vals = torch.where(torch.isfinite(q_vals), q_vals, torch.zeros_like(q_vals))
        q_eff = q_vals
        if bool(pwin_tie_score_ratio):
            tie_vals = batch["candidate_final_score_ratio"].to(
                device=device, dtype=torch.float32
            )
            tie_vals = torch.where(
                torch.isfinite(tie_vals), tie_vals, torch.zeros_like(tie_vals)
            )
            neg_inf = torch.full_like(q_vals, -1.0e30)
            pos_inf = torch.full_like(q_vals, 1.0e30)
            masked_q_max = torch.where(legal, q_vals, neg_inf)
            masked_q_min = torch.where(legal, q_vals, pos_inf)
            q_max = masked_q_max.max(dim=1).values
            q_min = masked_q_min.min(dim=1).values
            has_legal = legal.any(dim=1)
            combined_se = torch.zeros((bsz,), dtype=torch.float32, device=device)
            tie_threshold = torch.maximum(
                torch.full_like(combined_se, float(pwin_tie_eps)),
                float(pwin_tie_se_mult) * combined_se,
            )
            pwin_tie = has_legal & ((q_max - q_min) <= tie_threshold)
            first_legal = legal.long().argmax(dim=1, keepdim=True)
            orig_cols = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            orig_idx = torch.where(
                legal[:, :1], orig_cols, first_legal
            ).squeeze(1)
            orig_tie = tie_vals.gather(1, orig_idx.unsqueeze(1)).squeeze(1)
            best_tie = torch.where(legal, tie_vals, neg_inf).max(dim=1).values
            tie_gain = best_tie - orig_tie
            apply_mask = pwin_tie & has_legal & (tie_gain >= score_ratio_min_delta)
            apply = apply_mask
            if bool(apply_mask.any().item()):
                tie_masked = torch.where(legal, tie_vals, q_vals)
                q_eff = torch.where(apply_mask.unsqueeze(1), tie_masked, q_vals)
        v_mix = (pi_prior * q_eff).sum(dim=-1, keepdim=True)
        if (
            apply is not None
            and score_ratio_tie_tau is not None
            and bool(apply.any().item())
        ):
            tie_tau = torch.full_like(q_eff, float(score_ratio_tie_tau))
            gise_tau_t = torch.full_like(q_eff, float(gise_tau))
            tau_eff = torch.where(apply.unsqueeze(1), tie_tau, gise_tau_t)
            adv = ((q_eff - v_mix) / tau_eff).clamp(-5.0, 5.0)
        else:
            adv = ((q_eff - v_mix) / float(gise_tau)).clamp(-5.0, 5.0)
        imp_logits = torch.where(
            legal, log_prior + adv, torch.full_like(log_prior, -1.0e9)
        )
        log_imp = F.log_softmax(imp_logits, dim=-1)
        pi_imp = torch.exp(log_imp) * legal.float()
        pi_imp = pi_imp / pi_imp.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        log_imp = torch.log(pi_imp.clamp(min=1.0e-12))
    return pi_imp.float(), log_imp.float(), q_eff.float(), v_mix.float()


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestExitDistillBranchlessSyncRemoval(unittest.TestCase):
    def test_branchless_gise_exact_tie_and_non_tie_no_item(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        cases = [
            ("tie_apply", [[0.0, 0.0], [0.0, 0.0]], [[0.50, 0.70], [0.50, 0.90]]),
            ("non_tie", [[0.20, 0.0], [0.0, 0.0]], [[0.50, 0.70], [0.50, 0.90]]),
            (
                "mixed",
                [[0.0, 0.0], [0.20, 0.0], [0.0, 0.0]],
                [[0.50, 0.70], [0.50, 0.90], [0.50, 0.505]],
            ),
        ]
        for label, pwin_rows, ratios_rows in cases:
            batch = _simple_gise_batch(
                pwin_rows=pwin_rows, ratios_rows=ratios_rows
            )
            for tau in (None, 0.25):
                ref = _legacy_gise_simple(
                    batch,
                    pwin_tie_score_ratio=True,
                    score_ratio_min_delta=0.02,
                    score_ratio_tie_tau=tau,
                )
                with mock.patch.object(
                    torch.Tensor,
                    "item",
                    side_effect=AssertionError("unexpected host sync"),
                ):
                    got = compute_gise_soft_target(
                        batch,
                        device=torch.device("cpu"),
                        pwin_tie_score_ratio=True,
                        score_ratio_min_delta=0.02,
                        score_ratio_tie_tau=tau,
                    )
                for got_t, ref_t, name in zip(
                    got, ref, ("pi", "log_pi", "q_eff", "v_mix"), strict=True
                ):
                    self.assertEqual(got_t.dtype, torch.float32, f"{label}:{tau}:{name}")
                    self.assertTrue(
                        torch.equal(got_t, ref_t), f"{label}:{tau}:{name}"
                    )

    def test_branchless_gise_default_off_exact_no_item(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        batch = _simple_gise_batch(
            pwin_rows=[[0.0, 0.0]], ratios_rows=[[0.5, 0.7]]
        )
        ref = _legacy_gise_simple(
            batch,
            pwin_tie_score_ratio=False,
            score_ratio_tie_tau=0.25,
        )
        with mock.patch.object(
            torch.Tensor,
            "item",
            side_effect=AssertionError("unexpected host sync"),
        ):
            got = compute_gise_soft_target(
                batch,
                device=torch.device("cpu"),
                pwin_tie_score_ratio=False,
                score_ratio_tie_tau=0.25,
            )
        for got_t, ref_t in zip(got, ref, strict=True):
            self.assertTrue(torch.equal(got_t, ref_t))


def _make_v7_buffer(n: int = 4):
    from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

    buf = TokenRolloutBuffer(n, pointer_mode=False, obs_version="v7")
    buf.size = n
    buf.global_feats[:] = 0.0
    buf.global_feats[:, 3] = 1.0
    buf.pad_mask[:] = False
    buf.action_mask[:] = False
    buf.action_mask[:, 0] = True
    buf.action_mask[:, 1] = True
    buf.actions[:] = 0
    buf.log_probs[:] = -math.log(2.0)
    buf.log_probs[:] = np.asarray(
        [-0.30, -0.55, -0.80, -1.05][:n], dtype=np.float32
    )
    buf.values[:] = 0.2
    buf.rewards[:] = 0.0
    buf.dones[:] = False
    buf.truncated[:] = False
    buf.phase_idx[:] = 3
    buf.dones[min(2, n - 1)] = True
    return buf


def _make_v7_args(**overrides):
    defaults = dict(
        n_epochs=3,
        minibatch_size=2,
        microbatch_size=2,
        clip_range=0.2,
        vf_coef=0.5,
        ent_coef=0.0,
        subset_ent_coef=0.0,
        shop_ent_mult=1.0,
        combat_ent_mult=1.0,
        kl_temp=1.0,
        max_grad_norm=10.0,
        target_kl=None,
        enable_subset_scorer=False,
        value_clip=0.0,
        shop_kl_mult=1.0,
        n_envs=1,
        use_mc_pwin_advantage=False,
        p_win_coef=0.0,
        eval_batch_size=8,
        p_win_lr_mult=1.0,
        exit_batch_size=8,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_v7_model():
    from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

    torch.manual_seed(5)
    return BalatroEntityTokenTransformer(
        num_layers=1,
        d_model=32,
        nhead=1,
        dim_feedforward=64,
        dropout=0.0,
        obs_version="v7",
        policy_head_mode="phase_multi",
        critic_mode="hl_gauss",
        critic_num_bins=11,
        use_p_win_head=False,
        use_bf16_autocast=False,
    )


class _SpyOptimizer:
    def __init__(self, inner, snapshot_fn) -> None:
        self.inner = inner
        self.snapshot_fn = snapshot_fn
        self.snapshots = []

    def zero_grad(self, *args, **kwargs):
        return self.inner.zero_grad(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.snapshots.append(self.snapshot_fn())
        return self.inner.step(*args, **kwargs)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestPpoSyncRemovalEquivalence(unittest.TestCase):
    def _run_ppo(self, *, target_kl, exit_beta=0.04, exit_values=None):
        from balatro_fsd.training import ppo_trainer
        from balatro_fsd.training.ppo_trainer import MODULE_DIAG_GROUPS

        model = _make_v7_model()
        buf = _make_v7_buffer(4)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        params = list(model.named_parameters())
        orig_grad_stats = ppo_trainer._module_grad_sq_stats
        grad_stats_calls: list[int] = []

        def spy_grad_stats(trainable_named):
            grad_stats_calls.append(1)
            return orig_grad_stats(trainable_named)

        def snapshot_grads():
            with torch.no_grad():
                return orig_grad_stats(params)

        spy_opt = _SpyOptimizer(opt, snapshot_grads)
        exit_calls: list[int] = []
        if exit_values is None:
            exit_values = [(0.25, 0.5), (0.5, 0.75), (0.75, 0.25)]
        exit_dataset = SimpleNamespace(sample_batch=lambda *a, **k: {})

        def fake_exit(*_args, **_kwargs):
            idx = min(len(exit_calls), len(exit_values) - 1)
            exit_calls.append(1)
            ce, acc = exit_values[idx]
            return (
                torch.tensor(ce, dtype=torch.float32, requires_grad=True),
                torch.tensor(acc, dtype=torch.float32),
            )

        args = _make_v7_args(target_kl=target_kl)
        with (
            mock.patch.object(
                ppo_trainer, "_module_grad_sq_stats", side_effect=spy_grad_stats
            ),
            mock.patch.object(
                ppo_trainer, "compute_exit_ce_loss_and_acc", side_effect=fake_exit
            ),
        ):
            stats = ppo_trainer.ppo_update(
                model=model,
                optimizer=spy_opt,
                buffer=buf,
                returns=np.zeros(4, dtype=np.float32),
                advantages=np.asarray([0.5, 0.25, -0.25, -0.5], dtype=np.float32),
                beta=0.0,
                args=args,
                device=torch.device("cpu"),
                has_teacher=False,
                exit_dataset=exit_dataset,
                exit_beta=exit_beta,
                exit_rng=np.random.default_rng(0),
            )
        return stats, grad_stats_calls, spy_opt.snapshots, exit_calls, MODULE_DIAG_GROUPS

    def test_module_grad_stats_once_after_loop_and_exact_final(self) -> None:
        for target_kl, expected_epochs in ((None, 3), (-1.0, 1)):
            stats, calls, snapshots, exit_calls, groups = self._run_ppo(
                target_kl=target_kl
            )
            self.assertEqual(int(stats["epochs_run"]), expected_epochs)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(exit_calls), expected_epochs)
            expected = {
                g: round(
                    math.sqrt(max(0.0, float(snapshots[-1].get(g, 0.0)))), 6
                )
                for g in groups
            }
            self.assertEqual(stats["module_grad_norms"], expected)
            exit_values = [(0.25, 0.5), (0.5, 0.75), (0.75, 0.25)][
                :expected_epochs
            ]
            self.assertAlmostEqual(
                float(stats["exit_ce"]),
                round(float(np.mean([v[0] for v in exit_values])), 6),
                places=6,
            )
            self.assertAlmostEqual(
                float(stats["exit_acc"]),
                round(float(np.mean([v[1] for v in exit_values])), 6),
                places=6,
            )
            self.assertAlmostEqual(float(stats["exit_beta"]), 0.04, places=6)

    def test_exit_scalar_deferral_no_item_and_nan_raises(self) -> None:
        from balatro_fsd.training import ppo_trainer

        model = _make_v7_model()
        buf = _make_v7_buffer(4)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        exit_dataset = SimpleNamespace(sample_batch=lambda *a, **k: {})

        def fake_exit(*_args, **_kwargs):
            return (
                torch.tensor(0.375, dtype=torch.float32, requires_grad=True),
                torch.tensor(0.625, dtype=torch.float32),
            )

        args = _make_v7_args(n_epochs=2, target_kl=None)
        with (
            mock.patch.object(
                ppo_trainer, "compute_exit_ce_loss_and_acc", side_effect=fake_exit
            ),
            mock.patch.object(
                torch.Tensor,
                "item",
                side_effect=AssertionError("unexpected host sync"),
            ),
        ):
            stats = ppo_trainer.ppo_update(
                model=model,
                optimizer=opt,
                buffer=buf,
                returns=np.zeros(4, dtype=np.float32),
                advantages=np.zeros(4, dtype=np.float32),
                beta=0.0,
                args=args,
                device=torch.device("cpu"),
                has_teacher=False,
                exit_dataset=exit_dataset,
                exit_beta=0.04,
                exit_rng=np.random.default_rng(1),
            )
        self.assertEqual(int(stats["epochs_run"]), 2)
        self.assertEqual(float(stats["exit_ce"]), 0.375)
        self.assertEqual(float(stats["exit_acc"]), 0.625)
        self.assertEqual(float(stats["exit_beta"]), 0.04)

        def fake_exit_nan(*_args, **_kwargs):
            return (
                torch.tensor(float("nan"), dtype=torch.float32, requires_grad=True),
                torch.tensor(0.5, dtype=torch.float32),
            )

        with (
            mock.patch.object(
                ppo_trainer,
                "compute_exit_ce_loss_and_acc",
                side_effect=fake_exit_nan,
            ),
            self.assertRaisesRegex(RuntimeError, "Non-finite PPO loss"),
        ):
            ppo_trainer.ppo_update(
                model=model,
                optimizer=opt,
                buffer=buf,
                returns=np.zeros(4, dtype=np.float32),
                advantages=np.zeros(4, dtype=np.float32),
                beta=0.0,
                args=_make_v7_args(n_epochs=1),
                device=torch.device("cpu"),
                has_teacher=False,
                exit_dataset=exit_dataset,
                exit_beta=0.04,
                exit_rng=np.random.default_rng(2),
            )


if __name__ == "__main__":
    unittest.main()
