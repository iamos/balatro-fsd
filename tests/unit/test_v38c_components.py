"""Unit tests for v38c components: GRVC, GISE schema/loss, Shrink-and-Perturb."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

from balatro_fsd.review.postgame_review import (
    CandidateStat,
    InflectionReview,
    PointerAction,
    exit_train_seeds,
    make_public_obs,
    validate_exit_train_seed_range,
    write_exit_dataset,
)
from balatro_fsd.training.exit_distill import (
    ExitDistillationDataset,
    compute_exit_ce_loss_and_acc,
    compute_gise_soft_target,
)

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None


def _tiny_checkpoint(path: Path) -> Path:
    from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

    return _make_tiny_checkpoint(path)


def _public_obs(seed_offset: int = 0):
    g = np.zeros((211,), dtype=np.float32)
    g[1] = 1.0
    g[6] = 0.375
    g[8] = 1.0
    g[10] = 2.0 / 6.0
    g = (g + float(seed_offset) * 0.001).astype(np.float32)
    return make_public_obs(
        global_obs=g,
        group_obs=np.linspace(0.0, 1.0, 825, dtype=np.float32) + float(seed_offset),
        cat_ids=np.zeros((336,), dtype=np.int64),
        pad_mask=np.zeros((49,), dtype=np.uint8),
        physics_summary=np.linspace(0.0, 0.5, 64, dtype=np.float32),
        action_type_mask=(1 << 3) | (1 << 4) | (1 << 13),
        entity_mask=np.asarray(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint64
        ),
        play_masks=np.asarray([5, 0] + [0] * 254, dtype=np.uint16),
        play_feats=np.zeros((256, 10), dtype=np.float32),
        play_counts=1,
        disc_masks=np.asarray([3, 0] + [0] * 254, dtype=np.uint16),
        disc_feats=np.zeros((256, 10), dtype=np.float32),
        disc_counts=1,
        macro_action_mask=np.ones((36,), dtype=np.uint8),
    )


def _make_review(
    *,
    accepted: bool = True,
    seed_id: str = "EXIT_TRAIN_0",
    z: float = 2.5,
    seed_offset: int = 0,
    include_best_candidate: bool = True,
) -> InflectionReview:
    obs = _public_obs(seed_offset)
    orig = PointerAction(4, 0, 3, 0)
    best = PointerAction(3, 0, 5, 0)
    cand_a = CandidateStat(
        action=orig,
        mean_pwin=0.20,
        se_pwin=0.05,
        n_rollouts=32,
        n_cleared=0,
        n_lost=10,
        n_aborted=22,
        n_invalid=0,
        rollout_seed_ids=("FRESH_A",) * 32,
        policy_logp=-0.7,
        is_original=True,
        valid=True,
        scores=(0.2,) * 32,
    )
    cand_b = CandidateStat(
        action=best,
        mean_pwin=0.80,
        se_pwin=0.04,
        n_rollouts=32,
        n_cleared=0,
        n_lost=2,
        n_aborted=30,
        n_invalid=0,
        rollout_seed_ids=("FRESH_B",) * 32,
        policy_logp=-1.3,
        is_original=False,
        valid=True,
        scores=(0.8,) * 32,
    )
    candidates = (cand_a, cand_b) if include_best_candidate else (cand_a,)
    return InflectionReview(
        seed_id=seed_id,
        stake=8,
        decision_index=5,
        phase="selecting_hand",
        category="combat_critical",
        triggers=("critical_combat",),
        orig_action=orig,
        best_action=best,
        candidates=candidates,
        best_index=1 if accepted and include_best_candidate else 0,
        delta_pwin=0.6 if accepted else 0.0,
        orig_mean_pwin=0.2,
        orig_se_pwin=0.05,
        best_mean_pwin=0.8 if accepted else 0.2,
        best_se_pwin=0.04,
        combined_se=0.064,
        z_score=z,
        accepted=accepted,
        reject_reason="accepted" if accepted else "below_z_threshold",
        meta={},
        public_obs=obs,
    )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestGRVC(unittest.TestCase):
    def test_exit_train_seed_range_guard(self) -> None:
        with self.assertRaises(ValueError):
            validate_exit_train_seed_range(1995, 10)
        with self.assertRaises(ValueError):
            validate_exit_train_seed_range(0, 2001)
        self.assertEqual(len(exit_train_seeds(0, 5)), 5)

    def test_v39c_grvc_subwindow_collect_load_and_calibrate_guard(self) -> None:
        from balatro_fsd.review.grvc_calibration import (
            calibrate_pwin_head,
            collect_greedy_calibration,
            load_grvc_dataset,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            train_npz = tmp / "train_18000_18001.npz"
            val_npz = tmp / "val_19600_19601.npz"
            with self.assertRaises(ValueError):
                collect_greedy_calibration(
                    checkpoint=ckpt,
                    out_path=tmp / "bad_window.npz",
                    seeds_start=17999,
                    num_seeds=2,
                    max_steps=10,
                    n_slots=2,
                    n_threads=1,
                    torch_threads=1,
                    exit_seed_max_index=19999,
                    v39c_guard=True,
                )
            with self.assertRaises(ValueError):
                collect_greedy_calibration(
                    checkpoint=ckpt,
                    out_path=tmp / "bad_max.npz",
                    seeds_start=18000,
                    num_seeds=2,
                    max_steps=10,
                    n_slots=2,
                    n_threads=1,
                    torch_threads=1,
                    exit_seed_max_index=19998,
                    v39c_guard=True,
                )
            s_train = collect_greedy_calibration(
                checkpoint=ckpt,
                out_path=train_npz,
                seeds_start=18000,
                num_seeds=2,
                stake=8,
                device="cpu",
                max_steps=200,
                n_slots=2,
                n_threads=1,
                torch_threads=1,
                max_samples_per_seed=4,
                exit_seed_max_index=19999,
                v39c_guard=True,
            )
            s_val = collect_greedy_calibration(
                checkpoint=ckpt,
                out_path=val_npz,
                seeds_start=19600,
                num_seeds=2,
                stake=8,
                device="cpu",
                max_steps=200,
                n_slots=2,
                n_threads=1,
                torch_threads=1,
                max_samples_per_seed=4,
                exit_seed_max_index=19999,
                v39c_guard=True,
            )
            self.assertEqual((s_train["seeds_start"], s_train["num_seeds"]), (18000, 2))
            self.assertEqual((s_val["seeds_start"], s_val["num_seeds"]), (19600, 2))
            train_data = load_grvc_dataset(
                train_npz, exit_seed_max_index=19999, v39c_guard=True
            )
            val_data = load_grvc_dataset(
                val_npz, exit_seed_max_index=19999, v39c_guard=True
            )
            self.assertTrue(
                set(str(x) for x in train_data["seed_ids"])
                <= {"EXIT_TRAIN_18000", "EXIT_TRAIN_18001"}
            )
            self.assertTrue(
                set(str(x) for x in val_data["seed_ids"])
                <= {"EXIT_TRAIN_19600", "EXIT_TRAIN_19601"}
            )
            report = calibrate_pwin_head(
                checkpoint=ckpt,
                train_data_path=train_npz,
                val_data_path=val_npz,
                out_checkpoint=tmp / "calibrated.pt",
                out_report=tmp / "grvc_report.json",
                device="cpu",
                epochs=1,
                lr=5.0e-2,
                batch_size=64,
                seed=0,
                torch_threads=1,
                exit_seed_max_index=19999,
                v39c_guard=True,
            )
            self.assertEqual(report["train"]["seed_min_max"], [18000, 18001])
            self.assertEqual(report["val"]["seed_min_max"], [19600, 19601])
            self.assertEqual(report["exit_seed_max_index"], 19999)
            # Train/val overlap remains rejected under the v39c guard.
            with self.assertRaisesRegex(ValueError, "overlap"):
                calibrate_pwin_head(
                    checkpoint=ckpt,
                    train_data_path=train_npz,
                    val_data_path=train_npz,
                    out_checkpoint=tmp / "bad.pt",
                    device="cpu",
                    epochs=1,
                    torch_threads=1,
                    exit_seed_max_index=19999,
                    v39c_guard=True,
                )

    def test_collect_and_calibrate_pwin_head_policy_invariant(self) -> None:
        from balatro_fsd.review.grvc_calibration import (
            calibrate_pwin_head,
            collect_greedy_calibration,
            load_grvc_dataset,
        )

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            train_npz = tmp / "train.npz"
            val_npz = tmp / "val.npz"
            s_train = collect_greedy_calibration(
                checkpoint=ckpt,
                out_path=train_npz,
                seeds_start=0,
                num_seeds=3,
                stake=8,
                device="cpu",
                max_steps=2000,
                n_slots=2,
                n_threads=1,
                torch_threads=1,
                max_samples_per_seed=8,
            )
            s_val = collect_greedy_calibration(
                checkpoint=ckpt,
                out_path=val_npz,
                seeds_start=3,
                num_seeds=2,
                stake=8,
                device="cpu",
                max_steps=2000,
                n_slots=2,
                n_threads=1,
                torch_threads=1,
                max_samples_per_seed=8,
            )
            self.assertGreater(s_train["samples"], 0)
            self.assertGreater(s_val["samples"], 0)
            train_data = load_grvc_dataset(train_npz)
            val_data = load_grvc_dataset(val_npz)
            self.assertTrue(
                set(str(x) for x in train_data["seed_ids"]).isdisjoint(
                    set(str(x) for x in val_data["seed_ids"])
                )
            )
            self.assertTrue(
                set(int(x) for x in np.unique(train_data["terminal_win"]))
                <= {0, 1}
            )
            out_ckpt = tmp / "calibrated.pt"
            report = calibrate_pwin_head(
                checkpoint=ckpt,
                train_data_path=train_npz,
                val_data_path=val_npz,
                out_checkpoint=out_ckpt,
                out_report=tmp / "grvc_report.json",
                device="cpu",
                epochs=30,
                lr=5.0e-2,
                batch_size=64,
                seed=0,
                torch_threads=1,
            )
            self.assertTrue(out_ckpt.exists())
            self.assertEqual(report["policy_logits_max_abs_diff"], 0.0)
            self.assertLessEqual(
                report["val"]["after"]["brier"], report["val"]["before"]["brier"]
            )
            self.assertLessEqual(
                report["val"]["after"]["valECE"],
                report["val"]["before"]["valECE"],
            )
            self.assertEqual(report["updated_state_dict"], "state_dict")
            # Overlapping split must be rejected.
            with self.assertRaises(ValueError):
                calibrate_pwin_head(
                    checkpoint=ckpt,
                    train_data_path=train_npz,
                    val_data_path=train_npz,
                    out_checkpoint=tmp / "bad.pt",
                    device="cpu",
                    epochs=1,
                    torch_threads=1,
                )
            # Benchmark/smoke range guard.
            with self.assertRaises(ValueError):
                collect_greedy_calibration(
                    checkpoint=ckpt,
                    out_path=tmp / "bad.npz",
                    seeds_start=1995,
                    num_seeds=10,
                    n_slots=2,
                    n_threads=1,
                    max_steps=10,
                )


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestGISEAndPlasticity(unittest.TestCase):
    def test_gise_dataset_schema_soft_target_and_hard_compat(self) -> None:
        from balatro_fsd.review.postgame_review import load_exit_dataset
        from balatro_fsd.training.token_online import load_token_checkpoint

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            accepted = _make_review(accepted=True, seed_id="EXIT_TRAIN_0")
            rejected = _make_review(
                accepted=False, seed_id="EXIT_TRAIN_1", z=0.5, seed_offset=1
            )
            # GISE all-candidate dataset
            gise_path = tmp / "gise.jsonl"
            write_exit_dataset(
                [accepted, rejected],
                gise_path,
                save_all_candidates=True,
            )
            loaded = load_exit_dataset(gise_path)
            arrays = loaded["arrays"]
            for key in (
                "candidate_action_types",
                "candidate_entity_slots",
                "candidate_card_masks",
                "candidate_target_masks",
                "candidate_mean_pwin",
                "candidate_se_pwin",
                "candidate_prior_logp",
                "candidate_valid_mask",
                "candidate_count",
                "is_accepted",
                "best_z_score",
            ):
                self.assertIn(key, arrays)
            self.assertEqual(int(arrays["candidate_count"].shape[0]), 2)
            self.assertEqual(int(np.sum(arrays["is_accepted"])), 1)
            self.assertEqual(len(loaded["records"]), 2)
            # Legacy accepted-only JSONL still carries explicit acceptance metadata.
            legacy_rec = _make_record_legacy(tmp)
            self.assertIn("accepted", legacy_rec)
            self.assertIn("is_accepted", legacy_rec)
            self.assertTrue(legacy_rec["accepted"])
            self.assertTrue(legacy_rec["is_accepted"])

            ds = ExitDistillationDataset(gise_path)
            self.assertTrue(ds.has_gise_candidates)
            self.assertEqual(int(ds.candidate_count[0]), 2)
            model, _cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
                ckpt, device="cpu", dropout=0.0, use_p_win_head=True
            )
            model.eval()
            batch = ds.sample_batch(2, device=torch.device("cpu"), rng=np.random.default_rng(0), model=model)
            pi_imp, log_imp, _q, _v = compute_gise_soft_target(
                batch, device=torch.device("cpu"), gise_tau=0.15
            )
            self.assertEqual(pi_imp.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(pi_imp).all()))
            self.assertTrue(bool(torch.isfinite(log_imp).all()))
            torch.testing.assert_close(
                pi_imp.sum(dim=-1),
                torch.ones((pi_imp.shape[0],), dtype=torch.float32),
                atol=1e-6,
                rtol=1e-6,
            )
            self.assertGreater(float(pi_imp[0, 1]), float(pi_imp[0, 0]))
            loss, acc = compute_exit_ce_loss_and_acc(
                model,
                batch,
                device=torch.device("cpu"),
                loss_mode="gise_soft_kl",
                gise_tau=0.15,
                gise_hard_anchor_coef=0.25,
            )
            self.assertTrue(bool(torch.isfinite(loss)))
            self.assertTrue(loss.requires_grad)
            loss.backward()
            grads = [
                p.grad.detach().abs().sum().item()
                for p in model.parameters()
                if p.grad is not None
            ]
            self.assertTrue(grads and max(grads) > 0.0)
            self.assertTrue(bool(torch.isfinite(acc)))

            # Legacy hard-only dataset remains loadable and hard_ce works.
            hard_path = tmp / "hard.jsonl"
            write_exit_dataset([accepted], hard_path)
            hard_ds = ExitDistillationDataset(hard_path)
            self.assertFalse(hard_ds.has_gise_candidates)
            hard_batch = hard_ds.sample_batch(
                1, device=torch.device("cpu"), rng=np.random.default_rng(0), model=model
            )
            self.assertNotIn("candidate_action_types", hard_batch)
            hard_loss, _hard_acc = compute_exit_ce_loss_and_acc(
                model, hard_batch, device=torch.device("cpu")
            )
            self.assertTrue(bool(torch.isfinite(hard_loss)))
            with self.assertRaises(ValueError):
                compute_exit_ce_loss_and_acc(
                    model,
                    hard_batch,
                    device=torch.device("cpu"),
                    loss_mode="gise_soft_kl",
                )

    def test_warmstart_shrink_perturb_default_0ulp_and_protected_params(self) -> None:
        from balatro_fsd.review.postgame_review import load_review_model
        from balatro_fsd.training.ppo_trainer import apply_warmstart_shrink_perturb

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _tiny_checkpoint(tmp / "tiny.pt")
            model, *_ = load_review_model(ckpt, use_ema=False, device="cpu")
            before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            info_off = apply_warmstart_shrink_perturb(
                model, alpha=1.0, perturb_std=0.0, seed=123
            )
            self.assertEqual(info_off["modified_weights"], 0)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]), f"default changed {k}")
            info_on = apply_warmstart_shrink_perturb(
                model, alpha=0.95, perturb_std=0.01, seed=7
            )
            self.assertGreater(info_on["modified_weights"], 0)
            self.assertGreater(info_on["protected_weights"], 0)
            after = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for k, v in after.items():
                if "embed" in k.lower() or k.startswith("p_win_calib_head."):
                    self.assertTrue(torch.equal(v, before[k]), f"protected changed {k}")
            changed = [
                k
                for k, v in after.items()
                if not torch.equal(v, before[k])
            ]
            self.assertTrue(changed)
            self.assertTrue(all(k.endswith(".weight") for k in changed))

            # deterministic across independent model clones
            model2, *_ = load_review_model(ckpt, use_ema=False, device="cpu")
            apply_warmstart_shrink_perturb(model2, alpha=0.95, perturb_std=0.01, seed=7)
            for k, v in model2.state_dict().items():
                self.assertTrue(torch.equal(v, after[k]), f"nondeterministic {k}")


def _make_record_legacy(tmp: Path):
    accepted = _make_review(accepted=True, seed_id="EXIT_TRAIN_0")
    write_exit_dataset([accepted], tmp / "legacy.jsonl")
    from balatro_fsd.review.postgame_review import load_exit_dataset

    return load_exit_dataset(tmp / "legacy.jsonl")["records"][0]


if __name__ == "__main__":
    unittest.main()
