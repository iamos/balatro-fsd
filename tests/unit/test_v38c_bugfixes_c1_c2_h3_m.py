"""Regression unit tests for v38c bugfixes C1, C2, H3, H4, M1, M2, M3, M4."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from balatro_fsd.training.segment_runner import build_train_cmd

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]

HAS_TORCH = torch is not None
HAS_NUMPY = np is not None
REPO = Path(__file__).resolve().parents[2]


def _dummy_spec(**overrides):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    from dataclasses import replace

    import run_v32a_converge  # type: ignore[import-not-found]

    args = run_v32a_converge.build_parser().parse_args(
        ["--start-segment", "1", "--end-segment", "2"]
    )
    spec = run_v32a_converge.build_v32a_segment_spec(
        args, seg_num=1, lr=1e-5, lr_min_frac=1.0, segments_dir=REPO / "artifacts"
    )
    return replace(spec, **overrides)


class TestC1StopOnWinAndTruncation(unittest.TestCase):
    def test_build_train_cmd_injects_stop_on_win(self) -> None:
        cmd_pure = build_train_cmd(_dummy_spec(reward_mode="pure_win"), root=REPO)
        self.assertIn("--stop-on-win", cmd_pure)

        cmd_pwin = build_train_cmd(
            _dummy_spec(reward_mode="shaped", extra_train_flags=("--use-p-win-head",)),
            root=REPO,
        )
        self.assertIn("--stop-on-win", cmd_pwin)

        cmd_dedup = build_train_cmd(
            _dummy_spec(
                reward_mode="pure_win",
                extra_train_flags=("--use-p-win-head", "--stop-on-win"),
            ),
            root=REPO,
        )
        self.assertEqual(cmd_dedup.count("--stop-on-win"), 1)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_compute_undiscounted_win_targets_masks_truncated(self) -> None:
        from balatro_fsd.training.policy_math import compute_undiscounted_win_targets_2d

        # Env 0: won at t=3; Env 1: truncated at t=3 (reward=0); Env 2: lost at t=3.
        dones = np.zeros((3, 5), dtype=bool)
        rewards = np.zeros((3, 5), dtype=np.float32)
        trunc = np.zeros((3, 5), dtype=bool)
        dones[:, 3] = True
        rewards[0, 3] = 1.0
        trunc[1, 3] = True
        targets, valid = compute_undiscounted_win_targets_2d(dones, rewards, truncated_2d=trunc)
        self.assertTrue(np.all(valid[0, :4] == 1.0))
        self.assertTrue(np.all(targets[0, :4] == 1.0))
        self.assertTrue(np.all(valid[1, :] == 0.0))
        self.assertTrue(np.all(valid[2, :4] == 1.0))
        self.assertTrue(np.all(targets[2, :4] == 0.0))

    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_train_token_ppo_fail_fast_without_stop_on_win(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src")
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "train_token_ppo.py"),
                "--stage",
                "ppo",
                "--use-p-win-head",
                "--p-win-coef",
                "1.0",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--stop-on-win", proc.stderr)


class TestC2ExitScheduleAndM2Guards(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "torch required")
    def test_cli_rejects_init_from_ema_with_resume_partial(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src")
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "scripts" / "train_token_ppo.py"),
                "--stage",
                "ppo",
                "--init-from-ema",
                "--resume-partial",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot be used together", proc.stderr)

    @unittest.skipUnless(HAS_NUMPY, "numpy required")
    def test_compute_exit_beta_single_guard_and_zero_args(self) -> None:
        from balatro_fsd.training.exit_distill import compute_exit_beta

        b_wu0 = compute_exit_beta(
            0, beta_0=0.12, beta_final=0.0, warmup_cycles=10, anneal_cycles=100
        )
        b_wu1 = compute_exit_beta(
            1, beta_0=0.12, beta_final=0.0, warmup_cycles=10, anneal_cycles=100
        )
        b_wu10 = compute_exit_beta(
            10, beta_0=0.12, beta_final=0.0, warmup_cycles=10, anneal_cycles=100
        )
        self.assertAlmostEqual(b_wu0, 0.0, places=9)
        self.assertAlmostEqual(b_wu1, 0.012, places=9)
        self.assertAlmostEqual(b_wu10, 0.12, places=9)

        # Single halving guard (0.5x, never 0.25x).
        b_halved = compute_exit_beta(
            10,
            beta_0=0.12,
            beta_final=0.0,
            warmup_cycles=10,
            anneal_cycles=100,
            prev_exit_acc=0.98,
        )
        self.assertAlmostEqual(b_halved, 0.06, places=9)

    def test_converge_reset_exit_schedule_flag_only_on_start_segment(self) -> None:
        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import run_v32a_converge  # type: ignore[import-not-found]

        parser = run_v32a_converge.build_parser()
        args = parser.parse_args(
            [
                "--start-segment",
                "1",
                "--end-segment",
                "3",
                "--reset-exit-schedule-on-start",
            ]
        )
        spec1 = run_v32a_converge.build_v32a_segment_spec(
            args, seg_num=1, lr=1e-5, lr_min_frac=1.0, segments_dir=REPO / "artifacts"
        )
        spec2 = run_v32a_converge.build_v32a_segment_spec(
            args, seg_num=2, lr=1e-5, lr_min_frac=1.0, segments_dir=REPO / "artifacts"
        )
        self.assertIn("--reset-exit-schedule", spec1.extra_train_flags)
        self.assertNotIn("--reset-exit-schedule", spec2.extra_train_flags)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestH3H4M3M4Fixes(unittest.TestCase):
    def test_gise_nan_prior_uses_row_min_not_zero(self) -> None:
        from balatro_fsd.training.exit_distill import compute_gise_soft_target

        at_mask = torch.zeros((2, 17), dtype=torch.bool)
        at_mask[:, 3] = True
        batch = {
            "candidate_action_types": torch.tensor([[3, 3, 3], [3, 3, 3]], dtype=torch.long),
            "candidate_valid_mask": torch.tensor([[True, True, True], [True, True, False]]),
            "candidate_count": torch.tensor([3, 2], dtype=torch.long),
            "action_type_mask": at_mask,
            # Row 0: injected candidate 2 has NaN prior; finite priors are -1.0, -4.0.
            # Row 1: all finite priors are NaN -> uniform fallback.
            "candidate_prior_logp": torch.tensor(
                [[-1.0, -4.0, float("nan")], [float("nan"), float("nan"), float("nan")]],
                dtype=torch.float32,
            ),
            "candidate_mean_pwin": torch.tensor(
                [[0.2, 0.2, 0.2], [0.5, 0.5, 0.0]], dtype=torch.float32
            ),
        }
        pi_imp, _log_imp, _q, _v = compute_gise_soft_target(
            batch, device=torch.device("cpu"), gise_tau=0.15
        )
        # Candidate 2 must tie with min finite prior (-4.0), NOT dominate at 0.0!
        self.assertAlmostEqual(float(pi_imp[0, 2]), float(pi_imp[0, 1]), places=6)
        self.assertLess(float(pi_imp[0, 2]), float(pi_imp[0, 0]))
        # All-NaN row 1 must be uniform across its 2 legal candidates.
        self.assertAlmostEqual(float(pi_imp[1, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(pi_imp[1, 1]), 0.5, places=6)
        self.assertAlmostEqual(float(pi_imp[1, 2]), 0.0, places=6)

    def test_exit_dataset_missing_best_card_mask_fallback(self) -> None:
        from balatro_fsd.training.exit_distill import ExitDistillationDataset

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "legacy.npz"
            np.savez(
                p,
                n_records=np.asarray(1, dtype=np.int64),
                global_obs=np.zeros((1, 211), dtype=np.float32),
                group_obs=np.zeros((1, 825), dtype=np.float32),
                cat_ids=np.zeros((1, 336), dtype=np.int64),
                pad_mask=np.zeros((1, 49), dtype=np.uint8),
                physics_summary=np.zeros((1, 64), dtype=np.float32),
                action_type_mask=np.asarray([1 << 3], dtype=np.uint32),
                entity_mask=np.zeros((1, 17), dtype=np.uint64),
                card_active=np.zeros((1, 9), dtype=np.uint8),
                card_min=np.zeros((1, 9), dtype=np.uint8),
                card_max=np.zeros((1, 9), dtype=np.uint8),
                card_allowed=np.zeros((1, 9), dtype=np.uint32),
                card_forced=np.zeros((1, 9), dtype=np.uint32),
                play_masks=np.zeros((1, 256), dtype=np.uint16),
                play_feats=np.zeros((1, 256, 10), dtype=np.float32),
                play_counts=np.zeros((1,), dtype=np.int32),
                disc_masks=np.zeros((1, 256), dtype=np.uint16),
                disc_feats=np.zeros((1, 256, 10), dtype=np.float32),
                disc_counts=np.zeros((1,), dtype=np.int32),
                best_action_type=np.asarray([3], dtype=np.uint8),
                best_entity_slot=np.asarray([0], dtype=np.uint8),
                best_target_mask=np.asarray([0], dtype=np.uint32),
                seed_ids=np.asarray(["EXIT_TRAIN_0"]),
            )
            ds = ExitDistillationDataset(p)
            self.assertEqual(ds.size, 1)
            self.assertEqual(int(ds.best_card_mask[0]), 0)

    def test_hard_ce_masks_unaccepted_rows(self) -> None:
        from balatro_fsd.training.exit_distill import compute_exit_ce_loss_and_acc

        class TinyPolicy:
            policy_head_mode = "pointer_v1"
            enable_subset_scorer = False
            use_physics_skip = False

            def __call__(self, g, groups, cat_ids, pad_mask, privileged=None, **kw):
                bsz = g.shape[0]
                logits = torch.zeros((bsz, 17), dtype=torch.float32, requires_grad=True)
                return {"policy_logits": logits}

        at_mask = torch.zeros((2, 17), dtype=torch.bool)
        at_mask[:, 0] = True
        at_mask[:, 1] = True
        batch = {
            "global": torch.zeros((2, 211), dtype=torch.float32),
            "groups": [],
            "cat_ids": torch.zeros((2, 48, 7), dtype=torch.long),
            "pad_mask": torch.zeros((2, 49), dtype=torch.bool),
            "action_type_mask": at_mask,
            "entity_mask": torch.zeros((2, 17, 49), dtype=torch.bool),
            "card_active": torch.zeros((2, 9), dtype=torch.bool),
            "card_min": torch.zeros((2, 9), dtype=torch.long),
            "card_max": torch.zeros((2, 9), dtype=torch.long),
            "card_allowed": torch.zeros((2, 9), dtype=torch.long),
            "card_forced": torch.zeros((2, 9), dtype=torch.long),
            "best_action_type": torch.tensor([0, 1], dtype=torch.long),
            "best_entity_slot": torch.tensor([0, 0], dtype=torch.long),
            "best_target_mask": torch.tensor([0, 0], dtype=torch.long),
            "is_accepted": torch.tensor([False, False], dtype=torch.bool),
        }
        loss, acc = compute_exit_ce_loss_and_acc(
            TinyPolicy(), batch, device=torch.device("cpu"), loss_mode="hard_ce"
        )
        self.assertEqual(float(loss.item()), 0.0)
        self.assertEqual(float(acc.item()), 0.0)

    def test_m3_autopsy_report_separates_total_and_accepted_records(self) -> None:
        from balatro_fsd.review.postgame_review import (
            ReviewConfig,
            build_autopsy_report,
        )

        cfg = ReviewConfig(seeds_start=0, num_seeds=2, save_all_candidates=True)
        # Empty reviews list smoke test verifies keys always present.
        rep = build_autopsy_report(
            config=cfg,
            outcomes=[{"seed": "EXIT_TRAIN_0", "won": False}],
            reviews=[],
            checkpoint_name="dummy.pt",
            obs_version="v9_all_deck",
        )
        contract = rep["exit_distillation_contract"]
        self.assertIn("total_records", contract)
        self.assertIn("accepted_records", contract)
        self.assertFalse(contract["accepted_only"])

    def test_m3_steering_header_uses_val_ecep(self) -> None:
        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import run_v32a_converge  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "report.txt"
            run_v32a_converge.write_steering_report_txt(
                rp,
                {
                    "status": "running",
                    "updated": "2026-12-27 00:00:00",
                    "segments": {},
                    "convergence": {},
                },
            )
            text = rp.read_text(encoding="utf-8")
            self.assertIn("valECEp", text)

    def test_m4_grvc_source_fixes_sample_every_seen_counter(self) -> None:
        src = (REPO / "src" / "balatro_fsd" / "review" / "grvc_calibration.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("or max_samples_per_seed > 0", src)
        self.assertIn('"abs_train_val_ece_gap"', src)


if __name__ == "__main__":
    unittest.main()
