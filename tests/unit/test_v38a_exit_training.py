"""Unit tests for v38a ExIt auxiliary fp32 CE distillation, schedule, and safety guards."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    from balatro_fsd.review.postgame_review import (
        NUM_MACRO_ACTIONS,
        NUM_POINTER_ACTION_TYPES,
        POINTER_NUM_CARD_ENTITIES,
        SUBSET_FEAT_DIM,
        SUBSET_MAX,
    )
    from balatro_fsd.training.checkpoint import load_token_checkpoint
    from balatro_fsd.training.exit_distill import (
        ExitDistillationDataset,
        compute_exit_beta,
        compute_exit_ce_loss_and_acc,
    )
    from balatro_fsd.training.token_encoder import (
        GLOBAL_TOKEN_DIM_V9,
        GROUP_FLAT_DIM_V8,
        NUM_CAT_FIELDS,
        PHYSICS_SUMMARY_DIM,
        TOKEN_SEQ_LEN,
    )
except ImportError:
    torch = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
V37B_CKPT = REPO_ROOT / "artifacts" / "entity_token_v37b_seg4.pt"


def _write_synthetic_exit_npz(
    path: Path,
    *,
    n: int = 8,
    seed_prefix: str = "EXIT_TRAIN_",
    action_types: list[int] | None = None,
) -> Path:
    rng = np.random.default_rng(42)
    g = rng.standard_normal((n, GLOBAL_TOKEN_DIM_V9)).astype(np.float32)
    g[:, :6] = 0.0
    g[:, 1] = 1.0  # combat phase
    grp = rng.standard_normal((n, GROUP_FLAT_DIM_V8)).astype(np.float32)
    cats = np.zeros((n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=np.int64)
    pad = np.zeros((n, TOKEN_SEQ_LEN), dtype=np.uint8)
    phys = rng.standard_normal((n, PHYSICS_SUMMARY_DIM)).astype(np.float32)
    # Legal action types: Play(3), Discard(4), SellJoker(13)
    at_mask = np.full(n, (1 << 3) | (1 << 4) | (1 << 13), dtype=np.uint32)
    # Legal entity slots for SellJoker(13): slots 17, 18
    ent_mask = np.zeros((n, NUM_POINTER_ACTION_TYPES), dtype=np.uint64)
    ent_mask[:, 13] = np.uint64((1 << 17) | (1 << 18))
    card_active = np.zeros((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_min = np.zeros((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_max = np.zeros((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8)
    card_allowed = np.zeros((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)
    card_forced = np.zeros((n, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32)

    play_masks = np.zeros((n, SUBSET_MAX), dtype=np.uint16)
    play_feats = np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    play_counts = np.full(n, 4, dtype=np.int32)
    disc_masks = np.zeros((n, SUBSET_MAX), dtype=np.uint16)
    disc_feats = np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
    disc_counts = np.full(n, 3, dtype=np.int32)
    for i in range(n):
        for s in range(4):
            play_masks[i, s] = 1 << s
            play_feats[i, s] = rng.standard_normal(SUBSET_FEAT_DIM).astype(np.float32)
        for s in range(3):
            disc_masks[i, s] = 1 << s
            disc_feats[i, s] = rng.standard_normal(SUBSET_FEAT_DIM).astype(np.float32)

    best_at = np.asarray(
        action_types if action_types is not None else [3, 3, 4, 13, 3, 4, 3, 13][:n],
        dtype=np.uint8,
    )
    best_slot = np.asarray([0 if int(a) != 13 else 17 for a in best_at], dtype=np.uint8)
    best_card_mask = np.asarray(
        [1 << 1 if int(a) == 3 else (1 << 2 if int(a) == 4 else 0) for a in best_at],
        dtype=np.uint32,
    )
    best_target_mask = np.zeros(n, dtype=np.uint32)
    seed_ids = np.asarray([f"{seed_prefix}{i}" for i in range(n)])
    categories = np.asarray(["combat_critical"] * n)

    np.savez_compressed(
        path,
        schema=np.asarray("v38_exit_review_v1"),
        n_records=np.asarray(n, dtype=np.int64),
        global_obs=g,
        group_obs=grp,
        cat_ids=cats,
        pad_mask=pad,
        physics_summary=phys,
        action_type_mask=at_mask,
        entity_mask=ent_mask,
        card_active=card_active,
        card_min=card_min,
        card_max=card_max,
        card_allowed=card_allowed,
        card_forced=card_forced,
        play_masks=play_masks,
        play_feats=play_feats,
        play_counts=play_counts,
        disc_masks=disc_masks,
        disc_feats=disc_feats,
        disc_counts=disc_counts,
        legal_action_mask=np.zeros((n, NUM_POINTER_ACTION_TYPES), dtype=np.uint8),
        macro_action_mask=np.zeros((n, NUM_MACRO_ACTIONS), dtype=np.uint8),
        seed_ids=seed_ids,
        categories=categories,
        best_action_type=best_at,
        best_entity_slot=best_slot,
        best_card_mask=best_card_mask,
        best_target_mask=best_target_mask,
    )
    return path


@unittest.skipIf(torch is None, "torch is required for v38a tests")
class TestV38aExitTraining(unittest.TestCase):
    def test_schedule_warmup_cosine_and_safety_halving(self) -> None:
        # 10-cycle linear ramp: 0 -> 0.15
        self.assertAlmostEqual(
            compute_exit_beta(
                0, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.0,
        )
        self.assertAlmostEqual(
            compute_exit_beta(
                5, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.075,
        )
        self.assertAlmostEqual(
            compute_exit_beta(
                10, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.15,
        )
        # Halfway cosine anneal: (0.15 + 0.04) / 2 = 0.095
        self.assertAlmostEqual(
            compute_exit_beta(
                610, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.095,
            places=6,
        )
        # End of cosine anneal -> beta_final = 0.04
        self.assertAlmostEqual(
            compute_exit_beta(
                1210, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.04,
            places=6,
        )
        self.assertAlmostEqual(
            compute_exit_beta(
                5000, beta_0=0.15, beta_final=0.04, warmup_cycles=10, anneal_cycles=1200
            ),
            0.04,
            places=6,
        )
        # Safety guard: exit_acc > 0.95 halves beta
        self.assertAlmostEqual(
            compute_exit_beta(
                10,
                beta_0=0.15,
                beta_final=0.04,
                warmup_cycles=10,
                anneal_cycles=1200,
                prev_exit_acc=0.96,
            ),
            0.075,
        )
        # Safety guard: sub_ent < 0.80 halves beta
        self.assertAlmostEqual(
            compute_exit_beta(
                10,
                beta_0=0.15,
                beta_final=0.04,
                warmup_cycles=10,
                anneal_cycles=1200,
                prev_sub_ent=0.79,
            ),
            0.075,
        )
        # Guard NOT doubled if both trigger simultaneously (single 0.5x guard per cycle)
        self.assertAlmostEqual(
            compute_exit_beta(
                10,
                beta_0=0.15,
                beta_final=0.04,
                warmup_cycles=10,
                anneal_cycles=1200,
                prev_exit_acc=0.99,
                prev_sub_ent=0.50,
            ),
            0.075,
        )
        # Disabled when beta_0 == 0
        self.assertEqual(compute_exit_beta(10, beta_0=0.0, beta_final=0.04), 0.0)

    def test_dataset_rejects_benchmark_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.npz"
            _write_synthetic_exit_npz(bad, n=4, seed_prefix="GOLD_BENCH_")
            with self.assertRaises(ValueError):
                ExitDistillationDataset(bad)
            bad2 = Path(td) / "bad2.npz"
            _write_synthetic_exit_npz(bad2, n=4, seed_prefix="SEALED_HOLDOUT2_")
            with self.assertRaises(ValueError):
                ExitDistillationDataset(bad2)
            # Valid JSONL sibling resolution
            good = Path(td) / "good.npz"
            _write_synthetic_exit_npz(good, n=4, seed_prefix="EXIT_TRAIN_")
            ds = ExitDistillationDataset(good.with_suffix(".jsonl"))
            self.assertEqual(ds.size, 4)

    def test_masked_fp32_ce_grad_flow_priv_isolation_and_fit(self) -> None:
        if not V37B_CKPT.exists():
            self.skipTest(f"missing checkpoint {V37B_CKPT}")
        model, _cfg, _, _, _, _ = load_token_checkpoint(V37B_CKPT, device="cpu", use_ema=True)
        model.train()
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "exit.npz"
            _write_synthetic_exit_npz(npz_path, n=8)
            ds = ExitDistillationDataset(npz_path)
            self.assertEqual(int(ds.best_play_slot[0]), 1)
            self.assertEqual(int(ds.best_disc_slot[2]), 2)
            self.assertEqual(int(ds.best_play_slot[3]), -1)

            rng = np.random.default_rng(7)
            batch = ds.sample_batch(8, device=torch.device("cpu"), rng=rng, model=model)
            ce0, acc0 = compute_exit_ce_loss_and_acc(model, batch, device=torch.device("cpu"))
            self.assertEqual(ce0.dtype, torch.float32)
            self.assertEqual(acc0.dtype, torch.float32)
            self.assertTrue(math.isfinite(float(ce0.item())))
            self.assertGreaterEqual(float(acc0.item()), 0.0)
            self.assertLessEqual(float(acc0.item()), 1.0)

            model.zero_grad(set_to_none=True)
            ce0.backward()
            # 0% privileged leakage: value_head_priv_* and value_priv_extra_* must receive zero
            # grad.
            for name, p in model.named_parameters():
                if name.startswith(("value_head_priv_", "value_priv_extra_", "value_priv_skip_")):
                    self.assertTrue(
                        p.grad is None or float(p.grad.abs().max().item()) == 0.0,
                        f"privileged param {name} received ExIt gradient",
                    )

            # Verify synthetic gradient steps lower exit_ce and raise exit_acc.
            opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
            ce_last = float(ce0.item())
            acc_last = float(acc0.item())
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                loss, acc = compute_exit_ce_loss_and_acc(model, batch, device=torch.device("cpu"))
                loss.backward()
                opt.step()
                ce_last = float(loss.item())
                acc_last = float(acc.item())
            self.assertLess(ce_last, float(ce0.item()) * 0.6)
            self.assertGreaterEqual(acc_last, float(acc0.item()))


if __name__ == "__main__":
    unittest.main()
