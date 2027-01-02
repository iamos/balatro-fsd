"""CPU-only unit tests for Belief-Aware Macro Value Search contract scaffold."""

from __future__ import annotations

import math
import unittest

import torch

from balatro_fsd.search import (
    MAX_ENTRY_VAL_ECE_PWIN,
    MIN_BELIEF_SAMPLES,
    BeliefMacroRecord,
    belief_macro_kl_loss,
    check_entry_calibration_gate,
    classify_macro_branch,
    evaluate_paired_significance,
    is_macro_branch,
    validate_search_seed_prefix,
)
from balatro_fsd.search.belief_macro_spec import (
    POINTER_ACT_BUY_SHOP_ITEM,
    POINTER_ACT_DISCARD_SUBSET,
    POINTER_ACT_PICK_PACK_ITEM,
    POINTER_ACT_PLAY_SUBSET,
    POINTER_ACT_REROLL_BOSS,
    POINTER_ACT_REROLL_SHOP,
    POINTER_ACT_SELL_JOKER,
    POINTER_ACT_SKIP_BLIND,
    POINTER_ACT_SKIP_PACK,
    POINTER_ACT_USE_CONSUMABLE,
)


def _valid_record(**overrides: object) -> BeliefMacroRecord:
    base: dict[str, object] = {
        "seed": "EXIT_TRAIN_22001",
        "deck": "b_red",
        "stake": 8,
        "ante": 3,
        "phase": "shop",
        "branch_category": "shop_buy_sell_reroll",
        "pi_search": (0.2, 0.5, 0.3),
        "v_search": 0.42,
        "belief_k": MIN_BELIEF_SAMPLES,
        "public_state_only": True,
        "legal_mask": (True, True, True),
    }
    base.update(overrides)
    return BeliefMacroRecord(**base)  # type: ignore[arg-type]


class TestMacroBranchFilter(unittest.TestCase):
    def test_macro_categories_classified(self) -> None:
        self.assertEqual(
            classify_macro_branch(
                "shop", legal_action_types=[POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_REROLL_SHOP]
            ),
            "shop_buy_sell_reroll",
        )
        self.assertEqual(
            classify_macro_branch(
                "pack_opening",
                legal_action_types=[POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_SKIP_PACK],
            ),
            "booster_pack",
        )
        self.assertEqual(
            classify_macro_branch(
                "blind_select", legal_action_types=[POINTER_ACT_SKIP_BLIND]
            ),
            "blind_skip",
        )
        self.assertEqual(
            classify_macro_branch(
                "shop",
                legal_action_types=[POINTER_ACT_BUY_SHOP_ITEM],
                dollars=25.0,
            ),
            "interest_preservation",
        )
        self.assertEqual(
            classify_macro_branch(
                "shop",
                legal_action_types=[POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_SELL_JOKER],
                has_joker_slot_pressure=True,
            ),
            "joker_swap",
        )
        self.assertEqual(
            classify_macro_branch(
                "blind_select",
                legal_action_types=[POINTER_ACT_REROLL_BOSS, POINTER_ACT_SKIP_BLIND],
                is_boss_blind=True,
            ),
            "boss_counterplay",
        )
        self.assertEqual(
            classify_macro_branch(
                "selecting_hand",
                legal_action_types=[POINTER_ACT_PLAY_SUBSET, POINTER_ACT_USE_CONSUMABLE],
                is_boss_blind=True,
            ),
            "boss_counterplay",
        )

    def test_non_macro_combat_subset_excluded(self) -> None:
        self.assertFalse(
            is_macro_branch(
                "selecting_hand",
                legal_action_types=[POINTER_ACT_PLAY_SUBSET, POINTER_ACT_DISCARD_SUBSET],
            )
        )
        self.assertIsNone(
            classify_macro_branch("selecting_hand", is_subset_only_combat=True)
        )
        self.assertFalse(is_macro_branch("round_eval"))
        self.assertFalse(is_macro_branch("game_over"))


class TestBeliefMacroRecordValidation(unittest.TestCase):
    def test_valid_record_and_roundtrip(self) -> None:
        rec = _valid_record()
        self.assertEqual(rec.belief_k, 16)
        restored = BeliefMacroRecord.from_dict(rec.to_dict())
        self.assertEqual(restored, rec)

    def test_belief_k_below_minimum_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(belief_k=15)
        with self.assertRaises(ValueError):
            _valid_record(belief_k=True)

    def test_invalid_probability_distribution_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(pi_search=(0.2, 0.2, 0.2))
        with self.assertRaises(ValueError):
            _valid_record(pi_search=(-0.1, 0.6, 0.5))
        with self.assertRaises(ValueError):
            _valid_record(pi_search=(float("nan"), 0.5, 0.5))
        with self.assertRaises(ValueError):
            _valid_record(pi_search=(0.2, 0.5, 0.3), legal_mask=(True, False, True))

    def test_non_finite_or_out_of_range_v_search_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
            with self.assertRaises(ValueError):
                _valid_record(v_search=bad)

    def test_non_public_state_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _valid_record(public_state_only=False)


class TestSeedIsolationAndGates(unittest.TestCase):
    def test_exit_train_allowed(self) -> None:
        self.assertEqual(validate_search_seed_prefix("EXIT_TRAIN_0"), "EXIT_TRAIN_0")
        self.assertEqual(
            validate_search_seed_prefix("exit_train_22099"), "exit_train_22099"
        )

    def test_holdout_and_eval_seeds_blocked(self) -> None:
        for bad in (
            "GOLD_HOLDOUT_0",
            "GOLD_HOLDOUT1_42",
            "SEALED_HOLDOUT2",
            "SEALED_HOLDOUT2_9",
            "UNSEEN_20000",
            "GOLD_BENCH_0",
            "",
        ):
            with self.assertRaises(ValueError):
                validate_search_seed_prefix(bad)

        # Even if allowed_prefixes is overridden, sealed holdouts remain blocked.
        with self.assertRaises(ValueError):
            validate_search_seed_prefix(
                "GOLD_HOLDOUT1_0", allowed_prefixes=("GOLD_HOLDOUT1_",)
            )

    def test_entry_calibration_gate(self) -> None:
        ok, reasons = check_entry_calibration_gate(
            {"b_red": 0.021, "b_plasma": 0.028},
            mean_pred_by_deck={"b_red": 0.28, "b_plasma": 0.26},
            target_rate_by_deck={"b_red": 0.27, "b_plasma": 0.27},
            max_ece=MAX_ENTRY_VAL_ECE_PWIN,
        )
        self.assertTrue(ok, reasons)

        bad_ok, bad_reasons = check_entry_calibration_gate(
            {"b_red": 0.021, "b_plasma": 0.1278},
            mean_pred_by_deck={"b_red": 0.28, "b_plasma": 0.152},
            target_rate_by_deck={"b_red": 0.27, "b_plasma": 0.273},
        )
        self.assertFalse(bad_ok)
        self.assertGreaterEqual(len(bad_reasons), 2)

    def test_paired_significance(self) -> None:
        base = [0] * 100
        cand = [1] * 20 + [0] * 80
        res = evaluate_paired_significance(base, cand, min_delta=0.05, z_threshold=1.645)
        self.assertTrue(res.passed)
        self.assertAlmostEqual(res.delta, 0.20, places=6)
        self.assertTrue(math.isfinite(res.z_score))


class TestBeliefMacroKLLoss(unittest.TestCase):
    def test_zero_kl_on_exact_match_and_positive_on_mismatch(self) -> None:
        pi_search = torch.tensor([[0.1, 0.6, 0.3]], dtype=torch.float32)
        exact_logits = torch.log(pi_search)
        loss_exact = belief_macro_kl_loss(exact_logits, pi_search)
        self.assertEqual(loss_exact.dtype, torch.float32)
        self.assertLess(float(loss_exact.item()), 1.0e-6)

        mismatch_logits = torch.tensor([[2.0, -1.0, 0.0]], dtype=torch.float32)
        loss_mismatch = belief_macro_kl_loss(mismatch_logits, pi_search)
        self.assertGreater(float(loss_mismatch.item()), 0.5)

    def test_strict_fp32_output_under_low_precision_inputs(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            logits = torch.tensor([[0.2, 0.8, -0.5]], dtype=dtype, requires_grad=True)
            pi_search = torch.tensor([[0.2, 0.5, 0.3]], dtype=dtype)
            loss = belief_macro_kl_loss(logits, pi_search)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_masked_illegal_actions_excluded_including_nan_inf(self) -> None:
        logits = torch.tensor(
            [[0.5, -0.5, float("nan"), float("inf")]],
            dtype=torch.float32,
            requires_grad=True,
        )
        pi_search = torch.tensor([[0.7, 0.3, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True, False, False]], dtype=torch.bool)
        loss = belief_macro_kl_loss(logits, pi_search, legal_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[0, 2].item()), 0.0)
        self.assertEqual(float(logits.grad[0, 3].item()), 0.0)

    def test_empty_mask_safety_and_gradient_flow(self) -> None:
        logits = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, requires_grad=True)
        pi_search = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[False, False, False]], dtype=torch.bool)
        loss = belief_macro_kl_loss(logits, pi_search, legal_mask=mask)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad.abs().sum().item()), 0.0)

        # Empty batch dimension safety.
        empty_logits = torch.zeros((0, 3), dtype=torch.float32, requires_grad=True)
        empty_pi = torch.zeros((0, 3), dtype=torch.float32)
        empty_loss = belief_macro_kl_loss(empty_logits, empty_pi)
        self.assertEqual(empty_loss.dtype, torch.float32)
        self.assertEqual(float(empty_loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
