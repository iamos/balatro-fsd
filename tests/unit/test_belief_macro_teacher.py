"""CPU-only unit tests for the Belief-Aware Macro Value Teacher driver & CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from balatro_fsd.search.belief_macro_spec import (
    MIN_BELIEF_SAMPLES,
    POINTER_ACT_BUY_SHOP_ITEM,
    POINTER_ACT_DISCARD_SUBSET,
    POINTER_ACT_PICK_PACK_ITEM,
    POINTER_ACT_PLAY_SUBSET,
    POINTER_ACT_REROLL_BOSS,
    POINTER_ACT_REROLL_SHOP,
    POINTER_ACT_SELL_JOKER,
    POINTER_ACT_SKIP_BLIND,
    POINTER_ACT_SKIP_PACK,
)
from balatro_fsd.search.belief_macro_teacher import (
    BeliefMacroTeacherConfig,
    BeliefMacroTeacherDriver,
    apply_optional_platt_calibration,
    filter_macro_branch_from_snapshot,
    generate_paired_belief_seeds,
    save_belief_macro_records_jsonl,
    save_belief_macro_records_npz,
)
from balatro_fsd.strategy.native_pool import NUM_POINTER_ACTION_TYPES


class _MockPool:
    def __init__(self, scores_by_action: dict[int, float]) -> None:
        self._scores_by_action = dict(scores_by_action)
        self._next_id = 1
        self._pending: list[tuple[int, dict[str, Any]]] = []
        self._active = False

    @property
    def pending_len(self) -> int:
        return len(self._pending)

    def enqueue_task(self, task: dict[str, Any]) -> int:
        tid = self._next_id
        self._next_id += 1
        self._pending.append((tid, task))
        return tid

    def initial_fill(self) -> SimpleNamespace:
        self._active = len(self._pending) > 0
        return SimpleNamespace(completed=[], active_slots=len(self._pending))

    def step_and_refill(self, _decoded: Any) -> SimpleNamespace:
        completed: list[tuple[int, int, int, int, float, float, int]] = []
        for tid, task in self._pending:
            act_type = int(task["action_types"][0])
            base_score = self._scores_by_action[act_type]
            completed.extend(
                (tid, 0, k, 2, float(base_score), 0.0, 0)
                for k in range(int(task["worlds_per_candidate"]))
            )
        self._pending.clear()
        self._active = False
        return SimpleNamespace(completed=completed, active_slots=0)


class _MockPoolCls:
    def __init__(self) -> None:
        self.tasks: list[dict[str, Any]] = []

    def create_snapshot_task(
        self,
        snapshot_json: str,
        mode: str,
        action_types: np.ndarray,
        entity_slots: np.ndarray,
        card_masks: np.ndarray,
        target_masks: np.ndarray,
        max_candidates: int,
        worlds_per_candidate: int,
        max_play_actions: int,
        max_steps: int,
        budget_ms: float,
        seed_index: int,
        decision_index: int,
        inflection_idx: int,
        world_seeds: list[str],
    ) -> dict[str, Any]:
        spec = {
            "snapshot_json": snapshot_json,
            "mode": mode,
            "action_types": action_types.copy(),
            "entity_slots": entity_slots.copy(),
            "card_masks": card_masks.copy(),
            "target_masks": target_masks.copy(),
            "max_candidates": max_candidates,
            "worlds_per_candidate": worlds_per_candidate,
            "max_play_actions": max_play_actions,
            "max_steps": max_steps,
            "budget_ms": budget_ms,
            "seed_index": seed_index,
            "decision_index": decision_index,
            "inflection_idx": inflection_idx,
            "world_seeds": list(world_seeds),
        }
        self.tasks.append(spec)
        return spec


class _MockAdapter:
    def __init__(self, scores_by_action: dict[int, float]) -> None:
        self.pool = _MockPool(scores_by_action)
        self.obs_buffers: dict[str, Any] = {"dummy": np.zeros((1,), dtype=np.float32)}

    def initial_fill(self) -> SimpleNamespace:
        return self.pool.initial_fill()

    def step_and_refill(self, decoded: Any) -> SimpleNamespace:
        return self.pool.step_and_refill(decoded)


class TestBeliefMacroTeacher(unittest.TestCase):
    def _passing_ece(self) -> dict[str, float]:
        return {"b_red": 0.018, "b_plasma": 0.025, "b_black": 0.022}

    def test_seed_isolation_and_belief_k(self) -> None:
        seeds = generate_paired_belief_seeds("EXIT_TRAIN_42", "abc123", MIN_BELIEF_SAMPLES)
        self.assertEqual(len(seeds), MIN_BELIEF_SAMPLES)
        self.assertEqual(len(set(seeds)), MIN_BELIEF_SAMPLES)
        self.assertNotIn("EXIT_TRAIN_42", seeds)

        for bad in ("GOLD_HOLDOUT_0", "SEALED_HOLDOUT2_1", "GOLD_BENCH_0"):
            with self.assertRaises(ValueError):
                generate_paired_belief_seeds(bad, "abc123", MIN_BELIEF_SAMPLES)

        with self.assertRaises(ValueError):
            generate_paired_belief_seeds("EXIT_TRAIN_0", "abc123", MIN_BELIEF_SAMPLES - 1)
        with self.assertRaises(ValueError):
            BeliefMacroTeacherConfig(belief_k=8)
        with self.assertRaises(ValueError):
            BeliefMacroTeacherConfig(horizon_antes=4)

    def test_entry_calibration_gate(self) -> None:
        with self.assertRaises(ValueError):
            BeliefMacroTeacherDriver(
                BeliefMacroTeacherConfig(),
                val_ece_by_deck={"b_red": 0.02, "b_plasma": 0.031},
            )
        driver = BeliefMacroTeacherDriver(
            BeliefMacroTeacherConfig(),
            val_ece_by_deck=self._passing_ece(),
        )
        self.assertEqual(driver.config.mode_string, "macro_antes:1")

    def test_branch_filtering(self) -> None:
        cat_shop, _ = filter_macro_branch_from_snapshot(
            {"phase": "shop", "ante": 2, "dollars": 12},
            legal_action_types=[POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_REROLL_SHOP],
        )
        self.assertIn(cat_shop, ("shop_buy_sell_reroll", "interest_preservation"))

        cat_pack, _ = filter_macro_branch_from_snapshot(
            {"phase": "pack_opening", "ante": 2},
            legal_action_types=[POINTER_ACT_PICK_PACK_ITEM, POINTER_ACT_SKIP_PACK],
        )
        self.assertEqual(cat_pack, "booster_pack")

        cat_skip, _ = filter_macro_branch_from_snapshot(
            {"phase": "blind_select", "ante": 1},
            legal_action_types=[POINTER_ACT_SKIP_BLIND],
        )
        self.assertEqual(cat_skip, "blind_skip")

        cat_swap, _ = filter_macro_branch_from_snapshot(
            {"phase": "shop", "ante": 3, "joker_count": 5, "joker_limit": 5},
            legal_action_types=[POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_SELL_JOKER],
        )
        self.assertEqual(cat_swap, "joker_swap")

        cat_boss, _ = filter_macro_branch_from_snapshot(
            {"phase": "blind_select", "ante": 4, "is_boss_blind": True},
            legal_action_types=[POINTER_ACT_REROLL_BOSS, POINTER_ACT_SKIP_BLIND],
        )
        self.assertEqual(cat_boss, "boss_counterplay")

        cat_subset, _ = filter_macro_branch_from_snapshot(
            {"phase": "selecting_hand", "ante": 1},
            legal_action_types=[POINTER_ACT_PLAY_SUBSET, POINTER_ACT_DISCARD_SUBSET],
        )
        self.assertIsNone(cat_subset)

    def test_optional_platt_calibration(self) -> None:
        self.assertAlmostEqual(apply_optional_platt_calibration(0.4), 0.4, places=6)
        boosted = apply_optional_platt_calibration(0.4, platt_a=1.0, platt_b=1.0)
        self.assertGreater(boosted, 0.4)
        self.assertLessEqual(boosted, 1.0)
        with self.assertRaises(ValueError):
            apply_optional_platt_calibration(0.4, platt_a=1.0, platt_b=None)

    def test_mock_pool_end_to_end_and_roundtrip(self) -> None:
        cfg = BeliefMacroTeacherConfig(
            horizon_antes=2,
            belief_k=16,
            temperature=0.05,
            platt_a=1.0,
            platt_b=0.25,
        )
        pool_cls = _MockPoolCls()
        adapter = _MockAdapter(
            {POINTER_ACT_BUY_SHOP_ITEM: 0.72, POINTER_ACT_REROLL_SHOP: 0.35}
        )
        driver = BeliefMacroTeacherDriver(
            cfg,
            val_ece_by_deck=self._passing_ece(),
            pool_adapter=adapter,
            pool_cls=pool_cls,
        )
        snap = json.dumps(
            {
                "phase": "shop",
                "ante": 3,
                "round_num": 7,
                "dollars": 18,
                "deck": "b_red",
                "stake": 8,
            }
        )
        legal = [POINTER_ACT_BUY_SHOP_ITEM, POINTER_ACT_REROLL_SHOP]
        rec = driver.evaluate_snapshot(
            seed="EXIT_TRAIN_101",
            snapshot_json=snap,
            legal_action_types=legal,
            candidate_actions=[
                {"action_type": POINTER_ACT_BUY_SHOP_ITEM, "entity_slot": 1},
                {"action_type": POINTER_ACT_REROLL_SHOP, "entity_slot": 0},
                {"action_type": POINTER_ACT_SKIP_BLIND, "entity_slot": 0},
            ],
            leaf_evaluator=lambda _obs: {"actions": np.zeros((1,), dtype=np.uint8)},
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(len(pool_cls.tasks), 2)
        for task in pool_cls.tasks:
            self.assertEqual(task["mode"], "macro_antes:2")
            self.assertEqual(task["worlds_per_candidate"], 16)
            self.assertEqual(len(task["world_seeds"]), 16)
            self.assertNotIn("EXIT_TRAIN_101", task["world_seeds"])

        self.assertEqual(len(rec.pi_search), NUM_POINTER_ACTION_TYPES)
        self.assertAlmostEqual(sum(rec.pi_search), 1.0, places=6)
        self.assertGreaterEqual(rec.v_search, 0.0)
        self.assertLessEqual(rec.v_search, 1.0)
        self.assertGreater(
            rec.pi_search[POINTER_ACT_BUY_SHOP_ITEM],
            rec.pi_search[POINTER_ACT_REROLL_SHOP],
        )
        for idx in range(NUM_POINTER_ACTION_TYPES):
            if idx not in legal:
                self.assertEqual(rec.pi_search[idx], 0.0)

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "records.jsonl"
            npath = Path(td) / "records.npz"
            save_belief_macro_records_jsonl(jpath, [rec])
            save_belief_macro_records_npz(npath, [rec])
            lines = jpath.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            loaded_json = json.loads(lines[0])
            self.assertEqual(loaded_json["seed"], "EXIT_TRAIN_101")
            data = np.load(npath)
            self.assertEqual(data["pi_search"].shape, (1, NUM_POINTER_ACTION_TYPES))
            self.assertAlmostEqual(float(data["pi_search"].sum()), 1.0, places=6)

    def test_cli_blocks_holdout_and_high_ece(self) -> None:
        script = str(Path("scripts/run_belief_macro_teacher.py"))
        with tempfile.TemporaryDirectory() as td:
            cal_ok = Path(td) / "cal_ok.json"
            cal_bad = Path(td) / "cal_bad.json"
            cal_ok.write_text(
                json.dumps({"val_ece_by_deck": self._passing_ece()}), encoding="utf-8"
            )
            cal_bad.write_text(
                json.dumps({"val_ece_by_deck": {"b_red": 0.04}}), encoding="utf-8"
            )
            ok = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--seed-prefix",
                    "EXIT_TRAIN_",
                    "--num-seeds",
                    "2",
                    "--calibration-json",
                    str(cal_ok),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, msg=ok.stderr)

            bad_ece = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--seed-prefix",
                    "EXIT_TRAIN_",
                    "--calibration-json",
                    str(cal_bad),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_ece.returncode, 0)

            bad_seed = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--seed-prefix",
                    "GOLD_HOLDOUT_",
                    "--calibration-json",
                    str(cal_ok),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_seed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
