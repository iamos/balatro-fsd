"""Regression tests for 15-deck edge-case fixes in Python/native token plumbing."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from balatro_fsd._native import (
        NativeEvalArena,
        encode_entity_tokens_json,
        estimate_boss_impact_json,
        hybrid_obs_dim,
    )

    from balatro_fsd.training.token_encoder import (
        ENTITY_SLOTS,
        NUM_CAT_FIELDS,
        TOKEN_SEQ_LEN,
        _interest_for_dollars,
        _interest_loss_if_bought,
        encode_entity_tokens,
    )

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "selecting_hand.json"
FIXTURE_SHOP = REPO / "tests" / "fixtures" / "shop.json"


def _snapshot() -> dict:
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return payload["snapshot"]


def _flat_groups(tok: dict) -> np.ndarray:
    from balatro_fsd.training.token_encoder import TOKEN_GROUPS

    return np.concatenate(
        [
            np.asarray(tok["groups"][name], dtype=np.float32).reshape(-1)
            for name in TOKEN_GROUPS
        ]
    )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class AllDeckPythonRegressionTest(unittest.TestCase):
    def _assert_native_parity(
        self,
        snap: dict,
        *,
        obs_version: str = "v9_all_deck",
        combat: dict | None = None,
        physics: dict | None = None,
        solver_feats: list[float] | None = None,
    ) -> dict:
        boss_json = estimate_boss_impact_json(json.dumps(snap))
        py = encode_entity_tokens(
            snap,
            combat=combat,
            boss_impact=json.loads(boss_json),
            obs_version=obs_version,
            physics=physics,
            solver_feats=solver_feats,
        )
        rs_global, rs_group, rs_cat, rs_pad, _ = encode_entity_tokens_json(
            json.dumps(snap),
            json.dumps(combat) if combat is not None else None,
            boss_json,
            obs_version,
            json.dumps(physics) if physics is not None else None,
        )
        py_g = np.asarray(py["global"], dtype=np.float32)
        rs_g = np.asarray(rs_global, dtype=np.float32)
        self.assertEqual(py_g.shape, rs_g.shape)
        self.assertTrue(np.array_equal(py_g.view(np.uint32), rs_g.view(np.uint32)))
        py_grp = _flat_groups(py)
        rs_grp = np.asarray(rs_group, dtype=np.float32)
        self.assertTrue(np.array_equal(py_grp.view(np.uint32), rs_grp.view(np.uint32)))
        self.assertTrue(
            np.array_equal(
                np.asarray(py["cat_ids"], dtype=np.int64).reshape(-1),
                np.asarray(rs_cat, dtype=np.int64),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.asarray(py["pad_mask"], dtype=bool),
                np.asarray(rs_pad, dtype=bool),
            )
        )
        return py

    def test_p0_2_stone_card_token_mask_python_rust_parity(self) -> None:
        snap = _snapshot()
        snap["hand"].append(
            {
                "index": len(snap["hand"]),
                "sort_id": 999,
                "rank": "Ace",
                "suit": "Spades",
                "enhancement": "m_stone",
                "edition": None,
                "seal": None,
                "debuffed": False,
                "forced_selection": False,
                "base_chips": 50.0,
            }
        )
        out = self._assert_native_parity(snap)
        slot = len(snap["hand"]) - 1
        hand_group = out["groups"]["hand"][slot]
        self.assertEqual(hand_group[0], 0.0)
        self.assertEqual(hand_group[1:5], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(hand_group[5], 1.0, places=6)
        cats = np.asarray(out["cat_ids"], dtype=np.int64).reshape(ENTITY_SLOTS, NUM_CAT_FIELDS)
        self.assertEqual(int(cats[slot, 2]), 0)
        self.assertEqual(int(cats[slot, 3]), 0)
        self.assertEqual(int(cats[slot, 5]), 6)

    def test_p2_4_combat_arg_populates_solver_features_and_parity(self) -> None:
        snap = _snapshot()
        combat = {
            "expected_score": 1500.0,
            "clears_blind": True,
            "hand_type": "Flush",
            "best_discard_ev": 100.0,
            "discard_upgrade_prob": 0.25,
            "best_chips": 1200.0,
            "best_mult": 32.0,
        }
        out = self._assert_native_parity(snap, combat=combat)
        g = out["global"]
        self.assertGreater(g[177], 0.0)
        self.assertGreater(g[178], 0.0)
        self.assertGreater(g[179], 0.0)

    def test_p2_14_v9_rule_scalars_are_finite_and_clamped(self) -> None:
        snap = _snapshot()
        snap.update(
            {
                "back": "b_plasma",
                "ante_scaling": 1e308,
                "money_per_hand": 100,
                "money_per_discard": 100,
            }
        )
        out = self._assert_native_parity(snap)
        g = np.asarray(out["global"], dtype=np.float32)
        self.assertTrue(np.isfinite(g).all())
        self.assertEqual(float(g[190 + 16]), 4.0)
        self.assertEqual(float(g[190 + 17]), 2.0)
        self.assertEqual(float(g[190 + 18]), 4.0)

    def test_p2_15_interest_cap_matches_engine_f64_formula(self) -> None:
        snap = json.loads(FIXTURE_SHOP.read_text(encoding="utf-8"))["snapshot"]
        snap.update(
            {
                "no_interest": False,
                "interest_amount": 1,
                "interest_cap": 7,
                "dollars": 10,
                "shop_items": [
                    {
                        **snap["shop_items"][0],
                        "cost": 5,
                        "rental": False,
                    }
                ],
            }
        )
        self.assertAlmostEqual(_interest_for_dollars(snap, 10), 1.4, places=12)
        self.assertAlmostEqual(_interest_for_dollars(snap, 5), 1.0, places=12)
        self.assertAlmostEqual(_interest_loss_if_bought(snap, 5), 0.4, places=12)
        out = self._assert_native_parity(
            snap,
            obs_version="v8_physics",
            physics={
                "shop_delta_score": [0.0] * 8,
                "shop_delta_chips": [0.0] * 8,
                "shop_delta_mult": [0.0] * 8,
            },
        )
        self.assertAlmostEqual(float(out["groups"]["shop"][0][15]), 0.4, places=5)

    def test_p0_3_cli_and_native_v9_deck_plumbing(self) -> None:
        from balatro_fsd.training.obs_versions import OBS_VERSION_CHOICES

        self.assertIn("v9_all_deck", OBS_VERSION_CHOICES)
        for rel in (
            "scripts/train_token_ppo.py",
            "scripts/eval_token_transformer.py",
            "scripts/audit_resolver_ceiling_pointer.py",
        ):
            source = (REPO / rel).read_text(encoding="utf-8")
            if rel == "scripts/train_token_ppo.py":
                source += "\n" + (REPO / "src/balatro_fsd/training/cli_parser.py").read_text(
                    encoding="utf-8"
                )
            self.assertIn("from balatro_fsd.training.obs_versions import", source, rel)
            self.assertIn("choices=OBS_VERSION_", source, rel)
            self.assertNotRegex(
                source,
                re.compile(r"choices=\[[^\]]*\"v9_all_deck\"[^\]]*\]", re.S),
                rel,
            )
            self.assertIn('"--deck"', source, rel)
            self.assertIn('"--back"', source, rel)
        train = (
            REPO / "src/balatro_fsd/training/native_collector.py"
        ).read_text(encoding="utf-8")
        self.assertIn("deck=self.deck", train)
        self.assertIn("back=self.back", train)
        shared = (REPO / "src/balatro_fsd/training/shared_ring.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('config.get("deck"', shared)
        self.assertIn('config.get("back")', shared)

        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="ALL_DECK_P03_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=200,
            num_macro_actions=36,
            stop_on_win=False,
            obs_version="v9_all_deck",
            deck="b_plasma",
        )
        obs = np.empty((1, hybrid_obs_dim()), dtype=np.float32)
        masks = np.empty((1, 36), dtype=np.uint8)
        self.assertEqual(int(arena.write_batch_into(obs, masks)), 1)
        g = np.empty((1, 211), dtype=np.float32)
        grp = np.empty((1, 825), dtype=np.float32)
        cat = np.empty((1, ENTITY_SLOTS * NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.assertEqual(int(arena.write_token_batch_into(g, grp, cat, pad)), 1)
        self.assertTrue(np.isfinite(obs).all())
        self.assertTrue(np.isfinite(g).all())
        self.assertTrue(math.isfinite(float(g.sum())))


if __name__ == "__main__":
    unittest.main()
