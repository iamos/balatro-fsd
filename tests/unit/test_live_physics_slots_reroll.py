"""Phase-2 pure tests: live physics probe fallback, dense pointer slots, reroll guard."""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    SHOP_REROLL_CAP,
    ActionTranslator,
    StateTranslator,
    apply_shop_reroll_guard,
)
from balatro_fsd.strategy.combat_physics import (
    build_physics_summary_py,
    compute_physics_probe_py,
    estimate_boss_impact_py,
)
from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"


def _fixture_snapshot(name: str) -> dict[str, Any]:
    snap = copy.deepcopy(
        json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))["snapshot"]
    )
    snap.setdefault("interest_amount", 1)
    snap.setdefault("rental_rate", 3)
    return snap


def _joker(key: str = "j_joker", *, mult: float = 4.0, eternal: bool = False) -> dict[str, Any]:
    return {
        "index": 0,
        "sort_id": 1,
        "key": key,
        "name": key,
        "edition": None,
        "sell_cost": 2,
        "eternal": eternal,
        "perishable": False,
        "rental": False,
        "debuffed": False,
        "chips_val": 0.0,
        "mult_val": mult,
        "x_mult_val": 1.0,
        "is_scaling": False,
        "scaling_counter": 0.0,
        "perish_tally": 0.0,
    }


class PhysicsProbeFallbackTest(unittest.TestCase):
    def test_python_summary_matches_rust_physics_summary_json(self) -> None:
        if not hasattr(__import__("balatro_fsd._native", fromlist=["x"]), "physics_summary_json"):
            self.skipTest("native module unavailable")
        from balatro_fsd._native import physics_summary_json

        for name in ("selecting_hand", "shop", "pack_opening"):
            snap = _fixture_snapshot(name)
            native = physics_summary_json(json.dumps(snap), None)
            _hint, boss_detail = estimate_boss_impact_py(snap)
            py = build_physics_summary_py(
                snap, None, None, boss_detail, probe_detail=None
            )
            self.assertEqual(len(py), 64)
            for idx, (a, b) in enumerate(zip(native, py, strict=False)):
                self.assertTrue(
                    math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6),
                    f"{name}[{idx}]: rust={a} py={b}",
                )

    def test_probe_detail_fields_match_rust_summary_rules_and_clamp(self) -> None:
        snap = _fixture_snapshot("shop")
        _hint, boss_detail = estimate_boss_impact_py(snap)
        detail = {
            "base_score_mean": 0.5,
            "base_chips_mean": 0.25,
            "base_mult_mean": 0.125,
            "shop_delta_score_min": -0.2,
            "shop_delta_score_max": 0.4,
            "shop_delta_score_mean": 0.1,
            "shop_sell_required": True,
        }
        out = build_physics_summary_py(
            snap, None, None, boss_detail, probe_detail=detail
        )
        expected = [0.5, 0.25, 0.125, -0.2, 0.4, 0.1, 1.0]
        for offset, want in enumerate(expected):
            self.assertAlmostEqual(out[26 + offset], want, places=6)
        # Rust PhysicsSummary::set clamps to [-10, 10] and sanitizes non-finite to 0.
        detail_bad = {
            **detail,
            "base_score_mean": 99.0,
            "base_chips_mean": float("nan"),
            "shop_delta_score_min": -99.0,
        }
        out_bad = build_physics_summary_py(
            snap, None, None, boss_detail, probe_detail=detail_bad
        )
        self.assertEqual(out_bad[26], 10.0)
        self.assertEqual(out_bad[27], 0.0)
        self.assertEqual(out_bad[29], -10.0)

    def test_probe_fallback_nonzero_probe_and_delta_hints(self) -> None:
        snap = _fixture_snapshot("selecting_hand")
        snap["joker_limit"] = 5
        snap["jokers"] = [_joker(mult=4.0), _joker(key="j_eternal", mult=2.0, eternal=True)]
        snap["shop_items"] = [
            {
                "index": 0,
                "key": "c_fool",
                "name": "The Fool",
                "set": "Tarot",
                "cost": 3,
                "chips_val": 0.0,
                "mult_val": 0.0,
                "x_mult_val": 0.0,
                "edition": None,
            },
            {
                "index": 1,
                "key": "j_joker",
                "name": "Joker",
                "set": "Joker",
                "cost": 2,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "edition": None,
            },
        ]
        snap["pack_cards"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Joker",
                "set": "Joker",
                "cost": 2,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "edition": None,
            }
        ]
        hint, detail = compute_physics_probe_py(snap)
        self.assertGreater(detail["base_score_mean"], 0.0)
        self.assertGreater(detail["base_chips_mean"], 0.0)
        self.assertGreater(detail["base_mult_mean"], 0.0)
        # Removing a scoring held joker lowers score -> non-zero negative delta; eternal stays 0.
        self.assertNotEqual(hint["joker_drop_delta_score"][0], 0.0)
        self.assertEqual(hint["joker_drop_delta_score"][1], 0.0)
        self.assertNotEqual(hint["shop_delta_score"][1], 0.0)
        self.assertEqual(hint["shop_delta_score"][0], 0.0)
        self.assertNotEqual(hint["pack_delta_score"][0], 0.0)
        self.assertNotEqual(detail["shop_delta_score_mean"], 0.0)
        self.assertTrue(math.isfinite(detail["shop_delta_score_mean"]))
        _hint2, boss_detail = estimate_boss_impact_py(snap)
        ps = build_physics_summary_py(snap, None, None, boss_detail, probe_detail=detail)
        self.assertNotEqual(ps[26], 0.0)
        self.assertNotEqual(ps[27], 0.0)
        self.assertNotEqual(ps[28], 0.0)
        self.assertNotEqual(ps[29], 0.0)
        self.assertNotEqual(ps[30], 0.0)
        self.assertNotEqual(ps[31], 0.0)
        # jokers len=2 < joker_limit=5 -> shop_sell_required False
        self.assertEqual(ps[32], 0.0)
        # Full joker slots -> shop_sell_required True.
        snap_full = copy.deepcopy(snap)
        snap_full["jokers"] = [_joker(mult=4.0) for _ in range(5)]
        _h2, d2 = compute_physics_probe_py(snap_full)
        self.assertTrue(d2["shop_sell_required"])

    def test_physics_hint_fills_token_encoder_deltas_with_native_parity(self) -> None:
        try:
            import numpy as np
            from balatro_fsd._native import encode_entity_tokens_json

            from balatro_fsd.strategy.combat_physics import compute_physics_probe_py
            from balatro_fsd.training.token_encoder import TOKEN_GROUPS, encode_entity_tokens
        except ImportError:
            self.skipTest("numpy/native unavailable")
        snap = _fixture_snapshot("selecting_hand")
        snap["jokers"] = [_joker(mult=4.0)]
        snap["shop_items"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Joker",
                "set": "Joker",
                "cost": 2,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "edition": None,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
            }
        ]
        snap["pack_cards"] = [
            {
                "index": 0,
                "key": "j_joker",
                "name": "Joker",
                "set": "Joker",
                "cost": 2,
                "chips_val": 0.0,
                "mult_val": 4.0,
                "x_mult_val": 1.0,
                "edition": None,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
            }
        ]
        hint, _detail = compute_physics_probe_py(snap)
        self.assertNotEqual(hint["joker_drop_delta_score"][0], 0.0)
        self.assertNotEqual(hint["shop_delta_score"][0], 0.0)
        self.assertNotEqual(hint["pack_delta_score"][0], 0.0)
        py = encode_entity_tokens(
            snap, obs_version="v9_all_deck", physics=hint
        )
        rs_global, rs_group, rs_cat, rs_pad, _ = encode_entity_tokens_json(
            json.dumps(snap),
            None,
            None,
            "v9_all_deck",
            json.dumps(hint),
        )
        self.assertTrue(
            np.array_equal(
                np.asarray(py["global"], dtype=np.float32).view(np.uint32),
                np.asarray(rs_global, dtype=np.float32).view(np.uint32),
            )
        )
        py_grp = np.concatenate(
            [
                np.asarray(py["groups"][name], dtype=np.float32).reshape(-1)
                for name in TOKEN_GROUPS
            ]
        )
        self.assertTrue(
            np.array_equal(
                py_grp.view(np.uint32),
                np.asarray(rs_group, dtype=np.float32).view(np.uint32),
            )
        )
        self.assertNotEqual(float(py["groups"]["jokers"][0][11]), 0.0)
        self.assertNotEqual(float(py["groups"]["shop"][0][12]), 0.0)
        self.assertNotEqual(float(py["groups"]["pack"][0][11]), 0.0)


class DensePointerSlotsTest(unittest.TestCase):
    def test_pointer_legal_masks_reach_6th_joker_and_3rd_4th_consumable(self) -> None:
        jokers = []
        for i in range(7):
            j = _joker(key=f"j_{i}", eternal=(i == 1))
            j["index"] = i
            j["sort_id"] = i + 1
            jokers.append(j)
        consumables = []
        for i in range(4):
            c = {
                "index": i,
                "sort_id": 50 + i,
                "key": "c_strength" if i == 2 else "c_pluto",
                "name": "Strength" if i == 2 else "Pluto",
                "set": "Tarot" if i == 2 else "Planet",
                "sell_cost": 1,
            }
            consumables.append(c)
        snap = _fixture_snapshot("selecting_hand")
        snap.update(
            {
                "phase": "selecting_hand",
                "jokers": jokers,
                "joker_limit": 7,
                "consumables": consumables,
                "consumable_limit": 4,
            }
        )
        mask = {
            "phase": "selecting_hand",
            "can_select_blind": False,
            "can_skip_blind": False,
            "can_cash_out": False,
            "can_play_hand": False,
            "can_discard": False,
            "can_reroll": False,
            "can_next_round": False,
            "can_skip_pack": False,
            "can_reroll_boss": False,
            "buyable_shop_indices": [],
            "buy_and_use_choices": [],
            "redeemable_voucher_indices": [],
            "openable_booster_indices": [],
            "pickable_pack_indices": [],
            "pickable_pack_choices": [],
            "sellable_joker_indices": [0, 2, 3, 4, 5, 6],
            "sellable_consumable_indices": [0, 1, 2, 3],
            "usable_consumable_indices": [0, 1, 2, 3],
            "usable_consumable_choices": [
                {"index": i, "targets": None} for i in range(4)
            ],
        }
        amask = [False] * 36
        at_mask, ent_mask = _pointer_legal_masks(snap, amask, mask)
        self.assertTrue(at_mask[13])
        # Joker slots 17..23; eternal index 1 excluded.
        self.assertEqual(
            [s for s in range(17, 27) if ent_mask[13][s]],
            [17, 19, 20, 21, 22, 23],
        )
        self.assertTrue(at_mask[14])
        self.assertEqual(
            [s for s in range(27, 31) if ent_mask[14][s]], [27, 28, 29, 30]
        )
        self.assertTrue(at_mask[15])
        self.assertEqual(
            [s for s in range(27, 31) if ent_mask[15][s]], [27, 28, 29, 30]
        )

    def test_adapter_translates_6th_joker_and_3rd_4th_consumable(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _bcard, _joker_blueprint

        hand = [
            _bcard(
                f"H_{rank}",
                sort_id=10 + i,
                set_name="DEFAULT",
                label="Base Card",
                suit_letter="H",
                rank_letter=rank,
                cost={"sell": 1, "buy": 1},
            )
            for i, rank in enumerate(("A", "K", "Q", "J", "T"))
        ]
        jokers = [
            _joker_blueprint(sort_id=20 + i) for i in range(7)
        ]
        consumables = [
            _bcard("c_strength", sort_id=40, set_name="TAROT", label="Strength"),
            _bcard("c_pluto", sort_id=41, set_name="PLANET", label="Pluto"),
            _bcard("c_tower", sort_id=42, set_name="TAROT", label="Tower"),
            _bcard("c_jupiter", sort_id=43, set_name="PLANET", label="Jupiter"),
        ]
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=jokers,
            consumables=consumables,
            joker_limit=7,
            consumable_limit=4,
        )
        snap, mask = StateTranslator().translate(gs)
        self.assertEqual(len(snap["jokers"]), 7)
        self.assertEqual(len(snap["consumables"]), 4)
        self.assertIn(6, mask["sellable_joker_indices"])
        self.assertEqual(
            [c["index"] for c in mask["usable_consumable_choices"]], [0, 1, 2, 3]
        )
        translator = ActionTranslator()
        self.assertEqual(
            translator.translate_one(
                ["SellCard", "jokers", 6], snapshot=snap, mask=mask
            ).as_tuple(),
            ("sell", {"joker": 6}),
        )
        self.assertEqual(
            translator.translate_one(
                ["SellCard", "consumables", 3], snapshot=snap, mask=mask
            ).as_tuple(),
            ("sell", {"consumable": 3}),
        )
        self.assertEqual(
            translator.translate_one(
                ["UseConsumable", 2, [1]], snapshot=snap, mask=mask
            ).as_tuple(),
            ("use", {"consumable": 2, "cards": [1]}),
        )
        self.assertEqual(
            translator.translate_one(
                ["UseConsumable", 3, None], snapshot=snap, mask=mask
            ).as_tuple(),
            ("use", {"consumable": 3}),
        )


class ShopRerollGuardHelperTest(unittest.TestCase):
    def test_guard_forces_next_round_at_safety_bound_only_in_shop(self) -> None:
        self.assertEqual(SHOP_REROLL_CAP, 64)
        act, overridden = apply_shop_reroll_guard(
            ["Reroll"], phase="shop", rerolls_this_shop=0
        )
        self.assertEqual(act, ["Reroll"])
        self.assertFalse(overridden)
        # Artificial 3-reroll cap removed: 3 rerolls still allow Reroll.
        act, overridden = apply_shop_reroll_guard(
            ["Reroll"], phase="shop", rerolls_this_shop=3
        )
        self.assertEqual(act, ["Reroll"])
        self.assertFalse(overridden)
        act, overridden = apply_shop_reroll_guard(
            ["Reroll"], phase="shop", rerolls_this_shop=SHOP_REROLL_CAP - 1
        )
        self.assertEqual(act, ["Reroll"])
        self.assertFalse(overridden)
        act, overridden = apply_shop_reroll_guard(
            ["Reroll"], phase="shop", rerolls_this_shop=SHOP_REROLL_CAP
        )
        self.assertEqual(act, ["NextRound"])
        self.assertTrue(overridden)
        act, overridden = apply_shop_reroll_guard(
            ["Reroll"], phase="selecting_hand", rerolls_this_shop=SHOP_REROLL_CAP + 5
        )
        self.assertEqual(act, ["Reroll"])
        self.assertFalse(overridden)
        act, overridden = apply_shop_reroll_guard(
            ["BuyCard", 0], phase="shop", rerolls_this_shop=SHOP_REROLL_CAP
        )
        self.assertEqual(act, ["BuyCard", 0])
        self.assertFalse(overridden)


if __name__ == "__main__":
    unittest.main()
