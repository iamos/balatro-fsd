"""Tests for the `v8_physics` entity-token layout (Step 1)."""

from __future__ import annotations

import importlib.util
import json
import math
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

from balatro_fsd._native import (  # noqa: E402
    NativeEvalArena,
    NativeHybridVecEnv,
    encode_entity_tokens_json,
    estimate_boss_impact_json,
    hybrid_obs_dim,
)

from balatro_fsd.training.encoder import (  # noqa: E402
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_FLAT_DIM_V8,
    GROUP_MAX_SLOTS,
    POKER_HAND_NAMES,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    V9_DECK_KEYS,
    encode_entity_tokens,
    global_token_dim_for_version,
    group_dims_for_version,
    normalize_obs_version,
)

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _sample_snapshot() -> dict:
    snap = json.loads((FIXTURES_DIR / "selecting_hand.json").read_text(encoding="utf-8"))[
        "snapshot"
    ]
    snap = dict(snap)
    snap.update(
        {
            "phase": "selecting_hand",
            "ante": 4,
            "round": 7,
            "stake": 8,
            "dollars": 27,
            "interest_cap": 25,
            "chips": 100.0,
            "blind_chips": 1000.0,
            "hands_left": 2,
            "joker_limit": 5,
            "consumable_limit": 2,
            "blind": {
                "key": "bl_wall",
                "name": "The Wall",
                "slot": "Boss",
                "chips_required": 0.0,
                "is_boss": True,
                "disabled": False,
            },
            "blind_on_deck": "Boss",
            "upcoming_boss_key": "bl_final_vessel",
            "jokers": [
                {
                    "index": 0,
                    "sort_id": 1,
                    "key": "j_joker",
                    "name": "Joker",
                    "edition": None,
                    "sell_cost": 2,
                    "chips_val": 0.0,
                    "mult_val": 4.0,
                    "x_mult_val": 1.0,
                    "is_scaling": False,
                    "scaling_counter": 0.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "debuffed": False,
                    "perish_tally": 0.0,
                },
                {
                    "index": 1,
                    "sort_id": 2,
                    "key": "j_greedy_joker",
                    "name": "Greedy Joker",
                    "edition": None,
                    "sell_cost": 4,
                    "chips_val": 0.0,
                    "mult_val": 3.0,
                    "x_mult_val": 1.0,
                    "is_scaling": False,
                    "scaling_counter": 0.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "debuffed": False,
                    "perish_tally": 0.0,
                },
            ],
            "consumables": [
                {
                    "index": 0,
                    "sort_id": 3,
                    "key": "c_hermit",
                    "name": "The Hermit",
                    "set": "Tarot",
                    "sell_cost": 2,
                }
            ],
            "shop_items": [
                {
                    "index": 0,
                    "key": "j_joker",
                    "name": "Joker",
                    "set": "Joker",
                    "cost": 5,
                    "edition": None,
                    "mult_val": 4.0,
                    "x_mult_val": 1.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "perish_tally": 0.0,
                },
                {
                    "index": 1,
                    "key": "j_credit_card",
                    "name": "Credit Card",
                    "set": "Joker",
                    "cost": 2,
                    "edition": None,
                    "x_mult_val": 1.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "perish_tally": 0.0,
                },
            ],
            "shop_vouchers": [],
            "shop_boosters": [],
            "pack_cards": [
                {
                    "index": 0,
                    "key": "j_joker",
                    "name": "Joker",
                    "set": "Joker",
                    "cost": 0,
                    "edition": None,
                    "mult_val": 4.0,
                    "x_mult_val": 1.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "perish_tally": 0.0,
                }
            ],
        }
    )
    snap["poker_hands"] = [
        {
            "name": name,
            "level": 1 + (i % 3),
            "chips": float(10 + 5 * i),
            "mult": float(2 + i),
            "played": i,
        }
        for i, name in enumerate(POKER_HAND_NAMES)
    ]
    ds = dict(snap.get("deck_summary") or {})
    ds.update(
        {
            "full_enhancement_counts": [1, 2, 3, 0, 1, 0, 2, 0],
            "full_seal_counts": [1, 0, 2, 1],
            "full_edition_counts": [0, 2, 1, 1],
            "remaining_enhancement_counts": [0, 1, 2, 0, 0, 0, 1, 0],
            "remaining_seal_counts": [0, 0, 1, 1],
            "remaining_edition_counts": [0, 1, 0, 1],
        }
    )
    snap["deck_summary"] = ds
    snap["deck_total"] = 52
    snap["deck_remaining"] = 26
    return snap


def _physics() -> dict:
    return {
        "joker_drop_delta_score": [-0.4, -0.2],
        "joker_drop_delta_chips": [0.1, 0.0],
        "joker_drop_delta_mult": [0.2, 0.05],
        "shop_delta_score": [0.5, 0.0],
        "shop_delta_chips": [0.25, 0.0],
        "shop_delta_mult": [0.75, 0.0],
        "pack_delta_score": [0.3],
        "pack_delta_chips": [0.1],
        "pack_delta_mult": [0.2],
    }


def _encode_py(snap: dict, combat: dict | None, physics: dict | None, version: str = "v8_physics"):
    obs_vec, _ = encode_hybrid_obs_and_mask(snap, {}, combat)
    obs_arr = np.asarray(obs_vec, dtype=np.float32)
    boss_impact = json.loads(estimate_boss_impact_json(json.dumps(snap)))
    return encode_entity_tokens(
        snap,
        global_feats=obs_arr[:GLOBAL_DIM],
        solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
        combat=combat,
        boss_impact=boss_impact,
        obs_version=version,
        physics=physics,
    )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class V8PhysicsLayoutTest(unittest.TestCase):
    def test_v8_layout_dimensions(self) -> None:
        self.assertEqual(normalize_obs_version("v7"), "v7")
        self.assertEqual(normalize_obs_version("entity_token_v7"), "v7")
        self.assertEqual(normalize_obs_version("v8_physics"), "v8_physics")
        self.assertEqual(normalize_obs_version("entity_token_v8_physics"), "v8_physics")
        self.assertEqual(normalize_obs_version("v9_all_deck"), "v9_all_deck")
        self.assertEqual(normalize_obs_version("entity_token_v9_all_deck"), "v9_all_deck")
        self.assertEqual(normalize_obs_version("v9"), "v9_all_deck")
        self.assertEqual(normalize_obs_version("v11"), "v11_zero_drop_p2")
        with self.assertRaises(ValueError):
            normalize_obs_version("v12")
        self.assertEqual(GLOBAL_TOKEN_DIM, 186)
        self.assertEqual(GLOBAL_TOKEN_DIM_V8, 190)
        self.assertEqual(GLOBAL_TOKEN_DIM_V9, 211)
        self.assertEqual(TOKEN_SEQ_LEN, 49)
        self.assertEqual(ENTITY_SLOTS, 48)
        self.assertEqual(
            GROUP_DIMS,
            {
                "hand": 8,
                "jokers": 11,
                "consumables": 1,
                "shop": 12,
                "pack": 11,
                "boss": 64,
                "hand_levels": 60,
                "deck_summary": 68,
                "vouchers": 33,
                "tags": 48,
            },
        )
        self.assertEqual(
            GROUP_DIMS_V8,
            {
                "hand": 8,
                "jokers": 15,
                "consumables": 1,
                "shop": 16,
                "pack": 15,
                "boss": 75,
                "hand_levels": 84,
                "deck_summary": 100,
                "vouchers": 33,
                "tags": 48,
            },
        )
        self.assertEqual(GROUP_FLAT_DIM_V8, 825)
        out = encode_entity_tokens(_sample_snapshot(), obs_version="v8_physics", physics=_physics())
        self.assertEqual(len(out["global"]), 190)
        self.assertEqual(len(out["pad_mask"]), 49)
        for name in TOKEN_GROUPS:
            self.assertEqual(len(out["groups"][name][0]), GROUP_DIMS_V8[name], f"{name} dim")
            self.assertEqual(len(out["groups"][name]), GROUP_MAX_SLOTS[name])

    def test_economy_pack_ghost_spectral_and_ante_scaling_parity(self) -> None:
        from balatro_fsd.training.token_encoder import (
            SUBTYPE_JOKER,
            SUBTYPE_PLAYING_CARD,
            SUBTYPE_SPECTRAL,
            SUBTYPE_TAROT,
            _boss_target_chips,
            _interest_held,
            _interest_loss_if_bought,
        )

        snap = _sample_snapshot()
        snap["dollars"] = 27
        snap["interest_cap"] = 25
        snap["ante_scaling"] = 2.0
        base_shop = dict(snap["shop_items"][0])
        snap["shop_items"] = [
            dict(base_shop, key="j_joker", set="Joker", cost=5, rental=False),
            dict(base_shop, key="j_joker", set="Joker", cost=5, rental=True),
            dict(base_shop, key="c_familiar", set=""),
            dict(base_shop, key="c_fool", set="   "),
        ]
        snap["pack_cards"] = [
            {
                "index": 0,
                "key": "S_A",
                "name": "Ace of Spades",
                "set": "Default",
                "cost": 0,
                "edition": None,
                "rank": "Ace",
                "suit": "Spades",
                "base_chips": 11.0,
                "is_playing_card": True,
            }
        ]
        assert _interest_held(snap) == 5.0
        assert _interest_loss_if_bought(snap, 5) == 1.0
        assert _interest_loss_if_bought(snap, 5, True) == 2.0
        assert _interest_loss_if_bought(snap, 2) == 0.0
        assert _boss_target_chips(snap, 3, "bl_wall", None) == 2.0 * _boss_target_chips(
            dict(snap, ante_scaling=1.0), 3, "bl_wall", None
        )
        obs_vec, _ = encode_hybrid_obs_and_mask(snap, {}, None)
        obs_arr = np.asarray(obs_vec, dtype=np.float32)
        boss_impact = json.loads(estimate_boss_impact_json(json.dumps(snap)))
        out = encode_entity_tokens(
            snap,
            obs_version="v8_physics",
            combat=None,
            boss_impact=boss_impact,
            physics={
                "shop_delta_score": [0.0, 0.0, 0.0, 0.0],
                "shop_delta_chips": [0.0, 0.0, 0.0, 0.0],
                "shop_delta_mult": [0.0, 0.0, 0.0, 0.0],
            },
            global_feats=obs_arr[:GLOBAL_DIM],
            solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
        )
        self.assertAlmostEqual(out["global"][188], 1.0, places=6)
        self.assertAlmostEqual(out["groups"]["shop"][0][15], 1.0, places=6)
        self.assertAlmostEqual(out["groups"]["shop"][1][15], 2.0, places=6)
        shop_cats = out["cat_ids"][16 + 10 + 4 : 16 + 10 + 4 + 4]
        self.assertEqual(
            [row[1] for row in shop_cats],
            [SUBTYPE_JOKER, SUBTYPE_JOKER, SUBTYPE_SPECTRAL, SUBTYPE_TAROT],
        )
        pack = out["groups"]["pack"][0]
        self.assertAlmostEqual(pack[0], 1.0, places=6)
        self.assertEqual(pack[1:5], [0.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(pack[5], 11.0 / 50.0, places=6)
        self.assertEqual(pack[6], 0.0)
        pack_cats = out["cat_ids"][16 + 10 + 4 + 8]
        self.assertEqual(pack_cats[0], 0)
        self.assertEqual(pack_cats[1], SUBTYPE_PLAYING_CARD)
        self.assertEqual(pack_cats[2], 14)
        self.assertEqual(pack_cats[3], 4)

        # Native Rust encoder parity on the same snapshot.
        rs_global, rs_group, rs_cat, _, _ = encode_entity_tokens_json(
            json.dumps(snap),
            None,
            estimate_boss_impact_json(json.dumps(snap)),
            "v8_physics",
            json.dumps(
                {
                    "shop_delta_score": [0.0, 0.0, 0.0, 0.0],
                    "shop_delta_chips": [0.0, 0.0, 0.0, 0.0],
                    "shop_delta_mult": [0.0, 0.0, 0.0, 0.0],
                }
            ),
        )
        py_global = np.asarray(out["global"], dtype=np.float32)
        self.assertTrue(
            np.array_equal(
                py_global.view(np.uint32), np.asarray(rs_global, dtype=np.float32).view(np.uint32)
            )
        )
        py_group = np.concatenate(
            [np.asarray(out["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
        )
        self.assertTrue(
            np.array_equal(
                py_group.view(np.uint32),
                np.asarray(rs_group, dtype=np.float32).view(np.uint32),
            )
        )
        self.assertTrue(
            np.array_equal(
                np.asarray(out["cat_ids"], dtype=np.int64).reshape(-1),
                np.asarray(rs_cat, dtype=np.int64),
            )
        )

        # Green Deck disables interest progress and loss; cap=0 also yields zero.
        for tweak in ({"no_interest": True}, {"interest_cap": 0}):
            green = dict(snap, **tweak)
            self.assertEqual(_interest_held(green), 0.0)
            self.assertEqual(_interest_loss_if_bought(green, 5), 0.0)
            green_out = encode_entity_tokens(
                green,
                obs_version="v8_physics",
                physics={
                    "shop_delta_score": [0.0, 0.0, 0.0, 0.0],
                    "shop_delta_chips": [0.0, 0.0, 0.0, 0.0],
                    "shop_delta_mult": [0.0, 0.0, 0.0, 0.0],
                },
                global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
                solver_feats=np.zeros(4, dtype=np.float32),
            )
            self.assertEqual(green_out["global"][188], 0.0)
            self.assertEqual(green_out["groups"]["shop"][0][15], 0.0)

    def test_v9_all_deck_one_hot_rules_and_v8_prefix_parity(self) -> None:
        self.assertEqual(len(V9_DECK_KEYS), 15)
        self.assertEqual(global_token_dim_for_version("v9_all_deck"), 211)
        self.assertEqual(group_dims_for_version("v9_all_deck"), GROUP_DIMS_V8)
        self.assertEqual(GROUP_FLAT_DIM_V8, 825)
        base = _sample_snapshot()
        combat = {
            "expected_score": 1500.0,
            "clears_blind": True,
            "hand_type": "Flush",
            "best_discard_ev": 400.0,
            "discard_upgrade_prob": 0.5,
            "best_chips": 1200.0,
            "best_mult": 32.0,
        }
        physics = _physics()
        for idx, key in enumerate(V9_DECK_KEYS):
            snap = dict(base, back=key)
            py_v8 = _encode_py(snap, combat, physics, version="v8_physics")
            py_v9 = _encode_py(snap, combat, physics, version="v9_all_deck")
            self.assertEqual(len(py_v8["global"]), 190)
            self.assertEqual(len(py_v9["global"]), 211)
            g8 = np.asarray(py_v8["global"], dtype=np.float32)
            g9 = np.asarray(py_v9["global"], dtype=np.float32)
            self.assertEqual(float(np.max(np.abs(g9[:190] - g8))), 0.0)
            self.assertTrue(np.array_equal(g9[:190].view(np.uint32), g8.view(np.uint32)))
            expected = [1.0 if j == idx else 0.0 for j in range(15)]
            self.assertEqual(py_v9["global"][190:205], expected, key)
            self.assertEqual(
                [len(py_v9["groups"][n][0]) for n in TOKEN_GROUPS],
                [GROUP_DIMS_V8[n] for n in TOKEN_GROUPS],
            )
            for name in TOKEN_GROUPS:
                self.assertTrue(
                    np.array_equal(
                        np.asarray(py_v9["groups"][name], dtype=np.float32).view(np.uint32),
                        np.asarray(py_v8["groups"][name], dtype=np.float32).view(np.uint32),
                    ),
                    f"{key} group {name} v8 prefix mismatch",
                )
            rs_global, rs_group, rs_cat, rs_pad, _ = encode_entity_tokens_json(
                json.dumps(snap),
                json.dumps(combat),
                estimate_boss_impact_json(json.dumps(snap)),
                "v9_all_deck",
                json.dumps(physics),
            )
            rs_g = np.asarray(rs_global, dtype=np.float32)
            self.assertEqual(rs_g.shape, (211,))
            self.assertTrue(np.array_equal(g9.view(np.uint32), rs_g.view(np.uint32)), key)
            py_grp = np.concatenate(
                [np.asarray(py_v9["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
            )
            self.assertEqual(np.asarray(rs_group).shape, (825,))
            self.assertTrue(
                np.array_equal(
                    py_grp.view(np.uint32),
                    np.asarray(rs_group, dtype=np.float32).view(np.uint32),
                ),
                key,
            )
            self.assertTrue(
                np.array_equal(
                    np.asarray(py_v9["cat_ids"], dtype=np.int64).reshape(-1),
                    np.asarray(rs_cat, dtype=np.int64),
                )
            )
            self.assertTrue(
                np.array_equal(
                    np.asarray(py_v9["pad_mask"], dtype=bool),
                    np.asarray(rs_pad, dtype=bool),
                )
            )
        rule_cases = (
            (
                "b_plasma",
                {
                    "no_interest": False,
                    "ante_scaling": 2.0,
                    "money_per_hand": 1,
                    "money_per_discard": 0,
                    "spectral_rate": 0.0,
                },
                [0.0, 1.0, 0.5, 0.0, 0.0, 1.0],
            ),
            (
                "b_green",
                {
                    "no_interest": True,
                    "ante_scaling": 1.0,
                    "money_per_hand": 2,
                    "money_per_discard": 1,
                    "spectral_rate": 0.0,
                },
                [1.0, 0.5, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                "b_ghost",
                {
                    "no_interest": False,
                    "ante_scaling": 1.0,
                    "money_per_hand": 1,
                    "money_per_discard": 0,
                    "spectral_rate": 2.0,
                },
                [0.0, 0.5, 0.5, 0.0, 1.0, 0.0],
            ),
            (
                "Plasma Deck",
                {
                    "no_interest": False,
                    "ante_scaling": 2.0,
                    "money_per_hand": 1,
                    "money_per_discard": 0,
                    "spectral_rate": 0.0,
                },
                [0.0, 1.0, 0.5, 0.0, 0.0, 1.0],
            ),
        )
        for back, fields, expected_rules in rule_cases:
            snap = dict(base, back=back, **fields)
            py_v9 = _encode_py(snap, combat, physics, version="v9_all_deck")
            self.assertEqual(py_v9["global"][205:211], expected_rules, back)
            rs_global, _, _, _, _ = encode_entity_tokens_json(
                json.dumps(snap),
                json.dumps(combat),
                estimate_boss_impact_json(json.dumps(snap)),
                "v9_all_deck",
                json.dumps(physics),
            )
            self.assertEqual([float(v) for v in rs_global[205:211]], expected_rules, back)
        # v7/v8 active prefixes are untouched by v9.
        snap = _sample_snapshot()
        self.assertEqual(len(encode_entity_tokens(snap)["global"]), 186)
        self.assertEqual(
            len(encode_entity_tokens(snap, obs_version="v8_physics", physics=physics)["global"]),
            190,
        )
        self.assertEqual(
            len(encode_entity_tokens(snap, obs_version="v9_all_deck", physics=physics)["global"]),
            211,
        )

    def test_v7_default_still_186_and_666(self) -> None:
        snap = _sample_snapshot()
        out = encode_entity_tokens(snap)
        self.assertEqual(len(out["global"]), GLOBAL_TOKEN_DIM)
        self.assertEqual(out["groups"]["boss"][0].__len__(), 64)
        self.assertEqual(out["groups"]["hand_levels"][0].__len__(), 60)
        self.assertEqual(out["groups"]["deck_summary"][0].__len__(), 68)
        self.assertEqual(out["groups"]["jokers"][0].__len__(), 11)

    def test_v8_feature_values(self) -> None:
        snap = _sample_snapshot()
        combat = {
            "expected_score": 1500.0,
            "clears_blind": True,
            "hand_type": "Flush",
            "best_discard_ev": 400.0,
            "discard_upgrade_prob": 0.5,
            "best_chips": 1200.0,
            "best_mult": 32.0,
        }
        physics = _physics()
        out = encode_entity_tokens(
            snap,
            combat=combat,
            obs_version="v8_physics",
            physics=physics,
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        g = out["global"]
        # Global extra dims 186..189: free slots, consumable free, interest cap, spendable.
        self.assertAlmostEqual(g[186], 3.0 / 5.0, places=6)
        self.assertAlmostEqual(g[187], 1.0 / 2.0, places=6)
        self.assertAlmostEqual(g[188], 1.0, places=6)
        self.assertAlmostEqual(g[189], (27 % 5) / 5.0, places=6)

        # Jokers: 11..14 drop deltas + trailing zero.
        j0 = out["groups"]["jokers"][0]
        self.assertEqual(j0[11:15], [-0.4, 0.1, 0.2, 0.0])
        j1 = out["groups"]["jokers"][1]
        self.assertEqual(j1[11:15], [-0.2, 0.0, 0.05, 0.0])
        # Unoccupied joker slot is all zeros.
        self.assertEqual(out["groups"]["jokers"][2], [0.0] * 15)

        # Shop: 12..15 deltas + interest loss; $27 buy $5 -> $22 loses $1 interest;
        # $27 buy $2 -> $25 keeps full 5-tick interest ($0 loss).
        s0 = out["groups"]["shop"][0]
        self.assertEqual(s0[12:16], [0.5, 0.25, 0.75, 1.0])
        s1 = out["groups"]["shop"][1]
        self.assertEqual(s1[12:16], [0.0, 0.0, 0.0, 0.0])
        # $25 buy $5 keeps $20 -> interest 4 -> 3 = $1 lost.
        snap25 = dict(snap, dollars=25)
        out25 = encode_entity_tokens(
            snap25,
            obs_version="v8_physics",
            physics={
                "shop_delta_score": [0.0, 0.0],
                "shop_delta_chips": [0.0, 0.0],
                "shop_delta_mult": [0.0, 0.0],
            },
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertAlmostEqual(out25["groups"]["shop"][0][15], 1.0, places=6)

        # Pack: 11..14 deltas + trailing zero.
        p0 = out["groups"]["pack"][0]
        self.assertEqual(p0[11:15], [0.3, 0.1, 0.2, 0.0])

        # Boss context: 64..68 play/discard only, 69..74 all phases.
        boss = out["groups"]["boss"][0]
        log1p = math.log1p
        self.assertAlmostEqual(boss[64], log1p(1200.0) / 16.0, places=6)
        self.assertAlmostEqual(boss[65], log1p(32.0) / 16.0, places=6)
        self.assertEqual(boss[66], 1.0)
        self.assertAlmostEqual(
            boss[67],
            max(-10.0, min(10.0, log1p(1500.0) - log1p(900.0))) / 5.0,
            places=6,
        )
        self.assertAlmostEqual(
            boss[68],
            max(-10.0, min(10.0, log1p(1500.0) - log1p(450.0))) / 5.0,
            places=6,
        )
        # Boss targets: White Stake ante 4 base = 1000? stake 8 uses scaling 3, compute via helper.
        from balatro_fsd.training.token_encoder import _blind_amount, _stake_scaling_level

        base4 = _blind_amount(_stake_scaling_level(8), 4)
        base5 = _blind_amount(_stake_scaling_level(8), 5)
        base8 = _blind_amount(_stake_scaling_level(8), 8)
        self.assertAlmostEqual(boss[69], log1p(base4 * 4.0) / 16.0, places=6)
        self.assertAlmostEqual(boss[70], log1p(base5 * 2.0) / 16.0, places=6)
        self.assertAlmostEqual(boss[71], log1p(base8 * 2.0) / 16.0, places=5)
        self.assertAlmostEqual(
            boss[72], max(-10.0, min(10.0, log1p(1500.0) - log1p(base4 * 4.0))) / 5.0, places=5
        )
        self.assertAlmostEqual(
            boss[73], max(-10.0, min(10.0, log1p(1500.0) - log1p(base5 * 2.0))) / 5.0, places=5
        )
        self.assertAlmostEqual(boss[74], (8.0 - 4.0) / 8.0, places=6)
        # 64..68 are zero in non-play phases (shop).
        shop_snap = dict(snap, phase="shop")
        out_shop = encode_entity_tokens(
            shop_snap,
            combat=combat,
            obs_version="v8_physics",
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertEqual(out_shop["groups"]["boss"][0][64:69], [0.0] * 5)
        self.assertGreater(out_shop["groups"]["boss"][0][69], 0.0)

        # feats[66] lethal clear: chips + expected_score >= blind_chips
        # (matches G[178] clears_blind and physics_summary[16] clears_with_chips).
        snap_zero_chips = dict(snap, chips=0.0)
        c_below = dict(combat, expected_score=999.0)
        out_below = encode_entity_tokens(
            snap_zero_chips,
            combat=c_below,
            obs_version="v8_physics",
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertEqual(out_below["groups"]["boss"][0][66], 0.0)
        # chips == 0 keeps legacy one-shot behavior exactly.
        c_clear = dict(combat, expected_score=1000.0)
        out_clear = encode_entity_tokens(
            snap_zero_chips,
            combat=c_clear,
            obs_version="v8_physics",
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertEqual(out_clear["groups"]["boss"][0][66], 1.0)
        # Accumulated chips 900 + expected 150 >= 1000 > 150 -> lethal 1.0.
        snap_chips = dict(snap, chips=900.0)
        c_accum_clear = dict(combat, expected_score=150.0)
        out_accum_clear = encode_entity_tokens(
            snap_chips,
            combat=c_accum_clear,
            obs_version="v8_physics",
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertEqual(out_accum_clear["groups"]["boss"][0][66], 1.0)
        c_accum_short = dict(combat, expected_score=99.0)
        out_accum_short = encode_entity_tokens(
            snap_chips,
            combat=c_accum_short,
            obs_version="v8_physics",
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        self.assertEqual(out_accum_short["groups"]["boss"][0][66], 0.0)

        # Hand levels: 24 appended dims interleaved.
        hl = out["groups"]["hand_levels"][0]
        self.assertEqual(len(hl), 84)
        for h_idx in range(12):
            h = snap["poker_hands"][h_idx]
            self.assertAlmostEqual(hl[60 + h_idx * 2], log1p(h["chips"]) / 16.0, places=6)
            self.assertAlmostEqual(hl[60 + h_idx * 2 + 1], log1p(h["mult"]) / 16.0, places=6)

        # Deck summary: 32 appended dims.
        deck = out["groups"]["deck_summary"][0]
        self.assertEqual(len(deck), 100)
        full_enh = snap["deck_summary"]["full_enhancement_counts"]
        for i in range(8):
            self.assertAlmostEqual(deck[68 + i], full_enh[i] / 52.0, places=6)
        full_seal = snap["deck_summary"]["full_seal_counts"]
        for i in range(4):
            self.assertAlmostEqual(deck[76 + i], full_seal[i] / 52.0, places=6)
        full_ed = snap["deck_summary"]["full_edition_counts"]
        for i in range(4):
            self.assertAlmostEqual(deck[80 + i], full_ed[i] / 52.0, places=6)
        rem_enh = snap["deck_summary"]["remaining_enhancement_counts"]
        for i in range(8):
            self.assertAlmostEqual(deck[84 + i], rem_enh[i] / 26.0, places=6)
        rem_seal = snap["deck_summary"]["remaining_seal_counts"]
        for i in range(4):
            self.assertAlmostEqual(deck[92 + i], rem_seal[i] / 26.0, places=6)
        rem_ed = snap["deck_summary"]["remaining_edition_counts"]
        for i in range(4):
            self.assertAlmostEqual(deck[96 + i], rem_ed[i] / 26.0, places=6)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
@unittest.skipUnless(HAS_NUMPY, "numpy required")
class V8RuntimeParityTest(unittest.TestCase):
    def test_v8_rust_python_parity_with_physics(self) -> None:
        snap = _sample_snapshot()
        combat = {
            "expected_score": 1500.0,
            "clears_blind": True,
            "hand_type": "Flush",
            "best_discard_ev": 400.0,
            "discard_upgrade_prob": 0.5,
            "best_chips": 1200.0,
            "best_mult": 32.0,
        }
        physics = _physics()
        py = _encode_py(snap, combat, physics)
        rs_global, rs_group, rs_cat, rs_pad, rs_trunc = encode_entity_tokens_json(
            json.dumps(snap),
            json.dumps(combat),
            estimate_boss_impact_json(json.dumps(snap)),
            "v8_physics",
            json.dumps(physics),
        )
        py_g = np.asarray(py["global"], dtype=np.float32)
        rs_g = np.asarray(rs_global, dtype=np.float32)
        self.assertEqual(py_g.shape, (190,))
        self.assertLess(float(np.max(np.abs(py_g - rs_g))), 1e-6)
        self.assertTrue(np.array_equal(py_g.view(np.uint32), rs_g.view(np.uint32)))

        py_grp = np.concatenate(
            [np.asarray(py["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
        )
        rs_grp = np.asarray(rs_group, dtype=np.float32)
        self.assertEqual(py_grp.shape, (825,))
        self.assertEqual(rs_grp.shape, (825,))
        self.assertLess(float(np.max(np.abs(py_grp - rs_grp))), 1e-6)
        self.assertTrue(np.array_equal(py_grp.view(np.uint32), rs_grp.view(np.uint32)))
        self.assertTrue(
            np.array_equal(
                np.asarray(py["cat_ids"], dtype=np.int64).reshape(-1),
                np.asarray(rs_cat, dtype=np.int64),
            )
        )
        self.assertTrue(
            np.array_equal(np.asarray(py["pad_mask"], dtype=bool), np.asarray(rs_pad, dtype=bool))
        )

    def test_v9_native_arena_and_env_token_buffers(self) -> None:
        obs = np.empty((1, hybrid_obs_dim()), dtype=np.float32)
        masks = np.empty((1, 36), dtype=np.uint8)
        g = np.empty((1, 211), dtype=np.float32)
        grp = np.empty((1, 825), dtype=np.float32)
        cat = np.empty((1, 48 * 7), dtype=np.int64)
        pad = np.empty((1, 49), dtype=np.uint8)
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="V9_ARENA_SMOKE_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=10,
            num_macro_actions=36,
            stop_on_win=False,
            optimize_order=False,
            obs_version="v9_all_deck",
            deck="b_plasma",
        )
        self.assertEqual(int(arena.write_batch_into(obs, masks)), 1)
        self.assertEqual(int(arena.write_token_batch_into(g, grp, cat, pad)), 1)
        self.assertEqual(g.shape, (1, 211))
        self.assertEqual(grp.shape, (1, 825))
        self.assertTrue(np.isfinite(g).all() and np.isfinite(grp).all())
        self.assertEqual(
            g[0, 190:205].tolist(),
            [1.0 if i == 13 else 0.0 for i in range(15)],
        )
        self.assertEqual(g[0, 205:211].tolist(), [0.0, 1.0, 0.5, 0.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            arena.write_token_batch_into(np.empty((1, 190), dtype=np.float32), grp, cat, pad)
        env = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=1,
            seed_prefix="V9_ENV_SMOKE_",
            max_steps=10,
            num_macro_actions=36,
            obs_version="v9_all_deck",
            deck="b_green",
        )
        env.reset_all_tokens_into(obs, masks, g, grp, cat, pad)
        self.assertEqual(g.shape, (1, 211))
        self.assertEqual(grp.shape, (1, 825))
        self.assertEqual(
            g[0, 190:205].tolist(),
            [1.0 if i == 3 else 0.0 for i in range(15)],
        )
        self.assertEqual(g[0, 205:211].tolist(), [1.0, 0.5, 1.0, 1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            env.reset_all_tokens_into(
                obs,
                masks,
                np.empty((1, 190), dtype=np.float32),
                grp,
                cat,
                pad,
            )

    def test_v7_json_default_remains_active_prefix(self) -> None:
        snap = _sample_snapshot()
        py = encode_entity_tokens(snap)
        rs_global, rs_group, rs_cat, rs_pad, _ = encode_entity_tokens_json(
            json.dumps(snap), None, None
        )
        self.assertEqual(np.asarray(rs_global).shape, (186,))
        self.assertEqual(np.asarray(rs_group).shape, (666,))
        self.assertTrue(
            np.array_equal(
                np.asarray(py["global"], dtype=np.float32).view(np.uint32),
                np.asarray(rs_global, dtype=np.float32).view(np.uint32),
            )
        )

    def test_v8_json_without_physics_zeros_extras(self) -> None:
        snap = _sample_snapshot()
        py = _encode_py(snap, None, None)
        rs_global, rs_group, rs_cat, rs_pad, _ = encode_entity_tokens_json(
            json.dumps(snap),
            None,
            estimate_boss_impact_json(json.dumps(snap)),
            "v8_physics",
            None,
        )
        self.assertEqual(np.asarray(rs_global).shape, (190,))
        self.assertEqual(np.asarray(rs_group).shape, (825,))
        py_grp = np.concatenate(
            [np.asarray(py["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
        )
        self.assertTrue(
            np.array_equal(
                py_grp.view(np.uint32), np.asarray(rs_group, dtype=np.float32).view(np.uint32)
            )
        )
        # Physics columns zero when no physics hint is supplied.
        self.assertEqual(py["groups"]["jokers"][0][11:15], [0.0] * 4)
        self.assertEqual(py["groups"]["shop"][0][12:15], [0.0] * 3)
        self.assertAlmostEqual(py["groups"]["shop"][0][15], 1.0, places=6)
        self.assertEqual(py["groups"]["pack"][0][11:15], [0.0] * 4)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class V8VersionContractTest(unittest.TestCase):
    def test_version_mismatch_raises_explicit_exception(self) -> None:
        from balatro_fsd.training.token_online import ensure_obs_version_match

        with self.assertRaises(RuntimeError) as ctx:
            ensure_obs_version_match({"obs_version": "entity_token_v7"}, "v8_physics")
        self.assertIn("obs_version mismatch", str(ctx.exception))
        with self.assertRaises(RuntimeError):
            ensure_obs_version_match({"obs_version": "v8_physics"}, "v7")
        self.assertEqual(
            ensure_obs_version_match({"obs_version": "v8_physics"}, "v8_physics"),
            "v8_physics",
        )


HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch and numpy required")
@unittest.skipUnless(HAS_NUMPY, "numpy required")
class V8AttentionVisibilityTest(unittest.TestCase):
    def _model(self, version: str):
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(123)
        return BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
            obs_version=version,
            context_key_visible=version == "v8_physics",
        )

    def test_v8_entity_attend_context_and_padded_zero(self) -> None:
        import torch

        snap = _sample_snapshot()
        # Force both [VOUCHERS]/[TAGS] empty so slots 47 and 48 are padded.
        snap["used_vouchers"] = []
        snap["held_tags"] = []
        snap["blind_tags"] = []
        payload = encode_entity_tokens(
            snap,
            obs_version="v8_physics",
            physics=_physics(),
            global_feats=np.zeros(GLOBAL_DIM, dtype=np.float32),
            solver_feats=np.zeros(4, dtype=np.float32),
        )
        model = self._model("v8_physics")
        model.eval()
        self.assertTrue(model.context_key_visible)
        self.assertEqual(model.global_token_dim, 190)
        self.assertEqual(model.group_dims["boss"], 75)
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [torch.tensor([payload["groups"][n]], dtype=torch.float32) for n in TOKEN_GROUPS]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        self.assertEqual(pad[0, 47:49].tolist(), [True, True])

        captured: dict[str, torch.Tensor] = {}
        layer0 = model.encoder.layers[0]
        orig_attn_forward = layer0.self_attn.forward

        def _capture_forward(*args, **kwargs):
            kwargs["need_weights"] = True
            kwargs.pop("average_attn_weights", None)
            out, weights = orig_attn_forward(*args, **kwargs)
            captured["weights"] = weights.detach()
            return out, weights

        layer0.self_attn.forward = _capture_forward
        prev_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with torch.no_grad():
                model(g, groups, cats, pad)
        finally:
            torch.backends.mha.set_fastpath_enabled(prev_fastpath)
            layer0.self_attn.forward = orig_attn_forward
        weights = captured["weights"]  # [B, L, L] averaged over heads
        self.assertEqual(tuple(weights.shape), (1, 49, 49))
        # Entity tokens (1..43) attend to [BOSS]=44, [HAND_LEVELS]=45, [DECK_SUMMARY]=46.
        entity_rows = weights[0, 1:44]
        for col in (44, 45, 46):
            self.assertGreater(
                float(entity_rows[:, col].mean().item()),
                0.0,
                f"entity tokens have zero attention to context col {col}",
            )
        # Padded [VOUCHERS]/[TAGS] columns receive exactly zero weight.
        self.assertEqual(float(weights[0, :, 47].abs().max().item()), 0.0)
        self.assertEqual(float(weights[0, :, 48].abs().max().item()), 0.0)

    def test_v7_default_blocks_context_keys(self) -> None:
        import torch

        snap = _sample_snapshot()
        payload = encode_entity_tokens(snap)
        model = self._model("v7")
        model.eval()
        self.assertFalse(model.context_key_visible)
        self.assertEqual(model.global_token_dim, 186)
        self.assertEqual(model.group_dims["boss"], 64)
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [torch.tensor([payload["groups"][n]], dtype=torch.float32) for n in TOKEN_GROUPS]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        captured: dict[str, torch.Tensor] = {}
        layer0 = model.encoder.layers[0]
        orig_attn_forward = layer0.self_attn.forward

        def _capture_forward(*args, **kwargs):
            kwargs["need_weights"] = True
            kwargs.pop("average_attn_weights", None)
            out, weights = orig_attn_forward(*args, **kwargs)
            captured["weights"] = weights.detach()
            return out, weights

        layer0.self_attn.forward = _capture_forward
        prev_fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            with torch.no_grad():
                model(g, groups, cats, pad)
        finally:
            torch.backends.mha.set_fastpath_enabled(prev_fastpath)
            layer0.self_attn.forward = orig_attn_forward
        weights = captured["weights"]
        # v7 context key columns 44..48 are blocked (large negative mask -> ~0 weight).
        self.assertLess(float(weights[0, :, 44:49].abs().max().item()), 1e-6)

    def test_v8_model_kwargs_from_config(self) -> None:
        from balatro_fsd.training.token_model import model_kwargs_from_config

        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
            "obs_version": "v8_physics",
            "context_key_visible": True,
            "group_dims": dict(GROUP_DIMS_V8),
            "group_max_slots": dict(GROUP_MAX_SLOTS),
            "token_groups": list(TOKEN_GROUPS),
            "global_token_dim": 190,
        }
        kwargs = model_kwargs_from_config(cfg)
        self.assertEqual(kwargs["obs_version"], "v8_physics")
        self.assertTrue(kwargs["context_key_visible"])
        self.assertEqual(kwargs["global_token_dim"], 190)
        # Legacy v7 config defaults.
        cfg_v7 = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
        }
        kwargs_v7 = model_kwargs_from_config(cfg_v7)
        self.assertEqual(kwargs_v7["obs_version"], "v7")
        self.assertFalse(kwargs_v7["context_key_visible"])
        self.assertEqual(kwargs_v7["global_token_dim"], 186)
        kwargs_v9 = model_kwargs_from_config({"obs_version": "v9_all_deck"})
        self.assertEqual(kwargs_v9["obs_version"], "v9_all_deck")
        self.assertTrue(kwargs_v9["context_key_visible"])
        self.assertEqual(kwargs_v9["global_token_dim"], 211)


if __name__ == "__main__":
    unittest.main()
