import importlib.util
import json
import math
import unittest
from pathlib import Path

from balatro_fsd.training.encoder import GLOBAL_DIM
from balatro_fsd.training.token_encoder import (
    CAT_FIELDS,
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GROUP_DIMS,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    TAG_FEAT_DIM,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    VOUCHER_FEAT_DIM,
    encode_entity_tokens,
    reset_truncation_counters,
    truncation_counters,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class EntityTokenEncoderUnitTest(unittest.TestCase):
    def _sample_snapshot(self) -> dict:
        return {
            "phase": "shop",
            "ante": 3,
            "round": 5,
            "stake": 2,
            "dollars": 17,
            "hand": [
                {
                    "rank": "Ace",
                    "suit": "Hearts",
                    "base_chips": 11.0,
                    "enhancement": "m_steel",
                    "edition": "polychrome",
                    "seal": "Red",
                    "debuffed": False,
                }
            ],
            "jokers": [
                {
                    "key": "j_green_joker",
                    "edition": "holo",
                    "sell_cost": 4,
                    "chips_val": 0.0,
                    "mult_val": 24.0,
                    "x_mult_val": 1.0,
                    "is_scaling": True,
                    "scaling_counter": 12.0,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "debuffed": False,
                }
            ],
            "consumables": [
                {"key": "c_hermit", "name": "The Hermit", "set": "Tarot", "sell_cost": 2}
            ],
            "shop_items": [
                {
                    "key": "j_blueprint",
                    "name": "Blueprint",
                    "set": "Joker",
                    "cost": 10,
                    "edition": "negative",
                },
                {"key": "c_jupiter", "name": "Jupiter", "set": "Planet", "cost": 3},
            ],
            "shop_vouchers": [{"key": "v_telescope", "name": "Telescope", "cost": 10}],
            "shop_boosters": [
                {"key": "p_arcana_normal_1", "name": "Arcana Pack", "set": "Booster", "cost": 4}
            ],
            "pack_cards": [
                {"key": "c_fool", "name": "The Fool", "set": "Tarot"},
                {"rank": "10", "suit": "Spades", "base_chips": 10.0, "edition": "foil"},
            ],
        }

    def test_shapes_and_padding_mask(self) -> None:
        snap = self._sample_snapshot()
        out = encode_entity_tokens(snap)
        self.assertEqual(len(out["global"]), GLOBAL_TOKEN_DIM)
        self.assertEqual(
            GROUP_MAX_SLOTS,
            {
                "hand": 16,
                "jokers": 10,
                "consumables": 4,
                "shop": 8,
                "pack": 5,
                "boss": 1,
                "hand_levels": 1,
                "deck_summary": 1,
                "vouchers": 1,
                "tags": 1,
            },
        )
        self.assertEqual(ENTITY_SLOTS, 48)
        self.assertEqual(TOKEN_SEQ_LEN, 49)
        self.assertEqual(GROUP_DIMS["deck_summary"], 68)
        self.assertEqual(GROUP_DIMS["vouchers"], VOUCHER_FEAT_DIM)
        self.assertEqual(GROUP_DIMS["tags"], TAG_FEAT_DIM)
        self.assertEqual(len(out["pad_mask"]), TOKEN_SEQ_LEN)
        self.assertFalse(out["pad_mask"][0])
        self.assertEqual(len(out["cat_ids"]), ENTITY_SLOTS)
        self.assertTrue(all(len(row) == NUM_CAT_FIELDS for row in out["cat_ids"]))

        counts = {
            "hand": 1,
            "jokers": 1,
            "consumables": 1,
            "shop": 4,
            "pack": 2,
            "boss": 1,
            "hand_levels": 1,
            "deck_summary": 1,
            "vouchers": 0,
            "tags": 0,
        }
        expected_real = sum(counts.values())
        self.assertEqual(out["pad_mask"].count(False), 1 + expected_real)
        offset = 0
        for name in TOKEN_GROUPS:
            rows = out["groups"][name]
            self.assertEqual(len(rows), GROUP_MAX_SLOTS[name])
            self.assertTrue(all(len(r) == GROUP_DIMS[name] for r in rows))
            real = counts[name]
            self.assertTrue(all(not out["pad_mask"][1 + offset + i] for i in range(real)))
            self.assertTrue(all(out["pad_mask"][1 + offset + i] for i in range(real, len(rows))))
            offset += len(rows)

    def test_catalog_attributes_are_distinct(self) -> None:
        snap = self._sample_snapshot()
        out = encode_entity_tokens(snap)
        idx = {name: 0 for name in CAT_FIELDS}
        hand_cats = out["cat_ids"][0]
        self.assertEqual(
            dict(zip(CAT_FIELDS, hand_cats, strict=False))["subtype"], 7
        )  # playing card
        self.assertEqual(dict(zip(CAT_FIELDS, hand_cats, strict=False))["edition"], 3)  # polychrome
        self.assertEqual(
            dict(zip(CAT_FIELDS, hand_cats, strict=False))["enhancement"], 5
        )  # m_steel
        self.assertEqual(dict(zip(CAT_FIELDS, hand_cats, strict=False))["seal"], 1)  # red
        joker_cats = out["cat_ids"][16]
        self.assertEqual(dict(zip(CAT_FIELDS, joker_cats, strict=False))["subtype"], 1)
        self.assertEqual(dict(zip(CAT_FIELDS, joker_cats, strict=False))["edition"], 2)  # holo
        shop_cats = out["cat_ids"][16 + 10 + 4]
        self.assertEqual(dict(zip(CAT_FIELDS, shop_cats, strict=False))["subtype"], 1)
        self.assertEqual(dict(zip(CAT_FIELDS, shop_cats, strict=False))["edition"], 4)  # negative
        voucher_cats = out["cat_ids"][16 + 10 + 4 + 2]
        self.assertEqual(dict(zip(CAT_FIELDS, voucher_cats, strict=False))["subtype"], 5)
        booster_cats = out["cat_ids"][16 + 10 + 4 + 3]
        self.assertEqual(dict(zip(CAT_FIELDS, booster_cats, strict=False))["subtype"], 6)
        pack_tarot_cats = out["cat_ids"][16 + 10 + 4 + 8]
        self.assertEqual(dict(zip(CAT_FIELDS, pack_tarot_cats, strict=False))["subtype"], 2)
        pack_card_cats = out["cat_ids"][16 + 10 + 4 + 8 + 1]
        self.assertEqual(dict(zip(CAT_FIELDS, pack_card_cats, strict=False))["edition"], 1)  # foil
        self.assertIsNotNone(idx)

    def test_truncation_counts_and_zero_overflow_at_observed_maxima(self) -> None:
        reset_truncation_counters()
        # Observed teacher-data maxima (hand=14, jokers=7, consumables=3, total=25) fit
        # inside the new caps with zero truncation.
        realistic = {
            "phase": "shop",
            "hand": [{"rank": "10", "suit": "Hearts"} for _ in range(14)],
            "jokers": [{"key": "j_joker"} for _ in range(7)],
            "consumables": [{"key": "c_hermit", "set": "Tarot"} for _ in range(3)],
            "shop_items": [{"key": "j_blueprint", "set": "Joker"} for _ in range(4)],
            "shop_vouchers": [{"key": "v_telescope"} for _ in range(2)],
            "shop_boosters": [{"key": "p_arcana_normal_1", "set": "Booster"} for _ in range(2)],
            "pack_cards": [{"key": "c_fool", "set": "Tarot"} for _ in range(5)],
        }
        out = encode_entity_tokens(realistic)
        self.assertEqual(out["truncation"]["total"], 0)
        self.assertEqual(truncation_counters()["total"], 0)
        self.assertEqual(out["pad_mask"].count(False), 1 + 40)
        self.assertEqual(out["pad_mask"].count(True), 8)

        # Overflow is counted per group (never silently dropped).
        overflow = {
            "phase": "shop",
            "hand": [{"rank": "10", "suit": "Hearts"} for _ in range(18)],
            "jokers": [{"key": "j_joker"} for _ in range(12)],
            "consumables": [{"key": "c_hermit", "set": "Tarot"} for _ in range(5)],
            "shop_items": [{"key": "j_blueprint", "set": "Joker"} for _ in range(10)],
            "pack_cards": [{"key": "c_fool", "set": "Tarot"} for _ in range(6)],
        }
        out_over = encode_entity_tokens(overflow)
        self.assertEqual(
            out_over["truncation"]["counts"],
            {
                "hand": 2,
                "jokers": 2,
                "consumables": 1,
                "shop": 2,
                "pack": 1,
                "boss": 0,
                "hand_levels": 0,
                "deck_summary": 0,
                "vouchers": 0,
                "tags": 0,
            },
        )
        self.assertEqual(out_over["truncation"]["total"], 8)
        self.assertEqual(
            truncation_counters(),
            {
                "hand": 2,
                "jokers": 2,
                "consumables": 1,
                "shop": 2,
                "pack": 1,
                "boss": 0,
                "hand_levels": 0,
                "deck_summary": 0,
                "vouchers": 0,
                "tags": 0,
                "total": 8,
            },
        )
        # Vouchers/tags are absent (all-zero) so their two context slots stay padded.
        self.assertEqual(out_over["pad_mask"].count(True), 2)
        reset_truncation_counters()
        self.assertEqual(truncation_counters()["total"], 0)

    def test_context_tokens_encode_boss_hand_levels_and_deck_summary(self) -> None:
        snap = {
            "phase": "selecting_hand",
            "blind": {
                "key": "bl_needle",
                "name": "The Needle",
                "slot": "Boss",
                "chips_required": 1000.0,
                "is_boss": True,
                "disabled": False,
            },
            "blind_on_deck": "Boss",
            "upcoming_boss_key": "bl_wall",
            "poker_hands": [
                {"name": "Flush", "level": 3, "chips": 55.0, "mult": 8.0, "played": 5},
                {"name": "High Card", "level": 2, "chips": 10.0, "mult": 2.0, "played": 9},
            ],
            "round_played_hands": [False, True],
            "most_played_hand": "Flush",
            "deck_total": 52,
            "deck_remaining": 26,
            "hand_size": 9,
            "deck_summary": {
                "suit_counts": [13, 13, 13, 13],
                "face_cards": 12,
                "aces": 4,
                "enhanced_cards": 2,
                "steel_cards": 1,
                "glass_cards": 0,
                "gold_cards": 1,
                "edition_cards": 1,
                "seal_cards": 0,
                "full_deck_rank_counts": [4] * 13,
                "remaining_suit_counts": [6, 7, 6, 7],
                "remaining_rank_counts": [2] * 13,
            },
        }
        out = encode_entity_tokens(snap)
        from balatro_fsd.training.encoder import BOSS_BLIND_KEYS

        needle_idx = BOSS_BLIND_KEYS.index("bl_needle")
        wall_idx = BOSS_BLIND_KEYS.index("bl_wall")
        boss = out["groups"]["boss"][0]
        self.assertEqual(len(boss), GROUP_DIMS["boss"])
        self.assertEqual(boss[needle_idx], 1.0)
        self.assertEqual(boss[28 + wall_idx], 1.0)
        self.assertEqual(boss[56], 1.0)  # is_boss
        self.assertEqual(boss[58], 1.0)  # active blind present
        self.assertEqual(boss[61], 1.0)  # Boss on deck
        self.assertEqual(boss[62], 1.0)  # upcoming boss present

        levels = out["groups"]["hand_levels"][0]
        self.assertEqual(len(levels), GROUP_DIMS["hand_levels"])
        self.assertAlmostEqual(levels[0], 2.0 / 8.0, places=6)  # Flush level 3
        self.assertGreater(levels[1], 0.0)
        self.assertAlmostEqual(levels[2], 5.0 / 20.0, places=6)
        self.assertEqual(levels[7], 1.0)  # High Card round-played flag (h_idx=1)
        # Index 6 is Flush in the canonical 12-hand order.
        self.assertEqual(levels[48 + 6], 1.0)

        deck = out["groups"]["deck_summary"][0]
        self.assertEqual(len(deck), GROUP_DIMS["deck_summary"])
        self.assertAlmostEqual(deck[0], 13.0 / 52.0, places=6)
        self.assertAlmostEqual(deck[4], 12.0 / 52.0, places=6)
        self.assertAlmostEqual(deck[12], 4.0 / 52.0, places=6)
        self.assertAlmostEqual(deck[25], 6.0 / 26.0, places=6)
        self.assertAlmostEqual(deck[29], 2.0 / 26.0, places=6)
        self.assertAlmostEqual(deck[42], 0.5, places=6)
        self.assertAlmostEqual(deck[43], 9.0 / 12.0, places=6)
        # Derived full/remaining suit shape (48..63). Equal full suits: Hearts tie-break.
        self.assertEqual(deck[48:52], [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(deck[52:56], [0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(deck[56], 0.25, places=6)
        self.assertAlmostEqual(deck[57], 0.25, places=6)
        self.assertAlmostEqual(deck[58], 0.0, places=6)
        self.assertAlmostEqual(deck[59], 1.0, places=6)
        self.assertAlmostEqual(deck[60], 7.0 / 26.0, places=6)
        self.assertAlmostEqual(deck[61], 6.0 / 26.0, places=6)
        self.assertAlmostEqual(deck[62], 1.0 / 26.0, places=6)
        rem_p = [6.0 / 26.0, 7.0 / 26.0, 6.0 / 26.0, 7.0 / 26.0]
        rem_entropy = -sum(p * math.log(p) for p in rem_p if p > 0.0) / math.log(4.0)
        self.assertAlmostEqual(deck[63], rem_entropy, places=5)
        self.assertEqual(deck[64], 0.0)
        self.assertEqual(deck[65], 0.0)
        v5_combat = {
            "expected_score": 120.0,
            "clears_blind": False,
            "hand_type": "Pair",
            "best_discard_ev": 1250.0,
            "discard_upgrade_prob": 0.375,
        }
        v5_out = encode_entity_tokens(dict(snap, blind_chips=500.0), combat=v5_combat)
        v5_deck = v5_out["groups"]["deck_summary"][0]
        self.assertEqual(len(v5_deck), 68)
        self.assertEqual(v5_deck[64], 2.0)
        self.assertAlmostEqual(v5_deck[65], 0.375, places=6)
        self.assertEqual(v5_deck[66], 0.0)
        self.assertEqual(v5_deck[67], 0.0)
        v6_impact = {"boss_score_ratio": 0.25, "boss_expected_hands_ratio": 1.75}
        v6_out = encode_entity_tokens(
            dict(snap, blind_chips=500.0), combat=v5_combat, boss_impact=v6_impact
        )
        v6_deck = v6_out["groups"]["deck_summary"][0]
        self.assertEqual(len(v6_deck), 68)
        self.assertEqual(v6_deck[66], 0.25)
        self.assertEqual(v6_deck[67], 1.75)
        clamped = encode_entity_tokens(
            snap,
            boss_impact={"boss_score_ratio": 9.0, "boss_expected_hands_ratio": -2.0},
        )["groups"]["deck_summary"][0]
        self.assertEqual(clamped[66], 2.0)
        self.assertEqual(clamped[67], 0.0)
        # Skewed full deck: dominant suit one-hot + deviation/max/min/spread/entropy.
        skewed = dict(snap)
        skewed["deck_summary"] = dict(snap["deck_summary"], suit_counts=[22, 12, 9, 9])
        skewed_deck = encode_entity_tokens(skewed)["groups"]["deck_summary"][0]
        self.assertEqual(skewed_deck[48:52], [1.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(skewed_deck[52], 22.0 / 52.0 - 0.25, places=6)
        self.assertAlmostEqual(skewed_deck[53], 12.0 / 52.0 - 0.25, places=6)
        self.assertAlmostEqual(skewed_deck[56], 22.0 / 52.0, places=6)
        self.assertAlmostEqual(skewed_deck[57], 9.0 / 52.0, places=6)
        self.assertAlmostEqual(skewed_deck[58], 13.0 / 52.0, places=6)
        self.assertLess(skewed_deck[59], 1.0)
        # Summary context tokens are never padded; vouchers/tags stay masked when all-zero.
        self.assertEqual(out["pad_mask"][-5:], [False, False, False, True, True])
        self.assertTrue(all(all(v == 0 for v in row) for row in out["cat_ids"][-5:]))
        self.assertEqual(out["groups"]["vouchers"][0], [0.0] * VOUCHER_FEAT_DIM)
        self.assertEqual(out["groups"]["tags"][0], [0.0] * TAG_FEAT_DIM)

    def test_v7_sticker_and_stake_modifier_features(self) -> None:
        from balatro_fsd.training.encoder import encode_solver_feats

        snap = {
            "phase": "shop",
            "stake": 8,
            "no_blind_reward_small": True,
            "stake_scaling": 3.0,
            "enable_eternals_in_shop": True,
            "enable_perishables_in_shop": True,
            "enable_rentals_in_shop": True,
            "jokers": [
                {
                    "key": "j_blueprint",
                    "eternal": True,
                    "perishable": True,
                    "rental": False,
                    "perish_tally": 2.5,
                }
            ],
            "shop_items": [
                {
                    "key": "j_blueprint",
                    "name": "Blueprint",
                    "set": "Joker",
                    "cost": 10,
                    "eternal": True,
                    "perishable": False,
                    "rental": True,
                    "perish_tally": 4.0,
                },
                {
                    "key": "v_telescope",
                    "name": "Telescope",
                    "set": "Voucher",
                    "cost": 10,
                    "eternal": True,
                    "rental": True,
                    "perish_tally": 4.0,
                },
            ],
            "pack_cards": [
                {
                    "key": "j_blueprint",
                    "name": "Blueprint",
                    "set": "Joker",
                    "perishable": True,
                    "rental": True,
                    "perish_tally": 5.0,
                },
                {"key": "c_fool", "name": "The Fool", "set": "Tarot", "eternal": True},
            ],
        }
        out = encode_entity_tokens(snap)
        self.assertEqual(GROUP_DIMS["jokers"], 11)
        self.assertEqual(GROUP_DIMS["shop"], 12)
        self.assertEqual(GROUP_DIMS["pack"], 11)
        joker = out["groups"]["jokers"][0]
        self.assertEqual(joker[7:11], [1.0, 1.0, 0.0, 0.5])
        shop_joker = out["groups"]["shop"][0]
        self.assertEqual(shop_joker[8:12], [1.0, 0.0, 1.0, 0.8])
        shop_voucher = out["groups"]["shop"][2]
        # Sticker features are gated to Joker shop items only.
        self.assertEqual(shop_voucher[8:12], [0.0, 0.0, 0.0, 0.0])
        pack_joker = out["groups"]["pack"][0]
        self.assertEqual(pack_joker[7:11], [0.0, 1.0, 1.0, 1.0])
        pack_tarot = out["groups"]["pack"][1]
        self.assertEqual(pack_tarot[7:11], [0.0, 0.0, 0.0, 0.0])

        g = out["global"]
        self.assertEqual(len(g), GLOBAL_DIM + 4 + 5)
        solver = encode_solver_feats(snap, None)
        self.assertEqual(g[GLOBAL_DIM : GLOBAL_DIM + 4], [float(v) for v in solver])
        self.assertEqual(g[GLOBAL_DIM + 4 :], [1.0, 1.0, 1.0, 1.0, 1.0])
        neutral = encode_entity_tokens({"phase": "shop"})["global"]
        self.assertEqual(neutral[GLOBAL_DIM + 4 :], [0.0, 0.0, 0.0, 0.0, 0.0])
        clamped = encode_entity_tokens({"phase": "shop", "stake_scaling": 9.0})["global"]
        self.assertEqual(clamped[GLOBAL_DIM + 5], 1.0)

    def test_voucher_and_tag_context_tokens(self) -> None:
        from balatro_fsd.training.encoder import TAG_KEYS, VOUCHER_KEYS

        snap = {
            "phase": "blind_select",
            "used_vouchers": ["v_telescope", "v_grabber", "v_overstock_plus"],
            "held_tags": ["tag_double", "tag_investment"],
            "blind_tags": ["tag_skip", None],
        }
        out = encode_entity_tokens(snap)
        self.assertEqual(out["pad_mask"][-2:], [False, False])
        vouchers = out["groups"]["vouchers"][0]
        self.assertEqual(len(vouchers), VOUCHER_FEAT_DIM)
        for key in ("v_telescope", "v_grabber", "v_overstock_plus"):
            self.assertEqual(vouchers[VOUCHER_KEYS.index(key)], 1.0)
        self.assertAlmostEqual(vouchers[-1], 3.0 / 8.0, places=6)
        tags = out["groups"]["tags"][0]
        self.assertEqual(len(tags), TAG_FEAT_DIM)
        self.assertEqual(tags[TAG_KEYS.index("tag_double")], 1.0)
        self.assertEqual(tags[TAG_KEYS.index("tag_investment")], 1.0)
        self.assertEqual(tags[len(TAG_KEYS) + TAG_KEYS.index("tag_skip")], 1.0)
        self.assertEqual(sum(tags[len(TAG_KEYS) :]), 1.0)

        # Only one of vouchers/tags populated masks the other independently.
        only_v = encode_entity_tokens(
            {"phase": "shop", "used_vouchers": ["v_telescope"], "blind_tags": [None, None]}
        )
        self.assertEqual(only_v["pad_mask"][-2:], [False, True])
        only_t = encode_entity_tokens(
            {"phase": "blind_select", "used_vouchers": [], "blind_tags": ["tag_boss", None]}
        )
        self.assertEqual(only_t["pad_mask"][-2:], [True, False])

    def test_fixtures_roundtrip(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertTrue(files)
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            out = encode_entity_tokens(payload["snapshot"])
            self.assertEqual(len(out["global"]), GLOBAL_TOKEN_DIM)
            self.assertEqual(len(out["pad_mask"]), TOKEN_SEQ_LEN)
            self.assertEqual(len(out["cat_ids"]), ENTITY_SLOTS)


@unittest.skipUnless(HAS_TORCH, "torch required")
class EntityTokenModelUnitTest(unittest.TestCase):
    def test_forward_backward_shapes(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        snap = {
            "phase": "selecting_hand",
            "hand": [{"rank": "Ace", "suit": "Hearts", "base_chips": 11.0, "edition": "foil"}],
            "jokers": [{"key": "j_joker", "sell_cost": 2}],
        }
        out = encode_entity_tokens(snap)
        g = torch.tensor([out["global"]], dtype=torch.float32)
        groups = [torch.tensor([out["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS]
        cat_ids = torch.tensor([out["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([out["pad_mask"]], dtype=torch.bool)

        model = BalatroEntityTokenTransformer(
            d_model=128, nhead=4, num_layers=2, dim_feedforward=64
        )
        result = model(g, groups, cat_ids, pad)
        self.assertEqual(tuple(result["policy_logits"].shape), (1, 36))
        self.assertEqual(tuple(result["value"].shape), (1,))
        loss = result["policy_logits"].sum() + result["value"].pow(2).sum()
        loss.backward()
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        )

        # Padding only adds masked slots; moving padding slots must not change the GLOBAL readout.
        out2 = encode_entity_tokens({"phase": "selecting_hand", "hand": [], "jokers": []})
        g2 = torch.tensor([out2["global"]], dtype=torch.float32)
        groups2 = [
            torch.tensor([out2["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cat2 = torch.tensor([out2["cat_ids"]], dtype=torch.long)
        pad2 = torch.tensor([out2["pad_mask"]], dtype=torch.bool)
        model.eval()
        with torch.no_grad():
            o1 = model(g, groups, cat_ids, pad)["features"]
            o2 = model(g2, groups2, cat2, pad2)["features"]
        self.assertFalse(torch.allclose(o1, o2))

    def test_padding_mask_protects_readout_and_gradients(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
        )
        payload = encode_entity_tokens(
            {
                "phase": "selecting_hand",
                "hand": [{"rank": "Ace", "suit": "Hearts", "base_chips": 11.0}],
                "jokers": [{"key": "j_joker", "sell_cost": 2}],
            }
        )
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        self.assertEqual(
            int(pad.sum()), TOKEN_SEQ_LEN - 6
        )  # global + 2 real entities + 3 summary context tokens (vouchers/tags masked)

        # Corrupt every padded slot with large features and non-zero catalog IDs.
        groups_noisy: list[torch.Tensor] = []
        cats_noisy = cats.clone()
        offset = 0
        for gi, name in enumerate(TOKEN_GROUPS):
            slots = GROUP_MAX_SLOTS[name]
            slot_pad = pad[0, 1 + offset : 1 + offset + slots]
            g_noisy = groups[gi].clone()
            g_noisy[:, slot_pad, :] = 100.0 * torch.randn_like(g_noisy[:, slot_pad, :])
            groups_noisy.append(g_noisy)
            cat_pad = pad[0, 1 + offset : 1 + offset + slots]
            if cat_pad.any():
                cats_noisy[:, offset + torch.arange(slots)[cat_pad], :] = 1
            offset += slots

        model.eval()
        with torch.no_grad():
            ref = model(g, groups, cats, pad)
            noisy = model(g, groups_noisy, cats_noisy, pad)
        for key in ("policy_logits", "value", "p_win_logit", "ante_pred", "features"):
            self.assertTrue(
                torch.allclose(ref[key], noisy[key], atol=1e-5, rtol=0.0),
                f"padded tokens leaked into {key}",
            )

        # Heavy padding (43/46 entity slots masked) must not dilute gradients: the GLOBAL
        # token still receives a healthy gradient and padded entity slots receive none.
        model.train()
        g_req = g.clone().requires_grad_(True)
        groups_leaf = [grp.clone().requires_grad_(True) for grp in groups_noisy]
        out = model(g_req, groups_leaf, cats_noisy, pad)
        loss = out["policy_logits"].pow(2).sum() + out["value"].pow(2).sum()
        loss.backward()
        self.assertIsNotNone(g_req.grad)
        self.assertGreater(float(g_req.grad.norm()), 1e-4)
        offset = 0
        real_grad = 0.0
        for gi, name in enumerate(TOKEN_GROUPS):
            slots = GROUP_MAX_SLOTS[name]
            slot_pad = pad[0, 1 + offset : 1 + offset + slots]
            grad = groups_leaf[gi].grad
            self.assertIsNotNone(grad)
            assert grad is not None
            if slot_pad.any():
                self.assertTrue(
                    torch.allclose(grad[:, slot_pad, :], torch.zeros_like(grad[:, slot_pad, :]))
                )
            if (~slot_pad).any():
                real_grad += float(grad[:, ~slot_pad, :].abs().sum())
            offset += slots
        self.assertGreater(real_grad, 0.0)

    def test_context_tokens_are_function_preserving_and_trainable(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import (
            CAT_FIELDS,
            ENTITY_TOKEN_GROUPS,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
        )
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        torch.manual_seed(7)
        legacy_dims = {
            "hand": 8,
            "jokers": 10,
            "consumables": 1,
            "shop": 8,
            "pack": 7,
        }
        legacy_cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "policy_head_mode": "phase_multi",
            "token_groups": list(ENTITY_TOKEN_GROUPS),
            "group_dims": dict(legacy_dims),
            "group_max_slots": {name: GROUP_MAX_SLOTS[name] for name in ENTITY_TOKEN_GROUPS},
            "cat_fields": list(CAT_FIELDS),
            "global_token_dim": GLOBAL_DIM + 4,
        }
        legacy = BalatroEntityTokenTransformer(**model_kwargs_from_config(legacy_cfg))
        expanded_cfg = {
            **legacy_cfg,
            "token_groups": list(TOKEN_GROUPS),
            "context_groups": [name for name in TOKEN_GROUPS if name not in ENTITY_TOKEN_GROUPS],
            "group_dims": dict(GROUP_DIMS),
            "group_max_slots": dict(GROUP_MAX_SLOTS),
            "global_token_dim": GLOBAL_TOKEN_DIM,
        }
        expanded = BalatroEntityTokenTransformer(**model_kwargs_from_config(expanded_cfg))

        old_sd = legacy.state_dict()
        new_sd = expanded.state_dict()
        for key, target in new_sd.items():
            if key.startswith("context_fuse."):
                new_sd[key] = torch.zeros_like(target)
            elif key == "type_embedding.weight":
                filled = target.clone()
                filled[: old_sd[key].shape[0]] = old_sd[key]
                new_sd[key] = filled
            elif key == "global_proj.0.weight":
                grown = torch.zeros_like(target)
                grown[:, : old_sd[key].shape[1]] = old_sd[key]
                new_sd[key] = grown
            elif (
                key.startswith("group_projs.")
                and key.endswith(".0.weight")
                and key in old_sd
                and old_sd[key].shape[1] < target.shape[1]
            ):
                grown = torch.zeros_like(target)
                grown[:, : old_sd[key].shape[1]] = old_sd[key]
                new_sd[key] = grown
            elif key in old_sd and old_sd[key].shape == target.shape:
                new_sd[key] = old_sd[key].clone()
        expanded.load_state_dict(new_sd)

        payload = encode_entity_tokens(
            {
                "phase": "selecting_hand",
                "hand": [{"rank": "Ace", "suit": "Hearts", "base_chips": 11.0}],
                "jokers": [{"key": "j_joker", "sell_cost": 2}],
                "blind": {"key": "bl_needle", "is_boss": True, "disabled": False},
                "upcoming_boss_key": "bl_wall",
                "stake_scaling": 3.0,
                "enable_eternals_in_shop": True,
            }
        )
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        old_g = g[..., : GLOBAL_DIM + 4]
        old_groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32)[..., : legacy_dims[name]]
            for name in ENTITY_TOKEN_GROUPS
        ]
        new_groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        legacy.eval()
        expanded.eval()
        with torch.no_grad():
            a = legacy(old_g, old_groups, cats[:, :43], pad[:, :44])
            b = expanded(g, new_groups, cats, pad)
        for key in ("policy_logits", "value", "p_win_logit", "ante_pred", "features"):
            self.assertTrue(
                torch.allclose(a[key], b[key], atol=1e-6, rtol=0.0),
                f"context-expanded init diverged in {key}",
            )

        expanded.train()
        expanded.zero_grad(set_to_none=True)
        out = expanded(g, new_groups, cats, pad)
        loss = out["policy_logits"].pow(2).sum() + out["value"].pow(2).sum()
        loss.backward()
        fuse_grad = expanded.context_fuse.weight.grad
        self.assertIsNotNone(fuse_grad)
        assert fuse_grad is not None
        self.assertGreater(float(fuse_grad.norm()), 1e-4)

    def test_masked_context_tokens_are_zeroed_in_context_fuse(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import (
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            encode_entity_tokens,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
        )
        self.assertIsNotNone(model.context_fuse)
        assert model.context_fuse is not None
        # Non-zero fuse weights are required for this test to actually exercise masking.
        with torch.no_grad():
            model.context_fuse.weight.normal_(mean=0.0, std=0.2)
            model.context_fuse.bias.normal_(mean=0.0, std=0.2)
        model.eval()

        def _tensors(snap: dict) -> tuple:
            payload = encode_entity_tokens(snap)
            groups = [
                torch.tensor([payload["groups"][name]], dtype=torch.float32)
                for name in TOKEN_GROUPS
            ]
            return (
                torch.tensor([payload["global"]], dtype=torch.float32),
                groups,
                torch.tensor([payload["cat_ids"]], dtype=torch.long),
                torch.tensor([payload["pad_mask"]], dtype=torch.bool),
            )

        # No vouchers/tags: both appended context tokens are masked.
        g, groups, cats, pad = _tensors({"phase": "blind_select"})
        self.assertEqual(pad[0, -2:].tolist(), [True, True])
        with torch.no_grad():
            ref = model(g, groups, cats, pad)
        noisy_groups = [x.clone() for x in groups]
        for name in ("vouchers", "tags"):
            gi = TOKEN_GROUPS.index(name)
            noisy_groups[gi] = 100.0 * torch.randn_like(noisy_groups[gi])
        noisy_cats = cats.clone()
        slot_offset = sum(
            GROUP_MAX_SLOTS[n] for n in TOKEN_GROUPS[: TOKEN_GROUPS.index("vouchers")]
        )
        noisy_cats[:, slot_offset:, :] = 1
        with torch.no_grad():
            noisy = model(g, noisy_groups, noisy_cats, pad)
        for key in ("policy_logits", "value", "p_win_logit", "ante_pred", "features"):
            self.assertTrue(
                torch.allclose(ref[key], noisy[key], atol=1e-5, rtol=0.0),
                f"masked context token leaked into {key}",
            )

        # Tags present, vouchers empty: corrupting the masked vouchers token must not
        # change outputs, while changing the active tags token must change them.
        snap_tags = {
            "phase": "blind_select",
            "blind_tags": ["tag_skip"],
            "held_tags": ["tag_double"],
        }
        g2, groups2, cats2, pad2 = _tensors(snap_tags)
        self.assertEqual(pad2[0, -2:].tolist(), [True, False])
        with torch.no_grad():
            base = model(g2, groups2, cats2, pad2)
            voucher_only = [x.clone() for x in groups2]
            voucher_only[TOKEN_GROUPS.index("vouchers")] = 50.0 * torch.randn_like(
                voucher_only[TOKEN_GROUPS.index("vouchers")]
            )
            no_voucher = model(g2, voucher_only, cats2, pad2)
        for key in ("policy_logits", "value", "features"):
            self.assertTrue(
                torch.allclose(base[key], no_voucher[key], atol=1e-5, rtol=0.0),
                f"masked vouchers token leaked into {key}",
            )
        with torch.no_grad():
            tags_changed = [x.clone() for x in groups2]
            tags_changed[TOKEN_GROUPS.index("tags")] = 2.0 * torch.randn_like(
                tags_changed[TOKEN_GROUPS.index("tags")]
            )
            moved = model(g2, tags_changed, cats2, pad2)
        self.assertGreater(float((base["features"] - moved["features"]).abs().max().item()), 1e-5)

        # Legacy 47-token config (8 groups: 5 entity + 3 context) still loads and runs.
        legacy_names = TOKEN_GROUPS[:8]
        legacy_cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "policy_head_mode": "phase_multi",
            "token_groups": list(legacy_names),
            "context_groups": ["boss", "hand_levels", "deck_summary"],
            "group_dims": {name: GROUP_DIMS[name] for name in legacy_names},
            "group_max_slots": {name: GROUP_MAX_SLOTS[name] for name in legacy_names},
        }
        from balatro_fsd.training.token_model import model_kwargs_from_config

        legacy = BalatroEntityTokenTransformer(**model_kwargs_from_config(legacy_cfg))
        self.assertEqual(int(legacy.token_seq_len), 47)
        self.assertEqual(legacy.context_fuse.weight.shape[1], 3 * 64)
        idx = [TOKEN_GROUPS.index(name) for name in legacy_names]
        with torch.no_grad():
            legacy_out = legacy(
                g2[..., : GLOBAL_DIM + 4],
                [groups2[i] for i in idx],
                cats2[:, :46],
                pad2[:, :47],
            )
        self.assertEqual(tuple(legacy_out["policy_logits"].shape), (1, 36))

    def test_head_dim_rule_and_nhead8_forward(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        # d_model=256 / nhead=8 -> head_dim=32 (allowed).
        model8 = BalatroEntityTokenTransformer(
            d_model=256, nhead=8, num_layers=2, dim_feedforward=64
        )
        payload = encode_entity_tokens({"phase": "selecting_hand"})
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        out = model8(g, groups, cats, pad)
        self.assertEqual(tuple(out["policy_logits"].shape), (1, 36))

        # d_model/nhead must divide evenly and keep head_dim >= 32.
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(d_model=256, nhead=5)
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(d_model=256, nhead=16)
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(d_model=128, nhead=8)

    def test_phase_multi_head_routing_preserves_action_indices(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        payload = encode_entity_tokens({"phase": "selecting_hand"})
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        model = BalatroEntityTokenTransformer(
            d_model=128,
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
            policy_head_mode="phase_multi",
        )
        self.assertEqual(model.policy_head_mode, "phase_multi")
        self.assertIsNone(model.policy_head)

        # Pure shop phase (global obs[3] = 1.0) must route exactly through shop_head.
        g_shop = g.clone()
        g_shop[:, :6] = 0.0
        g_shop[:, 3] = 1.0
        with torch.no_grad():
            cls_out = model.encode_sequence(g_shop, groups, cats, pad)
            out = model(g_shop, groups, cats, pad)
        expected = model.shop_head(cls_out)
        self.assertTrue(torch.allclose(out["policy_logits"], expected, atol=1e-6))
        self.assertEqual(tuple(out["policy_logits"].shape), (1, 36))

        # Multi-phase blend follows the teacher's weights exactly.
        g_mix = g.clone()
        g_mix[:, :6] = 0.0
        g_mix[:, 1] = 0.4
        g_mix[:, 3] = 0.6
        with torch.no_grad():
            cls_mix = model.encode_sequence(g_mix, groups, cats, pad)
            out_mix = model(g_mix, groups, cats, pad)
        expected_mix = 0.4 * model.combat_head(cls_mix) + 0.6 * model.shop_head(cls_mix)
        self.assertTrue(torch.allclose(out_mix["policy_logits"], expected_mix, atol=1e-6))

    def test_default_phase_multi_matches_teacher_routing(self) -> None:
        import torch

        from balatro_fsd.training.token_encoder import encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        payload = encode_entity_tokens({"phase": "blind_select"})
        g = torch.tensor([payload["global"]], dtype=torch.float32)
        groups = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32) for name in TOKEN_GROUPS
        ]
        cats = torch.tensor([payload["cat_ids"]], dtype=torch.long)
        pad = torch.tensor([payload["pad_mask"]], dtype=torch.bool)
        model = BalatroEntityTokenTransformer(
            d_model=128, nhead=4, num_layers=2, dim_feedforward=64
        )
        self.assertEqual(model.policy_head_mode, "phase_multi")
        self.assertIsNone(model.policy_head)

        # phase one-hot indices: 0 blind_select, 1 selecting_hand, 2 round_eval,
        # 3 shop, 4 pack_opening, 5 game_over. Matches MLP teacher routed heads.
        cases = [
            (0, "blind_head"),
            (2, "blind_head"),
            (1, "combat_head"),
            (3, "shop_head"),
            (4, "pack_head"),
            (5, "action_net"),
        ]
        for phase_idx, head_name in cases:
            g_phase = g.clone()
            g_phase[:, :6] = 0.0
            g_phase[:, phase_idx] = 1.0
            with torch.no_grad():
                cls_out = model.encode_sequence(g_phase, groups, cats, pad)
                out = model(g_phase, groups, cats, pad)
                expected = getattr(model, head_name)(cls_out)
            self.assertTrue(torch.allclose(out["policy_logits"], expected, atol=1e-6))

    def test_token_policy_adapter_output_contract(self) -> None:
        import tempfile

        import torch

        from balatro_fsd.schema import OperationMode
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy
        from balatro_fsd.training.encoder import (
            action_to_macro_id,
            encode_hybrid_obs_and_mask,
            macro_id_to_action,
        )
        from balatro_fsd.training.token_encoder import GLOBAL_DIM, encode_entity_tokens
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            d_model=128,
            nhead=4,
            num_layers=2,
            dim_feedforward=64,
            policy_head_mode="single",
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tiny_token.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "d_model": 128,
                        "nhead": 4,
                        "num_layers": 2,
                        "dim_feedforward": 64,
                        "num_actions": 36,
                        "policy_head_mode": "single",
                    },
                },
                ckpt,
            )
            policy = TokenTransformerPolicy(ckpt, device="cpu")

        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertTrue(files)
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            snap = payload["snapshot"]
            mask = payload["mask"]
            obs_vec, amask = encode_hybrid_obs_and_mask(snap, mask, None)
            token_payload = encode_entity_tokens(
                snap,
                global_feats=obs_vec[:GLOBAL_DIM],
                solver_feats=obs_vec[policy.SOLVER_START : policy.SOLVER_START + 4],
            )
            with torch.no_grad():
                out = policy.model(
                    torch.tensor([token_payload["global"]], dtype=torch.float32),
                    [
                        torch.tensor([token_payload["groups"][name]], dtype=torch.float32)
                        for name in TOKEN_GROUPS
                    ],
                    torch.tensor([token_payload["cat_ids"]], dtype=torch.long),
                    torch.tensor([token_payload["pad_mask"]], dtype=torch.bool),
                )
            masked = out["policy_logits"].masked_fill(
                ~torch.tensor([amask], dtype=torch.bool), -1e9
            )
            expected_macro = int(masked.argmax(dim=-1).item())

            decision = policy.decide(snap, mask, mode=OperationMode.FSD, combat=None)
            self.assertEqual(decision.source, policy.name)
            self.assertIsNotNone(decision.action)
            chosen_macro = action_to_macro_id(decision.action)
            self.assertEqual(chosen_macro, expected_macro)
            self.assertTrue(amask[expected_macro])
            self.assertEqual(macro_id_to_action(chosen_macro, snap, mask)[0], decision.action)
            self.assertTrue(decision.proposals)
            self.assertEqual(decision.proposals[0].action, decision.action)
            for proposal in decision.proposals:
                pid = action_to_macro_id(proposal.action)
                self.assertIsNotNone(pid)
                self.assertTrue(amask[pid])
            self.assertGreaterEqual(decision.p_win, 0.0)
            self.assertLessEqual(decision.p_win, 1.0)
            self.assertGreaterEqual(decision.latency_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
