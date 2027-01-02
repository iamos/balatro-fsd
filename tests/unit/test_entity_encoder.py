import json
import unittest
from pathlib import Path

from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    HYBRID_OBS_DIM,
    ITEM_KEY_TO_ID,
    JOKER_KEY_TO_ID,
    MACRO_ID_REROLL_BOSS,
    MAX_ENTITIES,
    NUM_MACRO_ACTIONS,
    action_to_macro_id,
    encode_hybrid_obs_and_mask,
    encode_state,
    encode_state_v2,
    macro_id_to_action,
)

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class EntityEncoderUnitTest(unittest.TestCase):
    def test_encode_state_and_action_mapping_on_all_fixtures(self) -> None:
        self.assertEqual(NUM_MACRO_ACTIONS, 36)
        self.assertEqual(GLOBAL_DIM, 177)
        self.assertEqual(HYBRID_OBS_DIM, 769)
        self.assertEqual(len(JOKER_KEY_TO_ID), 150)

        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertEqual(len(files), 5)

        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            snap = payload["snapshot"]
            mask = payload["mask"]
            expected_action = payload["expected_decision"]["action"]

            g, ent, pad, amask, jids = encode_state_v2(snap, mask)
            self.assertEqual(len(g), GLOBAL_DIM)
            self.assertEqual(len(ent), MAX_ENTITIES)
            self.assertTrue(all(len(row) == ENTITY_DIM for row in ent))
            self.assertEqual(len(pad), MAX_ENTITIES)
            self.assertEqual(len(amask), NUM_MACRO_ACTIONS)
            self.assertEqual(len(jids), MAX_ENTITIES)

            obs_vec, hybrid_mask = encode_hybrid_obs_and_mask(snap, mask, None)
            self.assertEqual(len(obs_vec), HYBRID_OBS_DIM)
            self.assertEqual(len(hybrid_mask), NUM_MACRO_ACTIONS)

            macro_id = action_to_macro_id(expected_action)
            self.assertIsNotNone(macro_id, f"Unmapped action in {path.name}: {expected_action}")
            assert macro_id is not None
            self.assertTrue(
                amask[macro_id],
                f"Expected macro_id {macro_id} ({expected_action}) masked out in {path.name}",
            )

            reconstructed, label = macro_id_to_action(macro_id, snap, mask)
            self.assertEqual(reconstructed[0], expected_action[0])
            self.assertTrue(len(label) > 0)

    def test_macro_v2_sell_joker_and_consumable_masking_rules(self) -> None:
        base_joker = {
            "index": 0,
            "sort_id": 1,
            "key": "j_green_joker",
            "name": "Green Joker",
            "edition": None,
            "sell_cost": 3,
            "eternal": False,
            "perishable": False,
            "rental": False,
            "debuffed": False,
            "chips_val": 0.0,
            "mult_val": 8.0,
            "x_mult_val": 1.0,
            "is_scaling": True,
            "scaling_counter": 8.0,
        }
        base_mask = {
            "sellable_joker_indices": [0],
            "sellable_consumable_indices": [0],
            "usable_consumable_indices": [0, 1],
            "usable_consumable_choices": [
                {"index": 0, "targets": None},
                {"index": 1, "targets": [0]},
            ],
            "can_next_round": True,
            "can_play_hand": True,
        }

        # Shop: sell joker legal, planet/no-target consumable (idx 0) legal, hand-targeted (idx 1)
        # blocked.
        shop_snap = {
            "phase": "shop",
            "jokers": [base_joker],
            "hand": [{"rank": "Ace", "suit": "Hearts", "base_chips": 11.0}],
            "consumables": [],
            "shop_items": [],
            "pack_cards": [],
        }
        _, ent_shop, _, shop_mask, jids_shop = encode_state_v2(shop_snap, base_mask)
        self.assertEqual(jids_shop[1], JOKER_KEY_TO_ID["j_green_joker"])
        self.assertGreater(ent_shop[1][7], 0.0)  # mult_val > 0
        self.assertEqual(ent_shop[1][9], 1.0)  # is_scaling == True
        self.assertTrue(shop_mask[26])  # Sell Joker #0 legal in shop
        self.assertTrue(shop_mask[31])  # Planet/no-target consumable legal in shop
        self.assertTrue(shop_mask[32])  # Hand-targeted Tarot phase-gate removed (engine decides)

        # Selecting hand (non-Verdant Leaf): phase gate removed, engine mask controls legality.
        hand_snap = {
            **shop_snap,
            "phase": "selecting_hand",
            "blind": {"name": "The Club", "is_boss": True, "disabled": False},
        }
        _, _, _, hand_mask = encode_state(hand_snap, base_mask)
        self.assertTrue(hand_mask[26])
        self.assertTrue(hand_mask[31])
        self.assertTrue(hand_mask[32])

        # BlindSelect / PackOpening: legal sell/use actions are no longer hidden by phase.
        blind_snap = {**shop_snap, "phase": "blind_select", "blind": None}
        _, _, _, blind_mask = encode_state(blind_snap, base_mask)
        self.assertTrue(blind_mask[26])
        self.assertTrue(blind_mask[31])
        self.assertTrue(blind_mask[32])
        self.assertTrue(blind_mask[34])

        # Selecting hand under active Verdant Leaf: sell joker legal!
        verdant_snap = {
            **hand_snap,
            "blind": {"name": "Verdant Leaf", "is_boss": True, "disabled": False},
        }
        _, _, _, verdant_mask = encode_state(verdant_snap, base_mask)
        self.assertTrue(verdant_mask[26])

        # Roundtrip mapping for new actions
        self.assertEqual(action_to_macro_id(["SellCard", "jokers", 2]), 28)
        self.assertEqual(action_to_macro_id(["UseConsumable", 1, [0]]), 32)
        self.assertEqual(macro_id_to_action(28, shop_snap, base_mask)[0], ["SellCard", "jokers", 2])
        self.assertEqual(macro_id_to_action(32, hand_snap, base_mask)[0], ["UseConsumable", 1, [0]])

    def test_obs_v2_1_poker_hands_and_deck_summary_encoding(self) -> None:
        self.assertEqual(GLOBAL_DIM, 177)
        self.assertEqual(MAX_ENTITIES, 28)
        self.assertEqual(HYBRID_OBS_DIM, 769)
        hands = [
            {
                "name": f"Hand{i}",
                "level": 1 if i != 6 else 5,
                "chips": 35.0 if i != 6 else 95.0,
                "mult": 4.0 if i != 6 else 12.0,
                "played": 0,
            }
            for i in range(12)
        ]
        snap = {
            "phase": "shop",
            "deck_total": 52,
            "deck_remaining": 52,
            "joker_limit": 5,
            "poker_hands": hands,
            "deck_summary": {
                "suit_counts": [20, 10, 11, 11],
                "face_cards": 12,
                "aces": 4,
                "enhanced_cards": 6,
                "steel_cards": 3,
                "glass_cards": 2,
                "gold_cards": 1,
                "edition_cards": 2,
                "seal_cards": 4,
            },
            "jokers": [
                {"key": "j_cavendish", "x_mult_val": 3.0},
            ],
            "hand": [],
            "consumables": [{"key": "c_jupiter", "set": "Planet", "sell_cost": 1}],
            "shop_items": [],
            "shop_vouchers": [{"key": "v_grabber", "set": "Voucher", "cost": 10}],
            "shop_boosters": [{"key": "p_celestial_normal_1", "set": "Booster", "cost": 4}],
            "pack_cards": [],
            "upcoming_boss_key": "bl_wall",
            "blind": {"key": "bl_needle", "name": "The Needle", "is_boss": True, "disabled": False},
            "used_vouchers": ["v_seed_money"],
            "blind_tags": ["tag_investment", "tag_negative"],
            "free_rerolls": 1,
        }
        g, ent, _, _, jids = encode_state_v2(snap, {})
        self.assertGreater(g[16 + 6], g[16 + 11])  # Upgraded Flush (idx 6) > Lv1 High Card (idx 11)
        self.assertAlmostEqual(g[28 + 3], (5.0 - 1.0) / 8.0, places=4)  # Flush is std_i=3 (h_idx=6)
        self.assertAlmostEqual(g[37], 20.0 / 52.0, places=4)  # Hearts ratio
        self.assertAlmostEqual(g[44], 3.0 / 52.0, places=4)  # Steel ratio
        self.assertGreater(g[48], 0.0)  # xMult joker count > 0
        self.assertGreater(g[49], 0.0)  # aggregate xMult > 1.0
        self.assertEqual(g[50 + 24], 0.5)  # upcoming bl_wall
        self.assertEqual(g[50 + 17], 1.0)  # active bl_needle
        self.assertEqual(g[78], 1.0)  # is_boss
        self.assertEqual(g[80 + 27], 1.0)  # owned v_seed_money
        self.assertGreater(g[112], 0.0)  # Small blind skip tag
        self.assertGreater(g[113], 0.0)  # Big blind skip tag
        self.assertGreater(g[114], 0.0)  # free_rerolls
        # Unified item ID embeddings aligned across Jokers, Consumables, Vouchers, Boosters
        self.assertEqual(jids[0], ITEM_KEY_TO_ID["j_cavendish"])
        self.assertEqual(jids[1], ITEM_KEY_TO_ID["c_jupiter"])
        self.assertEqual(jids[2], ITEM_KEY_TO_ID["v_grabber"])
        self.assertEqual(jids[3], ITEM_KEY_TO_ID["p_celestial_normal_1"])
        self.assertEqual(ent[2][16], 1.0)  # voucher shop entity flag
        self.assertEqual(ent[3][12], 1.0)  # booster shop entity flag

    def test_ux_guard_anti_suicide_and_the_mouth_guard(self) -> None:
        base_mask = {
            "can_play_hand": True,
            "can_discard": True,
        }
        # Final hand + discards left + fails to clear => PlayHand blocked to avoid guaranteed death.
        needle_snap = {
            "phase": "selecting_hand",
            "hands_left": 1,
            "discards_left": 2,
            "chips": 0.0,
            "blind_chips": 1000.0,
            "blind": {"key": "bl_needle", "name": "The Needle", "is_boss": True, "disabled": False},
            "hand": [],
            "jokers": [],
            "consumables": [],
            "shop_items": [],
            "pack_cards": [],
        }
        _, m_needle = encode_hybrid_obs_and_mask(
            needle_snap,
            base_mask,
            {"expected_score": 400.0, "clears_blind": False, "hand_type": "Pair"},
        )
        self.assertFalse(m_needle[3])
        self.assertTrue(m_needle[4])

        # The Mouth Turn 1 with High Card Lv1 and discards remaining => PlayHand blocked.
        mouth_snap = {
            "phase": "selecting_hand",
            "hands_left": 4,
            "discards_left": 2,
            "chips": 0.0,
            "blind_chips": 1000.0,
            "blind": {"key": "bl_mouth", "name": "The Mouth", "is_boss": True, "disabled": False},
            "poker_hands": [{"level": 1, "chips": 10.0, "mult": 1.0} for _ in range(12)],
            "hand": [],
            "jokers": [],
            "consumables": [],
            "shop_items": [],
            "pack_cards": [],
        }
        _, m_mouth = encode_hybrid_obs_and_mask(
            mouth_snap,
            base_mask,
            {"expected_score": 50.0, "clears_blind": False, "hand_type": "High Card"},
        )
        self.assertFalse(m_mouth[3])
        self.assertTrue(m_mouth[4])

        # Zero-score combat (Mouth lock with no valid hand / The Eye repeated hand): Discard forced.
        _, m_zero = encode_hybrid_obs_and_mask(
            mouth_snap,
            base_mask,
            {"expected_score": 0.0, "clears_blind": False, "hand_type": "High Card"},
        )
        self.assertFalse(m_zero[3])
        self.assertTrue(m_zero[4])
        # Without a legal discard, PlayHand must remain available.
        _, m_zero_no_discard = encode_hybrid_obs_and_mask(
            mouth_snap,
            {"can_play_hand": True, "can_discard": False},
            {"expected_score": 0.0, "clears_blind": False, "hand_type": "High Card"},
        )
        self.assertTrue(m_zero_no_discard[3])

    def test_macro_v3_reroll_boss_and_sell_consumable_roundtrip(self) -> None:
        snap_blind = {
            "phase": "blind_select",
            "blind_on_deck": "Small",
            "interest_cap": 50,
            "reroll_cost": 5,
            "consumable_limit": 2,
            "pack_choices_left": 0,
            "shop_free": True,
            "skips": 2,
            "hands_played": 8,
            "unused_discards": 4,
            "hand_size": 8,
            "bankrupt_at": -20,
            "last_tarot_planet": "c_jupiter",
            "held_tags": ["tag_double", "tag_investment"],
            "round_played_hands": [False] * 6 + [True] + [False] * 5,
            "poker_hands": [
                {"level": 1, "chips": 10.0, "mult": 1.0, "played": 4} for _ in range(12)
            ],
            "deck_total": 52,
            "deck_remaining": 44,
            "deck_summary": {
                "gold_cards": 3,
                "remaining_suit_counts": [12, 11, 11, 10],
                "remaining_rank_counts": [4] * 4 + [0] * 9,
            },
            "hand": [],
            "jokers": [],
            "consumables": [],
            "shop_items": [],
            "pack_cards": [],
        }
        mask_blind = {"can_select_blind": True, "can_reroll_boss": True}

        g, _, _, default_mask = encode_state(snap_blind, mask_blind)
        self.assertEqual(len(g), 177)
        self.assertEqual(len(default_mask), 36)
        self.assertEqual(g[115], 1.0)  # Small blind on deck
        self.assertAlmostEqual(g[118], 0.5, places=4)  # interest_cap=50 -> 0.5
        self.assertEqual(g[122], 1.0)  # shop_free
        self.assertEqual(g[141 + 6], 1.0)  # round_played_hands[6]
        self.assertAlmostEqual(g[153], 4.0 / 44.0, places=4)  # remaining_rank_counts[0]
        self.assertAlmostEqual(g[166], 12.0 / 44.0, places=4)  # remaining_suit_counts[0]
        self.assertEqual(g[171], 1.0)  # tag_double
        self.assertEqual(g[172], 1.0)  # tag_investment
        self.assertEqual(g[176], 1.0)  # last_tarot_planet

        self.assertTrue(default_mask[MACRO_ID_REROLL_BOSS])
        self.assertEqual(action_to_macro_id(["RerollBoss"]), MACRO_ID_REROLL_BOSS)
        act, _ = macro_id_to_action(MACRO_ID_REROLL_BOSS, snap_blind, mask_blind)
        self.assertEqual(act, ["RerollBoss"])

        snap_shop = {
            "phase": "shop",
            "hand": [],
            "jokers": [],
            "consumables": [],
            "shop_items": [],
            "pack_cards": [],
        }
        mask_shop = {"can_next_round": True, "sellable_consumable_indices": [0, 1]}
        _, _, _, shop_mask = encode_state(snap_shop, mask_shop)
        self.assertTrue(shop_mask[34])
        self.assertTrue(shop_mask[35])
        self.assertEqual(action_to_macro_id(["SellCard", "consumables", 1]), 35)
        sell_act, _ = macro_id_to_action(35, snap_shop, mask_shop)
        self.assertEqual(sell_act, ["SellCard", "consumables", 1])


if __name__ == "__main__":
    unittest.main()
