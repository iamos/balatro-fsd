"""Exporter -> PlayerViewAdapter -> rules -> encoder shop/combat parity regressions.

Covers the Windows live RED/BLACK stake=4 exporter audit:

* Shop payloads from the exporter keep BuyCard / RedeemVoucher / OpenBooster /
  Reroll / NextRound legal when dollars and shop cards are present.
* PlayerView keeps ``shop`` visible during a pack opened from the shop, but
  voucher/booster purchase actions must stay SHOP-only (same phase gate as the
  BalatroBot adapter) so pack_opening never leaks shop actions into the mask.
* Selecting hand parity for a stake=4, 11-card (Juggle tag) hand including card
  ordering, deck_summary, physics_summary v2, and a 0.0 Sim-vs-Exporter
  encoding diff.
* Vanilla The Eye stores played hand types in ``G.GAME.blind.hands`` (a
  hand-name -> bool map); the exporter must surface true entries as eye_hands
  and round_played_hands.
"""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    normalize_snapshot_dict,
)
from balatro_fsd.strategy.combat_physics import (
    build_physics_summary_py,
    build_play_subsets_py,
    compute_physics_probe_py,
    estimate_boss_impact_py,
)
from balatro_fsd.strategy.physics_formulas import POKER_HAND_NAMES
from balatro_fsd.training.encoder import encode_hybrid_obs_and_mask
from balatro_fsd.training.token_encoder import encode_entity_tokens
from tests.unit.test_lua_companion_exporter import (
    FRONT_RANK,
    FRONT_SUIT,
    _load_exporter,
    _lua_table,
    _make_g,
    _mock_card,
    _standard_deck,
)

try:  # pragma: no cover - environment dependent
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
PV_FIXTURES = REPO / "tests" / "fixtures" / "player_view"
SELECTING_FIXTURE = REPO / "tests" / "fixtures" / "selecting_hand.json"
HAS_LUPA = LuaRuntime is not None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_card_sort_ids(snapshot: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(snapshot)
    for key in (
        "hand",
        "jokers",
        "consumables",
        "shop_items",
        "shop_vouchers",
        "shop_boosters",
        "pack_cards",
    ):
        for card in out.get(key) or []:
            if isinstance(card, dict):
                card.pop("sort_id", None)
    return out


def _physics_summary_v2(snapshot: dict[str, Any], mask: dict[str, Any]) -> list[float]:
    play_subsets = build_play_subsets_py(snapshot, mask)
    combat = play_subsets.get("combat")
    probe_hint, probe_detail = compute_physics_probe_py(snapshot, mask)
    _ = probe_hint
    _boss_hint, boss_detail = estimate_boss_impact_py(snapshot)
    return build_physics_summary_py(
        snapshot,
        combat,
        play_subsets.get("summary"),
        boss_detail,
        probe_detail=probe_detail,
    )


class ShopStake4ExporterParityTest(unittest.TestCase):
    def test_python_shop_payload_stake4_mask_open_and_sim_encoding_diff_zero(self) -> None:
        view = _load_json(PV_FIXTURES / "player_view_shop.json")
        sim = _load_json(PV_FIXTURES / "sim_state_shop.json")
        view["run"]["stake"] = 4
        view["game"]["dollars"] = 10

        snapshot, mask = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(snapshot["dollars"], 10)
        self.assertEqual(snapshot["stake"], 4)
        self.assertTrue(snapshot["enable_eternals_in_shop"])
        self.assertEqual(snapshot["stake_scaling"], 2.0)
        self.assertTrue(snapshot["no_blind_reward_small"])
        self.assertEqual(
            [(item["key"], item["set"], item["cost"]) for item in snapshot["shop_items"]],
            [("c_fool", "Tarot", 3), ("j_swashbuckler", "Joker", 4)],
        )
        self.assertEqual(mask["buyable_shop_indices"], [0, 1])
        self.assertEqual(mask["redeemable_voucher_indices"], [0])
        self.assertEqual(mask["openable_booster_indices"], [0, 1])
        self.assertTrue(mask["can_reroll"])
        self.assertTrue(mask["can_next_round"])
        self.assertEqual(mask["legal_action_count"], 7)

        # Sim reference for the same canonical fixture state at stake=4 / $10.
        expected_snapshot = copy.deepcopy(sim["snapshot"])
        expected_snapshot.update(
            {
                "stake": 4,
                "dollars": 10,
                "no_blind_reward_small": True,
                "stake_scaling": 2.0,
                "enable_eternals_in_shop": True,
                "probabilities_normal": 1.0,
            }
        )
        expected_mask = copy.deepcopy(sim["mask"])
        expected_mask["redeemable_voucher_indices"] = [0]
        expected_mask["legal_action_count"] = 7

        norm_snap = normalize_snapshot_dict(snapshot)
        norm_expected = normalize_snapshot_dict(expected_snapshot)
        self.assertEqual(_strip_card_sort_ids(norm_snap), _strip_card_sort_ids(norm_expected))
        self.assertEqual(mask, expected_mask)

        enc_a = encode_entity_tokens(norm_snap, obs_version="v11_zero_drop_p2")
        enc_b = encode_entity_tokens(norm_expected, obs_version="v11_zero_drop_p2")
        self.assertEqual(enc_a["global"], enc_b["global"])
        self.assertEqual(enc_a["groups"], enc_b["groups"])
        self.assertEqual(enc_a["cat_ids"], enc_b["cat_ids"])
        self.assertEqual(enc_a["pad_mask"], enc_b["pad_mask"])

        ps_a = _physics_summary_v2(norm_snap, mask)
        ps_b = _physics_summary_v2(norm_expected, expected_mask)
        self.assertEqual(len(ps_a), 64)
        self.assertEqual(ps_a, ps_b)
        self.assertEqual(
            max(abs(a - b) for a, b in zip(ps_a, ps_b, strict=True)), 0.0
        )

        # Pointer masks expose the shop entities for the live representable layout.
        obs, amask = encode_hybrid_obs_and_mask(norm_snap, mask)
        self.assertGreater(len(obs), 0)
        from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

        at_mask, ent_mask = _pointer_legal_masks(norm_snap, amask, mask)
        for action_type in (5, 7, 8, 9, 10):
            self.assertTrue(at_mask[action_type], action_type)
        self.assertEqual([i for i, ok in enumerate(ent_mask[5]) if ok], [31, 32])
        self.assertEqual([i for i, ok in enumerate(ent_mask[7]) if ok], [33])
        self.assertEqual([i for i, ok in enumerate(ent_mask[8]) if ok], [34, 35])

    def test_pack_opening_with_shop_visible_does_not_leak_shop_actions(self) -> None:
        view = _load_json(PV_FIXTURES / "player_view_shop.json")
        view["run"]["stake"] = 4
        view["game"]["dollars"] = 10
        view["phase"] = "pack_opening"
        pack_card = copy.deepcopy(view["shop"]["boosters"][0])
        pack_card.update(
            {
                "id": 990001,
                "key": "j_joker",
                "cost": 4,
                "sell_cost": 2,
                "sellable": True,
            }
        )
        view["pack"] = {
            "kind": "Buffoon",
            "choices_remaining": 1,
            "cards": [pack_card],
        }
        # The exporter/jackdaw PlayerView keeps the shop visible during a pack
        # opened from the shop; voucher/booster masks must still stay SHOP-only.
        self.assertIsInstance(view["shop"], dict)
        self.assertTrue(view["shop"]["vouchers"])
        self.assertTrue(view["shop"]["boosters"])

        snapshot, mask = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(mask["phase"], "pack_opening")
        self.assertEqual(mask["buyable_shop_indices"], [])
        self.assertEqual(mask["redeemable_voucher_indices"], [])
        self.assertEqual(mask["openable_booster_indices"], [])
        self.assertEqual(mask["buy_and_use_choices"], [])
        self.assertTrue(mask["can_skip_pack"])
        self.assertEqual(mask["pickable_pack_indices"], [0])
        self.assertEqual(mask["legal_action_count"], 2)

        _, amask = encode_hybrid_obs_and_mask(snapshot, mask)
        from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

        at_mask, ent_mask = _pointer_legal_masks(snapshot, amask, mask)
        self.assertFalse(at_mask[5])
        self.assertFalse(at_mask[7])
        self.assertFalse(at_mask[8])
        self.assertTrue(at_mask[11])
        self.assertEqual([i for i, ok in enumerate(ent_mask[11]) if ok], [39])

    def test_the_eye_exporter_reads_vanilla_blind_hands_map(self) -> None:
        view = _load_json(PV_FIXTURES / "player_view_shop.json")
        view["phase"] = "selecting_hand"
        view["shop"] = None
        view["blind"] = {
            "key": "bl_eye",
            "name": "The Eye",
            "chips": 1500,
            "mult": 2.0,
            "dollars": 5,
            "boss": True,
            "disabled": False,
            "eye_hands": ["Straight", "Pair"],
            "mouth_hand": None,
        }
        snapshot, _mask = PlayerViewAdapter(strict=True).translate(view)
        played = {
            name
            for name, flag in zip(
                POKER_HAND_NAMES, snapshot["round_played_hands"], strict=True
            )
            if flag
        }
        self.assertEqual(played, {"Pair", "Straight"})


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class LuaExporterShopCombatParityTest(unittest.TestCase):
    def test_lua_shop_stake4_mask_open_and_no_pack_phase_leak(self) -> None:
        lua, exporter = _load_exporter()
        mock_g = _make_g(
            "shop",
            game_overrides={
                "dollars": 10,
                "stake": 4,
                "round": 1,
                "selected_back": {"effect": {"center": {"key": "b_red"}}},
                "round_resets": {
                    "ante": 1,
                    "blind_choices": {
                        "Small": "bl_small",
                        "Big": "bl_big",
                        "Boss": "bl_goad",
                    },
                    "blind_states": {
                        "Small": "Defeated",
                        "Big": "Upcoming",
                        "Boss": "Upcoming",
                    },
                    "blind_tags": {
                        "Small": "tag_juggle",
                        "Big": "tag_economy",
                    },
                    "boss_rerolled": False,
                },
            },
            current_round={
                "hands_left": 4,
                "discards_left": 4,
                "reroll_cost": 5,
                "free_rerolls": 0,
                "hands_played": 0,
                "discards_used": 0,
                "dollars": 0,
            },
            shop_jokers=[
                _mock_card("j_joker", sort_id=30, set_name="Joker", cost=4),
                _mock_card("c_fool", sort_id=31, set_name="Tarot", cost=3),
            ],
            shop_vouchers=[
                _mock_card("v_crystal_ball", sort_id=32, set_name="Voucher", cost=10)
            ],
            shop_booster=[
                _mock_card("p_buffoon_normal_1", sort_id=33, set_name="Booster", cost=4),
                _mock_card("p_standard_jumbo_1", sort_id=34, set_name="Booster", cost=6),
            ],
            deck=[],
        )
        lua.globals().G = _lua_table(lua, mock_g)
        view = json.loads(exporter.export_json())
        self.assertEqual(view["phase"], "shop")
        self.assertEqual(view["run"]["stake"], 4)
        self.assertEqual(view["game"]["dollars"], 10)
        self.assertEqual([c["key"] for c in view["shop"]["jokers"]], ["j_joker", "c_fool"])
        self.assertEqual(
            [c["key"] for c in view["shop"]["boosters"]],
            ["p_buffoon_normal_1", "p_standard_jumbo_1"],
        )
        snapshot, mask = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(mask["buyable_shop_indices"], [0, 1])
        self.assertEqual(mask["redeemable_voucher_indices"], [0])
        self.assertEqual(mask["openable_booster_indices"], [0, 1])
        self.assertTrue(mask["can_reroll"])
        self.assertTrue(mask["can_next_round"])
        self.assertEqual(mask["legal_action_count"], 7)

        # Same exporter shop kept visible while a pack is opened from the shop.
        pack_view = copy.deepcopy(view)
        pack_view["phase"] = "pack_opening"
        pack_view["pack"] = {
            "kind": "Buffoon",
            "choices_remaining": 1,
            "cards": [
                {
                    **copy.deepcopy(view["shop"]["jokers"][0]),
                    "id": 880001,
                    "key": "j_joker",
                    "face_down": False,
                }
            ],
        }
        # Match the exporter contract for a real pack-opening frame; raw-state
        # gating compares fsd_meta.raw_state against the pack phase set.
        pack_view["fsd_meta"].update(
            {
                "raw_state": "SMODS_BOOSTER_OPENED",
                "pack_open": True,
                "pack_cards_n": 1,
            }
        )
        pack_snap, pack_mask = PlayerViewAdapter(strict=True).translate(pack_view)
        self.assertEqual(pack_mask["phase"], "pack_opening")
        self.assertEqual(pack_mask["redeemable_voucher_indices"], [])
        self.assertEqual(pack_mask["openable_booster_indices"], [])
        self.assertEqual(pack_mask["pickable_pack_indices"], [0])
        _, amask = encode_hybrid_obs_and_mask(pack_snap, pack_mask)
        from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

        at_mask, _ = _pointer_legal_masks(pack_snap, amask, pack_mask)
        self.assertFalse(at_mask[7])
        self.assertFalse(at_mask[8])

    def test_lua_selecting_hand_stake4_juggle11_sim_encoder_and_physics_parity(self) -> None:
        lua, exporter = _load_exporter()
        fixture = _load_json(SELECTING_FIXTURE)
        fixture_snap = fixture["snapshot"]
        expected = copy.deepcopy(fixture_snap)

        hand_specs: list[tuple[str, str]] = [
            (card["suit"], card["rank"]) for card in fixture_snap["hand"]
        ] + [("Hearts", "King"), ("Spades", "4"), ("Clubs", "7")]
        self.assertEqual(len(hand_specs), 11)
        base_chips_map = {
            "2": 2.0,
            "3": 3.0,
            "4": 4.0,
            "5": 5.0,
            "6": 6.0,
            "7": 7.0,
            "8": 8.0,
            "9": 9.0,
            "10": 10.0,
            "Jack": 10.0,
            "Queen": 10.0,
            "King": 10.0,
            "Ace": 11.0,
        }
        expected_hand = []
        for i, (suit, rank) in enumerate(hand_specs):
            expected_hand.append(
                {
                    "index": i,
                    "sort_id": i + 1,
                    "rank": rank,
                    "suit": suit,
                    "enhancement": None,
                    "edition": None,
                    "seal": None,
                    "debuffed": False,
                    "forced_selection": False,
                    "base_chips": base_chips_map[rank],
                }
            )
        suits_order = ["Hearts", "Diamonds", "Clubs", "Spades"]
        ranks_order = [
            "2", "3", "4", "5", "6", "7", "8", "9", "10",
            "Jack", "Queen", "King", "Ace",
        ]
        hand_suit_counts = {s: 0 for s in suits_order}
        hand_rank_counts = {r: 0 for r in ranks_order}
        for suit, rank in hand_specs:
            hand_suit_counts[suit] += 1
            hand_rank_counts[rank] += 1
        deck_summary = copy.deepcopy(fixture_snap["deck_summary"])
        deck_summary["remaining_suit_counts"] = [
            13 - hand_suit_counts[s] for s in suits_order
        ]
        deck_summary["remaining_rank_counts"] = [
            4 - hand_rank_counts[r] for r in ranks_order
        ]
        expected.update(
            {
                "stake": 4,
                "back": "b_red",
                "ante": 1,
                "round": 2,
                "stake_scaling": 2.0,
                "no_blind_reward_small": True,
                "enable_eternals_in_shop": True,
                "probabilities_normal": 1.0,
                "chips": 0.0,
                "blind_chips": 600.0,
                "hands_left": 4,
                "discards_left": 4,
                "blind": {
                    "key": "bl_big",
                    "name": "Big Blind",
                    "slot": "Big",
                    "chips_required": 600.0,
                    "is_boss": False,
                    "disabled": False,
                    "mouth_hand": None,
                    "eye_hands": [],
                },
                "blind_on_deck": "Big",
                "blind_tags": ["tag_juggle", "tag_economy"],
                "hand": expected_hand,
                "hand_size": 11,
                "deck_remaining": 41,
                "deck_total": 52,
                "deck_summary": deck_summary,
                "round_played_hands": [False] * 12,
            }
        )

        hand_cards = []
        exclude = set()
        for idx, (suit, rank) in enumerate(hand_specs):
            front = f"{FRONT_SUIT[suit]}_{FRONT_RANK[rank]}"
            exclude.add(front)
            hand_cards.append(
                _mock_card(
                    "c_base",
                    sort_id=100 + idx,
                    set_name="Default",
                    suit=suit,
                    rank=rank,
                    card_key=front,
                )
            )
        deck_cards = [
            card
            for card in _standard_deck()
            if card.get("config", {}).get("card_key") not in exclude
        ]
        self.assertEqual(len(deck_cards), 41)
        for idx, card in enumerate(deck_cards):
            card["sort_id"] = 300 + idx

        hands_overrides = {
            row["name"]: {
                "level": row["level"],
                "chips": row["chips"],
                "mult": row["mult"],
                "played": row["played"],
                "played_this_round": 0,
                "visible": True,
            }
            for row in fixture_snap["poker_hands"]
        }
        blind = {
            "config": {
                "blind": {
                    "key": "bl_big",
                    "name": "Big Blind",
                    "mult": 1.5,
                    "dollars": 4,
                }
            },
            "chips": 600,
            "mult": 1.5,
            "dollars": 4,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        }
        round_resets = {
            "ante": 1,
            "blind_choices": {
                "Small": "bl_small",
                "Big": "bl_big",
                "Boss": "bl_goad",
            },
            "blind_states": {
                "Small": "Defeated",
                "Big": "Current",
                "Boss": "Upcoming",
            },
            "blind_tags": {
                "Small": "tag_juggle",
                "Big": "tag_economy",
            },
            "boss_rerolled": False,
        }
        mock_g = _make_g(
            "selecting_hand",
            game_overrides={
                "dollars": 4,
                "stake": 4,
                "round": 2,
                "chips": 0,
                "hands_played": 0,
                "unused_discards": 0,
                "skips": 0,
                "hand_size": 11,
                "blind_on_deck": "Big",
                "selected_back": {"effect": {"center": {"key": "b_red"}}},
                "round_resets": round_resets,
                "last_tarot_planet": None,
                "last_hand_played": None,
                "most_played_poker_hand": "High Card",
            },
            current_round={
                "hands_left": 4,
                "discards_left": 4,
                "reroll_cost": 5,
                "free_rerolls": 0,
                "hands_played": 0,
                "discards_used": 0,
                "dollars": 0,
                "most_played_poker_hand": "High Card",
            },
            hands_overrides=hands_overrides,
            hand=hand_cards,
            jokers=[],
            consumables=[],
            deck=deck_cards,
            blind=blind,
        )
        lua.globals().G = _lua_table(lua, mock_g)
        view = json.loads(exporter.export_json())
        self.assertEqual(view["phase"], "selecting_hand")
        self.assertEqual(view["run"]["stake"], 4)
        self.assertEqual(len(view["hand"]), 11)
        self.assertEqual(view["blind"]["key"], "bl_big")
        self.assertEqual(view["blind"]["chips"], 600)
        self.assertEqual(view["current_round"]["hands_left"], 4)
        self.assertEqual(view["current_round"]["discards_left"], 4)

        snapshot, mask = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(snapshot["hand_size"], 11)
        self.assertEqual(mask["hand_size"], 11)
        self.assertTrue(mask["can_play_hand"])
        self.assertTrue(mask["can_discard"])
        self.assertEqual(mask["legal_action_count"], 24)
        self.assertEqual(snapshot["round_played_hands"], [False] * 12)
        self.assertEqual(
            [(c["suit"], c["rank"]) for c in snapshot["hand"]],
            hand_specs,
        )
        # All selecting-hand fields match the canonical sim reference (only
        # opaque card view ids / sort ids are exporter-assigned).
        norm_snap = normalize_snapshot_dict(snapshot)
        norm_expected = normalize_snapshot_dict(expected)
        self.assertEqual(
            _strip_card_sort_ids(norm_snap),
            _strip_card_sort_ids(norm_expected),
        )

        expected_mask = copy.deepcopy(fixture["mask"])
        expected_mask.update(
            {
                "hand_size": 11,
                "legal_action_count": 24,
            }
        )
        self.assertEqual(mask, expected_mask)

        enc_live = encode_entity_tokens(norm_snap, obs_version="v11_zero_drop_p2")
        enc_sim = encode_entity_tokens(norm_expected, obs_version="v11_zero_drop_p2")
        self.assertEqual(enc_live["global"], enc_sim["global"])
        self.assertEqual(enc_live["groups"], enc_sim["groups"])
        self.assertEqual(enc_live["cat_ids"], enc_sim["cat_ids"])
        self.assertEqual(enc_live["pad_mask"], enc_sim["pad_mask"])

        ps_live = _physics_summary_v2(norm_snap, mask)
        ps_sim = _physics_summary_v2(norm_expected, expected_mask)
        self.assertEqual(len(ps_live), 64)
        self.assertEqual(ps_live, ps_sim)
        self.assertEqual(
            max(abs(a - b) for a, b in zip(ps_live, ps_sim, strict=True)), 0.0
        )
        # physics_summary v2 H3 columns are populated (hand_size=11 -> 11/12).
        self.assertAlmostEqual(ps_live[62], 11.0 / 12.0, places=6)
        self.assertGreater(ps_live[4], 0.0)

    def test_lua_eye_blind_hands_map_exports_eye_hands(self) -> None:
        lua, exporter = _load_exporter()
        hand = [
            _mock_card(
                "c_base",
                sort_id=10,
                set_name="Default",
                suit="Hearts",
                rank="Ace",
                card_key="H_A",
            )
        ]
        blind = {
            "config": {
                "blind": {
                    "key": "bl_eye",
                    "name": "The Eye",
                    "mult": 2,
                    "dollars": 5,
                }
            },
            "chips": 1500,
            "mult": 2,
            "dollars": 5,
            "boss": True,
            "disabled": False,
            # Vanilla The Eye stores played hands on blind.hands (bool map).
            "hands": {
                "Straight": True,
                "Pair": True,
                "Flush": False,
                "High Card": False,
            },
            "only_hand": False,
            "eye_hands": None,
            "mouth_hand": None,
        }
        mock_g = _make_g(
            "selecting_hand",
            current_round={
                "hands_left": 4,
                "discards_left": 4,
                "reroll_cost": 5,
                "free_rerolls": 0,
                "hands_played": 0,
                "discards_used": 0,
                "dollars": 0,
            },
            hand=hand,
            jokers=[],
            consumables=[],
            deck=[],
            blind=blind,
        )
        lua.globals().G = _lua_table(lua, mock_g)
        view = json.loads(exporter.export_json())
        self.assertEqual(view["blind"]["key"], "bl_eye")
        self.assertEqual(view["blind"]["eye_hands"], ["Pair", "Straight"])
        snapshot, _mask = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(snapshot["blind"]["eye_hands"], ["Pair", "Straight"])
        played = {
            name
            for name, flag in zip(
                POKER_HAND_NAMES, snapshot["round_played_hands"], strict=True
            )
            if flag
        }
        self.assertEqual(played, {"Pair", "Straight"})

    def test_lua_shop_phase_ready_false_for_pending_shop_event(self) -> None:
        lua, exporter = _load_exporter()
        mock_g = _make_g(
            "shop",
            game_overrides={"dollars": 10, "stake": 4},
            current_round={
                "hands_left": 4,
                "discards_left": 4,
                "reroll_cost": 5,
                "free_rerolls": 0,
                "hands_played": 0,
                "discards_used": 0,
                "dollars": 0,
            },
            deck=[],
        )
        mock_g["E_MANAGER"] = {
            "queues": {
                "base": [{"complete": False, "blocking": True}],
                "unlock": [],
                "tutorial": [],
                "achievement": [],
                "other": [],
            }
        }
        lua.globals().G = _lua_table(lua, mock_g)
        view = json.loads(exporter.export_json())
        self.assertIs(view["fsd_meta"]["phase_ready"], False)
        self.assertIs(view["fsd_meta"]["anim_idle"], False)
        self.assertGreater(view["fsd_meta"]["queues_pending_n"], 0)


if __name__ == "__main__":
    unittest.main()
