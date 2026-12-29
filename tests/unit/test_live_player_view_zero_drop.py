"""Unit tests for P1 live PlayerViewAdapter zero-drop parity (F2, F6, F8, shop_free)."""

from __future__ import annotations

import math
import unittest
from typing import Any

from balatro_fsd.bridge.player_view_adapter import (
    JOKER_DEFAULTS,
    SHOP_ITEM_DEFAULTS,
    SNAPSHOT_DEFAULTS,
    PlayerViewAdapter,
    normalize_snapshot_dict,
)
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT
from balatro_fsd.strategy.physics_formulas import POKER_HAND_NAMES
from balatro_fsd.training.obs_versions import (
    JOKER_ABILITY_FEAT_DIM,
    PACK_JOKER_FUNC_FEAT_DIM,
)
from balatro_fsd.training.token_encoder import encode_entity_tokens

_FULL_ABILITY_NUM_KEYS = (
    "mult",
    "h_mult",
    "h_x_mult",
    "h_dollars",
    "p_dollars",
    "t_mult",
    "t_chips",
    "x_mult",
    "h_size",
    "d_size",
    "extra_value",
    "perma_bonus",
    "bonus",
    "hands_played_at_create",
)
_FULL_ABILITY_OPT_KEYS = (
    "invis_rounds",
    "caino_xmult",
    "yorick_discards",
    "burnt_hand",
    "loyalty_remaining",
    "to_do_poker_hand",
)
_FULL_ABILITY_BOOL_KEYS = (
    "forced_selection",
    "couponed",
    "played_this_ante",
    "perma_debuff",
    "queue_negative_removal",
)
_ALL_26_ABILITY_KEYS = (
    *_FULL_ABILITY_NUM_KEYS,
    "extra",
    *_FULL_ABILITY_OPT_KEYS,
    *_FULL_ABILITY_BOOL_KEYS,
)


def _zero_ability(**overrides: Any) -> dict[str, Any]:
    out: dict[str, Any] = {k: 0 for k in _FULL_ABILITY_NUM_KEYS}
    out["extra"] = None
    out["forced_selection"] = False
    out.update(overrides)
    return out


def _make_card(
    card_id: int,
    key: str | None,
    *,
    face_down: bool = False,
    cost: int = 4,
    sell_cost: int = 2,
    rank: str | None = None,
    suit: str | None = None,
    edition: str | None = None,
    seal: str | None = None,
    ability: dict[str, Any] | None = None,
    stickers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "face_down": face_down,
        "key": key,
        "front": None,
        "suit": suit,
        "rank": rank,
        "edition": edition,
        "seal": seal,
        "debuff": False,
        "cost": cost,
        "sell_cost": sell_cost,
        "stickers": stickers
        if stickers is not None
        else {
            "eternal": False,
            "perishable": False,
            "perish_tally": None,
            "rental": False,
            "pinned": False,
        },
        "ability": ability if ability is not None else _zero_ability(),
        "shape": None,
        "sellable": True,
        "shaking": False,
        "forced": False,
    }


def _make_player_view(
    *,
    phase: str = "shop",
    jokers: list[dict[str, Any]] | None = None,
    shop_jokers: list[dict[str, Any]] | None = None,
    pack_cards: list[dict[str, Any]] | None = None,
    blinds_override: dict[str, dict[str, Any]] | None = None,
    current_round_override: dict[str, Any] | None = None,
    consumable_usage: dict[str, Any] | None = None,
    game_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hands = {
        name: {
            "level": 1,
            "chips": 10,
            "mult": 2,
            "played": 0,
            "played_this_round": 0,
            "visible": True,
        }
        for name in POKER_HAND_NAMES
    }
    blinds = {
        "Small": {
            "key": "bl_small",
            "state": "Upcoming",
            "chips": 300,
            "tag": None,
            "orbital_hand": None,
        },
        "Big": {
            "key": "bl_big",
            "state": "Upcoming",
            "chips": 450,
            "tag": None,
            "orbital_hand": None,
        },
        "Boss": {
            "key": "bl_goad",
            "state": "Upcoming",
            "chips": 600,
            "tag": None,
            "orbital_hand": None,
        },
    }
    if blinds_override:
        for slot, patch in blinds_override.items():
            blinds[slot].update(patch)
    game: dict[str, Any] = {
        "ante": 2,
        "round": 4,
        "dollars": 25,
        "chips": 0,
        "skips": 1,
        "hands_played": 7,
        "unused_discards": 3,
        "hand_size": 8,
        "joker_slots": 5,
        "consumable_slots": 2,
        "interest_cap": 25,
        "interest_amount": 1,
        "discount_percent": 0,
        "inflation": 0,
        "rental_rate": 3,
        "bankrupt_at": 0,
        "probabilities_normal": 1,
        "last_tarot_planet": "c_mercury",
        "last_hand_played": "Pair",
        "most_played_hand": "Pair",
        "blind_on_deck": "Small",
        "boss_rerolled": False,
    }
    if game_override:
        game.update(game_override)
    current_round: dict[str, Any] = {
        "hands_left": 4,
        "discards_left": 3,
        "hands_played": 0,
        "discards_used": 0,
        "reroll_cost": 5,
        "free_rerolls": 0,
        "cash_out": 0,
    }
    if current_round_override:
        current_round.update(current_round_override)
    pack = (
        {
            "kind": "Buffoon",
            "choices_remaining": 1,
            "cards": pack_cards,
        }
        if pack_cards is not None
        else None
    )
    return {
        "format": PLAYER_VIEW_FORMAT,
        "phase": phase,
        "run": {
            "back": "b_red",
            "stake": 1,
            "challenge": None,
            "win_ante": 8,
            "won": False,
        },
        "game": game,
        "current_round": current_round,
        "blind": {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300,
            "mult": 1.0,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        },
        "blinds": blinds,
        "hands": hands,
        "vouchers": [],
        "tags": [],
        "consumable_usage": consumable_usage or {},
        "hand": [],
        "play": [],
        "jokers": jokers or [],
        "consumables": [],
        "shop": {
            "jokers": shop_jokers or [],
            "vouchers": [],
            "boosters": [],
        },
        "pack": pack,
        "deck": [],
        "deck_size": 52,
        "discard_size": 0,
        "last_score": None,
        "last_play": None,
    }


def _rich_ability() -> dict[str, Any]:
    return _zero_ability(
        mult=12.0,
        h_mult=3.0,
        h_x_mult=1.5,
        h_dollars=2.0,
        p_dollars=4.0,
        t_mult=8.0,
        t_chips=40.0,
        x_mult=2.5,
        h_size=1.0,
        d_size=2.0,
        extra_value=5.0,
        perma_bonus=10.0,
        bonus=15.0,
        hands_played_at_create=6.0,
        extra={"chips": 25},
        forced_selection=True,
        invis_rounds=2.0,
        caino_xmult=3.0,
        yorick_discards=11.0,
        burnt_hand=1.0,
        loyalty_remaining=4.0,
        to_do_poker_hand="Full House",
        couponed=True,
        played_this_ante=True,
        perma_debuff=True,
        queue_negative_removal=True,
    )


class TestLivePlayerViewZeroDrop(unittest.TestCase):
    def test_defaults_include_f2_f6_f8(self) -> None:
        for key in (
            "orbital_hand_small",
            "orbital_hand_big",
            "orbital_hand_boss",
            "round_hands_played",
            "round_discards_used",
            "round_cash_out",
            "usage_tarot",
            "usage_planet",
            "usage_spectral",
            "usage_all",
            "shop_free",
        ):
            self.assertIn(key, SNAPSHOT_DEFAULTS)
        for key in _ALL_26_ABILITY_KEYS:
            self.assertIn(key, JOKER_DEFAULTS)
            self.assertIn(key, SHOP_ITEM_DEFAULTS)

        norm = normalize_snapshot_dict(
            {"jokers": [{"key": "j_joker"}], "shop_items": [{"key": "j_joker"}]}
        )
        self.assertIsNone(norm["orbital_hand_small"])
        self.assertEqual(norm["usage_all"], 0)
        self.assertEqual(norm["jokers"][0]["mult"], 0.0)
        self.assertIsNone(norm["jokers"][0]["loyalty_remaining"])
        self.assertFalse(norm["shop_items"][0]["couponed"])

    def test_f2_ability_fields_propagate_for_jokers_shop_pack_and_mask_face_down(
        self,
    ) -> None:
        rich = _rich_ability()
        view = _make_player_view(
            phase="pack_opening",
            jokers=[
                _make_card(1, "j_loyalty_card", ability=rich),
                _make_card(2, None, face_down=True, ability=rich),
            ],
            shop_jokers=[
                _make_card(3, "j_canio", ability=rich),
                _make_card(4, None, face_down=True, ability=rich),
                # Defensive Public-State-Only: even if a key leaks on face_down shop card.
                _make_card(5, "j_blueprint", face_down=True, ability=rich),
            ],
            pack_cards=[
                _make_card(6, "j_yorick", ability=rich),
                _make_card(7, None, face_down=True, ability=rich),
            ],
        )
        snap, _ = PlayerViewAdapter(strict=True).translate(view)

        for item in (snap["jokers"][0], snap["shop_items"][0], snap["pack_cards"][0]):
            self.assertEqual(item["mult"], 12.0)
            self.assertEqual(item["x_mult"], 2.5)
            self.assertEqual(item["extra"], {"chips": 25})
            self.assertEqual(item["invis_rounds"], 2.0)
            self.assertEqual(item["caino_xmult"], 3.0)
            self.assertEqual(item["yorick_discards"], 11.0)
            self.assertEqual(item["burnt_hand"], 1.0)
            self.assertEqual(item["loyalty_remaining"], 4.0)
            self.assertEqual(item["to_do_poker_hand"], "Full House")
            self.assertTrue(item["forced_selection"])
            self.assertTrue(item["couponed"])
            self.assertTrue(item["played_this_ante"])
            self.assertTrue(item["perma_debuff"])
            self.assertTrue(item["queue_negative_removal"])

        for hidden in (
            snap["jokers"][1],
            snap["shop_items"][1],
            snap["shop_items"][2],
            snap["pack_cards"][1],
        ):
            self.assertEqual(hidden["key"], "hidden")
            for k in _FULL_ABILITY_NUM_KEYS:
                self.assertEqual(hidden[k], 0.0)
            self.assertIsNone(hidden["extra"])
            for k in _FULL_ABILITY_OPT_KEYS:
                self.assertIsNone(hidden[k])
            for k in _FULL_ABILITY_BOOL_KEYS:
                self.assertFalse(hidden[k])

        encoded = encode_entity_tokens(snap, obs_version="v11_zero_drop_p2")
        groups = encoded["groups"]

        # Face-up jokers/shop/pack have non-zero JOKER_ABILITY_FEAT_DIM (28-dim tail);
        # face-down slots are strictly zero across all 28 ability dims.
        for group_name in ("jokers", "shop", "pack"):
            up_tok = groups[group_name][0]
            dn_tok = groups[group_name][1]
            up_ab = up_tok[-JOKER_ABILITY_FEAT_DIM:]
            dn_ab = dn_tok[-JOKER_ABILITY_FEAT_DIM:]
            self.assertGreater(sum(abs(v) for v in up_ab), 0.0)
            self.assertTrue(all(v == 0.0 for v in dn_ab), (group_name, dn_ab))
            if group_name == "pack":
                up_func = up_tok[
                    -(PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM) : -JOKER_ABILITY_FEAT_DIM
                ]
                self.assertGreater(sum(abs(v) for v in up_func), 0.0)
        # Defensively masked face-down shop item with leaked key also strictly zeroed.
        dn_shop_leaked = groups["shop"][2][-JOKER_ABILITY_FEAT_DIM:]
        self.assertTrue(all(v == 0.0 for v in dn_shop_leaked), dn_shop_leaked)

    def test_f8_orbital_hand_strictly_gated_on_tag_orbital(self) -> None:
        view = _make_player_view(
            blinds_override={
                "Small": {"tag": "tag_orbital", "orbital_hand": "Full House"},
                "Big": {"tag": "tag_economy", "orbital_hand": "Flush"},
                "Boss": {"tag": "tag_orbital", "orbital_hand": "Pair"},
            }
        )
        snap, _ = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(snap["orbital_hand_small"], "Full House")
        self.assertIsNone(snap["orbital_hand_big"])
        self.assertIsNone(snap["orbital_hand_boss"])

        encoded = encode_entity_tokens(snap, obs_version="v11_zero_drop_p2")
        boss = encoded["groups"]["boss"][0]
        expected_small = (POKER_HAND_NAMES.index("Full House") + 1.0) / 12.0
        self.assertAlmostEqual(boss[75], expected_small, places=6)
        self.assertEqual(boss[76], 0.0)
        self.assertEqual(boss[77], 0.0)

    def test_f6_round_and_usage_counters_populate_global_211_217(self) -> None:
        view = _make_player_view(
            current_round_override={
                "hands_played": 3,
                "discards_used": 2,
                "cash_out": 9,
            },
            consumable_usage={
                "tarot": 5,
                "planet": 4,
                "spectral": 1,
                "all": 10,
            },
        )
        snap, _ = PlayerViewAdapter(strict=True).translate(view)
        self.assertEqual(snap["round_hands_played"], 3)
        self.assertEqual(snap["round_discards_used"], 2)
        self.assertEqual(snap["round_cash_out"], 9.0)
        self.assertEqual(snap["usage_tarot"], 5)
        self.assertEqual(snap["usage_planet"], 4)
        self.assertEqual(snap["usage_spectral"], 1)
        self.assertEqual(snap["usage_all"], 10)

        encoded = encode_entity_tokens(snap, obs_version="v11_zero_drop_p2")
        global_f = encoded["global"]
        self.assertAlmostEqual(global_f[211], 3.0 / 8.0, places=6)
        self.assertAlmostEqual(global_f[212], 2.0 / 6.0, places=6)
        self.assertAlmostEqual(global_f[213], math.log1p(9.0) / 4.0, places=6)
        self.assertAlmostEqual(global_f[214], math.log1p(5.0) / 4.0, places=6)
        self.assertAlmostEqual(global_f[215], math.log1p(4.0) / 4.0, places=6)
        self.assertAlmostEqual(global_f[216], math.log1p(1.0) / 4.0, places=6)
        self.assertAlmostEqual(global_f[217], math.log1p(10.0) / 4.0, places=6)

    def test_shop_free_propagates_and_defaults_false(self) -> None:
        adapter = PlayerViewAdapter(strict=True)
        snap_default, _ = adapter.translate(_make_player_view())
        self.assertFalse(snap_default["shop_free"])

        snap_free, _ = adapter.translate(
            _make_player_view(game_override={"shop_free": True})
        )
        self.assertTrue(snap_free["shop_free"])


if __name__ == "__main__":
    unittest.main()
