"""Pure-Python parity tests for pointer_v1 9-slot card-target metadata vs pointer.rs."""

from __future__ import annotations

import unittest
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    ActionTranslator,
    IllegalActionError,
    StateTranslator,
)
from balatro_fsd.card_targets import (
    CONSUMABLE_CARD_TARGET_REQUIREMENTS,
    PACK_CARD_TARGET_REQUIREMENTS,
    allowed_target_masks_for_card,
    build_pointer_card_metadata,
    card_target_requirement,
    decode_target_mask,
    has_valid_target_selection,
    pointer_card_meta_index,
    snapshot_hand_context,
    validate_pointer_card_targets,
)


def _hand(
    count: int,
    *,
    editioned: set[int] | None = None,
    forced: int | None = None,
) -> list[dict[str, Any]]:
    editioned = editioned or set()
    cards = []
    for i in range(count):
        cards.append(
            {
                "index": i,
                "sort_id": i + 1,
                "rank": "Ace" if i == 0 else "2",
                "suit": "Hearts",
                "enhancement": None,
                "edition": "Foil" if i in editioned else None,
                "seal": None,
                "debuffed": False,
                "forced_selection": i == forced,
                "base_chips": 11.0 if i == 0 else 2.0,
            }
        )
    return cards


def _card(key: str, *, name: str | None = None, set_name: str = "TAROT") -> dict[str, Any]:
    return {
        "index": 0,
        "sort_id": 1,
        "key": key,
        "name": name or key,
        "set": set_name,
        "cost": 3,
        "edition": None,
    }


def _snapshot(
    *,
    hand: list[dict[str, Any]] | None = None,
    consumables: list[dict[str, Any]] | None = None,
    pack_cards: list[dict[str, Any]] | None = None,
    phase: str = "selecting_hand",
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "phase": phase,
        "hand": list(hand or []),
        "jokers": [],
        "consumables": list(consumables or []),
        "pack_cards": list(pack_cards or []),
        "shop_items": [],
        "shop_vouchers": [],
        "shop_boosters": [],
        "forced_hand_indices": [],
    }


def _mask(
    *,
    hand_size: int,
    usable: list[int] | None = None,
    pickable: list[int] | None = None,
    forced: list[int] | None = None,
    can_skip_pack: bool = False,
) -> dict[str, Any]:
    return {
        "phase": "selecting_hand",
        "hand_size": hand_size,
        "forced_hand_indices": list(forced or []),
        "usable_consumable_indices": list(usable or []),
        "usable_consumable_choices": [
            {"index": i, "targets": None} for i in (usable or [])
        ],
        "pickable_pack_indices": list(pickable or []),
        "pickable_pack_choices": [
            {"index": i, "targets": None} for i in (pickable or [])
        ],
        "buy_and_use_choices": [],
        "can_select_blind": False,
        "can_skip_blind": False,
        "can_play_hand": False,
        "can_discard": False,
        "can_cash_out": False,
        "can_reroll": False,
        "can_next_round": False,
        "can_skip_pack": can_skip_pack,
        "buyable_shop_indices": [],
        "redeemable_voucher_indices": [],
        "openable_booster_indices": [],
        "sellable_joker_indices": [],
        "sellable_consumable_indices": [],
        "legal_action_count": len(usable or []) + len(pickable or []),
    }


class CardTargetMetadataParityTest(unittest.TestCase):
    def test_pointer_card_meta_slot_mapping(self) -> None:
        self.assertEqual([pointer_card_meta_index(s) for s in range(27, 31)], [0, 1, 2, 3])
        self.assertEqual([pointer_card_meta_index(s) for s in range(39, 44)], [4, 5, 6, 7, 8])
        for slot in (0, 1, 16, 17, 26, 31, 38, 44, 48):
            self.assertIsNone(pointer_card_meta_index(slot))

    def test_requirement_table_covers_all_rust_pointer_cards(self) -> None:
        expected = {
            "c_magician": (1, 2),
            "c_empress": (1, 2),
            "c_heirophant": (1, 2),
            "c_lovers": (1, 1),
            "c_chariot": (1, 1),
            "c_justice": (1, 1),
            "c_strength": (1, 2),
            "c_hanged_man": (1, 2),
            "c_death": (2, 2),
            "c_devil": (1, 1),
            "c_tower": (1, 1),
            "c_star": (1, 3),
            "c_moon": (1, 3),
            "c_sun": (1, 3),
            "c_world": (1, 3),
            "c_talisman": (1, 1),
            "c_deja_vu": (1, 1),
            "c_trance": (1, 1),
            "c_medium": (1, 1),
            "c_cryptid": (1, 1),
        }
        self.assertEqual(CONSUMABLE_CARD_TARGET_REQUIREMENTS, expected)
        self.assertEqual(
            PACK_CARD_TARGET_REQUIREMENTS, {**expected, "c_aura": (1, 1)}
        )
        for key, (lo, hi) in expected.items():
            self.assertEqual(card_target_requirement({"key": key}), (lo, hi, False))
            self.assertEqual(
                card_target_requirement({"key": key}, for_pack=True), (lo, hi, False)
            )
        self.assertEqual(card_target_requirement({"key": "c_aura"}), (1, 1, True))
        self.assertEqual(card_target_requirement({"name": "Aura"}), (1, 1, True))
        self.assertIsNone(card_target_requirement({"key": "c_pluto"}))
        self.assertIsNone(card_target_requirement({"key": "j_blueprint"}, for_pack=True))

    def test_consumable_and_pack_metadata_requirements(self) -> None:
        hand = _hand(8)
        snapshot = _snapshot(
            hand=hand,
            consumables=[
                _card("c_strength"),
                _card("c_death"),
                _card("c_star"),
                _card("c_empress"),
            ],
            pack_cards=[
                _card("c_moon", set_name="Spectral"),
                _card("c_sun", set_name="Spectral"),
                _card("c_world", set_name="Spectral"),
                _card("c_chariot"),
                _card("c_hanged_man"),
            ],
            phase="pack_opening",
        )
        mask = _mask(hand_size=8, usable=[0, 1, 2, 3], pickable=[0, 1, 2, 3, 4])
        meta = build_pointer_card_metadata(snapshot, mask)
        self.assertEqual(meta["card_active"], [1] * 9)
        self.assertEqual(meta["card_min"], [1, 2, 1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(meta["card_max"], [2, 2, 3, 2, 3, 3, 3, 1, 2])
        self.assertEqual(meta["card_allowed"], [0xFF] * 9)
        self.assertEqual(meta["card_forced"], [0] * 9)
        # Non-target cards (Planet/Joker) and masked-out slots stay inactive/zero.
        snapshot2 = _snapshot(
            hand=hand,
            consumables=[_card("c_pluto", set_name="Planet"), _card("c_strength")],
            pack_cards=[_card("j_blueprint", set_name="Joker"), _card("c_aura")],
            phase="pack_opening",
        )
        mask2 = _mask(hand_size=8, usable=[0, 1], pickable=[0, 1])
        meta2 = build_pointer_card_metadata(snapshot2, mask2)
        self.assertEqual(meta2["card_active"], [0, 1, 0, 0, 0, 1, 0, 0, 0])
        self.assertEqual(meta2["card_min"][1], 1)
        self.assertEqual(meta2["card_max"][1], 2)
        self.assertEqual(meta2["card_min"][5], 1)
        self.assertEqual(meta2["card_max"][5], 1)

    def test_aura_editionless_and_forced_rules(self) -> None:
        hand = _hand(5, editioned={1})
        snapshot = _snapshot(
            hand=hand,
            pack_cards=[_card("c_aura", name="Aura", set_name="Spectral")],
            consumables=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="selecting_hand",
        )
        mask = _mask(hand_size=5, pickable=[0], usable=[0])
        meta = build_pointer_card_metadata(snapshot, mask)
        expected_editionless = 0b11111 & ~(1 << 1)
        for meta_idx in (0, 4):
            self.assertEqual(meta["card_active"][meta_idx], 1)
            self.assertEqual(meta["card_min"][meta_idx], 1)
            self.assertEqual(meta["card_max"][meta_idx], 1)
            self.assertEqual(meta["card_allowed"][meta_idx], expected_editionless)
            self.assertEqual(meta["card_forced"][meta_idx], 0)
        self.assertTrue(
            validate_pointer_card_targets(meta, 4, 0b00010)[1] is not None
        )
        decoded, err = validate_pointer_card_targets(meta, 4, 1 << 0)
        self.assertIsNone(err)
        self.assertEqual(decoded, [0])

        # Forced card (position 2, editionless): only that card is selectable.
        hand_forced = _hand(5, editioned={1}, forced=2)
        snap_f = _snapshot(
            hand=hand_forced,
            pack_cards=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="pack_opening",
        )
        mask_f = _mask(hand_size=5, pickable=[0], forced=[2])
        meta_f = build_pointer_card_metadata(snap_f, mask_f)
        self.assertEqual(meta_f["card_allowed"][4], 1 << 2)
        self.assertEqual(meta_f["card_forced"][4], 1 << 2)
        decoded, err = validate_pointer_card_targets(meta_f, 4, 1 << 2)
        self.assertIsNone(err)
        self.assertEqual(decoded, [2])
        self.assertIsNotNone(validate_pointer_card_targets(meta_f, 4, 1 << 0)[1])
        self.assertIsNotNone(validate_pointer_card_targets(meta_f, 4, 0)[1])

        # Forced card carrying an edition: Aura has no legal target at all.
        hand_forced_ed = _hand(5, editioned={2}, forced=2)
        snap_fe = _snapshot(
            hand=hand_forced_ed,
            pack_cards=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="pack_opening",
        )
        meta_fe = build_pointer_card_metadata(snap_fe, mask_f)
        self.assertEqual(meta_fe["card_active"][4], 1)
        self.assertEqual(meta_fe["card_allowed"][4], 0)
        self.assertEqual(meta_fe["card_forced"][4], 1 << 2)
        self.assertFalse(has_valid_target_selection(snap_fe, {"key": "c_aura"}, for_pack=True))
        for bits in (0, 1 << 2, 1 << 0):
            _decoded, err = validate_pointer_card_targets(meta_fe, 4, bits)
            self.assertIsNotNone(err, bits)

    def test_forced_target_and_max_le_one_rules(self) -> None:
        hand = _hand(4, forced=3)
        snapshot = _snapshot(
            hand=hand,
            pack_cards=[
                _card("c_tower"),
                _card("c_strength"),
                _card("c_lovers"),
                _card("c_hanged_man"),
            ],
            phase="pack_opening",
        )
        mask = _mask(hand_size=4, pickable=[0, 1, 2, 3], forced=[3])
        meta = build_pointer_card_metadata(snapshot, mask)
        # Tower (max 1): only the forced bit is allowed.
        self.assertEqual(meta["card_allowed"][4], 1 << 3)
        self.assertEqual(meta["card_forced"][4], 1 << 3)
        # Strength (max 2): all hand slots allowed, forced bit still recorded.
        self.assertEqual(meta["card_allowed"][5], 0b1111)
        self.assertEqual(meta["card_forced"][5], 1 << 3)
        # Lovers (max 1): forced-only.
        self.assertEqual(meta["card_allowed"][6], 1 << 3)
        # Hanged Man (max 2): all allowed, forced recorded.
        self.assertEqual(meta["card_allowed"][7], 0b1111)
        self.assertTrue(
            has_valid_target_selection(snapshot, {"key": "c_tower"}, for_pack=True)
        )
        # Forced bit must be included in every valid selection.
        self.assertIsNotNone(validate_pointer_card_targets(meta, 4, 1 << 0)[1])
        self.assertEqual(validate_pointer_card_targets(meta, 4, 1 << 3)[0], [3])
        self.assertIsNotNone(validate_pointer_card_targets(meta, 5, 1 << 0)[1])
        self.assertEqual(
            validate_pointer_card_targets(meta, 5, (1 << 0) | (1 << 3))[0], [0, 3]
        )

    def test_invalid_and_empty_target_masks_are_rejected(self) -> None:
        hand = _hand(6)
        snapshot = _snapshot(
            hand=hand,
            consumables=[_card("c_death"), _card("c_strength")],
        )
        mask = _mask(hand_size=6, usable=[0, 1])
        meta = build_pointer_card_metadata(snapshot, mask)
        self.assertIsNotNone(validate_pointer_card_targets(meta, 0, 0)[1])
        self.assertIsNotNone(validate_pointer_card_targets(meta, 0, 1 << 0)[1])
        decoded, err = validate_pointer_card_targets(meta, 0, (1 << 0) | (1 << 4))
        self.assertIsNone(err)
        self.assertEqual(decoded, [0, 4])
        self.assertIsNotNone(
            validate_pointer_card_targets(meta, 0, (1 << 0) | (1 << 1) | (1 << 2))[1]
        )
        # Out-of-hand bits count as escaping the allowed mask.
        self.assertIsNotNone(validate_pointer_card_targets(meta, 1, (1 << 0) | (1 << 7))[1])
        self.assertEqual(decode_target_mask(0b10101), [0, 2, 4])


class AdapterCardTargetValidationTest(unittest.TestCase):
    def test_translate_requires_explicit_targets_and_never_prefills(self) -> None:
        translator = ActionTranslator()
        hand = _hand(6)
        snap = _snapshot(
            hand=hand,
            consumables=[_card("c_strength"), _card("c_pluto", set_name="Planet")],
            pack_cards=[
                _card("c_aura", name="Aura", set_name="Spectral"),
                _card("c_pluto", set_name="Planet"),
            ],
            phase="selecting_hand",
        )
        mask = _mask(hand_size=6, usable=[0, 1], pickable=[0, 1])
        # Non-targeted consumable works without target cards.
        cmd = translator.translate_one(
            ["UseConsumable", 1, None], snapshot=snap, mask=mask
        )
        self.assertEqual(cmd.as_tuple(), ("use", {"consumable": 1}))
        # Targeted consumable refuses missing targets (no leading-card default).
        with self.assertRaises(IllegalActionError):
            translator.translate(["UseConsumable", 0, None], snapshot=snap, mask=mask)
        with self.assertRaises(IllegalActionError):
            translator.translate(["UseConsumable", 0], snapshot=snap, mask=mask)
        # Explicit model targets translate to the use RPC.
        cmd = translator.translate_one(
            ["UseConsumable", 0, [4, 1]], snapshot=snap, mask=mask
        )
        self.assertEqual(cmd.as_tuple(), ("use", {"consumable": 0, "cards": [4, 1]}))
        # Strength accepts 1..2 cards but not 3 or empty.
        with self.assertRaises(IllegalActionError):
            translator.translate(["UseConsumable", 0, [0, 1, 2]], snapshot=snap, mask=mask)
        with self.assertRaises(IllegalActionError):
            translator.translate(["UseConsumable", 0, []], snapshot=snap, mask=mask)

        # Aura consumable is masked out because balatrobot's use endpoint has no
        # highlighted target path for it; forced translation is an illegal action.
        snap_aura_cons = _snapshot(
            hand=hand,
            consumables=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="selecting_hand",
        )
        mask_aura_cons = _mask(hand_size=6, usable=[0])
        self.assertTrue(
            has_valid_target_selection(snap_aura_cons, {"key": "c_aura"})
        )
        with self.assertRaises(IllegalActionError):
            translator.translate(
                ["UseConsumable", 0, [2]],
                snapshot=snap_aura_cons,
                mask=mask_aura_cons,
            )

    def test_translate_pack_targets_aura_editionless_and_forced(self) -> None:
        translator = ActionTranslator()
        hand = _hand(5, editioned={1}, forced=2)
        pack_aura = _snapshot(
            hand=hand,
            pack_cards=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="pack_opening",
        )
        mask = _mask(hand_size=5, pickable=[0], forced=[2])
        with self.assertRaises(IllegalActionError):
            translator.translate(["PickPackCard", 0, None], snapshot=pack_aura, mask=mask)
        # Forced card is editionless here; only [2] is legal.
        cmd = translator.translate_one(
            ["PickPackCard", 0, [2]], snapshot=pack_aura, mask=mask
        )
        self.assertEqual(cmd.as_tuple(), ("pack", {"card": 0, "targets": [2]}))
        for bad in ([0], [2, 3], []):
            with self.assertRaises(IllegalActionError):
                translator.translate(
                    ["PickPackCard", 0, bad], snapshot=pack_aura, mask=mask
                )

        # Without a forced card, Aura rejects an editioned target but accepts editionless.
        hand_ed = _hand(5, editioned={1})
        pack_no_forced = _snapshot(
            hand=hand_ed,
            pack_cards=[_card("c_aura", name="Aura", set_name="Spectral")],
            phase="pack_opening",
        )
        mask_no_forced = _mask(hand_size=5, pickable=[0])
        with self.assertRaises(IllegalActionError):
            translator.translate(
                ["PickPackCard", 0, [1]],
                snapshot=pack_no_forced,
                mask=mask_no_forced,
            )
        cmd = translator.translate_one(
            ["PickPackCard", 0, [3]],
            snapshot=pack_no_forced,
            mask=mask_no_forced,
        )
        self.assertEqual(cmd.as_tuple(), ("pack", {"card": 0, "targets": [3]}))

    def test_translate_pack_forced_max_one_rejects_extra_cards(self) -> None:
        translator = ActionTranslator()
        hand = _hand(4, forced=2)
        snap = _snapshot(
            hand=hand,
            pack_cards=[_card("c_tower"), _card("c_death")],
            phase="pack_opening",
        )
        mask = _mask(hand_size=4, pickable=[0, 1], forced=[2])
        # Tower max 1: forced card only.
        self.assertEqual(
            translator.translate_one(
                ["PickPackCard", 0, [2]], snapshot=snap, mask=mask
            ).as_tuple(),
            ("pack", {"card": 0, "targets": [2]}),
        )
        with self.assertRaises(IllegalActionError):
            translator.translate(["PickPackCard", 0, [0]], snapshot=snap, mask=mask)
        with self.assertRaises(IllegalActionError):
            translator.translate(
                ["PickPackCard", 0, [0, 2]], snapshot=snap, mask=mask
            )
        # Death requires exactly 2 and must include the forced card.
        self.assertEqual(
            translator.translate_one(
                ["PickPackCard", 1, [2, 3]], snapshot=snap, mask=mask
            ).as_tuple(),
            ("pack", {"card": 1, "targets": [2, 3]}),
        )
        with self.assertRaises(IllegalActionError):
            translator.translate(["PickPackCard", 1, [0, 1]], snapshot=snap, mask=mask)
        with self.assertRaises(IllegalActionError):
            translator.translate(["PickPackCard", 1, [2]], snapshot=snap, mask=mask)

    def test_state_translator_masks_are_metadata_only(self) -> None:
        # Use a minimal balatrobot gamestate shape from the adapter's public translator.
        gs = {
            "state": "SELECTING_HAND",
            "hand": {
                "cards": [
                    {
                        "key": "H_A",
                        "suit": "Hearts",
                        "value": {"rank": "Ace", "nominal": 11},
                        "sort_id": 1,
                    },
                    {
                        "key": "H_K",
                        "suit": "Hearts",
                        "value": {"rank": "King", "nominal": 10},
                        "sort_id": 2,
                    },
                    {
                        "key": "H_Q",
                        "suit": "Hearts",
                        "value": {"rank": "Queen", "nominal": 10},
                        "sort_id": 3,
                    },
                    {
                        "key": "H_J",
                        "suit": "Hearts",
                        "value": {"rank": "Jack", "nominal": 10},
                        "sort_id": 4,
                    },
                    {
                        "key": "H_T",
                        "suit": "Hearts",
                        "value": {"rank": "10", "nominal": 10},
                        "sort_id": 5,
                    },
                ],
                "count": 5,
            },
            "consumables": {
                "cards": [
                    {
                        "key": "c_strength",
                        "label": "Strength",
                        "set": "TAROT",
                        "sort_id": 10,
                        "cost": {"sell": 1, "buy": 3},
                    }
                ],
                "count": 1,
            },
            "jokers": {"cards": [], "count": 0},
            "round": {"hands_left": 4, "discards_left": 4},
            "money": 10,
        }
        snap, mask = StateTranslator().translate(gs)
        self.assertEqual(mask["usable_consumable_choices"], [{"index": 0, "targets": None}])
        # Fallback never invents targets for target-requiring cards.
        translator = ActionTranslator()
        snap_pack = _snapshot(
            hand=_hand(4),
            pack_cards=[_card("c_strength")],
            phase="pack_opening",
        )
        mask_pack = _mask(hand_size=4, pickable=[0], can_skip_pack=True)
        self.assertEqual(translator.fallback_action(snap_pack, mask_pack), ["SkipPack"])
        # Empty targets are still rejected even when forced metadata is missing.
        info = allowed_target_masks_for_card(
            snap_pack, {"key": "c_strength"}, mask=mask_pack, for_pack=True
        )
        self.assertEqual(info, (1, 2, 0b1111, 0, False))
        ctx = snapshot_hand_context(snap_pack, mask_pack)
        self.assertEqual(ctx["all_mask"], 0b1111)


if __name__ == "__main__":
    unittest.main()
