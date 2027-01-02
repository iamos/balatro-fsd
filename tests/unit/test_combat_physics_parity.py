"""Unit tests for Sim-to-Live combat physics parity fixes in ``combat_physics.py``.

Covers:
1. Polychrome / Foil / Holo edition no-double-count contract (adapter-produced
   folded snapshots AND unfolded synthetic dicts, plus conditional jokers).
2. Lucky Card (``m_lucky``) deterministic expected +Mult contribution using
   ``probabilities_normal`` and ``j_oops`` fallback (public-state-only, no RNG).
3. All 6 Retrigger jokers (``j_sock_and_buskin`` + ``j_pareidolia``, ``j_hack``,
   ``j_dusk``, ``j_selzer``, ``j_hanging_chad``, ``j_mime`` on held Steel).
4. ``j_blueprint`` & ``j_brainstorm`` copy resolution (``JokerMain`` including
   conditional jokers and ``j_odd_todd``, ``OtherJoker`` ``j_baseball``, all 6
   Retrigger jokers, chaining, cycle guard, self-copy guard, and non-copying of
   target edition while preserving copier's own edition).
5. ``_is_plasma_deck`` case/whitespace insensitivity.
6. Static vocab parity: every real ``j_*`` literal in ``combat_physics.py``
   exists in ``crates/balatro-core/src/vocab.rs`` ``VANILLA_JOKER_KEYS``.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT
from balatro_fsd.strategy.combat_physics import (
    _is_plasma_deck,
    evaluate_hand_subset,
)
from balatro_fsd.strategy.physics_formulas import POKER_HAND_NAMES

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_card(
    rank: str = "Ace",
    suit: str = "Hearts",
    *,
    enhancement: str | None = None,
    edition: str | None = None,
    seal: str | None = None,
    debuffed: bool = False,
    base_chips: float | None = None,
) -> dict[str, Any]:
    card: dict[str, Any] = {
        "rank": rank,
        "suit": suit,
        "enhancement": enhancement,
        "edition": edition,
        "seal": seal,
        "debuffed": debuffed,
        "forced_selection": False,
    }
    if base_chips is not None:
        card["base_chips"] = base_chips
    return card


def _make_joker(
    key: str,
    *,
    chips_val: float = 0.0,
    mult_val: float = 0.0,
    x_mult_val: float = 1.0,
    extra: Any = None,
    edition: str | None = None,
    debuffed: bool = False,
    perishable: bool = False,
    perish_tally: float = 5.0,
) -> dict[str, Any]:
    return {
        "key": key,
        "chips_val": chips_val,
        "mult_val": mult_val,
        "x_mult_val": x_mult_val,
        "extra": extra,
        "edition": edition,
        "debuffed": debuffed,
        "perishable": perishable,
        "perish_tally": perish_tally,
    }


def _make_snapshot(
    hand: list[dict[str, Any]],
    jokers: list[dict[str, Any]],
    *,
    back: str = "b_red",
    hands_left: int = 3,
    discards_left: int = 2,
    deck_remaining: int = 40,
    base_hand_chips: float = 10.0,
    base_hand_mult: float = 10.0,
    probabilities_normal: float | None = None,
) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "phase": "selecting_hand",
        "back": back,
        "hand": hand,
        "jokers": jokers,
        "poker_hands": [
            {"name": name, "level": 1, "chips": base_hand_chips, "mult": base_hand_mult}
            for name in POKER_HAND_NAMES
        ],
        "blind": {"key": "bl_small", "disabled": False},
        "hands_left": hands_left,
        "discards_left": discards_left,
        "deck_remaining": deck_remaining,
    }
    if probabilities_normal is not None:
        snap["probabilities_normal"] = probabilities_normal
    return snap


def _make_pv_card(
    card_id: int,
    key: str,
    *,
    rank: str | None = None,
    suit: str | None = None,
    edition: str | None = None,
    debuff: bool = False,
    ability_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ability: dict[str, Any] = {
        "mult": 0.0,
        "h_mult": 0.0,
        "h_x_mult": 0.0,
        "h_dollars": 0.0,
        "p_dollars": 0.0,
        "t_mult": 0.0,
        "t_chips": 0.0,
        "x_mult": 0.0,
        "h_size": 0.0,
        "d_size": 0.0,
        "extra_value": 0.0,
        "perma_bonus": 0.0,
        "bonus": 0.0,
        "hands_played_at_create": 0.0,
        "extra": None,
        "forced_selection": False,
    }
    if ability_overrides:
        ability.update(ability_overrides)
    return {
        "id": card_id,
        "face_down": False,
        "key": key,
        "front": None,
        "suit": suit,
        "rank": rank,
        "edition": edition,
        "seal": None,
        "debuff": debuff,
        "cost": 4,
        "sell_cost": 2,
        "stickers": {
            "eternal": False,
            "perishable": False,
            "perish_tally": 0,
            "rental": False,
            "pinned": False,
        },
        "ability": ability,
        "shape": "card",
        "sellable": True,
        "shaking": False,
        "forced": False,
    }


def _make_player_view(
    *,
    jokers: list[dict[str, Any]],
    hand: list[dict[str, Any]] | None = None,
    discards_left: int = 2,
    hands_left: int = 3,
    deck_size: int = 40,
) -> dict[str, Any]:
    return {
        "format": PLAYER_VIEW_FORMAT,
        "phase": "selecting_hand",
        "run": {
            "back": "b_red",
            "stake": 1,
            "challenge": None,
            "win_ante": 8,
            "won": False,
        },
        "game": {
            "ante": 1,
            "round": 1,
            "dollars": 4,
            "chips": 0.0,
            "skips": 0,
            "hands_played": 0,
            "unused_discards": 0,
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
            "last_tarot_planet": None,
            "last_hand_played": None,
            "most_played_hand": None,
            "blind_on_deck": "Small",
            "boss_rerolled": False,
        },
        "current_round": {
            "hands_left": hands_left,
            "discards_left": discards_left,
            "hands_played": 0,
            "discards_used": 0,
            "reroll_cost": 5,
            "free_rerolls": 0,
            "cash_out": 0.0,
        },
        "blind": {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300.0,
            "mult": 1.0,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        },
        "blinds": {
            slot: {
                "key": f"bl_{slot.lower()}",
                "state": "Select",
                "chips": 300.0,
                "tag": None,
                "orbital_hand": None,
            }
            for slot in ("Small", "Big", "Boss")
        },
        "hands": {
            name: {
                "level": 1,
                "chips": 10.0,
                "mult": 10.0,
                "played": 0,
                "played_this_round": 0,
                "visible": True,
            }
            for name in POKER_HAND_NAMES
        },
        "vouchers": [],
        "tags": [],
        "consumable_usage": {},
        "hand": hand or [_make_pv_card(1, "c_base", rank="Ace", suit="Hearts")],
        "play": [],
        "jokers": jokers,
        "consumables": [],
        "shop": {"jokers": [], "vouchers": [], "boosters": []},
        "pack": None,
        "deck": [],
        "deck_size": deck_size,
        "discard_size": 0,
        "last_score": None,
        "last_play": None,
    }


class TestJokerEditionNoDoubleCount(unittest.TestCase):
    def test_adapter_produced_foil_holo_polychrome_applied_once(self) -> None:
        adapter = PlayerViewAdapter(strict=True)
        base_snap = adapter.translate_snapshot(_make_player_view(jokers=[]))
        _bs, _ht, _cnt, base_chips, base_mult = evaluate_hand_subset(base_snap, [0])

        # Foil (+50 chips once, not +100)
        pv_foil = _make_player_view(
            jokers=[_make_pv_card(10, "j_joker", edition="foil", ability_overrides={"mult": 4.0})]
        )
        snap_foil = adapter.translate_snapshot(pv_foil)
        self.assertAlmostEqual(snap_foil["jokers"][0]["chips_val"], 50.0, places=9)
        _s, _ht, _c, chips, mult = evaluate_hand_subset(snap_foil, [0])
        self.assertAlmostEqual(chips, base_chips + 50.0, places=9)
        self.assertAlmostEqual(mult, base_mult + 4.0, places=9)

        # Holo (+10 mult once, not +20)
        pv_holo = _make_player_view(
            jokers=[_make_pv_card(11, "j_joker", edition="holo", ability_overrides={"mult": 4.0})]
        )
        snap_holo = adapter.translate_snapshot(pv_holo)
        self.assertAlmostEqual(snap_holo["jokers"][0]["mult_val"], 14.0, places=9)
        _s, _ht, _c, chips, mult = evaluate_hand_subset(snap_holo, [0])
        self.assertAlmostEqual(chips, base_chips, places=9)
        self.assertAlmostEqual(mult, base_mult + 14.0, places=9)

        # Polychrome (x1.5 once, not x2.25)
        pv_poly = _make_player_view(
            jokers=[
                _make_pv_card(12, "j_joker", edition="polychrome", ability_overrides={"mult": 4.0})
            ]
        )
        snap_poly = adapter.translate_snapshot(pv_poly)
        self.assertAlmostEqual(snap_poly["jokers"][0]["x_mult_val"], 1.5, places=9)
        _s, _ht, _c, chips, mult = evaluate_hand_subset(snap_poly, [0])
        self.assertAlmostEqual(chips, base_chips, places=9)
        self.assertAlmostEqual(mult, (base_mult + 4.0) * 1.5, places=9)

    def test_adapter_produced_polychrome_with_xmult_and_baseball(self) -> None:
        adapter = PlayerViewAdapter(strict=True)
        base_snap = adapter.translate_snapshot(_make_player_view(jokers=[]))
        base_mult = evaluate_hand_subset(base_snap, [0])[4]

        # Cavendish (3x) + Polychrome (1.5x) => 4.5x, not 6.75x
        pv_cav = _make_player_view(
            jokers=[
                _make_pv_card(
                    10,
                    "j_cavendish",
                    edition="polychrome",
                    ability_overrides={"x_mult": 3.0},
                )
            ]
        )
        snap_cav = adapter.translate_snapshot(pv_cav)
        self.assertAlmostEqual(snap_cav["jokers"][0]["x_mult_val"], 4.5, places=9)
        self.assertAlmostEqual(evaluate_hand_subset(snap_cav, [0])[4], base_mult * 4.5, places=9)

        # Polychrome Baseball Card + 1 Uncommon => 1.5 * 1.5 = 2.25x, not 3.375x
        pv_bb = _make_player_view(
            jokers=[
                _make_pv_card(
                    11,
                    "j_baseball",
                    edition="polychrome",
                    ability_overrides={"extra": 1.5},
                ),
                _make_pv_card(12, "j_bull"),
            ]
        )
        snap_bb = adapter.translate_snapshot(pv_bb)
        self.assertAlmostEqual(evaluate_hand_subset(snap_bb, [0])[4], base_mult * 2.25, places=9)

    def test_adapter_produced_conditional_jokers_with_edition(self) -> None:
        adapter = PlayerViewAdapter(strict=True)
        base_snap = adapter.translate_snapshot(_make_player_view(jokers=[], discards_left=0))
        _bs, _ht, _c, base_chips, base_mult = evaluate_hand_subset(base_snap, [0])

        # Holo Half Joker: adapter emits mult_val=10.0; 1-card hand gets +10 +20 = +30.
        pv_half = _make_player_view(
            jokers=[
                _make_pv_card(
                    10,
                    "j_half",
                    edition="holo",
                    ability_overrides={"extra": {"mult": 20, "size": 3}},
                )
            ]
        )
        snap_half = adapter.translate_snapshot(pv_half)
        self.assertAlmostEqual(evaluate_hand_subset(snap_half, [0])[4], base_mult + 30.0, places=9)

        # Holo Mystic Summit: discards_left=0 => +10 +15 = +25; discards_left=2 => +10.
        pv_ms0 = _make_player_view(
            jokers=[
                _make_pv_card(
                    11,
                    "j_mystic_summit",
                    edition="holo",
                    ability_overrides={"extra": {"d_remaining": 0, "mult": 15}},
                )
            ],
            discards_left=0,
        )
        pv_ms2 = _make_player_view(
            jokers=[
                _make_pv_card(
                    11,
                    "j_mystic_summit",
                    edition="holo",
                    ability_overrides={"extra": {"d_remaining": 0, "mult": 15}},
                )
            ],
            discards_left=2,
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(adapter.translate_snapshot(pv_ms0), [0])[4],
            base_mult + 25.0,
            places=9,
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(adapter.translate_snapshot(pv_ms2), [0])[4],
            base_mult + 10.0,
            places=9,
        )

        # Foil Blue Joker: deck_size=40 => +50 (foil) + 80 (blue) = +130 chips.
        pv_blue = _make_player_view(
            jokers=[
                _make_pv_card(12, "j_blue_joker", edition="foil", ability_overrides={"extra": 2})
            ],
            deck_size=40,
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(adapter.translate_snapshot(pv_blue), [0])[3],
            base_chips + 130.0,
            places=9,
        )

    def test_synthetic_unfolded_editions_still_apply_once(self) -> None:
        hand = [_make_card("Ace", "Hearts")]
        base_chips = evaluate_hand_subset(_make_snapshot(hand, []), [0])[3]
        base_mult = evaluate_hand_subset(_make_snapshot(hand, []), [0])[4]

        # Unfolded Foil
        _s, _ht, _c, chips, mult = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_joker", mult_val=4.0, edition="foil")]), [0]
        )
        self.assertAlmostEqual(chips, base_chips + 50.0, places=9)
        self.assertAlmostEqual(mult, base_mult + 4.0, places=9)

        # Unfolded Holo
        _s, _ht, _c, chips, mult = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_joker", mult_val=0.0, edition="holo")]), [0]
        )
        self.assertAlmostEqual(chips, base_chips, places=9)
        self.assertAlmostEqual(mult, base_mult + 10.0, places=9)

        # Unfolded Polychrome
        _s, _ht, _c, chips, mult = evaluate_hand_subset(
            _make_snapshot(
                hand, [_make_joker("j_joker", mult_val=4.0, x_mult_val=1.0, edition="polychrome")]
            ),
            [0],
        )
        self.assertAlmostEqual(chips, base_chips, places=9)
        self.assertAlmostEqual(mult, (base_mult + 4.0) * 1.5, places=9)


class TestLuckyCardExpectedMult(unittest.TestCase):
    def test_lucky_default_and_probabilities_normal(self) -> None:
        lucky_hand = [_make_card("Ace", "Hearts", enhancement="m_lucky")]
        plain_hand = [_make_card("Ace", "Hearts")]
        base_mult = evaluate_hand_subset(_make_snapshot(plain_hand, []), [0])[4]

        # Default probabilities_normal = 1.0 => +20 * (1/5) = +4.0 expected mult.
        self.assertAlmostEqual(
            evaluate_hand_subset(_make_snapshot(lucky_hand, []), [0])[4] - base_mult,
            4.0,
            places=9,
        )

        # Explicit probabilities_normal (e.g. 2.0 => +8.0, 4.0 => +16.0, 8.0 => capped +20.0).
        for p_norm, expected_add in ((0.0, 0.0), (1.0, 4.0), (2.0, 8.0), (4.0, 16.0), (8.0, 20.0)):
            snap = _make_snapshot(lucky_hand, [], probabilities_normal=p_norm)
            self.assertAlmostEqual(
                evaluate_hand_subset(snap, [0])[4] - base_mult,
                expected_add,
                places=9,
            )

        # Explicit probabilities_normal is NOT double-doubled by j_oops.
        snap_explicit_with_oops = _make_snapshot(
            lucky_hand, [_make_joker("j_oops")], probabilities_normal=2.0
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_explicit_with_oops, [0])[4] - base_mult,
            8.0,
            places=9,
        )

    def test_lucky_oops_fallback_and_retrigger(self) -> None:
        lucky_hand = [_make_card("Ace", "Hearts", enhancement="m_lucky")]
        plain_hand = [_make_card("Ace", "Hearts")]
        base_mult = evaluate_hand_subset(_make_snapshot(plain_hand, []), [0])[4]

        # 1 active j_oops => p=2.0 => +8.0; 2 active => p=4.0 => +16.0; 3 active => capped +20.0.
        for count, expected_add in ((1, 8.0), (2, 16.0), (3, 20.0)):
            snap = _make_snapshot(lucky_hand, [_make_joker("j_oops") for _ in range(count)])
            self.assertAlmostEqual(
                evaluate_hand_subset(snap, [0])[4] - base_mult,
                expected_add,
                places=9,
            )

        # Debuffed j_oops does not double probability.
        snap_debuffed_oops = _make_snapshot(lucky_hand, [_make_joker("j_oops", debuffed=True)])
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_debuffed_oops, [0])[4] - base_mult,
            4.0,
            places=9,
        )

        # Red seal retriggers Lucky Card expected mult (2x => +8.0).
        red_lucky = [_make_card("Ace", "Hearts", enhancement="m_lucky", seal="red")]
        self.assertAlmostEqual(
            evaluate_hand_subset(_make_snapshot(red_lucky, []), [0])[4] - base_mult,
            8.0,
            places=9,
        )


class TestRetriggerJokers(unittest.TestCase):
    def test_sock_and_buskin_with_and_without_pareidolia(self) -> None:
        # Face card (King, 10 chips) + m_mult (+4)
        face_hand = [_make_card("King", "Hearts", enhancement="m_mult")]
        num_hand = [_make_card("7", "Hearts", enhancement="m_mult")]

        # Sock retriggers King (+1 => 2 triggers), not 7.
        _s, _ht, _c, fc, fm = evaluate_hand_subset(
            _make_snapshot(face_hand, [_make_joker("j_sock_and_buskin")]), [0]
        )
        self.assertAlmostEqual(fc, 10.0 + 20.0, places=9)
        self.assertAlmostEqual(fm, 10.0 + 8.0, places=9)

        _s, _ht, _c, nc, nm = evaluate_hand_subset(
            _make_snapshot(num_hand, [_make_joker("j_sock_and_buskin")]), [0]
        )
        self.assertAlmostEqual(nc, 10.0 + 7.0, places=9)
        self.assertAlmostEqual(nm, 10.0 + 4.0, places=9)

        # With active Pareidolia, 7 becomes a face card and gets retriggered!
        _s, _ht, _c, nc_p, nm_p = evaluate_hand_subset(
            _make_snapshot(
                num_hand, [_make_joker("j_sock_and_buskin"), _make_joker("j_pareidolia")]
            ),
            [0],
        )
        self.assertAlmostEqual(nc_p, 10.0 + 14.0, places=9)
        self.assertAlmostEqual(nm_p, 10.0 + 8.0, places=9)

        # Debuffed Pareidolia does not grant face status.
        _s, _ht, _c, nc_dp, nm_dp = evaluate_hand_subset(
            _make_snapshot(
                num_hand,
                [_make_joker("j_sock_and_buskin"), _make_joker("j_pareidolia", debuffed=True)],
            ),
            [0],
        )
        self.assertAlmostEqual(nc_dp, 10.0 + 7.0, places=9)
        self.assertAlmostEqual(nm_dp, 10.0 + 4.0, places=9)

    def test_hack_2_through_5_only(self) -> None:
        for rank, base_c, expected_mult_trig in (
            ("2", 2.0, 2),
            ("3", 3.0, 2),
            ("4", 4.0, 2),
            ("5", 5.0, 2),
            ("6", 6.0, 1),
            ("Ace", 11.0, 1),
            ("King", 10.0, 1),
        ):
            with self.subTest(rank=rank):
                hand = [_make_card(rank, "Spades", enhancement="m_mult")]
                _s, _ht, _c, chips, mult = evaluate_hand_subset(
                    _make_snapshot(hand, [_make_joker("j_hack")]), [0]
                )
                self.assertAlmostEqual(chips, 10.0 + base_c * expected_mult_trig, places=9)
                self.assertAlmostEqual(mult, 10.0 + 4.0 * expected_mult_trig, places=9)

    def test_dusk_only_on_final_hand(self) -> None:
        hand = [_make_card("9", "Clubs", enhancement="m_mult")]
        # hands_left == 1 => retriggered (+1 => 2 triggers).
        _s, _ht, _c, chips1, mult1 = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_dusk")], hands_left=1), [0]
        )
        self.assertAlmostEqual(chips1, 10.0 + 18.0, places=9)
        self.assertAlmostEqual(mult1, 10.0 + 8.0, places=9)

        # hands_left > 1 => no retrigger.
        _s, _ht, _c, chips2, mult2 = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_dusk")], hands_left=2), [0]
        )
        self.assertAlmostEqual(chips2, 10.0 + 9.0, places=9)
        self.assertAlmostEqual(mult2, 10.0 + 4.0, places=9)

    def test_selzer_remaining_hands(self) -> None:
        hand = [_make_card("8", "Diamonds", enhancement="m_mult")]
        # Active when extra > 0 or omitted.
        for extra in (10.0, 1, None):
            with self.subTest(extra=extra):
                _s, _ht, _c, chips, mult = evaluate_hand_subset(
                    _make_snapshot(hand, [_make_joker("j_selzer", extra=extra)]), [0]
                )
                self.assertAlmostEqual(chips, 10.0 + 16.0, places=9)
                self.assertAlmostEqual(mult, 10.0 + 8.0, places=9)

        # Inactive when remaining hands == 0.
        _s, _ht, _c, chips0, mult0 = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_selzer", extra=0)]), [0]
        )
        self.assertAlmostEqual(chips0, 10.0 + 8.0, places=9)
        self.assertAlmostEqual(mult0, 10.0 + 4.0, places=9)

    def test_hanging_chad_first_scored_card_only(self) -> None:
        # Pair of Aces: first card is m_mult (3 triggers), second is m_bonus (1 trigger).
        hand = [
            _make_card("Ace", "Hearts", enhancement="m_mult"),
            _make_card("Ace", "Spades", enhancement="m_bonus"),
        ]
        _s, ht, _c, chips, mult = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_hanging_chad")]), [0, 1]
        )
        self.assertEqual(ht, "Pair")
        self.assertAlmostEqual(chips, 10.0 + 11.0 * 3 + 11.0 + 30.0, places=9)
        self.assertAlmostEqual(mult, 10.0 + 4.0 * 3, places=9)

        # If first scored card is debuffed, Chad must NOT spill over to the second card.
        hand_debuffed_first = [
            _make_card("Ace", "Hearts", enhancement="m_mult", debuffed=True),
            _make_card("Ace", "Spades", enhancement="m_bonus"),
        ]
        _s, _ht, _c, chips_d, mult_d = evaluate_hand_subset(
            _make_snapshot(hand_debuffed_first, [_make_joker("j_hanging_chad")]), [0, 1]
        )
        self.assertAlmostEqual(chips_d, 10.0 + 11.0 + 30.0, places=9)
        self.assertAlmostEqual(mult_d, 10.0, places=9)

    def test_mime_retriggers_held_steel(self) -> None:
        hand = [
            _make_card("Ace", "Hearts"),
            _make_card("2", "Clubs", enhancement="m_steel"),
            _make_card("3", "Clubs", enhancement="m_steel", seal="red"),
        ]
        # Steel #1: 2 triggers (base + Mime) -> 1.5^2
        # Steel #2 (Red Seal): 3 triggers (base + Red Seal + Mime) -> 1.5^3
        _s, _ht, _c, _chips, mult = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_mime")]), [0]
        )
        self.assertAlmostEqual(mult, 10.0 * (1.5**5), places=9)


class TestBlueprintAndBrainstormCopies(unittest.TestCase):
    def test_blueprint_and_brainstorm_copy_joker_main_and_do_not_copy_edition(self) -> None:
        hand = [_make_card("Ace", "Hearts")]

        # Blueprint (no edition) -> Polychrome +4 Joker (folded x_mult_val=1.5)
        # Slot 0 (BP): +4 mult only (NO 1.5x copied)
        # Slot 1 (Joker): +4 mult, then 1.5x
        # Result: (10 + 4 + 4) * 1.5 = 27.0
        snap_bp = _make_snapshot(
            hand,
            [
                _make_joker("j_blueprint"),
                _make_joker("j_joker", mult_val=4.0, x_mult_val=1.5, edition="polychrome"),
            ],
        )
        self.assertAlmostEqual(evaluate_hand_subset(snap_bp, [0])[4], 27.0, places=9)

        # Polychrome Blueprint (folded x_mult_val=1.5) -> Foil +4 Joker (folded chips_val=50.0)
        # Slot 0 (BP): +4 copied mult, then own 1.5x => 21.0 mult (NO +50 chips copied!)
        # Slot 1 (Joker): +50 foil chips, +4 mult => 25.0 mult
        _s, _ht, _c, chips, mult = evaluate_hand_subset(
            _make_snapshot(
                hand,
                [
                    _make_joker("j_blueprint", x_mult_val=1.5, edition="polychrome"),
                    _make_joker("j_joker", chips_val=50.0, mult_val=4.0, edition="foil"),
                ],
            ),
            [0],
        )
        self.assertAlmostEqual(chips, 10.0 + 11.0 + 50.0, places=9)
        self.assertAlmostEqual(mult, 25.0, places=9)

        # Brainstorm copies leftmost Joker (slot 0); leftmost Brainstorm copies nothing (self).
        snap_bs = _make_snapshot(
            hand,
            [
                _make_joker("j_joker", mult_val=6.0),
                _make_joker("j_brainstorm"),
            ],
        )
        self.assertAlmostEqual(evaluate_hand_subset(snap_bs, [0])[4], 22.0, places=9)

        snap_bs_left = _make_snapshot(
            hand,
            [
                _make_joker("j_brainstorm"),
                _make_joker("j_joker", mult_val=6.0),
            ],
        )
        self.assertAlmostEqual(evaluate_hand_subset(snap_bs_left, [0])[4], 16.0, places=9)

    def test_copy_conditional_jokers_and_odd_todd_and_baseball(self) -> None:
        # Blue Joker (foil, folded chips_val=130.0 with deck_remaining=40)
        # BP copies dynamic +80 ONLY (strips target's foil +50). Total: 80 + 50 + 80 = 210.
        hand = [_make_card("5", "Hearts")]
        _s, _ht, _c, chips_blue, _m = evaluate_hand_subset(
            _make_snapshot(
                hand,
                [
                    _make_joker("j_blueprint"),
                    _make_joker("j_blue_joker", chips_val=130.0, edition="foil", extra=2),
                ],
                deck_remaining=40,
            ),
            [0],
        )
        self.assertAlmostEqual(chips_blue, 10.0 + 5.0 + 80.0 + 50.0 + 80.0, places=9)

        # Half Joker (holo, folded mult_val=10.0): BP copies +20 on 3 cards, +0 on 4 cards.
        four_hand = [_make_card(r, "Hearts") for r in ("2", "4", "6", "8")]
        half_jokers = [
            _make_joker("j_blueprint"),
            _make_joker("j_half", mult_val=10.0, edition="holo", extra={"mult": 20, "size": 3}),
        ]
        mult3 = evaluate_hand_subset(_make_snapshot(four_hand, half_jokers), [0, 1, 2])[4]
        mult4 = evaluate_hand_subset(_make_snapshot(four_hand, half_jokers), [0, 1, 2, 3])[4]
        self.assertAlmostEqual(mult3, 10.0 + 20.0 + 10.0 + 20.0, places=9)
        self.assertAlmostEqual(mult4, 10.0 + 10.0, places=9)

        # Mystic Summit (holo, discards_left=0 => folded mult_val=25.0): BP copies +15 (not +25).
        ms_jokers = [
            _make_joker("j_blueprint"),
            _make_joker(
                "j_mystic_summit",
                mult_val=25.0,
                edition="holo",
                extra={"d_remaining": 0, "mult": 15},
            ),
        ]
        self.assertAlmostEqual(
            evaluate_hand_subset(_make_snapshot(hand, ms_jokers, discards_left=0), [0])[4],
            10.0 + 15.0 + 10.0 + 15.0,
            places=9,
        )

        # Odd Todd: BP doubles per-card odd bonus (+31 * 2 = +62).
        _s, _ht, _c, chips_odd, _m = evaluate_hand_subset(
            _make_snapshot(hand, [_make_joker("j_blueprint"), _make_joker("j_odd_todd", extra=31)]),
            [0],
        )
        self.assertAlmostEqual(chips_odd, 10.0 + 5.0 + 62.0, places=9)

        # Baseball Card (OtherJoker): BP + Baseball + 1 Uncommon => 1.5 * 1.5 = 2.25x.
        _s, _ht, _c, _c2, mult_bb = evaluate_hand_subset(
            _make_snapshot(
                hand,
                [
                    _make_joker("j_blueprint"),
                    _make_joker("j_baseball", extra=1.5),
                    _make_joker("j_bull"),
                ],
            ),
            [0],
        )
        self.assertAlmostEqual(mult_bb, 10.0 * (1.5**2), places=9)

    def test_copy_all_six_retrigger_jokers(self) -> None:
        cases = (
            ("j_sock_and_buskin", _make_card("King", "Hearts", enhancement="m_mult"), {}, 1, 3),
            ("j_hack", _make_card("3", "Hearts", enhancement="m_mult"), {}, 1, 3),
            ("j_dusk", _make_card("9", "Hearts", enhancement="m_mult"), {"hands_left": 1}, 1, 3),
            ("j_selzer", _make_card("9", "Hearts", enhancement="m_mult"), {"extra": 5}, 1, 3),
            (
                "j_hanging_chad",
                _make_card("Ace", "Hearts", enhancement="m_mult"),
                {"extra": 2},
                1,
                5,
            ),
        )
        for key, card, opts, _base_n, expected_triggers in cases:
            with self.subTest(joker=key):
                snap_kwargs: dict[str, Any] = {}
                j_extra = None
                if "hands_left" in opts:
                    snap_kwargs["hands_left"] = opts["hands_left"]
                if "extra" in opts:
                    j_extra = opts["extra"]
                snap = _make_snapshot(
                    [card],
                    [_make_joker("j_blueprint"), _make_joker(key, extra=j_extra)],
                    **snap_kwargs,
                )
                mult = evaluate_hand_subset(snap, [0])[4]
                self.assertAlmostEqual(mult, 10.0 + 4.0 * expected_triggers, places=9)

        # Mime copied by Blueprint on held Steel card => 1 + 1 + 1 = 3 triggers.
        steel_hand = [_make_card("Ace", "Hearts"), _make_card("2", "Clubs", enhancement="m_steel")]
        snap_mime = _make_snapshot(steel_hand, [_make_joker("j_blueprint"), _make_joker("j_mime")])
        self.assertAlmostEqual(evaluate_hand_subset(snap_mime, [0])[4], 10.0 * (1.5**3), places=9)

    def test_chaining_and_cycle_guard(self) -> None:
        hand = [_make_card("King", "Hearts", enhancement="m_mult")]

        # Blueprint -> Blueprint -> Sock and Buskin => 1 + 3 = 4 triggers.
        snap_chain = _make_snapshot(
            hand,
            [
                _make_joker("j_blueprint"),
                _make_joker("j_blueprint"),
                _make_joker("j_sock_and_buskin"),
            ],
        )
        self.assertAlmostEqual(evaluate_hand_subset(snap_chain, [0])[4], 10.0 + 4.0 * 4, places=9)

        # Cycle: Blueprint (0) -> Brainstorm (1) -> Blueprint (0): must terminate with 0 effect,
        # while still applying copier's own edition once.
        snap_cycle = _make_snapshot(
            hand,
            [
                _make_joker("j_blueprint", x_mult_val=1.5, edition="polychrome"),
                _make_joker("j_brainstorm"),
            ],
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_cycle, [0])[4], (10.0 + 4.0) * 1.5, places=9
        )

        # Blueprint -> Brainstorm -> Joker (leftmost slot 0) => 3x Joker.
        snap_bs_chain = _make_snapshot(
            [_make_card("Ace", "Hearts")],
            [
                _make_joker("j_joker", mult_val=5.0),
                _make_joker("j_blueprint"),
                _make_joker("j_brainstorm"),
            ],
        )
        self.assertAlmostEqual(evaluate_hand_subset(snap_bs_chain, [0])[4], 25.0, places=9)


class TestPlasmaAndVocabParity(unittest.TestCase):
    def test_plasma_deck_case_insensitive(self) -> None:
        for val in ("b_plasma", "B_PLASMA", "Plasma Deck", "plasma deck", "  PLASMA   DECK "):
            with self.subTest(back=val):
                self.assertTrue(_is_plasma_deck({"back": val}))
        for val in ("b_red", "plasma", "Plasma Deck 2", None):
            with self.subTest(back=val):
                self.assertFalse(_is_plasma_deck({"back": val}))

    def test_combat_physics_joker_keys_exist_in_vocab_rs(self) -> None:
        vocab_path = _REPO_ROOT / "crates" / "balatro-core" / "src" / "vocab.rs"
        vocab_text = vocab_path.read_text(encoding="utf-8")
        m = re.search(r"pub const VANILLA_JOKER_KEYS:.*?\[(.*?)\];", vocab_text, re.S)
        self.assertIsNotNone(m)
        vocab_keys = set(re.findall(r'"(j_[a-z0-9_]+)"', m.group(1)))

        cp_path = _REPO_ROOT / "src" / "balatro_fsd" / "strategy" / "combat_physics.py"
        cp_text = cp_path.read_text(encoding="utf-8")
        cp_keys = set(re.findall(r'"(j_[a-z0-9_]+)"', cp_text))
        # Synthetic placeholder used in _offer_as_joker fallback only.
        allowlisted_placeholders = {"j_offer"}
        missing = sorted(cp_keys - vocab_keys - allowlisted_placeholders)
        self.assertEqual(missing, [], f"Unknown joker keys in combat_physics.py: {missing}")


if __name__ == "__main__":
    unittest.main()
