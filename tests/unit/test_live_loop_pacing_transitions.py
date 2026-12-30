"""CPU-only tests for live-loop conditional joker physics, drift semantics,
transient transition handling, turbo pacing bypass, WIN round_eval protection,
and bounded pack timeout retries."""

from __future__ import annotations

import contextlib
import copy
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    JOKER_ARITHMETIC_CATEGORY_NEUTRAL,
    BalatroBotRPCError,
    StateTranslator,
    classify_rpc_error,
    classify_transient_ui_error,
    evaluate_joker_arithmetic,
    is_blind_transition_error,
    is_transient_ui_error,
)
from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter
from balatro_fsd.live.anomaly_logger import (
    CODE_ACTION_DEADLOCK,
    CODE_SIM2LIVE_SCORE_DRIFT,
    LiveAnomalyDetector,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from balatro_fsd.strategy.combat_physics import evaluate_hand_subset
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _bcard,
    _blinds,
    _hand_cards_from_fixture,
    _MockRPCError,
    _standard_deck_cards,
)
from tests.unit.test_lua_companion_exporter import _load_player_view_fixture
from tests.unit.test_win11_ante8_cashout_logging_fixes import (
    _AgentHarness,
    _load_cli_module,
    _make_handler,
    _read_jsonl,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class _RecordingLogger:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def write_anomaly(
        self,
        severity: str,
        code: str,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        **fields: Any,
    ) -> bool:
        self.records.append(
            {
                "severity": severity,
                "code": code,
                "message": message,
                "context": context or {},
                **fields,
            }
        )
        return True


def _joker(key: str) -> dict[str, Any]:
    return _bcard(
        key,
        sort_id=501,
        set_name="JOKER",
        label=key,
        cost={"sell": 5, "buy": 10},
    )


def _balatrobot_snapshot(
    jokers: list[dict[str, Any]],
    *,
    round_info: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gs = _base_gamestate(
        state="SELECTING_HAND",
        hand=_hand_cards_from_fixture(),
        jokers=jokers,
        round_info=round_info
        or {
            "hands_left": 3,
            "discards_left": 0,
            "hands_played": 0,
            "discards_used": 0,
            "reroll_cost": 5,
            "chips": 0,
        },
    )
    snapshot, mask = StateTranslator().translate(gs)
    return snapshot, mask


def _player_view_with_joker(
    key: str,
    *,
    ability_extra: Any = None,
    discards_left: int = 0,
    deck_size: int = 44,
) -> dict[str, Any]:
    view = _load_player_view_fixture()
    view["phase"] = "selecting_hand"
    view["shop"] = None
    view["game"]["ante"] = 3
    view["game"]["round"] = 2
    view["current_round"]["hands_left"] = 3
    view["current_round"]["discards_left"] = discards_left
    view["deck_size"] = deck_size
    template = copy.deepcopy(_load_player_view_fixture()["shop"]["jokers"][0])
    template.update(
        {
            "id": 9001,
            "key": key,
            "ability": {
                **template["ability"],
                "extra": ability_extra,
            },
        }
    )
    view["jokers"] = [template]
    hand: list[dict[str, Any]] = []
    for idx, (rank, suit, letter) in enumerate(
        (("5", "Hearts", "H"), ("4", "Hearts", "H"), ("3", "Hearts", "H"), ("2", "Hearts", "H"))
    ):
        card = copy.deepcopy(_load_player_view_fixture()["shop"]["jokers"][0])
        card.update(
            {
                "id": 9100 + idx,
                "key": "c_base",
                "rank": rank,
                "suit": suit,
                "front": f"{letter}_{rank}",
                "debuff": False,
                "ability": copy.deepcopy(template["ability"]),
            }
        )
        card["ability"]["extra"] = None
        hand.append(card)
    view["hand"] = hand
    return view


class ConditionalJokerCombatPhysicsTest(unittest.TestCase):
    def test_half_joker_three_card_vs_four_card_balatrobot_and_player_view(self) -> None:
        snap, _mask = _balatrobot_snapshot([_joker("j_half")])
        half = snap["jokers"][0]
        self.assertEqual(half["mult_val"], 0.0)
        self.assertEqual(half["extra"], {"mult": 20.0, "size": 3.0})
        # Fixture hand top cards form High Card(1) base; 3-card subset grants +20 Mult.
        mult3 = evaluate_hand_subset(snap, [0, 1, 2])[4]
        mult4 = evaluate_hand_subset(snap, [0, 1, 2, 3])[4]
        self.assertAlmostEqual(mult3 - mult4, 20.0, places=9)
        self.assertGreaterEqual(mult3, 20.0)
        self.assertLess(mult4, 20.0)

        # Legacy/unconditional snapshot field (old translator / Rust extract):
        # combat strips the nominal conditional mult so 4-card stays unbuffed.
        legacy = copy.deepcopy(snap)
        legacy["jokers"][0]["mult_val"] = 20.0
        self.assertAlmostEqual(
            evaluate_hand_subset(legacy, [0, 1, 2, 3])[4], mult4, places=9
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(legacy, [0, 1, 2])[4], mult3, places=9
        )

        pv_view = _player_view_with_joker(
            "j_half", ability_extra={"mult": 20, "size": 3}
        )
        pv_snap, _pv_mask = PlayerViewAdapter().translate(pv_view)
        self.assertEqual(pv_snap["jokers"][0]["mult_val"], 0.0)
        self.assertAlmostEqual(
            evaluate_hand_subset(pv_snap, [0, 1, 2])[4]
            - evaluate_hand_subset(pv_snap, [0, 1, 2, 3])[4],
            20.0,
            places=9,
        )

    def test_mystic_summit_discards_left_condition_all_paths(self) -> None:
        snap0, _ = _balatrobot_snapshot(
            [_joker("j_mystic_summit")],
            round_info={
                "hands_left": 3,
                "discards_left": 0,
                "hands_played": 0,
                "discards_used": 4,
                "reroll_cost": 5,
                "chips": 0,
            },
        )
        snap2, _ = _balatrobot_snapshot(
            [_joker("j_mystic_summit")],
            round_info={
                "hands_left": 3,
                "discards_left": 2,
                "hands_played": 0,
                "discards_used": 2,
                "reroll_cost": 5,
                "chips": 0,
            },
        )
        self.assertEqual(snap0["jokers"][0]["mult_val"], 15.0)
        self.assertEqual(snap2["jokers"][0]["mult_val"], 0.0)

        baseline = copy.deepcopy(snap0)
        baseline["jokers"] = []
        base_mult = evaluate_hand_subset(baseline, [0])[4]
        self.assertAlmostEqual(
            evaluate_hand_subset(snap0, [0])[4] - base_mult, 15.0, places=9
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap2, [0])[4], base_mult, places=9
        )
        # Legacy unconditional mult_val=15 with discards_left=2 must not grant +15.
        legacy = copy.deepcopy(snap2)
        legacy["jokers"][0]["mult_val"] = 15.0
        self.assertAlmostEqual(
            evaluate_hand_subset(legacy, [0])[4], base_mult, places=9
        )
        # Arithmetic reorder classifies inactive Mystic Summit as neutral.
        self.assertEqual(
            evaluate_joker_arithmetic(snap2["jokers"][0], snap2)["category"],
            JOKER_ARITHMETIC_CATEGORY_NEUTRAL,
        )
        self.assertEqual(
            evaluate_joker_arithmetic(snap0["jokers"][0], snap0)["category"],
            "mult",
        )

        pv0, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_mystic_summit",
                ability_extra={"d_remaining": 0, "mult": 15},
                discards_left=0,
            )
        )
        pv2, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_mystic_summit",
                ability_extra={"d_remaining": 0, "mult": 15},
                discards_left=2,
            )
        )
        self.assertEqual(pv0["jokers"][0]["mult_val"], 15.0)
        self.assertEqual(pv2["jokers"][0]["mult_val"], 0.0)
        pv_base = copy.deepcopy(pv0)
        pv_base["jokers"] = []
        pv_base_mult = evaluate_hand_subset(pv_base, [0])[4]
        self.assertAlmostEqual(
            evaluate_hand_subset(pv0, [0])[4] - pv_base_mult, 15.0, places=9
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(pv2, [0])[4], pv_base_mult, places=9
        )

    def _balatrobot_with_ability(
        self,
        key: str,
        extra: Any,
        *,
        deck_count: int = 52,
        discards_left: int = 0,
        hand_ranks: tuple[str, ...] = ("5",),
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        joker = _joker(key)
        joker["ability"] = {"extra": extra}
        hand = [
            _bcard(
                f"H_{rank}",
                sort_id=700 + idx,
                set_name="DEFAULT",
                label="Base Card",
                suit_letter="H",
                rank_letter=rank,
                cost={"sell": 1, "buy": 1},
            )
            for idx, rank in enumerate(hand_ranks)
        ]
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck_cards=_standard_deck_cards(set())[:deck_count],
            jokers=[joker],
            round_info={
                "hands_left": 3,
                "discards_left": discards_left,
                "hands_played": 0,
                "discards_used": 0,
                "reroll_cost": 5,
                "chips": 0,
            },
        )
        return StateTranslator().translate(gs)

    @staticmethod
    def _combat_delta(
        snapshot: dict[str, Any], indices: list[int]
    ) -> tuple[float, float]:
        base = copy.deepcopy(snapshot)
        base["jokers"] = []
        with_j = evaluate_hand_subset(snapshot, indices)
        without = evaluate_hand_subset(base, indices)
        return with_j[3] - without[3], with_j[4] - without[4]

    def test_configured_extras_player_view_blue_half_mystic_odd(self) -> None:
        # Blue Joker configured extra=1, deck_size=40 -> 40 chips (not 2*40).
        pv_blue, _ = PlayerViewAdapter().translate(
            _player_view_with_joker("j_blue_joker", ability_extra=1, deck_size=40)
        )
        self.assertEqual(pv_blue["jokers"][0]["extra"], 1)
        self.assertEqual(pv_blue["jokers"][0]["chips_val"], 40.0)
        self.assertAlmostEqual(evaluate_hand_subset(pv_blue, [0])[3], 50.0, places=9)

        # Mapping-form extra {"chips": 2} is folded once, not twice.
        pv_blue_map, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_blue_joker", ability_extra={"chips": 2}, deck_size=40
            )
        )
        self.assertEqual(pv_blue_map["jokers"][0]["extra"], {"chips": 2})
        self.assertEqual(pv_blue_map["jokers"][0]["chips_val"], 80.0)
        self.assertEqual(
            self._combat_delta(pv_blue_map, [0])[0], 80.0
        )

        # Half Joker configured {mult:30,size:4}: 4-card hand gets +30.
        pv_half, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_half", ability_extra={"mult": 30, "size": 4}
            )
        )
        self.assertEqual(pv_half["jokers"][0]["extra"], {"mult": 30, "size": 4})
        self.assertEqual(pv_half["jokers"][0]["mult_val"], 0.0)
        self.assertAlmostEqual(
            self._combat_delta(pv_half, [0, 1, 2, 3])[1], 30.0, places=9
        )

        # Mystic Summit configured d_remaining=1/mult=20: inactive at discards 0.
        pv_mys0, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_mystic_summit",
                ability_extra={"d_remaining": 1, "mult": 20},
                discards_left=0,
            )
        )
        self.assertEqual(
            pv_mys0["jokers"][0]["extra"], {"d_remaining": 1, "mult": 20}
        )
        self.assertEqual(pv_mys0["jokers"][0]["mult_val"], 0.0)
        self.assertAlmostEqual(self._combat_delta(pv_mys0, [0])[1], 0.0, places=9)
        pv_mys1, _ = PlayerViewAdapter().translate(
            _player_view_with_joker(
                "j_mystic_summit",
                ability_extra={"d_remaining": 1, "mult": 20},
                discards_left=1,
            )
        )
        self.assertEqual(pv_mys1["jokers"][0]["mult_val"], 20.0)
        self.assertAlmostEqual(self._combat_delta(pv_mys1, [0])[1], 20.0, places=9)

        # Odd Todd configured extra=40 scalar and mapping form.
        for extra in (40, {"chips": 40}):
            pv_odd, _ = PlayerViewAdapter().translate(
                _player_view_with_joker(
                    "j_odd_todd",
                    ability_extra=extra,
                    discards_left=0,
                )
            )
            self.assertEqual(pv_odd["jokers"][0]["extra"], extra)
            self.assertEqual(pv_odd["jokers"][0]["chips_val"], 0.0)
            self.assertAlmostEqual(
                self._combat_delta(pv_odd, [0])[0], 40.0, places=9
            )

    def test_configured_extras_balatrobot_blue_half_mystic_odd_and_mapping(self) -> None:
        # Blue scalar extra=1 over 40 deck cards -> 40.
        snap_blue1, _ = self._balatrobot_with_ability(
            "j_blue_joker", 1, deck_count=40
        )
        self.assertEqual(snap_blue1["deck_remaining"], 40)
        self.assertEqual(snap_blue1["jokers"][0]["extra"], 1)
        self.assertEqual(snap_blue1["jokers"][0]["chips_val"], 40.0)
        self.assertAlmostEqual(
            self._combat_delta(snap_blue1, [0])[0], 40.0, places=9
        )

        # Blue mapping extra {"chips": 2} over 52 -> 104 (was 106 double count).
        snap_blue_map, _ = self._balatrobot_with_ability(
            "j_blue_joker", {"chips": 2}, deck_count=52
        )
        self.assertEqual(snap_blue_map["deck_remaining"], 52)
        self.assertEqual(snap_blue_map["jokers"][0]["chips_val"], 104.0)
        self.assertAlmostEqual(
            self._combat_delta(snap_blue_map, [0])[0], 104.0, places=9
        )

        # Half configured {mult:30,size:4} grants +30 on 4-card subset.
        snap_half, _ = self._balatrobot_with_ability(
            "j_half",
            {"mult": 30, "size": 4},
            hand_ranks=("5", "4", "3", "2"),
        )
        self.assertEqual(
            snap_half["jokers"][0]["extra"], {"mult": 30, "size": 4}
        )
        self.assertEqual(snap_half["jokers"][0]["mult_val"], 0.0)
        self.assertAlmostEqual(
            self._combat_delta(snap_half, [0, 1, 2, 3])[1], 30.0, places=9
        )

        # Mystic configured d_remaining=1/mult=20 at discards 0 vs 1.
        snap_mys0, _ = self._balatrobot_with_ability(
            "j_mystic_summit",
            {"d_remaining": 1, "mult": 20},
            discards_left=0,
        )
        self.assertEqual(snap_mys0["jokers"][0]["mult_val"], 0.0)
        self.assertAlmostEqual(self._combat_delta(snap_mys0, [0])[1], 0.0, places=9)
        snap_mys1, _ = self._balatrobot_with_ability(
            "j_mystic_summit",
            {"d_remaining": 1, "mult": 20},
            discards_left=1,
        )
        self.assertEqual(snap_mys1["jokers"][0]["mult_val"], 20.0)
        self.assertAlmostEqual(self._combat_delta(snap_mys1, [0])[1], 20.0, places=9)

        # Odd Todd configured extra=40 scalar and mapping (no flat double count).
        for extra in (40, {"chips": 40}):
            snap_odd, _ = self._balatrobot_with_ability(
                "j_odd_todd", extra
            )
            self.assertEqual(snap_odd["jokers"][0]["extra"], extra)
            self.assertEqual(snap_odd["jokers"][0]["chips_val"], 0.0)
            self.assertAlmostEqual(
                self._combat_delta(snap_odd, [0])[0], 40.0, places=9
            )

        # Arithmetic helpers respect configured extras when canonical values are 0.
        self.assertEqual(
            evaluate_joker_arithmetic(
                {"key": "j_blue_joker", "chips_val": 0.0, "extra": {"chips": 1}},
                {"deck_remaining": 40},
            )["chips"],
            40.0,
        )
        self.assertEqual(
            evaluate_joker_arithmetic(
                {"key": "j_blue_joker", "chips_val": 0.0, "extra": {"chips": 2}},
                {"deck_remaining": 40},
            )["chips"],
            80.0,
        )
        self.assertEqual(
            evaluate_joker_arithmetic(
                {"key": "j_odd_todd", "chips_val": 0.0, "extra": {"chips": 40}},
                {"deck_remaining": 40},
            )["chips"],
            40.0,
        )
        # Default extras remain unchanged.
        self.assertEqual(
            evaluate_joker_arithmetic(
                {"key": "j_blue_joker", "chips_val": 0.0},
                {"deck_remaining": 40},
            )["chips"],
            80.0,
        )
        self.assertEqual(
            evaluate_joker_arithmetic(
                {"key": "j_odd_todd", "chips_val": 0.0},
                {"deck_remaining": 40},
            )["chips"],
            31.0,
        )

    def test_odd_todd_blue_joker_and_certificate_scoring(self) -> None:
        # Odd Todd: +31 Chips per scored odd-rank card (3/5/7/9/Ace), not even.
        snap_odd: dict[str, Any] = {
            "phase": "selecting_hand",
            "hands_left": 3,
            "discards_left": 0,
            "chips": 0,
            "blind_chips": 300,
            "blind": {"key": "bl_small", "disabled": False},
            "poker_hands": [],
            "hand": [
                {"rank": "5", "suit": "Hearts", "base_chips": 5.0},
                {"rank": "4", "suit": "Hearts", "base_chips": 4.0},
            ],
            "jokers": [
                {
                    "key": "j_odd_todd",
                    "chips_val": 0.0,
                    "mult_val": 0.0,
                    "x_mult_val": 1.0,
                    "extra": 31.0,
                }
            ],
        }
        odd_chips = evaluate_hand_subset(snap_odd, [0])[3]
        even_chips = evaluate_hand_subset(snap_odd, [1])[3]
        # High Card fallback base chips (5) + scoring card base chips + Odd Todd.
        self.assertAlmostEqual(odd_chips, 5.0 + 5.0 + 31.0, places=9)
        self.assertAlmostEqual(even_chips, 5.0 + 4.0, places=9)
        snap_odd["jokers"][0].pop("extra")  # public default extra=31
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_odd, [0])[3], 5.0 + 5.0 + 31.0, places=9
        )

        # Blue Joker: +2 Chips per remaining deck card, never double counted.
        snap_blue: dict[str, Any] = {
            "phase": "selecting_hand",
            "hands_left": 3,
            "discards_left": 0,
            "chips": 0,
            "blind_chips": 300,
            "blind": {"key": "bl_small", "disabled": False},
            "poker_hands": [],
            "deck_remaining": 44,
            "hand": [{"rank": "5", "suit": "Hearts", "base_chips": 5.0}],
            "jokers": [
                {
                    "key": "j_blue_joker",
                    "chips_val": 0.0,
                    "mult_val": 0.0,
                    "x_mult_val": 1.0,
                    "extra": 2.0,
                }
            ],
        }
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_blue, [0])[3], 5.0 + 5.0 + 88.0, places=9
        )
        snap_blue["jokers"][0]["chips_val"] = 88.0  # translator-style folded field
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_blue, [0])[3], 5.0 + 5.0 + 88.0, places=9
        )

        snap_b, _ = _balatrobot_snapshot([_joker("j_blue_joker")])
        blue = snap_b["jokers"][0]
        self.assertEqual(blue["chips_val"], 2.0 * float(snap_b["deck_remaining"]))
        self.assertEqual(blue["extra"], 2.0)

        # Certificate: round-start-only effect, neutral in combat arithmetic.
        cert_snap, _ = _balatrobot_snapshot([_joker("j_certificate")])
        cert = cert_snap["jokers"][0]
        self.assertEqual((cert["chips_val"], cert["mult_val"], cert["x_mult_val"]), (0.0, 0.0, 1.0))
        self.assertEqual(
            evaluate_joker_arithmetic(cert, cert_snap)["category"],
            JOKER_ARITHMETIC_CATEGORY_NEUTRAL,
        )
        cert_combat = evaluate_hand_subset(cert_snap, [0])
        no_joker = copy.deepcopy(cert_snap)
        no_joker["jokers"] = []
        self.assertAlmostEqual(
            cert_combat[0], evaluate_hand_subset(no_joker, [0])[0], places=9
        )


class ScoreDriftSemanticsTest(unittest.TestCase):
    def test_record_play_hand_rejects_discard_sellcard_and_unchanged_repeats(self) -> None:
        logger = _RecordingLogger()
        detector = LiveAnomalyDetector(logger, state_source="balatrobot")
        snap = {
            "phase": "selecting_hand",
            "ante": 2,
            "round": 4,
            "chips": 100,
            "hands_left": 3,
            "discards_left": 2,
            "hand": [{"index": 0, "sort_id": 1, "rank": "5", "suit": "Hearts"}],
            "jokers": [],
            "blind": {"slot": "Small", "key": "bl_small", "is_boss": False},
        }
        # Non-PlayHand actions never arm the PlayHand drift comparison.
        self.assertFalse(
            detector.record_play_hand(
                est_score=100,
                action=["Discard", [0]],
                snapshot=snap,
                step=1,
            )
        )
        self.assertFalse(
            detector.record_play_hand(
                est_score=100,
                action=["SellCard", "jokers", 0],
                snapshot=snap,
                step=2,
            )
        )
        self.assertFalse(
            detector.observe_followup_state(
                snapshot=dict(snap, chips=10000), step=3
            )
        )
        # A PlayHand pending is discarded when the next successful action is not PlayHand.
        self.assertTrue(
            detector.record_play_hand(
                est_score=100,
                action=["PlayHand", [0]],
                snapshot=snap,
                step=4,
            )
        )
        detector.observe_action_success(["SellCard", "jokers", 0])
        self.assertFalse(
            detector.observe_followup_state(snapshot=dict(snap, chips=9000), step=5)
        )
        # Unchanged/stale snapshot repeat after PlayHand must not compare chips.
        self.assertTrue(
            detector.record_play_hand(
                est_score=100,
                action=["PlayHand", [0]],
                snapshot=snap,
                step=6,
            )
        )
        self.assertFalse(
            detector.observe_followup_state(snapshot=copy.deepcopy(snap), step=7)
        )
        # Pending cleared by unchanged repeat: later chip jumps cannot warn.
        self.assertFalse(
            detector.observe_followup_state(snapshot=dict(snap, chips=9999), step=8)
        )
        self.assertFalse(
            any(r["code"] == CODE_SIM2LIVE_SCORE_DRIFT for r in logger.records)
        )

    def test_four_card_half_joker_chosen_estimate_no_false_drift(self) -> None:
        cli = _load_cli_module()
        snap, _mask = _balatrobot_snapshot([_joker("j_half")])
        snap["chips"] = 0
        est4 = cli._chosen_play_hand_estimate(
            snap, ["PlayHand", [0, 1, 2, 3]], fallback=336.0
        )
        self.assertAlmostEqual(est4, evaluate_hand_subset(snap, [0, 1, 2, 3])[0], places=9)
        self.assertLess(est4, 100.0)
        # Non-PlayHand keeps fallback (no chosen PlayHand prediction exists).
        self.assertEqual(
            cli._chosen_play_hand_estimate(snap, ["Discard", [0]], fallback=336.0),
            336.0,
        )
        logger = _RecordingLogger()
        detector = LiveAnomalyDetector(logger, state_source="balatrobot")
        self.assertTrue(
            detector.record_play_hand(
                est_score=est4,
                action=["PlayHand", [0, 1, 2, 3]],
                snapshot=snap,
                step=1,
            )
        )
        follow = copy.deepcopy(snap)
        follow["chips"] = float(est4)
        follow["hand"] = snap["hand"][4:]
        follow["hands_left"] = 2
        self.assertFalse(
            detector.observe_followup_state(snapshot=follow, step=2)
        )
        self.assertFalse(
            any(r["code"] == CODE_SIM2LIVE_SCORE_DRIFT for r in logger.records)
        )


class NoBlindOnDeckTransitionTest(unittest.TestCase):
    def test_classifies_select_and_skip_family_only(self) -> None:
        for message in (
            "select: src/lua/endpoints/select.lua:30: select() called with no blind on deck",
            "skip: src/lua/endpoints/skip.lua:31: skip() called with no blind on deck",
            "select() called with no blind on deck",
            "skip() called with no blind on deck",
        ):
            exc = BalatroBotRPCError(-32000, message, {"name": "INTERNAL_ERROR"})
            self.assertEqual(classify_transient_ui_error(exc), "ui_not_ready", message)
            self.assertTrue(is_transient_ui_error(exc), message)
            self.assertTrue(is_blind_transition_error(exc), message)
            self.assertEqual(classify_rpc_error(exc), "ui_not_ready", message)

        # Unrelated permanent errors are not swallowed.
        for exc in (
            BalatroBotRPCError(
                -32000,
                "select() called with no blind on deck",
                {"name": "BAD_REQUEST"},
            ),
            BalatroBotRPCError(
                -32002,
                "select() called with no blind on deck",
                {"name": "INVALID_STATE"},
            ),
            BalatroBotRPCError(
                -32000,
                "server internal config has no blind on deck",
                {"name": "INTERNAL_ERROR"},
            ),
            BalatroBotRPCError(
                -32000,
                "Invalid card index: 9",
                {"name": "INTERNAL_ERROR"},
            ),
        ):
            self.assertIsNone(classify_transient_ui_error(exc), repr(exc))
            self.assertFalse(is_blind_transition_error(exc), repr(exc))

    def test_transient_no_blind_retries_without_deadlock_and_recovers(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        events: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                cli = _load_cli_module()
                blind_gs = _base_gamestate(
                    state="BLIND_SELECT", blinds=_blinds(small_status="SELECT")
                )
                select_calls = {"n": 0}

                def handler(method: str, params: dict[str, Any]) -> Any:
                    if method == "health":
                        return {"status": "ok"}
                    if method == "gamestate":
                        return copy.deepcopy(blind_gs)
                    if method == "select":
                        select_calls["n"] += 1
                        if select_calls["n"] == 1:
                            raise _MockRPCError(
                                -32000,
                                "select: src/lua/endpoints/select.lua:30: "
                                "select() called with no blind on deck",
                                "INTERNAL_ERROR",
                            )
                        return {"ok": True}
                    return {"ok": True}

                class _SelectPolicy:
                    obs_version = "v9_all_deck"
                    used_ema = True

                    def __init__(self, *_a: Any, **_k: Any) -> None:
                        self.last_card_target_info: dict[str, Any] = {}
                        self.last_reroll_guard_info: dict[str, Any] = {}

                    def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                        return ActionDecision(
                            schema_version="1.0.0",
                            mode=OperationMode.FSD,
                            should_execute=True,
                            action=["SelectBlind"],
                            proposals=[],
                            p_win=0.5,
                        )

                server = MockBalatrobotServer(handler)
                self.addCleanup(server.close)
                fake_policy = types.ModuleType("balatro_fsd.strategy.rl_policy")
                fake_policy.TokenTransformerPolicy = _SelectPolicy  # type: ignore[attr-defined]
                stdout = io.StringIO()
                stderr = io.StringIO()
                with (
                    mock.patch.dict(
                        sys.modules,
                        {"balatro_fsd.strategy.rl_policy": fake_policy},
                    ),
                    mock.patch.object(cli.time, "sleep", side_effect=lambda *_a: None),
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    code = cli.run_agent(
                        [
                            "--checkpoint",
                            "unused.pt",
                            "--url",
                            server.url,
                            "--device",
                            "cpu",
                            "--mode",
                            "auto",
                            "--delay-ms",
                            "0",
                            "--timeout-s",
                            "2.0",
                            # blind_transition_error intentionally bypasses tight in-place
                            # ui_retry so the single action_barrier refusal breaker re-polls
                            # gamestate before retrying on the next step (2 steps = refuse + recover).
                            "--max-steps",
                            "2",
                            "--auto-log-rotate",
                        ]
                    )
                self.assertEqual(code, 0, stdout.getvalue() + stderr.getvalue())
                self.assertEqual(select_calls["n"], 2)
                files = sorted(auto_dir.glob("*.jsonl"))
                for path in files:
                    events.extend(_read_jsonl(path))
                self.assertFalse(
                    any(r.get("code") == CODE_ACTION_DEADLOCK for r in events),
                    events,
                )

    def test_persistent_transient_no_blind_no_immediate_deadlock_and_real_deadlock_triggers(
        self,
    ) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                cli = _load_cli_module()
                blind_gs = _base_gamestate(
                    state="BLIND_SELECT", blinds=_blinds(small_status="SELECT")
                )
                select_calls = {"n": 0}

                def persistent_handler(method: str, params: dict[str, Any]) -> Any:
                    if method == "health":
                        return {"status": "ok"}
                    if method == "gamestate":
                        return copy.deepcopy(blind_gs)
                    if method == "select":
                        select_calls["n"] += 1
                        raise _MockRPCError(
                            -32000,
                            "skip: src/lua/endpoints/skip.lua:31: "
                            "skip() called with no blind on deck",
                            "INTERNAL_ERROR",
                        )
                    return {"ok": True}

                class _SelectPolicy:
                    obs_version = "v9_all_deck"
                    used_ema = True

                    def __init__(self, *_a: Any, **_k: Any) -> None:
                        self.last_card_target_info: dict[str, Any] = {}
                        self.last_reroll_guard_info: dict[str, Any] = {}

                    def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                        return ActionDecision(
                            schema_version="1.0.0",
                            mode=OperationMode.FSD,
                            should_execute=True,
                            action=["SelectBlind"],
                            proposals=[],
                            p_win=0.5,
                        )

                server = MockBalatrobotServer(persistent_handler)
                self.addCleanup(server.close)
                fake_policy = types.ModuleType("balatro_fsd.strategy.rl_policy")
                fake_policy.TokenTransformerPolicy = _SelectPolicy  # type: ignore[attr-defined]
                stack = contextlib.ExitStack()
                stack.enter_context(
                    mock.patch.dict(
                        sys.modules,
                        {"balatro_fsd.strategy.rl_policy": fake_policy},
                    )
                )
                stack.enter_context(
                    mock.patch.object(cli.time, "sleep", side_effect=lambda *_a: None)
                )
                stdout = io.StringIO()
                stderr = io.StringIO()
                stack.enter_context(contextlib.redirect_stdout(stdout))
                stack.enter_context(contextlib.redirect_stderr(stderr))
                try:
                    code = cli.run_agent(
                        [
                            "--checkpoint",
                            "unused.pt",
                            "--url",
                            server.url,
                            "--device",
                            "cpu",
                            "--mode",
                            "auto",
                            "--delay-ms",
                            "0",
                            "--timeout-s",
                            "2.0",
                            "--max-steps",
                            "2",
                            "--ui-retry-max-retries",
                            "1",
                            "--auto-log-rotate",
                        ]
                    )
                finally:
                    stack.close()
                self.assertEqual(code, 0, stdout.getvalue() + stderr.getvalue())
                # bounded retries: 2 per step * 2 steps
                self.assertGreaterEqual(select_calls["n"], 2)
                events: list[dict[str, Any]] = []
                for path in sorted(auto_dir.glob("*.jsonl")):
                    events.extend(_read_jsonl(path))
                self.assertFalse(
                    any(r.get("code") == CODE_ACTION_DEADLOCK for r in events),
                    events,
                )

            # Real deadlock (no safe legal action at all) still emits critical.
            with tempfile.TemporaryDirectory() as tmp2:
                auto_dir2 = Path(tmp2) / "live_logs"
                with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir2):
                    cli = _load_cli_module()
                    hand_gs = _base_gamestate(
                        state="SELECTING_HAND",
                        hand=_hand_cards_from_fixture(),
                        blinds=_blinds(small_status="CURRENT"),
                    )

                    def handler(method: str, params: dict[str, Any]) -> Any:
                        if method == "health":
                            return {"status": "ok"}
                        if method == "gamestate":
                            return copy.deepcopy(hand_gs)
                        return {"ok": True}

                    class _PlayPolicy:
                        obs_version = "v9_all_deck"
                        used_ema = True

                        def __init__(self, *_a: Any, **_k: Any) -> None:
                            self.last_card_target_info: dict[str, Any] = {}
                            self.last_reroll_guard_info: dict[str, Any] = {}

                        def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                            return ActionDecision(
                                schema_version="1.0.0",
                                mode=OperationMode.FSD,
                                should_execute=True,
                                action=["PlayHand", [0]],
                                proposals=[],
                                p_win=0.5,
                            )

                    server = MockBalatrobotServer(handler)
                    self.addCleanup(server.close)
                    fake_policy = types.ModuleType("balatro_fsd.strategy.rl_policy")
                    fake_policy.TokenTransformerPolicy = _PlayPolicy  # type: ignore[attr-defined]
                    stack = contextlib.ExitStack()
                    stack.enter_context(
                        mock.patch.dict(
                            sys.modules,
                            {"balatro_fsd.strategy.rl_policy": fake_policy},
                        )
                    )
                    stack.enter_context(
                        mock.patch.object(cli.time, "sleep", side_effect=lambda *_a: None)
                    )
                    stack.enter_context(
                        mock.patch.object(
                            cli,
                            "select_safe_plan",
                            return_value=(None, None, False, "no legal action"),
                        )
                    )
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    stack.enter_context(contextlib.redirect_stdout(stdout))
                    stack.enter_context(contextlib.redirect_stderr(stderr))
                    try:
                        code2 = cli.run_agent(
                            [
                                "--checkpoint",
                                "unused.pt",
                                "--url",
                                server.url,
                                "--device",
                                "cpu",
                                "--mode",
                                "auto",
                                "--delay-ms",
                                "0",
                                "--timeout-s",
                                "2.0",
                                "--max-steps",
                                "1",
                                "--auto-log-rotate",
                            ]
                        )
                    finally:
                        stack.close()
                    self.assertEqual(code2, 0, stdout.getvalue() + stderr.getvalue())
                    events2: list[dict[str, Any]] = []
                    for path in sorted(auto_dir2.glob("*.jsonl")):
                        events2.extend(_read_jsonl(path))
                    self.assertTrue(
                        any(r.get("code") == CODE_ACTION_DEADLOCK for r in events2),
                        events2,
                    )


class WinRoundEvalPreventionTest(_AgentHarness):
    def test_win_round_eval_prevents_cashout_and_ante9_actions(self) -> None:
        cli = _load_cli_module()
        round_eval = _base_gamestate(
            state="ROUND_EVAL",
            hand=[],
            ante_num=8,
            round_num=12,
            blinds=_blinds(
                small_status="DEFEATED",
                big_status="DEFEATED",
                boss_status="DEFEATED",
            ),
        )
        round_eval["won"] = True

        ante9_shop = _base_gamestate(
            state="SHOP",
            ante_num=9,
            round_num=1,
            blinds=_blinds(small_status="DEFEATED"),
        )
        ante9_shop["won"] = True
        handler, ev = _make_handler([round_eval, ante9_shop])

        with (
            mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0),
            tempfile.TemporaryDirectory() as tmp,
        ):
            log_path = Path(tmp) / "win_round_eval.jsonl"
            code, combined, requests = self._run_agent(
                handler,
                max_steps=2,
                extra_args=["--no-auto-restart", "--log-jsonl", str(log_path)],
            )
            self.assertEqual(code, 0, combined)
            methods = [r["method"] for r in requests]
            self.assertNotIn("cash_out", methods, requests)
            self.assertNotIn("play", methods, requests)
            self.assertEqual(ev.get("cash_out", 0), 0)
            self.assertEqual(ev.get("play", 0), 0)
            records = _read_jsonl(log_path)
            outcomes = [r for r in records if r.get("terminal") is True]
            self.assertEqual(len(outcomes), 1, records)
            self.assertEqual(outcomes[0]["outcome"], "win")
            self.assertEqual(outcomes[0]["result"], "WIN")
            self.assertEqual(outcomes[0]["action"], "RUN_WIN")


class TurboPacingBypassTest(unittest.TestCase):
    def _run_shop_agent(
        self,
        *,
        extra_args: list[str],
        max_steps: int = 2,
    ) -> tuple[int, str, list[float], list[str]]:
        cli = _load_cli_module()
        shop_gs = _base_gamestate(
            state="SHOP",
            ante_num=2,
            round_num=1,
            blinds=_blinds(small_status="DEFEATED"),
        )

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(shop_gs)
            return {"ok": True}

        class _ShopPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["NextRound"],
                    proposals=[],
                    p_win=0.5,
                )

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        fake_policy = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy.TokenTransformerPolicy = _ShopPolicy  # type: ignore[attr-defined]
        sleeps: list[float] = []
        stdout = io.StringIO()
        stderr = io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(
            mock.patch.dict(
                sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy}
            )
        )
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(contextlib.redirect_stderr(stderr))
        stack.enter_context(
            mock.patch.object(
                cli.time, "sleep", side_effect=lambda s: sleeps.append(float(s))
            )
        )
        argv = [
            "--checkpoint",
            "unused.pt",
            "--url",
            server.url,
            "--device",
            "cpu",
            "--mode",
            "auto",
            "--delay-ms",
            "400",
            "--timeout-s",
            "2.0",
            "--max-steps",
            str(max_steps),
            "--no-auto-log-rotate",
        ]
        argv.extend(extra_args)
        try:
            code = cli.run_agent(argv)
        finally:
            stack.close()
        methods = [str(r["method"]) for r in server.requests]
        return code, stdout.getvalue() + stderr.getvalue(), sleeps, methods

    def test_turbo_bypasses_fixed_delay_while_normal_keeps_it(self) -> None:
        code_n, out_n, sleeps_n, methods_n = self._run_shop_agent(
            extra_args=["--pacing", "normal"]
        )
        self.assertEqual(code_n, 0, out_n)
        self.assertIn("gamestate", methods_n)
        self.assertTrue(
            any(abs(s - 0.4) < 1e-6 for s in sleeps_n),
            sleeps_n,
        )

        code_t, out_t, sleeps_t, methods_t = self._run_shop_agent(
            extra_args=["--pacing", "turbo"]
        )
        self.assertEqual(code_t, 0, out_t)
        self.assertIn("gamestate", methods_t)
        # Fixed --delay-ms=400 sleep is bypassed in Turbo (no 0.4s sleeps).
        self.assertFalse(
            any(s >= 0.39 for s in sleeps_t),
            sleeps_t,
        )
        self.assertTrue(all(s < 0.2 for s in sleeps_t), sleeps_t)

    def test_exporter_pacing_override_turbo_also_bypasses_fixed_delay(self) -> None:
        code, out, sleeps, methods = self._run_shop_agent(
            extra_args=["--pacing", "normal"],
            max_steps=1,
        )
        self.assertEqual(code, 0, out)
        self.assertTrue(any(abs(s - 0.4) < 1e-6 for s in sleeps), sleeps)
        # Verify helper resolves the exporter override branch without changing CLI.
        cli = _load_cli_module()
        cli_args = cli.build_parser().parse_args(
            ["--checkpoint", "unused.pt", "--pacing", "normal"]
        )
        self.assertEqual(cli._resolve_cli_pacing(cli_args), "normal")
        self.assertEqual(
            cli.resolve_pacing_mode("turbo", "normal", "normal"), "turbo"
        )


if __name__ == "__main__":
    unittest.main()
