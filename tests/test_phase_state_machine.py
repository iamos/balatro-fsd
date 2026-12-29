"""CPU-only tests for the canonical live-session phase state machine."""

from __future__ import annotations

import unittest
from typing import Any

from balatro_fsd.bridge import balatrobot_adapter, phase_state_machine
from balatro_fsd.bridge.phase_state_machine import (
    ACTIVE_RUN_PHASES,
    ALLOWED_PHASE_TRANSITIONS,
    LEGACY_PHASE_ALIASES,
    PHASE_ALIASES,
    InFlightStatus,
    InFlightTransition,
    SessionPhase,
    is_transient_phase_mismatch,
    normalize_session_phase,
    validate_phase_transition,
    validate_snapshot_transition,
)
from balatro_fsd.live import overlap_scheduler
from balatro_fsd.schema import PhaseKind


class SessionPhaseEnumTest(unittest.TestCase):
    def test_run_phase_values_match_schema_phase_kind(self) -> None:
        phase_kind_values = {member.value for member in PhaseKind}
        session_values = {member.value for member in SessionPhase}
        self.assertTrue(phase_kind_values.issubset(session_values))
        self.assertEqual(session_values - phase_kind_values, {"splash", "menu"})
        for member in PhaseKind:
            self.assertIs(SessionPhase(member.value), getattr(SessionPhase, member.name))

    def test_reexports_are_shared_objects(self) -> None:
        self.assertIs(balatrobot_adapter.PHASE_ALIASES, PHASE_ALIASES)
        self.assertIs(balatrobot_adapter.ACTIVE_RUN_PHASES, ACTIVE_RUN_PHASES)
        self.assertIs(
            balatrobot_adapter.TERMINAL_RAW_STATES,
            phase_state_machine.TERMINAL_RAW_STATES,
        )
        self.assertIs(
            balatrobot_adapter.NON_TERMINAL_RAW_STATES,
            phase_state_machine.NON_TERMINAL_RAW_STATES,
        )
        self.assertIs(overlap_scheduler._PHASE_ALIASES, LEGACY_PHASE_ALIASES)

    def test_adapter_active_state_and_translator_strictness_preserved(self) -> None:
        for raw in (
            "BLIND_SELECT",
            "SELECTING_HAND",
            "ROUND_EVAL",
            "SHOP",
            "SMODS_BOOSTER_OPENED",
            "blind_select",
            "pack",
        ):
            self.assertTrue(balatrobot_adapter.is_active_run_raw_state(raw), raw)
        for raw in ("MENU", "SPLASH", "GAME_OVER", "GAME_WON", "UNKNOWN", ""):
            self.assertFalse(balatrobot_adapter.is_active_run_raw_state(raw), raw)
        translator = balatrobot_adapter.StateTranslator()
        for raw in ("MENU", "SPLASH", "UNKNOWN"):
            with self.assertRaises(balatrobot_adapter.StateTranslationError):
                translator.translate({"state": raw})

    def test_overlap_extract_phase_keeps_legacy_cashout_label(self) -> None:
        self.assertEqual(
            overlap_scheduler._extract_phase({"phase": "CASHOUT"}),
            "cash_out",
        )
        self.assertEqual(
            overlap_scheduler._extract_phase({"phase": "SMODS_BOOSTER_OPENED"}),
            "pack_opening",
        )
        self.assertEqual(
            overlap_scheduler._extract_phase({"phase": "unknown_phase"}),
            "unknown_phase",
        )


class NormalizeSessionPhaseTest(unittest.TestCase):
    def test_active_aliases_and_case_whitespace(self) -> None:
        cases: dict[Any, SessionPhase | None] = {
            "BLIND_SELECT": SessionPhase.BLIND_SELECT,
            " blind_select ": SessionPhase.BLIND_SELECT,
            "Selecting-Hand": SessionPhase.SELECTING_HAND,
            "selecting hand": SessionPhase.SELECTING_HAND,
            "ROUND_EVAL": SessionPhase.ROUND_EVAL,
            "shop": SessionPhase.SHOP,
            "PACK_OPENING": SessionPhase.PACK_OPENING,
            "SMODS_BOOSTER_OPENED": SessionPhase.PACK_OPENING,
            "BOOSTER_OPENED": SessionPhase.PACK_OPENING,
            "TAROT_PACK": SessionPhase.PACK_OPENING,
            "PLANET_PACK": SessionPhase.PACK_OPENING,
            "SPECTRAL_PACK": SessionPhase.PACK_OPENING,
            "STANDARD_PACK": SessionPhase.PACK_OPENING,
            "BUFFOON_PACK": SessionPhase.PACK_OPENING,
            "pack": SessionPhase.PACK_OPENING,
            "GAME_OVER": SessionPhase.GAME_OVER,
            "GAME_WON": SessionPhase.GAME_OVER,
            "game_won": SessionPhase.GAME_OVER,
            "MENU": SessionPhase.MENU,
            "menu": SessionPhase.MENU,
            "SPLASH": SessionPhase.SPLASH,
            "splash": SessionPhase.SPLASH,
            "cashout": SessionPhase.ROUND_EVAL,
            "cashout_screen": SessionPhase.ROUND_EVAL,
            SessionPhase.SHOP: SessionPhase.SHOP,
        }
        for raw, expected in cases.items():
            self.assertIs(normalize_session_phase(raw), expected, repr(raw))

    def test_unknown_empty_and_non_string_return_none(self) -> None:
        for raw in (
            None,
            "",
            "   ",
            "UNKNOWN",
            "unknown",
            "not_a_phase",
            123,
            True,
            object(),
        ):
            self.assertIsNone(normalize_session_phase(raw), repr(raw))


def _valid_context(prev: SessionPhase, nxt: SessionPhase) -> dict[str, Any]:
    if prev is SessionPhase.SPLASH:
        return {}
    if prev is SessionPhase.MENU:
        return {"ante": 1, "round": 0}
    if prev is SessionPhase.GAME_OVER:
        return {}
    if prev is SessionPhase.BLIND_SELECT and nxt is SessionPhase.SELECTING_HAND:
        return {
            "prev_ante": 1,
            "prev_round": 0,
            "ante": 1,
            "round": 1,
            "hand": [{"key": "c_2_hearts"}],
        }
    if prev is SessionPhase.BLIND_SELECT and nxt is SessionPhase.PACK_OPENING:
        return {
            "prev_ante": 1,
            "prev_round": 0,
            "ante": 1,
            "round": 0,
            "return_phase": SessionPhase.BLIND_SELECT,
        }
    if prev is SessionPhase.SHOP and nxt is SessionPhase.PACK_OPENING:
        return {
            "prev_ante": 1,
            "prev_round": 2,
            "ante": 1,
            "round": 2,
            "return_phase": SessionPhase.SHOP,
        }
    if prev is SessionPhase.SHOP and nxt is SessionPhase.BLIND_SELECT:
        return {"prev_ante": 1, "prev_round": 2, "ante": 1, "round": 2}
    return {"prev_ante": 1, "prev_round": 2, "ante": 1, "round": 2}


class PhaseTransitionValidationTest(unittest.TestCase):
    def test_transition_table_explicit_edges(self) -> None:
        expected_edges = {
            (SessionPhase.SPLASH, SessionPhase.MENU),
            (SessionPhase.MENU, SessionPhase.BLIND_SELECT),
            (SessionPhase.BLIND_SELECT, SessionPhase.SELECTING_HAND),
            (SessionPhase.BLIND_SELECT, SessionPhase.BLIND_SELECT),
            (SessionPhase.BLIND_SELECT, SessionPhase.PACK_OPENING),
            (SessionPhase.SELECTING_HAND, SessionPhase.SELECTING_HAND),
            (SessionPhase.SELECTING_HAND, SessionPhase.ROUND_EVAL),
            (SessionPhase.SELECTING_HAND, SessionPhase.GAME_OVER),
            (SessionPhase.ROUND_EVAL, SessionPhase.SHOP),
            (SessionPhase.SHOP, SessionPhase.SHOP),
            (SessionPhase.SHOP, SessionPhase.PACK_OPENING),
            (SessionPhase.SHOP, SessionPhase.BLIND_SELECT),
            (SessionPhase.PACK_OPENING, SessionPhase.PACK_OPENING),
            (SessionPhase.PACK_OPENING, SessionPhase.SHOP),
            (SessionPhase.PACK_OPENING, SessionPhase.BLIND_SELECT),
            (SessionPhase.GAME_OVER, SessionPhase.MENU),
        }
        actual_edges = {
            (src, dst)
            for src, destinations in ALLOWED_PHASE_TRANSITIONS.items()
            for dst in destinations
        }
        self.assertEqual(actual_edges, expected_edges)

    def test_full_transition_matrix(self) -> None:
        for prev in SessionPhase:
            for nxt in SessionPhase:
                allowed = nxt in ALLOWED_PHASE_TRANSITIONS.get(prev, frozenset())
                context = _valid_context(prev, nxt)
                with self.subTest(prev=prev.value, nxt=nxt.value):
                    self.assertIs(
                        validate_phase_transition(prev, nxt, **context),
                        allowed,
                    )

    def test_none_and_unknown_phases_safely_reject(self) -> None:
        for prev, nxt in (
            (None, SessionPhase.MENU),
            (SessionPhase.SPLASH, None),
            ("UNKNOWN", "SHOP"),
            (123, SessionPhase.SHOP),
            ("", "blind_select"),
        ):
            self.assertFalse(validate_phase_transition(prev, nxt))
            self.assertFalse(validate_phase_transition(prev, nxt, return_phase="bogus"))

    def test_regressive_and_illegal_edges_reject(self) -> None:
        same = {"prev_ante": 1, "prev_round": 1, "ante": 1, "round": 1}
        for prev, nxt in (
            (SessionPhase.SELECTING_HAND, SessionPhase.BLIND_SELECT),
            (SessionPhase.SHOP, SessionPhase.ROUND_EVAL),
            (SessionPhase.ROUND_EVAL, SessionPhase.SELECTING_HAND),
            (SessionPhase.PACK_OPENING, SessionPhase.SELECTING_HAND),
            (SessionPhase.BLIND_SELECT, SessionPhase.SHOP),
            (SessionPhase.GAME_OVER, SessionPhase.BLIND_SELECT),
            (SessionPhase.MENU, SessionPhase.SHOP),
        ):
            self.assertFalse(
                validate_phase_transition(prev, nxt, **same),
                f"{prev}->{nxt}",
            )

    def test_menu_to_blind_select_requires_initial_position(self) -> None:
        self.assertTrue(validate_phase_transition(SessionPhase.MENU, "BLIND_SELECT"))
        self.assertTrue(
            validate_phase_transition("MENU", "BLIND_SELECT", ante=1, round=0)
        )
        self.assertFalse(
            validate_phase_transition("MENU", "BLIND_SELECT", ante=2, round=0)
        )
        self.assertFalse(
            validate_phase_transition("MENU", "BLIND_SELECT", ante=1, round=1)
        )

    def test_blind_select_to_selecting_hand_round_or_hand_rule(self) -> None:
        base = {
            "prev_ante": 1,
            "prev_round": 0,
            "ante": 1,
            "round": 1,
            "hand": [],
        }
        # Round advances by one even with empty hand.
        self.assertTrue(
            validate_phase_transition(SessionPhase.BLIND_SELECT, "SELECTING_HAND", **base)
        )
        # Same round but hand has been dealt.
        no_advance_with_hand = {**base, "round": 0, "hand": [{"key": "c_2_hearts"}]}
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT, "SELECTING_HAND", **no_advance_with_hand
            )
        )
        # Same round and explicitly empty hand rejects.
        no_advance_empty = {**base, "round": 0, "hand": []}
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT, "SELECTING_HAND", **no_advance_empty
            )
        )
        # Base call form without context stays structurally compatible.
        self.assertTrue(
            validate_phase_transition(SessionPhase.BLIND_SELECT, "SELECTING_HAND")
        )

    def test_same_position_edges_reject_position_changes(self) -> None:
        for prev, nxt in (
            (SessionPhase.SELECTING_HAND, SessionPhase.SELECTING_HAND),
            (SessionPhase.SELECTING_HAND, SessionPhase.ROUND_EVAL),
            (SessionPhase.SELECTING_HAND, SessionPhase.GAME_OVER),
            (SessionPhase.ROUND_EVAL, SessionPhase.SHOP),
            (SessionPhase.SHOP, SessionPhase.SHOP),
            (SessionPhase.BLIND_SELECT, SessionPhase.BLIND_SELECT),
            (SessionPhase.PACK_OPENING, SessionPhase.PACK_OPENING),
            (SessionPhase.PACK_OPENING, SessionPhase.SHOP),
            (SessionPhase.PACK_OPENING, SessionPhase.BLIND_SELECT),
        ):
            self.assertTrue(
                validate_phase_transition(
                    prev,
                    nxt,
                    prev_ante=1,
                    prev_round=3,
                    ante=1,
                    round=3,
                )
            )
            self.assertFalse(
                validate_phase_transition(
                    prev,
                    nxt,
                    prev_ante=1,
                    prev_round=3,
                    ante=1,
                    round=4,
                ),
                f"{prev}->{nxt} round changed",
            )
            self.assertFalse(
                validate_phase_transition(
                    prev,
                    nxt,
                    prev_ante=1,
                    prev_round=3,
                    ante=2,
                    round=3,
                ),
                f"{prev}->{nxt} ante changed",
            )

    def test_pack_return_phase_constraints(self) -> None:
        blind_ctx = {
            "prev_ante": 1,
            "prev_round": 0,
            "ante": 1,
            "round": 0,
        }
        # Required on entry.
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT, SessionPhase.PACK_OPENING, **blind_ctx
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT,
                SessionPhase.PACK_OPENING,
                return_phase=SessionPhase.SHOP,
                **blind_ctx,
            )
        )
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT,
                SessionPhase.PACK_OPENING,
                return_phase="BLIND_SELECT",
                **blind_ctx,
            )
        )
        shop_ctx = {
            "prev_ante": 2,
            "prev_round": 4,
            "ante": 2,
            "round": 4,
        }
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP, SessionPhase.PACK_OPENING, **shop_ctx
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.PACK_OPENING,
                return_phase=SessionPhase.BLIND_SELECT,
                **shop_ctx,
            )
        )
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.PACK_OPENING,
                return_phase="shop",
                **shop_ctx,
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.BLIND_SELECT,
                SessionPhase.PACK_OPENING,
                return_phase="UNKNOWN",
                **blind_ctx,
            )
        )
        # Exit consistency when return_phase is supplied.
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.PACK_OPENING,
                SessionPhase.SHOP,
                return_phase=SessionPhase.SHOP,
                **shop_ctx,
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.PACK_OPENING,
                SessionPhase.SHOP,
                return_phase=SessionPhase.BLIND_SELECT,
                **shop_ctx,
            )
        )
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.PACK_OPENING,
                SessionPhase.BLIND_SELECT,
                return_phase=SessionPhase.BLIND_SELECT,
                **blind_ctx,
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.PACK_OPENING,
                SessionPhase.PACK_OPENING,
                return_phase=SessionPhase.SPLASH,
                **shop_ctx,
            )
        )
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.PACK_OPENING,
                SessionPhase.PACK_OPENING,
                return_phase=SessionPhase.SHOP,
                **shop_ctx,
            )
        )

    def test_shop_to_blind_select_same_ante_or_boss_ante_plus_one(self) -> None:
        # Same ante and same round (small/big blind advancement).
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=1,
                prev_round=2,
                ante=1,
                round=2,
            )
        )
        # Boss: ante + 1, same round.
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=1,
                prev_round=3,
                ante=2,
                round=3,
            )
        )
        # Round must stay the same.
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=1,
                prev_round=2,
                ante=1,
                round=3,
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=1,
                prev_round=3,
                ante=2,
                round=4,
            )
        )
        # Ante may only stay the same or advance by exactly one.
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=1,
                prev_round=2,
                ante=3,
                round=2,
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.SHOP,
                SessionPhase.BLIND_SELECT,
                prev_ante=2,
                prev_round=2,
                ante=1,
                round=2,
            )
        )

    def test_terminal_and_non_run_edges(self) -> None:
        self.assertTrue(validate_phase_transition(SessionPhase.SPLASH, SessionPhase.MENU))
        self.assertTrue(validate_phase_transition(SessionPhase.GAME_OVER, SessionPhase.MENU))
        self.assertFalse(validate_phase_transition(SessionPhase.GAME_OVER, SessionPhase.SHOP))
        self.assertFalse(validate_phase_transition(SessionPhase.MENU, SessionPhase.MENU))
        self.assertFalse(validate_phase_transition(SessionPhase.SPLASH, SessionPhase.SPLASH))

    def test_validate_snapshot_transition(self) -> None:
        blind = {"phase": "blind_select", "ante": 1, "round": 0, "hand": []}
        selecting = {
            "phase": "selecting_hand",
            "ante": 1,
            "round": 1,
            "hand": [{"key": "c_2_hearts"}],
        }
        self.assertTrue(validate_snapshot_transition(blind, selecting))
        self.assertTrue(
            validate_snapshot_transition(
                {"phase": "SMODS_BOOSTER_OPENED", "ante": 1, "round": 1},
                {"phase": "shop", "ante": 1, "round": 1},
            )
        )
        self.assertFalse(
            validate_snapshot_transition(
                {"phase": "selecting_hand", "ante": 1, "round": 1},
                {"phase": "blind_select", "ante": 1, "round": 1},
            )
        )
        self.assertFalse(validate_snapshot_transition(None, selecting))


class TransientPhaseMismatchTest(unittest.TestCase):
    def test_blind_select_with_dealt_hand(self) -> None:
        self.assertIs(
            is_transient_phase_mismatch(
                "BLIND_SELECT", {"hand": [{"key": "c_2_hearts"}]}
            ),
            True,
        )
        self.assertIs(is_transient_phase_mismatch("blind_select", {"hand": []}), False)
        self.assertIs(is_transient_phase_mismatch("blind_select", {}), False)

    def test_selecting_hand_with_empty_hand_or_no_hands_left(self) -> None:
        self.assertIs(is_transient_phase_mismatch("selecting_hand", {"hand": []}), True)
        self.assertIs(
            is_transient_phase_mismatch(
                "selecting_hand",
                {"hand": [{"key": "c_2_hearts"}], "hands_left": 4},
            ),
            False,
        )
        self.assertIs(
            is_transient_phase_mismatch(
                "selecting_hand",
                {"hand": [{"key": "c_2_hearts"}], "hands_left": 0},
            ),
            True,
        )
        # PlayerView-style nested hands_left.
        self.assertIs(
            is_transient_phase_mismatch(
                "selecting_hand",
                {
                    "hand": [{"key": "c_2_hearts"}],
                    "current_round": {"hands_left": 0},
                },
            ),
            True,
        )

    def test_round_eval_shop_pack_and_game_over_mismatches(self) -> None:
        self.assertIs(
            is_transient_phase_mismatch("round_eval", {"hand": [{"key": "x"}]}),
            True,
        )
        self.assertIs(is_transient_phase_mismatch("round_eval", {"hand": []}), False)
        self.assertIs(
            is_transient_phase_mismatch("shop", {"pack_cards": [{"key": "p"}]}),
            True,
        )
        self.assertIs(is_transient_phase_mismatch("shop", {"pack_cards": []}), False)
        self.assertIs(
            is_transient_phase_mismatch("pack_opening", {"pack_cards": []}),
            True,
        )
        self.assertIs(
            is_transient_phase_mismatch("pack_opening", {"pack_cards": [{"key": "p"}]}),
            False,
        )
        self.assertIs(is_transient_phase_mismatch("pack_opening", {}), False)
        self.assertIs(
            is_transient_phase_mismatch("game_over", {"hands_left": 1}),
            True,
        )
        self.assertIs(is_transient_phase_mismatch("game_over", {"hands_left": 0}), False)
        self.assertIs(
            is_transient_phase_mismatch(
                "game_over", {"current_round": {"hands_left": 2}}
            ),
            True,
        )

    def test_unknown_phase_or_invalid_snapshot_is_false(self) -> None:
        for phase, snapshot in (
            (None, {"hand": [{"key": "x"}]}),
            ("UNKNOWN", {"hand": [{"key": "x"}]}),
            ("blind_select", None),
            ("blind_select", "not-a-mapping"),
            ("splash", {"hand": [{"key": "x"}]}),
            ("menu", {"hand": [{"key": "x"}]}),
        ):
            result = is_transient_phase_mismatch(phase, snapshot)  # type: ignore[arg-type]
            self.assertIs(result, False, repr(phase))


class _FakeClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


class InFlightTransitionTest(unittest.TestCase):
    def test_begin_matched_flow_and_normalization(self) -> None:
        clock = _FakeClock()
        tracker = InFlightTransition(clock=clock)
        self.assertFalse(tracker.active)
        tracker.begin(
            "PlayHand",
            "SELECTING_HAND",
            ["ROUND_EVAL", "selecting_hand", "GAME_OVER"],
            ttl_s=5.0,
        )
        self.assertTrue(tracker.active)
        self.assertEqual(tracker.action_name, "PlayHand")
        self.assertIs(tracker.from_phase, SessionPhase.SELECTING_HAND)
        self.assertEqual(
            tracker.expected_phases,
            frozenset(
                {
                    SessionPhase.ROUND_EVAL,
                    SessionPhase.SELECTING_HAND,
                    SessionPhase.GAME_OVER,
                }
            ),
        )
        self.assertEqual(tracker.started_at, 0.0)
        self.assertEqual(tracker.expires_at, 5.0)
        # Unrelated phase keeps waiting.
        self.assertIs(
            tracker.observe("SHOP", {"hand": []}, 1.0),
            InFlightStatus.WAITING,
        )
        # Expected phase with valid snapshot matches and clears.
        self.assertIs(
            tracker.observe("ROUND_EVAL", {"hand": []}, 2.0),
            InFlightStatus.MATCHED,
        )
        self.assertFalse(tracker.active)
        self.assertIs(tracker.observe("ROUND_EVAL", {"hand": []}, 3.0), InFlightStatus.MATCHED)

    def test_transient_mismatch_keeps_waiting_until_valid_frame(self) -> None:
        tracker = InFlightTransition(clock=_FakeClock())
        tracker.begin("PlayHand", SessionPhase.SELECTING_HAND, ["ROUND_EVAL"], ttl_s=5.0)
        # phase says round_eval but cards are still present -> transient mismatch.
        self.assertIs(
            tracker.observe("ROUND_EVAL", {"hand": [{"key": "c_2_hearts"}]}, 1.0),
            InFlightStatus.WAITING,
        )
        self.assertTrue(tracker.active)
        self.assertIs(tracker.observe("ROUND_EVAL", {"hand": []}, 2.0), InFlightStatus.MATCHED)
        self.assertFalse(tracker.active)

    def test_ttl_expiry_always_times_out_even_on_matching_phase(self) -> None:
        clock = _FakeClock()
        tracker = InFlightTransition(clock=clock)
        tracker.begin("PlayHand", SessionPhase.SELECTING_HAND, ["ROUND_EVAL"], ttl_s=5.0)
        clock.value = 4.999
        self.assertIs(
            tracker.observe("SHOP", {"hand": []}),
            InFlightStatus.WAITING,
        )
        clock.value = 5.0
        self.assertIs(
            tracker.observe("ROUND_EVAL", {"hand": []}),
            InFlightStatus.TIMED_OUT,
        )
        self.assertFalse(tracker.active)
        self.assertIs(
            tracker.observe("ROUND_EVAL", {"hand": []}),
            InFlightStatus.MATCHED,
        )

    def test_stale_phase_times_out(self) -> None:
        clock = _FakeClock(10.0)
        tracker = InFlightTransition(clock=clock)
        tracker.begin("SelectBlind", SessionPhase.BLIND_SELECT, ["SELECTING_HAND"], ttl_s=2.0)
        self.assertIs(tracker.observe("BLIND_SELECT", {}, 11.0), InFlightStatus.WAITING)
        self.assertIs(tracker.observe("UNKNOWN", {}, 11.5), InFlightStatus.WAITING)
        self.assertIs(
            tracker.observe("BLIND_SELECT", {}, 12.0),
            InFlightStatus.TIMED_OUT,
        )
        self.assertFalse(tracker.active)

    def test_explicit_now_overrides_clock(self) -> None:
        tracker = InFlightTransition(clock=_FakeClock(1000.0))
        tracker.begin(
            "Buy",
            SessionPhase.SHOP,
            [SessionPhase.PACK_OPENING],
            ttl_s=5.0,
            now=10.0,
        )
        self.assertIs(tracker.observe("SHOP", {}, now=12.0), InFlightStatus.WAITING)
        self.assertIs(
            tracker.observe("PACK_OPENING", {}, now=15.0),
            InFlightStatus.TIMED_OUT,
        )

    def test_multiple_begin_guard_and_clear_cancel(self) -> None:
        clock = _FakeClock()
        tracker = InFlightTransition(clock=clock)
        tracker.begin("A", SessionPhase.SHOP, ["SHOP"], ttl_s=5.0)
        with self.assertRaises(RuntimeError):
            tracker.begin("B", SessionPhase.SHOP, ["SHOP"], ttl_s=5.0)
        self.assertEqual(tracker.action_name, "A")
        self.assertTrue(tracker.clear())
        self.assertFalse(tracker.clear())
        self.assertFalse(tracker.active)
        tracker.begin("B", SessionPhase.SHOP, ["SHOP"], ttl_s=1.0)
        self.assertTrue(tracker.cancel())
        self.assertFalse(tracker.active)
        # Expired transition is discarded automatically by the next begin.
        clock.value = 10.0
        tracker.begin("C", SessionPhase.SHOP, ["SHOP"], ttl_s=1.0)
        self.assertEqual(tracker.action_name, "C")
        with self.assertRaises(RuntimeError):
            tracker.begin("D", SessionPhase.SHOP, ["SHOP"], ttl_s=1.0, now=10.5)
        tracker.begin("E", SessionPhase.SHOP, ["SHOP"], ttl_s=1.0, now=11.0)
        self.assertEqual(tracker.action_name, "E")

    def test_single_expected_phase_and_validation(self) -> None:
        tracker = InFlightTransition(clock=_FakeClock())
        tracker.begin("Skip", SessionPhase.BLIND_SELECT, "BLIND_SELECT", ttl_s=5.0)
        self.assertEqual(tracker.expected_phases, frozenset({SessionPhase.BLIND_SELECT}))
        tracker.clear()
        with self.assertRaises(ValueError):
            tracker.begin("", SessionPhase.SHOP, ["SHOP"])
        with self.assertRaises(ValueError):
            tracker.begin("X", "UNKNOWN", ["SHOP"])
        with self.assertRaises(ValueError):
            tracker.begin("X", SessionPhase.SHOP, [])
        with self.assertRaises(ValueError):
            tracker.begin("X", SessionPhase.SHOP, ["UNKNOWN"])
        for bad_ttl in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                tracker.begin("X", SessionPhase.SHOP, ["SHOP"], ttl_s=bad_ttl)


if __name__ == "__main__":
    unittest.main()
