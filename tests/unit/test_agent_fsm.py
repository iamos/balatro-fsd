"""CPU unit tests for AgentFSM and authorize_execution."""

from __future__ import annotations

import unittest

from balatro_fsd.live.agent_fsm import (
    ACTION_STALE_S,
    AGENT_FAST_POLL_S,
    CONFIRM_ACCEPTED,
    CONFIRM_ACK_TIMEOUT_S,
    CONFIRM_REJECTED_MODE,
    CONFIRM_REJECTED_STALE,
    MAX_TRANSITION_WAIT_S,
    STALE_TIMEOUT_S,
    AgentFSM,
    AgentFSMState,
    authorize_execution,
    policy_operation_mode,
)
from balatro_fsd.schema import OperationMode


class TestLockedConstantsAndModes(unittest.TestCase):
    def test_locked_timeout_constants(self) -> None:
        self.assertAlmostEqual(AGENT_FAST_POLL_S, 0.04)
        self.assertAlmostEqual(MAX_TRANSITION_WAIT_S, 8.0)
        self.assertAlmostEqual(CONFIRM_ACK_TIMEOUT_S, 1.5)
        self.assertAlmostEqual(ACTION_STALE_S, 2.5)
        self.assertAlmostEqual(STALE_TIMEOUT_S, 10.0)

    def test_authorize_execution_preserves_legacy_autopilot(self) -> None:
        # hint -> OperationMode.ADVISOR, never executes
        hint_auth = authorize_execution(
            "hint", decision_should_execute=True, dwell_ready=True, confirm_accepted=True
        )
        self.assertEqual(hint_auth.operation_mode, OperationMode.ADVISOR)
        self.assertFalse(hint_auth.should_execute)

        # fsd -> OperationMode.FSD + dwell gate
        fsd_wait = authorize_execution(
            "fsd", decision_should_execute=True, dwell_ready=False
        )
        self.assertEqual(fsd_wait.operation_mode, OperationMode.FSD)
        self.assertFalse(fsd_wait.should_execute)

        fsd_go = authorize_execution(
            "fsd", decision_should_execute=True, dwell_ready=True
        )
        self.assertEqual(fsd_go.operation_mode, OperationMode.FSD)
        self.assertTrue(fsd_go.should_execute)

        # autopilot -> OperationMode.FSD + confirm gate (never OperationMode.AUTOPILOT)
        self.assertEqual(policy_operation_mode("autopilot"), OperationMode.FSD)
        ap_wait = authorize_execution(
            "autopilot", decision_should_execute=True, confirm_accepted=False
        )
        self.assertEqual(ap_wait.operation_mode, OperationMode.FSD)
        self.assertFalse(ap_wait.should_execute)

        ap_go = authorize_execution(
            "autopilot", decision_should_execute=True, confirm_accepted=True
        )
        self.assertEqual(ap_go.operation_mode, OperationMode.FSD)
        self.assertTrue(ap_go.should_execute)

        # paused always blocks
        ap_paused = authorize_execution(
            "fsd", decision_should_execute=True, dwell_ready=True, paused=True
        )
        self.assertFalse(ap_paused.should_execute)


class TestAgentFSM(unittest.TestCase):
    def test_single_forward_cache_ignores_ui_fingerprint_only_change(self) -> None:
        fsm = AgentFSM(hud_mode="fsd")
        fsm.on_connected(has_active_run=True, now=1.0)
        self.assertEqual(fsm.state, AgentFSMState.INFERRING)

        self.assertTrue(
            fsm.observe_board(
                "board_1",
                ui_fingerprint="ui_1",
                frame_id=10,
                phase="selecting_hand",
                now=1.1,
            )
        )
        fsm.record_inference("board_1", {"action": ["PlayHand", [0]]}, frame_id=10, now=1.2)
        self.assertEqual(fsm.state, AgentFSMState.DWELL)

        # UI highlight changes ONLY -> cache HIT, no re-inference, stay in DWELL.
        self.assertFalse(
            fsm.observe_board(
                "board_1",
                ui_fingerprint="ui_2",
                frame_id=10,
                phase="selecting_hand",
                now=1.3,
            )
        )
        self.assertEqual(fsm.state, AgentFSMState.DWELL)
        self.assertEqual(fsm.ui_fingerprint, "ui_2")
        self.assertFalse(fsm.needs_inference("board_1"))

        # Board changes -> cache MISS -> INFERRING.
        self.assertTrue(
            fsm.observe_board(
                "board_2",
                ui_fingerprint="ui_2",
                frame_id=11,
                phase="selecting_hand",
                now=1.4,
            )
        )
        self.assertEqual(fsm.state, AgentFSMState.INFERRING)
        self.assertTrue(fsm.needs_inference("board_2"))

    def test_confirm_seq_idempotency_stale_and_mode_rejection(self) -> None:
        fsm = AgentFSM(hud_mode="autopilot")
        fsm.on_connected(has_active_run=True, now=1.0)
        fsm.observe_board("bf_A", frame_id=1, now=1.1)
        fsm.record_inference("bf_A", {"action": ["PlayHand", [0, 1]]}, frame_id=1, now=1.2)
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_CONFIRM)
        self.assertAlmostEqual(fsm.poll_interval_s(0.15), AGENT_FAST_POLL_S)

        # Stale board fingerprint rejected + resyncs to INFERRING.
        ack_stale = fsm.handle_confirm(1, "bf_OLD", now=2.0)
        self.assertIsNotNone(ack_stale)
        assert ack_stale is not None
        self.assertEqual(ack_stale.confirm_ack_result, CONFIRM_REJECTED_STALE)
        self.assertEqual(fsm.state, AgentFSMState.INFERRING)

        # Replayed seq is idempotent no-op.
        self.assertIsNone(fsm.handle_confirm(1, "bf_A", now=2.1))

        # Re-infer on bf_A and accept seq=2.
        fsm.record_inference("bf_A", {"action": ["PlayHand", [0, 1]]}, frame_id=2, now=2.2)
        ack_ok = fsm.handle_confirm(2, "bf_A", now=2.3)
        self.assertIsNotNone(ack_ok)
        assert ack_ok is not None
        self.assertEqual(ack_ok.confirm_ack_result, CONFIRM_ACCEPTED)
        self.assertEqual(fsm.state, AgentFSMState.EXECUTING)
        self.assertTrue(fsm.authorize_execution(decision_should_execute=True).should_execute)

        # Replayed seq=2 is ignored (never double-executes).
        self.assertIsNone(fsm.handle_confirm(2, "bf_A", now=2.4))

        # Switch to hint -> confirm rejected_mode.
        fsm.observe_board("bf_B", frame_id=3, now=2.5)
        fsm.set_hud_mode("hint", now=2.5)
        fsm.record_inference("bf_B", {"action": ["PlayHand", [0]]}, frame_id=3, now=2.6)
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_MANUAL)
        ack_mode = fsm.handle_confirm(3, "bf_B", now=2.7)
        self.assertIsNotNone(ack_mode)
        assert ack_mode is not None
        self.assertEqual(ack_mode.confirm_ack_result, CONFIRM_REJECTED_MODE)
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_MANUAL)
        self.assertFalse(fsm.authorize_execution(decision_should_execute=True).should_execute)

    def test_pimc_refinement_guard(self) -> None:
        fsm = AgentFSM(hud_mode="fsd")
        fsm.on_connected(has_active_run=True, now=1.0)
        fsm.observe_board("bf_1", now=1.0)
        fsm.record_inference("bf_1", "baseline", now=1.1)
        self.assertEqual(fsm.state, AgentFSMState.DWELL)

        # Reject wrong board, not improved, or illegal.
        self.assertFalse(fsm.apply_pimc_refinement("bf_2", "better", improved=True, legal=True))
        self.assertFalse(fsm.apply_pimc_refinement("bf_1", "worse", improved=False, legal=True))
        self.assertFalse(fsm.apply_pimc_refinement("bf_1", "bad", improved=True, legal=False))

        # Accept valid refinement during DWELL.
        self.assertTrue(
            fsm.apply_pimc_refinement("bf_1", "refined", improved=True, legal=True, score=0.9)
        )
        assert fsm.cached_decision is not None
        self.assertEqual(fsm.cached_decision.decision, "refined")
        self.assertTrue(fsm.cached_decision.pimc_refined)

        # Reject once EXECUTING begins.
        fsm.mark_executing()
        self.assertFalse(fsm.apply_pimc_refinement("bf_1", "late", improved=True, legal=True))

    def test_global_escapes_and_transition_timeout(self) -> None:
        for start_mode in ("fsd", "autopilot", "hint"):
            fsm = AgentFSM(hud_mode=start_mode)
            fsm.on_connected(has_active_run=True, now=1.0)
            fsm.observe_board("bf_1", now=1.0)
            fsm.record_inference("bf_1", "d", now=1.1)

            # F8 pause from any active state.
            self.assertEqual(fsm.on_pause(True), AgentFSMState.PAUSED)
            fsm.on_pause(False, has_active_run=True)

            # MENU / GAME_OVER / SPLASH -> WAITING_FOR_RUN.
            self.assertEqual(fsm.on_non_run_state("MENU"), AgentFSMState.WAITING_FOR_RUN)
            self.assertIsNone(fsm.cached_decision)

            # Watchdog 10s -> DISCONNECTED.
            fsm.on_connected(has_active_run=True, now=10.0)
            self.assertEqual(fsm.check_watchdog(now=19.9), None)
            self.assertEqual(fsm.check_watchdog(now=20.0), AgentFSMState.DISCONNECTED)

        # TRANSITIONING timeout -> INFERRING (connected) or DISCONNECTED (disconnected).
        fsm = AgentFSM(hud_mode="fsd")
        fsm.enter_transition(now=100.0)
        self.assertIsNone(fsm.check_transition_timeout(now=107.9, connected=True))
        self.assertEqual(
            fsm.check_transition_timeout(now=108.0, connected=True),
            AgentFSMState.INFERRING,
        )

        fsm.enter_transition(now=200.0)
        self.assertEqual(
            fsm.check_transition_timeout(now=208.0, connected=False),
            AgentFSMState.DISCONNECTED,
        )


if __name__ == "__main__":
    unittest.main()
