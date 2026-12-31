"""Deadlock-free Python Agent FSM and execution authority gate.

Implements the Python half of the locked contract in
``docs/HUD_PROCESS_FSM_DESIGN.md`` §7:

* Explicit :class:`AgentFSMState` enum covering all 9 lifecycle states.
* Locked timeout constants (``AGENT_FAST_POLL_S``, ``MAX_TRANSITION_WAIT_S``,
  ``CONFIRM_ACK_TIMEOUT_S``, ``ACTION_STALE_S``, ``STALE_TIMEOUT_S``).
* Direct global escapes to ``WAITING_FOR_RUN``, ``PAUSED``, and ``DISCONNECTED``.
* Single-forward ``board_fingerprint`` cache (``ui_fingerprint``-only changes
  never invalidate the cache or trigger re-inference).
* Idempotent ``confirm_seq`` handling with ``confirm_board_fp`` verification.
* Async Overlap PIMC refinement guard during ``DWELL`` / ``AWAIT_CONFIRM``.
* :func:`authorize_execution` mapping the HUD 3-mode
  (``fsd | autopilot | hint``) without modifying legacy
  :attr:`OperationMode.AUTOPILOT`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from balatro_fsd.schema import OperationMode

# Locked timeout constants (docs/HUD_PROCESS_FSM_DESIGN.md §7.3)
AGENT_FAST_POLL_S = 0.04
MAX_TRANSITION_WAIT_S = 8.0
CONFIRM_ACK_TIMEOUT_S = 1.5
ACTION_STALE_S = 2.5
STALE_TIMEOUT_S = 10.0

HUD_MODE_FSD = "fsd"
HUD_MODE_AUTOPILOT = "autopilot"
HUD_MODE_HINT = "hint"
HUD_MODES: tuple[str, ...] = (HUD_MODE_FSD, HUD_MODE_AUTOPILOT, HUD_MODE_HINT)
_HUD_MODE_ALIASES: dict[str, str] = {
    "advisor": HUD_MODE_HINT,
    "auto-pilot": HUD_MODE_AUTOPILOT,
    "auto_pilot": HUD_MODE_AUTOPILOT,
}

NON_RUN_RAW_STATES: frozenset[str] = frozenset({"MENU", "GAME_OVER", "SPLASH", "GAME_WON"})

CONFIRM_ACCEPTED = "accepted"
CONFIRM_REJECTED_STALE = "rejected_stale"
CONFIRM_REJECTED_MODE = "rejected_mode"


class AgentFSMState(StrEnum):
    """Explicit state machine nodes for the live Python agent."""

    DISCONNECTED = "DISCONNECTED"
    WAITING_FOR_RUN = "WAITING_FOR_RUN"
    TRANSITIONING = "TRANSITIONING"
    PAUSED = "PAUSED"
    INFERRING = "INFERRING"
    DWELL = "DWELL"
    AWAIT_CONFIRM = "AWAIT_CONFIRM"
    AWAIT_MANUAL = "AWAIT_MANUAL"
    EXECUTING = "EXECUTING"


def normalize_hud_mode(value: Any, default: str = HUD_MODE_FSD) -> str:
    """Normalize HUD 3-mode string to ``fsd | autopilot | hint``.

    Accepts canonical strings plus Lua/UI aliases (``advisor`` -> ``hint``,
    ``auto-pilot`` / ``auto_pilot`` -> ``autopilot``).
    """
    if isinstance(value, str):
        token = value.strip().lower()
        token = _HUD_MODE_ALIASES.get(token, token)
        if token in HUD_MODES:
            return token
    return default if default in HUD_MODES else HUD_MODE_FSD


def policy_operation_mode(hud_mode: str) -> OperationMode:
    """Map HUD 3-mode to the policy ``OperationMode`` (never reuses AUTOPILOT)."""
    mode = normalize_hud_mode(hud_mode)
    if mode == HUD_MODE_HINT:
        return OperationMode.ADVISOR
    return OperationMode.FSD


@dataclass(frozen=True, slots=True)
class ExecutionAuthorization:
    """Outcome of live execution authority gating."""

    should_execute: bool
    operation_mode: OperationMode
    hud_mode: str
    reason: str


def authorize_execution(
    hud_mode: str,
    *,
    decision_should_execute: bool,
    dwell_ready: bool = False,
    confirm_accepted: bool = False,
    paused: bool = False,
) -> ExecutionAuthorization:
    """Gate execution for HUD 3-mode without altering legacy OperationMode.AUTOPILOT.

    * ``hint`` -> ``OperationMode.ADVISOR`` (``should_execute=False``, always blocked).
    * ``fsd`` -> ``OperationMode.FSD`` + ``decision_should_execute`` + ``dwell_ready``.
    * ``autopilot`` -> ``OperationMode.FSD`` + ``decision_should_execute`` +
      ``confirm_accepted`` (monotonic ``confirm_seq`` matching ``board_fingerprint``).
    """
    mode = normalize_hud_mode(hud_mode)
    op_mode = policy_operation_mode(mode)

    if mode == HUD_MODE_HINT:
        return ExecutionAuthorization(
            should_execute=False,
            operation_mode=op_mode,
            hud_mode=mode,
            reason="hint_mode_blocked",
        )
    if paused:
        return ExecutionAuthorization(
            should_execute=False,
            operation_mode=op_mode,
            hud_mode=mode,
            reason="paused",
        )
    if not decision_should_execute:
        return ExecutionAuthorization(
            should_execute=False,
            operation_mode=op_mode,
            hud_mode=mode,
            reason="decision_blocked",
        )
    if mode == HUD_MODE_FSD:
        if dwell_ready:
            return ExecutionAuthorization(
                should_execute=True,
                operation_mode=op_mode,
                hud_mode=mode,
                reason="fsd_dwell_ready",
            )
        return ExecutionAuthorization(
            should_execute=False,
            operation_mode=op_mode,
            hud_mode=mode,
            reason="fsd_dwell_pending",
        )
    # autopilot
    if confirm_accepted:
        return ExecutionAuthorization(
            should_execute=True,
            operation_mode=op_mode,
            hud_mode=mode,
            reason="autopilot_confirmed",
        )
    return ExecutionAuthorization(
        should_execute=False,
        operation_mode=op_mode,
        hud_mode=mode,
        reason="autopilot_awaiting_confirm",
    )


@dataclass(slots=True)
class ConfirmAck:
    """Flat payload metadata emitted for each processed ``confirm_seq``."""

    confirm_ack_seq: int
    confirm_ack_fp: str
    confirm_ack_result: str
    board_fingerprint: str
    frame_id: int
    updated_at: float

    def to_payload(self) -> dict[str, Any]:
        return {
            "confirm_ack_seq": int(self.confirm_ack_seq),
            "confirm_ack_fp": str(self.confirm_ack_fp),
            "confirm_ack_result": str(self.confirm_ack_result),
            "board_fingerprint": str(self.board_fingerprint),
            "frame_id": int(self.frame_id),
            "updated_at": float(self.updated_at),
        }


@dataclass(slots=True)
class CachedDecision:
    """Single-forward decision bound to a ``board_fingerprint``."""

    board_fingerprint: str
    phase: str
    frame_id: int
    decision: Any
    ui_fingerprint: str = ""
    pimc_refined: bool = False
    score: float | None = None


_ACTIVE_STATES: frozenset[AgentFSMState] = frozenset(
    {
        AgentFSMState.INFERRING,
        AgentFSMState.DWELL,
        AgentFSMState.AWAIT_CONFIRM,
        AgentFSMState.AWAIT_MANUAL,
        AgentFSMState.TRANSITIONING,
        AgentFSMState.EXECUTING,
    }
)


class AgentFSM:
    """Explicit deadlock-free state machine for the live Python agent."""

    def __init__(
        self,
        *,
        hud_mode: str = HUD_MODE_FSD,
        paused: bool = False,
        max_transition_wait_s: float = MAX_TRANSITION_WAIT_S,
        confirm_ack_timeout_s: float = CONFIRM_ACK_TIMEOUT_S,
        stale_timeout_s: float = STALE_TIMEOUT_S,
        fast_poll_s: float = AGENT_FAST_POLL_S,
    ) -> None:
        self.state: AgentFSMState = (
            AgentFSMState.PAUSED if paused else AgentFSMState.DISCONNECTED
        )
        self.hud_mode: str = normalize_hud_mode(hud_mode)
        self.paused: bool = bool(paused)
        self.max_transition_wait_s: float = float(max_transition_wait_s)
        self.confirm_ack_timeout_s: float = float(confirm_ack_timeout_s)
        self.stale_timeout_s: float = float(stale_timeout_s)
        self.fast_poll_s: float = float(fast_poll_s)

        self.board_fingerprint: str = ""
        self.ui_fingerprint: str = ""
        self.frame_id: int = 0
        self.phase: str = ""

        self.cached_decision: CachedDecision | None = None
        self.last_consumed_confirm_seq: int = 0
        self.last_confirm_ack: ConfirmAck | None = None
        self.confirm_accepted_for_board: bool = False

        self.transition_started_at: float | None = None
        self.dwell_started_at: float | None = None
        self.last_healthy_at: float = time.monotonic()
        self.last_disconnect_reason: str | None = None

    def _state_for_mode(self) -> AgentFSMState:
        if self.hud_mode == HUD_MODE_AUTOPILOT:
            return AgentFSMState.AWAIT_CONFIRM
        if self.hud_mode == HUD_MODE_HINT:
            return AgentFSMState.AWAIT_MANUAL
        return AgentFSMState.DWELL

    def _clear_pending_confirm(self) -> None:
        self.confirm_accepted_for_board = False

    def invalidate_cache(self) -> None:
        self.cached_decision = None
        self._clear_pending_confirm()
        self.dwell_started_at = None

    def poll_interval_s(self, default_s: float = 0.15) -> float:
        """Return 40ms fast-poll during confirm/manual wait, else ``default_s``."""
        if self.state in (AgentFSMState.AWAIT_CONFIRM, AgentFSMState.AWAIT_MANUAL):
            return self.fast_poll_s
        return float(default_s)

    def mark_healthy(self, now: float | None = None) -> None:
        self.last_healthy_at = time.monotonic() if now is None else float(now)

    # ------------------------------------------------------------------
    # Global escapes (apply from every active state)
    # ------------------------------------------------------------------

    def on_disconnect(self, reason: str = "fatal_error") -> AgentFSMState:
        self.state = AgentFSMState.DISCONNECTED
        self.last_disconnect_reason = str(reason)
        self.transition_started_at = None
        self.invalidate_cache()
        return self.state

    def check_watchdog(self, now: float | None = None) -> AgentFSMState | None:
        current = time.monotonic() if now is None else float(now)
        if (
            self.state != AgentFSMState.DISCONNECTED
            and (current - self.last_healthy_at) >= self.stale_timeout_s
        ):
            return self.on_disconnect("watchdog_timeout")
        return None

    def on_non_run_state(self, raw_state: str | None = None) -> AgentFSMState:
        """Escape immediately to ``WAITING_FOR_RUN`` on MENU/GAME_OVER/SPLASH."""
        _ = raw_state
        self.transition_started_at = None
        self.invalidate_cache()
        self.state = (
            AgentFSMState.PAUSED if self.paused else AgentFSMState.WAITING_FOR_RUN
        )
        return self.state

    def on_pause(
        self, paused: bool, *, has_active_run: bool = False
    ) -> AgentFSMState:
        """Handle F8 pause/resume from any state."""
        paused_bool = bool(paused)
        if paused_bool:
            self.paused = True
            self._clear_pending_confirm()
            self.dwell_started_at = None
            self.state = AgentFSMState.PAUSED
            return self.state
        self.paused = False
        if self.state == AgentFSMState.PAUSED:
            if has_active_run:
                if (
                    self.cached_decision is not None
                    and self.cached_decision.board_fingerprint == self.board_fingerprint
                    and self.board_fingerprint
                ):
                    self.state = self._state_for_mode()
                else:
                    self.state = AgentFSMState.INFERRING
            else:
                self.state = AgentFSMState.WAITING_FOR_RUN
        return self.state

    # ------------------------------------------------------------------
    # Connection & transition lifecycle
    # ------------------------------------------------------------------

    def on_connected(
        self, *, has_active_run: bool, now: float | None = None
    ) -> AgentFSMState:
        self.mark_healthy(now)
        self.last_disconnect_reason = None
        if self.paused:
            self.state = AgentFSMState.PAUSED
        elif has_active_run:
            self.state = AgentFSMState.INFERRING
        else:
            self.state = AgentFSMState.WAITING_FOR_RUN
        return self.state

    def enter_transition(self, now: float | None = None) -> AgentFSMState:
        current = time.monotonic() if now is None else float(now)
        self.transition_started_at = current
        self._clear_pending_confirm()
        self.dwell_started_at = None
        self.state = AgentFSMState.TRANSITIONING
        return self.state

    def finish_transition(
        self, *, has_active_run: bool = True, now: float | None = None
    ) -> AgentFSMState:
        self.mark_healthy(now)
        self.transition_started_at = None
        self.invalidate_cache()
        if self.paused:
            self.state = AgentFSMState.PAUSED
        elif has_active_run:
            self.state = AgentFSMState.INFERRING
        else:
            self.state = AgentFSMState.WAITING_FOR_RUN
        return self.state

    def check_transition_timeout(
        self, now: float | None = None, *, connected: bool = True
    ) -> AgentFSMState | None:
        """Escape ``TRANSITIONING`` after ``MAX_TRANSITION_WAIT_S``."""
        if self.state != AgentFSMState.TRANSITIONING:
            return None
        if self.transition_started_at is None:
            self.transition_started_at = time.monotonic() if now is None else float(now)
            return None
        current = time.monotonic() if now is None else float(now)
        if (current - self.transition_started_at) < self.max_transition_wait_s:
            return None
        self.transition_started_at = None
        self.invalidate_cache()
        if not connected:
            return self.on_disconnect("transition_timeout")
        self.state = (
            AgentFSMState.PAUSED if self.paused else AgentFSMState.INFERRING
        )
        return self.state

    # ------------------------------------------------------------------
    # Single-forward board_fingerprint cache
    # ------------------------------------------------------------------

    def needs_inference(self, board_fingerprint: str) -> bool:
        fp = str(board_fingerprint or "")
        return (
            not fp
            or self.cached_decision is None
            or self.cached_decision.board_fingerprint != fp
        )

    def observe_board(
        self,
        board_fingerprint: str,
        *,
        ui_fingerprint: str = "",
        frame_id: int = 0,
        phase: str = "",
        now: float | None = None,
    ) -> bool:
        """Observe a public board snapshot; returns ``True`` on cache miss.

        ``ui_fingerprint``-only changes update metadata without invalidating
        the cached decision or triggering re-inference.
        """
        self.mark_healthy(now)
        fp = str(board_fingerprint or "")
        self.ui_fingerprint = str(ui_fingerprint or "")
        if phase:
            self.phase = str(phase)
        if frame_id:
            self.frame_id = int(frame_id)

        if (
            fp
            and fp == self.board_fingerprint
            and self.cached_decision is not None
            and self.cached_decision.board_fingerprint == fp
        ):
            # Cache HIT: UI highlight-only change never invalidates inference.
            return False

        self.board_fingerprint = fp
        self.invalidate_cache()
        if self.state in (
            AgentFSMState.DWELL,
            AgentFSMState.AWAIT_CONFIRM,
            AgentFSMState.AWAIT_MANUAL,
            AgentFSMState.WAITING_FOR_RUN,
            AgentFSMState.DISCONNECTED,
        ):
            self.state = (
                AgentFSMState.PAUSED if self.paused else AgentFSMState.INFERRING
            )
        return True

    def record_inference(
        self,
        board_fingerprint: str,
        decision: Any,
        *,
        phase: str = "",
        frame_id: int = 0,
        ui_fingerprint: str = "",
        score: float | None = None,
        now: float | None = None,
    ) -> AgentFSMState:
        """Store single-forward decision and enter the mode-appropriate wait state."""
        current = time.monotonic() if now is None else float(now)
        self.mark_healthy(current)
        fp = str(board_fingerprint or "")
        self.board_fingerprint = fp
        if phase:
            self.phase = str(phase)
        if frame_id:
            self.frame_id = int(frame_id)
        if ui_fingerprint:
            self.ui_fingerprint = str(ui_fingerprint)

        self.cached_decision = CachedDecision(
            board_fingerprint=fp,
            phase=self.phase,
            frame_id=self.frame_id,
            decision=decision,
            ui_fingerprint=self.ui_fingerprint,
            pimc_refined=False,
            score=score,
        )
        self._clear_pending_confirm()
        if self.paused:
            self.state = AgentFSMState.PAUSED
            return self.state
        self.state = self._state_for_mode()
        self.dwell_started_at = current if self.state == AgentFSMState.DWELL else None
        return self.state

    # ------------------------------------------------------------------
    # Mode switching (preserves valid cached decision)
    # ------------------------------------------------------------------

    def set_hud_mode(
        self, mode: str, *, now: float | None = None
    ) -> AgentFSMState:
        """Switch HUD 3-mode; preserves cached decision if board is unchanged."""
        new_mode = normalize_hud_mode(mode, default=self.hud_mode)
        changed = new_mode != self.hud_mode
        self.hud_mode = new_mode
        if changed:
            self._clear_pending_confirm()
        if (
            changed
            and not self.paused
            and self.state
            in (
                AgentFSMState.DWELL,
                AgentFSMState.AWAIT_CONFIRM,
                AgentFSMState.AWAIT_MANUAL,
            )
            and self.cached_decision is not None
            and self.cached_decision.board_fingerprint == self.board_fingerprint
        ):
            self.state = self._state_for_mode()
            current = time.monotonic() if now is None else float(now)
            self.dwell_started_at = (
                current if self.state == AgentFSMState.DWELL else None
            )
        return self.state

    # ------------------------------------------------------------------
    # Idempotent confirm_seq handling
    # ------------------------------------------------------------------

    def handle_confirm(
        self,
        confirm_seq: int,
        confirm_board_fp: str,
        *,
        now: float | None = None,
    ) -> ConfirmAck | None:
        """Process a ``confirm_seq`` idempotently.

        Returns ``None`` if ``confirm_seq`` was already consumed. Otherwise
        returns a :class:`ConfirmAck` with result ``accepted``,
        ``rejected_stale``, or ``rejected_mode``.
        """
        seq = int(confirm_seq)
        if seq <= self.last_consumed_confirm_seq:
            return None
        self.last_consumed_confirm_seq = seq
        wall_now = time.time() if now is None else float(now)
        fp = str(confirm_board_fp or "")

        if self.hud_mode == HUD_MODE_HINT or self.state == AgentFSMState.AWAIT_MANUAL:
            ack = ConfirmAck(
                confirm_ack_seq=seq,
                confirm_ack_fp=fp,
                confirm_ack_result=CONFIRM_REJECTED_MODE,
                board_fingerprint=self.board_fingerprint,
                frame_id=self.frame_id,
                updated_at=wall_now,
            )
            self.last_confirm_ack = ack
            return ack

        if (
            self.state != AgentFSMState.AWAIT_CONFIRM
            or not self.board_fingerprint
            or fp != self.board_fingerprint
        ):
            ack = ConfirmAck(
                confirm_ack_seq=seq,
                confirm_ack_fp=fp,
                confirm_ack_result=CONFIRM_REJECTED_STALE,
                board_fingerprint=self.board_fingerprint,
                frame_id=self.frame_id,
                updated_at=wall_now,
            )
            self.last_confirm_ack = ack
            if self.state == AgentFSMState.AWAIT_CONFIRM:
                self.invalidate_cache()
                self.state = AgentFSMState.INFERRING
            return ack

        ack = ConfirmAck(
            confirm_ack_seq=seq,
            confirm_ack_fp=fp,
            confirm_ack_result=CONFIRM_ACCEPTED,
            board_fingerprint=self.board_fingerprint,
            frame_id=self.frame_id,
            updated_at=wall_now,
        )
        self.last_confirm_ack = ack
        self.confirm_accepted_for_board = True
        self.state = AgentFSMState.EXECUTING
        return ack

    # ------------------------------------------------------------------
    # Async Overlap PIMC refinement (only DWELL / AWAIT_CONFIRM, pre-EXECUTING)
    # ------------------------------------------------------------------

    def apply_pimc_refinement(
        self,
        board_fingerprint: str,
        decision: Any,
        *,
        improved: bool = False,
        legal: bool = True,
        score: float | None = None,
    ) -> bool:
        """Accept background PIMC refinement only before ``EXECUTING`` on same board."""
        if self.state not in (AgentFSMState.DWELL, AgentFSMState.AWAIT_CONFIRM):
            return False
        if not improved or not legal:
            return False
        if self.cached_decision is None:
            return False
        fp = str(board_fingerprint or "")
        if not fp or fp != self.board_fingerprint:
            return False
        if self.confirm_accepted_for_board:
            return False
        self.cached_decision.decision = decision
        self.cached_decision.pimc_refined = True
        if score is not None:
            self.cached_decision.score = float(score)
        return True

    # ------------------------------------------------------------------
    # Execution authorization
    # ------------------------------------------------------------------

    def authorize_execution(
        self,
        *,
        decision_should_execute: bool,
        dwell_ready: bool = False,
    ) -> ExecutionAuthorization:
        return authorize_execution(
            self.hud_mode,
            decision_should_execute=decision_should_execute,
            dwell_ready=dwell_ready,
            confirm_accepted=self.confirm_accepted_for_board,
            paused=self.paused,
        )

    def mark_executing(self) -> AgentFSMState:
        self.dwell_started_at = None
        self.state = AgentFSMState.EXECUTING
        return self.state

    def mark_action_refused(self) -> AgentFSMState:
        self._clear_pending_confirm()
        self.dwell_started_at = None
        self.state = (
            AgentFSMState.PAUSED if self.paused else AgentFSMState.INFERRING
        )
        return self.state

    @property
    def is_active_state(self) -> bool:
        return self.state in _ACTIVE_STATES
