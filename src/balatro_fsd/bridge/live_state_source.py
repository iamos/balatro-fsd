"""Live public-state source selection for the BalatroBot agent.

The live agent can read game state from either:

* ``balatrobot`` (default): the pinned BalatroBot JSON-RPC ``gamestate`` call;
* ``exporter``: the ``BalatroFSD_Exporter`` Lua companion pushing public
  ``jackdaw.player_view/1`` NDJSON over loopback TCP (or the atomic JSON file
  fallback), translated through :class:`PlayerViewAdapter`.

BalatroBot remains the action/control RPC layer in both modes. When the
exporter is selected, any bind/receive/parse/translation failure can safely
fall back to the BalatroBot ``gamestate`` state source unless explicitly
disabled. Only public PlayerView fields are used; no hidden RNG or deck order
is read.
"""

from __future__ import annotations

import copy
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState
from balatro_fsd.bridge.companion_stream import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
)
from balatro_fsd.bridge.phase_state_machine import (
    ACTIVE_RUN_PHASES,
    TERMINAL_RAW_STATES,
    InFlightStatus,
    InFlightTransition,
    SessionPhase,
    is_transient_phase_mismatch,
    normalize_session_phase,
    phase_transition_rejection_reason,
    validate_snapshot_transition,
)
from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter, extract_fsd_meta

_LOG = logging.getLogger(__name__)

STATE_SOURCE_BALATROBOT = "balatrobot"
STATE_SOURCE_EXPORTER = "exporter"
STATE_SOURCES = (STATE_SOURCE_BALATROBOT, STATE_SOURCE_EXPORTER)
EXPORTER_FALLBACK_FILENAME = "fsd_player_view.json"
EXPORTER_FRESHNESS_CACHE_S = 2.0
EXPORTER_ROUND_EVAL_FAST_POLL_S = 0.05
# Idle cached-view replay is only trusted while the exporter TCP peer is alive
# and the receiver has observed a recent frame (the Lua exporter sends a
# lightweight unchanged-payload heartbeat while connected). This keeps truly
# stalled/disconnected exporters bounded instead of replaying forever.
EXPORTER_IDLE_REPLAY_MAX_AGE_S = 5.0
# Hard upper bound for any single receiver wait when requested via CLI/option.
# Keeps misconfigured large receive timeouts from stalling the live main loop.
EXPORTER_RECEIVE_TIMEOUT_CAP_S = 2.0
# Bounded post-action/transition resync when an inconsistent frame is observed
# (for example blind_select with already-drawn hand cards).
EXPORTER_TRANSITION_RESYNC_MAX_S = 0.25
EXPORTER_TRANSITION_RESYNC_MAX_FRAMES = 4

# Source-specific projection from the canonical SM-1 SessionPhase to the
# legacy uppercase gamestate labels consumed by the agent loop/packaging
# (pack_opening intentionally keeps the historical SMODS_BOOSTER_OPENED label).
# All reverse/alias normalization goes through phase_state_machine.
_GAMESTATE_STATE_BY_PHASE = {
    SessionPhase.SPLASH: "SPLASH",
    SessionPhase.MENU: "MENU",
    SessionPhase.BLIND_SELECT: "BLIND_SELECT",
    SessionPhase.SELECTING_HAND: "SELECTING_HAND",
    SessionPhase.ROUND_EVAL: "ROUND_EVAL",
    SessionPhase.SHOP: "SHOP",
    SessionPhase.PACK_OPENING: "SMODS_BOOSTER_OPENED",
    SessionPhase.GAME_OVER: "GAME_OVER",
}
_INACTIVE_SESSION_PHASES = frozenset({SessionPhase.MENU, SessionPhase.SPLASH})
_RPC_RUN_PHASES = frozenset(
    {normalize_session_phase(phase) for phase in ACTIVE_RUN_PHASES}
    | {SessionPhase.GAME_OVER}
)
# In-flight action recovery is strictly bounded: while waiting for the expected
# phase, stale frames are skipped with a short retry pause; TTL expiry (plus a
# wall-clock safety cap for frozen/misbehaving clocks) triggers one RPC resync.
IN_FLIGHT_RETRY_SLEEP_S = 0.01
IN_FLIGHT_HARD_BOUND_MARGIN_S = 0.10
IN_FLIGHT_HARD_RECEIVE_CAP_S = 0.25
# Barrier-blocking exporter polls wait up to one full exporter push tick
# (0.10s urgent / 0.25s normal) and retry boundedly until either a frame
# arrives or the barrier transitions to RECOVERING.
BARRIER_POLL_RECEIVE_TIMEOUT_S = 0.25
BARRIER_POLL_MAX_ITERATIONS = 640
# When action_rpc has already returned complete (or reconciled), bound how long
# fetch() waits for a missing/dropped post-action Exporter frame before
# recovering via a single gamestate() RPC (strictly keeping stale-frame
# rejection inside ActionBarrierFSM).
EXPORTER_POST_RPC_COMMIT_TIMEOUT_S = 0.50


class LiveStateError(RuntimeError):
    """Base error for live state-source acquisition."""


class LiveStateUnavailableError(LiveStateError):
    """Exporter state source is unavailable and RPC fallback is disabled."""


@dataclass(frozen=True)
class LiveStateSample:
    """One state sample plus optionally pre-translated canonical state."""

    gamestate: dict[str, Any]
    snapshot: dict[str, Any] | None
    mask: dict[str, Any] | None
    source: str
    fallback_used: bool = False
    fallback_reason: str | None = None
    player_view: dict[str, Any] | None = None
    fsd_meta: dict[str, Any] | None = None
    cached_replay: bool = False
    # True when the exporter was previously/currently paused/overlaid and the
    # state source fell back to a metadata-less RPC sample.  The agent must
    # fail closed for mutating dispatch until a fresh exporter frame confirms
    # resume.
    hold_untrusted: bool = False


def default_exporter_fallback_path(
    *,
    env: Mapping[str, str] | None = None,
    platform_name: str | None = None,
) -> Path | None:
    """Return the companion exporter's default atomic fallback path if known.

    On Windows the exporter defaults to
    ``%APPDATA%\\Balatro\\Mods\\BalatroFSD_Exporter\\fsd_player_view.json``.
    Passing ``env`` and ``platform_name`` allows cross-platform tests to model
    Windows explicitly; when ``platform_name`` is omitted the historical
    APPDATA-only behavior is preserved (safe no-op when APPDATA is absent on
    non-Windows hosts).
    """
    environment = os.environ if env is None else env
    if platform_name is not None:
        normalized = str(platform_name).strip().lower()
        is_windows = normalized in ("nt", "win32", "windows") or normalized.startswith(
            "win32"
        )
        if not is_windows:
            return None
    appdata = environment.get("APPDATA")
    if not appdata:
        return None
    return (
        Path(appdata)
        / "Balatro"
        / "Mods"
        / "BalatroFSD_Exporter"
        / EXPORTER_FALLBACK_FILENAME
    )


def _optional_state_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not (value == value) or value in (float("inf"), float("-inf")):
            return None
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text, 10)
        except ValueError:
            try:
                numeric = float(text)
            except ValueError:
                return None
            if not (numeric == numeric) or numeric in (float("inf"), float("-inf")):
                return None
            return int(numeric)
    return None


def _optional_state_hands_left(
    view: Mapping[str, Any] | None, snapshot: Mapping[str, Any] | None = None
) -> int | None:
    if isinstance(snapshot, Mapping):
        hands = _optional_state_int(snapshot.get("hands_left"))
        if hands is not None:
            return hands
    if isinstance(view, Mapping):
        for candidate in (
            view.get("current_round"),
            (view.get("game") or {}).get("current_round")
            if isinstance(view.get("game"), Mapping)
            else None,
        ):
            if isinstance(candidate, Mapping):
                hands = _optional_state_int(candidate.get("hands_left"))
                if hands is not None:
                    return hands
        hands = _optional_state_int(view.get("hands_left"))
        if hands is not None:
            return hands
    return None


def exporter_game_over_is_nonterminal(
    view: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None = None,
) -> bool:
    """True when a phase=game_over exporter view carries non-terminal evidence.

    Rejects transient false game_over snapshots with hands_left > 0, an explicit
    ``fsd_meta.terminal_state == false`` marker, or a raw state other than
    GAME_OVER/GAME_WON. Missing fields preserve legacy/backwards compatibility.
    """
    if not isinstance(view, Mapping):
        if isinstance(snapshot, Mapping):
            if (
                normalize_session_phase(snapshot.get("phase"))
                is not SessionPhase.GAME_OVER
            ):
                return False
            hands = _optional_state_int(snapshot.get("hands_left"))
            return hands is not None and hands > 0
        return False
    phase_raw = view.get("phase")
    if not phase_raw and isinstance(snapshot, Mapping):
        phase_raw = snapshot.get("phase")
    if normalize_session_phase(phase_raw) is not SessionPhase.GAME_OVER:
        return False
    hands = _optional_state_hands_left(view, snapshot)
    if hands is not None and hands > 0:
        return True
    meta = view.get("fsd_meta")
    if isinstance(meta, Mapping) and meta.get("terminal_state") is False:
        return True
    raw_state = str(view.get("state") or view.get("raw_state") or "").strip().upper()
    return bool(raw_state and raw_state not in TERMINAL_RAW_STATES)


def exporter_view_transition_inconsistency(
    view: Mapping[str, Any] | None,
) -> str | None:
    """Return a reason when an exporter view mixes two adjacent phases.

    Uses the canonical SM-1 transient mismatch predicate.  During the SelectBlind
    transition Balatro can briefly expose ``phase=blind_select`` after the next
    round's hand cards have already been drawn.  Acting on that stale phase
    would issue SelectBlind/SkipBlind while the game is already in
    SELECTING_HAND.  The view must be resynchronized rather than trusted or
    cached.  Missing/empty hand fields in synthetic selecting_hand views are
    tolerated for backwards compatibility.
    """
    if not isinstance(view, Mapping):
        return None
    phase = normalize_session_phase(view.get("phase"))
    if phase is None:
        return None
    if phase is SessionPhase.BLIND_SELECT:
        if is_transient_phase_mismatch(phase, view):
            hand = view.get("hand")
            count = len(hand) if isinstance(hand, (list, tuple)) else None
            if count is not None:
                return f"blind_select phase with {count} drawn hand card(s)"
            hand_cards_n = _optional_state_int(
                (view.get("fsd_meta") or {}).get("hand_cards_n")
                if isinstance(view.get("fsd_meta"), Mapping)
                else None
            )
            return (
                "blind_select phase with "
                f"fsd_meta.hand_cards_n={hand_cards_n}"
            )
        meta = view.get("fsd_meta")
        if isinstance(meta, Mapping):
            hand_cards_n = _optional_state_int(meta.get("hand_cards_n"))
            if hand_cards_n is not None and hand_cards_n > 0:
                return (
                    "blind_select phase with "
                    f"fsd_meta.hand_cards_n={hand_cards_n}"
                )
        return None
    if phase is SessionPhase.SELECTING_HAND:
        # Synthetic/partial fixtures omit drawn cards while hands_left > 0;
        # only flag an explicitly exhausted hand budget as inconsistent.
        hands_left = _optional_state_hands_left(view)
        if hands_left is not None and hands_left <= 0:
            return f"selecting_hand phase with hands_left={hands_left}"
        return None
    if phase is SessionPhase.GAME_OVER:
        # Non-terminal game_over frames are repaired to the last active phase
        # in _exporter_sample rather than discarded here.
        return None
    if is_transient_phase_mismatch(phase, view):
        return f"transient phase mismatch: phase={phase.value}"
    return None


@dataclass(frozen=True)
class _RunPhaseContext:
    """Canonical transition context derived from exporter or RPC state."""

    phase: SessionPhase | None
    ante: int | None
    round: int | None
    hand: Any = None
    return_phase: Any = None
    return_phase_present: bool = False

    @property
    def label(self) -> str:
        return self.phase.value if self.phase is not None else "unknown"


def _first_optional_int(*values: Any) -> int | None:
    for value in values:
        parsed = _optional_state_int(value)
        if parsed is not None:
            return parsed
    return None


def _extract_return_phase(
    view: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None,
) -> tuple[Any, bool]:
    candidates: list[Any] = [view, snapshot]
    if isinstance(view, Mapping):
        candidates.extend([view.get("fsd_meta"), view.get("pack")])
    if isinstance(snapshot, Mapping):
        candidates.extend([snapshot.get("fsd_meta"), snapshot.get("pack")])
    for mapping in candidates:
        if not isinstance(mapping, Mapping):
            continue
        for key in ("return_phase", "pack_return_phase"):
            if key in mapping and mapping.get(key) is not None:
                value = mapping.get(key)
                # Keep invalid explicit values so SM-1 rejects them instead of
                # silently guessing the origin phase.
                return value, True
    return None, False


def _exporter_hand_for_context(
    view: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> Any:
    hand = snapshot.get("hand") if isinstance(snapshot, Mapping) else None
    if isinstance(hand, Mapping):
        return hand if hand else None
    if isinstance(hand, (list, tuple)):
        if len(hand) > 0:
            return hand
    elif hand is not None:
        return hand
    raw_hand = view.get("hand")
    if isinstance(raw_hand, (list, tuple)):
        return raw_hand if len(raw_hand) > 0 else None
    if isinstance(raw_hand, Mapping):
        return raw_hand if raw_hand else None
    return None


def _exporter_state_context(
    view: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> _RunPhaseContext:
    raw_phase = view.get("phase") or snapshot.get("phase") or "selecting_hand"
    phase = normalize_session_phase(raw_phase)
    if phase is SessionPhase.GAME_OVER and exporter_game_over_is_nonterminal(
        view, snapshot
    ):
        phase = SessionPhase.SELECTING_HAND
    inactive_phase = exporter_inactive_phase(view)
    if inactive_phase is not None and phase is not SessionPhase.GAME_OVER:
        phase = SessionPhase(inactive_phase)
    game = view.get("game")
    game_map = game if isinstance(game, Mapping) else {}
    ante = _first_optional_int(snapshot.get("ante"), game_map.get("ante"))
    round_num = _first_optional_int(snapshot.get("round"), game_map.get("round"))
    return_phase, return_present = _extract_return_phase(view, snapshot)
    return _RunPhaseContext(
        phase=phase,
        ante=ante,
        round=round_num,
        hand=_exporter_hand_for_context(view, snapshot),
        return_phase=return_phase,
        return_phase_present=return_present,
    )


def _rpc_run_phase(gamestate: Mapping[str, Any]) -> SessionPhase | None:
    raw = str(gamestate.get("state") or gamestate.get("phase") or "").strip()
    if not raw:
        return None
    phase = normalize_session_phase(raw)
    if phase is None or phase not in _RPC_RUN_PHASES:
        return None
    return phase


def _rpc_state_context(gamestate: Mapping[str, Any]) -> _RunPhaseContext | None:
    phase = _rpc_run_phase(gamestate)
    if phase is None:
        return None
    ante_raw = gamestate.get("ante_num")
    if ante_raw is None:
        ante_raw = gamestate.get("ante")
    round_raw = gamestate.get("round_num")
    if round_raw is None:
        raw_round = gamestate.get("round")
        if not isinstance(raw_round, Mapping):
            round_raw = raw_round
    return_phase, return_present = _extract_return_phase(gamestate, None)
    return _RunPhaseContext(
        phase=phase,
        ante=_optional_state_int(ante_raw),
        round=_optional_state_int(round_raw),
        return_phase=return_phase,
        return_phase_present=return_present,
    )


def _same_context_position(prev: _RunPhaseContext, nxt: _RunPhaseContext) -> bool:
    return not (
        (prev.ante is not None and nxt.ante is not None and prev.ante != nxt.ante)
        or (
            prev.round is not None
            and nxt.round is not None
            and prev.round != nxt.round
        )
    )


def _transition_kwargs(
    prev: _RunPhaseContext, nxt: _RunPhaseContext
) -> dict[str, Any]:
    return_phase = nxt.return_phase if nxt.return_phase_present else None
    if (
        not nxt.return_phase_present
        and nxt.phase is SessionPhase.PACK_OPENING
        and prev.phase in (SessionPhase.SHOP, SessionPhase.BLIND_SELECT)
    ):
        # PlayerView does not carry an explicit pack origin; entering a pack
        # from shop/blind_select fixes the return phase by construction.
        return_phase = prev.phase
    return {
        "return_phase": return_phase,
        "ante": nxt.ante,
        "round": nxt.round,
        "prev_ante": prev.ante,
        "prev_round": prev.round,
        "hand": nxt.hand,
    }


def _context_transition_rejection(
    prev: _RunPhaseContext, nxt: _RunPhaseContext
) -> str | None:
    if prev.phase is None or nxt.phase is None:
        return "invalid_phase"
    kwargs = _transition_kwargs(prev, nxt)
    prev_snapshot = {
        "phase": prev.phase.value if prev.phase is not None else None,
        "ante": prev.ante,
        "round": prev.round,
    }
    next_snapshot = {
        "phase": nxt.phase.value if nxt.phase is not None else None,
        "ante": nxt.ante,
        "round": nxt.round,
        "hand": nxt.hand,
    }
    if validate_snapshot_transition(
        prev_snapshot,
        next_snapshot,
        return_phase=kwargs["return_phase"],
    ):
        return None
    # Polling the same unchanged phase at the same position is not a
    # transition/regression even for phases without a self edge in SM-1
    # (round_eval/game_over); keep an unchanged frame acceptable.
    if (
        prev.phase is nxt.phase
        and _same_context_position(prev, nxt)
        and not nxt.return_phase_present
    ):
        return None
    return phase_transition_rejection_reason(prev.phase, nxt.phase, **kwargs)


def _stale_transition_reason(
    prev: _RunPhaseContext, nxt: _RunPhaseContext
) -> str | None:
    if prev.phase is None or nxt.phase is None:
        return None
    # A stale terminal snapshot must not mask an active BalatroBot state.
    if nxt.phase is SessionPhase.GAME_OVER and prev.phase is not SessionPhase.GAME_OVER:
        return (
            f"exporter state stale: phase={nxt.label} ante={nxt.ante} round={nxt.round} "
            f"is older than balatrobot phase={prev.label} ante={prev.ante} "
            f"round={prev.round}"
        )
    rejection = _context_transition_rejection(prev, nxt)
    if rejection is None:
        return None
    return (
        f"exporter state stale: phase={nxt.label} ante={nxt.ante} round={nxt.round} "
        f"is older than balatrobot phase={prev.label} ante={prev.ante} "
        f"round={prev.round} ({rejection})"
    )


def _strict_mismatch_reason(
    prev: _RunPhaseContext, nxt: _RunPhaseContext
) -> str | None:
    """Strict mismatch check for untrusted fallback files vs a fresh RPC state."""
    mismatch = (
        (prev.ante is not None and nxt.ante is not None and prev.ante != nxt.ante)
        or (
            prev.round is not None
            and nxt.round is not None
            and prev.round != nxt.round
        )
        or prev.phase is not nxt.phase
    )
    if not mismatch:
        return None
    return (
        f"exporter state stale: phase={nxt.label} ante={nxt.ante} round={nxt.round} "
        f"does not match balatrobot phase={prev.label} ante={prev.ante} "
        f"round={prev.round}"
    )


def _exporter_transient_mismatch_reason(
    view: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    phase: SessionPhase | None,
) -> str | None:
    if phase is None:
        return None
    if phase is SessionPhase.BLIND_SELECT:
        if is_transient_phase_mismatch(phase, snapshot):
            hand = snapshot.get("hand")
            if isinstance(hand, (list, tuple)) and len(hand) > 0:
                return f"blind_select phase with {len(hand)} drawn hand card(s)"
            return "transient phase mismatch: phase=blind_select"
        return None
    if phase is SessionPhase.SELECTING_HAND:
        hands_left = _optional_state_hands_left(view, snapshot)
        if hands_left is not None and hands_left <= 0:
            return f"selecting_hand phase with hands_left={hands_left}"
        return None
    if phase is SessionPhase.GAME_OVER:
        if is_transient_phase_mismatch(phase, snapshot):
            return "game_over phase with non-terminal hands_left"
        return None
    if phase is SessionPhase.PACK_OPENING:
        raw_pack = view.get("pack")
        if isinstance(raw_pack, Mapping) and "cards" in raw_pack:
            cards = raw_pack.get("cards")
            if isinstance(cards, (list, tuple)) and len(cards) == 0:
                return "pack_opening phase with empty pack_cards"
            return None
        if "pack_cards" in view:
            if is_transient_phase_mismatch(phase, snapshot):
                return "transient phase mismatch: phase=pack_opening"
            return None
        # PlayerView fixtures with pack=null omit pack data; treat as unknown
        # rather than an explicit empty pack mismatch.
        return None
    if is_transient_phase_mismatch(phase, snapshot):
        return f"transient phase mismatch: phase={phase.value}"
    return None


def exporter_inactive_phase(view: Mapping[str, Any] | None) -> str | None:
    """Return ``'menu'``/``'splash'`` for an explicit exporter non-run view."""
    if not isinstance(view, Mapping):
        return None
    raw: Any = None
    meta = view.get("fsd_meta")
    if isinstance(meta, Mapping):
        raw = meta.get("inactive_phase")
    if raw is None:
        raw = view.get("inactive_phase")
    if not isinstance(raw, str):
        return None
    normalized = normalize_session_phase(raw)
    if normalized in _INACTIVE_SESSION_PHASES:
        return normalized.value
    return None


def exporter_view_to_gamestate(
    view: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the minimal public gamestate-like mapping used by the agent loop.

    This is not a BalatroBot RPC payload and contains no hidden fields; it only
    carries the public phase/terminal status needed by existing loop guards.

    On ``game_over`` the raw ``run.won`` flag is not sufficient: vanilla/jackdaw
    sets ``G.GAME.won`` for the boss of exactly ``win_ante`` before checking
    game over, so an Ante-8 boss loss also carries ``won=true``. Only an
    explicitly verified genuine win side-channel (``win_verified`` emitted by
    the current exporter) maps ``game_over`` to ``GAME_WON``; raw/legacy views
    without it are treated as ``GAME_OVER``.
    """
    raw_phase = view.get("phase") or snapshot.get("phase") or "selecting_hand"
    phase = normalize_session_phase(raw_phase)
    if phase is SessionPhase.GAME_OVER and exporter_game_over_is_nonterminal(
        view, snapshot
    ):
        phase = SessionPhase.SELECTING_HAND
    run = view.get("run")
    raw_won = bool(snapshot.get("won"))
    if isinstance(run, Mapping) and "won" in run:
        raw_won = bool(run.get("won"))
    if phase is SessionPhase.GAME_OVER:
        win_verified = view.get("win_verified")
        if win_verified is None:
            win_verified = view.get("won_verified")
        won = raw_won and win_verified is True
        state = "GAME_WON" if won else "GAME_OVER"
        phase_name = SessionPhase.GAME_OVER.value
    else:
        won = raw_won
        inactive_phase = exporter_inactive_phase(view)
        if inactive_phase is not None:
            inactive_session = SessionPhase(inactive_phase)
            phase_name = inactive_phase
            state = _GAMESTATE_STATE_BY_PHASE[inactive_session]
        elif phase is not None:
            phase_name = phase.value
            state = _GAMESTATE_STATE_BY_PHASE.get(phase, phase.value.upper())
        else:
            # Backward-compatible fallback for unknown/custom phase labels.
            phase_name = str(raw_phase)
            state = phase_name.upper()
    return {"state": state, "phase": phase_name, "won": won}


class LiveStateSource:
    """State reader selecting BalatroBot RPC gamestate or Lua exporter PlayerView."""

    def __init__(
        self,
        *,
        state_source: str = STATE_SOURCE_BALATROBOT,
        client: Any | None = None,
        exporter_host: str = DEFAULT_HOST,
        exporter_port: int = DEFAULT_PORT,
        exporter_fallback_path: Path | str | None = None,
        exporter_receive_timeout_s: float = 1.0,
        exporter_fallback_poll_s: float | None = None,
        fallback_to_balatrobot: bool = True,
        log: Callable[[str], None] | None = None,
        adapter: PlayerViewAdapter | None = None,
        receiver_factory: Callable[[CompanionStreamConfig], Any] | None = None,
        validate_exporter_freshness: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if state_source not in STATE_SOURCES:
            raise ValueError(f"unknown state_source {state_source!r}; expected {STATE_SOURCES}")
        if exporter_receive_timeout_s < 0:
            raise ValueError("exporter_receive_timeout_s must be >= 0")
        self.state_source = state_source
        self.client = client
        self.exporter_host = exporter_host
        self.exporter_port = exporter_port
        self.exporter_fallback_path = (
            Path(exporter_fallback_path)
            if exporter_fallback_path is not None
            else default_exporter_fallback_path()
        )
        self.exporter_receive_timeout_s = float(exporter_receive_timeout_s)
        self.exporter_fallback_poll_s = (
            float(exporter_fallback_poll_s)
            if exporter_fallback_poll_s is not None
            else None
        )
        self.fallback_to_balatrobot = bool(fallback_to_balatrobot)
        self.log = log
        self._adapter = adapter or PlayerViewAdapter()
        self._receiver_factory = receiver_factory or (
            lambda config: PlayerViewStreamReceiver(config)
        )
        self.validate_exporter_freshness = bool(validate_exporter_freshness)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._in_flight = InFlightTransition(clock=self._clock)
        self._action_barrier = ActionBarrierFSM(clock=self._clock, log=self.log)
        self.in_flight_skipped_count = 0
        self.in_flight_timeout_count = 0
        self.in_flight_resync_count = 0
        self._receiver: Any | None = None
        self._receiver_error: str | None = None
        self._fallback_logged = False
        self._last_stale_reason: str | None = None
        self._last_rpc_gamestate: dict[str, Any] | None = None
        self._last_rpc_at: float | None = None
        self._latest_player_view: dict[str, Any] | None = None
        self._latest_view_source: str | None = None
        self._latest_view_accepted_at: float | None = None
        self._last_non_terminal_phase: str | None = None
        self._exporter_hold_active = False
        self._hold_seen = False
        self._hold_fallback_untrusted = False
        self.suppressed_nonterminal_game_over_count = 0
        self.fallback_count = 0
        self.exporter_count = 0
        self.last_recv_timing: dict[str, Any] = {}
        if self.state_source == STATE_SOURCE_EXPORTER:
            self._start_exporter_receiver()

    def _start_exporter_receiver(self) -> None:
        try:
            config_kwargs: dict[str, Any] = {
                "host": self.exporter_host,
                "port": self.exporter_port,
                "fallback_path": self.exporter_fallback_path,
            }
            if self.exporter_fallback_poll_s is not None:
                config_kwargs["fallback_poll_interval_s"] = self.exporter_fallback_poll_s
            config = CompanionStreamConfig(**config_kwargs)
            receiver = self._receiver_factory(config)
            if hasattr(receiver, "start"):
                receiver.start()
            self._receiver = receiver
        except Exception as exc:  # noqa: BLE001 - availability is reported safely
            self._receiver = None
            self._receiver_error = f"{type(exc).__name__}: {exc}"

    @property
    def receiver(self) -> Any | None:
        """Read-only access to the active loopback stream receiver."""
        return self._receiver

    @property
    def receiver_port(self) -> int | None:
        if self._receiver is None:
            return None
        try:
            return int(self._receiver.port)
        except Exception:  # noqa: BLE001
            return None

    @property
    def receiver_error(self) -> str | None:
        return self._receiver_error

    @property
    def latest_player_view(self) -> dict[str, Any] | None:
        """Latest accepted exporter PlayerView payload (no duplicate file read)."""
        return self._latest_player_view

    @property
    def in_flight(self) -> InFlightTransition:
        """Shared SM-1 in-flight transition tracker for explicit action hooks."""
        return self._in_flight

    @property
    def action_barrier(self) -> ActionBarrierFSM:
        """Action-Barrier FSM guarding consecutive mutating RPC dispatch."""
        return self._action_barrier

    @property
    def in_flight_active(self) -> bool:
        return self._in_flight.active

    @property
    def hold_active(self) -> bool:
        """True while the latest exporter state reports overlay/settings hold."""
        return self._exporter_hold_active

    @property
    def hold_untrusted(self) -> bool:
        """True when a post-hold RPC fallback is not safe for actions."""
        return self._hold_fallback_untrusted

    @property
    def hold_guard_active(self) -> bool:
        """Agent guard: block mutating dispatch until fresh exporter resume."""
        return self._exporter_hold_active or self._hold_fallback_untrusted

    def _note_exporter_hold_state(self, view: Mapping[str, Any] | None) -> bool:
        meta = view.get("fsd_meta") if isinstance(view, Mapping) else None
        if not isinstance(meta, Mapping):
            # Metadata-less exporter payloads cannot confirm resume; keep any
            # active hold/untrusted guard conservative.
            return self._exporter_hold_active
        hold = (
            meta.get("overlay_open") is True
            or meta.get("settings_paused") is True
        )
        if hold != self._exporter_hold_active:
            # Never replay a pre-pause/pre-resume cached frame across a hold
            # transition.
            self.invalidate_cached_view()
        self._exporter_hold_active = hold
        if hold:
            self._hold_seen = True
        else:
            # Fresh exporter state explicitly confirms resume.
            self._hold_fallback_untrusted = False
        return hold

    def mark_in_flight(
        self,
        action_name: str,
        from_phase: SessionPhase | str,
        expected_phases: SessionPhase | str | Iterable[SessionPhase | str],
        ttl_s: float = 5.0,
    ) -> None:
        """Arm an explicit post-action phase transition (agent execution hook).

        Call this immediately after issuing an RPC action (for example
        ``mark_in_flight("NextRound", "shop", ["blind_select"])``).  Subsequent
        :meth:`fetch` calls observe frames through SM-1's
        :class:`InFlightTransition`: stale frames outside the expected phase set
        (or transient mismatches) are skipped while waiting, and TTL expiry
        performs one bounded BalatroBot ``gamestate`` resync so the source can
        never wait forever.  Raises ``ValueError`` for invalid arguments and
        ``RuntimeError`` if an unexpired transition is already active.
        """
        self._in_flight.begin(
            action_name,
            from_phase,
            expected_phases,
            ttl_s=ttl_s,
        )

    def clear_in_flight(self) -> bool:
        """Cancel any pending in-flight transition; returns whether one was cleared."""
        return self._in_flight.clear()

    def invalidate_cached_view(self) -> bool:
        """Drop the cached exporter view after an action transition.

        Idle replay is only valid for an unchanged public state. After issuing
        an RPC action the next fetch must wait for a fresh frame (or RPC
        fallback) instead of immediately replaying the pre-action phase.
        """
        had_view = self._latest_player_view is not None
        self._latest_player_view = None
        self._latest_view_source = None
        self._latest_view_accepted_at = None
        return had_view

    def _receiver_client_alive(self) -> bool:
        """Return True when the receiver reports an active TCP exporter peer."""
        receiver = self._receiver
        if receiver is None:
            return False
        prune_fn = getattr(receiver, "prune_disconnected_clients", None)
        if callable(prune_fn):
            try:
                return int(prune_fn()) > 0
            except Exception:  # noqa: BLE001
                return False
        active_count = getattr(receiver, "active_client_count", None)
        if active_count is not None:
            try:
                return int(active_count) > 0
            except Exception:  # noqa: BLE001
                return False
        is_connected = getattr(receiver, "is_connected", None)
        if is_connected is not None:
            try:
                return bool(
                    is_connected() if callable(is_connected) else is_connected
                )
            except Exception:  # noqa: BLE001
                return False
        has_clients = getattr(receiver, "has_clients", None)
        if has_clients is not None:
            try:
                return bool(has_clients() if callable(has_clients) else has_clients)
            except Exception:  # noqa: BLE001
                return False
        return False

    def _receiver_cached_frame_age_s(self) -> float | None:
        """Return receiver-observed age of the latest frame when available."""
        receiver = self._receiver
        if receiver is None:
            return None
        age_fn = getattr(receiver, "last_frame_age_s", None)
        if not callable(age_fn):
            return None
        try:
            age = age_fn()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(age, bool) or not isinstance(age, (int, float)):
            return None
        if age != age or age in (float("inf"), float("-inf")):
            return None
        return max(0.0, float(age))

    def _cached_view_idle_replayable(self, cached_view: Any) -> bool:
        """True when the cached exporter view is eligible for idle reuse.

        Idle reuse applies only to active, consistent, TCP-backed public views.
        Terminal/inactive views, file-fallback views, and inconsistent
        transition views must wait for a fresh frame or resync instead.
        """
        if not isinstance(cached_view, Mapping):
            return False
        cached_phase = normalize_session_phase(cached_view.get("phase"))
        if cached_phase is None or cached_phase.value not in ACTIVE_RUN_PHASES:
            return False
        if exporter_inactive_phase(cached_view) is not None:
            return False
        if exporter_view_transition_inconsistency(cached_view) is not None:
            return False
        if self._hold_fallback_untrusted:
            return False
        cached_meta = cached_view.get("fsd_meta")
        if isinstance(cached_meta, Mapping) and (
            cached_meta.get("overlay_open") is True
            or cached_meta.get("settings_paused") is True
        ):
            return False
        if self._latest_view_accepted_at is not None:
            # Receiver heartbeat timestamps stay fresh on duplicate payloads;
            # also bound how long the source may reuse one accepted view.
            age_since_accept = float(self._clock()) - float(
                self._latest_view_accepted_at
            )
            if age_since_accept > EXPORTER_IDLE_REPLAY_MAX_AGE_S:
                # The exporter resends an unchanged public payload as a
                # lightweight TCP heartbeat; the receiver dedupes identical
                # frames (no queued fresh frame) but refreshes its frame-age
                # clock.  Treat a fresh receiver heartbeat from a live peer as
                # readiness-refresh proof so unchanged states keep serving the
                # cached public view instead of falling back to RPC forever.
                heartbeat_age = self._receiver_cached_frame_age_s()
                if heartbeat_age is None or heartbeat_age > EXPORTER_IDLE_REPLAY_MAX_AGE_S:
                    return False
                if not self._receiver_client_alive():
                    return False
        return self._latest_view_source in (None, "tcp", "unknown")

    def _resync_inconsistent_transition(
        self, initial_view: Mapping[str, Any], reason: str
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        """Drain toward the newest frame after a mixed-phase transition view.

        Returns ``(view, source_kind, None)`` on success, or
        ``(None, source_kind, reason)`` when no consistent frame arrives within
        the bounded transition resync window.
        """
        deadline = time.monotonic() + max(
            0.0,
            min(self.exporter_receive_timeout_s, EXPORTER_TRANSITION_RESYNC_MAX_S),
        )
        view: Mapping[str, Any] = initial_view
        reason_now: str | None = reason
        drained = 0
        while reason_now is not None:
            if drained >= EXPORTER_TRANSITION_RESYNC_MAX_FRAMES:
                break
            drained += 1
            remaining = max(0.0, deadline - time.monotonic())
            try:
                next_view = self._receiver.receive(timeout=0.0)
                if next_view is None and remaining > 0.0:
                    next_view = self._receiver.receive(timeout=remaining)
            except Exception as exc:  # noqa: BLE001
                return (
                    None,
                    "unknown",
                    "exporter transition resync failed: "
                    f"{type(exc).__name__}: {exc}",
                )
            if next_view is None:
                break
            view = next_view
            reason_now = exporter_view_transition_inconsistency(view)
        if reason_now is not None:
            return (
                None,
                "unknown",
                f"exporter transition inconsistency: {reason}",
            )
        source_kind = getattr(self._receiver, "last_source", None)
        if source_kind not in ("tcp", "file"):
            source_kind = "unknown"
        return dict(view), source_kind, None

    def _exporter_sample(
        self,
        *,
        receive_timeout_s: float | None = None,
        allow_cached_replay: bool = True,
    ) -> tuple[LiveStateSample | None, str | None, str | None]:
        if self._receiver is None:
            return None, self._receiver_error or "exporter receiver is not started", None
        replay_cached_view = False
        cached_view = self._latest_player_view
        can_replay_cached = (
            allow_cached_replay
            and self._cached_view_idle_replayable(cached_view)
        )
        requested_receive_timeout = (
            self.exporter_receive_timeout_s
            if receive_timeout_s is None
            else max(0.0, min(self.exporter_receive_timeout_s, float(receive_timeout_s)))
        )
        effective_receive_timeout = max(
            0.0,
            min(
                requested_receive_timeout,
                EXPORTER_RECEIVE_TIMEOUT_CAP_S,
            ),
        )
        idle_block_reason: str | None = None
        recv_wait_ms = 0.0
        json_parse_ms = 0.0
        resync_ms = 0.0
        translate_ms = 0.0

        def _capture_receiver_timing(elapsed_ms: float) -> None:
            nonlocal recv_wait_ms, json_parse_ms
            rt = getattr(self._receiver, "last_recv_timing", None)
            if isinstance(rt, Mapping):
                rw = rt.get("recv_wait_ms")
                jp = rt.get("json_parse_ms")
                if isinstance(rw, (int, float)) and not isinstance(rw, bool):
                    recv_wait_ms += max(0.0, float(rw))
                else:
                    recv_wait_ms += max(0.0, elapsed_ms)
                if isinstance(jp, (int, float)) and not isinstance(jp, bool):
                    json_parse_ms += max(0.0, float(jp))
            else:
                recv_wait_ms += max(0.0, elapsed_ms)

        try:
            if can_replay_cached:
                # Idle reuse for active phases: the exporter is change-driven
                # and intentionally suppresses duplicate frames when the board
                # has not changed (animations, highlight-only updates, or
                # consecutive polls). Fast-poll for a fresh frame first; only
                # reuse the cached public view when the TCP peer is still alive
                # and its latest frame is recent. Post-action transitions and
                # inconsistent/disconnected states take the fresh-wait/resync
                # path instead, preserving watchdog and stale-view rejection.
                t_r0 = time.perf_counter()
                view = self._receiver.receive(timeout=0.0)
                _capture_receiver_timing((time.perf_counter() - t_r0) * 1000.0)
                if view is None:
                    grace = min(
                        max(0.0, effective_receive_timeout),
                        EXPORTER_ROUND_EVAL_FAST_POLL_S,
                    )
                    if grace > 0.0:
                        t_r1 = time.perf_counter()
                        view = self._receiver.receive(timeout=grace)
                        _capture_receiver_timing((time.perf_counter() - t_r1) * 1000.0)
                if view is None:
                    if not self._receiver_client_alive():
                        idle_block_reason = (
                            "no new PlayerView received before timeout "
                            "(exporter TCP client disconnected)"
                        )
                    else:
                        age = self._receiver_cached_frame_age_s()
                        if (
                            age is not None
                            and age > EXPORTER_IDLE_REPLAY_MAX_AGE_S
                        ):
                            idle_block_reason = (
                                "exporter cached view stale: "
                                f"last frame age {age:.3f}s > "
                                f"{EXPORTER_IDLE_REPLAY_MAX_AGE_S:.1f}s"
                            )
                        else:
                            view = copy.deepcopy(dict(cached_view))
                            replay_cached_view = True
            else:
                t_r0 = time.perf_counter()
                view = self._receiver.receive(timeout=effective_receive_timeout)
                _capture_receiver_timing((time.perf_counter() - t_r0) * 1000.0)
        except Exception as exc:  # noqa: BLE001
            self.last_recv_timing = {
                "recv_wait_ms": round(recv_wait_ms, 3),
                "json_parse_ms": round(json_parse_ms, 3),
                "translate_ms": 0.0,
                "resync_ms": 0.0,
                "source": "error",
            }
            return None, f"{type(exc).__name__}: {exc}", None
        if view is None:
            self.last_recv_timing = {
                "recv_wait_ms": round(recv_wait_ms, 3),
                "json_parse_ms": round(json_parse_ms, 3),
                "translate_ms": 0.0,
                "resync_ms": 0.0,
                "source": "timeout",
            }
            return None, idle_block_reason or "no new PlayerView received before timeout", None
        source_kind = getattr(self._receiver, "last_source", None)
        if replay_cached_view:
            source_kind = (
                self._latest_view_source
                if self._latest_view_source in ("tcp", "unknown")
                else "tcp"
            )
        if source_kind not in ("tcp", "file"):
            source_kind = "unknown"

        inconsistency = exporter_view_transition_inconsistency(view)
        if inconsistency is not None:
            # Never cache/replay a mixed-phase frame; drop the old cached view
            # and resynchronize to the newest consistent frame or RPC state.
            self._latest_player_view = None
            self._latest_view_source = None
            self._latest_view_accepted_at = None
            t_resync0 = time.perf_counter()
            resynced, resync_source_kind, resync_reason = (
                self._resync_inconsistent_transition(view, inconsistency)
            )
            resync_ms = max(0.0, (time.perf_counter() - t_resync0) * 1000.0)
            if resynced is None:
                self.last_recv_timing = {
                    "recv_wait_ms": round(recv_wait_ms, 3),
                    "json_parse_ms": round(json_parse_ms, 3),
                    "translate_ms": 0.0,
                    "resync_ms": round(resync_ms, 3),
                    "source": str(resync_source_kind or "unknown"),
                }
                return None, resync_reason, resync_source_kind
            view = resynced
            source_kind = resync_source_kind
            replay_cached_view = False

        if isinstance(view, Mapping) and exporter_game_over_is_nonterminal(view):
            fallback_phase = self._last_non_terminal_phase or "selecting_hand"
            repaired_view = dict(view)
            repaired_view["phase"] = fallback_phase
            self.suppressed_nonterminal_game_over_count += 1
            view = repaired_view
        self._note_exporter_hold_state(view if isinstance(view, Mapping) else None)
        t_tr0 = time.perf_counter()
        try:
            snapshot, mask = self._adapter.translate(view)
        except Exception as exc:  # noqa: BLE001
            translate_ms = max(0.0, (time.perf_counter() - t_tr0) * 1000.0)
            self.last_recv_timing = {
                "recv_wait_ms": round(recv_wait_ms, 3),
                "json_parse_ms": round(json_parse_ms, 3),
                "translate_ms": round(translate_ms, 3),
                "resync_ms": round(resync_ms, 3),
                "source": str(source_kind),
            }
            return None, f"PlayerView translation failed: {type(exc).__name__}: {exc}", source_kind
        translate_ms = max(0.0, (time.perf_counter() - t_tr0) * 1000.0)
        self.last_recv_timing = {
            "recv_wait_ms": round(recv_wait_ms, 3),
            "json_parse_ms": round(json_parse_ms, 3),
            "translate_ms": round(translate_ms, 3),
            "resync_ms": round(resync_ms, 3),
            "source": "cached_replay" if replay_cached_view else str(source_kind),
        }
        gamestate = exporter_view_to_gamestate(view, snapshot)
        view_copy = dict(view) if isinstance(view, Mapping) else {}
        fsd_meta = extract_fsd_meta(view_copy)
        snapshot_phase = str(snapshot.get("phase") or "")
        if (
            snapshot_phase in ACTIVE_RUN_PHASES
            and exporter_inactive_phase(view_copy) is None
        ):
            self._last_non_terminal_phase = snapshot_phase
        return (
            LiveStateSample(
                gamestate=gamestate,
                snapshot=snapshot,
                mask=mask,
                source=STATE_SOURCE_EXPORTER,
                player_view=view_copy,
                fsd_meta=fsd_meta,
                cached_replay=replay_cached_view,
            ),
            None,
            source_kind,
        )

    def _rpc_sample(
        self,
        *,
        fallback_used: bool = False,
        fallback_reason: str | None = None,
        gamestate: Mapping[str, Any] | None = None,
        from_cache: bool = False,
    ) -> LiveStateSample:
        rpc_wait_ms = 0.0
        if gamestate is not None:
            state_obj: Any = gamestate
        else:
            if self.client is None:
                raise LiveStateUnavailableError(
                    "balatrobot client is required for RPC state source/fallback"
                )
            t_rpc0 = time.perf_counter()
            state_obj = self.client.gamestate()
            rpc_wait_ms = max(0.0, (time.perf_counter() - t_rpc0) * 1000.0)
            from_cache = False
        self.last_recv_timing = {
            "recv_wait_ms": round(rpc_wait_ms, 3),
            "json_parse_ms": 0.0,
            "translate_ms": 0.0,
            "resync_ms": 0.0,
            "source": "rpc_cache" if from_cache else "rpc",
        }
        if not isinstance(state_obj, Mapping):
            raise LiveStateError("BalatroBot gamestate did not return a JSON object")
        state_dict = dict(state_obj)
        self._last_rpc_gamestate = state_dict
        if not from_cache:
            self._last_rpc_at = time.monotonic()
        hold_untrusted = False
        if self.state_source == STATE_SOURCE_EXPORTER and (
            self._exporter_hold_active or self._hold_fallback_untrusted
        ):
            # Fail closed after a pause/overlay hold when the exporter falls
            # back to metadata-less RPC state: the agent must not dispatch
            # mutating actions until fresh exporter state confirms resume.
            self._hold_fallback_untrusted = True
            hold_untrusted = True
            self.invalidate_cached_view()
        return LiveStateSample(
            gamestate=state_dict,
            snapshot=None,
            mask=None,
            source=STATE_SOURCE_BALATROBOT,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            hold_untrusted=hold_untrusted,
        )

    def _validate_exporter_sample(
        self, sample: LiveStateSample, source_kind: str
    ) -> tuple[str | None, dict[str, Any] | None, bool]:
        if not self.validate_exporter_freshness or sample.player_view is None:
            return None, None, False
        reference: dict[str, Any] | None = None
        fetched: dict[str, Any] | None = None
        used_cache = False
        recent_cached = (
            self._last_rpc_gamestate is not None
            and self._last_rpc_at is not None
            and (time.monotonic() - self._last_rpc_at) <= EXPORTER_FRESHNESS_CACHE_S
        )
        if source_kind == "file" and self.client is not None and not recent_cached:
            # Fallback files can survive across runs/phases; actively compare
            # against a fresh BalatroBot public state before trusting them.
            # Reuse a <=2s cached RPC reference so 4Hz file polling does not
            # issue an extra gamestate RPC per file sample, but still apply
            # strict mismatch validation for every file-source sample.
            try:
                candidate = self.client.gamestate()
            except Exception:  # noqa: BLE001 - validation RPC failure is non-fatal
                candidate = None
            if isinstance(candidate, Mapping):
                fetched = dict(candidate)
                self._last_rpc_gamestate = fetched
                self._last_rpc_at = time.monotonic()
                reference = fetched
        if reference is None and recent_cached:
            reference = self._last_rpc_gamestate
            used_cache = True
        if reference is None and self._last_rpc_gamestate is not None:
            recent = (
                self._last_rpc_at is not None
                and (time.monotonic() - self._last_rpc_at) <= EXPORTER_FRESHNESS_CACHE_S
            )
            if recent:
                reference = self._last_rpc_gamestate
                used_cache = True
        fallback_ref = fetched if fetched is not None else (reference if used_cache else None)
        if reference is None:
            return None, fallback_ref, used_cache
        rpc_ctx = _rpc_state_context(reference)
        if rpc_ctx is None:
            return None, fallback_ref, used_cache
        view = sample.player_view
        snapshot = sample.snapshot or {}
        exporter_ctx = _exporter_state_context(view, snapshot)
        strict = source_kind == "file" or fetched is not None
        if strict:
            # Fallback files are untrusted across runs: require exact public
            # phase/ante/round equality with the RPC reference.
            reason = _strict_mismatch_reason(rpc_ctx, exporter_ctx)
        else:
            transient = _exporter_transient_mismatch_reason(
                view, snapshot, exporter_ctx.phase
            )
            if transient is not None:
                reason = (
                    f"exporter state stale: phase={exporter_ctx.label} "
                    f"ante={exporter_ctx.ante} round={exporter_ctx.round} "
                    f"({transient})"
                )
            else:
                reason = _stale_transition_reason(rpc_ctx, exporter_ctx)
        return reason, fallback_ref, used_cache

    def _invalidate_rpc_reference_after_exporter_accept(
        self, sample: LiveStateSample, source_kind: str
    ) -> None:
        """Drop a pre-transition RPC reference once a fresher TCP view is accepted.

        Otherwise a <=2s cached RPC state (e.g. shop) would keep rejecting a
        legitimate later cached replay across a valid SM-1 transition such as
        shop -> blind_select -> selecting_hand.
        """
        if source_kind == "file" or sample.player_view is None:
            return
        if self._last_rpc_gamestate is None:
            return
        rpc_ctx = _rpc_state_context(self._last_rpc_gamestate)
        if rpc_ctx is None:
            return
        exporter_ctx = _exporter_state_context(
            sample.player_view, sample.snapshot or {}
        )
        if (
            exporter_ctx.phase,
            exporter_ctx.ante,
            exporter_ctx.round,
        ) != (rpc_ctx.phase, rpc_ctx.ante, rpc_ctx.round):
            self._last_rpc_gamestate = None
            self._last_rpc_at = None

    def _handle_stale_exporter_sample(
        self,
        stale_reason: str,
        fetched_rpc: Mapping[str, Any] | None,
        from_cache: bool,
    ) -> LiveStateSample:
        if self.fallback_to_balatrobot:
            if self._last_stale_reason != stale_reason and self.log is not None:
                self.log(
                    f"[live-state] {stale_reason}; "
                    "using balatrobot RPC state source"
                )
            self._last_stale_reason = stale_reason
            self._fallback_logged = True
            self.fallback_count += 1
            return self._rpc_sample(
                fallback_used=True,
                fallback_reason=stale_reason,
                gamestate=fetched_rpc,
                from_cache=from_cache,
            )
        raise LiveStateUnavailableError(
            f"exporter state source stale: {stale_reason}"
        )

    def _commit_exporter_sample(
        self, sample: LiveStateSample, source_kind: str
    ) -> LiveStateSample:
        if self._fallback_logged and self.log is not None:
            self.log("[live-state] exporter state source recovered")
        self._fallback_logged = False
        self._last_stale_reason = None
        self._invalidate_rpc_reference_after_exporter_accept(sample, source_kind)
        self._latest_player_view = sample.player_view
        self._latest_view_source = source_kind
        if not sample.cached_replay:
            self._latest_view_accepted_at = float(self._clock())
        self.exporter_count += 1
        return sample

    def _fetch_once(self) -> LiveStateSample:
        if self.state_source == STATE_SOURCE_EXPORTER:
            sample, reason, source_kind = self._exporter_sample()
            if sample is not None:
                kind = source_kind or "unknown"
                stale_reason, fetched_rpc, from_cache = self._validate_exporter_sample(
                    sample, kind
                )
                if stale_reason is not None:
                    return self._handle_stale_exporter_sample(
                        stale_reason, fetched_rpc, from_cache
                    )
                return self._commit_exporter_sample(sample, kind)
            reason = reason or "exporter unavailable"
            if self.fallback_to_balatrobot:
                if not self._fallback_logged and self.log is not None:
                    self.log(
                        f"[live-state] exporter state unavailable ({reason}); "
                        "falling back to balatrobot RPC state source"
                    )
                self._fallback_logged = True
                self.fallback_count += 1
                return self._rpc_sample(fallback_used=True, fallback_reason=reason)
            raise LiveStateUnavailableError(f"exporter state source unavailable: {reason}")
        return self._rpc_sample()

    def _in_flight_remaining_s(self) -> float:
        expires_at = self._in_flight.expires_at
        if expires_at is None:
            return 0.0
        return max(0.0, expires_at - float(self._clock()))

    def _capture_in_flight_details(
        self,
    ) -> tuple[str | None, str | None, tuple[str, ...]]:
        from_phase = self._in_flight.from_phase
        return (
            self._in_flight.action_name,
            from_phase.value if from_phase is not None else None,
            tuple(sorted(phase.value for phase in self._in_flight.expected_phases)),
        )

    def _in_flight_observation(
        self, sample: LiveStateSample
    ) -> tuple[Any, dict[str, Any]]:
        if sample.source == STATE_SOURCE_EXPORTER:
            view = sample.player_view if isinstance(sample.player_view, Mapping) else {}
            snapshot = (
                dict(sample.snapshot) if isinstance(sample.snapshot, Mapping) else {}
            )
            raw_phase = (
                snapshot.get("phase")
                or view.get("phase")
                or sample.gamestate.get("phase")
            )
            phase = normalize_session_phase(raw_phase)
            inactive_phase = exporter_inactive_phase(view)
            if inactive_phase is not None and phase is not SessionPhase.GAME_OVER:
                phase = SessionPhase(inactive_phase)
            if phase is SessionPhase.SELECTING_HAND:
                hands_left = _optional_state_hands_left(view, snapshot)
                hand = snapshot.get("hand")
                if (
                    isinstance(hand, (list, tuple))
                    and len(hand) == 0
                    and (hands_left is None or hands_left > 0)
                ):
                    # Synthetic/partial fixtures omit drawn cards while the
                    # hand budget is still live; SM-1 otherwise treats an
                    # explicit empty hand as a transient mismatch.
                    snapshot.pop("hand", None)
            if phase is not None:
                snapshot["phase"] = phase.value
            return (phase if phase is not None else raw_phase, snapshot)
        gamestate = sample.gamestate if isinstance(sample.gamestate, Mapping) else {}
        phase = _rpc_run_phase(gamestate)
        raw_phase = gamestate.get("state") or gamestate.get("phase")
        snapshot: dict[str, Any] = {}
        if phase is not None:
            snapshot["phase"] = phase.value
        elif raw_phase is not None:
            snapshot["phase"] = raw_phase
        current_round = gamestate.get("current_round")
        if isinstance(current_round, Mapping) and "hands_left" in current_round:
            snapshot["hands_left"] = current_round.get("hands_left")
        elif "hands_left" in gamestate:
            snapshot["hands_left"] = gamestate.get("hands_left")
        if isinstance(gamestate.get("hand"), (list, tuple)):
            snapshot["hand"] = gamestate.get("hand")
        return (phase if phase is not None else raw_phase, snapshot)

    def _sleep_in_flight_retry(self) -> None:
        remaining = self._in_flight_remaining_s()
        if remaining <= 0.0:
            return
        time.sleep(min(remaining, IN_FLIGHT_RETRY_SLEEP_S))

    def _recover_after_in_flight_timeout(
        self,
        details: tuple[str | None, str | None, tuple[str, ...]],
        *,
        cause: str,
    ) -> LiveStateSample:
        action_name, from_phase, expected = details
        self.in_flight_timeout_count += 1
        reason = (
            "in-flight transition timed out: "
            f"action={action_name or 'unknown'} from={from_phase or 'unknown'} "
            f"expected={list(expected)} ({cause})"
        )
        # Drop cached stale exporter state so recovery cannot replay the old
        # pre-action frame, and force a fresh RPC reference.
        self._latest_player_view = None
        self._latest_view_source = None
        self._latest_view_accepted_at = None
        self._last_rpc_gamestate = None
        self._last_rpc_at = None
        if self.state_source == STATE_SOURCE_EXPORTER and not self.fallback_to_balatrobot:
            raise LiveStateUnavailableError(
                f"{reason}; balatrobot RPC fallback disabled"
            )
        if self.client is None:
            raise LiveStateUnavailableError(
                f"{reason}; balatrobot client unavailable"
            )
        if self.log is not None:
            self.log(f"[live-state] {reason}; forcing balatrobot RPC resync")
        is_exporter_fallback = self.state_source == STATE_SOURCE_EXPORTER
        if is_exporter_fallback:
            self._fallback_logged = True
            self._last_stale_reason = reason
            self.fallback_count += 1
        sample = self._rpc_sample(
            fallback_used=is_exporter_fallback,
            fallback_reason=reason if is_exporter_fallback else None,
        )
        rpc_phase = _rpc_run_phase(sample.gamestate)
        if rpc_phase is not None and rpc_phase.value in ACTIVE_RUN_PHASES:
            self._last_non_terminal_phase = rpc_phase.value
        self.in_flight_resync_count += 1
        return sample

    def _fetch_while_in_flight(self) -> LiveStateSample:
        remaining_initial = self._in_flight_remaining_s()
        receive_cap = min(
            max(self.exporter_receive_timeout_s, 0.0),
            max(remaining_initial, 0.0),
            IN_FLIGHT_HARD_RECEIVE_CAP_S,
        )
        hard_deadline = (
            time.monotonic()
            + max(remaining_initial, 0.0)
            + receive_cap
            + IN_FLIGHT_HARD_BOUND_MARGIN_S
        )
        while self._in_flight.active:
            remaining = self._in_flight_remaining_s()
            if remaining <= 0.0:
                details = self._capture_in_flight_details()
                self._in_flight.observe(None, None)
                return self._recover_after_in_flight_timeout(
                    details, cause="ttl_expired"
                )
            if time.monotonic() >= hard_deadline:
                details = self._capture_in_flight_details()
                self._in_flight.clear()
                return self._recover_after_in_flight_timeout(
                    details, cause="safety_bound"
                )
            if self.state_source == STATE_SOURCE_BALATROBOT:
                sample = self._rpc_sample()
                details = self._capture_in_flight_details()
                status = self._in_flight.observe(
                    *self._in_flight_observation(sample)
                )
                if status is InFlightStatus.MATCHED:
                    return sample
                if status is InFlightStatus.TIMED_OUT:
                    return self._recover_after_in_flight_timeout(
                        details, cause="ttl_expired"
                    )
                self.in_flight_skipped_count += 1
                self._sleep_in_flight_retry()
                continue
            sample, _reason, source_kind = self._exporter_sample(
                receive_timeout_s=min(
                    self.exporter_receive_timeout_s,
                    max(remaining, 0.0),
                    IN_FLIGHT_HARD_RECEIVE_CAP_S,
                ),
                allow_cached_replay=False,
            )
            if sample is None:
                # Wait for a fresh expected-phase frame rather than falling
                # back to RPC mid-transition; TTL expiry performs the single
                # bounded forced RPC resync.
                self._sleep_in_flight_retry()
                continue
            details = self._capture_in_flight_details()
            status = self._in_flight.observe(*self._in_flight_observation(sample))
            if status is InFlightStatus.MATCHED:
                kind = source_kind or "unknown"
                stale_reason, fetched_rpc, from_cache = self._validate_exporter_sample(
                    sample, kind
                )
                if stale_reason is not None:
                    return self._handle_stale_exporter_sample(
                        stale_reason, fetched_rpc, from_cache
                    )
                return self._commit_exporter_sample(sample, kind)
            if status is InFlightStatus.TIMED_OUT:
                return self._recover_after_in_flight_timeout(
                    details, cause="ttl_expired"
                )
            # WAITING: stale pre-action frame skipped safely (not cached/counted).
            self.in_flight_skipped_count += 1
            self._sleep_in_flight_retry()
        return self._fetch_once()

    def fetch(self) -> LiveStateSample:
        """Fetch the next public state sample.

        BalatroBot RPC transport/protocol errors propagate unchanged so the
        agent's existing disconnect/retry handling is preserved.  When an
        explicit in-flight transition is armed via :meth:`mark_in_flight`,
        fetch waits for the expected phase, skips stale frames, and performs a
        single bounded RPC resync on TTL expiry.
        """
        if self._in_flight.active:
            return self._fetch_while_in_flight()
        if self._action_barrier.is_blocking and self.state_source == STATE_SOURCE_EXPORTER:
            # While the action barrier is awaiting commit/settle, wait up to one
            # full exporter push tick per poll and never replay the stale
            # pre-action view or fall back to RPC prematurely. Once action_rpc
            # has already returned, bound AWAITING_COMMIT waits for a genuinely
            # missing/dropped frame to EXPORTER_POST_RPC_COMMIT_TIMEOUT_S so an
            # idle post-action board never stalls for the full 3.0s watchdog.
            poll_timeout_s = min(
                max(self.exporter_receive_timeout_s, 0.0),
                BARRIER_POLL_RECEIVE_TIMEOUT_S,
            )
            barrier_commit_timeout_s = float(
                getattr(self._action_barrier, "commit_timeout_s", 3.0)
            )
            barrier_settle_timeout_s = float(
                getattr(self._action_barrier, "settle_timeout_s", 5.0)
            )
            is_awaiting_settle = (
                self._action_barrier.state is BarrierState.AWAITING_SETTLE
            )
            max_wait_s = (
                barrier_settle_timeout_s
                if is_awaiting_settle
                else min(barrier_commit_timeout_s, EXPORTER_POST_RPC_COMMIT_TIMEOUT_S)
            )
            max_wait_s = max(max_wait_s, 0.0)
            barrier_clock = getattr(self._action_barrier, "_clock", time.monotonic)
            deadline = time.monotonic() + max_wait_s + IN_FLIGHT_HARD_BOUND_MARGIN_S
            reason: str | None = None
            post_rpc_bound_reason = (
                "no new PlayerView received before timeout "
                f"(post-RPC {max_wait_s:.2f}s bound)"
            )
            for _ in range(BARRIER_POLL_MAX_ITERATIONS):
                sample, reason, source_kind = self._exporter_sample(
                    receive_timeout_s=poll_timeout_s,
                    allow_cached_replay=False,
                )
                if sample is not None:
                    kind = source_kind or "unknown"
                    obs = (
                        sample.snapshot
                        if isinstance(sample.snapshot, Mapping)
                        else sample.gamestate
                    )
                    prev_barrier_state = self._action_barrier.state
                    self._action_barrier.observe(obs, sample.fsd_meta, source=kind)
                    if (
                        prev_barrier_state is BarrierState.AWAITING_COMMIT
                        and self._action_barrier.state is BarrierState.AWAITING_COMMIT
                    ):
                        # Stale pre-action frame was rejected by the barrier; do
                        # not cache or return it. Keep polling within the bound.
                        anchor = getattr(self._action_barrier, "anchor", None)
                        if (
                            anchor is not None
                            and max_wait_s < barrier_commit_timeout_s
                            and (float(barrier_clock()) - float(anchor.started_at))
                            >= max_wait_s
                        ):
                            if self.fallback_to_balatrobot:
                                return self._rpc_sample(
                                    fallback_used=True,
                                    fallback_reason=post_rpc_bound_reason,
                                )
                            raise LiveStateUnavailableError(
                                "exporter state source unavailable: "
                                f"{post_rpc_bound_reason}"
                            )
                        remaining_s = deadline - time.monotonic()
                        if remaining_s <= 0.0:
                            break
                        time.sleep(min(IN_FLIGHT_RETRY_SLEEP_S, remaining_s))
                        continue
                    if self._action_barrier.state is not BarrierState.RECOVERING:
                        return self._commit_exporter_sample(sample, kind)
                    return sample
                if self._action_barrier.state in (
                    BarrierState.AWAITING_COMMIT,
                    BarrierState.AWAITING_SETTLE,
                ):
                    self._action_barrier.observe(
                        None, None, source=STATE_SOURCE_EXPORTER
                    )
                if self._action_barrier.state is BarrierState.RECOVERING:
                    if self.fallback_to_balatrobot:
                        return self._rpc_sample(
                            fallback_used=True,
                            fallback_reason=reason or "action barrier recovering",
                        )
                    raise LiveStateUnavailableError(
                        "exporter state source unavailable: "
                        f"{reason or 'action barrier recovering'}"
                    )
                if not self._action_barrier.is_blocking:
                    return self._fetch_once()
                if self._action_barrier.state is BarrierState.AWAITING_COMMIT:
                    anchor = getattr(self._action_barrier, "anchor", None)
                    if (
                        anchor is not None
                        and max_wait_s < barrier_commit_timeout_s
                        and (float(barrier_clock()) - float(anchor.started_at))
                        >= max_wait_s
                    ):
                        if self.fallback_to_balatrobot:
                            return self._rpc_sample(
                                fallback_used=True,
                                fallback_reason=post_rpc_bound_reason,
                            )
                        raise LiveStateUnavailableError(
                            "exporter state source unavailable: "
                            f"{post_rpc_bound_reason}"
                        )
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0.0:
                    break
                # Avoid busy-spinning when a mock receiver or closed socket
                # returns None immediately without blocking for poll_timeout_s.
                time.sleep(min(IN_FLIGHT_RETRY_SLEEP_S, remaining_s))
            if self._action_barrier.state is BarrierState.RECOVERING:
                if self.fallback_to_balatrobot:
                    return self._rpc_sample(
                        fallback_used=True,
                        fallback_reason=reason or "action barrier recovering",
                    )
                raise LiveStateUnavailableError(
                    "exporter state source unavailable: "
                    f"{reason or 'action barrier recovering'}"
                )
            if not self._action_barrier.is_blocking:
                return self._fetch_once()
            if self.fallback_to_balatrobot:
                return self._rpc_sample(
                    fallback_used=True,
                    fallback_reason=(
                        post_rpc_bound_reason
                        if (
                            self._action_barrier.state is BarrierState.AWAITING_COMMIT
                            and max_wait_s < barrier_commit_timeout_s
                        )
                        else (reason or "action barrier poll deadline exhausted")
                    ),
                )
            raise LiveStateUnavailableError(
                "exporter state source unavailable: "
                f"{reason or 'action barrier poll deadline exhausted'}"
            )
        return self._fetch_once()

    def close(self) -> None:
        if self._receiver is not None:
            try:
                self._receiver.close()
            except Exception as _exc:  # noqa: BLE001 - best-effort cleanup
                _LOG.debug("suppressed non-fatal error at L1768: %s", _exc)
            self._receiver = None

    def __enter__(self) -> LiveStateSource:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
