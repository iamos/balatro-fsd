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
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
)
from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter, extract_fsd_meta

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
# Bounded post-action/transition resync when an inconsistent frame is observed
# (for example blind_select with already-drawn hand cards).
EXPORTER_TRANSITION_RESYNC_MAX_S = 0.25
EXPORTER_TRANSITION_RESYNC_MAX_FRAMES = 4

# Public PlayerView phase -> raw gamestate-like uppercase state used by the
# agent loop (MENU/UNKNOWN handling, packaging, and terminal detection).
_EXPORTER_RAW_STATES = {
    "blind_select": "BLIND_SELECT",
    "selecting_hand": "SELECTING_HAND",
    "round_eval": "ROUND_EVAL",
    "shop": "SHOP",
    "pack_opening": "SMODS_BOOSTER_OPENED",
    "game_over": "GAME_OVER",
}
_RAW_TO_EXPORTER_PHASE = {
    raw: phase for phase, raw in _EXPORTER_RAW_STATES.items()
}
_RAW_TO_EXPORTER_PHASE.update(
    {
        "BOOSTER_OPENED": "pack_opening",
        "PACK_OPENING": "pack_opening",
        "TAROT_PACK": "pack_opening",
        "PLANET_PACK": "pack_opening",
        "SPECTRAL_PACK": "pack_opening",
        "STANDARD_PACK": "pack_opening",
        "BUFFOON_PACK": "pack_opening",
        "GAME_WON": "game_over",
    }
)
_ACTIVE_EXPORTER_PHASES = frozenset(
    {"blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"}
)
# Explicit non-run states emitted in fsd_meta.inactive_phase by the exporter.
_INACTIVE_EXPORTER_PHASE_TO_STATE = {
    "menu": "MENU",
    "splash": "SPLASH",
}
# Coarse public progression order inside one ante/round. pack_opening shares
# rank with shop so a valid pack session is never rejected as regressing shop.
# shop/pack_opening -> blind_select is a legitimate same-(ante,round) wrap
# when NextRound is executed (Balatro increments round only at SelectBlind);
# that wrap is handled explicitly in _stale_exporter_reason instead of a
# simple rank comparison.
_PHASE_PROGRESS = {
    "blind_select": 0,
    "selecting_hand": 1,
    "round_eval": 2,
    "shop": 3,
    "pack_opening": 3,
    "game_over": 4,
}
_SAME_ROUND_WRAP_TO_BLIND_SELECT = frozenset({"shop", "pack_opening"})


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
            if str(snapshot.get("phase") or "") != "game_over":
                return False
            hands = _optional_state_int(snapshot.get("hands_left"))
            return hands is not None and hands > 0
        return False
    phase = str(view.get("phase") or "")
    if not phase and isinstance(snapshot, Mapping):
        phase = str(snapshot.get("phase") or "")
    if phase != "game_over":
        return False
    hands = _optional_state_hands_left(view, snapshot)
    if hands is not None and hands > 0:
        return True
    meta = view.get("fsd_meta")
    if isinstance(meta, Mapping) and meta.get("terminal_state") is False:
        return True
    raw_state = str(view.get("state") or view.get("raw_state") or "").strip().upper()
    if raw_state and raw_state not in ("GAME_OVER", "GAME_WON"):
        return True
    return False


def exporter_view_transition_inconsistency(
    view: Mapping[str, Any] | None,
) -> str | None:
    """Return a reason when an exporter view mixes two adjacent phases.

    During the SelectBlind transition Balatro can briefly expose
    ``phase=blind_select`` after the next round's hand cards have already been
    drawn. Acting on that stale phase would issue SelectBlind/SkipBlind while
    the game is already in SELECTING_HAND. The view must be resynchronized
    rather than trusted or cached.
    """
    if not isinstance(view, Mapping):
        return None
    phase = str(view.get("phase") or "").strip()
    if phase != "blind_select":
        return None
    hand = view.get("hand")
    if isinstance(hand, (list, tuple)) and len(hand) > 0:
        return f"blind_select phase with {len(hand)} drawn hand card(s)"
    meta = view.get("fsd_meta")
    if isinstance(meta, Mapping):
        hand_cards_n = _optional_state_int(meta.get("hand_cards_n"))
        if hand_cards_n is not None and hand_cards_n > 0:
            return (
                "blind_select phase with "
                f"fsd_meta.hand_cards_n={hand_cards_n}"
            )
    return None


def _exporter_state_freshness(
    view: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> tuple[int | None, int | None, int, str]:
    phase = str(view.get("phase") or snapshot.get("phase") or "selecting_hand")
    if phase == "game_over" and exporter_game_over_is_nonterminal(view, snapshot):
        phase = "selecting_hand"
    game = view.get("game")
    game_map = game if isinstance(game, Mapping) else {}
    ante = _optional_state_int(snapshot.get("ante", game_map.get("ante")))
    round_num = _optional_state_int(snapshot.get("round", game_map.get("round")))
    rank = _PHASE_PROGRESS.get(phase, 0)
    return ante, round_num, rank, phase


def _rpc_state_freshness(
    gamestate: Mapping[str, Any],
) -> tuple[int | None, int | None, int, str] | None:
    raw = str(gamestate.get("state") or gamestate.get("phase") or "").strip()
    if not raw:
        return None
    upper = raw.upper()
    if upper in ("MENU", "UNKNOWN"):
        return None
    phase = _RAW_TO_EXPORTER_PHASE.get(upper)
    if phase is None:
        low = raw.lower()
        if low in _PHASE_PROGRESS:
            phase = low
        else:
            return None
    ante_raw = gamestate.get("ante_num")
    if ante_raw is None:
        ante_raw = gamestate.get("ante")
    round_raw = gamestate.get("round_num")
    if round_raw is None:
        raw_round = gamestate.get("round")
        if not isinstance(raw_round, Mapping):
            round_raw = raw_round
    ante = _optional_state_int(ante_raw)
    round_num = _optional_state_int(round_raw)
    rank = _PHASE_PROGRESS.get(phase, 0)
    return ante, round_num, rank, phase


def _stale_exporter_reason(
    exporter_key: tuple[int | None, int | None, int, str],
    rpc_key: tuple[int | None, int | None, int, str],
) -> str | None:
    ea, er, e_rank, e_phase = exporter_key
    ra, rr, r_rank, r_phase = rpc_key
    if ea is not None and ra is not None and ea != ra:
        if ea > ra:
            return None
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} is older than "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    if er is not None and rr is not None and er != rr:
        if er > rr:
            return None
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} is older than "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    # A stale terminal snapshot must not mask an active BalatroBot state.
    if e_phase == "game_over" and r_phase != "game_over":
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} is older than "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    if e_rank < r_rank:
        # NextRound in shop/pack transitions to blind_select without yet
        # incrementing (ante, round); this is forward progress, not regression.
        # Genuine regressions (e.g. selecting_hand vs shop, or blind_select vs
        # selecting_hand) still fall through to the stale reason below.
        if e_phase == "blind_select" and r_phase in _SAME_ROUND_WRAP_TO_BLIND_SELECT:
            return None
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} is older than "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    return None


def _mismatched_exporter_reason(
    exporter_key: tuple[int | None, int | None, int, str],
    rpc_key: tuple[int | None, int | None, int, str],
) -> str | None:
    """Strict mismatch check for untrusted fallback files vs a fresh RPC state."""
    ea, er, _e_rank, e_phase = exporter_key
    ra, rr, _r_rank, r_phase = rpc_key
    if ea is not None and ra is not None and ea != ra:
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} does not match "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    if er is not None and rr is not None and er != rr:
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} does not match "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
    if e_phase != r_phase:
        return (
            f"exporter state stale: phase={e_phase} ante={ea} round={er} does not match "
            f"balatrobot phase={r_phase} ante={ra} round={rr}"
        )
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
    normalized = raw.strip().lower()
    return normalized if normalized in _INACTIVE_EXPORTER_PHASE_TO_STATE else None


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
    phase = str(view.get("phase") or snapshot.get("phase") or "selecting_hand")
    if phase == "game_over" and exporter_game_over_is_nonterminal(view, snapshot):
        phase = "selecting_hand"
    run = view.get("run")
    raw_won = bool(snapshot.get("won"))
    if isinstance(run, Mapping) and "won" in run:
        raw_won = bool(run.get("won"))
    if phase == "game_over":
        win_verified = view.get("win_verified")
        if win_verified is None:
            win_verified = view.get("won_verified")
        won = raw_won and win_verified is True
        state = "GAME_WON" if won else "GAME_OVER"
    else:
        won = raw_won
        inactive_phase = exporter_inactive_phase(view)
        if inactive_phase is not None:
            phase = inactive_phase
            state = _INACTIVE_EXPORTER_PHASE_TO_STATE[inactive_phase]
        else:
            state = _EXPORTER_RAW_STATES.get(phase, phase.upper())
    return {"state": state, "phase": phase, "won": won}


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
        self._receiver: Any | None = None
        self._receiver_error: str | None = None
        self._fallback_logged = False
        self._last_stale_reason: str | None = None
        self._last_rpc_gamestate: dict[str, Any] | None = None
        self._last_rpc_at: float | None = None
        self._latest_player_view: dict[str, Any] | None = None
        self._latest_view_source: str | None = None
        self._last_non_terminal_phase: str | None = None
        self.suppressed_nonterminal_game_over_count = 0
        self.fallback_count = 0
        self.exporter_count = 0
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
        cached_phase = str(cached_view.get("phase") or "")
        if cached_phase not in _ACTIVE_EXPORTER_PHASES:
            return False
        if exporter_inactive_phase(cached_view) is not None:
            return False
        if exporter_view_transition_inconsistency(cached_view) is not None:
            return False
        if self._latest_view_source not in (None, "tcp", "unknown"):
            return False
        return True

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
    ) -> tuple[LiveStateSample | None, str | None, str | None]:
        if self._receiver is None:
            return None, self._receiver_error or "exporter receiver is not started", None
        replay_cached_view = False
        cached_view = self._latest_player_view
        can_replay_cached = self._cached_view_idle_replayable(cached_view)
        idle_block_reason: str | None = None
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
                view = self._receiver.receive(timeout=0.0)
                if view is None:
                    grace = min(
                        max(0.0, self.exporter_receive_timeout_s),
                        EXPORTER_ROUND_EVAL_FAST_POLL_S,
                    )
                    if grace > 0.0:
                        view = self._receiver.receive(timeout=grace)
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
                view = self._receiver.receive(timeout=self.exporter_receive_timeout_s)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}", None
        if view is None:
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
            resynced, resync_source_kind, resync_reason = (
                self._resync_inconsistent_transition(view, inconsistency)
            )
            if resynced is None:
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
        try:
            snapshot, mask = self._adapter.translate(view)
        except Exception as exc:  # noqa: BLE001
            return None, f"PlayerView translation failed: {type(exc).__name__}: {exc}", source_kind
        gamestate = exporter_view_to_gamestate(view, snapshot)
        view_copy = dict(view) if isinstance(view, Mapping) else {}
        fsd_meta = extract_fsd_meta(view_copy)
        snapshot_phase = str(snapshot.get("phase") or "")
        if (
            snapshot_phase in _ACTIVE_EXPORTER_PHASES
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
        if gamestate is not None:
            state_obj: Any = gamestate
        else:
            if self.client is None:
                raise LiveStateUnavailableError(
                    "balatrobot client is required for RPC state source/fallback"
                )
            state_obj = self.client.gamestate()
            from_cache = False
        if not isinstance(state_obj, Mapping):
            raise LiveStateError("BalatroBot gamestate did not return a JSON object")
        state_dict = dict(state_obj)
        self._last_rpc_gamestate = state_dict
        if not from_cache:
            self._last_rpc_at = time.monotonic()
        return LiveStateSample(
            gamestate=state_dict,
            snapshot=None,
            mask=None,
            source=STATE_SOURCE_BALATROBOT,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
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
        snapshot = sample.snapshot or {}
        exporter_key = _exporter_state_freshness(sample.player_view, snapshot)
        rpc_key = _rpc_state_freshness(reference)
        if rpc_key is None:
            return None, fallback_ref, used_cache
        if source_kind == "file" or fetched is not None:
            return (
                _mismatched_exporter_reason(exporter_key, rpc_key),
                fallback_ref,
                used_cache,
            )
        return (
            _stale_exporter_reason(exporter_key, rpc_key),
            fallback_ref,
            used_cache,
        )

    def _invalidate_rpc_reference_after_exporter_accept(
        self, sample: LiveStateSample, source_kind: str
    ) -> None:
        """Drop a pre-transition RPC reference once a fresher TCP view is accepted.

        Otherwise a <=2s cached RPC state (e.g. shop) would keep rejecting a
        legitimate later cached replay across a same-round wrap such as
        shop -> blind_select -> selecting_hand.
        """
        if source_kind == "file" or sample.player_view is None:
            return
        if self._last_rpc_gamestate is None:
            return
        rpc_key = _rpc_state_freshness(self._last_rpc_gamestate)
        if rpc_key is None:
            return
        exporter_key = _exporter_state_freshness(
            sample.player_view, sample.snapshot or {}
        )
        if exporter_key != rpc_key:
            self._last_rpc_gamestate = None
            self._last_rpc_at = None

    def fetch(self) -> LiveStateSample:
        """Fetch the next public state sample.

        BalatroBot RPC transport/protocol errors propagate unchanged so the
        agent's existing disconnect/retry handling is preserved.
        """
        if self.state_source == STATE_SOURCE_EXPORTER:
            sample, reason, source_kind = self._exporter_sample()
            if sample is not None:
                stale_reason, fetched_rpc, from_cache = self._validate_exporter_sample(
                    sample, source_kind or "unknown"
                )
                if stale_reason is not None:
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
                if self._fallback_logged and self.log is not None:
                    self.log("[live-state] exporter state source recovered")
                self._fallback_logged = False
                self._last_stale_reason = None
                self._invalidate_rpc_reference_after_exporter_accept(
                    sample, source_kind or "unknown"
                )
                self._latest_player_view = sample.player_view
                self._latest_view_source = source_kind or "unknown"
                self.exporter_count += 1
                return sample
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

    def close(self) -> None:
        if self._receiver is not None:
            try:
                self._receiver.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            self._receiver = None

    def __enter__(self) -> LiveStateSource:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
