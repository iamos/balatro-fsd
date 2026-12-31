#!/usr/bin/env python3
"""Drive live Balatro on Windows 11 via the coder/balatrobot JSON-RPC 2.0 API.

Usage examples:
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --url \
        http://127.0.0.1:12346 --device auto --mode step
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> \
        --dump-gamestate gamestate.json
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --dry-run
    python scripts/run_balatrobot_agent.py --checkpoint <CKPT> --mode auto \
        --auto-restart --deck RED --stake WHITE
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import importlib
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from balatro_fsd.bridge.action_barrier import (
    DEFAULT_PRE_DISPATCH_MAX_HOLD_S,
    REFUSAL_BREAKER_BACKOFF_S,
    ActionBarrierFSM,
    BarrierState,
)
from balatro_fsd.bridge.action_dispatcher import (
    DEFAULT_ACTION_DISPATCHER_HOST,
    DEFAULT_ACTION_DISPATCHER_PORT,
    ActionDispatcherError,
    ActionProtocolError,
    ActionRefusalError,
    ActionTransportError,
    ActionValidationError,
)
from balatro_fsd.bridge.balatrobot_adapter import (
    JOKER_ARITHMETIC_CATEGORY_NEUTRAL,
    JOKER_ARITHMETIC_CATEGORY_RANK,
    SHOP_REROLL_CAP,
    ActionTranslator,
    BalatroBotProtocolError,
    BalatroBotRPCClient,
    BalatroBotRPCError,
    BalatroBotTransportError,
    RPCCommand,
    StateTranslationError,
    StateTranslator,
    apply_shop_reroll_guard,
    classify_rpc_error,
    classify_transient_ui_error,
    evaluate_joker_arithmetic,
    is_active_run_raw_state,
    is_blind_transition_error,
    normalize_deck_for_start,
    normalize_stake_for_start,
    raw_gamestate_state,
    run_identity_from_snapshot,
    snapshot_has_pack_cards,
    snapshot_pack_cards,
    terminal_outcome_for_gamestate,
)
from balatro_fsd.bridge.connection_state_machine import (
    DEFAULT_RPC_DEAD_TIMEOUT_S,
    BridgeHealthMachine,
    BridgeHealthSnapshot,
    BridgeHealthState,
    HealthAction,
)
from balatro_fsd.bridge.live_runner import (
    BACKEND_BALATROBOT,
    BACKEND_LUA,
    create_action_backend,
    dispatch_action_command,
)
from balatro_fsd.bridge.live_state_source import (
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateSource,
    LiveStateUnavailableError,
    exporter_game_over_is_nonterminal,
)
from balatro_fsd.bridge.phase_state_machine import (
    InFlightStatus,
    InFlightTransition,
    SessionPhase,
    normalize_session_phase,
    validate_phase_transition,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    extract_fsd_meta,
    sanitize_public_player_view,
)
from balatro_fsd.bridge.protocol import parse_json_strict, reject_json_constant
from balatro_fsd.live.agent_fsm import (
    AgentFSM,
    AgentFSMState,
    normalize_hud_mode,
    policy_operation_mode,
)
from balatro_fsd.live.amber_acorn_tracker import AmberAcornTracker
from balatro_fsd.live.overlap_scheduler import (
    DEFAULT_DWELL_WINDOWS_S,
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
    normalize_pacing_mode,
    resolve_pacing_mode,
)
from balatro_fsd.schema import ActionDecision
from balatro_fsd.strategy.combat_physics import (
    compute_physics_probe_py,
    evaluate_hand_subset,
)
from balatro_fsd.strategy.hand_reorder import (
    apply_joker_order_to_player_view,
    compute_hand_reorder,
    format_hand_reorder_log,
)
from balatro_fsd.strategy.joker_reorder import (
    compute_joker_reorder,
    format_joker_reorder_log,
)

HUD_STATE_FILENAME = "fsd_hud_state.json"
HUD_CONTROL_FILENAME = "fsd_hud_control.json"
MAX_HUD_CONTROL_BYTES = 64 * 1024
HUD_BACKGROUND_HEARTBEAT_S = 0.5
HUD_PUSH_IO_TIMEOUT_S = 0.25
HUD_FINAL_FLUSH_TIMEOUT_S = 2.0
HUD_TCP_STALL_BACKOFF_S = 1.0
HUD_TCP_STALL_BACKOFF_MAX_S = 5.0
LIVE_OVERLAP_PENDING_MAX_WAIT_S = 1.5
LIVE_OVERLAP_PENDING_MAX_POLLS = 12
OVERLAP_ROLLOUT_BUDGET_MS = 500.0
HUD_STATE_WRITE_MAX_ATTEMPTS = 3
HUD_STATE_WRITE_RETRY_BACKOFF_S = 0.02
_HUD_STATE_WRITE_LOCK = threading.Lock()
_HUD_STATE_WRITE_STREAK = 0
_HUD_STATE_WRITE_SUPPRESSED = 0
_HUD_STATE_WRITE_LAST_ERROR: str | None = None
REFUSAL_BACKOFF_BASE_S = 0.02
REFUSAL_BACKOFF_MAX_S = 0.25
# Structural pre-dispatch readiness guard + bounded recovery.
BLIND_SELECT_PRECONDITION_HOLD_MAX_S = DEFAULT_PRE_DISPATCH_MAX_HOLD_S
BLIND_SELECT_PRECONDITION_HOLD_POLL_S = 0.02
BLIND_SELECT_PRECONDITION_LOG_INTERVAL_S = 0.5
BLIND_SELECT_PRECONDITION_RESYNC_COOLDOWN_S = 0.5
NO_BLIND_ON_DECK_RESYNC_COOLDOWN_BASE_S = 0.25
NO_BLIND_ON_DECK_RESYNC_COOLDOWN_MAX_S = 1.0
MAX_DENIED_CONSUMABLE_ACTIONS = 16
IDLE_BACKOFF_MIN_S = 0.05
AUTO_MIN_POLL_INTERVAL_S = 0.15
HUD_HEARTBEAT_INTERVAL_S = 1.0
PACK_SKIP_CALL_TIMEOUT_S = 5.0
# Retained for backward-compatible imports only; mutating `pack` RPCs are
# never retried after a timeout/SLOW_RPC failure (read-only reconcile instead).
PACK_TIMEOUT_MAX_RETRIES = 2
PACK_TIMEOUT_PROBE_ATTEMPTS = 2
PACK_TIMEOUT_RETRY_WAIT_S = 0.2
PACK_TIMEOUT_RECONCILE_MAX_ATTEMPTS = 3
ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS = 3
ACTION_TRANSPORT_RECOVERY_INTERVAL_S = 0.5
# Fail-safe bounds for metadata-less RPC-only mode (fsd_meta=None). The
# BalatroBot v1.5.2 gamestate contract exposes no pause/overlay signal, so an
# ESC pause could otherwise block a mutating RPC for the full --timeout-s;
# cap the total action call budget and fail closed on timeout instead.
NO_META_ACTION_RPC_TIMEOUT_S = 10.0
NO_META_RECONCILE_MAX_S = 2.0
# BalatroBot action endpoints (play/discard/cash_out) can withhold their HTTP
# response while the game plays scoring/shop animations.  Wait only a short
# bounded ack window on the RPC, then reconcile the public state transition
# (round_eval/game_over/same-phase fingerprint+readiness) with bounded polling.
ACTION_TRANSITION_ACK_METHODS = frozenset({"play", "discard", "cash_out"})
ACTION_RPC_ACK_TIMEOUT_S = 2.0
ACTION_TRANSITION_RECONCILE_POLL_S = 0.05
ACTION_TRANSITION_RECONCILE_MAX_S = 30.0
ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION = 0.25
TRANSIENT_UI_RETRY_MAX_RETRIES = 2
TRANSIENT_UI_RETRY_WAIT_MS = 200.0
ROUND_EVAL_CASH_OUT_SETTLE_S = 0.8
# Retained for backwards-compatible imports; explicit round_eval_ready=false
# from the exporter now blocks indefinitely (no forced-proceed timeout).
ROUND_EVAL_READY_MAX_WAIT_S = 4.0
WAIT_TRANSITION_LABEL = "WAIT_TRANSITION"
WAIT_TRANSITION_BACKOFF_BASE_S = 0.1
WAIT_TRANSITION_BACKOFF_MAX_S = 0.5
WAIT_TRANSITION_LOG_INTERVAL_S = 0.5
JSONL_TIMING_FIELDS = (
    "infer_ms",
    "gamestate_rpc_ms",
    "action_rpc_ms",
    "step_total_ms",
)
GAME_CLOSED_WATCHDOG_S = 10.0
GAME_CLOSED_PROBE_INTERVAL_S = 0.5
GAME_CLOSED_PROBE_TIMEOUT_S = 0.25
RPC_ONLY_DISCONNECT_GRACE_S = 5.0
RPC_DEAD_TIMEOUT_S = DEFAULT_RPC_DEAD_TIMEOUT_S
RESTART_START_ERROR_MAX_RETRIES = 3
WAITING_FOR_RUN_STATE = "WAITING_FOR_RUN"
_ACTIVE_SNAPSHOT_PHASES = frozenset(
    {"blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"}
)
_FORBIDDEN_HUD_ACTION_LABELS = frozenset(
    {
        "state_changed",
        "waiting_for_run",
        "state changed - waiting for next action",
        "overlay_hold",
        "manual_menu_wait",
    }
)


def _overlay_hold_reason(
    meta: Mapping[str, Any] | None,
    phase: Any,
    terminal_outcome: str | None,
) -> str | None:
    """Return the transient UI hold reason for overlay/settings pause.

    Terminal outcomes (GAME_OVER / VICTORY) take precedence: G.SETTINGS.paused
    is also true on the win/game-over screens and must not block terminal
    handling. BalatroBot v1.5.2 ``gamestate`` has no pause/overlay contract
    field, so metadata-less RPC-only views fail open here by design; safety
    for ESC/overlay hangs relies solely on bounded action RPC waits and
    fail-closed timeout handling in the live loop.
    """
    if terminal_outcome is not None:
        return None
    if not isinstance(meta, Mapping):
        return None
    if meta.get("overlay_open") is True:
        return "overlay_open"
    if meta.get("settings_paused") is True and str(phase or "") in _ACTIVE_SNAPSHOT_PHASES:
        return "settings_paused"
    return None
_TRANSITIONING_HUD_STATUSES = frozenset(
    {
        "THINKING",
        "IDLE",
        "AUTO:OFF",
        "LAUNCHING...",
    }
)


def _extract_valid_seed(meta: Mapping[str, Any] | None) -> str | None:
    """Return non-empty run seed from diagnostic ``fsd_meta``, else ``None``.

    Offline JSONL telemetry only; never passed to model observations or solver RNG.
    """
    if not isinstance(meta, Mapping):
        return None
    raw = meta.get("seed")
    if isinstance(raw, str) and len(raw) > 0:
        return raw
    return None


def _live_physics_record_fields(policy: Any) -> dict[str, Any]:
    """Return low-cost additive telemetry describing the live physics backend."""
    backend = getattr(policy, "live_physics_backend", None)
    if not isinstance(backend, str) or not backend:
        return {}
    fields: dict[str, Any] = {"live_physics_backend": backend}
    reason = getattr(policy, "live_physics_fallback_reason", None)
    if isinstance(reason, str) and reason:
        fields["live_physics_fallback_reason"] = reason
    return fields


def _extract_blind_info(
    snapshot: Mapping[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Return ``(blind_name, blind_key)`` from ``snapshot['blind']`` if valid."""
    if not isinstance(snapshot, Mapping):
        return None, None
    blind = snapshot.get("blind")
    if not isinstance(blind, Mapping):
        return None, None
    raw_name = blind.get("name")
    raw_key = blind.get("key")
    name = raw_name if isinstance(raw_name, str) and raw_name.strip() else None
    key = raw_key if isinstance(raw_key, str) and raw_key.strip() else None
    return name, key


def _sanitize_hud_action_label(label: Any) -> str:
    """Return a clean HUD action label, never leaking internal wait/mismatch strings."""
    if label is None:
        return "-"
    text = str(label).strip()
    if not text or text.lower() in _FORBIDDEN_HUD_ACTION_LABELS:
        return "-"
    return text


def _compute_p_win_fields(
    current_p_win: float | None,
    prev_p_win: float | None,
) -> tuple[float | None, float | None]:
    """Return ``(p_win, p_win_delta)`` rounded to 4 decimals without coercing None to 0.0."""
    cur = round(float(current_p_win), 4) if current_p_win is not None else None
    if cur is None or prev_p_win is None:
        return cur, None
    return cur, round(cur - round(float(prev_p_win), 4), 4)


class HudStickyDecisionState:
    """Preserves the last valid HUD decision across THINKING/transition emits.

    Resets cleanly on new run start, terminal game over/win, or explicit
    disconnect so stale recommendations and p_win deltas never bleed across runs.
    """

    def __init__(self) -> None:
        self.action_label: str = "-"
        self.action_kind: str = "other"
        self.top_candidates: list[dict[str, Any]] = []
        self.top_actions: list[dict[str, Any]] = []
        self.selected_action: dict[str, Any] | None = None
        self.est_score: float | int | None = None
        self.chips: float | int = 0
        self.blind_chips: float | int = 0
        self.is_lethal: bool = False
        self.p_win: float | None = None
        self.prev_p_win: float | None = None
        self.p_win_delta: float | None = None
        self._last_valid_p_win: float | None = None

    def reset(self) -> None:
        self.action_label = "-"
        self.action_kind = "other"
        self.top_candidates = []
        self.top_actions = []
        self.selected_action = None
        self.est_score = None
        self.chips = 0
        self.blind_chips = 0
        self.is_lethal = False
        self.p_win = None
        self.prev_p_win = None
        self.p_win_delta = None
        self._last_valid_p_win = None

    def update(
        self,
        *,
        action_label: Any,
        action_kind: Any,
        top_candidates: list[Mapping[str, Any]] | None,
        p_win: float | None,
        top_actions: list[Mapping[str, Any]] | None = None,
        selected_action: Mapping[str, Any] | None = None,
        est_score: float | int | None = None,
        chips: float | int | None = None,
        blind_chips: float | int | None = None,
        is_lethal: bool | None = None,
    ) -> None:
        clean_label = _sanitize_hud_action_label(action_label)
        if clean_label != "-":
            self.action_label = clean_label
            self.action_kind = str(action_kind or "other")
            if top_candidates is not None:
                sanitized_candidates: list[dict[str, Any]] = []
                for cand in top_candidates:
                    entry = dict(cand)
                    if "label" in entry:
                        entry["label"] = _sanitize_hud_action_label(entry["label"])
                    sanitized_candidates.append(entry)
                self.top_candidates = sanitized_candidates
            if top_actions is not None:
                self.top_actions = [dict(a) for a in top_actions]
            if selected_action is not None:
                self.selected_action = dict(selected_action)
        if est_score is not None:
            self.est_score = est_score
        if chips is not None:
            self.chips = chips
        if blind_chips is not None:
            self.blind_chips = blind_chips
        if is_lethal is not None:
            self.is_lethal = bool(is_lethal)
        cur_p_win, delta = _compute_p_win_fields(p_win, self._last_valid_p_win)
        if cur_p_win is not None:
            self.prev_p_win = self._last_valid_p_win
            self._last_valid_p_win = cur_p_win
            self.p_win = cur_p_win
            self.p_win_delta = delta
        else:
            # p_win unavailable: never coerce to 0.0 and do not emit a bogus delta.
            self.p_win = None
            self.p_win_delta = None

    def payload_fields(
        self,
        *,
        status: str,
        action_label: Any = None,
        action_kind: Any = None,
        top_candidates: list[Mapping[str, Any]] | None = None,
        p_win: float | None = None,
        top_actions: list[Mapping[str, Any]] | None = None,
        selected_action: Mapping[str, Any] | None = None,
        est_score: float | int | None = None,
        chips: float | int | None = None,
        blind_chips: float | int | None = None,
        is_lethal: bool | None = None,
    ) -> dict[str, Any]:
        transitioning = str(status or "").upper() in _TRANSITIONING_HUD_STATUSES
        clean_label = _sanitize_hud_action_label(action_label)
        if (transitioning or clean_label == "-") and self.action_label != "-":
            resolved_label = self.action_label
            resolved_kind = self.action_kind
            resolved_candidates = [dict(c) for c in self.top_candidates]
            resolved_top_actions = [dict(a) for a in self.top_actions]
            resolved_selected = (
                dict(self.selected_action) if self.selected_action is not None else None
            )
        else:
            resolved_label = clean_label
            resolved_kind = str(action_kind or "other")
            if top_candidates:
                resolved_candidates = []
                for cand in top_candidates:
                    entry = dict(cand)
                    if "label" in entry:
                        entry["label"] = _sanitize_hud_action_label(entry["label"])
                    resolved_candidates.append(entry)
            elif transitioning and self.top_candidates:
                resolved_candidates = [dict(c) for c in self.top_candidates]
            else:
                resolved_candidates = []
            if top_actions:
                resolved_top_actions = [dict(a) for a in top_actions]
            elif transitioning and self.top_actions:
                resolved_top_actions = [dict(a) for a in self.top_actions]
            else:
                resolved_top_actions = []
            if selected_action is not None:
                resolved_selected = dict(selected_action)
            elif transitioning and self.selected_action is not None:
                resolved_selected = dict(self.selected_action)
            else:
                resolved_selected = None

        if p_win is not None:
            cur_p_win = round(float(p_win), 4)
            if cur_p_win == self.p_win:
                p_win_delta = self.p_win_delta
            elif self._last_valid_p_win is not None:
                p_win_delta = round(cur_p_win - self._last_valid_p_win, 4)
            else:
                p_win_delta = None
        else:
            cur_p_win = self.p_win if transitioning else None
            p_win_delta = self.p_win_delta if transitioning else None

        resolved_est = (
            est_score
            if est_score is not None
            else (self.est_score if transitioning else None)
        )
        resolved_chips = chips if chips is not None else self.chips
        resolved_blind = blind_chips if blind_chips is not None else self.blind_chips
        resolved_lethal = (
            bool(is_lethal)
            if is_lethal is not None
            else (self.is_lethal if transitioning else False)
        )

        has_sticky = resolved_label != "-"
        return {
            "action_label": resolved_label,
            "action_kind": resolved_kind,
            "top_candidates": resolved_candidates,
            "top_actions": resolved_top_actions,
            "selected_action": resolved_selected,
            "est_score": resolved_est,
            "chips": resolved_chips,
            "blind_chips": resolved_blind,
            "is_lethal": resolved_lethal,
            "p_win": cur_p_win,
            "p_win_delta": p_win_delta,
            "transitioning": bool(transitioning),
            "is_stale_decision": bool(transitioning and has_sticky),
        }

_active_live_logger: Any = None


def _set_active_live_logger(logger: Any) -> None:
    global _active_live_logger
    _active_live_logger = logger


def _clear_active_live_logger(logger: Any = None) -> None:
    global _active_live_logger
    if logger is None or _active_live_logger is logger:
        _active_live_logger = None


def _record_active_live_logger_unhandled(exc_info: Any) -> None:
    logger = _active_live_logger
    if logger is None:
        return
    try:
        handler = getattr(logger, "handle_unhandled_exception", None)
        if callable(handler):
            try:
                handler(*exc_info)
            except Exception:
                pass
        try:
            drain = getattr(logger, "drain", None)
            if callable(drain):
                drain(timeout=None)
        except Exception:
            pass
        try:
            logger.close()
        except Exception:
            pass
    finally:
        _clear_active_live_logger(logger)


class _GameClosedExit(Exception):
    """Internal clean-exit signal when both game endpoints stay unreachable."""


class _RpcDeadExit(Exception):
    """Internal clean-exit signal when RPC stays dead but game exporter is alive."""

    def __init__(self, snapshot: BridgeHealthSnapshot) -> None:
        super().__init__("RPC unreachable while game exporter alive")
        self.snapshot = snapshot
        self.elapsed_s = snapshot.rpc_down_elapsed_s
        self.rpc_ok = snapshot.rpc_ok
        self.exporter_ok = snapshot.exporter_ok
        self.both_unreachable = snapshot.both_unreachable


def _is_start_viewed_back_error(exc: BaseException) -> bool:
    """True for BalatroBot start.lua ``G.GAME.viewed_back`` nil failures.

    Current Steamodded run-select can leave ``G.GAME.viewed_back`` nil after
    ``setup_run()`` (coder/balatrobot#244); the repo-owned BalatroFSD_HUD mod
    restores a compatible ``viewed_back`` via a setup_run wrapper. Matching this
    error keeps bounded menu re-settle recovery/telemetry accurate if the shim
    is stale or not yet loaded.
    """
    text = str(exc).lower()
    if "viewed_back" in text or "viewed back" in text:
        return True
    if "start.lua" in text and ("nil" in text or "index" in text):
        return True
    return False


def _parse_rpc_endpoint(url: str) -> tuple[str, int]:
    text = str(url or "").strip()
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urlsplit(text)
        host = parts.hostname or "127.0.0.1"
        port = parts.port
    except ValueError:
        return "127.0.0.1", 12346
    if port is None:
        port = 12346
    return host, int(port)


def _tcp_probe_host_port(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((str(host), int(port)), timeout=float(timeout_s)):
            return True
    except (OSError, ValueError):
        return False


def _probe_game_reachability(
    *,
    url: str,
    exporter_host: str = "127.0.0.1",
    exporter_port: int = 47830,
    state_source: str = "balatrobot",
    live_state_source: Any | None = None,
    connect_probe: Callable[[str, int, float], bool] = _tcp_probe_host_port,
    timeout_s: float = GAME_CLOSED_PROBE_TIMEOUT_S,
) -> tuple[bool, bool]:
    """Cheaply probe whether BalatroBot RPC and the game exporter are alive.

    For ``state_source=exporter`` this agent owns the loopback receiver bound on
    the exporter port, so a TCP self-connect would always succeed. In that mode
    exporter liveness is derived from active exporter clients or a recent
    PlayerView frame instead.
    """
    rpc_host, rpc_port = _parse_rpc_endpoint(url)
    rpc_ok = False
    try:
        rpc_ok = bool(connect_probe(rpc_host, rpc_port, timeout_s))
    except Exception:  # noqa: BLE001
        rpc_ok = False

    exporter_ok = False
    receiver = (
        getattr(live_state_source, "_receiver", None)
        if live_state_source is not None
        else None
    )
    if str(state_source) == STATE_SOURCE_EXPORTER and receiver is not None:
        prune_fn = getattr(receiver, "prune_disconnected_clients", None)
        if callable(prune_fn):
            try:
                prune_fn()
            except Exception:  # noqa: BLE001
                pass
        try:
            clients = getattr(receiver, "active_client_count", None)
            if clients is None:
                clients = len(getattr(receiver, "_clients", {}) or {})
            if int(clients) > 0:
                exporter_ok = True
        except Exception:  # noqa: BLE001
            clients = 0
        if not exporter_ok:
            age_fn = getattr(receiver, "last_frame_age_s", None)
            if callable(age_fn):
                try:
                    age = age_fn()
                    if age is not None and float(age) < GAME_CLOSED_WATCHDOG_S:
                        exporter_ok = True
                except Exception:  # noqa: BLE001
                    pass
    else:
        try:
            exporter_ok = bool(
                connect_probe(str(exporter_host), int(exporter_port), timeout_s)
            )
        except Exception:  # noqa: BLE001
            exporter_ok = False
    return rpc_ok, exporter_ok


def _exporter_receiver_has_live_client(live_state_source: Any | None) -> bool:
    """Return True when the exporter duplex receiver still has a live TCP client."""
    if live_state_source is None:
        return False
    receiver = (
        getattr(live_state_source, "receiver", None)
        if hasattr(live_state_source, "receiver")
        else getattr(live_state_source, "_receiver", None)
    )
    if receiver is None:
        return False
    prune_fn = getattr(receiver, "prune_disconnected_clients", None)
    if callable(prune_fn):
        try:
            return int(prune_fn()) > 0
        except Exception:  # noqa: BLE001
            return False
    try:
        clients = getattr(receiver, "active_client_count", None)
        if clients is None:
            clients = len(getattr(receiver, "_clients", {}) or {})
        return int(clients) > 0
    except Exception:  # noqa: BLE001
        return False


def _round_eval_cash_block_reason(
    *,
    cash_key: Any,
    cash_out_sent_keys: Any,
    exporter_round_eval_ready: bool | None,
    now_round_eval: float,
    round_eval_since: float | None,
) -> str | None:
    """Decide whether round_eval CashOut must still wait or can proceed."""
    if cash_key in cash_out_sent_keys:
        return "cash_out_already_sent"
    settle_elapsed = (
        now_round_eval - round_eval_since if round_eval_since is not None else 0.0
    )
    if exporter_round_eval_ready is not None:
        if not exporter_round_eval_ready:
            # Explicit exporter readiness=false must keep waiting/transition-
            # waiting until ready, phase leaves round_eval, or terminal.
            return "round_eval_not_ready"
        return None
    if settle_elapsed < ROUND_EVAL_CASH_OUT_SETTLE_S:
        return "round_eval_settle_wait"
    return None


def _is_terminal_round_eval_snapshot(
    snapshot: Mapping[str, Any] | None,
    *,
    verified_win: bool = False,
) -> bool:
    """True when a ``round_eval`` snapshot represents a terminal run win.

    Ante-8+ wins arrive as ``ROUND_EVAL`` with public ``won=True`` (or an
    already-latched verified win at Ante >= 8) before Balatro transitions to
    ``MENU`` / a new run. Treating those frames as active play clears
    ``handled_terminal_fp`` / ``run_win_logged`` and triggers a rotated 3-line
    ghost JSONL file duplicating ``RUN_WIN`` and double-counting ``wins``.
    """
    if not isinstance(snapshot, Mapping):
        return False
    if str(snapshot.get("phase") or "") != "round_eval":
        return False
    if bool(snapshot.get("won")):
        return True
    if verified_win:
        try:
            ante_now = int(snapshot.get("ante") or 1)
        except (TypeError, ValueError):
            ante_now = 1
        return ante_now >= 8
    return False


def _is_active_nonterminal_raw_state(
    gamestate: Mapping[str, Any] | None,
    *,
    verified_win: bool = False,
) -> bool:
    """True when raw ``gamestate`` is an active, non-terminal run phase."""
    raw = raw_gamestate_state(gamestate)
    if not is_active_run_raw_state(raw):
        return False
    if raw == "ROUND_EVAL" and isinstance(gamestate, Mapping):
        if bool(gamestate.get("won")):
            return False
        if verified_win:
            raw_ante = gamestate.get("ante_num")
            if raw_ante is None:
                raw_ante = gamestate.get("ante")
            try:
                ante_num = int(raw_ante) if raw_ante is not None else 0
            except (TypeError, ValueError):
                ante_num = 0
            if ante_num >= 8:
                return False
    return True


_TRANSITIONAL_RAW_STATES = frozenset(
    {
        "HAND_PLAYED",
        "DRAW_TO_HAND",
        "NEW_ROUND",
        "PLAY_TAROT",
        "MENU",
        "SPLASH",
        "TUTORIAL",
        "SANDBOX",
        "DEMO_CTA",
    }
)
_PACK_RAW_STATES = frozenset(
    {
        "SMODS_BOOSTER_OPENED",
        "BOOSTER_OPENED",
        "PACK_OPENING",
        "TAROT_PACK",
        "PLANET_PACK",
        "SPECTRAL_PACK",
        "STANDARD_PACK",
        "BUFFOON_PACK",
    }
)
_STABLE_RAW_STATES_BY_PHASE: dict[str, frozenset[str]] = {
    "selecting_hand": frozenset({"SELECTING_HAND"}),
    "blind_select": frozenset({"BLIND_SELECT"}),
    "round_eval": frozenset({"ROUND_EVAL"}),
    "shop": frozenset({"SHOP"}),
    "pack_opening": _PACK_RAW_STATES,
    "game_over": frozenset({"GAME_OVER", "GAME_WON"}),
}


def _raw_state_matches_phase(raw_state: str, phase: str) -> bool:
    raw = str(raw_state or "").strip().upper()
    if not raw:
        return True
    if raw in _TRANSITIONAL_RAW_STATES:
        return False
    expected = _STABLE_RAW_STATES_BY_PHASE.get(str(phase or ""))
    if expected is None:
        return True
    return raw in expected


def _transition_wait_reason(
    raw_state: Any,
    phase: Any,
    fsd_meta: Mapping[str, Any] | None,
    mask: Mapping[str, Any] | None,
    *,
    sample: Any = None,
    terminal_outcome: str | None = None,
) -> str | None:
    """Return a wait reason when a frame is transitional/non-actionable.

    Fail-closed guard used before inference/dispatch: exporter ``actionable``
    or ``phase_ready`` false, transitional raw states (HAND_PLAYED / NEW_ROUND
    / DRAW_TO_HAND / PLAY_TAROT ...), or a legal_action_count==0 mask on such a
    transitional frame never invoke policy inference, action dispatch, or
    ACTION_DEADLOCK.
    """
    if terminal_outcome is not None:
        return None
    if bool(getattr(sample, "hold_untrusted", False)):
        return "exporter_hold_untrusted"
    meta = fsd_meta if isinstance(fsd_meta, Mapping) else {}
    phase_text = str(phase or "")
    raw = str(raw_state or "").strip().upper()
    if not raw:
        raw = str(meta.get("raw_state") or "").strip().upper()
    actionable = meta.get("actionable")
    actionable_bool = actionable if isinstance(actionable, bool) else None
    phase_ready = meta.get("phase_ready")
    phase_ready_bool = phase_ready if isinstance(phase_ready, bool) else None
    round_eval_ready = meta.get("round_eval_ready")
    round_eval_ready_bool = (
        round_eval_ready if isinstance(round_eval_ready, bool) else None
    )
    if actionable_bool is False:
        if phase_text == "round_eval" and round_eval_ready_bool is False:
            return "round_eval_not_ready"
        return "actionable_false"
    if phase_ready_bool is False:
        return "phase_not_ready"
    if raw in _TRANSITIONAL_RAW_STATES:
        return f"transient_raw_state_{raw.lower()}"
    expected = _STABLE_RAW_STATES_BY_PHASE.get(phase_text)
    if raw and expected is not None and raw not in expected:
        return "raw_state_mismatch"
    if phase_text == "round_eval" and round_eval_ready_bool is False:
        return "round_eval_not_ready"
    legal_count: int | None = None
    if isinstance(mask, Mapping):
        raw_count = mask.get("legal_action_count")
        if isinstance(raw_count, int) and not isinstance(raw_count, bool):
            legal_count = raw_count
    transition_cue = bool(
        raw in _TRANSITIONAL_RAW_STATES
        or (
            raw
            and expected is not None
            and raw not in expected
        )
        or actionable_bool is False
        or phase_ready_bool is False
        or (
            phase_text == "round_eval"
            and round_eval_ready_bool is False
        )
        or meta.get("overlay_open") is True
        or meta.get("settings_paused") is True
    )
    if transition_cue and legal_count == 0:
        return "no_legal_actions_transition"
    return None


class GameClosedWatchdog:
    """Compatibility wrapper around :class:`BridgeHealthMachine` (game-closed).

    Retains the legacy ``probe`` tuple API and reachability anchor semantics
    while delegating state, timers, and transition logic to the shared health
    state machine.
    """

    def __init__(
        self,
        *,
        probe_fn: Callable[[], tuple[bool, bool]],
        clock_fn: Callable[[], float] | None = None,
        threshold_s: float = GAME_CLOSED_WATCHDOG_S,
        probe_interval_s: float = GAME_CLOSED_PROBE_INTERVAL_S,
    ) -> None:
        self._clock = clock_fn or (lambda: time.monotonic())
        self._machine = BridgeHealthMachine(
            probe_fn=probe_fn,
            clock_fn=self._clock,
            game_closed_timeout_s=threshold_s,
            probe_interval_s=probe_interval_s,
            exit_on_disconnect=False,
            legacy_reachable_anchor=True,
        )
        self.threshold_s = self._machine.game_closed_timeout_s
        self.probe_interval_s = self._machine.probe_interval_s
        self.last_reachable_at = float(self._clock())
        self.last_probe_at: float | None = None
        self.last_rpc_reachable: bool | None = None
        self.last_exporter_reachable: bool | None = None
        self._closed_latched = False

    @property
    def closed(self) -> bool:
        return self._closed_latched

    def mark_reachable(self, now: float | None = None) -> None:
        self._machine.mark_reachable(now=now)
        self.last_reachable_at = float(self._clock()) if now is None else float(now)

    def probe(
        self, *, now: float | None = None, force: bool = False
    ) -> tuple[bool, bool, bool, bool]:
        snapshot = self._machine.probe(now=now, force=force)
        self.last_probe_at = self._machine.last_probe_at
        self.last_rpc_reachable = snapshot.rpc_ok
        self.last_exporter_reachable = snapshot.exporter_ok
        if snapshot.checked and (snapshot.rpc_ok or snapshot.exporter_ok):
            current = float(self._clock()) if now is None else float(now)
            self.last_reachable_at = current
        if snapshot.action is HealthAction.EXIT_GAME_CLOSED:
            self._closed_latched = True
        return (
            snapshot.checked,
            snapshot.rpc_ok,
            snapshot.exporter_ok,
            snapshot.both_unreachable,
        )

    def is_closed(self, *, now: float | None = None, force: bool = False) -> bool:
        self.probe(now=now, force=force)
        return self._closed_latched


def _resolve_rpc_dead_timeout_s(args: Any) -> float:
    """Resolve ``T_rpc_dead`` while preserving legacy watchdog flag coupling.

    ``--rpc-dead-timeout-s`` always wins. Otherwise the default is 15.0 s; a
    legacy ``--game-closed-watchdog-s`` override below/above the default keeps
    the old 0.5-5.0 s RPC-only grace mapping used by existing launch wrappers.
    """
    explicit = getattr(args, "rpc_dead_timeout_s", None)
    if explicit is not None:
        return max(0.0, float(explicit))
    threshold_s = float(
        getattr(args, "game_closed_watchdog_s", GAME_CLOSED_WATCHDOG_S)
    )
    if threshold_s != GAME_CLOSED_WATCHDOG_S:
        # Legacy wrappers overrode --game-closed-watchdog-s and expected the old
        # 0.5..5.0s RPC-only grace coupling; keep that bounded compatibility.
        if threshold_s > 0.0:
            return max(0.5, min(RPC_ONLY_DISCONNECT_GRACE_S, threshold_s))
        return RPC_ONLY_DISCONNECT_GRACE_S
    return RPC_DEAD_TIMEOUT_S


_ACTIVE_PHASE_TO_RAW_STATE = {
    "blind_select": "BLIND_SELECT",
    "selecting_hand": "SELECTING_HAND",
    "round_eval": "ROUND_EVAL",
    "shop": "SHOP",
    "pack_opening": "SMODS_BOOSTER_OPENED",
}


def _repair_fake_exporter_game_over(
    *,
    state_sample: Any,
    gamestate: Mapping[str, Any] | None,
    snapshot: Mapping[str, Any] | None,
    mask: Mapping[str, Any] | None,
    fallback_phase: str,
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
    bool,
]:
    view = getattr(state_sample, "player_view", None)
    if not exporter_game_over_is_nonterminal(view, snapshot):
        return (
            dict(gamestate) if isinstance(gamestate, Mapping) else None,
            dict(snapshot) if isinstance(snapshot, Mapping) else None,
            dict(mask) if isinstance(mask, Mapping) else None,
            False,
        )
    fallback = (
        fallback_phase
        if fallback_phase in _ACTIVE_PHASE_TO_RAW_STATE
        else "selecting_hand"
    )
    repaired_gamestate = dict(gamestate) if isinstance(gamestate, Mapping) else {}
    repaired_gamestate["phase"] = fallback
    if (
        str(repaired_gamestate.get("state") or "").upper()
        in ("", "GAME_OVER", "GAME_WON")
        or repaired_gamestate.get("phase") == fallback
    ):
        repaired_gamestate["state"] = _ACTIVE_PHASE_TO_RAW_STATE.get(
            fallback, "SELECTING_HAND"
        )
    repaired_snapshot = dict(snapshot) if isinstance(snapshot, Mapping) else None
    repaired_mask = dict(mask) if isinstance(mask, Mapping) else None
    if isinstance(view, Mapping):
        repaired_view = dict(view)
        repaired_view["phase"] = fallback
        try:
            new_snapshot, new_mask = PlayerViewAdapter(strict=False).translate(
                repaired_view
            )
            repaired_snapshot = new_snapshot
            repaired_mask = new_mask
        except Exception:  # noqa: BLE001 - fall back to phase-only repair
            pass
    if isinstance(repaired_snapshot, dict):
        repaired_snapshot["phase"] = fallback
    if isinstance(repaired_mask, dict):
        repaired_mask["phase"] = fallback
    return repaired_gamestate, repaired_snapshot, repaired_mask, True


_reject_json_constant = reject_json_constant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BalatroBot JSON-RPC 2.0 live adapter for Balatro FSD checkpoints."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to a token-transformer checkpoint (e.g. entity_token_v36a_seg6.pt).",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:12346",
        help="BalatroBot JSON-RPC endpoint URL (default: http://127.0.0.1:12346).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Inference device (auto prefers CUDA, then MPS, then CPU).",
    )
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer EMA weights when present in the checkpoint (default: enabled).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "step"],
        default="step",
        help="Execution pacing: 'step' waits for Enter per action; 'auto' runs continuously.",
    )
    parser.add_argument(
        "--delay-ms",
        type=float,
        default=300.0,
        help="Delay between auto-mode steps in milliseconds (default: 300).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=30.0,
        help="JSON-RPC connection/read timeout in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--ui-retry-wait-ms",
        type=float,
        default=TRANSIENT_UI_RETRY_WAIT_MS,
        help=(
            "Wait in milliseconds before retrying the same top-priority action after a "
            "transient BalatroBot UI-not-ready Lua error (default: 200.0)."
        ),
    )
    parser.add_argument(
        "--ui-retry-max-retries",
        type=int,
        default=TRANSIENT_UI_RETRY_MAX_RETRIES,
        help=(
            "Maximum bounded retries of the same top-priority action for transient "
            "UI-not-ready errors before fallback/failure (default: 2; 0 disables)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Maximum steps to execute (0 = unlimited).",
    )
    parser.add_argument(
        "--auto-restart",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Automatically start a new run via balatrobot 'start' RPC on game_over/win.",
    )
    parser.add_argument(
        "--repeat-last-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Repeat the last observed in-run deck+stake after GAME_OVER/GAME_WON; "
            "never starts an arbitrary run at MENU without a seen run identity."
        ),
    )
    parser.add_argument(
        "--restart-start-error-max-retries",
        type=int,
        default=RESTART_START_ERROR_MAX_RETRIES,
        help=(
            "Bounded retries after a BalatroBot start() viewed_back/nil error "
            "before suspending auto-restart (default: 3)."
        ),
    )
    parser.add_argument(
        "--game-closed-watchdog-s",
        type=float,
        default=GAME_CLOSED_WATCHDOG_S,
        help=(
            "Exit cleanly when both BalatroBot RPC and exporter endpoints are "
            "continuously unreachable for this many seconds (default: 10.0). "
            "Legacy non-default overrides also cap the RPC-only recovery grace "
            "used when --rpc-dead-timeout-s is not given."
        ),
    )
    parser.add_argument(
        "--rpc-dead-timeout-s",
        type=float,
        default=None,
        help=(
            "With --exit-on-disconnect, exit cleanly after RPC stays unreachable "
            "while the game exporter remains alive for this many seconds "
            f"(default: {RPC_DEAD_TIMEOUT_S:.1f}). Explicit values override the "
            "legacy --game-closed-watchdog-s RPC-grace coupling."
        ),
    )
    parser.add_argument(
        "--restart-retry-base-s",
        type=float,
        default=1.0,
        help="Base bounded backoff seconds after a failed start() restart (default: 1.0).",
    )
    parser.add_argument(
        "--restart-retry-max-s",
        type=float,
        default=30.0,
        help="Maximum bounded backoff seconds between failed restart attempts (default: 30.0).",
    )
    parser.add_argument(
        "--restart-delay-s",
        type=float,
        default=2.0,
        help="Delay in seconds before calling 'start' RPC on auto-restart (default: 2.0).",
    )
    parser.add_argument(
        "--menu-wait-s",
        type=float,
        default=10.0,
        help="Max seconds to poll gamestate for MENU after menu() RPC on auto-restart (default: 10.0).",
    )
    parser.add_argument(
        "--menu-poll-s",
        type=float,
        default=0.2,
        help="Poll interval in seconds while waiting for MENU state (default: 0.2).",
    )
    parser.add_argument(
        "--menu-stable-polls",
        type=int,
        default=2,
        help=(
            "Consecutive MENU gamestate polls required before start() during a "
            "transition (default: 2)."
        ),
    )
    parser.add_argument(
        "--menu-cooldown-s",
        type=float,
        default=0.5,
        help=(
            "Minimum wall-clock cooldown in seconds after menu() before start() "
            "is allowed (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--post-start-cooldown-s",
        type=float,
        default=4.5,
        help=(
            "Wall-clock cooldown in seconds after start() during which stale "
            "terminal states and duplicate transitions are ignored (default: 4.5)."
        ),
    )
    parser.add_argument(
        "--pack-wait-s",
        type=float,
        default=10.0,
        help=(
            "Max seconds to poll gamestate when pack_opening has zero materialized "
            "pack cards before logging a warning and withholding actions (default: 10.0)."
        ),
    )
    parser.add_argument(
        "--pack-poll-s",
        type=float,
        default=0.2,
        help="Poll interval in seconds while waiting for pack cards to materialize (default: 0.2).",
    )
    parser.add_argument(
        "--wait-for-server",
        action="store_true",
        help="Poll health endpoint until BalatroBot server is ready (up to --wait-for-server-timeout-s).",
    )
    parser.add_argument(
        "--wait-for-server-timeout-s",
        type=float,
        default=30.0,
        help="Max seconds to wait for server health when --wait-for-server is set (default: 30.0).",
    )
    parser.add_argument(
        "--wait-for-server-poll-s",
        type=float,
        default=0.5,
        help="Poll interval in seconds when waiting for server health (default: 0.5).",
    )
    parser.add_argument(
        "--exit-on-disconnect",
        action="store_true",
        help=(
            "Exit cleanly (code 0) after bounded health-state timers: "
            "--rpc-dead-timeout-s when RPC stays unreachable while the exporter "
            "is alive, or --game-closed-watchdog-s when both endpoints stay "
            "unreachable."
        ),
    )
    parser.add_argument(
        "--disconnect-threshold",
        type=int,
        default=5,
        help=(
            "Deprecated compatibility flag (accepted and validated as >= 1; "
            "default: 5). Runtime exit timing is governed by the time-bounded "
            "--rpc-dead-timeout-s and --game-closed-watchdog-s health-state timers."
        ),
    )
    parser.add_argument(
        "--single-instance-lock",
        default=None,
        metavar="PATH",
        help="PID lock file path to prevent duplicate agent processes (removed on exit).",
    )
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Start in PAUSED state waiting for HUD F8 resume signal.",
    )
    parser.add_argument(
        "--deck",
        default="RED",
        help="Deck name for --auto-restart 'start' RPC (default: RED).",
    )
    parser.add_argument(
        "--stake",
        default="WHITE",
        help="Stake name for --auto-restart 'start' RPC (default: WHITE).",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Optional fixed seed for --auto-restart 'start' RPC (default: random).",
    )
    parser.add_argument(
        "--hud-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory for BalatroFSD_HUD state/control JSON files "
            "(auto-detects %%APPDATA%%\\Balatro\\Mods\\BalatroFSD_HUD on Windows)."
        ),
    )
    parser.add_argument(
        "--hud-state-path",
        default=None,
        metavar="JSON_PATH",
        help="Explicit path for fsd_hud_state.json (control file defaults to sibling).",
    )
    parser.add_argument(
        "--state-source",
        choices=["balatrobot", "exporter"],
        default="balatrobot",
        help=(
            "Live public state source: 'balatrobot' JSON-RPC gamestate (default) or "
            "'exporter' BalatroFSD_Exporter loopback PlayerView NDJSON/atomic JSON."
        ),
    )
    parser.add_argument(
        "--exporter-host",
        default="127.0.0.1",
        help="Loopback host for the exporter receiver (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--exporter-port",
        type=int,
        default=47830,
        help="Loopback TCP port for the exporter receiver (default: 47830).",
    )
    parser.add_argument(
        "--exporter-fallback-path",
        default=None,
        metavar="JSON_PATH",
        help=(
            "Atomic JSON fallback path written by BalatroFSD_Exporter when TCP is "
            "unavailable (default: %%APPDATA%%\\Balatro\\Mods\\BalatroFSD_Exporter\\"
            "fsd_player_view.json on Windows)."
        ),
    )
    parser.add_argument(
        "--exporter-receive-timeout-s",
        type=float,
        default=1.0,
        help="Seconds to wait for a new exporter PlayerView before fallback (default: 1.0).",
    )
    parser.add_argument(
        "--exporter-fallback-balatrobot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Safely fall back to the BalatroBot gamestate RPC state source when the "
            "Lua exporter is unavailable/invalid (default: enabled)."
        ),
    )
    parser.add_argument(
        "--dump-gamestate",
        default=None,
        metavar="JSON_PATH",
        help="Fetch the raw gamestate JSON once, write it to JSON_PATH, and exit.",
    )
    parser.add_argument(
        "--auto-joker-reorder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically apply the Rust-solver parity joker reorder "
            "(rearrange RPC) immediately before PlayHand (default: enabled; "
            "use --no-auto-joker-reorder to disable)."
        ),
    )
    parser.add_argument(
        "--auto-card-reorder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically optimize played-card order before PlayHand via "
            "the Rust physics scorer and apply it with rearrange(kind=hand) "
            "(default: enabled when --auto-joker-reorder is enabled; use "
            "--no-auto-card-reorder to disable)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run inference and print the chosen action/latency without sending action RPCs.",
    )
    parser.add_argument(
        "--log-jsonl",
        default=None,
        metavar="PATH",
        help="Append one JSON line per step (timestamp, state summary, action, timings).",
    )
    parser.add_argument(
        "--auto-log-rotate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When --log-jsonl is not given, write compact rotated per-step JSONL logs "
            "under artifacts/live_logs/ (<=20 files, <=50MB total; default: enabled; "
            "use --no-auto-log-rotate to disable)."
        ),
    )
    parser.add_argument(
        "--log-file",
        default=None,
        metavar="PATH",
        help="Redirect stdout/stderr to a UTF-8 line-buffered log file (for pythonw.exe).",
    )
    parser.add_argument(
        "--live-pimc",
        action="store_true",
        default=False,
        help=(
            "Enable opt-in Tier-2 live PIMC on the persistent native closed-loop pool "
            "(default: off; baseline behavior is unchanged when off)."
        ),
    )
    parser.add_argument(
        "--live-pimc-candidates-m",
        type=int,
        default=24,
        help="Live PIMC top-M policy candidates per decision (default: 24).",
    )
    parser.add_argument(
        "--live-pimc-worlds-k",
        type=int,
        default=48,
        help="Live PIMC paired-CRN rollout worlds per candidate (default: 48).",
    )
    parser.add_argument(
        "--live-pimc-budget-ms",
        type=float,
        default=300.0,
        help="Live PIMC soft wall-clock budget in ms (default: 300).",
    )
    parser.add_argument(
        "--live-pimc-hard-deadline-ms",
        type=float,
        default=500.0,
        help="Live PIMC hard wall-clock fallback deadline in ms (default: 500).",
    )
    parser.add_argument(
        "--live-pimc-max-play-actions",
        type=int,
        default=4,
        help="Live PIMC rollout horizon in PlayHand actions (default: 4).",
    )
    parser.add_argument(
        "--live-pimc-max-steps",
        type=int,
        default=48,
        help="Live PIMC rollout max environment steps (default: 48).",
    )
    parser.add_argument(
        "--live-pimc-mode",
        default="auto",
        help=(
            "Live PIMC closed-loop mode: auto (phase-mapped), combat, shop, pack, "
            "blind, or combat_multi:H (default: auto)."
        ),
    )
    parser.add_argument(
        "--live-pimc-player-view-path",
        default=None,
        metavar="JSON_PATH",
        help=(
            "Path to the latest jackdaw.player_view/1 JSON (e.g. companion exporter "
            "atomic fallback file) used for public-state snapshot rollouts."
        ),
    )
    parser.add_argument(
        "--pacing",
        choices=["normal", "turbo"],
        default=None,
        help=(
            "Execution pacing preset for live overlap PIMC and telemetry: normal "
            "(dwell-min padding + max-dwell background budget) or turbo (zero extra "
            "wait; bounded <=80ms pack/crisis grace). Effective precedence: "
            "HUD/exporter override > CLI (--pacing/--turbo) > default normal."
        ),
    )
    parser.add_argument(
        "--turbo",
        action="store_true",
        default=False,
        help="Convenience alias for --pacing turbo (explicit --pacing still wins).",
    )
    parser.add_argument(
        "--live-overlap-pimc",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable opt-in animation-overlapped anytime PIMC using exporter fsd_meta "
            "readiness edges and the native AnytimePimcSession (default: off; legacy "
            "synchronous policy/--live-pimc path is preserved)."
        ),
    )
    parser.add_argument(
        "--live-overlap-chunk-size",
        type=int,
        default=4,
        help="Anytime PIMC candidate-world rollouts per chunk (default: 4).",
    )
    parser.add_argument(
        "--live-overlap-max-chunks",
        type=int,
        default=32,
        help="Anytime PIMC max background chunks per state (default: 32).",
    )
    parser.add_argument(
        "--live-overlap-candidates-m",
        type=int,
        default=24,
        help="Top-M policy candidates passed to overlap PIMC (default: 24).",
    )
    parser.add_argument(
        "--live-overlap-worlds-k",
        type=int,
        default=16,
        help="Paired-CRN rollout worlds per candidate for overlap PIMC (default: 16).",
    )
    parser.add_argument(
        "--live-overlap-early-stop-margin",
        type=float,
        default=0.02,
        help="Anytime PIMC early-stop top1-top2 margin (default: 0.02).",
    )
    parser.add_argument(
        "--live-overlap-normal-dwell-min-ms",
        type=float,
        default=None,
        help="Optional Normal pacing minimum dwell pad override in ms (default: phase map).",
    )
    parser.add_argument(
        "--live-overlap-normal-dwell-max-ms",
        type=float,
        default=None,
        help=(
            "Optional Normal pacing maximum background dwell budget override in ms "
            "(default: phase map)."
        ),
    )
    parser.add_argument(
        "--live-overlap-turbo-grace-ms",
        type=float,
        default=60.0,
        help=(
            "Turbo crisis/pack grace cap in ms (default: 60; hard-capped at 80ms "
            "by the scheduler)."
        ),
    )
    parser.add_argument(
        "--live-overlap-fallback-timeout-ms",
        type=float,
        default=40.0,
        help="Bounded short PIMC fallback timeout on fingerprint mismatch in ms (default: 40).",
    )
    parser.add_argument(
        "--action-backend",
        choices=[BACKEND_BALATROBOT, BACKEND_LUA],
        default=BACKEND_BALATROBOT,
        help=(
            "Action transport backend: 'balatrobot' JSON-RPC (default) or "
            "'lua' S3 loopback TCP NDJSON ActionDispatcher."
        ),
    )
    parser.add_argument(
        "--action-dispatcher-host",
        default=DEFAULT_ACTION_DISPATCHER_HOST,
        help=(
            "Loopback host for --action-backend lua "
            f"(default: {DEFAULT_ACTION_DISPATCHER_HOST})."
        ),
    )
    parser.add_argument(
        "--action-dispatcher-port",
        type=int,
        default=DEFAULT_ACTION_DISPATCHER_PORT,
        help=(
            "Loopback TCP port for --action-backend lua "
            f"(default: {DEFAULT_ACTION_DISPATCHER_PORT})."
        ),
    )
    return parser


def _configure_stdio_logging(log_file: str | None) -> tuple[Any, Any, list[Any]]:
    """Safely redirect ``sys.stdout``/``sys.stderr`` for ``pythonw.exe`` and ``--log-file``.

    Returns ``(orig_stdout, orig_stderr, handles_to_close)`` for restoration in ``finally``.
    """
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    handles: list[Any] = []
    if log_file:
        path = Path(log_file)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        fh = path.open("a", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115
        handles.append(fh)
        sys.stdout = fh
        sys.stderr = fh
    else:
        if sys.stdout is None or sys.stderr is None:
            devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
            handles.append(devnull)
            if sys.stdout is None:
                sys.stdout = devnull
            if sys.stderr is None:
                sys.stderr = devnull
    return orig_stdout, orig_stderr, handles


def _restore_stdio_logging(orig_stdout: Any, orig_stderr: Any, handles: list[Any]) -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "flush"):
            with contextlib.suppress(Exception):
                stream.flush()
    sys.stdout = orig_stdout
    sys.stderr = orig_stderr
    for fh in handles:
        with contextlib.suppress(Exception):
            fh.close()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def resolve_hud_paths(
    hud_dir: str | None = None,
    hud_state_path: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve ``(state_path, control_path)`` for BalatroFSD_HUD integration."""
    if hud_state_path:
        state_path = Path(hud_state_path)
        control_path = state_path.parent / HUD_CONTROL_FILENAME
        return state_path, control_path
    if hud_dir:
        d = Path(hud_dir)
        return d / HUD_STATE_FILENAME, d / HUD_CONTROL_FILENAME
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidate = Path(appdata) / "Balatro" / "Mods" / "BalatroFSD_HUD"
        if candidate.is_dir():
            return candidate / HUD_STATE_FILENAME, candidate / HUD_CONTROL_FILENAME
    return None, None


def write_hud_state(path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write HUD state JSON with bounded retries; never crashes the loop."""
    global _HUD_STATE_WRITE_STREAK, _HUD_STATE_WRITE_SUPPRESSED
    global _HUD_STATE_WRITE_LAST_ERROR
    if path is None:
        return
    with _HUD_STATE_WRITE_LOCK:
        tmp_path = path.with_name(
            f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        )
        last_exc: OSError | None = None
        for attempt in range(1, HUD_STATE_WRITE_MAX_ATTEMPTS + 1):
            try:
                if path.parent and not path.parent.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    data = json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                except (TypeError, ValueError, OverflowError):
                    data = json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        default=str,
                    )
                tmp_path.write_text(data, encoding="utf-8")
                os.replace(tmp_path, path)
            except OSError as exc:
                last_exc = exc
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                if attempt < HUD_STATE_WRITE_MAX_ATTEMPTS:
                    time.sleep(HUD_STATE_WRITE_RETRY_BACKOFF_S * float(attempt))
                continue
            if _HUD_STATE_WRITE_STREAK > 0:
                suppressed = _HUD_STATE_WRITE_SUPPRESSED
                print(
                    "[balatrobot] HUD state write recovered after "
                    f"{_HUD_STATE_WRITE_STREAK} failed write(s)"
                    + (f" ({suppressed} suppressed)" if suppressed else ""),
                    file=sys.stderr,
                    flush=True,
                )
            _HUD_STATE_WRITE_STREAK = 0
            _HUD_STATE_WRITE_SUPPRESSED = 0
            _HUD_STATE_WRITE_LAST_ERROR = None
            return
        err_text = (
            f"{type(last_exc).__name__}: {last_exc}"
            if last_exc is not None
            else "unknown OSError"
        )
        if _HUD_STATE_WRITE_STREAK == 0 or err_text != _HUD_STATE_WRITE_LAST_ERROR:
            suppressed = _HUD_STATE_WRITE_SUPPRESSED
            print(
                "[balatrobot] HUD state write failed after "
                f"{HUD_STATE_WRITE_MAX_ATTEMPTS} attempt(s): {err_text}"
                + (f" (suppressed {suppressed} earlier)" if suppressed else ""),
                file=sys.stderr,
                flush=True,
            )
            _HUD_STATE_WRITE_SUPPRESSED = 0
            _HUD_STATE_WRITE_LAST_ERROR = err_text
        else:
            _HUD_STATE_WRITE_SUPPRESSED += 1
        _HUD_STATE_WRITE_STREAK += 1


def read_hud_control(path: Path | None) -> dict[str, Any] | None:
    """Safely read HUD control JSON written by F8/F9 hotkeys inside Balatro."""
    if path is None:
        return None
    try:
        if not path.is_file():
            return None
        with path.open("rb") as fh:
            raw_bytes = fh.read(MAX_HUD_CONTROL_BYTES + 1)
        if len(raw_bytes) > MAX_HUD_CONTROL_BYTES:
            return None
        text = raw_bytes.decode("utf-8")
        if not text.strip():
            return None
        parsed = parse_json_strict(text)
        if isinstance(parsed, dict):
            return parsed
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        RecursionError,
        MemoryError,
    ):
        return None
    except Exception:
        return None
    return None


def read_hud_control_cached(
    path: Path | None, cache: dict[str, Any]
) -> dict[str, Any] | None:
    """Read HUD control JSON, skipping reads when (mtime_ns, size) is unchanged."""
    if path is None:
        return None
    try:
        stat = path.stat()
        sig = (int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        cache["sig"] = None
        cache["data"] = None
        cache["seq"] = None
        return None
    if cache.get("sig") == sig and "data" in cache:
        cache["hits"] = int(cache.get("hits", 0)) + 1
        cached = cache.get("data")
        return dict(cached) if isinstance(cached, dict) else None
    data = read_hud_control(path)
    cache["sig"] = sig
    cache["data"] = data
    cache["seq"] = (
        data.get("seq", data.get("updated_at"))
        if isinstance(data, dict)
        else None
    )
    return dict(data) if isinstance(data, dict) else None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


_JSONL_DURABLE_EVENTS = frozenset(
    {"session_start", "game_over", "critical", "session_end"}
)


def _jsonl_record_requires_fsync(record: Mapping[str, Any]) -> bool:
    event = str(record.get("event") or "").strip().lower()
    if event in _JSONL_DURABLE_EVENTS:
        return True
    if record.get("terminal") is True:
        return True
    if str(record.get("severity") or "").strip().lower() == "critical":
        return True
    return str(record.get("outcome") or "").strip().lower() in ("win", "loss")


def _append_jsonl(path: str | None, record: dict[str, Any]) -> None:
    if not path:
        return
    for field in JSONL_TIMING_FIELDS:
        record.setdefault(field, None)
    out = Path(path)
    if out.parent and not out.parent.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
    durable = _jsonl_record_requires_fsync(record)
    with out.open("a", encoding="utf-8", buffering=1) as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()
        if durable:
            os.fsync(fh.fileno())


def _repo_git_sha() -> str:
    """Return current repo HEAD SHA for session_start headers; never raise."""
    repo_root = Path(__file__).resolve().parents[1]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and sha:
            return sha
    except Exception:
        pass
    return "unknown"


def _rounded_ms_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return round(_safe_nonneg_ms(value), 2)


def _elapsed_ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def choose_joker_reorder_plan(
    native_plan: Mapping[str, Any] | None,
    arithmetic_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Choose the native solver's improved plan over arithmetic tie-breaks.

    The native solver is the authoritative physics score/order path. The public
    arithmetic planner is only used when it improves ordering beyond the native
    plan (or when native is unavailable/no-op). If the native solver reports a
    score-improving reorder, it is never overridden by an arithmetic plan whose
    only justification is a canonical/tie-break order.
    """
    native = dict(native_plan) if isinstance(native_plan, Mapping) else {}
    arithmetic = dict(arithmetic_plan) if isinstance(arithmetic_plan, Mapping) else {}
    native_available = bool(native.get("available"))
    arithmetic_available = bool(arithmetic.get("available"))
    native_should = bool(native.get("should_rearrange"))
    arithmetic_should = bool(arithmetic.get("should_rearrange"))
    native_improved = bool(native.get("improved")) or (
        float(native.get("after_score") or 0.0)
        > float(native.get("before_score") or 0.0) + 1e-9
    )
    if native_available and native_should and native_improved:
        if (
            arithmetic_available
            and arithmetic_should
            and list(arithmetic.get("target_order") or [])
            == list(native.get("target_order") or [])
        ):
            return arithmetic
        return native
    if arithmetic_available and arithmetic_should:
        return arithmetic
    if native_available:
        return native
    if arithmetic_available:
        return arithmetic
    return native


MAX_LIVE_PIMC_PLAYER_VIEW_BYTES = 4 * 1024 * 1024


def _read_live_pimc_player_view(path: str | None) -> str | None:
    """Read the latest public PlayerView JSON text; None on missing/unreadable file."""
    if not path:
        return None
    try:
        view_path = Path(path)
        if not view_path.is_file():
            return None
        with view_path.open("rb") as fh:
            raw = fh.read(MAX_LIVE_PIMC_PLAYER_VIEW_BYTES + 1)
        if len(raw) > MAX_LIVE_PIMC_PLAYER_VIEW_BYTES:
            return None
        text = raw.decode("utf-8")
        return text if text.strip() else None
    except (OSError, UnicodeDecodeError):
        return None


def _resolve_cli_pacing(args: argparse.Namespace) -> str:
    """Resolve CLI pacing: explicit --pacing wins, else --turbo alias, else normal."""
    explicit = normalize_pacing_mode(getattr(args, "pacing", None))
    if explicit is not None:
        return explicit
    if bool(getattr(args, "turbo", False)):
        return "turbo"
    return "normal"


def _build_overlap_dwell_windows(args: argparse.Namespace) -> dict[str, tuple[float, float]]:
    """Return phase dwell (min_s, max_s) map with optional CLI ms overrides."""
    windows: dict[str, tuple[float, float]] = {
        str(phase): (float(bounds[0]), float(bounds[1]))
        for phase, bounds in DEFAULT_DWELL_WINDOWS_S.items()
    }
    min_raw = getattr(args, "live_overlap_normal_dwell_min_ms", None)
    max_raw = getattr(args, "live_overlap_normal_dwell_max_ms", None)
    min_s = None if min_raw is None else max(0.0, float(min_raw) / 1000.0)
    max_s = None if max_raw is None else max(0.0, float(max_raw) / 1000.0)
    if min_s is None and max_s is None:
        return windows
    for phase, (low, high) in list(windows.items()):
        new_low = low if min_s is None else min_s
        new_high = high if max_s is None else max_s
        if new_high < new_low:
            new_high = new_low
        windows[phase] = (new_low, new_high)
    return windows


def _load_native_anytime_symbols() -> tuple[Any, Any, str | None]:
    """Lazily load Worker-1 native AnytimePimcSession/PimcCancelHandle.

    Returns ``(session_cls, cancel_cls, error_reason)``; never raises so the
    live runner can gracefully degrade when the compiled extension predates the
    anytime PIMC feature.
    """
    try:
        native = importlib.import_module("balatro_fsd._native")
    except Exception as exc:  # noqa: BLE001 - optional extension
        return None, None, f"native_import_error:{type(exc).__name__}: {exc}"
    session_cls = getattr(native, "AnytimePimcSession", None)
    cancel_cls = getattr(native, "PimcCancelHandle", None)
    if session_cls is None:
        return None, cancel_cls, "native_symbol_missing:AnytimePimcSession"
    return session_cls, cancel_cls, None


def _make_overlap_session_factory(session_cls: Any, obs_version: str) -> Callable[[], Any]:
    obs_version_text = str(obs_version or "")

    def _factory() -> Any:
        if obs_version_text:
            try:
                return session_cls(
                    obs_version=obs_version_text,
                    seed_max_index=1999,
                    rayon_threads=1,
                )
            except TypeError:
                try:
                    return session_cls(obs_version_text, 1999, 1)
                except TypeError:
                    pass
        return session_cls()

    return _factory


def _make_overlap_cancel_factory(cancel_cls: Any) -> Callable[[], Any]:
    if cancel_cls is None:
        def _none() -> Any:
            return None

        return _none

    def _factory() -> Any:
        return cancel_cls()

    return _factory


def _build_overlap_obs_payload(
    player_view: Mapping[str, Any],
    candidates: list[Any],
    *,
    args: argparse.Namespace,
    decision_index: int = 0,
) -> tuple[dict[str, Any], list[bool]]:
    """Build Worker-1 anytime PIMC public obs_payload + candidate legal_mask."""
    sanitized_view = sanitize_public_player_view(player_view)
    candidate_specs: list[dict[str, int]] = []
    for candidate in candidates:
        candidate_specs.append(
            {
                "action_type": int(getattr(candidate, "action_type", 0)),
                "entity_slot": int(getattr(candidate, "entity_slot", 0)),
                "card_mask": int(getattr(candidate, "card_mask", 0)),
                "target_mask": int(getattr(candidate, "target_mask", 0)),
            }
        )
    payload: dict[str, Any] = {
        "snapshot": sanitized_view,
        "mode": "auto",
        "candidates": candidate_specs,
        "worlds_per_candidate": int(getattr(args, "live_overlap_worlds_k", 16)),
        "max_play_actions": int(getattr(args, "live_pimc_max_play_actions", 4)),
        "max_steps": int(getattr(args, "live_pimc_max_steps", 48)),
        # Bound each native rollout unit so a slow/stuck worker cannot retain
        # the session lock indefinitely after cancel (Rust default is 60s).
        "budget_ms": float(OVERLAP_ROLLOUT_BUDGET_MS),
        "seed_index": 0,
        "decision_index": int(decision_index),
    }
    legal_mask = [True for _ in candidate_specs]
    return payload, legal_mask


def _overlap_action_from_best(
    best: Any,
    candidates: list[Any],
) -> list[Any] | None:
    """Map Worker-1/scheduler best_action (index/pointer/action) to an action list."""
    if isinstance(best, bool):
        return None
    if isinstance(best, int):
        if 0 <= best < len(candidates):
            return list(candidates[best].action)
        return None
    if isinstance(best, Mapping):
        if "action" in best and isinstance(best.get("action"), (list, tuple)):
            return list(best["action"])
        if all(
            key in best
            for key in ("action_type", "entity_slot", "card_mask", "target_mask")
        ):
            try:
                target = (
                    int(best["action_type"]),
                    int(best["entity_slot"]),
                    int(best["card_mask"]),
                    int(best["target_mask"]),
                )
            except (TypeError, ValueError):
                target = None
            if target is not None:
                for candidate in candidates:
                    key = (
                        int(getattr(candidate, "action_type", -1)),
                        int(getattr(candidate, "entity_slot", -1)),
                        int(getattr(candidate, "card_mask", -1)),
                        int(getattr(candidate, "target_mask", -1)),
                    )
                    if key == target:
                        return list(candidate.action)
        return None
    if isinstance(best, (list, tuple)):
        if len(best) == 4 and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in best
        ):
            target = tuple(int(item) for item in best)
            for candidate in candidates:
                key = (
                    int(getattr(candidate, "action_type", -1)),
                    int(getattr(candidate, "entity_slot", -1)),
                    int(getattr(candidate, "card_mask", -1)),
                    int(getattr(candidate, "target_mask", -1)),
                )
                if key == target:
                    return list(candidate.action)
            return None
        if best and isinstance(best[0], str):
            return list(best)
    return None


def _map_overlap_scheduler_decision(
    scheduler_decision: Any,
    *,
    candidates: list[Any],
    baseline: ActionDecision,
    snapshot: Mapping[str, Any],
    policy: Any,
) -> ActionDecision:
    """Map a scheduler decision back to a validated-later ActionDecision."""
    from balatro_fsd.live.overlap_scheduler import (
        evaluate_overlap_override_guard,
        policy_top_probability,
    )

    status = str(getattr(scheduler_decision, "status", ""))
    extra = getattr(scheduler_decision, "extra", None)
    fallback_ran = bool(isinstance(extra, Mapping) and extra.get("fallback_ran"))
    best = getattr(scheduler_decision, "best_action", None)
    mapped_action: list[Any] | None = None
    if status == "ready" or (status == "fallback" and fallback_ran):
        mapped_action = _overlap_action_from_best(best, candidates)
    elif status == "fallback":
        mapped_action = _overlap_action_from_best(best, [])
    def _attach_guard_fields(fields: Mapping[str, Any]) -> None:
        try:
            current_extra = getattr(scheduler_decision, "extra", None)
            if isinstance(current_extra, dict):
                current_extra.update(fields)
            elif isinstance(current_extra, Mapping):
                scheduler_decision.extra = {**dict(current_extra), **dict(fields)}
            else:
                scheduler_decision.extra = dict(fields)
        except Exception:  # noqa: BLE001 - telemetry must never break decision
            pass

    baseline_action = getattr(baseline, "action", None)

    def _non_override_guard_fields(reason: str) -> dict[str, Any]:
        policy_prob = policy_top_probability(
            baseline_action, getattr(baseline, "proposals", None)
        )
        raw_delta: Any = None
        if isinstance(extra, Mapping) and extra.get("search_delta") is not None:
            raw_delta = extra.get("search_delta")
        else:
            raw_delta = getattr(scheduler_decision, "search_delta", None)
        search_delta: float | None = None
        if (
            isinstance(raw_delta, (int, float))
            and not isinstance(raw_delta, bool)
            and math.isfinite(float(raw_delta))
        ):
            search_delta = float(raw_delta)
        return {
            "override_accepted": False,
            "override_rejected_reason": reason,
            "override_guard_reason": reason,
            "policy_prob": policy_prob,
            "search_delta": search_delta,
        }

    if mapped_action is None:
        if status == "ready":
            _attach_guard_fields(_non_override_guard_fields("unmapped_action"))
        return baseline
    phase = str(snapshot.get("phase") or "")
    if mapped_action and str(mapped_action[0]) == "Reroll":
        try:
            rerolls = int(getattr(policy, "rerolls_this_shop", 0) or 0)
        except (TypeError, ValueError):
            rerolls = 0
        guarded, _overridden = apply_shop_reroll_guard(
            mapped_action, phase=phase, rerolls_this_shop=min(rerolls, SHOP_REROLL_CAP)
        )
        if guarded is not None:
            mapped_action = list(guarded)

    def _same_action(left: Any, right: Any) -> bool:
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(
                _same_action(a, b) for a, b in zip(left, right, strict=True)
            )
        return left == right

    if not _same_action(mapped_action, baseline_action):
        policy_prob = policy_top_probability(
            baseline_action, getattr(baseline, "proposals", None)
        )
        guard = evaluate_overlap_override_guard(
            scheduler_decision,
            baseline_action=baseline_action,
            mapped_action=mapped_action,
            candidates=candidates,
            snapshot=snapshot,
            baseline_expected_score=getattr(baseline, "expected_score", None),
            policy_prob=policy_prob,
        )
        fields = guard.telemetry_fields()
        _attach_guard_fields(fields)
        try:
            scheduler_decision.search_delta = guard.search_delta
            scheduler_decision.valid_worlds = guard.valid_worlds
        except Exception:  # noqa: BLE001 - optional attributes for duck-typed mocks
            pass
        if not guard.accepted:
            return baseline
    elif status == "ready":
        _attach_guard_fields(_non_override_guard_fields("same_action"))
    source = str(getattr(baseline, "source", "") or "")
    overlap_source = f"{source}:overlap_pimc" if source else "overlap_pimc"
    return ActionDecision(
        schema_version=baseline.schema_version,
        mode=baseline.mode,
        should_execute=baseline.should_execute,
        action=list(mapped_action),
        proposals=list(baseline.proposals),
        expected_score=baseline.expected_score,
        p_win=baseline.p_win,
        latency_ms=baseline.latency_ms,
        source=overlap_source,
    )


def _overlap_decision_telemetry(
    scheduler_decision: Any,
    *,
    fallback_pacing: str,
    default_status: str,
) -> dict[str, Any]:
    """Return additive JSONL telemetry fields from a SchedulerDecision."""
    if scheduler_decision is None:
        return {
            "pacing_mode": fallback_pacing,
            "anim_overlap_ms": 0.0,
            "dwell_pad_ms": 0.0,
            "overlap_pimc_status": default_status,
            "overlap_pimc_fallback_reason": None,
            "overlap_pimc_skip_reason": None,
            "overlap_pimc_chunks": 0,
            "overlap_pimc_early_stopped": False,
            "overlap_pimc_cancelled": False,
            "overlap_pimc_fingerprint_mismatch": False,
            "overlap_pimc_rollouts": 0,
            "overlap_pimc_join_wait_ms": 0.0,
            "overlap_pimc_compute_ms": 0.0,
            "overlap_pimc_call_ms": 0.0,
            "overlap_pimc_lock_wait_ms": 0.0,
            "overlap_pimc_unhidden_stall_ms": 0.0,
            "overlap_pimc_pending_elapsed_ms": 0.0,
        }
    pacing = normalize_pacing_mode(getattr(scheduler_decision, "pacing_mode", None))
    extra = getattr(scheduler_decision, "extra", None)
    data: dict[str, Any] = {
        "pacing_mode": pacing or fallback_pacing,
        "anim_overlap_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "anim_overlap_ms", 0.0)), 3
        ),
        "dwell_pad_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "dwell_pad_ms", 0.0)), 3
        ),
        "overlap_pimc_status": str(getattr(scheduler_decision, "status", default_status)),
        "overlap_pimc_fallback_reason": getattr(
            scheduler_decision, "fallback_reason", None
        ),
        "overlap_pimc_skip_reason": getattr(scheduler_decision, "skip_reason", None),
        "overlap_pimc_chunks": int(getattr(scheduler_decision, "pimc_chunks", 0) or 0),
        "overlap_pimc_early_stopped": bool(
            getattr(scheduler_decision, "pimc_early_stopped", False)
        ),
        "overlap_pimc_cancelled": bool(
            getattr(scheduler_decision, "pimc_cancelled", False)
        ),
        "overlap_pimc_fingerprint_mismatch": bool(
            getattr(scheduler_decision, "fingerprint_mismatch", False)
        ),
        "overlap_pimc_rollouts": int(
            getattr(scheduler_decision, "rollouts_done", 0) or 0
        ),
        "overlap_pimc_join_wait_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "join_wait_ms", 0.0)), 3
        ),
        "overlap_pimc_compute_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "compute_elapsed_ms", 0.0)), 3
        ),
        "overlap_pimc_call_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "call_elapsed_ms", 0.0)), 3
        ),
        "overlap_pimc_lock_wait_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "lock_wait_ms", 0.0)), 3
        ),
        "overlap_pimc_unhidden_stall_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "unhidden_stall_ms", 0.0)), 3
        ),
        "overlap_pimc_pending_elapsed_ms": round(
            _safe_nonneg_ms(getattr(scheduler_decision, "pending_elapsed_ms", 0.0)), 3
        ),
    }
    extra_map = extra if isinstance(extra, Mapping) else {}
    data["overlap_pimc_valid_worlds"] = int(
        extra_map.get(
            "valid_worlds", getattr(scheduler_decision, "valid_worlds", 0) or 0
        )
        or 0
    )
    search_delta_raw = extra_map.get(
        "search_delta", getattr(scheduler_decision, "search_delta", None)
    )
    if isinstance(search_delta_raw, (int, float)) and not isinstance(
        search_delta_raw, bool
    ):
        if math.isfinite(float(search_delta_raw)):
            data["overlap_pimc_search_delta"] = float(search_delta_raw)
    for guard_key in (
        "override_accepted",
        "override_rejected_reason",
        "override_guard_reason",
        "policy_prob",
        "policy_action",
        "policy_action_type",
        "search_action",
        "search_action_type",
        "search_delta",
        "search_required_margin",
        "valid_worlds",
        "rollouts",
        "search_lethal",
        "search_cancelled",
        "search_early_stopped",
        "search_finished",
    ):
        if guard_key in extra_map:
            value = extra_map[guard_key]
            data[guard_key] = value
            data[f"overlap_pimc_{guard_key}"] = value
    fingerprint = getattr(scheduler_decision, "fingerprint", None)
    if isinstance(fingerprint, str) and fingerprint:
        data["overlap_pimc_fingerprint"] = fingerprint[:128]
    compute_tier = (
        extra.get("compute_tier") if isinstance(extra, Mapping) else None
    )
    if isinstance(compute_tier, str) and compute_tier:
        data["overlap_pimc_tier"] = compute_tier
    error = getattr(scheduler_decision, "error", None)
    if isinstance(error, str) and error:
        data["overlap_pimc_error"] = error[:256]
    return data


def _overlap_pimc_active_status(status: Any) -> bool:
    """True only while overlap scheduler is genuinely active (not fallback/off)."""
    text = str(status or "").strip().lower()
    if not text or text == "off":
        return False
    if text.startswith("fallback") or text in {"error", "closed", "disabled"}:
        return False
    return True


def _safe_nonneg_ms(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return out if math.isfinite(out) and out >= 0.0 else 0.0


def _opt_nonneg_ms(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(out) or out < 0.0:
        return None
    return round(out, 3)


def _latency_percentile_ms(samples: Any, q: float) -> float | None:
    clean = sorted(
        float(v)
        for v in samples
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        and float(v) >= 0.0
    )
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 4)
    pos = max(0.0, min(1.0, float(q))) * (len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, lo + 1)
    frac = pos - lo
    return round(clean[lo] * (1.0 - frac) + clean[hi] * frac, 4)


def _budget_status(p95_ms: float | None, limit_ms: float, n: int) -> str:
    if p95_ms is None or n <= 0:
        return "SKIP"
    return "WARN" if p95_ms > limit_ms else "PASS"


class LatencyTierCollector:
    """Bounded rolling collector emitting Section 3 additive ``latency_tiers``."""

    def __init__(self, *, window: int = 2048) -> None:
        cap = max(1, int(window))
        self._samples: dict[str, deque[float]] = {
            key: deque(maxlen=cap)
            for key in (
                "t1_rpc",
                "t1_lua_export",
                "t1_recv_wait",
                "t1_json_parse",
                "t1_translate",
                "t1_poll_sleep",
                "t2_policy",
                "t2_encode",
                "t2_model",
                "t2_mask",
                "t3_compute",
                "t3_stall",
                "t3_lock_wait",
                "t3_dwell_pad",
                "t4_normal",
                "t4_blind_boundary",
                "t4_pre_hold",
                "t4_debounce_sleep",
                "t4_rpc_ack",
                "t4_commit_settle",
                "t4_ui_retry",
            )
        }
        self.t3_fallback_count = 0
        self.t3_deadline_exceeded_count = 0

    def _add(self, bucket: str, value: Any) -> None:
        val = _opt_nonneg_ms(value)
        if val is not None:
            self._samples[bucket].append(val)

    def record_step(self, fields: Mapping[str, Any]) -> None:
        self._add("t1_rpc", fields.get("t1_rpc_ms"))
        self._add("t1_lua_export", fields.get("t1_lua_export_ms"))
        self._add("t1_recv_wait", fields.get("t1_recv_wait_ms"))
        self._add("t1_json_parse", fields.get("t1_json_parse_ms"))
        self._add("t1_translate", fields.get("t1_adapter_translate_ms"))
        self._add("t1_poll_sleep", fields.get("t1_poll_sleep_ms"))
        self._add("t2_policy", fields.get("t2_policy_ms"))
        self._add("t2_encode", fields.get("t2_encode_ms"))
        self._add("t2_model", fields.get("t2_model_ms"))
        self._add("t2_mask", fields.get("t2_mask_ms"))
        self._add("t3_compute", fields.get("t3_pimc_compute_ms"))
        self._add("t3_stall", fields.get("t3_pimc_stall_ms"))
        self._add("t3_lock_wait", fields.get("t3_pimc_lock_wait_ms"))
        self._add("t3_dwell_pad", fields.get("t3_pimc_dwell_pad_ms"))
        if bool(fields.get("t3_pimc_fallback")):
            self.t3_fallback_count += 1
        if bool(fields.get("t3_pimc_deadline_exceeded")):
            self.t3_deadline_exceeded_count += 1
        is_bb = bool(fields.get("t4_is_blind_boundary"))
        tempo = fields.get("t4_total_tempo_ms")
        if tempo is None:
            tempo = fields.get("t4_rpc_ack_ms")
        if is_bb:
            self._add("t4_blind_boundary", tempo)
        else:
            self._add("t4_normal", tempo)
        self._add("t4_pre_hold", fields.get("t4_pre_dispatch_hold_ms"))
        self._add("t4_debounce_sleep", fields.get("t4_debounce_sleep_ms"))
        self._add("t4_rpc_ack", fields.get("t4_rpc_ack_ms"))
        commit_ms = _opt_nonneg_ms(fields.get("t4_commit_ms"))
        settle_ms = _opt_nonneg_ms(fields.get("t4_settle_ms"))
        if commit_ms is not None or settle_ms is not None:
            self._samples["t4_commit_settle"].append(
                (commit_ms or 0.0) + (settle_ms or 0.0)
            )
        self._add("t4_ui_retry", fields.get("t4_ui_retry_wait_ms"))

    def rollup(self) -> dict[str, Any]:
        s = self._samples
        t1_n = len(s["t1_rpc"])
        t2_n = len(s["t2_policy"])
        t3_cn = len(s["t3_compute"])
        t3_sn = len(s["t3_stall"])
        t4_nn = len(s["t4_normal"])
        t4_bn = len(s["t4_blind_boundary"])
        t1_p95 = _latency_percentile_ms(s["t1_rpc"], 0.95)
        t2_p95 = _latency_percentile_ms(s["t2_policy"], 0.95)
        t3_sp95 = _latency_percentile_ms(s["t3_stall"], 0.95)
        t4_bp95 = _latency_percentile_ms(s["t4_blind_boundary"], 0.95)
        denom = max(t3_cn, t3_sn)
        fb_cnt = min(self.t3_fallback_count, denom) if denom > 0 else 0
        fb_rate = round(fb_cnt / denom, 6) if denom > 0 else 0.0
        return {
            "schema_version": "1.0.0",
            "unit": "ms",
            "mode": "live",
            "batch_size_mean": 1.0,
            "t1_rpc_p50_ms": _latency_percentile_ms(s["t1_rpc"], 0.50),
            "t1_rpc_p95_ms": t1_p95,
            "t1_rpc_p99_ms": _latency_percentile_ms(s["t1_rpc"], 0.99),
            "t1_rpc_n": t1_n,
            "t1_rpc_breakdown_p95_ms": {
                "lua_export_ms": _latency_percentile_ms(s["t1_lua_export"], 0.95),
                "recv_wait_ms": _latency_percentile_ms(s["t1_recv_wait"], 0.95),
                "json_parse_ms": _latency_percentile_ms(s["t1_json_parse"], 0.95),
                "adapter_translate_ms": _latency_percentile_ms(s["t1_translate"], 0.95),
                "poll_sleep_excluded_ms": _latency_percentile_ms(s["t1_poll_sleep"], 0.95),
            },
            "t2_policy_p50_ms": _latency_percentile_ms(s["t2_policy"], 0.50),
            "t2_policy_p95_ms": t2_p95,
            "t2_policy_p99_ms": _latency_percentile_ms(s["t2_policy"], 0.99),
            "t2_policy_n": t2_n,
            "t2_policy_synced": False,
            "t2_policy_breakdown_p95_ms": {
                "native_encode_ms": _latency_percentile_ms(s["t2_encode"], 0.95),
                "h2d_ms": None,
                "model_forward_ms": _latency_percentile_ms(s["t2_model"], 0.95),
                "mask_decode_ms": _latency_percentile_ms(s["t2_mask"], 0.95),
                "diag_overhead_excluded_ms": None,
            },
            "t3_pimc_compute_p50_ms": _latency_percentile_ms(s["t3_compute"], 0.50),
            "t3_pimc_compute_p95_ms": _latency_percentile_ms(s["t3_compute"], 0.95),
            "t3_pimc_compute_p99_ms": _latency_percentile_ms(s["t3_compute"], 0.99),
            "t3_pimc_compute_n": t3_cn,
            "t3_pimc_stall_p50_ms": _latency_percentile_ms(s["t3_stall"], 0.50),
            "t3_pimc_stall_p95_ms": t3_sp95,
            "t3_pimc_stall_p99_ms": _latency_percentile_ms(s["t3_stall"], 0.99),
            "t3_pimc_stall_n": t3_sn,
            "t3_pimc_fallback_count": fb_cnt,
            "t3_pimc_fallback_rate": fb_rate,
            "t3_pimc_deadline_exceeded_count": int(self.t3_deadline_exceeded_count),
            "t3_pimc_lock_wait_p95_ms": _latency_percentile_ms(s["t3_lock_wait"], 0.95),
            "t3_pimc_dwell_pad_p95_ms": _latency_percentile_ms(s["t3_dwell_pad"], 0.95),
            "t4_action_tempo_normal_p50_ms": _latency_percentile_ms(s["t4_normal"], 0.50),
            "t4_action_tempo_normal_p95_ms": _latency_percentile_ms(s["t4_normal"], 0.95),
            "t4_action_tempo_normal_p99_ms": _latency_percentile_ms(s["t4_normal"], 0.99),
            "t4_action_tempo_normal_n": t4_nn,
            "t4_blind_boundary_p50_ms": _latency_percentile_ms(s["t4_blind_boundary"], 0.50),
            "t4_blind_boundary_p95_ms": t4_bp95,
            "t4_blind_boundary_p99_ms": _latency_percentile_ms(s["t4_blind_boundary"], 0.99),
            "t4_blind_boundary_n": t4_bn,
            "t4_barrier_breakdown_p95_ms": {
                "pre_dispatch_hold_ms": _latency_percentile_ms(s["t4_pre_hold"], 0.95),
                "debounce_sleep_ms": _latency_percentile_ms(s["t4_debounce_sleep"], 0.95),
                "rpc_ack_ms": _latency_percentile_ms(s["t4_rpc_ack"], 0.95),
                "commit_to_settle_ms": _latency_percentile_ms(s["t4_commit_settle"], 0.95),
                "ui_retry_wait_ms": _latency_percentile_ms(s["t4_ui_retry"], 0.95),
            },
            "budget_checks_warn_only": {
                "t1_rpc_p95_ms": {
                    "limit_ms": 5.0,
                    "status": _budget_status(t1_p95, 5.0, t1_n),
                },
                "t2_policy_p95_ms": {
                    "limit_ms": 20.0,
                    "hard_limit_ms": 100.0,
                    "status": _budget_status(t2_p95, 20.0, t2_n),
                },
                "t3_pimc_stall_p95_ms": {
                    "limit_ms": 30.0,
                    "status": _budget_status(t3_sp95, 30.0, t3_sn),
                },
                "t4_blind_boundary_p95_ms": {
                    "limit_ms": 80.0,
                    "status": _budget_status(t4_bp95, 80.0, t4_bn),
                },
            },
        }


def _state_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": snapshot.get("phase"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "dollars": snapshot.get("dollars"),
        "hands_left": snapshot.get("hands_left"),
        "discards_left": snapshot.get("discards_left"),
        "hand_size": len(snapshot.get("hand") or []),
        "jokers": len(snapshot.get("jokers") or []),
        "consumables": len(snapshot.get("consumables") or []),
        "shop_items": len(snapshot.get("shop_items") or []),
        "pack_cards": len(snapshot.get("pack_cards") or []),
    }


def _action_label(action: list[Any] | None) -> str:
    if not action:
        return "-"
    op = str(action[0])
    if len(action) == 1:
        return op
    if op in ("PlayHand", "Discard") and isinstance(action[1], list):
        return f"{op} {action[1]}"
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def _selected_hand_targets(action: list[Any] | None) -> list[int]:
    """Return explicit hand-card targets from PickPackCard/UseConsumable/BuyAndUse."""
    if not action or len(action) < 3:
        return []
    if str(action[0]) not in ("PickPackCard", "UseConsumable", "BuyAndUse"):
        return []
    targets = action[2]
    if isinstance(targets, Mapping):
        for key in ("target_hand_indices", "card_indices", "hand", "targets"):
            raw_list = targets.get(key)
            if isinstance(raw_list, (list, tuple)):
                targets = raw_list
                break
        else:
            return []
    if not isinstance(targets, (list, tuple)):
        return []
    out: list[int] = []
    for raw in targets:
        if isinstance(raw, bool):
            continue
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            out.append(idx)
    return out


def _target_telemetry(
    action: list[Any] | None,
    model_target_info: Mapping[str, Any] | None,
    *,
    used_fallback: bool,
) -> dict[str, Any]:
    """Describe chosen hand targets and whether they came from the model head."""
    op = str(action[0]) if action else ""
    hand_targets = _selected_hand_targets(action)
    raw_mask = 0
    model_source = "none"
    model_targets: list[int] | None = None
    if isinstance(model_target_info, Mapping):
        try:
            raw_mask = int(model_target_info.get("card_target_mask", 0) or 0) & 0xFFFF
        except (TypeError, ValueError):
            raw_mask = 0
        raw_model_targets = model_target_info.get("hand_targets")
        if isinstance(raw_model_targets, (list, tuple)):
            model_targets = [int(v) for v in raw_model_targets if isinstance(v, (int, float))]
        model_source = str(model_target_info.get("target_source") or "none")
    source = "none"
    if op in ("PickPackCard", "UseConsumable"):
        if hand_targets:
            if (
                model_source == "model"
                and model_targets is not None
                and model_targets == hand_targets
            ):
                source = "model"
            elif used_fallback and model_source != "model":
                source = "fallback"
            elif used_fallback and model_targets != hand_targets:
                source = "fallback"
            else:
                source = "model"
        elif model_source == "model":
            source = "model"
    derived_mask = 0
    for idx in hand_targets:
        if 0 <= idx < 16:
            derived_mask |= 1 << idx
    if op in ("PickPackCard", "UseConsumable") and hand_targets:
        if not (
            model_source == "model"
            and model_targets is not None
            and model_targets == hand_targets
            and raw_mask != 0
        ):
            raw_mask = derived_mask
    elif raw_mask == 0 and hand_targets:
        raw_mask = derived_mask
    return {
        "hand_targets": hand_targets,
        "target_source": source,
        "target_mask": int(raw_mask),
    }


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                last_error = int(kernel32.GetLastError())
                # 5=ERROR_ACCESS_DENIED: process exists but requires privilege.
                if last_error == 5:
                    return True
                # 87=ERROR_INVALID_PARAMETER / 1168=ERROR_NOT_FOUND: clearly dead.
                if last_error in (87, 1168):
                    return False
                # Be conservative: unknown OpenProcess errors are not proof of death.
                return True
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == 259  # STILL_ACTIVE
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            # Fall through to os.kill fallback when ctypes is unavailable.
            pass
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        err = getattr(exc, "errno", None)
        if err == errno.ESRCH:
            return False
        # EPERM / unknown errors: treat as alive unless clearly absent.
        return True


class SingleInstanceLock:
    """PID-backed single-instance lock using atomic O_CREAT|O_EXCL acquisition."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.pid = os.getpid()
        self.started_at = time.time()
        self.updated_at = self.started_at
        self._acquired = False
        self._last_written_payload: bytes | None = None

    def _payload(self) -> bytes:
        return json.dumps(
            {
                "pid": self.pid,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "heartbeat_at": self.updated_at,
            },
            separators=(",", ":"),
        ).encode("utf-8")

    def _create_exclusive(self) -> bool:
        fd = os.open(
            str(self.path),
            os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            0o644,
        )
        try:
            payload = self._payload()
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        self._acquired = True
        self._last_written_payload = payload
        return True

    def _read_owner(self) -> tuple[int, str | None]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return 0, None
        try:
            existing = json.loads(raw)
            old_pid = int(existing.get("pid", 0)) if isinstance(existing, dict) else 0
        except (ValueError, TypeError, json.JSONDecodeError):
            old_pid = 0
        return old_pid, raw

    def _read_owner_stable(self) -> tuple[int, str | None]:
        # A concurrent creator can briefly expose an empty/partial file between
        # O_CREAT|O_EXCL and write; retry briefly before treating it as stale.
        old_pid, raw = self._read_owner()
        for _ in range(3):
            if raw is None or old_pid > 0:
                return old_pid, raw
            time.sleep(0.01)
            old_pid, raw = self._read_owner()
        return old_pid, raw

    def acquire(self) -> bool:
        try:
            if self.path.parent and not self.path.parent.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
            # First attempt is the common no-contention atomic create path.
            try:
                return self._create_exclusive()
            except FileExistsError:
                pass
            for _ in range(3):
                old_pid, raw_before = self._read_owner_stable()
                if raw_before is None:
                    # Owner released between attempts; retry exclusive create.
                    try:
                        return self._create_exclusive()
                    except FileExistsError:
                        continue
                if old_pid and _is_pid_alive(old_pid):
                    return False
                # Stale/dead lock: serialize stale removal with a secondary atomic
                # guard so two reclaimers cannot unlink each other's fresh lock.
                reclaim_path = self.path.with_name(f".{self.path.name}.reclaim")
                try:
                    guard_fd = os.open(
                        str(reclaim_path),
                        os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                        0o644,
                    )
                except FileExistsError:
                    return False
                except OSError:
                    return False
                try:
                    current_pid, raw_after = self._read_owner_stable()
                    if raw_after is not None and raw_after != raw_before:
                        continue
                    if current_pid and _is_pid_alive(current_pid):
                        return False
                    print(
                        f"[balatrobot] reclaiming stale lock {self.path} "
                        f"(recorded pid={current_pid if current_pid > 0 else 'missing/invalid'} "
                        "is not alive)",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        self.path.unlink()
                    except FileNotFoundError:
                        pass
                    try:
                        return self._create_exclusive()
                    except FileExistsError:
                        continue
                finally:
                    os.close(guard_fd)
                    try:
                        reclaim_path.unlink()
                    except OSError:
                        pass
            return False
        except OSError:
            return False

    def refresh(
        self, *, min_interval_s: float = 0.0, now: float | None = None
    ) -> bool:
        """Refresh lock heartbeat while held; never overwrites another owner's lock."""
        if not self._acquired:
            return False
        try:
            owner, raw = self._read_owner()
            if owner != self.pid:
                return False
            current = time.monotonic() if now is None else float(now)
            last_refresh = getattr(self, "_last_refresh_mono", None)
            if (
                min_interval_s > 0.0
                and last_refresh is not None
                and (current - last_refresh) < min_interval_s
            ):
                return True
            self.updated_at = time.time()
            payload = self._payload()
            if payload == self._last_written_payload and payload.decode("utf-8") == raw:
                self._last_refresh_mono = current
                return True
            tmp_path = self.path.with_name(f".{self.path.name}.tmp.{self.pid}")
            tmp_path.write_text(payload.decode("utf-8"), encoding="utf-8")
            os.replace(tmp_path, self.path)
            self._last_written_payload = payload
            self._last_refresh_mono = current
            return True
        except OSError:
            return False

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            if self.path.exists():
                owner, _raw = self._read_owner()
                if owner == self.pid:
                    self.path.unlink(missing_ok=True)
        except OSError:
            pass
        self._acquired = False


class TransitionState:
    """Single-owner transition/cooldown state machine for live auto-restart paths."""

    def __init__(self, *, post_start_cooldown_s: float = 4.5) -> None:
        self.transition_in_progress = False
        self.post_start_cooldown_s = max(0.0, float(post_start_cooldown_s))
        self.post_start_cooldown_until = 0.0
        self.last_start_at = 0.0
        self.transition_count = 0
        self.blocked_transition_count = 0
        self.last_cancel_reason: str | None = None

    def in_post_start_cooldown(self, now: float | None = None) -> bool:
        if self.post_start_cooldown_until <= 0.0:
            return False
        current = time.monotonic() if now is None else float(now)
        return current < self.post_start_cooldown_until

    def post_start_cooldown_remaining_s(self, now: float | None = None) -> float:
        if not self.in_post_start_cooldown(now):
            return 0.0
        current = time.monotonic() if now is None else float(now)
        return max(0.0, self.post_start_cooldown_until - current)

    def try_begin_transition(self, now: float | None = None) -> bool:
        if self.transition_in_progress or self.in_post_start_cooldown(now):
            self.blocked_transition_count += 1
            return False
        self.transition_in_progress = True
        self.last_cancel_reason = None
        return True

    def end_transition(self) -> None:
        self.transition_in_progress = False

    def mark_started(self, now: float | None = None) -> None:
        current = time.monotonic() if now is None else float(now)
        self.last_start_at = current
        self.post_start_cooldown_until = current + self.post_start_cooldown_s
        self.transition_count += 1

    def reset_cooldown(self) -> None:
        self.post_start_cooldown_until = 0.0


def wait_for_server(
    client: BalatroBotRPCClient,
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.5,
) -> bool:
    """Poll ``health`` endpoint until ready or ``timeout_s`` elapses."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            client.check_health()
            return True
        except (
            BalatroBotRPCError,
            BalatroBotTransportError,
            BalatroBotProtocolError,
            ActionDispatcherError,
        ):
            if time.monotonic() >= deadline:
                return False
            if poll_s > 0:
                time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))


def _bounded_restart_rpc_timeout_s(client: Any) -> float | None:
    """Return a bounded timeout for direct restart/state RPCs."""
    cap = float(NO_META_ACTION_RPC_TIMEOUT_S)
    existing = getattr(client, "timeout", None)
    if (
        not isinstance(existing, bool)
        and isinstance(existing, (int, float))
        and math.isfinite(float(existing))
        and float(existing) > 0.0
    ):
        return min(float(existing), cap)
    return cap


def _restart_rpc_call(
    client: Any,
    method: str,
    *,
    timeout_s: float | None = None,
    **kwargs: Any,
) -> Any:
    """Call restart ``menu``/``start``/``gamestate`` with a bounded timeout."""
    bounded_timeout_s = (
        _bounded_restart_rpc_timeout_s(client)
        if timeout_s is None
        else timeout_s
    )
    call_fn = getattr(client, "call", None)
    if callable(call_fn):
        params = {key: value for key, value in kwargs.items() if value is not None}
        try:
            return call_fn(method, params, timeout=bounded_timeout_s)
        except TypeError:
            # Test/legacy fake clients exposing an incompatible call() shape.
            pass
    if method == "menu":
        return client.menu()
    if method == "gamestate":
        return client.gamestate()
    if method == "start":
        return client.start(**kwargs)
    raise ValueError(f"unsupported restart RPC method: {method!r}")


def _restart_run(
    client: BalatroBotRPCClient,
    *,
    deck: str,
    stake: str,
    seed: str | None = None,
    menu_timeout_s: float = 10.0,
    menu_poll_s: float = 0.2,
    menu_stable_polls: int = 2,
    menu_cooldown_s: float = 0.5,
    min_poll_interval_s: float = 0.0,
    transition_state: TransitionState | None = None,
    abort_check: Callable[[], str | None] | None = None,
    from_phase: SessionPhase | str | None = None,
    verified_win: bool = False,
) -> bool:
    """Safely restart via ``GAME_OVER -> MENU(settle) -> BLIND_SELECT``.

    coder/balatrobot v1.5.2 ``endpoints/start.lua`` unconditionally calls
    ``G.GAME.viewed_back:change_to()`` after ``setup_run()``. Current Steamodded
    run-select can omit ``viewed_back`` on that path (coder/balatrobot#244), so
    the repo-owned BalatroFSD_HUD mod wraps ``setup_run`` to restore a compatible
    ``viewed_back`` before start executes. Always route through ``menu()`` and
    require consecutive ``MENU`` gamestate polls + menu cooldown before calling
    start so GAME_OVER/menu transitions cannot overlap start(); callers still
    recover from a transient viewed_back failure via bounded menu re-settle
    retries. The canonical SM-1 phase table validates the two-step
    ``GAME_OVER -> MENU -> BLIND_SELECT`` chain (direct ``GAME_OVER ->
    BLIND_SELECT`` restart is forbidden). Returns ``False`` when blocked by an
    in-progress or post-start cooldown transition (no RPC sent).
    """
    deck_norm = normalize_deck_for_start(deck)
    stake_norm = normalize_stake_for_start(stake)
    if deck_norm is None or stake_norm is None:
        raise ValueError(
            f"invalid deck/stake for restart start RPC: deck={deck!r} stake={stake!r}"
        )
    source_phase: SessionPhase | None = None
    if from_phase is not None:
        source_phase = normalize_session_phase(from_phase)
        if source_phase is None:
            raise ValueError(f"unsupported restart from_phase: {from_phase!r}")
        if source_phase is SessionPhase.GAME_OVER and not validate_phase_transition(
            source_phase, SessionPhase.MENU
        ):
            raise ValueError("SM-1 requires GAME_OVER -> MENU restart transition")
    state = transition_state

    def _cancelled(reason: str) -> bool:
        if state is not None:
            state.last_cancel_reason = reason
        return False

    if state is not None and not state.try_begin_transition():
        return False
    try:
        if abort_check is not None:
            reason = abort_check()
            if reason:
                return _cancelled(reason)
        t_menu = time.monotonic()
        required_stable = max(1, int(menu_stable_polls))
        min_cooldown = max(0.0, float(menu_cooldown_s))
        deadline = t_menu + max(float(menu_timeout_s), min_cooldown + 0.001)
        menu_transition = InFlightTransition()
        if source_phase is SessionPhase.GAME_OVER:
            menu_transition.begin(
                "menu",
                source_phase,
                (SessionPhase.MENU,),
                ttl_s=max(0.001, deadline - t_menu),
                now=t_menu,
            )
        # Skip redundant menu() RPC when already in MENU so we do not trigger
        # an overlapping go_to_menu()/screenwipe transition right before start().
        if source_phase is not SessionPhase.MENU:
            try:
                _restart_rpc_call(client, "menu")
            except BalatroBotRPCError as exc:
                err_name = (exc.error_name or "").upper()
                if "INVALID_STATE" not in err_name and exc.code != -32002:
                    raise

        stable_count = 0
        in_menu = False
        menu_transition_matched = source_phase is not SessionPhase.GAME_OVER
        menu_transition_timed_out = False
        while True:
            if state is not None and not state.transition_in_progress:
                return False
            if abort_check is not None:
                reason = abort_check()
                if reason:
                    return _cancelled(reason)
            gs = _restart_rpc_call(client, "gamestate")
            cur_state = raw_gamestate_state(gs)
            now = time.monotonic()
            observed_phase = normalize_session_phase(cur_state)
            if source_phase is None and observed_phase is not None:
                if observed_phase is not SessionPhase.MENU:
                    source_phase = observed_phase
                    if source_phase is SessionPhase.GAME_OVER:
                        if not validate_phase_transition(
                            source_phase, SessionPhase.MENU
                        ):
                            raise ValueError(
                                "SM-1 requires GAME_OVER -> MENU restart transition"
                            )
                        menu_transition.begin(
                            "menu",
                            source_phase,
                            (SessionPhase.MENU,),
                            ttl_s=max(0.001, deadline - now),
                            now=now,
                        )
                        menu_transition_matched = False
            if (
                source_phase is SessionPhase.GAME_OVER
                and observed_phase is not None
                and observed_phase is not SessionPhase.MENU
                and observed_phase is not SessionPhase.GAME_OVER
                and not validate_phase_transition(source_phase, observed_phase)
            ):
                if _is_active_nonterminal_raw_state(gs, verified_win=verified_win):
                    # Preserve existing manual-run cancellation telemetry while
                    # enforcing the SM-1 GAME_OVER -> MENU-only edge.
                    return _cancelled("manual_run_detected")
                return _cancelled(
                    "invalid_phase_transition:"
                    f"{source_phase.value}->{observed_phase.value}"
                )
            if _is_active_nonterminal_raw_state(gs, verified_win=verified_win):
                return _cancelled("manual_run_detected")
            if menu_transition.active and observed_phase is not None:
                status = menu_transition.observe(observed_phase, gs, now=now)
                if status is InFlightStatus.MATCHED:
                    if (
                        source_phase is SessionPhase.GAME_OVER
                        and not validate_phase_transition(
                            SessionPhase.GAME_OVER, SessionPhase.MENU
                        )
                    ):
                        raise ValueError(
                            "SM-1 requires GAME_OVER -> MENU restart transition"
                        )
                    menu_transition_matched = True
                elif status is InFlightStatus.TIMED_OUT:
                    menu_transition_timed_out = True
                    break
            if cur_state == "MENU":
                stable_count += 1
            else:
                stable_count = 0
            if (
                stable_count >= required_stable
                and (now - t_menu) >= min_cooldown
                and (
                    source_phase is not SessionPhase.GAME_OVER
                    or menu_transition_matched
                )
            ):
                in_menu = True
                break
            if now >= deadline:
                break
            remaining = max(0.0, deadline - now)
            poll_s = max(float(menu_poll_s), float(min_poll_interval_s))
            if poll_s > 0:
                time.sleep(min(poll_s, remaining))
            else:
                time.sleep(min(0.01, remaining))

        if not in_menu:
            if menu_transition_timed_out:
                raise BalatroBotTransportError(
                    "SM-1 GAME_OVER -> MENU transition timed out before start()"
                )
            raise BalatroBotTransportError(
                f"timed out waiting for {required_stable} stable MENU poll(s) + "
                f"{min_cooldown:.2f}s cooldown after {menu_timeout_s:.1f}s before start()"
            )
        if source_phase is SessionPhase.GAME_OVER:
            if not menu_transition_matched:
                raise BalatroBotTransportError(
                    "SM-1 GAME_OVER -> MENU transition was not matched before start()"
                )
            if not validate_phase_transition(
                SessionPhase.GAME_OVER, SessionPhase.MENU
            ):
                raise ValueError("SM-1 requires settled MENU after GAME_OVER")
        menu_transition.clear()
        if abort_check is not None:
            reason = abort_check()
            if reason:
                return _cancelled(reason)
        if state is not None and state.in_post_start_cooldown():
            return False
        if not validate_phase_transition(SessionPhase.MENU, SessionPhase.BLIND_SELECT):
            raise ValueError("SM-1 requires MENU -> BLIND_SELECT start transition")
        _restart_rpc_call(
            client,
            "start",
            deck=deck_norm,
            stake=stake_norm,
            seed=seed,
        )
        if state is not None:
            state.mark_started()
        return True
    finally:
        if state is not None:
            state.end_transition()


_RANK_SHORT: dict[str, str] = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "10",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}
_SUIT_SHORT: dict[str, str] = {
    "Hearts": "H",
    "Diamonds": "D",
    "Clubs": "C",
    "Spades": "S",
}


def _short_card_label(card: dict[str, Any], fallback_idx: int) -> str:
    rank = str(card.get("rank") or "")
    suit = str(card.get("suit") or "")
    r = _RANK_SHORT.get(rank, "")
    s = _SUIT_SHORT.get(suit, "")
    if r and s:
        return f"{r}{s}"
    name = str(card.get("name") or card.get("key") or f"#{fallback_idx}")
    return name


def _hand_signature_from_snapshot(snapshot: Mapping[str, Any] | None) -> str | None:
    """Deterministic public hand signature (sorted short card tokens) for HUD."""
    if not isinstance(snapshot, Mapping):
        return None
    hand = snapshot.get("hand")
    if not isinstance(hand, (list, tuple)):
        return ""
    tokens: list[str] = []
    for idx, card in enumerate(hand):
        if not isinstance(card, Mapping):
            continue
        token = _short_card_label(dict(card), idx).strip()
        if len(token) == 3 and token[:2] == "10":
            token = "T" + token[2]
        if token:
            tokens.append(token)
    tokens.sort()
    return ",".join(tokens)


def _item_display_name(items: list[dict[str, Any]], idx: int, fallback: str) -> str:
    if 0 <= idx < len(items):
        item = items[idx]
        name = str(item.get("name") or "").strip()
        if name:
            return name
        key = str(item.get("key") or "").strip()
        if key:
            return key
    return fallback


def _joker_display_names(jokers: list[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for idx, joker in enumerate(jokers):
        name = str(joker.get("name") or "").strip()
        key = str(joker.get("key") or "").strip()
        names.append(name or key or f"Joker#{idx}")
    return names


def _adjacent_swaps_for_target(target_order: list[int]) -> list[int]:
    """Return adjacent swap indices turning identity order into ``target_order``."""
    arr = list(range(len(target_order)))
    swaps: list[int] = []
    for pos, wanted in enumerate(target_order):
        if pos >= len(arr) or arr[pos] == wanted:
            continue
        try:
            cursor = arr.index(wanted, pos + 1)
        except ValueError:
            break
        while cursor > pos:
            arr[cursor - 1], arr[cursor] = arr[cursor], arr[cursor - 1]
            swaps.append(cursor - 1)
            cursor -= 1
    return swaps


def _has_native_player_view_live_frame(policy: Any) -> bool:
    """True when ``policy`` will run the single-engine Rust ``PlayerView`` live frame."""
    if not bool(getattr(policy, "use_native_live_frame_json", False)):
        return False
    try:
        from balatro_fsd import _native
    except Exception:
        return False
    return callable(getattr(_native, "encode_live_frame_from_player_view_json", None))


def _native_play_subsets_from_player_view(
    player_view: Mapping[str, Any] | str | None,
    *,
    strip_jokers: bool = False,
) -> dict[str, Any] | None:
    """Build play subsets via Rust ``_native`` from ``PlayerView``, logging on fallback."""
    if player_view is None:
        return None
    try:
        from balatro_fsd import _native
    except Exception:
        return None
    fn = getattr(_native, "build_play_subsets_from_player_view_json", None)
    if not callable(fn):
        print(
            "[balatrobot] warning: Rust _native build_play_subsets_from_player_view_json missing; falling back to Python",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        pv_json = (
            player_view if isinstance(player_view, str) else json.dumps(player_view)
        )
        out = json.loads(fn(pv_json, strip_jokers=bool(strip_jokers)))
        return out if isinstance(out, dict) else None
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - fail-safe PyO3 panic
        print(
            f"[balatrobot] warning: Rust _native build_play_subsets_from_player_view_json failed ({type(exc).__name__}: {exc}); falling back to Python",
            file=sys.stderr,
            flush=True,
        )
        return None


def _native_score_hand_subset_from_player_view(
    player_view: Mapping[str, Any] | str | None,
    indices: list[int],
) -> dict[str, Any] | None:
    """Score one PlayHand subset via Rust ``_native`` from ``PlayerView``, logging on fallback."""
    if player_view is None:
        return None
    try:
        from balatro_fsd import _native
    except Exception:
        return None
    fn = getattr(_native, "score_hand_subset_from_player_view_json", None)
    if not callable(fn):
        print(
            "[balatrobot] warning: Rust _native score_hand_subset_from_player_view_json missing; falling back to Python",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        pv_json = (
            player_view if isinstance(player_view, str) else json.dumps(player_view)
        )
        out = json.loads(fn(pv_json, list(indices)))
        return out if isinstance(out, dict) else None
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - fail-safe PyO3 panic
        print(
            f"[balatrobot] warning: Rust _native score_hand_subset_from_player_view_json failed ({type(exc).__name__}: {exc}); falling back to Python",
            file=sys.stderr,
            flush=True,
        )
        return None


def _arithmetic_base_hand_stats(
    snapshot: Mapping[str, Any],
    *,
    player_view: Mapping[str, Any] | str | None = None,
) -> tuple[float, float]:
    """Best playable hand's base (chips, mult) with jokers removed."""
    native_out = _native_play_subsets_from_player_view(player_view, strip_jokers=True)
    if isinstance(native_out, Mapping):
        combat = native_out.get("combat")
        if isinstance(combat, Mapping):
            chips = float(combat.get("best_chips") or 0.0)
            mult = float(combat.get("best_mult") or 0.0)
            if chips > 0.0 and mult > 0.0:
                return chips, mult
    try:
        from balatro_fsd.strategy.combat_physics import build_play_subsets_py

        base_snapshot = dict(snapshot)
        base_snapshot["jokers"] = []
        base_out = build_play_subsets_py(base_snapshot, {})
        combat = base_out.get("combat")
        if isinstance(combat, Mapping):
            chips = float(combat.get("best_chips") or 0.0)
            mult = float(combat.get("best_mult") or 0.0)
            if chips > 0.0 and mult > 0.0:
                return chips, mult
    except Exception:
        pass
    rows = snapshot.get("poker_hands")
    best_score = 0.0
    best_chips = 0.0
    best_mult = 0.0
    if isinstance(rows, (list, tuple)):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            chips = max(0.0, float(row.get("chips") or 0.0))
            mult = max(0.0, float(row.get("mult") or 0.0))
            score = chips * mult
            if score > best_score:
                best_score = score
                best_chips = chips
                best_mult = mult
    if best_chips > 0.0 and best_mult > 0.0:
        return best_chips, best_mult
    return 1.0, 1.0


def _arithmetic_order_score(
    order: list[int],
    evaluations: list[dict[str, Any]],
    base_hand: tuple[float, float] = (1.0, 1.0),
) -> float:
    chips = max(0.0, float(base_hand[0]))
    mult = max(0.0, float(base_hand[1]))
    for idx in order:
        ev = evaluations[idx]
        chips += max(0.0, float(ev.get("chips", 0.0)))
        mult += max(0.0, float(ev.get("mult", 0.0)))
        mult *= max(1.0, float(ev.get("x_mult", 1.0)))
    return chips * mult


def compute_arithmetic_joker_reorder(
    snapshot: Mapping[str, Any],
    tracker: Any | None = None,
) -> dict[str, Any]:
    """Pure public-arithmetic joker order plan (+Chips -> +Mult -> xMult).

    Uses only public snapshot joker values evaluated by
    :func:`balatro_fsd.bridge.balatrobot_adapter.evaluate_joker_arithmetic`:
    current ``chips_val`` / ``mult_val`` / ``x_mult_val`` for dynamic scaling
    jokers, ``edition`` bonuses, and ``scaling_counter`` metadata. Jokers with
    no public arithmetic signal stay in a neutral bucket between +Mult and
    xMult; all ties preserve original index order (deterministic stable sort).
    When an active public-State-Only Amber Acorn tracker is supplied, its
    deduced hidden-Joker ordering plan takes precedence (never reads hidden
    identity fields). The function never raises and returns a plan with the
    same logging shape as
    :func:`balatro_fsd.strategy.joker_reorder.compute_joker_reorder`.
    """
    if tracker is not None and bool(getattr(tracker, "is_active", False)):
        try:
            tracker_plan = tracker.propose_reorder(snapshot)
            if (
                isinstance(tracker_plan, Mapping)
                and tracker_plan.get("planner") == "amber_acorn_belief"
            ):
                return dict(tracker_plan)
        except Exception:  # noqa: BLE001 - fall back to public arithmetic plan
            pass
    jokers_raw = snapshot.get("jokers") if isinstance(snapshot, Mapping) else None
    jokers = [j for j in (jokers_raw or []) if isinstance(j, Mapping)]
    n = len(jokers)
    names = _joker_display_names(jokers)
    identity = list(range(n))

    def _unavailable(reason: str) -> dict[str, Any]:
        return {
            "available": False,
            "error": None,
            "joker_count": n,
            "joker_keys": [str(j.get("key") or "") for j in jokers],
            "before_names": names,
            "after_names": list(names),
            "before_order": identity,
            "target_order": list(identity),
            "swaps": [],
            "swap_count": 0,
            "before_score": 0.0,
            "after_score": 0.0,
            "hand_type": "",
            "improved": False,
            "reason": reason,
            "should_rearrange": False,
            "planner": "public_arithmetic",
        }

    if str(snapshot.get("phase") or "") != "selecting_hand":
        return _unavailable("noop_phase")
    if n < 2:
        return _unavailable("noop_few_jokers")
    if not (snapshot.get("hand") or []):
        return _unavailable("noop_no_hand")
    evaluations = [evaluate_joker_arithmetic(joker, snapshot) for joker in jokers]
    if not any(
        ev["category"] != JOKER_ARITHMETIC_CATEGORY_NEUTRAL for ev in evaluations
    ):
        return _unavailable("no_public_arithmetic")

    target_order = sorted(
        range(n),
        key=lambda idx: (
            JOKER_ARITHMETIC_CATEGORY_RANK[str(evaluations[idx]["category"])],
            idx,
        ),
    )
    swaps = _adjacent_swaps_for_target(target_order)
    should = bool(target_order != identity and swaps)
    base_hand = _arithmetic_base_hand_stats(snapshot)
    before_score = _arithmetic_order_score(identity, evaluations, base_hand)
    after_score = _arithmetic_order_score(target_order, evaluations, base_hand)
    score_improved = bool(should and after_score > before_score + 1e-9)
    return {
        "available": True,
        "error": None,
        "joker_count": n,
        "joker_keys": [str(j.get("key") or "") for j in jokers],
        "before_names": names,
        "after_names": [names[i] for i in target_order],
        "before_order": identity,
        "target_order": target_order,
        "swaps": swaps,
        "swap_count": len(swaps),
        "before_score": before_score,
        "after_score": after_score,
        "hand_type": "",
        "improved": should,
        "score_improved": score_improved,
        "tie_break": bool(should and not score_improved),
        "reason": "reordered" if should else "noop_optimal",
        "should_rearrange": should,
        "planner": "public_arithmetic",
        "joker_categories": [str(ev["category"]) for ev in evaluations],
        "joker_arithmetic": evaluations,
    }


def describe_action(
    action: list[Any] | None,
    snapshot: dict[str, Any],
    *,
    joker_reorder: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return human-readable diegetic UI metadata for a canonical action.

    When ``joker_reorder`` is supplied for a PlayHand/Discard action, the plan
    (before/after order, swaps, estimated score delta, log line) is included in
    the returned metadata for logs and HUD-compatible consumers.
    """
    if not action:
        return {
            "action_kind": "other",
            "action_label": "-",
            "target_area": "none",
            "target_indices": [],
        }
    op = str(action[0])
    hand = list(snapshot.get("hand") or [])
    jokers = list(snapshot.get("jokers") or [])
    consumables = list(snapshot.get("consumables") or [])
    shop_items = list(snapshot.get("shop_items") or [])
    vouchers = list(snapshot.get("shop_vouchers") or [])
    boosters = list(snapshot.get("shop_boosters") or [])
    pack_cards = list(snapshot.get("pack_cards") or [])

    if op in ("PlayHand", "Discard"):
        indices = [int(i) for i in (action[1] if len(action) > 1 and isinstance(action[1], list) else [])]
        cards_txt = " ".join(
            _short_card_label(hand[i], i) if 0 <= i < len(hand) else f"#{i}"
            for i in indices
        )
        prefix = "Play" if op == "PlayHand" else "Discard"
        kind = "play" if op == "PlayHand" else "discard"
        result = {
            "action_kind": kind,
            "action_label": f"{prefix} {cards_txt}".strip(),
            "target_area": "hand",
            "target_indices": indices,
        }
        if joker_reorder is not None:
            result["joker_reorder"] = dict(joker_reorder)
            result["joker_reorder_log"] = format_joker_reorder_log(joker_reorder)
        return result
    if op == "SelectBlind":
        slot = str(snapshot.get("blind_on_deck") or "").strip()
        label = f"Select {slot} Blind" if slot else "Select Blind"
        return {
            "action_kind": "select",
            "action_label": label,
            "target_area": "none",
            "target_indices": [],
        }
    if op == "SkipBlind":
        return {
            "action_kind": "skip",
            "action_label": "Skip Blind",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "CashOut":
        return {
            "action_kind": "cash_out",
            "action_label": "Cash Out",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "Reroll":
        return {
            "action_kind": "reroll",
            "action_label": "Reroll Shop",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "NextRound":
        return {
            "action_kind": "next_round",
            "action_label": "Next Round",
            "target_area": "none",
            "target_indices": [],
        }
    if op == "SkipPack":
        return {
            "action_kind": "skip",
            "action_label": "Skip Pack",
            "target_area": "none",
            "target_indices": [],
        }
    if op in ("BuyCard", "BuyAndUse") and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(shop_items, idx, f"Item #{idx}")
        verb = "Buy & Use" if op == "BuyAndUse" else "Buy"
        info = {
            "action_kind": "buy",
            "action_label": f"{verb} {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
        if op == "BuyAndUse":
            info["hand_targets"] = _selected_hand_targets(action)
        return info
    if op == "RedeemVoucher" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(vouchers, idx, f"Voucher #{idx}")
        return {
            "action_kind": "buy",
            "action_label": f"Redeem {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
    if op == "OpenBooster" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(boosters, idx, f"Booster #{idx}")
        return {
            "action_kind": "buy",
            "action_label": f"Open {name}",
            "target_area": "shop",
            "target_indices": [idx],
        }
    if op == "UseConsumable" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(consumables, idx, f"Consumable #{idx}")
        return {
            "action_kind": "use",
            "action_label": f"Use {name}",
            "target_area": "consumables",
            "target_indices": [idx],
            "hand_targets": _selected_hand_targets(action),
        }
    if op == "SellCard" and len(action) >= 3:
        area = str(action[1])
        idx = int(action[2])
        items = jokers if area == "jokers" else consumables
        name = _item_display_name(items, idx, f"{area[:-1].title()} #{idx}")
        return {
            "action_kind": "sell",
            "action_label": f"Sell {name}",
            "target_area": area if area in ("jokers", "consumables") else "none",
            "target_indices": [idx],
        }
    if op == "PickPackCard" and len(action) >= 2:
        idx = int(action[1])
        name = _item_display_name(pack_cards, idx, f"Pack #{idx}")
        return {
            "action_kind": "pack",
            "action_label": f"Pick {name}",
            "target_area": "pack",
            "target_indices": [idx],
            "hand_targets": _selected_hand_targets(action),
        }
    return {
        "action_kind": "other",
        "action_label": _action_label(action),
        "target_area": "none",
        "target_indices": [],
    }


_HUD_BUTTON_ACTION_MAP: dict[str, str] = {
    "Reroll": "reroll",
    "NextRound": "next_round",
    "SelectBlind": "select_blind",
    "SkipBlind": "skip_blind",
    "CashOut": "cash_out",
}


def _safe_nonneg_int_list(values: Any) -> list[int]:
    if not isinstance(values, (list, tuple)):
        return []
    out: list[int] = []
    for item in values:
        if isinstance(item, bool):
            continue
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            out.append(idx)
    return out


def build_action_targets(action: list[Any] | None) -> dict[str, Any]:
    """Return normalized 0-based HUD highlight target mapping for an action."""
    targets: dict[str, Any] = {
        "hand": [],
        "shop_jokers": [],
        "shop_booster": [],
        "shop_vouchers": [],
        "pack_cards": [],
        "jokers": [],
        "consumables": [],
        "button": None,
    }
    if not action or not isinstance(action, (list, tuple)):
        return targets
    op = str(action[0])
    if op in ("PlayHand", "Discard"):
        if len(action) >= 2:
            targets["hand"] = _safe_nonneg_int_list(action[1])
    elif op in ("BuyCard", "BuyAndUse"):
        if len(action) >= 2 and not isinstance(action[1], bool):
            try:
                idx = int(action[1])
                if idx >= 0:
                    targets["shop_jokers"] = [idx]
            except (TypeError, ValueError):
                pass
        if op == "BuyAndUse":
            targets["hand"] = _safe_nonneg_int_list(_selected_hand_targets(list(action)))
    elif op == "OpenBooster":
        if len(action) >= 2 and not isinstance(action[1], bool):
            try:
                idx = int(action[1])
                if idx >= 0:
                    targets["shop_booster"] = [idx]
            except (TypeError, ValueError):
                pass
    elif op == "RedeemVoucher":
        if len(action) >= 2 and not isinstance(action[1], bool):
            try:
                idx = int(action[1])
                if idx >= 0:
                    targets["shop_vouchers"] = [idx]
            except (TypeError, ValueError):
                pass
    elif op == "PickPackCard":
        if len(action) >= 2 and not isinstance(action[1], bool):
            try:
                idx = int(action[1])
                if idx >= 0:
                    targets["pack_cards"] = [idx]
            except (TypeError, ValueError):
                pass
        targets["hand"] = _safe_nonneg_int_list(_selected_hand_targets(list(action)))
    elif op == "UseConsumable":
        if len(action) >= 2 and not isinstance(action[1], bool):
            try:
                idx = int(action[1])
                if idx >= 0:
                    targets["consumables"] = [idx]
            except (TypeError, ValueError):
                pass
        targets["hand"] = _safe_nonneg_int_list(_selected_hand_targets(list(action)))
    elif op == "SellCard":
        if len(action) >= 3 and not isinstance(action[2], bool):
            area = str(action[1])
            try:
                idx = int(action[2])
            except (TypeError, ValueError):
                idx = -1
            if idx >= 0:
                if area == "jokers":
                    targets["jokers"] = [idx]
                elif area == "consumables":
                    targets["consumables"] = [idx]
    elif op in _HUD_BUTTON_ACTION_MAP:
        targets["button"] = _HUD_BUTTON_ACTION_MAP[op]
    return targets


def _clamp_prob_float(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        prob = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(prob):
        return 0.0
    return round(max(0.0, min(1.0, prob)), 4)


def _finite_score_number(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(num):
        return None
    if num.is_integer():
        return int(num)
    return round(num, 2)


def compute_hud_score_fields(
    snapshot: Mapping[str, Any] | None,
    est_score: Any,
) -> dict[str, Any]:
    """Compute backward-compatible numeric score & lethal fields for HUD JSON."""
    snap = snapshot if isinstance(snapshot, Mapping) else {}
    chips_num = _finite_score_number(snap.get("chips"))
    if chips_num is None:
        chips_num = 0
    blind_raw = snap.get("blind_chips")
    if blind_raw is None and isinstance(snap.get("blind"), Mapping):
        blind_raw = snap["blind"].get("chips")
    blind_num = _finite_score_number(blind_raw)
    if blind_num is None:
        blind_num = 0
    est_num = _finite_score_number(est_score)
    is_lethal = bool(
        est_num is not None
        and float(blind_num) > 0.0
        and (float(chips_num) + float(est_num)) >= float(blind_num)
    )
    return {
        "est_score": est_num,
        "chips": chips_num,
        "blind_chips": blind_num,
        "is_lethal": is_lethal,
    }


def is_pimc_decision_source(
    source: Any,
    *,
    overlap_extra: Mapping[str, Any] | None = None,
    pimc_status: Any = None,
) -> bool:
    """Return True when the active decision came from a PIMC override."""
    src_low = str(source or "").strip().lower()
    if isinstance(overlap_extra, Mapping) and "override_accepted" in overlap_extra:
        return bool(overlap_extra.get("override_accepted") is True)
    if "pimc" in src_low:
        return True
    pimc_low = str(pimc_status or "").strip().lower()
    return pimc_low in ("override", "overridden", "accepted")


def build_hud_action_entry(
    action: list[Any] | None,
    snapshot: Mapping[str, Any],
    *,
    rank: int,
    prob: Any,
    source: str = "policy",
    label_override: str | None = None,
) -> dict[str, Any]:
    """Build a normalized HUD candidate / selected_action dict."""
    act_list = list(action) if isinstance(action, (list, tuple)) else []
    desc = describe_action(act_list or None, dict(snapshot))
    raw_label = label_override if label_override is not None else desc["action_label"]
    clean_label = _sanitize_hud_action_label(raw_label)
    norm_source = "pimc" if str(source or "").strip().lower() == "pimc" else "policy"
    return {
        "rank": int(rank),
        "label": clean_label,
        "action_type": str(act_list[0]) if act_list else "Unknown",
        "prob": _clamp_prob_float(prob),
        "source": norm_source,
        "targets": build_action_targets(act_list or None),
    }


def _actions_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _actions_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def build_top_actions_and_selected(
    decision: Any,
    snapshot: Mapping[str, Any],
    *,
    chosen_action: list[Any] | None = None,
    pimc_override: bool | None = None,
    max_k: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Build top-K ``top_actions`` and rank-1 ``selected_action`` for HUD JSON."""
    limit = max(1, int(max_k))
    proposals = list(getattr(decision, "proposals", None) or [])
    if pimc_override is None:
        is_pimc = "pimc" in str(getattr(decision, "source", "") or "").lower()
    else:
        is_pimc = bool(pimc_override)
    selected_src = "pimc" if is_pimc else "policy"

    top_actions: list[dict[str, Any]] = []
    ordered_proposals = (
        proposals
        if is_pimc
        else sorted(
            proposals,
            key=lambda p: _clamp_prob_float(getattr(p, "prob", 0.0)),
            reverse=True,
        )
    )
    for idx, prop in enumerate(ordered_proposals[:limit], start=1):
        prop_act = list(getattr(prop, "action", None) or [])
        prop_prob = getattr(prop, "prob", 0.0)
        entry = build_hud_action_entry(
            prop_act,
            snapshot,
            rank=idx,
            prob=prop_prob,
            source="policy",
        )
        top_actions.append(entry)

    raw_selected = (
        list(chosen_action)
        if chosen_action is not None
        else (
            list(getattr(decision, "action", None))
            if getattr(decision, "action", None) is not None
            else None
        )
    )
    if not raw_selected:
        if top_actions:
            return top_actions, dict(top_actions[0])
        return top_actions, None

    matched_prob: float | None = None
    matched_idx: int | None = None
    for idx, prop in enumerate(proposals):
        prop_act = list(getattr(prop, "action", None) or [])
        if _actions_equal(prop_act, raw_selected):
            matched_prob = _clamp_prob_float(getattr(prop, "prob", 0.0))
            if idx < len(top_actions):
                matched_idx = idx
            break
    if matched_prob is None:
        if proposals and not is_pimc:
            matched_prob = _clamp_prob_float(getattr(proposals[0], "prob", 0.0))
        elif not proposals:
            matched_prob = 1.0
        else:
            matched_prob = 0.0

    selected_entry = build_hud_action_entry(
        raw_selected,
        snapshot,
        rank=1,
        prob=matched_prob,
        source=selected_src,
    )

    if is_pimc:
        reordered: list[dict[str, Any]] = [dict(selected_entry)]
        for i, entry in enumerate(top_actions):
            if matched_idx is not None and i == matched_idx:
                continue
            if len(reordered) >= limit:
                break
            copied = dict(entry)
            copied["rank"] = len(reordered) + 1
            reordered.append(copied)
        top_actions = reordered
    elif not top_actions:
        top_actions = [dict(selected_entry)]

    return top_actions, selected_entry


def _action_key(action: list[Any]) -> str:
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def _is_not_allowed_refusal(exc: BaseException | None) -> bool:
    """True for BalatroBot ``-32003`` / ``NOT_ALLOWED`` action refusals."""
    if not isinstance(exc, BalatroBotRPCError):
        return False
    if int(exc.code) == -32003:
        return True
    return (exc.error_name or "").strip().upper() == "NOT_ALLOWED"


def _consumable_action_token(action: list[Any] | None) -> str | None:
    """Stable token for a consumable-use-like action and its target index."""
    if not action:
        return None
    op = str(action[0])
    if op not in ("UseConsumable", "BuyAndUse", "PickPackCard"):
        return None
    if len(action) < 2 or isinstance(action[1], bool):
        return None
    try:
        idx = int(action[1])
    except (TypeError, ValueError, OverflowError):
        return None
    if idx < 0:
        return None
    return f"{op}:{idx}"


def _record_denied_consumable_action(
    denied: set[str], action: list[Any] | None
) -> None:
    """Remember a refused consumable action for the current state (bounded)."""
    token = _consumable_action_token(action)
    if token is None:
        return
    if len(denied) >= MAX_DENIED_CONSUMABLE_ACTIONS and token not in denied:
        return
    denied.add(token)


def _gamestate_fingerprint(snapshot: dict[str, Any]) -> str:
    payload = {
        "phase": snapshot.get("phase"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "dollars": snapshot.get("dollars"),
        "hands_left": snapshot.get("hands_left"),
        "discards_left": snapshot.get("discards_left"),
        "chips": snapshot.get("chips"),
        "blind_chips": snapshot.get("blind_chips"),
        "hand": [
            (c.get("sort_id"), c.get("rank"), c.get("suit"))
            for c in (snapshot.get("hand") or [])
        ],
        "jokers": [j.get("key") for j in (snapshot.get("jokers") or [])],
        "consumables": [c.get("key") for c in (snapshot.get("consumables") or [])],
        "shop": [s.get("key") for s in (snapshot.get("shop_items") or [])],
        "pack": [p.get("key") for p in (snapshot.get("pack_cards") or [])],
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _chosen_play_hand_estimate(
    snapshot: Mapping[str, Any],
    chosen_action: Any,
    *,
    fallback: Any,
    player_view: Mapping[str, Any] | str | None = None,
) -> Any:
    """Return pure-physics predicted score for the chosen PlayHand action.

    ``ActionDecision.expected_score`` carries the best-play max subset estimate
    from ``combat_physics``; SIM2LIVE_SCORE_DRIFT must compare the actual chips
    gained only against the *chosen* PlayHand's prediction (and never against a
    non-PlayHand action).
    """
    if not (
        isinstance(chosen_action, (list, tuple))
        and chosen_action
        and str(chosen_action[0]) == "PlayHand"
    ):
        return fallback
    if len(chosen_action) < 2 or not isinstance(chosen_action[1], (list, tuple)):
        return fallback
    try:
        indices = [int(index) for index in chosen_action[1]]
    except (TypeError, ValueError):
        return fallback
    if not indices:
        return fallback
    native_res = _native_score_hand_subset_from_player_view(player_view, indices)
    if isinstance(native_res, Mapping):
        try:
            score = float(native_res.get("score"))
            if math.isfinite(score) and score >= 0.0:
                return score
        except (TypeError, ValueError):
            pass
    try:
        score = float(evaluate_hand_subset(dict(snapshot), indices)[0])
    except Exception:  # noqa: BLE001 - diagnostics must never break the action
        return fallback
    if not math.isfinite(score) or score < 0.0:
        return fallback
    return score


def _is_pack_timeout_transport_error(exc: BaseException, method: str) -> bool:
    """True for ANY ambiguous ``pack`` transport/protocol failure.

    A timed-out/EOF/closed-connection/protocol-failed ``pack`` RPC may already
    have been executed by the game, so every such failure must take the
    no-resend reconcile path. ``unsafe_to_retry`` is honored for any method.
    """
    if method != "pack" and not bool(
        getattr(exc, "unsafe_to_retry", False)
    ):
        return False
    return isinstance(
        exc,
        (
            BalatroBotTransportError,
            BalatroBotProtocolError,
            ActionTransportError,
            ActionProtocolError,
        ),
    )


def _is_dispatcher_refusal(exc: BaseException | None) -> bool:
    return isinstance(exc, (ActionRefusalError, ActionValidationError))


def _bounded_action_call_timeout_s(
    client: Any,
    method: str,
    params: Any,
    *,
    default_timeout_s: float | None,
    fsd_meta: Mapping[str, Any] | None,
) -> float | None:
    """Return the bounded per-call action timeout.

    ``fsd_meta`` present keeps legacy full timeouts (pack skip 5s shortcut).
    Metadata-less RPC-only mode caps mutating waits below ``--timeout-s`` so a
    pause/overlay cannot cause a 30s+ blocking risk.
    """
    timeout_s = _pack_skip_call_timeout_s(
        client, method, params, default_timeout_s=default_timeout_s
    )
    if timeout_s is None:
        timeout_s = _action_transition_ack_timeout_s(
            client, method, default_timeout_s=default_timeout_s
        )
    if isinstance(fsd_meta, Mapping):
        return timeout_s
    cap = float(NO_META_ACTION_RPC_TIMEOUT_S)
    if timeout_s is None:
        existing = getattr(client, "timeout", default_timeout_s)
        if (
            not isinstance(existing, bool)
            and isinstance(existing, (int, float))
            and math.isfinite(float(existing))
            and float(existing) > 0.0
        ):
            return min(float(existing), cap)
        return cap
    if not math.isfinite(float(timeout_s)) or float(timeout_s) > cap:
        return cap
    return float(timeout_s)


def _enumerate_mask_fallbacks(
    snapshot: dict[str, Any], mask: dict[str, Any]
) -> list[list[Any]]:
    """Return ordered legal fallback actions from the canonical mask."""
    out: list[list[Any]] = []
    if mask.get("can_play_hand") and (snapshot.get("hand") or []):
        forced = list(mask.get("forced_hand_indices") or [])
        picks = forced[:5] if forced else [0]
        out.append(["PlayHand", picks])
    if mask.get("can_discard") and (snapshot.get("hand") or []):
        forced = list(mask.get("forced_hand_indices") or [])
        picks = list(forced)
        for i in range(len(snapshot.get("hand") or [])):
            if len(picks) >= 5:
                break
            if i not in picks:
                picks.append(i)
        if picks:
            out.append(["Discard", picks[:5]])
    if mask.get("can_select_blind"):
        out.append(["SelectBlind"])
    if mask.get("can_skip_blind"):
        out.append(["SkipBlind"])
    if mask.get("can_cash_out"):
        out.append(["CashOut"])
    if mask.get("can_next_round"):
        out.append(["NextRound"])
    if mask.get("can_skip_pack") and snapshot_has_pack_cards(snapshot):
        out.append(["SkipPack"])
    out.extend(["BuyCard", int(idx)] for idx in mask.get("buyable_shop_indices") or [])
    if mask.get("can_reroll"):
        out.append(["Reroll"])
    if snapshot_has_pack_cards(snapshot):
        out.extend(
            ["PickPackCard", int(choice["index"]), choice.get("targets")]
            for choice in mask.get("pickable_pack_choices") or []
            if isinstance(choice, dict) and "index" in choice
        )
    return out


def select_safe_plan(
    decision: ActionDecision,
    snapshot: dict[str, Any],
    mask: dict[str, Any],
    translator: ActionTranslator,
    *,
    rejected_actions: set[str] | None = None,
    denied_consumable_actions: set[str] | None = None,
) -> tuple[list[Any] | None, list[RPCCommand] | None, bool, str | None]:
    """Pick the model action if valid & not rejected, else next legal non-rejected action.

    Returns ``(action, commands, used_fallback, note)``. The translator validates every
    candidate before any RPC command can be returned; illegal candidates are never sent.
    """
    rejected = rejected_actions or set()
    denied_consumables = denied_consumable_actions or set()
    notes: list[str] = []
    candidates: list[list[Any]] = []
    if decision.action is not None:
        candidates.append(list(decision.action))
    for proposal in decision.proposals:
        act = list(proposal.action)
        if act not in candidates:
            candidates.append(act)
    for idx, candidate in enumerate(candidates):
        if _action_key(candidate) in rejected:
            notes.append(f"candidate[{idx}] previously refused")
            continue
        consumable_token = _consumable_action_token(candidate)
        if consumable_token is not None and consumable_token in denied_consumables:
            notes.append(f"candidate[{idx}] consumable previously refused at state")
            continue
        try:
            commands = translator.translate(candidate, snapshot=snapshot, mask=mask)
        except Exception as exc:  # ActionTranslationError subclasses
            notes.append(f"candidate[{idx}] refused: {type(exc).__name__}: {exc}")
            continue
        used_fallback = candidate != decision.action
        note = "; ".join(notes) if notes else None
        return candidate, commands, used_fallback, note

    fallback_pool: list[list[Any]] = []
    fb = translator.fallback_action(snapshot, mask)
    if fb is not None:
        fallback_pool.append(list(fb))
    for act in _enumerate_mask_fallbacks(snapshot, mask):
        if act not in fallback_pool:
            fallback_pool.append(act)
    for candidate in fallback_pool:
        if _action_key(candidate) in rejected:
            continue
        consumable_token = _consumable_action_token(candidate)
        if consumable_token is not None and consumable_token in denied_consumables:
            continue
        try:
            commands = translator.translate(candidate, snapshot=snapshot, mask=mask)
            notes.append("using deterministic mask fallback")
            return candidate, commands, True, "; ".join(notes)
        except Exception as exc:
            notes.append(f"fallback refused: {type(exc).__name__}: {exc}")
    return None, None, False, "; ".join(notes) if notes else "no legal action available"


def _format_commands(commands: list[RPCCommand]) -> str:
    return ", ".join(
        f"{cmd.method}({json.dumps(cmd.params, ensure_ascii=False, separators=(',', ':'))})"
        for cmd in commands
    )


def _pack_skip_call_timeout_s(
    client: Any,
    method: str,
    params: Any,
    *,
    default_timeout_s: float | None = None,
) -> float | None:
    """Use a shorter dedicated timeout only for pack(skip=true) on long timeouts."""
    if method != "pack" or not isinstance(params, Mapping):
        return None
    if params.get("skip") is not True:
        return None
    existing = getattr(client, "timeout", default_timeout_s)
    if existing is None:
        existing = default_timeout_s
    if isinstance(existing, bool) or not isinstance(existing, (int, float)):
        return None
    if not math.isfinite(float(existing)) or float(existing) <= PACK_SKIP_CALL_TIMEOUT_S:
        return None
    return PACK_SKIP_CALL_TIMEOUT_S


def _action_transition_ack_timeout_s(
    client: Any,
    method: str,
    *,
    default_timeout_s: float | None = None,
) -> float | None:
    """Deprecated: never shorten play/discard/cash_out RPC timeouts.

    BalatroBot's ``play``/``discard``/``cash_out`` HTTP response is withheld
    until the Lua coroutine finishes its scoring/shop animation.  Earlier
    versions shortened the client socket timeout to 2.0s and relied on a
    reconcile path, which dropped the response mid-coroutine and allowed an
    overlapping next mutating RPC (e.g. cash_out).  Always return ``None`` so
    callers use the full configured client timeout.
    """
    _ = (client, method, default_timeout_s)
    return None


def _is_action_ack_timeout_error(exc: BaseException) -> bool:
    """True for transport errors caused by an action ack timeout."""
    if not isinstance(exc, (BalatroBotTransportError, ActionTransportError)):
        return False
    return "timeout" in str(exc).lower()


def _sample_fsd_meta(sample: Any) -> Mapping[str, Any] | None:
    meta = getattr(sample, "fsd_meta", None)
    if isinstance(meta, Mapping):
        return meta
    player_view = getattr(sample, "player_view", None)
    if isinstance(player_view, Mapping):
        extracted = extract_fsd_meta(player_view)
        if isinstance(extracted, Mapping):
            return extracted
    return None


def _action_transition_observed(
    old_phase: str,
    old_state_fp: str,
    sample: Any,
    *,
    method: str | None = None,
    snapshot: Mapping[str, Any] | None = None,
    fsd_meta: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when a public state sample proves an action advanced.

    A phase change (especially ``selecting_hand -> round_eval/game_over``)
    or a same-phase fingerprint change after exporter readiness
    (``phase_ready``/``anim_idle``) counts as the transition.  Transient raw
    states with no canonical phase are ignored.  ``cash_out`` must reach a
    new phase (shop/next round); same-phase dollar/fingerprint updates while
    still in ``round_eval`` do not count as a cash-out transition.
    """
    if not isinstance(snapshot, Mapping):
        snapshot = getattr(sample, "snapshot", None)
    if not isinstance(snapshot, Mapping):
        return False
    raw_phase = snapshot.get("phase")
    normalized = normalize_session_phase(raw_phase)
    if normalized is None:
        return False
    new_phase = normalized.value
    meta = fsd_meta if isinstance(fsd_meta, Mapping) else _sample_fsd_meta(sample)
    if not isinstance(meta, Mapping):
        # Missing readiness metadata can never prove settled completion; fail
        # conservatively (keep waiting / no early reconcile promotion).
        return False
    if meta.get("overlay_open") is True or meta.get("settings_paused") is True:
        return False
    if meta.get("actionable") is False:
        return False
    if meta.get("phase_ready") is not True:
        return False
    if meta.get("anim_idle") is not True:
        return False
    phase_changed = new_phase != old_phase and new_phase in {
        "blind_select",
        "selecting_hand",
        "round_eval",
        "shop",
        "pack_opening",
        "game_over",
    }
    if phase_changed:
        if new_phase == "round_eval" and meta.get("round_eval_ready") is not True:
            return False
        return True
    if method == "cash_out":
        return False
    new_state_fp = _gamestate_fingerprint(snapshot)
    if new_state_fp == old_state_fp:
        return False
    if new_phase == "round_eval" and meta.get("round_eval_ready") is not True:
        return False
    return True


def _dump_gamestate(client: Any, out_path: str) -> int:
    try:
        gamestate = client.gamestate()
    except (
        BalatroBotRPCError,
        BalatroBotTransportError,
        BalatroBotProtocolError,
        ActionDispatcherError,
    ) as exc:
        print(f"[balatrobot] gamestate dump failed: {exc}", file=sys.stderr)
        return 1
    path = Path(out_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(gamestate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[balatrobot] saved raw gamestate to {path}")
    return 0


def run_agent(argv: list[str] | None = None) -> int:
    # Ensure argparse never crashes with AttributeError when stdout/stderr are None (pythonw.exe).
    guard_orig_out, guard_orig_err, guard_handles = _configure_stdio_logging(None)
    log_orig_out: Any = None
    log_orig_err: Any = None
    log_handles: list[Any] = []
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        if args.log_file:
            log_orig_out, log_orig_err, log_handles = _configure_stdio_logging(args.log_file)
        if args.max_steps < 0:
            parser.error("--max-steps must be >= 0")
        if args.menu_stable_polls < 1:
            parser.error("--menu-stable-polls must be >= 1")
        if args.disconnect_threshold < 1:
            parser.error("--disconnect-threshold must be >= 1")

        if int(args.exporter_port) < 0 or int(args.exporter_port) > 65535:
            parser.error("--exporter-port must be in 0..65535")
        if (
            not math.isfinite(float(args.exporter_receive_timeout_s))
            or float(args.exporter_receive_timeout_s) < 0
        ):
            parser.error("--exporter-receive-timeout-s must be a finite number >= 0")

        def _validate_float_arg(flag: str, value: float, *, positive: bool) -> None:
            if not math.isfinite(value):
                parser.error(f"{flag} must be a finite number")
            if positive:
                if value <= 0:
                    parser.error(f"{flag} must be > 0")
            elif value < 0:
                parser.error(f"{flag} must be >= 0")

        if bool(getattr(args, "live_pimc", False)):
            if int(args.live_pimc_candidates_m) < 1:
                parser.error("--live-pimc-candidates-m must be >= 1")
            if int(args.live_pimc_worlds_k) < 1:
                parser.error("--live-pimc-worlds-k must be >= 1")
            total_worlds = int(args.live_pimc_candidates_m) * int(
                args.live_pimc_worlds_k
            )
            if total_worlds > 8192:
                parser.error(
                    "--live-pimc-candidates-m * --live-pimc-worlds-k must be <= 8192"
                )
            _validate_float_arg(
                "--live-pimc-budget-ms", args.live_pimc_budget_ms, positive=True
            )
            if not math.isfinite(float(args.live_pimc_hard_deadline_ms)):
                parser.error("--live-pimc-hard-deadline-ms must be a finite number")
            if float(args.live_pimc_hard_deadline_ms) < float(args.live_pimc_budget_ms):
                parser.error(
                    "--live-pimc-hard-deadline-ms must be >= --live-pimc-budget-ms"
                )
            if int(args.live_pimc_max_play_actions) < 0:
                parser.error("--live-pimc-max-play-actions must be >= 0")
            if int(args.live_pimc_max_steps) < 1:
                parser.error("--live-pimc-max-steps must be >= 1")

        if bool(getattr(args, "live_overlap_pimc", False)):
            if int(args.live_overlap_chunk_size) < 1:
                parser.error("--live-overlap-chunk-size must be >= 1")
            if int(args.live_overlap_max_chunks) < 1:
                parser.error("--live-overlap-max-chunks must be >= 1")
            if int(args.live_overlap_candidates_m) < 1:
                parser.error("--live-overlap-candidates-m must be >= 1")
            if int(args.live_overlap_worlds_k) < 1:
                parser.error("--live-overlap-worlds-k must be >= 1")
            if (
                int(args.live_overlap_candidates_m)
                * int(args.live_overlap_worlds_k)
                > 8192
            ):
                parser.error(
                    "--live-overlap-candidates-m * --live-overlap-worlds-k must be <= 8192"
                )
            _validate_float_arg(
                "--live-overlap-early-stop-margin",
                args.live_overlap_early_stop_margin,
                positive=False,
            )
            for flag, value in (
                ("--live-overlap-normal-dwell-min-ms", args.live_overlap_normal_dwell_min_ms),
                ("--live-overlap-normal-dwell-max-ms", args.live_overlap_normal_dwell_max_ms),
            ):
                if value is not None:
                    _validate_float_arg(flag, float(value), positive=False)
            _validate_float_arg(
                "--live-overlap-turbo-grace-ms",
                args.live_overlap_turbo_grace_ms,
                positive=False,
            )
            _validate_float_arg(
                "--live-overlap-fallback-timeout-ms",
                args.live_overlap_fallback_timeout_ms,
                positive=False,
            )

        _validate_float_arg("--delay-ms", args.delay_ms, positive=False)
        _validate_float_arg("--timeout-s", args.timeout_s, positive=True)
        _validate_float_arg("--ui-retry-wait-ms", args.ui_retry_wait_ms, positive=False)
        if int(args.ui_retry_max_retries) < 0:
            parser.error("--ui-retry-max-retries must be >= 0")
        _validate_float_arg("--restart-delay-s", args.restart_delay_s, positive=False)
        _validate_float_arg("--menu-wait-s", args.menu_wait_s, positive=False)
        _validate_float_arg("--menu-poll-s", args.menu_poll_s, positive=False)
        _validate_float_arg("--menu-cooldown-s", args.menu_cooldown_s, positive=False)
        _validate_float_arg(
            "--post-start-cooldown-s", args.post_start_cooldown_s, positive=False
        )
        _validate_float_arg("--pack-wait-s", args.pack_wait_s, positive=False)
        _validate_float_arg("--pack-poll-s", args.pack_poll_s, positive=True)
        _validate_float_arg(
            "--wait-for-server-timeout-s", args.wait_for_server_timeout_s, positive=False
        )
        _validate_float_arg(
            "--wait-for-server-poll-s", args.wait_for_server_poll_s, positive=True
        )
        if int(args.restart_start_error_max_retries) < 1:
            parser.error("--restart-start-error-max-retries must be >= 1")
        _validate_float_arg(
            "--game-closed-watchdog-s", args.game_closed_watchdog_s, positive=False
        )
        if args.rpc_dead_timeout_s is not None:
            _validate_float_arg(
                "--rpc-dead-timeout-s", args.rpc_dead_timeout_s, positive=False
            )
        _validate_float_arg(
            "--restart-retry-base-s", args.restart_retry_base_s, positive=True
        )
        _validate_float_arg(
            "--restart-retry-max-s", args.restart_retry_max_s, positive=True
        )
        lock: SingleInstanceLock | None = None
        if args.single_instance_lock:
            lock = SingleInstanceLock(args.single_instance_lock)
            if not lock.acquire():
                print(
                    f"[balatrobot] another instance holds lock {args.single_instance_lock}; exiting.",
                    flush=True,
                )
                return 0

        try:
            return _run_agent_locked(args, lock=lock)
        finally:
            if lock is not None:
                lock.release()
    except SystemExit:
        raise
    except Exception:
        _record_active_live_logger_unhandled(sys.exc_info())
        if sys.stderr is not None:
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
        return 1
    finally:
        if log_handles:
            _restore_stdio_logging(log_orig_out, log_orig_err, log_handles)
        _restore_stdio_logging(guard_orig_out, guard_orig_err, guard_handles)


def _run_agent_locked(
    args: argparse.Namespace,
    *,
    lock: SingleInstanceLock | None = None,
) -> int:
    action_backend = str(getattr(args, "action_backend", BACKEND_BALATROBOT))
    dispatcher_host = str(
        getattr(args, "action_dispatcher_host", DEFAULT_ACTION_DISPATCHER_HOST)
    )
    dispatcher_port = int(
        getattr(args, "action_dispatcher_port", DEFAULT_ACTION_DISPATCHER_PORT)
    )
    effective_client_timeout_s = float(args.timeout_s)
    if (
        str(getattr(args, "state_source", STATE_SOURCE_BALATROBOT))
        != STATE_SOURCE_EXPORTER
    ):
        # Metadata-less default mode: one bounded RPC budget for every direct
        # backend call (health/gamestate/menu/start) as well as actions.
        effective_client_timeout_s = min(
            effective_client_timeout_s,
            float(NO_META_ACTION_RPC_TIMEOUT_S),
        )
    client = create_action_backend(
        action_backend,
        url=args.url,
        timeout_s=effective_client_timeout_s,
        dispatcher_host=dispatcher_host,
        dispatcher_port=dispatcher_port,
        client_factory=BalatroBotRPCClient,
    )

    if args.dump_gamestate:
        try:
            return _dump_gamestate(client, args.dump_gamestate)
        finally:
            with contextlib.suppress(Exception):
                client.close()

    hud_state_path, hud_control_path = resolve_hud_paths(
        hud_dir=args.hud_dir, hud_state_path=args.hud_state_path
    )

    if args.wait_for_server:
        ready = wait_for_server(
            client,
            timeout_s=args.wait_for_server_timeout_s,
            poll_s=args.wait_for_server_poll_s,
        )
        if not ready:
            with contextlib.suppress(Exception):
                client.close()
            print(
                f"[balatrobot] server not ready within {args.wait_for_server_timeout_s:.1f}s.",
                file=sys.stderr,
            )
            return 1
    else:
        try:
            client.check_health()
        except (
            BalatroBotRPCError,
            BalatroBotTransportError,
            BalatroBotProtocolError,
            ActionDispatcherError,
        ) as exc:
            with contextlib.suppress(Exception):
                client.close()
            print(f"[balatrobot] health check failed: {exc}", file=sys.stderr)
            return 1

    resolved_device = resolve_device(args.device)
    try:
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(
            Path(args.checkpoint),
            device=resolved_device,
            use_ema=bool(args.use_ema),
        )
    except Exception as exc:
        with contextlib.suppress(Exception):
            client.close()
        print(
            f"[balatrobot] failed to load checkpoint: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 1
    ema_note = "ema" if getattr(policy, "used_ema", False) else "weights"
    backend_endpoint = (
        args.url
        if action_backend == BACKEND_BALATROBOT
        else f"tcp://{dispatcher_host}:{dispatcher_port}"
    )
    print(
        f"[balatrobot] connected backend={action_backend} url={backend_endpoint} "
        f"device={resolved_device} "
        f"obs_version={policy.obs_version} weights={ema_note} "
        f"timeout_s={args.timeout_s} auto_restart={bool(args.auto_restart)} "
        f"repeat_last_run={bool(getattr(args, 'repeat_last_run', False))}"
    )
    if hud_state_path is not None:
        print(f"[balatrobot] hud state={hud_state_path} control={hud_control_path}")

    live_pimc_controller: Any = None
    live_pimc_enabled = bool(getattr(args, "live_pimc", False))
    if live_pimc_enabled:
        try:
            from balatro_fsd.strategy.live_pimc import (
                LivePimcConfig,
                LivePimcController,
            )

            live_pimc_config = LivePimcConfig(
                candidates_m=int(args.live_pimc_candidates_m),
                worlds_k=int(args.live_pimc_worlds_k),
                budget_ms=float(args.live_pimc_budget_ms),
                hard_deadline_ms=float(args.live_pimc_hard_deadline_ms),
                max_play_actions=int(args.live_pimc_max_play_actions),
                max_steps=int(args.live_pimc_max_steps),
                mode=str(args.live_pimc_mode),
            )
            live_pimc_controller = LivePimcController(
                policy=policy, config=live_pimc_config
            )
        except Exception as exc:
            print(
                f"[balatrobot] live PIMC init failed (falling back to baseline): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            live_pimc_controller = None
        if live_pimc_controller is not None and live_pimc_controller.enabled:
            print(
                "[balatrobot] live_pimc=on "
                f"m={int(args.live_pimc_candidates_m)} "
                f"k={int(args.live_pimc_worlds_k)} "
                f"budget_ms={float(args.live_pimc_budget_ms):.1f} "
                f"hard_ms={float(args.live_pimc_hard_deadline_ms):.1f} "
                f"mode={args.live_pimc_mode}",
                flush=True,
            )
        elif live_pimc_controller is not None:
            print(
                "[balatrobot] live_pimc=fallback "
                f"reason={live_pimc_controller.disable_reason}",
                flush=True,
            )

    cli_pacing = _resolve_cli_pacing(args)
    live_overlap_scheduler: Any = None
    live_overlap_requested = bool(getattr(args, "live_overlap_pimc", False))
    live_overlap_disabled_reason: str | None = None
    if live_overlap_requested:
        if str(getattr(args, "state_source", "balatrobot")) != STATE_SOURCE_EXPORTER:
            live_overlap_disabled_reason = "state_source_not_exporter"
        else:
            session_cls, cancel_cls, native_error = _load_native_anytime_symbols()
            if session_cls is None:
                live_overlap_disabled_reason = native_error or "native_symbol_missing"
            else:
                try:
                    overlap_config = OverlapSchedulerConfig(
                        pacing_mode=cli_pacing,
                        chunk_size=int(args.live_overlap_chunk_size),
                        max_chunks=int(args.live_overlap_max_chunks),
                        early_stop_margin=float(args.live_overlap_early_stop_margin),
                        fallback_chunk_size=1,
                        fallback_max_chunks=2,
                        fallback_timeout_ms=float(args.live_overlap_fallback_timeout_ms),
                        cancel_join_timeout_s=0.01,
                        turbo_crisis_grace_ms=float(args.live_overlap_turbo_grace_ms),
                        dwell_windows_s=_build_overlap_dwell_windows(args),
                    )
                    live_overlap_scheduler = OverlapPimcScheduler(
                        overlap_config,
                        session_factory=_make_overlap_session_factory(
                            session_cls, str(getattr(policy, "obs_version", "") or "")
                        ),
                        cancel_handle_factory=_make_overlap_cancel_factory(cancel_cls),
                    )
                except Exception as exc:  # noqa: BLE001 - optional feature must degrade
                    live_overlap_disabled_reason = (
                        f"overlap_init_error:{type(exc).__name__}: {exc}"
                    )
                    live_overlap_scheduler = None
        if live_overlap_scheduler is not None:
            print(
                "[balatrobot] live_overlap_pimc=on "
                f"pacing={cli_pacing} "
                f"chunk_size={int(args.live_overlap_chunk_size)} "
                f"max_chunks={int(args.live_overlap_max_chunks)} "
                f"candidates_m={int(args.live_overlap_candidates_m)} "
                f"worlds_k={int(args.live_overlap_worlds_k)} "
                "turbo_grace_ms="
                f"{min(80.0, max(0.0, float(args.live_overlap_turbo_grace_ms))):.1f}",
                flush=True,
            )
            if live_pimc_enabled:
                print(
                    "[balatrobot] note: --live-pimc also enabled; overlap PIMC path "
                    "takes precedence while active.",
                    flush=True,
                )
        else:
            print(
                "[balatrobot] live_overlap_pimc=fallback "
                f"reason={live_overlap_disabled_reason or 'unavailable'} "
                f"pacing={cli_pacing}",
                flush=True,
            )

    state_translator = StateTranslator()
    action_translator = ActionTranslator()
    amber_acorn_tracker = AmberAcornTracker()
    step = 0
    poll_step = 0
    loop_budget_step = 0
    hud_step = 0
    wins = 0
    losses = 0
    auto_restart = bool(args.auto_restart)
    paused = bool(args.start_paused)
    exit_on_disconnect = bool(args.exit_on_disconnect)
    last_state_fp: str | None = None
    rejected_actions: set[str] = set()
    denied_consumable_actions: set[str] = set()
    last_control_token: Any = None
    last_p_win: float | None = None
    last_est_score: float | int | None = None
    last_chips: float | int = 0
    last_blind_chips: float | int = 0
    last_is_lethal: bool = False
    last_live_state: dict[str, Any] | None = None
    last_action = "-"
    last_action_kind = "other"
    last_action_label = "-"
    sticky_hud = HudStickyDecisionState()
    last_target_area = "none"
    last_target_indices: list[int] = []
    last_hand_targets: list[int] = []
    last_target_source = "none"
    last_target_mask = 0
    last_rerolls_this_shop = 0
    last_reroll_guard_overridden = False
    top_candidates: list[dict[str, Any]] = []
    last_top_actions: list[dict[str, Any]] = []
    last_selected_action: dict[str, Any] | None = None
    recent_actions: list[str] = []
    last_inference_ms = 0.0
    infer_global_pass_count = 0
    infer_last_pass_step: int | None = None
    infer_passes_for_step = 0
    infer_first_pass_ms: float | None = None
    infer_first_pass_with_pad_ms: float | None = None
    last_probe_ms = 0.0
    last_subset_ms = 0.0
    last_model_ms = 0.0
    last_pimc_ms = 0.0
    last_pimc_status = "-"
    hud_pacing_override: str | None = None
    last_pacing_mode = cli_pacing
    last_anim_overlap_ms = 0.0
    last_dwell_pad_ms = 0.0
    last_dwell_active = False
    last_overlap_extra: dict[str, Any] = {}
    last_overlap_pimc_status = (
        "on"
        if live_overlap_scheduler is not None
        else ("fallback" if live_overlap_requested else "off")
    )
    overlap_payload_cache: dict[str, Any] = {}
    last_rpc_ms = 0.0
    last_phase = "-"
    last_ante = 1
    last_round = 0
    last_hands_left: int | None = None
    last_hand_signature: str | None = None
    last_state_key: str | None = None
    run_active = False
    run_win_logged = False
    verified_win_latched = False
    round_eval_since: float | None = None
    round_eval_key: tuple[int, int] | None = None
    cash_out_sent_keys: set[tuple[int, int]] = set()
    live_log_run_open = False
    log_run_deck: str | None = None
    log_run_stake: str | None = None
    log_run_seed: str | None = None
    log_last_blind_name: str | None = None
    log_last_blind_key: str | None = None
    log_seen_progress = False
    log_prev_is_start: bool | None = None
    log_last_phase: str | None = None
    consecutive_action_recovery_failures = 0
    disconnect_wait_log_key: str | None = None
    startup_transition_attempted = False
    repeat_last_run = bool(getattr(args, "repeat_last_run", False))
    cli_deck = normalize_deck_for_start(args.deck)
    cli_stake = normalize_stake_for_start(args.stake)
    if cli_deck is None or cli_stake is None:
        print(
            f"[balatrobot] warning: invalid CLI deck/stake ignored for start RPC: "
            f"deck={args.deck!r} stake={args.stake!r}",
            file=sys.stderr,
        )
    last_deck: str | None = None if repeat_last_run else cli_deck
    last_stake: str | None = None if repeat_last_run else cli_stake
    restart_failure_count = 0
    restart_backoff_until = 0.0
    last_restart_error: str | None = None
    restart_start_error_count = 0
    restart_suspended_reason: str | None = None
    waiting_for_run_announced = False
    handled_terminal_fp: str | None = None
    terminal_wait_logged_fp: str | None = None
    restart_pending = False
    restart_heartbeat_at = 0.0
    transition_state = TransitionState(
        post_start_cooldown_s=float(getattr(args, "post_start_cooldown_s", 4.5))
    )
    exit_code = 0
    joker_reorder_stats: dict[str, int] = {
        "joker_reorders_attempted": 0,
        "joker_reorders_succeeded": 0,
        "joker_reorders_failed": 0,
        "joker_reorders_noop": 0,
    }
    hand_reorder_stats: dict[str, int] = {
        "hand_reorders_attempted": 0,
        "hand_reorders_succeeded": 0,
        "hand_reorders_failed": 0,
        "hand_reorders_noop": 0,
    }
    latency_tier_collector = LatencyTierCollector()
    last_poll_sleep_ms = 0.0
    last_reorder_state_fp: str | None = None
    reordered_this_state = False
    applied_joker_target_order: list[int] | None = None
    last_hand_reorder_state_fp: str | None = None
    hand_reordered_this_state = False
    no_blind_resync_count = 0
    no_blind_refusal_cooldown_until = 0.0
    no_blind_refusal_cooldown_fp: str | None = None
    no_blind_refusal_last_log_at = 0.0
    blind_precondition_cooldown_until = 0.0
    blind_precondition_cooldown_fp: str | None = None
    blind_precondition_last_log_at = 0.0
    control_cache: dict[str, Any] = {"sig": None, "data": None, "seq": None}
    last_hud_compare_key: str | None = None
    last_hud_write_at = 0.0
    hud_last_written_status: str | None = None
    hud_latest_payload: dict[str, Any] | None = None
    hud_busy_status: str | None = None
    hud_lock = threading.RLock()
    hud_state_cond = threading.Condition(hud_lock)
    hud_stop_event = threading.Event()
    hud_wake_event = threading.Event()
    hud_pending_seq = 0
    hud_written_seq = 0
    hud_tcp_stall_until = 0.0
    hud_tcp_stall_backoff_s = HUD_TCP_STALL_BACKOFF_S
    hud_push_lock = threading.Lock()
    hud_push_attempt_thread: threading.Thread | None = None
    hud_heartbeat_thread: threading.Thread | None = None
    last_hud_stall_log_at = 0.0
    last_lock_refresh_at = 0.0
    last_heartbeat_tick_at = 0.0
    last_gamestate_poll_at = 0.0
    live_state_source: Any | None = None
    agent_fsm = AgentFSM(hud_mode="fsd", paused=paused)
    last_board_fingerprint = ""
    last_ui_fingerprint = ""
    last_frame_id = 0
    last_mode_seq = 0
    last_confirm_ack_payload: dict[str, Any] | None = None
    lifecycle_state: dict[str, Any] = {
        "lifecycle": "waiting",
        "overlay_open": False,
        "overlay_kind": "",
        "settings_paused": False,
        "run_generation": 0,
        "run_start_kind": "unknown",
        "run_deck": "--",
        "run_stake": "--",
        "run_challenge": "",
        "run_won": False,
        "run_endless": False,
        "win_ante": 8,
        "run_seeded": False,
        "menu_reason": "",
        "wait_reason": "",
        "manual_menu": False,
        "seen_run_in_session": False,
        "new_run": False,
        "identity": {
            "generation": None,
            "start_kind": "unknown",
            "digest": None,
            "public_id": None,
            "initialized": False,
            "last_ante": None,
            "last_round": None,
            "last_phase": None,
        },
    }
    overlay_hold_last_log_at = 0.0
    manual_menu_last_log_at = 0.0

    def _get_duplex_receiver() -> Any | None:
        source = live_state_source
        if source is None:
            return None
        if hasattr(source, "receiver"):
            return source.receiver
        return getattr(source, "_receiver", None)

    def _duplex_connected() -> bool:
        rx = _get_duplex_receiver()
        return bool(rx is not None and getattr(rx, "is_connected", False))

    def _push_hud_state_or_disk(payload: Mapping[str, Any]) -> None:
        wire_payload = dict(payload)
        wire_payload["updated_at"] = time.time()
        rx = _get_duplex_receiver()
        if rx is not None:
            prune_fn = getattr(rx, "prune_disconnected_clients", None)
            if callable(prune_fn):
                try:
                    prune_fn()
                except Exception:  # noqa: BLE001 - best-effort liveness probe
                    pass
        if rx is not None and getattr(rx, "is_connected", False):
            send_fn = getattr(rx, "send_hud_state", None)
            if callable(send_fn):
                seq = None
                try:
                    seq = send_fn(
                        wire_payload,
                        frame_id=int(wire_payload.get("frame_id") or 0),
                        board_fingerprint=str(
                            wire_payload.get("board_fingerprint") or ""
                        ),
                        ui_fingerprint=str(wire_payload.get("ui_fingerprint") or ""),
                    )
                except Exception:  # noqa: BLE001 - fall back to atomic disk state
                    seq = None
                if seq is not None and getattr(rx, "is_connected", False):
                    buffered = int(getattr(rx, "outbound_buffered_bytes", 0) or 0)
                    if buffered <= 0:
                        return
        write_hud_state(hud_state_path, wire_payload)

    def _stamp_hud_wire_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        wire_payload = dict(payload)
        wire_payload["updated_at"] = time.time()
        return wire_payload

    def _write_hud_disk_only(payload: Mapping[str, Any]) -> None:
        if hud_state_path is None:
            return
        try:
            write_hud_state(hud_state_path, _stamp_hud_wire_payload(payload))
        except Exception as exc:  # noqa: BLE001 - HUD I/O must never crash agent
            print(
                "[balatrobot] HUD disk push failed (non-fatal): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    def _bounded_hud_push(payload: Mapping[str, Any]) -> None:
        """Push one HUD state with a hard timeout; never block the caller forever.

        The socket/disk push runs on a helper thread. If the receiver stalls
        (e.g. a backpressured/blocked TCP peer), fall back to the atomic disk
        state after HUD_PUSH_IO_TIMEOUT_S and suspend the TCP path with bounded
        backoff. At most one stalled helper thread is ever left behind.
        """
        nonlocal hud_tcp_stall_until, hud_tcp_stall_backoff_s
        nonlocal hud_push_attempt_thread, last_hud_stall_log_at
        rx = _get_duplex_receiver()
        tcp_ready = bool(rx is not None and getattr(rx, "is_connected", False))
        if not tcp_ready:
            _write_hud_disk_only(payload)
            return
        now_mono = time.monotonic()
        with hud_push_lock:
            existing = hud_push_attempt_thread
            if existing is not None and existing.is_alive():
                use_disk_only = True
            elif now_mono < hud_tcp_stall_until:
                use_disk_only = True
            else:
                use_disk_only = False
                done_event = threading.Event()
                helper_holder: list[threading.Thread] = []

                def _attempt() -> None:
                    nonlocal hud_push_attempt_thread
                    try:
                        _push_hud_state_or_disk(payload)
                    except Exception as exc:  # noqa: BLE001 - fallback to disk state
                        print(
                            "[balatrobot] HUD TCP push failed (non-fatal): "
                            f"{type(exc).__name__}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        _write_hud_disk_only(payload)
                    finally:
                        with hud_push_lock:
                            if (
                                helper_holder
                                and hud_push_attempt_thread is helper_holder[0]
                            ):
                                hud_push_attempt_thread = None
                        done_event.set()

                helper = threading.Thread(
                    target=_attempt,
                    name="fsd-hud-push",
                    daemon=True,
                )
                helper_holder.append(helper)
                hud_push_attempt_thread = helper
        if use_disk_only:
            _write_hud_disk_only(payload)
            return
        try:
            helper.start()
        except Exception as exc:  # noqa: BLE001 - thread creation failure -> disk
            print(
                "[balatrobot] HUD push worker start failed (non-fatal): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            with hud_push_lock:
                if hud_push_attempt_thread is helper:
                    hud_push_attempt_thread = None
            _write_hud_disk_only(payload)
            return
        if done_event.wait(timeout=HUD_PUSH_IO_TIMEOUT_S):
            with hud_push_lock:
                hud_tcp_stall_backoff_s = HUD_TCP_STALL_BACKOFF_S
            return
        should_log_stall = False
        with hud_push_lock:
            now_after = time.monotonic()
            hud_tcp_stall_until = now_after + hud_tcp_stall_backoff_s
            hud_tcp_stall_backoff_s = min(
                HUD_TCP_STALL_BACKOFF_MAX_S,
                max(HUD_TCP_STALL_BACKOFF_S, hud_tcp_stall_backoff_s * 2.0),
            )
            if (
                last_hud_stall_log_at <= 0.0
                or (now_after - last_hud_stall_log_at) >= 1.0
            ):
                last_hud_stall_log_at = now_after
                should_log_stall = True
        if should_log_stall:
            print(
                "[balatrobot] HUD TCP push stalled > "
                f"{HUD_PUSH_IO_TIMEOUT_S:.2f}s status={payload.get('status')!r}; "
                "using atomic disk state fallback (non-fatal).",
                file=sys.stderr,
                flush=True,
            )
        _write_hud_disk_only(payload)

    def _flush_hud_writer(timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with hud_lock:
            target = hud_pending_seq
            while hud_written_seq < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                hud_state_cond.wait(timeout=remaining)
            return True

    def _set_hud_busy_status(value: str | None) -> None:
        nonlocal hud_busy_status
        with hud_lock:
            hud_busy_status = value

    def _reset_sticky_hud_decision() -> None:
        nonlocal last_p_win, last_est_score, last_chips, last_blind_chips
        nonlocal last_is_lethal, last_action_kind, last_action_label
        nonlocal top_candidates, last_top_actions, last_selected_action
        sticky_hud.reset()
        last_p_win = None
        last_est_score = None
        last_chips = 0
        last_blind_chips = 0
        last_is_lethal = False
        last_action_kind = "other"
        last_action_label = "-"
        top_candidates = []
        last_top_actions = []
        last_selected_action = None

    def _apply_hud_decision_preview(
        *,
        action: list[Any] | None,
        desc: Mapping[str, Any],
        p_win_val: float | None,
        est_score_val: Any,
        snapshot_val: Mapping[str, Any],
        candidates_val: list[dict[str, Any]],
        top_actions_val: list[dict[str, Any]],
        selected_action_val: dict[str, Any] | None,
    ) -> None:
        nonlocal last_p_win, last_est_score, last_chips, last_blind_chips
        nonlocal last_is_lethal, last_action, last_action_kind
        nonlocal last_action_label, last_target_area, last_target_indices
        nonlocal last_hand_targets, top_candidates, last_top_actions
        nonlocal last_selected_action
        score_fields = compute_hud_score_fields(snapshot_val, est_score_val)
        last_p_win = p_win_val
        last_est_score = score_fields["est_score"]
        last_chips = score_fields["chips"]
        last_blind_chips = score_fields["blind_chips"]
        last_is_lethal = score_fields["is_lethal"]
        last_action = _action_label(action)
        last_action_kind = str(desc.get("action_kind") or "other")
        last_action_label = _sanitize_hud_action_label(desc.get("action_label"))
        last_target_area = str(desc.get("target_area") or "none")
        last_target_indices = list(desc.get("target_indices") or [])
        last_hand_targets = list(desc.get("hand_targets") or [])
        top_candidates = list(candidates_val)
        last_top_actions = [dict(a) for a in top_actions_val]
        last_selected_action = (
            dict(selected_action_val) if selected_action_val is not None else None
        )
        sticky_hud.update(
            action_label=last_action_label,
            action_kind=last_action_kind,
            top_candidates=top_candidates,
            p_win=last_p_win,
            top_actions=last_top_actions,
            selected_action=last_selected_action,
            est_score=last_est_score,
            chips=last_chips,
            blind_chips=last_blind_chips,
            is_lethal=last_is_lethal,
        )

    def _effective_lifecycle_status(status: str) -> str:
        status_upper = str(status or "").upper()
        if status_upper == "DISCONNECTED":
            return "disconnected"
        if paused or status_upper == "PAUSED":
            return "paused"
        stored = str(lifecycle_state.get("lifecycle") or "waiting")
        if stored == "overlay" or (
            lifecycle_state.get("overlay_open") is True
            and stored not in ("menu", "victory", "endless", "game_over", "new_run")
        ):
            return "overlay"
        return stored

    def _emit_hud(status: str, *, force: bool = False) -> None:
        nonlocal last_hud_compare_key, last_hud_write_at
        nonlocal hud_last_written_status, hud_latest_payload
        nonlocal hud_pending_seq, hud_written_seq
        effective_lifecycle = _effective_lifecycle_status(status)
        sticky_fields = sticky_hud.payload_fields(
            status=status,
            action_label=last_action_label,
            action_kind=last_action_kind,
            top_candidates=top_candidates,
            p_win=last_p_win,
            top_actions=last_top_actions,
            selected_action=last_selected_action,
            est_score=last_est_score,
            chips=last_chips,
            blind_chips=last_blind_chips,
            is_lethal=last_is_lethal,
        )
        hud_payload = {
                "status": status,
                "step": hud_step,
                "p_win": sticky_fields["p_win"],
                "p_win_delta": sticky_fields["p_win_delta"],
                "est_score": sticky_fields["est_score"],
                "chips": sticky_fields["chips"],
                "blind_chips": sticky_fields["blind_chips"],
                "is_lethal": sticky_fields["is_lethal"],
                "last_action": last_action,
                "action_kind": sticky_fields["action_kind"],
                "action_label": sticky_fields["action_label"],
                "transitioning": sticky_fields["transitioning"],
                "is_stale_decision": sticky_fields["is_stale_decision"],
                "target_area": last_target_area,
                "target_indices": list(last_target_indices),
                "hand_targets": list(last_hand_targets),
                "target_source": last_target_source,
                "target_mask": int(last_target_mask),
                "rerolls_this_shop": int(last_rerolls_this_shop),
                "reroll_guard_overridden": bool(last_reroll_guard_overridden),
                "top_candidates": sticky_fields["top_candidates"],
                "top_actions": sticky_fields["top_actions"],
                "selected_action": sticky_fields["selected_action"],
                "recent_actions": list(recent_actions),
                "phase": last_phase,
                "ante": last_ante,
                "round": last_round,
                "hands_left": last_hands_left,
                "hand_signature": last_hand_signature,
                "state_key": last_state_key,
                "wins": wins,
                "losses": losses,
                "auto_restart": auto_restart,
                "paused": paused,
                "repeat_last_run": repeat_last_run,
                "state_source": str(
                    getattr(args, "state_source", "balatrobot")
                ),
                "pacing_mode": last_pacing_mode,
                "pacing": last_pacing_mode,
                "mode": agent_fsm.hud_mode,
                "board_fingerprint": last_board_fingerprint,
                "ui_fingerprint": last_ui_fingerprint,
                "frame_id": int(last_frame_id),
                "overlap_pimc_status": last_overlap_pimc_status,
                "overlap_pimc_active": bool(
                    live_overlap_scheduler is not None
                    and _overlap_pimc_active_status(last_overlap_pimc_status)
                ),
                "dwell_pad_ms": round(_safe_nonneg_ms(last_dwell_pad_ms), 3),
                "dwell_active": bool(last_dwell_active),
                "restart_suspended_reason": restart_suspended_reason,
                "last_deck": last_deck,
                "last_stake": last_stake,
                "restart_pending": bool(restart_pending),
                "restart_failure_count": int(restart_failure_count),
                "last_restart_error": last_restart_error,
                "restart_backoff_s": round(
                    max(0.0, restart_backoff_until - time.monotonic()), 3
                ),
                "inference_ms": round(float(last_inference_ms), 2),
                "probe_ms": round(float(last_probe_ms), 2),
                "subset_ms": round(float(last_subset_ms), 2),
                "model_ms": round(float(last_model_ms), 2),
                "rpc_ms": round(float(last_rpc_ms), 2),
                "deck": last_deck if last_deck is not None else str(args.deck),
                "stake": last_stake if last_stake is not None else str(args.stake),
                "joker_reorders_attempted": int(
                    joker_reorder_stats["joker_reorders_attempted"]
                ),
                "joker_reorders_succeeded": int(
                    joker_reorder_stats["joker_reorders_succeeded"]
                ),
                "joker_reorders_failed": int(
                    joker_reorder_stats["joker_reorders_failed"]
                ),
                "joker_reorders_noop": int(joker_reorder_stats["joker_reorders_noop"]),
                "hand_reorders_attempted": int(
                    hand_reorder_stats["hand_reorders_attempted"]
                ),
                "hand_reorders_succeeded": int(
                    hand_reorder_stats["hand_reorders_succeeded"]
                ),
                "hand_reorders_failed": int(
                    hand_reorder_stats["hand_reorders_failed"]
                ),
                "hand_reorders_noop": int(hand_reorder_stats["hand_reorders_noop"]),
                "lifecycle": effective_lifecycle,
                "overlay_open": bool(lifecycle_state.get("overlay_open")),
                "overlay_kind": str(lifecycle_state.get("overlay_kind") or ""),
                "settings_paused": bool(lifecycle_state.get("settings_paused")),
                "run_generation": int(lifecycle_state.get("run_generation") or 0),
                "run_start_kind": str(lifecycle_state.get("run_start_kind") or "unknown"),
                "run_deck": str(lifecycle_state.get("run_deck") or "--"),
                "run_stake": str(lifecycle_state.get("run_stake") or "--"),
                "run_challenge": str(lifecycle_state.get("run_challenge") or ""),
                "run_won": bool(lifecycle_state.get("run_won")),
                "run_endless": bool(lifecycle_state.get("run_endless")),
                "win_ante": int(lifecycle_state.get("win_ante") or 8),
                "run_seeded": False,
                "menu_reason": str(lifecycle_state.get("menu_reason") or ""),
                "wait_reason": str(lifecycle_state.get("wait_reason") or ""),
                "updated_at": time.time(),
            }
        if live_pimc_enabled:
            hud_payload["pimc_ms"] = round(float(last_pimc_ms), 2)
            hud_payload["pimc_status"] = str(last_pimc_status)
        if last_confirm_ack_payload is not None:
            hud_payload["confirm_ack_seq"] = int(
                last_confirm_ack_payload.get("confirm_ack_seq", 0)
            )
            hud_payload["confirm_ack_fp"] = str(
                last_confirm_ack_payload.get("confirm_ack_fp", "")
            )
            hud_payload["confirm_ack_result"] = str(
                last_confirm_ack_payload.get("confirm_ack_result", "")
            )
        compare_payload = dict(hud_payload)
        compare_payload.pop("updated_at", None)
        compare_payload.pop("restart_backoff_s", None)
        compare_key = json.dumps(
            compare_payload, sort_keys=True, separators=(",", ":"), default=str
        )
        now_mono = time.monotonic()
        push_now: dict[str, Any] | None = None
        push_seq = 0
        writer_alive = bool(
            hud_heartbeat_thread is not None and hud_heartbeat_thread.is_alive()
        )
        with hud_lock:
            if not force and (
                compare_key == last_hud_compare_key
                and last_hud_write_at > 0.0
                and (now_mono - last_hud_write_at) < HUD_HEARTBEAT_INTERVAL_S
            ):
                hud_latest_payload = dict(hud_payload)
                return
            hud_payload["updated_at"] = time.time()
            last_hud_compare_key = compare_key
            last_hud_write_at = now_mono
            hud_latest_payload = dict(hud_payload)
            hud_pending_seq += 1
            if force or not writer_alive:
                push_seq = hud_pending_seq
                push_now = dict(hud_payload)
            else:
                hud_wake_event.set()
        if push_now is not None:
            # Final/forced or no-writer paths are bounded by _bounded_hud_push.
            _bounded_hud_push(push_now)
            with hud_lock:
                if push_seq > hud_written_seq:
                    hud_written_seq = push_seq
                last_hud_write_at = time.monotonic()
                hud_last_written_status = status
                hud_state_cond.notify_all()

    def _hud_heartbeat_loop() -> None:
        nonlocal last_hud_write_at, hud_last_written_status, hud_latest_payload
        nonlocal hud_written_seq
        while not hud_stop_event.is_set():
            timeout_s = max(0.01, float(HUD_BACKGROUND_HEARTBEAT_S))
            hud_wake_event.wait(timeout=timeout_s)
            hud_wake_event.clear()
            if hud_stop_event.is_set():
                break
            payload: dict[str, Any] | None = None
            seq = 0
            current_status = ""
            with hud_lock:
                if hud_latest_payload is None:
                    continue
                now_mono = time.monotonic()
                busy = hud_busy_status
                pending = hud_pending_seq > hud_written_seq
                if not pending:
                    if (
                        busy is None
                        and last_hud_write_at > 0.0
                        and (now_mono - last_hud_write_at)
                        < (HUD_HEARTBEAT_INTERVAL_S - 0.05)
                    ):
                        continue
                payload = dict(hud_latest_payload)
                seq = hud_pending_seq
                current_status = str(payload.get("status") or "")
                if busy and current_status not in (
                    "PAUSED",
                    "DISCONNECTED",
                    "LAUNCHING...",
                ):
                    payload["status"] = busy
                    busy_transitioning = (
                        str(busy).upper() in _TRANSITIONING_HUD_STATUSES
                    )
                    payload["transitioning"] = busy_transitioning
                    payload["is_stale_decision"] = bool(
                        busy_transitioning
                        and _sanitize_hud_action_label(payload.get("action_label"))
                        != "-"
                    )
                payload["updated_at"] = time.time()
            try:
                _bounded_hud_push(payload)
            except Exception:  # noqa: BLE001 - keep heartbeat thread alive
                pass
            with hud_lock:
                if seq > hud_written_seq:
                    hud_written_seq = seq
                last_hud_write_at = time.monotonic()
                hud_last_written_status = str(payload.get("status") or current_status)
                hud_state_cond.notify_all()

    def _apply_hud_control_payload(ctrl: Mapping[str, Any]) -> None:
        nonlocal paused, auto_restart, last_control_token, hud_pacing_override
        nonlocal last_confirm_ack_payload, last_mode_seq
        token = ctrl.get("seq", ctrl.get("updated_at"))
        if "paused" in ctrl and isinstance(ctrl["paused"], bool):
            paused = bool(ctrl["paused"])
            agent_fsm.on_pause(paused, has_active_run=run_active)
        pacing = normalize_pacing_mode(ctrl.get("pacing"))
        if pacing is not None:
            hud_pacing_override = pacing
        if "mode" in ctrl and isinstance(ctrl["mode"], str):
            incoming_mode_seq = 0
            if "mode_seq" in ctrl and not isinstance(ctrl["mode_seq"], bool):
                try:
                    incoming_mode_seq = max(0, int(ctrl["mode_seq"]))
                except (TypeError, ValueError):
                    incoming_mode_seq = 0
            if incoming_mode_seq > 0 and last_mode_seq > 0 and incoming_mode_seq < last_mode_seq:
                pass  # Ignore stale out-of-order mode update
            else:
                if incoming_mode_seq > last_mode_seq:
                    last_mode_seq = incoming_mode_seq
                agent_fsm.set_hud_mode(normalize_hud_mode(ctrl["mode"], agent_fsm.hud_mode))
        if token is None or token != last_control_token:
            last_control_token = token
            if "auto_restart" in ctrl and isinstance(ctrl["auto_restart"], bool):
                auto_restart = bool(ctrl["auto_restart"])
        if "confirm_seq" in ctrl and not isinstance(ctrl["confirm_seq"], bool):
            try:
                c_seq = int(ctrl["confirm_seq"])
            except (TypeError, ValueError):
                c_seq = 0
            if c_seq > 0:
                c_fp = str(ctrl.get("confirm_board_fp") or "")
                ack = agent_fsm.handle_confirm(c_seq, c_fp)
                if ack is not None:
                    ack_payload = ack.to_payload()
                    last_confirm_ack_payload = ack_payload
                    rx = _get_duplex_receiver()
                    if rx is not None and getattr(rx, "is_connected", False):
                        send_ack = getattr(rx, "send_confirm_ack", None)
                        if callable(send_ack):
                            send_ack(
                                ack_payload,
                                frame_id=ack.frame_id,
                                board_fingerprint=ack.board_fingerprint,
                                ui_fingerprint=last_ui_fingerprint,
                            )

    def _sync_hud_control() -> None:
        rx = _get_duplex_receiver()
        if rx is not None and getattr(rx, "is_connected", False):
            # TCP connected: drain queued hud_control envelopes; skip 40ms disk os.stat.
            drain_fn = getattr(rx, "drain_controls", None)
            if callable(drain_fn):
                for env in drain_fn():
                    payload = env.get("payload") if isinstance(env, Mapping) else None
                    if isinstance(payload, Mapping):
                        _apply_hud_control_payload(payload)
            return
        ctrl = read_hud_control_cached(hud_control_path, control_cache)
        if not ctrl:
            return
        _apply_hud_control_payload(ctrl)

    def _effective_pacing_for(
        fsd_meta: Mapping[str, Any] | None,
    ) -> tuple[str, str | None]:
        override: str | None = None
        if isinstance(fsd_meta, Mapping):
            override = normalize_pacing_mode(fsd_meta.get("pacing_mode_override"))
        if override is None:
            override = hud_pacing_override
        return resolve_pacing_mode(override, cli_pacing, "normal"), override

    def _overlap_record_fields(*, infer_with_pad_ms: Any = None) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "pacing_mode": last_pacing_mode,
            "anim_overlap_ms": round(_safe_nonneg_ms(last_anim_overlap_ms), 3),
            "dwell_pad_ms": round(_safe_nonneg_ms(last_dwell_pad_ms), 3),
            "overlap_pimc_status": last_overlap_pimc_status,
        }
        if infer_with_pad_ms is not None:
            fields["infer_with_pad_ms"] = _rounded_ms_or_none(infer_with_pad_ms)
        for key, value in last_overlap_extra.items():
            if key in fields:
                continue
            if value is None or isinstance(value, (bool, int, float, str)):
                fields[key] = value
        return fields

    def _wait_status() -> str:
        if paused:
            return "PAUSED"
        if not auto_restart:
            return "AUTO:OFF"
        return "IDLE"

    def _refresh_lock(now: float | None = None) -> None:
        nonlocal last_lock_refresh_at
        if lock is None:
            return
        now_mono = time.monotonic() if now is None else float(now)
        if last_lock_refresh_at > 0.0 and (
            now_mono - last_lock_refresh_at
        ) < HUD_HEARTBEAT_INTERVAL_S:
            return
        last_lock_refresh_at = now_mono
        lock.refresh(min_interval_s=HUD_HEARTBEAT_INTERVAL_S, now=now_mono)

    def _heartbeat_tick(now: float | None = None, *, force: bool = False) -> None:
        nonlocal last_heartbeat_tick_at
        _watchdog_tick()
        now_mono = time.monotonic() if now is None else float(now)
        if not force and last_heartbeat_tick_at > 0.0 and (
            now_mono - last_heartbeat_tick_at
        ) < HUD_HEARTBEAT_INTERVAL_S:
            return
        last_heartbeat_tick_at = now_mono
        _sync_hud_control()
        _refresh_lock(now_mono)
        _emit_hud(_wait_status())

    def _is_turbo_pacing() -> bool:
        return normalize_pacing_mode(last_pacing_mode) == "turbo"

    def _auto_poll_interval(configured_s: float = 0.0) -> float:
        value = max(0.0, float(configured_s))
        if _is_turbo_pacing():
            # Turbo bypasses the fixed --delay-ms action/state interval (400ms in
            # Win11 launchers); safety backoffs/UI retry/refusal sleeps remain.
            return 0.0
        if args.mode == "auto":
            return max(AUTO_MIN_POLL_INTERVAL_S, value)
        return value

    def _sleep_auto_poll(configured_s: float = 0.0) -> None:
        interval = _auto_poll_interval(configured_s)
        if interval > 0.0:
            time.sleep(interval)

    def _auto_wait_s(min_s: float = IDLE_BACKOFF_MIN_S) -> float:
        delay_s = (
            args.delay_ms / 1000.0
            if args.mode == "auto" and not _is_turbo_pacing()
            else 0.0
        )
        wait = max(min_s, delay_s)
        if args.mode == "auto" and not _is_turbo_pacing():
            wait = max(wait, AUTO_MIN_POLL_INTERVAL_S)
        return wait

    def _retry_delay_s() -> float:
        if args.mode == "auto" and _is_turbo_pacing():
            return AUTO_MIN_POLL_INTERVAL_S
        if args.delay_ms > 0:
            return _auto_poll_interval(min(1.0, max(0.05, args.delay_ms / 1000.0)))
        if args.mode == "auto":
            return AUTO_MIN_POLL_INTERVAL_S
        return 0.0

    def _pace_auto_state_poll() -> None:
        nonlocal last_gamestate_poll_at, last_poll_sleep_ms
        last_poll_sleep_ms = 0.0
        if args.mode != "auto" or _is_turbo_pacing():
            return
        now_mono = time.monotonic()
        if last_gamestate_poll_at > 0.0:
            remaining = AUTO_MIN_POLL_INTERVAL_S - (
                now_mono - last_gamestate_poll_at
            )
            if remaining > 0.0:
                t_sl0 = time.perf_counter()
                time.sleep(remaining)
                last_poll_sleep_ms = _safe_nonneg_ms(
                    (time.perf_counter() - t_sl0) * 1000.0
                )
        last_gamestate_poll_at = time.monotonic()

    def _sleep_with_heartbeat(seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, float(seconds))
        while True:
            now_mono = time.monotonic()
            _heartbeat_tick(now_mono)
            _sync_hud_control()
            remaining = deadline - now_mono
            if remaining <= 0.0 or paused:
                return
            slice_s = min(agent_fsm.poll_interval_s(0.2), remaining)
            rx = _get_duplex_receiver()
            wake_evt = getattr(rx, "wake_event", None) if rx is not None else None
            if (
                wake_evt is not None
                and getattr(rx, "is_connected", False)
                and hasattr(wake_evt, "wait")
            ):
                if wake_evt.wait(timeout=slice_s):
                    wake_evt.clear()
            else:
                time.sleep(slice_s)

    def _restart_abort_reason() -> str | None:
        nonlocal restart_heartbeat_at
        _sync_hud_control()
        now = time.monotonic()
        _heartbeat_tick(now)
        if now - restart_heartbeat_at >= HUD_HEARTBEAT_INTERVAL_S:
            restart_heartbeat_at = now
            _emit_hud(_wait_status())
        if paused:
            return "paused"
        if not auto_restart:
            return "auto_restart_off"
        return None

    def _attempt_restart_transition(
        deck: str | None,
        stake: str | None,
        *,
        reason: str,
        step: int,
        raw_state: str,
    ) -> str:
        nonlocal restart_failure_count, restart_backoff_until, last_restart_error
        nonlocal startup_transition_attempted, last_state_fp, restart_pending
        nonlocal restart_start_error_count, restart_suspended_reason
        nonlocal waiting_for_run_announced
        if not auto_restart:
            return "auto_restart_off"
        if restart_suspended_reason is not None:
            return "suspended"
        if not deck or not stake:
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "poll_step": poll_step,
                    "action": None,
                    "wait": "waiting_for_last_run_identity",
                    "reason": reason,
                    "raw_state": raw_state,
                    "last_deck": last_deck,
                    "last_stake": last_stake,
                    "repeat_last_run": repeat_last_run,
                },
            )
            return "waiting_identity"
        now = time.monotonic()
        if transition_state.transition_in_progress or transition_state.in_post_start_cooldown():
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "poll_step": poll_step,
                    "action": None,
                    "wait": "restart_blocked_by_transition_guard",
                    "reason": reason,
                    "raw_state": raw_state,
                    "last_deck": deck,
                    "last_stake": stake,
                    "transition_in_progress": bool(
                        transition_state.transition_in_progress
                    ),
                    "post_start_cooldown": bool(
                        transition_state.in_post_start_cooldown()
                    ),
                },
            )
            return "blocked"
        if now < restart_backoff_until:
            return "backoff"
        if args.restart_delay_s > 0:
            _sleep_with_heartbeat(float(args.restart_delay_s))
            abort_reason = _restart_abort_reason()
            if abort_reason is not None:
                transition_state.last_cancel_reason = abort_reason
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "action": None,
                        "wait": (
                            "paused_no_restart"
                            if abort_reason == "paused"
                            else "auto_restart_off"
                        ),
                        "reason": reason,
                        "raw_state": raw_state,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        "restart_pending": bool(restart_pending),
                    },
                )
                transition_state.last_cancel_reason = None
                return "cancelled_control"
            try:
                gs = _restart_rpc_call(client, "gamestate")
                _note_rpc_success()
            except (
                BalatroBotRPCError,
                BalatroBotTransportError,
                BalatroBotProtocolError,
                ActionDispatcherError,
            ) as exc:
                restart_failure_count += 1
                last_restart_error = f"{type(exc).__name__}: {exc}"
                base_s = max(0.001, float(getattr(args, "restart_retry_base_s", 1.0)))
                max_s = max(base_s, float(getattr(args, "restart_retry_max_s", 30.0)))
                delay_s = min(max_s, base_s * (2 ** min(restart_failure_count - 1, 8)))
                restart_backoff_until = time.monotonic() + delay_s
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "action": None,
                        "wait": "restart_failed",
                        "reason": reason,
                        "raw_state": raw_state,
                        "error": last_restart_error,
                        "restart_failure_count": int(restart_failure_count),
                        "backoff_s": round(delay_s, 3),
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        "restart_pending": bool(restart_pending),
                    },
                )
                return "failed"
            if _is_active_nonterminal_raw_state(
                gs, verified_win=verified_win_latched
            ):
                print(
                    "[balatrobot] manual new run detected during restart wait; "
                    "cancelling scheduled auto-restart.",
                    flush=True,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "action": None,
                        "wait": "auto_restart_cancelled_manual_run",
                        "reason": reason,
                        "raw_state": raw_state,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                    },
                )
                restart_failure_count = 0
                restart_backoff_until = 0.0
                last_restart_error = None
                restart_pending = False
                transition_state.last_cancel_reason = None
                return "cancelled_manual"
        try:
            restarted = _restart_run(
                client,
                deck=deck,
                stake=stake,
                seed=args.seed,
                menu_timeout_s=float(args.menu_wait_s),
                menu_poll_s=float(args.menu_poll_s),
                menu_stable_polls=int(getattr(args, "menu_stable_polls", 2)),
                menu_cooldown_s=float(getattr(args, "menu_cooldown_s", 0.5)),
                min_poll_interval_s=(
                    AUTO_MIN_POLL_INTERVAL_S if args.mode == "auto" else 0.0
                ),
                transition_state=transition_state,
                abort_check=_restart_abort_reason,
                from_phase=raw_state,
                verified_win=verified_win_latched,
            )
        except (
            BalatroBotRPCError,
            BalatroBotTransportError,
            BalatroBotProtocolError,
            ActionDispatcherError,
            ValueError,
        ) as exc:
            viewed_back_error = _is_start_viewed_back_error(exc)
            if viewed_back_error:
                restart_start_error_count += 1
                max_start_retries = max(
                    1,
                    int(
                        getattr(
                            args,
                            "restart_start_error_max_retries",
                            RESTART_START_ERROR_MAX_RETRIES,
                        )
                    ),
                )
                if restart_start_error_count >= max_start_retries:
                    restart_suspended_reason = "start_viewed_back_nil"
                    print(
                        "[balatrobot] auto-restart suspended after "
                        f"{restart_start_error_count} start() viewed_back/nil "
                        f"failure(s) (max={max_start_retries}); ensure the "
                        "BalatroFSD_HUD viewed_back compat shim is installed and "
                        "loaded; waiting without menu()/start() loop until a new "
                        "run is observed.",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(
                        "[balatrobot] start() viewed_back/nil failure "
                        f"({restart_start_error_count}/{max_start_retries}); "
                        "ensure BalatroFSD_HUD compat shim is loaded, returning "
                        "to menu and waiting for stable MENU before retrying "
                        "start().",
                        file=sys.stderr,
                        flush=True,
                    )
            restart_failure_count += 1
            last_restart_error = f"{type(exc).__name__}: {exc}"
            base_s = max(0.001, float(getattr(args, "restart_retry_base_s", 1.0)))
            max_s = max(base_s, float(getattr(args, "restart_retry_max_s", 30.0)))
            delay_s = min(max_s, base_s * (2 ** min(restart_failure_count - 1, 8)))
            restart_backoff_until = time.monotonic() + delay_s
            print(
                f"[balatrobot] auto-restart failed (attempt={restart_failure_count}, "
                f"backoff={delay_s:.2f}s): {exc}",
                file=sys.stderr,
                flush=True,
            )
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "poll_step": poll_step,
                    "action": None,
                    "wait": "restart_failed",
                    "reason": reason,
                    "raw_state": raw_state,
                    "error": last_restart_error,
                    "restart_failure_count": int(restart_failure_count),
                    "backoff_s": round(delay_s, 3),
                    "viewed_back_error": bool(viewed_back_error),
                    "viewed_back_recovery": (
                        "suspended"
                        if viewed_back_error and restart_suspended_reason is not None
                        else ("retry_after_menu" if viewed_back_error else None)
                    ),
                    "start_error_retries": int(restart_start_error_count),
                    "restart_suspended": restart_suspended_reason is not None,
                    "restart_suspended_reason": restart_suspended_reason,
                    "last_deck": last_deck,
                    "last_stake": last_stake,
                    "repeat_last_run": repeat_last_run,
                    "transition_in_progress": bool(
                        transition_state.transition_in_progress
                    ),
                    "post_start_cooldown": bool(
                        transition_state.in_post_start_cooldown()
                    ),
                },
            )
            return "failed"
        if not restarted:
            cancel_reason = transition_state.last_cancel_reason
            transition_state.last_cancel_reason = None
            if cancel_reason == "manual_run_detected":
                print(
                    "[balatrobot] manual new run detected during restart wait; "
                    "cancelling scheduled auto-restart.",
                    flush=True,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "action": None,
                        "wait": "auto_restart_cancelled_manual_run",
                        "reason": reason,
                        "raw_state": raw_state,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                    },
                )
                restart_failure_count = 0
                restart_backoff_until = 0.0
                last_restart_error = None
                restart_pending = False
                return "cancelled_manual"
            if cancel_reason in ("paused", "auto_restart_off"):
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "action": None,
                        "wait": (
                            "paused_no_restart"
                            if cancel_reason == "paused"
                            else "auto_restart_off"
                        ),
                        "reason": reason,
                        "raw_state": raw_state,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        "restart_pending": bool(restart_pending),
                    },
                )
                return "cancelled_control"
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "poll_step": poll_step,
                    "action": None,
                    "wait": "restart_blocked_by_transition_guard",
                    "reason": reason,
                    "raw_state": raw_state,
                    "last_deck": last_deck,
                    "last_stake": last_stake,
                    "transition_in_progress": bool(
                        transition_state.transition_in_progress
                    ),
                    "post_start_cooldown": bool(
                        transition_state.in_post_start_cooldown()
                    ),
                },
            )
            return "blocked"
        restart_failure_count = 0
        restart_backoff_until = 0.0
        last_restart_error = None
        restart_start_error_count = 0
        restart_suspended_reason = None
        waiting_for_run_announced = False
        transition_state.last_cancel_reason = None
        startup_transition_attempted = True
        restart_pending = False
        last_state_fp = None
        _reset_sticky_hud_decision()
        rejected_actions.clear()
        denied_consumable_actions.clear()
        action_barrier.notify_transition_start("new_run")
        _note_rpc_success()
        print(
            f"[balatrobot] auto-restarted run deck={deck} stake={stake} "
            f"(W={wins}/L={losses}).",
            flush=True,
        )
        return "restarted"

    def _observe_run_identity_and_cancel(
        snapshot: dict[str, Any], *, step: int, raw_state: str
    ) -> None:
        nonlocal last_deck, last_stake, handled_terminal_fp, terminal_wait_logged_fp
        nonlocal restart_pending, restart_failure_count, restart_backoff_until
        nonlocal last_restart_error, startup_transition_attempted, last_state_fp
        nonlocal restart_start_error_count, restart_suspended_reason
        nonlocal waiting_for_run_announced
        phase_now = str(snapshot.get("phase") or "")
        if phase_now not in (
            "blind_select",
            "selecting_hand",
            "round_eval",
            "shop",
            "pack_opening",
        ) or _is_terminal_round_eval_snapshot(
            snapshot, verified_win=verified_win_latched
        ):
            return
        deck_norm, stake_norm = run_identity_from_snapshot(snapshot)
        if deck_norm != last_deck or stake_norm != last_stake:
            if deck_norm is not None and stake_norm is not None:
                print(
                    f"[balatrobot] last run identity updated: "
                    f"deck={deck_norm} stake={stake_norm}",
                    flush=True,
                )
            else:
                print(
                    "[balatrobot] warning: incomplete in-run deck/stake identity; "
                    "last run memory cleared until a valid identity is observed.",
                    file=sys.stderr,
                    flush=True,
                )
            last_deck, last_stake = deck_norm, stake_norm
        if (
            restart_pending
            or restart_failure_count > 0
            or restart_backoff_until > 0.0
            or transition_state.last_cancel_reason == "manual_run_detected"
        ):
            print(
                "[balatrobot] active in-run state detected; "
                "cancelling pending auto-restart/backoff.",
                flush=True,
            )
            _append_jsonl(
                args.log_jsonl,
                {
                    "timestamp": _utc_now(),
                    "step": step,
                    "poll_step": poll_step,
                    "action": None,
                    "wait": "auto_restart_cancelled_manual_run",
                    "reason": "active_in_run_state",
                    "raw_state": raw_state,
                    "last_deck": last_deck,
                    "last_stake": last_stake,
                },
            )
        if (
            handled_terminal_fp is not None
            or restart_pending
            or restart_failure_count > 0
            or restart_backoff_until > 0.0
            or transition_state.last_cancel_reason == "manual_run_detected"
        ):
            handled_terminal_fp = None
            terminal_wait_logged_fp = None
            restart_pending = False
            restart_failure_count = 0
            restart_backoff_until = 0.0
            last_restart_error = None
            restart_start_error_count = 0
            restart_suspended_reason = None
            waiting_for_run_announced = False
            transition_state.last_cancel_reason = None
            startup_transition_attempted = True
            last_state_fp = None

    live_state_source = LiveStateSource(
        state_source=str(getattr(args, "state_source", "balatrobot")),
        client=client,
        exporter_host=str(getattr(args, "exporter_host", "127.0.0.1")),
        exporter_port=int(getattr(args, "exporter_port", 47830)),
        exporter_fallback_path=getattr(args, "exporter_fallback_path", None),
        exporter_receive_timeout_s=float(
            getattr(args, "exporter_receive_timeout_s", 1.0)
        ),
        fallback_to_balatrobot=bool(
            getattr(args, "exporter_fallback_balatrobot", True)
        ),
        log=lambda message: print(message, file=sys.stderr, flush=True),
    )
    action_barrier = getattr(live_state_source, "action_barrier", None)
    if not isinstance(action_barrier, ActionBarrierFSM):
        action_barrier = ActionBarrierFSM(
            log=lambda msg: print(msg, file=sys.stderr, flush=True)
        )
    if action_barrier._log is None:
        action_barrier._log = lambda msg: print(msg, file=sys.stderr, flush=True)
    if live_state_source.state_source == "exporter":
        print(
            f"[balatrobot] state_source=exporter host={live_state_source.exporter_host} "
            f"port={live_state_source.receiver_port or live_state_source.exporter_port} "
            f"fallback_to_balatrobot={live_state_source.fallback_to_balatrobot}"
        )

    rpc_call_failure_latched = False

    def _raw_watchdog_probe() -> tuple[bool, bool]:
        return _probe_game_reachability(
            url=str(getattr(args, "url", "")),
            exporter_host=str(getattr(args, "exporter_host", "127.0.0.1")),
            exporter_port=int(getattr(args, "exporter_port", 47830)),
            state_source=str(getattr(args, "state_source", "balatrobot")),
            live_state_source=live_state_source,
            connect_probe=_tcp_probe_host_port,
        )

    def _watchdog_probe_fn() -> tuple[bool, bool]:
        rpc_ok, exporter_ok = _raw_watchdog_probe()
        if rpc_call_failure_latched:
            rpc_ok = False
        return rpc_ok, exporter_ok

    rpc_dead_timeout_s = _resolve_rpc_dead_timeout_s(args)
    game_closed_timeout_s = float(
        getattr(args, "game_closed_watchdog_s", GAME_CLOSED_WATCHDOG_S)
    )
    health_machine = BridgeHealthMachine(
        probe_fn=_watchdog_probe_fn,
        clock_fn=lambda: time.monotonic(),
        rpc_dead_timeout_s=rpc_dead_timeout_s,
        game_closed_timeout_s=game_closed_timeout_s,
        exit_on_disconnect=exit_on_disconnect,
        probe_interval_s=GAME_CLOSED_PROBE_INTERVAL_S,
    )

    def _log_health_once(snapshot: BridgeHealthSnapshot) -> None:
        nonlocal disconnect_wait_log_key
        key = snapshot.state.value
        if disconnect_wait_log_key == key:
            return
        disconnect_wait_log_key = key
        print(health_machine.diagnostic_message(now=None), flush=True)

    def _handle_health_snapshot(snapshot: BridgeHealthSnapshot) -> None:
        nonlocal disconnect_wait_log_key
        if snapshot.state is BridgeHealthState.CONNECTED:
            disconnect_wait_log_key = None
        elif snapshot.state is BridgeHealthState.EXPORTER_DEGRADED:
            _log_health_once(snapshot)
        else:
            _log_health_once(snapshot)
            _reset_sticky_hud_decision()
            _emit_hud("DISCONNECTED")
        if snapshot.action is HealthAction.EXIT_RPC_DEAD:
            raise _RpcDeadExit(snapshot)
        if snapshot.action is HealthAction.EXIT_GAME_CLOSED:
            raise _GameClosedExit(
                "BalatroBot RPC and exporter endpoints unreachable for "
                f">={health_machine.game_closed_timeout_s:.1f}s"
            )

    def _watchdog_tick(
        *, force: bool = False, now: float | None = None
    ) -> BridgeHealthSnapshot:
        snapshot = health_machine.probe(now=now, force=force)
        _handle_health_snapshot(snapshot)
        return snapshot

    def _note_rpc_success() -> None:
        nonlocal rpc_call_failure_latched
        rpc_call_failure_latched = False

    def _observe_health(
        *,
        rpc_ok: bool,
        exporter_ok: bool,
        now: float | None = None,
    ) -> BridgeHealthSnapshot:
        if rpc_ok:
            _note_rpc_success()
        snapshot = health_machine.observe(rpc_ok, exporter_ok, now=now)
        _handle_health_snapshot(snapshot)
        return snapshot

    def _observe_rpc_call_failure() -> BridgeHealthSnapshot:
        # The RPC call itself failed, so latch RPC down until an actual RPC call
        # succeeds; a TCP-open port probe must not reset the down timers.
        nonlocal rpc_call_failure_latched
        rpc_call_failure_latched = True
        try:
            raw = _raw_watchdog_probe()
            exporter_ok = bool(raw[1])
        except Exception:  # noqa: BLE001 - probe errors mean unreachable
            exporter_ok = False
        snapshot = health_machine.observe(False, exporter_ok)
        _handle_health_snapshot(snapshot)
        return snapshot

    fake_game_over_rejected_logged = False
    live_log: Any = None
    live_anomaly: Any = None
    live_unhandled_recorded = False
    if args.log_jsonl is None and bool(getattr(args, "auto_log_rotate", True)):
        try:
            from balatro_fsd.live.anomaly_logger import (
                AsyncRunLogger,
                LiveAnomalyDetector,
            )

            live_log = AsyncRunLogger(lazy=True)
            checkpoint_name = Path(
                str(getattr(args, "checkpoint", "") or "").replace("\\", "/")
            ).name
            live_log.set_session_metadata(
                git_sha=_repo_git_sha(),
                checkpoint=checkpoint_name,
                obs_version=str(getattr(policy, "obs_version", "")),
                weights="ema" if getattr(policy, "used_ema", False) else "online",
                device=str(resolved_device),
                state_source=str(getattr(args, "state_source", "balatrobot")),
                deck=str(args.deck),
                stake=str(args.stake),
                auto_restart=bool(args.auto_restart),
            )
            live_anomaly = LiveAnomalyDetector(
                live_log,
                state_source=str(getattr(args, "state_source", "balatrobot")),
            )
            live_log.attach_detector(live_anomaly)
            _set_active_live_logger(live_log)
        except Exception as exc:
            if live_log is not None:
                try:
                    live_log.close()
                except Exception:
                    pass
            print(
                f"[balatrobot] auto live log init failed (non-fatal): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            live_log = None
            live_anomaly = None
            _clear_active_live_logger()

    def _anomaly_call(method_name: str, *args: Any, **kwargs: Any) -> Any:
        if live_anomaly is None:
            return None
        try:
            method = getattr(live_anomaly, method_name, None)
            if callable(method):
                return method(*args, **kwargs)
        except Exception as exc:
            print(
                f"[balatrobot] anomaly hook {method_name} failed (non-fatal): "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        return None

    def _observe_committed_infer_latency(
        *,
        stage: str,
        step_value: Any,
        ante_value: Any,
        round_value: Any,
        infer_ms: Any,
        infer_with_pad_ms: Any,
        dwell_pad_ms: Any,
        snapshot_value: Any,
        summary_value: Any,
        cold_start: Any = None,
        passes_for_step: Any = None,
        first_pass_ms: Any = None,
    ) -> None:
        """Emit SLOW_INFER from the same measurement written to the step record.

        Inference passes can repeat/share the same ``step`` (overlap-pending
        wait passes, step-preserving blind-select holds, refusal retries), so
        warning at the inference site can disagree with the eventual step
        record.  Defer to the committed record and pass pure compute
        ``infer_ms`` + total ``infer_with_pad_ms`` + ``dwell_pad_ms``.
        """
        _anomaly_call(
            "observe_slow_infer",
            infer_ms,
            step=step_value,
            ante=ante_value,
            round=round_value,
            infer_with_pad_ms=infer_with_pad_ms,
            dwell_pad_ms=dwell_pad_ms,
            snapshot=snapshot_value,
            summary=summary_value,
            step_stage=stage,
            infer_cold_start=cold_start,
            infer_passes_for_step=passes_for_step,
            infer_first_pass_ms=first_pass_ms,
        )

    def _resync_unprepared_blind_state() -> tuple[bool, str | None]:
        """Drop cached exporter state and refresh a fresh RPC gamestate."""
        invalidate_fn = getattr(live_state_source, "invalidate_cached_view", None)
        if callable(invalidate_fn):
            with contextlib.suppress(Exception):
                invalidate_fn()
        if client is None:
            return False, "rpc_client_unavailable"
        try:
            fresh_gamestate = client.gamestate()
            _note_rpc_success()
            _anomaly_call("observe_rpc_success")
            with contextlib.suppress(Exception):
                state_translator.translate(fresh_gamestate)
            return True, None
        except Exception as exc:  # noqa: BLE001 - resync is best-effort/bounded
            return False, f"{type(exc).__name__}: {exc}"

    def _record_blind_wait(
        wait_label: str,
        *,
        step: int,
        summary: Mapping[str, Any],
        action: Any,
        reason: str,
        source: str,
        snapshot: Mapping[str, Any],
        fsd_meta: Mapping[str, Any] | None,
        held_s: float | None = None,
        refusal_count: int | None = None,
        resync_count: int | None = None,
        error: str | None = None,
        resync_ok: bool | None = None,
        resync_error: str | None = None,
    ) -> None:
        meta = fsd_meta if isinstance(fsd_meta, Mapping) else {}
        record: dict[str, Any] = {
            "timestamp": _utc_now(),
            "step": step,
            "poll_step": poll_step,
            "state": summary,
            "action": list(action) if isinstance(action, (list, tuple)) else action,
            "wait": wait_label,
            "reason": reason,
            "phase": str(snapshot.get("phase") or ""),
            "blind_on_deck": snapshot.get("blind_on_deck"),
            "blind_select_ready": meta.get("blind_select_ready"),
            "source": source,
            "dry_run": bool(args.dry_run),
        }
        if held_s is not None:
            record["held_s"] = round(float(held_s), 3)
        if refusal_count is not None:
            record["refusal_count"] = int(refusal_count)
        if resync_count is not None:
            record["resync_count"] = int(resync_count)
        if error is not None:
            record["error"] = error
        if resync_ok is not None:
            record["resync_ok"] = bool(resync_ok)
        if resync_error is not None:
            record["resync_error"] = resync_error
        _append_jsonl(args.log_jsonl, record)

    def _end_live_log_run(
        *, clean_exit: bool = True, write_session_end: bool = True
    ) -> None:
        nonlocal live_log_run_open, log_run_deck, log_run_stake
        nonlocal log_run_seed, log_last_blind_name, log_last_blind_key
        nonlocal log_seen_progress, log_prev_is_start, log_last_phase
        if live_log is not None and live_log_run_open:
            if write_session_end:
                try:
                    live_log.write_session_end(
                        clean_exit=clean_exit, seed=log_run_seed
                    )
                except Exception as exc:
                    print(
                        f"[balatrobot] live log session_end failed (non-fatal): "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            try:
                live_log.end_run()
            except Exception as exc:
                print(
                    f"[balatrobot] live log end_run failed (non-fatal): "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        live_log_run_open = False
        log_run_deck = None
        log_run_stake = None
        log_run_seed = None
        log_last_blind_name = None
        log_last_blind_key = None
        log_seen_progress = False
        log_prev_is_start = None
        log_last_phase = None

    def _ensure_live_log_run(
        snapshot: Mapping[str, Any],
        *,
        phase_now: str,
        deck_norm: str | None,
        stake_norm: str | None,
        seed: str | None = None,
    ) -> None:
        nonlocal live_log_run_open, log_run_deck, log_run_stake
        nonlocal log_run_seed, log_last_blind_name, log_last_blind_key
        nonlocal log_seen_progress, log_prev_is_start, log_last_phase
        incoming_seed = seed if isinstance(seed, str) and len(seed) > 0 else None
        if (
            live_log is None
            or phase_now == "game_over"
            or _is_terminal_round_eval_snapshot(
                snapshot, verified_win=verified_win_latched
            )
        ):
            return
        if not deck_norm or not stake_norm:
            return
        try:
            ante_num = int(snapshot.get("ante") or 1)
        except (TypeError, ValueError):
            ante_num = 1
        try:
            round_num = int(snapshot.get("round") or 0)
        except (TypeError, ValueError):
            round_num = 0
        is_run_start = ante_num == 1 and round_num == 0

        def _open_new() -> None:
            nonlocal live_log_run_open, log_run_deck, log_run_stake
            nonlocal log_run_seed, log_last_blind_name, log_last_blind_key
            nonlocal log_seen_progress, log_prev_is_start, log_last_phase
            path = None
            try:
                path = live_log.start_run(
                    deck_norm,
                    stake_norm,
                    session_fields={"seed": incoming_seed},
                )
            except Exception as exc:
                print(
                    f"[balatrobot] live log start_run failed (non-fatal): "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            if path is None:
                live_log_run_open = False
                return
            live_log_run_open = True
            log_run_deck = deck_norm
            log_run_stake = stake_norm
            log_run_seed = incoming_seed
            log_last_blind_name = None
            log_last_blind_key = None
            log_seen_progress = (
                not is_run_start
                or phase_now not in ("", "blind_select")
            )
            log_prev_is_start = is_run_start
            log_last_phase = phase_now

        if not live_log_run_open:
            _open_new()
            return

        identity_changed = (
            deck_norm != log_run_deck or stake_norm != log_run_stake
        )
        phase_restart_into_start = (
            is_run_start
            and log_prev_is_start is True
            and log_seen_progress
            and phase_now == "blind_select"
            and log_last_phase not in (None, "blind_select")
        )
        new_run_start = (
            is_run_start
            and log_prev_is_start is False
            and log_seen_progress
        ) or phase_restart_into_start
        if (identity_changed and log_seen_progress) or new_run_start:
            _end_live_log_run(clean_exit=True)
            _open_new()
            return
        if log_run_seed is None and incoming_seed is not None:
            log_run_seed = incoming_seed
        if not is_run_start or phase_now not in ("", "blind_select"):
            log_seen_progress = True
        log_prev_is_start = is_run_start
        log_last_phase = phase_now

    def _apply_lifecycle_meta(
        meta: Mapping[str, Any] | None,
        snapshot: Mapping[str, Any] | None,
        player_view: Mapping[str, Any] | None,
    ) -> None:
        if isinstance(meta, Mapping):
            gen = meta.get("run_generation")
            if isinstance(gen, int) and not isinstance(gen, bool) and gen >= 0:
                lifecycle_state["run_generation"] = int(gen)
            kind = meta.get("run_start_kind")
            if isinstance(kind, str) and kind in ("new", "continue", "unknown"):
                lifecycle_state["run_start_kind"] = kind
            ov_open = meta.get("overlay_open")
            if isinstance(ov_open, bool):
                lifecycle_state["overlay_open"] = ov_open
            ov_kind = meta.get("overlay_kind")
            if isinstance(ov_kind, str):
                lifecycle_state["overlay_kind"] = "" if ov_kind == "none" else ov_kind
            paused_meta = meta.get("settings_paused")
            if isinstance(paused_meta, bool):
                lifecycle_state["settings_paused"] = paused_meta
            endless_meta = meta.get("endless")
            if isinstance(endless_meta, bool):
                lifecycle_state["run_endless"] = endless_meta
        if isinstance(player_view, Mapping):
            run = player_view.get("run")
            if isinstance(run, Mapping):
                challenge = run.get("challenge")
                if isinstance(challenge, str):
                    lifecycle_state["run_challenge"] = challenge
                else:
                    lifecycle_state["run_challenge"] = ""
                win_ante = run.get("win_ante")
                if isinstance(win_ante, (int, float)) and not isinstance(win_ante, bool):
                    lifecycle_state["win_ante"] = max(1, int(win_ante))
        if isinstance(snapshot, Mapping):
            deck_norm, stake_norm = run_identity_from_snapshot(snapshot)
            if deck_norm is not None:
                lifecycle_state["run_deck"] = deck_norm
            if stake_norm is not None:
                lifecycle_state["run_stake"] = stake_norm
            run_won = bool(snapshot.get("won"))
            lifecycle_state["run_won"] = run_won
            if not isinstance(meta, Mapping) or "endless" not in meta:
                try:
                    ante_now = int(snapshot.get("ante") or 1)
                except (TypeError, ValueError):
                    ante_now = 1
                lifecycle_state["run_endless"] = bool(
                    run_won and ante_now > int(lifecycle_state.get("win_ante") or 8)
                )

    def _on_new_run_boundary(
        snapshot: Mapping[str, Any],
        meta: Mapping[str, Any] | None,
        player_view: Mapping[str, Any] | None,
    ) -> None:
        nonlocal last_deck, last_stake, handled_terminal_fp, terminal_wait_logged_fp
        nonlocal run_win_logged, verified_win_latched, restart_pending
        nonlocal restart_failure_count, restart_backoff_until, last_restart_error
        nonlocal restart_start_error_count, restart_suspended_reason
        nonlocal waiting_for_run_announced, startup_transition_attempted
        nonlocal last_state_fp, round_eval_key, round_eval_since
        nonlocal last_board_fingerprint, last_ui_fingerprint, last_frame_id
        nonlocal last_reorder_state_fp, reordered_this_state
        nonlocal applied_joker_target_order
        nonlocal last_hand_reorder_state_fp, hand_reordered_this_state
        nonlocal no_blind_refusal_cooldown_until, no_blind_refusal_cooldown_fp
        nonlocal no_blind_refusal_last_log_at
        nonlocal blind_precondition_cooldown_until, blind_precondition_cooldown_fp
        nonlocal blind_precondition_last_log_at
        nonlocal overlap_pending_key, overlap_pending_polls, last_overlap_extra
        nonlocal run_active
        try:
            action_barrier.force_reset()
        except Exception:  # noqa: BLE001 - boundary reset must stay best-effort
            pass
        rejected_actions.clear()
        denied_consumable_actions.clear()
        if live_overlap_scheduler is not None:
            try:
                live_overlap_scheduler.reset()
            except Exception:  # noqa: BLE001
                pass
        overlap_payload_cache.clear()
        last_overlap_extra = {}
        state_fp_local = ""
        if isinstance(snapshot, Mapping):
            state_fp_local = _gamestate_fingerprint(dict(snapshot))
        if isinstance(meta, Mapping):
            last_board_fingerprint = str(
                meta.get("board_fingerprint")
                or meta.get("state_fingerprint")
                or state_fp_local
            )
            last_ui_fingerprint = str(meta.get("ui_fingerprint") or "")
            try:
                last_frame_id = int(meta.get("frame_id") or 0)
            except (TypeError, ValueError):
                last_frame_id = 0
        else:
            last_board_fingerprint = state_fp_local
            last_ui_fingerprint = ""
            last_frame_id = 0
        last_state_fp = None
        last_reorder_state_fp = None
        reordered_this_state = False
        applied_joker_target_order = None
        last_hand_reorder_state_fp = None
        hand_reordered_this_state = False
        round_eval_key = None
        round_eval_since = None
        cash_out_sent_keys.clear()
        handled_terminal_fp = None
        terminal_wait_logged_fp = None
        run_win_logged = False
        verified_win_latched = False
        restart_pending = False
        restart_failure_count = 0
        restart_backoff_until = 0.0
        last_restart_error = None
        restart_start_error_count = 0
        restart_suspended_reason = None
        waiting_for_run_announced = False
        startup_transition_attempted = True
        no_blind_refusal_cooldown_until = 0.0
        no_blind_refusal_cooldown_fp = None
        no_blind_refusal_last_log_at = 0.0
        blind_precondition_cooldown_until = 0.0
        blind_precondition_cooldown_fp = None
        blind_precondition_last_log_at = 0.0
        overlap_pending_key = None
        overlap_pending_polls = 0
        run_active = True
        _reset_sticky_hud_decision()
        if live_log_run_open:
            _end_live_log_run(clean_exit=True, write_session_end=True)
        deck_norm, stake_norm = run_identity_from_snapshot(
            dict(snapshot) if isinstance(snapshot, Mapping) else None
        )
        if deck_norm is not None and stake_norm is not None:
            if deck_norm != last_deck or stake_norm != last_stake:
                print(
                    f"[balatrobot] new run identity synced: "
                    f"deck={deck_norm} stake={stake_norm}",
                    flush=True,
                )
            last_deck, last_stake = deck_norm, stake_norm
        lifecycle_state["manual_menu"] = False
        lifecycle_state["overlay_open"] = False
        lifecycle_state["overlay_kind"] = ""
        lifecycle_state["settings_paused"] = False
        lifecycle_state["menu_reason"] = ""
        lifecycle_state["wait_reason"] = ""
        lifecycle_state["new_run"] = True
        lifecycle_state["lifecycle"] = "new_run"
        lifecycle_state["run_won"] = False
        lifecycle_state["run_endless"] = False
        _apply_lifecycle_meta(meta, snapshot, player_view)

    def _process_run_identity(
        snapshot: Mapping[str, Any],
        meta: Mapping[str, Any] | None,
        player_view: Mapping[str, Any] | None,
    ) -> str:
        phase_now = str(snapshot.get("phase") or "")
        if phase_now not in _ACTIVE_SNAPSHOT_PHASES:
            return "inactive"
        _apply_lifecycle_meta(meta, snapshot, player_view)
        lifecycle_state["seen_run_in_session"] = True
        ident = lifecycle_state["identity"]
        raw_ante = snapshot.get("ante")
        raw_round = snapshot.get("round")
        cur_ante = (
            int(raw_ante)
            if isinstance(raw_ante, (int, float)) and not isinstance(raw_ante, bool)
            else None
        )
        cur_round = (
            int(raw_round)
            if isinstance(raw_round, (int, float)) and not isinstance(raw_round, bool)
            else None
        )
        has_meta = isinstance(meta, Mapping) and any(
            key in meta
            for key in (
                "run_generation",
                "run_start_kind",
                "run_digest",
                "run_public_id",
            )
        )
        if not has_meta:
            if lifecycle_state["manual_menu"]:
                lifecycle_state["manual_menu"] = False
                lifecycle_state["menu_reason"] = ""
            lifecycle_state["wait_reason"] = ""
            lifecycle_state["overlay_open"] = False
            lifecycle_state["settings_paused"] = False
            lifecycle_state["lifecycle"] = "run"
            if cur_ante is not None:
                ident["last_ante"] = cur_ante
            if cur_round is not None:
                ident["last_round"] = cur_round
            ident["last_phase"] = phase_now
            return "legacy"
        assert isinstance(meta, Mapping)
        raw_gen = meta.get("run_generation")
        gen = (
            int(raw_gen)
            if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) and raw_gen >= 0
            else None
        )
        raw_kind = meta.get("run_start_kind")
        kind = (
            raw_kind
            if isinstance(raw_kind, str)
            and raw_kind in ("new", "continue", "unknown")
            else "unknown"
        )
        raw_digest = meta.get("run_digest")
        digest = raw_digest if isinstance(raw_digest, str) and raw_digest else None
        raw_public = meta.get("run_public_id")
        public_id = raw_public if isinstance(raw_public, str) and raw_public else None
        prev_gen = ident.get("generation")
        prev_digest = ident.get("digest")
        prev_public = ident.get("public_id")
        prev_ante = ident.get("last_ante")
        prev_round = ident.get("last_round")
        phase_regressed = False
        if (
            cur_ante is not None
            and isinstance(prev_ante, int)
            and cur_ante <= prev_ante
        ):
            if cur_ante < prev_ante:
                phase_regressed = True
            elif (
                cur_round is not None
                and isinstance(prev_round, int)
                and cur_round < prev_round
            ):
                phase_regressed = True
        outcome = "preserve"
        if not ident.get("initialized"):
            ident.update(
                generation=gen,
                start_kind=kind,
                digest=digest,
                public_id=public_id,
                initialized=True,
            )
            outcome = "baseline"
        elif (
            gen is None
            or (isinstance(prev_gen, int) and gen < prev_gen)
            or (gen == 0 and isinstance(prev_gen, int) and prev_gen > 0)
        ):
            # Exporter reload / generation regression: adopt baseline, never reset.
            ident.update(
                generation=gen,
                start_kind=kind,
                digest=digest,
                public_id=public_id,
                initialized=True,
            )
            outcome = "reload"
        else:
            is_new = False
            if digest is not None and prev_digest is not None and digest != prev_digest:
                is_new = True
            elif public_id is not None and prev_public is not None and public_id != prev_public:
                is_new = True
            elif kind == "new" and isinstance(prev_gen, int) and gen != prev_gen:
                is_new = True
            elif (
                digest is None
                and prev_digest is None
                and kind != "continue"
                and phase_regressed
                and (
                    public_id is None
                    or prev_public is None
                    or public_id == prev_public
                )
            ):
                # Digest-less legacy/mock fallback: a generation bump alone is
                # not a new run (e.g. a replaced mock G.GAME table). Require a
                # public identity change (above) or an ante/round regression.
                is_new = True
            if is_new:
                _on_new_run_boundary(snapshot, meta, player_view)
                ident.update(
                    generation=gen,
                    start_kind=kind,
                    digest=digest,
                    public_id=public_id,
                    initialized=True,
                )
                outcome = "new"
            else:
                ident.update(
                    generation=gen if gen is not None else prev_gen,
                    start_kind=kind,
                    digest=digest if digest is not None else prev_digest,
                    public_id=public_id if public_id is not None else prev_public,
                    initialized=True,
                )
                if lifecycle_state["manual_menu"]:
                    lifecycle_state["manual_menu"] = False
                    lifecycle_state["menu_reason"] = ""
                lifecycle_state["wait_reason"] = ""
                if lifecycle_state["lifecycle"] in ("menu", "waiting"):
                    lifecycle_state["lifecycle"] = "run"
                outcome = "preserve"
        if cur_ante is not None:
            ident["last_ante"] = cur_ante
        if cur_round is not None:
            ident["last_round"] = cur_round
        ident["last_phase"] = phase_now
        lifecycle_state["run_generation"] = int(ident.get("generation") or 0)
        lifecycle_state["run_start_kind"] = str(ident.get("start_kind") or "unknown")
        return outcome

    def _live_log_step_fields(
        *,
        step: int,
        snapshot: Mapping[str, Any] | None,
        summary: Mapping[str, Any] | None,
        p_win: Any,
        action: Any,
        est_score: Any,
        pimc_ms: Any,
        pimc_status: Any,
        infer_ms: Any = None,
        infer_with_pad_ms: Any = None,
        infer_cold_start: Any = None,
        infer_passes_for_step: Any = None,
        infer_first_pass_ms: Any = None,
        infer_first_pass_with_pad_ms: Any = None,
        gamestate_rpc_ms: Any = None,
        action_rpc_ms: Any = None,
        step_total_ms: Any = None,
        extra_fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        snap = snapshot or {}
        summ = summary or {}
        rec: dict[str, Any] = {
            "step": step,
            "state_source": str(
                getattr(live_state_source, "state_source", "balatrobot")
            ),
            "phase": summ.get("phase"),
            "ante": summ.get("ante"),
            "round": summ.get("round"),
            "stake": snap.get("stake", last_stake),
            "dollars": summ.get("dollars"),
            "p_win": p_win,
            "action": action,
            "est_score": est_score,
            "pimc_ms": round(_safe_nonneg_ms(pimc_ms), 3)
            if live_pimc_enabled
            else 0.0,
            "pimc_status": str(pimc_status) if live_pimc_enabled else "-",
            "pacing_mode": last_pacing_mode,
            "anim_overlap_ms": round(_safe_nonneg_ms(last_anim_overlap_ms), 3),
            "dwell_pad_ms": round(_safe_nonneg_ms(last_dwell_pad_ms), 3),
            "overlap_pimc_status": last_overlap_pimc_status,
            "infer_ms": _rounded_ms_or_none(infer_ms),
            "infer_with_pad_ms": _rounded_ms_or_none(infer_with_pad_ms),
            "infer_cold_start": (
                bool(infer_cold_start) if infer_cold_start is not None else None
            ),
            "infer_passes_for_step": (
                int(infer_passes_for_step)
                if infer_passes_for_step is not None
                else None
            ),
            "infer_first_pass_ms": _rounded_ms_or_none(infer_first_pass_ms),
            "infer_first_pass_with_pad_ms": _rounded_ms_or_none(
                infer_first_pass_with_pad_ms
            ),
            "gamestate_rpc_ms": _rounded_ms_or_none(gamestate_rpc_ms),
            "action_rpc_ms": _rounded_ms_or_none(action_rpc_ms),
            "step_total_ms": _rounded_ms_or_none(step_total_ms),
            "held_jokers": snap.get("jokers"),
            "hands_left": summ.get("hands_left"),
            "discards_left": summ.get("discards_left"),
            "chips": snap.get("chips"),
            "blind_chips": snap.get("blind_chips"),
        }
        for key, value in last_overlap_extra.items():
            if key in rec:
                continue
            if value is None or isinstance(value, (bool, int, float, str)):
                rec[key] = value
        rec.update(_live_physics_record_fields(policy))
        if isinstance(extra_fields, Mapping):
            rec.update(extra_fields)
        return rec

    if hud_state_path is not None or _get_duplex_receiver() is not None:
        hud_heartbeat_thread = threading.Thread(
            target=_hud_heartbeat_loop,
            name="fsd-hud-heartbeat",
            daemon=True,
        )
        hud_heartbeat_thread.start()
        hud_wake_event.set()
    _emit_hud(
        _wait_status()
        if repeat_last_run
        else ("PAUSED" if paused else "RUNNING")
    )
    state_sample: Any = None
    overlap_pending_key: str | None = None
    overlap_pending_since = 0.0
    overlap_pending_polls = 0
    timed_out_mutation: dict[str, Any] | None = None
    # state_fp -> metadata for unresolved mutating `pack` timeouts; blocks
    # replaying any pack mutation while the public state is unchanged.
    pack_timeout_uncertain: dict[str, dict[str, Any]] = {}
    pack_timeout_reconcile_exhausted = False
    transition_wait_key: tuple[Any, ...] | None = None
    transition_wait_backoff_s = 0.0
    transition_wait_last_log_at = 0.0
    transition_wait_last_logged_backoff: float | None = None

    def _next_transition_backoff(
        key: tuple[Any, ...], *, now_mono: float
    ) -> tuple[float, bool]:
        nonlocal transition_wait_key, transition_wait_backoff_s
        nonlocal transition_wait_last_log_at, transition_wait_last_logged_backoff
        if key != transition_wait_key:
            transition_wait_key = key
            transition_wait_backoff_s = 0.0
            transition_wait_last_log_at = 0.0
            transition_wait_last_logged_backoff = None
        if transition_wait_backoff_s <= 0.0:
            transition_wait_backoff_s = WAIT_TRANSITION_BACKOFF_BASE_S
        else:
            transition_wait_backoff_s = min(
                WAIT_TRANSITION_BACKOFF_MAX_S,
                transition_wait_backoff_s * 2.0,
            )
        backoff = transition_wait_backoff_s
        should_log = (
            transition_wait_last_log_at <= 0.0
            or (now_mono - transition_wait_last_log_at)
            >= WAIT_TRANSITION_LOG_INTERVAL_S
            or transition_wait_last_logged_backoff != backoff
        )
        if should_log:
            transition_wait_last_log_at = now_mono
            transition_wait_last_logged_backoff = backoff
        return backoff, should_log

    try:
        while args.max_steps == 0 or loop_budget_step < args.max_steps:
            _sync_hud_control()
            _watchdog_tick()
            while paused:
                action_barrier.set_external_pause_hold(True)
                now_loop = time.monotonic()
                _heartbeat_tick(now_loop)
                _emit_hud("PAUSED")
                time.sleep(0.2)
                _sync_hud_control()
            action_barrier.set_external_pause_hold(False)
            now_loop = time.monotonic()
            _refresh_lock(now_loop)

            loop_budget_step += 1
            poll_step += 1
            t_step0 = time.perf_counter()
            state_sample = None
            t_gs0 = time.perf_counter()
            pre_snapshot: dict[str, Any] | None = None
            pre_mask: dict[str, Any] | None = None
            step_recv_timing: dict[str, Any] = {}
            try:
                _pace_auto_state_poll()
                state_sample = live_state_source.fetch()
                _rt_after_fetch = getattr(live_state_source, "last_recv_timing", None)
                if isinstance(_rt_after_fetch, Mapping):
                    step_recv_timing = dict(_rt_after_fetch)
                gamestate = state_sample.gamestate
                pre_snapshot = state_sample.snapshot
                pre_mask = state_sample.mask
                if not bool(getattr(state_sample, "cached_replay", False)):
                    sample_source = str(
                        getattr(state_sample, "source", STATE_SOURCE_BALATROBOT)
                    )
                    if sample_source == STATE_SOURCE_BALATROBOT:
                        rpc_call_failure_latched = False
                        _observe_health(
                            rpc_ok=True, exporter_ok=health_machine.exporter_ok
                        )
                    else:
                        _observe_health(
                            rpc_ok=health_machine.rpc_ok, exporter_ok=True
                        )
                elif _exporter_receiver_has_live_client(live_state_source):
                    _observe_health(
                        rpc_ok=health_machine.rpc_ok, exporter_ok=True
                    )
                _anomaly_call("observe_rpc_success")
            except LiveStateUnavailableError as exc:
                print(f"[balatrobot] state source unavailable: {exc}", file=sys.stderr)
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "error": f"state_source: {exc}",
                    },
                )
                obs = _watchdog_tick(force=True)
                has_exporter_feed = (
                    (
                        getattr(live_state_source, "receiver", None)
                        if hasattr(live_state_source, "receiver")
                        else getattr(live_state_source, "_receiver", None)
                    )
                    is not None
                    or getattr(live_state_source, "_latest_player_view", None)
                    is not None
                )
                if obs.state is BridgeHealthState.EXPORTER_DEGRADED:
                    time.sleep(
                        max(0.05, min(_auto_wait_s(IDLE_BACKOFF_MIN_S), 0.5))
                    )
                    continue
                if has_exporter_feed and obs.state in (
                    BridgeHealthState.RPC_DEAD_GAME_ALIVE,
                    BridgeHealthState.GAME_CLOSED,
                ):
                    time.sleep(
                        max(0.05, min(_auto_wait_s(IDLE_BACKOFF_MIN_S), 0.5))
                    )
                    continue
                exit_code = 1
                break
            except (
                BalatroBotRPCError,
                BalatroBotTransportError,
                BalatroBotProtocolError,
                ActionDispatcherError,
            ) as exc:
                print(f"[balatrobot] gamestate failed: {exc}", file=sys.stderr)
                _anomaly_call(
                    "observe_transport_error",
                    exc,
                    error_class=classify_rpc_error(exc),
                    step=step,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                _observe_rpc_call_failure()
                retry_s = max(0.05, min(_auto_wait_s(IDLE_BACKOFF_MIN_S), 0.5))
                if retry_s > 0:
                    time.sleep(retry_s)
                continue
            fallback_phase_for_fake = (
                last_phase if last_phase in _ACTIVE_SNAPSHOT_PHASES else "selecting_hand"
            )
            repaired_gamestate, repaired_snapshot, repaired_mask, was_fake = (
                _repair_fake_exporter_game_over(
                    state_sample=state_sample,
                    gamestate=gamestate,
                    snapshot=pre_snapshot,
                    mask=pre_mask,
                    fallback_phase=fallback_phase_for_fake,
                )
            )
            if was_fake:
                if not fake_game_over_rejected_logged:
                    fake_game_over_rejected_logged = True
                    hands_left_dbg = (
                        pre_snapshot.get("hands_left")
                        if isinstance(pre_snapshot, Mapping)
                        else "unknown"
                    )
                    print(
                        "[balatrobot] rejected non-terminal exporter "
                        "game_over snapshot "
                        f"(hands_left={hands_left_dbg}); "
                        f"treating as active phase {fallback_phase_for_fake}.",
                        flush=True,
                    )
                if repaired_gamestate is not None:
                    gamestate = repaired_gamestate
                pre_snapshot = repaired_snapshot
                pre_mask = repaired_mask
            gamestate_rpc_ms = (time.perf_counter() - t_gs0) * 1000.0
            raw_state = raw_gamestate_state(gamestate)
            non_run_states = ("MENU", "UNKNOWN", "SPLASH")
            if raw_state in non_run_states:
                _sync_hud_control()
                in_cooldown = transition_state.in_post_start_cooldown()
                now = time.monotonic()
                wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                if in_cooldown:
                    rem_cd = transition_state.post_start_cooldown_remaining_s()
                    wait_s = max(
                        wait_s,
                        min(0.2, max(IDLE_BACKOFF_MIN_S, rem_cd)),
                    )
                if (
                    restart_pending
                    and auto_restart
                    and not paused
                    and now < restart_backoff_until
                ):
                    wait_s = max(wait_s, max(0.0, restart_backoff_until - now))
                if not auto_restart:
                    wait_label = "waiting_for_run"
                    if not paused and not waiting_for_run_announced:
                        waiting_for_run_announced = True
                        print(
                            f"[balatrobot] {WAITING_FOR_RUN_STATE} state={raw_state} "
                            "auto_restart=false (manual deck/stake selection; "
                            "no start/menu RPC sent)",
                            flush=True,
                        )
                elif (
                    raw_state == "MENU"
                    and repeat_last_run
                    and not (last_deck and last_stake)
                ):
                    wait_label = "waiting_for_last_run_identity"
                elif restart_suspended_reason is not None:
                    wait_label = (
                        f"auto_restart_suspended_{restart_suspended_reason}"
                    )
                elif (
                    raw_state == "MENU"
                    and repeat_last_run
                    and restart_pending
                ):
                    wait_label = "restart_pending_backoff"
                else:
                    wait_label = f"raw_state_{raw_state.lower()}"
                if (
                    raw_state == "MENU"
                    and lifecycle_state.get("seen_run_in_session")
                    and not transition_state.transition_in_progress
                    and handled_terminal_fp is None
                    and not restart_pending
                ):
                    # Manual return to the main menu: never send menu()/start(),
                    # even with --auto-restart ON. Preserve log/last identity
                    # until the user starts a new run or continues this one.
                    lifecycle_state["manual_menu"] = True
                    lifecycle_state["menu_reason"] = "manual"
                    lifecycle_state["wait_reason"] = "manual_menu_wait"
                    last_phase = "menu"
                    lifecycle_state["lifecycle"] = "menu"
                    lifecycle_state["overlay_open"] = False
                    lifecycle_state["overlay_kind"] = ""
                    lifecycle_state["settings_paused"] = False
                    restart_pending = False
                    restart_backoff_until = 0.0
                    restart_failure_count = 0
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    now_manual = time.monotonic()
                    if (
                        manual_menu_last_log_at <= 0.0
                        or (now_manual - manual_menu_last_log_at) >= 1.0
                    ):
                        manual_menu_last_log_at = now_manual
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": {"phase": raw_state.lower()},
                                "action": None,
                                "wait": "manual_menu_wait",
                                "run_state": WAITING_FOR_RUN_STATE,
                                "raw_state": raw_state,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "auto_restart": auto_restart,
                                "paused": paused,
                                "run_generation": int(
                                    lifecycle_state.get("run_generation") or 0
                                ),
                                "overlay_kind": "",
                                "menu_reason": "manual",
                                "dry_run": bool(args.dry_run),
                            },
                        )
                    if args.dry_run:
                        break
                    _sleep_with_heartbeat(wait_s)
                    continue
                if raw_state == "MENU":
                    last_phase = "menu"
                    if (
                        handled_terminal_fp is not None
                        or restart_pending
                        or transition_state.transition_in_progress
                    ):
                        lifecycle_state["menu_reason"] = "game_over"
                    else:
                        lifecycle_state["menu_reason"] = "startup"
                    lifecycle_state["lifecycle"] = "menu"
                    lifecycle_state["overlay_open"] = False
                    lifecycle_state["overlay_kind"] = ""
                    lifecycle_state["settings_paused"] = False
                    lifecycle_state["wait_reason"] = (
                        "waiting_for_run"
                        if not auto_restart or wait_label in (
                            "waiting_for_run",
                            "waiting_for_last_run_identity",
                            "restart_pending_backoff",
                        )
                        else ""
                    )
                else:
                    lifecycle_state["lifecycle"] = "waiting"
                    lifecycle_state["menu_reason"] = ""
                    lifecycle_state["wait_reason"] = "waiting_for_run"
                can_transition = (
                    raw_state == "MENU"
                    and auto_restart
                    and restart_suspended_reason is None
                    and not paused
                    and not args.dry_run
                    and not in_cooldown
                    and not transition_state.transition_in_progress
                    and now >= restart_backoff_until
                )
                if repeat_last_run:
                    if can_transition and restart_pending and last_deck and last_stake:
                        restart_status = _attempt_restart_transition(
                            last_deck,
                            last_stake,
                            reason="menu",
                            step=step,
                            raw_state=raw_state,
                        )
                        if restart_status == "restarted":
                            _emit_hud("RUNNING")
                            if args.mode == "auto":
                                time.sleep(AUTO_MIN_POLL_INTERVAL_S)
                            continue
                        if restart_status == "cancelled_manual":
                            handled_terminal_fp = None
                            terminal_wait_logged_fp = None
                            last_state_fp = None
                            _emit_hud(_wait_status())
                            _sleep_with_heartbeat(wait_s)
                            continue
                        if restart_status == "cancelled_control":
                            _emit_hud(_wait_status())
                            if paused:
                                continue
                            _sleep_with_heartbeat(wait_s)
                            continue
                        _emit_hud(_wait_status())
                        backoff_rem = max(
                            0.0, restart_backoff_until - time.monotonic()
                        )
                        _sleep_with_heartbeat(max(wait_s, backoff_rem))
                        continue
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": {"phase": raw_state.lower()},
                            "action": None,
                            "wait": wait_label,
                            "run_state": (
                                WAITING_FOR_RUN_STATE
                                if not auto_restart
                                else "AUTO_RESTART"
                            ),
                            "last_deck": last_deck,
                            "last_stake": last_stake,
                            "repeat_last_run": repeat_last_run,
                            "restart_pending": bool(restart_pending),
                            "restart_suspended_reason": restart_suspended_reason,
                            "auto_restart": auto_restart,
                            "paused": paused,
                            "transition_in_progress": bool(
                                transition_state.transition_in_progress
                            ),
                            "post_start_cooldown": bool(in_cooldown),
                            "dry_run": bool(args.dry_run),
                        },
                    )
                    _emit_hud(_wait_status())
                    if args.dry_run:
                        break
                    _sleep_with_heartbeat(wait_s)
                    continue

                if (
                    raw_state == "MENU"
                    and not run_active
                    and (restart_pending or not startup_transition_attempted)
                    and auto_restart
                    and restart_suspended_reason is None
                    and not paused
                    and not args.dry_run
                    and not in_cooldown
                    and not transition_state.transition_in_progress
                    and now >= restart_backoff_until
                ):
                    restart_pending = True
                    restart_status = _attempt_restart_transition(
                        cli_deck or last_deck,
                        cli_stake or last_stake,
                        reason="startup",
                        step=step,
                        raw_state=raw_state,
                    )
                    print(
                        f"[balatrobot] startup MENU transition "
                        f"started={restart_status == 'restarted'} "
                        f"(stable_polls={int(getattr(args, 'menu_stable_polls', 2))}, "
                        f"cooldown_s={float(getattr(args, 'menu_cooldown_s', 0.5)):.2f}).",
                        flush=True,
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": {"phase": raw_state.lower()},
                            "action": None,
                            "startup_transition": "menu_start",
                            "transition_started": restart_status == "restarted",
                            "transition_in_progress": bool(
                                transition_state.transition_in_progress
                            ),
                            "post_start_cooldown": bool(
                                transition_state.in_post_start_cooldown()
                            ),
                            "dry_run": bool(args.dry_run),
                        },
                    )
                    if restart_status in (
                        "failed",
                        "backoff",
                        "blocked",
                        "waiting_identity",
                    ):
                        _emit_hud(_wait_status())
                        backoff_rem = max(
                            0.0, restart_backoff_until - time.monotonic()
                        )
                        _sleep_with_heartbeat(max(wait_s, backoff_rem))
                    elif restart_status == "cancelled_manual":
                        handled_terminal_fp = None
                        terminal_wait_logged_fp = None
                        last_state_fp = None
                        _emit_hud(_wait_status())
                        _sleep_with_heartbeat(wait_s)
                    elif restart_status == "cancelled_control":
                        _emit_hud(_wait_status())
                        if not paused:
                            _sleep_with_heartbeat(wait_s)
                    continue
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": {"phase": raw_state.lower()},
                        "action": None,
                        "wait": wait_label,
                        "run_state": (
                            WAITING_FOR_RUN_STATE
                            if not auto_restart
                            else "AUTO_RESTART"
                        ),
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        "restart_pending": bool(restart_pending),
                        "restart_suspended_reason": restart_suspended_reason,
                        "auto_restart": auto_restart,
                        "paused": paused,
                        "transition_in_progress": bool(
                            transition_state.transition_in_progress
                        ),
                        "post_start_cooldown": bool(in_cooldown),
                        "dry_run": bool(args.dry_run),
                    },
                )
                _emit_hud(_wait_status())
                if args.dry_run:
                    break
                _sleep_with_heartbeat(wait_s)
                continue
            try:
                if pre_snapshot is not None and pre_mask is not None:
                    snapshot, mask = pre_snapshot, pre_mask
                else:
                    snapshot, mask = state_translator.translate(gamestate)
            except StateTranslationError as exc:
                print(
                    f"[balatrobot] unsupported gamestate phase/state (fail-safe wait): "
                    f"raw_state={raw_state or 'UNKNOWN'}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": {"phase": raw_state.lower() if raw_state else "unknown"},
                        "action": None,
                        "wait": "unsupported_gamestate_phase",
                        "raw_state": raw_state,
                        "error": f"state_translation: {type(exc).__name__}: {exc}",
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                time.sleep(min(wait_s, 1.0))
                continue
            except Exception as exc:
                print(
                    f"[balatrobot] state translation failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "error": f"state_translation: {type(exc).__name__}: {exc}",
                    },
                )
                exit_code = 1
                break

            if (
                str(getattr(args, "state_source", "balatrobot"))
                == STATE_SOURCE_EXPORTER
                and str(snapshot.get("phase") or "") == "game_over"
                and (
                    exporter_game_over_is_nonterminal(
                        getattr(state_sample, "player_view", None), snapshot
                    )
                    or int(snapshot.get("hands_left") or 0) > 0
                )
            ):
                fallback_phase = (
                    last_phase
                    if last_phase in _ACTIVE_SNAPSHOT_PHASES
                    else "selecting_hand"
                )
                repaired_gamestate, repaired_snapshot, repaired_mask, _was_fake = (
                    _repair_fake_exporter_game_over(
                        state_sample=state_sample,
                        gamestate=gamestate,
                        snapshot=snapshot,
                        mask=mask,
                        fallback_phase=fallback_phase,
                    )
                )
                if repaired_snapshot is not None:
                    snapshot = repaired_snapshot
                if repaired_mask is not None:
                    mask = repaired_mask
                if repaired_gamestate is not None:
                    gamestate = repaired_gamestate
                    raw_state = raw_gamestate_state(gamestate)
            state_fsd_meta: dict[str, Any] | None = None
            if state_sample is not None:
                sample_meta = getattr(state_sample, "fsd_meta", None)
                if isinstance(sample_meta, Mapping):
                    state_fsd_meta = dict(sample_meta)
                else:
                    sample_view_for_meta = getattr(state_sample, "player_view", None)
                    if isinstance(sample_view_for_meta, Mapping):
                        extracted_meta = extract_fsd_meta(sample_view_for_meta)
                        if extracted_meta is not None:
                            state_fsd_meta = extracted_meta
            _process_run_identity(
                snapshot,
                state_fsd_meta,
                (
                    getattr(state_sample, "player_view", None)
                    if state_sample is not None
                    else None
                ),
            )
            _observe_run_identity_and_cancel(snapshot, step=step, raw_state=raw_state)
            log_deck_norm, log_stake_norm = run_identity_from_snapshot(snapshot)
            incoming_run_seed = _extract_valid_seed(state_fsd_meta)
            _ensure_live_log_run(
                snapshot,
                phase_now=str(snapshot.get("phase") or ""),
                deck_norm=log_deck_norm,
                stake_norm=log_stake_norm,
                seed=incoming_run_seed,
            )
            if log_run_seed is None and incoming_run_seed is not None:
                log_run_seed = incoming_run_seed
            _cur_blind_name, _cur_blind_key = _extract_blind_info(snapshot)
            if _cur_blind_name is not None:
                log_last_blind_name = _cur_blind_name
            if _cur_blind_key is not None:
                log_last_blind_key = _cur_blind_key

            if snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(snapshot):
                pack_wait_s = float(args.pack_wait_s)
                pack_poll_s = float(args.pack_poll_s)
                wait_t0 = time.monotonic()
                deadline = wait_t0 + max(0.0, pack_wait_s)
                polls = 0
                pack_wait_error: str | None = None
                print(
                    f"[balatrobot] pack_opening has 0 pack cards (step={step}); "
                    f"waiting up to {pack_wait_s:.1f}s for cards to materialize "
                    "(no action RPC will be sent).",
                    flush=True,
                )
                while snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(
                    snapshot
                ):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if args.mode == "auto":
                        time.sleep(
                            min(
                                max(pack_poll_s, AUTO_MIN_POLL_INTERVAL_S),
                                remaining,
                            )
                        )
                    else:
                        time.sleep(min(pack_poll_s, remaining))
                    pack_pre_snapshot: dict[str, Any] | None = None
                    pack_pre_mask: dict[str, Any] | None = None
                    try:
                        _pace_auto_state_poll()
                        pack_sample = live_state_source.fetch()
                        _rt_after_pack = getattr(
                            live_state_source, "last_recv_timing", None
                        )
                        if isinstance(_rt_after_pack, Mapping):
                            step_recv_timing = dict(_rt_after_pack)
                        state_sample = pack_sample
                        gamestate = pack_sample.gamestate
                        pack_pre_snapshot = pack_sample.snapshot
                        pack_pre_mask = pack_sample.mask
                        if (
                            str(
                                getattr(
                                    pack_sample,
                                    "source",
                                    STATE_SOURCE_BALATROBOT,
                                )
                            )
                            == STATE_SOURCE_BALATROBOT
                            and not bool(
                                getattr(pack_sample, "cached_replay", False)
                            )
                        ):
                            _note_rpc_success()
                        _anomaly_call("observe_rpc_success")
                    except LiveStateUnavailableError as exc:
                        pack_wait_error = f"state_source: {exc}"
                        print(
                            f"[balatrobot] pack-wait state source failed: {pack_wait_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    except (
                        BalatroBotRPCError,
                        BalatroBotTransportError,
                        BalatroBotProtocolError,
                        ActionDispatcherError,
                    ) as exc:
                        pack_wait_error = f"{type(exc).__name__}: {exc}"
                        _anomaly_call(
                            "observe_transport_error",
                            exc,
                            error_class=classify_rpc_error(exc),
                            step=step,
                        )
                        print(
                            f"[balatrobot] pack-wait gamestate failed: {pack_wait_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    try:
                        if pack_pre_snapshot is not None and pack_pre_mask is not None:
                            snapshot, mask = pack_pre_snapshot, pack_pre_mask
                        else:
                            snapshot, mask = state_translator.translate(gamestate)
                    except Exception as exc:
                        pack_wait_error = f"state_translation: {type(exc).__name__}: {exc}"
                        print(
                            f"[balatrobot] pack-wait state translation failed: {pack_wait_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    polls += 1
                waited_s = max(0.0, time.monotonic() - wait_t0)
                if snapshot.get("phase") == "pack_opening" and not snapshot_has_pack_cards(
                    snapshot
                ):
                    print(
                        f"[balatrobot] warning: pack_opening still has 0 pack cards after "
                        f"{waited_s:.1f}s (step={step}, polls={polls}, "
                        f"error={pack_wait_error or 'none'}); refusing to send pack actions.",
                        file=sys.stderr,
                        flush=True,
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": _state_summary(snapshot),
                            "action": None,
                            "wait": "pack_cards_empty",
                            "pack_cards": 0,
                            "wait_s": round(waited_s, 3),
                            "polls": polls,
                            "error": pack_wait_error,
                            "dry_run": bool(args.dry_run),
                        },
                    )
                    if args.dry_run:
                        break
                    if args.mode == "auto":
                        base_s = (
                            pack_poll_s
                            if _is_turbo_pacing()
                            else (
                                args.delay_ms / 1000.0
                                if args.delay_ms > 0
                                else pack_poll_s
                            )
                        )
                        if _is_turbo_pacing():
                            if base_s > 0.0:
                                time.sleep(min(base_s, 1.0))
                        else:
                            time.sleep(min(_auto_poll_interval(base_s), 1.0))
                    elif pack_poll_s > 0:
                        time.sleep(min(pack_poll_s, 1.0))
                    continue
                if snapshot.get("phase") == "pack_opening":
                    print(
                        f"[balatrobot] pack cards materialized after {waited_s:.2f}s "
                        f"(step={step}, polls={polls}, "
                        f"cards={len(snapshot_pack_cards(snapshot))}).",
                        flush=True,
                    )
                else:
                    print(
                        f"[balatrobot] pack wait ended after {waited_s:.2f}s: "
                        f"phase={snapshot.get('phase')} (step={step}, polls={polls}).",
                        flush=True,
                    )

            summary = _state_summary(snapshot)
            last_phase = str(summary.get("phase") or "-")
            last_ante = int(summary.get("ante") or 1)
            last_round = int(summary.get("round") or 0)
            hands_left_raw = summary.get("hands_left")
            if isinstance(hands_left_raw, (int, float)) and not isinstance(
                hands_left_raw, bool
            ):
                last_hands_left = int(hands_left_raw)
            else:
                last_hands_left = None
            last_hand_signature = _hand_signature_from_snapshot(snapshot)
            last_state_key = _gamestate_fingerprint(snapshot)
            _snap_scores = compute_hud_score_fields(snapshot, last_est_score)
            last_chips = _snap_scores["chips"]
            last_blind_chips = _snap_scores["blind_chips"]
            _anomaly_call(
                "observe_public_state",
                snapshot=snapshot,
                summary=summary,
                step=step,
                ante=last_ante,
                round=last_round,
            )
            if state_sample is not None and bool(
                getattr(state_sample, "fallback_used", False)
            ):
                _anomaly_call(
                    "observe_exporter_fallback",
                    getattr(state_sample, "fallback_reason", None),
                    snapshot=snapshot,
                    summary=summary,
                    step=step,
                    ante=last_ante,
                    round=last_round,
                    state_source=str(getattr(args, "state_source", "balatrobot")),
                )
            _anomaly_call(
                "observe_followup_state",
                snapshot=snapshot,
                summary=summary,
                step=step,
                ante=last_ante,
                round=last_round,
            )
            phase_now = str(snapshot.get("phase") or "")
            snapshot_won = bool(snapshot.get("won"))
            is_terminal_round_eval = _is_terminal_round_eval_snapshot(
                snapshot, verified_win=verified_win_latched
            )
            if phase_now != "game_over":
                if not run_active and not is_terminal_round_eval:
                    run_win_logged = False
                    verified_win_latched = False
                if snapshot_won or last_ante >= 9:
                    verified_win_latched = True
            elif snapshot_won and last_ante >= 9:
                verified_win_latched = True
            terminal_outcome = terminal_outcome_for_gamestate(
                gamestate, snapshot, verified_win=verified_win_latched
            )
            # Ante-8 boss win arrives as ROUND_EVAL with public won=true. Treat it
            # as a terminal WIN *before* the CashOut guard so the agent never sends
            # CashOut/PlayHand to advance into Ante 9 (Endless). The normal
            # terminal handler below logs RUN_WIN/WIN once and follows the
            # auto-restart/exit policy.
            if (
                terminal_outcome is None
                and phase_now == "round_eval"
                and (snapshot_won or verified_win_latched)
            ):
                terminal_outcome = "win"

            now_round_eval = time.monotonic()
            if phase_now == "round_eval":
                cash_key = (last_ante, last_round)
                if round_eval_key != cash_key or round_eval_since is None:
                    round_eval_key = cash_key
                    round_eval_since = now_round_eval
            else:
                round_eval_key = None
                round_eval_since = None
                cash_out_sent_keys.clear()
            exporter_round_eval_ready: bool | None = None
            if state_sample is not None:
                sample_view = getattr(state_sample, "player_view", None)
                if isinstance(sample_view, Mapping) and "round_eval_ready" in sample_view:
                    exporter_round_eval_ready = bool(
                        sample_view.get("round_eval_ready")
                    )
                elif (
                    isinstance(state_fsd_meta, Mapping)
                    and "round_eval_ready" in state_fsd_meta
                ):
                    exporter_round_eval_ready = bool(
                        state_fsd_meta.get("round_eval_ready")
                    )
            effective_pacing, _pacing_override = _effective_pacing_for(state_fsd_meta)
            last_pacing_mode = effective_pacing
            sample_src = str(
                getattr(state_sample, "source", STATE_SOURCE_BALATROBOT)
                if state_sample is not None
                else STATE_SOURCE_BALATROBOT
            )
            if timed_out_mutation is not None:
                if terminal_outcome is not None:
                    # Terminal state proves the timed-out action finished; no
                    # further mutating dispatch occurs before run handling.
                    timed_out_mutation = None
                    action_barrier.force_reset()
                else:
                    lease_hold = _overlay_hold_reason(
                        state_fsd_meta, phase_now, terminal_outcome
                    )
                    lease_settled = (
                        lease_hold is None
                        and not paused
                        and _action_transition_observed(
                            str(timed_out_mutation.get("old_phase") or ""),
                            str(timed_out_mutation.get("old_fp") or ""),
                            state_sample,
                            method=str(timed_out_mutation.get("method") or ""),
                            snapshot=snapshot,
                            fsd_meta=state_fsd_meta,
                        )
                    )
                    if lease_settled:
                        print(
                            "[balatrobot] timed-out mutating action lease "
                            "released on settled public transition: "
                            f"method={timed_out_mutation.get('method')!r} "
                            f"phase={phase_now}",
                            file=sys.stderr,
                            flush=True,
                        )
                        timed_out_mutation = None
                        if action_barrier.state is BarrierState.DISPATCHING:
                            action_barrier.mark_dispatched()
                        action_barrier.force_reset()
                        inv_fn = getattr(
                            live_state_source, "invalidate_cached_view", None
                        )
                        if callable(inv_fn):
                            with contextlib.suppress(Exception):
                                inv_fn()
                        # Re-poll fresh settled state before any new dispatch.
                        loop_budget_step = max(0, loop_budget_step - 1)
                        time.sleep(0.02)
                        continue
                    # Still no settled proof (or paused/overlay/settings hold,
                    # or metadata-less RPC fallback): keep the barrier lease
                    # blocking all mutating dispatch.
                    loop_budget_step = max(0, loop_budget_step - 1)
                    time.sleep(0.05)
                    continue
            if terminal_outcome is not None:
                action_barrier.force_reset()
            elif action_barrier.is_blocking:
                barrier_state = action_barrier.observe(
                    snapshot, state_fsd_meta, source=sample_src
                )
                if barrier_state is BarrierState.RECOVERING:
                    if action_barrier.begin_recovery_attempt(
                        snapshot, state_fsd_meta, source=sample_src
                    ):
                        inv_fn = getattr(
                            live_state_source, "invalidate_cached_view", None
                        )
                        if callable(inv_fn):
                            with contextlib.suppress(Exception):
                                inv_fn()
                        try:
                            resync_gs = client.gamestate()
                            _note_rpc_success()
                            resync_snap, _ = state_translator.translate(resync_gs)
                            action_barrier.observe(
                                resync_snap, None, source=STATE_SOURCE_BALATROBOT
                            )
                        except Exception as resync_exc:  # noqa: BLE001
                            print(
                                "[action-barrier] recovery gamestate() resync failed: "
                                f"{type(resync_exc).__name__}: {resync_exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                    else:
                        print(
                            "[action-barrier] recovery attempts exhausted; "
                            f"forcing reset ({action_barrier.last_diagnostic})",
                            file=sys.stderr,
                            flush=True,
                        )
                        action_barrier.force_reset()
                if action_barrier.is_blocking:
                    loop_budget_step = max(0, loop_budget_step - 1)
                    time.sleep(0.02)
                    continue
            overlay_hold = _overlay_hold_reason(
                state_fsd_meta, phase_now, terminal_outcome
            )
            if overlay_hold is not None:
                lifecycle_state["overlay_open"] = True if overlay_hold == "overlay_open" else bool(
                    lifecycle_state.get("overlay_open")
                )
                lifecycle_state["lifecycle"] = "overlay"
                lifecycle_state["wait_reason"] = "overlay_hold"
                lifecycle_state["new_run"] = False
                _apply_lifecycle_meta(
                    state_fsd_meta,
                    snapshot,
                    (
                        getattr(state_sample, "player_view", None)
                        if state_sample is not None
                        else None
                    ),
                )
                _emit_hud("RUNNING")
                now_overlay = time.monotonic()
                if (
                    overlay_hold_last_log_at <= 0.0
                    or (now_overlay - overlay_hold_last_log_at) >= 1.0
                ):
                    overlay_hold_last_log_at = now_overlay
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": summary,
                            "action": None,
                            "wait": "overlay_hold",
                            "reason": overlay_hold,
                            "overlay_kind": str(
                                lifecycle_state.get("overlay_kind") or ""
                            ),
                            "run_generation": int(
                                lifecycle_state.get("run_generation") or 0
                            ),
                            "dry_run": bool(args.dry_run),
                        },
                    )
                if args.dry_run:
                    break
                _sleep_with_heartbeat(
                    min(_auto_wait_s(IDLE_BACKOFF_MIN_S), 0.05)
                )
                continue
            last_anim_overlap_ms = 0.0
            last_dwell_pad_ms = 0.0
            last_dwell_active = False
            last_overlap_extra = {}
            if live_overlap_scheduler is not None:
                if isinstance(state_fsd_meta, Mapping) and isinstance(
                    getattr(state_sample, "player_view", None), Mapping
                ):
                    last_overlap_pimc_status = "on"
                else:
                    if isinstance(state_fsd_meta, Mapping):
                        last_overlap_pimc_status = "fallback_no_player_view"
                        last_overlap_extra = {
                            "overlap_pimc_fallback_reason": "no_player_view"
                        }
                    else:
                        last_overlap_pimc_status = "fallback_no_fsd_meta"
                        last_overlap_extra = {
                            "overlap_pimc_fallback_reason": "no_fsd_meta"
                        }
                    try:
                        if live_overlap_scheduler.has_active_job:
                            live_overlap_scheduler.reset()
                    except Exception:  # noqa: BLE001 - degrade safely
                        pass
            elif live_overlap_requested:
                last_overlap_pimc_status = "fallback"
                last_overlap_extra = {
                    "overlap_pimc_fallback_reason": live_overlap_disabled_reason
                    or "overlap_unavailable"
                }
            else:
                last_overlap_pimc_status = "off"
            if phase_now == "round_eval" and terminal_outcome is None:
                cash_block_reason = _round_eval_cash_block_reason(
                    cash_key=(last_ante, last_round),
                    cash_out_sent_keys=cash_out_sent_keys,
                    exporter_round_eval_ready=exporter_round_eval_ready,
                    now_round_eval=now_round_eval,
                    round_eval_since=round_eval_since,
                )
                if cash_block_reason is not None:
                    cash_backoff_s: float | None = None
                    cash_should_log = True
                    if (
                        cash_block_reason == "round_eval_not_ready"
                        and exporter_round_eval_ready is False
                    ):
                        cash_backoff_s, cash_should_log = _next_transition_backoff(
                            (
                                "round_eval_not_ready",
                                last_ante,
                                last_round,
                                raw_state,
                                exporter_round_eval_ready,
                                state_fsd_meta.get("actionable")
                                if isinstance(state_fsd_meta, Mapping)
                                else None,
                            ),
                            now_mono=time.monotonic(),
                        )
                    if cash_should_log:
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": None,
                                "wait": cash_block_reason,
                                "transition_wait": WAIT_TRANSITION_LABEL,
                                "backoff_s": (
                                    round(cash_backoff_s, 3)
                                    if cash_backoff_s is not None
                                    else None
                                ),
                                "phase": "round_eval",
                                "ante": last_ante,
                                "round": last_round,
                                "raw_state": raw_state,
                                "actionable": (
                                    state_fsd_meta.get("actionable")
                                    if isinstance(state_fsd_meta, Mapping)
                                    else None
                                ),
                                "exporter_round_eval_ready": exporter_round_eval_ready,
                                "infer_ms": None,
                                "gamestate_rpc_ms": _rounded_ms_or_none(
                                    gamestate_rpc_ms
                                ),
                                "action_rpc_ms": None,
                                "step_total_ms": _rounded_ms_or_none(
                                    _elapsed_ms(t_step0)
                                ),
                                **_overlap_record_fields(),
                            },
                        )
                    if args.dry_run:
                        break
                    if cash_backoff_s is not None:
                        _sleep_with_heartbeat(cash_backoff_s)
                    elif args.mode == "auto":
                        _sleep_auto_poll(args.delay_ms / 1000.0)
                    elif args.delay_ms > 0 and not _is_turbo_pacing():
                        time.sleep(args.delay_ms / 1000.0)
                    continue
            in_post_start_cooldown = transition_state.in_post_start_cooldown()
            if in_post_start_cooldown and (
                terminal_outcome is not None
                or snapshot.get("phase") == "game_over"
                or bool(snapshot.get("won"))
            ):
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "action": None,
                        "wait": "post_start_cooldown_terminal_suppressed",
                        "raw_state": raw_state,
                        "terminal_outcome": terminal_outcome,
                        "transition_in_progress": bool(
                            transition_state.transition_in_progress
                        ),
                        "post_start_cooldown_remaining_s": round(
                            transition_state.post_start_cooldown_remaining_s(), 3
                        ),
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                if args.mode == "auto":
                    rem_cd = transition_state.post_start_cooldown_remaining_s()
                    if _is_turbo_pacing():
                        time.sleep(min(0.2, max(0.05, rem_cd)))
                    else:
                        base_s = (
                            args.delay_ms / 1000.0
                            if args.delay_ms > 0
                            else min(0.2, max(0.05, rem_cd))
                        )
                        time.sleep(_auto_poll_interval(base_s))
                else:
                    time.sleep(
                        min(
                            0.2,
                            max(
                                0.05,
                                transition_state.post_start_cooldown_remaining_s(),
                            ),
                        )
                    )
                continue
            if snapshot.get("phase") == "game_over" and terminal_outcome is None:
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "action": None,
                        "wait": "non_terminal_game_over_phase",
                        "raw_state": raw_state,
                        "dry_run": bool(args.dry_run),
                    },
                )
                if args.dry_run:
                    break
                if args.mode == "auto":
                    if _is_turbo_pacing():
                        time.sleep(AUTO_MIN_POLL_INTERVAL_S)
                    else:
                        time.sleep(_auto_poll_interval(args.delay_ms / 1000.0))
                continue

            if terminal_outcome is not None:
                lifecycle_state["lifecycle"] = (
                    "victory" if terminal_outcome == "win" else "game_over"
                )
                lifecycle_state["overlay_open"] = False
                lifecycle_state["overlay_kind"] = ""
                lifecycle_state["settings_paused"] = False
                lifecycle_state["new_run"] = False
                lifecycle_state["wait_reason"] = (
                    "waiting_for_run"
                    if (not auto_restart or paused)
                    else ""
                )
                terminal_fp = (
                    f"{raw_state}|{terminal_outcome}|"
                    f"{_gamestate_fingerprint(snapshot)}"
                )
                if terminal_fp != handled_terminal_fp:
                    handled_terminal_fp = terminal_fp
                    terminal_wait_logged_fp = None
                    restart_pending = True
                    suppress_duplicate_win = (
                        terminal_outcome == "win" and run_win_logged
                    )
                    run_outcome = terminal_outcome
                    last_action = f"RUN_{run_outcome.upper()}"
                    if suppress_duplicate_win:
                        print(
                            "[balatrobot] duplicate win terminal suppressed; "
                            "WIN already logged at Ante 8 -> Endless transition.",
                            flush=True,
                        )
                    else:
                        if terminal_outcome == "win":
                            wins += 1
                            run_win_logged = True
                        else:
                            losses += 1
                        print(
                            f"[balatrobot] {run_outcome} detected (phase={last_phase}, "
                            f"state={raw_state or 'UNKNOWN'}, step={step}, W={wins}/L={losses}).",
                            flush=True,
                        )
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": last_action,
                                "inference_ms": 0.0,
                                "probe_ms": 0.0,
                                "subset_ms": 0.0,
                                "model_ms": 0.0,
                                "rpc_ms": round(gamestate_rpc_ms, 3),
                                "infer_ms": None,
                                "gamestate_rpc_ms": _rounded_ms_or_none(
                                    gamestate_rpc_ms
                                ),
                                "action_rpc_ms": None,
                                "step_total_ms": _rounded_ms_or_none(
                                    _elapsed_ms(t_step0)
                                ),
                                "dry_run": bool(args.dry_run),
                                "terminal": True,
                                "outcome": run_outcome,
                                "result": "WIN" if run_outcome == "win" else "LOSS",
                                "wins": wins,
                                "losses": losses,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "auto_restart": auto_restart,
                                "paused": paused,
                                "auto_restart_off": not auto_restart,
                            },
                        )
                        if live_log is not None:
                            _out_bname, _out_bkey = _extract_blind_info(snapshot)
                            live_log.write_outcome(
                                run_outcome,
                                wins=wins,
                                losses=losses,
                                seed=log_run_seed,
                                blind_name=_out_bname or log_last_blind_name,
                                blind_key=_out_bkey or log_last_blind_key,
                                preceding_state=last_live_state,
                                **_live_log_step_fields(
                                    step=step,
                                    snapshot=snapshot,
                                    summary=summary,
                                    p_win=last_p_win,
                                    action=last_action,
                                    est_score=last_est_score,
                                    pimc_ms=last_pimc_ms,
                                    pimc_status=last_pimc_status,
                                    infer_ms=None,
                                    gamestate_rpc_ms=gamestate_rpc_ms,
                                    action_rpc_ms=None,
                                    step_total_ms=_elapsed_ms(t_step0),
                                ),
                            )
                _end_live_log_run()
                run_active = False
                _reset_sticky_hud_decision()
                _sync_hud_control()
                if args.dry_run:
                    _emit_hud(_wait_status() if not auto_restart else "RUNNING")
                    break
                if paused or not auto_restart:
                    wait_label = (
                        "paused_no_restart" if paused else "waiting_for_run"
                    )
                    if not paused and not auto_restart and not waiting_for_run_announced:
                        waiting_for_run_announced = True
                        print(
                            f"[balatrobot] {WAITING_FOR_RUN_STATE} state={raw_state} "
                            "auto_restart=false (manual deck/stake selection; "
                            "no start/menu RPC sent)",
                            flush=True,
                        )
                    if terminal_wait_logged_fp != terminal_fp:
                        terminal_wait_logged_fp = terminal_fp
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": None,
                                "wait": wait_label,
                                "run_state": (
                                    WAITING_FOR_RUN_STATE
                                    if not paused and not auto_restart
                                    else "PAUSED"
                                    if paused
                                    else "AUTO_RESTART"
                                ),
                                "raw_state": raw_state,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "restart_pending": bool(restart_pending),
                                "auto_restart": auto_restart,
                                "paused": paused,
                            },
                        )
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                if restart_suspended_reason is not None:
                    if terminal_wait_logged_fp != terminal_fp:
                        terminal_wait_logged_fp = terminal_fp
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": None,
                                "wait": (
                                    "auto_restart_suspended_"
                                    f"{restart_suspended_reason}"
                                ),
                                "raw_state": raw_state,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "restart_suspended_reason": restart_suspended_reason,
                            },
                        )
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                target_deck = (
                    last_deck
                    if repeat_last_run
                    else (cli_deck or last_deck)
                )
                target_stake = (
                    last_stake
                    if repeat_last_run
                    else (cli_stake or last_stake)
                )
                if target_deck is None or target_stake is None:
                    if terminal_wait_logged_fp != terminal_fp:
                        terminal_wait_logged_fp = terminal_fp
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": None,
                                "wait": "waiting_for_last_run_identity",
                                "raw_state": raw_state,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "restart_pending": bool(restart_pending),
                                "auto_restart": auto_restart,
                            },
                        )
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                if not restart_pending:
                    if terminal_wait_logged_fp != terminal_fp:
                        terminal_wait_logged_fp = terminal_fp
                        _append_jsonl(
                            args.log_jsonl,
                            {
                                "timestamp": _utc_now(),
                                "step": step,
                                "poll_step": poll_step,
                                "state": summary,
                                "action": None,
                                "wait": "waiting_active_run",
                                "raw_state": raw_state,
                                "last_deck": last_deck,
                                "last_stake": last_stake,
                                "repeat_last_run": repeat_last_run,
                                "auto_restart": auto_restart,
                            },
                        )
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                restart_status = _attempt_restart_transition(
                    target_deck,
                    target_stake,
                    reason="terminal",
                    step=step,
                    raw_state=raw_state,
                )
                if restart_status == "restarted":
                    startup_transition_attempted = True
                    last_state_fp = None
                    rejected_actions.clear()
                    denied_consumable_actions.clear()
                    if args.mode == "auto":
                        time.sleep(AUTO_MIN_POLL_INTERVAL_S)
                    continue
                if restart_status == "cancelled_manual":
                    handled_terminal_fp = None
                    terminal_wait_logged_fp = None
                    last_state_fp = None
                    _emit_hud(_wait_status())
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                if restart_status == "cancelled_control":
                    _emit_hud(_wait_status())
                    if paused:
                        continue
                    wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                    _sleep_with_heartbeat(wait_s)
                    continue
                _emit_hud(_wait_status())
                backoff_rem = max(
                    0.0, restart_backoff_until - time.monotonic()
                )
                wait_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                if restart_status in ("failed", "backoff") and backoff_rem > 0.0:
                    wait_s = max(wait_s, backoff_rem)
                _sleep_with_heartbeat(wait_s)
                continue

            # Ante 8 Boss cleared -> Endless (Ante 9+) instead of GAME_WON:
            # record exactly one WIN outcome for this run, preserving normal
            # GAME_WON handling when Endless is not entered.
            if (
                not run_win_logged
                and terminal_outcome is None
                and snapshot.get("phase") != "game_over"
                and last_ante >= 9
            ):
                run_win_logged = True
                wins += 1
                last_action = "RUN_WIN"
                lifecycle_state["lifecycle"] = "endless"
                lifecycle_state["run_endless"] = True
                print(
                    "[balatrobot] win detected (Ante 8 cleared -> Endless "
                    f"ante={last_ante} phase={last_phase} step={step} "
                    f"W={wins}/L={losses}).",
                    flush=True,
                )
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "action": None,
                        "inference_ms": round(float(last_inference_ms), 3),
                        "probe_ms": round(float(last_probe_ms), 3),
                        "subset_ms": round(float(last_subset_ms), 3),
                        "model_ms": round(float(last_model_ms), 3),
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "infer_ms": None,
                        "gamestate_rpc_ms": _rounded_ms_or_none(gamestate_rpc_ms),
                        "action_rpc_ms": None,
                        "step_total_ms": _rounded_ms_or_none(_elapsed_ms(t_step0)),
                        "dry_run": bool(args.dry_run),
                        "terminal": False,
                        "endless_win": True,
                        "outcome": "win",
                        "result": "WIN",
                        "wins": wins,
                        "losses": losses,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        "auto_restart": auto_restart,
                        "paused": paused,
                    },
                )
                if live_log is not None:
                    _win_bname, _win_bkey = _extract_blind_info(snapshot)
                    live_log.write_outcome(
                        "win",
                        wins=wins,
                        losses=losses,
                        seed=log_run_seed,
                        blind_name=_win_bname or log_last_blind_name,
                        blind_key=_win_bkey or log_last_blind_key,
                        preceding_state=last_live_state,
                        **_live_log_step_fields(
                            step=step,
                            snapshot=snapshot,
                            summary=summary,
                            p_win=last_p_win,
                            action=last_action,
                            est_score=last_est_score,
                            pimc_ms=last_pimc_ms,
                            pimc_status=last_pimc_status,
                            infer_ms=None,
                            gamestate_rpc_ms=gamestate_rpc_ms,
                            action_rpc_ms=None,
                            step_total_ms=_elapsed_ms(t_step0),
                        ),
                    )

            if lifecycle_state.get("new_run"):
                lifecycle_state["lifecycle"] = "new_run"
            elif lifecycle_state.get("run_endless"):
                lifecycle_state["lifecycle"] = "endless"
            else:
                lifecycle_state["lifecycle"] = "run"
            lifecycle_state["wait_reason"] = ""
            lifecycle_state["overlay_open"] = False
            lifecycle_state["settings_paused"] = False
            amber_acorn_tracker.observe(
                snapshot,
                player_view=(
                    state_sample.player_view
                    if state_sample is not None
                    else None
                ),
            )
            run_active = True
            state_fp = _gamestate_fingerprint(snapshot)
            if isinstance(state_fsd_meta, Mapping):
                last_board_fingerprint = str(
                    state_fsd_meta.get("board_fingerprint")
                    or state_fsd_meta.get("state_fingerprint")
                    or state_fp
                )
                last_ui_fingerprint = str(state_fsd_meta.get("ui_fingerprint") or "")
                try:
                    last_frame_id = int(state_fsd_meta.get("frame_id") or 0)
                except (TypeError, ValueError):
                    last_frame_id = 0
            else:
                last_board_fingerprint = state_fp
                last_ui_fingerprint = ""
            board_cache_miss = agent_fsm.observe_board(
                last_board_fingerprint,
                ui_fingerprint=last_ui_fingerprint,
                frame_id=last_frame_id,
                phase=phase_now,
            )
            active_op_mode = policy_operation_mode(agent_fsm.hud_mode)
            if state_fp != last_state_fp:
                last_state_fp = state_fp
                if pack_timeout_uncertain:
                    pack_timeout_uncertain.clear()
                    print(
                        "[balatrobot] pack timeout uncertainty cleared after "
                        "fresh public state transition",
                        file=sys.stderr,
                        flush=True,
                    )
                rejected_actions.clear()
                denied_consumable_actions.clear()
                reordered_this_state = False
                last_reorder_state_fp = None
                applied_joker_target_order = None
                hand_reordered_this_state = False
                last_hand_reorder_state_fp = None
                no_blind_refusal_cooldown_until = 0.0
                no_blind_refusal_cooldown_fp = None
                blind_precondition_cooldown_until = 0.0
                blind_precondition_cooldown_fp = None
                action_barrier.clear_pre_dispatch_hold()

            transition_reason = _transition_wait_reason(
                raw_state,
                phase_now,
                state_fsd_meta,
                mask,
                sample=state_sample,
                terminal_outcome=terminal_outcome,
            )
            if transition_reason is not None:
                transition_meta = (
                    state_fsd_meta if isinstance(state_fsd_meta, Mapping) else {}
                )
                transition_backoff_s, transition_should_log = (
                    _next_transition_backoff(
                        (
                            str(raw_state or ""),
                            phase_now,
                            str(transition_meta.get("actionable")),
                            bool(getattr(state_sample, "hold_untrusted", False)),
                            transition_reason,
                            summary.get("ante"),
                            summary.get("round"),
                        ),
                        now_mono=time.monotonic(),
                    )
                )
                if transition_should_log:
                    legal_count_dbg = (
                        mask.get("legal_action_count")
                        if isinstance(mask, Mapping)
                        else None
                    )
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": summary,
                            "action": None,
                            "wait": WAIT_TRANSITION_LABEL,
                            "transition_reason": transition_reason,
                            "backoff_s": round(transition_backoff_s, 3),
                            "phase": phase_now,
                            "raw_state": raw_state,
                            "actionable": transition_meta.get("actionable"),
                            "phase_ready": transition_meta.get("phase_ready"),
                            "round_eval_ready": transition_meta.get(
                                "round_eval_ready"
                            ),
                            "hold_untrusted": bool(
                                getattr(state_sample, "hold_untrusted", False)
                            ),
                            "legal_action_count": legal_count_dbg,
                            "dry_run": bool(args.dry_run),
                        },
                    )
                if args.dry_run:
                    break
                _emit_hud("IDLE")
                _sleep_with_heartbeat(transition_backoff_s)
                continue
            transition_wait_key = None
            transition_wait_backoff_s = 0.0
            transition_wait_last_logged_backoff = None
            transition_wait_last_log_at = 0.0

            probe_ms = 0.0
            subset_ms = 0.0
            model_ms = 0.0
            pimc_ms = 0.0
            pimc_status = "-"
            overlap_pending = False
            overlap_pending_timeout_fallback = False
            reused_cached_decision = (
                (not board_cache_miss)
                and (not rejected_actions)
                and agent_fsm.cached_decision is not None
                and agent_fsm.cached_decision.decision is not None
                and (
                    agent_fsm.state
                    in (AgentFSMState.AWAIT_MANUAL, AgentFSMState.AWAIT_CONFIRM)
                    or (
                        agent_fsm.state == AgentFSMState.EXECUTING
                        and agent_fsm.confirm_accepted_for_board
                    )
                )
            )
            if reused_cached_decision:
                _sync_hud_control()
                cached_dec = agent_fsm.cached_decision.decision
                cached_auth = agent_fsm.authorize_execution(
                    decision_should_execute=bool(
                        getattr(cached_dec, "should_execute", True)
                    ),
                    dwell_ready=True,
                )
                if not cached_auth.should_execute:
                    _emit_hud(agent_fsm.state.value)
                    if args.dry_run:
                        break
                    _sleep_with_heartbeat(
                        agent_fsm.poll_interval_s(IDLE_BACKOFF_MIN_S)
                    )
                    continue
                decision = cached_dec
                inference_ms = float(last_inference_ms)
                infer_with_pad_ms = float(last_inference_ms)
                infer_metric_fields = {
                    "infer_with_pad_ms": _rounded_ms_or_none(infer_with_pad_ms),
                    "infer_cold_start": False,
                    "infer_passes_for_step": int(infer_passes_for_step),
                    "infer_first_pass_ms": _rounded_ms_or_none(
                        infer_first_pass_ms
                    ),
                    "infer_first_pass_with_pad_ms": _rounded_ms_or_none(
                        infer_first_pass_with_pad_ms
                    ),
                }
            else:
                # Decision-step counter: advances only when a real policy decision
                # is evaluated.  Transition/wait polls increment ``poll_step`` only
                # so decision logs stay continuous (no 43->49 jumps from waits).
                step += 1
                _set_hud_busy_status("THINKING")
                _emit_hud("THINKING")
                try:
                    t_inf0 = time.perf_counter()
                    current_player_view = (
                        state_sample.player_view if state_sample is not None else None
                    )
                    if (
                        current_player_view is not None
                        and _has_native_player_view_live_frame(policy)
                    ):
                        physics_hint = None
                        probe_detail = None
                        probe_ms = 0.0
                    else:
                        t_probe0 = time.perf_counter()
                        physics_hint, probe_detail = compute_physics_probe_py(snapshot, mask)
                        probe_ms = _safe_nonneg_ms((time.perf_counter() - t_probe0) * 1000.0)
                    overlap_active_step = (
                        live_overlap_scheduler is not None
                        and isinstance(state_fsd_meta, Mapping)
                        and isinstance(getattr(state_sample, "player_view", None), Mapping)
                    )
                    if not overlap_active_step:
                        overlap_pending_key = None
                        overlap_pending_polls = 0
                    overlap_cache_hit = False
                    if overlap_active_step:
                        player_view = state_sample.player_view
                        fp_key = str(state_fsd_meta.get("state_fingerprint") or "")
                        if not fp_key:
                            fp_key = _gamestate_fingerprint(snapshot)
                        cached = overlap_payload_cache
                        overlap_cache_hit = bool(
                            isinstance(cached, Mapping)
                            and cached.get("key") == fp_key
                            and cached.get("phase") == phase_now
                            and cached.get("obs_payload") is not None
                        )
                        if not overlap_cache_hit:
                            baseline = None
                            candidates: list[Any] = []
                            method = getattr(policy, "decide_with_pimc_candidates", None)
                            if callable(method):
                                try:
                                    candidate_raw = method(
                                        snapshot,
                                        mask,
                                        mode=active_op_mode,
                                        combat=None,
                                        physics_hint=physics_hint,
                                        probe_detail=probe_detail,
                                        player_view=player_view,
                                        max_candidates=int(args.live_overlap_candidates_m),
                                    )
                                    if (
                                        isinstance(candidate_raw, tuple)
                                        and len(candidate_raw) == 2
                                    ):
                                        baseline = candidate_raw[0]
                                        candidates = list(candidate_raw[1] or [])
                                except Exception:
                                    baseline = None
                                    candidates = []
                            if baseline is None:
                                baseline = policy.decide(
                                    snapshot,
                                    mask,
                                    mode=active_op_mode,
                                    combat=None,
                                    physics_hint=physics_hint,
                                    probe_detail=probe_detail,
                                    player_view=player_view,
                                )
                            policy_timing_snapshot = getattr(
                                policy, "last_timing_info", None
                            )
                            cached = {
                                "key": fp_key,
                                "phase": phase_now,
                                "baseline": baseline,
                                "candidates": candidates,
                                "obs_payload": None,
                                "legal_mask": None,
                                "policy_timing": (
                                    dict(policy_timing_snapshot)
                                    if isinstance(policy_timing_snapshot, Mapping)
                                    else None
                                ),
                            }
                            if candidates:
                                try:
                                    obs_payload, legal_mask = _build_overlap_obs_payload(
                                        player_view,
                                        candidates,
                                        args=args,
                                    )
                                    cached["obs_payload"] = obs_payload
                                    cached["legal_mask"] = legal_mask
                                except Exception:
                                    cached["obs_payload"] = None
                                    cached["legal_mask"] = None
                            overlap_payload_cache = cached
                        baseline = cached["baseline"]
                        candidates = cached["candidates"]
                        obs_payload = cached["obs_payload"]
                        legal_mask = cached["legal_mask"]
                        if obs_payload is None or not candidates:
                            decision = baseline
                            last_overlap_pimc_status = "fallback_no_candidates"
                            last_overlap_extra = {
                                "overlap_pimc_fallback_reason": "no_candidates"
                            }
                        else:
                            scheduler_decision = None
                            try:
                                scheduler_decision = live_overlap_scheduler.on_public_state(
                                    snapshot,
                                    obs_payload,
                                    legal_mask,
                                    fsd_meta=state_fsd_meta,
                                    metadata=(
                                        {"pacing_mode_override": hud_pacing_override}
                                        if hud_pacing_override is not None
                                        else None
                                    ),
                                    pacing_mode=effective_pacing,
                                    fallback_action=(
                                        list(baseline.action)
                                        if getattr(baseline, "action", None) is not None
                                        else None
                                    ),
                                )
                            except Exception as exc:  # noqa: BLE001 - degrade safely
                                last_overlap_pimc_status = "error"
                                overlap_error = f"{type(exc).__name__}: {exc}"
                                last_overlap_extra = {"overlap_pimc_error": overlap_error[:256]}
                                print(
                                    "[balatrobot] overlap PIMC scheduler error "
                                    f"(non-fatal): {overlap_error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                _anomaly_call(
                                    "observe_pimc_fallback",
                                    overlap_error,
                                    kind="overlap_pimc",
                                    error=overlap_error,
                                    step=step,
                                    snapshot=snapshot,
                                    summary=summary,
                                    ante=last_ante,
                                    round=last_round,
                                )
                                decision = baseline
                            else:
                                overlap_telemetry = _overlap_decision_telemetry(
                                    scheduler_decision,
                                    fallback_pacing=effective_pacing,
                                    default_status="on",
                                )
                                last_pacing_mode = str(
                                    overlap_telemetry.get("pacing_mode") or effective_pacing
                                )
                                last_anim_overlap_ms = _safe_nonneg_ms(
                                    overlap_telemetry.get("anim_overlap_ms", 0.0)
                                )
                                last_dwell_pad_ms = _safe_nonneg_ms(
                                    overlap_telemetry.get("dwell_pad_ms", 0.0)
                                )
                                last_dwell_active = bool(last_dwell_pad_ms > 0.0)
                                last_overlap_pimc_status = str(
                                    overlap_telemetry.get("overlap_pimc_status") or "on"
                                )
                                last_overlap_extra = dict(overlap_telemetry)
                                overlap_err = last_overlap_extra.get(
                                    "overlap_pimc_error"
                                )
                                if last_overlap_pimc_status == "error" or overlap_err:
                                    print(
                                        "[balatrobot] overlap PIMC fallback "
                                        f"(non-fatal): {overlap_err or last_overlap_pimc_status}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    _anomaly_call(
                                        "observe_pimc_fallback",
                                        overlap_err or last_overlap_pimc_status,
                                        kind="overlap_pimc",
                                        error=overlap_err,
                                        step=step,
                                        snapshot=snapshot,
                                        summary=summary,
                                        ante=last_ante,
                                        round=last_round,
                                    )
                                scheduler_status = str(
                                    getattr(scheduler_decision, "status", "")
                                )
                                if scheduler_status in ("pending", "idle"):
                                    pending_now = time.monotonic()
                                    if overlap_pending_key != phase_now:
                                        overlap_pending_key = phase_now
                                        overlap_pending_since = pending_now
                                        overlap_pending_polls = 0
                                    else:
                                        overlap_pending_polls += 1
                                    pending_elapsed = max(
                                        0.0, pending_now - overlap_pending_since
                                    )
                                    if (
                                        pending_elapsed
                                        >= LIVE_OVERLAP_PENDING_MAX_WAIT_S
                                        or overlap_pending_polls
                                        >= LIVE_OVERLAP_PENDING_MAX_POLLS
                                    ):
                                        try:
                                            live_overlap_scheduler.reset()
                                        except Exception:  # noqa: BLE001
                                            pass
                                        decision = baseline
                                        overlap_pending = False
                                        overlap_pending_timeout_fallback = True
                                        last_overlap_pimc_status = (
                                            "fallback_pending_timeout"
                                        )
                                        last_overlap_extra = {
                                            **dict(last_overlap_extra),
                                            "overlap_pimc_fallback_reason": (
                                                "pending_timeout"
                                            ),
                                            "overlap_pimc_pending_polls": int(
                                                overlap_pending_polls
                                            ),
                                            "overlap_pimc_pending_elapsed_ms": round(
                                                pending_elapsed * 1000.0, 3
                                            ),
                                            "overlap_pimc_pending_status": (
                                                scheduler_status
                                            ),
                                        }
                                        message = (
                                            "[balatrobot] overlap PIMC "
                                            f"{scheduler_status} timed out after "
                                            f"{pending_elapsed:.2f}s/"
                                            f"{overlap_pending_polls + 1} poll(s) "
                                            f"phase={phase_now}; falling back to "
                                            "policy baseline (bounded, non-absorbing)."
                                        )
                                        print(message, file=sys.stderr, flush=True)
                                        _append_jsonl(
                                            args.log_jsonl,
                                            {
                                                "timestamp": _utc_now(),
                                                "step": step,
                                                "poll_step": poll_step,
                                                "state": summary,
                                                "action": None,
                                                "wait": "overlap_pimc_pending_timeout",
                                                "phase": phase_now,
                                                "scheduler_status": scheduler_status,
                                                "pending_polls": int(
                                                    overlap_pending_polls
                                                ),
                                                "pending_elapsed_ms": round(
                                                    pending_elapsed * 1000.0, 3
                                                ),
                                                "model_action": (
                                                    list(baseline.action)
                                                    if getattr(
                                                        baseline, "action", None
                                                    )
                                                    is not None
                                                    else None
                                                ),
                                                **_overlap_record_fields(),
                                            },
                                        )
                                        overlap_pending_key = None
                                        overlap_pending_polls = 0
                                    else:
                                        overlap_pending = True
                                        decision = baseline
                                else:
                                    overlap_pending_key = None
                                    overlap_pending_polls = 0
                                    decision = _map_overlap_scheduler_decision(
                                        scheduler_decision,
                                        candidates=candidates,
                                        baseline=baseline,
                                        snapshot=snapshot,
                                        policy=policy,
                                    )
                                    mapped_extra = getattr(
                                        scheduler_decision, "extra", None
                                    )
                                    if isinstance(mapped_extra, Mapping):
                                        guard_fields = {
                                            key: mapped_extra[key]
                                            for key in (
                                                "override_accepted",
                                                "override_rejected_reason",
                                                "override_guard_reason",
                                                "policy_prob",
                                                "policy_action",
                                                "policy_action_type",
                                                "search_action",
                                                "search_action_type",
                                                "search_delta",
                                                "search_required_margin",
                                                "valid_worlds",
                                                "rollouts",
                                                "search_lethal",
                                                "search_cancelled",
                                                "search_early_stopped",
                                                "search_finished",
                                            )
                                            if key in mapped_extra
                                        }
                                        if guard_fields:
                                            overlap_telemetry.update(guard_fields)
                                            last_overlap_extra.update(guard_fields)
                                            for key, value in guard_fields.items():
                                                overlap_telemetry[
                                                    f"overlap_pimc_{key}"
                                                ] = value
                                                last_overlap_extra[
                                                    f"overlap_pimc_{key}"
                                                ] = value
                    elif live_pimc_controller is not None:
                        explicit_player_view_path = getattr(
                            args, "live_pimc_player_view_path", None
                        )
                        if explicit_player_view_path:
                            # Explicit path keeps precedence over the exporter view.
                            player_view_json = _read_live_pimc_player_view(
                                explicit_player_view_path
                            )
                            decision = live_pimc_controller.decide(
                                snapshot,
                                mask,
                                mode=active_op_mode,
                                combat=None,
                                physics_hint=physics_hint,
                                probe_detail=probe_detail,
                                player_view_json=player_view_json,
                            )
                        elif (
                            str(getattr(args, "state_source", "balatrobot"))
                            == STATE_SOURCE_EXPORTER
                        ):
                            # Reuse the PlayerView already received by the exporter
                            # state source (no duplicate file/network read or forward).
                            exporter_player_view = (
                                state_sample.player_view
                                if state_sample is not None
                                else None
                            )
                            decision = live_pimc_controller.decide(
                                snapshot,
                                mask,
                                mode=active_op_mode,
                                combat=None,
                                physics_hint=physics_hint,
                                probe_detail=probe_detail,
                                player_view=exporter_player_view,
                            )
                        else:
                            decision = live_pimc_controller.decide(
                                snapshot,
                                mask,
                                mode=active_op_mode,
                                combat=None,
                                physics_hint=physics_hint,
                                probe_detail=probe_detail,
                            )
                        pimc_info = getattr(live_pimc_controller, "last_info", None)
                        if isinstance(pimc_info, Mapping):
                            pimc_ms = _safe_nonneg_ms(pimc_info.get("pimc_ms", 0.0))
                            pimc_status = str(pimc_info.get("pimc_status", "-"))
                            pimc_error_text = pimc_info.get("pimc_error")
                            if str(pimc_status).startswith("error") or pimc_error_text:
                                _anomaly_call(
                                    "observe_pimc_fallback",
                                    str(pimc_error_text or pimc_status),
                                    kind="live_pimc",
                                    error=str(pimc_error_text or pimc_status),
                                    step=step,
                                    snapshot=snapshot,
                                    summary=summary,
                                    ante=last_ante,
                                    round=last_round,
                                )
                    else:
                        decision = policy.decide(
                            snapshot,
                            mask,
                            mode=active_op_mode,
                            combat=None,
                            physics_hint=physics_hint,
                            probe_detail=probe_detail,
                            player_view=current_player_view,
                        )
                    policy_timing = getattr(policy, "last_timing_info", None)
                    if isinstance(policy_timing, Mapping) and not (
                        overlap_active_step and overlap_cache_hit
                    ):
                        subset_ms = _safe_nonneg_ms(policy_timing.get("subset_ms", 0.0))
                        model_ms = _safe_nonneg_ms(policy_timing.get("model_ms", 0.0))
                        probe_ms = max(
                            probe_ms,
                            _safe_nonneg_ms(policy_timing.get("probe_ms", 0.0)),
                        )
                    if amber_acorn_tracker.is_active:
                        guarded_est_score, _amber_est_info = (
                            amber_acorn_tracker.guard_estimated_score(
                                snapshot, decision.expected_score
                            )
                        )
                        if guarded_est_score != decision.expected_score:
                            decision.expected_score = guarded_est_score
                    infer_with_pad_ms = max(
                        0.0, (time.perf_counter() - t_inf0) * 1000.0
                    )
                    infer_dwell_pad_ms = _safe_nonneg_ms(last_dwell_pad_ms)
                    # Separate deliberate normal-pacing dwell padding from pure
                    # inference/compute latency.  infer_ms/inference_ms stay the
                    # pure compute metric (SLOW_INFER input); total wall time is
                    # preserved explicitly as infer_with_pad_ms.
                    inference_ms = max(0.0, infer_with_pad_ms - infer_dwell_pad_ms)
                    infer_global_pass_count += 1
                    if infer_last_pass_step != step:
                        infer_last_pass_step = step
                        infer_passes_for_step = 0
                        infer_first_pass_ms = None
                        infer_first_pass_with_pad_ms = None
                    infer_passes_for_step += 1
                    if infer_first_pass_ms is None:
                        infer_first_pass_ms = inference_ms
                        infer_first_pass_with_pad_ms = infer_with_pad_ms
                    infer_cold_start = bool(infer_global_pass_count == 1)
                    infer_metric_fields = {
                        "infer_with_pad_ms": _rounded_ms_or_none(infer_with_pad_ms),
                        "infer_cold_start": infer_cold_start,
                        "infer_passes_for_step": int(infer_passes_for_step),
                        "infer_first_pass_ms": _rounded_ms_or_none(
                            infer_first_pass_ms
                        ),
                        "infer_first_pass_with_pad_ms": _rounded_ms_or_none(
                            infer_first_pass_with_pad_ms
                        ),
                    }
                    # Update public state now; SLOW_INFER is emitted only from the
                    # committed step record below (same measurement source/value).
                    _anomaly_call(
                        "observe_step",
                        step=step,
                        ante=last_ante,
                        round=last_round,
                        snapshot=snapshot,
                        summary=summary,
                        p_win=decision.p_win,
                        action=decision.action,
                        est_score=decision.expected_score,
                    )
                    _anomaly_call(
                        "observe_fingerprint_mismatch",
                        bool(
                            last_overlap_extra.get("overlap_pimc_fingerprint_mismatch", False)
                        )
                        if isinstance(last_overlap_extra, Mapping)
                        else False,
                        step=step,
                        ante=last_ante,
                        round=last_round,
                        snapshot=snapshot,
                        summary=summary,
                        fingerprint=(
                            last_overlap_extra.get("overlap_pimc_fingerprint")
                            if isinstance(last_overlap_extra, Mapping)
                            else None
                        ),
                    )
                except Exception as exc:
                    print(
                        f"[balatrobot] inference failed: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    inference_error_with_pad_ms = max(0.0, _elapsed_ms(t_inf0))
                    inference_error_dwell_pad_ms = _safe_nonneg_ms(last_dwell_pad_ms)
                    inference_error_elapsed_ms = max(
                        0.0, inference_error_with_pad_ms - inference_error_dwell_pad_ms
                    )
                    inference_error_record = {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "error": f"inference: {type(exc).__name__}: {exc}",
                        "probe_ms": round(probe_ms, 3),
                        "subset_ms": round(subset_ms, 3),
                        "model_ms": round(model_ms, 3),
                        "rpc_ms": round(gamestate_rpc_ms, 3),
                        "infer_ms": _rounded_ms_or_none(inference_error_elapsed_ms),
                        "infer_with_pad_ms": _rounded_ms_or_none(
                            inference_error_with_pad_ms
                        ),
                        "infer_cold_start": None,
                        "infer_passes_for_step": None,
                        "infer_first_pass_ms": None,
                        "infer_first_pass_with_pad_ms": None,
                        "gamestate_rpc_ms": _rounded_ms_or_none(gamestate_rpc_ms),
                        "action_rpc_ms": None,
                        "step_total_ms": _rounded_ms_or_none(_elapsed_ms(t_step0)),
                    }
                    if live_pimc_enabled:
                        inference_error_record["pimc_ms"] = round(pimc_ms, 3)
                        inference_error_record["pimc_status"] = pimc_status
                    inference_error_record.update(
                        _overlap_record_fields(
                            infer_with_pad_ms=inference_error_with_pad_ms
                        )
                    )
                    inference_error_record.update(
                        _live_physics_record_fields(policy)
                    )
                    _append_jsonl(args.log_jsonl, inference_error_record)
                    _observe_committed_infer_latency(
                        stage="inference_error",
                        step_value=step,
                        ante_value=last_ante,
                        round_value=last_round,
                        infer_ms=inference_error_elapsed_ms,
                        infer_with_pad_ms=inference_error_with_pad_ms,
                        dwell_pad_ms=inference_error_dwell_pad_ms,
                        snapshot_value=snapshot,
                        summary_value=summary,
                    )
                    if live_log is not None:
                        live_log.write_error(
                            inference_error_record["error"],
                            **_live_log_step_fields(
                                step=step,
                                snapshot=snapshot,
                                summary=summary,
                                p_win=None,
                                action=None,
                                est_score=None,
                                pimc_ms=pimc_ms,
                                pimc_status=pimc_status,
                                infer_ms=inference_error_elapsed_ms,
                                infer_with_pad_ms=inference_error_with_pad_ms,
                                gamestate_rpc_ms=gamestate_rpc_ms,
                                action_rpc_ms=None,
                                step_total_ms=_elapsed_ms(t_step0),
                            ),
                        )
                    exit_code = 1
                    break

            _set_hud_busy_status(None)
            if lifecycle_state.get("new_run"):
                lifecycle_state["new_run"] = False
                lifecycle_state["lifecycle"] = (
                    "endless" if lifecycle_state.get("run_endless") else "run"
                )
            if overlap_pending:
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "action": None,
                        "wait": "overlap_pimc_pending",
                        "phase": phase_now,
                        "infer_ms": _rounded_ms_or_none(inference_ms),
                        **infer_metric_fields,
                        "gamestate_rpc_ms": _rounded_ms_or_none(gamestate_rpc_ms),
                        "action_rpc_ms": None,
                        "step_total_ms": _rounded_ms_or_none(_elapsed_ms(t_step0)),
                        "dry_run": bool(args.dry_run),
                        **_overlap_record_fields(
                            infer_with_pad_ms=infer_with_pad_ms
                        ),
                    },
                )
                if args.dry_run:
                    break
                if args.mode != "auto" and args.delay_ms > 0:
                    time.sleep(float(args.delay_ms) / 1000.0)
                continue

            model_target_info = getattr(policy, "last_card_target_info", None)
            if isinstance(model_target_info, Mapping):
                model_target_info = dict(model_target_info)
            else:
                model_target_info = None
            reroll_guard_info = getattr(policy, "last_reroll_guard_info", None)
            if isinstance(reroll_guard_info, Mapping):
                reroll_guard_info = dict(reroll_guard_info)
            else:
                reroll_guard_info = {}
            top_candidates = [
                {
                    "label": _sanitize_hud_action_label(
                        describe_action(list(prop.action), snapshot)["action_label"]
                    ),
                    "prob": round(float(prop.prob), 4),
                }
                for prop in (decision.proposals or [])[:2]
            ]
            decision_is_pimc = is_pimc_decision_source(
                getattr(decision, "source", ""),
                overlap_extra=last_overlap_extra,
                pimc_status=pimc_status,
            )
            step_top_actions, step_selected_action = build_top_actions_and_selected(
                decision,
                snapshot,
                pimc_override=decision_is_pimc,
                max_k=3,
            )

            action_succeeded = False
            transport_failed = False
            max_attempts = 8
            ui_retry_max_retries = max(
                0,
                int(
                    getattr(
                        args,
                        "ui_retry_max_retries",
                        TRANSIENT_UI_RETRY_MAX_RETRIES,
                    )
                ),
            )
            ui_retry_wait_ms = max(
                0.0,
                float(
                    getattr(
                        args,
                        "ui_retry_wait_ms",
                        TRANSIENT_UI_RETRY_WAIT_MS,
                    )
                ),
            )
            pending_ui_retry: dict[str, Any] | None = None
            _sync_hud_control()
            if paused:
                _emit_hud("PAUSED")
                if args.dry_run:
                    break
                _sleep_with_heartbeat(
                    agent_fsm.poll_interval_s(IDLE_BACKOFF_MIN_S)
                )
                continue
            if agent_fsm.needs_inference(last_board_fingerprint):
                agent_fsm.record_inference(
                    last_board_fingerprint,
                    decision,
                    phase=phase_now,
                    frame_id=last_frame_id,
                    ui_fingerprint=last_ui_fingerprint,
                )
            auth = agent_fsm.authorize_execution(
                decision_should_execute=bool(getattr(decision, "should_execute", True)),
                dwell_ready=not bool(overlap_pending),
            )
            if not auth.should_execute:
                preview_action = (
                    list(decision.action)
                    if getattr(decision, "action", None) is not None
                    else None
                )
                preview_desc = describe_action(preview_action, snapshot)
                preview_est = _chosen_play_hand_estimate(
                    snapshot,
                    preview_action,
                    fallback=decision.expected_score,
                    player_view=(
                        state_sample.player_view if state_sample is not None else None
                    ),
                )
                _apply_hud_decision_preview(
                    action=preview_action,
                    desc=preview_desc,
                    p_win_val=decision.p_win,
                    est_score_val=preview_est,
                    snapshot_val=snapshot,
                    candidates_val=top_candidates,
                    top_actions_val=step_top_actions,
                    selected_action_val=step_selected_action,
                )
                last_inference_ms = inference_ms
                last_probe_ms = probe_ms
                last_subset_ms = subset_ms
                last_model_ms = model_ms
                last_pimc_ms = pimc_ms
                last_pimc_status = pimc_status
                _emit_hud(agent_fsm.state.value, force=True)
                if args.dry_run:
                    break
                _sleep_with_heartbeat(agent_fsm.poll_interval_s(IDLE_BACKOFF_MIN_S))
                continue

            agent_fsm.mark_executing()
            pre_dispatch_blocked = False
            for _attempt in range(max_attempts):
                chosen_action, commands, used_fallback, note = select_safe_plan(
                    decision,
                    snapshot,
                    mask,
                    action_translator,
                    rejected_actions=rejected_actions,
                    denied_consumable_actions=denied_consumable_actions,
                )
                if chosen_action is None or commands is None:
                    print(
                        f"[balatrobot] no safe non-rejected action available (step={step}): {note}",
                        file=sys.stderr,
                    )
                    legal_candidates = 0
                    if isinstance(mask, Mapping):
                        raw_legal = mask.get("legal_action_count")
                        if isinstance(raw_legal, int) and not isinstance(
                            raw_legal, bool
                        ):
                            legal_candidates = max(0, raw_legal)
                    if legal_candidates > 0:
                        _anomaly_call(
                            "observe_action_deadlock",
                            note,
                            step=step,
                            ante=last_ante,
                            round=last_round,
                            model_action=decision.action,
                            snapshot=snapshot,
                            summary=summary,
                            legal_action_count=legal_candidates,
                            had_legal_candidates=True,
                        )
                    no_action_ui_retry: dict[str, Any] | None = None
                    if pending_ui_retry is not None:
                        no_action_ui_retry = {
                            **pending_ui_retry,
                            "eventual_outcome": "no_safe_action",
                        }
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": summary,
                            "model_action": decision.action,
                            "action": None,
                            "inference_ms": round(inference_ms, 3),
                            "probe_ms": round(probe_ms, 3),
                            "subset_ms": round(subset_ms, 3),
                            "model_ms": round(model_ms, 3),
                            "rpc_ms": round(gamestate_rpc_ms, 3),
                            "infer_ms": _rounded_ms_or_none(inference_ms),
                            **infer_metric_fields,
                            "gamestate_rpc_ms": _rounded_ms_or_none(
                                gamestate_rpc_ms
                            ),
                            "action_rpc_ms": None,
                            "step_total_ms": _rounded_ms_or_none(
                                _elapsed_ms(t_step0)
                            ),
                            "dry_run": bool(args.dry_run),
                            "error": note,
                            "ui_retry": no_action_ui_retry,
                            **_overlap_record_fields(
                                infer_with_pad_ms=infer_with_pad_ms
                            ),
                            **_live_physics_record_fields(policy),
                            **(
                                {
                                    "pimc_ms": round(pimc_ms, 3),
                                    "pimc_status": pimc_status,
                                }
                                if live_pimc_enabled
                                else {}
                            ),
                        },
                    )
                    _observe_committed_infer_latency(
                        stage="no_safe_action",
                        step_value=step,
                        ante_value=last_ante,
                        round_value=last_round,
                        infer_ms=inference_ms,
                        infer_with_pad_ms=infer_with_pad_ms,
                        dwell_pad_ms=infer_dwell_pad_ms,
                        snapshot_value=snapshot,
                        summary_value=summary,
                        cold_start=infer_cold_start,
                        passes_for_step=infer_passes_for_step,
                        first_pass_ms=infer_first_pass_ms,
                    )
                    if live_log is not None:
                        live_log.write_refusal(
                            note,
                            **_live_log_step_fields(
                                step=step,
                                snapshot=snapshot,
                                summary=summary,
                                p_win=decision.p_win,
                                action=None,
                                est_score=decision.expected_score,
                                pimc_ms=pimc_ms,
                                pimc_status=pimc_status,
                                infer_ms=inference_ms,
                                infer_with_pad_ms=infer_with_pad_ms,
                                infer_cold_start=infer_cold_start,
                                infer_passes_for_step=infer_passes_for_step,
                                infer_first_pass_ms=infer_first_pass_ms,
                                infer_first_pass_with_pad_ms=(
                                    infer_first_pass_with_pad_ms
                                ),
                                gamestate_rpc_ms=gamestate_rpc_ms,
                                action_rpc_ms=None,
                                step_total_ms=_elapsed_ms(t_step0),
                            ),
                        )
                    pending_ui_retry = None
                    break

                pre_dispatch_blocked = False
                if chosen_action and action_barrier.is_ready:
                    action_name = str(chosen_action[0])
                    now_mono = time.monotonic()
                    pre_dispatch_reason: str | None = None
                    if (
                        action_name in ("SelectBlind", "SkipBlind")
                        and no_blind_refusal_cooldown_fp == state_fp
                        and now_mono < no_blind_refusal_cooldown_until
                    ):
                        pre_dispatch_reason = "no_blind_on_deck_refusal_cooldown"
                    else:
                        pre_dispatch_reason = (
                            action_barrier.pre_dispatch_block_reason(
                                action_name,
                                snapshot,
                                state_fsd_meta,
                                source=sample_src,
                            )
                        )
                    if (
                        overlap_pending_timeout_fallback
                        and pre_dispatch_reason in ("phase_not_ready", "debounce_wait")
                    ):
                        # Bounded non-absorbing fallback after overlap PIMC
                        # pending/idle timeout: do not stall forever on
                        # phase_not_ready once overlap already timed out.
                        pre_dispatch_reason = None
                    if pre_dispatch_reason is None and not overlap_pending_timeout_fallback:
                        # Speed-first tempo: general actions report 0ms debounce
                        # and dispatch immediately on ready exporter snapshots.
                        # Only blind-boundary actions (SelectBlind/SkipBlind)
                        # may report a bounded <=80ms settle window.
                        debounce_rem_s = action_barrier.pre_dispatch_debounce_remaining_s(
                            snapshot,
                            state_fsd_meta,
                            source=sample_src,
                            action_kind=action_name,
                            now=now_mono,
                        )
                        if debounce_rem_s > 0.0:
                            _set_hud_busy_status(None)
                            t_deb0 = time.perf_counter()
                            time.sleep(min(debounce_rem_s, 0.25))
                            deb_ms = _safe_nonneg_ms(
                                (time.perf_counter() - t_deb0) * 1000.0
                            )
                            action_barrier.record_debounce_sleep(deb_ms)
                            now_mono = time.monotonic()
                        if not action_barrier.check_pre_dispatch(
                            snapshot,
                            state_fsd_meta,
                            source=sample_src,
                            action_kind=action_name,
                            now=now_mono,
                        ):
                            pre_dispatch_reason = (
                                action_barrier.pre_dispatch_block_reason(
                                    action_name,
                                    snapshot,
                                    state_fsd_meta,
                                    source=sample_src,
                                )
                                or "debounce_wait"
                            )
                    if pre_dispatch_reason is None:
                        action_barrier.clear_pre_dispatch_hold()
                        blind_precondition_cooldown_until = 0.0
                        blind_precondition_cooldown_fp = None
                    else:
                        _set_hud_busy_status(None)
                        pre_dispatch_blocked = True
                        held_s = action_barrier.note_pre_dispatch_block(
                            pre_dispatch_reason,
                            snapshot,
                            state_fsd_meta,
                            source=sample_src,
                            now=now_mono,
                        )
                        reason_key = f"{state_fp}|{action_name}|{pre_dispatch_reason}"
                        if (
                            pre_dispatch_reason
                            == "no_blind_on_deck_refusal_cooldown"
                        ):
                            # Deterministic refusal cooldown latch: bounded safe
                            # wait, no hot retry on unchanged unprepared state.
                            if (
                                no_blind_refusal_last_log_at <= 0.0
                                or (now_mono - no_blind_refusal_last_log_at)
                                >= BLIND_SELECT_PRECONDITION_LOG_INTERVAL_S
                            ):
                                no_blind_refusal_last_log_at = now_mono
                                _record_blind_wait(
                                    "no_blind_on_deck_refusal_cooldown",
                                    step=step,
                                    summary=summary,
                                    action=chosen_action,
                                    reason=pre_dispatch_reason,
                                    source=sample_src,
                                    snapshot=snapshot,
                                    fsd_meta=state_fsd_meta,
                                    held_s=held_s,
                                    resync_count=no_blind_resync_count,
                                )
                            remaining_s = max(
                                0.0,
                                no_blind_refusal_cooldown_until - now_mono,
                            )
                            wait_s = min(
                                remaining_s,
                                max(
                                    BLIND_SELECT_PRECONDITION_HOLD_POLL_S,
                                    _auto_wait_s(IDLE_BACKOFF_MIN_S),
                                ),
                            )
                            if wait_s > 0:
                                time.sleep(wait_s)
                        elif (
                            blind_precondition_cooldown_fp == state_fp
                            and now_mono < blind_precondition_cooldown_until
                        ):
                            if (
                                blind_precondition_last_log_at <= 0.0
                                or (now_mono - blind_precondition_last_log_at)
                                >= BLIND_SELECT_PRECONDITION_LOG_INTERVAL_S
                            ):
                                blind_precondition_last_log_at = now_mono
                                _record_blind_wait(
                                    "blind_select_precondition_cooldown",
                                    step=step,
                                    summary=summary,
                                    action=chosen_action,
                                    reason=pre_dispatch_reason,
                                    source=sample_src,
                                    snapshot=snapshot,
                                    fsd_meta=state_fsd_meta,
                                    held_s=held_s,
                                )
                            remaining_s = max(
                                0.0,
                                blind_precondition_cooldown_until - now_mono,
                            )
                            wait_s = min(
                                remaining_s,
                                max(
                                    BLIND_SELECT_PRECONDITION_HOLD_POLL_S,
                                    _auto_wait_s(IDLE_BACKOFF_MIN_S),
                                ),
                            )
                            if wait_s > 0:
                                time.sleep(wait_s)
                        elif (
                            held_s < BLIND_SELECT_PRECONDITION_HOLD_MAX_S
                        ):
                            if (
                                blind_precondition_last_log_at <= 0.0
                                or (now_mono - blind_precondition_last_log_at)
                                >= BLIND_SELECT_PRECONDITION_LOG_INTERVAL_S
                            ):
                                blind_precondition_last_log_at = now_mono
                                _record_blind_wait(
                                    "blind_select_precondition_pending",
                                    step=step,
                                    summary=summary,
                                    action=chosen_action,
                                    reason=pre_dispatch_reason,
                                    source=sample_src,
                                    snapshot=snapshot,
                                    fsd_meta=state_fsd_meta,
                                    held_s=held_s,
                                )
                            # Preserve only the loop-budget behavior for a
                            # bounded blind_on_deck_missing settle window;
                            # decision-step numbering is never decremented.
                            if pre_dispatch_reason == "blind_on_deck_missing":
                                loop_budget_step = max(0, loop_budget_step - 1)
                            time.sleep(BLIND_SELECT_PRECONDITION_HOLD_POLL_S)
                        else:
                            resync_ok, resync_error = (
                                _resync_unprepared_blind_state()
                            )
                            blink_wait_s = (
                                BLIND_SELECT_PRECONDITION_RESYNC_COOLDOWN_S
                            )
                            blind_precondition_cooldown_until = (
                                now_mono + blink_wait_s
                            )
                            blind_precondition_cooldown_fp = state_fp
                            action_barrier.clear_pre_dispatch_hold()
                            print(
                                "[action-barrier] blind_select precondition "
                                f"hold timed out after {held_s:.2f}s "
                                f"reason={pre_dispatch_reason} "
                                f"blind_on_deck={snapshot.get('blind_on_deck')} "
                                "blind_select_ready="
                                f"{(state_fsd_meta or {}).get('blind_select_ready')} "
                                f"resync_ok={resync_ok}; bounded safe wait "
                                f"{blink_wait_s:.2f}s "
                                f"(state_key={reason_key[:64]})",
                                file=sys.stderr,
                                flush=True,
                            )
                            _record_blind_wait(
                                "blind_select_precondition_timeout_resync",
                                step=step,
                                summary=summary,
                                action=chosen_action,
                                reason=pre_dispatch_reason,
                                source=sample_src,
                                snapshot=snapshot,
                                fsd_meta=state_fsd_meta,
                                held_s=held_s,
                                resync_ok=resync_ok,
                                resync_error=resync_error,
                            )
                            if blink_wait_s > 0:
                                time.sleep(blink_wait_s)
                if pre_dispatch_blocked:
                    break

                target_telemetry = _target_telemetry(
                    chosen_action, model_target_info, used_fallback=used_fallback
                )
                joker_reorder_plan: dict[str, Any] | None = None
                hand_reorder_plan: dict[str, Any] | None = None
                joker_pre_commands: list[Any] = []
                hand_pre_commands: list[Any] = []
                display_commands = list(commands)
                exec_commands = list(commands)
                is_play_hand = bool(chosen_action) and str(chosen_action[0]) == "PlayHand"
                auto_joker_reorder = bool(
                    getattr(args, "auto_joker_reorder", True)
                )
                auto_card_reorder = bool(
                    getattr(args, "auto_card_reorder", True)
                )
                if auto_joker_reorder and is_play_hand:
                    if not reordered_this_state:
                        native_reorder_plan = compute_joker_reorder(snapshot)
                        arithmetic_reorder_plan = compute_arithmetic_joker_reorder(
                            snapshot,
                            tracker=(
                                amber_acorn_tracker
                                if amber_acorn_tracker.is_active
                                else None
                            ),
                        )
                        if (
                            isinstance(arithmetic_reorder_plan, Mapping)
                            and arithmetic_reorder_plan.get("planner")
                            == "amber_acorn_belief"
                        ):
                            # Active Amber Acorn public deduction plan takes
                            # precedence over native/public arithmetic plans.
                            joker_reorder_plan = dict(arithmetic_reorder_plan)
                        else:
                            joker_reorder_plan = choose_joker_reorder_plan(
                                native_reorder_plan, arithmetic_reorder_plan
                            )
                        if not bool(joker_reorder_plan.get("available")):
                            joker_reorder_stats["joker_reorders_failed"] += 1
                            if joker_reorder_plan.get("error"):
                                print(
                                    "[balatrobot] joker reorder solver unavailable "
                                    f"(non-fatal, continuing PlayHand): "
                                    f"{joker_reorder_plan.get('error')}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                        elif bool(joker_reorder_plan.get("should_rearrange")):
                            print(
                                format_joker_reorder_log(joker_reorder_plan),
                                flush=True,
                            )
                            target_order = [
                                int(i) for i in joker_reorder_plan["target_order"]
                            ]
                            reorder_cmd = RPCCommand(
                                "rearrange", {"jokers": target_order}
                            )
                            joker_pre_commands.append(reorder_cmd)
                            if not args.dry_run:
                                joker_reorder_stats["joker_reorders_attempted"] += 1
                                reordered_this_state = True
                                last_reorder_state_fp = state_fp
                                applied_joker_target_order = list(target_order)
                        else:
                            joker_reorder_stats["joker_reorders_noop"] += 1
                    elif last_reorder_state_fp == state_fp:
                        # At most one rearrange attempt per hand/state.
                        joker_reorder_plan = None
                if auto_joker_reorder and auto_card_reorder and is_play_hand:
                    if not hand_reordered_this_state:
                        hand_view = (
                            state_sample.player_view
                            if state_sample is not None
                            else None
                        )
                        joker_target_for_view: list[int] | None = None
                        if (
                            isinstance(joker_reorder_plan, Mapping)
                            and bool(joker_reorder_plan.get("should_rearrange"))
                            and isinstance(
                                joker_reorder_plan.get("target_order"), (list, tuple)
                            )
                        ):
                            joker_target_for_view = [
                                int(i)
                                for i in joker_reorder_plan["target_order"]
                            ]
                        elif (
                            last_reorder_state_fp == state_fp
                            and applied_joker_target_order
                        ):
                            joker_target_for_view = list(
                                applied_joker_target_order
                            )
                        if joker_target_for_view is not None:
                            hand_view = apply_joker_order_to_player_view(
                                hand_view, joker_target_for_view
                            )
                        selected_play_indices = (
                            chosen_action[1]
                            if chosen_action
                            and len(chosen_action) > 1
                            and isinstance(chosen_action[1], (list, tuple))
                            else []
                        )
                        try:
                            hand_reorder_plan = compute_hand_reorder(
                                hand_view, selected_play_indices
                            )
                        except (KeyboardInterrupt, SystemExit):
                            raise
                        except BaseException as exc:  # noqa: BLE001 - fail-safe
                            hand_reorder_plan = {
                                "available": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "reason": "solver_error",
                                "should_rearrange": False,
                            }
                        if not bool(hand_reorder_plan.get("available")):
                            if hand_reorder_plan.get("error"):
                                hand_reorder_stats["hand_reorders_failed"] += 1
                                print(
                                    "[balatrobot] hand reorder solver unavailable "
                                    f"(non-fatal, continuing PlayHand): "
                                    f"{hand_reorder_plan.get('error')}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            else:
                                hand_reorder_stats["hand_reorders_noop"] += 1
                        elif bool(hand_reorder_plan.get("should_rearrange")):
                            print(
                                format_hand_reorder_log(hand_reorder_plan),
                                flush=True,
                            )
                            hand_target_order = [
                                int(i)
                                for i in hand_reorder_plan["target_order"]
                            ]
                            hand_reorder_cmd = RPCCommand(
                                "rearrange", {"hand": hand_target_order}
                            )
                            hand_pre_commands.append(hand_reorder_cmd)
                            if not args.dry_run:
                                hand_reorder_stats[
                                    "hand_reorders_attempted"
                                ] += 1
                                hand_reordered_this_state = True
                                last_hand_reorder_state_fp = state_fp
                        else:
                            hand_reorder_stats["hand_reorders_noop"] += 1
                    elif last_hand_reorder_state_fp == state_fp:
                        # At most one rearrange attempt per hand/state.
                        hand_reorder_plan = None
                if joker_pre_commands or hand_pre_commands:
                    display_commands = [
                        *joker_pre_commands,
                        *hand_pre_commands,
                        *commands,
                    ]
                    if not args.dry_run:
                        exec_commands = display_commands
                desc = describe_action(
                    chosen_action, snapshot, joker_reorder=joker_reorder_plan
                )
                action_est_score = _chosen_play_hand_estimate(
                    snapshot,
                    chosen_action,
                    fallback=decision.expected_score,
                    player_view=(
                        state_sample.player_view if state_sample is not None else None
                    ),
                )
                step_top_actions, step_selected_action = build_top_actions_and_selected(
                    decision,
                    snapshot,
                    chosen_action=chosen_action,
                    pimc_override=decision_is_pimc,
                    max_k=3,
                )
                # Pre-action HUD push: emit selected card highlights, top-3
                # probs, and p_win gauge immediately before action execution in
                # FSD and confirmed AUTO-PILOT modes (and dry-run / step).
                _apply_hud_decision_preview(
                    action=chosen_action,
                    desc=desc,
                    p_win_val=decision.p_win,
                    est_score_val=action_est_score,
                    snapshot_val=snapshot,
                    candidates_val=top_candidates,
                    top_actions_val=step_top_actions,
                    selected_action_val=step_selected_action,
                )
                last_target_source = str(target_telemetry["target_source"])
                last_target_mask = int(target_telemetry["target_mask"])
                last_inference_ms = inference_ms
                last_probe_ms = probe_ms
                last_subset_ms = subset_ms
                last_model_ms = model_ms
                last_pimc_ms = pimc_ms
                last_pimc_status = pimc_status
                if not args.dry_run:
                    pre_status = (
                        "PAUSED"
                        if paused
                        else ("DWELL" if last_dwell_active else "THINKING")
                    )
                    _emit_hud(pre_status, force=True)
                action_desc = _format_commands(display_commands)
                p_win_txt = (
                    f"{decision.p_win * 100.0:.1f}%"
                    if decision.p_win is not None
                    else "n/a"
                )
                line = (
                    f"[step {step}] {summary['phase']} ante={summary['ante']} "
                    f"round={summary['round']} $={summary['dollars']} "
                    f"hand={summary['hand_size']} p_win={p_win_txt} "
                    f"action={json.dumps(chosen_action)} label={desc['action_label']!r} "
                    f"rpc={action_desc} infer={inference_ms:.1f}ms "
                    f"gamestate_rpc={gamestate_rpc_ms:.1f}ms"
                )
                if str(chosen_action[0]) in ("PickPackCard", "UseConsumable") or target_telemetry["hand_targets"]:
                    line += (
                        f" hand_targets={json.dumps(target_telemetry['hand_targets'])}"
                        f" target_source={target_telemetry['target_source']}"
                        f" target_mask={target_telemetry['target_mask']}"
                    )
                if reroll_guard_info:
                    line += (
                        f" rerolls_this_shop={int(reroll_guard_info.get('rerolls_this_shop', 0))}"
                        f" reroll_guard_overridden={bool(reroll_guard_info.get('guard_overridden', False))}"
                    )
                if used_fallback:
                    line += f" fallback=({note})"
                if live_pimc_enabled:
                    line += f" pimc={pimc_ms:.1f}ms pimc_status={pimc_status}"
                print(line, flush=True)

                if args.dry_run:
                    hud_step += 1
                    _apply_hud_decision_preview(
                        action=chosen_action,
                        desc=desc,
                        p_win_val=decision.p_win,
                        est_score_val=action_est_score,
                        snapshot_val=snapshot,
                        candidates_val=top_candidates,
                        top_actions_val=step_top_actions,
                        selected_action_val=step_selected_action,
                    )
                    last_hand_targets = list(target_telemetry["hand_targets"])
                    last_target_source = str(target_telemetry["target_source"])
                    last_target_mask = int(target_telemetry["target_mask"])
                    last_rerolls_this_shop = int(
                        reroll_guard_info.get("rerolls_this_shop", 0)
                    )
                    last_reroll_guard_overridden = bool(
                        reroll_guard_info.get("guard_overridden", False)
                    )
                    last_inference_ms = inference_ms
                    last_probe_ms = probe_ms
                    last_subset_ms = subset_ms
                    last_model_ms = model_ms
                    last_pimc_ms = pimc_ms
                    last_pimc_status = pimc_status
                    last_rpc_ms = gamestate_rpc_ms
                    recent_actions = [last_action_label, *recent_actions][:3]
                    _emit_hud("PAUSED" if paused else "RUNNING")
                    _append_jsonl(
                        args.log_jsonl,
                        {
                            "timestamp": _utc_now(),
                            "step": step,
                            "poll_step": poll_step,
                            "state": summary,
                            "model_action": decision.action,
                            "action": chosen_action,
                            "method": commands[0].method,
                            "params": commands[0].params,
                            "commands": [
                                {"method": c.method, "params": c.params}
                                for c in display_commands
                            ],
                            "hand_targets": list(target_telemetry["hand_targets"]),
                            "target_source": target_telemetry["target_source"],
                            "target_mask": int(target_telemetry["target_mask"]),
                            "rerolls_this_shop": int(
                                reroll_guard_info.get("rerolls_this_shop", 0)
                            ),
                            "reroll_guard_overridden": bool(
                                reroll_guard_info.get("guard_overridden", False)
                            ),
                            "reroll_guard": reroll_guard_info,
                            "joker_reorder": joker_reorder_plan,
                            "joker_reorder_counters": dict(joker_reorder_stats),
                            "hand_reorder": hand_reorder_plan,
                            "hand_reorder_counters": dict(hand_reorder_stats),
                            "p_win": decision.p_win,
                            "inference_ms": round(inference_ms, 3),
                            "probe_ms": round(probe_ms, 3),
                            "subset_ms": round(subset_ms, 3),
                            "model_ms": round(model_ms, 3),
                            "rpc_ms": round(gamestate_rpc_ms, 3),
                            "gamestate_rpc_ms": _rounded_ms_or_none(
                                gamestate_rpc_ms
                            ),
                            "action_rpc_ms": 0.0,
                            "infer_ms": _rounded_ms_or_none(inference_ms),
                            **infer_metric_fields,
                            "step_total_ms": _rounded_ms_or_none(
                                _elapsed_ms(t_step0)
                            ),
                            "dry_run": True,
                            "fallback": used_fallback,
                            "fallback_note": note,
                            "last_deck": last_deck,
                            "last_stake": last_stake,
                            "repeat_last_run": repeat_last_run,
                            **_overlap_record_fields(
                                infer_with_pad_ms=infer_with_pad_ms
                            ),
                            **_live_physics_record_fields(policy),
                            **(
                                {
                                    "pimc_ms": round(pimc_ms, 3),
                                    "pimc_status": pimc_status,
                                }
                                if live_pimc_enabled
                                else {}
                            ),
                        },
                    )
                    _observe_committed_infer_latency(
                        stage="dry_run",
                        step_value=step,
                        ante_value=last_ante,
                        round_value=last_round,
                        infer_ms=inference_ms,
                        infer_with_pad_ms=infer_with_pad_ms,
                        dwell_pad_ms=infer_dwell_pad_ms,
                        snapshot_value=snapshot,
                        summary_value=summary,
                        cold_start=infer_cold_start,
                        passes_for_step=infer_passes_for_step,
                        first_pass_ms=infer_first_pass_ms,
                    )
                    if live_log is not None:
                        live_log.write_step(
                            **_live_log_step_fields(
                                step=step,
                                snapshot=snapshot,
                                summary=summary,
                                p_win=decision.p_win,
                                action=chosen_action,
                                est_score=action_est_score,
                                pimc_ms=pimc_ms,
                                pimc_status=pimc_status,
                                infer_ms=inference_ms,
                                infer_with_pad_ms=infer_with_pad_ms,
                                infer_cold_start=infer_cold_start,
                                infer_passes_for_step=infer_passes_for_step,
                                infer_first_pass_ms=infer_first_pass_ms,
                                infer_first_pass_with_pad_ms=(
                                    infer_first_pass_with_pad_ms
                                ),
                                gamestate_rpc_ms=gamestate_rpc_ms,
                                action_rpc_ms=0.0,
                                step_total_ms=_elapsed_ms(t_step0),
                            )
                        )
                    print("[balatrobot] dry-run complete; no action RPC sent.")
                    action_succeeded = True
                    break

                pack_uncertain_info = pack_timeout_uncertain.get(str(state_fp))
                if (
                    pack_uncertain_info is not None
                    and not args.dry_run
                    and any(c.method == "pack" for c in exec_commands)
                ):
                    attempts = int(pack_uncertain_info.get("blocked_attempts", 0)) + 1
                    pack_uncertain_info["blocked_attempts"] = attempts
                    now_mono = time.monotonic()
                    last_log = float(pack_uncertain_info.get("last_log_at", 0.0) or 0.0)
                    if attempts == 1 or (now_mono - last_log) >= 1.0:
                        pack_uncertain_info["last_log_at"] = now_mono
                        print(
                            "[balatrobot] pack timeout unresolved (state unchanged); "
                            "refusing to resend mutating pack RPC, read-only reconciling "
                            f"(attempt {attempts}/{PACK_TIMEOUT_RECONCILE_MAX_ATTEMPTS}, "
                            f"action={json.dumps(chosen_action)})",
                            file=sys.stderr,
                            flush=True,
                        )
                    if attempts > PACK_TIMEOUT_RECONCILE_MAX_ATTEMPTS:
                        print(
                            "[balatrobot] pack timeout still unresolved after "
                            f"{PACK_TIMEOUT_RECONCILE_MAX_ATTEMPTS} read-only reconcile "
                            "re-checks; exiting safely without resending mutating pack RPC",
                            file=sys.stderr,
                            flush=True,
                        )
                        exit_code = 1
                        pack_timeout_reconcile_exhausted = True
                        break
                    inv_pack = getattr(
                        live_state_source, "invalidate_cached_view", None
                    )
                    if callable(inv_pack):
                        with contextlib.suppress(Exception):
                            inv_pack()
                    time.sleep(PACK_TIMEOUT_RETRY_WAIT_S)
                    break

                if args.mode == "step":
                    try:
                        answer = input("Press Enter to execute (q + Enter to quit): ")
                    except (EOFError, KeyboardInterrupt):
                        print("\n[balatrobot] step aborted; exiting safely.")
                        return exit_code
                    if answer.strip().lower() in ("q", "quit", "exit"):
                        print("[balatrobot] quit requested; exiting safely.")
                        return exit_code

                t_act0 = time.perf_counter()
                old_action_phase = str(phase_now)
                old_action_state_fp = str(state_fp)
                action_transition_reconciled = False
                action_transition_reconcile_polls = 0
                reconciled_sample: Any = None
                reconciled_snapshot: Mapping[str, Any] | None = None
                reconciled_source = STATE_SOURCE_EXPORTER
                skip_invalidate_after_reconcile = False
                refusal_error: str | None = None
                transport_error: str | None = None
                transport_recoverable = False
                transition_wait_error: str | None = None
                pack_timeout_reconcile_deferred = False
                ui_retry_retries_used = 0
                ui_retry_events: list[dict[str, Any]] = []
                ui_retry_error_class: str | None = None
                ui_retry_exhausted = False
                ui_retry_last_error: str | None = None
                carried_ui_retry = (
                    pending_ui_retry
                    if used_fallback and pending_ui_retry is not None
                    else None
                )
                ui_retry_max_attempts = ui_retry_max_retries + 1
                _set_hud_busy_status("ANIMATING")
                if chosen_action and action_barrier.is_ready:
                    action_barrier.begin_dispatch(
                        str(chosen_action[0]), snapshot, state_fsd_meta
                    )
                joker_rearrange_failed_this_dispatch = False
                for cmd in exec_commands:
                    is_reorder_cmd = (
                        cmd.method == "rearrange"
                        and isinstance(cmd.params, Mapping)
                        and "jokers" in cmd.params
                    )
                    is_hand_reorder_cmd = (
                        cmd.method == "rearrange"
                        and isinstance(cmd.params, Mapping)
                        and "hand" in cmd.params
                    )
                    if is_hand_reorder_cmd and joker_rearrange_failed_this_dispatch:
                        hand_reorder_stats["hand_reorders_failed"] += 1
                        if isinstance(hand_reorder_plan, dict):
                            hand_reorder_plan["skipped_after_joker_failure"] = True
                        print(
                            "[balatrobot] skipping hand rearrange after joker "
                            "rearrange failure (non-fatal, continuing PlayHand)",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    while True:
                        call_attempt = ui_retry_retries_used + 1
                        t_cmd0 = time.perf_counter()
                        action_call_timeout: float | None = None
                        try:
                            if cmd.method == "cash_out":
                                cash_out_sent_keys.add((last_ante, last_round))
                            action_call_timeout = _bounded_action_call_timeout_s(
                                client,
                                cmd.method,
                                cmd.params,
                                default_timeout_s=float(args.timeout_s),
                                fsd_meta=state_fsd_meta,
                            )
                            dispatch_action_command(
                                client,
                                cmd.method,
                                cmd.params,
                                timeout=action_call_timeout,
                            )
                        except (
                            BalatroBotRPCError,
                            ActionRefusalError,
                            ActionValidationError,
                        ) as exc:
                            ui_class = classify_transient_ui_error(exc)
                            blind_transition_error = (
                                ui_class is not None
                                and is_blind_transition_error(exc)
                            )
                            error_name = str(getattr(exc, "error_name", "") or "")
                            error_code = getattr(exc, "code", None)
                            if cmd.method == "cash_out" and (
                                ui_class is not None
                                or error_name.strip().upper()
                                in {"BAD_REQUEST", "INVALID_STATE", "NOT_ALLOWED"}
                                or (
                                    isinstance(error_code, int)
                                    and error_code in {-32001, -32002, -32003}
                                )
                            ):
                                cash_out_sent_keys.discard((last_ante, last_round))
                            if ui_class is not None:
                                ui_retry_error_class = ui_class
                                ui_retry_last_error = f"{type(exc).__name__}: {exc}"
                                if (
                                    ui_retry_retries_used < ui_retry_max_retries
                                    and not blind_transition_error
                                ):
                                    ui_retry_retries_used += 1
                                    wait_ms = ui_retry_wait_ms
                                    event = {
                                        "attempt": call_attempt,
                                        "max_attempts": ui_retry_max_attempts,
                                        "error_class": ui_class,
                                        "wait_ms": wait_ms,
                                        "retried_action": list(chosen_action),
                                        "method": cmd.method,
                                        "outcome": "retry",
                                        "error": ui_retry_last_error,
                                    }
                                    ui_retry_events.append(event)
                                    print(
                                        f"[UI_RETRY] action={json.dumps(chosen_action)} "
                                        f"method={cmd.method} attempt={call_attempt}/"
                                        f"{ui_retry_max_attempts} error_class={ui_class} "
                                        f"wait_ms={wait_ms:.1f} outcome=retry "
                                        f"error={ui_retry_last_error}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    if wait_ms > 0:
                                        time.sleep(wait_ms / 1000.0)
                                    continue
                                ui_retry_exhausted = True
                                event = {
                                    "attempt": call_attempt,
                                    "max_attempts": ui_retry_max_attempts,
                                    "error_class": ui_class,
                                    "wait_ms": 0.0,
                                    "retried_action": list(chosen_action),
                                    "method": cmd.method,
                                    "outcome": "exhausted",
                                    "error": ui_retry_last_error,
                                }
                                ui_retry_events.append(event)
                                print(
                                    f"[UI_RETRY] action={json.dumps(chosen_action)} "
                                    f"method={cmd.method} attempt={call_attempt}/"
                                    f"{ui_retry_max_attempts} error_class={ui_class} "
                                    f"wait_ms=0.0 outcome=exhausted "
                                    f"error={ui_retry_last_error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            if is_reorder_cmd:
                                joker_reorder_stats["joker_reorders_failed"] += 1
                                joker_rearrange_failed_this_dispatch = True
                                print(
                                    "[balatrobot] joker rearrange refused "
                                    f"(non-fatal, continuing PlayHand): {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            if is_hand_reorder_cmd:
                                hand_reorder_stats["hand_reorders_failed"] += 1
                                print(
                                    "[balatrobot] hand rearrange refused "
                                    f"(non-fatal, continuing PlayHand): {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            if _is_not_allowed_refusal(exc):
                                _record_denied_consumable_action(
                                    denied_consumable_actions, chosen_action
                                )
                            refusal_error = f"{type(exc).__name__}: {exc}"
                            if blind_transition_error:
                                # Transition race (select/skip before blind is on
                                # deck): do not mark the action permanently rejected
                                # or promote to ACTION_DEADLOCK; bounded backoff then
                                # re-poll the public state, with a deterministic
                                # repetition breaker below.
                                transition_wait_error = refusal_error
                                print(
                                    "[balatrobot] transient transition error "
                                    f"(same_epoch_refusals="
                                    f"{action_barrier.same_epoch_refusals + 1}/"
                                    f"{action_barrier.max_same_epoch_refusals}, "
                                    f"retry next poll, no deadlock): "
                                    f"{json.dumps(chosen_action)} -> {refusal_error}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            _anomaly_call(
                                "observe_refusal",
                                chosen_action,
                                refusal_error,
                                step=step,
                                ante=last_ante,
                                round=last_round,
                                snapshot=snapshot,
                                summary=summary,
                            )
                            print(
                                f"[balatrobot] action refused (non-fatal): "
                                f"{json.dumps(chosen_action)} -> {refusal_error}",
                                file=sys.stderr,
                                flush=True,
                            )
                            break
                        except (
                            BalatroBotTransportError,
                            BalatroBotProtocolError,
                            ActionTransportError,
                            ActionProtocolError,
                        ) as exc:
                            transport_class = classify_rpc_error(exc)
                            if is_reorder_cmd:
                                joker_reorder_stats["joker_reorders_failed"] += 1
                                joker_rearrange_failed_this_dispatch = True
                                print(
                                    "[balatrobot] joker rearrange transport/protocol failed "
                                    f"(non-fatal, continuing PlayHand): {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            if is_hand_reorder_cmd:
                                hand_reorder_stats["hand_reorders_failed"] += 1
                                print(
                                    "[balatrobot] hand rearrange transport/protocol failed "
                                    f"(non-fatal, continuing PlayHand): {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            if _is_pack_timeout_transport_error(exc, cmd.method):
                                _anomaly_call(
                                    "observe_transport_error",
                                    exc,
                                    error_class=transport_class,
                                    step=step,
                                    ante=last_ante,
                                    round=last_round,
                                    snapshot=snapshot,
                                    summary=summary,
                                )
                                pack_recovered = False
                                last_probe_phase = str(phase_now)
                                inv_probe = getattr(
                                    live_state_source, "invalidate_cached_view", None
                                )
                                if callable(inv_probe):
                                    with contextlib.suppress(Exception):
                                        inv_probe()
                                for probe_idx in range(PACK_TIMEOUT_PROBE_ATTEMPTS):
                                    if PACK_TIMEOUT_RETRY_WAIT_S > 0.0:
                                        time.sleep(PACK_TIMEOUT_RETRY_WAIT_S)
                                    _sync_hud_control()
                                    _heartbeat_tick()
                                    try:
                                        probe_gs = client.gamestate()
                                        _note_rpc_success()
                                        _anomaly_call("observe_rpc_success")
                                        probe_snapshot, _probe_mask = (
                                            state_translator.translate(probe_gs)
                                        )
                                    except Exception as probe_exc:  # noqa: BLE001
                                        last_probe_phase = "probe_error"
                                        print(
                                            "[balatrobot] pack timeout grace probe "
                                            f"{probe_idx + 1}/{PACK_TIMEOUT_PROBE_ATTEMPTS} "
                                            f"failed: {type(probe_exc).__name__}: {probe_exc}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        continue
                                    last_probe_phase = str(
                                        probe_snapshot.get("phase") or ""
                                    )
                                    probe_fp = _gamestate_fingerprint(probe_snapshot)
                                    if (
                                        probe_fp != state_fp
                                        or last_probe_phase != str(phase_now)
                                        or (
                                            str(phase_now) == "pack_opening"
                                            and last_probe_phase != "pack_opening"
                                        )
                                    ):
                                        pack_recovered = True
                                        print(
                                            "[balatrobot] action transport timeout "
                                            f"auto-recovered on pack timeout grace: "
                                            f"{type(exc).__name__}: {exc} -> "
                                            f"phase={last_probe_phase}; continuing",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                        break
                                if pack_recovered:
                                    transport_error = None
                                    break
                                # P0: NEVER resend a mutating `pack` RPC after a
                                # timeout/SLOW_RPC. Read-only probes were
                                # inconclusive -> defer to safe re-evaluation
                                # loop with a same-state replay guard.
                                pack_timeout_uncertain[str(state_fp)] = {
                                    "method": cmd.method,
                                    "phase": str(phase_now),
                                    "last_probe_phase": last_probe_phase,
                                    "blocked_attempts": 0,
                                    "last_log_at": 0.0,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                                pack_timeout_reconcile_deferred = True
                                transport_recoverable = False
                                transport_error = (
                                    f"{type(exc).__name__}: {exc} "
                                    "(pack timeout unresolved; mutating retry "
                                    "suppressed, read-only reconcile)"
                                )
                                print(
                                    "[balatrobot] pack timeout unresolved "
                                    f"(phase={last_probe_phase}, method={cmd.method}); "
                                    "refusing to resend mutating pack RPC; "
                                    "switching to read-only reconcile re-evaluation",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                break
                            if (
                                cmd.method in ACTION_TRANSITION_ACK_METHODS
                                and _is_action_ack_timeout_error(exc)
                            ):
                                timed_out_mutation = {
                                    "method": cmd.method,
                                    "old_phase": str(old_action_phase),
                                    "old_fp": str(old_action_state_fp),
                                }
                                effective_ack_timeout = float(
                                    action_call_timeout
                                    if action_call_timeout is not None
                                    else args.timeout_s
                                )
                                # Full-timeout RPC already consumed its socket
                                # timeout; grant a bounded post-timeout
                                # reconcile window for settled proof rather
                                # than an already-expired absolute deadline.
                                reconcile_cap_s = float(
                                    ACTION_TRANSITION_RECONCILE_MAX_S
                                )
                                if not isinstance(state_fsd_meta, Mapping):
                                    reconcile_cap_s = min(
                                        reconcile_cap_s,
                                        float(NO_META_RECONCILE_MAX_S),
                                    )
                                reconcile_deadline = time.perf_counter() + min(
                                    float(args.timeout_s),
                                    reconcile_cap_s,
                                )
                                call_elapsed_s = time.perf_counter() - t_cmd0
                                immediate_error = call_elapsed_s < max(
                                    0.0,
                                    effective_ack_timeout
                                    * float(ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION),
                                )
                                reconciled = False
                                reconciled_phase = ""
                                reconciled_elapsed_ms = 0.0
                                if not immediate_error:
                                    while True:
                                        action_transition_reconcile_polls += 1
                                        _sync_hud_control()
                                        _heartbeat_tick()
                                        if paused:
                                            # F8 HUD pause during reconcile:
                                            # never promote/dispatch; pause the
                                            # deadline while waiting for resume.
                                            hold_wait_s = float(
                                                ACTION_TRANSITION_RECONCILE_POLL_S
                                            )
                                            threading.Event().wait(hold_wait_s)
                                            reconcile_deadline += hold_wait_s
                                            continue
                                        probe_sample: Any = None
                                        probe_reason: str | None = None
                                        _probe_src: str | None = None
                                        try:
                                            if (
                                                str(
                                                    getattr(
                                                        args,
                                                        "state_source",
                                                        STATE_SOURCE_BALATROBOT,
                                                    )
                                                )
                                                == STATE_SOURCE_EXPORTER
                                            ):
                                                exporter_probe = getattr(
                                                    live_state_source,
                                                    "_exporter_sample",
                                                    None,
                                                )
                                                if callable(exporter_probe):
                                                    (
                                                        probe_sample,
                                                        probe_reason,
                                                        _probe_src,
                                                    ) = exporter_probe(
                                                        receive_timeout_s=ACTION_TRANSITION_RECONCILE_POLL_S,
                                                        allow_cached_replay=False,
                                                    )
                                                    if probe_sample is None and (
                                                        "receiver is not started"
                                                        in str(probe_reason or "")
                                                    ):
                                                        probe_sample = (
                                                            live_state_source.fetch()
                                                        )
                                                else:
                                                    probe_sample = (
                                                        live_state_source.fetch()
                                                    )
                                            else:
                                                probe_sample = live_state_source.fetch()
                                        except Exception:  # noqa: BLE001
                                            probe_sample = None
                                        if probe_sample is not None:
                                            probe_meta_for_hold = _sample_fsd_meta(
                                                probe_sample
                                            )
                                            probe_snapshot_raw = getattr(
                                                probe_sample, "snapshot", None
                                            )
                                            probe_gamestate_raw = getattr(
                                                probe_sample, "gamestate", None
                                            )
                                            probe_phase_for_hold = str(
                                                (
                                                    probe_snapshot_raw.get("phase")
                                                    if isinstance(
                                                        probe_snapshot_raw, Mapping
                                                    )
                                                    else None
                                                )
                                                or (
                                                    probe_gamestate_raw.get("state")
                                                    if isinstance(
                                                        probe_gamestate_raw, Mapping
                                                    )
                                                    else ""
                                                )
                                                or ""
                                            ).lower()
                                            if (
                                                _overlay_hold_reason(
                                                    probe_meta_for_hold,
                                                    probe_phase_for_hold,
                                                    None,
                                                )
                                                is not None
                                                or bool(
                                                    getattr(
                                                        probe_sample,
                                                        "hold_untrusted",
                                                        False,
                                                    )
                                                )
                                            ):
                                                hold_wait_s = float(
                                                    ACTION_TRANSITION_RECONCILE_POLL_S
                                                )
                                                threading.Event().wait(hold_wait_s)
                                                reconcile_deadline += hold_wait_s
                                                continue
                                            probe_snapshot = getattr(
                                                probe_sample, "snapshot", None
                                            )
                                            if not isinstance(
                                                probe_snapshot, Mapping
                                            ):
                                                probe_gs = getattr(
                                                    probe_sample, "gamestate", None
                                                )
                                                if isinstance(probe_gs, Mapping):
                                                    try:
                                                        probe_snapshot, _ = (
                                                            state_translator.translate(
                                                                probe_gs
                                                            )
                                                        )
                                                    except Exception:  # noqa: BLE001
                                                        probe_snapshot = None
                                            if isinstance(probe_snapshot, Mapping):
                                                reconciled_phase = str(
                                                    probe_snapshot.get("phase") or ""
                                                )
                                                if _action_transition_observed(
                                                    old_action_phase,
                                                    old_action_state_fp,
                                                    probe_sample,
                                                    method=cmd.method,
                                                    snapshot=probe_snapshot,
                                                ):
                                                    reconciled = True
                                                    reconciled_sample = probe_sample
                                                    reconciled_snapshot = probe_snapshot
                                                    reconciled_source = str(
                                                        _probe_src
                                                        or getattr(
                                                            probe_sample,
                                                            "source",
                                                            STATE_SOURCE_EXPORTER,
                                                        )
                                                    )
                                                    reconciled_elapsed_ms = (
                                                        time.perf_counter() - t_cmd0
                                                    ) * 1000.0
                                                    break
                                        remaining_s = (
                                            reconcile_deadline - time.perf_counter()
                                        )
                                        if remaining_s <= 0.0:
                                            break
                                        sleep_s = min(
                                            float(
                                                ACTION_TRANSITION_RECONCILE_POLL_S
                                            ),
                                            remaining_s,
                                        )
                                        if sleep_s > 0.0:
                                            threading.Event().wait(sleep_s)
                                if reconciled:
                                    # Promote the barrier only after the
                                    # settled proof and barrier release agree.
                                    if reconciled_sample is not None:
                                        rec_obs_local = (
                                            reconciled_snapshot
                                            if isinstance(
                                                reconciled_snapshot, Mapping
                                            )
                                            else getattr(
                                                reconciled_sample,
                                                "snapshot",
                                                None,
                                            )
                                        )
                                        if not isinstance(rec_obs_local, Mapping):
                                            rec_obs_local = getattr(
                                                reconciled_sample,
                                                "gamestate",
                                                None,
                                            )
                                        rec_meta_local = _sample_fsd_meta(
                                            reconciled_sample
                                        )
                                        if (
                                            action_barrier.state
                                            is BarrierState.DISPATCHING
                                        ):
                                            action_barrier.mark_dispatched()
                                        action_barrier.observe(
                                            rec_obs_local,
                                            rec_meta_local,
                                            source=reconciled_source,
                                        )
                                        if (
                                            action_barrier.state
                                            is BarrierState.IDLE_READY
                                            and getattr(
                                                reconciled_sample,
                                                "source",
                                                None,
                                            )
                                            == STATE_SOURCE_EXPORTER
                                            and getattr(
                                                reconciled_sample,
                                                "player_view",
                                                None,
                                            )
                                            is not None
                                        ):
                                            commit_fn_local = getattr(
                                                live_state_source,
                                                "_commit_exporter_sample",
                                                None,
                                            )
                                            if callable(commit_fn_local):
                                                commit_fn_local(
                                                    reconciled_sample,
                                                    reconciled_source,
                                                )
                                                skip_invalidate_after_reconcile = (
                                                    True
                                                )
                                    if action_barrier.state is not BarrierState.IDLE_READY:
                                        reconciled = False
                                if reconciled:
                                    timed_out_mutation = None
                                    _note_rpc_success()
                                    _anomaly_call("observe_rpc_success")
                                    action_transition_reconciled = True
                                    transport_error = None
                                    print(
                                        "[balatrobot] action ack timeout auto-recovered "
                                        f"on public transition: method={cmd.method!r} "
                                        f"from_phase={old_action_phase} "
                                        f"to_phase={reconciled_phase} "
                                        f"elapsed_ms={reconciled_elapsed_ms:.3f} "
                                        f"polls={action_transition_reconcile_polls}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    break
                            transport_recoverable = isinstance(
                                exc,
                                (BalatroBotTransportError, ActionTransportError),
                            )
                            transport_error = (
                                f"{type(exc).__name__}: {exc} "
                                f"(error_class={transport_class})"
                            )
                            _anomaly_call(
                                "observe_transport_error",
                                exc,
                                error_class=transport_class,
                                step=step,
                                ante=last_ante,
                                round=last_round,
                                snapshot=snapshot,
                                summary=summary,
                            )
                            print(
                                f"[balatrobot] action transport failed: {transport_error}",
                                file=sys.stderr,
                                flush=True,
                            )
                            break
                        else:
                            _note_rpc_success()
                            _anomaly_call("observe_rpc_success")
                            if is_reorder_cmd:
                                joker_reorder_stats["joker_reorders_succeeded"] += 1
                                if (
                                    isinstance(joker_reorder_plan, Mapping)
                                    and joker_reorder_plan.get("planner")
                                    == "amber_acorn_belief"
                                ):
                                    amber_acorn_tracker.apply_reorder(
                                        [
                                            int(i)
                                            for i in (
                                                joker_reorder_plan.get("target_order")
                                                or []
                                            )
                                        ]
                                    )
                            elif is_hand_reorder_cmd:
                                hand_reorder_stats["hand_reorders_succeeded"] += 1
                            if ui_retry_retries_used > 0:
                                success_event = {
                                    "attempt": call_attempt,
                                    "max_attempts": ui_retry_max_attempts,
                                    "error_class": ui_retry_error_class,
                                    "wait_ms": 0.0,
                                    "retried_action": list(chosen_action),
                                    "method": cmd.method,
                                    "outcome": "succeeded",
                                    "error": None,
                                }
                                ui_retry_events.append(success_event)
                                print(
                                    f"[UI_RETRY] action={json.dumps(chosen_action)} "
                                    f"method={cmd.method} attempt={call_attempt}/"
                                    f"{ui_retry_max_attempts} "
                                    f"error_class={ui_retry_error_class} wait_ms=0.0 "
                                    "outcome=succeeded",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            break
                    # Multi-command actions (BuyAndUse = [buy, use]) must stop
                    # before executing any later RPC command once a command fails.
                    if refusal_error is not None or transport_error is not None:
                        break
                _set_hud_busy_status(None)
                action_rpc_ms = (time.perf_counter() - t_act0) * 1000.0
                _anomaly_call(
                    "observe_step",
                    step=step,
                    ante=last_ante,
                    round=last_round,
                    action_rpc_ms=action_rpc_ms,
                    snapshot=snapshot,
                    summary=summary,
                )
                total_rpc_ms = gamestate_rpc_ms + action_rpc_ms
                ui_retry_telemetry: dict[str, Any] | None = None
                if carried_ui_retry is not None or ui_retry_events:
                    combined_events = list(ui_retry_events)
                    if carried_ui_retry is not None:
                        combined_events = [
                            *list(carried_ui_retry.get("events") or []),
                            *combined_events,
                        ]
                    if carried_ui_retry is not None:
                        retried_action = list(
                            carried_ui_retry.get("retried_action")
                            or chosen_action
                        )
                        eventual_outcome = (
                            "fallback"
                            if not refusal_error and not transport_error
                            else "fallback_failed"
                        )
                        total_attempts = int(
                            carried_ui_retry.get("attempts", 0)
                        ) + ui_retry_retries_used
                        total_retries = int(
                            carried_ui_retry.get("retries", 0)
                        ) + ui_retry_retries_used
                        error_class = (
                            ui_retry_error_class
                            or carried_ui_retry.get("error_class")
                        )
                    else:
                        retried_action = list(chosen_action)
                        if transport_error is not None:
                            eventual_outcome = "transport_error"
                        elif refusal_error is not None and ui_retry_exhausted:
                            eventual_outcome = "exhausted"
                        elif refusal_error is not None:
                            eventual_outcome = "permanent_error"
                        else:
                            eventual_outcome = "succeeded_after_retry"
                        total_attempts = ui_retry_retries_used + 1
                        total_retries = ui_retry_retries_used
                        error_class = ui_retry_error_class
                    ui_retry_telemetry = {
                        "retried_action": retried_action,
                        "attempts": int(total_attempts),
                        "attempt_count": int(total_attempts),
                        "retries": int(total_retries),
                        "max_retries": int(ui_retry_max_retries),
                        "error_class": error_class,
                        "wait_ms": float(ui_retry_wait_ms),
                        "events": combined_events,
                        "eventual_outcome": eventual_outcome,
                        "outcome": eventual_outcome,
                        "fallback_action": (
                            list(chosen_action)
                            if carried_ui_retry is not None
                            else None
                        ),
                    }
                recv_timing = (
                    step_recv_timing
                    if step_recv_timing
                    else getattr(live_state_source, "last_recv_timing", None)
                )
                rt_map = recv_timing if isinstance(recv_timing, Mapping) else {}
                fsd_meta_map = (
                    state_fsd_meta if isinstance(state_fsd_meta, Mapping) else {}
                )
                t1_recv_wait = _opt_nonneg_ms(rt_map.get("recv_wait_ms"))
                t1_json_parse = _opt_nonneg_ms(rt_map.get("json_parse_ms"))
                t1_translate = _opt_nonneg_ms(rt_map.get("translate_ms"))
                t1_resync = _opt_nonneg_ms(rt_map.get("resync_ms"))
                if any(
                    v is not None
                    for v in (t1_recv_wait, t1_json_parse, t1_translate, t1_resync)
                ):
                    t1_rpc_pure = round(
                        (t1_recv_wait or 0.0)
                        + (t1_json_parse or 0.0)
                        + (t1_translate or 0.0)
                        + (t1_resync or 0.0),
                        3,
                    )
                else:
                    t1_rpc_pure = _opt_nonneg_ms(
                        max(0.0, gamestate_rpc_ms - last_poll_sleep_ms)
                    )
                pt_map: Mapping[str, Any] = (
                    policy_timing if isinstance(policy_timing, Mapping) else {}
                )
                if not pt_map and isinstance(overlap_payload_cache, Mapping):
                    cached_pt = overlap_payload_cache.get("policy_timing")
                    if isinstance(cached_pt, Mapping):
                        pt_map = cached_pt
                t2_encode = _opt_nonneg_ms(pt_map.get("encode_ms"))
                t2_mask = _opt_nonneg_ms(pt_map.get("mask_ms"))
                t2_boss = _opt_nonneg_ms(pt_map.get("boss_impact_ms"))
                t2_cand = _opt_nonneg_ms(pt_map.get("candidate_extract_ms"))
                t2_model = _opt_nonneg_ms(model_ms)
                t2_policy_pure = round(
                    _safe_nonneg_ms(probe_ms)
                    + _safe_nonneg_ms(subset_ms)
                    + (t2_boss or 0.0)
                    + (t2_encode or 0.0)
                    + (t2_mask or 0.0)
                    + (t2_model or 0.0),
                    3,
                )
                t3_compute = _opt_nonneg_ms(
                    last_overlap_extra.get("overlap_pimc_compute_ms")
                    if last_overlap_extra
                    else (pimc_ms if live_pimc_enabled else None)
                )
                t3_call = _opt_nonneg_ms(
                    last_overlap_extra.get("overlap_pimc_call_ms")
                )
                t3_stall = _opt_nonneg_ms(
                    last_overlap_extra.get("overlap_pimc_unhidden_stall_ms")
                    if "overlap_pimc_unhidden_stall_ms" in last_overlap_extra
                    else (
                        last_overlap_extra.get("overlap_pimc_join_wait_ms")
                        if last_overlap_extra
                        else None
                    )
                )
                t3_lock_wait = _opt_nonneg_ms(
                    last_overlap_extra.get("overlap_pimc_lock_wait_ms")
                )
                t3_pending = _opt_nonneg_ms(
                    last_overlap_extra.get("overlap_pimc_pending_elapsed_ms")
                )
                t3_fb_reason = str(
                    last_overlap_extra.get("overlap_pimc_fallback_reason") or ""
                )
                t3_is_fb = bool(
                    t3_fb_reason
                    or str(last_overlap_pimc_status).startswith("fallback")
                )
                t3_is_deadline = any(
                    tok in t3_fb_reason
                    for tok in ("timeout", "exhausted", "deadline")
                )
                barrier_t = getattr(action_barrier, "last_timing", None)
                bt_map = barrier_t if isinstance(barrier_t, Mapping) else {}
                ui_wait_val = (
                    float(ui_retry_telemetry.get("wait_ms", ui_retry_wait_ms))
                    if ui_retry_telemetry is not None
                    else 0.0
                )
                t4_rpc_ack = round(max(0.0, action_rpc_ms - ui_wait_val), 3)
                tier_fields: dict[str, Any] = {
                    "t1_rpc_ms": t1_rpc_pure,
                    "t1_lua_export_ms": _opt_nonneg_ms(fsd_meta_map.get("export_ms")),
                    "t1_lua_send_ms": _opt_nonneg_ms(fsd_meta_map.get("send_ms")),
                    "t1_recv_wait_ms": t1_recv_wait,
                    "t1_json_parse_ms": t1_json_parse,
                    "t1_adapter_translate_ms": t1_translate,
                    "t1_resync_ms": t1_resync,
                    "t1_poll_sleep_ms": round(last_poll_sleep_ms, 3),
                    "t1_source": str(rt_map.get("source") or sample_src),
                    "t2_policy_ms": t2_policy_pure,
                    "t2_encode_ms": t2_encode,
                    "t2_model_ms": t2_model,
                    "t2_mask_ms": t2_mask,
                    "t2_boss_impact_ms": t2_boss,
                    "t2_candidate_extract_ms": t2_cand,
                    "t3_pimc_compute_ms": t3_compute,
                    "t3_pimc_call_ms": t3_call,
                    "t3_pimc_stall_ms": t3_stall,
                    "t3_pimc_lock_wait_ms": t3_lock_wait,
                    "t3_pimc_dwell_pad_ms": round(
                        _safe_nonneg_ms(last_dwell_pad_ms), 3
                    ),
                    "t3_pimc_pending_elapsed_ms": t3_pending,
                    "t3_pimc_fallback": t3_is_fb,
                    "t3_pimc_deadline_exceeded": t3_is_deadline,
                    "t4_is_blind_boundary": bool(
                        bt_map.get(
                            "is_blind_boundary",
                            bool(
                                chosen_action
                                and str(chosen_action[0])
                                in ("SelectBlind", "SkipBlind")
                            ),
                        )
                    ),
                    "t4_pre_dispatch_hold_ms": _opt_nonneg_ms(
                        bt_map.get("pre_dispatch_hold_ms")
                    ),
                    "t4_debounce_sleep_ms": _opt_nonneg_ms(
                        bt_map.get("debounce_sleep_ms")
                    ),
                    "t4_rpc_ack_ms": t4_rpc_ack,
                    "t4_commit_ms": _opt_nonneg_ms(bt_map.get("commit_ms")),
                    "t4_settle_ms": _opt_nonneg_ms(bt_map.get("settle_ms")),
                    "t4_total_tempo_ms": _opt_nonneg_ms(
                        bt_map.get("total_tempo_ms")
                    ),
                    "t4_ui_retry_wait_ms": round(max(0.0, ui_wait_val), 3),
                }
                latency_tier_collector.record_step(tier_fields)
                _append_jsonl(
                    args.log_jsonl,
                    {
                        "timestamp": _utc_now(),
                        "step": step,
                        "poll_step": poll_step,
                        "state": summary,
                        "model_action": decision.action,
                        "action": chosen_action,
                        "action_label": desc["action_label"],
                        "method": commands[0].method,
                        "params": commands[0].params,
                        "commands": [
                            {"method": c.method, "params": c.params}
                            for c in exec_commands
                        ],
                        "hand_targets": list(target_telemetry["hand_targets"]),
                        "target_source": target_telemetry["target_source"],
                        "target_mask": int(target_telemetry["target_mask"]),
                        "rerolls_this_shop": int(
                            reroll_guard_info.get("rerolls_this_shop", 0)
                        ),
                        "reroll_guard_overridden": bool(
                            reroll_guard_info.get("guard_overridden", False)
                        ),
                        "reroll_guard": reroll_guard_info,
                        "joker_reorder": joker_reorder_plan,
                        "joker_reorder_counters": dict(joker_reorder_stats),
                        "hand_reorder": hand_reorder_plan,
                        "hand_reorder_counters": dict(hand_reorder_stats),
                        "p_win": decision.p_win,
                        "inference_ms": round(inference_ms, 3),
                        "probe_ms": round(probe_ms, 3),
                        "subset_ms": round(subset_ms, 3),
                        "model_ms": round(model_ms, 3),
                        "rpc_ms": round(total_rpc_ms, 3),
                        "gamestate_rpc_ms": _rounded_ms_or_none(gamestate_rpc_ms),
                        "action_rpc_ms": _rounded_ms_or_none(action_rpc_ms),
                        "infer_ms": _rounded_ms_or_none(inference_ms),
                        **infer_metric_fields,
                        "step_total_ms": _rounded_ms_or_none(
                            _elapsed_ms(t_step0)
                        ),
                        **tier_fields,
                        "dry_run": False,
                        "fallback": used_fallback,
                        "fallback_note": note,
                        "error": refusal_error or transport_error,
                        "action_transition_reconciled": bool(
                            action_transition_reconciled
                        ),
                        "action_transition_reconcile_polls": int(
                            action_transition_reconcile_polls
                        ),
                        "ui_retry": ui_retry_telemetry,
                        "ui_retry_attempts": int(
                            ui_retry_telemetry["attempts"]
                        )
                        if ui_retry_telemetry is not None
                        else 0,
                        "ui_retry_attempt_count": int(
                            ui_retry_telemetry["attempts"]
                        )
                        if ui_retry_telemetry is not None
                        else 0,
                        "ui_retry_error_class": (
                            ui_retry_telemetry.get("error_class")
                            if ui_retry_telemetry is not None
                            else None
                        ),
                        "ui_retry_action": (
                            list(
                                ui_retry_telemetry.get("retried_action")
                                or chosen_action
                            )
                            if ui_retry_telemetry is not None
                            else None
                        ),
                        "ui_retry_wait_ms": (
                            float(ui_retry_telemetry.get("wait_ms", ui_retry_wait_ms))
                            if ui_retry_telemetry is not None
                            else 0.0
                        ),
                        "ui_retry_outcome": (
                            ui_retry_telemetry.get("eventual_outcome")
                            if ui_retry_telemetry is not None
                            else None
                        ),
                        "wins": wins,
                        "losses": losses,
                        "last_deck": last_deck,
                        "last_stake": last_stake,
                        "repeat_last_run": repeat_last_run,
                        **_overlap_record_fields(
                            infer_with_pad_ms=infer_with_pad_ms
                        ),
                        **_live_physics_record_fields(policy),
                        **(
                            {
                                "pimc_ms": round(pimc_ms, 3),
                                "pimc_status": pimc_status,
                            }
                            if live_pimc_enabled
                            else {}
                        ),
                    },
                )
                if ui_retry_telemetry is not None:
                    pending_ui_retry = dict(ui_retry_telemetry)
                _observe_committed_infer_latency(
                    stage=(
                        "step_refusal"
                        if refusal_error is not None
                        else (
                            "step_transport_error"
                            if transport_error is not None
                            else "step"
                        )
                    ),
                    step_value=step,
                    ante_value=last_ante,
                    round_value=last_round,
                    infer_ms=inference_ms,
                    infer_with_pad_ms=infer_with_pad_ms,
                    dwell_pad_ms=infer_dwell_pad_ms,
                    snapshot_value=snapshot,
                    summary_value=summary,
                    cold_start=infer_cold_start,
                    passes_for_step=infer_passes_for_step,
                    first_pass_ms=infer_first_pass_ms,
                )
                if live_log is not None:
                    live_fields = _live_log_step_fields(
                        step=step,
                        snapshot=snapshot,
                        summary=summary,
                        p_win=decision.p_win,
                        action=chosen_action,
                        est_score=action_est_score,
                        pimc_ms=pimc_ms,
                        pimc_status=pimc_status,
                        infer_ms=inference_ms,
                        infer_with_pad_ms=infer_with_pad_ms,
                        infer_cold_start=infer_cold_start,
                        infer_passes_for_step=infer_passes_for_step,
                        infer_first_pass_ms=infer_first_pass_ms,
                        infer_first_pass_with_pad_ms=infer_first_pass_with_pad_ms,
                        gamestate_rpc_ms=gamestate_rpc_ms,
                        action_rpc_ms=action_rpc_ms,
                        step_total_ms=_elapsed_ms(t_step0),
                        extra_fields=tier_fields,
                    )
                    last_live_state = live_fields
                    if refusal_error is not None:
                        live_log.write_refusal(refusal_error, **live_fields)
                    elif transport_error is not None:
                        live_log.write_error(transport_error, **live_fields)
                    else:
                        live_log.write_step(**live_fields)
                if refusal_error is not None:
                    if action_barrier.state is BarrierState.DISPATCHING:
                        action_barrier.abort_dispatch(reason=refusal_error)
                    breaker_tripped = action_barrier.record_refusal(
                        snapshot,
                        state_fsd_meta,
                        source=sample_src,
                        action_kind=str(chosen_action[0]) if chosen_action else None,
                        reason=refusal_error,
                    )
                    if breaker_tripped:
                        resync_ok, resync_error = _resync_unprepared_blind_state()
                        if not resync_ok and resync_error:
                            print(
                                "[action-barrier] refusal breaker gamestate() "
                                f"resync failed: {resync_error}",
                                file=sys.stderr,
                                flush=True,
                            )
                        if transition_wait_error is not None:
                            now_mono = time.monotonic()
                            no_blind_resync_count += 1
                            cooldown_s = min(
                                NO_BLIND_ON_DECK_RESYNC_COOLDOWN_MAX_S,
                                NO_BLIND_ON_DECK_RESYNC_COOLDOWN_BASE_S
                                * float(no_blind_resync_count),
                            )
                            no_blind_refusal_cooldown_fp = state_fp
                            no_blind_refusal_cooldown_until = now_mono + cooldown_s
                            no_blind_refusal_last_log_at = now_mono
                            action_barrier.clear_pre_dispatch_hold()
                            tripped_n = action_barrier.max_same_epoch_refusals
                            print(
                                "[action-barrier] deterministic no-blind-on-deck "
                                "transition refusal repeated "
                                f"{tripped_n} times "
                                f"(action={json.dumps(chosen_action)}); "
                                f"resync_ok={resync_ok} bounded cooldown "
                                f"{cooldown_s:.2f}s "
                                f"(resync_count={no_blind_resync_count})",
                                file=sys.stderr,
                                flush=True,
                            )
                            _record_blind_wait(
                                "no_blind_on_deck_resync",
                                step=step,
                                summary=summary,
                                action=chosen_action,
                                reason="no_blind_on_deck",
                                source=sample_src,
                                snapshot=snapshot,
                                fsd_meta=state_fsd_meta,
                                refusal_count=tripped_n,
                                resync_count=no_blind_resync_count,
                                error=transition_wait_error,
                                resync_ok=resync_ok,
                                resync_error=resync_error,
                            )
                        time.sleep(REFUSAL_BREAKER_BACKOFF_S)
                        action_succeeded = False
                        break
                    if transition_wait_error is not None:
                        # Transient select/skip transition race: bounded backoff and
                        # re-poll next loop; never add to rejected_actions/deadlock.
                        backoff_s = min(
                            REFUSAL_BACKOFF_MAX_S,
                            max(
                                REFUSAL_BACKOFF_BASE_S * float(_attempt + 1),
                                ui_retry_wait_ms / 1000.0,
                            ),
                        )
                        if backoff_s > 0:
                            time.sleep(backoff_s)
                        action_succeeded = False
                        break
                    # Non-fatal RPC refusal: remember for this state and try next legal
                    # action after a short bounded backoff to avoid a hot-loop.
                    rejected_actions.add(_action_key(chosen_action))
                    backoff_s = min(
                        REFUSAL_BACKOFF_MAX_S,
                        REFUSAL_BACKOFF_BASE_S * float(_attempt + 1),
                    )
                    if backoff_s > 0:
                        time.sleep(backoff_s)
                    continue
                if transport_error is not None:
                    if (
                        action_barrier.state is BarrierState.DISPATCHING
                        and timed_out_mutation is None
                    ):
                        action_barrier.abort_dispatch(reason=transport_error)
                    if pack_timeout_reconcile_deferred:
                        # P0 safe re-evaluation loop: the timed-out mutating
                        # pack RPC is never replayed for the same public state.
                        action_succeeded = False
                        inv_deferred = getattr(
                            live_state_source, "invalidate_cached_view", None
                        )
                        if callable(inv_deferred):
                            with contextlib.suppress(Exception):
                                inv_deferred()
                        time.sleep(PACK_TIMEOUT_RETRY_WAIT_S)
                        continue
                    transport_failed = True
                    break

                if action_barrier.state is BarrierState.DISPATCHING:
                    action_barrier.mark_dispatched()
                    if reconciled_sample is not None:
                        rec_obs = (
                            reconciled_snapshot
                            if isinstance(reconciled_snapshot, Mapping)
                            else getattr(reconciled_sample, "snapshot", None)
                        )
                        if not isinstance(rec_obs, Mapping):
                            rec_obs = getattr(reconciled_sample, "gamestate", None)
                        rec_meta = _sample_fsd_meta(reconciled_sample)
                        action_barrier.observe(
                            rec_obs, rec_meta, source=reconciled_source
                        )
                        if (
                            action_barrier.state is BarrierState.IDLE_READY
                            and getattr(reconciled_sample, "source", None)
                            == STATE_SOURCE_EXPORTER
                            and getattr(reconciled_sample, "player_view", None)
                            is not None
                        ):
                            commit_fn = getattr(
                                live_state_source, "_commit_exporter_sample", None
                            )
                            if callable(commit_fn):
                                commit_fn(reconciled_sample, reconciled_source)
                                skip_invalidate_after_reconcile = True

                no_blind_resync_count = 0
                no_blind_refusal_cooldown_until = 0.0
                no_blind_refusal_cooldown_fp = None
                blind_precondition_cooldown_until = 0.0
                blind_precondition_cooldown_fp = None
                action_barrier.clear_pre_dispatch_hold()
                _note_rpc_success()
                _anomaly_call("observe_action_success", chosen_action)
                if (
                    isinstance(chosen_action, (list, tuple))
                    and chosen_action
                    and str(chosen_action[0]) == "PlayHand"
                ):
                    _anomaly_call(
                        "record_play_hand",
                        est_score=action_est_score,
                        chips_before=snapshot.get("chips"),
                        action=chosen_action,
                        snapshot=snapshot,
                        summary=summary,
                        step=step,
                        ante=last_ante,
                        round=last_round,
                    )
                amber_acorn_tracker.note_action(chosen_action, snapshot)
                # Action succeeded: update diegetic HUD state.
                hud_step += 1
                _apply_hud_decision_preview(
                    action=chosen_action,
                    desc=desc,
                    p_win_val=decision.p_win,
                    est_score_val=action_est_score,
                    snapshot_val=snapshot,
                    candidates_val=top_candidates,
                    top_actions_val=step_top_actions,
                    selected_action_val=step_selected_action,
                )
                last_hand_targets = list(target_telemetry["hand_targets"])
                last_target_source = str(target_telemetry["target_source"])
                last_target_mask = int(target_telemetry["target_mask"])
                last_rerolls_this_shop = int(
                    reroll_guard_info.get("rerolls_this_shop", 0)
                )
                last_reroll_guard_overridden = bool(
                    reroll_guard_info.get("guard_overridden", False)
                )
                last_inference_ms = inference_ms
                last_probe_ms = probe_ms
                last_subset_ms = subset_ms
                last_model_ms = model_ms
                last_pimc_ms = pimc_ms
                last_pimc_status = pimc_status
                last_rpc_ms = total_rpc_ms
                recent_actions = [last_action_label, *recent_actions][:3]
                # A successful action advances the run: never replay the
                # pre-action cached exporter view on the next poll (unless
                # ack-timeout reconciliation just committed the verified
                # post-action settled Exporter view above).
                if not skip_invalidate_after_reconcile:
                    invalidate_cached = getattr(
                        live_state_source, "invalidate_cached_view", None
                    )
                    if callable(invalidate_cached):
                        try:
                            invalidate_cached()
                        except Exception:  # noqa: BLE001 - best-effort cache hygiene
                            pass
                overlap_pending_key = None
                overlap_pending_polls = 0
                _emit_hud("PAUSED" if paused else "RUNNING")
                consecutive_action_recovery_failures = 0
                action_succeeded = True
                break

            if pre_dispatch_blocked:
                if args.dry_run:
                    break
                continue
            if args.dry_run and action_succeeded:
                break
            if transport_failed:
                if transport_recoverable:
                    old_phase = str(snapshot.get("phase") or "")
                    old_state_fp = state_fp
                    recovered = False
                    recovery_detail = ""
                    for recovery_attempt in range(
                        1, ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS + 1
                    ):
                        time.sleep(ACTION_TRANSPORT_RECOVERY_INTERVAL_S)
                        _sync_hud_control()
                        _heartbeat_tick()
                        try:
                            recovery_gs = client.gamestate()
                            _note_rpc_success()
                            _anomaly_call("observe_rpc_success")
                        except (
                            BalatroBotRPCError,
                            BalatroBotTransportError,
                            BalatroBotProtocolError,
                            ActionDispatcherError,
                        ) as recovery_exc:
                            _anomaly_call(
                                "observe_transport_error",
                                recovery_exc,
                                error_class=classify_rpc_error(recovery_exc),
                                step=step,
                                ante=last_ante,
                                round=last_round,
                                snapshot=snapshot,
                                summary=summary,
                            )
                            recovery_detail = (
                                f"gamestate failed: {type(recovery_exc).__name__}: "
                                f"{recovery_exc}"
                            )
                            print(
                                f"[balatrobot] action transport recovery "
                                f"{recovery_attempt}/"
                                f"{ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS} "
                                f"failed: {recovery_detail}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        try:
                            recovery_snapshot, _recovery_mask = (
                                state_translator.translate(recovery_gs)
                            )
                        except Exception as recovery_exc:  # noqa: BLE001
                            recovery_detail = (
                                "state translation failed: "
                                f"{type(recovery_exc).__name__}: {recovery_exc}"
                            )
                            print(
                                f"[balatrobot] action transport recovery "
                                f"{recovery_attempt}/"
                                f"{ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS} "
                                f"failed: {recovery_detail}",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                        recovery_phase = str(
                            recovery_snapshot.get("phase") or ""
                        )
                        recovery_fp = _gamestate_fingerprint(recovery_snapshot)
                        phase_changed = recovery_phase != old_phase
                        state_advanced = recovery_fp != old_state_fp
                        pack_left = (
                            old_phase == "pack_opening"
                            and recovery_phase != "pack_opening"
                        )
                        if timed_out_mutation is not None:
                            settled_recovery = _action_transition_observed(
                                str(timed_out_mutation.get("old_phase") or ""),
                                str(timed_out_mutation.get("old_fp") or ""),
                                None,
                                method=str(
                                    timed_out_mutation.get("method") or ""
                                ),
                                snapshot=recovery_snapshot,
                                fsd_meta=None,
                            )
                            recovery_advanced = settled_recovery
                        else:
                            recovery_advanced = (
                                state_advanced or phase_changed or pack_left
                            )
                        if recovery_advanced:
                            recovered = True
                            print(
                                f"[balatrobot] action transport timeout "
                                f"auto-recovered on attempt {recovery_attempt}/"
                                f"{ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS}: "
                                f"{transport_error} -> phase={recovery_phase} "
                                f"raw_state={raw_gamestate_state(recovery_gs) or 'UNKNOWN'}; "
                                "continuing",
                                file=sys.stderr,
                                flush=True,
                            )
                            break
                        recovery_detail = (
                            f"state unchanged (phase={recovery_phase})"
                        )
                        print(
                            f"[balatrobot] action transport recovery "
                            f"{recovery_attempt}/"
                            f"{ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS} "
                            f"inconclusive: {recovery_detail}",
                            file=sys.stderr,
                            flush=True,
                        )
                    if recovered:
                        consecutive_action_recovery_failures = 0
                        if timed_out_mutation is not None:
                            timed_out_mutation = None
                            action_barrier.force_reset()
                        _observe_health(
                            rpc_ok=True, exporter_ok=health_machine.exporter_ok
                        )
                        last_state_fp = None
                        rejected_actions.clear()
                        denied_consumable_actions.clear()
                        invalidate_cached = getattr(
                            live_state_source, "invalidate_cached_view", None
                        )
                        if callable(invalidate_cached):
                            try:
                                invalidate_cached()
                            except Exception:  # noqa: BLE001
                                pass
                        overlap_pending_key = None
                        overlap_pending_polls = 0
                        _emit_hud("PAUSED" if paused else "RUNNING")
                        continue
                    consecutive_action_recovery_failures += 1
                    print(
                        "[balatrobot] action transport recovery failed after "
                        f"{ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS} attempt(s) "
                        f"(consecutive_recovery_failures="
                        f"{consecutive_action_recovery_failures}): {recovery_detail}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if (
                        consecutive_action_recovery_failures
                        > ACTION_TRANSPORT_RECOVERY_MAX_ATTEMPTS
                    ):
                        print(
                            "[balatrobot] consecutive action transport recovery "
                            "failures exceeded limit; exiting safely.",
                            file=sys.stderr,
                            flush=True,
                        )
                        exit_code = 1
                        break
                if exit_on_disconnect:
                    _observe_rpc_call_failure()
                    retry_s = _retry_delay_s()
                    if retry_s > 0:
                        time.sleep(retry_s)
                    continue
                exit_code = 1
                break
            if pack_timeout_reconcile_exhausted:
                break
            if not action_succeeded:
                # Exhausted non-rejected actions for this state; re-poll next tick instead of crashing.
                rejected_actions.clear()
                pacing_s = _auto_wait_s(IDLE_BACKOFF_MIN_S)
                time.sleep(min(pacing_s, 1.0))
                continue
            if args.mode == "auto":
                will_poll_again = args.max_steps == 0 or step < args.max_steps
                if will_poll_again or args.delay_ms > 0:
                    _sleep_auto_poll(args.delay_ms / 1000.0)
    except _RpcDeadExit as exc:
        print(
            f"[balatrobot] RPC recovery timeout after {exc.elapsed_s:.2f}s "
            f"(rpc_ok={exc.rpc_ok} exporter_ok={exc.exporter_ok} "
            f"both_unreachable={exc.both_unreachable}); exiting cleanly "
            "(exit code 0).",
            flush=True,
        )
        exit_code = 0
    except _GameClosedExit as exc:
        print(
            f"[balatrobot] game closed detected: {exc}; exiting cleanly.",
            flush=True,
        )
        exit_code = 0
    except KeyboardInterrupt:
        print("\n[balatrobot] interrupted; exiting safely.")
        exit_code = 130
    except Exception as exc:
        live_unhandled_recorded = True
        if live_log is not None:
            try:
                live_log.handle_unhandled_exception(
                    type(exc), exc, exc.__traceback__
                )
            except Exception:
                pass
        raise
    finally:
        _set_hud_busy_status(None)
        # Drain the latest queued HUD payload before stopping the heartbeat so
        # an already-emitted DISCONNECTED status is not duplicated/raced.
        _flush_hud_writer(HUD_FINAL_FLUSH_TIMEOUT_S)
        hud_stop_event.set()
        hud_wake_event.set()
        if hud_heartbeat_thread is not None:
            hud_heartbeat_thread.join(timeout=2.0)
        if live_overlap_scheduler is not None:
            try:
                live_overlap_scheduler.close()
            except Exception:  # noqa: BLE001 - best-effort cleanup
                pass
            finally:
                # Final HUD payload must not retain overlap_pimc_active=true after
                # the background scheduler has been closed for process exit.
                last_overlap_pimc_status = "closed"
                last_dwell_active = False
        if live_log is not None:
            try:
                if live_log_run_open:
                    clean_now = (
                        bool(exit_code == 0) and not live_unhandled_recorded
                    )
                    if (
                        not clean_now
                        and live_anomaly is not None
                        and not live_unhandled_recorded
                    ):
                        try:
                            live_anomaly.record_unclean_exit(
                                f"agent exited with code {exit_code}",
                                exit_code=exit_code,
                            )
                        except Exception:
                            pass
                    try:
                        live_log.write_session_end(
                            clean_exit=clean_now, seed=log_run_seed
                        )
                    except Exception:
                        pass
                    try:
                        live_log.end_run()
                    except Exception:
                        pass
                    live_log_run_open = False
                    log_run_seed = None
                    log_last_blind_name = None
                    log_last_blind_key = None
                elif (
                    exit_code != 0
                    and live_anomaly is not None
                    and not live_unhandled_recorded
                ):
                    try:
                        live_anomaly.record_unclean_exit(
                            f"agent exited with code {exit_code}",
                            exit_code=exit_code,
                        )
                    except Exception:
                        pass
                try:
                    live_log.close()
                except Exception:
                    pass
            finally:
                _clear_active_live_logger(live_log)
        live_state_source.close()
        with contextlib.suppress(Exception):
            client.close()
        with hud_lock:
            already_disconnected = hud_last_written_status == "DISCONNECTED"
        if not already_disconnected:
            _emit_hud("DISCONNECTED", force=True)
            _reset_sticky_hud_decision()
        print(
            "[JOKER_REORDER_SUMMARY] "
            + json.dumps(joker_reorder_stats, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
        print(
            "[HAND_REORDER_SUMMARY] "
            + json.dumps(hand_reorder_stats, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
        print(
            "[LATENCY_TIERS_SUMMARY] "
            + json.dumps(
                latency_tier_collector.rollup(),
                sort_keys=True,
                separators=(",", ":"),
            ),
            flush=True,
        )
    return exit_code


def main() -> None:
    try:
        code = run_agent()
    except SystemExit:
        raise
    except Exception:
        _record_active_live_logger_unhandled(sys.exc_info())
        if sys.stderr is not None:
            try:
                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
            except Exception:
                pass
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
