"""Pure-stdlib loopback TCP NDJSON client for ``BalatroFSD_ActionDispatcher``.

Implements the S3 action transport contract (``action_command`` ->
``action_ack`` / ``action_refusal`` / ``action_result``) covering all 16
minimal RPC actions while keeping strict pre-network validation, single-total-
deadline idempotent retries (mutating ``pack`` never retried), and state-epoch
/ fingerprint safety guards.

This module intentionally uses Python stdlib + pure-stdlib sibling modules
(``companion_stream``, ``protocol``) only — zero torch/numpy/native imports.
"""

from __future__ import annotations

import ipaddress
import json
import math
import socket
import time
import uuid
from collections.abc import Mapping
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    ACTION_DISPATCHER_MESSAGE_TYPES,
    MSG_ACTION_ACK,
    MSG_ACTION_COMMAND,
    MSG_ACTION_REFUSAL,
    MSG_ACTION_RESULT,
)
from balatro_fsd.bridge.protocol import parse_json_strict

DEFAULT_ACTION_DISPATCHER_HOST = "127.0.0.1"
DEFAULT_ACTION_DISPATCHER_PORT = 47831
DEFAULT_ACTION_TIMEOUT_S = 30.0
DEFAULT_ACTION_MAX_RETRIES = 2
DEFAULT_RECONNECT_BACKOFF_S = 0.05
DEFAULT_MAX_ACTION_LINE_BYTES = 65536

REQUIRED_DISPATCHER_ACTIONS: tuple[str, ...] = (
    "health",
    "gamestate",
    "start",
    "menu",
    "select",
    "skip",
    "play",
    "discard",
    "cash_out",
    "buy",
    "reroll",
    "next_round",
    "sell",
    "use",
    "pack",
    "rearrange",
)
_REQUIRED_ACTIONS_SET: frozenset[str] = frozenset(REQUIRED_DISPATCHER_ACTIONS)
_NO_PARAM_ACTIONS: frozenset[str] = frozenset(
    {"health", "gamestate", "menu", "select", "skip", "cash_out", "reroll", "next_round"}
)
ALLOWED_REARRANGE_KINDS: frozenset[str] = frozenset({"hand", "jokers", "consumables"})
FORBIDDEN_DISPATCHER_ACTIONS: frozenset[str] = frozenset({"RerollBoss", "reroll_boss"})
# A timed-out mutating pack command may already have been executed by the game
# (unsent/sent state is ambiguous); never replay it through the retry loop.
NON_RETRYABLE_DISPATCH_ACTIONS: frozenset[str] = frozenset({"pack"})


class ActionDispatcherError(RuntimeError):
    """Base error for S3 action dispatcher validation, transport, or protocol failures."""


class ActionValidationError(ActionDispatcherError, ValueError):
    """Raised before network I/O when an action name or its params are invalid."""


class ActionTransportError(ActionDispatcherError):
    """Raised when TCP transport fails after exhausting configured retries."""

    unsafe_to_retry: bool = False


class ActionProtocolError(ActionDispatcherError):
    """Raised on malformed, oversized, or mismatched NDJSON responses."""


class ActionRefusalError(ActionDispatcherError):
    """Raised when the dispatcher explicitly refuses an action command."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "refused",
        reason: str = "",
        action: str = "",
        seq: int = 0,
        idempotency_key: str = "",
        state_epoch: int | str | None = None,
        details: Mapping[str, Any] | None = None,
        envelope: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.reason = str(reason or message)
        self.action = str(action)
        self.seq = int(seq)
        self.idempotency_key = str(idempotency_key)
        self.state_epoch = state_epoch
        self.details: dict[str, Any] = dict(details) if isinstance(details, Mapping) else {}
        self.envelope: dict[str, Any] = dict(envelope) if isinstance(envelope, Mapping) else {}


def _is_loopback_host(host: str) -> bool:
    text = str(host).strip()
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ActionValidationError(f"{name} must be a non-negative integer")
    return int(value)


def _require_nonneg_int_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, list):
        raise ActionValidationError(f"{name} must be a list of non-negative integers")
    return [_require_nonneg_int(item, f"{name}[{idx}]") for idx, item in enumerate(value)]


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ActionValidationError(f"{name} must be a non-empty string")
    return value


def _validate_finite_float(value: float, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if allow_zero:
        if out < 0.0:
            raise ValueError(f"{name} must be >= 0")
    elif out <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return out


def validate_action_command(
    action: str,
    params: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate action name and params strictly before any network I/O."""
    if not isinstance(action, str) or not action.strip():
        raise ActionValidationError("action must be a non-empty string")
    if action in FORBIDDEN_DISPATCHER_ACTIONS:
        raise ActionValidationError(f"action {action!r} is forbidden by safety guard")
    if action not in _REQUIRED_ACTIONS_SET:
        raise ActionValidationError(f"unsupported dispatcher action: {action!r}")

    if params is None:
        raw: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        raw = dict(params)
    else:
        raise ActionValidationError(f"params must be a mapping, got {type(params).__name__}")

    if action in _NO_PARAM_ACTIONS:
        if raw:
            raise ActionValidationError(
                f"{action} accepts no parameters, got keys {sorted(raw)}"
            )
        return action, {}

    if action == "start":
        extra = set(raw) - {"deck", "stake", "seed"}
        if extra:
            raise ActionValidationError(f"unexpected start params: {sorted(extra)}")
        out: dict[str, Any] = {
            "deck": _require_nonempty_str(raw.get("deck"), "start.deck"),
            "stake": _require_nonempty_str(raw.get("stake"), "start.stake"),
        }
        if "seed" in raw and raw["seed"] is not None:
            out["seed"] = _require_nonempty_str(raw["seed"], "start.seed")
        return action, out

    if action in ("play", "discard"):
        extra = set(raw) - {"cards"}
        if extra:
            raise ActionValidationError(f"unexpected {action} params: {sorted(extra)}")
        if "cards" not in raw:
            raise ActionValidationError(f"{action} requires 'cards'")
        return action, {"cards": _require_nonneg_int_list(raw["cards"], f"{action}.cards")}

    if action == "buy":
        allowed = {"card", "voucher", "pack"}
        extra = set(raw) - allowed
        if extra:
            raise ActionValidationError(f"unexpected buy params: {sorted(extra)}")
        present = [k for k in ("card", "voucher", "pack") if k in raw and raw[k] is not None]
        if len(present) != 1:
            raise ActionValidationError(
                "buy requires exactly one of 'card', 'voucher', or 'pack'"
            )
        key = present[0]
        return action, {key: _require_nonneg_int(raw[key], f"buy.{key}")}

    if action == "sell":
        allowed = {"joker", "consumable"}
        extra = set(raw) - allowed
        if extra:
            raise ActionValidationError(f"unexpected sell params: {sorted(extra)}")
        present = [k for k in ("joker", "consumable") if k in raw and raw[k] is not None]
        if len(present) != 1:
            raise ActionValidationError("sell requires exactly one of 'joker' or 'consumable'")
        key = present[0]
        return action, {key: _require_nonneg_int(raw[key], f"sell.{key}")}

    if action == "use":
        extra = set(raw) - {"consumable", "cards"}
        if extra:
            raise ActionValidationError(f"unexpected use params: {sorted(extra)}")
        if "consumable" not in raw:
            raise ActionValidationError("use requires 'consumable'")
        out = {"consumable": _require_nonneg_int(raw["consumable"], "use.consumable")}
        if "cards" in raw and raw["cards"] is not None:
            out["cards"] = _require_nonneg_int_list(raw["cards"], "use.cards")
        return action, out

    if action == "pack":
        extra = set(raw) - {"card", "targets", "skip"}
        if extra:
            raise ActionValidationError(f"unexpected pack params: {sorted(extra)}")
        skip_val = raw.get("skip")
        if skip_val is not None and not isinstance(skip_val, bool):
            raise ActionValidationError("pack.skip must be a boolean")
        if skip_val is True:
            if raw.get("card") is not None or raw.get("targets") is not None:
                raise ActionValidationError(
                    "pack.skip=True cannot be combined with 'card' or 'targets'"
                )
            return action, {"skip": True}
        if "card" not in raw or raw["card"] is None:
            raise ActionValidationError("pack requires skip=True or a non-negative integer 'card'")
        out = {"card": _require_nonneg_int(raw["card"], "pack.card")}
        if "targets" in raw and raw["targets"] is not None:
            out["targets"] = _require_nonneg_int_list(raw["targets"], "pack.targets")
        if skip_val is False:
            out["skip"] = False
        return action, out

    if action == "rearrange":
        if len(raw) != 1:
            raise ActionValidationError(
                "rearrange requires exactly one of 'hand', 'jokers', or 'consumables'"
            )
        (kind, indices), = raw.items()
        if kind not in ALLOWED_REARRANGE_KINDS:
            raise ActionValidationError(f"unsupported rearrange kind: {kind!r}")
        return action, {kind: _require_nonneg_int_list(indices, f"rearrange.{kind}")}

    raise ActionValidationError(f"unsupported dispatcher action: {action!r}")


def build_action_command_envelope(
    action: str,
    params: Mapping[str, Any] | None = None,
    *,
    seq: int,
    idempotency_key: str,
    state_epoch: int | str | None = None,
    expected_state_fingerprint: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Build a validated ``action_command`` NDJSON envelope."""
    clean_action, clean_params = validate_action_command(action, params)
    clean_seq = _require_nonneg_int(seq, "seq")
    clean_key = _require_nonempty_str(idempotency_key, "idempotency_key")
    envelope: dict[str, Any] = {
        "type": MSG_ACTION_COMMAND,
        "seq": clean_seq,
        "idempotency_key": clean_key,
        "action": clean_action,
        "params": clean_params,
    }
    if state_epoch is not None:
        envelope["state_epoch"] = state_epoch
    if expected_state_fingerprint is not None and expected_state_fingerprint != "":
        if not isinstance(expected_state_fingerprint, str):
            raise ActionValidationError("expected_state_fingerprint must be a string")
        envelope["expected_state_fingerprint"] = expected_state_fingerprint
    if timeout_s is not None:
        envelope["timeout_s"] = _validate_finite_float(timeout_s, "timeout_s")
    return envelope


def build_action_ack_envelope(
    *,
    seq: int,
    idempotency_key: str,
    action: str,
    status: str = "accepted",
    state_epoch: int | str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ``action_ack`` NDJSON envelope."""
    env: dict[str, Any] = {
        "type": MSG_ACTION_ACK,
        "seq": _require_nonneg_int(seq, "seq"),
        "idempotency_key": _require_nonempty_str(idempotency_key, "idempotency_key"),
        "action": str(action),
        "status": str(status),
    }
    if state_epoch is not None:
        env["state_epoch"] = state_epoch
    if payload is not None:
        env["payload"] = dict(payload)
    return env


def build_action_refusal_envelope(
    *,
    seq: int,
    idempotency_key: str,
    action: str,
    code: str,
    reason: str,
    state_epoch: int | str | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ``action_refusal`` NDJSON envelope."""
    env: dict[str, Any] = {
        "type": MSG_ACTION_REFUSAL,
        "seq": _require_nonneg_int(seq, "seq"),
        "idempotency_key": str(idempotency_key),
        "action": str(action),
        "code": str(code),
        "reason": str(reason),
        "details": dict(details) if isinstance(details, Mapping) else {},
    }
    if state_epoch is not None:
        env["state_epoch"] = state_epoch
    return env


def build_action_result_envelope(
    *,
    seq: int,
    idempotency_key: str,
    action: str,
    result: Mapping[str, Any] | None = None,
    state_epoch: int | str | None = None,
    replayed: bool = False,
) -> dict[str, Any]:
    """Build an ``action_result`` NDJSON envelope."""
    env: dict[str, Any] = {
        "type": MSG_ACTION_RESULT,
        "seq": _require_nonneg_int(seq, "seq"),
        "idempotency_key": _require_nonempty_str(idempotency_key, "idempotency_key"),
        "action": str(action),
        "result": dict(result) if isinstance(result, Mapping) else {},
        "replayed": bool(replayed),
    }
    if state_epoch is not None:
        env["state_epoch"] = state_epoch
    return env


def encode_action_envelope(envelope: Mapping[str, Any]) -> bytes:
    """Serialize an action dispatcher envelope as one compact UTF-8 NDJSON line."""
    if not isinstance(envelope, Mapping):
        raise ActionProtocolError(f"envelope must be a mapping, got {type(envelope).__name__}")
    msg_type = envelope.get("type")
    if msg_type not in ACTION_DISPATCHER_MESSAGE_TYPES:
        raise ActionProtocolError(f"unsupported action envelope type: {msg_type!r}")
    try:
        raw = json.dumps(
            dict(envelope),
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ActionProtocolError(f"failed to encode action envelope: {exc}") from exc
    return (raw + "\n").encode("utf-8")


def decode_action_envelope(
    line: bytes | str,
    *,
    max_line_bytes: int = DEFAULT_MAX_ACTION_LINE_BYTES,
) -> dict[str, Any]:
    """Decode and validate one action dispatcher NDJSON line strictly."""
    if isinstance(line, bytes):
        if len(line) > max_line_bytes:
            raise ActionProtocolError(
                f"action line exceeds {max_line_bytes} bytes ({len(line)} bytes)"
            )
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ActionProtocolError("action line is not valid UTF-8") from exc
    else:
        text = str(line)
        if len(text.encode("utf-8")) > max_line_bytes:
            raise ActionProtocolError(f"action line exceeds {max_line_bytes} bytes")
    text = text.strip()
    if not text:
        raise ActionProtocolError("empty action NDJSON line")
    try:
        obj = parse_json_strict(text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ActionProtocolError(f"invalid action JSON: {exc}") from exc
    if not isinstance(obj, Mapping):
        raise ActionProtocolError(
            f"action NDJSON line must be a JSON object, got {type(obj).__name__}"
        )
    msg_type = obj.get("type")
    if not isinstance(msg_type, str) or msg_type not in ACTION_DISPATCHER_MESSAGE_TYPES:
        raise ActionProtocolError(f"unsupported action message type: {msg_type!r}")
    return dict(obj)


class TcpActionDispatcher:
    """Persistent loopback TCP NDJSON client for ``BalatroFSD_ActionDispatcher``."""

    def __init__(
        self,
        host: str = DEFAULT_ACTION_DISPATCHER_HOST,
        port: int = DEFAULT_ACTION_DISPATCHER_PORT,
        *,
        timeout_s: float = DEFAULT_ACTION_TIMEOUT_S,
        max_retries: int = DEFAULT_ACTION_MAX_RETRIES,
        reconnect_backoff_s: float = DEFAULT_RECONNECT_BACKOFF_S,
        max_line_bytes: int = DEFAULT_MAX_ACTION_LINE_BYTES,
        allow_non_loopback: bool = False,
        state_epoch: int | str | None = None,
        expected_state_fingerprint: str | None = None,
        idempotency_prefix: str = "fsd",
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not allow_non_loopback and not _is_loopback_host(host):
            raise ValueError(
                f"host {host!r} is not loopback; set allow_non_loopback=True explicitly"
            )
        if isinstance(port, bool) or not isinstance(port, int) or port < 0 or port > 65535:
            raise ValueError("port must be an integer in 0..65535")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if (
            isinstance(max_line_bytes, bool)
            or not isinstance(max_line_bytes, int)
            or max_line_bytes <= 0
        ):
            raise ValueError("max_line_bytes must be a positive integer")
        self.host = host
        self.port = port
        self.timeout = _validate_finite_float(timeout_s, "timeout_s")
        self.max_retries = max_retries
        self.reconnect_backoff_s = _validate_finite_float(
            reconnect_backoff_s, "reconnect_backoff_s", allow_zero=True
        )
        self.max_line_bytes = max_line_bytes
        self.allow_non_loopback = bool(allow_non_loopback)
        self.state_epoch: int | str | None = state_epoch
        self.expected_state_fingerprint: str | None = expected_state_fingerprint
        self._idempotency_prefix = str(idempotency_prefix or "fsd")
        self._sock: socket.socket | None = None
        self._recv_buf = bytearray()
        self._seq = 0
        self._closed = False
        self._stats: dict[str, int] = {
            "commands_sent": 0,
            "retries": 0,
            "reconnects": 0,
            "acks_received": 0,
            "results_received": 0,
            "refusals_received": 0,
            "protocol_errors": 0,
            "transport_errors": 0,
        }

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    @property
    def is_connected(self) -> bool:
        return self._sock is not None

    def set_state_guard(
        self,
        *,
        state_epoch: int | str | None = None,
        expected_state_fingerprint: str | None = None,
    ) -> None:
        """Update default state guard metadata attached to subsequent commands."""
        self.state_epoch = state_epoch
        self.expected_state_fingerprint = expected_state_fingerprint

    def _allocate_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _make_idempotency_key(self, seq: int) -> str:
        return f"{self._idempotency_prefix}-{seq}-{uuid.uuid4().hex[:12]}"

    def _drop_socket(self) -> None:
        sock = self._sock
        self._sock = None
        self._recv_buf.clear()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _ensure_connected(self, deadline: float, *, reconnecting: bool) -> socket.socket:
        if self._sock is not None:
            return self._sock
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise ActionTransportError("timed out before connecting to action dispatcher")
        try:
            sock = socket.create_connection((self.host, self.port), timeout=remaining)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as exc:
            raise ActionTransportError(
                f"failed to connect to action dispatcher {self.host}:{self.port}: {exc}"
            ) from exc
        self._sock = sock
        self._recv_buf.clear()
        if reconnecting:
            self._stats["reconnects"] += 1
        return sock

    def _read_line(self, sock: socket.socket, deadline: float) -> bytes:
        while True:
            nl = self._recv_buf.find(b"\n")
            if nl != -1:
                line = bytes(self._recv_buf[:nl])
                del self._recv_buf[: nl + 1]
                if len(line) > self.max_line_bytes:
                    raise ActionProtocolError(
                        f"response line exceeds {self.max_line_bytes} bytes ({len(line)} bytes)"
                    )
                return line
            if len(self._recv_buf) > self.max_line_bytes:
                raise ActionProtocolError(
                    f"response buffer exceeds {self.max_line_bytes} bytes without newline"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise ActionTransportError("timed out waiting for action dispatcher response")
            sock.settimeout(remaining)
            try:
                chunk = sock.recv(4096)
            except TimeoutError as exc:
                raise ActionTransportError(
                    "timed out reading from action dispatcher"
                ) from exc
            except OSError as exc:
                raise ActionTransportError(
                    f"transport read error from action dispatcher: {exc}"
                ) from exc
            if not chunk:
                raise ActionTransportError("action dispatcher closed TCP connection (EOF)")
            self._recv_buf.extend(chunk)

    def _verify_response_identity(
        self,
        envelope: Mapping[str, Any],
        *,
        expected_seq: int,
        expected_key: str,
    ) -> None:
        resp_seq = envelope.get("seq")
        if resp_seq is not None and resp_seq != expected_seq:
            raise ActionProtocolError(
                f"response seq {resp_seq!r} does not match command seq {expected_seq!r}"
            )
        resp_key = envelope.get("idempotency_key")
        if resp_key is not None and resp_key != "" and resp_key != expected_key:
            raise ActionProtocolError(
                f"response idempotency_key {resp_key!r} does not match {expected_key!r}"
            )

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        idempotency_key: str | None = None,
        state_epoch: int | str | None = None,
        expected_state_fingerprint: str | None = None,
    ) -> dict[str, Any]:
        """Validate and dispatch one action command with idempotent retry/reconnect."""
        if self._closed:
            raise ActionTransportError("TcpActionDispatcher is closed")
        # Strict validation MUST happen before any socket connection or I/O.
        clean_action, clean_params = validate_action_command(method, params)
        call_timeout = (
            self.timeout
            if timeout is None
            else _validate_finite_float(timeout, "timeout")
        )
        seq = self._allocate_seq()
        idem_key = (
            self._make_idempotency_key(seq)
            if idempotency_key is None
            else _require_nonempty_str(idempotency_key, "idempotency_key")
        )
        eff_epoch = self.state_epoch if state_epoch is None else state_epoch
        eff_fp = (
            self.expected_state_fingerprint
            if expected_state_fingerprint is None
            else expected_state_fingerprint
        )
        command = build_action_command_envelope(
            clean_action,
            clean_params,
            seq=seq,
            idempotency_key=idem_key,
            state_epoch=eff_epoch,
            expected_state_fingerprint=eff_fp,
            timeout_s=call_timeout,
        )
        wire = encode_action_envelope(command)

        last_transport_err: ActionTransportError | None = None
        non_retryable = clean_action in NON_RETRYABLE_DISPATCH_ACTIONS
        total_attempts = 1 if non_retryable else self.max_retries + 1
        # One total deadline across all attempts/backoff: retries must never
        # multiply the caller's timeout budget (e.g. 3 x 10s -> ~30s).
        overall_deadline = time.monotonic() + call_timeout
        for attempt in range(total_attempts):
            if attempt > 0:
                remaining_before_retry = overall_deadline - time.monotonic()
                if remaining_before_retry <= 0.0:
                    break
                backoff = min(
                    self.reconnect_backoff_s * float(attempt),
                    remaining_before_retry,
                )
                if backoff > 0.0:
                    time.sleep(backoff)
                if overall_deadline - time.monotonic() <= 0.0:
                    break
                self._stats["retries"] += 1
            deadline = overall_deadline
            reconnecting = attempt > 0
            try:
                sock = self._ensure_connected(deadline, reconnecting=reconnecting)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise ActionTransportError(
                        "timed out before sending action command"
                    )
                sock.settimeout(remaining)
                sock.sendall(wire)
                self._stats["commands_sent"] += 1

                while True:
                    raw_line = self._read_line(sock, deadline)
                    if not raw_line.strip():
                        continue
                    try:
                        resp = decode_action_envelope(
                            raw_line, max_line_bytes=self.max_line_bytes
                        )
                    except ActionProtocolError:
                        self._stats["protocol_errors"] += 1
                        self._drop_socket()
                        raise
                    msg_type = resp["type"]
                    if msg_type == MSG_ACTION_ACK:
                        self._verify_response_identity(
                            resp, expected_seq=seq, expected_key=idem_key
                        )
                        self._stats["acks_received"] += 1
                        continue
                    if msg_type == MSG_ACTION_REFUSAL:
                        self._verify_response_identity(
                            resp, expected_seq=seq, expected_key=idem_key
                        )
                        self._stats["refusals_received"] += 1
                        code = str(resp.get("code") or "refused")
                        reason = str(resp.get("reason") or f"{clean_action} refused")
                        raise ActionRefusalError(
                            f"{clean_action} refused ({code}): {reason}",
                            code=code,
                            reason=reason,
                            action=clean_action,
                            seq=seq,
                            idempotency_key=idem_key,
                            state_epoch=resp.get("state_epoch"),
                            details=resp.get("details"),
                            envelope=resp,
                        )
                    if msg_type == MSG_ACTION_RESULT:
                        self._verify_response_identity(
                            resp, expected_seq=seq, expected_key=idem_key
                        )
                        self._stats["results_received"] += 1
                        result = resp.get("result")
                        if result is None:
                            return {}
                        if not isinstance(result, Mapping):
                            self._stats["protocol_errors"] += 1
                            raise ActionProtocolError(
                                f"action_result.result must be a JSON object, got {type(result).__name__}"
                            )
                        out = dict(result)
                        if resp.get("replayed") is True:
                            out.setdefault("_replayed", True)
                        return out
                    self._stats["protocol_errors"] += 1
                    self._drop_socket()
                    raise ActionProtocolError(
                        f"unexpected response message type: {msg_type!r}"
                    )
            except (ActionRefusalError, ActionProtocolError):
                raise
            except (ActionTransportError, OSError) as exc:
                self._stats["transport_errors"] += 1
                self._drop_socket()
                if isinstance(exc, ActionTransportError):
                    last_transport_err = exc
                else:
                    last_transport_err = ActionTransportError(
                        f"TCP transport error during {clean_action}: {exc}"
                    )
                if non_retryable:
                    last_transport_err.unsafe_to_retry = True
                    break
                if time.monotonic() >= overall_deadline:
                    break
                continue

        assert last_transport_err is not None
        raise last_transport_err

    def health(self) -> dict[str, Any]:
        return self.call("health", {})

    def check_health(self) -> None:
        result = self.health()
        if result.get("status") != "ok":
            raise ActionProtocolError(f"action dispatcher health is not ok: {result!r}")

    def gamestate(self) -> dict[str, Any]:
        return self.call("gamestate", {})

    def menu(self) -> dict[str, Any]:
        return self.call("menu", {})

    def start(self, deck: str, stake: str, seed: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"deck": deck, "stake": stake}
        if seed is not None:
            params["seed"] = seed
        return self.call("start", params)

    def select(self) -> dict[str, Any]:
        return self.call("select", {})

    def skip(self) -> dict[str, Any]:
        return self.call("skip", {})

    def play(self, cards: list[int]) -> dict[str, Any]:
        return self.call("play", {"cards": list(cards)})

    def discard(self, cards: list[int]) -> dict[str, Any]:
        return self.call("discard", {"cards": list(cards)})

    def cash_out(self) -> dict[str, Any]:
        return self.call("cash_out", {})

    def buy(
        self,
        *,
        card: int | None = None,
        voucher: int | None = None,
        pack: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if card is not None:
            params["card"] = card
        if voucher is not None:
            params["voucher"] = voucher
        if pack is not None:
            params["pack"] = pack
        return self.call("buy", params)

    def reroll(self) -> dict[str, Any]:
        return self.call("reroll", {})

    def next_round(self) -> dict[str, Any]:
        return self.call("next_round", {})

    def sell(
        self,
        *,
        joker: int | None = None,
        consumable: int | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if joker is not None:
            params["joker"] = joker
        if consumable is not None:
            params["consumable"] = consumable
        return self.call("sell", params)

    def use(self, consumable: int, cards: list[int] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"consumable": consumable}
        if cards is not None:
            params["cards"] = list(cards)
        return self.call("use", params)

    def pack(
        self,
        *,
        card: int | None = None,
        targets: list[int] | None = None,
        skip: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if card is not None:
            params["card"] = card
        if targets is not None:
            params["targets"] = list(targets)
        if skip is not None:
            params["skip"] = skip
        return self.call("pack", params)

    def rearrange(self, kind: str, indices: list[int]) -> dict[str, Any]:
        return self.call("rearrange", {kind: list(indices)})

    def close(self) -> None:
        self._closed = True
        self._drop_socket()

    def __enter__(self) -> TcpActionDispatcher:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "ALLOWED_REARRANGE_KINDS",
    "DEFAULT_ACTION_DISPATCHER_HOST",
    "DEFAULT_ACTION_DISPATCHER_PORT",
    "DEFAULT_ACTION_MAX_RETRIES",
    "DEFAULT_ACTION_TIMEOUT_S",
    "DEFAULT_MAX_ACTION_LINE_BYTES",
    "DEFAULT_RECONNECT_BACKOFF_S",
    "FORBIDDEN_DISPATCHER_ACTIONS",
    "REQUIRED_DISPATCHER_ACTIONS",
    "ActionDispatcherError",
    "ActionProtocolError",
    "ActionRefusalError",
    "ActionTransportError",
    "ActionValidationError",
    "TcpActionDispatcher",
    "build_action_ack_envelope",
    "build_action_command_envelope",
    "build_action_refusal_envelope",
    "build_action_result_envelope",
    "decode_action_envelope",
    "encode_action_envelope",
    "validate_action_command",
]
