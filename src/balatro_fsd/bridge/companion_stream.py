"""Loopback TCP NDJSON stream receiver/client and atomic JSON fallback reader.

The ``BalatroFSD_Exporter`` Lua companion connects to this receiver on
``127.0.0.1:47830`` and pushes one ``jackdaw.player_view/1`` JSON object per
line when the public state changes. When TCP is unavailable the Lua mod writes
the same JSON atomically (temp file + rename); :class:`AtomicJsonFallbackReader`
reads that fallback without ever observing a partially written object.

Only the public PlayerView document travels through these APIs. Nothing here
parses or accepts hidden RNG/draw-order fields beyond the documented format
check (the adapter validates the full public contract).
"""

from __future__ import annotations

import copy
import dataclasses
import ipaddress
import json
import select
import socket
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.protocol import (
    DEFAULT_EXPORTER_HOST,
    DEFAULT_EXPORTER_PORT,
    DEFAULT_MAX_LINE_BYTES,
    PLAYER_VIEW_FORMAT,
    parse_json_strict,
    reject_json_constant,
)
from balatro_fsd.util.atomic_io import atomic_write_json

DEFAULT_HOST = DEFAULT_EXPORTER_HOST
DEFAULT_PORT = DEFAULT_EXPORTER_PORT
_reject_json_constant = reject_json_constant

# Locked duplex NDJSON contract constants (docs/HUD_PROCESS_FSM_DESIGN.md §7.1)
MSG_PLAYER_VIEW = "player_view"
MSG_HUD_CONTROL = "hud_control"
MSG_HUD_STATE = "hud_state"
MSG_CONFIRM_ACK = "confirm_ack"
MSG_UPDATE_STATUS = "update_status"
MSG_ACTION_COMMAND = "action_command"
MSG_ACTION_ACK = "action_ack"
MSG_ACTION_REFUSAL = "action_refusal"
MSG_ACTION_RESULT = "action_result"
ACTION_DISPATCHER_MESSAGE_TYPES: frozenset[str] = frozenset(
    {MSG_ACTION_COMMAND, MSG_ACTION_ACK, MSG_ACTION_REFUSAL, MSG_ACTION_RESULT}
)
INBOUND_MESSAGE_TYPES: frozenset[str] = frozenset({MSG_PLAYER_VIEW, MSG_HUD_CONTROL})
OUTBOUND_MESSAGE_TYPES: frozenset[str] = frozenset(
    {MSG_HUD_STATE, MSG_CONFIRM_ACK, MSG_UPDATE_STATUS}
)
CONTROL_QUEUE_MAXLEN = 32
CONFIRM_ACK_QUEUE_MAXLEN = 16


class CompanionStreamError(RuntimeError):
    """Base error for companion stream transport/protocol failures."""


class CompanionStreamProtocolError(CompanionStreamError):
    """Malformed/oversized/non-PlayerView NDJSON line."""


def _is_loopback_host(host: str) -> bool:
    text = str(host).strip()
    if text.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _validate_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    out = float(value)
    if not (out == out) or out in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    if allow_zero:
        if out < 0.0:
            raise ValueError(f"{name} must be >= 0")
    elif out <= 0.0:
        raise ValueError(f"{name} must be > 0")
    return out


@dataclass(slots=True)
class CompanionStreamConfig:
    """Configuration for loopback companion stream transport."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    fallback_path: Path | None = None
    poll_interval_s: float = 0.05
    accept_timeout_s: float = 0.1
    backoff_initial_s: float = 0.05
    backoff_max_s: float = 1.0
    fallback_poll_interval_s: float = 0.25
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES
    require_player_view_format: bool = True
    allow_non_loopback: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string")
        if not self.allow_non_loopback and not _is_loopback_host(self.host):
            raise ValueError(
                f"host {self.host!r} is not loopback; set allow_non_loopback=True explicitly"
            )
        if isinstance(self.port, bool) or not isinstance(self.port, int):
            raise ValueError("port must be an integer")
        if self.port < 0 or self.port > 65535:
            raise ValueError("port must be in 0..65535")
        if self.fallback_path is not None:
            self.fallback_path = Path(self.fallback_path)
        self.poll_interval_s = _validate_positive(self.poll_interval_s, "poll_interval_s")
        self.accept_timeout_s = _validate_positive(self.accept_timeout_s, "accept_timeout_s")
        self.backoff_initial_s = _validate_positive(
            self.backoff_initial_s, "backoff_initial_s"
        )
        self.backoff_max_s = _validate_positive(self.backoff_max_s, "backoff_max_s")
        if self.backoff_max_s < self.backoff_initial_s:
            raise ValueError("backoff_max_s must be >= backoff_initial_s")
        self.fallback_poll_interval_s = _validate_positive(
            self.fallback_poll_interval_s, "fallback_poll_interval_s"
        )
        if isinstance(self.max_line_bytes, bool) or not isinstance(self.max_line_bytes, int):
            raise ValueError("max_line_bytes must be an integer")
        if self.max_line_bytes <= 0:
            raise ValueError("max_line_bytes must be > 0")


def decode_player_view_line(
    line: bytes | str,
    *,
    require_player_view_format: bool = True,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> dict[str, Any]:
    """Decode one NDJSON line into a PlayerView object or raise protocol error."""
    if isinstance(line, bytes):
        if len(line) > max_line_bytes:
            raise CompanionStreamProtocolError(
                f"line exceeds {max_line_bytes} bytes ({len(line)} bytes)"
            )
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CompanionStreamProtocolError("line is not valid UTF-8") from exc
    else:
        text = str(line)
        if len(text.encode("utf-8")) > max_line_bytes:
            raise CompanionStreamProtocolError(
                f"line exceeds {max_line_bytes} bytes"
            )
    text = text.strip()
    if not text:
        raise CompanionStreamProtocolError("empty NDJSON line")
    try:
        payload = parse_json_strict(text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CompanionStreamProtocolError(f"invalid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise CompanionStreamProtocolError(
            f"PlayerView line must be a JSON object, got {type(payload).__name__}"
        )
    if require_player_view_format and payload.get("format") != PLAYER_VIEW_FORMAT:
        raise CompanionStreamProtocolError(
            f"PlayerView line format {payload.get('format')!r} != {PLAYER_VIEW_FORMAT!r}"
        )
    return dict(payload)


def decode_duplex_line(
    line: bytes | str,
    *,
    require_player_view_format: bool = True,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Decode an inbound duplex NDJSON line or legacy raw PlayerView line.

    Returns ``(kind, data)`` where ``kind`` is ``"player_view"``,
    ``"hud_control"``, or ``"legacy_player_view"``. Legacy frames without a
    ``"type"`` key continue to be validated as raw ``jackdaw.player_view/1``.
    """
    if isinstance(line, bytes):
        if len(line) > max_line_bytes:
            raise CompanionStreamProtocolError(
                f"line exceeds {max_line_bytes} bytes ({len(line)} bytes)"
            )
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CompanionStreamProtocolError("line is not valid UTF-8") from exc
    else:
        text = str(line)
        if len(text.encode("utf-8")) > max_line_bytes:
            raise CompanionStreamProtocolError(
                f"line exceeds {max_line_bytes} bytes"
            )
    text = text.strip()
    if not text:
        raise CompanionStreamProtocolError("empty NDJSON line")
    try:
        obj = parse_json_strict(text)
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise CompanionStreamProtocolError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, Mapping):
        raise CompanionStreamProtocolError(
            f"NDJSON line must be a JSON object, got {type(obj).__name__}"
        )
    if "type" not in obj:
        if require_player_view_format and obj.get("format") != PLAYER_VIEW_FORMAT:
            raise CompanionStreamProtocolError(
                f"PlayerView line format {obj.get('format')!r} != {PLAYER_VIEW_FORMAT!r}"
            )
        return ("legacy_player_view", dict(obj))

    msg_type = obj.get("type")
    if not isinstance(msg_type, str) or msg_type not in INBOUND_MESSAGE_TYPES:
        raise CompanionStreamProtocolError(f"unsupported message type: {msg_type!r}")
    inner = obj.get("payload")
    if not isinstance(inner, Mapping):
        raise CompanionStreamProtocolError(
            f"envelope {msg_type!r} payload must be a JSON object"
        )
    if (
        msg_type == MSG_PLAYER_VIEW
        and require_player_view_format
        and inner.get("format") != PLAYER_VIEW_FORMAT
    ):
        raise CompanionStreamProtocolError(
            f"PlayerView envelope format {inner.get('format')!r} != {PLAYER_VIEW_FORMAT!r}"
        )
    envelope: dict[str, Any] = {
        "type": msg_type,
        "seq": int(obj.get("seq") or 0),
        "frame_id": int(obj.get("frame_id") or 0),
        "board_fingerprint": str(obj.get("board_fingerprint") or ""),
        "ui_fingerprint": str(obj.get("ui_fingerprint") or ""),
        "payload": dict(inner),
    }
    return (msg_type, envelope)


def encode_duplex_envelope(
    msg_type: str,
    payload: Mapping[str, Any],
    *,
    seq: int,
    frame_id: int = 0,
    board_fingerprint: str = "",
    ui_fingerprint: str = "",
) -> bytes:
    """Encode an outbound duplex NDJSON envelope terminated by ``\\n``."""
    envelope = {
        "type": str(msg_type),
        "seq": int(seq),
        "frame_id": int(frame_id),
        "board_fingerprint": str(board_fingerprint or ""),
        "ui_fingerprint": str(ui_fingerprint or ""),
        "payload": dict(payload),
    }
    raw = json.dumps(
        envelope,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return (raw + "\n").encode("utf-8")


def _canonical_signature(payload: Mapping[str, Any]) -> bytes:
    import hashlib

    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).digest()


def write_atomic_json(
    path: str | Path,
    payload: Mapping[str, Any],
    *,
    indent: int | None = None,
) -> Path:
    """Write JSON atomically: temp file in same directory, fsync, os.replace."""
    return atomic_write_json(
        path,
        payload,
        indent=indent,
        separators=(",", ":") if indent is None else None,
        ensure_ascii=False,
        allow_nan=False,
        trailing_newline=indent is None,
        use_mkstemp=True,
        fsync_dir=False,
    )


class AtomicJsonFallbackReader:
    """Read a complete PlayerView JSON file written with atomic replace."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = DEFAULT_MAX_LINE_BYTES,
        require_player_view_format: bool = True,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = int(max_bytes)
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be > 0")
        self.require_player_view_format = bool(require_player_view_format)
        self.last_error: str | None = None
        self.last_mtime_ns: int | None = None
        self._cached_sig: tuple[int, int] | None = None
        self._cached_payload: dict[str, Any] | None = None
        self.cache_hits = 0
        self.parsed_reads = 0

    def _clear_cache(self) -> None:
        self._cached_sig = None
        self._cached_payload = None

    def read(self) -> dict[str, Any] | None:
        """Return the latest complete PlayerView or None on missing/partial/invalid."""
        self.last_mtime_ns = None
        try:
            stat = self.path.stat()
            if stat.st_size <= 0 or stat.st_size > self.max_bytes:
                self._clear_cache()
                self.last_error = f"invalid fallback size {stat.st_size}"
                return None
        except FileNotFoundError:
            self._clear_cache()
            self.last_error = None
            return None
        except OSError as exc:
            self._clear_cache()
            self.last_error = f"fallback read error: {exc}"
            return None
        sig = (int(stat.st_mtime_ns), int(stat.st_size))
        if self._cached_payload is not None and self._cached_sig == sig:
            self.last_error = None
            self.last_mtime_ns = sig[0]
            self.cache_hits += 1
            return copy.deepcopy(self._cached_payload)
        try:
            raw = self.path.read_bytes()
        except OSError as exc:
            self._clear_cache()
            self.last_error = f"fallback read error: {exc}"
            return None
        try:
            text = raw.decode("utf-8")
            payload = parse_json_strict(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            self._clear_cache()
            self.last_error = f"fallback JSON error: {exc}"
            return None
        if not isinstance(payload, Mapping):
            self._clear_cache()
            self.last_error = "fallback JSON root must be an object"
            return None
        if (
            self.require_player_view_format
            and payload.get("format") != PLAYER_VIEW_FORMAT
        ):
            self._clear_cache()
            self.last_error = f"fallback format {payload.get('format')!r} mismatch"
            return None
        self.last_error = None
        self.last_mtime_ns = sig[0]
        cached = dict(payload)
        self._cached_sig = sig
        self._cached_payload = cached
        self.parsed_reads += 1
        return copy.deepcopy(cached)

    def read_with_retry(
        self,
        timeout_s: float = 0.0,
        poll_interval_s: float = 0.01,
    ) -> dict[str, Any] | None:
        timeout = _validate_positive(timeout_s, "timeout_s", allow_zero=True)
        poll = _validate_positive(poll_interval_s, "poll_interval_s")
        deadline = time.monotonic() + timeout
        while True:
            snapshot = self.read()
            if snapshot is not None:
                return snapshot
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            time.sleep(min(poll, remaining))


class _Stats:
    """Mutable counters exposed as a read-only snapshot dict."""

    def __init__(self) -> None:
        self.data: dict[str, int] = {
            "frames_received": 0,
            "frames_invalid": 0,
            "connections_accepted": 0,
            "disconnects": 0,
            "tcp_errors": 0,
            "fallback_reads": 0,
            "fallback_errors": 0,
            "reconnects": 0,
            "connect_attempts": 0,
            "connect_errors": 0,
        }

    def inc(self, key: str, amount: int = 1) -> None:
        self.data[key] = int(self.data.get(key, 0)) + int(amount)


class PlayerViewStreamReceiver:
    """Loopback TCP server receiving pushed PlayerView NDJSON + file fallback."""

    def __init__(
        self,
        config: CompanionStreamConfig | None = None,
        **overrides: Any,
    ) -> None:
        base = config if config is not None else CompanionStreamConfig()
        if overrides:
            allowed = {f.name for f in dataclasses.fields(CompanionStreamConfig)}
            unknown = set(overrides) - allowed
            if unknown:
                raise TypeError(f"unknown config fields: {sorted(unknown)}")
            base = dataclasses.replace(base, **overrides)
        self.config = base
        self._listener: socket.socket | None = None
        self._clients: dict[socket.socket, bytearray] = {}
        self._client_send_bufs: dict[socket.socket, bytearray] = {}
        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        # Latest-only coalescing queue: a slow consumer can never build an
        # unbounded backlog; intermediate states collapse into the newest one.
        self._pending: deque[dict[str, Any]] = deque(maxlen=1)
        # Bounded FIFO for hud_control envelopes; never overwritten by player_view.
        self._control_queue: deque[dict[str, Any]] = deque(
            maxlen=CONTROL_QUEUE_MAXLEN
        )
        # Outbound queues: confirm_ack FIFO prioritized ahead of latest-only slots.
        self._outbound_seq: int = 0
        self._outbound_confirm_acks: deque[bytes] = deque(
            maxlen=CONFIRM_ACK_QUEUE_MAXLEN
        )
        self._outbound_hud_state: bytes | None = None
        self._outbound_update_status: bytes | None = None
        self._latest: dict[str, Any] | None = None
        self._latest_source: str | None = None
        self._latest_envelope_meta: dict[str, Any] | None = None
        self._last_signature: bytes | None = None
        self._last_tcp_wall_ns: int | None = None
        self._last_frame_monotonic: float | None = None
        self._fallback_reader: AtomicJsonFallbackReader | None = None
        if self.config.fallback_path is not None:
            self._fallback_reader = AtomicJsonFallbackReader(
                self.config.fallback_path,
                max_bytes=self.config.max_line_bytes,
                require_player_view_format=self.config.require_player_view_format,
            )
        self._fallback_next_poll = 0.0
        self._backoff_s = self.config.backoff_initial_s
        self._next_retry_at = 0.0
        self._consecutive_errors = 0
        self._started = False
        self._closed = False
        self._stats = _Stats()
        self._had_client = False
        self._last_recv_timing: dict[str, Any] = {}
        self._last_json_parse_ms: float = 0.0
        self._last_select_wait_ms: float = 0.0

    @property
    def last_recv_timing(self) -> dict[str, Any]:
        """Structured timing from the most recent receive/poll call."""
        return dict(self._last_recv_timing)

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats.data)

    @property
    def port(self) -> int:
        if self._listener is not None:
            try:
                return int(self._listener.getsockname()[1])
            except OSError:
                pass
        return int(self.config.port)

    @property
    def last_source(self) -> str | None:
        return self._latest_source

    @property
    def fallback_reader(self) -> AtomicJsonFallbackReader | None:
        return self._fallback_reader

    @property
    def active_client_count(self) -> int:
        with self._lock:
            return len(self._clients)

    @property
    def has_clients(self) -> bool:
        with self._lock:
            return bool(self._clients)

    @property
    def is_connected(self) -> bool:
        """True while at least one TCP duplex peer is connected."""
        with self._lock:
            return bool(self._clients)

    @property
    def outbound_buffered_bytes(self) -> int:
        """Total unsent bytes still buffered across connected TCP clients."""
        with self._lock:
            return sum(len(buf) for buf in self._client_send_bufs.values())

    def prune_disconnected_clients(self) -> int:
        """Non-blocking poll to prune closed/EOF TCP clients and return remaining count."""
        with self._lock:
            if self._listener is not None and not self._closed:
                self._poll_tcp(0.0)
            return len(self._clients)

    @property
    def wake_event(self) -> threading.Event:
        """Event set on inbound frames, control messages, outbound push, or disconnect."""
        return self._wake_event

    @property
    def latest_envelope_meta(self) -> dict[str, Any] | None:
        with self._lock:
            return (
                dict(self._latest_envelope_meta)
                if self._latest_envelope_meta is not None
                else None
            )

    def last_frame_age_s(self, now: float | None = None) -> float | None:
        if self._last_frame_monotonic is None:
            return None
        current = time.monotonic() if now is None else float(now)
        return max(0.0, current - self._last_frame_monotonic)

    def start(self) -> PlayerViewStreamReceiver:
        if self._started and not self._closed:
            return self
        if self._closed:
            raise CompanionStreamError("receiver is closed")
        infos = socket.getaddrinfo(
            self.config.host,
            self.config.port,
            type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
        last_error: OSError | None = None
        listener: socket.socket | None = None
        for family, socktype, proto, _canon, sockaddr in infos:
            candidate: socket.socket | None = None
            try:
                candidate = socket.socket(family, socktype, proto)
                candidate.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                candidate.bind(sockaddr)
                candidate.listen(4)
                candidate.setblocking(False)
                listener = candidate
                break
            except OSError as exc:
                last_error = exc
                if candidate is not None:
                    try:
                        candidate.close()
                    except OSError:
                        pass
        if listener is None:
            raise CompanionStreamError(
                f"cannot bind {self.config.host}:{self.config.port}: {last_error}"
            )
        self._listener = listener
        self._started = True
        self._closed = False
        self._fallback_next_poll = 0.0
        return self

    def _schedule_backoff(self, now: float) -> None:
        self._consecutive_errors += 1
        self._next_retry_at = now + self._backoff_s
        self._backoff_s = min(self.config.backoff_max_s, self._backoff_s * 2.0)
        self._stats.inc("reconnects")

    def _reset_backoff(self) -> None:
        self._consecutive_errors = 0
        self._backoff_s = self.config.backoff_initial_s
        self._next_retry_at = 0.0

    def _close_client(self, sock: socket.socket) -> None:
        with self._lock:
            self._clients.pop(sock, None)
            self._client_send_bufs.pop(sock, None)
        try:
            sock.close()
        except OSError:
            pass
        self._wake_event.set()

    def _enqueue_outbound(
        self,
        msg_type: str,
        payload: Mapping[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        with self._lock:
            if not self._clients:
                return None
            self._outbound_seq += 1
            seq = self._outbound_seq
            encoded = encode_duplex_envelope(
                msg_type,
                payload,
                seq=seq,
                frame_id=frame_id,
                board_fingerprint=board_fingerprint,
                ui_fingerprint=ui_fingerprint,
            )
            if msg_type == MSG_CONFIRM_ACK:
                self._outbound_confirm_acks.append(encoded)
            elif msg_type == MSG_HUD_STATE:
                self._outbound_hud_state = encoded
            elif msg_type == MSG_UPDATE_STATUS:
                self._outbound_update_status = encoded
            else:
                raise CompanionStreamProtocolError(
                    f"unsupported outbound message type: {msg_type!r}"
                )
            self._wake_event.set()
            self._flush_outbound_locked()
            return seq

    def send_hud_state(
        self,
        payload: Mapping[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        """Queue latest-only ``hud_state`` outbound envelope; returns ``seq`` or ``None``."""
        return self._enqueue_outbound(
            MSG_HUD_STATE,
            payload,
            frame_id=frame_id,
            board_fingerprint=board_fingerprint,
            ui_fingerprint=ui_fingerprint,
        )

    def send_confirm_ack(
        self,
        payload: Mapping[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        """Queue FIFO ``confirm_ack`` prioritized ahead of ``hud_state``."""
        return self._enqueue_outbound(
            MSG_CONFIRM_ACK,
            payload,
            frame_id=frame_id,
            board_fingerprint=board_fingerprint,
            ui_fingerprint=ui_fingerprint,
        )

    def send_update_status(
        self,
        payload: Mapping[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        """Queue latest-only optional ``update_status`` outbound envelope."""
        return self._enqueue_outbound(
            MSG_UPDATE_STATUS,
            payload,
            frame_id=frame_id,
            board_fingerprint=board_fingerprint,
            ui_fingerprint=ui_fingerprint,
        )

    def _fill_send_buf_locked(self, buf: bytearray) -> None:
        """Append outbound lines by priority: confirm_ack -> hud_state -> update_status."""
        if (
            not self._outbound_confirm_acks
            and self._outbound_hud_state is None
            and self._outbound_update_status is None
        ):
            return
        while self._outbound_confirm_acks:
            buf.extend(self._outbound_confirm_acks.popleft())
        if self._outbound_hud_state is not None:
            buf.extend(self._outbound_hud_state)
            self._outbound_hud_state = None
        if self._outbound_update_status is not None:
            buf.extend(self._outbound_update_status)
            self._outbound_update_status = None

    def _flush_outbound_locked(self) -> bool:
        """Non-blocking write of prioritized outbound envelopes to connected clients."""
        if not self._clients:
            return False
        has_pending_global = bool(
            self._outbound_confirm_acks
            or self._outbound_hud_state is not None
            or self._outbound_update_status is not None
        )
        # Move prioritized global queue into each connected client's send buffer.
        if has_pending_global:
            staged = bytearray()
            self._fill_send_buf_locked(staged)
            if staged:
                for sock in list(self._clients.keys()):
                    client_buf = self._client_send_bufs.setdefault(sock, bytearray())
                    client_buf.extend(staged)
        sent_any = False
        dead_socks: list[socket.socket] = []
        for sock in list(self._clients.keys()):
            client_buf = self._client_send_bufs.get(sock)
            if not client_buf:
                continue
            try:
                sent = sock.send(client_buf)
            except (BlockingIOError, InterruptedError):
                continue
            except OSError:
                dead_socks.append(sock)
                continue
            if sent > 0:
                del client_buf[:sent]
                sent_any = True
        for sock in dead_socks:
            self._stats.inc("tcp_errors")
            self._clients.pop(sock, None)
            self._client_send_bufs.pop(sock, None)
            try:
                sock.close()
            except OSError:
                pass
            self._stats.inc("disconnects")
            self._schedule_backoff(time.monotonic())
            self._wake_event.set()
        return sent_any

    def flush_outbound(self) -> bool:
        with self._lock:
            return self._flush_outbound_locked()

    def poll_control(self) -> dict[str, Any] | None:
        """Pop the oldest queued ``hud_control`` envelope (FIFO) or ``None``."""
        with self._lock:
            if not self._control_queue:
                return None
            return self._control_queue.popleft()

    def drain_controls(self, max_items: int | None = None) -> list[dict[str, Any]]:
        """Drain up to ``max_items`` queued ``hud_control`` envelopes in FIFO order."""
        out: list[dict[str, Any]] = []
        with self._lock:
            limit = len(self._control_queue) if max_items is None else max(0, int(max_items))
            while self._control_queue and len(out) < limit:
                out.append(self._control_queue.popleft())
        return out

    def wait_for_event(self, timeout: float | None = None) -> bool:
        """Block on ``wake_event`` until signaled or ``timeout`` expires (0% idle CPU)."""
        signaled = self._wake_event.wait(timeout=timeout)
        if signaled:
            self._wake_event.clear()
        return signaled

    def _record_snapshot(
        self, snapshot: dict[str, Any], source: str, *, wall_ns: int | None = None
    ) -> bool:
        try:
            signature = _canonical_signature(snapshot)
        except (TypeError, ValueError):
            self._stats.inc("frames_invalid")
            return False
        self._stats.inc("frames_received")
        self._last_frame_monotonic = time.monotonic()
        self._reset_backoff()
        if signature == self._last_signature:
            return False
        self._last_signature = signature
        self._latest = snapshot
        self._latest_source = source
        if source == "tcp":
            self._last_tcp_wall_ns = wall_ns if wall_ns is not None else time.time_ns()
        self._pending.append(snapshot)
        return True

    def _accept_ready(self) -> bool:
        listener = self._listener
        if listener is None:
            return False
        accepted_any = False
        while True:
            try:
                conn, _addr = listener.accept()
            except BlockingIOError:
                return accepted_any
            except InterruptedError:
                continue
            except OSError:
                self._stats.inc("tcp_errors")
                self._schedule_backoff(time.monotonic())
                return accepted_any
            try:
                conn.setblocking(False)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with self._lock:
                was_connected = self._had_client or bool(self._clients)
                if was_connected:
                    self._stats.inc("disconnects")
                self._clients[conn] = bytearray()
                self._client_send_bufs[conn] = bytearray()
                self._had_client = True
            accepted_any = True
            self._stats.inc("connections_accepted")
            self._reset_backoff()
            self._wake_event.set()

    def _consume_buffer(self, sock: socket.socket, buffer: bytearray) -> bool:
        did_work = False
        while True:
            newline = buffer.find(b"\n")
            if newline < 0:
                if len(buffer) > self.config.max_line_bytes:
                    self._stats.inc("frames_invalid")
                    self._stats.inc("tcp_errors")
                    self._close_client(sock)
                    self._stats.inc("disconnects")
                    self._schedule_backoff(time.monotonic())
                return did_work
            raw_line = bytes(buffer[:newline])
            del buffer[: newline + 1]
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            if not raw_line.strip():
                continue
            t_parse0 = time.perf_counter()
            try:
                kind, obj = decode_duplex_line(
                    raw_line,
                    require_player_view_format=self.config.require_player_view_format,
                    max_line_bytes=self.config.max_line_bytes,
                )
            except CompanionStreamProtocolError:
                self._stats.inc("frames_invalid")
                continue
            self._last_json_parse_ms += max(
                0.0, (time.perf_counter() - t_parse0) * 1000.0
            )
            if kind == MSG_HUD_CONTROL:
                with self._lock:
                    self._control_queue.append(obj)
                    self._last_frame_monotonic = time.monotonic()
                self._stats.inc("frames_received")
                self._reset_backoff()
                self._wake_event.set()
                did_work = True
            elif kind == MSG_PLAYER_VIEW:
                with self._lock:
                    self._latest_envelope_meta = {
                        "type": obj["type"],
                        "seq": obj["seq"],
                        "frame_id": obj["frame_id"],
                        "board_fingerprint": obj["board_fingerprint"],
                        "ui_fingerprint": obj["ui_fingerprint"],
                    }
                self._record_snapshot(obj["payload"], "tcp")
                self._wake_event.set()
                did_work = True
            else:
                fsd_meta = obj.get("fsd_meta")
                if isinstance(fsd_meta, Mapping):
                    with self._lock:
                        self._latest_envelope_meta = {
                            "type": MSG_PLAYER_VIEW,
                            "seq": 0,
                            "frame_id": int(fsd_meta.get("frame_id") or 0),
                            "board_fingerprint": str(
                                fsd_meta.get("board_fingerprint")
                                or fsd_meta.get("state_fingerprint")
                                or ""
                            ),
                            "ui_fingerprint": str(
                                fsd_meta.get("ui_fingerprint") or ""
                            ),
                        }
                else:
                    with self._lock:
                        self._latest_envelope_meta = None
                self._record_snapshot(obj, "tcp")
                self._wake_event.set()
                did_work = True

    def _read_client(self, sock: socket.socket) -> bool:
        buffer = self._clients.get(sock)
        if buffer is None:
            return False
        try:
            chunk = sock.recv(65536)
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            self._stats.inc("tcp_errors")
            self._close_client(sock)
            self._stats.inc("disconnects")
            self._schedule_backoff(time.monotonic())
            return False
        if not chunk:
            self._close_client(sock)
            self._stats.inc("disconnects")
            self._schedule_backoff(time.monotonic())
            return False
        buffer.extend(chunk)
        self._consume_buffer(sock, buffer)
        return True

    def _poll_fallback(self, now: float) -> None:
        reader = self._fallback_reader
        if reader is None or self._clients:
            return
        if now < self._fallback_next_poll:
            return
        self._fallback_next_poll = now + self.config.fallback_poll_interval_s
        snapshot = reader.read()
        if snapshot is None:
            if reader.last_error is not None:
                self._stats.inc("fallback_errors")
            return
        mtime_ns = reader.last_mtime_ns
        if (
            self._last_tcp_wall_ns is not None
            and mtime_ns is not None
            and mtime_ns <= self._last_tcp_wall_ns
        ):
            return
        self._stats.inc("fallback_reads")
        self._record_snapshot(snapshot, "file")

    def _poll_tcp(self, wait_s: float) -> bool:
        if self._listener is None:
            return False
        with self._lock:
            read_list: list[socket.socket] = [self._listener, *self._clients.keys()]
            write_list: list[socket.socket] = [
                sock
                for sock, buf in self._client_send_bufs.items()
                if buf and sock in self._clients
            ]
        t_sel0 = time.perf_counter()
        try:
            readable, writable, _x = select.select(
                read_list, write_list, [], max(0.0, wait_s)
            )
        except ValueError:
            return False
        except OSError:
            self._stats.inc("tcp_errors")
            self._schedule_backoff(time.monotonic())
            return False
        finally:
            self._last_select_wait_ms += max(
                0.0, (time.perf_counter() - t_sel0) * 1000.0
            )
        did_work = False
        for sock in readable:
            if sock is self._listener:
                if self._accept_ready():
                    did_work = True
            else:
                if self._read_client(sock):
                    did_work = True
        if writable:
            with self._lock:
                if self._flush_outbound_locked():
                    did_work = True
        return did_work

    def poll(self, timeout: float = 0.0) -> dict[str, Any] | None:
        """Return the next new PlayerView (TCP preferred, atomic file fallback)."""
        if not self._started or self._closed:
            raise CompanionStreamError("receiver is not started")
        wait_timeout = _validate_positive(timeout, "timeout", allow_zero=True)
        deadline = time.monotonic() + wait_timeout
        self._last_json_parse_ms = 0.0
        self._last_select_wait_ms = 0.0
        sleep_wait_ms = 0.0

        def _finish_recv(result: dict[str, Any] | None) -> dict[str, Any] | None:
            self._last_recv_timing = {
                "recv_wait_ms": round(
                    max(0.0, self._last_select_wait_ms + sleep_wait_ms), 3
                ),
                "json_parse_ms": round(max(0.0, self._last_json_parse_ms), 3),
                "translate_ms": 0.0,
                "resync_ms": 0.0,
                "source": str(self._latest_source or "unknown"),
            }
            return result

        while True:
            if self._pending:
                return _finish_recv(self._pending.popleft())
            now = time.monotonic()
            remaining = deadline - now
            if remaining < 0.0:
                remaining = 0.0
            if now >= self._next_retry_at:
                # Always give ready TCP data priority over a possibly stale fallback file.
                did_work = self._poll_tcp(0.0)
                if self._pending:
                    return _finish_recv(self._pending.popleft())
                self._poll_fallback(now)
                if self._pending:
                    return _finish_recv(self._pending.popleft())
                if did_work:
                    if time.monotonic() < deadline or wait_timeout == 0.0:
                        continue
                if self._listener is None:
                    return _finish_recv(None)
            if now < self._next_retry_at:
                sleep_for = min(remaining, self._next_retry_at - now)
                if sleep_for > 0.0:
                    t_sl0 = time.perf_counter()
                    time.sleep(sleep_for)
                    sleep_wait_ms += max(
                        0.0, (time.perf_counter() - t_sl0) * 1000.0
                    )
                if time.monotonic() >= deadline:
                    self._poll_fallback(time.monotonic())
                    if self._pending:
                        return _finish_recv(self._pending.popleft())
                    return _finish_recv(None)
                continue
            if time.monotonic() >= deadline:
                return _finish_recv(None)
            wait = min(self.config.poll_interval_s, max(0.0, deadline - time.monotonic()))
            if self._fallback_reader is not None and not self._clients:
                wait = min(
                    wait,
                    max(0.0, self._fallback_next_poll - time.monotonic()),
                )
            self._poll_tcp(wait)
            if self._pending:
                return _finish_recv(self._pending.popleft())
            if time.monotonic() >= deadline:
                self._poll_fallback(time.monotonic())
                return _finish_recv(self._pending.popleft() if self._pending else None)

    def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
        return self.poll(timeout=timeout)

    def latest(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._latest) if self._latest is not None else None

    def iter_views(
        self,
        *,
        timeout: float | None = None,
        max_views: int | None = None,
        idle_timeout_s: float = 0.2,
    ) -> Iterator[dict[str, Any]]:
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        count = 0
        while self._started and not self._closed:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return
                wait = min(idle_timeout_s, remaining)
            else:
                wait = idle_timeout_s
            view = self.poll(timeout=wait)
            if view is None:
                if deadline is not None and time.monotonic() >= deadline:
                    return
                continue
            yield view
            count += 1
            if max_views is not None and count >= max_views:
                return

    def close(self) -> None:
        if self._closed and self._listener is None:
            return
        for sock in list(self._clients):
            self._close_client(sock)
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
        self._closed = True

    def __enter__(self) -> PlayerViewStreamReceiver:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class PlayerViewTcpClient:
    """Client for a TCP NDJSON PlayerView stream with reconnect/backoff."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        connect_timeout_s: float = 0.5,
        read_timeout_s: float = 0.2,
        backoff_initial_s: float = 0.05,
        backoff_max_s: float = 1.0,
        max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
        require_player_view_format: bool = True,
        fallback_path: str | Path | None = None,
        allow_non_loopback: bool = False,
    ) -> None:
        self.config = CompanionStreamConfig(
            host=host,
            port=port,
            poll_interval_s=read_timeout_s,
            accept_timeout_s=connect_timeout_s,
            backoff_initial_s=backoff_initial_s,
            backoff_max_s=backoff_max_s,
            max_line_bytes=max_line_bytes,
            require_player_view_format=require_player_view_format,
            fallback_path=Path(fallback_path) if fallback_path is not None else None,
            allow_non_loopback=allow_non_loopback,
        )
        self._sock: socket.socket | None = None
        self._buffer = bytearray()
        self._backoff_s = self.config.backoff_initial_s
        self._next_connect_at = 0.0
        self._stats = _Stats()
        self._closed = False
        self._fallback_reader = (
            AtomicJsonFallbackReader(
                self.config.fallback_path,
                max_bytes=self.config.max_line_bytes,
                require_player_view_format=self.config.require_player_view_format,
            )
            if self.config.fallback_path is not None
            else None
        )

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats.data)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._buffer.clear()
        self._closed = True

    def _drop_socket(self, now: float) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._buffer.clear()
        self._next_connect_at = now + self._backoff_s
        self._backoff_s = min(self.config.backoff_max_s, self._backoff_s * 2.0)

    def _try_connect(self, timeout: float) -> bool:
        self._stats.inc("connect_attempts")
        try:
            sock = socket.create_connection(
                (self.config.host, self.config.port),
                timeout=max(0.001, min(timeout, self.config.accept_timeout_s)),
            )
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            self._stats.inc("connect_errors")
            self._backoff_s = min(self.config.backoff_max_s, self._backoff_s * 2.0)
            self._next_connect_at = time.monotonic() + self._backoff_s
            return False
        self._sock = sock
        self._buffer.clear()
        self._backoff_s = self.config.backoff_initial_s
        self._stats.inc("reconnects")
        return True

    def _parse_buffer(self) -> dict[str, Any] | None:
        while True:
            newline = self._buffer.find(b"\n")
            if newline < 0:
                if len(self._buffer) > self.config.max_line_bytes:
                    self._stats.inc("frames_invalid")
                    self._drop_socket(time.monotonic())
                return None
            raw_line = bytes(self._buffer[:newline])
            del self._buffer[: newline + 1]
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            if not raw_line.strip():
                continue
            try:
                payload = decode_player_view_line(
                    raw_line,
                    require_player_view_format=self.config.require_player_view_format,
                    max_line_bytes=self.config.max_line_bytes,
                )
            except CompanionStreamProtocolError:
                self._stats.inc("frames_invalid")
                continue
            self._stats.inc("frames_received")
            return payload

    def read_view(self, timeout: float = 0.0) -> dict[str, Any] | None:
        """Read next PlayerView, reconnecting with bounded exponential backoff."""
        if self._closed:
            raise CompanionStreamError("client is closed")
        wait_timeout = _validate_positive(timeout, "timeout", allow_zero=True)
        deadline = time.monotonic() + wait_timeout
        while True:
            if self._sock is not None:
                parsed = self._parse_buffer()
                if parsed is not None:
                    return parsed
            now = time.monotonic()
            remaining = deadline - now
            if self._sock is None:
                if now >= self._next_connect_at:
                    if self._try_connect(remaining if remaining > 0 else 0.05):
                        continue
                if self._fallback_reader is not None:
                    snapshot = self._fallback_reader.read()
                    if snapshot is not None:
                        return snapshot
                now = time.monotonic()
                remaining = deadline - now
                if remaining <= 0.0:
                    return None
                wait = min(
                    remaining,
                    max(0.005, self._next_connect_at - now),
                    self.config.poll_interval_s,
                )
                time.sleep(max(0.0, wait))
                continue
            wait = min(max(0.0, remaining), self.config.poll_interval_s)
            try:
                readable, _w, _x = select.select([self._sock], [], [], wait)
            except (OSError, ValueError):
                self._stats.inc("tcp_errors")
                self._drop_socket(time.monotonic())
                if time.monotonic() >= deadline:
                    return None
                continue
            if not readable:
                if time.monotonic() >= deadline:
                    return self._parse_buffer()
                continue
            try:
                chunk = self._sock.recv(65536)
            except (BlockingIOError, InterruptedError):
                if time.monotonic() >= deadline:
                    return self._parse_buffer()
                continue
            except OSError:
                self._stats.inc("tcp_errors")
                self._stats.inc("disconnects")
                self._drop_socket(time.monotonic())
                if time.monotonic() >= deadline:
                    return None
                continue
            if not chunk:
                self._stats.inc("disconnects")
                self._drop_socket(time.monotonic())
                if time.monotonic() >= deadline:
                    return None
                continue
            self._buffer.extend(chunk)
            parsed = self._parse_buffer()
            if parsed is not None:
                return parsed
            if time.monotonic() >= deadline:
                return None

    def __enter__(self) -> PlayerViewTcpClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
