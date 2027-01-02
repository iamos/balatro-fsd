"""Automatic rotating JSONL logger for Windows 11 live-play sessions.

Per-run files are written under ``artifacts/live_logs/`` (already ignored via
``artifacts/`` in ``.gitignore``) using a timestamped name::

    live_run_YYYYMMDD_HHMMSS_<pid>.jsonl

Rotation policy (deterministic oldest-first by timestamped filename):

* At most ``max_files`` (default 20) ``live_run_*.jsonl`` files are retained,
  including the active run file.
* Total size across retained files is capped at ``max_bytes`` (default 50 MiB,
  ``50 * 1024 * 1024`` bytes). The active run file is capped too: before an
  append that would exceed the cap, older session files are deleted oldest
  first; if the active file alone still would not fit, the active file is
  truncated before writing the newest record. A single record larger than
  ``max_bytes`` is dropped with a warning instead of violating the cap.
* Deletion failures are warning-only and never propagate into gameplay.
* Writes are guarded by a per-instance lock for thread safety.

Public API::

    rotator = LiveLogRotator(log_dir="artifacts/live_logs")
    rotator.write_step(step=1, phase="selecting_hand", ...)
    rotator.write_refusal("BalatroBotRPCError: ...", ...)
    rotator.write_error("state_translation: ...", ...)
    rotator.write_outcome("WIN", ...)
    rotator.close()

All methods accept missing/``None`` fields gracefully and never raise into the
caller. Records stay on the Public-State-Only contract (only caller-provided
public runtime state is logged).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from balatro_fsd.util.json_safe import json_safe_basic as _json_safe

_LOG = logging.getLogger(__name__)

DEFAULT_LIVE_LOG_DIR = Path("artifacts") / "live_logs"
LIVE_LOG_PREFIX = "live_run_"
LIVE_LOG_SUFFIX = ".jsonl"
DEFAULT_MAX_FILES = 20
DEFAULT_MAX_BYTES = 50 * 1024 * 1024

DURABLE_LOG_EVENTS = frozenset(
    {"session_start", "game_over", "critical", "session_end"}
)
RECORD_FIELDS = (
    "timestamp",
    "step",
    "state_source",
    "phase",
    "ante",
    "round",
    "stake",
    "dollars",
    "p_win",
    "action",
    "est_score",
    "pimc_ms",
    "pimc_status",
    "infer_ms",
    "gamestate_rpc_ms",
    "action_rpc_ms",
    "step_total_ms",
    "refused_error",
    "held_jokers",
    "result",
)
SESSION_START_FIELDS = (
    "git_sha",
    "checkpoint",
    "obs_version",
    "weights",
    "device",
    "state_source",
    "deck",
    "stake",
    "auto_restart",
    "seed",
)


def utc_timestamp() -> str:
    """Return the canonical UTC ISO-8601 timestamp used by agent logs."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def summarize_jokers(jokers: Any) -> list[dict[str, Any]]:
    """Return a compact ``[{"slot": int, "name": str}]`` held-joker summary."""
    if not isinstance(jokers, (list, tuple)):
        return []
    summary: list[dict[str, Any]] = []
    for index, item in enumerate(jokers):
        if isinstance(item, Mapping):
            raw_name = item.get("name") or item.get("key") or "unknown"
            raw_slot = item.get("slot", item.get("index", index))
            slot = (
                raw_slot
                if isinstance(raw_slot, int) and not isinstance(raw_slot, bool)
                else index
            )
            entry: dict[str, Any] = {"slot": slot, "name": str(raw_name)}
            raw_key = item.get("key")
            if raw_key is not None and str(raw_key) != str(raw_name):
                entry["key"] = str(raw_key)
            summary.append(entry)
        else:
            summary.append({"slot": index, "name": str(item)})
    return summary


def summarize_state(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Build the compact preceding-state summary attached to refusal/outcome lines."""
    raw_jokers = fields.get("held_jokers")
    if raw_jokers is None:
        raw_jokers = fields.get("jokers")
    return {
        "phase": _json_safe(fields.get("phase")),
        "ante": _json_safe(fields.get("ante")),
        "round": _json_safe(fields.get("round")),
        "stake": _json_safe(fields.get("stake")),
        "dollars": _json_safe(fields.get("dollars")),
        "p_win": _json_safe(fields.get("p_win")),
        "action": _json_safe(fields.get("action")),
        "est_score": _json_safe(fields.get("est_score")),
        "held_jokers": summarize_jokers(raw_jokers),
    }


def normalize_result(result: Any) -> str:
    """Map a terminal outcome (``win``/``loss``/...) to ``WIN`` or ``LOSS``."""
    text = str(result).strip().lower()
    if text in ("win", "won", "game_won", "victory", "run_win"):
        return "WIN"
    if text in ("loss", "lose", "lost", "game_over", "game_lost", "defeat", "run_loss"):
        return "LOSS"
    return str(result).strip().upper() or "UNKNOWN"


def _record_requires_fsync(record: Mapping[str, Any]) -> bool:
    event = str(record.get("event") or "").strip().lower()
    if event in DURABLE_LOG_EVENTS:
        return True
    if record.get("terminal") is True:
        return True
    severity = str(record.get("severity") or "").strip().lower()
    return severity == "critical"


def _sanitize_filename_label(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("._-") or "UNKNOWN"


def _default_warn(message: str) -> None:
    try:
        stream = sys.stderr
        if stream is not None:
            stream.write(f"[live_logs] warning: {message}\n")
            stream.flush()
    except Exception as _exc:
        _LOG.debug("suppressed non-fatal error at L174: %s", _exc)


class LiveLogRotator:
    """Thread-safe, self-rotating JSONL writer with a small per-step API."""

    def __init__(
        self,
        log_dir: str | Path | None = None,
        *,
        max_files: int = DEFAULT_MAX_FILES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        pid: int | None = None,
        warn: Callable[[str], None] | None = None,
        timestamp: datetime | None = None,
        deck: str | None = None,
        stake: str | None = None,
        lazy: bool = False,
    ) -> None:
        if int(max_files) < 1:
            raise ValueError("max_files must be >= 1")
        if int(max_bytes) < 1:
            raise ValueError("max_bytes must be >= 1")
        self.log_dir = Path(DEFAULT_LIVE_LOG_DIR if log_dir is None else log_dir)
        self.max_files = int(max_files)
        self.max_bytes = int(max_bytes)
        self.pid = int(pid) if pid is not None else os.getpid()
        self._warn_cb = warn
        self._lock = threading.RLock()
        self._failed_deletes: set[Path] = set()
        self._handle: Any = None
        self._size = 0
        self._enabled = True
        self._closed = False
        self.path: Path | None = None
        self.deck: str | None = deck
        self.stake: str | None = stake
        self._session_metadata: dict[str, Any] = {}
        self._session_started = False
        self._header_bytes = 0

        if lazy:
            return
        if deck is not None and stake is not None:
            self.start_run(deck, stake, timestamp=timestamp)
            return

        with self._lock:
            if not self._ensure_dir():
                return
            self._cleanup_before_new_file()
            moment = timestamp if timestamp is not None else datetime.now(UTC)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)
            self._open_new_file(moment.strftime("%Y%m%d_%H%M%S"))

    def _ensure_dir(self) -> bool:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._warn(
                f"cannot create live log directory {self.log_dir}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._enabled = False
            return False
        return True

    def set_session_metadata(self, **fields: Any) -> None:
        """Store session_start header fields for the current/future run files."""
        with self._lock:
            checkpoint = fields.get("checkpoint")
            if isinstance(checkpoint, str) and checkpoint:
                fields["checkpoint"] = os.path.basename(
                    checkpoint.replace("\\", "/")
                )
            self._session_metadata.update(fields)

    def _session_start_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": utc_timestamp(),
            "event": "session_start",
        }
        for key in SESSION_START_FIELDS:
            record[key] = self._session_metadata.get(key)
        if self.deck is not None:
            record["deck"] = self.deck
        if self.stake is not None:
            record["stake"] = self.stake
        return _json_safe(record)

    def _write_session_header(self) -> bool:
        if self._session_started:
            return False
        ok = self._write_record(self._session_start_record())
        if ok:
            self._session_started = True
            self._header_bytes = self._size
        return ok

    def write_session_start(self, **fields: Any) -> bool:
        """Write/update the once-per-file ``session_start`` header.

        If metadata is supplied after run creation but before any other record
        has been appended, the header line is rewritten in place so it remains
        the file's first line with complete metadata.
        """
        with self._lock:
            if fields:
                self.set_session_metadata(**fields)
            if not self._enabled or self._closed or self._handle is None:
                return False
            if not self._session_started:
                return self._write_session_header()
            if self._header_bytes <= 0 or self._size != self._header_bytes:
                return False
            record = self._session_start_record()
            try:
                line = (
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
                data = line.encode("utf-8")
            except (TypeError, ValueError):
                return False
            if len(data) > self.max_bytes:
                return False
            try:
                self._handle.seek(0)
                self._handle.write(line)
                self._handle.truncate(len(data))
                self._handle.flush()
                try:
                    os.fsync(self._handle.fileno())
                except (OSError, ValueError, AttributeError) as exc:
                    self._warn(
                        f"failed to fsync live log session header: "
                        f"{type(exc).__name__}: {exc}"
                    )
                self._size = len(data)
                self._header_bytes = len(data)
                return True
            except OSError as exc:
                self._warn(
                    f"failed to rewrite session header: {type(exc).__name__}: {exc}"
                )
                return False

    def _open_run_file(
        self, deck: str, stake: str, moment: datetime
    ) -> tuple[Path, Any] | None:
        safe_deck = _sanitize_filename_label(deck)
        safe_stake = _sanitize_filename_label(stake)
        stamp = moment.strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}-{safe_deck}-{safe_stake}"
        suffix_index = 1
        while suffix_index <= 1000:
            suffix = "" if suffix_index == 1 else f"-{suffix_index}"
            candidate = self.log_dir / f"{base}{suffix}{LIVE_LOG_SUFFIX}"
            try:
                handle = candidate.open(
                    "x", encoding="utf-8", newline="\n", buffering=1
                )
            except FileExistsError:
                suffix_index += 1
                continue
            except OSError as exc:
                self._warn(
                    f"cannot create live log file {candidate.name}: "
                    f"{type(exc).__name__}: {exc}"
                )
                self._enabled = False
                return None
            return candidate, handle
        self._warn(f"cannot allocate unique live log file for {base}")
        self._enabled = False
        return None

    def start_run(
        self,
        deck: Any,
        stake: Any,
        *,
        timestamp: datetime | None = None,
        session_fields: Mapping[str, Any] | None = None,
    ) -> Path | None:
        """Close any open run log and open a fresh per-run file with header."""
        with self._lock:
            if self._closed:
                return None
            self._close_current_handle()
            self._session_started = False
            self._header_bytes = 0
            self._enabled = True
            if session_fields and "seed" in session_fields:
                self.set_session_metadata(**dict(session_fields))
            else:
                self._session_metadata.pop("seed", None)
                if session_fields:
                    self.set_session_metadata(**dict(session_fields))
            if not self._ensure_dir():
                return None
            self._cleanup_before_new_file()
            moment = timestamp if timestamp is not None else datetime.now(UTC)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)
            opened = self._open_run_file(str(deck), str(stake), moment)
            if opened is None:
                self.path = None
                return None
            path, handle = opened
            self.path = path
            self._handle = handle
            self._size = 0
            self.deck = str(deck)
            self.stake = str(stake)
            if not self._write_session_header():
                self._close_current_handle()
                self.path = None
                return None
            return path

    def _remove_if_empty(self, path: Path | None) -> bool:
        if path is None:
            return False
        try:
            if path.parent != self.log_dir or not path.is_file():
                return False
            if path.stat().st_size != 0:
                return False
            path.unlink()
            return True
        except OSError:
            return False

    def _close_current_handle(self) -> None:
        handle = self._handle
        current_path = self.path
        self._handle = None
        self._size = 0
        self._session_started = False
        self._header_bytes = 0
        if handle is not None:
            try:
                handle.flush()
                handle.close()
            except OSError as exc:
                self._warn(
                    f"failed to close live log: {type(exc).__name__}: {exc}"
                )
        self._remove_if_empty(current_path)

    def end_run(self) -> None:
        """Finish the current run file (flush/close) while keeping usable."""
        with self._lock:
            if self._closed:
                return
            self._close_current_handle()
            self._session_metadata.pop("seed", None)
            self.path = None

    # -- rotation / filesystem helpers -------------------------------------

    def _warn(self, message: str) -> None:
        callback = self._warn_cb or _default_warn
        try:
            callback(message)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L447: %s", _exc)

    def _list_managed_files(self, active: Path | None) -> list[tuple[Path, int]]:
        entries: list[tuple[Path, int]] = []
        patterns = (
            f"{LIVE_LOG_PREFIX}*{LIVE_LOG_SUFFIX}",
            f"????????_??????-*{LIVE_LOG_SUFFIX}",
        )
        candidates: dict[str, Path] = {}
        try:
            for pattern in patterns:
                for entry in self.log_dir.glob(pattern):
                    candidates[entry.name] = entry
        except OSError as exc:
            self._warn(
                f"cannot scan live log directory {self.log_dir}: "
                f"{type(exc).__name__}: {exc}"
            )
            return []
        for name in sorted(candidates):
            entry = candidates[name]
            try:
                if not entry.is_file():
                    continue
                if active is not None and entry.name == active.name:
                    continue
                size = entry.stat().st_size
            except OSError:
                continue
            entries.append((entry, int(size)))
        entries.sort(key=lambda item: item[0].name)
        return entries

    def _safe_unlink(self, path: Path) -> bool:
        if path in self._failed_deletes:
            return False
        try:
            if path.parent != self.log_dir:
                self._failed_deletes.add(path)
                self._warn(f"refusing to delete path outside log dir: {path.name}")
                return False
            path.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError as exc:
            self._failed_deletes.add(path)
            self._warn(
                f"failed to delete old live log {path.name}: "
                f"{type(exc).__name__}: {exc}"
            )
            return False

    def _purge_zero_byte_entries(
        self, entries: list[tuple[Path, int]]
    ) -> list[tuple[Path, int]]:
        kept: list[tuple[Path, int]] = []
        for path, size in entries:
            if size == 0 and self._safe_unlink(path):
                continue
            kept.append((path, size))
        return kept

    def _cleanup_before_new_file(self) -> None:
        remaining = self._purge_zero_byte_entries(self._list_managed_files(None))
        if not remaining:
            return
        # Reserve one slot for the new active file.
        while remaining and len(remaining) >= self.max_files:
            path, _size = remaining.pop(0)
            self._safe_unlink(path)
        # The new active file starts empty; fit existing files within max_bytes.
        total = sum(size for _path, size in remaining)
        while remaining and total > self.max_bytes:
            path, size = remaining.pop(0)
            self._safe_unlink(path)
            total -= size

    def _open_new_file(self, stamp: str) -> None:
        suffix_index = 0
        while True:
            suffix = "" if suffix_index == 0 else f"_{suffix_index}"
            candidate = (
                self.log_dir
                / f"{LIVE_LOG_PREFIX}{stamp}_{self.pid}{suffix}{LIVE_LOG_SUFFIX}"
            )
            try:
                handle = candidate.open(
                    "x", encoding="utf-8", newline="\n", buffering=1
                )
            except FileExistsError:
                suffix_index += 1
                if suffix_index > 1000:
                    self._warn(
                        f"cannot allocate unique live log file for stamp {stamp}"
                    )
                    self._enabled = False
                    return
                continue
            except OSError as exc:
                self._warn(
                    f"cannot create live log file {candidate.name}: "
                    f"{type(exc).__name__}: {exc}"
                )
                self._enabled = False
                return
            self.path = candidate
            self._handle = handle
            self._size = 0
            return

    def _enforce_before_append(self, line_bytes: int) -> None:
        active = self.path
        remaining = self._purge_zero_byte_entries(self._list_managed_files(active))
        while remaining and (1 + len(remaining)) > self.max_files:
            path, _size = remaining.pop(0)
            self._safe_unlink(path)
        total = self._size + sum(size for _path, size in remaining)
        while remaining and (total + line_bytes) > self.max_bytes:
            path, size = remaining.pop(0)
            self._safe_unlink(path)
            total -= size
        if (self._size + line_bytes) > self.max_bytes:
            try:
                if self._handle is not None:
                    self._handle.seek(0)
                    self._handle.truncate(0)
                    self._handle.flush()
                self._size = 0
                name = self.path.name if self.path is not None else "?"
                self._warn(
                    f"truncated active live log {name} to enforce "
                    f"max_bytes={self.max_bytes}"
                )
            except OSError as exc:
                self._warn(
                    f"failed to truncate active live log: {type(exc).__name__}: {exc}"
                )

    # -- record building / writing -----------------------------------------

    @staticmethod
    def _build_record(fields: Mapping[str, Any]) -> dict[str, Any]:
        remaining = dict(fields)
        timestamp = remaining.pop("timestamp", None) or utc_timestamp()
        held_raw = remaining.pop("held_jokers", None)
        if held_raw is None:
            held_raw = remaining.pop("jokers", None)
        else:
            remaining.pop("jokers", None)
        record: dict[str, Any] = {
            "timestamp": timestamp,
            "step": remaining.pop("step", None),
            "state_source": remaining.pop("state_source", None),
            "phase": remaining.pop("phase", None),
            "ante": remaining.pop("ante", None),
            "round": remaining.pop("round", None),
            "stake": remaining.pop("stake", None),
            "dollars": remaining.pop("dollars", None),
            "p_win": remaining.pop("p_win", None),
            "action": remaining.pop("action", None),
            "est_score": remaining.pop("est_score", None),
            "pimc_ms": remaining.pop("pimc_ms", None),
            "pimc_status": remaining.pop("pimc_status", None),
            "infer_ms": remaining.pop("infer_ms", None),
            "gamestate_rpc_ms": remaining.pop("gamestate_rpc_ms", None),
            "action_rpc_ms": remaining.pop("action_rpc_ms", None),
            "step_total_ms": remaining.pop("step_total_ms", None),
            "refused_error": remaining.pop("refused_error", None),
            "held_jokers": summarize_jokers(held_raw),
            "result": remaining.pop("result", None),
        }
        record.update(remaining)
        for key in ("infer_ms", "gamestate_rpc_ms", "action_rpc_ms", "step_total_ms"):
            raw_value = record.get(key)
            if (
                isinstance(raw_value, (int, float))
                and not isinstance(raw_value, bool)
                and math.isfinite(float(raw_value))
                and float(raw_value) >= 0.0
            ):
                record[key] = round(float(raw_value), 2)
            else:
                record[key] = None
        return _json_safe(record)

    @staticmethod
    def _preceding_state(record: Mapping[str, Any]) -> dict[str, Any]:
        provided = record.get("preceding_state")
        if isinstance(provided, Mapping):
            summary = summarize_state(provided)
            for key, value in provided.items():
                text_key = str(key)
                if text_key not in summary:
                    summary[text_key] = _json_safe(value)
            return summary
        return summarize_state(record)

    def _write_record(self, record: dict[str, Any]) -> bool:
        with self._lock:
            if not self._enabled or self._closed or self._handle is None:
                return False
            try:
                text = json.dumps(
                    record, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
            except (TypeError, ValueError):
                try:
                    text = json.dumps(
                        _json_safe(record),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                except (TypeError, ValueError) as exc:
                    self._warn(f"failed to serialize live log record: {exc}")
                    return False
            line = text + "\n"
            data = line.encode("utf-8")
            if len(data) > self.max_bytes:
                self._warn(
                    f"dropping live log record of {len(data)} bytes "
                    f"(max_bytes={self.max_bytes})"
                )
                return False
            try:
                if not self.log_dir.is_dir():
                    self.log_dir.mkdir(parents=True, exist_ok=True)
                self._enforce_before_append(len(data))
                if not self._enabled or self._handle is None:
                    return False
                self._handle.write(line)
                self._handle.flush()
                if _record_requires_fsync(record):
                    try:
                        os.fsync(self._handle.fileno())
                    except (OSError, ValueError, AttributeError) as exc:
                        self._warn(
                            f"failed to fsync durable live log record: "
                            f"{type(exc).__name__}: {exc}"
                        )
                self._size += len(data)
                return True
            except OSError as exc:
                self._warn(
                    f"failed to append live log: {type(exc).__name__}: {exc}"
                )
                return False

    # -- public logging API ------------------------------------------------

    def write_step(self, **fields: Any) -> bool:
        """Write one compact per-step JSONL record."""
        record = self._build_record(fields)
        record.setdefault("event", "step")
        return self._write_record(record)

    def write_refusal(self, error: Any, **fields: Any) -> bool:
        """Write a refusal record including the preceding-state summary."""
        payload = dict(fields)
        payload["refused_error"] = str(error)
        record = self._build_record(payload)
        record["event"] = "refused"
        record["preceding_state"] = self._preceding_state(record)
        return self._write_record(record)

    def write_error(self, error: Any, **fields: Any) -> bool:
        """Write a non-refusal error record (inference/state/transport)."""
        payload = dict(fields)
        payload["error"] = str(error)
        record = self._build_record(payload)
        record["event"] = "error"
        return self._write_record(record)

    def write_outcome(self, result: Any, **fields: Any) -> bool:
        """Write the final WIN/LOSS outcome record with preceding-state summary."""
        payload = dict(fields)
        payload["result"] = normalize_result(result)
        payload["terminal"] = True
        record = self._build_record(payload)
        record["event"] = "game_over"
        record["terminal"] = True
        record["result"] = payload["result"]
        record.setdefault("seed", None)
        record.setdefault("blind_name", None)
        record.setdefault("blind_key", None)
        record["preceding_state"] = self._preceding_state(record)
        return self._write_record(record)

    def flush(self) -> None:
        """Flush buffered data; failures are warning-only."""
        with self._lock:
            if self._handle is None:
                return
            try:
                self._handle.flush()
            except OSError as exc:
                self._warn(f"failed to flush live log: {type(exc).__name__}: {exc}")

    def sync(self) -> bool:
        """Flush and fsync the active file handle; failures are warning-only."""
        with self._lock:
            handle = self._handle
            if handle is None:
                return False
            try:
                handle.flush()
                os.fsync(handle.fileno())
                return True
            except (OSError, ValueError, AttributeError) as exc:
                self._warn(f"failed to sync live log: {type(exc).__name__}: {exc}")
                return False

    def write_record(self, record: Mapping[str, Any]) -> bool:
        """Write an already-built JSONL record verbatim (additive/raw events)."""
        if not isinstance(record, Mapping):
            return False
        return self._write_record(dict(record))

    def close(self) -> None:
        """Close the active file handle; safe to call more than once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._close_current_handle()

    def __enter__(self) -> LiveLogRotator:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L784: %s", _exc)
