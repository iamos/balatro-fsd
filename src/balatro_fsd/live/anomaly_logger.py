"""Async-safe live anomaly logging for Windows 11 live play.

This module provides two small, independent pieces that sit on top of the
existing rotating JSONL logger (``LiveLogRotator``):

``AsyncRunLogger``
    A hybrid asynchronous/synchronous run logger.  Normal per-step records are
    enqueued to a dedicated background writer thread (FIFO, ~0ms main-thread
    blocking) and flushed to the OS after every line.  Critical/anomaly,
    ``error`` and ``session_end`` records first drain already-queued work
    (bounded to ``1.5s``) and then perform a synchronous write + flush +
    ``os.fsync``.  Process hooks (``sys.excepthook``, ``threading.excepthook``,
    ``atexit``, SIGINT/SIGTERM) durably record unhandled exceptions and
    unclean exits, and ``faulthandler`` captures hard C-level crashes in
    ``artifacts/live_logs/fsd_crash_fault.log`` with safe size rotation.

``LiveAnomalyDetector``
    Structured WARNING/CRITICAL detection for live-play anomalies.  It emits
    additive JSONL records with ``event`` in ``warning|critical|session_end``
    plus ``severity``, ``code``, ``message`` and ``context``.  WARNING records
    are flood-controlled to at most 3 per ``(code, ante, round)``.

All public logging methods are warning-only on internal I/O failures (including
Windows ``PermissionError``) and never raise into the agent's main loop.
Records remain strictly Public-State-Only: only caller-provided public runtime
fields/snapshots are included.
"""

from __future__ import annotations

import atexit
import faulthandler
import json
import logging
import math
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import balatro_fsd.bridge.live_log_rotator as _rotator_mod
from balatro_fsd.bridge.live_log_rotator import LiveLogRotator

_LOG = logging.getLogger(__name__)

DEFAULT_LIVE_LOG_DIR = _rotator_mod.DEFAULT_LIVE_LOG_DIR
FAULTHANDLER_LOG_NAME = "fsd_crash_fault.log"
FAULTHANDLER_MAX_BYTES = 512 * 1024
DEFAULT_DRAIN_TIMEOUT_S = 1.5
WARNING_FLOOD_LIMIT = 3

SLOW_RPC_THRESHOLD_MS = 15000.0
SLOW_INFER_THRESHOLD_MS = 500.0
SLOW_INFER_WARMUP_STEP = 1
SCORE_DRIFT_RATIO = 3.0
REPEATED_REFUSED_THRESHOLD = 2
CONSECUTIVE_TIMEOUT_THRESHOLD = 2
FP_MISMATCH_BURST_THRESHOLD = 3
ACTION_DEADLOCK_COOLDOWN_S = 5.0

# CRITICAL anomaly codes.
CODE_UNHANDLED_EXCEPTION = "UNHANDLED_EXCEPTION"
CODE_RPC_DISCONNECT = "RPC_DISCONNECT"
CODE_CONSECUTIVE_TIMEOUT = "CONSECUTIVE_TIMEOUT"
CODE_ACTION_DEADLOCK = "ACTION_DEADLOCK"
CODE_UNCLEAN_EXIT = "UNCLEAN_EXIT"

# WARNING anomaly codes.
CODE_EXPORTER_FALLBACK = "EXPORTER_FALLBACK"
CODE_SIM2LIVE_SCORE_DRIFT = "SIM2LIVE_SCORE_DRIFT"
CODE_REPEATED_REFUSED = "REPEATED_REFUSED"
CODE_SLOW_RPC = "SLOW_RPC"
CODE_SLOW_INFER = "SLOW_INFER"
CODE_PIMC_FALLBACK = "PIMC_FALLBACK"
CODE_FP_MISMATCH_BURST = "FP_MISMATCH_BURST"

# Score-drift is expected to be noisy for blind effects that change scoring
# mechanics unpredictably from public state.  These public boss keys/names are
# excluded in addition to rounds with hidden Jokers or zero-score gains.
SPECIAL_SCORE_DRIFT_BOSS_KEYS = frozenset(
    {
        "bl_flint",
        "bl_arm",
        "bl_eye",
        "bl_mouth",
        "bl_psychic",
        "bl_needle",
        "bl_water",
        "bl_amber_acorn",
        "bl_cerulean_bell",
        "bl_plant",
        "bl_pillar",
        "bl_head",
        "bl_club",
        "bl_window",
        "bl_goad",
        "bl_verdant_leaf",
        "bl_crimson_heart",
    }
)
SPECIAL_SCORE_DRIFT_BOSS_NAMES = frozenset(
    {
        "the flint",
        "the arm",
        "the eye",
        "the mouth",
        "the psychic",
        "the needle",
        "the water",
        "amber acorn",
        "cerulean bell",
        "the plant",
        "the pillar",
        "the head",
        "the club",
        "the window",
        "the goad",
        "verdant leaf",
        "crimson heart",
    }
)

_PUBLIC_SNAPSHOT_KEYS = (
    "phase",
    "ante",
    "round",
    "stake",
    "dollars",
    "chips",
    "blind_chips",
    "hands_left",
    "discards_left",
    "won",
    "hand_size",
    "consumables",
    "shop_items",
    "pack_cards",
)

_SPECIAL_SENTINEL = object()


def _json_safe(value: Any) -> Any:
    """Convert *value* into a JSON-serializable structure without raising."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _utc_timestamp() -> str:
    return _rotator_mod.utc_timestamp()


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def resolve_pure_infer_ms(
    infer_ms: Any = None,
    *,
    infer_with_pad_ms: Any = None,
    dwell_pad_ms: Any = None,
) -> float | None:
    """Return pure inference/compute latency excluding intentional pacing dwell.

    ``infer_with_pad_ms`` is the total inference-wrapper wall time (including
    the overlap scheduler's deliberate ``dwell_pad_ms`` pacing sleep), while
    ``dwell_pad_ms`` is only that pacing sleep.  When both are supplied, the
    pure compute latency is ``max(0, total - dwell)``; this is robust even for
    legacy callers that passed the combined total as ``infer_ms``.  When only
    ``infer_ms`` + ``dwell_pad_ms`` are supplied (legacy combined input), the
    pacing dwell is subtracted as well.  When only ``infer_ms`` is supplied
    (legacy API / already-pure value), it is returned non-negative unchanged.
    """
    total = _safe_float(infer_with_pad_ms)
    pad = _safe_float(dwell_pad_ms)
    direct = _safe_float(infer_ms)
    if total is not None and pad is not None:
        return max(0.0, total - max(0.0, pad))
    if direct is not None:
        if pad is not None:
            return max(0.0, direct - max(0.0, pad))
        return max(0.0, direct)
    if total is not None:
        return max(0.0, total)
    return None


def _summarize_public_jokers(jokers: Any) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    if not isinstance(jokers, (list, tuple)):
        return summary
    for index, item in enumerate(jokers):
        if isinstance(item, Mapping):
            raw_slot = item.get("slot", item.get("index", index))
            slot = (
                raw_slot
                if isinstance(raw_slot, int) and not isinstance(raw_slot, bool)
                else index
            )
            name = item.get("name") or item.get("key") or "unknown"
            entry: dict[str, Any] = {"slot": slot, "name": str(name)}
            if item.get("key") is not None and str(item.get("key")) != str(name):
                entry["key"] = str(item.get("key"))
            summary.append(entry)
        else:
            summary.append({"slot": index, "name": str(item)})
    return summary


def _summarize_public_blind(blind: Any) -> dict[str, Any] | None:
    if not isinstance(blind, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in ("slot", "key", "name", "is_boss", "chips_required"):
        if key in blind:
            out[key] = _json_safe(blind.get(key))
    return out or None


def prepare_faulthandler_file(
    path: str | Path,
    *,
    max_bytes: int = FAULTHANDLER_MAX_BYTES,
    warn: Callable[[str], None] | None = None,
) -> bool:
    """Rotate *path* to ``path.1`` when it exceeds *max_bytes*.

    Rotation failures (for example Windows ``PermissionError`` while the file
    is locked) are warning-only and never raise.  Returns ``True`` when a
    rotation occurred.
    """
    target = Path(path)
    try:
        if not target.exists():
            return False
        if target.stat().st_size <= int(max_bytes):
            return False
    except OSError as exc:
        _warn(warn, f"cannot inspect faulthandler log {target.name}: {type(exc).__name__}: {exc}")
        return False
    backup = target.with_name(target.name + ".1")
    try:
        if backup.exists():
            backup.unlink()
    except OSError as exc:
        _warn(
            warn,
            f"cannot remove old faulthandler rotation {backup.name}: "
            f"{type(exc).__name__}: {exc}",
        )
        return False
    try:
        target.replace(backup)
        return True
    except OSError as exc:
        _warn(
            warn,
            f"cannot rotate faulthandler log {target.name}: {type(exc).__name__}: {exc}",
        )
        return False


def _warn(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        try:
            callback(message)
            return
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L298: %s", _exc)
    try:
        stream = sys.stderr
        if stream is not None:
            stream.write(f"[live_anomaly] warning: {message}\n")
            stream.flush()
    except Exception as _exc:
        _LOG.debug("suppressed non-fatal error at L305: %s", _exc)


class AsyncRunLogger:
    """Hybrid async/sync rotating JSONL logger with crash hooks."""

    def __init__(
        self,
        log_dir: str | Path | None = None,
        *,
        max_files: int | None = None,
        max_bytes: int | None = None,
        pid: int | None = None,
        warn: Callable[[str], None] | None = None,
        timestamp: datetime | None = None,
        deck: str | None = None,
        stake: str | None = None,
        lazy: bool = False,
        detector: Any = None,
        install_hooks: bool = True,
        enable_faulthandler: bool = True,
        fault_log_path: str | Path | None = None,
        drain_timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S,
    ) -> None:
        self._warn_cb = warn
        self._drain_timeout_s = max(0.0, float(drain_timeout_s))
        self._log_dir_explicit = Path(log_dir) if log_dir is not None else None
        self._fault_log_path = (
            Path(fault_log_path) if fault_log_path is not None else None
        )
        self._enable_faulthandler = bool(enable_faulthandler)
        self._fault_handle: Any = None
        self._fault_prev_enabled = False
        self._fault_path_active: Path | None = None
        self._max_fault_bytes = FAULTHANDLER_MAX_BYTES

        self._rotator = LiveLogRotator(
            log_dir=log_dir,
            max_files=int(
                _rotator_mod.DEFAULT_MAX_FILES if max_files is None else max_files
            ),
            max_bytes=int(
                _rotator_mod.DEFAULT_MAX_BYTES if max_bytes is None else max_bytes
            ),
            pid=pid,
            warn=self._warn,
            timestamp=timestamp,
            deck=deck,
            stake=stake,
            lazy=lazy,
        )

        self._queue: queue.Queue[Any] = queue.Queue()
        self._cond = threading.Condition()
        self._io_lock = threading.RLock()
        self._pending = 0
        self._closing = False
        self._closed = False
        self._sync_fallback = False
        self._stop_sentinel = object()
        self._detector: Any = None
        self._last_public_state: dict[str, Any] | None = None
        self._clean_exit = False
        self._unhandled_recorded = False
        self._atexit_fired = False
        self._signal_in_progress = False

        self._hooks_installed = False
        self._orig_sys_excepthook: Any = None
        self._orig_threading_excepthook: Any = None
        self._installed_sys_hook: Any = None
        self._installed_threading_hook: Any = None
        self._installed_atexit: Any = None
        self._prev_signal_handlers: dict[int, Any] = {}
        self._installed_signal_handler: Any = None

        self._thread = threading.Thread(
            target=self._writer_loop,
            name="balatro-live-log-writer",
            daemon=True,
        )
        try:
            self._thread.start()
        except Exception as exc:  # pragma: no cover - unusual runtime failure
            self._warn(f"failed to start live log writer thread: {type(exc).__name__}: {exc}")
            self._sync_fallback = True

        if detector is not None:
            self.attach_detector(detector)
        if install_hooks:
            self._install_hooks()
        if self._enable_faulthandler and not lazy:
            self._ensure_faulthandler()

        if deck is not None and stake is not None and self._detector is not None:
            self._detector.start_new_run(str(deck), str(stake))

    # ------------------------------------------------------------------
    # Properties / basic helpers
    # ------------------------------------------------------------------
    @property
    def path(self) -> Path | None:
        return self._rotator.path

    @property
    def rotator(self) -> LiveLogRotator:
        return self._rotator

    @property
    def detector(self) -> Any:
        return self._detector

    @property
    def fault_log_path(self) -> Path:
        return self._resolve_fault_log_path()

    def set_detector(self, detector: Any) -> None:
        self._detector = detector

    def attach_detector(self, detector: Any) -> None:
        self._detector = detector
        setter = getattr(detector, "set_logger", None)
        if callable(setter):
            try:
                setter(self)
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L431: %s", _exc)

    def _warn(self, message: str) -> None:
        _warn(self._warn_cb, message)

    def _resolve_fault_log_path(self) -> Path:
        if self._fault_log_path is not None:
            return self._fault_log_path
        if self._log_dir_explicit is not None:
            base = self._log_dir_explicit
        else:
            # Resolve dynamically so tests patching DEFAULT_LIVE_LOG_DIR work.
            base = Path(_rotator_mod.DEFAULT_LIVE_LOG_DIR)
        return base / FAULTHANDLER_LOG_NAME

    def _set_clean_exit(self, clean: bool) -> None:
        self._clean_exit = bool(clean)

    # ------------------------------------------------------------------
    # Queue / background writer
    # ------------------------------------------------------------------
    def _submit_async(self, kind: str, payload: Any) -> bool:
        try:
            if self._closed or self._closing:
                return False
            if self._sync_fallback:
                with self._io_lock:
                    if self._closed:
                        return False
                    self._execute_job(kind, payload)
                return True
            with self._cond:
                if self._closed or self._closing:
                    return False
                self._pending += 1
                try:
                    self._queue.put_nowait((kind, payload))
                except Exception:
                    self._pending = max(0, self._pending - 1)
                    raise
                self._cond.notify_all()
            return True
        except Exception as exc:
            self._warn(f"failed to enqueue live log record: {type(exc).__name__}: {exc}")
            return False

    def _submit_sync(self, kind: str, payload: Any) -> bool:
        try:
            if self._closed:
                return False
            self._drain_bounded(self._drain_timeout_s)
            with self._io_lock:
                if self._closed:
                    return False
                ok = self._execute_job(kind, payload)
                if ok:
                    try:
                        self._rotator.sync()
                    except Exception as exc:
                        self._warn(
                            f"failed to fsync live log: {type(exc).__name__}: {exc}"
                        )
                return bool(ok)
        except Exception as exc:
            self._warn(f"failed to write synchronous live log record: {type(exc).__name__}: {exc}")
            return False

    def _writer_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is self._stop_sentinel:
                try:
                    self._queue.task_done()
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L505: %s", _exc)
                return
            try:
                kind, payload = job
                with self._io_lock:
                    self._execute_job(kind, payload)
            except Exception as exc:
                self._warn(
                    f"live log writer failed on one record: {type(exc).__name__}: {exc}"
                )
            finally:
                try:
                    self._queue.task_done()
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L519: %s", _exc)
                with self._cond:
                    self._pending = max(0, self._pending - 1)
                    if self._pending <= 0:
                        self._pending = 0
                        self._cond.notify_all()

    def _execute_job(self, kind: str, payload: Any) -> bool:
        if kind == "step":
            return bool(self._rotator.write_step(**payload))
        if kind == "refusal":
            error, fields = payload
            return bool(self._rotator.write_refusal(error, **fields))
        if kind == "error":
            error, fields = payload
            return bool(self._rotator.write_error(error, **fields))
        if kind == "outcome":
            result, fields = payload
            return bool(self._rotator.write_outcome(result, **fields))
        if kind == "raw":
            return bool(self._rotator.write_record(payload))
        return False

    def _drain_bounded(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def drain(self, timeout: float | None = None) -> bool:
        """Wait for queued async records to be written.

        ``timeout`` of ``None`` waits until the queue is empty (bounded by the
        writer thread staying alive).  Returns ``True`` when fully drained.
        """
        try:
            if timeout is not None:
                return self._drain_bounded(float(timeout))
            while True:
                with self._cond:
                    if self._pending == 0:
                        return True
                    if not self._sync_fallback and not self._thread.is_alive():
                        return self._pending == 0
                    self._cond.wait(timeout=0.25)
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Run lifecycle / legacy compatible API
    # ------------------------------------------------------------------
    def set_session_metadata(self, **fields: Any) -> None:
        try:
            with self._io_lock:
                self._rotator.set_session_metadata(**fields)
        except Exception as exc:
            self._warn(f"set_session_metadata failed: {type(exc).__name__}: {exc}")

    def start_run(
        self,
        deck: Any,
        stake: Any,
        *,
        timestamp: datetime | None = None,
        session_fields: Mapping[str, Any] | None = None,
    ) -> Path | None:
        try:
            self.drain(timeout=5.0)
            with self._io_lock:
                if self._closed:
                    return None
                path = self._rotator.start_run(
                    deck,
                    stake,
                    timestamp=timestamp,
                    session_fields=session_fields,
                )
                if path is not None:
                    self._clean_exit = False
                    self._unhandled_recorded = False
                    if self._detector is not None:
                        try:
                            self._detector.start_new_run(str(deck), str(stake))
                        except Exception as exc:
                            self._warn(
                                "detector start_new_run failed: "
                                f"{type(exc).__name__}: {exc}"
                            )
                    if self._enable_faulthandler:
                        self._ensure_faulthandler()
                return path
        except Exception as exc:
            self._warn(f"start_run failed: {type(exc).__name__}: {exc}")
            return None

    def end_run(self) -> None:
        try:
            self.drain(timeout=5.0)
            with self._io_lock:
                if not self._closed:
                    self._rotator.end_run()
        except Exception as exc:
            self._warn(f"end_run failed: {type(exc).__name__}: {exc}")

    def write_step(self, **fields: Any) -> bool:
        try:
            return self._submit_async("step", dict(fields))
        except Exception as exc:
            self._warn(f"write_step failed: {type(exc).__name__}: {exc}")
            return False

    def write_refusal(self, error: Any, **fields: Any) -> bool:
        try:
            return self._submit_async("refusal", (str(error), dict(fields)))
        except Exception as exc:
            self._warn(f"write_refusal failed: {type(exc).__name__}: {exc}")
            return False

    def write_error(self, error: Any, **fields: Any) -> bool:
        try:
            return self._submit_sync("error", (str(error), dict(fields)))
        except Exception as exc:
            self._warn(f"write_error failed: {type(exc).__name__}: {exc}")
            return False

    def write_outcome(self, result: Any, **fields: Any) -> bool:
        try:
            # Terminal outcome records are synchronous + fsync so taskkill /F
            # cannot leave a 0-byte or missing game_over record.
            return self._submit_sync("outcome", (result, dict(fields)))
        except Exception as exc:
            self._warn(f"write_outcome failed: {type(exc).__name__}: {exc}")
            return False

    # ------------------------------------------------------------------
    # Anomaly / session event API
    # ------------------------------------------------------------------
    def write_anomaly(
        self,
        severity: str,
        code: str,
        message: str,
        *,
        context: Any = None,
        event: str | None = None,
        sync: bool | None = None,
        **extra: Any,
    ) -> bool:
        try:
            severity_text = str(severity)
            event_text = str(event) if event is not None else severity_text
            record: dict[str, Any] = {
                "timestamp": _utc_timestamp(),
                "event": event_text,
                "severity": severity_text,
                "code": str(code),
                "message": str(message),
                "context": _json_safe(context) if context is not None else {},
            }
            for key, value in extra.items():
                if key in ("event", "severity", "code", "message", "context", "timestamp"):
                    continue
                record[key] = _json_safe(value)
            if sync is None:
                sync = severity_text.lower() in ("critical", "error") or event_text.lower() in (
                    "critical",
                    "error",
                    "session_end",
                )
            if sync:
                return self._submit_sync("raw", record)
            return self._submit_async("raw", record)
        except Exception as exc:
            self._warn(f"write_anomaly failed: {type(exc).__name__}: {exc}")
            return False

    def write_event(self, record: Mapping[str, Any], *, sync: bool = False) -> bool:
        """Write an already-built raw JSONL record."""
        try:
            if not isinstance(record, Mapping):
                return False
            payload = dict(record)
            event_name = str(payload.get("event") or "").strip().lower()
            severity = str(payload.get("severity") or "").strip().lower()
            durable_event = event_name in (
                "session_start",
                "game_over",
                "critical",
                "error",
                "session_end",
            ) or severity == "critical"
            if sync or durable_event:
                return self._submit_sync("raw", payload)
            return self._submit_async("raw", payload)
        except Exception as exc:
            self._warn(f"write_event failed: {type(exc).__name__}: {exc}")
            return False

    def write_session_start(self, **fields: Any) -> bool:
        try:
            self._drain_bounded(self._drain_timeout_s)
            with self._io_lock:
                ok = bool(self._rotator.write_session_start(**fields))
                if ok:
                    try:
                        self._rotator.sync()
                    except Exception as exc:
                        self._warn(
                            f"failed to fsync live log session_start: "
                            f"{type(exc).__name__}: {exc}"
                        )
                return ok
        except Exception as exc:
            self._warn(f"write_session_start failed: {type(exc).__name__}: {exc}")
            return False

    def write_session_end(
        self,
        summary: Mapping[str, Any] | None = None,
        *,
        clean_exit: bool = True,
        seed: str | None = None,
    ) -> bool:
        """Write the durable ``session_end`` summary record."""
        try:
            clean = bool(clean_exit)
            detector = self._detector
            if not clean and detector is not None:
                try:
                    detector.record_unclean_exit("session ended with clean_exit=False")
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L754: %s", _exc)
            if summary is None and detector is not None:
                try:
                    summary_data = dict(detector.build_session_end(clean_exit=clean))
                except Exception as exc:
                    self._warn(f"build_session_end failed: {type(exc).__name__}: {exc}")
                    summary_data = {}
            elif summary is not None:
                summary_data = dict(summary)
                summary_data.setdefault("clean_exit", clean)
            else:
                summary_data = {
                    "warnings_count": 0,
                    "criticals_count": 0,
                    "top_anomaly_codes": [],
                    "clean_exit": clean,
                    "suppressed_count": 0,
                }
            summary_data["clean_exit"] = clean
            clean_seed = seed if isinstance(seed, str) and len(seed) > 0 else None
            if clean_seed is not None:
                summary_data["seed"] = clean_seed
            else:
                raw_seed = summary_data.get("seed")
                summary_data["seed"] = (
                    raw_seed if isinstance(raw_seed, str) and len(raw_seed) > 0 else None
                )
            summary_safe = _json_safe(summary_data)
            record: dict[str, Any] = {
                "timestamp": _utc_timestamp(),
                "event": "session_end",
                "severity": "info",
                "code": "SESSION_END",
                "message": "live run session ended",
                "seed": summary_data["seed"],
                "context": summary_safe,
            }
            if isinstance(summary_safe, Mapping):
                for key, value in summary_safe.items():
                    if key not in record:
                        record[key] = value
            if clean:
                self._clean_exit = True
            ok = self._submit_sync("raw", record)
            return ok
        except Exception as exc:
            self._warn(f"write_session_end failed: {type(exc).__name__}: {exc}")
            return False

    def set_last_public_state(self, snapshot: Mapping[str, Any] | None) -> None:
        try:
            if isinstance(snapshot, Mapping):
                self._last_public_state = dict(_json_safe(snapshot))
            elif snapshot is None:
                self._last_public_state = None
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L810: %s", _exc)

    def mark_clean_exit(self, clean: bool = True) -> None:
        self._clean_exit = bool(clean)

    # ------------------------------------------------------------------
    # faulthandler crash capture
    # ------------------------------------------------------------------
    def _ensure_faulthandler(self) -> None:
        if not self._enable_faulthandler:
            return
        path = self._resolve_fault_log_path()
        try:
            if self._fault_handle is not None:
                if self._fault_path_active == path:
                    try:
                        if path.exists() and path.stat().st_size > self._max_fault_bytes:
                            self._rotate_faulthandler_locked()
                            return
                        return
                    except OSError:
                        return
                else:
                    self._close_faulthandler_locked()
            path.parent.mkdir(parents=True, exist_ok=True)
            prepare_faulthandler_file(
                path, max_bytes=self._max_fault_bytes, warn=self._warn
            )
            handle = path.open("a", encoding="utf-8")
            self._fault_prev_enabled = bool(faulthandler.is_enabled())
            faulthandler.enable(file=handle, all_threads=True)
            self._fault_handle = handle
            self._fault_path_active = path
        except Exception as exc:
            self._warn(
                f"failed to enable faulthandler crash log {path.name}: "
                f"{type(exc).__name__}: {exc}"
            )
            try:
                handle = self._fault_handle
                if handle is not None:
                    handle.close()
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L853: %s", _exc)
            self._fault_handle = None
            self._fault_path_active = None

    def _rotate_faulthandler_locked(self) -> None:
        path = self._fault_path_active or self._resolve_fault_log_path()
        self._close_faulthandler_handle_only()
        prepare_faulthandler_file(path, max_bytes=self._max_fault_bytes, warn=self._warn)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a", encoding="utf-8")
            prev = bool(faulthandler.is_enabled())
            faulthandler.enable(file=handle, all_threads=True)
            self._fault_prev_enabled = prev
            self._fault_handle = handle
            self._fault_path_active = path
        except Exception as exc:
            self._warn(
                f"failed to reopen faulthandler crash log {path.name}: "
                f"{type(exc).__name__}: {exc}"
            )
            self._fault_handle = None

    def _close_faulthandler_handle_only(self) -> None:
        try:
            if faulthandler.is_enabled():
                faulthandler.disable()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L881: %s", _exc)
        handle = self._fault_handle
        self._fault_handle = None
        if handle is not None:
            try:
                handle.close()
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L888: %s", _exc)

    def _close_faulthandler_locked(self) -> None:
        self._close_faulthandler_handle_only()
        self._fault_path_active = None
        try:
            if self._fault_prev_enabled and not faulthandler.is_enabled():
                faulthandler.enable()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L897: %s", _exc)
        self._fault_prev_enabled = False

    def rotate_faulthandler_log(self) -> bool:
        """Reopen the faulthandler dump file, rotating when >512 KiB."""
        try:
            with self._io_lock:
                if self._closed or not self._enable_faulthandler:
                    return False
                path = self._resolve_fault_log_path()
                self._close_faulthandler_handle_only()
                self._fault_path_active = None
                rotated = prepare_faulthandler_file(
                    path, max_bytes=self._max_fault_bytes, warn=self._warn
                )
                self._ensure_faulthandler()
                return rotated
        except Exception as exc:
            self._warn(f"rotate_faulthandler_log failed: {type(exc).__name__}: {exc}")
            return False

    # ------------------------------------------------------------------
    # Process hooks
    # ------------------------------------------------------------------
    def _install_hooks(self) -> None:
        if self._hooks_installed:
            return
        try:
            self._orig_sys_excepthook = sys.excepthook
            self._installed_sys_hook = self._sys_excepthook
            sys.excepthook = self._installed_sys_hook
        except Exception as exc:
            self._warn(f"failed to install sys.excepthook: {type(exc).__name__}: {exc}")
        try:
            self._orig_threading_excepthook = threading.excepthook
            self._installed_threading_hook = self._threading_excepthook
            threading.excepthook = self._installed_threading_hook
        except Exception as exc:
            self._warn(
                f"failed to install threading.excepthook: {type(exc).__name__}: {exc}"
            )
        try:
            self._installed_atexit = self._atexit_handler
            atexit.register(self._installed_atexit)
        except Exception as exc:
            self._warn(f"failed to register atexit handler: {type(exc).__name__}: {exc}")
            self._installed_atexit = None
        try:
            if threading.current_thread() is threading.main_thread():
                self._installed_signal_handler = self._signal_handler
                for sig_name in ("SIGINT", "SIGTERM"):
                    sig = getattr(signal, sig_name, None)
                    if sig is None:
                        continue
                    try:
                        prev = signal.getsignal(sig)
                        signal.signal(sig, self._installed_signal_handler)
                    except (ValueError, OSError, RuntimeError):
                        continue
                    self._prev_signal_handlers[int(sig)] = prev
        except Exception as exc:
            self._warn(f"failed to install signal handlers: {type(exc).__name__}: {exc}")
        self._hooks_installed = True

    def _restore_hooks(self) -> None:
        if not self._hooks_installed:
            return
        self._hooks_installed = False
        try:
            if self._installed_sys_hook is not None and sys.excepthook is self._installed_sys_hook:
                sys.excepthook = self._orig_sys_excepthook or sys.__excepthook__
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L969: %s", _exc)
        try:
            if (
                self._installed_threading_hook is not None
                and threading.excepthook is self._installed_threading_hook
            ):
                threading.excepthook = (
                    self._orig_threading_excepthook or threading.__excepthook__
                )
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L979: %s", _exc)
        try:
            if self._installed_atexit is not None:
                atexit.unregister(self._installed_atexit)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L984: %s", _exc)
        self._installed_atexit = None
        handler = self._installed_signal_handler
        if handler is not None:
            for sig_num, prev in list(self._prev_signal_handlers.items()):
                try:
                    sig = signal.Signals(sig_num)
                    if signal.getsignal(sig) is handler:
                        signal.signal(sig, prev)
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L994: %s", _exc)
                    continue
            self._prev_signal_handlers.clear()
        self._installed_signal_handler = None
        self._installed_sys_hook = None
        self._installed_threading_hook = None

    def handle_unhandled_exception(
        self,
        exc_type: Any = None,
        exc_value: Any = None,
        exc_tb: Any = None,
        *,
        snapshot: Mapping[str, Any] | None = None,
        message: str | None = None,
        traceback_text: str | None = None,
        thread_name: str | None = None,
    ) -> bool:
        """Synchronously record an UNHANDLED_EXCEPTION critical event."""
        self._unhandled_recorded = True
        self._clean_exit = False
        try:
            if self._detector is not None:
                return bool(
                    self._detector.record_unhandled_exception(
                        exc_type,
                        exc_value,
                        exc_tb,
                        snapshot=snapshot,
                        message=message,
                        traceback_text=traceback_text,
                        thread_name=thread_name,
                    )
                )
            if exc_type is not None:
                tb_text = traceback_text or "".join(
                    traceback.format_exception(exc_type, exc_value, exc_tb)
                )
                exc_name = getattr(exc_type, "__name__", str(exc_type))
                exc_msg = str(exc_value) if exc_value is not None else ""
            else:
                tb_text = traceback_text or "".join(traceback.format_stack())
                exc_name = "Exception"
                exc_msg = ""
            public_state = (
                dict(snapshot) if isinstance(snapshot, Mapping) else self._last_public_state
            )
            context = {
                "exception_type": exc_name,
                "exception_message": exc_msg,
                "traceback": tb_text,
                "last_public_state": public_state,
            }
            if thread_name:
                context["thread_name"] = thread_name
            text = message or (
                f"unhandled exception: {exc_name}: {exc_msg}"
                if exc_msg
                else f"unhandled exception: {exc_name}"
            )
            return self.write_anomaly(
                "critical",
                CODE_UNHANDLED_EXCEPTION,
                text,
                context=context,
                event="critical",
                sync=True,
            )
        except Exception as exc:
            self._warn(f"handle_unhandled_exception failed: {type(exc).__name__}: {exc}")
            return False

    def _sys_excepthook(self, exc_type: Any, exc_value: Any, exc_tb: Any) -> None:
        try:
            self.handle_unhandled_exception(exc_type, exc_value, exc_tb)
            self.drain(timeout=None)
            self.close()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1071: %s", _exc)
        original = self._orig_sys_excepthook
        try:
            if callable(original):
                original(exc_type, exc_value, exc_tb)
            else:
                sys.__excepthook__(exc_type, exc_value, exc_tb)
        except Exception:
            try:
                sys.__excepthook__(exc_type, exc_value, exc_tb)
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L1082: %s", _exc)

    def _threading_excepthook(self, args: Any) -> None:
        try:
            thread_obj = getattr(args, "thread", None)
            thread_name = getattr(thread_obj, "name", None)
            self.handle_unhandled_exception(
                getattr(args, "exc_type", None),
                getattr(args, "exc_value", None),
                getattr(args, "exc_traceback", None),
                thread_name=str(thread_name) if thread_name else None,
            )
            self.drain(timeout=None)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1096: %s", _exc)
        original = self._orig_threading_excepthook
        try:
            if callable(original):
                original(args)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1102: %s", _exc)

    def _atexit_handler(self) -> None:
        if self._atexit_fired or self._closed:
            return
        self._atexit_fired = True
        try:
            if not self._clean_exit:
                if self._detector is not None:
                    self._detector.record_unclean_exit(
                        "process exited without clean-exit flag"
                    )
                else:
                    self._write_unclean_exit_fallback(
                        "process exited without clean-exit flag"
                    )
                self.drain(timeout=None)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1120: %s", _exc)
        try:
            self.close()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1124: %s", _exc)

    def _write_unclean_exit_fallback(
        self,
        reason: str,
        *,
        signal_name: str | None = None,
        traceback_text: str | None = None,
    ) -> bool:
        context = {
            "reason": reason,
            "last_public_state": self._last_public_state,
            "traceback": traceback_text or "".join(traceback.format_stack(limit=20)),
        }
        if signal_name:
            context["signal_name"] = signal_name
        return self.write_anomaly(
            "critical",
            CODE_UNCLEAN_EXIT,
            f"unclean exit: {reason}",
            context=context,
            event="critical",
            sync=True,
        )

    def _signal_handler(self, signum: int, frame: Any) -> None:
        if self._signal_in_progress:
            return
        prev = self._prev_signal_handlers.get(int(signum))
        self._signal_in_progress = True
        try:
            try:
                sig_name = signal.Signals(signum).name
            except Exception:
                sig_name = str(signum)
            try:
                stack_text = (
                    "".join(traceback.format_stack(frame))
                    if frame is not None
                    else "".join(traceback.format_stack(limit=20))
                )
            except Exception:
                stack_text = ""
            self._clean_exit = False
            try:
                if self._detector is not None:
                    self._detector.record_unclean_exit(
                        f"terminated by signal {sig_name}",
                        signal_name=sig_name,
                        traceback_text=stack_text,
                    )
                else:
                    self._write_unclean_exit_fallback(
                        f"terminated by signal {sig_name}",
                        signal_name=sig_name,
                        traceback_text=stack_text,
                    )
                self.drain(timeout=None)
                self.close()
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L1184: %s", _exc)
        finally:
            self._signal_in_progress = False
        if callable(prev):
            prev(signum, frame)
            return
        try:
            if signum == int(getattr(signal, "SIGINT", 2)):
                raise KeyboardInterrupt
            if prev == getattr(signal, "SIG_IGN", None):
                return
            signal.signal(signum, signal.SIG_DFL)
            try:
                os.kill(os.getpid(), signum)
            except Exception:
                os._exit(128 + int(signum))
        except KeyboardInterrupt:
            raise

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Drain queued records, stop the writer, restore hooks, close files."""
        try:
            with self._cond:
                if self._closing and self._closed:
                    return
                self._closing = True
                was_sync_fallback = self._sync_fallback
                thread_alive = (
                    not was_sync_fallback and self._thread.is_alive()
                )
            if thread_alive:
                try:
                    self._queue.put(self._stop_sentinel)
                except Exception:
                    thread_alive = False
                if thread_alive:
                    self._thread.join(timeout=10.0)
                    if self._thread.is_alive():
                        self._warn("live log writer thread did not stop within 10s")
            else:
                # Process any remaining jobs synchronously if the thread never ran.
                with self._io_lock:
                    while True:
                        try:
                            job = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            if job is self._stop_sentinel:
                                continue
                            kind, payload = job
                            self._execute_job(kind, payload)
                        except Exception as exc:
                            self._warn(
                                f"live log synchronous drain failed: {type(exc).__name__}: {exc}"
                            )
                        finally:
                            try:
                                self._queue.task_done()
                            except Exception as _exc:
                                _LOG.debug("suppressed non-fatal error at L1247: %s", _exc)
                with self._cond:
                    self._pending = 0
                    self._cond.notify_all()
            with self._cond:
                self._closed = True
            self._restore_hooks()
            self._close_faulthandler_locked()
            with self._io_lock:
                try:
                    self._rotator.close()
                except Exception as exc:
                    self._warn(f"closing rotator failed: {type(exc).__name__}: {exc}")
        except Exception as exc:
            self._warn(f"close failed: {type(exc).__name__}: {exc}")
            try:
                self._closed = True
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L1265: %s", _exc)

    def __enter__(self) -> AsyncRunLogger:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L1277: %s", _exc)


class LiveAnomalyDetector:
    """Structured WARNING/CRITICAL anomaly detector for live-play logs."""

    def __init__(
        self,
        logger: Any,
        *,
        state_source: str | None = "exporter",
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.logger = logger
        self._state_source = str(state_source) if state_source is not None else None
        self._warn_cb = warn
        # Counters / summaries for the current run.
        self.warnings_count = 0
        self.criticals_count = 0
        self.suppressed_count = 0
        self._code_counts: dict[str, int] = {}
        self._warning_code_counts: dict[str, int] = {}
        self._critical_code_counts: dict[str, int] = {}
        self._suppressed_by_code: dict[str, int] = {}
        self._flood_counts: dict[tuple[Any, Any, Any], int] = {}
        self._suppressed_keys: dict[tuple[Any, Any, Any], int] = {}
        # Consecutive / per-run state.
        self.current_ante: Any = None
        self.current_round: Any = None
        self.current_step: Any = None
        self.last_public_snapshot: dict[str, Any] | None = None
        self.run_deck: str | None = None
        self.run_stake: str | None = None
        self._last_refused_action_key: str | None = None
        self._consecutive_refusals = 0
        self._consecutive_timeouts = 0
        self._consecutive_fp_mismatch = 0
        self._pending_play_hand: dict[str, Any] | None = None
        self._last_deadlock_step: Any = None
        self._last_deadlock_at: float | None = None
        self._deadlock_suppressed_count = 0
        self._unclean_exit_recorded = False
        self._unhandled_exception_recorded = False
        setter = getattr(logger, "set_detector", None)
        if callable(setter):
            try:
                setter(self)
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L1325: %s", _exc)

    def set_logger(self, logger: Any) -> None:
        self.logger = logger

    def _warn(self, message: str) -> None:
        _warn(self._warn_cb, message)

    def start_new_run(self, deck: Any = None, stake: Any = None) -> None:
        """Reset per-run detector state for a fresh run log."""
        self.warnings_count = 0
        self.criticals_count = 0
        self.suppressed_count = 0
        self._code_counts.clear()
        self._warning_code_counts.clear()
        self._critical_code_counts.clear()
        self._suppressed_by_code.clear()
        self._flood_counts.clear()
        self._suppressed_keys.clear()
        self.current_ante = None
        self.current_round = None
        self.current_step = None
        self.last_public_snapshot = None
        self.run_deck = str(deck) if deck is not None else None
        self.run_stake = str(stake) if stake is not None else None
        self._last_refused_action_key = None
        self._consecutive_refusals = 0
        self._consecutive_timeouts = 0
        self._consecutive_fp_mismatch = 0
        self._pending_play_hand = None
        self._last_deadlock_step = None
        self._last_deadlock_at = None
        self._deadlock_suppressed_count = 0
        self._unclean_exit_recorded = False
        self._unhandled_exception_recorded = False

    # ------------------------------------------------------------------
    # Dispatch helpers
    # ------------------------------------------------------------------
    def _dispatch(
        self,
        event: str,
        severity: str,
        code: str,
        message: str,
        context: Mapping[str, Any],
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> bool:
        fields: dict[str, Any] = {}
        if step is not None:
            fields["step"] = step
        if ante is not None:
            fields["ante"] = ante
        if round is not None:
            fields["round"] = round
        if extra:
            reserved_keys = (
                "event",
                "severity",
                "code",
                "message",
                "context",
                "timestamp",
            )
            fields.update(
                {
                    key: value
                    for key, value in extra.items()
                    if key not in reserved_keys
                }
            )
        writer = getattr(self.logger, "write_anomaly", None)
        try:
            if callable(writer):
                return bool(
                    writer(
                        severity,
                        code,
                        message,
                        context=dict(_json_safe(context)),
                        event=event,
                        **fields,
                    )
                )
            write_event = getattr(self.logger, "write_event", None)
            if callable(write_event):
                record = {
                    "timestamp": _utc_timestamp(),
                    "event": event,
                    "severity": severity,
                    "code": code,
                    "message": message,
                    "context": _json_safe(context),
                    **fields,
                }
                return bool(write_event(record))
            if callable(self.logger):
                return bool(
                    self.logger(
                        {
                            "timestamp": _utc_timestamp(),
                            "event": event,
                            "severity": severity,
                            "code": code,
                            "message": message,
                            "context": _json_safe(context),
                            **fields,
                        }
                    )
                )
        except Exception as exc:
            self._warn(f"anomaly dispatch failed for {code}: {type(exc).__name__}: {exc}")
        return False

    def _emit_critical(
        self,
        code: str,
        message: str,
        context: Mapping[str, Any],
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> bool:
        ante_val = ante if ante is not None else self.current_ante
        round_val = round if round is not None else self.current_round
        ctx = dict(context)
        if ante_val is not None and "ante" not in ctx:
            ctx["ante"] = ante_val
        if round_val is not None and "round" not in ctx:
            ctx["round"] = round_val
        self.criticals_count += 1
        self._code_counts[code] = self._code_counts.get(code, 0) + 1
        self._critical_code_counts[code] = self._critical_code_counts.get(code, 0) + 1
        return self._dispatch(
            "critical",
            "critical",
            code,
            message,
            ctx,
            step=step if step is not None else self.current_step,
            ante=ante_val,
            round=round_val,
            extra=extra,
        )

    def _emit_warning(
        self,
        code: str,
        message: str,
        context: Mapping[str, Any],
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> bool:
        ante_val = ante if ante is not None else self.current_ante
        round_val = round if round is not None else self.current_round
        key = (code, ante_val, round_val)
        count = self._flood_counts.get(key, 0)
        if count >= WARNING_FLOOD_LIMIT:
            self.suppressed_count += 1
            self._suppressed_by_code[code] = self._suppressed_by_code.get(code, 0) + 1
            self._suppressed_keys[key] = self._suppressed_keys.get(key, 0) + 1
            return False
        self._flood_counts[key] = count + 1
        ctx = dict(context)
        if ante_val is not None and "ante" not in ctx:
            ctx["ante"] = ante_val
        if round_val is not None and "round" not in ctx:
            ctx["round"] = round_val
        self.warnings_count += 1
        self._code_counts[code] = self._code_counts.get(code, 0) + 1
        self._warning_code_counts[code] = self._warning_code_counts.get(code, 0) + 1
        return self._dispatch(
            "warning",
            "warning",
            code,
            message,
            ctx,
            step=step if step is not None else self.current_step,
            ante=ante_val,
            round=round_val,
            extra=extra,
        )

    # ------------------------------------------------------------------
    # Public state tracking
    # ------------------------------------------------------------------
    def observe_public_state(
        self,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        extra_public: Mapping[str, Any] | None = None,
    ) -> None:
        public: dict[str, Any] = {}
        if isinstance(summary, Mapping):
            for key in _PUBLIC_SNAPSHOT_KEYS:
                if key in summary and summary.get(key) is not None:
                    public[key] = _json_safe(summary.get(key))
            if "jokers" in summary and isinstance(summary.get("jokers"), int):
                public["joker_count"] = summary.get("jokers")
        if isinstance(snapshot, Mapping):
            for key in _PUBLIC_SNAPSHOT_KEYS:
                if key in snapshot:
                    public[key] = _json_safe(snapshot.get(key))
            if "jokers" in snapshot:
                public["held_jokers"] = _json_safe(
                    _summarize_public_jokers(snapshot.get("jokers"))
                )
            if "blind" in snapshot:
                blind_summary = _summarize_public_blind(snapshot.get("blind"))
                if blind_summary is not None:
                    public["blind"] = blind_summary
        if isinstance(extra_public, Mapping):
            for key, value in extra_public.items():
                if value is not None:
                    public[str(key)] = _json_safe(value)
        if public:
            existing = dict(self.last_public_snapshot or {})
            existing.update(public)
            self.last_public_snapshot = existing
            setter = getattr(self.logger, "set_last_public_state", None)
            if callable(setter):
                try:
                    setter(existing)
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L1562: %s", _exc)
        if ante is not None:
            self.current_ante = _safe_int(ante) if _safe_int(ante) is not None else ante
        elif isinstance(snapshot, Mapping) and snapshot.get("ante") is not None:
            val = _safe_int(snapshot.get("ante"))
            if val is not None:
                self.current_ante = val
        elif isinstance(summary, Mapping) and summary.get("ante") is not None:
            val = _safe_int(summary.get("ante"))
            if val is not None:
                self.current_ante = val
        if round is not None:
            val = _safe_int(round)
            self.current_round = val if val is not None else round
        elif isinstance(snapshot, Mapping) and snapshot.get("round") is not None:
            val = _safe_int(snapshot.get("round"))
            if val is not None:
                self.current_round = val
        elif isinstance(summary, Mapping) and summary.get("round") is not None:
            val = _safe_int(summary.get("round"))
            if val is not None:
                self.current_round = val
        if step is not None:
            val = _safe_int(step)
            self.current_step = val if val is not None else step

    # ------------------------------------------------------------------
    # Latency detection
    # ------------------------------------------------------------------
    def observe_slow_rpc(
        self,
        action_rpc_ms: Any = None,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        ms = _safe_float(action_rpc_ms)
        if ms is None or ms <= SLOW_RPC_THRESHOLD_MS:
            return False
        context = {
            "action_rpc_ms": ms,
            "threshold_ms": SLOW_RPC_THRESHOLD_MS,
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_SLOW_RPC,
            f"action RPC latency {ms:.1f}ms exceeded {SLOW_RPC_THRESHOLD_MS:.0f}ms",
            context,
            step=step,
            ante=ante,
            round=round,
        )

    def observe_slow_infer(
        self,
        infer_ms: Any = None,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        dwell_pad_ms: Any = None,
        infer_with_pad_ms: Any = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        step_val = _safe_int(step)
        if step_val == SLOW_INFER_WARMUP_STEP or (
            step_val is None and step == SLOW_INFER_WARMUP_STEP
        ):
            return False
        # Only pure inference/compute latency may trigger SLOW_INFER;
        # intentional normal-pacing dwell padding is excluded.
        ms = resolve_pure_infer_ms(
            infer_ms,
            infer_with_pad_ms=infer_with_pad_ms,
            dwell_pad_ms=dwell_pad_ms,
        )
        if ms is None or ms <= SLOW_INFER_THRESHOLD_MS:
            return False
        context = {
            "infer_ms": ms,
            "threshold_ms": SLOW_INFER_THRESHOLD_MS,
            "step": step_val if step_val is not None else step,
        }
        dwell_val = _safe_float(dwell_pad_ms)
        total_val = _safe_float(infer_with_pad_ms)
        if dwell_val is not None:
            context["dwell_pad_ms"] = max(0.0, dwell_val)
        if total_val is not None:
            context["infer_with_pad_ms"] = max(0.0, total_val)
        context.update({k: v for k, v in extra.items() if v is not None})
        return self._emit_warning(
            CODE_SLOW_INFER,
            f"inference latency {ms:.1f}ms exceeded {SLOW_INFER_THRESHOLD_MS:.0f}ms",
            context,
            step=step,
            ante=ante,
            round=round,
        )

    def observe_step(
        self,
        step: Any = None,
        *,
        ante: Any = None,
        round: Any = None,
        infer_ms: Any = None,
        infer_with_pad_ms: Any = None,
        dwell_pad_ms: Any = None,
        action_rpc_ms: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        action: Any = None,
        p_win: Any = None,
        est_score: Any = None,
        fingerprint_mismatch: bool | None = None,
        **extra: Any,
    ) -> None:
        extra_public = {}
        if action is not None:
            extra_public["action"] = action
        if p_win is not None:
            extra_public["p_win"] = p_win
        if est_score is not None:
            extra_public["est_score"] = est_score
        if snapshot is not None or summary is not None or extra_public:
            self.observe_public_state(
                snapshot,
                summary,
                step=step,
                ante=ante,
                round=round,
                extra_public=extra_public or None,
            )
        elif step is not None:
            self.observe_public_state(step=step, ante=ante, round=round)
        if action_rpc_ms is not None:
            self.observe_slow_rpc(
                action_rpc_ms,
                step=step,
                ante=ante,
                round=round,
                **extra,
            )
        if (
            infer_ms is not None
            or infer_with_pad_ms is not None
            or dwell_pad_ms is not None
        ):
            self.observe_slow_infer(
                infer_ms,
                step=step,
                ante=ante,
                round=round,
                dwell_pad_ms=dwell_pad_ms,
                infer_with_pad_ms=infer_with_pad_ms,
                **extra,
            )
        if fingerprint_mismatch is not None:
            self.observe_fingerprint_mismatch(
                bool(fingerprint_mismatch),
                step=step,
                ante=ante,
                round=round,
                snapshot=snapshot,
                summary=summary,
            )

    # ------------------------------------------------------------------
    # Exporter fallback
    # ------------------------------------------------------------------
    def observe_exporter_fallback(
        self,
        fallback_reason: Any = None,
        *,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        state_source: str | None = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        configured = state_source if state_source is not None else self._state_source
        if configured is not None and str(configured) != "exporter":
            return False
        reason = str(fallback_reason) if fallback_reason is not None else "unknown"
        context = {
            "reason": reason,
            "fallback_reason": reason,
            "state_source": "exporter",
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_EXPORTER_FALLBACK,
            f"exporter state source fell back to balatrobot: {reason}",
            context,
            step=step,
            ante=ante,
            round=round,
        )

    # ------------------------------------------------------------------
    # Sim2Live score drift
    # ------------------------------------------------------------------
    @staticmethod
    def _snapshot_boss_info(
        snapshot: Mapping[str, Any] | None,
    ) -> tuple[str | None, str | None, bool]:
        if not isinstance(snapshot, Mapping):
            return None, None, False
        key = snapshot.get("boss_key")
        name = snapshot.get("boss_name")
        blind = snapshot.get("blind")
        is_boss = False
        if isinstance(blind, Mapping):
            if key is None:
                key = blind.get("key") or blind.get("blind_key")
            if name is None:
                name = blind.get("name")
            is_boss = bool(blind.get("is_boss")) or str(blind.get("slot") or "").lower() == "boss"
        if key is None:
            key = snapshot.get("upcoming_boss_key")
        return (
            str(key) if key is not None else None,
            str(name) if name is not None else None,
            is_boss,
        )

    @staticmethod
    def _has_hidden_jokers(snapshot: Mapping[str, Any] | None) -> bool:
        if not isinstance(snapshot, Mapping):
            return False
        jokers = snapshot.get("jokers")
        if not isinstance(jokers, (list, tuple)):
            return False
        for joker in jokers:
            if not isinstance(joker, Mapping):
                continue
            key = str(joker.get("key") or "").strip().lower()
            name = str(joker.get("name") or "").strip().lower()
            if (
                key in ("hidden", "j_hidden")
                or name in ("hidden joker", "hidden")
                or joker.get("hidden") is True
                or joker.get("face_down") is True
            ):
                return True
        return False

    @staticmethod
    def _is_special_boss(
        boss_key: str | None, boss_name: str | None, *, is_boss: bool = False
    ) -> bool:
        if boss_key:
            key_norm = str(boss_key).strip().lower().replace(" ", "_")
            if key_norm in SPECIAL_SCORE_DRIFT_BOSS_KEYS:
                return True
        if boss_name:
            name_norm = str(boss_name).strip().lower()
            if name_norm in SPECIAL_SCORE_DRIFT_BOSS_NAMES:
                return True
        return False

    @staticmethod
    def _is_play_hand_action(action: Any) -> bool:
        if isinstance(action, (list, tuple)) and action:
            return str(action[0]) == "PlayHand"
        return False

    @staticmethod
    def _play_state_key(snapshot: Mapping[str, Any] | None) -> str | None:
        """Stable public-state key for PlayHand followup matching (no hidden data)."""
        if not isinstance(snapshot, Mapping):
            return None
        hand = snapshot.get("hand")
        hand_sig: list[Any] = (
            [
                [
                    card.get("index"),
                    card.get("sort_id"),
                    card.get("key"),
                    card.get("rank"),
                    card.get("suit"),
                    card.get("enhancement"),
                ]
                for card in hand
                if isinstance(card, Mapping)
            ]
            if isinstance(hand, (list, tuple))
            else []
        )
        blind = snapshot.get("blind")
        blind_key = blind.get("key") if isinstance(blind, Mapping) else None
        payload = {
            "phase": snapshot.get("phase"),
            "ante": snapshot.get("ante"),
            "round": snapshot.get("round"),
            "chips": snapshot.get("chips"),
            "hands_left": snapshot.get("hands_left"),
            "discards_left": snapshot.get("discards_left"),
            "blind_key": blind_key,
            "blind_chips": snapshot.get("blind_chips"),
            "hand": hand_sig,
        }
        try:
            return json.dumps(
                _json_safe(payload), ensure_ascii=False, sort_keys=True, default=str
            )
        except Exception:
            return None

    def record_play_hand(
        self,
        *,
        est_score: Any = None,
        chips_before: Any = None,
        action: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        hidden_joker: bool | None = None,
        special_boss: bool | None = None,
        boss_key: Any = None,
        boss_name: Any = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        if action is not None and not self._is_play_hand_action(action):
            self._pending_play_hand = None
            return False
        if est_score is None:
            est_score = extra.get("expected_score")
        if chips_before is None and isinstance(snapshot, Mapping):
            chips_before = snapshot.get("chips")
        if ante is None and isinstance(snapshot, Mapping):
            ante = snapshot.get("ante")
        if ante is None and isinstance(summary, Mapping):
            ante = summary.get("ante")
        if round is None and isinstance(snapshot, Mapping):
            round = snapshot.get("round")
        if round is None and isinstance(summary, Mapping):
            round = summary.get("round")
        ante_val = _safe_int(ante) if ante is not None else self.current_ante
        round_val = _safe_int(round) if round is not None else self.current_round
        est_val = _safe_float(est_score)
        chips_val = _safe_float(chips_before)
        snap_boss_key, snap_boss_name, snap_is_boss = self._snapshot_boss_info(snapshot)
        resolved_boss_key = boss_key if boss_key is not None else snap_boss_key
        resolved_boss_name = boss_name if boss_name is not None else snap_boss_name
        hidden = bool(
            hidden_joker
            if hidden_joker is not None
            else self._has_hidden_jokers(snapshot)
        )
        special = bool(
            special_boss
            if special_boss is not None
            else (
                self._is_special_boss(
                    str(resolved_boss_key) if resolved_boss_key is not None else None,
                    str(resolved_boss_name) if resolved_boss_name is not None else None,
                    is_boss=snap_is_boss,
                )
                or bool(extra.get("boss_exception"))
            )
        )
        if hidden or special or est_val is None or est_val <= 0.0 or chips_val is None:
            self._pending_play_hand = None
            return False
        self._pending_play_hand = {
            "est_score": est_val,
            "chips_before": chips_val,
            "ante": ante_val,
            "round": round_val,
            "action": _json_safe(action),
            "state_key": self._play_state_key(snapshot),
            "hidden_joker": hidden,
            "special_boss": special,
            "boss_key": str(resolved_boss_key) if resolved_boss_key is not None else None,
            "boss_name": str(resolved_boss_name) if resolved_boss_name is not None else None,
            "step": step,
        }
        return True

    def observe_play_hand_score(
        self,
        actual_score_gain: Any = None,
        *,
        est_score: Any = None,
        chips_before: Any = None,
        chips_after: Any = None,
        action: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        hidden_joker: bool | None = None,
        special_boss: bool | None = None,
        boss_key: Any = None,
        boss_name: Any = None,
        clear_pending: bool = True,
        **extra: Any,
    ) -> bool:
        pending = self._pending_play_hand
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        if actual_score_gain is None:
            actual_score_gain = extra.pop("actual_gain", None)
        if est_score is None:
            est_score = extra.pop("expected_score", None)
        if chips_after is None:
            chips_after = extra.pop("chips_after", None)
        if est_score is None and pending is not None:
            est_score = pending.get("est_score")
        if chips_before is None and pending is not None:
            chips_before = pending.get("chips_before")
        if chips_before is None and isinstance(snapshot, Mapping):
            chips_before = snapshot.get("chips")
        if action is None and pending is not None:
            action = pending.get("action")
        if action is not None and not self._is_play_hand_action(action):
            if clear_pending:
                self._pending_play_hand = None
            return False
        if ante is None and pending is not None:
            ante = pending.get("ante")
        if round is None and pending is not None:
            round = pending.get("round")
        est_val = _safe_float(est_score)
        before_val = _safe_float(chips_before)
        after_val = _safe_float(chips_after)
        if actual_score_gain is not None:
            actual_val = _safe_float(actual_score_gain)
        elif before_val is not None and after_val is not None:
            actual_val = after_val - before_val
        else:
            actual_val = None
        snap_boss_key, snap_boss_name, _snap_is_boss = self._snapshot_boss_info(snapshot)
        resolved_boss_key = boss_key if boss_key is not None else snap_boss_key
        resolved_boss_name = boss_name if boss_name is not None else snap_boss_name
        hidden = bool(
            hidden_joker
            if hidden_joker is not None
            else (
                bool(pending.get("hidden_joker"))
                if pending is not None
                else self._has_hidden_jokers(snapshot)
            )
        )
        special = bool(
            special_boss
            if special_boss is not None
            else (
                bool(pending.get("special_boss"))
                if pending is not None
                else self._is_special_boss(
                    str(resolved_boss_key) if resolved_boss_key is not None else None,
                    str(resolved_boss_name) if resolved_boss_name is not None else None,
                )
            )
            or bool(extra.get("boss_exception"))
        )
        if clear_pending:
            self._pending_play_hand = None
        if hidden or special:
            return False
        if est_val is None or actual_val is None or est_val <= 0.0 or actual_val <= 0.0:
            return False
        larger = max(est_val, actual_val)
        smaller = min(est_val, actual_val)
        ratio = larger / smaller if smaller > 0.0 else math.inf
        if ratio + 1e-9 < SCORE_DRIFT_RATIO:
            return False
        context = {
            "est_score": est_val,
            "actual_score_gain": actual_val,
            "ratio": ratio if math.isfinite(ratio) else None,
            "chips_before": before_val,
            "chips_after": after_val,
            "action": _json_safe(action),
            "boss_key": str(resolved_boss_key) if resolved_boss_key is not None else None,
            "boss_name": str(resolved_boss_name) if resolved_boss_name is not None else None,
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_SIM2LIVE_SCORE_DRIFT,
            (
                f"PlayHand actual score gain {actual_val:.1f} diverged "
                f"{ratio:.2f}x from est_score {est_val:.1f}"
            ),
            context,
            step=step,
            ante=ante,
            round=round,
        )

    def observe_followup_state(
        self,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        *,
        chips: Any = None,
        chips_after: Any = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        action: Any = None,
        hidden_joker: bool | None = None,
        special_boss: bool | None = None,
        boss_key: Any = None,
        boss_name: Any = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        if chips_after is not None:
            chips = chips_after
        pending = self._pending_play_hand
        if pending is None:
            return False
        pending_action = pending.get("action")
        if pending_action is not None and not self._is_play_hand_action(
            pending_action
        ):
            self._pending_play_hand = None
            return False
        source_state_key = pending.get("state_key")
        if source_state_key is not None and isinstance(snapshot, Mapping):
            current_state_key = self._play_state_key(snapshot)
            if current_state_key is not None and current_state_key == source_state_key:
                # Unchanged/stale state repeat: no PlayHand score gain occurred.
                self._pending_play_hand = None
                return False
        cur_ante = _safe_int(ante) if ante is not None else self.current_ante
        cur_round = _safe_int(round) if round is not None else self.current_round
        if cur_ante is None and isinstance(snapshot, Mapping):
            cur_ante = _safe_int(snapshot.get("ante"))
        if cur_round is None and isinstance(snapshot, Mapping):
            cur_round = _safe_int(snapshot.get("round"))
        if cur_ante is None and isinstance(summary, Mapping):
            cur_ante = _safe_int(summary.get("ante"))
        if cur_round is None and isinstance(summary, Mapping):
            cur_round = _safe_int(summary.get("round"))
        pending_ante = pending.get("ante")
        pending_round = pending.get("round")
        if (
            pending_ante is not None
            and cur_ante is not None
            and pending_ante != cur_ante
        ) or (
            pending_round is not None
            and cur_round is not None
            and pending_round != cur_round
        ):
            self._pending_play_hand = None
            return False
        chips_after = chips
        if chips_after is None and isinstance(snapshot, Mapping):
            chips_after = snapshot.get("chips")
        if chips_after is None and isinstance(summary, Mapping):
            chips_after = summary.get("chips")
        if _safe_float(chips_after) is None:
            self._pending_play_hand = None
            return False
        return self.observe_play_hand_score(
            chips_after=chips_after,
            chips_before=pending.get("chips_before"),
            est_score=pending.get("est_score"),
            action=action if action is not None else pending.get("action"),
            snapshot=snapshot,
            summary=summary,
            step=step,
            ante=cur_ante,
            round=cur_round,
            hidden_joker=hidden_joker,
            special_boss=special_boss,
            boss_key=boss_key,
            boss_name=boss_name,
            clear_pending=True,
            **extra,
        )

    # ------------------------------------------------------------------
    # Refusals / deadlock
    # ------------------------------------------------------------------
    @staticmethod
    def _action_key(action: Any) -> str:
        if action is None:
            return "__none__"
        try:
            return json.dumps(
                _json_safe(action),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except Exception:
            return str(action)

    def observe_refusal(
        self,
        action: Any = None,
        error: Any = None,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        key = self._action_key(action)
        if key == self._last_refused_action_key:
            self._consecutive_refusals += 1
        else:
            self._last_refused_action_key = key
            self._consecutive_refusals = 1
        if self._consecutive_refusals < REPEATED_REFUSED_THRESHOLD:
            return False
        context = {
            "action": _json_safe(action),
            "action_key": key,
            "consecutive_count": self._consecutive_refusals,
            "error": str(error) if error is not None else None,
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_REPEATED_REFUSED,
            (
                f"same action refused {self._consecutive_refusals} consecutive times:"
                f" {key}"
            ),
            context,
            step=step,
            ante=ante,
            round=round,
        )

    def observe_action_success(self, action: Any = None) -> None:
        """Reset consecutive refusal tracking after a successful action."""
        self._last_refused_action_key = None
        self._consecutive_refusals = 0
        if action is not None and not self._is_play_hand_action(action):
            self._pending_play_hand = None

    def observe_action_deadlock(
        self,
        reason: Any = None,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        model_action: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        legal_action_count: Any = None,
        had_legal_candidates: Any = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        actual_candidates: bool | None = None
        if had_legal_candidates is not None:
            actual_candidates = bool(had_legal_candidates)
        elif legal_action_count is not None:
            count = _safe_int(legal_action_count)
            actual_candidates = bool(count is not None and count > 0)
        if actual_candidates is False:
            # Transitional/empty-mask frames have no real candidates to refuse;
            # never promote them to ACTION_DEADLOCK.
            self.suppressed_count += 1
            self._suppressed_by_code[CODE_ACTION_DEADLOCK] = (
                self._suppressed_by_code.get(CODE_ACTION_DEADLOCK, 0) + 1
            )
            self._deadlock_suppressed_count += 1
            return False
        now = time.monotonic()
        same_step = (
            step is not None
            and self._last_deadlock_step is not None
            and step == self._last_deadlock_step
        )
        cooldown = (
            self._last_deadlock_at is not None
            and now - float(self._last_deadlock_at) < ACTION_DEADLOCK_COOLDOWN_S
        )
        if same_step or cooldown:
            self.suppressed_count += 1
            self._suppressed_by_code[CODE_ACTION_DEADLOCK] = (
                self._suppressed_by_code.get(CODE_ACTION_DEADLOCK, 0) + 1
            )
            self._deadlock_suppressed_count += 1
            return False
        context = {
            "reason": str(reason) if reason is not None else None,
            "model_action": _json_safe(model_action),
            "legal_action_count": _json_safe(legal_action_count),
            "had_legal_candidates": actual_candidates,
            **{k: v for k, v in extra.items() if v is not None},
        }
        emitted = self._emit_critical(
            CODE_ACTION_DEADLOCK,
            "all candidate actions refused on the same step",
            context,
            step=step,
            ante=ante,
            round=round,
        )
        if emitted:
            self._last_deadlock_step = step
            self._last_deadlock_at = now
        return emitted

    # ------------------------------------------------------------------
    # Transport / connectivity
    # ------------------------------------------------------------------
    @staticmethod
    def _looks_like_timeout(
        error: Any, error_class: Any = None, message: Any = None
    ) -> bool:
        parts = [
            str(item).lower()
            for item in (error_class, message, error)
            if item is not None
        ]
        if error is not None:
            parts.append(type(error).__name__.lower())
        text = " ".join(parts)
        markers = ("timeout", "timed out", "timeouterror", "deadline exceeded")
        return any(marker in text for marker in markers)

    def observe_transport_error(
        self,
        error: Any = None,
        *,
        error_class: Any = None,
        message: Any = None,
        timeout: bool | None = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> str | None:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        error_text = (
            str(error)
            if error is not None
            else (str(message) if message is not None else "")
        )
        if error_class is not None:
            class_text = str(error_class)
        elif error is not None:
            class_text = type(error).__name__
        else:
            class_text = "transport"
        is_timeout = (
            bool(timeout)
            if timeout is not None
            else self._looks_like_timeout(error, error_class, message)
        )
        if is_timeout:
            self._consecutive_timeouts += 1
            if self._consecutive_timeouts < CONSECUTIVE_TIMEOUT_THRESHOLD:
                return None
            context = {
                "consecutive_timeouts": self._consecutive_timeouts,
                "error": error_text,
                "error_class": class_text,
                "message": str(message) if message is not None else error_text,
                **{k: v for k, v in extra.items() if v is not None},
            }
            self._emit_critical(
                CODE_CONSECUTIVE_TIMEOUT,
                (
                    f"transport timeout occurred {self._consecutive_timeouts}"
                    " consecutive times"
                ),
                context,
                step=step,
                ante=ante,
                round=round,
            )
            return CODE_CONSECUTIVE_TIMEOUT
        self._consecutive_timeouts = 0
        context = {
            "error": error_text,
            "error_class": class_text,
            "message": str(message) if message is not None else error_text,
            "timeout": False,
            **{k: v for k, v in extra.items() if v is not None},
        }
        self._emit_critical(
            CODE_RPC_DISCONNECT,
            f"BalatroBot connection/protocol disconnect: {error_text or class_text}",
            context,
            step=step,
            ante=ante,
            round=round,
        )
        return CODE_RPC_DISCONNECT

    def observe_rpc_success(self, **extra: Any) -> None:
        self._consecutive_timeouts = 0

    # ------------------------------------------------------------------
    # PIMC fallback / fingerprint mismatch
    # ------------------------------------------------------------------
    def observe_pimc_fallback(
        self,
        reason: Any = None,
        *,
        kind: Any = None,
        error: Any = None,
        exception: Any = None,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        if reason is not None:
            reason_text = str(reason)
        elif error is not None:
            reason_text = str(error)
        elif exception is not None:
            reason_text = f"{type(exception).__name__}: {exception}"
        else:
            reason_text = "pimc exception fallback"
        exception_type = type(exception).__name__ if exception is not None else None
        context = {
            "reason": reason_text,
            "kind": str(kind) if kind is not None else None,
            "error": str(error) if error is not None else reason_text,
            "exception_type": exception_type,
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_PIMC_FALLBACK,
            f"PIMC exception fallback ({context['kind'] or 'pimc'}): {reason_text}",
            context,
            step=step,
            ante=ante,
            round=round,
        )

    def observe_fingerprint_mismatch(
        self,
        mismatch: bool = True,
        *,
        step: Any = None,
        ante: Any = None,
        round: Any = None,
        snapshot: Mapping[str, Any] | None = None,
        summary: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> bool:
        if snapshot is not None or summary is not None:
            self.observe_public_state(snapshot, summary, step=step, ante=ante, round=round)
        if not mismatch:
            self._consecutive_fp_mismatch = 0
            return False
        self._consecutive_fp_mismatch += 1
        if self._consecutive_fp_mismatch < FP_MISMATCH_BURST_THRESHOLD:
            return False
        context = {
            "consecutive_mismatches": self._consecutive_fp_mismatch,
            **{k: v for k, v in extra.items() if v is not None},
        }
        return self._emit_warning(
            CODE_FP_MISMATCH_BURST,
            (
                "overlap PIMC fingerprint mismatch occurred "
                f"{self._consecutive_fp_mismatch} consecutive times"
            ),
            context,
            step=step,
            ante=ante,
            round=round,
        )

    # ------------------------------------------------------------------
    # Process-level criticals
    # ------------------------------------------------------------------
    def record_unhandled_exception(
        self,
        exc_type: Any = None,
        exc_value: Any = None,
        exc_tb: Any = None,
        *,
        snapshot: Mapping[str, Any] | None = None,
        message: str | None = None,
        traceback_text: str | None = None,
        thread_name: str | None = None,
        step: Any = None,
        **extra: Any,
    ) -> bool:
        if isinstance(exc_type, BaseException) and exc_value is None:
            exc_value = exc_type
            exc_type = type(exc_value)
            exc_tb = getattr(exc_value, "__traceback__", None)
        elif (
            isinstance(exc_type, tuple)
            and len(exc_type) == 3
            and exc_value is None
            and exc_tb is None
        ):
            exc_type, exc_value, exc_tb = exc_type
        if exc_type is None and exc_value is None:
            try:
                exc_type, exc_value, exc_tb = sys.exc_info()
            except Exception as _exc:
                _LOG.debug("suppressed non-fatal error at L2497: %s", _exc)
        if traceback_text is None:
            if exc_type is not None:
                try:
                    traceback_text = "".join(
                        traceback.format_exception(exc_type, exc_value, exc_tb)
                    )
                except Exception:
                    traceback_text = ""
            else:
                traceback_text = "".join(traceback.format_stack())
        exc_name = (
            getattr(exc_type, "__name__", str(exc_type))
            if exc_type is not None
            else "Exception"
        )
        exc_msg = str(exc_value) if exc_value is not None else ""
        public_state = (
            dict(_json_safe(snapshot))
            if isinstance(snapshot, Mapping)
            else self.last_public_snapshot
        )
        context = {
            "exception_type": exc_name,
            "exception_message": exc_msg,
            "traceback": traceback_text,
            "last_public_state": public_state,
            **{k: v for k, v in extra.items() if v is not None},
        }
        if thread_name:
            context["thread_name"] = thread_name
        text = message or (
            f"unhandled exception: {exc_name}: {exc_msg}"
            if exc_msg
            else f"unhandled exception: {exc_name}"
        )
        self._unhandled_exception_recorded = True
        return self._emit_critical(
            CODE_UNHANDLED_EXCEPTION,
            text,
            context,
            step=step,
        )

    def record_unclean_exit(
        self,
        reason: Any = "process exited without clean-exit flag",
        *,
        snapshot: Mapping[str, Any] | None = None,
        traceback_text: str | None = None,
        signal_name: str | None = None,
        exit_code: Any = None,
        message: str | None = None,
        step: Any = None,
        **extra: Any,
    ) -> bool:
        if self._unclean_exit_recorded:
            return False
        self._unclean_exit_recorded = True
        reason_text = (
            str(reason)
            if reason is not None
            else "process exited without clean-exit flag"
        )
        public_state = (
            dict(_json_safe(snapshot))
            if isinstance(snapshot, Mapping)
            else self.last_public_snapshot
        )
        stack_text = traceback_text
        if stack_text is None:
            try:
                stack_text = "".join(traceback.format_stack(limit=20))
            except Exception:
                stack_text = ""
        context = {
            "reason": reason_text,
            "last_public_state": public_state,
            "traceback": stack_text,
            "signal_name": signal_name,
            "exit_code": exit_code,
            **{k: v for k, v in extra.items() if v is not None},
        }
        text = message or f"unclean exit: {reason_text}"
        return self._emit_critical(
            CODE_UNCLEAN_EXIT,
            text,
            context,
            step=step,
        )

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------
    def build_session_end(self, *, clean_exit: bool = True) -> dict[str, Any]:
        ordered = sorted(
            self._code_counts.items(), key=lambda item: (-int(item[1]), str(item[0]))
        )
        top_codes = [str(code) for code, _count in ordered[:5]]
        return {
            "warnings_count": int(self.warnings_count),
            "criticals_count": int(self.criticals_count),
            "top_anomaly_codes": top_codes,
            "top_anomaly_counts": [
                {"code": str(code), "count": int(count)}
                for code, count in ordered[:5]
            ],
            "clean_exit": bool(clean_exit),
            "suppressed_count": int(self.suppressed_count),
            "suppressed_by_code": dict(self._suppressed_by_code),
            "anomaly_code_counts": dict(self._code_counts),
            "warning_code_counts": dict(self._warning_code_counts),
            "critical_code_counts": dict(self._critical_code_counts),
            "deck": self.run_deck,
            "stake": self.run_stake,
        }

    def build_session_end_record(self, *, clean_exit: bool = True) -> dict[str, Any]:
        summary = self.build_session_end(clean_exit=clean_exit)
        record = {
            "timestamp": _utc_timestamp(),
            "event": "session_end",
            "severity": "info",
            "code": "SESSION_END",
            "message": "live run session ended",
            "context": summary,
        }
        record.update(summary)
        return _json_safe(record)


__all__ = [
    "AsyncRunLogger",
    "CODE_ACTION_DEADLOCK",
    "CODE_CONSECUTIVE_TIMEOUT",
    "CODE_EXPORTER_FALLBACK",
    "CODE_FP_MISMATCH_BURST",
    "CODE_PIMC_FALLBACK",
    "CODE_REPEATED_REFUSED",
    "CODE_RPC_DISCONNECT",
    "CODE_SIM2LIVE_SCORE_DRIFT",
    "CODE_SLOW_INFER",
    "CODE_SLOW_RPC",
    "CODE_UNCLEAN_EXIT",
    "CODE_UNHANDLED_EXCEPTION",
    "DEFAULT_DRAIN_TIMEOUT_S",
    "FAULTHANDLER_LOG_NAME",
    "FAULTHANDLER_MAX_BYTES",
    "LiveAnomalyDetector",
    "prepare_faulthandler_file",
    "resolve_pure_infer_ms",
]
