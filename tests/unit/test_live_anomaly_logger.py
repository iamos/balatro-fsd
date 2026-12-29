"""CPU-only tests for async live anomaly logging and anomaly detection."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.live_log_rotator import RECORD_FIELDS
from balatro_fsd.live.anomaly_logger import (
    CODE_ACTION_DEADLOCK,
    CODE_CONSECUTIVE_TIMEOUT,
    CODE_EXPORTER_FALLBACK,
    CODE_FP_MISMATCH_BURST,
    CODE_PIMC_FALLBACK,
    CODE_REPEATED_REFUSED,
    CODE_RPC_DISCONNECT,
    CODE_SIM2LIVE_SCORE_DRIFT,
    CODE_SLOW_INFER,
    CODE_SLOW_RPC,
    CODE_UNCLEAN_EXIT,
    CODE_UNHANDLED_EXCEPTION,
    FAULTHANDLER_LOG_NAME,
    FAULTHANDLER_MAX_BYTES,
    AsyncRunLogger,
    LiveAnomalyDetector,
    prepare_faulthandler_file,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _anomalies(records: list[dict[str, Any]], code: str) -> list[dict[str, Any]]:
    return [r for r in records if r.get("code") == code]


class _TempLoggerCase(unittest.TestCase):
    def _make_logger(
        self,
        tmp: str,
        *,
        detector_kwargs: dict[str, Any] | None = None,
        logger_kwargs: dict[str, Any] | None = None,
    ) -> tuple[AsyncRunLogger, LiveAnomalyDetector, Path]:
        log_dir = Path(tmp) / "live_logs"
        kwargs = dict(lazy=True, install_hooks=False, enable_faulthandler=False)
        if logger_kwargs:
            kwargs.update(logger_kwargs)
        logger = AsyncRunLogger(log_dir=log_dir, **kwargs)
        detector = LiveAnomalyDetector(logger, **(detector_kwargs or {}))
        logger.attach_detector(detector)
        path = logger.start_run("RED", "WHITE")
        self.assertIsNotNone(path)
        self.assertIsNotNone(logger.path)
        return logger, detector, path  # type: ignore[return-value]

    def _close_case(self, logger: AsyncRunLogger) -> None:
        try:
            logger.close()
        except Exception:
            pass


class AsyncRunLoggerCoreTest(_TempLoggerCase):
    def test_async_writer_fifo_order_and_full_drain_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = AsyncRunLogger(
                Path(tmp) / "live_logs",
                lazy=True,
                install_hooks=False,
                enable_faulthandler=False,
            )
            path = logger.start_run("RED", "WHITE")
            self.assertIsNotNone(path)
            assert path is not None
            # Slow down the writer to prove write_step is genuinely async.
            real_write_step = logger.rotator.write_step

            def slow_write_step(**fields: Any) -> bool:
                time.sleep(0.002)
                return real_write_step(**fields)

            with mock.patch.object(logger.rotator, "write_step", side_effect=slow_write_step):
                started = time.perf_counter()
                for seq in range(60):
                    self.assertTrue(logger.write_step(step=seq, phase="selecting_hand"))
                enqueue_elapsed = time.perf_counter() - started
                # 60 * 2ms = 120ms if synchronous; enqueue must be far faster.
                self.assertLess(enqueue_elapsed, 0.08)
                logger.close()
            records = _read_jsonl(path)
            step_records = [r for r in records if r.get("event") == "step"]
            self.assertEqual([r["step"] for r in step_records], list(range(60)))
            self.assertTrue(all(r["event"] == "step" for r in step_records))
            self.assertTrue(logger._closed)
            self.assertFalse(logger._thread.is_alive())

    def test_critical_and_error_are_synchronous_with_fsync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(tmp)
            try:
                with mock.patch("os.fsync", wraps=os.fsync) as fsync_mock:
                    self.assertTrue(logger.write_error("boom", step=1, phase="shop"))
                    error_records = [
                        r for r in _read_jsonl(path) if r.get("event") == "error"
                    ]  # visible before close
                    self.assertEqual(len(error_records), 1)
                    self.assertGreaterEqual(fsync_mock.call_count, 1)
                    self.assertIsInstance(fsync_mock.call_args.args[0], int)

                    # Queue a normal async record then a critical; the critical
                    # must wait for the prior record (bounded drain) then fsync.
                    self.assertTrue(logger.write_step(step=2, phase="shop"))
                    detector.record_unclean_exit("simulated crash", exit_code=1)
                    records = [
                        r for r in _read_jsonl(path) if r.get("event") != "session_start"
                    ]
                    self.assertEqual([r["event"] for r in records], ["error", "step", "critical"])
                    self.assertEqual(records[-1]["code"], CODE_UNCLEAN_EXIT)
                    self.assertGreaterEqual(fsync_mock.call_count, 2)
            finally:
                self._close_case(logger)

    def test_sys_excepthook_records_unhandled_exception_stack_and_public_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            previous_hook = sys.excepthook
            logger = AsyncRunLogger(
                log_dir,
                lazy=True,
                install_hooks=True,
                enable_faulthandler=False,
            )
            try:
                detector = LiveAnomalyDetector(logger, state_source="exporter")
                logger.attach_detector(detector)
                path = logger.start_run("RED", "WHITE")
                self.assertIsNotNone(path)
                assert path is not None
                detector.observe_public_state(
                    snapshot={
                        "phase": "selecting_hand",
                        "ante": 4,
                        "round": 7,
                        "stake": "GOLD",
                        "dollars": 12,
                        "chips": 345,
                        "jokers": [{"slot": 0, "key": "j_joker", "name": "Joker"}],
                    }
                )
                try:
                    raise ValueError("kaboom")
                except ValueError:
                    exc_info = sys.exc_info()
                    with contextlib.redirect_stderr(io.StringIO()):
                        sys.excepthook(*exc_info)
                self.assertTrue(logger._closed)
                self.assertIs(sys.excepthook, previous_hook)
                records = _read_jsonl(path)
                criticals = [
                    r
                    for r in records
                    if r.get("event") == "critical"
                    and r.get("code") == CODE_UNHANDLED_EXCEPTION
                ]
                self.assertEqual(len(criticals), 1, records)
                ctx = criticals[0]["context"]
                self.assertEqual(ctx["exception_type"], "ValueError")
                self.assertIn("ValueError: kaboom", ctx["traceback"])
                self.assertIn("raise ValueError", ctx["traceback"])
                state = ctx["last_public_state"]
                self.assertEqual(state["ante"], 4)
                self.assertEqual(state["round"], 7)
                self.assertEqual(state["phase"], "selecting_hand")
                self.assertIn("held_jokers", state)
            finally:
                try:
                    logger.close()
                except Exception:
                    pass
                if sys.excepthook is not previous_hook:
                    sys.excepthook = previous_hook

    def test_threading_excepthook_records_unhandled_exception_and_chains(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previous_hook = threading.excepthook
            chained: list[Any] = []
            logger = AsyncRunLogger(
                Path(tmp) / "live_logs",
                lazy=True,
                install_hooks=True,
                enable_faulthandler=False,
            )
            logger._orig_threading_excepthook = chained.append  # type: ignore[assignment]
            try:
                detector = LiveAnomalyDetector(logger)
                logger.attach_detector(detector)
                path = logger.start_run("BLUE", "GREEN")
                assert path is not None
                detector.observe_public_state(snapshot={"ante": 2, "round": 3, "phase": "shop"})
                try:
                    raise RuntimeError("thread boom")
                except RuntimeError as exc:
                    args = threading.ExceptHookArgs(
                        (
                            type(exc),
                            exc,
                            exc.__traceback__,
                            threading.current_thread(),
                        )
                    )
                threading.excepthook(args)
                self.assertEqual(len(chained), 1)
                records = _read_jsonl(path)
                criticals = _anomalies(records, CODE_UNHANDLED_EXCEPTION)
                self.assertEqual(len(criticals), 1)
                self.assertIn("RuntimeError: thread boom", criticals[0]["context"]["traceback"])
                self.assertEqual(criticals[0]["context"]["last_public_state"]["ante"], 2)
                self.assertEqual(
                    criticals[0]["context"]["thread_name"],
                    threading.current_thread().name,
                )
            finally:
                try:
                    logger.close()
                except Exception:
                    pass
                if threading.excepthook is not previous_hook:
                    threading.excepthook = previous_hook

    def test_atexit_unclean_exit_and_clean_close_hook_restoration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previous_sys = sys.excepthook
            previous_threading = threading.excepthook
            logger = AsyncRunLogger(
                Path(tmp) / "live_logs",
                lazy=True,
                install_hooks=True,
                enable_faulthandler=False,
            )
            detector = LiveAnomalyDetector(logger)
            logger.attach_detector(detector)
            path = logger.start_run("RED", "WHITE")
            assert path is not None
            detector.observe_public_state(snapshot={"ante": 3, "round": 2, "phase": "blind_select"})
            logger._atexit_handler()
            records = _read_jsonl(path)
            criticals = _anomalies(records, CODE_UNCLEAN_EXIT)
            self.assertEqual(len(criticals), 1, records)
            self.assertEqual(criticals[0]["context"]["last_public_state"]["ante"], 3)
            self.assertIn("traceback", criticals[0]["context"])
            self.assertIs(sys.excepthook, previous_sys)
            self.assertIs(threading.excepthook, previous_threading)

            # Clean session writes session_end and does not emit UNCLEAN_EXIT.
            with tempfile.TemporaryDirectory() as tmp2:
                logger2, detector2, path2 = self._make_logger(tmp2)
                logger2.write_session_end(clean_exit=True)
                logger2.close()
                recs2 = _read_jsonl(path2)
                self.assertEqual(_anomalies(recs2, CODE_UNCLEAN_EXIT), [])
                ends = [r for r in recs2 if r.get("event") == "session_end"]
                self.assertEqual(len(ends), 1)
                self.assertTrue(ends[0]["clean_exit"])
                self.assertEqual(
                    sys.excepthook, previous_sys
                )

    def test_signal_hook_records_unclean_exit_and_restores_handler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            previous_sigint = signal.getsignal(signal.SIGINT)
            logger = AsyncRunLogger(
                Path(tmp) / "live_logs",
                lazy=True,
                install_hooks=True,
                enable_faulthandler=False,
            )
            detector = LiveAnomalyDetector(logger)
            logger.attach_detector(detector)
            path = logger.start_run("RED", "WHITE")
            assert path is not None
            detector.observe_public_state(snapshot={"ante": 3, "round": 4, "phase": "shop"})
            with self.assertRaises(KeyboardInterrupt):
                logger._signal_handler(signal.SIGINT, sys._getframe())
            self.assertTrue(logger._closed)
            self.assertIs(signal.getsignal(signal.SIGINT), previous_sigint)
            records = _read_jsonl(path)
            criticals = _anomalies(records, CODE_UNCLEAN_EXIT)
            self.assertEqual(len(criticals), 1, records)
            ctx = criticals[0]["context"]
            self.assertEqual(ctx["signal_name"], "SIGINT")
            self.assertEqual(ctx["last_public_state"]["ante"], 3)
            self.assertTrue(ctx["traceback"])

    def test_faulthandler_init_and_safe_rotation_over_512kb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            log_dir.mkdir(parents=True)
            fault_path = log_dir / FAULTHANDLER_LOG_NAME
            fault_path.write_bytes(b"x" * (FAULTHANDLER_MAX_BYTES + 1024))
            logger = AsyncRunLogger(
                log_dir,
                lazy=True,
                install_hooks=False,
                enable_faulthandler=True,
            )
            try:
                self.assertTrue(fault_path.exists())
                path = logger.start_run("RED", "WHITE")
                self.assertIsNotNone(path)
                self.assertTrue(fault_path.is_file())
                self.assertTrue((log_dir / (FAULTHANDLER_LOG_NAME + ".1")).is_file())
                self.assertEqual(
                    (log_dir / (FAULTHANDLER_LOG_NAME + ".1")).stat().st_size,
                    FAULTHANDLER_MAX_BYTES + 1024,
                )
                self.assertEqual(fault_path.stat().st_size, 0)
                handle = logger._fault_handle
                self.assertIsNotNone(handle)
                self.assertFalse(handle.closed)
                # Grow the dump file and exercise the public rotation helper.
                fault_path.write_bytes(b"y" * (FAULTHANDLER_MAX_BYTES + 4096))
                self.assertTrue(logger.rotate_faulthandler_log())
                self.assertIsNotNone(logger._fault_handle)
                self.assertFalse(logger._fault_handle.closed)
            finally:
                logger.close()
            self.assertIsNone(logger._fault_handle)
            self.assertFalse(faulthandler_handle_open(logger))

    def test_faulthandler_rotation_failure_is_warning_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fault_path = Path(tmp) / FAULTHANDLER_LOG_NAME
            fault_path.write_bytes(b"z" * (FAULTHANDLER_MAX_BYTES + 1))
            warnings: list[str] = []
            with mock.patch.object(Path, "replace", side_effect=PermissionError("locked")):
                rotated = prepare_faulthandler_file(
                    fault_path, max_bytes=FAULTHANDLER_MAX_BYTES, warn=warnings.append
                )
            self.assertFalse(rotated)
            self.assertTrue(warnings)
            self.assertTrue(fault_path.exists())

    def test_permission_error_on_log_io_is_warning_only_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            warnings: list[str] = []
            logger = AsyncRunLogger(
                log_dir,
                lazy=True,
                install_hooks=False,
                enable_faulthandler=False,
                warn=warnings.append,
            )
            try:
                real_open = Path.open

                def deny_open(self_path: Path, *args: Any, **kwargs: Any) -> Any:
                    if self_path.parent == log_dir:
                        raise PermissionError("locked by antivirus")
                    return real_open(self_path, *args, **kwargs)

                with mock.patch.object(Path, "open", deny_open):
                    path = logger.start_run("RED", "WHITE")
                    self.assertIsNone(path)
                    # All public calls must stay warning-only and never raise.
                    logger.write_step(step=1, phase="selecting_hand")
                    logger.write_refusal("refused", step=2)
                    logger.write_error("error", step=3)
                    logger.write_outcome("loss", step=4)
                    logger.write_session_end(clean_exit=True)
                    self.assertTrue(warnings)
                # Writer thread stays alive; after the lock clears, logging works.
                self.assertTrue(logger._thread.is_alive())
                recovered = logger.start_run("RED", "WHITE")
                self.assertIsNotNone(recovered)
                assert recovered is not None
                logger.write_step(step=5, phase="shop")
                detector = LiveAnomalyDetector(logger)
                logger.attach_detector(detector)
                detector.observe_step(step=2, ante=1, round=1, action_rpc_ms=20000)
                logger.write_session_end(clean_exit=True)
                logger.close()
                records = _read_jsonl(recovered)
                self.assertTrue(any(r.get("event") == "step" for r in records))
                self.assertTrue(_anomalies(records, CODE_SLOW_RPC))
            finally:
                try:
                    logger.close()
                except Exception:
                    pass

    def test_writer_survives_per_record_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            warnings: list[str] = []
            logger = AsyncRunLogger(
                Path(tmp) / "live_logs",
                lazy=True,
                install_hooks=False,
                enable_faulthandler=False,
                warn=warnings.append,
            )
            try:
                path = logger.start_run("RED", "WHITE")
                assert path is not None
                real_write_step = logger.rotator.write_step
                call_count = {"n": 0}

                def flaky_write_step(**fields: Any) -> bool:
                    call_count["n"] += 1
                    if call_count["n"] == 1:
                        raise RuntimeError("transient failure")
                    return real_write_step(**fields)

                with mock.patch.object(logger.rotator, "write_step", side_effect=flaky_write_step):
                    logger.write_step(step=1)
                    logger.write_step(step=2)
                    logger.close()
                records = [r for r in _read_jsonl(path) if r.get("event") == "step"]
                self.assertEqual([r["step"] for r in records], [2])
                self.assertTrue(any("transient failure" in w for w in warnings))
            finally:
                logger.close()

    def test_auto_filename_rotation_and_backward_compatible_events(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                logger = AsyncRunLogger(lazy=True, install_hooks=False, enable_faulthandler=True)
                try:
                    logger.set_session_metadata(
                        git_sha="a" * 40,
                        checkpoint="some/dir/ckpt.pt",
                        obs_version="v9_all_deck",
                        weights="ema",
                        device="cpu",
                        state_source="balatrobot",
                        auto_restart=True,
                    )
                    p1 = logger.start_run("RED", "WHITE")
                    self.assertIsNotNone(p1)
                    assert p1 is not None
                    self.assertRegex(p1.name, r"^\d{8}_\d{6}-RED-WHITE(-\d+)?\.jsonl$")
                    logger.write_step(
                        step=1,
                        state_source="balatrobot",
                        phase="selecting_hand",
                        ante=1,
                        round=1,
                        stake="WHITE",
                        dollars=4,
                        p_win=0.5,
                        action=["PlayHand", [0]],
                        est_score=100.0,
                        pimc_ms=0.0,
                        pimc_status="-",
                        infer_ms=10.0,
                        gamestate_rpc_ms=2.0,
                        action_rpc_ms=3.0,
                        step_total_ms=20.0,
                        held_jokers=[{"slot": 0, "name": "Joker"}],
                    )
                    logger.write_refusal("refused", step=2, phase="selecting_hand")
                    logger.write_error("boom", step=3, phase="selecting_hand")
                    logger.write_outcome("loss", step=4, phase="game_over")
                    logger.write_session_end(clean_exit=True)
                    logger.end_run()
                    records = _read_jsonl(p1)
                    self.assertEqual(
                        [r["event"] for r in records],
                        ["session_start", "step", "refused", "error", "game_over", "session_end"],
                    )
                    step = records[1]
                    for field in RECORD_FIELDS:
                        self.assertIn(field, step)
                    self.assertEqual(step["state_source"], "balatrobot")
                    self.assertEqual(step["action"], ["PlayHand", [0]])
                    self.assertEqual(records[0]["checkpoint"], "ckpt.pt")
                    self.assertEqual(records[3]["error"], "boom")
                    self.assertEqual(records[4]["result"], "LOSS")
                    end = records[-1]
                    for key in (
                        "warnings_count",
                        "criticals_count",
                        "top_anomaly_codes",
                        "clean_exit",
                        "suppressed_count",
                    ):
                        self.assertIn(key, end)
                    self.assertTrue(end["clean_exit"])
                    self.assertTrue((auto_dir / FAULTHANDLER_LOG_NAME).is_file())
                    # Rotation limit is preserved (max 2 retained files).
                    logger._rotator.max_files = 2
                    for idx in range(4):
                        p = logger.start_run("BLUE", "GREEN")
                        self.assertIsNotNone(p)
                        logger.write_step(step=idx)
                        logger.end_run()
                    files = sorted(auto_dir.glob("*.jsonl"))
                    self.assertLessEqual(len(files), 2, [f.name for f in files])
                finally:
                    logger.close()


def faulthandler_handle_open(logger: Any) -> bool:
    handle = getattr(logger, "_fault_handle", None)
    return bool(handle is not None and not handle.closed)


class LiveAnomalyDetectorCodesTest(_TempLoggerCase):
    def test_warning_codes_and_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(
                tmp, detector_kwargs={"state_source": "exporter"}
            )
            try:
                detector.observe_public_state(snapshot={"ante": 2, "round": 5, "phase": "shop"})
                # EXPORTER_FALLBACK
                self.assertTrue(detector.observe_exporter_fallback("stale", step=1))
                # Not emitted when state_source is not exporter.
                self.assertFalse(
                    detector.observe_exporter_fallback(
                        "ignored", state_source="balatrobot", step=1
                    )
                )

                # SIM2LIVE_SCORE_DRIFT (4x actual vs estimate).
                snap = {
                    "ante": 2,
                    "round": 5,
                    "phase": "selecting_hand",
                    "chips": 100,
                    "jokers": [],
                    "blind": {"slot": "Small", "key": "bl_small", "is_boss": False},
                }
                self.assertTrue(
                    detector.record_play_hand(
                        est_score=1000,
                        snapshot=snap,
                        step=2,
                        action=["PlayHand", [0]],
                    )
                )
                follow = dict(snap, chips=4100)
                self.assertTrue(
                    detector.observe_followup_state(snapshot=follow, step=3)
                )

                # Hidden Joker round excluded.
                hidden_snap = {
                    "ante": 2,
                    "round": 5,
                    "phase": "selecting_hand",
                    "chips": 0,
                    "jokers": [{"slot": 0, "key": "hidden", "name": "Hidden Joker"}],
                }
                self.assertFalse(detector.record_play_hand(est_score=10, snapshot=hidden_snap))
                self.assertFalse(
                    detector.observe_followup_state(
                        snapshot=dict(hidden_snap, chips=100000)
                    )
                )

                # 0-score (estimate or actual) excluded.
                normal_snap = {
                    "ante": 2,
                    "round": 5,
                    "phase": "selecting_hand",
                    "chips": 0,
                    "jokers": [],
                    "blind": {"slot": "Small", "key": "bl_small", "is_boss": False},
                }
                self.assertFalse(detector.record_play_hand(est_score=0, snapshot=normal_snap))
                self.assertFalse(
                    detector.observe_followup_state(snapshot=dict(normal_snap, chips=500))
                )
                self.assertTrue(
                    detector.record_play_hand(est_score=100, snapshot=normal_snap)
                )
                self.assertFalse(
                    detector.observe_followup_state(
                        snapshot=dict(normal_snap, chips=0)
                    )
                )

                # Special boss exception (The Flint) excluded.
                flint_snap = dict(
                    normal_snap,
                    blind={"slot": "Boss", "key": "bl_flint", "name": "The Flint", "is_boss": True},
                )
                self.assertFalse(detector.record_play_hand(est_score=100, snapshot=flint_snap))
                self.assertFalse(
                    detector.observe_followup_state(snapshot=dict(flint_snap, chips=50000))
                )

                # Normal (non-special) boss still detects drift.
                boss_snap = dict(
                    normal_snap,
                    blind={"slot": "Boss", "key": "bl_hook", "name": "The Hook", "is_boss": True},
                )
                self.assertTrue(detector.record_play_hand(est_score=100, snapshot=boss_snap))
                self.assertTrue(
                    detector.observe_followup_state(snapshot=dict(boss_snap, chips=1000))
                )

                # REPEATED_REFUSED: 2nd consecutive refusal emits.
                self.assertFalse(
                    detector.observe_refusal(["PlayHand", [0]], "refused", step=4)
                )
                self.assertTrue(
                    detector.observe_refusal(["PlayHand", [0]], "refused", step=5)
                )
                detector.observe_action_success(["PlayHand", [0]])
                self.assertFalse(
                    detector.observe_refusal(["PlayHand", [0]], "refused", step=6)
                )

                # SLOW_RPC threshold (>15000ms).
                detector.observe_step(step=2, ante=2, round=5, action_rpc_ms=15000)
                detector.observe_step(step=2, ante=2, round=5, action_rpc_ms=15001)

                # SLOW_INFER threshold (>500ms) with step==1 warm-up exclusion.
                detector.observe_step(step=1, ante=2, round=5, infer_ms=9999)
                detector.observe_step(step=2, ante=2, round=5, infer_ms=500)
                detector.observe_step(step=2, ante=2, round=5, infer_ms=501)

                # PIMC_FALLBACK
                self.assertTrue(
                    detector.observe_pimc_fallback(
                        "RuntimeError: pimc boom", kind="live_pimc"
                    )
                )

                # FP_MISMATCH_BURST: 3 consecutive mismatches.
                detector.observe_fingerprint_mismatch(True, step=1)
                detector.observe_fingerprint_mismatch(True, step=2)
                detector.observe_fingerprint_mismatch(False, step=3)
                detector.observe_fingerprint_mismatch(True, step=4)
                detector.observe_fingerprint_mismatch(True, step=5)
                self.assertTrue(
                    detector.observe_fingerprint_mismatch(True, step=6)
                )
                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                for code in (
                    CODE_EXPORTER_FALLBACK,
                    CODE_REPEATED_REFUSED,
                    CODE_SLOW_RPC,
                    CODE_SLOW_INFER,
                    CODE_PIMC_FALLBACK,
                ):
                    found = _anomalies(records, code)
                    self.assertEqual(len(found), 1, (code, records))
                # One normal boss drift + one normal drift = 2 total drift records.
                self.assertEqual(len(_anomalies(records, CODE_SIM2LIVE_SCORE_DRIFT)), 2)
                self.assertGreaterEqual(len(_anomalies(records, CODE_FP_MISMATCH_BURST)), 1)
                for record in records:
                    if record.get("event") in ("warning", "critical"):
                        for key in ("severity", "code", "message", "context"):
                            self.assertIn(key, record)
            finally:
                self._close_case(logger)

    def test_critical_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(tmp)
            try:
                detector.observe_public_state(
                    snapshot={"ante": 3, "round": 4, "phase": "selecting_hand"}
                )
                # CONSECUTIVE_TIMEOUT: needs 2 consecutive timeouts; success resets.
                self.assertIsNone(
                    detector.observe_transport_error(
                        "timeout calling balatrobot", error_class="transport", step=1
                    )
                )
                detector.observe_rpc_success()
                self.assertIsNone(
                    detector.observe_transport_error(
                        "timeout calling balatrobot", error_class="transport", step=2
                    )
                )
                self.assertEqual(
                    detector.observe_transport_error(
                        "timeout calling balatrobot", error_class="transport", step=3
                    ),
                    CODE_CONSECUTIVE_TIMEOUT,
                )
                detector.observe_rpc_success()

                # RPC_DISCONNECT: non-timeout transport/protocol disconnect.
                self.assertEqual(
                    detector.observe_transport_error(
                        "connection closed by peer", error_class="protocol", step=4
                    ),
                    CODE_RPC_DISCONNECT,
                )

                # ACTION_DEADLOCK
                self.assertTrue(detector.observe_action_deadlock("no safe action", step=5))

                # UNHANDLED_EXCEPTION
                try:
                    raise RuntimeError("detector boom")
                except RuntimeError:
                    exc_info = sys.exc_info()
                self.assertTrue(detector.record_unhandled_exception(*exc_info))
                # UNCLEAN_EXIT
                self.assertTrue(detector.record_unclean_exit("abnormal termination"))

                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                for code in (
                    CODE_CONSECUTIVE_TIMEOUT,
                    CODE_RPC_DISCONNECT,
                    CODE_ACTION_DEADLOCK,
                    CODE_UNHANDLED_EXCEPTION,
                    CODE_UNCLEAN_EXIT,
                ):
                    found = _anomalies(records, code)
                    self.assertEqual(len(found), 1, (code, records))
                    self.assertEqual(found[0]["event"], "critical")
                    self.assertEqual(found[0]["severity"], "critical")
                unhandled = _anomalies(records, CODE_UNHANDLED_EXCEPTION)[0]["context"]
                self.assertIn("RuntimeError: detector boom", unhandled["traceback"])
                self.assertEqual(unhandled["last_public_state"]["ante"], 3)
            finally:
                self._close_case(logger)

    def test_warning_flood_limit_per_code_ante_round_with_suppressed_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(tmp)
            try:
                for idx in range(5):
                    detector.observe_step(step=idx + 2, ante=1, round=1, action_rpc_ms=16000)
                self.assertEqual(detector.warnings_count, 3)
                self.assertEqual(detector.suppressed_count, 2)
                # A different round resets the per-(code, ante, round) budget.
                for idx in range(4):
                    detector.observe_step(step=idx + 2, ante=1, round=2, action_rpc_ms=16000)
                self.assertEqual(detector.warnings_count, 6)
                self.assertEqual(detector.suppressed_count, 3)
                # A different ante also resets the budget.
                detector.observe_step(step=2, ante=2, round=2, action_rpc_ms=16000)
                self.assertEqual(detector.warnings_count, 7)
                self.assertTrue(logger.write_session_end(clean_exit=True))
                logger.close()
                records = _read_jsonl(path)
                slow_rpc = _anomalies(records, CODE_SLOW_RPC)
                self.assertEqual(len(slow_rpc), 7)
                self.assertTrue(all(r["event"] == "warning" for r in slow_rpc))
                ends = [r for r in records if r.get("event") == "session_end"]
                self.assertEqual(len(ends), 1)
                end = ends[0]
                self.assertEqual(end["warnings_count"], 7)
                self.assertEqual(end["criticals_count"], 0)
                self.assertEqual(end["suppressed_count"], 3)
                self.assertIn(CODE_SLOW_RPC, end["top_anomaly_codes"])
                self.assertTrue(end["clean_exit"])
                self.assertEqual(end["suppressed_by_code"][CODE_SLOW_RPC], 3)
            finally:
                self._close_case(logger)

    def test_start_new_run_resets_detector_counters_and_flood_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(tmp)
            try:
                for idx in range(4):
                    detector.observe_step(step=idx + 2, ante=1, round=1, action_rpc_ms=16000)
                self.assertEqual(detector.warnings_count, 3)
                self.assertEqual(detector.suppressed_count, 1)
                detector.start_new_run("BLUE", "GREEN")
                self.assertEqual(detector.warnings_count, 0)
                self.assertEqual(detector.criticals_count, 0)
                self.assertEqual(detector.suppressed_count, 0)
                # Budget reset: new run can emit 3 warnings for same key again.
                for idx in range(4):
                    detector.observe_step(step=idx + 2, ante=1, round=1, action_rpc_ms=16000)
                self.assertEqual(detector.warnings_count, 3)
                self.assertEqual(detector.suppressed_count, 1)
                summary = detector.build_session_end(clean_exit=True)
                self.assertEqual(summary["warnings_count"], 3)
                self.assertEqual(summary["suppressed_count"], 1)
                self.assertIn(CODE_SLOW_RPC, summary["top_anomaly_codes"])
                self.assertEqual(summary["deck"], "BLUE")
                self.assertEqual(summary["stake"], "GREEN")
            finally:
                self._close_case(logger)

    def test_detector_counts_accumulate_and_session_end_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make_logger(tmp)
            try:
                detector.observe_public_state(snapshot={"ante": 5, "round": 6, "phase": "shop"})
                detector.observe_step(step=2, ante=5, round=6, infer_ms=777)
                detector.observe_action_deadlock("dead", step=3, ante=5, round=6)
                try:
                    raise ValueError("x")
                except ValueError:
                    detector.record_unhandled_exception(*sys.exc_info())
                logger.write_session_end(clean_exit=False)
                logger.close()
                records = _read_jsonl(path)
                ends = [r for r in records if r.get("event") == "session_end"]
                self.assertEqual(len(ends), 1)
                end = ends[0]
                for key in (
                    "warnings_count",
                    "criticals_count",
                    "top_anomaly_codes",
                    "clean_exit",
                    "suppressed_count",
                ):
                    self.assertIn(key, end)
                # clean_exit False also records UNCLEAN_EXIT.
                self.assertFalse(end["clean_exit"])
                self.assertTrue(_anomalies(records, CODE_UNCLEAN_EXIT))
            finally:
                self._close_case(logger)


class _FakePolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any) -> Any:
        from balatro_fsd.schema import ActionDecision, OperationMode

        phase = snapshot.get("phase")
        action: list[Any] | None = None
        if phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0]]
        elif phase == "blind_select" and mask.get("can_select_blind"):
            action = ["SelectBlind"]
        elif phase == "shop" and mask.get("can_next_round"):
            action = ["NextRound"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.42,
            expected_score=1000.0,
        )


def _load_cli_module():
    repo = Path(__file__).resolve().parents[2]
    scripts_dir = str(repo / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class AgentAnomalyWiringTest(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        *,
        max_steps: int,
        policy_cls: Any = _FakePolicy,
        patch_cli: Any = None,
    ) -> tuple[int, str, Path | None, tempfile.TemporaryDirectory[str]]:
        import contextlib as _contextlib
        import types

        from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = policy_cls  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        tmp_ctx = tempfile.TemporaryDirectory()
        auto_dir = Path(tmp_ctx.name) / "auto_live_logs"
        stack = _contextlib.ExitStack()
        stack.enter_context(
            mock.patch.dict(
                sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
            )
        )
        stack.enter_context(_contextlib.redirect_stdout(stdout))
        stack.enter_context(_contextlib.redirect_stderr(stderr))
        stack.enter_context(mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None))
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        stack.enter_context(mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir))
        if patch_cli is not None:
            patch_cli(stack, cli)
        argv = [
            "--checkpoint",
            "unused.pt",
            "--url",
            server.url,
            "--device",
            "cpu",
            "--mode",
            "auto",
            "--delay-ms",
            "0",
            "--timeout-s",
            "2.0",
            "--max-steps",
            str(max_steps),
            "--auto-log-rotate",
        ]
        try:
            code = cli.run_agent(argv)
            combined = stdout.getvalue() + stderr.getvalue()
        finally:
            stack.close()
            server.close()
        files = sorted(auto_dir.glob("*.jsonl"))
        return code, combined, (files[-1] if files else None), tmp_ctx

    def test_agent_clean_run_writes_session_end_clean_exit_true(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _hand_cards_from_fixture,
        )

        states = [
            _base_gamestate(
                state="SELECTING_HAND",
                hand=_hand_cards_from_fixture(),
                ante_num=1,
                round_num=1,
            ),
            _base_gamestate(
                state="GAME_OVER",
                hand=[],
                ante_num=1,
                round_num=1,
                blinds=_blinds(small_status="CURRENT"),
            ),
        ]

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                idx = handler.gamestate_calls  # type: ignore[attr-defined]
                handler.gamestate_calls += 1  # type: ignore[attr-defined]
                return states[min(idx, len(states) - 1)]
            return {"ok": True}

        handler.gamestate_calls = 0  # type: ignore[attr-defined]
        code, combined, path, tmp_ctx = self._run_agent(handler, max_steps=2)
        try:
            self.assertEqual(code, 0, combined)
            assert path is not None
            records = _read_jsonl(path)
            ends = [r for r in records if r.get("event") == "session_end"]
            self.assertEqual(len(ends), 1, records)
            self.assertTrue(ends[0]["clean_exit"])
            self.assertEqual(_anomalies(records, CODE_UNCLEAN_EXIT), [])
            self.assertTrue(any(r.get("event") == "step" for r in records))
        finally:
            tmp_ctx.cleanup()

    def test_agent_inference_error_marks_unclean_exit(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _hand_cards_from_fixture

        class _ExplodingPolicy(_FakePolicy):
            def decide(self, *_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("inference boom")

        state = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture())

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return state
            return {"ok": True}

        code, combined, path, tmp_ctx = self._run_agent(
            handler, max_steps=1, policy_cls=_ExplodingPolicy
        )
        try:
            self.assertEqual(code, 1, combined)
            assert path is not None
            records = _read_jsonl(path)
            self.assertTrue(_anomalies(records, CODE_UNCLEAN_EXIT), records)
            ends = [r for r in records if r.get("event") == "session_end"]
            self.assertEqual(len(ends), 1, records)
            self.assertFalse(ends[0]["clean_exit"])
            self.assertGreaterEqual(ends[0]["criticals_count"], 1)
        finally:
            tmp_ctx.cleanup()

    def test_agent_unhandled_exception_records_stack_and_last_public_state(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _hand_cards_from_fixture

        state = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            ante_num=2,
            round_num=3,
        )

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return state
            return {"ok": True}

        def explode(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("unexpected loop failure")

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(mock.patch.object(cli, "select_safe_plan", explode))

        code, combined, path, tmp_ctx = self._run_agent(
            handler, max_steps=1, patch_cli=patch_cli
        )
        try:
            self.assertEqual(code, 1, combined)
            assert path is not None
            records = _read_jsonl(path)
            criticals = _anomalies(records, CODE_UNHANDLED_EXCEPTION)
            self.assertEqual(len(criticals), 1, records)
            ctx = criticals[0]["context"]
            self.assertIn("RuntimeError: unexpected loop failure", ctx["traceback"])
            self.assertEqual(ctx["last_public_state"]["ante"], 2)
            self.assertEqual(ctx["last_public_state"]["round"], 3)
            ends = [r for r in records if r.get("event") == "session_end"]
            self.assertEqual(len(ends), 1, records)
            self.assertFalse(ends[0]["clean_exit"])
        finally:
            tmp_ctx.cleanup()

    def test_agent_play_hand_score_drift_warning_wired(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _hand_cards_from_fixture

        hand = _hand_cards_from_fixture()
        state_one = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            ante_num=2,
            round_num=4,
        )
        state_one["round"]["chips"] = 0
        state_two = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            ante_num=2,
            round_num=4,
        )
        state_two["round"]["chips"] = 5000  # actual gain 5000 vs expected 1000
        state_two["round"]["hands_left"] = 2
        states = [state_one, state_two]

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                idx = handler.gamestate_calls  # type: ignore[attr-defined]
                handler.gamestate_calls += 1  # type: ignore[attr-defined]
                return states[min(idx, len(states) - 1)]
            return {"ok": True}

        handler.gamestate_calls = 0  # type: ignore[attr-defined]
        code, combined, path, tmp_ctx = self._run_agent(handler, max_steps=2)
        try:
            self.assertEqual(code, 0, combined)
            assert path is not None
            records = _read_jsonl(path)
            drift = _anomalies(records, CODE_SIM2LIVE_SCORE_DRIFT)
            self.assertGreaterEqual(len(drift), 1, records)
            # Drift comparison uses the chosen PlayHand [0] physics score, not
            # the policy's unrelated best-play expected_score (1000.0).
            self.assertEqual(drift[0]["context"]["est_score"], 16.0)
            self.assertEqual(drift[0]["context"]["actual_score_gain"], 5000.0)
        finally:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    unittest.main()
