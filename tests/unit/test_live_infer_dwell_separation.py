"""Regression tests for pure-inference vs pacing-dwell separation (Track 1).

Covers:
- ``t2_policy_ms=40`` + ``t3_pimc_compute_ms=10`` + ``dwell_pad_ms=490`` must
  NOT emit a fake ``SLOW_INFER`` warning.
- Pure inference/compute > 500ms MUST still emit ``SLOW_INFER``.
- Warning context and committed step record share the same measurement
  source/value (including warmup/first-pass fields for step=40 style cases).
- Live agent integration records ``infer_ms`` (pure) separately from
  ``infer_with_pad_ms`` / ``dwell_pad_ms``.
"""

from __future__ import annotations

import ast
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.live.anomaly_logger import (
    CODE_SLOW_INFER,
    AsyncRunLogger,
    LiveAnomalyDetector,
    SLOW_INFER_THRESHOLD_MS,
    resolve_pure_infer_ms,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run_balatrobot_agent.py"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _TempDetectorCase(unittest.TestCase):
    def _make(self, tmp: str) -> tuple[AsyncRunLogger, LiveAnomalyDetector, Path]:
        logger = AsyncRunLogger(
            Path(tmp) / "live_logs",
            lazy=True,
            install_hooks=False,
            enable_faulthandler=False,
        )
        detector = LiveAnomalyDetector(logger, state_source="exporter")
        logger.attach_detector(detector)
        path = logger.start_run("RED", "BLACK")
        self.assertIsNotNone(path)
        assert path is not None
        return logger, detector, path


class PureInferDwellSeparationTest(_TempDetectorCase):
    def test_resolve_pure_infer_excludes_dwell_padding(self) -> None:
        # t2_policy_ms=40 + t3_pimc_compute_ms=10 = 50ms pure; +490ms dwell = 540ms.
        self.assertAlmostEqual(
            resolve_pure_infer_ms(
                50.0, infer_with_pad_ms=540.0, dwell_pad_ms=490.0
            ),
            50.0,
        )
        # Legacy caller passing combined total as infer_ms still resolves pure.
        self.assertAlmostEqual(
            resolve_pure_infer_ms(
                540.0, infer_with_pad_ms=540.0, dwell_pad_ms=490.0
            ),
            50.0,
        )
        # Legacy caller passing combined infer_ms + dwell_pad (no total) too.
        self.assertAlmostEqual(
            resolve_pure_infer_ms(540.0, dwell_pad_ms=490.0),
            50.0,
        )
        # Backward-compatible direct infer_ms path unchanged.
        self.assertAlmostEqual(resolve_pure_infer_ms(501.0), 501.0)
        self.assertIsNone(resolve_pure_infer_ms(None))

    def test_dwell_padded_fast_inference_does_not_trigger_slow_infer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make(tmp)
            try:
                snapshot = {
                    "phase": "shop",
                    "ante": 2,
                    "round": 5,
                    "stake": "BLACK",
                    "dollars": 12,
                }
                summary = {
                    "phase": "shop",
                    "ante": 2,
                    "round": 5,
                    "dollars": 12,
                }
                # Canonical script pass: pure=50ms, total=540ms, dwell=490ms.
                detector.observe_step(
                    step=5,
                    ante=2,
                    round=5,
                    infer_ms=50.0,
                    infer_with_pad_ms=540.0,
                    dwell_pad_ms=490.0,
                    snapshot=snapshot,
                    summary=summary,
                    step_stage="step",
                )
                # Legacy combined-total input with explicit dwell also cannot fire.
                detector.observe_step(
                    step=5,
                    ante=2,
                    round=5,
                    infer_ms=540.0,
                    infer_with_pad_ms=540.0,
                    dwell_pad_ms=490.0,
                    snapshot=snapshot,
                    summary=summary,
                )
                # Direct observe_slow_infer with total/pad also excluded.
                self.assertFalse(
                    detector.observe_slow_infer(
                        540.0,
                        step=6,
                        ante=2,
                        round=5,
                        infer_with_pad_ms=540.0,
                        dwell_pad_ms=490.0,
                    )
                )
                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                warnings = [r for r in records if r.get("code") == CODE_SLOW_INFER]
                self.assertEqual(warnings, [], records)
                self.assertEqual(detector.warnings_count, 0)
            finally:
                logger.close()

    def test_pure_inference_over_threshold_still_triggers_slow_infer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make(tmp)
            try:
                snapshot = {
                    "phase": "shop",
                    "ante": 3,
                    "round": 7,
                    "stake": "BLACK",
                    "dollars": 8,
                }
                summary = {
                    "phase": "shop",
                    "ante": 3,
                    "round": 7,
                    "dollars": 8,
                }
                # Exactly threshold: no warning.
                detector.observe_step(
                    step=5,
                    ante=3,
                    round=7,
                    infer_ms=SLOW_INFER_THRESHOLD_MS,
                    infer_with_pad_ms=SLOW_INFER_THRESHOLD_MS,
                    dwell_pad_ms=0.0,
                    snapshot=snapshot,
                    summary=summary,
                )
                # Pure compute 560ms even with 490ms dwell (total 1050ms): fires.
                detector.observe_step(
                    step=6,
                    ante=3,
                    round=7,
                    infer_ms=560.0,
                    infer_with_pad_ms=1050.0,
                    dwell_pad_ms=490.0,
                    snapshot=snapshot,
                    summary=summary,
                    step_stage="step",
                    infer_cold_start=False,
                    infer_passes_for_step=1,
                    infer_first_pass_ms=560.0,
                )
                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                warnings = [r for r in records if r.get("code") == CODE_SLOW_INFER]
                self.assertEqual(len(warnings), 1, records)
                ctx = warnings[0]["context"]
                self.assertEqual(ctx["step"], 6)
                self.assertAlmostEqual(ctx["infer_ms"], 560.0, places=3)
                self.assertAlmostEqual(ctx["infer_with_pad_ms"], 1050.0, places=3)
                self.assertAlmostEqual(ctx["dwell_pad_ms"], 490.0, places=3)
                self.assertEqual(ctx["threshold_ms"], SLOW_INFER_THRESHOLD_MS)
                self.assertEqual(ctx["step_stage"], "step")
            finally:
                logger.close()


class StepWarningRecordConsistencyTest(_TempDetectorCase):
    def test_step40_warning_context_matches_step_record_value_and_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger, detector, path = self._make(tmp)
            try:
                snapshot = {
                    "phase": "selecting_hand",
                    "ante": 4,
                    "round": 9,
                    "stake": "BLACK",
                    "dollars": 20,
                }
                summary = {
                    "phase": "selecting_hand",
                    "ante": 4,
                    "round": 9,
                    "dollars": 20,
                }
                # Simulate a committed warmup/first-pass measurement at step=40.
                infer_ms = 560.0
                infer_with_pad_ms = 1050.0
                dwell_pad_ms = 490.0
                detector.observe_step(
                    step=40,
                    ante=4,
                    round=9,
                    infer_ms=infer_ms,
                    infer_with_pad_ms=infer_with_pad_ms,
                    dwell_pad_ms=dwell_pad_ms,
                    snapshot=snapshot,
                    summary=summary,
                    step_stage="step",
                    infer_cold_start=True,
                    infer_passes_for_step=1,
                    infer_first_pass_ms=infer_ms,
                )
                logger.write_step(
                    step=40,
                    phase="selecting_hand",
                    ante=4,
                    round=9,
                    action=["PlayHand", [0]],
                    infer_ms=infer_ms,
                    infer_with_pad_ms=infer_with_pad_ms,
                    dwell_pad_ms=dwell_pad_ms,
                    infer_cold_start=True,
                    infer_passes_for_step=1,
                    infer_first_pass_ms=infer_ms,
                    infer_first_pass_with_pad_ms=infer_with_pad_ms,
                )
                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                warnings = [r for r in records if r.get("code") == CODE_SLOW_INFER]
                steps = [r for r in records if r.get("event") == "step"]
                self.assertEqual(len(warnings), 1, records)
                self.assertEqual(len(steps), 1, records)
                ctx = warnings[0]["context"]
                rec = steps[0]
                # Same step, same measurement source/value (rounded to 2dp).
                self.assertEqual(ctx["step"], rec["step"])
                self.assertAlmostEqual(
                    round(ctx["infer_ms"], 2), rec["infer_ms"], places=2
                )
                self.assertAlmostEqual(
                    round(ctx["infer_with_pad_ms"], 2),
                    rec["infer_with_pad_ms"],
                    places=2,
                )
                self.assertAlmostEqual(
                    round(ctx["dwell_pad_ms"], 2), rec["dwell_pad_ms"], places=2
                )
                self.assertTrue(ctx["infer_cold_start"])
                self.assertTrue(rec["infer_cold_start"])
                self.assertEqual(
                    ctx["infer_passes_for_step"], rec["infer_passes_for_step"]
                )
                self.assertAlmostEqual(
                    round(ctx["infer_first_pass_ms"], 2),
                    rec["infer_first_pass_ms"],
                    places=2,
                )
            finally:
                logger.close()

    def test_script_defers_slow_infer_to_committed_step_record(self) -> None:
        source = SCRIPT.read_text(encoding="utf-8")
        tree = ast.parse(source)
        # 1. Pure inference is split from dwell in the timing block.
        self.assertIn("infer_with_pad_ms = max(", source)
        self.assertIn("inference_ms = max(0.0, infer_with_pad_ms - infer_dwell_pad_ms)", source)
        # 2. The per-pass observe_step call must not pass infer_ms (deferred).
        observe_step_calls = []
        committed_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Name):
                continue
            if func.id == "_anomaly_call" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and first.value == "observe_step":
                    observe_step_calls.append(node)
            if func.id == "_observe_committed_infer_latency":
                committed_calls.append(node)
        self.assertGreaterEqual(len(observe_step_calls), 2)
        for call in observe_step_calls:
            kw_names = {kw.arg for kw in call.keywords if kw.arg}
            self.assertNotIn(
                "infer_ms",
                kw_names,
                "observe_step must not emit SLOW_INFER on non-committed passes",
            )
        # 3. Committed step-record paths emit SLOW_INFER with same measurement.
        self.assertGreaterEqual(len(committed_calls), 4)
        stages = set()
        for call in committed_calls:
            for kw in call.keywords:
                if kw.arg == "stage" and isinstance(kw.value, ast.Constant):
                    stages.add(kw.value.value)
                if kw.arg == "stage":
                    for sub in ast.walk(kw.value):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            stages.add(sub.value)
        self.assertTrue({"dry_run", "step", "no_safe_action"} <= stages, stages)
        # 4. Step/live log fields expose pure + padded + warmup metadata.
        for field in (
            "infer_with_pad_ms",
            "dwell_pad_ms",
            "infer_cold_start",
            "infer_passes_for_step",
            "infer_first_pass_ms",
        ):
            self.assertIn(f'"{field}"', source)


class LiveAgentDwellIntegrationTest(unittest.TestCase):
    """End-to-end live log checks using the existing exporter/overlap harness."""

    @classmethod
    def setUpClass(cls) -> None:
        from tests.unit.test_win11_pacing_overlap_integration import (
            RunnerPacingAndOverlapTest,
        )

        cls._harness_cls = RunnerPacingAndOverlapTest

    def setUp(self) -> None:
        from tests.unit.test_win11_pacing_overlap_integration import (
            _FakePimcSession,
            _FakeOverlapPolicy,
        )

        self.harness = self._harness_cls(methodName="runTest")
        self.harness.setUp()
        _FakePimcSession.calls = []
        _FakePimcSession.results = [1]
        _FakePimcSession.events = []
        _FakeOverlapPolicy.instances.clear()

    def tearDown(self) -> None:
        try:
            self.harness.doCleanups()
        except Exception:
            pass

    def test_normal_dwell_padding_not_counted_as_slow_infer(self) -> None:
        from tests.unit.test_win11_pacing_overlap_integration import (
            _exporter_sample,
            _load_shop_view,
        )
        from tests.unit.test_win11_pacing_overlap_integration import (
            _FakeCancelHandle,
            _FakePimcSession,
        )
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        done = threading.Event()
        _FakePimcSession.results = [1]
        _FakePimcSession.events = [done]
        view = _load_shop_view()
        meta_ready = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-dwell-A",
        }
        meta_idle = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-dwell-A",
        }

        def second_sample() -> Any:
            done.wait(1.0)
            return _exporter_sample(view, fsd_meta=meta_idle)

        real_sleep = time.sleep

        def patch_cli(stack: Any, cli: Any) -> None:
            # Exercise the real dwell sleep so wall-clock total includes dwell.
            stack.enter_context(
                mock.patch.object(
                    cli.time, "sleep", side_effect=lambda s: real_sleep(s)
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _rpc, _holder = self.harness._run_agent(
                    [
                        _exporter_sample(view, fsd_meta=meta_ready),
                        second_sample,
                    ],
                    extra_args=[
                        "--live-overlap-pimc",
                        "--pacing",
                        "normal",
                        "--live-overlap-normal-dwell-min-ms",
                        "490",
                        "--live-overlap-normal-dwell-max-ms",
                        "520",
                    ],
                    max_steps=2,
                    native=(_FakePimcSession, _FakeCancelHandle, None),
                    auto_log=True,
                    patch_cli=patch_cli,
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, combined)
            records = _read_jsonl(files[0])
        steps = [r for r in records if r.get("event") == "step"]
        warnings = [r for r in records if r.get("code") == CODE_SLOW_INFER]
        self.assertEqual(len(steps), 1, records)
        rec = steps[0]
        self.assertEqual(warnings, [], records)
        self.assertGreaterEqual(rec["dwell_pad_ms"], 200.0, rec)
        self.assertGreaterEqual(rec["infer_with_pad_ms"], 200.0, rec)
        self.assertGreaterEqual(
            rec["infer_with_pad_ms"],
            rec["infer_ms"] + rec["dwell_pad_ms"] - 5.0,
            rec,
        )
        self.assertLess(rec["infer_ms"], 200.0, rec)
        self.assertEqual(rec["infer_passes_for_step"], 1, rec)
        self.assertIn("infer_cold_start", rec)

    def test_pure_inference_over_500ms_fires_slow_infer_consistent(self) -> None:
        from tests.unit.test_win11_pacing_overlap_integration import (
            _exporter_sample,
            _load_shop_view,
            _FakeOverlapPolicy,
        )
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        class _SlowPolicy(_FakeOverlapPolicy):
            calls = 0

            def decide(self, snapshot, mask, **kwargs):
                type(self).calls += 1
                if type(self).calls >= 2:
                    # Step 1 is the SLOW_INFER warmup exclusion; step 2 is
                    # steady-state and must fire SLOW_INFER purely on compute.
                    deadline = time.perf_counter() + 0.55
                    while time.perf_counter() < deadline:
                        pass
                return super().decide(snapshot, mask, **kwargs)

        view = _load_shop_view()
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "auto_live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _rpc, _holder = self.harness._run_agent(
                    [_exporter_sample(view, include_meta=False)],
                    extra_args=["--pacing", "turbo"],
                    max_steps=2,
                    auto_log=True,
                    policy_cls=_SlowPolicy,
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, combined)
            records = _read_jsonl(files[0])
        steps = [r for r in records if r.get("event") == "step"]
        warnings = [r for r in records if r.get("code") == CODE_SLOW_INFER]
        self.assertGreaterEqual(len(steps), 2, records)
        self.assertEqual(len(warnings), 1, records)
        warned_step = warnings[0]["context"]["step"]
        rec = [r for r in steps if r.get("step") == warned_step][-1]
        ctx = warnings[0]["context"]
        self.assertGreater(rec["infer_ms"], 500.0, rec)
        self.assertAlmostEqual(
            round(ctx["infer_ms"], 2), rec["infer_ms"], places=2
        )
        self.assertEqual(rec["dwell_pad_ms"], 0.0, rec)
        self.assertAlmostEqual(
            round(ctx["infer_ms"], 2),
            round(ctx["infer_with_pad_ms"], 2),
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
