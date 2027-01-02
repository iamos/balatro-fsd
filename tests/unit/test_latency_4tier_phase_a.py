"""Focused unit tests for LATENCY-4TIER-PHASE-A (P1-P7)."""

from __future__ import annotations

import ast
import json
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (str(SRC), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState  # noqa: E402
from balatro_fsd.bridge.companion_stream import (  # noqa: E402
    PLAYER_VIEW_FORMAT,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
)
from balatro_fsd.bridge.live_log_rotator import LiveLogRotator  # noqa: E402
from balatro_fsd.bridge.live_state_source import (  # noqa: E402
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateSource,
)
from balatro_fsd.diagnostics.telemetry_sanity import telemetry_sanity_check  # noqa: E402
from balatro_fsd.live.overlap_scheduler import (  # noqa: E402
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
)


class _TimedMockSession:
    def __init__(
        self, *, elapsed_ms: float = 42.5, call_elapsed_ms: float = 45.0, delay_s: float = 0.0
    ) -> None:
        self._elapsed_ms = elapsed_ms
        self._call_elapsed_ms = call_elapsed_ms
        self._delay_s = delay_s

    def start_or_run_chunks(
        self, obs_payload, legal_mask, chunk_size, max_chunks, early_stop_margin, cancel_handle
    ):
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        return {
            "best_action": ["PlayHand", [0, 1]],
            "scores": [0.4, 0.2],
            "chunks_done": 2,
            "rollouts_done": 16,
            "early_stopped": False,
            "cancelled": False,
            "elapsed_ms": self._elapsed_ms,
            "call_elapsed_ms": self._call_elapsed_ms,
        }


class _ManualClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


class TestOverlapSchedulerTimingP1(unittest.TestCase):
    def test_extracts_compute_call_lock_stall_pending_timing(self) -> None:
        session = _TimedMockSession(elapsed_ms=37.25, call_elapsed_ms=39.5, delay_s=0.01)
        sched = OverlapPimcScheduler(
            OverlapSchedulerConfig(pacing_mode="turbo", chunk_size=2, max_chunks=4),
            session=session,
        )
        try:
            snap = {"phase": "selecting_hand", "ante": 2, "round": 3, "hands_left": 1}
            pending = sched.on_public_state(
                snap,
                {"obs": 1},
                [True],
                fsd_meta={"phase_ready": True, "state_fingerprint": "fp_t1"},
            )
            self.assertEqual(pending.status, "pending")
            self.assertIn("compute_elapsed_ms", pending.metadata)
            self.assertIn("lock_wait_ms", pending.metadata)
            self.assertIn("pending_elapsed_ms", pending.metadata)

            # Wait briefly so the worker completes cleanly.
            time.sleep(0.05)
            decision = sched.on_public_state(
                snap,
                {"obs": 1},
                [True],
                fsd_meta={"anim_idle": True, "state_fingerprint": "fp_t1"},
            )
            self.assertEqual(decision.status, "ready")
            self.assertAlmostEqual(decision.compute_elapsed_ms, 37.25, places=3)
            self.assertAlmostEqual(decision.call_elapsed_ms, 39.5, places=3)
            self.assertGreaterEqual(decision.lock_wait_ms, 0.0)
            self.assertEqual(decision.unhidden_stall_ms, 0.0)
            self.assertGreaterEqual(decision.pending_elapsed_ms, decision.anim_overlap_ms)
            meta = decision.metadata
            for key in (
                "compute_elapsed_ms",
                "call_elapsed_ms",
                "lock_wait_ms",
                "unhidden_stall_ms",
                "pending_elapsed_ms",
            ):
                self.assertIn(key, meta)
        finally:
            sched.close()

    def test_lock_wait_measured_under_contention(self) -> None:
        session = _TimedMockSession(elapsed_ms=5.0, call_elapsed_ms=6.0)
        sched = OverlapPimcScheduler(
            OverlapSchedulerConfig(
                pacing_mode="normal",
                chunk_size=1,
                max_chunks=1,
                worker_acquire_timeout_s=0.5,
            ),
            session=session,
        )
        try:
            sched._session_lock.acquire()
            try:
                snap = {"phase": "selecting_hand", "ante": 2, "round": 3, "hands_left": 1}
                sched.on_public_state(
                    snap,
                    {"obs": 1},
                    [True],
                    fsd_meta={"phase_ready": True, "state_fingerprint": "fp_lock"},
                )
                time.sleep(0.025)
            finally:
                sched._session_lock.release()
            time.sleep(0.05)
            decision = sched.on_public_state(
                snap,
                {"obs": 1},
                [True],
                fsd_meta={"anim_idle": True, "state_fingerprint": "fp_lock"},
            )
            self.assertEqual(decision.status, "ready")
            self.assertGreaterEqual(decision.lock_wait_ms, 10.0)
        finally:
            sched.close()


class TestActionBarrierTimingP2(unittest.TestCase):
    def test_normal_vs_blind_boundary_last_timing(self) -> None:
        clock = _ManualClock(10.0)
        fsm = ActionBarrierFSM(clock=clock)
        # Normal combat action: zero hold, zero debounce.
        pre_obs = {"phase": "selecting_hand", "hands_left": 4, "discards_left": 3}
        pre_meta = {"state_epoch": 1, "phase_ready": True, "state_complete": True}
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(0.012)
        post_obs = {"phase": "selecting_hand", "hands_left": 3, "discards_left": 3}
        post_meta = {"state_epoch": 2, "phase_ready": True, "state_complete": True}
        self.assertEqual(fsm.observe(post_obs, post_meta), BarrierState.IDLE_READY)
        t_norm = fsm.last_timing
        self.assertFalse(t_norm["is_blind_boundary"])
        self.assertEqual(t_norm["pre_dispatch_hold_ms"], 0.0)
        self.assertEqual(t_norm["debounce_sleep_ms"], 0.0)
        self.assertAlmostEqual(t_norm["commit_ms"], 12.0, places=2)
        self.assertAlmostEqual(t_norm["settle_ms"], 0.0, places=2)
        self.assertAlmostEqual(t_norm["total_tempo_ms"], 12.0, places=2)

        # Blind boundary action with hold + debounce + separate commit/settle.
        bs_obs = {"phase": "blind_select", "blind_on_deck": "Small"}
        bs_meta = {"state_epoch": 5, "phase_ready": False, "state_complete": True}
        fsm.note_pre_dispatch_block("phase_not_ready", bs_obs, bs_meta)
        clock.advance(0.030)
        held_s = fsm.note_pre_dispatch_block("phase_not_ready", bs_obs, bs_meta)
        self.assertAlmostEqual(held_s, 0.030, places=4)
        fsm.clear_pre_dispatch_hold()
        fsm.record_debounce_sleep(58.5)
        bs_meta_ready = {"state_epoch": 5, "phase_ready": True, "state_complete": True}
        fsm.begin_dispatch("SelectBlind", bs_obs, bs_meta_ready)
        fsm.mark_dispatched()
        clock.advance(0.020)
        sel_unsettled = {"phase": "selecting_hand", "hands_left": 4, "hand": [{"rank": "A"}]}
        sel_meta_unsettled = {"state_epoch": 6, "phase_ready": False, "state_complete": True}
        self.assertEqual(
            fsm.observe(sel_unsettled, sel_meta_unsettled), BarrierState.AWAITING_SETTLE
        )
        clock.advance(0.015)
        sel_settled = {"phase": "selecting_hand", "hands_left": 4, "hand": [{"rank": "A"}]}
        sel_meta_settled = {"state_epoch": 7, "phase_ready": True, "state_complete": True}
        self.assertEqual(fsm.observe(sel_settled, sel_meta_settled), BarrierState.IDLE_READY)
        t_bb = fsm.last_timing
        self.assertTrue(t_bb["is_blind_boundary"])
        self.assertAlmostEqual(t_bb["pre_dispatch_hold_ms"], 30.0, places=2)
        self.assertAlmostEqual(t_bb["debounce_sleep_ms"], 58.5, places=2)
        self.assertAlmostEqual(t_bb["commit_ms"], 20.0, places=2)
        self.assertAlmostEqual(t_bb["settle_ms"], 15.0, places=2)
        self.assertAlmostEqual(t_bb["total_tempo_ms"], 35.0, places=2)


class TestRlPolicyTimingKeysP3(unittest.TestCase):
    def test_last_timing_info_contains_new_keys_static_ast(self) -> None:
        source = (SRC / "balatro_fsd" / "strategy" / "rl_policy.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        found_keys: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr == "last_timing_info"
                        and isinstance(node.value, ast.Dict)
                        and node.value.keys
                    ):
                        for k in node.value.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                found_keys.add(k.value)
        required = {
            "probe_ms",
            "subset_ms",
            "model_ms",
            "boss_impact_ms",
            "encode_ms",
            "mask_ms",
            "candidate_extract_ms",
        }
        self.assertTrue(required.issubset(found_keys), f"missing {required - found_keys}")


class TestCompanionAndLiveStateTimingP4(unittest.TestCase):
    def test_receiver_and_live_state_source_expose_last_recv_timing(self) -> None:
        rx = PlayerViewStreamReceiver(
            CompanionStreamConfig(host="127.0.0.1", port=0, poll_interval_s=0.05)
        )
        # Exercise _consume_buffer + poll() without requiring loopback TCP connect in sandbox.
        rx._started = True
        payload = {
            "format": PLAYER_VIEW_FORMAT,
            "phase": "selecting_hand",
            "game": {"ante": 1, "round": 1, "dollars": 4},
            "fsd_meta": {"state_epoch": 1, "phase_ready": True},
        }
        buf = bytearray((json.dumps(payload) + "\n").encode("utf-8"))
        fake_sock = object()
        rx._last_json_parse_ms = 0.0
        did_work = rx._consume_buffer(fake_sock, buf)  # type: ignore[arg-type]
        self.assertTrue(did_work)
        parse_ms_from_decode = rx._last_json_parse_ms
        self.assertGreaterEqual(parse_ms_from_decode, 0.0)
        received = rx.poll(timeout=0.01)
        self.assertIsNotNone(received)
        rt = rx.last_recv_timing
        for key in ("recv_wait_ms", "json_parse_ms", "translate_ms", "resync_ms", "source"):
            self.assertIn(key, rt)
        self.assertGreaterEqual(rt["recv_wait_ms"], 0.0)
        self.assertGreaterEqual(rt["json_parse_ms"], 0.0)
        self.assertEqual(rt["source"], "tcp")

        # LiveStateSource RPC timing.
        class _FakeClient:
            def gamestate(self):
                return {"state": "SELECTING_HAND"}

        src_rpc = LiveStateSource(state_source=STATE_SOURCE_BALATROBOT, client=_FakeClient())
        try:
            src_rpc.fetch()
            rt = src_rpc.last_recv_timing
            self.assertEqual(rt["source"], "rpc")
            self.assertGreaterEqual(rt["recv_wait_ms"], 0.0)
            self.assertEqual(rt["json_parse_ms"], 0.0)
            self.assertEqual(rt["translate_ms"], 0.0)
            self.assertEqual(rt["resync_ms"], 0.0)
        finally:
            src_rpc.close()

        # LiveStateSource exporter timing.
        class _FakeReceiver:
            last_source = "tcp"
            last_recv_timing = {
                "recv_wait_ms": 1.25,
                "json_parse_ms": 0.35,
                "translate_ms": 0.0,
                "resync_ms": 0.0,
                "source": "tcp",
            }
            has_clients = True

            def receive(self, timeout=0.0):
                return {
                    "format": PLAYER_VIEW_FORMAT,
                    "phase": "selecting_hand",
                    "game": {"ante": 1, "round": 1, "dollars": 4},
                    "fsd_meta": {"state_epoch": 1, "phase_ready": True},
                }

            def close(self):
                pass

        class _FakeAdapter:
            def translate(self, view):
                time.sleep(0.002)
                return (
                    {"phase": "selecting_hand", "ante": 1, "round": 1, "dollars": 4},
                    {"play_hand": True},
                )

        src_exp = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            adapter=_FakeAdapter(),
            receiver_factory=lambda _cfg: _FakeReceiver(),
            validate_exporter_freshness=False,
        )
        try:
            src_exp.fetch()
            rt = src_exp.last_recv_timing
            self.assertAlmostEqual(rt["recv_wait_ms"], 1.25, places=2)
            self.assertAlmostEqual(rt["json_parse_ms"], 0.35, places=2)
            self.assertGreaterEqual(rt["translate_ms"], 1.0)
            self.assertEqual(rt["resync_ms"], 0.0)
            self.assertEqual(rt["source"], "tcp")
        finally:
            src_exp.close()


class TestAgentRollupAndRotatorP5(unittest.TestCase):
    def test_latency_tier_collector_rollup_and_rotator_passthrough(self) -> None:
        source = (SCRIPTS / "run_balatrobot_agent.py").read_text(encoding="utf-8")
        self.assertIn("class LatencyTierCollector:", source)
        # Extract pure-stdlib helpers without importing torch/_native.
        tree = ast.parse(source)
        wanted = {
            "_opt_nonneg_ms",
            "_latency_percentile_ms",
            "_budget_status",
            "LatencyTierCollector",
        }
        mod_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
        ]
        self.assertEqual({n.name for n in mod_nodes}, wanted)
        import collections
        import math
        from collections.abc import Mapping
        from typing import Any

        ns: dict[str, Any] = {
            "deque": collections.deque,
            "math": math,
            "Mapping": Mapping,
            "Any": Any,
        }
        exec(
            compile(ast.Module(body=mod_nodes, type_ignores=[]), "<agent_tiers>", "exec"),
            ns,
        )
        collector = ns["LatencyTierCollector"](window=64)
        sample_normal = {
            "t1_rpc_ms": 1.8,
            "t1_lua_export_ms": 0.3,
            "t1_recv_wait_ms": 0.8,
            "t1_json_parse_ms": 0.2,
            "t1_adapter_translate_ms": 0.5,
            "t1_poll_sleep_ms": 40.0,
            "t2_policy_ms": 11.2,
            "t2_encode_ms": 1.0,
            "t2_model_ms": 8.9,
            "t2_mask_ms": 1.3,
            "t3_pimc_compute_ms": 95.0,
            "t3_pimc_stall_ms": 10.0,
            "t3_pimc_lock_wait_ms": 0.1,
            "t3_pimc_dwell_pad_ms": 0.0,
            "t3_pimc_fallback": False,
            "t3_pimc_deadline_exceeded": False,
            "t4_is_blind_boundary": False,
            "t4_pre_dispatch_hold_ms": 0.0,
            "t4_debounce_sleep_ms": 0.0,
            "t4_rpc_ack_ms": 2.4,
            "t4_commit_ms": 4.0,
            "t4_settle_ms": 1.0,
            "t4_total_tempo_ms": 5.0,
            "t4_ui_retry_wait_ms": 0.0,
        }
        sample_bb = dict(sample_normal)
        sample_bb.update(
            {
                "t4_is_blind_boundary": True,
                "t4_debounce_sleep_ms": 60.0,
                "t4_total_tempo_ms": 72.0,
                "t3_pimc_fallback": True,
            }
        )
        collector.record_step(sample_normal)
        collector.record_step(sample_bb)
        rollup = collector.rollup()
        sanity = telemetry_sanity_check({"latency_tiers": rollup}, kind="live")
        self.assertEqual(sanity["status"], "PASS", sanity["warnings"])
        self.assertEqual(rollup["t1_rpc_n"], 2)
        self.assertEqual(rollup["t2_policy_n"], 2)
        self.assertEqual(rollup["t3_pimc_fallback_count"], 1)
        self.assertEqual(rollup["t4_action_tempo_normal_n"], 1)
        self.assertEqual(rollup["t4_blind_boundary_n"], 1)

        # live_log_rotator pass-through check.
        rec = LiveLogRotator._build_record(
            {
                "step": 1,
                "infer_ms": 12.345,
                "gamestate_rpc_ms": 2.345,
                "action_rpc_ms": 3.456,
                "step_total_ms": 20.0,
                **sample_normal,
                "latency_tiers": rollup,
            }
        )
        self.assertEqual(rec["infer_ms"], 12.35)
        self.assertEqual(rec["t1_rpc_ms"], 1.8)
        self.assertEqual(rec["t2_policy_ms"], 11.2)
        self.assertEqual(rec["t3_pimc_stall_ms"], 10.0)
        self.assertEqual(rec["t4_total_tempo_ms"], 5.0)
        self.assertEqual(rec["latency_tiers"]["schema_version"], "1.0.0")


class TestEvalSyncDeviceBranchingP6(unittest.TestCase):
    def test_sync_device_branches_mps_cuda_cpu_without_gpu(self) -> None:
        source = (SCRIPTS / "eval_token_transformer.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_sync_device"
        )
        fake_torch = types.SimpleNamespace(
            mps=types.SimpleNamespace(synchronize=mock.MagicMock()),
            cuda=types.SimpleNamespace(synchronize=mock.MagicMock()),
        )
        ns = {"torch": fake_torch}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<sync_device>", "exec"), ns)
        sync_device = ns["_sync_device"]

        self.assertTrue(sync_device(types.SimpleNamespace(type="mps")))
        fake_torch.mps.synchronize.assert_called_once()
        fake_torch.cuda.synchronize.assert_not_called()

        fake_torch.mps.synchronize.reset_mock()
        self.assertTrue(sync_device(types.SimpleNamespace(type="cuda")))
        fake_torch.cuda.synchronize.assert_called_once()
        fake_torch.mps.synchronize.assert_not_called()

        fake_torch.cuda.synchronize.reset_mock()
        self.assertFalse(sync_device(types.SimpleNamespace(type="cpu")))
        fake_torch.mps.synchronize.assert_not_called()
        fake_torch.cuda.synchronize.assert_not_called()

        self.assertFalse(sync_device(None))


class TestLuaExporterTimingContractP7(unittest.TestCase):
    def test_lua_exporter_records_timing_fields_and_no_new_smods_deps(self) -> None:
        lua = (ROOT / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua").read_text(
            encoding="utf-8"
        )
        for marker in (
            "E._last_export_ms",
            "E._last_send_ms",
            "E._last_seq_t",
            "meta.export_ms",
            "meta.send_ms",
            "meta.export_ts_s",
            "E.config.emit_timing_meta",
        ):
            self.assertIn(marker, lua)
        # Ensure we didn't introduce SMODS.* calls inside export_document/deliver/build_fsd_meta
        # additions.
        for snippet_start in ("local function export_document(", "function E.deliver("):
            idx = lua.index(snippet_start)
            chunk = lua[idx : idx + 600]
            self.assertNotIn("SMODS.", chunk)


if __name__ == "__main__":
    unittest.main()
