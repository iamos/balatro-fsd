"""CPU-only unit tests for lightweight resource monitor, guard, and cleanup."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from balatro_fsd.training import resource_monitor as rm
from balatro_fsd.training.segment_runner import (
    atomic_write_json,
    extract_segment_resource_summary,
    record_segment_resource_progress,
)


class ResourceMonitorTests(unittest.TestCase):
    def test_sample_resource_metrics_cpu_normal(self) -> None:
        t0 = time.perf_counter()
        snap = rm.sample_resource_metrics(device="cpu")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        expected_keys = {
            "cpu_pct",
            "rss_gb",
            "host_ram_pct",
            "swap_used_gb",
            "swap_delta_gb",
            "device_mem_gb",
        }
        self.assertEqual(set(snap.keys()), expected_keys)
        for key, value in snap.items():
            self.assertIsInstance(value, float, msg=f"{key} should be float")
            self.assertTrue(math.isfinite(value), msg=f"{key} must be finite")
        self.assertEqual(snap["device_mem_gb"], 0.0)
        self.assertGreaterEqual(snap["rss_gb"], 0.0)
        self.assertGreaterEqual(snap["host_ram_pct"], 0.0)
        self.assertLessEqual(snap["host_ram_pct"], 100.0)
        self.assertGreaterEqual(snap["swap_used_gb"], 0.0)
        self.assertEqual(snap["swap_delta_gb"], 0.0)
        self.assertLess(elapsed_ms, 50.0)

    def test_sample_fallback_without_psutil(self) -> None:
        with mock.patch.object(rm, "_psutil", None):
            monitor = rm.ResourceMonitor(device="cpu", baseline_swap_gb=1.25)
            snap = monitor.sample(device="cpu")
        self.assertEqual(snap["device_mem_gb"], 0.0)
        self.assertGreaterEqual(snap["rss_gb"], 0.0)
        self.assertGreaterEqual(snap["host_ram_pct"], 0.0)
        self.assertLessEqual(snap["host_ram_pct"], 100.0)
        self.assertTrue(math.isfinite(snap["swap_delta_gb"]))

    def test_memory_guard_pass_and_triggers(self) -> None:
        ok_res = rm.check_memory_guard(
            {"host_ram_pct": 62.5, "swap_delta_gb": 0.4},
            max_ram_pct=85.0,
            max_swap_delta_gb=2.0,
        )
        self.assertTrue(ok_res["ok"])
        self.assertFalse(ok_res["triggered"])
        self.assertEqual(ok_res["action"], "ok")
        self.assertEqual(ok_res["reasons"], [])

        ram_res = rm.check_memory_guard(
            {"host_ram_pct": 85.0, "swap_delta_gb": 0.1},
            max_ram_pct=85.0,
            max_swap_delta_gb=2.0,
        )
        self.assertFalse(ram_res["ok"])
        self.assertTrue(ram_res["triggered"])
        self.assertEqual(ram_res["action"], "stop")
        self.assertEqual(len(ram_res["reasons"]), 1)
        self.assertIn("host_ram_pct", ram_res["reasons"][0])

        swap_res = rm.check_memory_guard(
            {"host_ram_pct": 50.0, "swap_delta_gb": 2.0},
            max_ram_pct=85.0,
            max_swap_delta_gb=2.0,
        )
        self.assertFalse(swap_res["ok"])
        self.assertTrue(swap_res["triggered"])
        self.assertEqual(swap_res["action"], "stop")
        self.assertEqual(len(swap_res["reasons"]), 1)
        self.assertIn("swap_delta_gb", swap_res["reasons"][0])

        both_res = rm.check_memory_guard(
            {"host_ram_pct": 91.2, "swap_delta_gb": 3.5},
            max_ram_pct=85.0,
            max_swap_delta_gb=2.0,
        )
        self.assertTrue(both_res["triggered"])
        self.assertEqual(len(both_res["reasons"]), 2)

    def test_cleanup_segment_boundary_isolates_tracked_child(self) -> None:
        tracked = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
        try:
            report = rm.cleanup_segment_boundary(
                os.getpid(),
                tracked_child_pids=[tracked.pid, os.getpid(), 1],
                device="cpu",
                grace_s=1.0,
            )
            self.assertIn(os.getpid(), report["skipped_pids"])
            self.assertIn(1, report["skipped_pids"])
            self.assertIn(tracked.pid, report["terminated_pids"])
            self.assertFalse(report["device_cache_cleared"])

            # Ensure tracked child is completely exited.
            deadline = time.monotonic() + 2.0
            while tracked.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIsNotNone(tracked.poll())

            # Unrelated sibling process MUST stay alive.
            self.assertIsNone(unrelated.poll())
        finally:
            if tracked.poll() is None:
                tracked.kill()
                tracked.wait(timeout=2.0)
            if unrelated.poll() is None:
                unrelated.terminate()
                try:
                    unrelated.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    unrelated.kill()
                    unrelated.wait(timeout=2.0)

    def test_progress_json_recording_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            steering_path = tmp / "seg2.steering.jsonl"
            summary_path = tmp / "seg2.summary.json"
            progress_path = tmp / "progress.json"

            steering_row = {
                "cycle": 5,
                "collect_elapsed_s": 4.25,
                "ppo_update_s": 1.75,
                "resource": {
                    "collect_s": 4.25,
                    "update_s": 1.75,
                    "cpu_pct": 312.5,
                    "rss_gb": 2.345,
                    "host_ram_pct": 48.2,
                    "swap_used_gb": 0.5,
                    "swap_delta_gb": 0.1,
                    "device_mem_gb": 0.0,
                },
            }
            steering_path.write_text(
                json.dumps(steering_row) + "\n", encoding="utf-8"
            )
            extracted = extract_segment_resource_summary(summary_path, steering_path)
            self.assertIsNotNone(extracted)

            progress = {
                "segments": {
                    "seg2": {
                        "segment": 2,
                        "complete": True,
                    }
                }
            }
            cleanup_rep = {
                "current_pid": os.getpid(),
                "tracked_pids": [],
                "reaped_pids": [],
                "terminated_pids": [],
                "killed_pids": [],
                "skipped_pids": [],
                "gc_collected": 0,
                "device_cache_cleared": False,
            }
            record_segment_resource_progress(
                progress,
                segment_key="seg2",
                resource=extracted,
                cleanup=cleanup_rep,
            )
            atomic_write_json(progress_path, progress)

            loaded = json.loads(progress_path.read_text(encoding="utf-8"))
            seg_res = loaded["segments"]["seg2"]["resource"]
            for key in (
                "collect_s",
                "update_s",
                "rss_gb",
                "swap_gb",
                "host_ram_pct",
                "device_mem_gb",
            ):
                self.assertIn(key, seg_res)
            self.assertEqual(seg_res["collect_s"], 4.25)
            self.assertEqual(seg_res["update_s"], 1.75)
            self.assertEqual(seg_res["rss_gb"], 2.345)
            self.assertEqual(seg_res["swap_gb"], 0.5)
            self.assertEqual(seg_res["host_ram_pct"], 48.2)
            self.assertEqual(seg_res["device_mem_gb"], 0.0)
            self.assertIn("boundary_cleanup", seg_res)
            self.assertEqual(loaded["last_resource"]["rss_gb"], 2.345)

    def test_train_cli_resource_guard_defaults(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch unavailable in lightweight Python interpreter")
        import types

        repo_root = Path(__file__).resolve().parents[2]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        native_stub = None
        if "balatro_fsd._native" not in sys.modules:
            try:
                import balatro_fsd._native  # noqa: F401
            except ImportError:
                native_stub = types.ModuleType("balatro_fsd._native")
                native_stub.NativeHybridVecEnv = object
        ctx = (
            mock.patch.dict(sys.modules, {"balatro_fsd._native": native_stub})
            if native_stub is not None
            else mock.patch.dict(sys.modules, {})
        )
        with ctx:
            import train_token_ppo  # type: ignore[import-not-found]

        parser = train_token_ppo.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.resource_guard_mode, "off")
        self.assertEqual(args.resource_guard_max_ram_pct, 85.0)
        self.assertEqual(args.resource_guard_max_swap_delta_gb, 2.0)


if __name__ == "__main__":
    unittest.main()
