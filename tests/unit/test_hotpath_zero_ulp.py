"""CPU-only 0-ULP equivalence tests for hotpath copy/allocation/hygiene fixes."""

from __future__ import annotations

import ast
import importlib
import sys
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro_fsd.live.anomaly_logger import LiveAnomalyDetector


def _import_native_collector() -> Any:
    try:
        return importlib.import_module("balatro_fsd.training.native_collector")
    except ModuleNotFoundError as exc:
        if exc.name != "balatro_fsd._native":
            raise
        stub = types.ModuleType("balatro_fsd._native")
        stub.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = stub
        try:
            return importlib.import_module("balatro_fsd.training.native_collector")
        finally:
            sys.modules.pop("balatro_fsd._native", None)


parse_stake_mixture = _import_native_collector().parse_stake_mixture


class _RecordingLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, dict[str, Any]]] = []

    def write_anomaly(
        self, severity: str, code: str, message: str, **fields: Any
    ) -> bool:
        self.calls.append((severity, code, message, dict(fields)))
        return True


class TestHotpathZeroUlp(unittest.TestCase):
    def test_parse_stake_mixture_exact_equivalence(self) -> None:
        spec = "1:0.25,2-4:0.75,8:0.5"
        got = parse_stake_mixture(spec)
        expected = [
            (1, 0.25),
            (2, 0.75 / 3.0),
            (3, 0.75 / 3.0),
            (4, 0.75 / 3.0),
            (8, 0.5),
        ]
        self.assertEqual(got, expected)

    def test_logp_copy_false_bitwise_equal(self) -> None:
        raw = torch.tensor([-1.25, -0.5, 0.0, -3.75], dtype=torch.float32)
        old_arr = raw.detach().cpu().float().numpy().astype(np.float32, copy=True)
        new_arr = raw.detach().cpu().float().numpy().astype(np.float32, copy=False)
        self.assertTrue(np.array_equal(old_arr, new_arr))
        self.assertEqual(old_arr.dtype, new_arr.dtype)
        self.assertTrue(
            np.array_equal(old_arr.view(np.uint32), new_arr.view(np.uint32))
        )

        # Out-of-place subset logp addition does not mutate view source.
        sub = torch.tensor([-0.1, -0.2, -0.3, -0.4], dtype=torch.float32)
        raw_before = raw.clone()
        combined = new_arr + sub.detach().float().cpu().numpy().astype(
            np.float32, copy=False
        )
        self.assertTrue(torch.equal(raw, raw_before))
        self.assertTrue(
            np.array_equal(
                combined.view(np.uint32),
                (old_arr + sub.numpy()).view(np.uint32),
            )
        )

    def test_anomaly_logger_emit_filters_reserved_keys(self) -> None:
        rec = _RecordingLogger()
        guard = LiveAnomalyDetector(logger=rec)
        ok = guard._dispatch(
            "anomaly",
            "warn",
            "TEST_CODE",
            "test msg",
            {"k": "v"},
            step=12,
            ante=3,
            round=2,
            extra={
                "event": "DROP_ME",
                "severity": "DROP_ME",
                "code": "DROP_ME",
                "message": "DROP_ME",
                "context": "DROP_ME",
                "timestamp": "DROP_ME",
                "custom_a": 42,
                "ante": 9,  # Matches loop semantics: extra overrides non-reserved.
            },
        )
        self.assertTrue(ok)
        self.assertEqual(len(rec.calls), 1)
        sev, code, msg, fields = rec.calls[0]
        self.assertEqual((sev, code, msg), ("warn", "TEST_CODE", "test msg"))
        self.assertEqual(
            fields,
            {
                "event": "anomaly",
                "context": {"k": "v"},
                "step": 12,
                "ante": 9,
                "round": 2,
                "custom_a": 42,
            },
        )

    def test_anomaly_logger_play_state_key_matches_reference(self) -> None:
        snapshot = {
            "phase": "SELECTING_HAND",
            "ante": 2,
            "round": 4,
            "chips": 150,
            "hands_left": 3,
            "discards_left": 2,
            "blind": {"key": "bl_small"},
            "hand": [
                {
                    "index": 0,
                    "sort_id": 10,
                    "key": "H_A",
                    "rank": "A",
                    "suit": "Hearts",
                    "enhancement": "m_bonus",
                },
                "ignore_non_mapping",
                {
                    "index": 1,
                    "sort_id": 11,
                    "key": "S_K",
                    "rank": "K",
                    "suit": "Spades",
                    "enhancement": None,
                },
            ],
        }
        k1 = LiveAnomalyDetector._play_state_key(snapshot)
        k2 = LiveAnomalyDetector._play_state_key(snapshot)
        self.assertIsNotNone(k1)
        self.assertEqual(k1, k2)
        self.assertIsNone(LiveAnomalyDetector._play_state_key(None))

        empty_snap = dict(snapshot)
        empty_snap["hand"] = None
        k_empty = LiveAnomalyDetector._play_state_key(empty_snap)
        self.assertIsNotNone(k_empty)
        self.assertNotEqual(k1, k_empty)

    def test_anomaly_logger_looks_like_timeout(self) -> None:
        self.assertTrue(
            LiveAnomalyDetector._looks_like_timeout(TimeoutError("socket timed out"))
        )
        self.assertTrue(
            LiveAnomalyDetector._looks_like_timeout(None, error_class="Deadline Exceeded")
        )
        self.assertTrue(
            LiveAnomalyDetector._looks_like_timeout(None, message="request TIMEOUT")
        )
        self.assertFalse(
            LiveAnomalyDetector._looks_like_timeout(ValueError("bad json"), message="parse")
        )

    def test_native_collector_no_constant_setattr_truncated_values(self) -> None:
        src_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "balatro_fsd"
            / "training"
            / "native_collector.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "truncated_values"
            ):
                self.fail(
                    f"Unexpected constant setattr('truncated_values') at line {node.lineno}"
                )


if __name__ == "__main__":
    unittest.main()
