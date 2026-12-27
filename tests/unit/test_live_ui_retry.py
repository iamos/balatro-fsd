"""CPU-only tests for transient BalatroBot UI-not-ready retry policy."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    BalatroBotProtocolError,
    BalatroBotRPCError,
    BalatroBotTransportError,
    classify_rpc_error,
    classify_transient_ui_error,
    is_transient_ui_error,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _MockRPCError,
    _base_gamestate,
    _hand_cards_from_fixture,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_cli_module():
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _ui_buttons_error(message: str | None = None) -> _MockRPCError:
    text = message or (
        "play: src/lua/endpoints/play.lua:64: "
        "attempt to index field 'buttons' (a nil value)"
    )
    return _MockRPCError(-32000, text, "INTERNAL_ERROR")


class _FakePolicy:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True

    def decide(self, *_args: Any, **_kwargs: Any) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["PlayHand", [0, 1]],
            proposals=[],
            p_win=0.5,
        )


class TestTransientUIErrorClassification(unittest.TestCase):
    def test_transient_ui_patterns_classified(self) -> None:
        messages = [
            "play: src/lua/endpoints/play.lua:64: attempt to index field 'buttons' (a nil value)",
            "attempt to index a nil value (field 'buttons')",
            "play() play button not found",
            "attempt to index field 'UIRoot' (a nil value)",
            "attempt to call a nil value (field 'play_cards_from_highlighted')",
        ]
        for message in messages:
            exc = BalatroBotRPCError(
                -32000, message, {"name": "INTERNAL_ERROR"}
            )
            self.assertEqual(classify_transient_ui_error(exc), "ui_not_ready", message)
            self.assertTrue(is_transient_ui_error(exc), message)
            self.assertEqual(classify_rpc_error(exc), "ui_not_ready", message)

    def test_permanent_illegal_and_protocol_errors_not_transient(self) -> None:
        cases = [
            BalatroBotRPCError(
                -32002,
                "Method 'play' requires one of these states: SELECTING_HAND",
                {"name": "INVALID_STATE"},
            ),
            BalatroBotRPCError(
                -32003, "Action not allowed", {"name": "NOT_ALLOWED"}
            ),
            BalatroBotRPCError(
                -32001,
                "attempt to index field 'buttons' (a nil value)",
                {"name": "BAD_REQUEST"},
            ),
            BalatroBotRPCError(
                -32000, "Invalid card index: 9", {"name": "INTERNAL_ERROR"}
            ),
            BalatroBotRPCError(-32601, "Unknown method: play", {}),
            BalatroBotRPCError(-32000, "server internal boom", {"name": "INTERNAL_ERROR"}),
            BalatroBotTransportError("timeout"),
            BalatroBotProtocolError("malformed envelope"),
        ]
        for exc in cases:
            self.assertIsNone(classify_transient_ui_error(exc), repr(exc))
            self.assertFalse(is_transient_ui_error(exc), repr(exc))
            self.assertNotEqual(classify_rpc_error(exc), "ui_not_ready", repr(exc))
        self.assertEqual(classify_rpc_error(cases[0]), "permanent_illegal_action")
        self.assertEqual(classify_rpc_error(cases[2]), "permanent_protocol")
        self.assertEqual(classify_rpc_error(cases[6]), "transport")
        self.assertEqual(classify_rpc_error(cases[7]), "protocol")


class TestLiveUIRetryAgent(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        extra_args: list[str] | None = None,
    ) -> tuple[int, list[str], list[dict[str, Any]], list[float], str, str, str, Path]:
        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log_path = Path(tmp.name) / "ui_retry.jsonl"
        stdout = io.StringIO()
        stderr = io.StringIO()
        sleeps: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(float(seconds))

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
            "1",
            "--log-jsonl",
            str(log_path),
        ]
        if extra_args:
            argv.extend(extra_args)
        with (
            mock.patch("balatro_fsd.strategy.rl_policy.TokenTransformerPolicy", _FakePolicy),
            mock.patch.object(cli.time, "sleep", side_effect=fake_sleep),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = cli.run_agent(argv)
        records = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        methods = [str(req["method"]) for req in server.requests]
        return (
            code,
            methods,
            records,
            sleeps,
            stdout.getvalue() + stderr.getvalue(),
            stdout.getvalue(),
            stderr.getvalue(),
            log_path,
        )

    def _gamestate(self) -> dict[str, Any]:
        return _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            jokers=[],
        )

    def test_same_top_priority_action_retried_with_200ms_wait_and_telemetry(self) -> None:
        gs = self._gamestate()
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "play":
                play_calls.append(dict(params))
                if len(play_calls) <= 2:
                    raise _ui_buttons_error()
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        code, methods, records, sleeps, combined, _out, _err, _lp = self._run_agent(handler)
        self.assertEqual(code, 0, combined)
        self.assertEqual(methods, ["health", "gamestate", "play", "play", "play"])
        self.assertEqual(play_calls, [{"cards": [0, 1]}] * 3)
        self.assertEqual(sleeps, [0.2, 0.2])
        self.assertIn("[UI_RETRY]", combined)
        self.assertIn("attempt=1/3", combined)
        self.assertIn("error_class=ui_not_ready", combined)
        self.assertIn("wait_ms=200.0", combined)
        self.assertIn("outcome=succeeded", combined)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIsNone(record["error"])
        self.assertFalse(record["fallback"])
        ui_retry = record["ui_retry"]
        self.assertEqual(ui_retry["retried_action"], ["PlayHand", [0, 1]])
        self.assertEqual(ui_retry["attempts"], 3)
        self.assertEqual(ui_retry["retries"], 2)
        self.assertEqual(ui_retry["max_retries"], 2)
        self.assertEqual(ui_retry["error_class"], "ui_not_ready")
        self.assertEqual(ui_retry["wait_ms"], 200.0)
        self.assertEqual(ui_retry["eventual_outcome"], "succeeded_after_retry")
        self.assertEqual(
            [ev["outcome"] for ev in ui_retry["events"]],
            ["retry", "retry", "succeeded"],
        )
        self.assertTrue(
            all(ev["error_class"] == "ui_not_ready" for ev in ui_retry["events"])
        )
        self.assertEqual(record["ui_retry_attempts"], 3)
        self.assertEqual(record["ui_retry_error_class"], "ui_not_ready")
        self.assertEqual(record["ui_retry_wait_ms"], 200.0)
        self.assertEqual(record["ui_retry_action"], ["PlayHand", [0, 1]])
        self.assertEqual(record["ui_retry_outcome"], "succeeded_after_retry")

    def test_bounded_retries_exhaust_before_fallback_and_no_hot_loop(self) -> None:
        gs = self._gamestate()
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "play":
                play_calls.append(dict(params))
                if params.get("cards") == [0, 1]:
                    raise _ui_buttons_error()
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        code, methods, records, sleeps, combined, _out, _err, _lp = self._run_agent(handler)
        self.assertEqual(code, 0, combined)
        self.assertEqual(
            methods,
            ["health", "gamestate", "play", "play", "play", "play"],
        )
        self.assertEqual(
            play_calls,
            [
                {"cards": [0, 1]},
                {"cards": [0, 1]},
                {"cards": [0, 1]},
                {"cards": [0]},
            ],
        )
        # Exactly two 200ms UI retries, then existing bounded refusal backoff
        # (0.02s) before deterministic fallback; no immediate hot-loop.
        self.assertEqual(sleeps[:2], [0.2, 0.2])
        self.assertEqual(len(sleeps), 3)
        self.assertAlmostEqual(sleeps[2], 0.02)
        self.assertEqual(len(records), 2)
        first, second = records
        self.assertEqual(first["action"], ["PlayHand", [0, 1]])
        self.assertFalse(first["fallback"])
        self.assertIsNotNone(first["error"])
        self.assertEqual(first["ui_retry"]["attempts"], 3)
        self.assertEqual(first["ui_retry"]["retries"], 2)
        self.assertEqual(first["ui_retry"]["eventual_outcome"], "exhausted")
        self.assertEqual(
            [ev["outcome"] for ev in first["ui_retry"]["events"]],
            ["retry", "retry", "exhausted"],
        )
        self.assertEqual(second["action"], ["PlayHand", [0]])
        self.assertTrue(second["fallback"])
        self.assertIsNone(second["error"])
        self.assertEqual(second["ui_retry"]["eventual_outcome"], "fallback")
        self.assertEqual(second["ui_retry"]["retried_action"], ["PlayHand", [0, 1]])
        self.assertEqual(second["ui_retry"]["fallback_action"], ["PlayHand", [0]])
        self.assertEqual(second["ui_retry"]["retries"], 2)
        self.assertEqual(second["ui_retry_outcome"], "fallback")

    def test_permanent_illegal_error_not_retried_as_ui_transient(self) -> None:
        gs = self._gamestate()
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "play":
                play_calls.append(dict(params))
                if params.get("cards") == [0, 1]:
                    raise _MockRPCError(-32002, "Action not allowed", "INVALID_STATE")
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        code, methods, records, sleeps, combined, _out, _err, _lp = self._run_agent(handler)
        self.assertEqual(code, 0, combined)
        self.assertEqual(methods, ["health", "gamestate", "play", "play"])
        self.assertEqual(play_calls, [{"cards": [0, 1]}, {"cards": [0]}])
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 0.02)
        self.assertNotIn("[UI_RETRY]", combined)
        self.assertIsNone(records[0]["ui_retry"])
        self.assertEqual(records[0]["ui_retry_attempts"], 0)
        self.assertTrue(records[1]["fallback"])

    def test_bad_request_with_ui_text_not_retried(self) -> None:
        gs = self._gamestate()
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "play":
                play_calls.append(dict(params))
                if params.get("cards") == [0, 1]:
                    raise _MockRPCError(
                        -32001,
                        "attempt to index field 'buttons' (a nil value)",
                        "BAD_REQUEST",
                    )
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        code, methods, records, sleeps, combined, _out, _err, _lp = self._run_agent(handler)
        self.assertEqual(code, 0, combined)
        self.assertEqual(methods, ["health", "gamestate", "play", "play"])
        self.assertEqual(play_calls, [{"cards": [0, 1]}, {"cards": [0]}])
        self.assertEqual(sleeps, [0.02])
        self.assertNotIn("[UI_RETRY]", combined)
        self.assertIsNone(records[0]["ui_retry"])

    def test_retry_wait_and_max_retries_are_configurable(self) -> None:
        gs = self._gamestate()
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "play":
                play_calls.append(dict(params))
                if params.get("cards") == [0, 1]:
                    raise _ui_buttons_error()
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        code, _methods, records, sleeps, combined, _out, _err, _lp = self._run_agent(
            handler,
            ["--ui-retry-wait-ms", "50", "--ui-retry-max-retries", "1"],
        )
        self.assertEqual(code, 0, combined)
        self.assertEqual(
            play_calls,
            [{"cards": [0, 1]}, {"cards": [0, 1]}, {"cards": [0]}],
        )
        self.assertEqual(sleeps[:1], [0.05])
        self.assertEqual(records[0]["ui_retry"]["attempts"], 2)
        self.assertEqual(records[0]["ui_retry"]["retries"], 1)
        self.assertEqual(records[0]["ui_retry"]["wait_ms"], 50.0)
