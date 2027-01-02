"""Pure-stdlib unit tests for S3 TcpActionDispatcher, live_runner, and Lua skeleton.

Covers:
  - Round-trip of all 16 required dispatcher actions over 127.0.0.1:0 TCP
  - Partial/chunked NDJSON reads and action_ack -> action_result sequencing
  - Malformed JSON line handling and oversized line rejection
  - Timeout, abrupt disconnect, and automatic reconnect recovery
  - Idempotency key deduplication on retry (same seq & idempotency_key reused)
  - Strict pre-network validation (illegal actions, RerollBoss, bad param shapes)
  - state_epoch and expected_state_fingerprint refusal handling (no blind retry)
  - Protocol mismatch (seq / idempotency_key) rejection
  - companion_stream constants & bridge.__init__ lazy exports (torch/numpy free)
  - live_runner.py backend factory, dispatch helper, turn runner, and metrics
  - run_balatrobot_agent.py build_parser() CLI flag compatibility
  - Static Lua check (block/bracket/quote balance, no SMODS., 16 handlers)
  - BalatroFSD_ActionDispatcher.json & lovely.toml parse validation
"""

from __future__ import annotations

import ast
import json
import re
import socket
import subprocess
import sys
import threading
import time
import tomllib
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge import companion_stream
from balatro_fsd.bridge.action_dispatcher import (
    DEFAULT_ACTION_DISPATCHER_HOST,
    DEFAULT_ACTION_DISPATCHER_PORT,
    REQUIRED_DISPATCHER_ACTIONS,
    ActionProtocolError,
    ActionRefusalError,
    ActionTransportError,
    ActionValidationError,
    TcpActionDispatcher,
    build_action_ack_envelope,
    build_action_command_envelope,
    build_action_refusal_envelope,
    build_action_result_envelope,
    decode_action_envelope,
    encode_action_envelope,
)
from balatro_fsd.bridge.live_runner import (
    BACKEND_BALATROBOT,
    BACKEND_LUA,
    ActionBackend,
    BackendConfig,
    BalatroBotBackend,
    LiveDispatchMetrics,
    create_action_backend,
    dispatch_action_command,
    run_dispatch_turn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LUA_DISPATCHER_PATH = (
    REPO_ROOT / "mods" / "BalatroFSD_ActionDispatcher" / "BalatroFSD_ActionDispatcher.lua"
)
MOD_JSON_PATH = (
    REPO_ROOT / "mods" / "BalatroFSD_ActionDispatcher" / "BalatroFSD_ActionDispatcher.json"
)
LOVELY_TOML_PATH = REPO_ROOT / "mods" / "BalatroFSD_ActionDispatcher" / "lovely.toml"
AGENT_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_balatrobot_agent.py"

EXPECTED_16_ACTIONS: tuple[str, ...] = (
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


class _LoopbackMockServer:
    """Minimal threaded NDJSON TCP server bound to 127.0.0.1:0."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], socket.socket, int], None],
    ) -> None:
        self._handler = handler
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.1)
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self.received: list[dict[str, Any]] = []
        self.connections = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> _LoopbackMockServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def __enter__(self) -> _LoopbackMockServer:
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._lock:
                self.connections += 1
                conn_id = self.connections
            t = threading.Thread(target=self._handle_conn, args=(conn, conn_id), daemon=True)
            t.start()

    def _handle_conn(self, conn: socket.socket, conn_id: int) -> None:
        conn.settimeout(0.5)
        buf = bytearray()
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf.extend(data)
                while True:
                    nl = buf.find(b"\n")
                    if nl == -1:
                        break
                    line = bytes(buf[:nl])
                    del buf[: nl + 1]
                    if not line.strip():
                        continue
                    env = json.loads(line.decode("utf-8"))
                    with self._lock:
                        self.received.append(env)
                    self._handler(env, conn, conn_id)
        finally:
            try:
                conn.close()
            except OSError:
                pass


def _strip_lua_strings_and_comments(source: str) -> str:
    """Replace Lua comments and quoted strings with spaces for structural balancing."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        # Long comment --[[ ... ]] or line comment -- ...
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            if i + 3 < n and source[i + 2 : i + 4] == "[[":
                end = source.find("]]", i + 4)
                if end == -1:
                    raise AssertionError("Unterminated Lua block comment")
                out.append("\n" * source[i : end + 2].count("\n"))
                i = end + 2
            else:
                end = source.find("\n", i)
                if end == -1:
                    break
                out.append("\n")
                i = end + 1
            continue
        # Long string [[ ... ]]
        if ch == "[" and i + 1 < n and source[i + 1] == "[":
            end = source.find("]]", i + 2)
            if end == -1:
                raise AssertionError("Unterminated Lua long string")
            out.append("\n" * source[i : end + 2].count("\n"))
            i = end + 2
            continue
        # Short string "..." or '...'
        if ch in ('"', "'"):
            quote = ch
            i += 1
            closed = False
            while i < n:
                c = source[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    closed = True
                    break
                if c == "\n":
                    raise AssertionError(f"Unterminated Lua string literal ({quote})")
                i += 1
            if not closed:
                raise AssertionError(f"Unterminated Lua string literal ({quote}) at EOF")
            out.append(" ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _check_lua_balance(source: str) -> None:
    """Static Lua delimiter and block-keyword balance check (no luac required)."""
    cleaned = _strip_lua_strings_and_comments(source)

    # 1. Bracket/paren/brace balance
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[tuple[str, int]] = []
    line_no = 1
    for ch in cleaned:
        if ch == "\n":
            line_no += 1
        elif ch in "([{":
            stack.append((ch, line_no))
        elif ch in ")]}":
            if not stack or stack[-1][0] != pairs[ch]:
                raise AssertionError(f"Unmatched Lua delimiter {ch!r} at line {line_no}")
            stack.pop()
    if stack:
        raise AssertionError(f"Unclosed Lua delimiters: {stack}")

    # 2. Block keyword balance (Lua rule: `for ... do` and `while ... do` open ONE block).
    tokens = re.findall(r"\b(?:function|if|for|while|repeat|do|end|until)\b", cleaned)
    block_stack: list[str] = []
    skip_next_do = False
    for tok in tokens:
        if tok in ("for", "while"):
            block_stack.append(tok)
            skip_next_do = True
        elif tok == "do":
            if skip_next_do:
                skip_next_do = False
            else:
                block_stack.append("do")
        elif tok in ("function", "if", "repeat"):
            block_stack.append(tok)
        elif tok == "until":
            if not block_stack or block_stack[-1] != "repeat":
                raise AssertionError(f"Unmatched Lua 'until' with stack={block_stack}")
            block_stack.pop()
        elif tok == "end":
            if not block_stack or block_stack[-1] == "repeat":
                raise AssertionError(f"Unmatched Lua 'end' with stack={block_stack}")
            block_stack.pop()
    if block_stack:
        raise AssertionError(f"Unclosed Lua blocks: {block_stack}")


class TestActionDispatcherProtocol(unittest.TestCase):
    """Protocol constants, validation, and envelope codecs."""

    def test_required_actions_exact_16(self) -> None:
        self.assertEqual(REQUIRED_DISPATCHER_ACTIONS, EXPECTED_16_ACTIONS)
        self.assertEqual(len(set(REQUIRED_DISPATCHER_ACTIONS)), 16)

    def test_companion_stream_constants_and_existing_untouched(self) -> None:
        self.assertEqual(companion_stream.MSG_ACTION_COMMAND, "action_command")
        self.assertEqual(companion_stream.MSG_ACTION_ACK, "action_ack")
        self.assertEqual(companion_stream.MSG_ACTION_REFUSAL, "action_refusal")
        self.assertEqual(companion_stream.MSG_ACTION_RESULT, "action_result")
        self.assertEqual(
            companion_stream.ACTION_DISPATCHER_MESSAGE_TYPES,
            frozenset({"action_command", "action_ack", "action_refusal", "action_result"}),
        )
        # Existing duplex message sets remain intact.
        self.assertEqual(
            companion_stream.INBOUND_MESSAGE_TYPES,
            frozenset({"player_view", "hud_control"}),
        )
        self.assertEqual(
            companion_stream.OUTBOUND_MESSAGE_TYPES,
            frozenset({"hud_state", "confirm_ack", "update_status"}),
        )

    def test_bridge_lazy_exports_no_torch_numpy(self) -> None:
        code = (
            "import sys, balatro_fsd.bridge as bridge; "
            "assert bridge.TcpActionDispatcher is not None; "
            f"assert bridge.REQUIRED_DISPATCHER_ACTIONS == {EXPECTED_16_ACTIONS!r}; "
            "assert bridge.create_action_backend is not None; "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "assert 'balatro_fsd.bridge.balatrobot_adapter' not in sys.modules, "
            "'balatrobot_adapter leaked'"
        )
        env = {"PYTHONPATH": str(REPO_ROOT / "src")}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout} stderr={proc.stderr}")

    def test_validation_rejects_illegal_and_bad_params_before_network(self) -> None:
        invalid_cases: list[tuple[str, Any]] = [
            ("", {}),
            ("RerollBoss", {}),
            ("reroll_boss", {}),
            ("unknown_rpc", {}),
            ("health", {"extra": 1}),
            ("gamestate", "not-a-dict"),
            ("start", {"deck": "RED"}),
            ("start", {"deck": "", "stake": "WHITE"}),
            ("start", {"deck": "RED", "stake": "WHITE", "seed": 123}),
            ("play", {}),
            ("play", {"cards": [-1]}),
            ("play", {"cards": [True]}),
            ("discard", {"cards": "0,1"}),
            ("buy", {}),
            ("buy", {"card": 0, "pack": 1}),
            ("buy", {"card": -2}),
            ("sell", {}),
            ("sell", {"joker": 0, "consumable": 0}),
            ("use", {}),
            ("use", {"consumable": 0, "cards": [1.5]}),
            ("pack", {}),
            ("pack", {"skip": True, "card": 0}),
            ("pack", {"skip": "yes"}),
            ("rearrange", {}),
            ("rearrange", {"hand": [0], "jokers": [0]}),
            ("rearrange", {"deck": [0]}),
        ]
        # Bind nothing — validate must fail before any socket connect is attempted.
        with TcpActionDispatcher(port=1, timeout_s=0.1, max_retries=0) as disp:
            for action, params in invalid_cases:
                with self.subTest(action=action, params=params):
                    with self.assertRaises(ActionValidationError):
                        disp.call(action, params)
            self.assertEqual(disp.stats["commands_sent"], 0)
            self.assertFalse(disp.is_connected)

    def test_envelope_roundtrip_and_strict_json(self) -> None:
        cmd = build_action_command_envelope(
            "buy",
            {"card": 2},
            seq=7,
            idempotency_key="k-7",
            state_epoch=42,
            expected_state_fingerprint="fp-abc",
            timeout_s=5.0,
        )
        wire = encode_action_envelope(cmd)
        self.assertTrue(wire.endswith(b"\n"))
        self.assertEqual(decode_action_envelope(wire), cmd)

        with self.assertRaises(ActionProtocolError):
            decode_action_envelope(b'{"type":"action_result","val":NaN}\n')
        with self.assertRaises(ActionProtocolError):
            decode_action_envelope(b'{"type":"unknown","seq":1}\n')
        with self.assertRaises(ActionProtocolError):
            decode_action_envelope(
                b'{"type":"action_result","x":"' + b"a" * 100 + b'"}\n', max_line_bytes=64
            )

    def test_non_loopback_host_rejected_by_default(self) -> None:
        with self.assertRaises(ValueError):
            TcpActionDispatcher(host="192.168.1.50", port=47831)
        # Explicit opt-in allowed
        disp = TcpActionDispatcher(host="192.168.1.50", port=47831, allow_non_loopback=True)
        disp.close()


class TestTcpActionDispatcherLoopback(unittest.TestCase):
    """End-to-end tests against a 127.0.0.1:0 loopback mock TCP server."""

    def test_roundtrip_all_16_actions(self) -> None:
        def handler(env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            ack = build_action_ack_envelope(
                seq=env["seq"],
                idempotency_key=env["idempotency_key"],
                action=env["action"],
                state_epoch=env.get("state_epoch"),
            )
            res = build_action_result_envelope(
                seq=env["seq"],
                idempotency_key=env["idempotency_key"],
                action=env["action"],
                result={
                    "status": "ok" if env["action"] == "health" else "executed",
                    "action": env["action"],
                    "echo_params": env["params"],
                },
                state_epoch=env.get("state_epoch"),
            )
            conn.sendall(encode_action_envelope(ack) + encode_action_envelope(res))

        calls: list[tuple[str, dict[str, Any]]] = [
            ("health", {}),
            ("gamestate", {}),
            ("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"}),
            ("menu", {}),
            ("select", {}),
            ("skip", {}),
            ("play", {"cards": [0, 2, 4]}),
            ("discard", {"cards": [1, 3]}),
            ("cash_out", {}),
            ("buy", {"card": 0}),
            ("reroll", {}),
            ("next_round", {}),
            ("sell", {"joker": 1}),
            ("use", {"consumable": 0, "cards": [0]}),
            ("pack", {"card": 1, "targets": [0]}),
            ("rearrange", {"jokers": [1, 0]}),
        ]
        self.assertEqual(tuple(a for a, _ in calls), EXPECTED_16_ACTIONS)

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=2.0) as disp:
                disp.set_state_guard(state_epoch=5, expected_state_fingerprint="fp-5")
                disp.check_health()
                for action, params in calls:
                    out = disp.call(action, params)
                    self.assertEqual(out["action"], action)
                    self.assertEqual(out["echo_params"], params)
                # Pack skip convenience call
                pack_skip = disp.pack(skip=True)
                self.assertEqual(pack_skip["echo_params"], {"skip": True})
                self.assertEqual(disp.stats["acks_received"], 18)
                self.assertEqual(disp.stats["results_received"], 18)
                self.assertEqual(srv.connections, 1)

    def test_partial_chunked_ndjson_reads(self) -> None:
        def handler(env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            ack = encode_action_envelope(
                build_action_ack_envelope(
                    seq=env["seq"], idempotency_key=env["idempotency_key"], action=env["action"]
                )
            )
            res = encode_action_envelope(
                build_action_result_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=env["action"],
                    result={"chunked": True},
                )
            )
            combined = ack + res
            for idx in range(0, len(combined), 7):
                conn.sendall(combined[idx : idx + 7])
                time.sleep(0.002)

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=2.0) as disp:
                out = disp.select()
                self.assertEqual(out, {"chunked": True})
                self.assertEqual(disp.stats["acks_received"], 1)

    def test_malformed_json_response_raises_protocol_error(self) -> None:
        def handler(_env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            conn.sendall(b"{not-valid-json\n")

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=1.0, max_retries=0) as disp:
                with self.assertRaises(ActionProtocolError):
                    disp.health()
                self.assertEqual(disp.stats["protocol_errors"], 1)
                self.assertFalse(disp.is_connected)

    def test_mismatched_seq_raises_protocol_error(self) -> None:
        def handler(env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            bad = build_action_result_envelope(
                seq=env["seq"] + 99,
                idempotency_key=env["idempotency_key"],
                action=env["action"],
                result={"ok": True},
            )
            conn.sendall(encode_action_envelope(bad))

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=1.0, max_retries=0) as disp:
                with self.assertRaises(ActionProtocolError):
                    disp.skip()

    def test_disconnect_timeout_reconnect_and_idempotency_dedup(self) -> None:
        cache: dict[str, dict[str, Any]] = {}
        seen_keys: list[tuple[int, str]] = []
        executed_count = 0

        def handler(env: dict[str, Any], conn: socket.socket, conn_id: int) -> None:
            nonlocal executed_count
            key = env["idempotency_key"]
            seen_keys.append((conn_id, key))
            if key not in cache:
                executed_count += 1
                cache[key] = {"executed_count": executed_count}
            # First connection drops before sending response (simulating abrupt crash/timeout).
            if conn_id == 1:
                conn.close()
                return
            is_replay = seen_keys.count((1, key)) > 0
            res = build_action_result_envelope(
                seq=env["seq"],
                idempotency_key=key,
                action=env["action"],
                result=cache[key],
                replayed=is_replay,
            )
            conn.sendall(encode_action_envelope(res))

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(
                port=srv.port,
                timeout_s=1.0,
                max_retries=2,
                reconnect_backoff_s=0.01,
            ) as disp:
                out = disp.play([0, 1])
                self.assertEqual(out["executed_count"], 1)
                self.assertTrue(out.get("_replayed"))
                self.assertEqual(len(srv.received), 2)
                # Exact same seq and idempotency_key reused across retry.
                self.assertEqual(srv.received[0]["seq"], srv.received[1]["seq"])
                self.assertEqual(
                    srv.received[0]["idempotency_key"],
                    srv.received[1]["idempotency_key"],
                )
                self.assertEqual(disp.stats["retries"], 1)
                self.assertEqual(disp.stats["reconnects"], 1)

    def test_timeout_exhaustion_raises_transport_error(self) -> None:
        def handler(_env: dict[str, Any], _conn: socket.socket, _cid: int) -> None:
            time.sleep(0.4)

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(
                port=srv.port,
                timeout_s=0.08,
                max_retries=1,
                reconnect_backoff_s=0.01,
            ) as disp:
                with self.assertRaises(ActionTransportError):
                    disp.reroll()
                # One total deadline across retries: no retry once the
                # timeout budget is exhausted.
                self.assertEqual(disp.stats["retries"], 0)
                self.assertEqual(disp.stats["commands_sent"], 1)
                self.assertGreaterEqual(disp.stats["transport_errors"], 1)

    def test_state_epoch_and_fingerprint_refusal_no_retry(self) -> None:
        def handler(env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            if env.get("state_epoch") != 10:
                refusal = build_action_refusal_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=env["action"],
                    code="state_epoch_mismatch",
                    reason="stale epoch",
                    state_epoch=10,
                )
            elif env.get("expected_state_fingerprint") != "fp-live":
                refusal = build_action_refusal_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=env["action"],
                    code="fingerprint_mismatch",
                    reason="stale fingerprint",
                    state_epoch=10,
                )
            else:
                refusal = build_action_result_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=env["action"],
                    result={"ok": True},
                    state_epoch=10,
                )
            conn.sendall(encode_action_envelope(refusal))

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=1.0, max_retries=2) as disp:
                with self.assertRaises(ActionRefusalError) as ctx_epoch:
                    disp.call("select", {}, state_epoch=9, expected_state_fingerprint="fp-live")
                self.assertEqual(ctx_epoch.exception.code, "state_epoch_mismatch")

                with self.assertRaises(ActionRefusalError) as ctx_fp:
                    disp.call("select", {}, state_epoch=10, expected_state_fingerprint="fp-old")
                self.assertEqual(ctx_fp.exception.code, "fingerprint_mismatch")

                # Refusals must NOT trigger transport retries.
                self.assertEqual(disp.stats["retries"], 0)
                self.assertEqual(disp.stats["refusals_received"], 2)
                self.assertEqual(len(srv.received), 2)

                out = disp.call("select", {}, state_epoch=10, expected_state_fingerprint="fp-live")
                self.assertEqual(out, {"ok": True})


class TestLiveRunnerAndAgentParser(unittest.TestCase):
    """Tests for live_runner backend boundary and run_balatrobot_agent CLI."""

    def test_create_action_backend_lua_and_balatrobot(self) -> None:
        lua_backend = create_action_backend(
            BACKEND_LUA,
            dispatcher_host="127.0.0.1",
            dispatcher_port=47839,
            timeout_s=5.0,
        )
        try:
            self.assertIsInstance(lua_backend, TcpActionDispatcher)
            self.assertIsInstance(lua_backend, ActionBackend)
        finally:
            lua_backend.close()

        fake_client = mock.MagicMock()
        fake_client.timeout = 12.0
        fake_client.health.return_value = {"status": "ok"}
        fake_client.call.return_value = {"done": True}

        fake_adapter_mod = mock.MagicMock()
        fake_adapter_mod.BalatroBotRPCClient.return_value = fake_client
        with mock.patch(
            "balatro_fsd.bridge.live_runner.importlib.import_module", return_value=fake_adapter_mod
        ):
            bb_backend = create_action_backend(
                BACKEND_BALATROBOT,
                url="http://127.0.0.1:12346",
                timeout_s=12.0,
            )
        self.assertIsInstance(bb_backend, BalatroBotBackend)
        self.assertIsInstance(bb_backend, ActionBackend)
        self.assertEqual(bb_backend.timeout, 12.0)

        metrics = LiveDispatchMetrics()
        res = run_dispatch_turn(bb_backend, [("select", {}), ("skip", {})], metrics=metrics)
        self.assertEqual(res, [{"done": True}, {"done": True}])
        self.assertEqual(metrics.dispatched, 2)
        self.assertEqual(metrics.succeeded, 2)
        self.assertEqual(metrics.refused, 0)

        cfg = BackendConfig(backend_kind=BACKEND_LUA)
        self.assertEqual(cfg.dispatcher_host, DEFAULT_ACTION_DISPATCHER_HOST)
        self.assertEqual(cfg.dispatcher_port, DEFAULT_ACTION_DISPATCHER_PORT)

        with self.assertRaises(ValueError):
            create_action_backend("invalid_backend")

    def test_dispatch_action_command_forwards_lua_guard_kwargs(self) -> None:
        def handler(env: dict[str, Any], conn: socket.socket, _cid: int) -> None:
            res = build_action_result_envelope(
                seq=env["seq"],
                idempotency_key=env["idempotency_key"],
                action=env["action"],
                result={
                    "epoch": env.get("state_epoch"),
                    "fp": env.get("expected_state_fingerprint"),
                },
            )
            conn.sendall(encode_action_envelope(res))

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(port=srv.port, timeout_s=1.0) as disp:
                metrics = LiveDispatchMetrics()
                out = dispatch_action_command(
                    disp,
                    "cash_out",
                    {},
                    state_epoch=3,
                    expected_state_fingerprint="fp-3",
                    metrics=metrics,
                )
                self.assertEqual(out, {"epoch": 3, "fp": "fp-3"})
                self.assertEqual(metrics.succeeded, 1)

    def test_run_balatrobot_agent_parser_flags(self) -> None:
        # Static AST verification first (always safe without importing torch/deps).
        tree = ast.parse(
            AGENT_SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(AGENT_SCRIPT_PATH)
        )
        source = AGENT_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn("--action-backend", source)
        self.assertIn("--action-dispatcher-host", source)
        self.assertIn("--action-dispatcher-port", source)
        func_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("build_parser", func_names)

        # Runtime import of build_parser (script does not import torch at top level).
        scripts_dir = str(AGENT_SCRIPT_PATH.parent)
        added = False
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
            added = True
        try:
            import run_balatrobot_agent as agent_mod

            parser = agent_mod.build_parser()
            default_args = parser.parse_args(["--checkpoint", "dummy.pt"])
            self.assertEqual(default_args.action_backend, "balatrobot")
            self.assertEqual(default_args.action_dispatcher_host, DEFAULT_ACTION_DISPATCHER_HOST)
            self.assertEqual(default_args.action_dispatcher_port, DEFAULT_ACTION_DISPATCHER_PORT)

            lua_args = parser.parse_args(
                [
                    "--checkpoint",
                    "dummy.pt",
                    "--action-backend",
                    "lua",
                    "--action-dispatcher-host",
                    "localhost",
                    "--action-dispatcher-port",
                    "47900",
                ]
            )
            self.assertEqual(lua_args.action_backend, "lua")
            self.assertEqual(lua_args.action_dispatcher_host, "localhost")
            self.assertEqual(lua_args.action_dispatcher_port, 47900)
        finally:
            if added and scripts_dir in sys.path:
                sys.path.remove(scripts_dir)


class TestLuaDispatcherStaticAndManifests(unittest.TestCase):
    """Static verification of Lua skeleton and mod manifests (no luac/lupa needed)."""

    def test_lua_syntax_balance_and_16_handlers(self) -> None:
        self.assertTrue(LUA_DISPATCHER_PATH.is_file())
        lua_src = LUA_DISPATCHER_PATH.read_text(encoding="utf-8")
        _check_lua_balance(lua_src)

        code_only = "\n".join(line.split("--", 1)[0] for line in lua_src.splitlines())
        self.assertNotIn("SMODS.", code_only)
        self.assertIn("_G._BALATRO_FSD_ACTION_DISPATCHER_LOADED", code_only)
        self.assertIn("_G.BALATRO_FSD_BUS", code_only)
        self.assertIn("RerollBoss", code_only)

        missing = [
            action
            for action in EXPECTED_16_ACTIONS
            if re.search(
                rf'(?:["\']{re.escape(action)}["\']|\b{re.escape(action)}\b)\s*(?:=|\]\s*=|:)',
                code_only,
            )
            is None
        ]
        self.assertEqual(missing, [])

    def test_manifests_parse_cleanly(self) -> None:
        mod_meta = json.loads(MOD_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(mod_meta["id"], "balatro_fsd_action_dispatcher")
        self.assertEqual(mod_meta["main_file"], "BalatroFSD_ActionDispatcher.lua")
        self.assertEqual(mod_meta["dependencies"], [])

        lovely_cfg = tomllib.loads(LOVELY_TOML_PATH.read_text(encoding="utf-8"))
        self.assertEqual(lovely_cfg["manifest"]["version"], "1.0.0")
        self.assertEqual(len(lovely_cfg["patches"]), 2)
        self.assertEqual(
            lovely_cfg["patches"][0]["module"]["source"],
            "BalatroFSD_ActionDispatcher.lua",
        )


if __name__ == "__main__":
    unittest.main()
