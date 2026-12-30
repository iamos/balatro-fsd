"""Regression tests for LIVE-1 HUD DISCONNECTED root causes and P1 races."""

from __future__ import annotations

import ast
import json
import sys
import threading
import time
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    MSG_HUD_STATE,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
    encode_duplex_envelope,
)

ROOT = Path(__file__).resolve().parents[2]
AGENT_PATH = ROOT / "scripts" / "run_balatrobot_agent.py"
EXPORTER_LUA = ROOT / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"

try:
    import lupa  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional in lightweight venv
    lupa = None


def _extract_agent_fn(name: str) -> ast.FunctionDef:
    tree = ast.parse(AGENT_PATH.read_text(encoding="utf-8"), filename=str(AGENT_PATH))
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


class TestLive1PythonTransportAndRaces(unittest.TestCase):
    def test_outbound_buffered_bytes_reports_unsent_data(self) -> None:
        rx = PlayerViewStreamReceiver(CompanionStreamConfig(port=0))
        self.assertEqual(rx.outbound_buffered_bytes, 0)

        class _FakeSock:
            def send(self, _data: bytes) -> int:
                raise BlockingIOError("would block")

            def close(self) -> None:
                pass

        fake = _FakeSock()
        with rx._lock:
            rx._clients[fake] = bytearray()  # type: ignore[index]
            rx._client_send_bufs[fake] = bytearray()  # type: ignore[index]

        seq = rx.send_hud_state({"status": "RUNNING", "step": 42})
        self.assertIsNotNone(seq)
        self.assertGreater(rx.outbound_buffered_bytes, 0)

        with rx._lock:
            rx._clients.pop(fake, None)  # type: ignore[arg-type]
            rx._client_send_bufs.pop(fake, None)  # type: ignore[arg-type]
        self.assertEqual(rx.outbound_buffered_bytes, 0)

    def test_push_hud_state_or_disk_mirrors_when_tcp_backpressured(self) -> None:
        fn_node = _extract_agent_fn("_push_hud_state_or_disk")
        disk_writes: list[tuple[Any, dict[str, Any]]] = []

        class _BackpressuredRx:
            is_connected = True
            outbound_buffered_bytes = 256

            def send_hud_state(self, *_args: Any, **_kwargs: Any) -> int:
                return 7

        class _HealthyRx:
            is_connected = True
            outbound_buffered_bytes = 0

            def send_hud_state(self, *_args: Any, **_kwargs: Any) -> int:
                return 8

        holder: dict[str, Any] = {"rx": _BackpressuredRx()}
        ns: dict[str, Any] = {
            "Mapping": Mapping,
            "Any": Any,
            "time": time,
            "_get_duplex_receiver": lambda: holder["rx"],
            "hud_state_path": "fsd_hud_state.json",
            "write_hud_state": lambda p, d: disk_writes.append((p, dict(d))),
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(AGENT_PATH), "exec"), ns)
        push_fn = ns["_push_hud_state_or_disk"]

        push_fn({"status": "RUNNING", "step": 100})
        self.assertEqual(len(disk_writes), 1)
        self.assertEqual(disk_writes[0][1]["status"], "RUNNING")
        self.assertEqual(disk_writes[0][1]["step"], 100)

        disk_writes.clear()
        holder["rx"] = _HealthyRx()
        push_fn({"status": "RUNNING", "step": 101})
        self.assertEqual(disk_writes, [])

    def test_emit_hud_and_heartbeat_never_clobber_newer_payload(self) -> None:
        emit_src = AGENT_PATH.read_text(encoding="utf-8")
        self.assertIn("hud_push_lock = threading.Lock()", emit_src)

        hb_node = _extract_agent_fn("_hud_heartbeat_loop")
        # Regression check: heartbeat loop must NOT assign hud_latest_payload = dict(payload)
        for stmt in ast.walk(hb_node):
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id == "hud_latest_payload":
                        self.fail(
                            "_hud_heartbeat_loop must not overwrite hud_latest_payload"
                        )

        emit_node = _extract_agent_fn("_emit_hud")
        # Inside `if push_now is not None:`, emit must NOT overwrite hud_latest_payload
        for stmt in ast.walk(emit_node):
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == "push_now"
            ):
                for inner in ast.walk(stmt):
                    if isinstance(inner, ast.Assign):
                        for target in inner.targets:
                            if (
                                isinstance(target, ast.Name)
                                and target.id == "hud_latest_payload"
                            ):
                                self.fail(
                                    "_emit_hud(force=True) must not overwrite "
                                    "hud_latest_payload after unlocked push"
                                )

    def test_bounded_hud_push_is_race_safe_under_concurrent_calls(self) -> None:
        fn_node = _extract_agent_fn("_bounded_hud_push")
        # Wrap inside a closure factory so `nonlocal` bindings work identically.
        factory_src = (
            "def _make(rx, disk_writes, push_started, push_release, active_count):\n"
            "    hud_tcp_stall_until = 0.0\n"
            "    hud_tcp_stall_backoff_s = 1.0\n"
            "    hud_push_lock = threading.Lock()\n"
            "    hud_push_attempt_thread = None\n"
            "    last_hud_stall_log_at = 0.0\n"
            "    HUD_PUSH_IO_TIMEOUT_S = 0.15\n"
            "    HUD_TCP_STALL_BACKOFF_S = 1.0\n"
            "    HUD_TCP_STALL_BACKOFF_MAX_S = 5.0\n"
            "    def _get_duplex_receiver(): return rx\n"
            "    def _write_hud_disk_only(p): disk_writes.append(dict(p))\n"
            "    def _push_hud_state_or_disk(p):\n"
            "        with active_count['lock']:\n"
            "            active_count['cur'] += 1\n"
            "            active_count['max'] = max(active_count['max'], active_count['cur'])\n"
            "        push_started.set()\n"
            "        push_release.wait(timeout=1.0)\n"
            "        with active_count['lock']:\n"
            "            active_count['cur'] -= 1\n"
        )
        factory_tree = ast.parse(factory_src, filename="<factory>")
        factory_fn = factory_tree.body[0]
        assert isinstance(factory_fn, ast.FunctionDef)
        factory_fn.body.append(fn_node)
        factory_fn.body.append(ast.Return(value=ast.Name(id="_bounded_hud_push", ctx=ast.Load())))
        ast.fix_missing_locations(factory_tree)

        ns: dict[str, Any] = {
            "Mapping": Mapping,
            "Any": Any,
            "threading": threading,
            "time": time,
            "sys": sys,
        }
        exec(compile(factory_tree, str(AGENT_PATH), "exec"), ns)

        class _Rx:
            is_connected = True

        disk_writes: list[dict[str, Any]] = []
        push_started = threading.Event()
        push_release = threading.Event()
        active_count: dict[str, Any] = {
            "lock": threading.Lock(),
            "cur": 0,
            "max": 0,
        }
        bounded_push = ns["_make"](_Rx(), disk_writes, push_started, push_release, active_count)

        t1 = threading.Thread(target=bounded_push, args=({"status": "RUNNING", "step": 1},))
        t1.start()
        self.assertTrue(push_started.wait(timeout=1.0))

        # Concurrent callers must fall back to disk without spawning a second helper thread.
        others = [
            threading.Thread(target=bounded_push, args=({"status": "RUNNING", "step": i},))
            for i in range(2, 6)
        ]
        for t in others:
            t.start()
        for t in others:
            t.join(timeout=1.0)

        push_release.set()
        t1.join(timeout=1.0)

        self.assertEqual(active_count["max"], 1)
        self.assertGreaterEqual(len(disk_writes), 4)


@unittest.skipIf(lupa is None, "lupa is not installed in this Python environment")
class TestLive1LuaEndToEndPath(unittest.TestCase):
    def _new_lua_env(self) -> Any:
        assert lupa is not None
        lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        lua.execute(
            """
            MOCK_FILES = {}
            MOCK_NOW = 100.0
            MOCK_WALL = 1700000000
            MOCK_RECV_QUEUE = {}
            MOCK_WRITABLE = true
            MOCK_CONNECT_RESULT = { nil, "timeout" }
            G = { STATE = 1, STATES = { SELECTING_HAND = 1 }, GAME = {} }
            love = {
                timer = { getTime = function() return MOCK_NOW end },
                update = function(dt) end,
                draw = function() end,
                keypressed = function() end,
                mousepressed = function() end,
                mousemoved = function() end,
                mousereleased = function() end,
            }
            os.time = function() return MOCK_WALL end
            io.open = function(path, mode)
                local m = type(mode) == "string" and mode or "r"
                if m:find("r", 1, true) and not m:find("+", 1, true) then
                    local content = MOCK_FILES[path]
                    if content == nil then return nil, "no such file" end
                    return {
                        read = function() return content end,
                        close = function() end,
                    }
                end
                if m:find("w", 1, true) or m:find("a", 1, true) then
                    local buf = m:find("a", 1, true) and (MOCK_FILES[path] or "") or ""
                    return {
                        write = function(_, ...)
                            local args = { ... }
                            for i = 1, #args do
                                buf = buf .. tostring(args[i])
                            end
                            return true
                        end,
                        flush = function()
                            MOCK_FILES[path] = buf
                            return true
                        end,
                        close = function()
                            MOCK_FILES[path] = buf
                            return true
                        end,
                    }
                end
                return nil, "mock io.open blocked mode: " .. m
            end
            package.preload["socket"] = function()
                return {
                    tcp = function()
                        return {
                            settimeout = function() end,
                            connect = function()
                                return MOCK_CONNECT_RESULT[1], MOCK_CONNECT_RESULT[2]
                            end,
                            send = function(_, data) return #data end,
                            receive = function(_, _pat, prefix)
                                if #MOCK_RECV_QUEUE > 0 then
                                    local line = table.remove(MOCK_RECV_QUEUE, 1)
                                    line = line:gsub("\\n$", "")
                                    return (prefix or "") .. line, nil, nil
                                end
                                return nil, "timeout", prefix or ""
                            end,
                            close = function() end,
                        }
                    end,
                    select = function(_, write_list, _timeout)
                        if MOCK_WRITABLE then
                            return {}, write_list or {}, nil
                        end
                        return {}, {}, nil
                    end,
                }
            end
            """
        )
        lua.execute(EXPORTER_LUA.read_text(encoding="utf-8"))
        lua.execute(HUD_LUA.read_text(encoding="utf-8"))
        lua.execute('BalatroFSD_HUD._mod_dir = "M:/hud/"')
        return lua

    def test_async_connect_sets_bus_connected_and_delivers_hud_state_to_hud(self) -> None:
        lua = self._new_lua_env()
        # Simulate non-blocking Windows connect: timeout -> writable, empty send buf.
        lua.execute(
            """
            BalatroFSD_Exporter.reset()
            BalatroFSD_Exporter.config.enabled = true
            local sock = BalatroFSD_Exporter.send_line('{"format":"jackdaw.player_view/1"}', 100.0)
            """
        )
        # First tick clears _socket_connecting when socket becomes writable.
        lua.execute(
            """
            MOCK_WRITABLE = true
            BalatroFSD_Exporter.tick(G, 100.5)
            """
        )
        self.assertTrue(bool(lua.eval("_G.BALATRO_FSD_BUS.tcp_connected")))

        # Encode a real Python hud_state envelope and inject into LuaSocket mock recv queue.
        wire = encode_duplex_envelope(
            MSG_HUD_STATE,
            {
                "status": "RUNNING",
                "step": 607,
                "p_win": 0.42,
                "wins": 3,
                "losses": 1,
                "ante": 5,
                "round": 11,
                "inference_ms": 0.6,
                "updated_at": 1700000000.0,
                "top_candidates": [{"label": "Flush", "prob": 0.75}],
            },
            seq=12,
            frame_id=9,
            board_fingerprint="bfp-607",
            ui_fingerprint="ufp-607",
        ).decode("utf-8")
        lua.globals().INBOUND_LINE = wire
        lua.execute("table.insert(MOCK_RECV_QUEUE, INBOUND_LINE)")
        # Frame 1: Exporter.tick receives TCP line and pushes into bus;
        # Frame 2: HUD.love.update drains bus (alphabetical mod load order).
        lua.execute("love.update(0.016)")
        lua.execute("love.update(0.016)")

        self.assertEqual(lua.eval("BalatroFSD_HUD.state.status"), "RUNNING")
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.step")), 607)
        self.assertAlmostEqual(float(lua.eval("BalatroFSD_HUD.state.p_win")), 0.42, places=4)
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.wins")), 3)
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.losses")), 1)
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.ante")), 5)
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.round")), 11)

    def test_hud_falls_back_to_disk_when_bus_connected_but_silent(self) -> None:
        lua = self._new_lua_env()
        lua.globals().DISK_JSON = json.dumps(
            {
                "status": "RUNNING",
                "step": 77,
                "p_win": 0.61,
                "ante": 4,
                "round": 8,
                "updated_at": 1700000000.0,
            }
        )
        lua.execute(
            """
            _G.BALATRO_FSD_BUS.tcp_connected = true
            BalatroFSD_HUD._last_bus_state_t = 0
            MOCK_FILES["M:/hud/fsd_hud_state.json"] = DISK_JSON
            love.update(0.016)
            """
        )
        self.assertEqual(lua.eval("BalatroFSD_HUD.state.status"), "RUNNING")
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.step")), 77)

    def test_hud_does_not_overwrite_fresh_bus_state_with_older_disk_file(self) -> None:
        lua = self._new_lua_env()
        lua.globals().STALE_STARTUP_JSON = json.dumps(
            {
                "status": "IDLE",
                "step": 0,
                "updated_at": 1699999995.0,
            }
        )
        lua.execute(
            """
            _G.BALATRO_FSD_BUS.tcp_connected = true
            BalatroFSD_HUD.state.status = "RUNNING"
            BalatroFSD_HUD.state.step = 607
            BalatroFSD_HUD.state.updated_at = 1700000000.0
            BalatroFSD_HUD._last_bus_state_t = 95.0
            MOCK_NOW = 100.0
            MOCK_FILES["M:/hud/fsd_hud_state.json"] = STALE_STARTUP_JSON
            BalatroFSD_HUD._last_poll_t = -1
            BalatroFSD_HUD._poll_state_file()
            """
        )
        self.assertEqual(lua.eval("BalatroFSD_HUD.state.status"), "RUNNING")
        self.assertEqual(int(lua.eval("BalatroFSD_HUD.state.step")), 607)


if __name__ == "__main__":
    unittest.main()
