"""CPU-only regression tests for Windows 11 live stutter/leak performance fixes."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.companion_stream import (
    AtomicJsonFallbackReader,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
    write_atomic_json,
)
from balatro_fsd.bridge.live_state_source import (
    EXPORTER_FRESHNESS_CACHE_S,
    LiveStateSource,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_lua_companion_exporter import (
    _configure,
    _load_player_view_fixture,
    _lua_table,
    _make_g,
)
from tests.unit.test_win11_live_fixes import _blind_view, _load_lua_exporter

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HAS_LUPA = LuaRuntime is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _lua_calls(lua: Any, name: str = "MOCK_CALLS") -> list[list[Any]]:
    out: list[list[Any]] = []
    table = lua.globals()[name]
    if table is None:
        return out
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append([row[i] for i in range(1, len(row) + 1)])
    return out


def _load_hud_lua():
    """Load BalatroFSD_HUD.lua in a mocked Lupa environment with file I/O counters."""
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    source = HUD_LUA.read_text(encoding="utf-8")
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(
        r"""
MOCK_FILES = {}
MOCK_INFO = {}
MOCK_OPEN_COUNTS = {}
MOCK_TIME = 0
MOCK_WRITES = {}
UPDATE_CALLS = 0
DRAW_CALLS = 0
local real_os = os
os = {
  time = real_os.time,
  date = real_os.date,
  difftime = real_os.difftime,
  getenv = function(name) return nil end,
  execute = function(cmd) return 0 end,
  remove = function(path) return real_os.remove(path) end,
  rename = function(a, b) return real_os.rename(a, b) end,
}
io = {
  open = function(path, mode)
    MOCK_OPEN_COUNTS[path] = (MOCK_OPEN_COUNTS[path] or 0) + 1
    if mode == "rb" then
      if MOCK_FILES[path] == nil then return nil end
      return {
        read = function(self, n) return MOCK_FILES[path] end,
        close = function(self) end,
      }
    end
    local handle = {
      write = function(self, data)
        local arr = MOCK_WRITES[path]
        if not arr then arr = {}; MOCK_WRITES[path] = arr end
        arr[#arr + 1] = tostring(data)
      end,
      close = function(self) end,
    }
    return handle
  end,
}
love = {
  timer = { getTime = function() return MOCK_TIME end },
  filesystem = {
    getInfo = function(path)
      local info = MOCK_INFO[path]
      if info == nil then return nil end
      return { modtime = info.modtime, size = info.size }
    end,
  },
  update = function(dt) UPDATE_CALLS = UPDATE_CALLS + 1 end,
  draw = function(...) DRAW_CALLS = DRAW_CALLS + 1 end,
  keypressed = function(key) end,
  mousepressed = function(x, y, b) end,
  mousemoved = function(x, y) end,
  mousereleased = function(x, y, b) end,
}
SMODS = nil
json = nil
"""
    )
    lua.execute(source)
    lua.execute("BalatroFSD_HUD._mod_dir = 'M:/hud/'")
    return lua


def _hud_set_file(
    lua: Any,
    path: str,
    content: str,
    *,
    modtime: float,
    size: int | None = None,
) -> None:
    lua.globals().MOCK_FILES[path] = content
    info = lua.table()
    info["modtime"] = modtime
    info["size"] = len(content) if size is None else size
    lua.globals().MOCK_INFO[path] = info


def _hud_open_count(lua: Any, path: str) -> int:
    return int(lua.globals().MOCK_OPEN_COUNTS[path] or 0)


def _load_hud_lua_real(mod_dir: Path):
    """Load BalatroFSD_HUD.lua with real io/os rooted at *mod_dir*."""
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    lua = LuaRuntime(unpack_returned_tuples=True)
    love = lua.table()
    noop = lua.eval("function() end")
    love["update"] = noop
    love["draw"] = noop
    love["keypressed"] = noop
    love["mousepressed"] = noop
    love["mousemoved"] = noop
    love["mousereleased"] = noop
    lua.globals().love = love
    # Redirect load-time relative opens (e.g. fsd_hud_launch.log from
    # maybe_launch_auto_sync before _mod_dir is assigned) into mod_dir.
    lua.globals()._TEST_MOD_DIR = str(mod_dir) + "/"
    lua.execute(
        r"""
local _real_open = io.open
io.open = function(path, mode)
    if type(path) == "string" and not path:match("^/") and not path:match("^%a:[/\\]") then
        path = _TEST_MOD_DIR .. path
    end
    return _real_open(path, mode)
end
"""
    )
    lua.execute(HUD_LUA.read_text(encoding="utf-8"))
    lua.globals().BalatroFSD_HUD._mod_dir = str(mod_dir) + "/"
    return lua, lua.globals().BalatroFSD_HUD


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class ExporterPerfFixLuaTest(unittest.TestCase):
    def _load(self):
        lua, exporter = _load_lua_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_perf_lua_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        return lua, exporter, tmp

    def test_dirty_fingerprint_skips_rebuild_and_encode_when_unchanged(self) -> None:
        lua, exporter, tmp = self._load()
        default_interval = float(exporter.DEFAULT_MIN_PUSH_INTERVAL_S)
        self.assertGreaterEqual(default_interval, 0.25)
        self.assertLessEqual(default_interval, 0.5)
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(tmp / "pv.json"),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
            },
        )
        lua.execute(
            """
            DO_ENCODE_CALLS = 0
            DO_SERIALIZE_CALLS = 0
            local orig_encode = BalatroFSD_Exporter.encode_json
            BalatroFSD_Exporter.encode_json = function(v)
              DO_ENCODE_CALLS = DO_ENCODE_CALLS + 1
              return orig_encode(v)
            end
            local orig_serialize = BalatroFSD_Exporter.serialize_player_view
            BalatroFSD_Exporter.serialize_player_view = function(g)
              DO_SERIALIZE_CALLS = DO_SERIALIZE_CALLS + 1
              return orig_serialize(g)
            end
            """
        )
        g = _make_g("shop", deck=[])
        lua.globals().G = _lua_table(lua, g)
        self.assertTrue(exporter.tick(None, 1.0))
        self.assertEqual(int(lua.globals().DO_SERIALIZE_CALLS), 1)
        self.assertEqual(int(lua.globals().DO_ENCODE_CALLS), 1)
        # Unchanged state on the same tables: dirty fingerprint skips serialize/encode.
        self.assertFalse(exporter.tick(None, 2.0))
        self.assertEqual(int(lua.globals().DO_SERIALIZE_CALLS), 1)
        self.assertEqual(int(lua.globals().DO_ENCODE_CALLS), 1)
        # Mutating a public scalar changes the fingerprint -> rebuild + encode.
        lua.globals().G.GAME.dollars = 42
        self.assertTrue(exporter.tick(None, 3.0))
        self.assertEqual(int(lua.globals().DO_SERIALIZE_CALLS), 2)
        self.assertEqual(int(lua.globals().DO_ENCODE_CALLS), 2)
        sends = [c for c in _lua_calls(lua) if c[0] == "send"]
        self.assertEqual(len(sends), 2)
        self.assertEqual(json.loads(sends[1][1][:-1])["game"]["dollars"], 42)

        # Deck/hand section caches are reused when only unrelated scalars change,
        # and invalidated when the underlying cards change.
        deck_same = bool(
            lua.eval(
                """
                function()
                  DECK_REF = BalatroFSD_Exporter.serialize_player_view(G).deck
                  HANDS_REF = BalatroFSD_Exporter.serialize_player_view(G).hands
                  G.GAME.dollars = 43
                  local view = BalatroFSD_Exporter.serialize_player_view(G)
                  return DECK_REF == view.deck and HANDS_REF == view.hands
                end
                """
            )
        )
        self.assertTrue(deck_same)
        deck_changed = bool(
            lua.eval(
                """
                function()
                  table.remove(G.deck.cards)
                  return DECK_REF ~= BalatroFSD_Exporter.serialize_player_view(G).deck
                end
                """
            )
        )
        self.assertTrue(deck_changed)
        hands_changed = bool(
            lua.eval(
                """
                function()
                  G.GAME.hands["Flush"].level = 3
                  return HANDS_REF ~= BalatroFSD_Exporter.serialize_player_view(G).hands
                end
                """
            )
        )
        self.assertTrue(hands_changed)

    def test_phase_urgent_minimum_throttle_cap(self) -> None:
        lua, exporter, tmp = self._load()
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(tmp / "pv.json"),
                "min_push_interval_s": 5.0,
                "reconnect_backoff_s": 0.0,
            },
        )
        lua.globals().G = _lua_table(lua, _make_g("blind_select", deck=[]))
        self.assertTrue(exporter.tick(None, 1.0))
        lua.globals().G.STATE = 2  # selecting_hand
        # Within 0.1s the urgent path must still be throttled (never per-frame).
        self.assertFalse(exporter.tick(None, 1.05))
        self.assertFalse(exporter.tick(None, 1.09))
        self.assertTrue(exporter.tick(None, 1.11))

    def test_fallback_write_throttle_payload_change_and_retry_backoff(self) -> None:
        lua, exporter, tmp = self._load()
        fallback = tmp / "pv.json"
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'fail'")
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
                "fallback_write_interval_s": 0.01,
            },
        )
        self.assertGreaterEqual(float(exporter.config.fallback_write_interval_s), 0.5)
        lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
        ok1, _p1 = exporter.push_once(None, 0.0)
        self.assertTrue(ok1)
        self.assertEqual(int(exporter.stats.fallback_writes), 1)
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 9)
        # Same payload does not rewrite fallback the file.
        ok_same, _ = exporter.push_once(None, 0.1)
        self.assertTrue(ok_same)
        self.assertEqual(int(exporter.stats.fallback_writes), 1)
        # Changed payload inside the 0.5s min interval is deferred, not written.
        lua.globals().G.GAME.dollars = 10
        ok2, _ = exporter.push_once(None, 0.2)
        self.assertFalse(ok2)
        self.assertEqual(int(exporter.stats.fallback_writes), 1)
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 9)
        # Once >=0.5s elapsed, the changed payload is written.
        ok3, _ = exporter.push_once(None, 0.6)
        self.assertTrue(ok3)
        self.assertEqual(int(exporter.stats.fallback_writes), 2)
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 10)

        # Failed writes apply exponential backoff and only retry after deadline.
        exporter.reset()
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'fail'")
        missing_dir = tmp / "later" / "nested"
        fallback2 = missing_dir / "pv.json"
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback2),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
                "fallback_retry_backoff_s": 0.25,
            },
        )
        ok_fail, _ = exporter.push_once(None, 10.0)
        self.assertFalse(ok_fail)
        self.assertEqual(int(exporter.stats.fallback_errors), 1)
        next_retry = float(exporter._fallback_next_retry_at)
        self.assertGreater(next_retry, 10.0)
        self.assertLessEqual(next_retry, 10.3)
        # Inside backoff: no new write attempt / error increment.
        ok_backoff, _ = exporter.push_once(None, 10.1)
        self.assertFalse(ok_backoff)
        self.assertEqual(int(exporter.stats.fallback_errors), 1)
        missing_dir.mkdir(parents=True)
        # After backoff, same payload succeeds (retry, not a new state requirement).
        ok_late, _ = exporter.push_once(None, 10.5)
        self.assertTrue(ok_late)
        self.assertTrue(fallback2.exists())
        self.assertEqual(int(exporter.stats.fallback_errors), 1)

    def test_write_atomic_rename_retry_never_removes_destination(self) -> None:
        lua, exporter, tmp = self._load()
        fallback = tmp / "pv.json"
        fallback.write_text("OLD", encoding="utf-8")
        _configure(lua, exporter, {"fallback_path": str(fallback)})
        lua.execute(
            """
            REAL_RENAME = os.rename
            REAL_REMOVE = os.remove
            RENAME_CALLS = 0
            REMOVED_PATHS = {}
            os.remove = function(p)
              REMOVED_PATHS[#REMOVED_PATHS + 1] = tostring(p)
              return REAL_REMOVE(p)
            end
            """
        )
        # First two renames report a transient Windows permission lock; third succeeds.
        lua.execute(
            """
            os.rename = function(a, b)
              RENAME_CALLS = RENAME_CALLS + 1
              if RENAME_CALLS < 3 then
                return nil, "Permission denied"
              end
              return REAL_RENAME(a, b)
            end
            """
        )
        ok, err = exporter.write_atomic("NEW")
        self.assertTrue(ok, err)
        self.assertEqual(int(lua.globals().RENAME_CALLS), 3)
        self.assertEqual(fallback.read_text(encoding="utf-8"), "NEW")
        removed = [
            str(lua.globals().REMOVED_PATHS[i])
            for i in range(1, len(lua.globals().REMOVED_PATHS) + 1)
        ]
        self.assertNotIn(str(fallback), removed)

        # Persistent rename failure must not delete destination or abort gameplay.
        fallback.write_text("KEEP", encoding="utf-8")
        lua.execute(
            """
            RENAME_CALLS = 0
            REMOVED_PATHS = {}
            os.rename = function(a, b)
              RENAME_CALLS = RENAME_CALLS + 1
              return nil, "Permission denied"
            end
            """
        )
        ok2, err2 = exporter.write_atomic("NEW2")
        self.assertFalse(ok2)
        self.assertIn("rename", str(err2))
        max_attempts = int(exporter.RENAME_MAX_ATTEMPTS)
        self.assertGreaterEqual(int(lua.globals().RENAME_CALLS), max_attempts)
        self.assertLessEqual(int(lua.globals().RENAME_CALLS), max_attempts * 2)
        self.assertEqual(fallback.read_text(encoding="utf-8"), "KEEP")
        removed2 = [
            str(lua.globals().REMOVED_PATHS[i])
            for i in range(1, len(lua.globals().REMOVED_PATHS) + 1)
        ]
        self.assertNotIn(str(fallback), removed2)
        self.assertFalse(Path(str(fallback) + ".tmp").exists())

    def test_windows_non_overwrite_rename_backup_swap_restore_and_fallback(self) -> None:
        lua, exporter, tmp = self._load()
        fallback = tmp / "fsd_player_view.json"
        _configure(lua, exporter, {"fallback_path": str(fallback)})
        lua.globals().WIN_TMP_PATH = str(fallback) + ".tmp"
        lua.globals().WIN_TARGET_PATH = str(fallback)
        lua.execute(
            r"""
            REAL_RENAME = os.rename
            WIN_FAIL_INSTALL = false
            WIN_RENAME_CALLS = {}
            function WIN_EXISTS(p)
              local fh = io.open(p, "rb")
              if fh then fh:close(); return true end
              return false
            end
            os.rename = function(a, b)
              WIN_RENAME_CALLS[#WIN_RENAME_CALLS + 1] = {a, b}
              if WIN_EXISTS(b) then
                return nil, "File exists"
              end
              if WIN_FAIL_INSTALL and a == WIN_TMP_PATH and b == WIN_TARGET_PATH then
                return nil, "simulated install failure"
              end
              return REAL_RENAME(a, b)
            end
            """
        )
        # First write (destination absent) and repeated updates (destination
        # exists; os.rename refuses overwrite like Windows Lua builds).
        for content in ("OLD", "NEW", "NEW2"):
            ok, err = exporter.write_atomic(content)
            self.assertTrue(ok, err)
            self.assertEqual(fallback.read_text(encoding="utf-8"), content)
            self.assertFalse(Path(str(fallback) + ".bak").exists())
            self.assertFalse(Path(str(fallback) + ".tmp").exists())

        # Install failure after destination was moved to backup must restore
        # the previous destination content (never lose it).
        lua.globals().WIN_FAIL_INSTALL = True
        calls_before = len(lua.globals().WIN_RENAME_CALLS)
        ok_fail, err_fail = exporter.write_atomic("BAD")
        self.assertFalse(ok_fail)
        self.assertIn("rename", str(err_fail))
        self.assertEqual(fallback.read_text(encoding="utf-8"), "NEW2")
        self.assertFalse(Path(str(fallback) + ".bak").exists())
        self.assertFalse(Path(str(fallback) + ".tmp").exists())
        self.assertGreater(len(lua.globals().WIN_RENAME_CALLS), calls_before)

        lua.globals().WIN_FAIL_INSTALL = False
        ok_after, err_after = exporter.write_atomic("FIXED")
        self.assertTrue(ok_after, err_after)
        self.assertEqual(fallback.read_text(encoding="utf-8"), "FIXED")

        # Integration: exporter fallback delivery through push_once succeeds
        # for 2nd+ state updates under non-overwriting os.rename.
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'fail'")
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
                "fallback_write_interval_s": 0.5,
            },
        )
        lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
        ok_push1, _ = exporter.push_once(None, 0.0)
        self.assertTrue(ok_push1)
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 9)
        lua.globals().G.GAME.dollars = 123
        ok_push2, _ = exporter.push_once(None, 0.6)
        self.assertTrue(ok_push2)
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 123)
        self.assertFalse(Path(str(fallback) + ".bak").exists())

    def test_send_queue_latest_only_256kb_cap_and_pending_connect_timeout(self) -> None:
        lua, exporter, tmp = self._load()
        self.assertEqual(int(exporter.MAX_SEND_BUFFER_BYTES), 256 * 1024)
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(tmp / "pv.json"),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
                "connect_timeout_s": 0.5,
            },
        )
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'pending'; MOCK_SELECT_READY = false")
        for payload, ts in (("A", 0.0), ("B", 0.01), ("C", 0.02)):
            ok, _err, status = exporter.send_line(payload, ts)
            self.assertFalse(ok)
            self.assertEqual(status, "pending")
        # Unsent complete frames coalesce to the latest one only.
        self.assertEqual(exporter._send_buffer, "C\n")
        self.assertLessEqual(len(exporter._send_buffer), 256 * 1024)
        lua.execute("MOCK_SELECT_READY = true")
        ok_sent, _err_sent, status_sent = exporter.send_line("C", 0.03)
        self.assertTrue(ok_sent)
        self.assertEqual(status_sent, "sent")
        sends = [c for c in _lua_calls(lua) if c[0] == "send"]
        self.assertEqual(len(sends), 1)
        self.assertTrue(sends[0][1].startswith("C\n"))
        self.assertNotIn("A\n", sends[0][1])
        self.assertNotIn("B\n", sends[0][1])

        # Hard size cap rejects oversized payloads without buffering them.
        exporter.reset_transport()
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'ok'; MOCK_SEND_MODE = 'ok'")
        big = "x" * (256 * 1024)
        ok, err, status = exporter.send_line(big, 0.0)
        self.assertFalse(ok)
        self.assertEqual(status, "error")
        self.assertIn("exceeds", str(err))
        self.assertLessEqual(len(exporter._send_buffer), 256 * 1024)
        self.assertEqual(len(exporter._send_buffer), 0)

        # Pending non-blocking connect has a wall-clock timeout, closes socket safely.
        exporter.reset_transport()
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'pending'; MOCK_SELECT_READY = false")
        ok_x, err_x, status_x = exporter.send_line("X", 0.0)
        self.assertFalse(ok_x)
        self.assertEqual(status_x, "pending")
        self.assertIsNotNone(exporter._socket)
        ok_x2, _err_x2, status_x2 = exporter.send_line("X", 0.4)
        self.assertFalse(ok_x2)
        self.assertEqual(status_x2, "pending")
        self.assertIsNotNone(exporter._socket)
        ok_x3, err_x3, status_x3 = exporter.send_line("X", 0.6)
        self.assertFalse(ok_x3)
        self.assertEqual(status_x3, "error")
        self.assertIsNone(exporter._socket)
        calls = _lua_calls(lua)
        self.assertTrue(any(c[0] == "close" for c in calls))
        self.assertIn("timeout", str(exporter.last_error).lower())


class ReceiverPerfFixPythonTest(unittest.TestCase):
    def test_receiver_pending_latest_coalesce_bounded(self) -> None:
        receiver = PlayerViewStreamReceiver(port=0)
        self.addCleanup(receiver.close)
        receiver.start()
        self.assertEqual(receiver._pending.maxlen, 1)
        base = _load_player_view_fixture()
        payloads = []
        for dollars in (1, 2, 3, 4, 5):
            view = copy.deepcopy(base)
            view["game"]["dollars"] = dollars
            payloads.append(json.dumps(view, separators=(",", ":")).encode("utf-8") + b"\n")
        client = __import__("socket").create_connection(("127.0.0.1", receiver.port), timeout=1.0)
        try:
            client.sendall(b"".join(payloads))
            time.sleep(0.05)
        finally:
            client.close()
        got = receiver.receive(timeout=1.0)
        self.assertIsNotNone(got)
        self.assertEqual(got["game"]["dollars"], 5)
        self.assertLessEqual(len(receiver._pending), 1)
        self.assertIsNone(receiver.receive(timeout=0.05))
        self.assertGreaterEqual(receiver.stats["frames_received"], 5)

    def test_atomic_fallback_reader_mtime_size_skip(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_fb_cache_"))
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        fallback = temp_dir / "fsd_player_view.json"
        view = _load_player_view_fixture()
        write_atomic_json(fallback, view)
        reader = AtomicJsonFallbackReader(fallback)
        first = reader.read()
        self.assertEqual(first["format"], "jackdaw.player_view/1")
        self.assertEqual(reader.parsed_reads, 1)
        second = reader.read()
        self.assertEqual(second["game"]["dollars"], view["game"]["dollars"])
        self.assertEqual(reader.parsed_reads, 1)
        self.assertEqual(reader.cache_hits, 1)
        # Returned documents are independent (no shared mutable cache state).
        second["game"]["dollars"] = 999
        self.assertNotEqual(reader.read()["game"]["dollars"], 999)
        self.assertEqual(reader.parsed_reads, 1)
        # New atomic write changes mtime/size -> re-read + parse.
        updated = copy.deepcopy(view)
        updated["game"]["dollars"] = 777
        write_atomic_json(fallback, updated)
        got = reader.read()
        self.assertEqual(got["game"]["dollars"], 777)
        self.assertEqual(reader.parsed_reads, 2)
        self.assertEqual(reader.cache_hits, 2)

    def test_receiver_freshness_rpc_cache_and_fallback_poll_interval(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_fb_rpc_"))
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        fallback = temp_dir / "fsd_player_view.json"
        view = _load_player_view_fixture()
        write_atomic_json(fallback, view)

        class _Client:
            def __init__(self) -> None:
                self.calls: list[tuple[str, Any]] = []

            def gamestate(self) -> dict[str, Any]:
                self.calls.append(("gamestate", None))
                return {"state": "SHOP", "ante_num": 1, "round_num": 1}

        client = _Client()
        source = LiveStateSource(
            state_source="exporter",
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=0.5,
            exporter_fallback_poll_s=0.02,
        )
        self.addCleanup(source.close)
        self.assertIsNotNone(source._receiver)
        self.assertAlmostEqual(
            float(source._receiver.config.fallback_poll_interval_s), 0.02
        )
        first = source.fetch()
        self.assertEqual(first.source, "exporter")
        self.assertEqual(client.calls, [("gamestate", None)])

        updated = copy.deepcopy(view)
        updated["game"]["dollars"] = 555
        write_atomic_json(fallback, updated)
        source._receiver._fallback_next_poll = 0.0
        second = source.fetch()
        self.assertEqual(second.source, "exporter")
        self.assertEqual(second.player_view["game"]["dollars"], 555)
        # Reused <=2s freshness cache: no extra gamestate RPC per file sample.
        self.assertEqual(client.calls, [("gamestate", None)])

        # After cache expiry (>2s), the next file sample refreshes RPC once.
        source._last_rpc_at = time.monotonic() - (EXPORTER_FRESHNESS_CACHE_S + 0.5)
        refreshed = copy.deepcopy(view)
        refreshed["game"]["dollars"] = 556
        write_atomic_json(fallback, refreshed)
        source._receiver._fallback_next_poll = 0.0
        third = source.fetch()
        self.assertEqual(third.source, "exporter")
        self.assertEqual(len(client.calls), 2)

        default_cfg = CompanionStreamConfig()
        self.assertGreaterEqual(default_cfg.fallback_poll_interval_s, 0.25)
        self.assertLessEqual(default_cfg.fallback_poll_interval_s, 0.5)
        cfg = CompanionStreamConfig(fallback_poll_interval_s=0.4)
        self.assertEqual(cfg.fallback_poll_interval_s, 0.4)

    def test_cached_freshness_reference_keeps_strict_mismatch_for_file(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_fb_strict_"))
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        fallback = temp_dir / "fsd_player_view.json"
        view = _load_player_view_fixture()
        write_atomic_json(fallback, view)

        class _Client:
            def __init__(self) -> None:
                self.calls: list[tuple[str, Any]] = []

            def gamestate(self) -> dict[str, Any]:
                self.calls.append(("gamestate", None))
                return {"state": "SHOP", "ante_num": 1, "round_num": 1}

        client = _Client()
        source = LiveStateSource(
            state_source="exporter",
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=0.5,
            exporter_fallback_poll_s=0.02,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, "exporter")
        self.assertEqual(client.calls, [("gamestate", None)])

        ante_bad = copy.deepcopy(view)
        ante_bad["game"]["ante"] = 2
        round_bad = copy.deepcopy(view)
        round_bad["game"]["round"] = 2
        phase_bad = _blind_view()
        for idx, bad_view in enumerate((ante_bad, round_bad, phase_bad)):
            write_atomic_json(fallback, bad_view)
            source._receiver._fallback_next_poll = 0.0
            rejected = source.fetch()
            self.assertEqual(rejected.source, "balatrobot", idx)
            self.assertTrue(rejected.fallback_used, idx)
            self.assertIn("does not match", rejected.fallback_reason or "", idx)
            # Strict mismatch uses cached reference without an extra RPC.
            self.assertEqual(client.calls, [("gamestate", None)], idx)
            self.assertIsNotNone(source._last_rpc_at)
            self.assertEqual(rejected.gamestate["state"], "SHOP", idx)

        # Valid matching file within the cache window is still accepted.
        matching = copy.deepcopy(view)
        matching["game"]["dollars"] = 555
        write_atomic_json(fallback, matching)
        source._receiver._fallback_next_poll = 0.0
        accepted = source.fetch()
        self.assertEqual(accepted.source, "exporter")
        self.assertEqual(accepted.player_view["game"]["dollars"], 555)
        self.assertEqual(client.calls, [("gamestate", None)])

        # Cache expiry path unchanged: refresh RPC once for the next file sample.
        source._last_rpc_at = time.monotonic() - (EXPORTER_FRESHNESS_CACHE_S + 0.5)
        refreshed = copy.deepcopy(view)
        refreshed["game"]["dollars"] = 556
        write_atomic_json(fallback, refreshed)
        source._receiver._fallback_next_poll = 0.0
        after_expiry = source.fetch()
        self.assertEqual(after_expiry.source, "exporter")
        self.assertEqual(after_expiry.player_view["game"]["dollars"], 556)
        self.assertEqual(len(client.calls), 2)


class AgentPerfFixTest(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        extra_args: list[str],
        *,
        max_steps: int = 0,
        mode: str = "auto",
        delay_ms: str = "0",
        timeout_s: str = "2.0",
        policy_cls: Any = None,
        patch_cli: Any = None,
    ) -> tuple[int, str, str]:
        from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")

        class _StubPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, _snap: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["NextRound"],
                    proposals=[],
                    p_win=0.5,
                )

        fake_policy_module.TokenTransformerPolicy = policy_cls or _StubPolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        stack = contextlib.ExitStack()
        stack.enter_context(
            mock.patch.dict(
                sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
            )
        )
        stack.enter_context(contextlib.redirect_stdout(stdout))
        stack.enter_context(contextlib.redirect_stderr(stderr))
        if patch_cli is not None:
            patch_cli(stack, cli)
        try:
            code = cli.run_agent(
                [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    mode,
                    "--delay-ms",
                    delay_ms,
                    "--timeout-s",
                    timeout_s,
                    "--max-steps",
                    str(max_steps),
                ]
                + extra_args
            )
        finally:
            stack.close()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_rpc_min_poll_floor_disconnect_retry_and_auto_step_delay(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        cli = _load_cli_module()
        self.assertGreaterEqual(cli.AUTO_MIN_POLL_INTERVAL_S, 0.15)
        times: list[float] = []

        def disconnect_handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                times.append(time.monotonic())
                raise _MockRPCError(-32000, "gone", "INTERNAL_ERROR")
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            run_started = time.monotonic()
            code, out, _err = self._run_agent(
                disconnect_handler,
                [
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "4",
                    "--game-closed-watchdog-s",
                    "0.55",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
                max_steps=0,
            )
            run_elapsed = time.monotonic() - run_started
        self.assertEqual(code, 0)
        self.assertIn("game closed detected", out)
        self.assertNotIn("RPC recovery timeout", out)
        self.assertGreaterEqual(run_elapsed, 0.45)
        self.assertGreaterEqual(len(times), 3)
        self.assertLessEqual(len(times), 12)
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        self.assertTrue(all(g >= 0.13 for g in gaps), gaps)

        # Normal auto loop with --delay-ms 0 still sleeps between gamestate polls.
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _hand_cards_from_fixture,
        )

        class _PollPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snap: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                phase = snap.get("phase")
                if phase == "shop":
                    action = ["NextRound"]
                elif phase == "blind_select":
                    action = ["SelectBlind"]
                else:
                    action = ["PlayHand", [0]]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        times2: list[float] = []
        poll_phase = {"state": "SHOP"}

        def shop_handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                times2.append(time.monotonic())
                if poll_phase["state"] == "BLIND_SELECT":
                    return _base_gamestate(
                        state="BLIND_SELECT",
                        blinds=_blinds(small_status="SELECT"),
                    )
                if poll_phase["state"] == "SELECTING_HAND":
                    return _base_gamestate(
                        state="SELECTING_HAND",
                        hand=_hand_cards_from_fixture(),
                        blinds=_blinds(small_status="CURRENT"),
                    )
                return _base_gamestate(state="SHOP")
            if method == "next_round":
                poll_phase["state"] = "BLIND_SELECT"
            elif method == "select":
                poll_phase["state"] = "SELECTING_HAND"
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            code2, _out2, err2 = self._run_agent(
                shop_handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=3,
                mode="auto",
                delay_ms="0",
                policy_cls=_PollPolicy,
            )
        self.assertEqual(code2, 0, err2)
        self.assertEqual(len(times2), 3)
        gaps2 = [b - a for a, b in zip(times2, times2[1:], strict=False)]
        self.assertTrue(all(g >= 0.13 for g in gaps2), gaps2)

    def test_post_restart_continue_honors_min_poll_floor(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _blinds
        from tests.unit.test_live_repeat_last_run import _terminal_gamestate

        terminal = _terminal_gamestate(won=False)
        active = _base_gamestate(state="SHOP", blinds=_blinds(small_status="DEFEATED"))
        events: list[tuple[str, float]] = []
        phase = {"in_menu": False, "started": False, "main_fetches": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                events.append(("gamestate", time.monotonic()))
                if phase["in_menu"]:
                    phase["in_menu"] = False
                    return {"state": "MENU"}
                if phase["started"]:
                    phase["main_fetches"] += 1
                    return copy.deepcopy(active)
                return copy.deepcopy(terminal)
            if method == "menu":
                phase["in_menu"] = True
                events.append(("menu", time.monotonic()))
                return {"ok": True}
            if method == "start":
                phase["started"] = True
                events.append(("start", time.monotonic()))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            code, _out, err = self._run_agent(
                handler,
                [
                    "--auto-restart",
                    "--deck",
                    "RED",
                    "--stake",
                    "WHITE",
                    "--menu-wait-s",
                    "1.0",
                    "--menu-poll-s",
                    "0",
                    "--menu-stable-polls",
                    "1",
                    "--menu-cooldown-s",
                    "0",
                    "--post-start-cooldown-s",
                    "0",
                    "--restart-delay-s",
                    "0",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
                max_steps=2,
            )
        self.assertEqual(code, 0, err)
        start_events = [t for name, t in events if name == "start"]
        self.assertEqual(len(start_events), 1)
        after_start = [
            t for name, t in events if name == "gamestate" and t > start_events[0]
        ]
        self.assertTrue(after_start)
        self.assertGreaterEqual(after_start[0] - start_events[0], 0.13)

    def test_control_cache_skips_read_and_lock_refresh_throttle(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            control = Path(tmp) / "fsd_hud_control.json"
            control.write_text(json.dumps({"paused": False, "seq": 1}), encoding="utf-8")
            cache: dict[str, Any] = {"sig": None, "data": None, "seq": None}
            with mock.patch.object(
                cli, "read_hud_control", wraps=cli.read_hud_control
            ) as spy:
                first = cli.read_hud_control_cached(control, cache)
                second = cli.read_hud_control_cached(control, cache)
                self.assertEqual(first, {"paused": False, "seq": 1})
                self.assertEqual(second, {"paused": False, "seq": 1})
                self.assertEqual(spy.call_count, 1)
                self.assertEqual(cache["hits"], 1)
                # Changed file (new seq/size) triggers a fresh read.
                time.sleep(0.01)
                control.write_text(
                    json.dumps({"paused": True, "seq": 2}), encoding="utf-8"
                )
                third = cli.read_hud_control_cached(control, cache)
                self.assertEqual(third, {"paused": True, "seq": 2})
                self.assertEqual(spy.call_count, 2)

            lock_path = Path(tmp) / "fsd_agent.lock"
            lock = cli.SingleInstanceLock(lock_path)
            self.assertTrue(lock.acquire())
            self.assertTrue(lock.refresh(min_interval_s=10.0, now=100.0))
            first_payload = json.loads(lock_path.read_text(encoding="utf-8"))
            # Inside min interval: no rewrite of updated_at / heartbeat.
            self.assertTrue(lock.refresh(min_interval_s=10.0, now=100.5))
            second_payload = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(second_payload["updated_at"], first_payload["updated_at"])
            # After interval: heartbeat is refreshed.
            self.assertTrue(lock.refresh(min_interval_s=10.0, now=112.0))
            third_payload = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(
                third_payload["updated_at"], first_payload["updated_at"]
            )
            lock.release()

    def test_hud_heartbeat_cadence_skips_unchanged_payload_writes(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        _load_cli_module()
        started = time.monotonic()
        writes: list[tuple[float, dict[str, Any]]] = []
        gamestate_count = {"n": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                gamestate_count["n"] += 1
                if time.monotonic() - started >= 1.35:
                    raise _MockRPCError(-32000, "gone", "INTERNAL_ERROR")
                return {"state": "MENU"}
            if method in ("menu", "start"):
                raise AssertionError(f"arbitrary {method} RPC sent during MENU wait")
            return {"ok": True}

        def patch_writer(stack: contextlib.ExitStack, mod: Any) -> None:
            real_write = mod.write_hud_state

            def wrapper(path: Any, payload: dict[str, Any]) -> None:
                writes.append((time.monotonic(), dict(payload)))
                real_write(path, payload)

            stack.enter_context(mock.patch.object(mod, "write_hud_state", side_effect=wrapper))

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "hud"
            code, out, err = self._run_agent(
                handler,
                [
                    "--auto-restart",
                    "--repeat-last-run",
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "1",
                    "--game-closed-watchdog-s",
                    "0.15",
                    "--hud-dir",
                    str(hud_dir),
                ],
                max_steps=0,
                patch_cli=patch_writer,
            )
        self.assertEqual(code, 0, err)
        self.assertIn("game closed detected", out)
        self.assertNotIn("RPC recovery timeout", out)
        self.assertGreaterEqual(time.monotonic() - started, 1.4)
        self.assertGreaterEqual(gamestate_count["n"], 4)
        # Initial running/idle write + ~1Hz heartbeat(s) + final disconnected.
        self.assertGreaterEqual(len(writes), 2)
        self.assertLessEqual(len(writes), 5)
        self.assertEqual(writes[-1][1]["status"], "DISCONNECTED")
        # Startup emits IDLE/waiting before the first MENU poll transitions to
        # IDLE/menu/waiting_for_run; repeated unchanged MENU payloads must wait
        # for the ~1Hz heartbeat cadence.
        idle_menu_writes = [
            t
            for t, p in writes
            if p["status"] == "IDLE"
            and p.get("lifecycle") == "menu"
            and p.get("wait_reason") == "waiting_for_run"
        ]
        self.assertGreaterEqual(len(idle_menu_writes), 2, writes)
        self.assertGreaterEqual(idle_menu_writes[1] - idle_menu_writes[0], 0.8, writes)


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudPerfFixLuaTest(unittest.TestCase):
    def test_state_poll_mtime_size_gate_and_update_hook(self) -> None:
        lua = _load_hud_lua()
        path = "M:/hud/fsd_hud_state.json"
        now = int(time.time())
        state1 = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": now,
                "p_win": 0.5,
                "ante": 3,
                "round": 2,
                "step": 1,
            }
        )
        _hud_set_file(lua, path, state1, modtime=100.0)
        lua.globals().MOCK_TIME = 10.0
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; love.update(0.016)")
        self.assertEqual(_hud_open_count(lua, path), 1)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "RUNNING")

        # Same mtime/size -> skip read/parse entirely even though file content was
        # swapped behind the same signature (proves the gate, not re-read).
        state2 = json.dumps(
            {
                "status": "PAUSED",
                "updated_at": now,
                "p_win": 0.25,
                "ante": 3,
                "round": 2,
                "step": 2,
            }
        )
        _hud_set_file(lua, path, state2, modtime=100.0, size=len(state1))
        lua.globals().MOCK_TIME = 11.0
        lua.execute("love.update(0.016)")
        self.assertEqual(_hud_open_count(lua, path), 1)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "RUNNING")

        # New signature -> read + parse new state.
        _hud_set_file(lua, path, state2, modtime=101.0)
        lua.globals().MOCK_TIME = 12.0
        lua.execute("love.update(0.016)")
        self.assertEqual(_hud_open_count(lua, path), 2)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "PAUSED")
        self.assertEqual(int(lua.globals().BalatroFSD_HUD.state.step), 2)

        # poll_state_file lives in love.update, not love.draw.
        source = HUD_LUA.read_text(encoding="utf-8")
        update_block = source[
            source.index("local prev_update = love.update") : source.index(
                "local prev_draw = love.draw"
            )
        ]
        draw_block = source[
            source.index("local function draw_hud()") : source.index(
                "local function handle_keypressed"
            )
        ]
        self.assertIn("poll_state_file()", update_block)
        self.assertNotIn("poll_state_file()", draw_block)

    def test_hud_control_f8_windows_non_overwrite_backup_swap_and_restore(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fsd_hud_win_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        lua, _hud = _load_hud_lua_real(tmp)
        control = tmp / "fsd_hud_control.json"

        # First F8 create (destination absent) then install non-overwriting
        # rename emulation (Windows Lua repair behavior).
        lua.globals().love.keypressed("f8")
        self.assertEqual(json.loads(control.read_text(encoding="utf-8"))["seq"], 1)
        self.assertTrue(json.loads(control.read_text(encoding="utf-8"))["paused"])
        lua.globals().WIN_TMP_PATH = str(control) + ".tmp"
        lua.globals().WIN_TARGET_PATH = str(control)
        lua.execute(
            r"""
            REAL_RENAME = os.rename
            WIN_FAIL_INSTALL = false
            function WIN_EXISTS(p)
              local fh = io.open(p, "rb")
              if fh then fh:close(); return true end
              return false
            end
            os.rename = function(a, b)
              if WIN_EXISTS(b) then return nil, "File exists" end
              if WIN_FAIL_INSTALL and a == WIN_TMP_PATH and b == WIN_TARGET_PATH then
                return nil, "simulated install failure"
              end
              return REAL_RENAME(a, b)
            end
            """
        )
        # Second F8 must replace existing control file via backup swap.
        lua.globals().love.keypressed("f8")
        state2 = json.loads(control.read_text(encoding="utf-8"))
        self.assertEqual(state2["seq"], 2)
        self.assertFalse(state2["paused"])
        self.assertFalse(Path(str(control) + ".bak").exists())
        self.assertFalse(Path(str(control) + ".tmp").exists())

        # Third F8 with install failure: restore old destination intact.
        lua.globals().WIN_FAIL_INSTALL = True
        lua.globals().love.keypressed("f8")
        state_fail = json.loads(control.read_text(encoding="utf-8"))
        self.assertEqual(state_fail["seq"], 2)
        self.assertFalse(state_fail["paused"])
        self.assertFalse(Path(str(control) + ".bak").exists())
        self.assertFalse(Path(str(control) + ".tmp").exists())

        # Recovery: next F8 updates again and toggles values/seq.
        lua.globals().WIN_FAIL_INSTALL = False
        lua.globals().love.keypressed("f8")
        lua.globals().love.keypressed("f8")
        state_recovered = json.loads(control.read_text(encoding="utf-8"))
        self.assertEqual(state_recovered["seq"], 5)
        self.assertTrue(state_recovered["paused"])
        self.assertFalse(Path(str(control) + ".bak").exists())

    def test_hud_control_transient_install_retry_avoids_restore_gap(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fsd_hud_retry_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        lua, _hud = _load_hud_lua_real(tmp)
        control = tmp / "fsd_hud_control.json"

        lua.globals().love.keypressed("f8")
        self.assertEqual(json.loads(control.read_text(encoding="utf-8"))["seq"], 1)
        lua.globals().WIN_TMP_PATH = str(control) + ".tmp"
        lua.globals().WIN_TARGET_PATH = str(control)
        lua.globals().WIN_BACKUP_PATH = str(control) + ".bak"
        lua.execute(
            r"""
            REAL_RENAME = os.rename
            WIN_FAIL_INSTALL_ONCE = true
            WIN_RESTORE_COUNT = 0
            WIN_INSTALL_ATTEMPTS = 0
            function WIN_EXISTS(p)
              local fh = io.open(p, "rb")
              if fh then fh:close(); return true end
              return false
            end
            os.rename = function(a, b)
              if WIN_EXISTS(b) then return nil, "File exists" end
              if a == WIN_BACKUP_PATH and b == WIN_TARGET_PATH then
                WIN_RESTORE_COUNT = WIN_RESTORE_COUNT + 1
              end
              if a == WIN_TMP_PATH and b == WIN_TARGET_PATH then
                WIN_INSTALL_ATTEMPTS = WIN_INSTALL_ATTEMPTS + 1
                if WIN_FAIL_INSTALL_ONCE then
                  WIN_FAIL_INSTALL_ONCE = false
                  return nil, "transient lock"
                end
              end
              return REAL_RENAME(a, b)
            end
            """
        )
        lua.globals().love.keypressed("f8")
        state = json.loads(control.read_text(encoding="utf-8"))
        self.assertEqual(state["seq"], 2)
        self.assertFalse(state["paused"])
        # The transient tmp install failure retried immediately without
        # restoring the old target first (minimized missing-target window).
        self.assertEqual(int(lua.globals().WIN_INSTALL_ATTEMPTS), 2)
        self.assertEqual(int(lua.globals().WIN_RESTORE_COUNT), 0)
        self.assertFalse(Path(str(control) + ".bak").exists())
        self.assertFalse(Path(str(control) + ".tmp").exists())

    def test_is_complete_json_object_byte_parser_and_direct_json_decode(self) -> None:
        source = HUD_LUA.read_text(encoding="utf-8")
        parser_block = source[
            source.index("local function is_complete_json_object(text)") : source.index(
                "-- Safe JSON parser supporting flat keys"
            )
        ]
        self.assertIn("string.byte", parser_block)
        self.assertNotIn(":sub(", parser_block)

        lua = _load_hud_lua()
        path = "M:/hud/fsd_hud_state.json"

        def parse(content: str) -> Any:
            lua.globals().MOCK_FILES[path] = content
            fn = lua.eval(
                "function() return BalatroFSD_HUD._read_json_file('fsd_hud_state.json') end"
            )
            return fn()

        # Manual parser path (json == nil) must keep rejecting partial/malformed
        # objects while parsing rich HUD arrays/strings.
        valid = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": 123,
                "p_win": 0.75,
                "ante": 2,
                "round": 3,
                "target_indices": [0, 2],
                "recent_actions": ["Play Ace", 'Discard "x"'],
                "top_candidates": [{"label": "Play", "prob": 0.8}],
                "paused": True,
            }
        )
        parsed = parse(valid)
        self.assertEqual(parsed["status"], "RUNNING")
        self.assertEqual(parsed["target_indices"][2], 2)
        self.assertEqual(parsed["recent_actions"][2], 'Discard "x"')
        self.assertAlmostEqual(float(parsed["top_candidates"][1]["prob"]), 0.8)
        self.assertTrue(parsed["paused"])
        for bad in (
            "",
            "[]",
            '{"status":"RUNNING"',
            '{"status":"RUNNING"}garbage',
            '{"status":"RUNNING",}',
            '{"status":}',
            '{"a":[1,2}',
            '{"a":"line\nbreak"}',
        ):
            self.assertIsNone(parse(bad), bad)

        # When a JSON module with decode is present, parse_json_flat decodes
        # directly without the byte scanner.
        lua.execute(
            """
            DECODE_CALLS = 0
            json = {
              decode = function(s)
                DECODE_CALLS = DECODE_CALLS + 1
                return {
                  status = "RUNNING", updated_at = 456, p_win = 0.6,
                  ante = 4, round = 5, step = 9,
                }
              end,
            }
            """
        )
        decoded = parse('{"status":"IGNORED"}')
        self.assertEqual(decoded["status"], "RUNNING")
        self.assertEqual(int(decoded["step"]), 9)
        self.assertEqual(int(lua.globals().DECODE_CALLS), 1)


class LiveRecoveryAndOutcomeFixTest(unittest.TestCase):
    def test_skip_pack_uses_5s_timeout_and_recovers_on_blind_select(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _pack_case,
        )

        _load_cli_module()
        pack_gs = _pack_case()[0]
        blind_gs = _base_gamestate(
            state="BLIND_SELECT", blinds=_blinds(small_status="SELECT")
        )
        calls = {"gamestate": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(pack_gs if calls["gamestate"] == 1 else blind_gs)
            if method in ("pack", "select"):
                return {"ok": True}
            return {"ok": True}

        class _PackPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                action = (
                    ["SkipPack"]
                    if snapshot.get("phase") == "pack_opening"
                    else ["SelectBlind"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        observed = {"pack_timeouts": [], "pack_calls": 0}

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed["pack_calls"] += 1
                    observed["pack_timeouts"].append(kwargs.get("timeout"))
                    if (
                        isinstance(params, Mapping)
                        and params.get("skip") is True
                        and observed["pack_calls"] == 1
                    ):
                        raise mod.BalatroBotTransportError(
                            "timeout calling balatrobot method 'pack'"
                        )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=2,
                timeout_s="30.0",
                policy_cls=_PackPolicy,
                patch_cli=patch_call,
            )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(observed["pack_timeouts"], [5.0])
        self.assertIn("auto-recovered", combined)
        self.assertGreaterEqual(calls["gamestate"], 3)

    def test_normal_pack_pick_uses_bounded_metadata_less_timeout(self) -> None:
        from tests.unit.test_balatrobot_adapter import _pack_case

        cli = _load_cli_module()
        pack_gs = _pack_case()[0]

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(pack_gs)
            return {"ok": True}

        class _PickPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, _snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PickPackCard", 0, None],
                    proposals=[],
                    p_win=0.5,
                )

        observed: list[Any] = []

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed.append(kwargs.get("timeout"))
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=1,
                timeout_s="30.0",
                policy_cls=_PickPolicy,
                patch_cli=patch_call,
            )
        self.assertEqual(code, 0, out + err)
        # Metadata-less (fsd_meta=None) mode caps action RPC waits safely
        # below the configured --timeout-s.
        self.assertEqual(observed, [cli.NO_META_ACTION_RPC_TIMEOUT_S])
        self.assertLess(observed[0], 30.0)

    def test_play_transport_timeout_recovers_advanced_state(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _hand_cards_from_fixture,
        )

        _load_cli_module()
        hand_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        eval_gs = _base_gamestate(
            state="ROUND_EVAL",
            hand=[],
            blinds=_blinds(small_status="CURRENT"),
        )
        calls = {"gamestate": 0, "play_attempts": 0, "cash_out": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(hand_gs if calls["gamestate"] == 1 else eval_gs)
            if method == "play":
                return {"ok": True}
            if method == "cash_out":
                calls["cash_out"] += 1
                return {"ok": True}
            return {"ok": True}

        class _PlayPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                action = (
                    ["PlayHand", [0, 1]]
                    if snapshot.get("phase") == "selecting_hand"
                    else ["CashOut"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call
            failed = {"once": False}

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "play":
                    calls["play_attempts"] += 1
                    if not failed["once"]:
                        failed["once"] = True
                        raise mod.BalatroBotTransportError(
                            "timeout calling balatrobot method 'play'"
                        )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                _load_cli_module(), "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0
            ),
        ):
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=2,
                timeout_s="30.0",
                policy_cls=_PlayPolicy,
                patch_cli=patch_call,
            )
        combined = out + err
        self.assertEqual(code, 1, combined)
        self.assertNotIn("auto-recovered", combined)
        self.assertIn("action transport failed", combined)
        self.assertIn("action transport recovery failed", combined)
        self.assertEqual(calls["play_attempts"], 1)
        self.assertEqual(calls["cash_out"], 0)
        self.assertGreaterEqual(calls["gamestate"], 3)

    def test_action_transport_consecutive_recovery_failure_exits_safely(self) -> None:
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _hand_cards_from_fixture,
        )

        _load_cli_module()
        hand_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        calls = {"gamestate_total": 0, "recovery_gamestate": 0, "play": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(hand_gs)
            return {"ok": True}

        class _PlayPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, _snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PlayHand", [0, 1]],
                    proposals=[],
                    p_win=0.5,
                )

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "play":
                    calls["play"] += 1
                    raise mod.BalatroBotTransportError("timeout play")
                if method == "gamestate":
                    calls["gamestate_total"] += 1
                    if calls["gamestate_total"] >= 2:
                        calls["recovery_gamestate"] += 1
                        raise mod.BalatroBotTransportError("timeout gamestate")
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=1,
                timeout_s="30.0",
                policy_cls=_PlayPolicy,
                patch_cli=patch_call,
            )
        combined = out + err
        self.assertEqual(code, 1, combined)
        self.assertEqual(calls["play"], 1)
        self.assertEqual(calls["recovery_gamestate"], 3)
        self.assertIn("recovery failed after 3 attempt(s)", combined)

    def test_ante8_to_endless_logs_single_win_across_repeats_and_game_won(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _blinds,
            _hand_cards_from_fixture,
        )

        class _EndlessFlowPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snap: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                phase = snap.get("phase")
                if phase == "shop":
                    action = ["NextRound"]
                elif phase == "blind_select":
                    action = ["SelectBlind"]
                else:
                    action = ["PlayHand", [0]]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        _load_cli_module()
        ante8 = _base_gamestate(
            state="SHOP",
            ante_num=8,
            round_num=1,
            blinds=_blinds(small_status="DEFEATED"),
        )
        ante9_blind = _base_gamestate(
            state="BLIND_SELECT",
            ante_num=9,
            round_num=1,
            blinds=_blinds(small_status="SELECT"),
        )
        ante9_hand = _base_gamestate(
            state="SELECTING_HAND",
            ante_num=9,
            round_num=1,
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        game_won = _base_gamestate(
            state="GAME_WON",
            ante_num=9,
            round_num=1,
            blinds=_blinds(small_status="DEFEATED"),
        )
        game_won["won"] = True
        states = [ante8, ante9_blind, ante9_hand, game_won]
        calls = {"gamestate": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                idx = min(calls["gamestate"], len(states) - 1)
                calls["gamestate"] += 1
                return copy.deepcopy(states[idx])
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", log_dir):
                code, out, err = AgentPerfFixTest._run_agent(
                    self,
                    handler,
                    ["--hud-dir", str(Path(tmp) / "hud")],
                    max_steps=4,
                    policy_cls=_EndlessFlowPolicy,
                )
            files = sorted(log_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, out + err)
            records = [
                json.loads(line)
                for line in files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        combined = out + err
        self.assertEqual(code, 0, combined)
        outcomes = [
            r
            for r in records
            if r.get("event") == "game_over" and r.get("result") == "WIN"
        ]
        self.assertEqual(len(outcomes), 1, records)
        win = outcomes[0]
        self.assertEqual(win["wins"], 1)
        self.assertIsNotNone(win.get("preceding_state"))
        self.assertEqual(win["preceding_state"]["ante"], 8)
        self.assertEqual(win["preceding_state"]["phase"], "shop")
        self.assertIn("Ante 8 cleared -> Endless", combined)
        self.assertIn("duplicate win terminal suppressed", combined)

    def test_stale_lock_auto_reclaims_live_pid_rejects_and_exception_releases(self) -> None:
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _blinds

        cli = _load_cli_module()
        self.assertFalse(cli._is_pid_alive(99999999))
        self.assertTrue(cli._is_pid_alive(os.getppid()))

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return _base_gamestate(
                    state="SHOP", blinds=_blinds(small_status="DEFEATED")
                )
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            lock_path.write_text(
                json.dumps({"pid": 99999999, "started_at": 1.0}),
                encoding="utf-8",
            )
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                [
                    "--single-instance-lock",
                    str(lock_path),
                    "--dry-run",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
                max_steps=1,
            )
            self.assertEqual(code, 0, out + err)
            self.assertIn("reclaiming stale lock", err)
            self.assertFalse(lock_path.exists())

            # Live PID duplicate is still rejected without touching the owner lock.
            live_pid = os.getppid()
            lock_path.write_text(
                json.dumps({"pid": live_pid, "started_at": 2.0}),
                encoding="utf-8",
            )
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                dup_code = cli.run_agent(
                    [
                        "--checkpoint",
                        "dummy.pt",
                        "--single-instance-lock",
                        str(lock_path),
                    ]
                )
            self.assertEqual(dup_code, 0)
            self.assertIn("another instance holds lock", out_buf.getvalue())
            self.assertEqual(
                json.loads(lock_path.read_text(encoding="utf-8"))["pid"], live_pid
            )
            lock_path.unlink()

            # Any exception path still releases the acquired lock via finally.
            out_buf2 = io.StringIO()
            err_buf2 = io.StringIO()
            with (
                mock.patch.object(
                    cli, "_run_agent_locked", side_effect=RuntimeError("boom")
                ),
                contextlib.redirect_stdout(out_buf2),
                contextlib.redirect_stderr(err_buf2),
            ):
                err_code = cli.run_agent(
                    [
                        "--checkpoint",
                        "dummy.pt",
                        "--single-instance-lock",
                        str(lock_path),
                    ]
                )
            self.assertEqual(err_code, 1)
            self.assertFalse(lock_path.exists())

    def test_skip_pack_timeout_never_resends_when_state_unchanged(self) -> None:
        from tests.unit.test_balatrobot_adapter import _pack_case

        pack_gs = _pack_case()[0]

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                # Pack state stays pack_opening after the timed-out SkipPack.
                return copy.deepcopy(pack_gs)
            if method in ("pack", "select"):
                return {"ok": True}
            return {"ok": True}

        class _PackPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                action = (
                    ["SkipPack"]
                    if snapshot.get("phase") == "pack_opening"
                    else ["SelectBlind"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        observed = {"pack_timeouts": [], "pack_calls": 0}

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed["pack_calls"] += 1
                    observed["pack_timeouts"].append(kwargs.get("timeout"))
                    if observed["pack_calls"] == 1:
                        raise mod.BalatroBotTransportError(
                            "timeout calling balatrobot method 'pack'"
                        )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=1,
                timeout_s="30.0",
                policy_cls=_PackPolicy,
                patch_cli=patch_call,
            )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(observed["pack_calls"], 1)
        self.assertEqual(observed["pack_timeouts"], [5.0])
        self.assertIn("refusing to resend mutating pack RPC", combined)
        self.assertIn("read-only", combined)
        self.assertNotIn("bounded retry", combined)
        self.assertNotIn("exiting safely", combined)

    def test_skip_pack_timeout_reconcile_exhaustion_is_bounded(self) -> None:
        from tests.unit.test_balatrobot_adapter import _pack_case

        pack_gs = _pack_case()[0]

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(pack_gs)
            if method in ("pack", "select"):
                return {"ok": True}
            return {"ok": True}

        class _PackPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["SkipPack"],
                    proposals=[],
                    p_win=0.5,
                )

        observed = {"pack_calls": 0, "pack_timeouts": []}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda _s: None)
            )
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed["pack_calls"] += 1
                    observed["pack_timeouts"].append(kwargs.get("timeout"))
                    raise mod.BalatroBotTransportError(
                        "timeout calling balatrobot method 'pack'"
                    )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = AgentPerfFixTest._run_agent(
                self,
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=0,
                timeout_s="30.0",
                policy_cls=_PackPolicy,
                patch_cli=patch_cli,
            )
        combined = out + err
        self.assertEqual(code, 1, combined)
        self.assertEqual(observed["pack_calls"], 1)
        self.assertEqual(observed["pack_timeouts"], [5.0])
        self.assertIn("refusing to resend mutating pack RPC", combined)
        self.assertIn(
            "exiting safely without resending mutating pack RPC", combined
        )
        self.assertNotIn("bounded retry", combined)


class LauncherConsistencyFixTest(unittest.TestCase):
    def test_start_ps1_default_single_run_and_hud_zero_shell_exporter_args(self) -> None:
        import importlib.util

        from tests.unit.test_win11_live_autolaunch import (
            CONFIG_PATH,
            REPO_A,
            _extract_ps_function,
            _run_hud_lua,
            _script_path,
        )

        start_text = (
            REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn("$AutoRestartEnabled = $false", start_text)
        self.assertIn(
            'if ($PSBoundParameters.ContainsKey("AutoRestart") -and $AutoRestart)',
            start_text,
        )
        self.assertIn("if ($NoAutoRestart)", start_text)
        self.assertNotIn("$AutoRestartEnabled = -not $NoAutoRestart", start_text)

        sync_text = (
            REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn("[int]$ExporterPort = 47830", sync_text)
        fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        self.assertIn("--exporter-port", fn)
        self.assertIn("$script:ExporterPort", fn)

        setup_path = REPO / "scripts" / "win11" / "setup_zero_shell.py"
        spec = importlib.util.spec_from_file_location(
            "setup_zero_shell_perf_fix", setup_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cfg = mod.build_hud_config(REPO)
        self.assertEqual(cfg["state_source"], "exporter")
        self.assertEqual(cfg["exporter_port"], 47830)
        vbs = mod.build_launch_vbs(cfg, r"C:\BalatroData\Roaming\Balatro\Mods\HUD")
        self.assertIn("--state-source exporter", vbs)
        self.assertIn("--exporter-port 47830", vbs)
        cfg_b = mod.build_hud_config(REPO, state_source="balatrobot")
        vbs_b = mod.build_launch_vbs(cfg_b, r"C:\BalatroData\Roaming\Balatro\Mods\HUD")
        self.assertIn("--state-source balatrobot", vbs_b)
        self.assertIn("--exporter-port 47830", vbs_b)

        # HUD auto-sync forwards exporter state source/port to the sync launcher.
        files = {
            CONFIG_PATH: json.dumps(
                {
                    "repo_dir": REPO_A,
                    "auto_launch": True,
                    "state_source": "exporter",
                    "exporter_port": 47831,
                }
            ),
            _script_path(REPO_A): "-- launcher script",
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=files,
            windows=True,
        )
        self.assertEqual(len(res["launches"]), 1, res)
        cmd = res["launches"][0]
        self.assertIn("wscript.exe //B //Nologo", cmd)
        self.assertIn("launch_auto_sync.vbs", cmd)
        res_log = res["logs"].get(
            r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD\fsd_hud_launch.log", ""
        )
        self.assertIn('-StateSource "exporter"', res_log)
        self.assertIn("-ExporterPort 47831", res_log)

        files_b = {
            CONFIG_PATH: json.dumps(
                {
                    "repo_dir": REPO_A,
                    "auto_launch": True,
                    "state_source": "balatrobot",
                }
            ),
            _script_path(REPO_A): "-- launcher script",
        }
        res_b = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=files_b,
            windows=True,
        )
        self.assertEqual(len(res_b["launches"]), 1, res_b)
        cmd_b = res_b["launches"][0]
        self.assertIn("launch_auto_sync.vbs", cmd_b)
        res_b_log = res_b["logs"].get(
            r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD\fsd_hud_launch.log", ""
        )
        self.assertIn('-StateSource "balatrobot"', res_b_log)
        self.assertIn("-ExporterPort 47830", res_b_log)
        self.assertIn("-NoAutoRestart", res_b_log)
        self.assertNotIn("-AutoRestart", res_b_log.replace("-NoAutoRestart", ""))

        # HUD F10 fallback direct launcher passes exporter flags consistently.
        fallback_cfg = {
            "repo_dir": REPO_A,
            "pythonw_exe": "pythonw.exe",
            "checkpoint": "ckpt.pt",
            "url": "http://127.0.0.1:12346",
            "device": "cpu",
            "delay_ms": 400,
            "deck": "RED",
            "stake": "WHITE",
            "auto_launch": True,
            "state_source": "exporter",
            "exporter_port": 47832,
        }
        res_fb = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: json.dumps(fallback_cfg)},
            windows=True,
        )
        launch = res_fb["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(true) end"
        )
        launch()
        fb_launches = res_fb["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(fb_launches), 1)
        fb_cmd = str(fb_launches[1])
        self.assertIn("wscript.exe //B //Nologo", fb_cmd)
        self.assertIn("launch_agent_direct.vbs", fb_cmd)
        fb_helper_path = (
            r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD\launch_agent_direct.vbs"
        )
        fb_logs_table = res_fb["lua"].globals().MOCK_LOGS
        fb_entries = fb_logs_table[fb_helper_path]
        fb_helper = "".join(
            str(fb_entries[i]) for i in range(1, len(fb_entries) + 1)
        )
        self.assertIn("--state-source exporter", fb_helper)
        self.assertIn("--exporter-port 47832", fb_helper)


if __name__ == "__main__":
    unittest.main()
