"""CPU-only regression tests for Windows 11 live exporter/PIMC/restart fixes."""

from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    BalatroBotRPCError,
    BalatroBotTransportError,
    StateTranslator,
)
from balatro_fsd.bridge.companion_stream import write_atomic_json
from balatro_fsd.bridge.live_state_source import (
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateSource,
    LiveStateUnavailableError,
    default_exporter_fallback_path,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from balatro_fsd.strategy.combat_physics import (
    build_physics_summary_py,
    build_play_subsets_py,
    estimate_boss_impact_py,
)
from balatro_fsd.strategy.joker_reorder import compute_joker_reorder
from tests.unit.test_lua_companion_exporter import _make_g, _mock_card

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
LUA_PATH = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
FIXTURE_SHOP = REPO / "tests" / "fixtures" / "player_view" / "player_view_shop.json"
HAS_LUPA = LuaRuntime is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _load_view() -> dict[str, Any]:
    return json.loads(FIXTURE_SHOP.read_text(encoding="utf-8"))


def _blind_view(view: dict[str, Any] | None = None) -> dict[str, Any]:
    item = copy.deepcopy(view if view is not None else _load_view())
    item["phase"] = "blind_select"
    item["shop"] = None
    item["game"]["blind_on_deck"] = "Small"
    item["game"]["ante"] = 1
    item["game"]["round"] = 1
    item["blinds"]["Small"]["state"] = "Select"
    return item


def _send_tcp_view(port: int, view: dict[str, Any]) -> None:
    payload = (json.dumps(view, separators=(",", ":")) + "\n").encode("utf-8")
    for _ in range(300):
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=0.2)
        except OSError:
            time.sleep(0.01)
            continue
        try:
            sock.sendall(payload)
            time.sleep(0.05)
        finally:
            sock.close()
        return


class _FakeClient:
    def __init__(self, gamestate: dict[str, Any] | None = None) -> None:
        self.gamestate_value = gamestate if gamestate is not None else {"state": "SHOP"}
        self.calls: list[tuple[str, Any]] = []

    def check_health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        self.calls.append(("gamestate", None))
        return copy.deepcopy(self.gamestate_value)

    def call(self, method: str, params: Any = None) -> Any:
        self.calls.append((method, params))
        return {"ok": True}


def _load_lua_exporter():
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(
        r'''
        MOCK_CALLS = {}
        MOCK_CONNECT_MODE = "ok"
        MOCK_SEND_MODE = "ok"
        MOCK_SELECT_READY = false
        local function record(row)
            table.insert(MOCK_CALLS, row)
        end
        package.loaded["socket"] = {
          tcp = function()
            local sock = {}
            function sock:settimeout(t)
              record({"settimeout", t})
            end
            function sock:connect(host, port)
              record({"connect", host, port})
              if MOCK_CONNECT_MODE == "fail" then
                return nil, "connection refused"
              end
              if MOCK_CONNECT_MODE == "pending" then
                return nil, "timeout"
              end
              self.connected = true
              return 1
            end
            function sock:send(data)
              record({"send", data})
              if MOCK_SEND_MODE == "fail" then
                return nil, "closed"
              end
              if MOCK_SEND_MODE == "pending" then
                return nil, "timeout"
              end
              return #data
            end
            function sock:close()
              record({"close"})
            end
            return sock
          end,
          select = function(_recvt, sendt, _timeout)
            local writable = {}
            if MOCK_SELECT_READY then
              writable[1] = sendt[1]
            end
            return {}, writable
          end,
        }
        '''
    )
    source = LUA_PATH.read_text(encoding="utf-8")
    fn = lua.eval(
        "function(src) local f, err = load(src, 'BalatroFSD_Exporter.lua'); "
        "if not f then return false, err end; local mod = f(); return true, mod end"
    )
    ok, result = fn(source)
    if not ok:
        raise AssertionError(f"Lua exporter failed to load: {result}")
    return lua, lua.globals().BalatroFSD_Exporter


def _lua_table(lua: Any, value: Any) -> Any:
    if isinstance(value, dict):
        table = lua.table()
        for key, item in value.items():
            if item is not None:
                table[key] = _lua_table(lua, item)
        return table
    if isinstance(value, (list, tuple)):
        table = lua.table()
        for index, item in enumerate(value, 1):
            if item is not None:
                table[index] = _lua_table(lua, item)
        return table
    return value


def _lua_calls(lua: Any) -> list[list[Any]]:
    out: list[list[Any]] = []
    table = lua.globals().MOCK_CALLS
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append([row[i] for i in range(1, len(row) + 1)])
    return out


def _configure_exporter(lua: Any, exporter: Any, opts: dict[str, Any]) -> None:
    exporter.configure(_lua_table(lua, opts))


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class LuaExporterTransportFixTest(unittest.TestCase):
    def test_nonblocking_settimeout_zero_and_default_reconnect_backoff(self) -> None:
        lua, exporter = _load_lua_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_lua_nb_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "player_view.json"
        _configure_exporter(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
            },
        )
        # Default reconnect backoff is 1-2 seconds, not the old 0.5s.
        default_backoff = float(exporter.DEFAULT_RECONNECT_BACKOFF_S)
        self.assertGreaterEqual(default_backoff, 1.0)
        self.assertLessEqual(default_backoff, 2.0)
        self.assertAlmostEqual(float(exporter.config.reconnect_backoff_s), default_backoff)

        lua.globals().G = _lua_table(lua, _make_g("blind_select", deck=[]))
        ok, _payload = exporter.push_once(None, 0.0)
        self.assertTrue(ok)
        calls = _lua_calls(lua)
        settimeouts = [c for c in calls if c[0] == "settimeout"]
        self.assertTrue(settimeouts)
        self.assertTrue(all(float(c[1]) == 0.0 for c in settimeouts))

        # Failed connect: fallback write succeeds, reconnect suppressed 1-2s.
        exporter.reset()
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'fail'")
        _configure_exporter(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
            },
        )
        ok_fail, _ = exporter.push_once(None, 10.0)
        self.assertTrue(ok_fail)
        self.assertTrue(fallback.exists())
        connects = [c for c in _lua_calls(lua) if c[0] == "connect"]
        self.assertEqual(len(connects), 1)
        lua.execute("MOCK_CONNECT_MODE = 'ok'")
        # Mid-backoff call must not reconnect yet.
        ok_mid, _ = exporter.push_once(None, 10.0 + default_backoff * 0.5)
        self.assertTrue(ok_mid)
        connects_mid = [c for c in _lua_calls(lua) if c[0] == "connect"]
        self.assertEqual(len(connects_mid), 1)
        ok_after, _ = exporter.push_once(None, 10.0 + default_backoff + 0.01)
        self.assertTrue(ok_after)
        connects_after = [c for c in _lua_calls(lua) if c[0] == "connect"]
        self.assertEqual(len(connects_after), 2)

    def test_phase_transition_bypasses_throttle_and_refreshes_tcp_and_fallback(self) -> None:
        lua, exporter = _load_lua_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_lua_phase_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "player_view.json"
        _configure_exporter(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 5.0,
                "reconnect_backoff_s": 0.0,
            },
        )
        lua.globals().G = _lua_table(lua, _make_g("blind_select", deck=[]))
        self.assertTrue(exporter.tick(None, 1.0))
        lua.execute("MOCK_CALLS = {}")

        small = _mock_card(
            "c_base",
            sort_id=10,
            set_name="Default",
            suit="Hearts",
            rank="Ace",
            card_key="H_A",
        )
        blind_small = {
            "config": {
                "blind": {
                    "key": "bl_small",
                    "name": "Small Blind",
                    "mult": 1,
                    "dollars": 3,
                }
            },
            "chips": 300,
            "mult": 1,
            "dollars": 3,
            "boss": False,
            "disabled": False,
        }
        hand_g = _make_g("selecting_hand", hand=[small], blind=blind_small, deck=[])
        lua.globals().G = _lua_table(lua, hand_g)
        # Phase transitions bypass the 5s throttle, but still honor the >=0.1s
        # minimum urgent cap so failures cannot spin every frame.
        self.assertFalse(exporter.tick(None, 1.05))
        self.assertTrue(exporter.tick(None, 1.15))
        sends = [c for c in _lua_calls(lua) if c[0] == "send"]
        self.assertEqual(len(sends), 1)
        wire = json.loads(sends[0][1][:-1])
        self.assertEqual(wire["phase"], "selecting_hand")
        self.assertTrue(fallback.exists())
        fallback_view = json.loads(fallback.read_text(encoding="utf-8"))
        self.assertEqual(fallback_view["phase"], "selecting_hand")
        self.assertEqual(len(fallback_view["hand"]), 1)
        self.assertEqual(fallback_view["hand"][0]["front"], "H_A")

    def test_existing_stale_fallback_file_refreshed_on_first_tcp_state(self) -> None:
        lua, exporter = _load_lua_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_lua_refresh_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "player_view.json"
        write_atomic_json(fallback, _blind_view())
        _configure_exporter(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 0.0,
            },
        )
        lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
        ok, _ = exporter.push_once(None, 0.0)
        self.assertTrue(ok)
        self.assertEqual(json.loads(fallback.read_text(encoding="utf-8"))["phase"], "shop")

    def test_pending_nonblocking_connect_flushes_without_blocking_or_duplicate(self) -> None:
        lua, exporter = _load_lua_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_lua_pending_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "player_view.json"
        lua.execute("MOCK_CALLS = {}; MOCK_CONNECT_MODE = 'pending'; MOCK_SELECT_READY = false")
        _configure_exporter(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0.0,
                "reconnect_backoff_s": 1.0,
            },
        )
        lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
        ok, _ = exporter.push_once(None, 0.0)
        self.assertTrue(ok)
        self.assertTrue(fallback.exists())
        calls = _lua_calls(lua)
        self.assertEqual(len([c for c in calls if c[0] == "connect"]), 1)
        self.assertEqual(len([c for c in calls if c[0] == "send"]), 0)
        self.assertTrue(all(float(c[1]) == 0.0 for c in calls if c[0] == "settimeout"))

        lua.execute("MOCK_SELECT_READY = true")
        exporter.tick(None, 0.05)
        calls_after = _lua_calls(lua)
        self.assertEqual(len([c for c in calls_after if c[0] == "connect"]), 1)
        sends = [c for c in calls_after if c[0] == "send"]
        self.assertEqual(len(sends), 1)
        self.assertEqual(json.loads(sends[0][1][:-1])["phase"], "shop")


class LiveStateFreshnessFixTest(unittest.TestCase):
    def test_stale_fallback_file_does_not_overwrite_newer_balatrobot_phase(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fsd_stale_fallback_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "fsd_player_view.json"
        write_atomic_json(fallback, _blind_view())
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertIn("stale", sample.fallback_reason or "")
        self.assertIn("blind_select", sample.fallback_reason or "")
        self.assertIn("selecting_hand", sample.fallback_reason or "")
        self.assertEqual(sample.gamestate["state"], "SELECTING_HAND")
        self.assertIsNone(sample.player_view)
        self.assertEqual(source.fallback_count, 1)
        self.assertEqual(source.exporter_count, 0)
        self.assertIsNone(source.latest_player_view)
        # One RPC fetch was reused for both validation and fallback state.
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertTrue(any("stale" in entry for entry in logs), logs)

    def test_stale_fallback_without_balatrobot_fallback_raises_safely(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fsd_stale_nofb_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "fsd_player_view.json"
        write_atomic_json(fallback, _blind_view())
        client = _FakeClient({"state": "SELECTING_HAND"})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=False,
        )
        self.addCleanup(source.close)
        with self.assertRaises(LiveStateUnavailableError):
            source.fetch()

    def test_fresh_fallback_file_and_valid_tcp_frame_are_accepted(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="fsd_fresh_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        fallback = tmp / "fsd_player_view.json"
        write_atomic_json(fallback, _load_view())
        client = _FakeClient({"state": "SHOP", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=1.0,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(sample.snapshot["phase"], "shop")
        self.assertIsNotNone(sample.player_view)
        assert sample.player_view is not None
        self.assertEqual(sample.player_view["phase"], "shop")
        self.assertEqual(source.latest_player_view["phase"], "shop")
        self.assertEqual(client.calls, [("gamestate", None)])

        # TCP frame newer than a cached older BalatroBot state is not rejected.
        port = _free_port()
        tcp_client = _FakeClient({"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1})
        tcp_source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=tcp_client,
            exporter_port=port,
            exporter_receive_timeout_s=2.0,
        )
        self.addCleanup(tcp_source.close)
        # Seed a cached RPC reference through a first miss/fallback.
        first = tcp_source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_BALATROBOT)
        hand_view = _load_view()
        hand_view["phase"] = "selecting_hand"
        sender = threading.Thread(target=_send_tcp_view, args=(port, hand_view), daemon=True)
        sender.start()
        second = tcp_source.fetch()
        sender.join(timeout=2.0)
        self.assertEqual(second.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(second.snapshot["phase"], "selecting_hand")
        self.assertEqual(tcp_source.exporter_count, 1)

    def test_windows_default_fallback_path_and_explicit_override(self) -> None:
        appdata = os.path.join(tempfile.gettempdir(), "fsd_appdata_test")
        expected = (
            Path(appdata)
            / "Balatro"
            / "Mods"
            / "BalatroFSD_Exporter"
            / "fsd_player_view.json"
        )
        self.assertEqual(
            default_exporter_fallback_path(
                env={"APPDATA": appdata}, platform_name="win32"
            ),
            expected,
        )
        self.assertIsNone(
            default_exporter_fallback_path(env={"APPDATA": appdata}, platform_name="darwin")
        )
        self.assertIsNone(
            default_exporter_fallback_path(env={"APPDATA": ""}, platform_name="win32")
        )
        self.assertIsNone(default_exporter_fallback_path(env={}, platform_name="win32"))

        with mock.patch.dict(os.environ, {"APPDATA": appdata}, clear=False):
            auto = LiveStateSource(
                state_source=STATE_SOURCE_EXPORTER,
                exporter_port=0,
                exporter_receive_timeout_s=0.05,
            )
            self.addCleanup(auto.close)
            self.assertEqual(auto.exporter_fallback_path, expected)

            explicit_path = Path(appdata) / "custom.json"
            explicit = LiveStateSource(
                state_source=STATE_SOURCE_EXPORTER,
                exporter_port=0,
                exporter_fallback_path=explicit_path,
                exporter_receive_timeout_s=0.05,
            )
            self.addCleanup(explicit.close)
            self.assertEqual(explicit.exporter_fallback_path, explicit_path)


class GameOverRestartOrderRegressionTest(unittest.TestCase):
    def test_game_over_menu_wait_menu_then_start_order(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self) -> None:
                self.calls: list[str] = []
                self.states = ["GAME_OVER", "GAME_OVER", "MENU", "MENU"]
                self.idx = 0

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                state = self.states[min(self.idx, len(self.states) - 1)]
                self.idx += 1
                return {"state": state}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                return {"ok": True}

        client = FakeClient()
        state = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            client,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=state,
        )
        self.assertTrue(ok)
        self.assertEqual(client.calls[0], "menu")
        self.assertEqual(client.calls[-1], "start")
        self.assertGreater(client.calls.index("menu"), -1)
        self.assertLess(client.calls.index("menu"), client.calls.index("start"))
        self.assertEqual(client.calls.count("menu"), 1)
        self.assertEqual(client.calls.count("start"), 1)
        # start only after two consecutive confirmed MENU polls.
        start_idx = client.calls.index("start")
        self.assertEqual(client.calls[start_idx - 1], "gamestate")
        self.assertEqual(client.calls[start_idx - 2], "gamestate")
        self.assertEqual(client.calls.count("gamestate"), 4)

    def test_menu_invalid_state_and_timeout_never_call_start_from_game_over(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self, states: list[str], menu_error: bool = False) -> None:
                self.calls: list[str] = []
                self.states = states
                self.idx = 0
                self.menu_error = menu_error

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                if self.menu_error:
                    raise BalatroBotRPCError(
                        -32002, "still animating", {"name": "INVALID_STATE"}
                    )
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                state = self.states[min(self.idx, len(self.states) - 1)]
                self.idx += 1
                return {"state": state}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                return {"ok": True}

        recovering = FakeClient(["GAME_OVER", "MENU"], menu_error=True)
        state = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            recovering,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=1,
            menu_cooldown_s=0.0,
            transition_state=state,
        )
        self.assertTrue(ok)
        self.assertEqual(recovering.calls, ["menu", "gamestate", "gamestate", "start"])

        stuck = FakeClient(["GAME_OVER", "GAME_OVER"], menu_error=False)
        state2 = cli.TransitionState(post_start_cooldown_s=0.0)
        with self.assertRaises(BalatroBotTransportError):
            cli._restart_run(
                stuck,
                deck="RED",
                stake="WHITE",
                menu_timeout_s=0.02,
                menu_poll_s=0.005,
                menu_stable_polls=1,
                menu_cooldown_s=0.0,
                transition_state=state2,
            )
        self.assertNotIn("start", stuck.calls)
        self.assertEqual(stuck.calls[0], "menu")
        self.assertFalse(state2.transition_in_progress)


class _LocalFakePolicy:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any
    ) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["NextRound"],
            proposals=[],
            p_win=0.5,
        )


class LivePimcExporterWiringTest(unittest.TestCase):
    def _run_agent_with_exporter(
        self,
        cli: Any,
        view: dict[str, Any],
        extra_args: list[str] | None = None,
        *,
        patch_reader: bool = False,
    ) -> tuple[int, Any, str, str]:
        port = _free_port()
        client = _FakeClient({"state": "SHOP"})
        recorded: list[dict[str, Any]] = []

        class FakeController:
            def __init__(self, *, policy: Any, config: Any) -> None:
                self.policy = policy
                self.config = config
                self.enabled = True
                self.disable_reason = ""
                self.last_info: dict[str, Any] = {}

            def decide(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **kwargs: Any
            ):
                recorded.append(dict(kwargs))
                self.last_info = {"pimc_ms": 0.5, "pimc_status": "unit_test"}
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["NextRound"],
                    proposals=[],
                    p_win=0.5,
                )

        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _LocalFakePolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        sender = threading.Thread(target=_send_tcp_view, args=(port, view), daemon=True)
        sender.start()
        args = [
            "--checkpoint",
            "dummy.pt",
            "--url",
            "http://127.0.0.1:1",
            "--device",
            "cpu",
            "--mode",
            "auto",
            "--delay-ms",
            "0",
            "--max-steps",
            "1",
            "--dry-run",
            "--state-source",
            "exporter",
            "--exporter-port",
            str(port),
            "--exporter-receive-timeout-s",
            "2.0",
            "--live-pimc",
            "--live-pimc-candidates-m",
            "4",
            "--live-pimc-worlds-k",
            "4",
            "--live-pimc-budget-ms",
            "100",
            "--live-pimc-hard-deadline-ms",
            "200",
        ]
        if extra_args:
            args = [*args, *extra_args]
        stack = contextlib.ExitStack()
        with stack:
            try:
                rl_policy_module = importlib.import_module(
                    "balatro_fsd.strategy.rl_policy"
                )
                stack.enter_context(
                    mock.patch.object(
                        rl_policy_module,
                        "TokenTransformerPolicy",
                        _LocalFakePolicy,
                    )
                )
            except ImportError:
                # Lightweight environments without torch still exercise the CLI wiring.
                stack.enter_context(
                    mock.patch.dict(
                        sys.modules,
                        {"balatro_fsd.strategy.rl_policy": fake_policy_module},
                    )
                )
            stack.enter_context(
                mock.patch.object(cli, "BalatroBotRPCClient", lambda **_kw: client)
            )
            stack.enter_context(
                mock.patch(
                    "balatro_fsd.strategy.live_pimc.LivePimcController",
                    FakeController,
                )
            )
            if patch_reader:
                stack.enter_context(
                    mock.patch.object(
                        cli,
                        "_read_live_pimc_player_view",
                        side_effect=AssertionError("unexpected file read"),
                    )
                )
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            code = cli.run_agent(args)
        sender.join(timeout=2.0)
        return code, recorded, stdout.getvalue(), stderr.getvalue()

    def test_exporter_live_pimc_auto_passes_received_player_view_without_file_read(self) -> None:
        cli = _load_cli_module()
        view = _load_view()
        code, recorded, out, err = self._run_agent_with_exporter(
            cli, view, patch_reader=True
        )
        self.assertEqual(code, 0, f"out={out}\nerr={err}")
        self.assertEqual(len(recorded), 1)
        self.assertIn("player_view", recorded[0])
        self.assertNotIn("player_view_json", recorded[0])
        passed = recorded[0]["player_view"]
        self.assertIsInstance(passed, dict)
        self.assertEqual(passed["phase"], "shop")
        self.assertEqual(passed["game"]["dollars"], view["game"]["dollars"])

    def test_explicit_live_pimc_player_view_path_keeps_precedence(self) -> None:
        cli = _load_cli_module()
        exporter_view = _load_view()
        explicit_view = copy.deepcopy(exporter_view)
        explicit_view["game"]["dollars"] = 777
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "explicit_view.json"
            explicit_text = json.dumps(explicit_view, separators=(",", ":"))
            path.write_text(explicit_text, encoding="utf-8")
            code, recorded, out, err = self._run_agent_with_exporter(
                cli,
                exporter_view,
                ["--live-pimc-player-view-path", str(path)],
            )
        self.assertEqual(code, 0, f"out={out}\nerr={err}")
        self.assertEqual(len(recorded), 1)
        self.assertIn("player_view_json", recorded[0])
        self.assertNotIn("player_view", recorded[0])
        self.assertEqual(recorded[0]["player_view_json"], explicit_text)


if __name__ == "__main__":
    unittest.main()

def _raw_playing_card(
    key: str,
    suit: str,
    rank: str,
    sort_id: int,
    *,
    set_name: str = "DEFAULT",
    label: str = "Base Card",
    modifier: Any = None,
    state: Any = None,
) -> dict[str, Any]:
    return {
        "id": sort_id,
        "key": key,
        "set": set_name,
        "label": label,
        "value": {"suit": suit, "rank": rank, "effect": ""},
        "modifier": [] if modifier is None else modifier,
        "state": [] if state is None else state,
        "cost": {"sell": 1, "buy": 1},
    }


def _raw_joker(
    key: str,
    label: str,
    effect: str,
    sort_id: int,
    *,
    sell_cost: int = 4,
) -> dict[str, Any]:
    return {
        "id": sort_id,
        "key": key,
        "set": "JOKER",
        "label": label,
        "value": {"effect": effect},
        "modifier": [],
        "state": [],
        "cost": {"sell": sell_cost, "buy": sell_cost},
    }


def _raw_hands() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name in (
        "Flush Five",
        "Flush House",
        "Five of a Kind",
        "Straight Flush",
        "Four of a Kind",
        "Full House",
        "Flush",
        "Straight",
        "Three of a Kind",
        "Two Pair",
        "Pair",
        "High Card",
    ):
        rows[name] = {
            "order": 1,
            "level": 1,
            "chips": 5.0,
            "mult": 1.0,
            "played": 0,
            "played_this_round": 0,
            "example": [],
        }
    rows["Pair"].update({"level": 2, "chips": 30.0, "mult": 2.0, "played": 3})
    rows["High Card"].update({"chips": 5.0, "mult": 1.0, "played": 5})
    return rows


def _realistic_balatrobot_gamestate() -> dict[str, Any]:
    hand = [
        _raw_playing_card("S_A", "S", "A", 101),
        _raw_playing_card("H_K", "H", "K", 102),
        _raw_playing_card("D_Q", "D", "Q", 103),
        _raw_playing_card("C_J", "C", "J", 104),
        _raw_playing_card("S_T", "S", "T", 105),
        _raw_playing_card("H_9", "H", "9", 106),
        _raw_playing_card(
            "C_7",
            "C",
            "7",
            107,
            set_name="ENHANCED",
            label="Bonus Card",
            modifier={"enhancement": "BONUS"},
        ),
        _raw_playing_card(
            "D_4",
            "D",
            "4",
            108,
            set_name="ENHANCED",
            label="Stone Card",
            modifier={"enhancement": "STONE"},
        ),
    ]
    hand_keys = {c["key"] for c in hand}
    deck_cards: list[dict[str, Any]] = []
    sort_id = 200
    for suit in ("H", "D", "C", "S"):
        for rank in ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"):
            key = f"{suit}_{rank}"
            if key in hand_keys:
                continue
            sort_id += 1
            deck_cards.append(_raw_playing_card(key, suit, rank, sort_id, state={"hidden": True}))
    jokers = [
        _raw_joker(
            "j_hologram",
            "Hologram",
            "This Joker gains X0.25 Mult every time a playing card is added to "
            "your deck (Currently X1.5 Mult )",
            501,
            sell_cost=7,
        ),
        _raw_joker(
            "j_half",
            "Half Joker",
            "+20 Mult if played hand contains 3 or fewer cards",
            502,
            sell_cost=5,
        ),
        _raw_joker(
            "j_green_joker",
            "Green Joker",
            "+1 Mult per hand played -1 Mult per discard (Currently +3 Mult )",
            503,
        ),
        _raw_joker(
            "j_scary_face",
            "Scary Face",
            "Played face cards give +30 Chips when scored",
            504,
        ),
    ]
    return {
        "state": "SELECTING_HAND",
        "round_num": 4,
        "ante_num": 2,
        "money": 17,
        "won": False,
        "deck": "RED",
        "stake": "WHITE",
        "seed": "PUBLIC_ONLY_REGRESSION",
        "used_vouchers": {},
        "hands": _raw_hands(),
        "round": {
            "hands_left": 3,
            "hands_played": 1,
            "discards_left": 2,
            "discards_used": 2,
            "reroll_cost": 5,
            "chips": 123,
        },
        "blinds": {
            "small": {
                "type": "SMALL",
                "status": "CURRENT",
                "name": "Small Blind",
                "effect": "",
                "score": 800,
                "tag_name": "Handy Tag",
                "tag_effect": "",
            },
            "big": {
                "type": "BIG",
                "status": "UPCOMING",
                "name": "Big Blind",
                "effect": "",
                "score": 1200,
                "tag_name": "",
                "tag_effect": "",
            },
            "boss": {
                "type": "BOSS",
                "status": "UPCOMING",
                "name": "The Manacle",
                "effect": "-1 Hand Size",
                "score": 1600,
                "tag_name": "",
                "tag_effect": "",
            },
        },
        "jokers": {"count": len(jokers), "limit": 5, "cards": jokers},
        "consumables": {"count": 0, "limit": 2, "cards": []},
        "cards": {"count": len(deck_cards), "limit": 52, "cards": deck_cards},
        "hand": {"count": len(hand), "limit": 8, "highlighted_limit": 5, "cards": hand},
    }


class LiveObservationCollapseRegressionTest(unittest.TestCase):
    def test_realistic_white_stake_red_deck_observation_and_reorder_plausible(self) -> None:
        gamestate = _realistic_balatrobot_gamestate()
        translator = StateTranslator()
        snapshot, mask = translator.translate(gamestate)

        # Core scalar/card/poker-hand/deck fields from the real BalatroBot shape.
        self.assertEqual(snapshot["stake"], 1)
        self.assertEqual(snapshot["back"], "b_red")
        self.assertEqual(snapshot["ante"], 2)
        self.assertEqual(snapshot["round"], 4)
        self.assertEqual(snapshot["chips"], 123.0)
        self.assertEqual(snapshot["blind_chips"], 800.0)
        self.assertEqual(snapshot["blind"]["key"], "bl_small")
        self.assertEqual(len(snapshot["hand"]), 8)
        self.assertEqual(snapshot["hand"][0]["rank"], "Ace")
        self.assertEqual(snapshot["hand"][0]["suit"], "Spades")
        self.assertEqual(snapshot["hand"][4]["rank"], "10")  # BalatroBot rank "T"
        self.assertEqual(snapshot["hand"][4]["suit"], "Spades")
        self.assertEqual(snapshot["hand"][6]["enhancement"], "m_bonus")
        self.assertEqual(snapshot["hand"][6]["base_chips"], 37.0)  # 7 + Bonus +30
        self.assertEqual(snapshot["hand"][7]["enhancement"], "m_stone")
        self.assertIsNone(snapshot["hand"][7]["rank"])
        self.assertEqual(snapshot["hand"][7]["base_chips"], 50.0)
        pair = next(h for h in snapshot["poker_hands"] if h["name"] == "Pair")
        self.assertEqual(
            (pair["level"], pair["chips"], pair["mult"], pair["played"]),
            (2, 30.0, 2.0, 3),
        )
        self.assertEqual(snapshot["deck_remaining"], 44)
        self.assertEqual(snapshot["deck_total"], 52)
        ds = snapshot["deck_summary"]
        self.assertEqual(ds["suit_counts"], [13, 13, 13, 13])
        self.assertEqual(ds["face_cards"], 12)
        self.assertEqual(ds["aces"], 4)
        self.assertEqual(ds["full_deck_rank_counts"], [4] * 13)
        self.assertEqual(sum(ds["remaining_suit_counts"]), 44)
        self.assertEqual(sum(ds["remaining_rank_counts"]), 44)
        self.assertEqual(ds["enhanced_cards"], 2)  # observed Bonus + Stone cards

        # Public joker abilities/stats are reconstructed (not zeroed) for real gamestate.
        jokers = {j["key"]: j for j in snapshot["jokers"]}
        self.assertEqual(set(jokers), {"j_hologram", "j_half", "j_green_joker", "j_scary_face"})
        self.assertEqual(jokers["j_hologram"]["x_mult_val"], 1.5)
        self.assertEqual(jokers["j_hologram"]["x_mult"], 1.5)
        self.assertTrue(jokers["j_hologram"]["is_scaling"])
        self.assertEqual(jokers["j_hologram"]["scaling_counter"], 1.5)
        self.assertEqual(jokers["j_hologram"]["extra"], 0.25)
        # Half Joker (+20 Mult only when <=3 cards are played) is evaluated
        # per PlayHand subset in combat_physics; snapshot aggregate stays neutral.
        self.assertEqual(jokers["j_half"]["mult_val"], 0.0)
        self.assertEqual(jokers["j_half"]["extra"], {"mult": 20.0, "size": 3.0})
        self.assertFalse(jokers["j_half"]["is_scaling"])
        self.assertEqual(jokers["j_green_joker"]["mult_val"], 3.0)
        self.assertEqual(jokers["j_green_joker"]["mult"], 3.0)
        self.assertTrue(jokers["j_green_joker"]["is_scaling"])
        self.assertEqual(jokers["j_green_joker"]["scaling_counter"], 3.0)
        self.assertEqual(jokers["j_scary_face"]["extra"], 30.0)
        self.assertEqual(jokers["j_scary_face"]["chips_val"], 0.0)

        # Public xMult/mult aggregate features are populated for the model encoder.
        self.assertGreaterEqual(sum(1 for j in snapshot["jokers"] if j["x_mult_val"] > 1.0), 1)
        self.assertGreaterEqual(sum(j["mult_val"] for j in snapshot["jokers"]), 3.0)

        # Joker reorder plans now produce plausible non-tiny scores.
        native_plan = compute_joker_reorder(snapshot)
        if native_plan.get("available"):
            self.assertGreater(native_plan["before_score"], 100.0, native_plan)
            self.assertLessEqual(len(native_plan["swaps"]), 4)
        arithmetic_plan = _load_cli_module().compute_arithmetic_joker_reorder(snapshot)
        self.assertTrue(arithmetic_plan["available"], arithmetic_plan)
        self.assertGreater(arithmetic_plan["before_score"], 100.0, arithmetic_plan)
        self.assertGreater(arithmetic_plan["after_score"], 100.0, arithmetic_plan)
        self.assertEqual(arithmetic_plan["target_order"][-1], 0)  # xMult last
        self.assertEqual(
            arithmetic_plan["joker_categories"],
            ["xmult", "mult", "mult", "chips"],
        )

        # Pure-Python combat physics summary is plausible and carries joker aggregates.
        play_subsets = build_play_subsets_py(snapshot, mask)
        combat = play_subsets["combat"]
        self.assertIsNotNone(combat)
        assert combat is not None
        self.assertGreater(combat["expected_score"], 100.0)
        _hint, boss_detail = estimate_boss_impact_py(snapshot)
        physics = build_physics_summary_py(
            snapshot, combat, play_subsets["summary"], boss_detail
        )
        self.assertGreater(physics[4], 0.0)  # best_score_log1p_20
        self.assertGreater(physics[23], 0.0)  # joker_agg_mult
        self.assertGreater(physics[24], 0.0)  # joker_agg_xmult


    def test_abandoned_deck_full_summary_matches_rust_no_face_40_card_deck(self) -> None:
        snapshot, _mask = StateTranslator().translate(
            {
                "state": "SELECTING_HAND",
                "deck": "ABANDONED",
                "stake": "WHITE",
            }
        )
        self.assertEqual(snapshot["back"], "b_abandoned")
        ds = snapshot["deck_summary"]
        # Rust run.rs no_faces removes only K/Q/J; A + 2..10 remain in all 4 suits.
        self.assertEqual(ds["suit_counts"], [10, 10, 10, 10])
        self.assertEqual(sum(ds["suit_counts"]), 40)
        self.assertEqual(
            ds["full_deck_rank_counts"],
            [4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 4],  # 2..10, J/Q/K=0, A=4
        )
        self.assertEqual(sum(ds["full_deck_rank_counts"]), 40)
        self.assertEqual(ds["aces"], 4)
        self.assertEqual(ds["face_cards"], 0)

    def test_public_center_metadata_handles_white_stake_static_jokers(self) -> None:
        snapshot, _mask = StateTranslator().translate(
            {
                "state": "SELECTING_HAND",
                "stake": "WHITE",
                "deck": "RED",
                "jokers": {
                    "cards": [
                        _raw_joker("j_joker", "Joker", "+4 Mult", 1),
                        _raw_joker(
                            "j_jolly",
                            "Jolly Joker",
                            "+8 Mult if played hand contains a Pair",
                            2,
                        ),
                        _raw_joker(
                            "j_odd_todd",
                            "Odd Todd",
                            "Played cards with odd rank give +31 Chips when scored",
                            3,
                        ),
                    ],
                    "limit": 5,
                },
            }
        )
        self.assertEqual(snapshot["stake"], 1)
        by_key = {j["key"]: j for j in snapshot["jokers"]}
        self.assertEqual(by_key["j_joker"]["mult_val"], 4.0)
        self.assertEqual(by_key["j_jolly"]["mult_val"], 8.0)
        self.assertEqual(by_key["j_odd_todd"]["extra"], 31.0)
        plan = _load_cli_module().compute_arithmetic_joker_reorder(snapshot)
        # Even with only jokers and no hand, unavailable is safe; with hand it is plausible.
        self.assertIsInstance(plan["available"], bool)
