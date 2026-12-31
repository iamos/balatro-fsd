"""Regression tests for the repo-owned BalatroBot viewed_back compat shim.

Reproduces the persistent Steamodded failure from coder/balatrobot#244 using the
vendored BalatroBot v1.5.2 ``start.lua`` endpoint (read-only), verifies the repo
``BalatroFSD_HUD`` shim restores ``G.GAME.viewed_back`` so a real new run starts,
and verifies bounded auto-restart suspension when the shim is unavailable.
"""

from __future__ import annotations

import contextlib
import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.live import native_updater as nu
from tests.unit.test_balatrobot_adapter import (
    _base_gamestate,
    _blinds,
    _MockRPCError,
)
from tests.unit.test_win11_ante8_cashout_logging_fixes import _read_jsonl
from tests.unit.test_win11_false_gameover_hud_fix import (
    _load_cli_module,
    _run_agent_with_cli,
)
from tests.unit.test_win11_live_autolaunch import _run_hud_lua

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
HUD_LUA_PATH = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HUD_JSON_PATH = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.json"
BALATROBOT_START_LUA = (
    REPO
    / "vendor"
    / "jackdaw-balatro"
    / "third_party"
    / "balatrobot"
    / "v1.5.2"
    / "src"
    / "lua"
    / "endpoints"
    / "start.lua"
)
HAS_LUPA = LuaRuntime is not None

_STEAMODDED_ENV_LUA = r"""
sendDebugMessage = function() end
SENT_RESPONSES = {}
G = {
  STATES = { MENU = 10, BLIND_SELECT = 1, SELECTING_HAND = 2 },
  STATE = 10,
  STAGE = 2,
  STAGES = { RUN = 2 },
  P_CENTERS = {},
  P_CENTER_POOLS = { Back = {} },
}
local deck_names = {
  { "b_red", "Red Deck" },
  { "b_blue", "Blue Deck" },
  { "b_yellow", "Yellow Deck" },
  { "b_green", "Green Deck" },
  { "b_black", "Black Deck" },
  { "b_magic", "Magic Deck" },
  { "b_nebula", "Nebula Deck" },
  { "b_ghost", "Ghost Deck" },
  { "b_abandoned", "Abandoned Deck" },
  { "b_checkered", "Checkered Deck" },
  { "b_zodiac", "Zodiac Deck" },
  { "b_painted", "Painted Deck" },
  { "b_anaglyph", "Anaglyph Deck" },
  { "b_plasma", "Plasma Deck" },
  { "b_erratic", "Erratic Deck" },
}
for _, item in ipairs(deck_names) do
  local deck = { key = item[1], name = item[2], set = "Back" }
  G.P_CENTERS[item[1]] = deck
  G.P_CENTER_POOLS.Back[#G.P_CENTER_POOLS.Back + 1] = deck
end
START_RUN_CALLS = 0
START_RUN_PARAMS = nil
SETUP_RUN_CALLS = 0
BACK_CTOR_CALLS = 0
Back = function(center)
  BACK_CTOR_CALLS = BACK_CTOR_CALLS + 1
  return {
    center = center,
    change_to = function(self, deck_data)
      self.center = deck_data
      self.changed_to = deck_data.name
    end,
  }
end
local function new_selected_back()
  return {
    effect = { center = G.P_CENTERS.b_red },
    change_to = function(self, deck_data)
      self.effect.center = deck_data
      self.changed_to = deck_data.name
    end,
  }
end
G.FUNCS = {
  setup_run = function(_)
    SETUP_RUN_CALLS = SETUP_RUN_CALLS + 1
    -- Steamodded-style reworked run select: selected_back exists, viewed_back
    -- is omitted/nil after setup_run.
    G.GAME = {
      selected_back = new_selected_back(),
      viewed_back = nil,
    }
  end,
  exit_overlay_menu = function() end,
  start_run = function(_, params)
    START_RUN_CALLS = START_RUN_CALLS + 1
    START_RUN_PARAMS = params
    G.STATE = G.STATES.BLIND_SELECT
    G.GAME.stake = params.stake
    G.GAME.blind_on_deck = "small"
    G.blind_select_opts = {
      small = { get_UIE_by_ID = function(_, _) return {} end },
    }
  end,
}
Event = function(t) return t end
G.E_MANAGER = {
  add_event = function(_, ev)
    if ev and ev.func then
      ev.func()
    end
  end,
}
BB_GAMESTATE = {
  get_gamestate = function()
    return {
      state = (G.STATE == G.STATES.MENU) and "MENU" or "BLIND_SELECT",
      deck = G.GAME and G.GAME.selected_back
        and G.GAME.selected_back.effect.center.name or nil,
      stake = G.GAME and G.GAME.stake or nil,
    }
  end,
}
send_response = function(resp)
  SENT_RESPONSES[#SENT_RESPONSES + 1] = resp
end
RPC_MENU = function()
  G.STATE = G.STATES.MENU
  return true
end
local start_chunk, start_err = load(ENDPOINT_SRC, "@src/lua/endpoints/start.lua")
assert(start_chunk, start_err)
START_ENDPOINT = start_chunk()
RPC_START = function(deck, stake)
  local ok, err = pcall(
    START_ENDPOINT.execute,
    { deck = deck, stake = stake },
    send_response
  )
  if ok then
    return true, ""
  end
  return false, tostring(err or "")
end
START_VIEW_INFO = function()
  local viewed = G.GAME and G.GAME.viewed_back
  return {
    has_viewed_back = viewed ~= nil,
    viewed_is_selected = viewed ~= nil and viewed == G.GAME.selected_back,
    viewed_changed_to = viewed and viewed.changed_to or nil,
    selected_changed_to = G.GAME and G.GAME.selected_back
      and G.GAME.selected_back.changed_to or nil,
    start_run_calls = START_RUN_CALLS,
    setup_run_calls = SETUP_RUN_CALLS,
    back_ctor_calls = BACK_CTOR_CALLS,
    state = G.STATE,
    stake = START_RUN_PARAMS and START_RUN_PARAMS.stake or nil,
    deck = G.GAME and G.GAME.selected_back
      and G.GAME.selected_back.effect.center.key or nil,
  }
end
"""


def _make_balatrobot_lua_backend(*, install_shim: bool) -> tuple[Any, Any, Any]:
    """Load real HUD mod + vendored start.lua in a Steamodded-style Lua env."""
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa Lua runtime not available")
    res = _run_hud_lua(env_vars={}, files={}, windows=False)
    lua = res["lua"]
    lua.globals().ENDPOINT_SRC = BALATROBOT_START_LUA.read_text(encoding="utf-8")
    lua.execute(_STEAMODDED_ENV_LUA)
    if install_shim:
        installed = lua.eval(
            "function() return BalatroFSD_HUD."
            "install_balatrobot_viewed_back_compat() end"
        )()
        if not installed:
            raise AssertionError("HUD compat shim did not install")
    return lua, lua.eval("function() return RPC_MENU() end"), lua.eval(
        "function(deck, stake) return RPC_START(deck, stake) end"
    )


def _active_gamestate(*, deck: str = "b_blue", stake: int = 3) -> dict[str, Any]:
    return _base_gamestate(
        state="BLIND_SELECT",
        blinds=_blinds(small_status="SELECT"),
        deck=deck,
        stake=stake,
    )


def _terminal_gamestate(*, deck: str = "b_blue", stake: int = 3) -> dict[str, Any]:
    return _base_gamestate(
        state="GAME_OVER",
        blinds=_blinds(small_status="CURRENT"),
        deck=deck,
        stake=stake,
    )


class HudViewedBackShimStaticTest(unittest.TestCase):
    def test_hud_mod_is_synced_and_manifest_version_bumped(self) -> None:
        source = HUD_LUA_PATH.read_text(encoding="utf-8")
        for needle in (
            "install_balatrobot_viewed_back_compat",
            "ensure_balatrobot_viewed_back",
            "G.FUNCS.setup_run",
            "viewed_back",
            "coder/balatrobot#244",
            "HUD.install_balatrobot_viewed_back_compat = "
            "install_balatrobot_viewed_back_compat",
        ):
            self.assertIn(needle, source)
        # Installed automatically at mod load and re-checked from love.update
        # (covers late BalatroBot/mod setup_run overrides).
        self.assertGreaterEqual(
            source.count("pcall(install_balatrobot_viewed_back_compat)"), 2
        )
        self.assertLess(
            source.index("pcall(install_balatrobot_viewed_back_compat)"),
            source.rindex("pcall(maybe_launch_auto_sync)"),
        )
        self.assertIn("BalatroFSD_HUD", nu.MOD_DIRS)
        install_text = (
            REPO / "scripts" / "win11" / "install.ps1"
        ).read_text(encoding="utf-8")
        self.assertIn('-ModFolder "BalatroFSD_HUD"', install_text)
        setup_text = (
            REPO / "scripts" / "win11" / "setup_zero_shell.py"
        ).read_text(encoding="utf-8")
        self.assertIn('repo / "mods" / "BalatroFSD_HUD"', setup_text)
        preflight_text = (
            REPO / "scripts" / "win11" / "preflight_win11.py"
        ).read_text(encoding="utf-8")
        self.assertIn('("BalatroFSD_HUD", "BalatroFSD_HUD.json")', preflight_text)
        manifest = json.loads(HUD_JSON_PATH.read_text(encoding="utf-8"))
        version = tuple(int(part) for part in str(manifest["version"]).split("."))
        self.assertGreaterEqual(version, (0, 2, 1))


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudViewedBackShimLuaTest(unittest.TestCase):
    def _info(self, lua: Any) -> dict[str, Any]:
        tbl = lua.eval("function() return START_VIEW_INFO() end")()
        return {str(k): tbl[k] for k in tbl.keys()}

    def test_vendored_start_fails_without_shim_then_succeeds_with_hud_shim(self) -> None:
        lua, _menu, rpc_start = _make_balatrobot_lua_backend(install_shim=False)
        ok, err = rpc_start("BLUE", "GREEN")
        self.assertFalse(bool(ok))
        self.assertIn("viewed_back", str(err))
        self.assertIn("start.lua:116", str(err))
        self.assertEqual(int(lua.eval("START_RUN_CALLS")), 0)
        info_before = self._info(lua)
        self.assertFalse(info_before["has_viewed_back"])

        installed = lua.eval(
            "function() return BalatroFSD_HUD."
            "install_balatrobot_viewed_back_compat() end"
        )()
        self.assertTrue(bool(installed))
        ok2, err2 = rpc_start("BLUE", "GREEN")
        self.assertTrue(bool(ok2), str(err2))
        info = self._info(lua)
        self.assertTrue(info["has_viewed_back"])
        self.assertFalse(info["viewed_is_selected"])
        self.assertEqual(info["viewed_changed_to"], "Blue Deck")
        self.assertEqual(info["selected_changed_to"], "Blue Deck")
        self.assertEqual(info["start_run_calls"], 1)
        self.assertEqual(info["setup_run_calls"], 2)
        self.assertGreaterEqual(info["back_ctor_calls"], 1)
        self.assertEqual(info["stake"], 3)
        self.assertEqual(info["deck"], "b_blue")
        self.assertEqual(str(lua.eval("SENT_RESPONSES[1].state")), "BLIND_SELECT")

    def test_hud_shim_falls_back_to_selected_back_when_back_ctor_missing(self) -> None:
        lua, _menu, rpc_start = _make_balatrobot_lua_backend(install_shim=False)
        lua.execute("Back = nil")
        installed = lua.eval(
            "function() return BalatroFSD_HUD."
            "install_balatrobot_viewed_back_compat() end"
        )()
        self.assertTrue(bool(installed))
        ok, err = rpc_start("BLUE", "WHITE")
        self.assertTrue(bool(ok), str(err))
        info = self._info(lua)
        self.assertTrue(info["has_viewed_back"])
        self.assertTrue(info["viewed_is_selected"])
        self.assertEqual(info["viewed_changed_to"], "Blue Deck")
        self.assertEqual(info["selected_changed_to"], "Blue Deck")
        self.assertEqual(info["start_run_calls"], 1)

    def test_hud_shim_is_idempotent_and_rewraps_late_override_preserving_returns(
        self,
    ) -> None:
        lua, _menu, rpc_start = _make_balatrobot_lua_backend(install_shim=False)
        first = lua.eval(
            "function() BalatroFSD_HUD.install_balatrobot_viewed_back_compat(); "
            "return G.FUNCS.setup_run end"
        )()
        second = lua.eval(
            "function() BalatroFSD_HUD.install_balatrobot_viewed_back_compat(); "
            "return G.FUNCS.setup_run end"
        )()
        same = lua.eval("function(a, b) return rawequal(a, b) end")(first, second)
        self.assertTrue(bool(same))
        lua.execute(
            r"""
local prev = G.FUNCS.setup_run
G.FUNCS.setup_run = function(...)
  local first_ret, second_ret, third_ret = prev(...)
  return "wrapped", second_ret, third_ret
end
"""
        )
        lua.eval(
            "function() return BalatroFSD_HUD."
            "install_balatrobot_viewed_back_compat() end"
        )()
        ok, err = rpc_start("RED", "WHITE")
        self.assertTrue(bool(ok), str(err))
        self.assertEqual(self._info(lua)["start_run_calls"], 1)
        returns = lua.eval(
            "function() local a, b, c = G.FUNCS.setup_run({}); "
            "return a, b, c end"
        )()
        self.assertEqual(tuple(returns or ())[:2], ("wrapped", None))


@unittest.skipUnless(HAS_LUPA, "torch not required; lupa required for real shim")
class AgentViewedBackCompatRecoveryTest(unittest.TestCase):
    def test_persistent_steamodded_start_succeeds_with_hud_shim(self) -> None:
        cli = _load_cli_module()
        lua, rpc_menu, rpc_start = _make_balatrobot_lua_backend(install_shim=True)
        active_initial = _active_gamestate()
        terminal = _terminal_gamestate()
        new_run = _base_gamestate(
            state="BLIND_SELECT",
            blinds=_blinds(small_status="SELECT"),
            deck="b_blue",
            stake=3,
            round_num=0,
            ante_num=1,
        )
        state = {"stage": "active", "menu_calls": 0}
        start_calls: list[dict[str, Any]] = []
        timeline: list[tuple[str, str]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                state["menu_calls"] += 1
                state["stage"] = "menu"
                rpc_menu()
                timeline.append(("menu", "MENU"))
                return {"ok": True}
            if method == "gamestate":
                if state["stage"] == "active":
                    state["stage"] = "terminal"
                    timeline.append(("gamestate", "BLIND_SELECT"))
                    return copy.deepcopy(active_initial)
                if state["stage"] == "terminal":
                    timeline.append(("gamestate", "GAME_OVER"))
                    return copy.deepcopy(terminal)
                if state["stage"] == "menu":
                    timeline.append(("gamestate", "MENU"))
                    return {"state": "MENU"}
                timeline.append(("gamestate", "BLIND_SELECT"))
                return copy.deepcopy(new_run)
            if method == "start":
                start_calls.append(dict(params))
                timeline.append(("start", str(len(start_calls))))
                ok, err = rpc_start(str(params.get("deck")), str(params.get("stake")))
                if not ok:
                    raise _MockRPCError(-32000, err, "INTERNAL_ERROR")
                state["stage"] = "new_run"
                return {"state": "BLIND_SELECT"}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "shim_recover.jsonl"
            code, combined, _ = _run_agent_with_cli(
                cli,
                handler=handler,
                patch_cli=patch_cli,
                max_steps=8,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--restart-start-error-max-retries",
                    "3",
                    "--restart-retry-base-s",
                    "0.0001",
                    "--restart-retry-max-s",
                    "0.0002",
                    "--restart-delay-s",
                    "0",
                    "--menu-wait-s",
                    "0.2",
                    "--menu-poll-s",
                    "0",
                    "--menu-stable-polls",
                    "2",
                    "--menu-cooldown-s",
                    "0",
                    "--post-start-cooldown-s",
                    "0",
                    "--log-jsonl",
                    str(jsonl_path),
                    "--deck",
                    "RED",
                    "--stake",
                    "WHITE",
                ],
            )
            records = _read_jsonl(jsonl_path)
        self.assertEqual(code, 0, combined)
        self.assertEqual(
            start_calls, [{"deck": "BLUE", "stake": "GREEN"}], combined
        )
        self.assertEqual(state["menu_calls"], 1, combined)
        self.assertIn("auto-restarted run deck=BLUE stake=GREEN", combined)
        self.assertNotIn("auto-restart suspended", combined)
        self.assertEqual(int(lua.eval("START_RUN_CALLS")), 1)
        self.assertEqual(int(lua.eval("START_RUN_PARAMS.stake")), 3)
        info = lua.eval("function() return START_VIEW_INFO() end")()
        self.assertTrue(bool(info["has_viewed_back"]))
        self.assertEqual(str(info["viewed_changed_to"]), "Blue Deck")
        self.assertEqual(str(info["selected_changed_to"]), "Blue Deck")
        self.assertEqual(
            [r for r in records if r.get("wait") == "restart_failed"], []
        )
        menu_idx = next(i for i, e in enumerate(timeline) if e[0] == "menu")
        start_idx = next(i for i, e in enumerate(timeline) if e[0] == "start")
        self.assertLess(menu_idx, start_idx)
        between = [e for e in timeline[menu_idx + 1 : start_idx] if e[0] == "gamestate"]
        self.assertGreaterEqual(len(between), 2, timeline)
        self.assertEqual(between[-2:], [("gamestate", "MENU"), ("gamestate", "MENU")])

    def test_persistent_steamodded_start_without_shim_bounded_suspends(self) -> None:
        cli = _load_cli_module()
        lua, rpc_menu, rpc_start = _make_balatrobot_lua_backend(install_shim=False)
        active_initial = _active_gamestate()
        terminal = _terminal_gamestate()
        state = {"stage": "active", "menu_calls": 0}
        start_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                state["menu_calls"] += 1
                state["stage"] = "menu"
                rpc_menu()
                return {"ok": True}
            if method == "gamestate":
                if state["stage"] == "active":
                    state["stage"] = "terminal"
                    return copy.deepcopy(active_initial)
                if state["stage"] == "terminal":
                    return copy.deepcopy(terminal)
                return {"state": "MENU"}
            if method == "start":
                start_calls.append(dict(params))
                ok, err = rpc_start(str(params.get("deck")), str(params.get("stake")))
                self.assertFalse(bool(ok))
                raise _MockRPCError(-32000, err, "INTERNAL_ERROR")
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "no_shim_bounded.jsonl"
            code, combined, _ = _run_agent_with_cli(
                cli,
                handler=handler,
                patch_cli=patch_cli,
                max_steps=12,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--restart-start-error-max-retries",
                    "2",
                    "--restart-retry-base-s",
                    "0.0001",
                    "--restart-retry-max-s",
                    "0.0002",
                    "--restart-delay-s",
                    "0",
                    "--menu-wait-s",
                    "0.2",
                    "--menu-poll-s",
                    "0",
                    "--menu-stable-polls",
                    "1",
                    "--menu-cooldown-s",
                    "0",
                    "--post-start-cooldown-s",
                    "0",
                    "--log-jsonl",
                    str(jsonl_path),
                    "--deck",
                    "BLUE",
                    "--stake",
                    "GREEN",
                ],
            )
            records = _read_jsonl(jsonl_path)
        self.assertEqual(code, 0, combined)
        self.assertEqual(
            start_calls,
            [{"deck": "BLUE", "stake": "GREEN"}, {"deck": "BLUE", "stake": "GREEN"}],
            combined,
        )
        # The retry starts from raw_state=MENU, so the redundant menu() RPC is
        # skipped; the bounded start-attempt count is still asserted above.
        self.assertEqual(state["menu_calls"], 1, combined)
        self.assertIn("auto-restart suspended", combined)
        self.assertIn("BalatroFSD_HUD", combined)
        self.assertNotIn("auto-restarted run", combined)
        self.assertEqual(int(lua.eval("START_RUN_CALLS")), 0)
        self.assertEqual(int(lua.eval("SETUP_RUN_CALLS")), 2)
        failed = [r for r in records if r.get("wait") == "restart_failed"]
        self.assertEqual(len(failed), 2, records)
        for rec in failed:
            self.assertTrue(rec["viewed_back_error"])
            self.assertIn("viewed_back", rec["error"])
        self.assertFalse(failed[0]["restart_suspended"])
        self.assertEqual(failed[0]["start_error_retries"], 1)
        self.assertTrue(failed[1]["restart_suspended"])
        self.assertEqual(failed[1]["start_error_retries"], 2)
        self.assertEqual(failed[1]["restart_suspended_reason"], "start_viewed_back_nil")
        suspended = [
            r
            for r in records
            if str(r.get("wait", "")).startswith("auto_restart_suspended_")
        ]
        self.assertTrue(suspended, records)
        self.assertEqual(
            suspended[0]["restart_suspended_reason"], "start_viewed_back_nil"
        )


if __name__ == "__main__":
    unittest.main()
