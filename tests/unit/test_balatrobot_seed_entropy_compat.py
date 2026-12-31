"""Regression tests for the BalatroFSD_HUD unattended seed entropy compat shim."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from tests.unit.test_win11_live_autolaunch import _run_hud_lua

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None
REPO = Path(__file__).resolve().parents[2]
HUD_LUA_PATH = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
SEED_RE = re.compile(r"^[1-9A-Z]{8}$")


class HudSeedEntropyCompatStaticTest(unittest.TestCase):
    def test_hud_mod_wires_seed_entropy_compat_without_new_top_level_locals(
        self,
    ) -> None:
        source = HUD_LUA_PATH.read_text(encoding="utf-8")
        for needle in (
            "HUD.install_balatrobot_seed_entropy_compat",
            "HUD.generate_entropy_seed",
            "HUD._seed_gen_seq",
            "HUD._balatrobot_wrapped_seed_functions",
            '"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"',
            "generate_starting_seed",
        ):
            self.assertIn(needle, source)
        self.assertGreaterEqual(
            source.count("pcall(HUD.install_balatrobot_seed_entropy_compat)"), 2
        )
        top_level_locals = [
            line for line in source.splitlines() if line.startswith("local ")
        ]
        self.assertLess(len(top_level_locals), 195)


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudSeedEntropyCompatLuaTest(unittest.TestCase):
    def test_hud_lua_loads_with_zero_syntax_errors(self) -> None:
        lua = LuaRuntime(unpack_returned_tuples=True)
        source = HUD_LUA_PATH.read_text(encoding="utf-8")
        lua.globals()._hud_src = source
        ok, err = lua.eval(
            "function() local fn, err = load(_hud_src, '@BalatroFSD_HUD.lua'); "
            "return fn ~= nil, tostring(err or '') end"
        )()
        self.assertTrue(bool(ok), str(err))

    def test_consecutive_seeds_are_distinct_under_static_cursor_and_fixed_randomseed(
        self,
    ) -> None:
        res = _run_hud_lua(env_vars={}, files={}, windows=False)
        lua = res["lua"]
        lua.execute(
            r"""
G = {
    GAME = { seeded = false },
    CONTROLLER = { cursor_hover = { T = { x = 10, y = 20 } } },
}
ORIG_SEED_CALLS = 0
local function _reset_seed_fixed()
    -- LuaJIT/Lua 5.1 coerces 0.12345 to 0; Lua 5.5 requires an integer seed.
    if not pcall(math.randomseed, 0.12345) then
        math.randomseed(12345)
    end
end
_G._reset_seed_fixed = _reset_seed_fixed
function generate_starting_seed()
    ORIG_SEED_CALLS = ORIG_SEED_CALLS + 1
    -- Simulate vanilla degenerate cycle when math.randomseed is reset and cursor is static.
    _reset_seed_fixed()
    local a = math.random()
    return (a > 0.5) and "AAAAAAAA" or "BBBBBBBB"
end
"""
        )
        installed = lua.eval(
            "function() return BalatroFSD_HUD.install_balatrobot_seed_entropy_compat() end"
        )()
        self.assertTrue(bool(installed))

        seeds: list[str] = []
        for _ in range(25):
            lua.execute("_reset_seed_fixed()")
            seed = str(lua.eval("generate_starting_seed()"))
            self.assertRegex(seed, SEED_RE)
            seeds.append(seed)

        self.assertEqual(len(set(seeds)), len(seeds), f"duplicate seeds: {seeds}")
        self.assertEqual(int(lua.eval("ORIG_SEED_CALLS")), 0)
        self.assertFalse(bool(lua.eval("G.GAME.seeded")))

    def test_seed_entropy_compat_is_idempotent_and_rewraps_late_override(self) -> None:
        res = _run_hud_lua(env_vars={}, files={}, windows=False)
        lua = res["lua"]
        lua.execute(
            r"""
G = { GAME = { seeded = false } }
function generate_starting_seed()
    return "CONSTANT"
end
"""
        )
        first = lua.eval(
            "function() BalatroFSD_HUD.install_balatrobot_seed_entropy_compat(); "
            "return generate_starting_seed end"
        )()
        second = lua.eval(
            "function() BalatroFSD_HUD.install_balatrobot_seed_entropy_compat(); "
            "return generate_starting_seed end"
        )()
        self.assertTrue(
            bool(lua.eval("function(a, b) return rawequal(a, b) end")(first, second))
        )

        # Simulate a late mod override replacing generate_starting_seed.
        lua.execute(
            r"""
function generate_starting_seed()
    return "OVERRIDE"
end
"""
        )
        self.assertTrue(
            bool(
                lua.eval(
                    "function() return BalatroFSD_HUD.install_balatrobot_seed_entropy_compat() end"
                )()
            )
        )
        s1 = str(lua.eval("generate_starting_seed()"))
        s2 = str(lua.eval("generate_starting_seed()"))
        self.assertRegex(s1, SEED_RE)
        self.assertRegex(s2, SEED_RE)
        self.assertNotEqual(s1, "OVERRIDE")
        self.assertNotEqual(s2, "OVERRIDE")
        self.assertNotEqual(s1, s2)
        self.assertFalse(bool(lua.eval("G.GAME.seeded")))

    def test_seed_entropy_handles_missing_love_timer_and_os_gracefully(self) -> None:
        res = _run_hud_lua(env_vars={}, files={}, windows=False)
        lua = res["lua"]
        lua.execute(
            r"""
love = { timer = { getTime = function() error("timer unavailable") end } }
"""
        )
        s1 = str(lua.eval("BalatroFSD_HUD.generate_entropy_seed()"))
        s2 = str(lua.eval("BalatroFSD_HUD.generate_entropy_seed()"))
        self.assertRegex(s1, SEED_RE)
        self.assertRegex(s2, SEED_RE)
        self.assertNotEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
