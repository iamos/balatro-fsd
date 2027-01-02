"""Regression tests for HUD G.STATE phase gate (PAUSED preserved), F5 mode sync,
HINT/AUTO-PILOT behavior, SHOP Top-3 emission/rendering, and dual-highlights.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
HUD_LUA = REPO_ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from lupa import LuaRuntime
except Exception:  # pragma: no cover
    LuaRuntime = None

import run_balatrobot_agent as agent  # noqa: E402

from balatro_fsd.live.agent_fsm import (  # noqa: E402
    CONFIRM_ACCEPTED,
    CONFIRM_REJECTED_MODE,
    CONFIRM_REJECTED_STALE,
    HUD_MODE_AUTOPILOT,
    HUD_MODE_FSD,
    HUD_MODE_HINT,
    AgentFSM,
    AgentFSMState,
    normalize_hud_mode,
    policy_operation_mode,
)
from balatro_fsd.schema import SCHEMA_VERSION, ActionDecision, ActionProposal, OperationMode  # noqa: E402

WALL_NOW = 1700000500

CANONICAL_STATES_LUA = """
G = {
  TILESIZE = 20,
  TILESCALE = 4,
  ROOM = { T = { x = 0.5, y = 0.5 } },
  STATES = {
    SELECTING_HAND = 1,
    HAND_PLAYED = 2,
    DRAW_TO_HAND = 3,
    GAME_OVER = 4,
    SHOP = 5,
    PLAY_TAROT = 6,
    BLIND_SELECT = 7,
    ROUND_EVAL = 8,
    TAROT_PACK = 9,
    PLANET_PACK = 10,
    MENU = 11,
    SPLASH = 13,
    SPECTRAL_PACK = 15,
    STANDARD_PACK = 17,
    BUFFOON_PACK = 18,
    NEW_ROUND = 19,
    SMODS_BOOSTER_OPENED = 999,
  },
  STATE = 1,
  hand = {
    cards = {
      { T = { x = 1, y = 5, w = 1.4, h = 1.9 }, VT = { x = 1, y = 5, w = 1.4, h = 1.9 },
  base = { suit = "Hearts", value = "Ace" } },
      { T = { x = 3, y = 5, w = 1.4, h = 1.9 }, VT = { x = 3, y = 5, w = 1.4, h = 1.9 },
  base = { suit = "Spades", value = "King" } },
    },
    highlighted = {},
  },
  jokers = {
    cards = {
      { T = { x = 1, y = 1, w = 1.4, h = 1.9 }, VT = { x = 1, y = 1, w = 1.4, h = 1.9 } },
    },
  },
  consumeables = {
    cards = {
      { T = { x = 8, y = 1, w = 1.4, h = 1.9 }, VT = { x = 8, y = 1, w = 1.4, h = 1.9 } },
    },
  },
  shop_jokers = {
    cards = {
      { T = { x = 2, y = 2.5, w = 1.4, h = 1.9 }, VT = { x = 2, y = 2.5, w = 1.4, h = 1.9 } },
    },
  },
  shop_vouchers = {
    cards = {
      { T = { x = 5, y = 2.5, w = 1.4, h = 1.9 }, VT = { x = 5, y = 2.5, w = 1.4, h = 1.9 } },
    },
  },
  shop_booster = {
    cards = {
      { T = { x = 7, y = 2.5, w = 1.4, h = 1.9 }, VT = { x = 7, y = 2.5, w = 1.4, h = 1.9 } },
    },
  },
  pack_cards = {
    cards = {
      { T = { x = 2, y = 2.75, w = 1.4, h = 1.9 }, VT = { x = 2.5, y = 3.0, w = 1.4, h = 1.9 } },
    },
  },
}
"""


def _load_hud_lua() -> object:
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    source = HUD_LUA.read_text(encoding="utf-8")
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(
        f"""
MOCK_FILES = {{}}
MOCK_WRITES = {{}}
MOCK_TEXT = {{}}
MOCK_RECTS = {{}}
MOCK_CIRCLES = {{}}
MOCK_TIME = 100.0
MOCK_WALL_TIME = {WALL_NOW}
MOCK_SCREEN_W = 1280
MOCK_SCREEN_H = 720
CUR_R, CUR_G, CUR_B, CUR_A = 1, 1, 1, 1
CUR_LW = 1
local real_os = os
os = {{
  time = function() return MOCK_WALL_TIME end,
  date = real_os.date,
  difftime = real_os.difftime,
  getenv = function(_) return nil end,
  execute = function(_) return 0 end,
  rename = function(a, b)
    if MOCK_WRITES[a] then MOCK_FILES[b] = table.concat(MOCK_WRITES[a]) end
    return true
  end,
  remove = function(p) MOCK_FILES[p] = nil; return true end,
}}
io = {{
  open = function(path, mode)
    if mode == "rb" then
      local data = MOCK_FILES[path]
      if data == nil then return nil end
      return {{ read = function(_, _) return data end, close = function() end }}
    end
    MOCK_WRITES[path] = {{}}
    return {{
      write = function(_, d)
        MOCK_WRITES[path][#MOCK_WRITES[path] + 1] = tostring(d)
      end,
      close = function() end,
    }}
  end,
}}
package = {{ config = "/" }}
json = nil
{CANONICAL_STATES_LUA}
MOCK_FONT = {{
  getWidth = function(_, s) return #tostring(s or "") * 8 end,
  getHeight = function() return 14 end,
}}
love = {{
  timer = {{ getTime = function() return MOCK_TIME end }},
  graphics = {{
    getDimensions = function() return MOCK_SCREEN_W, MOCK_SCREEN_H end,
    getColor = function() return CUR_R, CUR_G, CUR_B, CUR_A end,
    setColor = function(r, g, b, a)
      CUR_R, CUR_G, CUR_B, CUR_A = r or 1, g or 1, b or 1, a or 1
    end,
    getFont = function() return MOCK_FONT end,
    setFont = function(_) end,
    getLineWidth = function() return CUR_LW end,
    setLineWidth = function(w) CUR_LW = w or 1 end,
    print = function(text, x, y)
      MOCK_TEXT[#MOCK_TEXT + 1] = {{
        text = tostring(text), x = x, y = y,
        r = CUR_R, g = CUR_G, b = CUR_B, a = CUR_A,
      }}
    end,
    rectangle = function(mode, x, y, w, h)
      MOCK_RECTS[#MOCK_RECTS + 1] = {{
        mode = mode, x = x, y = y, w = w, h = h,
        r = CUR_R, g = CUR_G, b = CUR_B, a = CUR_A, lw = CUR_LW,
      }}
    end,
    circle = function(mode, x, y, r)
      MOCK_CIRCLES[#MOCK_CIRCLES + 1] = {{ mode = mode, x = x, y = y, r = r }}
    end,
  }},
  update = function(_) end,
  draw = function() end,
  keypressed = function(_) end,
  mousepressed = function() end,
  mousemoved = function() end,
  mousereleased = function() end,
}}
"""
    )
    lua.execute(source)
    lua.execute('BalatroFSD_HUD._mod_dir = "M:/hud/"')
    return lua


def _push_and_poll(lua: object, payload: dict) -> None:
    lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(payload)
    lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._state_file_sig = nil")
    lua.execute("BalatroFSD_HUD._poll_state_file()")


def _draw_reset(lua: object) -> None:
    lua.execute("MOCK_TEXT = {}; MOCK_RECTS = {}; MOCK_CIRCLES = {}")
    lua.execute("BalatroFSD_HUD._draw_hud()")


class TestLuaPhaseGateAndModes(unittest.TestCase):
    def test_lua_syntax_load_zero_errors(self) -> None:
        if LuaRuntime is None:
            self.skipTest("lupa unavailable")
        lua = LuaRuntime(unpack_returned_tuples=True)
        src = HUD_LUA.read_text(encoding="utf-8")
        err = lua.eval(
            "function(s) local fn, e = load(s, 'BalatroFSD_HUD.lua'); assert(fn ~= nil, e); return e end"  # noqa: E501
        )(src)
        self.assertIsNone(err)

    def test_should_render_overlay_highlight_matrix(self) -> None:
        lua = _load_hud_lua()
        lua.execute(
            """
local gate = BalatroFSD_HUD._ov.should_render_overlay_highlight
local S = G.STATES
local function hs(phase, action_type, paused)
  return {
    phase = phase,
    paused = paused == true,
    selected_action = { action_type = action_type },
  }
end

-- SELECTING_HAND valid actions (normal + PAUSED)
assert(gate(hs("selecting_hand", "PlayHand", false), S.SELECTING_HAND, S) == true)
assert(gate(hs("selecting_hand", "Discard", false), S.SELECTING_HAND, S) == true)
assert(gate(hs("selecting_hand", "SellCard", false), S.SELECTING_HAND, S) == true)
assert(gate(hs("selecting_hand", "UseConsumable", false), S.SELECTING_HAND, S) == true)
assert(gate(hs("selecting_hand", "PlayHand", true), S.SELECTING_HAND, S) == true)

-- Non-input / animation / transition states MUST be false even when PAUSED=true
local blocked = {
  "HAND_PLAYED", "DRAW_TO_HAND", "NEW_ROUND", "PLAY_TAROT",
  "GAME_OVER", "SPLASH", "MENU",
}
for i = 1, #blocked do
  local k = blocked[i]
  assert(gate(hs("selecting_hand", "PlayHand", false), S[k], S) == false, k .. " normal")
  assert(gate(hs("selecting_hand", "PlayHand", true), S[k], S) == false, k .. " paused")
end
assert(gate(hs("pack_opening", "PickPackCard", false), S.PLAY_TAROT, S) == false)
assert(gate(hs("pack_opening", "PickPackCard", true), S.PLAY_TAROT, S) == false)
assert(gate(hs("selecting_hand", "PlayHand", false), nil, S) == false)
assert(gate(hs("selecting_hand", "PlayHand", false), S.SELECTING_HAND, nil) == false)

-- SHOP phase & stale cross-phase guard
assert(gate(hs("selecting_hand", "PlayHand", false), S.SHOP, S) == false)
assert(gate(hs("shop", "PlayHand", false), S.SHOP, S) == false)
local shop_ok = {
  "BuyCard", "BuyAndUse", "OpenBooster", "RedeemVoucher",
  "Reroll", "NextRound", "SellCard", "UseConsumable",
}
for i = 1, #shop_ok do
  assert(gate(hs("shop", shop_ok[i], false), S.SHOP, S) == true, shop_ok[i])
end

-- All 5 pack states + SMODS_BOOSTER_OPENED
local pack_states = {
  "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK",
  "STANDARD_PACK", "BUFFOON_PACK", "SMODS_BOOSTER_OPENED",
}
for i = 1, #pack_states do
  local pk = pack_states[i]
  assert(gate(hs("pack_opening", "PickPackCard", false), S[pk], S) == true, pk)
  assert(gate(hs("pack_opening", "SkipPack", false), S[pk], S) == true, pk .. " skip")
  assert(gate(hs("selecting_hand", "PlayHand", false), S[pk], S) == false, pk .. " stale")
end

-- SMODS_BOOSTER_OPENED absent (nil) must not crash
local vanilla_states = {
  SELECTING_HAND = 1, SHOP = 5, TAROT_PACK = 9,
}
assert(gate(hs("pack_opening", "PickPackCard", false), 999, vanilla_states) == false)
assert(gate(hs("pack_opening", "PickPackCard", false), vanilla_states.TAROT_PACK,
  vanilla_states) == true)

-- BLIND_SELECT and ROUND_EVAL
assert(gate(hs("blind_select", "SelectBlind", false), S.BLIND_SELECT, S) == true)
assert(gate(hs("blind_select", "SkipBlind", false), S.BLIND_SELECT, S) == true)
assert(gate(hs("selecting_hand", "PlayHand", false), S.BLIND_SELECT, S) == false)
assert(gate(hs("round_eval", "CashOut", false), S.ROUND_EVAL, S) == true)
assert(gate(hs("shop", "Reroll", false), S.ROUND_EVAL, S) == false)

-- Empty hand during SELECTING_HAND blocks PlayHand / Discard
local saved_cards = G.hand.cards
G.hand.cards = {}
assert(gate(hs("selecting_hand", "PlayHand", false), S.SELECTING_HAND, S) == false)
assert(gate(hs("selecting_hand", "Discard", false), S.SELECTING_HAND, S) == false)
G.hand.cards = saved_cards
"""
        )

    def test_play_animation_blind_beaten_locks_and_stale_hand_count_guards(self) -> None:
        lua = _load_hud_lua()
        # 1. Direct 4-arg gate matrix (including backward-compatible nil g_tbl)
        lua.execute(
            """
local gate = BalatroFSD_HUD._ov.should_render_overlay_highlight
local S = G.STATES
local function make_cards(n)
  local cards = {}
  for i = 1, n do
    cards[i] = {
      T = { x = i * 1.2, y = 5, w = 1.1, h = 1.7 },
      VT = { x = i * 1.2, y = 5, w = 1.1, h = 1.7 },
    }
  end
  return cards
end
local function make_g(opts)
  opts = opts or {}
  return {
    TILESIZE = 20,
    TILESCALE = 4,
    ROOM = { T = { x = 0.5, y = 0.5 } },
    STATES = S,
    STATE = opts.state or S.SELECTING_HAND,
    STATE_COMPLETE = opts.state_complete,
    CONTROLLER = opts.controller,
    SETTINGS = opts.settings,
    GAME = opts.game,
    play = opts.play,
    hand = { cards = make_cards(opts.hand_n or 5) },
  }
end
local function hs(phase, status, paused, extra)
  local t = {
    phase = phase or "selecting_hand",
    status = status or "RUNNING",
    paused = paused == true,
    selected_action = { action_type = "PlayHand", targets = { hand = { 0, 2, 4 } } },
  }
  if extra then
    for k, v in pairs(extra) do t[k] = v end
  end
  return t
end

-- Normal input wait (both PAUSED=false and PAUSED=true) -> ON
local normal_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = false },
  settings = { paused = false },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, normal_g) == true)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, normal_g) == true)

-- (a) #G.play.cards == 3 with G.hand shrunk to 5 -> OFF (PAUSED=false & PAUSED=true)
local anim_g = make_g({
  hand_n = 5,
  play = { cards = make_cards(3) },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = false },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, anim_g) == false)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, anim_g) == false)

-- (b) chips >= blind.chips (5120 >= 3200) -> OFF (numeric and BigNumber via to_number)
local won_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 5120, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = false },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, won_g) == false)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, won_g) == false)

-- Uninitialized 0 / 0 must NOT block
local zero_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 0, blind = { chips = 0 } },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, zero_g) == true)

-- Post-blind SHOP still renders when chips >= blind.chips
local shop_after_win = make_g({
  state = S.SHOP,
  hand_n = 0,
  play = { cards = {} },
  game = { chips = 5120, blind = { chips = 3200 } },
})
assert(gate({ phase = "shop", selected_action = { action_type = "Reroll" } }, S.SHOP, S,
  shop_after_win) == true)

-- Talisman/BigNumber-like table converted via global to_number
local orig_tn = _G.to_number
_G.to_number = function(v)
  if type(v) == "table" and type(v.val) == "number" then return v.val end
  return tonumber(v)
end
local bignum_won_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = { val = 5120 }, blind = { chips = { val = 3200 } } },
})
local bignum_ok_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = { val = 100 }, blind = { chips = { val = 3200 } } },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, bignum_won_g) == false)
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, bignum_ok_g) == true)
_G.to_number = orig_tn

-- (c) STATE_COMPLETE == false -> OFF
local incomplete_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = false,
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, incomplete_g) == false)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, incomplete_g) == false)

-- (c) CONTROLLER.locked == true (paused=false or SETTINGS=nil) -> OFF; SETTINGS.paused=true -> ON
local locked_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = true },
  settings = { paused = false },
})
local locked_nil_settings = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = true },
})
local locked_paused_g = make_g({
  hand_n = 5,
  play = { cards = {} },
  game = { chips = 100, blind = { chips = 3200 } },
  state_complete = true,
  controller = { locked = true },
  settings = { paused = true },
})
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, locked_g) == false)
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S,
  locked_nil_settings) == false)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, locked_paused_g) == true)

-- Stale hand count mismatch (latched=8 vs #G.hand.cards=5) -> OFF
BalatroFSD_HUD._last_hand_count = 8
assert(gate(hs("selecting_hand", "RUNNING", false), S.SELECTING_HAND, S, normal_g) == false)
assert(gate(hs("selecting_hand", "PAUSED", true), S.SELECTING_HAND, S, normal_g) == false)
-- Explicit payload hand_count / hand_size overrides latched; non-number ignored
assert(gate(hs("selecting_hand", "RUNNING", false, { hand_count = 5 }), S.SELECTING_HAND, S,
  normal_g) == true)
assert(gate(hs("selecting_hand", "RUNNING", false, { hand_size = 8 }), S.SELECTING_HAND, S,
  normal_g) == false)
assert(gate(hs("selecting_hand", "RUNNING", false, { hand_count = "5" }), S.SELECTING_HAND, S,
  normal_g) == false)

-- status="THINKING" with #G.play.cards > 0 or changed #G.hand.cards -> OFF
assert(gate(hs("selecting_hand", "THINKING", false, { hand_count = 5 }), S.SELECTING_HAND, S,
  anim_g) == false)
assert(gate(hs("selecting_hand", "thinking", false), S.SELECTING_HAND, S, normal_g) == false)
BalatroFSD_HUD._last_hand_count = nil
"""
        )

        # 2. End-to-end latch via _poll_state_file -> hand shrinks 8 -> 5 -> cleared on shop
        lua.execute(
            """
local function mk(n)
  local t = {}
  for i = 1, n do
    t[i] = { T = { x = i * 1.1, y = 5, w = 1.0, h = 1.6 }, VT = { x = i * 1.1, y = 5, w = 1.0,
  h = 1.6 } }
  end
  return t
end
G.STATE = G.STATES.SELECTING_HAND
G.STATE_COMPLETE = true
G.CONTROLLER = { locked = false }
G.SETTINGS = { paused = false }
G.GAME = { chips = 100, blind = { chips = 3200 } }
G.play = { cards = {} }
G.hand = { cards = mk(8) }
"""
        )
        play_8 = {
            "status": "RUNNING",
            "phase": "selecting_hand",
            "step": 42,
            "p_win": 0.62,
            "action_label": "Play Three of a Kind",
            "action_kind": "play",
            "selected_action": {
                "rank": 1,
                "label": "Play Three of a Kind",
                "action_type": "PlayHand",
                "prob": 0.55,
                "source": "policy",
                "targets": {"hand": [0, 3, 4]},
            },
            "updated_at": WALL_NOW,
        }
        _push_and_poll(lua, play_8)
        self.assertEqual(lua.eval("BalatroFSD_HUD._last_hand_count"), 8)
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 3)

        # Normal PAUSED input wait -> last highlight stays ON
        lua.execute("BalatroFSD_HUD.control.paused = true")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 3)
        lua.execute("BalatroFSD_HUD.control.paused = false")

        # Hand shrinks 8 -> 5 while THINKING arrives -> latched stays 8, highlight suppressed
        lua.execute(
            """
local shrunk = {}
for i = 1, 5 do shrunk[i] = G.hand.cards[i] end
G.hand.cards = shrunk
"""
        )
        thinking_payload = {**play_8, "status": "THINKING", "action_label": "Thinking..."}
        _push_and_poll(lua, thinking_payload)
        self.assertEqual(lua.eval("BalatroFSD_HUD._last_hand_count"), 8)
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Live screenshot scenario: G.play has 3 cards and chips 5120 >= 3200
        lua.execute(
            """
G.play = { cards = { {}, {}, {} } }
G.GAME = { chips = 5120, blind = { chips = 3200 } }
"""
        )
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Leaving selecting_hand clears latched hand count cleanly
        _push_and_poll(
            lua,
            {
                "status": "RUNNING",
                "phase": "shop",
                "step": 43,
                "selected_action": {
                    "rank": 1,
                    "label": "Reroll",
                    "action_type": "Reroll",
                    "prob": 0.5,
                    "source": "policy",
                    "targets": {"button": "reroll"},
                },
                "updated_at": WALL_NOW,
            },
        )
        self.assertIsNone(lua.eval("BalatroFSD_HUD._last_hand_count"))

    def test_paused_preserves_highlight_and_clears_on_animation_or_phase_mismatch(self) -> None:
        lua = _load_hud_lua()
        payload = {
            "status": "RUNNING",
            "phase": "selecting_hand",
            "step": 5,
            "p_win": 0.65,
            "action_label": "Play Pair",
            "action_kind": "play",
            "selected_action": {
                "rank": 1,
                "label": "Play Pair",
                "action_type": "PlayHand",
                "prob": 0.72,
                "source": "policy",
                "targets": {"hand": [0, 1]},
            },
            "updated_at": WALL_NOW,
        }
        lua.execute("G.STATE = G.STATES.SELECTING_HAND")
        _push_and_poll(lua, payload)
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 2)

        # Pause with existing payload -> highlights stay ON, text panel still shows PAUSED
        lua.execute("BalatroFSD_HUD.control.paused = true")
        _draw_reset(lua)
        hl_paused = lua.globals().BalatroFSD_HUD._active_overlay_highlights
        self.assertEqual(len(hl_paused), 2)
        self.assertEqual(str(hl_paused[1]["badge"]), "72%")
        texts = [str(t["text"]) for t in lua.globals().MOCK_TEXT.values()]
        self.assertTrue(any("PAUSED" in t for t in texts))

        # Bare PAUSED state without selected_action still preserves last sticky highlight on same
        # phase
        bare_paused = {
            "status": "PAUSED",
            "phase": "selecting_hand",
            "step": 5,
            "paused": True,
            "updated_at": WALL_NOW,
        }
        _push_and_poll(lua, bare_paused)
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 2)

        # Transitioning to HAND_PLAYED / DRAW_TO_HAND clears even while PAUSED
        lua.execute("G.STATE = G.STATES.HAND_PLAYED")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        lua.execute("G.STATE = G.STATES.DRAW_TO_HAND")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Cross-phase stale payload hides ONLY overlay while top-right panel stays visible
        lua.execute("G.STATE = G.STATES.SHOP; BalatroFSD_HUD.control.paused = false")
        _push_and_poll(lua, payload)
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        texts_shop = [str(t["text"]) for t in lua.globals().MOCK_TEXT.values()]
        self.assertTrue(any("Play Pair" in t or "Win 65%" in t for t in texts_shop))

    def test_all_three_modes_render_highlights_identically(self) -> None:
        lua = _load_hud_lua()
        lua.execute("G.STATE = G.STATES.SELECTING_HAND")
        counts = {}
        badges = {}
        for mode_str, status_str in (
            ("fsd", "RUNNING"),
            ("autopilot", "AWAIT_CONFIRM"),
            ("hint", "AWAIT_MANUAL"),
            ("advisor", "AWAIT_MANUAL"),
        ):
            payload = {
                "status": status_str,
                "mode": mode_str,
                "phase": "selecting_hand",
                "step": 7,
                "p_win": 0.55,
                "action_label": "Play High Card",
                "action_kind": "play",
                "selected_action": {
                    "rank": 1,
                    "label": "Play High Card",
                    "action_type": "PlayHand",
                    "prob": 0.64,
                    "source": "policy",
                    "targets": {"hand": [0, 1]},
                },
                "updated_at": WALL_NOW,
            }
            lua.execute(f'BalatroFSD_HUD.control.mode = "{mode_str}"')
            _push_and_poll(lua, payload)
            _draw_reset(lua)
            hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
            counts[mode_str] = len(hl)
            badges[mode_str] = [str(hl[i]["badge"]) for i in range(1, len(hl) + 1)]
            # AWAIT_MANUAL / AWAIT_CONFIRM must NOT falsely show WAITING badge
            panel_texts = [str(t["text"]) for t in lua.globals().MOCK_TEXT.values()]
            self.assertNotIn("WAITING", panel_texts, f"mode={mode_str}")

        self.assertEqual(counts, {"fsd": 2, "autopilot": 2, "hint": 2, "advisor": 2})
        self.assertEqual(badges["fsd"], badges["autopilot"])
        self.assertEqual(badges["fsd"], badges["hint"])
        self.assertEqual(badges["fsd"], badges["advisor"])

    def test_autopilot_fsm_confirms_shop_button_actions(self) -> None:
        lua = _load_hud_lua()
        lua.execute(
            f"""
G.STATE = G.STATES.SHOP
BalatroFSD_HUD.control.mode = "autopilot"
BalatroFSD_HUD.control.confirm_seq = 0
local st = BalatroFSD_HUD.state
st.status = "AWAIT_CONFIRM"
st.mode = "autopilot"
st.phase = "shop"
st.board_fingerprint = "shop_bf_1"
st.frame_id = 3
st.target_indices = {{}}
st.selected_action = {{
  rank = 1,
  label = "Reroll Shop",
  action_type = "Reroll",
  prob = 0.52,
  source = "policy",
  targets = {{ button = "reroll" }},
}}
st.updated_at = {WALL_NOW}
BalatroFSD_HUD._last_receive_t = MOCK_TIME
BalatroFSD_HUD._step_hud_fsm({{ now_s = MOCK_TIME, now_wall = {WALL_NOW} }})
BalatroFSD_HUD._step_hud_fsm({{ now_s = MOCK_TIME, now_wall = {WALL_NOW} }})
S_OWN = BalatroFSD_HUD._step_hud_fsm({{ now_s = MOCK_TIME, now_wall = {WALL_NOW} }})
CONSUMED = BalatroFSD_HUD._handle_keypressed("space")
S_CONF = BalatroFSD_HUD.fsm.state
CSEQ = BalatroFSD_HUD.control.confirm_seq
"""
        )
        self.assertEqual(lua.eval("S_OWN"), "HIGHLIGHT_OWNED")
        self.assertTrue(bool(lua.eval("CONSUMED")))
        self.assertEqual(lua.eval("S_CONF"), "CONFIRM_PENDING")
        self.assertEqual(lua.eval("CSEQ"), 1)

    def test_shop_top3_lines_rendered_without_clipping(self) -> None:
        lua = _load_hud_lua()
        lua.execute("G.STATE = G.STATES.SHOP")
        payload = {
            "status": "AWAIT_MANUAL",
            "mode": "hint",
            "phase": "shop",
            "step": 12,
            "p_win": 0.48,
            "action_label": "Buy Constellation",
            "action_kind": "buy",
            "top_actions": [
                {
                    "rank": 1,
                    "label": "Buy Constellation",
                    "action_type": "BuyCard",
                    "prob": 0.51,
                    "source": "policy",
                    "targets": {"shop_jokers": [0]},
                },
                {
                    "rank": 2,
                    "label": "Open Arcana Pack",
                    "action_type": "OpenBooster",
                    "prob": 0.29,
                    "source": "policy",
                    "targets": {"shop_booster": [0]},
                },
                {
                    "rank": 3,
                    "label": "Reroll Shop",
                    "action_type": "Reroll",
                    "prob": 0.20,
                    "source": "policy",
                    "targets": {"button": "reroll"},
                },
            ],
            "selected_action": {
                "rank": 1,
                "label": "Buy Constellation",
                "action_type": "BuyCard",
                "prob": 0.51,
                "source": "policy",
                "targets": {"shop_jokers": [0]},
            },
            "updated_at": WALL_NOW,
        }
        _push_and_poll(lua, payload)
        _draw_reset(lua)
        texts = [t for t in lua.globals().MOCK_TEXT.values()]
        panel_y = float(lua.eval("BalatroFSD_HUD.ui.y"))
        panel_h = float(lua.eval("BalatroFSD_HUD.ui.h"))
        for expected in ("1. Buy Constellation", "2. Open Arcana Pack", "3. Reroll Shop"):
            hits = [t for t in texts if expected in str(t["text"])]
            self.assertTrue(hits, f"missing rendered shop line: {expected}")
            self.assertGreaterEqual(float(hits[0]["y"]), panel_y)
            self.assertLessEqual(float(hits[0]["y"]), panel_y + panel_h)

    def test_dual_highlights_shop_pack_smods_and_consumables(self) -> None:
        lua = _load_hud_lua()

        # SHOP: shop_jokers, shop_vouchers, shop_booster
        lua.execute("G.STATE = G.STATES.SHOP")
        for area_key, action_type, targets in (
            ("shop_jokers", "BuyCard", {"shop_jokers": [0]}),
            ("shop_vouchers", "RedeemVoucher", {"shop_vouchers": [0]}),
            ("shop_booster", "OpenBooster", {"shop_booster": [0]}),
        ):
            _push_and_poll(
                lua,
                {
                    "status": "RUNNING",
                    "phase": "shop",
                    "step": 20,
                    "selected_action": {
                        "rank": 1,
                        "label": area_key,
                        "action_type": action_type,
                        "prob": 0.7,
                        "source": "policy",
                        "targets": targets,
                    },
                    "updated_at": WALL_NOW,
                },
            )
            _draw_reset(lua)
            hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
            self.assertEqual([str(hl[i]["area"]) for i in range(1, len(hl) + 1)], [area_key])

        # BuyAndUse dual-highlight: shop_jokers + target hand
        _push_and_poll(
            lua,
            {
                "status": "RUNNING",
                "phase": "shop",
                "step": 21,
                "selected_action": {
                    "rank": 1,
                    "label": "Buy & Use Empress",
                    "action_type": "BuyAndUse",
                    "prob": 0.65,
                    "source": "policy",
                    "targets": {"shop_jokers": [0], "hand": [0]},
                },
                "updated_at": WALL_NOW,
            },
        )
        _draw_reset(lua)
        hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
        self.assertEqual(
            sorted(str(hl[i]["area"]) for i in range(1, len(hl) + 1)), ["hand", "shop_jokers"]
        )
        hand_item = next(hl[i] for i in range(1, len(hl) + 1) if hl[i]["area"] == "hand")
        self.assertEqual(str(hand_item["badge"]), "TARGET")

        # Pack dual-highlight across ALL 5 vanilla pack states AND SMODS_BOOSTER_OPENED
        pack_payload = {
            "status": "RUNNING",
            "phase": "pack_opening",
            "step": 22,
            "selected_action": {
                "rank": 1,
                "label": "Pick Empress",
                "action_type": "PickPackCard",
                "prob": 0.81,
                "source": "policy",
                "targets": {"pack_cards": [0], "hand": [0, 1]},
            },
            "updated_at": WALL_NOW,
        }
        for state_name in (
            "TAROT_PACK",
            "PLANET_PACK",
            "SPECTRAL_PACK",
            "STANDARD_PACK",
            "BUFFOON_PACK",
            "SMODS_BOOSTER_OPENED",
        ):
            lua.execute(f"G.STATE = G.STATES.{state_name}")
            _push_and_poll(lua, pack_payload)
            _draw_reset(lua)
            hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
            areas = sorted(str(hl[i]["area"]) for i in range(1, len(hl) + 1))
            self.assertEqual(areas, ["hand", "hand", "pack_cards"], state_name)

        # Consumables (G.consumeables) + target hand dual-highlight in SELECTING_HAND and SHOP
        cons_payload_base = {
            "status": "RUNNING",
            "step": 23,
            "selected_action": {
                "rank": 1,
                "label": "Use Empress",
                "action_type": "UseConsumable",
                "prob": 0.77,
                "source": "policy",
                "targets": {"consumables": [0], "hand": [1]},
            },
            "updated_at": WALL_NOW,
        }
        for state_name, phase_name in (("SELECTING_HAND", "selecting_hand"), ("SHOP", "shop")):
            lua.execute(f"G.STATE = G.STATES.{state_name}")
            _push_and_poll(lua, {**cons_payload_base, "phase": phase_name})
            _draw_reset(lua)
            hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
            areas = sorted(str(hl[i]["area"]) for i in range(1, len(hl) + 1))
            self.assertEqual(areas, ["consumeables", "hand"], state_name)


class TestPythonModesTargetsAndShopTop3(unittest.TestCase):
    def test_f5_mode_aliases_and_cycling_sync(self) -> None:
        self.assertEqual(normalize_hud_mode("fsd"), HUD_MODE_FSD)
        self.assertEqual(normalize_hud_mode("advisor"), HUD_MODE_HINT)
        self.assertEqual(normalize_hud_mode("HINT"), HUD_MODE_HINT)
        self.assertEqual(normalize_hud_mode("autopilot"), HUD_MODE_AUTOPILOT)
        self.assertEqual(normalize_hud_mode("auto-pilot"), HUD_MODE_AUTOPILOT)
        self.assertEqual(normalize_hud_mode("AUTO_PILOT"), HUD_MODE_AUTOPILOT)

        # Simulate Lua [F5] cycle: fsd -> advisor -> autopilot -> fsd
        fsm = AgentFSM(hud_mode="fsd")
        expected = [
            ("advisor", HUD_MODE_HINT, OperationMode.ADVISOR),
            ("autopilot", HUD_MODE_AUTOPILOT, OperationMode.FSD),
            ("fsd", HUD_MODE_FSD, OperationMode.FSD),
        ]
        for lua_wire, py_mode, op_mode in expected:
            fsm.set_hud_mode(normalize_hud_mode(lua_wire, fsm.hud_mode))
            self.assertEqual(fsm.hud_mode, py_mode)
            self.assertEqual(policy_operation_mode(fsm.hud_mode), op_mode)

    def test_hint_mode_updates_hud_on_state_change_with_zero_rpcs(self) -> None:
        fsm = AgentFSM(hud_mode=normalize_hud_mode("advisor"))
        self.assertEqual(fsm.hud_mode, HUD_MODE_HINT)
        inferences = 0
        rpc_calls = 0
        last_hud: dict = {}

        boards = [
            (
                "fp_1",
                "selecting_hand",
                {
                    "phase": "selecting_hand",
                    "hand": [{"rank": "A", "suit": "H"}, {"rank": "K", "suit": "S"}],
                },
                ActionDecision(
                    schema_version=SCHEMA_VERSION,
                    mode=OperationMode.ADVISOR,
                    should_execute=False,
                    action=["PlayHand", [0, 1]],
                    proposals=[
                        ActionProposal(
                            action=["PlayHand", [0, 1]], score=1.0, prob=0.7, label="Play"
                        ),
                        ActionProposal(
                            action=["Discard", [0]], score=0.5, prob=0.3, label="Discard"
                        ),
                    ],
                    p_win=0.61,
                    source="policy",
                ),
            ),
            # Same board repeated -> must NOT re-infer
            ("fp_1", "selecting_hand", None, None),
            # Manual user action moves to shop -> MUST infer once and emit 3 top_actions
            (
                "fp_2",
                "shop",
                {
                    "phase": "shop",
                    "shop_items": [{"name": "Constellation"}],
                    "shop_boosters": [{"name": "Arcana Pack"}],
                },
                ActionDecision(
                    schema_version=SCHEMA_VERSION,
                    mode=OperationMode.ADVISOR,
                    should_execute=False,
                    action=["BuyCard", 0],
                    proposals=[
                        ActionProposal(action=["BuyCard", 0], score=1.0, prob=0.55, label="Buy"),
                        ActionProposal(
                            action=["OpenBooster", 0], score=0.8, prob=0.30, label="Open"
                        ),
                        ActionProposal(action=["Reroll"], score=0.5, prob=0.15, label="Reroll"),
                    ],
                    p_win=0.73,
                    source="policy",
                ),
            ),
        ]

        for fp, phase, snap, dec in boards:
            if fsm.observe_board(fp, phase=phase, frame_id=inferences + 1):
                inferences += 1
                assert snap is not None and dec is not None
                fsm.record_inference(fp, dec, phase=phase, frame_id=inferences)
                top_actions, selected = agent.build_top_actions_and_selected(dec, snap, max_k=3)
                last_hud = {
                    "mode": fsm.hud_mode,
                    "phase": phase,
                    "p_win": dec.p_win,
                    "top_actions": top_actions,
                    "selected_action": selected,
                    "targets": selected["targets"] if selected else {},
                }
            auth = fsm.authorize_execution(decision_should_execute=True, dwell_ready=True)
            if auth.should_execute:
                rpc_calls += 1

        self.assertEqual(inferences, 2)
        self.assertEqual(rpc_calls, 0)
        self.assertEqual(last_hud["mode"], "hint")
        self.assertEqual(last_hud["phase"], "shop")
        self.assertEqual(len(last_hud["top_actions"]), 3)
        self.assertAlmostEqual(last_hud["p_win"], 0.73)
        self.assertEqual(last_hud["targets"]["shop_jokers"], [0])

        # Confirm in HINT mode is rejected_mode
        ack = fsm.handle_confirm(1, "fp_2")
        self.assertIsNotNone(ack)
        assert ack is not None
        self.assertEqual(ack.confirm_ack_result, CONFIRM_REJECTED_MODE)

    def test_autopilot_mode_spec_compliant_confirm_flow(self) -> None:
        fsm = AgentFSM(hud_mode="autopilot")
        self.assertEqual(policy_operation_mode(fsm.hud_mode), OperationMode.FSD)
        fsm.observe_board("bp_1", phase="shop", frame_id=1)
        fsm.record_inference("bp_1", {"action": ["Reroll"]}, phase="shop", frame_id=1)
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_CONFIRM)
        self.assertFalse(
            fsm.authorize_execution(decision_should_execute=True, dwell_ready=True).should_execute
        )

        # Stale board confirm rejected
        stale = fsm.handle_confirm(1, "wrong_fp")
        assert stale is not None
        self.assertEqual(stale.confirm_ack_result, CONFIRM_REJECTED_STALE)
        self.assertFalse(fsm.authorize_execution(decision_should_execute=True).should_execute)

        # Re-record and accept valid confirm once
        fsm.record_inference("bp_1", {"action": ["Reroll"]}, phase="shop", frame_id=2)
        ok = fsm.handle_confirm(2, "bp_1")
        assert ok is not None
        self.assertEqual(ok.confirm_ack_result, CONFIRM_ACCEPTED)
        self.assertTrue(fsm.authorize_execution(decision_should_execute=True).should_execute)
        # Duplicate seq is idempotent (None)
        self.assertIsNone(fsm.handle_confirm(2, "bp_1"))

    def test_shop_top3_candidates_sorted_and_targets_valid(self) -> None:
        snap = {
            "phase": "shop",
            "shop_items": [{"name": "Blueprint"}, {"name": "The Fool"}],
            "shop_boosters": [{"name": "Arcana Pack"}],
            "shop_vouchers": [{"name": "Overstock"}],
        }
        # Deliberately unsorted proposals spanning Buy/BuyAndUse/OpenBooster/Reroll/NextRound
        dec = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=OperationMode.FSD,
            should_execute=True,
            action=["BuyCard", 0],
            proposals=[
                ActionProposal(action=["NextRound"], score=0.1, prob=0.05, label="Next Round"),
                ActionProposal(action=["BuyCard", 0], score=1.0, prob=0.45, label="Buy Blueprint"),
                ActionProposal(action=["Reroll"], score=0.3, prob=0.12, label="Reroll"),
                ActionProposal(
                    action=["OpenBooster", 0], score=0.7, prob=0.25, label="Open Booster"
                ),
                ActionProposal(
                    action=["BuyAndUse", 1, [0]], score=0.5, prob=0.13, label="Buy & Use"
                ),
            ],
            p_win=0.52,
            source="policy",
        )
        top_actions, selected = agent.build_top_actions_and_selected(dec, snap, max_k=3)
        self.assertEqual(len(top_actions), 3)
        probs = [a["prob"] for a in top_actions]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(top_actions[0]["targets"]["shop_jokers"], [0])
        self.assertEqual(top_actions[1]["targets"]["shop_booster"], [0])
        self.assertEqual(top_actions[2]["targets"]["shop_jokers"], [1])
        self.assertEqual(top_actions[2]["targets"]["hand"], [0])
        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertIn("Blueprint", selected["label"])

    def test_buy_and_use_and_pack_consumable_hand_target_aliases(self) -> None:
        self.assertEqual(
            agent.build_action_targets(["BuyAndUse", 1, {"target_hand_indices": [0, 2]}]),
            {
                "hand": [0, 2],
                "shop_jokers": [1],
                "shop_booster": [],
                "shop_vouchers": [],
                "pack_cards": [],
                "jokers": [],
                "consumables": [],
                "button": None,
            },
        )
        self.assertEqual(
            agent.build_action_targets(["PickPackCard", 0, {"card_indices": [1, 3]}])["hand"],
            [1, 3],
        )
        self.assertEqual(
            agent.build_action_targets(["UseConsumable", 0, [2]])["consumables"],
            [0],
        )
        self.assertEqual(
            agent.build_action_targets(["UseConsumable", 0, [2]])["hand"],
            [2],
        )
        self.assertEqual(
            agent.build_action_targets(["RedeemVoucher", 0])["shop_vouchers"],
            [0],
        )
        self.assertEqual(
            agent.build_action_targets(["OpenBooster", 1])["shop_booster"],
            [1],
        )

    def test_rl_policy_shop_top3_backfill_when_fewer_than_3_action_types(self) -> None:
        import torch

        from balatro_fsd.strategy import rl_policy as rlp

        snap = {
            "phase": "shop",
            "money": 10,
            "hand": [],
            "jokers": [],
            "consumables": [],
            "shop_items": [{"name": "Joker A", "cost": 4}, {"name": "Joker B", "cost": 5}],
            "shop_vouchers": [],
            "shop_boosters": [],
            "pack_cards": [],
        }
        mask = {
            "buyable_shop_indices": [0, 1],
            "can_next_round": True,
        }
        # Action types legal: BuyCard (5) with slots 31, 32; NextRound (10) static.
        type_logits = torch.full((1, rlp.POINTER_NUM_ACTION_TYPES), -10.0)
        type_logits[0, 5] = 2.0
        type_logits[0, 10] = 1.0
        ent_logits = torch.zeros((1, rlp.POINTER_NUM_ACTION_TYPES, rlp.POINTER_ENTITY_SEQ_LEN))
        ent_logits[0, 5, 31] = 1.5
        ent_logits[0, 5, 32] = 0.5

        class FakeModel:
            def __call__(self, *args, **kwargs):
                return {
                    "policy_logits": type_logits,
                    "pointer_entity_logits": ent_logits,
                    "p_win_prob": torch.tensor([0.5]),
                    "ante_pred": torch.tensor([4.0]),
                }

        policy = object.__new__(rlp.TokenTransformerPolicy)
        policy.model = FakeModel()
        policy.device = torch.device("cpu")
        policy.policy_head_mode = "pointer_v1"
        policy.enable_subset_scorer = False
        policy.rerolls_this_shop = 0
        policy._last_phase = None
        policy._last_shop_key = None
        policy.last_card_target_info = None
        policy.last_reroll_guard_info = {}
        policy.last_timing_info = {}
        policy._name = "fake_pointer"
        policy.obs_version = "v11_zero_drop_p2"
        policy.use_physics_summary = False
        policy.use_physics_skip = False
        policy.physics_summary_version = 0
        policy.use_native_live_frame_json = False
        policy.last_native_live_frame_used = False
        policy._p_win_from_out = lambda _out: 0.5

        fake_payload = {
            "global": [0.0],
            "groups": {name: [[0.0]] for name in rlp.TOKEN_GROUPS},
            "cat_ids": [0],
            "pad_mask": [False],
        }
        with (
            mock.patch.object(rlp, "encode_hybrid_obs_and_mask", return_value=([], [False] * 36)),
            mock.patch.object(rlp, "encode_entity_tokens", return_value=fake_payload),
            mock.patch.object(
                rlp,
                "slice_token_inputs_for_model",
                side_effect=lambda _m, g, gs, c, p: (g, gs, c, p),
            ),
            mock.patch.object(rlp, "build_physics_summary_py", return_value=None),
            mock.patch.object(rlp, "estimate_boss_impact_py", return_value=({}, None)),
        ):
            decision = policy.decide(snap, mask, mode=OperationMode.FSD)

        self.assertEqual(len(decision.proposals), 3)
        actions = [tuple(p.action) for p in decision.proposals]
        self.assertEqual(actions[0], ("BuyCard", 0))
        self.assertIn(("BuyCard", 1), actions)
        self.assertIn(("NextRound",), actions)
        self.assertEqual(len(set(actions)), 3)


if __name__ == "__main__":
    unittest.main()
