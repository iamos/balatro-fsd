"""CPU-only Lua/Lupa unit tests for Phase 2B TCP bus & HUD Overlay FSM."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HAS_LUPA = LuaRuntime is not None

WALL_NOW = 1700000000


def _load_exporter_and_hud(load_hud: bool = True, load_exporter: bool = True) -> Any:
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(
        f"""
MOCK_FILES = {{}}
MOCK_WRITES = {{}}
MOCK_UNDERLYING_KEYS = {{}}
MOCK_TIME = 100.0
MOCK_WALL_TIME = {WALL_NOW}
MOCK_SCREEN_W = 1280
MOCK_SCREEN_H = 720
MOCK_RECV_QUEUE = {{}}
MOCK_SENT_LINES = {{}}
MOCK_SEND_CHUNK = nil
MOCK_SOCKET_CLOSED = false
MOCK_SELECT_TIMEOUTS = {{}}

local real_os = os
local function make_write_handle(path)
  return {{
    write = function(self, data)
      local arr = MOCK_WRITES[path]
      if not arr then
        arr = {{}}
        MOCK_WRITES[path] = arr
      end
      arr[#arr + 1] = tostring(data)
      return true
    end,
    flush = function(self) end,
    close = function(self) end,
  }}
end
os = {{
  time = function() return MOCK_WALL_TIME end,
  clock = function() return MOCK_TIME end,
  date = real_os.date,
  difftime = real_os.difftime,
  getenv = function(name) return nil end,
  execute = function(cmd) return 0 end,
  rename = function(a, b)
    local arr = MOCK_WRITES[a]
    if arr then
      MOCK_WRITES[b] = arr
      MOCK_WRITES[a] = nil
      MOCK_FILES[b] = table.concat(arr)
    end
    return true
  end,
  remove = function(a)
    MOCK_WRITES[a] = nil
    MOCK_FILES[a] = nil
    return true
  end,
}}
local real_io_open = io.open
io = {{
  open = function(path, mode)
    mode = mode or "r"
    if mode:find("w") or mode:find("a") then
      return make_write_handle(path)
    end
    local content = MOCK_FILES[path]
    if content == nil then
      return nil, "missing"
    end
    return {{
      read = function(self, n)
        if n == "*a" then return content end
        if n == "*l" then return content:match("([^\\n]*)") end
        if type(n) == "number" then return content:sub(1, n) end
        return content
      end,
      seek = function(self, whence) return #content end,
      close = function(self) end,
    }}
  end,
}}

love = {{
  timer = {{ getTime = function() return MOCK_TIME end, getFPS = function() return 60 end }},
  filesystem = {{
    getInfo = function(name)
      local key = tostring(name)
      local content = MOCK_FILES[key]
      if content == nil then
        content = MOCK_FILES["M:/hud/" .. key]
      end
      if content == nil then return nil end
      return {{ modtime = MOCK_WALL_TIME, size = #content }}
    end,
  }},
  graphics = {{
    getDimensions = function() return MOCK_SCREEN_W, MOCK_SCREEN_H end,
    getColor = function() return 1, 1, 1, 1 end,
    getFont = function()
      return {{
        getWidth = function(_, s) return #tostring(s) * 8 end,
        getHeight = function() return 14 end,
      }}
    end,
    setFont = function() end,
    setColor = function() end,
    setLineWidth = function() end,
    rectangle = function() end,
    print = function() end,
  }},
  update = function(dt) end,
  draw = function() end,
  keypressed = function(key)
    MOCK_UNDERLYING_KEYS[#MOCK_UNDERLYING_KEYS + 1] = tostring(key)
  end,
  mousepressed = function() end,
  mousemoved = function() end,
  mousereleased = function() end,
}}

MOCK_SOCKET_OBJ = {{
  settimeout = function(self, t) self.timeout = t end,
  connect = function(self, host, port)
    MOCK_SOCKET_CLOSED = false
    return 1
  end,
  send = function(self, data)
    if MOCK_SEND_CHUNK and #data > MOCK_SEND_CHUNK then
      local part = data:sub(1, MOCK_SEND_CHUNK)
      MOCK_SENT_LINES[#MOCK_SENT_LINES + 1] = part
      return MOCK_SEND_CHUNK
    end
    MOCK_SENT_LINES[#MOCK_SENT_LINES + 1] = data
    return #data
  end,
  receive = function(self, pattern, prefix)
    local item = table.remove(MOCK_RECV_QUEUE, 1)
    if item == nil then
      return nil, "timeout", prefix or ""
    end
    if item.err ~= nil then
      return nil, item.err, item.partial
    end
    return item.line, nil, nil
  end,
  close = function(self)
    MOCK_SOCKET_CLOSED = true
  end,
}}

MOCK_SOCKET_MODULE = {{
  tcp = function() return MOCK_SOCKET_OBJ end,
  select = function(recvt, sendt, timeout)
    MOCK_SELECT_TIMEOUTS[#MOCK_SELECT_TIMEOUTS + 1] = timeout
    return {{}}, sendt or {{}}
  end,
}}

package.preload["socket"] = function() return MOCK_SOCKET_MODULE end

G = {{
  STATES = {{
    BLIND_SELECT = 1,
    SELECTING_HAND = 2,
    ROUND_EVAL = 3,
    SHOP = 4,
    SMODS_BOOSTER_OPENED = 5,
    GAME_OVER = 6,
    GAME_WON = 7,
  }},
  STATE = 2,
  STATE_COMPLETE = true,
  CONTROLLER = {{ locked = false }},
  OVERLAY_MENU = false,
  GAME = {{
    ante = 1,
    round = 1,
    dollars = 4,
    chips = 0,
    round_resets = {{ ante = 1 }},
    current_round = {{ hands_left = 4, discards_left = 3 }},
    blind = {{ key = "bl_small", name = "Small Blind", chips = 300, mult = 1, dollars = 3 }},
  }},
  hand = {{
    cards = {{
      {{
        id = 1, key = "c_base",
        base = {{ suit = "Spades", value = "Ace" }},
        config = {{ card_key = "S_A" }},
      }},
      {{
        id = 2, key = "c_base",
        base = {{ suit = "Hearts", value = "King" }},
        config = {{ card_key = "H_K" }},
      }},
    }},
    highlighted = {{}},
    highlighted_count = 0,
  }},
  jokers = {{ cards = {{}} }},
  consumeables = {{ cards = {{}} }},
  deck = {{ cards = {{}} }},
  discard = {{ cards = {{}} }},
  play = {{ cards = {{}} }},
}}
"""
    )
    if load_exporter:
        lua.execute(EXPORTER_LUA.read_text(encoding="utf-8"))
        lua.execute(
            """
BalatroFSD_Exporter.configure({
  host = "127.0.0.1",
  port = 47830,
  min_push_interval_s = 0.0,
  mod_dir = "M:/hud/",
  fallback_path = "M:/hud/fsd_player_view.json",
  hud_control_path = "M:/hud/fsd_hud_control.json",
})
"""
        )
    if load_hud:
        lua.execute(HUD_LUA.read_text(encoding="utf-8"))
        lua.execute('BalatroFSD_HUD._mod_dir = "M:/hud/"')
    return lua


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class TestLuaTcpBusAndHudFsm(unittest.TestCase):
    def test_bus_layout_and_slot_reuse_1000_cycles(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
local bus = _G.BALATRO_FSD_BUS
assert(bus.version == 1)
assert(bus.exporter_to_hud.slot_count == 32)
assert(bus.hud_to_exporter.slot_count == 32)
ORIG_IN_REFS = {}
ORIG_OUT_REFS = {}
for i = 1, 32 do
  ORIG_IN_REFS[i] = bus.exporter_to_hud.slots[i]
  ORIG_OUT_REFS[i] = bus.hud_to_exporter.slots[i]
end
bus.tcp_connected = true
for i = 1, 1000 do
  local state_line = string.format(
    '{"type":"hud_state","seq":%d,"frame_id":%d,"board_fingerprint":"bf1","ui_fingerprint":"uf1","payload":{"status":"PLAYING","phase":"selecting_hand","step":%d,"updated_at":%d}}',
    i, i, i, MOCK_WALL_TIME
  )
  BalatroFSD_Exporter.bus_push_to_hud(i, "hud_state", i, "bf1", "uf1", state_line)
  BalatroFSD_HUD._poll_bus_inbound()
  local ctrl_line = string.format('{"paused":false,"pacing":"normal","seq":%d}', i)
  BalatroFSD_HUD._bus_push_control(ctrl_line, i, "bf1", "uf1", i)
  BalatroFSD_Exporter.drain_bus_outbound(MOCK_TIME)
end
assert(bus.exporter_to_hud.count == 0)
assert(bus.hud_to_exporter.count == 0)
for i = 1, 32 do
  assert(bus.exporter_to_hud.slots[i] == ORIG_IN_REFS[i], "inbound slot replaced")
  assert(bus.hud_to_exporter.slots[i] == ORIG_OUT_REFS[i], "outbound slot replaced")
end
"""
        )
        self.assertEqual(lua.eval("BalatroFSD_HUD.state.step"), 1000)

    def test_bus_overflow_prioritizes_confirm_ack_and_confirm_seq(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
local bus = _G.BALATRO_FSD_BUS
-- Push 1 confirm_ack then 40 hud_state frames into 32-slot exporter_to_hud
BalatroFSD_Exporter.bus_push_to_hud(
  1, "confirm_ack", 10, "bf_ok", "uf1",
  '{"type":"confirm_ack","seq":1,"frame_id":10,"board_fingerprint":"bf_ok","payload":{"confirm_ack_seq":7,"confirm_ack_fp":"bf_ok","confirm_ack_result":"accepted","board_fingerprint":"bf_ok","frame_id":10,"updated_at":1700000000}}'
)
for i = 2, 42 do
  BalatroFSD_Exporter.bus_push_to_hud(
    i, "hud_state", i, "bf_ok", "uf1",
    string.format(
      '{"type":"hud_state","seq":%d,"payload":'
      .. '{"status":"PLAYING","step":%d,"updated_at":1700000000}}',
      i, i
    )
  )
end
IN_DROPPED = bus.exporter_to_hud.dropped
IN_HAS_ACK = false
for off = 0, bus.exporter_to_hud.count - 1 do
  local idx = ((bus.exporter_to_hud.head - 1 + off) % bus.exporter_to_hud.slot_count) + 1
  if bus.exporter_to_hud.slots[idx].msg_type == "confirm_ack" then
    IN_HAS_ACK = true
  end
end

-- Push 1 confirm_seq control then 40 non-confirm controls into 32-slot hud_to_exporter
BalatroFSD_HUD._bus_push_control(
  '{"mode":"autopilot","confirm_seq":99,"confirm_board_fp":"bf_ok"}',
  10, "bf_ok", "uf1", 1
)
for i = 2, 42 do
  local msg = string.format('{"paused":false,"seq":%d}', i)
  BalatroFSD_HUD._bus_push_control(msg, 10, "bf_ok", "uf1", i)
end
OUT_DROPPED = bus.hud_to_exporter.dropped
OUT_HAS_CONFIRM = false
for off = 0, bus.hud_to_exporter.count - 1 do
  local idx = ((bus.hud_to_exporter.head - 1 + off) % bus.hud_to_exporter.slot_count) + 1
  if bus.hud_to_exporter.slots[idx].json:find('"confirm_seq"', 1, true) then
    OUT_HAS_CONFIRM = true
  end
end
"""
        )
        self.assertGreater(lua.eval("IN_DROPPED"), 0)
        self.assertTrue(lua.eval("IN_HAS_ACK"))
        self.assertGreater(lua.eval("OUT_DROPPED"), 0)
        self.assertTrue(lua.eval("OUT_HAS_CONFIRM"))

    def test_max_drain_per_frame_bounded_to_16(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
for i = 1, 25 do
  BalatroFSD_Exporter.bus_push_to_hud(
    i, "hud_state", i, "bf1", "uf1",
    string.format(
      '{"type":"hud_state","seq":%d,"payload":'
      .. '{"status":"PLAYING","step":%d,"updated_at":1700000000}}',
      i, i
    )
  )
  local msg = string.format('{"paused":false,"seq":%d}', i)
  BalatroFSD_HUD._bus_push_control(msg, i, "bf1", "uf1", i)
end
HUD_DRAINED_1 = BalatroFSD_HUD._poll_bus_inbound()
EXP_DRAINED_1 = BalatroFSD_Exporter.drain_bus_outbound(MOCK_TIME)
HUD_REM_1 = _G.BALATRO_FSD_BUS.exporter_to_hud.count
EXP_REM_1 = _G.BALATRO_FSD_BUS.hud_to_exporter.count
"""
        )
        self.assertEqual(lua.eval("HUD_DRAINED_1"), 16)
        self.assertEqual(lua.eval("HUD_REM_1"), 9)
        self.assertEqual(lua.eval("EXP_DRAINED_1"), 16)
        self.assertEqual(lua.eval("EXP_REM_1"), 9)

    def test_tcp_partial_buffering_crlf_and_overflow_cap(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
BalatroFSD_Exporter.push_once(G, MOCK_TIME)
assert(BalatroFSD_Exporter.is_tcp_connected())
-- Partial line arrives with err == "timeout"
MOCK_RECV_QUEUE = {
  {
    err = "timeout",
    partial = '{"type":"hud_state","seq":1,"frame_id":3,"board_fingerprint":"bfA",',
  },
}
local n1 = BalatroFSD_Exporter.poll_inbound(MOCK_TIME)
assert(n1 == 0)
assert(#BalatroFSD_Exporter._recv_buffer > 0)
-- Remainder arrives with CRLF
MOCK_RECV_QUEUE = {
  {
    line = BalatroFSD_Exporter._recv_buffer
      .. '"payload":{"status":"PLAYING","step":5,"updated_at":1700000000}}\\r',
  },
}
local n2 = BalatroFSD_Exporter.poll_inbound(MOCK_TIME)
assert(n2 == 1)
assert(BalatroFSD_Exporter._recv_buffer == "")
-- Verify bus received stripped line
BalatroFSD_HUD._poll_bus_inbound()
assert(BalatroFSD_HUD.state.step == 5)
assert(BalatroFSD_HUD.state.board_fingerprint == "bfA")

-- Overflow MAX_RECV_BUFFER_BYTES (65536) closes socket & clears buffer
MOCK_RECV_QUEUE = {
  { err = "timeout", partial = string.rep("x", 70000) },
}
BalatroFSD_Exporter.poll_inbound(MOCK_TIME)
OVERFLOW_CONNECTED = BalatroFSD_Exporter.is_tcp_connected()
OVERFLOW_BUF_LEN = #BalatroFSD_Exporter._recv_buffer
"""
        )
        self.assertFalse(lua.eval("OVERFLOW_CONNECTED"))
        self.assertEqual(lua.eval("OVERFLOW_BUF_LEN"), 0)
        # Ensure socket.select was never called with non-zero timeout
        timeouts = list(lua.eval("MOCK_SELECT_TIMEOUTS").values())
        for t in timeouts:
            self.assertEqual(t, 0)

    def test_control_fifo_separate_from_player_view_coalescing_slot(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
BalatroFSD_Exporter.push_once(G, MOCK_TIME)
MOCK_SENT_LINES = {}
-- Block socket send with timeout so partial player_view and control FIFO stay queued
local orig_send = MOCK_SOCKET_OBJ.send
MOCK_SOCKET_OBJ.send = function(self, data) return nil, "timeout" end
BalatroFSD_Exporter._send_buffer = '{"partial":'
BalatroFSD_Exporter._send_buffer_started = true
BalatroFSD_Exporter.enqueue_control_line('{"type":"hud_control","seq":10,"payload":{"confirm_seq":4,"confirm_board_fp":"bf1"}}\\n')
BalatroFSD_Exporter.enqueue_control_line('{"type":"hud_control","seq":11,"payload":{"mode":"autopilot"}}\\n')
-- Now send two player_view frames (coalesced to latest only)
BalatroFSD_Exporter.send_line('{"format":"jackdaw.player_view/1","v":1}', MOCK_TIME)
BalatroFSD_Exporter.send_line('{"format":"jackdaw.player_view/1","v":2}', MOCK_TIME)
CTRL_LEN = #BalatroFSD_Exporter._ctrl_outbound
PENDING_PV = BalatroFSD_Exporter._send_pending_line
-- Unblock send and complete the partial send; verify control FIFO drains before player_view
MOCK_SOCKET_OBJ.send = orig_send
BalatroFSD_Exporter._send_buffer = ""
BalatroFSD_Exporter._send_buffer_started = false
BalatroFSD_Exporter.drain_bus_outbound(MOCK_TIME)
BalatroFSD_Exporter.send_line('{"format":"jackdaw.player_view/1","v":3}', MOCK_TIME)
"""
        )
        self.assertEqual(lua.eval("CTRL_LEN"), 2)
        self.assertIn('"v":2', lua.eval("PENDING_PV"))
        sent = list(lua.eval("MOCK_SENT_LINES").values())
        self.assertTrue(any('"confirm_seq":4' in s for s in sent))
        self.assertTrue(any('"mode":"autopilot"' in s for s in sent))

    def test_fsd_meta_board_vs_ui_fingerprint_and_frame_id_monotonic(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
local ok1, p1 = BalatroFSD_Exporter.push_once(G, 100.0)
assert(ok1)
P1 = p1
-- Highlight-only change: frame_id must NOT increment, board_fingerprint stays identical
G.hand.highlighted = { G.hand.cards[1] }
G.hand.highlighted_count = 1
local sent_before = BalatroFSD_Exporter.stats.tcp_sends
local tick_hl = BalatroFSD_Exporter.tick(G, 101.0)
assert(tick_hl == false)
assert(BalatroFSD_Exporter.stats.tcp_sends == sent_before)
local v_hl = BalatroFSD_Exporter.serialize_player_view(G, 101.0)
FID_1 = BalatroFSD_Exporter._frame_id
BFP_1 = v_hl.fsd_meta.board_fingerprint
SFP_1 = v_hl.fsd_meta.state_fingerprint
UFP_1 = v_hl.fsd_meta.ui_fingerprint

-- Board change (dollars): frame_id MUST increment
G.GAME.dollars = 9
local ok2, p2 = BalatroFSD_Exporter.push_once(G, 102.0)
assert(ok2)
P2 = p2
FID_2 = BalatroFSD_Exporter._frame_id
"""
        )
        p1 = json.loads(lua.eval("P1"))
        p2 = json.loads(lua.eval("P2"))
        self.assertEqual(p1["fsd_meta"]["board_fingerprint"], p1["fsd_meta"]["state_fingerprint"])
        self.assertEqual(lua.eval("BFP_1"), p1["fsd_meta"]["board_fingerprint"])
        self.assertEqual(lua.eval("SFP_1"), p1["fsd_meta"]["state_fingerprint"])
        self.assertNotEqual(lua.eval("UFP_1"), p1["fsd_meta"]["ui_fingerprint"])
        self.assertEqual(lua.eval("FID_1"), 1)
        self.assertEqual(lua.eval("FID_2"), 2)
        self.assertEqual(p1["fsd_meta"]["frame_id"], 1)
        self.assertEqual(p2["fsd_meta"]["frame_id"], 2)

    def test_hud_fsm_transitions_timeout_yield_blocks_space_and_hide_guards(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
_G.BALATRO_FSD_BUS.tcp_connected = true
local st = BalatroFSD_HUD.state
st.status = "PLAYING"
st.phase = "selecting_hand"
st.mode = "autopilot"
st.updated_at = MOCK_WALL_TIME
st.board_fingerprint = "bf_1"
st.ui_fingerprint = "uf_0"
st.frame_id = 10
st.target_indices = { 0 }
BalatroFSD_HUD.control.mode = "autopilot"
BalatroFSD_HUD._last_receive_t = MOCK_TIME

-- DISCONNECTED -> HIDDEN -> RENDER_OVERLAY -> HIGHLIGHT_OWNED
S1 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
S2 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
S3 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(S1 == "HIDDEN")
assert(S2 == "RENDER_OVERLAY")
assert(S3 == "HIGHLIGHT_OWNED")

-- User selects different card -> HIGHLIGHT_YIELDED; Space MUST NOT confirm
G.hand.highlighted = { G.hand.cards[2] }
S4 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(S4 == "HIGHLIGHT_YIELDED")
local seq_before = BalatroFSD_HUD.control.confirm_seq
local consumed_yield = BalatroFSD_HUD._handle_keypressed("space")
assert(consumed_yield == true)
assert(BalatroFSD_HUD.control.confirm_seq == seq_before)
assert(BalatroFSD_HUD.fsm.state == "HIGHLIGHT_YIELDED")

-- Return to recommended highlight -> HIGHLIGHT_OWNED -> Space enters CONFIRM_PENDING
G.hand.highlighted = { G.hand.cards[1] }
S5 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(S5 == "HIGHLIGHT_OWNED")
local consumed_ok = BalatroFSD_HUD._handle_keypressed("space")
assert(consumed_ok == true)
assert(BalatroFSD_HUD.fsm.state == "CONFIRM_PENDING")
assert(BalatroFSD_HUD.control.confirm_seq == seq_before + 1)

-- CONFIRM_PENDING 1.5s timeout -> HIDDEN (no UI deadlock)
S6 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME + 1.51, now_wall = MOCK_WALL_TIME })
assert(S6 == "HIDDEN")

-- G.OVERLAY_MENU hide guard
BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(BalatroFSD_HUD.fsm.state == "RENDER_OVERLAY")
G.OVERLAY_MENU = true
S7 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(S7 == "HIDDEN")
G.OVERLAY_MENU = false

-- frame_id mismatch hide guard
BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(BalatroFSD_HUD.fsm.state == "RENDER_OVERLAY")
S8 = BalatroFSD_HUD._step_hud_fsm({
  now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME, live_frame_id = 99,
})
assert(S8 == "HIDDEN")

-- ACTION_STALE_S (2.5s) hide guard
BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME, now_wall = MOCK_WALL_TIME })
assert(BalatroFSD_HUD.fsm.state == "RENDER_OVERLAY")
S9 = BalatroFSD_HUD._step_hud_fsm({
  now_s = MOCK_TIME + 3.0, now_wall = MOCK_WALL_TIME + 3, last_receive_s = MOCK_TIME,
})
assert(S9 == "HIDDEN")

-- STALE_TIMEOUT_S (10.0s) -> DISCONNECTED
S10 = BalatroFSD_HUD._step_hud_fsm({ now_s = MOCK_TIME + 11.0, now_wall = MOCK_WALL_TIME + 11 })
assert(S10 == "DISCONNECTED")
"""
        )

    def test_f5_mode_cycle_f6_pace_f9_preserved_space_consumed_no_leak(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            """
-- F5 cycle: fsd -> advisor -> autopilot -> fsd
assert(BalatroFSD_HUD.control.mode == "fsd")
love.keypressed("f5")
M1 = BalatroFSD_HUD.control.mode
love.keypressed("f5")
M2 = BalatroFSD_HUD.control.mode
love.keypressed("f5")
M3 = BalatroFSD_HUD.control.mode
assert(M1 == "advisor" and M2 == "autopilot" and M3 == "fsd")

-- F6 label is [F6] Pace and F9 Auto preserved
local specs = BalatroFSD_HUD._button_specs(false)
LABELS = {}
for i = 1, #specs do
  LABELS[#LABELS + 1] = specs[i].label
end
LINES = BalatroFSD_HUD._build_display_lines()

-- Space consumed in Auto Pilot (does NOT leak to underlying love.keypressed)
BalatroFSD_HUD.control.mode = "autopilot"
MOCK_UNDERLYING_KEYS = {}
love.keypressed("space")
UNDERLYING_AFTER_AUTOPILOT_SPACE = #MOCK_UNDERLYING_KEYS

-- In FSD mode, Space is NOT consumed
BalatroFSD_HUD.control.mode = "fsd"
love.keypressed("space")
UNDERLYING_AFTER_FSD_SPACE = #MOCK_UNDERLYING_KEYS
"""
        )
        labels = list(lua.eval("LABELS").values())
        self.assertTrue(any(lbl.startswith("[F5] Mode:") for lbl in labels))
        self.assertTrue(any(lbl.startswith("[F6] Pace:") for lbl in labels))
        self.assertTrue(any(lbl.startswith("[F9] Auto:") for lbl in labels))
        self.assertIn("[F6] Pace", lua.eval("LINES.shortcuts"))
        self.assertNotIn("[F6] Mode", lua.eval("LINES.shortcuts"))
        self.assertEqual(lua.eval("UNDERLYING_AFTER_AUTOPILOT_SPACE"), 0)
        self.assertEqual(lua.eval("UNDERLYING_AFTER_FSD_SPACE"), 1)

    def test_disk_fallback_used_when_tcp_disconnected(self) -> None:
        lua = _load_exporter_and_hud()
        lua.execute(
            f"""
_G.BALATRO_FSD_BUS.tcp_connected = false
MOCK_FILES["M:/hud/fsd_hud_state.json"] = (
    '{{"status":"RUNNING","step":42,"phase":"selecting_hand","updated_at":{WALL_NOW}}}'
)
BalatroFSD_HUD._last_poll_t = -1
love.update(0.016)
DISK_STEP = BalatroFSD_HUD.state.step
DISK_STATUS = BalatroFSD_HUD.state.status
"""
        )
        self.assertEqual(lua.eval("DISK_STEP"), 42)
        self.assertEqual(lua.eval("DISK_STATUS"), "RUNNING")

    def test_bus_state_missing_updated_at_stays_live_and_stale_disconnects(self) -> None:
        lua = _load_exporter_and_hud()
        script = """
_G.BALATRO_FSD_BUS.tcp_connected = true
BalatroFSD_HUD._launching_until_t = 0
local push_seq = 0
local function push_and_update(payload_json)
  push_seq = push_seq + 1
  local line = '{"type":"hud_state","seq":' .. push_seq
    .. ',"frame_id":' .. push_seq
    .. ',"board_fingerprint":"bfp","ui_fingerprint":"ui","payload":'
    .. payload_json .. '}'
  BalatroFSD_Exporter.bus_push_to_hud(push_seq, "hud_state", push_seq, "bfp", "ui", line)
  MOCK_TIME = MOCK_TIME + 0.05
  love.update(0.016)
end

-- Missing updated_at defaults to wall_now (stays PLAYING)
push_and_update('{"status":"PLAYING","step":7,"phase":"selecting_hand"}')
S_MISSING = BalatroFSD_HUD.state.status
U_MISSING = BalatroFSD_HUD.state.updated_at

-- Non-positive updated_at defaults to wall_now (stays DWELL)
push_and_update('{"status":"DWELL","step":8,"phase":"selecting_hand","updated_at":0}')
S_ZERO = BalatroFSD_HUD.state.status
U_ZERO = BalatroFSD_HUD.state.updated_at

-- Explicit stale updated_at still trips STALE_TIMEOUT_S -> DISCONNECTED
push_and_update('{"status":"PLAYING","step":9,"phase":"selecting_hand","updated_at":__STALE__}')
S_STALE = BalatroFSD_HUD.state.status
""".replace("__STALE__", str(WALL_NOW - 20))
        lua.execute(script)
        self.assertEqual(lua.eval("S_MISSING"), "PLAYING")
        self.assertEqual(int(lua.eval("U_MISSING")), WALL_NOW)
        self.assertEqual(lua.eval("S_ZERO"), "DWELL")
        self.assertEqual(int(lua.eval("U_ZERO")), WALL_NOW)
        self.assertEqual(lua.eval("S_STALE"), "DISCONNECTED")

    def test_update_status_polled_while_tcp_connected(self) -> None:
        lua = _load_exporter_and_hud()
        script = """
_G.BALATRO_FSD_BUS.tcp_connected = true
MOCK_FILES["M:/hud/fsd_update_status.json"] = (
    '{"phase":"updated","message":"Updated to v1.2.3","seq":5,"updated_at":__NOW__}'
)
BalatroFSD_HUD._update_last_poll_t = -1
love.update(0.016)
UPDATE_LINE = BalatroFSD_HUD._update_status_line()
""".replace("__NOW__", str(WALL_NOW))
        lua.execute(script)
        self.assertEqual(lua.eval("UPDATE_LINE"), "Updated to v1.2.3")


if __name__ == "__main__":
    unittest.main()
