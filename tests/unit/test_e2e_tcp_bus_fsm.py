"""End-to-end loopback TCP + Lua/Lupa + Python AgentFSM integration tests.

Exercises the locked duplex NDJSON contract across:
- Python :class:`PlayerViewStreamReceiver` bound on ``127.0.0.1:0``
- Python :class:`AgentFSM`
- Lupa-hosted ``BalatroFSD_Exporter.lua`` and ``BalatroFSD_HUD.lua`` wired
  through a non-blocking real loopback TCP socket shim implementing LuaSocket's
  ``connect`` / ``settimeout`` / ``send`` / ``receive("*l", partial)`` /
  ``close`` contract.
"""

from __future__ import annotations

import json
import socket
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    CONFIRM_ACK_QUEUE_MAXLEN,
    CONTROL_QUEUE_MAXLEN,
    CompanionStreamConfig,
    PlayerViewStreamReceiver,
    write_atomic_json,
)
from balatro_fsd.bridge.live_state_source import LiveStateSource
from balatro_fsd.live.agent_fsm import (
    CONFIRM_ACCEPTED,
    CONFIRM_ACK_TIMEOUT_S,
    CONFIRM_REJECTED_MODE,
    CONFIRM_REJECTED_STALE,
    HUD_MODE_AUTOPILOT,
    HUD_MODE_FSD,
    HUD_MODE_HINT,
    MAX_TRANSITION_WAIT_S,
    AgentFSM,
    AgentFSMState,
)
from balatro_fsd.schema import OperationMode

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HAS_LUPA = LuaRuntime is not None

WALL_NOW = 1700000000


class _RealLoopbackSocketBridge:
    """LuaSocket-compatible non-blocking shim backed by a real loopback TCP socket."""

    def __init__(self, *, allow_connect: bool = True) -> None:
        self.sock: socket.socket | None = None
        self.allow_connect = allow_connect
        self.rx_buf = bytearray()
        self.connect_calls = 0
        self.close_calls = 0

    def connect(self, host: str, port: int) -> tuple[int | None, str | None]:
        self.connect_calls += 1
        if not self.allow_connect:
            return (None, "connection refused")
        try:
            sock = socket.create_connection((str(host), int(port)), timeout=0.5)
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock = sock
            self.rx_buf.clear()
            return (1, None)
        except OSError as exc:
            return (None, str(exc))

    def send(self, data: str | bytes) -> tuple[int | None, str | None]:
        if self.sock is None:
            return (None, "closed")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        try:
            sent = self.sock.send(raw)
            return (sent, None)
        except BlockingIOError, InterruptedError:
            return (0, "timeout")
        except OSError as exc:
            return (None, str(exc))

    def receive_line(self, prefix: str = "") -> tuple[str | None, str | None, str]:
        if self.sock is None:
            return (None, "closed", prefix or "")
        buf = bytearray((prefix or "").encode("utf-8"))
        # Preserve any unread bytes buffered from earlier calls.
        if self.rx_buf:
            buf.extend(self.rx_buf)
            self.rx_buf.clear()
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    if not buf:
                        return (None, "closed", "")
                    break
                buf.extend(chunk)
        except BlockingIOError, InterruptedError:
            pass
        except OSError as exc:
            return (None, str(exc), buf.decode("utf-8", errors="replace"))

        nl = buf.find(b"\n")
        if nl >= 0:
            line = bytes(buf[:nl]).decode("utf-8")
            rem = bytes(buf[nl + 1 :])
            if rem:
                self.rx_buf.extend(rem)
            return (line, None, "")
        return (None, "timeout", buf.decode("utf-8"))

    def close(self) -> None:
        self.close_calls += 1
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        self.rx_buf.clear()

    def force_disconnect(self) -> None:
        self.close()


class _LuaNode:
    """Hosts BalatroFSD_Exporter.lua + BalatroFSD_HUD.lua inside Lupa."""

    def __init__(self, bridge: _RealLoopbackSocketBridge, port: int, fallback_path: Path) -> None:
        if LuaRuntime is None:
            raise unittest.SkipTest("lupa unavailable")
        self.bridge = bridge
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.lua.globals().PY_BRIDGE = bridge
        self.lua.execute(
            f"""
MOCK_FILES = {{}}
MOCK_WRITES = {{}}
MOCK_TIME = 100.0
MOCK_WALL_TIME = {WALL_NOW}
MOCK_SCREEN_W = 1280
MOCK_SCREEN_H = 720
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
io = {{
  open = function(path, mode)
    mode = mode or "r"
    if mode:find("w") or mode:find("a") then
      return make_write_handle(path)
    end
    local content = MOCK_FILES[path]
    if content == nil then return nil, "missing" end
    return {{
      read = function(self, fmt) return content end,
      seek = function(self, whence) return #content end,
      close = function(self) end,
    }}
  end,
}}
love = {{
  timer = {{
    getTime = function() return MOCK_TIME end,
    getFPS = function() return 60 end,
    getDelta = function() return 1 / 60 end,
  }},
  filesystem = {{
    getSaveDirectory = function() return "mock_save" end,
    getInfo = function(p) return nil end,
    read = function(p) return nil end,
    write = function(p, c) MOCK_FILES[p] = c; return true end,
  }},
  graphics = {{
    getWidth = function() return MOCK_SCREEN_W end,
    getHeight = function() return MOCK_SCREEN_H end,
  }},
}}
local function make_real_sock()
  local sock = {{}}
  function sock:settimeout(t) return 1 end
  function sock:setoption(k, v) return 1 end
  function sock:connect(host, port)
    local ok, err = PY_BRIDGE:connect(host, port)
    if ok then return 1 end
    return nil, err
  end
  function sock:send(data)
    local n, err = PY_BRIDGE:send(data)
    if n ~= nil then return n end
    return nil, err
  end
  function sock:receive(pat, partial)
    local line, err, rem = PY_BRIDGE:receive_line(partial or "")
    if line ~= nil then return line, nil, "" end
    return nil, err, rem
  end
  function sock:close()
    PY_BRIDGE:close()
    return 1
  end
  return sock
end
package.loaded["socket"] = {{
  tcp = make_real_sock,
  select = function(r, w, timeout) return r or {{}}, w or {{}}, nil end,
}}
G = {{
  STATE = 1,
  STATES = {{
    SELECTING_HAND = 1,
    HAND_PLAYED = 2,
    DRAW_TO_HAND = 3,
    GAME_OVER = 4,
    SHOP = 5,
    PLAY_TAROT = 6,
    BLIND_SELECT = 7,
    ROUND_EVAL = 8,
    MENU = 11,
    SPLASH = 13,
    SMODS_BOOSTER_OPENED = 999,
  }},
  GAME = {{
    round_resets = {{
      ante = 1,
      blind_states = {{ Small = "Current", Big = "Upcoming", Boss = "Upcoming" }},
    }},
    blind = {{ chips = 300, name = "Small Blind" }},
    current_round = {{ hands_left = 4, discards_left = 3, hands_played = 0, discards_used = 0 }},
    chips = 0,
    dollars = 4,
    round = 1,
    selected_back = {{ name = "Red Deck" }},
    stake = 1,
    probabilities = {{ normal = 1 }},
    hand_size = 8,
    won = false,
  }},
  hand = {{
    config = {{ card_limit = 8 }},
    cards = {{
      {{
        base = {{ suit = "Spades", value = "Ace" }},
        config = {{ card_key = "S_A", center = {{ key = "c_base" }} }},
        ability = {{}},
      }},
      {{
        base = {{ suit = "Hearts", value = "King" }},
        config = {{ card_key = "H_K", center = {{ key = "c_base" }} }},
        ability = {{}},
      }},
      {{
        base = {{ suit = "Clubs", value = "Queen" }},
        config = {{ card_key = "C_Q", center = {{ key = "c_base" }} }},
        ability = {{}},
      }},
    }},
    highlighted = {{}},
    highlighted_count = 0,
  }},
  jokers = {{ config = {{ card_limit = 5 }}, cards = {{}} }},
  consumeables = {{ config = {{ card_limit = 2 }}, cards = {{}} }},
  deck = {{ cards = {{}} }},
  discard = {{ cards = {{}} }},
  play = {{ cards = {{}} }},
  CONTROLLER = {{ locked = false }},
  E_MANAGER = {{ queues = {{ base = {{}}, main = {{}}, other = {{}} }} }},
  OVERLAY_MENU = nil,
}}
"""
        )
        self.lua.execute(EXPORTER_LUA.read_text(encoding="utf-8"))
        self.lua.execute(HUD_LUA.read_text(encoding="utf-8"))
        self.exporter = self.lua.globals().BalatroFSD_Exporter
        self.hud = self.lua.globals().BalatroFSD_HUD
        self.lua.execute(
            f"""
BalatroFSD_Exporter.configure({{
  enabled = true,
  host = "127.0.0.1",
  port = {int(port)},
  fallback_path = {json.dumps(str(fallback_path))},
  min_push_interval_s = 0.0,
  reconnect_backoff_s = 0.1,
}})
BalatroFSD_HUD.state.updated_at = MOCK_WALL_TIME
BalatroFSD_HUD.control.mode = "fsd"
BalatroFSD_HUD.control.paused = false
"""
        )

    def set_time(self, now_s: float, wall_s: float | None = None) -> None:
        self.lua.globals().MOCK_TIME = float(now_s)
        if wall_s is not None:
            self.lua.globals().MOCK_WALL_TIME = float(wall_s)

    def push_view(self, now_s: float) -> bool:
        self.set_time(now_s)
        ok, _payload = self.exporter.push_once(self.lua.globals().G, float(now_s))
        return bool(ok)

    def pump_inbound(self, now_s: float) -> int:
        self.set_time(now_s)
        recvd = int(self.exporter.poll_inbound(float(now_s)))
        drained = int(self.hud._poll_bus_inbound())
        return recvd + drained

    def pump_outbound(self, now_s: float) -> int:
        self.set_time(now_s)
        return int(self.exporter.drain_bus_outbound(float(now_s)))

    def step_fsm(self, **ctx: Any) -> str:
        lua_ctx = self.lua.table_from(ctx)
        return str(self.hud._step_hud_fsm(lua_ctx))

    def user_select_card(self, card_index_1based: int) -> None:
        self.lua.execute(
            f"""
local c = G.hand.cards[{int(card_index_1based)}]
G.hand.highlighted = {{ c }}
G.hand.highlighted_count = 1
"""
        )

    def clear_highlight(self) -> None:
        self.lua.execute(
            """
G.hand.highlighted = {}
G.hand.highlighted_count = 0
"""
        )

    def change_board_chips(self, chips: int) -> None:
        self.lua.execute(f"G.GAME.chips = {int(chips)}")


def _make_hud_state_payload(
    *,
    board_fp: str,
    ui_fp: str,
    frame_id: int,
    step: int,
    mode: str = "fsd",
    status: str = "PLAY",
    target_indices: list[int] | None = None,
    updated_at: float = WALL_NOW,
) -> dict[str, Any]:
    return {
        "status": status,
        "step": step,
        "phase": "selecting_hand",
        "ante": 1,
        "round": 1,
        "wins": 0,
        "losses": 0,
        "mode": mode,
        "paused": False,
        "target_indices": [0, 1] if target_indices is None else target_indices,
        "board_fingerprint": board_fp,
        "ui_fingerprint": ui_fp,
        "frame_id": frame_id,
        "updated_at": updated_at,
        "dwell_active": mode == "fsd",
        "dwell_pad_ms": 0,
    }


def _poll_receiver_until(
    rx: PlayerViewStreamReceiver, timeout_s: float = 1.0
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        view = rx.poll(timeout=0.02)
        if view is not None:
            return view
    return None


def _drain_controls_until(
    rx: PlayerViewStreamReceiver, count: int = 1, timeout_s: float = 1.0
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s
    while len(out) < count and time.monotonic() < deadline:
        rx.poll(timeout=0.02)
        out.extend(rx.drain_controls())
    return out


def _pump_lua_until_bus(node: _LuaNode, now_s: float, timeout_s: float = 1.0) -> int:
    total = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        got = node.pump_inbound(now_s)
        total += got
        if total > 0:
            break
        time.sleep(0.01)
    return total


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class TestE2ETcpBusAndFSM(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.fallback_path = Path(self._tmp.name) / "fsd_player_view.json"
        self.rx = PlayerViewStreamReceiver(
            CompanionStreamConfig(
                host="127.0.0.1",
                port=0,
                fallback_path=self.fallback_path,
                fallback_poll_interval_s=0.05,
                backoff_initial_s=0.02,
                backoff_max_s=0.1,
            )
        ).start()
        self.bridge = _RealLoopbackSocketBridge()
        self.node = _LuaNode(self.bridge, self.rx.port, self.fallback_path)

    def tearDown(self) -> None:
        self.bridge.close()
        self.rx.close()
        self._tmp.cleanup()

    def test_01_fsd_full_cycle_single_forward_and_transition(self) -> None:
        """player_view -> single forward -> hud_state -> 0ms bus -> DWELL -> TRANSITIONING."""
        fsm = AgentFSM(hud_mode=HUD_MODE_FSD)
        self.assertTrue(self.node.push_view(100.0))

        view = _poll_receiver_until(self.rx)
        self.assertIsNotNone(view)
        assert view is not None
        meta = self.rx.latest_envelope_meta
        self.assertIsNotNone(meta)
        assert meta is not None
        board_fp = meta["board_fingerprint"]
        ui_fp = meta["ui_fingerprint"]
        frame_id = meta["frame_id"]
        self.assertTrue(board_fp)
        self.assertGreaterEqual(frame_id, 1)

        inferences = 0
        if fsm.observe_board(
            board_fp, ui_fingerprint=ui_fp, frame_id=frame_id, phase="selecting_hand", now=100.0
        ):
            inferences += 1
            fsm.record_inference(
                board_fp,
                {"action": "play"},
                phase="selecting_hand",
                frame_id=frame_id,
                ui_fingerprint=ui_fp,
                now=100.0,
            )
        self.assertEqual(inferences, 1)
        self.assertEqual(fsm.state, AgentFSMState.DWELL)

        hud_payload = _make_hud_state_payload(
            board_fp=board_fp, ui_fp=ui_fp, frame_id=frame_id, step=1, mode="fsd"
        )
        seq = self.rx.send_hud_state(
            hud_payload,
            frame_id=frame_id,
            board_fingerprint=board_fp,
            ui_fingerprint=ui_fp,
        )
        self.assertIsNotNone(seq)

        self.assertGreater(_pump_lua_until_bus(self.node, 100.05), 0)
        self.assertEqual(self.node.hud.state.board_fingerprint, board_fp)
        self.assertEqual(self.node.hud.state.frame_id, frame_id)
        self.assertEqual(
            self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05), "HIDDEN"
        )
        self.assertEqual(
            self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05),
            "RENDER_OVERLAY",
        )
        self.assertEqual(
            self.node.step_fsm(now_s=100.06, now_wall=WALL_NOW, last_receive_s=100.05),
            "HIGHLIGHT_OWNED",
        )

        auth = fsm.authorize_execution(decision_should_execute=True, dwell_ready=True)
        self.assertTrue(auth.should_execute)
        self.assertEqual(auth.operation_mode, OperationMode.FSD)
        fsm.mark_executing()
        fsm.enter_transition(now=100.1)
        self.assertEqual(fsm.state, AgentFSMState.TRANSITIONING)

        # Next frame finishes transition and triggers a fresh inference.
        self.node.change_board_chips(120)
        self.assertTrue(self.node.push_view(100.5))
        view2 = _poll_receiver_until(self.rx)
        self.assertIsNotNone(view2)
        meta2 = self.rx.latest_envelope_meta
        assert meta2 is not None
        self.assertNotEqual(meta2["board_fingerprint"], board_fp)
        fsm.finish_transition(has_active_run=True, now=100.5)
        self.assertEqual(fsm.state, AgentFSMState.INFERRING)
        self.assertTrue(
            fsm.observe_board(meta2["board_fingerprint"], frame_id=meta2["frame_id"], now=100.5)
        )

    def test_02_autopilot_space_confirm_and_stale_reject(self) -> None:
        """Space confirm -> hud_control -> confirm_ack(accepted); stale fp -> rejected_stale."""
        fsm = AgentFSM(hud_mode=HUD_MODE_AUTOPILOT)
        self.node.lua.execute('BalatroFSD_HUD.control.mode = "autopilot"')
        self.assertTrue(self.node.push_view(100.0))
        view = _poll_receiver_until(self.rx)
        self.assertIsNotNone(view)
        meta = self.rx.latest_envelope_meta
        assert meta is not None
        board_fp = meta["board_fingerprint"]
        ui_fp = meta["ui_fingerprint"]
        frame_id = meta["frame_id"]

        fsm.observe_board(board_fp, ui_fingerprint=ui_fp, frame_id=frame_id, now=100.0)
        fsm.record_inference(
            board_fp, {"action": "play"}, frame_id=frame_id, ui_fingerprint=ui_fp, now=100.0
        )
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_CONFIRM)

        self.rx.send_hud_state(
            _make_hud_state_payload(
                board_fp=board_fp, ui_fp=ui_fp, frame_id=frame_id, step=1, mode="autopilot"
            ),
            frame_id=frame_id,
            board_fingerprint=board_fp,
            ui_fingerprint=ui_fp,
        )
        _pump_lua_until_bus(self.node, 100.05)
        self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05)
        self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05)
        self.node.step_fsm(now_s=100.06, now_wall=WALL_NOW, last_receive_s=100.05)
        self.assertEqual(self.node.hud.fsm.state, "HIGHLIGHT_OWNED")

        # Space confirm pushed onto Lua bus -> drained over real TCP to Python.
        self.assertTrue(bool(self.node.hud._handle_space_confirm(100.07)))
        self.assertEqual(self.node.hud.fsm.state, "CONFIRM_PENDING")
        self.assertGreater(self.node.pump_outbound(100.08), 0)

        controls = _drain_controls_until(self.rx, count=1)
        self.assertEqual(len(controls), 1)
        payload = controls[0]["payload"]
        ack = fsm.handle_confirm(
            int(payload["confirm_seq"]), str(payload["confirm_board_fp"]), now=WALL_NOW
        )
        self.assertIsNotNone(ack)
        assert ack is not None
        self.assertEqual(ack.confirm_ack_result, CONFIRM_ACCEPTED)
        self.assertTrue(fsm.authorize_execution(decision_should_execute=True).should_execute)

        self.rx.send_confirm_ack(
            ack.to_payload(), frame_id=frame_id, board_fingerprint=board_fp, ui_fingerprint=ui_fp
        )
        _pump_lua_until_bus(self.node, 100.1)
        self.assertEqual(self.node.hud.state.confirm_ack_result, CONFIRM_ACCEPTED)
        self.assertEqual(
            self.node.step_fsm(now_s=100.1, now_wall=WALL_NOW, last_receive_s=100.1), "HIDDEN"
        )

        # Stale confirm_board_fp must be rejected.
        fsm.observe_board("new_board_fp", frame_id=frame_id + 1, now=100.2)
        fsm.record_inference("new_board_fp", {"action": "play"}, frame_id=frame_id + 1, now=100.2)
        stale_ack = fsm.handle_confirm(int(payload["confirm_seq"]) + 1, board_fp, now=WALL_NOW + 1)
        self.assertIsNotNone(stale_ack)
        assert stale_ack is not None
        self.assertEqual(stale_ack.confirm_ack_result, CONFIRM_REJECTED_STALE)
        self.assertEqual(fsm.state, AgentFSMState.INFERRING)

    def test_03_user_card_click_yields_hud_with_zero_reinference(self) -> None:
        """ui_fingerprint-only change -> HIGHLIGHT_YIELDED, Space blocked, 0 re-inferences."""
        fsm = AgentFSM(hud_mode=HUD_MODE_AUTOPILOT)
        self.node.lua.execute('BalatroFSD_HUD.control.mode = "autopilot"')
        self.assertTrue(self.node.push_view(100.0))
        _poll_receiver_until(self.rx)
        meta = self.rx.latest_envelope_meta
        assert meta is not None
        board_fp = meta["board_fingerprint"]
        ui_fp = meta["ui_fingerprint"]
        frame_id = meta["frame_id"]

        inferences = 0
        if fsm.observe_board(board_fp, ui_fingerprint=ui_fp, frame_id=frame_id, now=100.0):
            inferences += 1
            fsm.record_inference(
                board_fp, {"action": "play"}, frame_id=frame_id, ui_fingerprint=ui_fp, now=100.0
            )

        self.rx.send_hud_state(
            _make_hud_state_payload(
                board_fp=board_fp, ui_fp=ui_fp, frame_id=frame_id, step=1, mode="autopilot"
            ),
            frame_id=frame_id,
            board_fingerprint=board_fp,
            ui_fingerprint=ui_fp,
        )
        _pump_lua_until_bus(self.node, 100.05)
        self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05)
        self.node.step_fsm(now_s=100.05, now_wall=WALL_NOW, last_receive_s=100.05)
        self.node.step_fsm(now_s=100.06, now_wall=WALL_NOW, last_receive_s=100.05)
        self.assertEqual(self.node.hud.fsm.state, "HIGHLIGHT_OWNED")

        # User clicks card 3 (does not match recommended [0, 1]).
        self.node.user_select_card(3)
        self.assertEqual(
            self.node.step_fsm(
                now_s=100.07,
                now_wall=WALL_NOW,
                last_receive_s=100.05,
                ui_fingerprint="ui_user_click",
            ),
            "HIGHLIGHT_YIELDED",
        )
        # Space confirm is consumed (no leak to Balatro) but blocked while yielded.
        prev_confirm_seq = int(self.node.hud.control.confirm_seq or 0)
        self.assertTrue(bool(self.node.hud._handle_space_confirm(100.08)))
        self.assertEqual(self.node.hud.fsm.state, "HIGHLIGHT_YIELDED")
        self.assertEqual(int(self.node.hud.control.confirm_seq or 0), prev_confirm_seq)
        self.assertEqual(self.node.pump_outbound(100.09), 0)

        # Python AgentFSM sees ui_fingerprint-only change -> cache HIT (0 re-inferences).
        cache_miss = fsm.observe_board(
            board_fp, ui_fingerprint="ui_user_click", frame_id=frame_id, now=100.08
        )
        self.assertFalse(cache_miss)
        self.assertEqual(inferences, 1)

    def test_04_hint_mode_blocks_execution_and_rejects_confirm(self) -> None:
        """Hint mode: should_execute=False, 0 RPC calls, Space confirm -> rejected_mode."""
        fsm = AgentFSM(hud_mode=HUD_MODE_HINT)
        rpc_calls = 0
        fsm.observe_board("bfp_hint", frame_id=1, now=100.0)
        fsm.record_inference("bfp_hint", {"action": "play"}, frame_id=1, now=100.0)
        auth = fsm.authorize_execution(decision_should_execute=True, dwell_ready=True)
        self.assertFalse(auth.should_execute)
        self.assertEqual(auth.operation_mode, OperationMode.ADVISOR)
        if auth.should_execute:
            rpc_calls += 1
        self.assertEqual(rpc_calls, 0)

        ack = fsm.handle_confirm(1, "bfp_hint", now=WALL_NOW)
        self.assertIsNotNone(ack)
        assert ack is not None
        self.assertEqual(ack.confirm_ack_result, CONFIRM_REJECTED_MODE)
        self.assertEqual(fsm.state, AgentFSMState.AWAIT_MANUAL)

    def test_05_deadlock_timeout_escapes(self) -> None:
        """TRANSITIONING timeout (8.0s) -> INFERRING; CONFIRM_PENDING timeout (1.5s) -> HIDDEN."""
        fsm = AgentFSM(hud_mode=HUD_MODE_FSD)
        fsm.observe_board("bfp_t", frame_id=1, now=100.0)
        fsm.record_inference("bfp_t", {"action": "play"}, frame_id=1, now=100.0)
        fsm.enter_transition(now=100.0)
        self.assertIsNone(fsm.check_transition_timeout(now=100.0 + MAX_TRANSITION_WAIT_S - 0.1))
        self.assertEqual(
            fsm.check_transition_timeout(now=100.0 + MAX_TRANSITION_WAIT_S),
            AgentFSMState.INFERRING,
        )

        # Lua CONFIRM_PENDING 1.5s timeout -> HIDDEN
        self.node.lua.execute('BalatroFSD_HUD.control.mode = "autopilot"')
        self.node.lua.execute(
            f"""
BalatroFSD_HUD.state.status = "PLAY"
BalatroFSD_HUD.state.phase = "selecting_hand"
BalatroFSD_HUD.state.board_fingerprint = "bfp_c"
BalatroFSD_HUD.state.frame_id = 5
BalatroFSD_HUD.state.target_indices = {{0, 1}}
BalatroFSD_HUD.state.updated_at = {WALL_NOW}
"""
        )
        self.node.step_fsm(now_s=100.0, now_wall=WALL_NOW, last_receive_s=100.0)
        self.node.step_fsm(now_s=100.0, now_wall=WALL_NOW, last_receive_s=100.0)
        self.node.step_fsm(now_s=100.01, now_wall=WALL_NOW, last_receive_s=100.0)
        self.assertEqual(self.node.hud.fsm.state, "HIGHLIGHT_OWNED")
        self.assertTrue(bool(self.node.hud._handle_space_confirm(100.02)))
        self.assertEqual(self.node.hud.fsm.state, "CONFIRM_PENDING")
        # Just before timeout: still pending
        self.assertEqual(
            self.node.step_fsm(
                now_s=100.02 + CONFIRM_ACK_TIMEOUT_S - 0.1,
                now_wall=WALL_NOW + 1,
                last_receive_s=100.02 + CONFIRM_ACK_TIMEOUT_S - 0.1,
            ),
            "CONFIRM_PENDING",
        )
        # At timeout: escapes to HIDDEN
        self.assertEqual(
            self.node.step_fsm(
                now_s=100.02 + CONFIRM_ACK_TIMEOUT_S,
                now_wall=WALL_NOW + 2,
                last_receive_s=100.02 + CONFIRM_ACK_TIMEOUT_S,
            ),
            "HIDDEN",
        )

    def test_06_tcp_disconnect_disk_fallback_and_reconnect(self) -> None:
        """TCP disconnect -> disk JSON fallback read -> TCP reconnect recovery."""
        self.assertTrue(self.node.push_view(100.0))
        view1 = _poll_receiver_until(self.rx)
        self.assertIsNotNone(view1)
        self.assertEqual(self.rx.last_source, "tcp")

        # Drop TCP and disable connect briefly to simulate disconnect.
        self.bridge.allow_connect = False
        self.bridge.force_disconnect()
        # Trigger socket error handling on receiver side.
        self.rx.poll(timeout=0.05)
        self.assertFalse(self.rx.is_connected)

        # Write newer disk fallback snapshot.
        fallback_view = dict(view1 or {})
        fallback_view["format"] = "jackdaw.player_view/1"
        fallback_view["game"] = dict(fallback_view.get("game") or {})
        fallback_view["game"]["chips"] = 222
        write_atomic_json(self.fallback_path, fallback_view)

        fb = _poll_receiver_until(self.rx, timeout_s=0.5)
        self.assertIsNotNone(fb)
        self.assertEqual(self.rx.last_source, "file")
        self.assertEqual(fb["game"]["chips"], 222)  # type: ignore[index]

        # Restore TCP and verify reconnect recovery.
        self.bridge.allow_connect = True
        self.node.exporter.reset_transport()
        self.node.change_board_chips(333)
        self.assertTrue(self.node.push_view(102.0))
        rec = _poll_receiver_until(self.rx, timeout_s=1.0)
        self.assertIsNotNone(rec)
        self.assertEqual(self.rx.last_source, "tcp")
        self.assertTrue(self.rx.is_connected)

    def test_07_1000_cycle_bounded_memory_and_slots(self) -> None:
        """1000 cycles keep Lua ring slots and Python deques strictly bounded."""
        self.assertTrue(self.node.push_view(100.0))
        self.assertIsNotNone(_poll_receiver_until(self.rx))

        for i in range(1, 1001):
            bfp = f"bfp_{i}"
            self.rx.send_hud_state(
                _make_hud_state_payload(board_fp=bfp, ui_fp="ui_0", frame_id=i, step=i, mode="fsd"),
                frame_id=i,
                board_fingerprint=bfp,
                ui_fingerprint="ui_0",
            )
            self.rx.send_confirm_ack(
                {
                    "confirm_ack_seq": i,
                    "confirm_ack_fp": bfp,
                    "confirm_ack_result": CONFIRM_ACCEPTED,
                    "board_fingerprint": bfp,
                    "frame_id": i,
                    "updated_at": WALL_NOW + i,
                },
                frame_id=i,
                board_fingerprint=bfp,
                ui_fingerprint="ui_0",
            )
            # Drain periodically (not every tick) to stress ring wraparound.
            if i % 8 == 0:
                self.node.pump_inbound(100.0 + i * 0.01)

        # Final drain.
        for _ in range(10):
            if self.node.pump_inbound(115.0) == 0:
                break

        bus = self.node.lua.globals().BALATRO_FSD_BUS
        self.assertEqual(int(bus.exporter_to_hud.slot_count), 32)
        self.assertLessEqual(int(bus.exporter_to_hud.count), 32)
        self.assertEqual(int(bus.hud_to_exporter.slot_count), 32)
        self.assertLessEqual(int(bus.hud_to_exporter.count), 32)
        self.assertLessEqual(len(self.rx._control_queue), CONTROL_QUEUE_MAXLEN)
        self.assertLessEqual(len(self.rx._outbound_confirm_acks), CONFIRM_ACK_QUEUE_MAXLEN)
        self.assertLessEqual(len(self.rx._pending), 1)
        self.assertEqual(self.rx.active_client_count, 1)

    def test_08_live_state_source_exposes_receiver_property(self) -> None:
        """LiveStateSource.receiver provides read-only access without private _receiver."""
        src = LiveStateSource(
            state_source="exporter", exporter_port=0, exporter_fallback_path=self.fallback_path
        )
        try:
            self.assertIs(src.receiver, src._receiver)
        finally:
            src.close()

    def test_09_push_hud_state_or_disk_stamps_updated_at_and_keeps_hud_connected(self) -> None:
        """_push_hud_state_or_disk adds fresh updated_at on a shallow copy so HUD stays live."""
        import ast

        agent_path = REPO / "scripts" / "run_balatrobot_agent.py"
        tree = ast.parse(agent_path.read_text(encoding="utf-8"), filename=str(agent_path))
        fn_node = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_push_hud_state_or_disk"
        )
        sent: list[dict[str, Any]] = []

        class _CapturingReceiver:
            is_connected = True

            def __init__(self, real_rx: PlayerViewStreamReceiver) -> None:
                self._real_rx = real_rx

            def send_hud_state(
                self,
                payload: dict[str, Any],
                *,
                frame_id: int = 0,
                board_fingerprint: str = "",
                ui_fingerprint: str = "",
            ) -> int | None:
                sent.append(dict(payload))
                return self._real_rx.send_hud_state(
                    payload,
                    frame_id=frame_id,
                    board_fingerprint=board_fingerprint,
                    ui_fingerprint=ui_fingerprint,
                )

        self.assertTrue(self.node.push_view(100.0))
        self.assertIsNotNone(_poll_receiver_until(self.rx))

        ns: dict[str, Any] = {
            "Mapping": dict,
            "Any": Any,
            "time": time,
            "_get_duplex_receiver": lambda: _CapturingReceiver(self.rx),
            "hud_state_path": self.fallback_path,
            "write_hud_state": lambda path, payload: None,
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(agent_path), "exec"), ns)
        push_fn = ns["_push_hud_state_or_disk"]

        for expected_status, step in (("PLAYING", 10), ("DWELL", 11)):
            caller_payload = _make_hud_state_payload(
                board_fp="bfp_live",
                ui_fp="ui_live",
                frame_id=step,
                step=step,
                mode="fsd",
            )
            caller_payload["status"] = expected_status
            caller_payload.pop("updated_at", None)

            before = time.time()
            push_fn(caller_payload)
            after = time.time()

            # Caller dict is not mutated, while wire payload has a fresh numeric updated_at.
            self.assertNotIn("updated_at", caller_payload)
            wire = sent[-1]
            self.assertIsInstance(wire.get("updated_at"), (int, float))
            self.assertGreaterEqual(float(wire["updated_at"]), before - 0.01)
            self.assertLessEqual(float(wire["updated_at"]), after + 0.01)

            # Sync Lua mock wall clock near the real timestamp used in wire payload.
            self.node.lua.globals().MOCK_WALL_TIME = int(wire["updated_at"])
            # Loopback write visibility can lag the sender's return by a
            # scheduler tick; pump briefly until the HUD sees this update.
            deadline = time.monotonic() + 1.0
            while True:
                self.node.pump_inbound(100.0 + step * 0.01)
                if (
                    self.node.hud.state.status == expected_status
                    and int(self.node.hud.state.step) == step
                ):
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.002)
            self.assertEqual(self.node.hud.state.status, expected_status)
            self.assertEqual(int(self.node.hud.state.step), step)


if __name__ == "__main__":
    unittest.main()
