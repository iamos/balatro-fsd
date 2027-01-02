"""CPU-only tests for Win11 HUD UX v2 (stale clear, status badges, clickable controls)."""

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
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
HAS_LUPA = LuaRuntime is not None

STATE_PATH = "M:/hud/fsd_hud_state.json"
CONTROL_PATH = "M:/hud/fsd_hud_control.json"
LAUNCH_LOG_PATH = "M:/hud/fsd_hud_launch.log"
WALL_NOW = 1700000000


def _lua_table(lua: Any, value: Any) -> Any:
    if isinstance(value, dict):
        table = lua.table()
        for key, item in value.items():
            if item is None:
                continue
            table[key] = _lua_table(lua, item)
        return table
    if isinstance(value, (list, tuple)):
        table = lua.table()
        for index, item in enumerate(value, 1):
            if item is None:
                continue
            table[index] = _lua_table(lua, item)
        return table
    return value


def _py_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _py_value(v) for k, v in value.items()}
    try:
        keys = list(value.keys())
    except Exception:
        return value
    if (
        keys
        and all(isinstance(k, int) for k in keys)
        and sorted(keys) == list(range(1, len(keys) + 1))
    ):
        return [_py_value(value[i]) for i in range(1, len(keys) + 1)]
    return {str(k): _py_value(value[k]) for k in keys}


def _load_hud():
    """Load BalatroFSD_HUD.lua with mocked love (graphics/mouse/key) and file IO."""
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
MOCK_UNDERLYING_PRESSES = {{}}
MOCK_UNDERLYING_RELEASES = {{}}
MOCK_UNDERLYING_KEYS = {{}}
MOCK_TIME = 100.0
MOCK_WALL_TIME = {WALL_NOW}
MOCK_SCREEN_W = 1280
MOCK_SCREEN_H = 720
CUR_R, CUR_G, CUR_B, CUR_A = 1, 1, 1, 1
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
    end,
    close = function(self) end,
  }}
end
os = {{
  time = function() return MOCK_WALL_TIME end,
  date = real_os.date,
  difftime = real_os.difftime,
  getenv = function(name) return nil end,
  execute = function(cmd) return 0 end,
  rename = function(a, b)
    local arr = MOCK_WRITES[a]
    if arr then
      MOCK_FILES[b] = table.concat(arr)
    end
    return true
  end,
  remove = function(path)
    MOCK_FILES[path] = nil
    return true
  end,
}}
io = {{
  open = function(path, mode)
    if mode == "rb" then
      local data = MOCK_FILES[path]
      if data == nil then return nil end
      return {{
        read = function(self, n) return data end,
        close = function(self) end,
      }}
    end
    if mode == "wb" then
      MOCK_WRITES[path] = {{}}
      return make_write_handle(path)
    end
    if mode == "ab" then
      if not MOCK_WRITES[path] then MOCK_WRITES[path] = {{}} end
      return make_write_handle(path)
    end
    return nil
  end,
}}
package = {{ config = "/" }}
SMODS = nil
json = nil
G = nil
MOCK_PROP_FONT = false
MOCK_PROP_WIDTHS = {{
  ["W"] = 13, ["i"] = 4, ["n"] = 9, [" "] = 3, ["%"] = 11, ["|"] = 5,
  ["1"] = 7, ["0"] = 10, ["4"] = 9, ["2"] = 8, ["7"] = 6, ["-"] = 6, ["+"] = 7,
  ["P"] = 11, ["l"] = 4, ["a"] = 8, ["y"] = 8, ["F"] = 10, ["u"] = 8, ["s"] = 7,
  ["h"] = 8, ["D"] = 12, ["r"] = 5, ["e"] = 8, ["c"] = 7, ["d"] = 8, ["S"] = 10,
  ["H"] = 11, ["O"] = 12, ["N"] = 12, ["T"] = 11, ["I"] = 4, ["K"] = 11,
}}
MOCK_FONT = {{
  getWidth = function(self, s)
    local str = tostring(s or "")
    if MOCK_PROP_FONT then
      local total = 0
      for i = 1, #str do
        total = total + (MOCK_PROP_WIDTHS[str:sub(i, i)] or 8)
      end
      return total
    end
    return #str * 8
  end,
  getHeight = function(self) return 14 end,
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
    setFont = function(f) end,
    setLineWidth = function(w) end,
    print = function(text, x, y)
      MOCK_TEXT[#MOCK_TEXT + 1] = {{
        text = tostring(text),
        x = x,
        y = y,
        r = CUR_R,
        g = CUR_G,
        b = CUR_B,
        a = CUR_A,
      }}
    end,
    printf = function(text, x, y, limit, align)
      MOCK_TEXT[#MOCK_TEXT + 1] = {{
        text = tostring(text),
        x = x,
        y = y,
        r = CUR_R,
        g = CUR_G,
        b = CUR_B,
        a = CUR_A,
      }}
    end,
    rectangle = function(mode, x, y, w, h, rx, ry)
      MOCK_RECTS[#MOCK_RECTS + 1] = {{
        mode = mode,
        x = x,
        y = y,
        w = w,
        h = h,
        r = CUR_R,
        g = CUR_G,
        b = CUR_B,
        a = CUR_A,
      }}
    end,
    circle = function(mode, cx, cy, radius)
      MOCK_CIRCLES[#MOCK_CIRCLES + 1] = {{
        mode = tostring(mode),
        x = cx,
        y = cy,
        r = radius,
        red = CUR_R,
        green = CUR_G,
        blue = CUR_B,
        alpha = CUR_A,
      }}
    end,
  }},
  update = function(dt) end,
  draw = function(...) end,
  keypressed = function(key)
    MOCK_UNDERLYING_KEYS[#MOCK_UNDERLYING_KEYS + 1] = tostring(key)
  end,
  mousepressed = function(x, y, b)
    MOCK_UNDERLYING_PRESSES[#MOCK_UNDERLYING_PRESSES + 1] = {{ x, y, b }}
  end,
  mousemoved = function(x, y) end,
  mousereleased = function(x, y, b)
    MOCK_UNDERLYING_RELEASES[#MOCK_UNDERLYING_RELEASES + 1] = {{ x, y, b }}
  end,
}}
"""
    )
    lua.execute(source)
    lua.execute("BalatroFSD_HUD._mod_dir = 'M:/hud/'")
    return lua


def _reset_mock(lua: Any) -> None:
    g = lua.globals()
    for name in (
        "MOCK_TEXT",
        "MOCK_RECTS",
        "MOCK_CIRCLES",
        "MOCK_UNDERLYING_PRESSES",
        "MOCK_UNDERLYING_RELEASES",
        "MOCK_UNDERLYING_KEYS",
    ):
        g[name] = lua.table()


def _write_file(lua: Any, path: str, content: str) -> None:
    lua.globals().MOCK_FILES[path] = content


def _set_state(lua: Any, payload: dict[str, Any], path: str = STATE_PATH) -> None:
    _write_file(lua, path, json.dumps(payload))


def _poll(lua: Any, *, now_s: float | None = None, wall: int | None = None) -> None:
    if now_s is not None:
        lua.globals().MOCK_TIME = now_s
    if wall is not None:
        lua.globals().MOCK_WALL_TIME = wall
    lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()")


def _draw(lua: Any, *, now_s: float | None = None, wall: int | None = None) -> None:
    if now_s is not None:
        lua.globals().MOCK_TIME = now_s
    if wall is not None:
        lua.globals().MOCK_WALL_TIME = wall
    _reset_mock(lua)
    lua.eval("function() love.draw() end")()


def _texts(lua: Any) -> list[dict[str, Any]]:
    table = lua.globals().MOCK_TEXT
    out: list[dict[str, Any]] = []
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append(
            {
                "text": str(row["text"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "r": float(row["r"]),
                "g": float(row["g"]),
                "b": float(row["b"]),
                "a": float(row["a"]),
            }
        )
    return out


def _joined_text(lua: Any) -> str:
    return "\n".join(item["text"] for item in _texts(lua))


def _buttons(lua: Any) -> list[dict[str, Any]]:
    table = lua.globals().BalatroFSD_HUD.ui.buttons
    out: list[dict[str, Any]] = []
    if table is None:
        return out
    for index in range(1, len(table) + 1):
        row = table[index]
        color = [float(row["color"][i]) for i in range(1, 4)]
        out.append(
            {
                "key": str(row["key"]),
                "label": str(row["label"]),
                "active": bool(row["active"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "w": float(row["w"]),
                "h": float(row["h"]),
                "color": color,
            }
        )
    return out


def _button_map(lua: Any) -> dict[str, dict[str, Any]]:
    return {button["key"]: button for button in _buttons(lua)}


def _text_width(lua: Any, text: str) -> float:
    fn = lua.eval("function(s) return love.graphics.getFont():getWidth(s) end")
    return float(fn(text))


def _center_parts(lua: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    texts = _texts(lua)
    prefix = next(t for t in texts if t["text"] == "Win ")
    sep = next(t for t in texts if t["text"] == "|")
    tokens = [
        t
        for t in texts
        if abs(t["y"] - prefix["y"]) <= 1e-6
        and t["x"] > prefix["x"] + 1e-6
        and t["x"] < sep["x"]
        and t["text"] not in ("|", "")
    ]
    token = tokens[0]
    win = {
        "text": prefix["text"] + token["text"],
        "x": prefix["x"],
        "y": prefix["y"],
        "token_x": token["x"],
        "token_text": token["text"],
        "right_edge": token["x"] + _text_width(lua, token["text"]),
    }
    buttons = _buttons(lua)
    right_limit = buttons[1]["x"] if len(buttons) > 1 else 1e12
    actions = [
        t
        for t in texts
        if abs(t["y"] - win["y"]) <= 1e-6
        and t["x"] > sep["x"] + 1e-6
        and t["x"] < right_limit
        and t["text"] not in ("|", "")
    ]
    actions.sort(key=lambda t: t["x"])
    return win, sep, (actions[0] if actions else None)


def _rects(lua: Any) -> list[dict[str, Any]]:
    table = lua.globals().MOCK_RECTS
    out: list[dict[str, Any]] = []
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append(
            {
                "mode": str(row["mode"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "w": float(row["w"]),
                "h": float(row["h"]),
                "a": float(row["a"]),
            }
        )
    return out


def _circles(lua: Any) -> list[dict[str, Any]]:
    table = lua.globals().MOCK_CIRCLES
    out: list[dict[str, Any]] = []
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append(
            {
                "mode": str(row["mode"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "r": float(row["r"]),
                "alpha": float(row["alpha"]),
            }
        )
    return out


def _click(lua: Any, x: float, y: float, button: int = 1) -> None:
    love = lua.globals().love
    love.mousepressed(x, y, button)
    love.mousereleased(x, y, button)


def _click_button(lua: Any, key: str) -> None:
    button = _button_map(lua)[key]
    _click(lua, button["x"] + button["w"] * 0.5, button["y"] + button["h"] * 0.5, 1)


def _underlying_presses(lua: Any) -> list[list[Any]]:
    table = lua.globals().MOCK_UNDERLYING_PRESSES
    out: list[list[Any]] = []
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append([row[1], row[2], row[3]])
    return out


def _underlying_releases(lua: Any) -> list[list[Any]]:
    table = lua.globals().MOCK_UNDERLYING_RELEASES
    out: list[list[Any]] = []
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append([row[1], row[2], row[3]])
    return out


def _control(lua: Any) -> dict[str, Any]:
    raw = lua.globals().MOCK_FILES[CONTROL_PATH]
    return json.loads(str(raw)) if raw else {}


def _base_state(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": "RUNNING",
        "step": 7,
        "p_win": 0.42,
        "last_action": "Discard AH 8H 6S 6H 4S",
        "action_kind": "discard",
        "action_label": "Discard AH 8H 6S 6H 4S",
        "target_area": "hand",
        "target_indices": [0, 1, 2, 3, 4],
        "top_candidates": [
            {"label": "Discard 5 low", "prob": 0.31},
            {"label": "Play Pair", "prob": 0.27},
        ],
        "phase": "selecting_hand",
        "ante": 3,
        "round": 7,
        "hands_left": 3,
        "discards_left": 2,
        "hand_cards": ["KS", "QH", "10S", "10H", "9C", "9D", "8C", "5D"],
        "wins": 0,
        "losses": 45,
        "auto_restart": True,
        "paused": False,
        "inference_ms": 41.0,
        "review_status": "idle",
        "updated_at": WALL_NOW,
    }
    payload.update(overrides)
    return payload


def _eval_rows(lua: Any, state: dict[str, Any], ctx: dict[str, Any]):
    fn = lua.eval(
        "function(s, c) local r = BalatroFSD_HUD._evaluate_action_rows(s, c); "
        "return r.clear, r.reason, r.reset_run, r.guidance, r.age, r.mismatch_field end"
    )
    return fn(_lua_table(lua, state), _lua_table(lua, ctx))


def _badge(lua: Any, state: dict[str, Any], control: dict[str, Any], ctx: dict[str, Any]):
    fn = lua.eval(
        "function(s, c, x) local b = BalatroFSD_HUD._resolve_status_badge(s, c, x); "
        "return b.key, b.label, b.r, b.g, b.b, b.pacing, b.active_run end"
    )
    return fn(_lua_table(lua, state), _lua_table(lua, control), _lua_table(lua, ctx))


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class Win11HudUxV2Test(unittest.TestCase):
    def test_disconnected_clears_now_top_and_resets_run_values(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("Discard AH 8H 6S 6H 4S", text)
        self.assertIn("Discard 5 low", text)
        self.assertIn("W0/L45", text)
        self.assertIn("A3 R7", text)

        # Agent disconnects but state file still carries old run/action fields.
        _set_state(lua, _base_state(status="DISCONNECTED", updated_at=WALL_NOW + 1))
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        text = _joined_text(lua)
        self.assertNotIn("Discard AH 8H 6S 6H 4S", text)
        self.assertNotIn("Discard 5 low", text)
        self.assertNotIn("W0/L45", text)
        self.assertNotIn("A3 R7", text)
        self.assertNotIn("Win 42%", text)
        self.assertIn("Agent offline", text)
        self.assertIn("W--/L--", text)
        self.assertIn("A-- R--", text)
        self.assertIn("DISCONNECTED", text)

        clear, reason, reset_run, guidance, _age, _field = _eval_rows(
            lua,
            _base_state(status="DISCONNECTED"),
            {"now_s": 101.0, "now_wall": WALL_NOW + 1, "last_receive_s": 101.0},
        )
        self.assertTrue(clear)
        self.assertEqual(reason, "disconnected")
        self.assertTrue(reset_run)
        self.assertIn("Agent offline", str(guidance))

    def test_paused_and_waiting_clear_now_top_guidance(self) -> None:
        lua = _load_hud()
        for status, expected in (
            ("PAUSED", "Paused (F8)"),
            ("WAITING", "Start a run"),
        ):
            _reset_mock(lua)
            _set_state(lua, _base_state(status=status, updated_at=WALL_NOW))
            _poll(lua, now_s=100.0, wall=WALL_NOW)
            _draw(lua, now_s=100.1, wall=WALL_NOW)
            text = _joined_text(lua)
            self.assertNotIn("Discard AH 8H 6S 6H 4S", text)
            self.assertNotIn("Discard 5 low", text)
            self.assertIn(expected, text)
            self.assertIn("Top: --", text)
            # Only DISCONNECTED resets prior-run values.
            self.assertIn("W0/L45", text)
            self.assertIn("A3 R7", text)
            self.assertIn(status, text)

        clear, reason, _reset, _guidance, _age, _field = _eval_rows(
            lua,
            _base_state(status="RUNNING", paused=True),
            {"now_s": 100.0, "now_wall": WALL_NOW, "last_receive_s": 100.0},
        )
        self.assertTrue(clear)
        self.assertEqual(reason, "paused")

    def test_mismatch_clears_on_all_game_state_components(self) -> None:
        lua = _load_hud()
        mismatch_fn = lua.eval(
            "function(t, l) return BalatroFSD_HUD._detect_action_mismatch(t, l) end"
        )
        base = {
            "phase": "selecting_hand",
            "ante": 3,
            "round": 7,
            "hands_left": 3,
            "discards_left": 2,
            "hand_cards": ["KS", "QH", "10S", "10H", "9C", "9D", "8C", "5D"],
        }
        for field, value in (
            ("ante", 4),
            ("round", 8),
            ("phase", "shop"),
            ("hands_left", 2),
            ("discards_left", 1),
            ("hand_cards", ["KS", "QH", "10S", "10H", "9C", "9D", "8C", "6D"]),
        ):
            live = dict(base)
            live[field] = value
            mismatch, field_name = mismatch_fn(_lua_table(lua, base), _lua_table(lua, live))
            self.assertTrue(mismatch, field)
            self.assertEqual(str(field_name), field)

        # Reordered composition is not a mismatch (composition comparison).
        same_reordered = dict(base)
        same_reordered["hand_cards"] = list(reversed(base["hand_cards"]))
        mismatch, _ = mismatch_fn(_lua_table(lua, base), _lua_table(lua, same_reordered))
        self.assertFalse(mismatch)

        # Optional fields absent: safe fallback on phase/ante/round only.
        minimal_target = {"phase": "selecting_hand", "ante": 3, "round": 7}
        mismatch, _ = mismatch_fn(
            _lua_table(lua, minimal_target),
            _lua_table(lua, {"phase": "selecting_hand", "ante": 3, "round": 7}),
        )
        self.assertFalse(mismatch)
        mismatch, field_name = mismatch_fn(
            _lua_table(lua, minimal_target),
            _lua_table(lua, {"phase": "shop", "ante": 3, "round": 7}),
        )
        self.assertTrue(mismatch)
        self.assertEqual(str(field_name), "phase")

        # Optional state_key/action_state_key mismatch.
        mismatch, field_name = mismatch_fn(
            _lua_table(lua, {"action_state_key": "k1", "state_key": "k2"}),
            _lua_table(lua, {}),
        )
        self.assertTrue(mismatch)
        self.assertEqual(str(field_name), "state_key")
        mismatch, _ = mismatch_fn(
            _lua_table(lua, {"action_state_key": "k1"}),
            _lua_table(lua, {"state_key": "k1"}),
        )
        self.assertFalse(mismatch)

        # Integration via polling (pure-Lua parser) + live G snapshot.
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(int(state.hands_left), 3)
        self.assertEqual(int(state.discards_left), 2)
        self.assertEqual(len(_py_value(state.hand_cards)), 8)
        # Live game moved on: hands_left changed while old action still shown.
        lua.execute(
            """
            G = {
              GAME = {
                round_resets = { ante = 3 },
                round = 7,
                current_round = { hands_left = 2, discards_left = 2 },
              },
              STATE = 2,
              STATES = { SELECTING_HAND = 2 },
              hand = { cards = {
                { base = { suit = "Spades", value = "King" } },
                { base = { suit = "Hearts", value = "Queen" } },
                { base = { suit = "Spades", value = "10" } },
                { base = { suit = "Hearts", value = "10" } },
                { base = { suit = "Clubs", value = "9" } },
                { base = { suit = "Diamonds", value = "9" } },
                { base = { suit = "Clubs", value = "8" } },
                { base = { suit = "Diamonds", value = "5" } },
              } },
            }
            """
        )
        _draw(lua, now_s=100.2, wall=WALL_NOW)
        text = _joined_text(lua)
        # Sticky Decision retains prior decision dimmed (0.72) with live THINKING cue;
        # banned dev/internal strings must NEVER be displayed verbatim.
        self.assertIn("Discard AH 8H 6S 6H 4S", text)
        self.assertIn("Discard 5 low", text)
        self.assertIn("THINKING", text)
        self.assertNotIn("State changed - waiting for next action", text)
        self.assertNotIn("state_changed", text)
        act_entries = [t for t in _texts(lua) if "Discard AH 8H 6S 6H 4S" in t["text"]]
        self.assertTrue(act_entries)
        self.assertAlmostEqual(act_entries[0]["a"], 0.72, places=2)

        # Hand composition mismatch from live G (same fold/hands counts).
        lua.execute(
            """
            G.GAME.current_round.hands_left = 3
            G.hand.cards[8].base.value = "6"
            G.hand.cards[8].base.suit = "Diamonds"
            """
        )
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("Discard AH 8H 6S 6H 4S", text)
        self.assertIn("THINKING", text)
        self.assertNotIn("State changed - waiting for next action", text)

        # Matching live G restores fresh action rendering at full opacity.
        lua.execute(
            """
            G.hand.cards[8].base.value = "5"
            G.hand.cards[8].base.suit = "Diamonds"
            """
        )
        _draw(lua, now_s=100.4, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("Discard AH 8H 6S 6H 4S", text)
        self.assertIn("Discard 5 low", text)
        act_entries_fresh = [t for t in _texts(lua) if "Discard AH 8H 6S 6H 4S" in t["text"]]
        self.assertTrue(act_entries_fresh)
        self.assertAlmostEqual(act_entries_fresh[0]["a"], 1.0, places=2)

    def test_stale_age_threshold_and_optional_field_absent_fallback(self) -> None:
        lua = _load_hud()
        state = _base_state()
        state.pop("updated_at", None)
        # Age < 2.5s -> fresh (monotonic fallback when optional fields absent).
        clear, reason, _reset, _guidance, age, _field = _eval_rows(
            lua,
            state,
            {"now_s": 10.0, "last_receive_s": 7.6},
        )
        self.assertFalse(clear)
        self.assertEqual(reason, "fresh")
        self.assertAlmostEqual(float(age), 2.4, places=3)

        # Age >= 2.5s -> stale clear, optional hand fields absent safe fallback.
        clear, reason, _reset, guidance, age, _field = _eval_rows(
            lua,
            state,
            {"now_s": 10.0, "last_receive_s": 7.4},
        )
        self.assertTrue(clear)
        self.assertEqual(reason, "stale")
        self.assertAlmostEqual(float(age), 2.6, places=3)
        self.assertEqual(str(guidance), "Analyzing...")

    def test_stale_age_optional_action_timestamp_and_idle(self) -> None:
        lua = _load_hud()
        # Optional action_updated_at (epoch wall-clock) takes precedence when fresh.
        state = _base_state(updated_at=WALL_NOW, action_updated_at=WALL_NOW)
        clear, reason, *_ = _eval_rows(
            lua,
            state,
            {
                "now_s": 10.0,
                "now_wall": WALL_NOW + 3.0,
                "last_receive_s": 1.0,
                "last_action_s": 1.0,
            },
        )
        # updated_at itself is also stale at +3.0; action_updated_at same -> stale.
        self.assertTrue(clear)
        self.assertEqual(reason, "stale")
        state_fresh_action = _base_state(updated_at=WALL_NOW, action_updated_at=WALL_NOW + 2.8)
        clear, reason, *_ = _eval_rows(
            lua,
            state_fresh_action,
            {
                "now_s": 10.0,
                "now_wall": WALL_NOW + 3.0,
                "last_receive_s": 1.0,
            },
        )
        self.assertFalse(clear, reason)

        # IDLE + Auto:ON + active run is NOT immediately cleared as waiting; it
        # clears after >= 2.5s since last action.
        idle_state = _base_state(status="IDLE", auto_restart=True)
        active_live = {"phase": "selecting_hand"}
        clear, reason, _reset, _guidance, age, _field = _eval_rows(
            lua,
            idle_state,
            {
                "now_s": 10.0,
                "now_wall": WALL_NOW,
                "auto_on": True,
                "live": active_live,
                "last_action_s": 8.0,
            },
        )
        self.assertFalse(clear, reason)
        self.assertAlmostEqual(float(age), 2.0, places=3)
        clear, reason, _reset, guidance, age, _field = _eval_rows(
            lua,
            idle_state,
            {
                "now_s": 10.6,
                "now_wall": WALL_NOW,
                "auto_on": True,
                "live": active_live,
                "last_action_s": 8.0,
            },
        )
        self.assertTrue(clear)
        self.assertEqual(reason, "stale")
        self.assertEqual(str(guidance), "Analyzing...")

        # Absent fields and no clocks: no crash, not stale (safe fallback).
        clear, reason, *_ = _eval_rows(lua, {"status": "RUNNING"}, {})
        self.assertFalse(clear)
        self.assertEqual(reason, "fresh")

    def test_stale_state_clears_drawn_rows_after_timeout(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertIn("Discard AH 8H 6S 6H 4S", _joined_text(lua))

        # No new state received for 2.6s (still connected): Sticky Decision keeps
        # prior decision dimmed with THINKING... cue and no banned internal string.
        _draw(lua, now_s=102.6, wall=WALL_NOW + 3)
        text = _joined_text(lua)
        self.assertIn("Discard AH 8H 6S 6H 4S", text)
        self.assertIn("Discard 5 low", text)
        self.assertIn("THINKING", text)
        self.assertNotIn("Waiting for fresh agent state", text)

    def test_status_badge_labels_colors_and_auto_on_mapping(self) -> None:
        lua = _load_hud()
        cases = [
            # name, state, control, ctx, expected
            (
                "playing",
                {"status": "RUNNING", "busy": False},
                {"pacing": "turbo"},
                {},
                "PLAYING",
            ),
            (
                "normal-pacing-is-playing",
                {"status": "RUNNING", "busy": False},
                {"pacing": "normal"},
                {},
                "PLAYING",
            ),
            (
                "dwell-explicit",
                {"status": "RUNNING", "busy": False, "dwell_active": True},
                {"pacing": "normal"},
                {},
                "DWELL",
            ),
            (
                "dwell-explicit-false-overrides-pad",
                {"status": "RUNNING", "dwell_active": False, "dwell_pad_ms": 120},
                {"pacing": "normal"},
                {},
                "PLAYING",
            ),
            (
                "dwell-raw-status",
                {"status": "DWELL"},
                {"pacing": "normal"},
                {},
                "DWELL",
            ),
            (
                "thinking",
                {"status": "RUNNING", "busy": True},
                {"pacing": "normal"},
                {},
                "THINKING",
            ),
            (
                "thinking-field",
                {"status": "RUNNING", "thinking": True},
                {"pacing": "turbo"},
                {},
                "THINKING",
            ),
            (
                "paused",
                {"status": "PAUSED"},
                {"pacing": "normal"},
                {},
                "PAUSED",
            ),
            (
                "paused-control",
                {"status": "RUNNING"},
                {"paused": True},
                {},
                "PAUSED",
            ),
            (
                "waiting",
                {"status": "WAITING"},
                {},
                {},
                "WAITING",
            ),
            (
                "disconnected",
                {"status": "DISCONNECTED"},
                {},
                {},
                "DISCONNECTED",
            ),
            (
                "idle-auto-on-active-normal",
                {"status": "IDLE", "auto_restart": True, "phase": "selecting_hand"},
                {"pacing": "normal"},
                {"auto_on": True, "live": {"phase": "selecting_hand"}},
                "PLAYING",
            ),
            (
                "idle-auto-on-active-dwell",
                {
                    "status": "IDLE",
                    "auto_restart": True,
                    "phase": "selecting_hand",
                    "dwell_active": True,
                },
                {"pacing": "turbo"},
                {"auto_on": True, "live": {"phase": "selecting_hand"}},
                "DWELL",
            ),
            (
                "idle-auto-on-active-turbo",
                {"status": "IDLE", "auto_restart": True, "phase": "selecting_hand"},
                {"pacing": "turbo"},
                {"auto_on": True, "live": {"phase": "selecting_hand"}},
                "PLAYING",
            ),
            (
                "idle-auto-off",
                {"status": "IDLE", "auto_restart": False, "phase": "selecting_hand"},
                {},
                {"auto_on": False, "live": {"phase": "selecting_hand"}},
                "WAITING",
            ),
            (
                "auto-off-legacy",
                {"status": "AUTO:OFF"},
                {},
                {},
                "WAITING",
            ),
        ]
        colors: dict[str, tuple[float, float, float]] = {}
        for name, state, control, ctx, expected in cases:
            key, label, r, g, b, _pacing, _active = _badge(lua, state, control, ctx)
            self.assertEqual(key, expected, name)
            self.assertEqual(label, expected, name)
            self.assertNotEqual(key, "IDLE", name)
            colors.setdefault(
                expected,
                (round(float(r), 3), round(float(g), 3), round(float(b), 3)),
            )
        six = {"PLAYING", "THINKING", "DWELL", "PAUSED", "WAITING", "DISCONNECTED"}
        self.assertEqual(set(colors), six)
        self.assertEqual(len(set(colors.values())), 6)
        self.assertEqual(colors["PLAYING"], (0.24, 0.84, 0.48))
        self.assertEqual(colors["THINKING"], (0.34, 0.74, 0.98))
        self.assertEqual(colors["DWELL"], (0.72, 0.55, 0.98))
        self.assertEqual(colors["PAUSED"], (0.96, 0.76, 0.22))
        self.assertEqual(colors["WAITING"], (0.62, 0.72, 0.84))
        self.assertEqual(colors["DISCONNECTED"], (0.92, 0.32, 0.32))

    def test_full_footer_buttons_highlights_and_mouse_actions(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        for expected in (
            "[F6] Pace:Normal",
            "[F7] Mini",
            "[F8] Pause",
            "[F9] Auto:ON",
            "[F10] Run",
        ):
            self.assertIn(expected, text)
        # Existing footer tail stays compatible in source/constants.
        self.assertEqual(
            str(lua.globals().BalatroFSD_HUD.FOOTER_TAIL),
            "[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run",
        )
        shortcuts = str(
            lua.eval("function() return BalatroFSD_HUD._build_display_lines().shortcuts end")()
        )
        self.assertIn("[F6] Pace", shortcuts)
        self.assertNotIn("[F6] Mode", shortcuts)
        buttons = _buttons(lua)
        self.assertEqual([b["key"] for b in buttons], ["f5", "f6", "f7", "f8", "f9", "f10"])
        ui = lua.globals().BalatroFSD_HUD.ui
        # Buttons live inside panel bounds and do not overlap each other.
        for i, button in enumerate(buttons):
            self.assertGreaterEqual(button["x"], float(ui.x))
            self.assertLessEqual(button["x"] + button["w"], float(ui.x) + float(ui.w))
            self.assertGreaterEqual(button["y"], float(ui.y))
            self.assertLessEqual(button["y"] + button["h"], float(ui.y) + float(ui.h))
            if i > 0:
                previous = buttons[i - 1]
                self.assertLessEqual(previous["x"] + previous["w"], button["x"])
        bmap = _button_map(lua)
        self.assertTrue(bmap["f6"]["active"])
        self.assertFalse(bmap["f7"]["active"])
        self.assertFalse(bmap["f8"]["active"])
        self.assertTrue(bmap["f9"]["active"])
        normal_color = tuple(bmap["f6"]["color"])
        # Clicking F6 toggles Normal -> Turbo, persists control contract, blocks click-through.
        _reset_mock(lua)
        before_seq = int(_control(lua).get("seq", 0))
        _click_button(lua, "f6")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertEqual(_underlying_releases(lua), [])
        ctrl = _control(lua)
        self.assertEqual(ctrl["pacing"], "turbo")
        self.assertGreater(int(ctrl["seq"]), before_seq)
        self.assertIn("updated_at", ctrl)
        _draw(lua, now_s=100.2, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("[F6] Pace:Turbo", text)
        bmap = _button_map(lua)
        self.assertEqual(bmap["f6"]["label"], "[F6] Pace:Turbo")
        self.assertNotEqual(tuple(bmap["f6"]["color"]), normal_color)

        # F8 pause via click: label/highlight changes, control paused true.
        _reset_mock(lua)
        _click_button(lua, "f8")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertTrue(_control(lua)["paused"])
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("[F8] Resume", text)
        self.assertIn("Paused (F8)", text)
        self.assertTrue(_button_map(lua)["f8"]["active"])
        # Clicking again resumes.
        _reset_mock(lua)
        _click_button(lua, "f8")
        self.assertFalse(_control(lua)["paused"])
        _draw(lua, now_s=100.4, wall=WALL_NOW)
        self.assertIn("[F8] Pause", _joined_text(lua))
        self.assertFalse(_button_map(lua)["f8"]["active"])

        # F9 toggles Auto ON/OFF and highlights state.
        _reset_mock(lua)
        _click_button(lua, "f9")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertFalse(_control(lua)["auto_restart"])
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertIn("[F9] Auto:OFF", _joined_text(lua))
        self.assertFalse(_button_map(lua)["f9"]["active"])
        _reset_mock(lua)
        _click_button(lua, "f9")
        self.assertTrue(_control(lua)["auto_restart"])
        _draw(lua, now_s=100.6, wall=WALL_NOW)
        self.assertIn("[F9] Auto:ON", _joined_text(lua))
        self.assertTrue(_button_map(lua)["f9"]["active"])

        # F10 click triggers manual launch path (spy on exported launch_agent).
        lua.globals().BalatroFSD_HUD.launch_agent = lua.eval(
            "function(manual) MOCK_LAUNCHED = tostring(manual) end"
        )
        _reset_mock(lua)
        _click_button(lua, "f10")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertEqual(str(lua.globals().MOCK_LAUNCHED), "true")

        # F7 click switches to mini and persists compact true.
        _reset_mock(lua)
        _click_button(lua, "f7")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertTrue(_control(lua)["compact"])
        self.assertTrue(bool(lua.globals().BalatroFSD_HUD.ui.compact))

        # Keyboard F6 path remains wired.
        lua.globals().love.keypressed("f6")
        self.assertEqual(_control(lua)["pacing"], "normal")

    def test_mouse_inside_hud_blocks_clickthrough_and_preserves_drag(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        ui = lua.globals().BalatroFSD_HUD.ui
        x = float(ui.x)
        y = float(ui.y)
        w = float(ui.w)
        h = float(ui.h)

        # Click in HUD body (non-button): consumed, underlying not called.
        _reset_mock(lua)
        _click(lua, x + w * 0.5, y + h * 0.72, 1)
        self.assertEqual(_underlying_presses(lua), [])
        self.assertEqual(_underlying_releases(lua), [])

        # Right click inside HUD also blocked.
        _reset_mock(lua)
        _click(lua, x + 8, y + h * 0.5, 2)
        self.assertEqual(_underlying_presses(lua), [])
        self.assertEqual(_underlying_releases(lua), [])

        # Header drag repositions HUD and persists hud_x/hud_y.
        _reset_mock(lua)
        grab_x = x + 14
        grab_y = y + 8
        lua.globals().love.mousepressed(grab_x, grab_y, 1)
        self.assertEqual(_underlying_presses(lua), [])
        lua.globals().love.mousemoved(grab_x + 40, grab_y + 25)
        lua.globals().love.mousereleased(grab_x + 40, grab_y + 25, 1)
        self.assertEqual(_underlying_releases(lua), [])
        ctrl = _control(lua)
        self.assertAlmostEqual(float(ctrl["hud_x"]), x + 40, delta=1.0)
        self.assertAlmostEqual(float(ctrl["hud_y"]), y + 25, delta=1.0)

        # Click outside HUD still reaches underlying Balatro UI.
        _reset_mock(lua)
        lua.globals().love.mousepressed(5, 5, 1)
        lua.globals().love.mousereleased(5, 5, 1)
        self.assertEqual(len(_underlying_presses(lua)), 1)
        self.assertEqual(len(_underlying_releases(lua)), 1)

    def test_mini_mode_shows_status_win_pacing_and_clickable_buttons(self) -> None:
        lua = _load_hud()
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        self.assertTrue(bool(lua.globals().BalatroFSD_HUD.ui.compact))
        text = _joined_text(lua)
        self.assertIn("PLAYING", text)
        self.assertNotIn("DWELL", text)
        win_c, sep_c, action_c = _center_parts(lua)
        self.assertEqual(win_c["text"], "Win 42%")
        self.assertEqual(sep_c["text"], "|")
        self.assertIsNotNone(action_c)
        self.assertNotIn("Pacing Normal", text)
        for expected in (
            "[F5] FSD",
            "[F6] Normal",
            "[F7] Full",
            "[F8] Pause",
            "[F9] Auto:ON",
            "[F10] Run",
        ):
            self.assertIn(expected, text)

        buttons = _buttons(lua)
        self.assertEqual([b["key"] for b in buttons], ["f5", "f6", "f7", "f8", "f9", "f10"])
        ui = lua.globals().BalatroFSD_HUD.ui
        # Single-line top bar fallback (G.HUD/G.jokers nil): x = sw*0.26, y = 2, h = 26.
        self.assertAlmostEqual(float(ui.x), 1280.0 * 0.26, delta=0.5)
        self.assertEqual(float(ui.y), 2.0)
        self.assertEqual(float(ui.h), 26.0)
        self.assertAlmostEqual(float(ui.x) + float(ui.w), 1280.0 - 4.0, delta=0.5)
        # All 6 buttons sit on one horizontal row inside bar bounds without overlap.
        row_y = buttons[0]["y"]
        row_h = buttons[0]["h"]
        for i, button in enumerate(buttons):
            self.assertEqual(button["y"], row_y)
            self.assertEqual(button["h"], row_h)
            self.assertGreaterEqual(button["x"], float(ui.x))
            self.assertLessEqual(button["x"] + button["w"], float(ui.x) + float(ui.w))
            self.assertGreaterEqual(button["y"], float(ui.y))
            self.assertLessEqual(button["y"] + button["h"], float(ui.y) + float(ui.h))
            if i > 0:
                previous = buttons[i - 1]
                self.assertLessEqual(previous["x"] + previous["w"], button["x"])
        # 3-Zone left-to-right order: status badge -> [F5] -> Center (Win XX% | ...) -> [F6]..[F10].
        texts = _texts(lua)
        t_status = next(t for t in texts if t["text"] == "PLAYING")
        win_c, sep_c, action_c = _center_parts(lua)
        self.assertLess(t_status["x"], buttons[0]["x"])
        self.assertGreaterEqual(win_c["x"], buttons[0]["x"] + buttons[0]["w"])
        self.assertLessEqual(sep_c["x"], buttons[1]["x"])
        if action_c is not None:
            self.assertLessEqual(
                action_c["x"] + _text_width(lua, action_c["text"]),
                buttons[1]["x"],
            )
        # Printed button labels align inside their hitboxes.
        for button in buttons:
            matches = [t for t in texts if t["text"] == button["label"]]
            self.assertTrue(matches, button["label"])
            match = matches[-1]
            self.assertGreaterEqual(match["x"], button["x"])
            self.assertLessEqual(match["x"], button["x"] + button["w"])
            self.assertGreaterEqual(match["y"], button["y"])
            self.assertLessEqual(match["y"], button["y"] + button["h"])

        # Mini click F5 cycles mode: FSD(fsd) -> HINT(advisor) -> AUTO-PILOT(autopilot) -> FSD(fsd).
        _reset_mock(lua)
        fsd_color = tuple(_button_map(lua)["f5"]["color"])
        self.assertTrue(_button_map(lua)["f5"]["active"])
        _click_button(lua, "f5")
        self.assertEqual(_control(lua)["mode"], "advisor")
        _draw(lua, now_s=100.15, wall=WALL_NOW)
        self.assertIn("[F5] HINT", _joined_text(lua))
        hint_color = tuple(_button_map(lua)["f5"]["color"])
        self.assertTrue(_button_map(lua)["f5"]["active"])
        self.assertNotEqual(hint_color, fsd_color)
        _click_button(lua, "f5")
        self.assertEqual(_control(lua)["mode"], "autopilot")
        _draw(lua, now_s=100.16, wall=WALL_NOW)
        self.assertIn("[F5] AUTO-PILOT", _joined_text(lua))
        auto_color = tuple(_button_map(lua)["f5"]["color"])
        self.assertTrue(_button_map(lua)["f5"]["active"])
        self.assertNotEqual(auto_color, hint_color)
        self.assertNotEqual(auto_color, fsd_color)
        _click_button(lua, "f5")
        self.assertEqual(_control(lua)["mode"], "fsd")

        # Mini click F6 toggles pacing and updates compact rendering/control.
        _reset_mock(lua)
        _click_button(lua, "f6")
        self.assertEqual(_underlying_presses(lua), [])
        self.assertEqual(_control(lua)["pacing"], "turbo")
        _draw(lua, now_s=100.2, wall=WALL_NOW)
        self.assertIn("[F6] Turbo", _joined_text(lua))
        # Mini click F8 pauses, F9 toggles auto, F10 launches.
        _reset_mock(lua)
        _click_button(lua, "f8")
        self.assertTrue(_control(lua)["paused"])
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        self.assertIn("[F8] Resume", _joined_text(lua))
        _reset_mock(lua)
        _click_button(lua, "f8")
        self.assertFalse(_control(lua)["paused"])
        _draw(lua, now_s=100.4, wall=WALL_NOW)
        _reset_mock(lua)
        _click_button(lua, "f9")
        self.assertFalse(_control(lua)["auto_restart"])
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertIn("[F9] Auto:OFF", _joined_text(lua))
        _reset_mock(lua)
        lua.globals().BalatroFSD_HUD.launch_agent = lua.eval(
            "function(manual) MOCK_MINI_LAUNCHED = tostring(manual) end"
        )
        _click_button(lua, "f10")
        self.assertEqual(str(lua.globals().MOCK_MINI_LAUNCHED), "true")
        # Mini click F7 returns to full mode and persists compact false.
        _reset_mock(lua)
        _click_button(lua, "f7")
        self.assertFalse(_control(lua)["compact"])
        self.assertFalse(bool(lua.globals().BalatroFSD_HUD.ui.compact))
        _draw(lua, now_s=100.6, wall=WALL_NOW)
        self.assertIn("[F7] Mini", _joined_text(lua))

    def test_mini_mode_narrow_width_clamping_and_non_overlap(self) -> None:
        # 1) Narrow widths: buttons stay inside bar, zero overlap, center text ellipsized with '...'
        lua_mid = _load_hud()
        lua_mid.globals().MOCK_SCREEN_W = 1024
        _write_file(
            lua_mid,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(
            lua_mid,
            _base_state(
                action_label="Play Very Long Recommended Full House Hand",
                top_candidates=[
                    {"label": "Play Very Long Recommended Full House Hand", "prob": 0.62},
                    {"label": "Discard Low Cards", "prob": 0.21},
                ],
            ),
        )
        _poll(lua_mid, now_s=100.0, wall=WALL_NOW)
        _draw(lua_mid, now_s=100.1, wall=WALL_NOW)
        buttons_mid = _buttons(lua_mid)
        win_mid, sep_mid, action_mid = _center_parts(lua_mid)
        self.assertEqual(win_mid["text"], "Win 42%")
        self.assertEqual(sep_mid["text"], "|")
        self.assertIsNotNone(action_mid)
        self.assertTrue(action_mid["text"].endswith("..."), action_mid["text"])
        self.assertGreaterEqual(win_mid["x"], buttons_mid[0]["x"] + buttons_mid[0]["w"])
        self.assertLessEqual(
            action_mid["x"] + _text_width(lua_mid, action_mid["text"]),
            buttons_mid[1]["x"],
        )

        # 2) Wide screen with space for 2nd candidate.
        lua_wide = _load_hud()
        lua_wide.globals().MOCK_SCREEN_W = 1920
        _write_file(
            lua_wide,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(
            lua_wide,
            _base_state(
                p_win=0.76,
                action_label="Play Full House",
                top_candidates=[
                    {"label": "Play Full House", "prob": 0.71},
                    {"label": "Discard", "prob": 0.19},
                ],
            ),
        )
        _poll(lua_wide, now_s=100.0, wall=WALL_NOW)
        _draw(lua_wide, now_s=100.1, wall=WALL_NOW)
        win_wide, sep_wide, action_wide = _center_parts(lua_wide)
        self.assertEqual(win_wide["text"], "Win 76%")
        self.assertEqual(sep_wide["text"], "|")
        self.assertIsNotNone(action_wide)
        self.assertEqual(action_wide["text"], "Play Full House (2nd: Discard)")

        # 3) Very narrow widths: zero overflow, zero overlap across all 6 buttons.
        for screen_w in (800, 640, 480, 320):
            lua = _load_hud()
            lua.globals().MOCK_SCREEN_W = screen_w
            _write_file(
                lua,
                CONTROL_PATH,
                json.dumps({"compact": True, "pacing": "turbo", "seq": 1}),
            )
            _set_state(lua, _base_state(status="DISCONNECTED"))
            _poll(lua, now_s=100.0, wall=WALL_NOW)
            _draw(lua, now_s=100.1, wall=WALL_NOW)
            ui = lua.globals().BalatroFSD_HUD.ui
            self.assertEqual(float(ui.y), 2.0, f"sw={screen_w}")
            self.assertEqual(float(ui.h), 26.0, f"sw={screen_w}")
            self.assertGreaterEqual(float(ui.x), 2.0, f"sw={screen_w}")
            self.assertLessEqual(
                float(ui.x) + float(ui.w),
                float(screen_w) - 2.0,
                f"sw={screen_w}",
            )
            buttons = _buttons(lua)
            self.assertEqual(
                [b["key"] for b in buttons],
                ["f5", "f6", "f7", "f8", "f9", "f10"],
                f"sw={screen_w}",
            )
            for i, button in enumerate(buttons):
                self.assertGreaterEqual(button["x"], float(ui.x), f"sw={screen_w} {button['key']}")
                self.assertLessEqual(
                    button["x"] + button["w"],
                    float(ui.x) + float(ui.w) + 0.01,
                    f"sw={screen_w} {button['key']}",
                )
                self.assertGreaterEqual(button["y"], float(ui.y), f"sw={screen_w}")
                self.assertLessEqual(
                    button["y"] + button["h"],
                    float(ui.y) + float(ui.h),
                    f"sw={screen_w}",
                )
                if i > 0:
                    prev = buttons[i - 1]
                    self.assertLessEqual(
                        prev["x"] + prev["w"],
                        button["x"] + 0.01,
                        f"sw={screen_w} overlap {prev['key']}->{button['key']}",
                    )

    def test_topbar_center_x_pinned_across_status_win_variants_and_fixed_widths(self) -> None:
        lua = _load_hud()
        lua.globals().MOCK_SCREEN_W = 1280
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        variants = [
            ("THINKING", 0.42, "Play Flush", "play"),
            ("THINKING", 1.0, "Play Flush", "play"),
            ("PLAYING", 0.07, "Play Flush", "play"),
            ("DWELL", 0.97, "Play Pair", "play"),
            ("PAUSED", 0.65, "Play Flush", "play"),
            ("WAITING", None, "-", "other"),
            ("DISCONNECTED", 0.0, "Discard", "discard"),
        ]
        gauge_xs: set[float] = set()
        win_xs: set[float] = set()
        sep_xs: set[float] = set()
        action_xs: set[float] = set()
        f5_xs: set[float] = set()
        badge_widths: set[float] = set()
        gap_before_sep: set[float] = set()
        gap_after_sep: set[float] = set()
        seen_tokens: set[str] = set()
        for index, (status, p_win, action_label, action_kind) in enumerate(variants):
            _set_state(
                lua,
                _base_state(
                    status=status,
                    p_win=p_win,
                    action_label=action_label,
                    action_kind=action_kind,
                    top_candidates=[
                        {"label": action_label, "prob": 0.7},
                        {"label": "Other", "prob": 0.2},
                    ],
                    updated_at=WALL_NOW + index,
                ),
            )
            _poll(lua, now_s=100.0 + index, wall=WALL_NOW + index)
            lua.execute(
                "BalatroFSD_HUD._anim.pwin_disp = nil; "
                "BalatroFSD_HUD._anim.pwin_prev = nil; "
                "BalatroFSD_HUD._display_p_win = nil"
            )
            _draw(lua, now_s=100.1 + index, wall=WALL_NOW + index)
            rects = _rects(lua)
            gauge = next(
                r
                for r in rects
                if r["mode"] == "fill" and r["w"] == 40.0 and 10.0 <= r["h"] <= 16.0
            )
            gauge_xs.add(gauge["x"])
            # Status pill rect is the leftmost component fill inside the bar.
            pill = next(
                r
                for r in rects
                if r["mode"] == "fill"
                and r["w"] != 40.0
                and abs(r["x"] - (float(lua.globals().BalatroFSD_HUD.ui.x) + 8.0)) <= 1e-6
                and r["y"] > float(lua.globals().BalatroFSD_HUD.ui.y)
            )
            badge_widths.add(pill["w"])
            f5 = _button_map(lua)["f5"]
            f5_xs.add(f5["x"])
            # Gap between left status badge and [F5] is 6px in default layout.
            self.assertAlmostEqual(f5["x"] - (pill["x"] + pill["w"]), 6.0, places=3)
            win_c, sep_c, action_c = _center_parts(lua)
            self.assertIsNotNone(action_c)
            seen_tokens.add(win_c["text"])
            win_xs.add(win_c["x"])
            sep_xs.add(sep_c["x"])
            action_xs.add(action_c["x"])
            sep_end = sep_c["x"] + _text_width(lua, sep_c["text"])
            gap_before_sep.add(round(sep_c["x"] - win_c["right_edge"], 4))
            gap_after_sep.add(round(action_c["x"] - sep_end, 4))
        self.assertIn("Win 100%", seen_tokens)
        self.assertIn("Win 7%", seen_tokens)
        self.assertIn("Win --", seen_tokens)
        self.assertEqual(len(gauge_xs), 1, gauge_xs)
        self.assertEqual(len(win_xs), 1, win_xs)
        self.assertEqual(len(sep_xs), 1, sep_xs)
        self.assertEqual(len(action_xs), 1, action_xs)
        self.assertEqual(len(f5_xs), 1, f5_xs)
        self.assertEqual(len(badge_widths), 1, badge_widths)
        # Visible spacing before/after `|` is identical for every Win token.
        self.assertEqual(len(gap_before_sep), 1, gap_before_sep)
        self.assertEqual(len(gap_after_sep), 1, gap_after_sep)
        self.assertGreater(next(iter(gap_before_sep)), 0.0)
        self.assertGreater(next(iter(gap_after_sep)), 0.0)

    def test_topbar_proportional_font_pins_center_and_visible_gap(self) -> None:
        lua = _load_hud()
        lua.globals().MOCK_PROP_FONT = True
        lua.globals().MOCK_SCREEN_W = 1280
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        cases = [
            ("RUNNING", 0.07),
            ("RUNNING", 0.42),
            ("RUNNING", 1.0),
            ("RUNNING", None),
            ("THINKING", 0.42),
            ("THINKING", 1.0),
            ("DWELL", 0.65),
            ("PAUSED", 0.42),
        ]
        gauge_xs: set[float] = set()
        win_xs: set[float] = set()
        sep_xs: set[float] = set()
        action_xs: set[float] = set()
        gap_before_sep: set[float] = set()
        gap_after_sep: set[float] = set()
        win_widths: set[float] = set()
        seen_tokens: set[str] = set()
        for index, (status, p_win) in enumerate(cases):
            _set_state(
                lua,
                _base_state(
                    status=status,
                    p_win=p_win,
                    action_label="Play Flush",
                    action_kind="play",
                    top_candidates=[
                        {"label": "Play Flush", "prob": 0.7},
                        {"label": "Discard", "prob": 0.2},
                    ],
                    updated_at=WALL_NOW + index,
                ),
            )
            _poll(lua, now_s=100.0 + index, wall=WALL_NOW + index)
            lua.execute(
                "BalatroFSD_HUD._anim.pwin_disp = nil; "
                "BalatroFSD_HUD._anim.pwin_prev = nil; "
                "BalatroFSD_HUD._display_p_win = nil"
            )
            _draw(lua, now_s=100.1 + index, wall=WALL_NOW + index)
            gauge = next(
                r
                for r in _rects(lua)
                if r["mode"] == "fill" and r["w"] == 40.0 and 10.0 <= r["h"] <= 16.0
            )
            gauge_xs.add(gauge["x"])
            win_c, sep_c, action_c = _center_parts(lua)
            self.assertIsNotNone(action_c)
            seen_tokens.add(win_c["text"])
            win_xs.add(win_c["x"])
            sep_xs.add(sep_c["x"])
            action_xs.add(action_c["x"])
            win_w = _text_width(lua, win_c["token_text"])
            win_widths.add(win_w)
            gap_before_sep.add(round(sep_c["x"] - win_c["right_edge"], 4))
            gap_after_sep.add(
                round(
                    action_c["x"] - (sep_c["x"] + _text_width(lua, sep_c["text"])),
                    4,
                )
            )
            # Hitboxes remain exactly equal to drawn button rectangles.
            rects = _rects(lua)
            for button in _buttons(lua):
                matches = [
                    r
                    for r in rects
                    if abs(r["x"] - button["x"]) <= 1e-6
                    and abs(r["y"] - button["y"]) <= 1e-6
                    and abs(r["w"] - button["w"]) <= 1e-6
                    and abs(r["h"] - button["h"]) <= 1e-6
                    and r["mode"] in ("fill", "line")
                ]
                self.assertGreaterEqual(len(matches), 2, button["key"])
        self.assertIn("Win 100%", seen_tokens)
        self.assertIn("Win 7%", seen_tokens)
        self.assertIn("Win --", seen_tokens)
        # Proportional widths really vary across Win tokens.
        self.assertGreater(len(win_widths), 1, win_widths)
        # All anchors and visible gaps stay identical (0px drift).
        for values, label in (
            (gauge_xs, "gauge_x"),
            (win_xs, "win_x"),
            (sep_xs, "sep_x"),
            (action_xs, "action_x"),
            (gap_before_sep, "gap_before_sep"),
            (gap_after_sep, "gap_after_sep"),
        ):
            self.assertEqual(len(values), 1, f"{label}: {values}")
        self.assertGreater(next(iter(gap_before_sep)), 0.0)
        self.assertGreater(next(iter(gap_after_sep)), 0.0)

    def test_topbar_no_duplicate_thinking_dots_and_pulse_alpha(self) -> None:
        lua = _load_hud()
        lua.globals().MOCK_SCREEN_W = 1280
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(
            lua,
            _base_state(
                status="THINKING",
                action_label="Play Flush",
                action_kind="play",
                p_win=0.65,
            ),
        )
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        center_texts: list[tuple[str, str, str]] = []
        dot_alphas: list[float] = []
        gauge_positions: set[tuple[float, float]] = set()
        for offset in (0.1, 0.36, 0.9):
            _draw(lua, now_s=100.0 + offset, wall=WALL_NOW)
            texts = _texts(lua)
            win_c, sep_c, action_c = _center_parts(lua)
            self.assertEqual(win_c["text"], "Win 65%")
            self.assertEqual(sep_c["text"], "|")
            self.assertIsNotNone(action_c)
            self.assertEqual(action_c["text"], "Play Flush")
            self.assertNotIn("THINKING", win_c["text"])
            self.assertNotIn("THINKING", action_c["text"])
            self.assertFalse(
                any("THINKING." in t["text"] for t in texts),
                [t["text"] for t in texts],
            )
            center_texts.append((win_c["text"], sep_c["text"], action_c["text"]))
            circles = _circles(lua)
            self.assertTrue(circles)
            dot = circles[0]
            expected = float(lua.eval("BalatroFSD_HUD._thinking_dot_pulse_alpha")(100.0 + offset))
            self.assertAlmostEqual(dot["alpha"], expected, places=4)
            self.assertGreaterEqual(dot["alpha"], 0.35 - 1e-6)
            self.assertLessEqual(dot["alpha"], 1.0 + 1e-6)
            dot_alphas.append(dot["alpha"])
            gauge = next(
                r
                for r in _rects(lua)
                if r["mode"] == "fill" and r["w"] == 40.0 and 10.0 <= r["h"] <= 16.0
            )
            gauge_positions.add((gauge["x"], gauge["y"]))
        # Text is identical across pulse frames and no duplicate dots appear.
        self.assertEqual(len(set(center_texts)), 1, center_texts)
        # Smooth sin pulse varies alpha while geometry stays pinned.
        self.assertGreater(max(dot_alphas) - min(dot_alphas), 0.05)
        self.assertEqual(len(gauge_positions), 1, gauge_positions)
        # Exported pulse helper spans [0.35, 1.0] and is smooth/sin-based.
        alpha_fn = lua.eval("BalatroFSD_HUD._thinking_dot_pulse_alpha")
        low = float(alpha_fn(3.141592653589793 / 4.0))
        high = float(alpha_fn(3.141592653589793 / 12.0))
        self.assertAlmostEqual(low, 0.35, places=4)
        self.assertAlmostEqual(high, 1.0, places=4)
        self.assertEqual(float(alpha_fn(1.0, False)), 1.0)
        # Non-THINKING states keep the dot fully opaque.
        _set_state(
            lua,
            _base_state(
                status="RUNNING",
                action_label="Play Flush",
                p_win=0.65,
                updated_at=WALL_NOW + 1,
            ),
        )
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        self.assertEqual(len(_circles(lua)), 1)
        self.assertAlmostEqual(_circles(lua)[0]["alpha"], 1.0, places=4)

    def test_topbar_button_hitboxes_match_draw_geometry_and_spacing(self) -> None:
        lua = _load_hud()
        lua.globals().MOCK_SCREEN_W = 1280
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(lua, _base_state(status="RUNNING", p_win=0.42))
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        ui = lua.globals().BalatroFSD_HUD.ui
        buttons = _buttons(lua)
        self.assertEqual([b["key"] for b in buttons], ["f5", "f6", "f7", "f8", "f9", "f10"])
        rects = _rects(lua)
        # Every button hitbox matches its drawn fill+line rectangles exactly.
        for button in buttons:
            matches = [
                r
                for r in rects
                if abs(r["x"] - button["x"]) <= 1e-6
                and abs(r["y"] - button["y"]) <= 1e-6
                and abs(r["w"] - button["w"]) <= 1e-6
                and abs(r["h"] - button["h"]) <= 1e-6
                and r["mode"] in ("fill", "line")
            ]
            self.assertGreaterEqual(len(matches), 2, button["key"])
            # Button internal horizontal padding is MINI_BTN_PAD_X=7px (+2px extra).
            label = next(t for t in _texts(lua) if t["text"] == button["label"])
            self.assertAlmostEqual(label["x"] - button["x"], 7.0, places=3)
        # Default top bar inner padding is 8px left/right and badge->[F5] gap is 6px.
        pill = next(
            r
            for r in rects
            if r["mode"] == "fill"
            and r["w"] != 40.0
            and abs(r["x"] - (float(ui.x) + 8.0)) <= 1e-6
            and r["y"] > float(ui.y)
        )
        self.assertAlmostEqual(pill["x"] - float(ui.x), 8.0, places=3)
        self.assertAlmostEqual(buttons[0]["x"] - (pill["x"] + pill["w"]), 6.0, places=3)
        self.assertAlmostEqual(
            buttons[-1]["x"] + buttons[-1]["w"], float(ui.x) + float(ui.w) - 8.0, places=3
        )
        # Right-side button gaps default to 6px.
        for i in range(1, len(buttons) - 1):
            gap = buttons[i + 1]["x"] - (buttons[i]["x"] + buttons[i]["w"])
            self.assertAlmostEqual(gap, 6.0, places=3, msg=buttons[i]["key"])
        # Hit-testing uses exact hitbox edges (corner inside triggers, just outside does not).
        lua.globals().BalatroFSD_HUD.launch_agent = lua.eval(
            "function(manual) MOCK_F10_EDGE = tostring(manual) end"
        )
        f10 = _button_map(lua)["f10"]
        _reset_mock(lua)
        love = lua.globals().love
        love.mousepressed(f10["x"] - 0.5, f10["y"] + f10["h"] * 0.5, 1)
        love.mousereleased(f10["x"] - 0.5, f10["y"] + f10["h"] * 0.5, 1)
        self.assertIsNone(lua.eval("MOCK_F10_EDGE"))
        love.mousepressed(f10["x"] + 0.01, f10["y"] + 0.01, 1)
        love.mousereleased(f10["x"] + 0.01, f10["y"] + 0.01, 1)
        self.assertEqual(str(lua.eval("MOCK_F10_EDGE")), "true")

        # Narrow window tightens right button gap to the 3px clamp minimum.
        lua_narrow = _load_hud()
        lua_narrow.globals().MOCK_SCREEN_W = 1100
        _write_file(
            lua_narrow,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(lua_narrow, _base_state(status="RUNNING", p_win=0.42))
        _poll(lua_narrow, now_s=100.0, wall=WALL_NOW)
        _draw(lua_narrow, now_s=100.1, wall=WALL_NOW)
        narrow_buttons = _buttons(lua_narrow)
        gaps = [
            narrow_buttons[i + 1]["x"] - (narrow_buttons[i]["x"] + narrow_buttons[i]["w"])
            for i in range(1, len(narrow_buttons) - 1)
        ]
        self.assertTrue(gaps)
        for gap in gaps:
            self.assertGreaterEqual(gap, 3.0 - 1e-6)
            self.assertAlmostEqual(gap, 3.0, places=3)

    def test_mini_bar_dynamic_anchors_and_nil_fallback(self) -> None:
        # In-game with G.HUD, G.jokers, G.consumeables tile coords.
        lua = _load_hud()
        lua.execute(
            """
            G = {
              TILESIZE = 20,
              TILESCALE = 4,
              ROOM = { T = { x = 0.5, y = 0.0 } },
              HUD = { T = { x = -0.5, y = 0, w = 4.0, h = 9.0 } },
              jokers = { T = { x = 4.5, y = 0.35, w = 7.0, h = 2.0 } },
              consumeables = { T = { x = 12.0, y = 0.35, w = 3.0, h = 2.0 } },
            }
            """
        )
        # sidebar_right_px = (-0.5 + 4.0 + 0.5) * 80 = 320.0 -> bar_x = 324.0
        # jokers_top_px = (0.35 + 0.0) * 80 = 28.0 -> bar_h = clamp(24, 20, 28) = 24.0
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        ui = lua.globals().BalatroFSD_HUD.ui
        self.assertGreaterEqual(float(ui.x), 320.0)
        self.assertAlmostEqual(float(ui.x), 324.0, delta=0.1)
        self.assertEqual(float(ui.y), 2.0)
        self.assertAlmostEqual(float(ui.h), 24.0, delta=0.1)
        self.assertLessEqual(float(ui.y) + float(ui.h), 28.0)
        self.assertAlmostEqual(float(ui.x) + float(ui.w), 1280.0 - 4.0, delta=0.1)

        # Taller top gap clamps bar_h at 28px.
        lua.execute("G.jokers.T.y = 0.6; G.consumeables.T.y = 0.6")
        _draw(lua, now_s=100.2, wall=WALL_NOW)
        self.assertEqual(float(ui.h), 28.0)
        self.assertLessEqual(float(ui.y) + float(ui.h), 48.0)

        # Nil G.HUD/G.jokers fallback: bar_x = sw * 0.26, bar_y = 2, bar_h = 26.
        lua.execute("G = nil")
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        self.assertAlmostEqual(float(ui.x), 1280.0 * 0.26, delta=0.1)
        self.assertEqual(float(ui.y), 2.0)
        self.assertEqual(float(ui.h), 26.0)
        self.assertAlmostEqual(float(ui.x) + float(ui.w), 1280.0 - 4.0, delta=0.1)

    def test_f7_toggle_preserves_full_mode_position_and_mini_is_pinned(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state())
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        ui = lua.globals().BalatroFSD_HUD.ui
        start_x = float(ui.x)
        start_y = float(ui.y)
        # Drag Full mode panel to a custom position.
        lua.globals().love.mousepressed(start_x + 14, start_y + 8, 1)
        lua.globals().love.mousemoved(start_x - 200 + 14, start_y + 180 + 8)
        lua.globals().love.mousereleased(start_x - 200 + 14, start_y + 180 + 8, 1)
        _draw(lua, now_s=100.2, wall=WALL_NOW)
        saved_x = float(ui.x)
        saved_y = float(ui.y)
        self.assertAlmostEqual(float(_control(lua)["hud_x"]), saved_x, delta=1.0)
        self.assertAlmostEqual(float(_control(lua)["hud_y"]), saved_y, delta=1.0)

        # Toggle Full -> Mini via F7: bar snaps to top y=2, h=26, control hud_x/hud_y unchanged.
        _click_button(lua, "f7")
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        self.assertTrue(bool(ui.compact))
        self.assertEqual(float(ui.y), 2.0)
        self.assertAlmostEqual(float(ui.h), 26.0, delta=2.0)
        self.assertAlmostEqual(float(_control(lua)["hud_x"]), saved_x, delta=1.0)
        self.assertAlmostEqual(float(_control(lua)["hud_y"]), saved_y, delta=1.0)

        # Attempting to drag Mini bar non-button body does NOT move it or overwrite hud_x/hud_y.
        _reset_mock(lua)
        mini_x = float(ui.x)
        lua.globals().love.mousepressed(mini_x + 4, 12, 1)
        lua.globals().love.mousemoved(mini_x - 100, 120)
        lua.globals().love.mousereleased(mini_x - 100, 120, 1)
        self.assertEqual(_underlying_presses(lua), [])
        _draw(lua, now_s=100.4, wall=WALL_NOW)
        self.assertEqual(float(ui.y), 2.0)
        self.assertAlmostEqual(float(_control(lua)["hud_x"]), saved_x, delta=1.0)
        self.assertAlmostEqual(float(_control(lua)["hud_y"]), saved_y, delta=1.0)

        # Toggle Mini -> Full via F7: exact Full-mode position is restored.
        _click_button(lua, "f7")
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertFalse(bool(ui.compact))
        self.assertAlmostEqual(float(ui.x), saved_x, delta=1.0)
        self.assertAlmostEqual(float(ui.y), saved_y, delta=1.0)

    def test_nil_safe_missing_optional_fields_and_review_labels(self) -> None:
        lua = _load_hud()
        # Minimal state JSON: no optional UX v2 fields at all.
        _set_state(lua, {"status": "RUNNING", "updated_at": WALL_NOW})
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(str(state.status), "RUNNING")
        for field in (
            "hands_left",
            "discards_left",
            "hand_cards",
            "hand_signature",
            "action_state_key",
            "state_key",
            "busy",
            "thinking",
            "pacing_mode",
            "overlap_pimc_active",
            "state_source",
            "action_updated_at",
            "received_at",
        ):
            self.assertIsNone(state[field], field)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("PLAYING", text)
        self.assertNotIn("DWELL", text)
        self.assertIn("[F6] Pace:Normal", text)

        # Partial optional fields parse cleanly (pure-Lua fallback parser).
        _set_state(
            lua,
            {
                "status": "RUNNING",
                "updated_at": WALL_NOW,
                "hands_left": 2,
                "hand_signature": "KS,QH,10S",
                "busy": True,
                "pacing_mode": "turbo",
                "overlap_pimc_active": True,
                "state_source": "exporter",
                "review_status": "reviewing",
            },
        )
        _poll(lua, now_s=100.2, wall=WALL_NOW)
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(int(state.hands_left), 2)
        self.assertEqual(str(state.hand_signature), "KS,QH,10S")
        self.assertIs(state.busy, True)
        self.assertEqual(str(state.pacing_mode), "turbo")
        self.assertIs(state.overlap_pimc_active, True)
        self.assertEqual(str(state.state_source), "exporter")
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("THINKING", text)
        self.assertIn("검토 중", text)

        _set_state(
            lua,
            {
                "status": "RUNNING",
                "updated_at": WALL_NOW,
                "review_status": "confirmed",
            },
        )
        _poll(lua, now_s=100.4, wall=WALL_NOW)
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertIn("확정", _joined_text(lua))

        # Malformed / absent control file and malformed state keep safe defaults.
        _write_file(lua, STATE_PATH, '{"status": "RUNNING"')
        _poll(lua, now_s=100.6, wall=WALL_NOW)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "DISCONNECTED")
        _draw(lua, now_s=100.7, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("DISCONNECTED", text)
        self.assertNotIn("THINKING", text)

    def test_missing_state_file_clears_previous_badge_and_rows(self) -> None:
        lua = _load_hud()
        _set_state(lua, _base_state(status="RUNNING", dwell_active=True))
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("DWELL", text)
        self.assertIn("Discard AH 8H 6S 6H 4S", text)

        # State file disappears: previous badge/action must not persist.
        lua.execute(f"MOCK_FILES['{STATE_PATH}'] = nil")
        _poll(lua, now_s=100.2, wall=WALL_NOW)
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(str(state.status), "DISCONNECTED")
        self.assertEqual(int(state.updated_at), 0)
        _draw(lua, now_s=100.3, wall=WALL_NOW)
        text = _joined_text(lua)
        self.assertIn("DISCONNECTED", text)
        self.assertNotIn("DWELL", text)
        self.assertNotIn("PLAYING", text)
        self.assertNotIn("Discard AH 8H 6S 6H 4S", text)
        self.assertNotIn("Discard 5 low", text)
        self.assertIn("Agent offline", text)

        # During the launch window a missing file shows LAUNCHING/WAITING.
        lua.execute("BalatroFSD_HUD._launching_until_t = 200.0")
        _poll(lua, now_s=100.4, wall=WALL_NOW)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "LAUNCHING...")
        _draw(lua, now_s=100.5, wall=WALL_NOW)
        self.assertIn("WAITING", _joined_text(lua))
        self.assertNotIn("DISCONNECTED", _joined_text(lua))

    def test_agent_payload_fields_parse_and_affect_status_view(self) -> None:
        lua = _load_hud()
        _set_state(
            lua,
            _base_state(
                status="RUNNING",
                hands_left=3,
                discards_left=2,
                hand_signature="KS,QH,10S",
                state_key="key-abc",
                dwell_active=True,
            ),
        )
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        state = lua.globals().BalatroFSD_HUD.state
        self.assertEqual(int(state.hands_left), 3)
        self.assertEqual(int(state.discards_left), 2)
        self.assertEqual(str(state.hand_signature), "KS,QH,10S")
        self.assertEqual(str(state.state_key), "key-abc")
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        self.assertIn("DWELL", _joined_text(lua))

        # THINKING payload status from agent inference interval.
        _set_state(
            lua,
            _base_state(
                status="THINKING",
                dwell_active=False,
                hand_signature="KS,QH",
                state_key="key-def",
                updated_at=WALL_NOW + 1,
            ),
        )
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        text = _joined_text(lua)
        self.assertIn("THINKING", text)
        self.assertNotIn("DWELL", text)

    def test_pwin_lerp_convergence_color_ramp_nil_and_delta_flash(self) -> None:
        lua = _load_hud()
        color_fn = lua.eval("function(p) return BalatroFSD_HUD._win_bar_color(p) end")

        # Continuous 3-stop RGB ramp: 0.0 Coral, 0.5 Gold, 1.0 Emerald, nil Warm Gray.
        r0, g0, b0 = color_fn(0.0)
        self.assertAlmostEqual(float(r0), 1.000, places=3)
        self.assertAlmostEqual(float(g0), 0.353, places=3)
        self.assertAlmostEqual(float(b0), 0.373, places=3)

        r5, g5, b5 = color_fn(0.5)
        self.assertAlmostEqual(float(r5), 0.961, places=3)
        self.assertAlmostEqual(float(g5), 0.773, places=3)
        self.assertAlmostEqual(float(b5), 0.259, places=3)

        r1, g1, b1 = color_fn(1.0)
        self.assertAlmostEqual(float(r1), 0.290, places=3)
        self.assertAlmostEqual(float(g1), 0.871, places=3)
        self.assertAlmostEqual(float(b1), 0.502, places=3)

        rn, gn, bn = color_fn(None)
        self.assertAlmostEqual(float(rn), 0.612, places=3)
        self.assertAlmostEqual(float(gn), 0.639, places=3)
        self.assertAlmostEqual(float(bn), 0.686, places=3)

        # Midpoint interpolation check at 0.25 and 0.75.
        r25, g25, b25 = color_fn(0.25)
        self.assertAlmostEqual(float(r25), (1.000 + 0.961) * 0.5, places=3)
        self.assertAlmostEqual(float(g25), (0.353 + 0.773) * 0.5, places=3)
        self.assertAlmostEqual(float(b25), (0.373 + 0.259) * 0.5, places=3)

        # Exponential smoothing lerp convergence + |Δp_win| >= 0.05 flash.
        lua.execute("BalatroFSD_HUD.state.p_win = 0.40")
        lua.globals().love.update(0.016)
        self.assertAlmostEqual(float(lua.eval("BalatroFSD_HUD._display_p_win")), 0.40, places=4)
        self.assertAlmostEqual(float(lua.eval("BalatroFSD_HUD._anim.pwin_disp")), 0.40, places=4)
        self.assertEqual(float(lua.eval("BalatroFSD_HUD._anim.delta_flash_t")), 0.0)

        # Small change (< 0.05) does not trigger delta flash.
        lua.execute("BalatroFSD_HUD.state.p_win = 0.43")
        lua.globals().love.update(0.05)
        mid_small = float(lua.eval("BalatroFSD_HUD._anim.pwin_disp"))
        self.assertGreater(mid_small, 0.40)
        self.assertLess(mid_small, 0.43)
        self.assertEqual(float(lua.eval("BalatroFSD_HUD._anim.delta_flash_t")), 0.0)

        # Jump >= 0.05 triggers delta flash (1.1s duration).
        lua.execute("BalatroFSD_HUD.state.p_win = 0.53")
        lua.globals().love.update(0.05)
        self.assertAlmostEqual(float(lua.eval("BalatroFSD_HUD._anim.delta_flash_t")), 1.1, places=3)
        self.assertAlmostEqual(float(lua.eval("BalatroFSD_HUD._anim.pwin_delta")), 0.10, places=3)
        mid_big = float(lua.eval("BalatroFSD_HUD._anim.pwin_disp"))
        self.assertGreater(mid_big, mid_small)
        self.assertLess(mid_big, 0.53)

        # Verify delta flash alpha: full opacity 0.0-0.25s elapsed (flash_t >= 0.85), fades after.
        alpha_fn = lua.eval("function(t) return BalatroFSD_HUD._delta_flash_alpha(t) end")
        self.assertAlmostEqual(float(alpha_fn(1.1)), 1.0, places=4)
        self.assertAlmostEqual(float(alpha_fn(0.85)), 1.0, places=4)
        self.assertLess(float(alpha_fn(0.425)), 1.0)
        self.assertGreater(float(alpha_fn(0.425)), 0.0)
        self.assertEqual(float(alpha_fn(0.0)), 0.0)

        # Converges and snaps within SNAP_EPS (0.001) after enough clamped dt steps.
        for _ in range(30):
            lua.globals().love.update(0.1)
        self.assertEqual(float(lua.eval("BalatroFSD_HUD._anim.pwin_disp")), 0.53)
        self.assertEqual(float(lua.eval("BalatroFSD_HUD._anim.delta_flash_t")), 0.0)

        # p_win == nil resets anim & renders Win --.
        lua.execute("BalatroFSD_HUD.state.p_win = nil")
        lua.globals().love.update(0.016)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._anim.pwin_disp"))
        self.assertIsNone(lua.eval("BalatroFSD_HUD._display_p_win"))
        _set_state(lua, _base_state(p_win=None))
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        self.assertIn("Win --", _joined_text(lua))

    def test_sticky_decision_mini_mode_banned_filter_and_run_resets(self) -> None:
        lua = _load_hud()
        _write_file(
            lua,
            CONTROL_PATH,
            json.dumps({"compact": True, "pacing": "normal", "seq": 1}),
        )
        _set_state(lua, _base_state(action_label="Play Flush", action_kind="play", p_win=0.65))
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        _draw(lua, now_s=100.1, wall=WALL_NOW)
        self.assertIn("Play Flush", _joined_text(lua))
        self.assertEqual(str(lua.eval("BalatroFSD_HUD._sticky.action_label")), "Play Flush")

        # Banned strings are sanitized and never stored in sticky or displayed verbatim.
        for banned in (
            "state_changed",
            "waiting_for_run",
            "State changed - waiting for next action",
            "Waiting for fresh agent state...",
            "Waiting - no active run",
            "manual_wait",
        ):
            self.assertTrue(
                bool(lua.eval("BalatroFSD_HUD._is_banned_display_text")(banned)), banned
            )
            _set_state(
                lua, _base_state(status="THINKING", action_label=banned, updated_at=WALL_NOW)
            )
            _poll(lua, now_s=100.2, wall=WALL_NOW)
            _draw(lua, now_s=100.3, wall=WALL_NOW)
            rendered = _joined_text(lua)
            self.assertNotIn(banned, rendered)
            self.assertIn("Play Flush", rendered)
            self.assertIn("THINKING", rendered)

        # Mini center text retains Play Flush dimmed at alpha 0.72 during THINKING.
        center_hits = [t for t in _texts(lua) if "Play Flush" in t["text"]]
        self.assertTrue(center_hits)
        self.assertAlmostEqual(center_hits[0]["a"], 0.72, places=2)

        # Reset check 1: game_over resets _sticky and _anim.
        _set_state(lua, _base_state(phase="game_over", updated_at=WALL_NOW + 1))
        _poll(lua, now_s=101.0, wall=WALL_NOW + 1)
        _draw(lua, now_s=101.1, wall=WALL_NOW + 1)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._sticky.action_label"))
        self.assertIsNone(lua.eval("BalatroFSD_HUD._anim.pwin_disp"))

        # Re-populate sticky.
        _set_state(
            lua,
            _base_state(
                ante=3,
                round=7,
                wins=0,
                losses=45,
                action_label="Buy Blueprint",
                action_kind="buy",
                p_win=0.72,
                updated_at=WALL_NOW + 2,
            ),
        )
        _poll(lua, now_s=102.0, wall=WALL_NOW + 2)
        _draw(lua, now_s=102.1, wall=WALL_NOW + 2)
        self.assertEqual(str(lua.eval("BalatroFSD_HUD._sticky.action_label")), "Buy Blueprint")

        # Reset check 2: new run start (ante drops to 1) resets _sticky and _anim.
        _set_state(
            lua,
            _base_state(
                ante=1,
                round=0,
                wins=0,
                losses=45,
                action_label="-",
                p_win=None,
                updated_at=WALL_NOW + 3,
            ),
        )
        _poll(lua, now_s=103.0, wall=WALL_NOW + 3)
        _draw(lua, now_s=103.1, wall=WALL_NOW + 3)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._sticky.action_label"))
        self.assertIsNone(lua.eval("BalatroFSD_HUD._anim.pwin_disp"))

        # Re-populate sticky, then check wins+losses change resets it.
        _set_state(
            lua,
            _base_state(
                ante=2,
                round=4,
                wins=0,
                losses=45,
                action_label="Open Arcana",
                action_kind="pack",
                p_win=0.55,
                updated_at=WALL_NOW + 4,
            ),
        )
        _poll(lua, now_s=104.0, wall=WALL_NOW + 4)
        _draw(lua, now_s=104.1, wall=WALL_NOW + 4)
        self.assertEqual(str(lua.eval("BalatroFSD_HUD._sticky.action_label")), "Open Arcana")
        _set_state(
            lua,
            _base_state(
                ante=2,
                round=4,
                wins=0,
                losses=46,
                action_label="-",
                p_win=None,
                updated_at=WALL_NOW + 5,
            ),
        )
        _poll(lua, now_s=105.0, wall=WALL_NOW + 5)
        _draw(lua, now_s=105.1, wall=WALL_NOW + 5)
        self.assertIsNone(lua.eval("BalatroFSD_HUD._sticky.action_label"))

    def test_balatro_action_kind_palette_colors(self) -> None:
        lua = _load_hud()
        fn = lua.eval("function(k) return BalatroFSD_HUD._action_kind_color(k) end")
        cases = {
            "play": (0.302, 0.651, 1.000),
            "play_hand": (0.302, 0.651, 1.000),
            "discard": (1.000, 0.353, 0.373),
            "buy": (0.961, 0.773, 0.259),
            "shop": (0.961, 0.773, 0.259),
            "sell": (0.961, 0.773, 0.259),
            "reroll": (0.961, 0.773, 0.259),
            "pack": (0.753, 0.518, 0.988),
            "tarot": (0.753, 0.518, 0.988),
            "use_consumable": (0.753, 0.518, 0.988),
            "select_blind": (0.953, 0.957, 0.965),
            "other": (0.953, 0.957, 0.965),
        }
        for kind, expected in cases.items():
            r, g, b = fn(kind)
            self.assertAlmostEqual(float(r), expected[0], places=3, msg=kind)
            self.assertAlmostEqual(float(g), expected[1], places=3, msg=kind)
            self.assertAlmostEqual(float(b), expected[2], places=3, msg=kind)


if __name__ == "__main__":
    unittest.main()
