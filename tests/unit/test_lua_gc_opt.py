from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

try:
    from lupa import LuaRuntime  # type: ignore

    HAS_LUPA = True
except Exception:  # pragma: no cover
    LuaRuntime = None
    HAS_LUPA = False

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPORTER_LUA = REPO_ROOT / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
HUD_LUA = REPO_ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"


def _strip_lua_comments_and_strings(source: str) -> str:
    """Replace Lua comments and string literals with whitespace preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        # Long comment --[=[ ... ]=]
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            m = re.match(r"\[(=*)\[", source[i + 2 :])
            if m:
                eq = m.group(1)
                close = "]" + eq + "]"
                end = source.find(close, i + 2 + len(m.group(0)))
                if end == -1:
                    break
                out.append("\n" * source[i : end + len(close)].count("\n"))
                i = end + len(close)
                continue
            end = source.find("\n", i + 2)
            if end == -1:
                break
            out.append("\n")
            i = end + 1
            continue
        # Long string [=[ ... ]=]
        if ch == "[":
            m = re.match(r"\[(=*)\[", source[i:])
            if m:
                eq = m.group(1)
                close = "]" + eq + "]"
                end = source.find(close, i + len(m.group(0)))
                if end == -1:
                    break
                out.append(" " + "\n" * source[i : end + len(close)].count("\n"))
                i = end + len(close)
                continue
        # Short string "..." or '...'
        if ch in ('"', "'"):
            quote = ch
            j = i + 1
            while j < n:
                if source[j] == "\\":
                    j += 2
                    continue
                if source[j] == quote:
                    j += 1
                    break
                j += 1
            out.append(" ")
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _count_top_level_locals(path: Path) -> int:
    """Count top-level local variable/function declarations in a Lua chunk."""
    cleaned = _strip_lua_comments_and_strings(path.read_text(encoding="utf-8"))
    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned)
    depth = 0
    count = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("function", "if", "for", "while", "repeat", "do"):
            # `for ... do` and `while ... do` open one block, not two.
            if tok == "do":
                # Check if preceded by a for/while header — handle via simple skip below.
                depth += 1
            elif tok in ("for", "while"):
                depth += 1
                # Advance past the matching `do` without double-counting.
                while i + 1 < len(tokens) and tokens[i + 1] != "do":
                    i += 1
                if i + 1 < len(tokens):
                    i += 1
            else:
                depth += 1
        elif tok == "elseif":
            pass
        elif tok in ("end", "until"):
            depth = max(0, depth - 1)
        elif tok == "local" and depth == 0:
            if i + 1 < len(tokens) and tokens[i + 1] == "function":
                count += 1
                i += 2
                continue
            # Count comma-separated names before `=` or statement boundary.
            j = i + 1
            while j < len(tokens):
                name = tokens[j]
                if name in (
                    "local",
                    "function",
                    "if",
                    "for",
                    "while",
                    "repeat",
                    "do",
                    "end",
                    "return",
                    "elseif",
                    "else",
                    "until",
                ):
                    break
                count += 1
                # Only continue if separated by a comma — check via line regex fallback.
                break
        i += 1
    return count


def _count_top_level_locals_strict(path: Path) -> int:
    """Count top-level local bindings (including multi-name `local a, b = ...`)."""
    cleaned = _strip_lua_comments_and_strings(path.read_text(encoding="utf-8"))
    depth = 0
    total = 0
    for raw_line in cleaned.splitlines():
        line = re.sub(r"[.:]\s*[A-Za-z_][A-Za-z0-9_]*", " ", raw_line.strip())
        if not line:
            continue
        if depth == 0 and re.match(r"^local\b", line):
            if re.match(r"^local\s+function\s+[A-Za-z_][A-Za-z0-9_]*", line):
                total += 1
            else:
                m_var = re.match(r"^local\s+([A-Za-z_][A-Za-z0-9_,\s]*?)(?:=|$)", line)
                if m_var:
                    names = [p.strip() for p in m_var.group(1).split(",") if p.strip()]
                    total += len(names)
        for tok in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", line):
            if tok in ("function", "if", "repeat", "do"):
                depth += 1
            elif tok in ("end", "until"):
                depth -= 1
    if depth != 0:
        raise AssertionError(f"Unbalanced Lua block depth ({depth}) in {path}")
    return total


def _make_hud_env() -> tuple[Any, Any]:
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute(
        """
        _G._font = {
            getWidth = function(_, s) return #(tostring(s or "")) * 7 end,
            getHeight = function(_) return 14 end,
        }
        _G._now_t = 10.0
        _G._drawn_texts = {}
        love = {
            timer = {
                getTime = function() return _G._now_t end,
                getFPS = function() return 60 end,
            },
            graphics = {
                getDimensions = function() return 1280, 720 end,
                getColor = function() return 1, 1, 1, 1 end,
                setColor = function() end,
                getFont = function() return _G._font end,
                setFont = function() end,
                getLineWidth = function() return 1 end,
                setLineWidth = function() end,
                rectangle = function() end,
                circle = function() end,
                print = function(txt) _G._drawn_texts[#_G._drawn_texts + 1] = tostring(txt) end,
            },
            update = function() end,
            draw = function() end,
            keypressed = function() end,
            mousepressed = function() end,
            mousemoved = function() end,
            mousereleased = function() end,
        }
        G = {
            STATES = {
                BLIND_SELECT = 1,
                SELECTING_HAND = 2,
                ROUND_EVAL = 3,
                SHOP = 4,
                GAME_OVER = 5,
            },
            STATE = 2,
            STATE_COMPLETE = true,
            TILESIZE = 20,
            TILESCALE = 2,
            ROOM = { T = { x = 0, y = 0 } },
            GAME = {
                ante = 1,
                round = 1,
                round_resets = { ante = 1 },
                current_round = { hands_left = 4, discards_left = 3 },
            },
            hand = {
                cards = {
                    {
                        base = { suit = "Hearts", value = "Ace" },
                        VT = { x = 1, y = 2, w = 2, h = 3 },
                    },
                },
                highlighted = {},
            },
        }
        """
    )
    hud = lua.execute(HUD_LUA.read_text(encoding="utf-8"))
    return lua, hud


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class LuaGcOptimizationTest(unittest.TestCase):
    def test_top_level_local_count_strictly_below_200(self) -> None:
        exp_count = _count_top_level_locals_strict(EXPORTER_LUA)
        hud_count = _count_top_level_locals_strict(HUD_LUA)
        self.assertLess(exp_count, 200, f"Exporter top-level locals: {exp_count}")
        self.assertLess(hud_count, 200, f"HUD top-level locals: {hud_count}")
        lua = LuaRuntime()
        loader = lua.eval("function(s, n) local f, e = load(s, n); assert(f, e); return true end")
        self.assertTrue(loader(EXPORTER_LUA.read_text(encoding="utf-8"), str(EXPORTER_LUA.name)))
        self.assertTrue(loader(HUD_LUA.read_text(encoding="utf-8"), str(HUD_LUA.name)))

    def test_exporter_run_digest_cache_and_single_board_fp_per_frame(self) -> None:
        lua = LuaRuntime(unpack_returned_tuples=True)
        lua.execute(
            """
            _G._t = 1.0
            love = {
                timer = {
                    getTime = function() return _G._t end,
                    getFPS = function() return 60 end,
                },
                update = function() end,
            }
            G = {
                STATES = {
                    SELECTING_HAND = 1,
                    BLIND_SELECT = 2,
                    ROUND_EVAL = 3,
                    SHOP = 4,
                    GAME_OVER = 5,
                },
                STATE = 1,
                STATE_COMPLETE = true,
                GAME = {
                    ante = 1,
                    round = 1,
                    dollars = 4,
                    stake = 1,
                    won = false,
                    chips = 0,
                    skips = 0,
                    hands_played = 0,
                    unused_discards = 0,
                    hand_size = 8,
                    joker_slots = 5,
                    consumable_slots = 2,
                    pseudorandom = { seed = "CACHE123" },
                    round_resets = {
                        ante = 1,
                        blind_choices = { Small = "bl_small", Big = "bl_big", Boss = "bl_goad" },
                        blind_states = { Small = "Current", Big = "Upcoming", Boss = "Upcoming" },
                        blind_tags = {},
                    },
                    current_round = {
                        hands_left = 4,
                        discards_left = 3,
                        hands_played = 0,
                        discards_used = 0,
                        reroll_cost = 5,
                        free_rerolls = 0,
                        dollars = 0,
                    },
                    hands = {},
                    used_vouchers = {},
                    tags = {},
                    selected_back = { effect = { center = { key = "b_red" } } },
                },
                hand = {
                    cards = {
                        {
                            config = { center = { key = "c_base" } },
                            base = { suit = "Hearts", value = "Ace" },
                        },
                    },
                },
                jokers = { cards = {} },
                consumeables = { cards = {} },
                play = { cards = {} },
                deck = { cards = {} },
                discard = { cards = {} },
                shop_jokers = { cards = {} },
                shop_vouchers = { cards = {} },
                shop_booster = { cards = {} },
                pack_cards = { cards = {} },
            }
            """
        )
        exporter = lua.execute(EXPORTER_LUA.read_text(encoding="utf-8"))
        exporter.configure(
            lua.table_from(
                {
                    "enabled": True,
                    "min_push_interval_s": 0.0,
                    "always_write_file": False,
                }
            )
        )
        lua.execute(
            """
            local E = BalatroFSD_Exporter
            _G._sent = {}
            E.deliver = function(payload, _now, _state_key)
                _G._sent[#_G._sent + 1] = payload
                return true
            end
            _G._fp_calls = 0
            local orig_fp = E._public_state_fingerprint_inner
            E._public_state_fingerprint_inner = function(g)
                _G._fp_calls = _G._fp_calls + 1
                return orig_fp(g)
            end
            _G._seed_extracts = 0
            local orig_seed = E.extract_run_seed_from_game
            E.extract_run_seed_from_game = function(g)
                _G._seed_extracts = _G._seed_extracts + 1
                return orig_seed(g)
            end
            """
        )

        # First state-change tick: public_state_fingerprint computed at most once.
        exporter.tick(lua.globals().G, 1.0)
        self.assertEqual(lua.globals()._fp_calls, 1)
        payload1 = json.loads(lua.globals()._sent[1])
        meta1 = payload1["fsd_meta"]
        self.assertEqual(meta1["raw_state"], "SELECTING_HAND")
        self.assertTrue(meta1["actionable"])
        self.assertEqual(meta1["seed"], "CACHE123")
        digest1 = meta1["run_digest"]
        self.assertIsInstance(digest1, str)
        self.assertEqual(exporter._run_digest_cache_seed, "CACHE123")
        self.assertEqual(exporter._run_digest_cache_value, digest1)

        # Changing seed updates cached run_digest cleanly.
        lua.execute(
            """
            G.GAME.pseudorandom.seed = "NEXT9999"
            _G._fp_calls = 0
            """
        )
        exporter.tick(lua.globals().G, 2.0)
        self.assertEqual(lua.globals()._fp_calls, 1)
        payload2 = json.loads(lua.globals()._sent[2])
        meta2 = payload2["fsd_meta"]
        self.assertEqual(meta2["seed"], "NEXT9999")
        self.assertNotEqual(meta2["run_digest"], digest1)
        self.assertEqual(exporter._run_digest_cache_seed, "NEXT9999")

        # push_once also computes public_state_fingerprint exactly once.
        lua.globals()._fp_calls = 0
        ok, _ = exporter.push_once(lua.globals().G, 3.0)
        self.assertTrue(ok)
        self.assertEqual(lua.globals()._fp_calls, 1)

        # Overlay toggle sets urgent edge when throttled and delivers at >= 0.1s urgent cap.
        exporter.configure(lua.table_from({"min_push_interval_s": 1.0}))
        exporter.tick(lua.globals().G, 3.0)
        lua.execute('G.OVERLAY_MENU = { config = { id = "run_info" } }')
        exporter.tick(lua.globals().G, 3.05)
        self.assertTrue(exporter._pending_urgent_edge)
        exporter.tick(lua.globals().G, 3.2)
        self.assertFalse(exporter._pending_urgent_edge)
        payload3 = json.loads(lua.globals()._sent[len(lua.globals()._sent)])
        self.assertEqual(payload3["fsd_meta"]["overlay_kind"], "run_info")
        self.assertFalse(payload3["fsd_meta"]["actionable"])

    def test_hud_compat_gating_draw_cache_and_scratch_reuse(self) -> None:
        lua, hud = _make_hud_env()

        # Gate one-shot compat installers inside love.update once installed.
        lua.execute(
            """
            _G._setup_calls = 0
            _G._seed_calls = 0
            G.FUNCS = { setup_run = function() _G._setup_calls = _G._setup_calls + 1 end }
            generate_starting_seed = function()
                _G._seed_calls = _G._seed_calls + 1
                return "AAAAAAAA"
            end
            BalatroFSD_HUD._viewed_back_compat_installed = false
            BalatroFSD_HUD._seed_entropy_compat_installed = false
            local vb_wrap_calls = 0
            local se_wrap_calls = 0
            local orig_vb = BalatroFSD_HUD.install_balatrobot_viewed_back_compat
            local orig_se = BalatroFSD_HUD.install_balatrobot_seed_entropy_compat
            BalatroFSD_HUD.install_balatrobot_viewed_back_compat = function(...)
                vb_wrap_calls = vb_wrap_calls + 1
                return orig_vb(...)
            end
            BalatroFSD_HUD.install_balatrobot_seed_entropy_compat = function(...)
                se_wrap_calls = se_wrap_calls + 1
                return orig_se(...)
            end
            love.update(0.016)
            love.update(0.016)
            love.update(0.016)
            _G._vb_done = BalatroFSD_HUD._viewed_back_compat_installed
            _G._se_done = BalatroFSD_HUD._seed_entropy_compat_installed
            _G._se_wrap_calls = se_wrap_calls
            """
        )
        self.assertTrue(lua.globals()._vb_done)
        self.assertTrue(lua.globals()._se_done)
        self.assertEqual(lua.globals()._se_wrap_calls, 1)

        # Configure fresh HUD state for draw cache verification.
        lua.execute(
            """
            local HUD = BalatroFSD_HUD
            HUD.ui.prefs_loaded = true
            HUD.ui.compact = false
            HUD.control.mode = "fsd"
            HUD.control.paused = false
            HUD.control.pacing = "normal"
            HUD.control.auto_restart = false
            HUD.state.status = "RUNNING"
            HUD.state.lifecycle = "playing"
            HUD.state.phase = "selecting_hand"
            HUD.state.ante = 1
            HUD.state.round = 1
            HUD.state.hands_left = 4
            HUD.state.discards_left = 3
            HUD.state.p_win = 0.65
            HUD.state.action_label = "Play Pair"
            HUD.state.action_kind = "play"
            HUD.state.top_candidates = {
                { label = "Play Pair", prob = 0.72 },
                { label = "Discard", prob = 0.28 },
            }
            HUD.state.top_actions = {
                {
                    rank = 1,
                    label = "Play Pair",
                    prob = 0.72,
                    action_type = "PlayHand",
                    source = "policy",
                },
            }
            HUD.state.updated_at = os.time()
            HUD._last_receive_t = _G._now_t
            HUD._last_action_t = _G._now_t
            HUD._draw_cache = nil
            """
        )

        # First draw misses, next two identical draws hit cache.
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 1)
        self.assertEqual(hud._draw_cache.hits, 0)
        marker_ref1 = hud._last_run_marker
        self.assertIsNotNone(marker_ref1)

        hud._draw_hud()
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 1)
        self.assertEqual(hud._draw_cache.hits, 2)
        # update_run_marker_and_maybe_reset reuses the scratch table in place.
        lua.execute(
            "_G._same_marker = rawequal("
            "BalatroFSD_HUD._last_run_marker, BalatroFSD_HUD._run_marker_scratch)"
        )
        self.assertTrue(lua.globals()._same_marker)

        # State change invalidates cache.
        hud.state.action_label = "Discard"
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 2)

        # Mode change invalidates cache.
        hud.control.mode = "advisor"
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 3)

        # Mini/compact toggle invalidates cache.
        hud.ui.compact = True
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 4)

        # Screen dimension change invalidates cache.
        lua.execute("love.graphics.getDimensions = function() return 1920, 1080 end")
        hud._draw_hud()
        self.assertEqual(hud._draw_cache.misses, 5)

        # _ov.extract_node_rect prefers VT and falls back to T with flat numbers.
        rect_vt = lua.execute(
            "return BalatroFSD_HUD._card_screen_rect("
            "{ VT = { x = 1, y = 2, w = 2, h = 3 }, T = { x = 5, y = 6, w = 2, h = 3 } }, "
            "1280, 720)"
        )
        self.assertEqual((rect_vt.x, rect_vt.y, rect_vt.w, rect_vt.h), (40, 80, 80, 120))
        rect_t = lua.execute(
            "return BalatroFSD_HUD._card_screen_rect("
            "{ T = { x = 5, y = 6, w = 2, h = 3 } }, 1280, 720)"
        )
        self.assertEqual((rect_t.x, rect_t.y, rect_t.w, rect_t.h), (200, 240, 80, 120))


if __name__ == "__main__":
    unittest.main()
