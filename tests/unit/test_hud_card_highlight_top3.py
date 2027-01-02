"""CPU-only tests for HUD card/shop/pack highlights, top-3 probs, and p_win gauge."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
HUD_LUA = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
AGENT_PY = REPO / "scripts" / "run_balatrobot_agent.py"
HAS_LUPA = LuaRuntime is not None
WALL_NOW = 1700000000


def _load_agent_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_balatrobot_agent_hud_test", AGENT_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_snapshot(
    *,
    phase: str = "selecting_hand",
    chips: float = 100,
    blind_chips: float = 300,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "phase": phase,
        "ante": 2,
        "round": 3,
        "stake": "WHITE",
        "won": False,
        "dollars": 12,
        "chips": chips,
        "blind_chips": blind_chips,
        "blind": {"name": "Small Blind", "chips": blind_chips},
        "hands_left": 3,
        "discards_left": 2,
        "hand": [
            {"rank": "Ace", "suit": "Spades", "sort_id": 1},
            {"rank": "King", "suit": "Spades", "sort_id": 2},
            {"rank": "Queen", "suit": "Spades", "sort_id": 3},
            {"rank": "Jack", "suit": "Spades", "sort_id": 4},
            {"rank": "10", "suit": "Spades", "sort_id": 5},
            {"rank": "2", "suit": "Hearts", "sort_id": 6},
        ],
        "jokers": [{"name": "Green Joker", "key": "j_green_joker"}],
        "consumables": [{"name": "The Empress", "key": "c_empress"}],
        "shop_items": [{"name": "Constellation", "key": "j_constellation"}],
        "shop_boosters": [{"name": "Arcana Pack", "key": "p_arcana_normal_1"}],
        "shop_vouchers": [{"name": "Overstock", "key": "v_overstock_norm"}],
        "pack_cards": [
            {"name": "The Empress", "key": "c_empress"},
            {"name": "The Sun", "key": "c_sun"},
        ],
    }


def _load_hud_lua() -> Any:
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
G = nil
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


def _py_list(lua_tbl: Any) -> list[Any]:
    if lua_tbl is None:
        return []
    return [lua_tbl[i] for i in range(1, len(lua_tbl) + 1)]


def _draw_reset(lua: Any) -> None:
    lua.globals().MOCK_TEXT = lua.table()
    lua.globals().MOCK_RECTS = lua.table()
    lua.globals().MOCK_CIRCLES = lua.table()
    lua.eval("function() love.draw() end")()


def _joined_text(lua: Any) -> str:
    tbl = lua.globals().MOCK_TEXT
    return "\n".join(str(tbl[i]["text"]) for i in range(1, len(tbl) + 1))


class TestPythonHudOverlaySchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = _load_agent_module()
        from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode

        cls.ActionDecision = ActionDecision
        cls.ActionProposal = ActionProposal
        cls.OperationMode = OperationMode

    def test_combat_play_and_discard_top_actions_and_lethal(self) -> None:
        snap = _make_snapshot(chips=120, blind_chips=300)
        decision = self.ActionDecision(
            schema_version="1.0.0",
            mode=self.OperationMode.FSD,
            should_execute=True,
            action=["PlayHand", [0, 1, 2, 3, 4]],
            proposals=[
                self.ActionProposal(["PlayHand", [0, 1, 2, 3, 4]], 1.0, 0.68, "Play"),
                self.ActionProposal(["Discard", [5]], 0.7, 0.24, "Discard"),
                self.ActionProposal(["PlayHand", [0, 1]], 0.4, 0.05, "Play"),
                self.ActionProposal(["Discard", [0, 5]], 0.1, 0.03, "Discard"),
            ],
            expected_score=240.0,
            p_win=0.866,
            source="policy",
        )
        top_actions, selected = self.agent.build_top_actions_and_selected(decision, snap, max_k=3)
        scores = self.agent.compute_hud_score_fields(snap, decision.expected_score)
        self.assertEqual(len(top_actions), 3)
        self.assertEqual(top_actions[0]["rank"], 1)
        self.assertEqual(top_actions[0]["action_type"], "PlayHand")
        self.assertAlmostEqual(top_actions[0]["prob"], 0.68, places=4)
        self.assertEqual(top_actions[0]["source"], "policy")
        self.assertEqual(top_actions[0]["targets"]["hand"], [0, 1, 2, 3, 4])
        self.assertIsNone(top_actions[0]["targets"]["button"])
        self.assertEqual(top_actions[1]["action_type"], "Discard")
        self.assertEqual(top_actions[1]["targets"]["hand"], [5])
        self.assertEqual(top_actions[2]["rank"], 3)
        assert selected is not None
        self.assertEqual(selected["rank"], 1)
        self.assertEqual(selected["action_type"], "PlayHand")
        self.assertEqual(selected["targets"]["hand"], [0, 1, 2, 3, 4])
        self.assertEqual(scores["chips"], 120)
        self.assertEqual(scores["blind_chips"], 300)
        self.assertEqual(scores["est_score"], 240)
        self.assertTrue(scores["is_lethal"])

        non_lethal = self.agent.compute_hud_score_fields(snap, 179.0)
        self.assertFalse(non_lethal["is_lethal"])
        none_est = self.agent.compute_hud_score_fields(snap, None)
        self.assertIsNone(none_est["est_score"])
        self.assertFalse(none_est["is_lethal"])

    def test_shop_targets_and_buttons(self) -> None:
        buy = self.agent.build_action_targets(["BuyCard", 0])
        self.assertEqual(buy["shop_jokers"], [0])
        self.assertIsNone(buy["button"])

        buy_use = self.agent.build_action_targets(["BuyAndUse", 1])
        self.assertEqual(buy_use["shop_jokers"], [1])

        booster = self.agent.build_action_targets(["OpenBooster", 0])
        self.assertEqual(booster["shop_booster"], [0])

        voucher = self.agent.build_action_targets(["RedeemVoucher", 0])
        self.assertEqual(voucher["shop_vouchers"], [0])

        for op, expected in (
            ("Reroll", "reroll"),
            ("NextRound", "next_round"),
            ("SelectBlind", "select_blind"),
            ("SkipBlind", "skip_blind"),
            ("CashOut", "cash_out"),
        ):
            t = self.agent.build_action_targets([op])
            self.assertEqual(t["button"], expected)
            self.assertEqual(t["hand"], [])

    def test_pack_dual_targets_and_joker_consumable(self) -> None:
        pack_t = self.agent.build_action_targets(["PickPackCard", 0, [1, 3]])
        self.assertEqual(pack_t["pack_cards"], [0])
        self.assertEqual(pack_t["hand"], [1, 3])

        sell_j = self.agent.build_action_targets(["SellCard", "jokers", 0])
        self.assertEqual(sell_j["jokers"], [0])
        self.assertEqual(sell_j["consumables"], [])

        sell_c = self.agent.build_action_targets(["SellCard", "consumables", 0])
        self.assertEqual(sell_c["consumables"], [0])
        self.assertEqual(sell_c["jokers"], [])

        use_c = self.agent.build_action_targets(["UseConsumable", 0, [2, 4]])
        self.assertEqual(use_c["consumables"], [0])
        self.assertEqual(use_c["hand"], [2, 4])

    def test_pimc_override_tagging_and_rank_promotion(self) -> None:
        snap = _make_snapshot()
        decision = self.ActionDecision(
            schema_version="1.0.0",
            mode=self.OperationMode.FSD,
            should_execute=True,
            action=["Discard", [5]],
            proposals=[
                self.ActionProposal(["PlayHand", [0, 1]], 0.9, 0.62, "Play"),
                self.ActionProposal(["Discard", [5]], 0.8, 0.31, "Discard"),
                self.ActionProposal(["PlayHand", [2, 3]], 0.2, 0.07, "Play"),
            ],
            p_win=0.72,
            source="policy:overlap_pimc",
        )
        self.assertTrue(
            self.agent.is_pimc_decision_source(
                decision.source, overlap_extra={"override_accepted": True}
            )
        )
        self.assertFalse(
            self.agent.is_pimc_decision_source(
                decision.source, overlap_extra={"override_accepted": False}
            )
        )
        top_actions, selected = self.agent.build_top_actions_and_selected(
            decision, snap, chosen_action=["Discard", [5]], pimc_override=True, max_k=3
        )
        assert selected is not None
        self.assertEqual(selected["source"], "pimc")
        self.assertEqual(selected["action_type"], "Discard")
        self.assertAlmostEqual(selected["prob"], 0.31, places=4)
        self.assertEqual(top_actions[0]["source"], "pimc")
        self.assertEqual(top_actions[0]["rank"], 1)
        self.assertEqual(top_actions[0]["action_type"], "Discard")
        self.assertEqual(top_actions[1]["rank"], 2)
        self.assertEqual(top_actions[1]["source"], "policy")

    def test_sticky_state_and_pre_action_emit_hooks(self) -> None:
        sticky = self.agent.HudStickyDecisionState()
        sample_top = [
            {
                "rank": 1,
                "label": "Play Flush",
                "action_type": "PlayHand",
                "prob": 0.75,
                "source": "policy",
                "targets": self.agent.build_action_targets(["PlayHand", [0, 1, 2, 3, 4]]),
            }
        ]
        sticky.update(
            action_label="Play Flush",
            action_kind="play",
            top_candidates=[{"label": "Play Flush", "prob": 0.75}],
            p_win=0.81,
            top_actions=sample_top,
            selected_action=sample_top[0],
            est_score=420,
            chips=50,
            blind_chips=300,
            is_lethal=True,
        )
        fields = sticky.payload_fields(status="THINKING")
        self.assertEqual(fields["top_actions"][0]["label"], "Play Flush")
        self.assertEqual(fields["selected_action"]["action_type"], "PlayHand")
        self.assertEqual(fields["est_score"], 420)
        self.assertEqual(fields["chips"], 50)
        self.assertEqual(fields["blind_chips"], 300)
        self.assertTrue(fields["is_lethal"])
        sticky.reset()
        reset_fields = sticky.payload_fields(status="WAITING")
        self.assertEqual(reset_fields["top_actions"], [])
        self.assertIsNone(reset_fields["selected_action"])
        self.assertIsNone(reset_fields["est_score"])
        self.assertFalse(reset_fields["is_lethal"])

        # Verify pre-action _emit_hud(..., force=True) exists for BOTH
        # non-executing (HINT/AUTO-PILOT wait) and executing (FSD/confirmed AUTO-PILOT).
        src = AGENT_PY.read_text(encoding="utf-8")
        self.assertIn("_emit_hud(agent_fsm.state.value, force=True)", src)
        self.assertIn("pre_status = (", src)
        self.assertIn("_emit_hud(pre_status, force=True)", src)


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class TestLuaHudOverlayAndTop3(unittest.TestCase):
    def test_lua_syntax_load_zero_errors(self) -> None:
        lua = LuaRuntime(unpack_returned_tuples=True)
        src = HUD_LUA.read_text(encoding="utf-8")
        ok, err = lua.eval("function(s) local fn, e = load(s); return fn ~= nil, e end")(src)
        self.assertTrue(ok, f"Lua syntax error: {err}")

    def test_parse_json_flat_nested_top_actions_and_selected_action(self) -> None:
        lua = _load_hud_lua()
        payload = {
            "status": "RUNNING",
            "phase": "pack_opening",
            "step": 7,
            "p_win": 0.866,
            "est_score": 450,
            "chips": 120,
            "blind_chips": 300,
            "is_lethal": True,
            "action_kind": "pack",
            "action_label": "Pick The Empress",
            "target_area": "pack",
            "target_indices": [0],
            "top_candidates": [{"label": "Pick The Empress", "prob": 0.68}],
            "top_actions": [
                {
                    "rank": 1,
                    "label": "Pick The Empress",
                    "action_type": "PickPackCard",
                    "prob": 0.68,
                    "source": "pimc",
                    "targets": {
                        "hand": [1, 3],
                        "shop_jokers": [],
                        "shop_booster": [],
                        "shop_vouchers": [],
                        "pack_cards": [0],
                        "jokers": [],
                        "consumables": [],
                        "button": None,
                    },
                },
                {
                    "rank": 2,
                    "label": "Pick The Sun",
                    "action_type": "PickPackCard",
                    "prob": 0.24,
                    "source": "policy",
                    "targets": {
                        "hand": [0],
                        "shop_jokers": [],
                        "shop_booster": [],
                        "shop_vouchers": [],
                        "pack_cards": [1],
                        "jokers": [],
                        "consumables": [],
                        "button": None,
                    },
                },
            ],
            "selected_action": {
                "rank": 1,
                "label": "Pick The Empress",
                "action_type": "PickPackCard",
                "prob": 0.68,
                "source": "pimc",
                "targets": {
                    "hand": [1, 3],
                    "shop_jokers": [],
                    "shop_booster": [],
                    "shop_vouchers": [],
                    "pack_cards": [0],
                    "jokers": [],
                    "consumables": [],
                    "button": None,
                },
            },
            "updated_at": WALL_NOW,
        }
        parsed = lua.eval("function(s) return BalatroFSD_HUD._parse_json_flat(s) end")(
            json.dumps(payload)
        )
        self.assertAlmostEqual(float(parsed["p_win"]), 0.866, places=3)
        self.assertEqual(float(parsed["est_score"]), 450.0)
        self.assertEqual(float(parsed["chips"]), 120.0)
        self.assertEqual(float(parsed["blind_chips"]), 300.0)
        self.assertTrue(bool(parsed["is_lethal"]))
        self.assertEqual(len(parsed["top_actions"]), 2)
        self.assertEqual(str(parsed["top_actions"][1]["source"]), "pimc")
        self.assertEqual(_py_list(parsed["top_actions"][1]["targets"]["pack_cards"]), [0])
        self.assertEqual(_py_list(parsed["top_actions"][1]["targets"]["hand"]), [1, 3])
        self.assertEqual(str(parsed["selected_action"]["action_type"]), "PickPackCard")

    def test_full_panel_renders_pwin_est_lethal_and_top3_pimc(self) -> None:
        lua = _load_hud_lua()
        payload = {
            "status": "RUNNING",
            "phase": "selecting_hand",
            "step": 4,
            "p_win": 0.866,
            "est_score": 12400,
            "chips": 200,
            "blind_chips": 12000,
            "is_lethal": True,
            "action_kind": "play",
            "action_label": "Play Flush",
            "top_actions": [
                {
                    "rank": 1,
                    "label": "Play Flush",
                    "action_type": "PlayHand",
                    "prob": 0.68,
                    "source": "pimc",
                    "targets": {"hand": [0, 1, 2, 3, 4]},
                },
                {
                    "rank": 2,
                    "label": "Discard [2,4]",
                    "action_type": "Discard",
                    "prob": 0.24,
                    "source": "policy",
                    "targets": {"hand": [2, 4]},
                },
                {
                    "rank": 3,
                    "label": "Play Pair",
                    "action_type": "PlayHand",
                    "prob": 0.05,
                    "source": "policy",
                    "targets": {"hand": [0, 2]},
                },
            ],
            "selected_action": {
                "rank": 1,
                "label": "Play Flush",
                "action_type": "PlayHand",
                "prob": 0.68,
                "source": "pimc",
                "targets": {"hand": [0, 1, 2, 3, 4]},
            },
            "updated_at": WALL_NOW,
        }
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(payload)
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()")
        _draw_reset(lua)
        text = _joined_text(lua)
        self.assertIn("Win 87%", text)
        self.assertIn("Est 12.4K", text)
        self.assertIn("LETHAL", text)
        self.assertIn("1. Play Flush  68% [PIMC]", text)
        self.assertIn("2. Discard [2,4]  24%", text)
        self.assertIn("3. Play Pair  5%", text)

    def test_dual_pack_hand_highlight_and_nil_safety_and_clear(self) -> None:
        lua = _load_hud_lua()
        lua.execute(
            """
G = {
  TILESIZE = 20,
  TILESCALE = 4,
  ROOM = { T = { x = 0.5, y = 0.25 } },
  STATE = 5,
  STATES = { SMODS_BOOSTER_OPENED = 5, SHOP = 4, SELECTING_HAND = 2 },
  pack_cards = {
    cards = {
      { VT = { x = 2, y = 3, w = 1.5, h = 2.0 }, T = { x = 1, y = 1, w = 1.5, h = 2.0 } },
      { T = { x = 4, y = 3, w = 1.5, h = 2.0 } },
    },
  },
  hand = {
    cards = {
      { VT = { x = 1, y = 6, w = 1.2, h = 1.8 } },
      { VT = { x = 3, y = 6, w = 1.2, h = 1.8 } },
      { VT = nil, T = nil },
    },
  },
  shop_jokers = { cards = { { VT = { x = 2, y = 2, w = 1.4, h = 1.9 } } } },
  shop_booster = { cards = { { VT = { x = 5, y = 2, w = 1.4, h = 1.9 } } } },
  shop_vouchers = { cards = { { VT = { x = 8, y = 2, w = 1.4, h = 1.9 } } } },
  jokers = { cards = { { VT = { x = 2, y = 0.5, w = 1.4, h = 1.9 } } } },
  consumeables = { cards = { { VT = { x = 10, y = 0.5, w = 1.4, h = 1.9 } } } },
}
"""
        )
        # Dual-highlight pack card 0 + hand cards 0 and 2
        # (index 2 has nil VT/T -> safely skipped) + OOB 99
        payload = {
            "status": "RUNNING",
            "phase": "pack_opening",
            "step": 10,
            "p_win": 0.55,
            "action_kind": "pack",
            "action_label": "Pick The Empress",
            "selected_action": {
                "rank": 1,
                "label": "Pick The Empress",
                "action_type": "PickPackCard",
                "prob": 0.68,
                "source": "policy",
                "targets": {"pack_cards": [0, 99], "hand": [0, 2, -1]},
            },
            "updated_at": WALL_NOW,
        }
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(payload)
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()")
        _draw_reset(lua)
        hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
        self.assertEqual(len(hl), 2)
        areas = sorted(str(hl[i]["area"]) for i in range(1, len(hl) + 1))
        self.assertEqual(areas, ["hand", "pack_cards"])
        # Pack card uses VT (2 + 0.5)*80 = 200, NOT T (1 + 0.5)*80 = 120
        pack_item = next(hl[i] for i in range(1, len(hl) + 1) if hl[i]["area"] == "pack_cards")
        self.assertAlmostEqual(float(pack_item["x"]), 200.0, places=2)
        self.assertAlmostEqual(float(pack_item["y"]), 260.0, places=2)
        hand_item = next(hl[i] for i in range(1, len(hl) + 1) if hl[i]["area"] == "hand")
        self.assertEqual(str(hand_item["badge"]), "TARGET")

        # Verify pure read-only: card VT unchanged
        self.assertAlmostEqual(float(lua.eval("G.pack_cards.cards[1].VT.x")), 2.0)

        # Mini mode still draws card highlights
        lua.execute("BalatroFSD_HUD.ui.compact = true")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 2)
        lua.execute("BalatroFSD_HUD.ui.compact = false")

        # PAUSED preserves last highlight while G.STATE matches hud_state.phase
        lua.execute("BalatroFSD_HUD.control.paused = true")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 2)
        # Non-input / animation state clears highlights even while PAUSED
        lua.execute("G.STATE = G.STATES.HAND_PLAYED")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("G.STATE = G.STATES.TAROT_PACK; BalatroFSD_HUD.control.paused = false")

        # Phase mismatch clears highlights
        lua.execute("G.STATE = G.STATES.SHOP")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Missing G.hand does not crash for PlayHand
        lua.execute("G.hand = nil; G.STATE = G.STATES.SELECTING_HAND")
        play_payload = {
            "status": "RUNNING",
            "phase": "selecting_hand",
            "step": 11,
            "selected_action": {
                "rank": 1,
                "label": "Play Flush",
                "action_type": "PlayHand",
                "prob": 0.9,
                "source": "policy",
                "targets": {"hand": [0, 1]},
            },
            "updated_at": WALL_NOW,
        }
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(play_payload)
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Shop button + voucher + booster + consumeables highlight
        shop_payload = {
            "status": "RUNNING",
            "phase": "shop",
            "step": 12,
            "selected_action": {
                "rank": 1,
                "label": "Reroll Shop",
                "action_type": "Reroll",
                "prob": 0.64,
                "source": "pimc",
                "targets": {
                    "shop_jokers": [0],
                    "shop_booster": [0],
                    "shop_vouchers": [0],
                    "consumables": [0],
                    "button": "reroll",
                },
            },
            "updated_at": WALL_NOW,
        }
        lua.execute("G.STATE = G.STATES.SHOP")
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(shop_payload)
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._poll_state_file()")
        _draw_reset(lua)
        self.assertIn("REROLL  64% [PIMC]", _joined_text(lua))
        areas = sorted(
            str(lua.globals().BalatroFSD_HUD._active_overlay_highlights[i]["area"])
            for i in range(1, len(lua.globals().BalatroFSD_HUD._active_overlay_highlights) + 1)
        )
        self.assertEqual(
            areas, ["button", "consumeables", "shop_booster", "shop_jokers", "shop_vouchers"]
        )

    def test_play_anim_blind_beaten_and_stale_hand_index_suppress_highlight(self) -> None:
        lua = _load_hud_lua()
        lua.execute(
            """
local function mk(n)
  local cards = {}
  for i = 1, n do
    cards[i] = {
      VT = { x = 0.5 + i * 1.1, y = 5.5, w = 1.0, h = 1.6 },
      T = { x = 0.5 + i * 1.1, y = 5.5, w = 1.0, h = 1.6 },
    }
  end
  return cards
end
G = {
  TILESIZE = 20,
  TILESCALE = 4,
  ROOM = { T = { x = 0.5, y = 0.25 } },
  STATE = 1,
  STATES = {
    SELECTING_HAND = 1,
    HAND_PLAYED = 2,
    DRAW_TO_HAND = 3,
    SHOP = 5,
  },
  STATE_COMPLETE = true,
  CONTROLLER = { locked = false },
  SETTINGS = { paused = false },
  GAME = { chips = 100, blind = { chips = 3200 } },
  play = { cards = {} },
  hand = { cards = mk(8) },
}
"""
        )
        payload = {
            "status": "RUNNING",
            "phase": "selecting_hand",
            "step": 100,
            "p_win": 0.55,
            "action_kind": "play",
            "action_label": "Play 3 Cards",
            "selected_action": {
                "rank": 1,
                "label": "Play 3 Cards",
                "action_type": "PlayHand",
                "prob": 0.55,
                "source": "policy",
                "targets": {"hand": [0, 3, 4]},
            },
            "updated_at": WALL_NOW,
        }
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(payload)
        lua.execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._state_file_sig = nil; BalatroFSD_HUD._poll_state_file()"  # noqa: E501
        )
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 3)

        # Normal wait with PAUSED=true keeps last highlight ON
        lua.execute("BalatroFSD_HUD.control.paused = true")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 3)

        # Play animation active (#G.play.cards == 3) -> OFF (PAUSED=true and false)
        lua.execute("G.play.cards = { {}, {}, {} }")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("BalatroFSD_HUD.control.paused = false")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # chips >= blind.chips (5120 >= 3200) with empty G.play -> OFF (both numeric & BigNumber)
        lua.execute("G.play.cards = {}; G.GAME = { chips = 5120, blind = { chips = 3200 } }")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        lua.execute(
            """
_G.to_number = function(v)
  if type(v) == "table" and v.n ~= nil then return v.n end
  return tonumber(v)
end
G.GAME = { chips = { n = 5120 }, blind = { chips = { n = 3200 } } }
"""
        )
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("_G.to_number = nil; G.GAME = { chips = 100, blind = { chips = 3200 } }")

        # STATE_COMPLETE == false -> OFF
        lua.execute("G.STATE_COMPLETE = false")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("G.STATE_COMPLETE = true")

        # CONTROLLER.locked == true (paused=false -> OFF; SETTINGS.paused=true -> ON)
        lua.execute("G.CONTROLLER.locked = true; G.SETTINGS.paused = false")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("G.SETTINGS.paused = true")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 3)
        lua.execute("G.CONTROLLER.locked = false; G.SETTINGS.paused = false")

        # Stale hand count mismatch (latched=8, hand shrunk to 5) -> NO remapping, 0 highlights
        lua.execute("local s = {}; for i = 1, 5 do s[i] = G.hand.cards[i] end; G.hand.cards = s")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # THINKING with shrunk hand or active play cards -> 0 highlights
        thinking = {**payload, "status": "THINKING"}
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(thinking)
        lua.execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._state_file_sig = nil; BalatroFSD_HUD._poll_state_file()"  # noqa: E501
        )
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)
        lua.execute("G.play.cards = { {}, {}, {} }")
        _draw_reset(lua)
        self.assertEqual(len(lua.globals().BalatroFSD_HUD._active_overlay_highlights), 0)

        # Restore valid 5-card state with matching explicit hand_count -> ON
        # and out-of-bounds index 7 is strictly excluded (no remapping/crash)
        fresh5 = {
            **payload,
            "step": 101,
            "hand_count": 5,
            "selected_action": {
                "rank": 1,
                "label": "Play 2 Cards",
                "action_type": "PlayHand",
                "prob": 0.61,
                "source": "policy",
                "targets": {"hand": [0, 4, 7]},
            },
        }
        lua.execute("G.play.cards = {}")
        lua.globals().MOCK_FILES["M:/hud/fsd_hud_state.json"] = json.dumps(fresh5)
        lua.execute(
            "BalatroFSD_HUD._last_poll_t = -1; BalatroFSD_HUD._state_file_sig = nil; BalatroFSD_HUD._poll_state_file()"  # noqa: E501
        )
        _draw_reset(lua)
        hl = lua.globals().BalatroFSD_HUD._active_overlay_highlights
        self.assertEqual([int(hl[i]["index0"]) for i in range(1, len(hl) + 1)], [0, 4])


if __name__ == "__main__":
    unittest.main()
