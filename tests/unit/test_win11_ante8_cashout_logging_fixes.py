"""Regression tests for Win11 Ante-8/cash-out/logging fixes (CPU-only)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import time
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    JOKER_ARITHMETIC_CATEGORY_NEUTRAL,
    JOKER_ARITHMETIC_CATEGORY_XMULT,
    ActionTranslator,
    IllegalActionError,
    StateTranslator,
    evaluate_joker_arithmetic,
    terminal_outcome_for_gamestate,
)
from balatro_fsd.bridge.live_log_rotator import (
    LiveLogRotator,
    normalize_result,
)
from balatro_fsd.bridge.live_state_source import exporter_view_to_gamestate
from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _bcard,
    _blinds,
    _hand_cards_from_fixture,
)
from tests.unit.test_lua_companion_exporter import (
    _configure,
    _load_exporter,
    _load_player_view_fixture,
    _lua_table,
    _make_g,
    _mock_card,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None
REPO = Path(__file__).resolve().parents[2]


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class _FakePolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any
    ) -> ActionDecision:
        phase = snapshot.get("phase")
        action: list[Any] | None = None
        if phase == "blind_select" and mask.get("can_select_blind"):
            action = ["SelectBlind"]
        elif phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0]]
        elif phase == "shop" and mask.get("can_next_round"):
            action = ["NextRound"]
        elif phase == "round_eval" and mask.get("can_cash_out"):
            action = ["CashOut"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.42,
            expected_score=1234.5,
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _lua_calls(lua: Any) -> list[list[Any]]:
    out: list[list[Any]] = []
    table = lua.globals().MOCK_CALLS
    if table is None:
        return out
    for index in range(1, len(table) + 1):
        row = table[index]
        out.append([row[i] for i in range(1, len(row) + 1)])
    return out


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class ExporterRoundEvalTrueWinAndDiagTest(unittest.TestCase):
    def test_round_eval_ready_requires_phase_round_eval_settled_queue_and_button(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g("round_eval", deck=[])
        g["round_eval"] = {}
        g["E_MANAGER"] = {"queues": {"base": {}}}
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        self.assertFalse(view["round_eval_ready"])

        lua.execute(
            """
            G.E_MANAGER.queues.base = { { complete = false } }
            G.I = { UIBOX = {
              {
                get_UIE_by_ID = function(self, id)
                  if id == "cash_out_button" then return {} end
                  return nil
                end,
              }
            } }
            """
        )
        self.assertFalse(json.loads(exporter.export_json())["round_eval_ready"])

        lua.execute("G.E_MANAGER.queues.base = { { complete = false } }")
        self.assertFalse(json.loads(exporter.export_json())["round_eval_ready"])

        lua.execute("G.E_MANAGER.queues.base = {}")
        self.assertTrue(json.loads(exporter.export_json())["round_eval_ready"])

        # Nil-safe when G fields are missing.
        g2 = _make_g("round_eval", deck=[])
        lua.globals().G = _lua_table(lua, g2)
        view2 = json.loads(exporter.export_json())
        self.assertFalse(view2["round_eval_ready"])
        # No G mutation by readiness probe.
        self.assertIsNone(lua.globals().G.round_eval)
        self.assertIsNone(lua.eval("G.E_MANAGER"))

    def test_ante8_boss_loss_true_win_normalization_and_genuine_latch(self) -> None:
        lua, exporter = _load_exporter()
        # Direct Ante-8 game_over with raw won=true (boss loss) is not a win.
        g_loss = _make_g(
            "game_over", game_overrides={"won": True, "chips": 36833}, deck=[]
        )
        g_loss["GAME"]["round_resets"]["ante"] = 8
        g_loss["GAME"]["current_round"]["hands_left"] = 0
        lua.globals().G = _lua_table(lua, g_loss)
        view = json.loads(exporter.export_json())
        self.assertFalse(view["run"]["won"])
        self.assertFalse(view["win_verified"])

        # Genuine Ante-8 clear observed before game_over latches the win.
        exporter.reset()
        g = _make_g("shop", game_overrides={"won": True}, deck=[])
        g["GAME"]["round_resets"]["ante"] = 8
        lua.globals().G = _lua_table(lua, g)
        view_active = json.loads(exporter.export_json())
        self.assertTrue(view_active["run"]["won"])
        self.assertTrue(view_active["win_verified"])
        lua.execute("G.STATE = G.STATES.GAME_OVER")
        view_after = json.loads(exporter.export_json())
        self.assertTrue(view_after["run"]["won"])
        self.assertTrue(view_after["win_verified"])
        lua.execute("G.GAME.won = false")
        view_raw_false = json.loads(exporter.export_json())
        self.assertFalse(view_raw_false["run"]["won"])
        self.assertFalse(view_raw_false["win_verified"])

        # Endless ante>=9 is genuine even without a prior observation.
        exporter.reset()
        g_endless = _make_g("game_over", game_overrides={"won": True}, deck=[])
        g_endless["GAME"]["round_resets"]["ante"] = 9
        lua.globals().G = _lua_table(lua, g_endless)
        view_endless = json.loads(exporter.export_json())
        self.assertTrue(view_endless["run"]["won"])
        self.assertTrue(view_endless["win_verified"])

    def test_diag_tick_cadence_fields_rotation_and_pcall_safety(self) -> None:
        lua, exporter = _load_exporter()
        self.assertEqual(int(exporter.DIAG_LOG_MAX_BYTES), 512 * 1024)
        self.assertEqual(int(exporter.DIAG_LOG_MAX_FILES), 2)
        self.assertEqual(float(exporter.DIAG_HEARTBEAT_S), 10.0)
        tmp = Path(tempfile.mkdtemp(prefix="fsd_diag_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        diag = tmp / "fsd_exporter_diag.log"
        _configure(
            lua,
            exporter,
            {
                "fallback_path": str(tmp / "pv.json"),
                "diag_log_path": str(diag),
                "min_push_interval_s": 0.0,
            },
        )
        g = _make_g("shop", game_overrides={"round": 7}, deck=[])
        g["GAME"]["round_resets"]["ante"] = 3
        lua.globals().G = _lua_table(lua, g)
        self.assertTrue(exporter.diag_tick(None, 100.0))
        self.assertFalse(exporter.diag_tick(None, 100.1))
        for step in range(20):
            self.assertFalse(exporter.diag_tick(None, 100.2 + step * 0.01))
        lines1 = _read_jsonl(diag)
        self.assertEqual(len(lines1), 1)
        rec = lines1[0]
        self.assertEqual(
            set(rec),
            {
                "timestamp",
                "phase",
                "ante",
                "round",
                "fps",
                "lua_kb",
                "round_eval_ready",
            },
        )
        self.assertEqual(rec["phase"], "shop")
        self.assertEqual(int(rec["ante"]), 3)
        self.assertEqual(int(rec["round"]), 7)
        self.assertFalse(rec["round_eval_ready"])
        # Phase transition writes immediately; heartbeat at +10s writes once.
        lua.execute("G.STATE = G.STATES.SELECTING_HAND")
        self.assertTrue(exporter.diag_tick(None, 150.0))
        self.assertFalse(exporter.diag_tick(None, 151.0))
        self.assertTrue(exporter.diag_tick(None, 160.0))
        self.assertEqual(len(_read_jsonl(diag)), 3)

        # Cap/rotation with pcall-safe Windows swap semantics.
        exporter.reset()
        exporter.DIAG_LOG_MAX_BYTES = 700
        _configure(lua, exporter, {"diag_log_path": str(diag)})
        lua.globals().G = _lua_table(lua, g)
        for i in range(40):
            exporter.write_diag_record(None, "shop", float(i))
        files = sorted(tmp.glob("fsd_exporter_diag.log*"))
        self.assertLessEqual(len(files), 2)
        self.assertTrue(diag.exists())
        self.assertTrue((tmp / "fsd_exporter_diag.log.1").exists())
        self.assertLessEqual(diag.stat().st_size, 700)
        self.assertLessEqual((tmp / "fsd_exporter_diag.log.1").stat().st_size, 700)
        self.assertFalse((tmp / "fsd_exporter_diag.log.2").exists())

        # Write failure is warning-only and never raises.
        lua.execute("REAL_IO = io; io = { open = function() return nil, 'locked' end }")
        self.assertFalse(exporter.diag_tick(None, 500.0))
        self.assertGreaterEqual(int(exporter.stats.diag_errors or 0), 1)
        self.assertIn("locked", str(exporter.diag_last_error))
        lua.execute("io = REAL_IO")

    def test_love_update_hook_runs_diag_even_when_main_tick_errors(self) -> None:
        lua, exporter = _load_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_hook_diag_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        diag = tmp / "fsd_exporter_diag.log"
        _configure(lua, exporter, {"diag_log_path": str(diag)})
        lua.execute(
            """
            LOVE_CALLS = 0
            love = {
              update = function(dt) LOVE_CALLS = LOVE_CALLS + 1 end,
              timer = { getTime = function() return 5.0 end, getFPS = function() return 60 end },
            }
            """
        )
        self.assertTrue(exporter.install_hooks())
        lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
        lua.execute(
            """
            BalatroFSD_Exporter.tick = function() error("main tick boom") end
            love.update(0.016)
            """
        )
        self.assertEqual(int(lua.globals().LOVE_CALLS), 1)
        self.assertTrue(diag.exists())
        rec = _read_jsonl(diag)[0]
        self.assertEqual(rec["phase"], "shop")
        self.assertEqual(int(rec["fps"]), 60)


class AdapterCashOutWinAndAcrobatTest(unittest.TestCase):
    def _round_eval_view(self) -> dict[str, Any]:
        view = _load_player_view_fixture()
        view["phase"] = "round_eval"
        view["shop"] = None
        view["current_round"]["cash_out"] = 12
        return view

    def test_player_view_can_cash_out_requires_readiness_when_present(self) -> None:
        adapter = PlayerViewAdapter()
        translator = ActionTranslator()
        for ready, expected in ((False, False), (True, True)):
            view = self._round_eval_view()
            view["round_eval_ready"] = ready
            snapshot, mask = adapter.translate(view)
            self.assertEqual(mask["can_cash_out"], expected)
            if expected:
                cmds = translator.translate(
                    ["CashOut"], snapshot=snapshot, mask=mask
                )
                self.assertEqual(cmds[0].method, "cash_out")
            else:
                with self.assertRaises(IllegalActionError):
                    translator.translate(["CashOut"], snapshot=snapshot, mask=mask)
        # Missing side-channel preserves phase-only compatibility for old views.
        view_missing = self._round_eval_view()
        _snap, mask_missing = adapter.translate(view_missing)
        self.assertTrue(mask_missing["can_cash_out"])

    def test_player_view_true_win_normalization(self) -> None:
        adapter = PlayerViewAdapter()
        view = _load_player_view_fixture()
        view["phase"] = "game_over"
        view["shop"] = None
        view["run"]["won"] = True
        view["game"]["chips"] = 36833
        view["blind"] = None
        snap, _mask = adapter.translate(view)
        self.assertFalse(snap["won"])
        view["win_verified"] = True
        snap2, _mask2 = adapter.translate(view)
        self.assertTrue(snap2["won"])

    def test_exporter_view_to_gamestate_ante8_loss_vs_verified_win(self) -> None:
        loss_view = _load_player_view_fixture()
        loss_view["phase"] = "game_over"
        loss_view["run"]["won"] = True
        loss_view["game"]["ante"] = 8
        loss_view["game"]["chips"] = 36833
        loss_view["current_round"]["hands_left"] = 0
        loss_snap, _ = PlayerViewAdapter().translate(loss_view)
        gs_loss = exporter_view_to_gamestate(loss_view, loss_snap)
        self.assertEqual(gs_loss["state"], "GAME_OVER")
        self.assertEqual(gs_loss["phase"], "game_over")
        self.assertFalse(gs_loss["won"])

        win_view = copy.deepcopy(loss_view)
        win_view["win_verified"] = True
        win_snap, _ = PlayerViewAdapter().translate(win_view)
        gs_win = exporter_view_to_gamestate(win_view, win_snap)
        self.assertEqual(gs_win["state"], "GAME_WON")
        self.assertTrue(gs_win["won"])

    def test_terminal_outcome_never_trusts_raw_won_on_game_over(self) -> None:
        self.assertEqual(
            terminal_outcome_for_gamestate(
                {"state": "GAME_OVER"}, {"won": True, "ante": 8}
            ),
            "loss",
        )
        self.assertEqual(
            terminal_outcome_for_gamestate(
                {"state": "GAME_OVER"}, {"won": True}, verified_win=True
            ),
            "win",
        )
        self.assertEqual(
            terminal_outcome_for_gamestate({"state": "GAME_WON"}, {"won": True}),
            "win",
        )

    def _balatrobot_snapshot(self, *, key: str, phase: str, hands_left: int):
        gs = _base_gamestate(
            state=phase,
            hand=_hand_cards_from_fixture() if phase == "SELECTING_HAND" else [],
            round_info={
                "hands_left": hands_left,
                "discards_left": 4,
                "hands_played": 0,
                "discards_used": 0,
                "reroll_cost": 5,
                "chips": 0,
            },
            jokers=[
                _bcard(
                    key,
                    sort_id=1,
                    set_name="JOKER",
                    label="Acrobat" if key == "j_acrobat" else "Joker",
                    cost={"sell": 5, "buy": 10},
                )
            ],
        )
        snapshot, _mask = StateTranslator().translate(gs)
        return snapshot

    def test_balatrobot_acrobat_conditional_public_arithmetic(self) -> None:
        active_snap = self._balatrobot_snapshot(
            key="j_acrobat", phase="SELECTING_HAND", hands_left=1
        )
        joker = active_snap["jokers"][0]
        self.assertEqual(joker["x_mult_val"], 3.0)
        ev = evaluate_joker_arithmetic(joker, active_snap)
        self.assertEqual(ev["category"], JOKER_ARITHMETIC_CATEGORY_XMULT)
        self.assertEqual(ev["x_mult"], 3.0)

        inactive_snap = self._balatrobot_snapshot(
            key="j_acrobat", phase="SELECTING_HAND", hands_left=2
        )
        joker2 = inactive_snap["jokers"][0]
        self.assertEqual(joker2["x_mult_val"], 1.0)
        ev2 = evaluate_joker_arithmetic(joker2, inactive_snap)
        self.assertEqual(ev2["category"], JOKER_ARITHMETIC_CATEGORY_NEUTRAL)
        self.assertEqual(ev2["x_mult"], 1.0)

        shop_snap = self._balatrobot_snapshot(
            key="j_acrobat", phase="SHOP", hands_left=0
        )
        self.assertEqual(shop_snap["jokers"][0]["x_mult_val"], 1.0)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_player_view_acrobat_conditional_stats(self) -> None:
        adapter = PlayerViewAdapter()
        for phase, hands_left, expected in (
            ("selecting_hand", 1, 3.0),
            ("selecting_hand", 2, 1.0),
            ("shop", 1, 1.0),
        ):
            g = _make_g(
                phase,
                current_round={"hands_left": hands_left},
                jokers=[
                    _mock_card(
                        "j_acrobat",
                        sort_id=1,
                        set_name="Joker",
                        ability={"extra": 3.0},
                    )
                ],
                hand=[_mock_card("c_base", sort_id=2, suit="Hearts", rank="Ace")],
                deck=[],
            )
            lua = LuaRuntime(unpack_returned_tuples=True)
            src = (
                REPO
                / "mods"
                / "BalatroFSD_Exporter"
                / "BalatroFSD_Exporter.lua"
            ).read_text(encoding="utf-8")
            fn = lua.eval(
                "function(src, g) local f = assert(load(src, 'x')); local m = f(); "
                "return m.export_json(g) end"
            )
            view = json.loads(fn(src, _lua_table(lua, g)))
            snap, _mask = adapter.translate(view)
            self.assertEqual(
                snap["jokers"][0]["x_mult_val"], expected, (phase, hands_left)
            )

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_ante_and_stake_mapping_is_consistent_one_based(self) -> None:
        lua = LuaRuntime(unpack_returned_tuples=True)
        src = (
            REPO
            / "mods"
            / "BalatroFSD_Exporter"
            / "BalatroFSD_Exporter.lua"
        ).read_text(encoding="utf-8")
        fn = lua.eval(
            "function(src, g) local f = assert(load(src, 'x')); local m = f(); "
            "return m.export_json(g) end"
        )
        g = _make_g(
            "shop",
            game_overrides={"stake": 8},
            deck=[],
        )
        g["GAME"]["round_resets"]["ante"] = 8
        view = json.loads(fn(src, _lua_table(lua, g)))
        self.assertEqual(int(view["game"]["ante"]), 8)
        self.assertEqual(int(view["run"]["stake"]), 8)
        snap, _mask = PlayerViewAdapter().translate(view)
        self.assertEqual(int(snap["ante"]), 8)
        self.assertEqual(int(snap["stake"]), 8)

        gs = _base_gamestate(
            state="SHOP",
            ante_num=8,
            stake="GOLD",
            round_num=12,
            blinds=_blinds(small_status="DEFEATED"),
        )
        snap2, _mask2 = StateTranslator().translate(gs)
        self.assertEqual(int(snap2["ante"]), 8)
        self.assertEqual(int(snap2["stake"]), 8)

    def test_arithmetic_reorder_puts_active_acrobat_behind_mult_and_native_precedence(self) -> None:
        cli = _load_cli_module()
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            round_info={
                "hands_left": 1,
                "discards_left": 4,
                "hands_played": 0,
                "discards_used": 0,
                "reroll_cost": 5,
                "chips": 0,
            },
            jokers=[
                _bcard(
                    "j_acrobat",
                    sort_id=1,
                    set_name="JOKER",
                    label="Acrobat",
                    cost={"sell": 5, "buy": 10},
                ),
                _bcard(
                    "j_joker",
                    sort_id=2,
                    set_name="JOKER",
                    label="Joker",
                    cost={"sell": 5, "buy": 10},
                ),
            ],
        )
        snap, _ = StateTranslator().translate(gs)
        plan = cli.compute_arithmetic_joker_reorder(snap)
        self.assertEqual(plan["target_order"], [1, 0])
        self.assertEqual(plan["joker_categories"], ["xmult", "mult"])

        # Inactive acrobat is neutral and does not force an xMult move.
        gs2 = copy.deepcopy(gs)
        gs2["round"]["hands_left"] = 2
        snap2, _ = StateTranslator().translate(gs2)
        plan2 = cli.compute_arithmetic_joker_reorder(snap2)
        self.assertEqual(plan2["joker_categories"], ["neutral", "mult"])
        self.assertEqual(plan2["target_order"], [1, 0])

        # Native improved score plan must never be replaced by a different
        # arithmetic tie-break order.
        native = {
            "available": True,
            "should_rearrange": True,
            "improved": True,
            "before_score": 100.0,
            "after_score": 200.0,
            "target_order": [2, 0, 1],
            "planner": "native",
        }
        arithmetic = {
            "available": True,
            "should_rearrange": True,
            "score_improved": False,
            "tie_break": True,
            "before_score": 100.0,
            "after_score": 100.0,
            "target_order": [0, 1, 2],
            "planner": "public_arithmetic",
        }
        chosen = cli.choose_joker_reorder_plan(native, arithmetic)
        self.assertEqual(chosen["planner"], "native")
        self.assertEqual(chosen["target_order"], [2, 0, 1])
        # Same target order is safe and keeps public-arithmetic telemetry.
        same_arith = dict(arithmetic, target_order=[2, 0, 1])
        chosen_same = cli.choose_joker_reorder_plan(native, same_arith)
        self.assertEqual(chosen_same["planner"], "public_arithmetic")


class _AgentHarness(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        *,
        extra_args: list[str] | None = None,
        max_steps: int = 2,
        patch_cli: Any = None,
        policy_cls: Any = None,
        patch_monotonic: Any = None,
        auto_log: bool = False,
        patch_sleep: bool = True,
    ) -> tuple[int, str, list[dict[str, Any]]]:
        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = policy_cls or _FakePolicy  # type: ignore[attr-defined]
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
        if patch_sleep:
            stack.enter_context(
                mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None)
            )
        if patch_monotonic is not None:
            stack.enter_context(
                mock.patch.object(cli.time, "monotonic", side_effect=patch_monotonic)
            )
        if patch_cli is not None:
            patch_cli(stack, cli)
        argv = [
            "--checkpoint",
            "/local/private/path/ckpt.pt",
            "--url",
            server.url,
            "--device",
            "cpu",
            "--mode",
            "auto",
            "--delay-ms",
            "0",
            "--timeout-s",
            "2.0",
            "--max-steps",
            str(max_steps),
        ]
        if extra_args:
            argv.extend(extra_args)
        if (
            not auto_log
            and "--log-jsonl" not in argv
            and "--no-auto-log-rotate" not in argv
        ):
            argv.append("--no-auto-log-rotate")
        try:
            code = cli.run_agent(argv)
            requests = [dict(r) for r in server.requests]
        finally:
            stack.close()
            server.close()
        return code, stdout.getvalue() + stderr.getvalue(), requests


def _make_handler(states: list[dict[str, Any]], events: dict[str, int] | None = None):
    counter = {"gamestate": 0}
    ev = events if events is not None else {}

    def handler(method: str, params: dict[str, Any]) -> Any:
        if method == "health":
            return {"status": "ok"}
        if method == "gamestate":
            idx = min(counter["gamestate"], len(states) - 1)
            counter["gamestate"] += 1
            return copy.deepcopy(states[idx])
        if method == "play":
            ev["play"] = ev.get("play", 0) + 1
            return {"ok": True}
        if method == "cash_out":
            ev["cash_out"] = ev.get("cash_out", 0) + 1
            return {"ok": True}
        if method == "select":
            ev["select"] = ev.get("select", 0) + 1
            return {"ok": True}
        if method == "next_round":
            ev["next_round"] = ev.get("next_round", 0) + 1
            return {"ok": True}
        if method == "rearrange":
            ev["rearrange"] = ev.get("rearrange", 0) + 1
            return {"ok": True}
        return {"ok": True}

    return handler, ev


class AgentCashOutGuardTest(_AgentHarness):
    def _round_eval_state(self, *, ante: int = 1, round_num: int = 1) -> dict[str, Any]:
        return _base_gamestate(
            state="ROUND_EVAL",
            hand=[],
            ante_num=ante,
            round_num=round_num,
            blinds=_blinds(small_status="CURRENT"),
        )

    def test_early_cash_out_blocked_until_settle_elapsed(self) -> None:
        state = self._round_eval_state()
        early_handler, _early_ev = _make_handler([state])
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "explicit.jsonl"
            code, combined, requests = self._run_agent(
                early_handler,
                max_steps=1,
                extra_args=["--log-jsonl", str(log_path)],
            )
            self.assertEqual(code, 0, combined)
            self.assertNotIn("cash_out", [r["method"] for r in requests])
            self.assertIn("round_eval_settle_wait", combined + log_path.read_text())

        # Real wall-clock settle: repeated ROUND_EVAL polls wait >=0.8s then
        # send CashOut exactly once.
        self.assertAlmostEqual(
            float(_load_cli_module().ROUND_EVAL_CASH_OUT_SETTLE_S), 0.8
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "settle.jsonl"
            settle_handler, settle_ev = _make_handler([state])
            code, combined, requests = self._run_agent(
                settle_handler,
                max_steps=8,
                extra_args=["--log-jsonl", str(log_path)],
                patch_sleep=False,
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(settle_ev.get("cash_out"), 1)
            methods = [r["method"] for r in requests]
            self.assertEqual(methods.count("cash_out"), 1)
            records = _read_jsonl(log_path)
            waits = [r for r in records if r.get("wait") == "round_eval_settle_wait"]
            self.assertGreaterEqual(len(waits), 1, records)
            for key in (
                "infer_ms",
                "gamestate_rpc_ms",
                "action_rpc_ms",
                "step_total_ms",
            ):
                self.assertIn(key, waits[0])

    def test_play_timeout_without_meta_fails_closed_no_reconcile_promotion(self) -> None:
        hand_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        eval_gs = self._round_eval_state()
        calls = {"gamestate": 0, "play_attempts": 0, "cash_out": 0}
        failed = {"once": False}

        def handler(method: str, params: dict[str, Any]) -> Any:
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

        def patch_call(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(self_: Any, method: str, params: Any = None, **kwargs: Any) -> Any:
                if method == "play":
                    calls["play_attempts"] += 1
                if method == "play" and not failed["once"]:
                    failed["once"] = True
                    raise mod.BalatroBotTransportError(
                        "timeout calling balatrobot method 'play'"
                    )
                return real_call(self_, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "play_timeout.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=2,
                extra_args=["--log-jsonl", str(log_path)],
                patch_cli=patch_call,
            )
            self.assertEqual(code, 1, combined)
            self.assertNotIn("auto-recovered", combined)
            self.assertIn("action transport failed", combined)
            self.assertIn("action transport recovery failed", combined)
            self.assertEqual(calls["play_attempts"], 1)
            # Metadata-less RPC phase change cannot prove settled completion;
            # never overlap a next mutating CashOut/PlayHand RPC.
            self.assertEqual(calls["cash_out"], 0)
            records = _read_jsonl(log_path)
            self.assertFalse(
                any(r.get("action_transition_reconciled") for r in records),
                records,
            )

    def test_same_ante_round_duplicate_blocked_after_timeout_and_new_round_allowed(self) -> None:
        cli = _load_cli_module()
        # Step sequence: round_eval -> timeout recovery sees slightly advanced
        # state (still ROUND_EVAL same ante/round) -> next poll blocked by latch.
        round_eval_a = self._round_eval_state(ante=3, round_num=5)
        round_eval_b = copy.deepcopy(round_eval_a)
        round_eval_b["money"] = 99
        round_eval_c = copy.deepcopy(round_eval_a)
        round_eval_c["money"] = 100
        # Fresh run/round after shop phase leaves round_eval and clears latch.
        shop_state = _base_gamestate(state="SHOP", ante_num=3, round_num=5)
        next_round_eval = self._round_eval_state(ante=3, round_num=6)
        states = [
            round_eval_a,  # step 1 fetch
            round_eval_b,  # recovery fetch
            round_eval_c,  # step 2 fetch (same key blocked)
            shop_state,  # step 3 fetch (leaves round_eval)
            next_round_eval,  # step 4 fetch (new round allowed)
        ]
        state_idx = {"i": 0}
        cash_calls = {"n": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                i = min(state_idx["i"], len(states) - 1)
                state_idx["i"] += 1
                return copy.deepcopy(states[i])
            if method == "cash_out":
                cash_calls["n"] += 1
                if cash_calls["n"] == 1:
                    raise cli.BalatroBotTransportError(
                        "timeout calling balatrobot method 'cash_out'"
                    )
                return {"ok": True}
            if method == "next_round":
                return {"ok": True}
            return {"ok": True}

        with (
            mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0),
            tempfile.TemporaryDirectory() as tmp,
        ):
            log_path = Path(tmp) / "dup.jsonl"
            code, combined, requests = self._run_agent(
                handler,
                max_steps=5,
                extra_args=["--log-jsonl", str(log_path)],
            )
            self.assertEqual(code, 0, combined)
            cash_attempts = [r for r in requests if r["method"] == "cash_out"]
            # First timeout (possibly sent) + new-round cashout; duplicate
            # same-(ante,round) poll after recovery must not resend.
            self.assertEqual(len(cash_attempts), 2, requests)
            records = _read_jsonl(log_path)
            self.assertTrue(
                any(r.get("wait") == "cash_out_already_sent" for r in records),
                records,
            )

    def test_exporter_round_eval_ready_false_blocks_cash_out(self) -> None:
        view = _load_player_view_fixture()
        view["phase"] = "round_eval"
        view["shop"] = None
        view["current_round"]["cash_out"] = 12
        view["round_eval_ready"] = False
        port = _free_local_port()
        client_calls: list[str] = []

        class _FakeClient:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> None:
                client_calls.append("health")

            def call(self, method: str, params: Any = None, **_kw: Any) -> Any:
                client_calls.append(method)
                return {"ok": True}

        cli = _load_cli_module()
        sender_state = {"runs": 0}

        def sender() -> None:
            payload = (json.dumps(view) + "\n").encode("utf-8")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and sender_state["runs"] < 1:
                try:
                    sock = __import__("socket").create_connection(
                        ("127.0.0.1", port), timeout=0.2
                    )
                except OSError:
                    time.sleep(0.01)
                    continue
                try:
                    sock.sendall(payload)
                    sender_state["runs"] += 1
                    time.sleep(0.05)
                finally:
                    sock.close()

        import threading

        thread = threading.Thread(target=sender, daemon=True)
        thread.start()
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "ready.jsonl"
            with (
                mock.patch.dict(
                    sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
                ),
                mock.patch.object(cli, "BalatroBotRPCClient", _FakeClient),
                mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = cli.run_agent(
                    [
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
                        "--log-jsonl",
                        str(log_path),
                        "--state-source",
                        "exporter",
                        "--exporter-port",
                        str(port),
                        "--exporter-receive-timeout-s",
                        "1.0",
                    ]
                )
            thread.join(timeout=2.0)
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertNotIn("cash_out", client_calls, client_calls)
            records = _read_jsonl(log_path)
            self.assertTrue(
                any(r.get("wait") == "round_eval_not_ready" for r in records),
                records,
            )


def _free_local_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class AgentAnte8ConsensusAndLoggingTest(_AgentHarness):
    def test_ante8_boss_loss_classified_loss_with_raw_won(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        active = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            ante_num=8,
            round_num=12,
        )
        game_over = _base_gamestate(
            state="GAME_OVER",
            hand=[],
            ante_num=8,
            round_num=12,
            blinds=_blinds(small_status="CURRENT"),
        )
        game_over["won"] = True
        game_over["round"]["hands_left"] = 0
        game_over["round"]["chips"] = 36833
        game_over["blinds"]["boss"]["score"] = 100000
        handler, _events = _make_handler([active, game_over])
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, requests = self._run_agent(
                    handler,
                    max_steps=2,
                    auto_log=True,
                )
            self.assertEqual(code, 0, combined)
            self.assertIn("loss detected", combined)
            self.assertNotIn("win detected", combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            records = _read_jsonl(files[0])
            self.assertEqual(records[0]["event"], "session_start")
            game_over_recs = [r for r in records if r["event"] == "game_over"]
            self.assertEqual(len(game_over_recs), 1)
            self.assertEqual(game_over_recs[0]["result"], "LOSS")
            self.assertEqual(game_over_recs[0]["action"], "RUN_LOSS")
            # Explicit legacy --log-jsonl outcome record carries RUN_LOSS too.
            handler_b, _events_b = _make_handler([active, game_over])
            explicit_path = Path(tmp) / "explicit.jsonl"
            code_b, combined_b, _requests_b = self._run_agent(
                handler_b,
                max_steps=2,
                extra_args=["--log-jsonl", str(explicit_path)],
            )
            self.assertEqual(code_b, 0, combined_b)
            explicit = _read_jsonl(explicit_path)
            outcomes = [r for r in explicit if r.get("terminal") is True]
            self.assertEqual(len(outcomes), 1, explicit)
            self.assertEqual(outcomes[0]["outcome"], "loss")
            self.assertEqual(outcomes[0]["action"], "RUN_LOSS")

    def test_genuine_ante8_clear_to_ante9_logs_win_once(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        ante8 = _base_gamestate(
            state="SHOP",
            ante_num=8,
            round_num=12,
            blinds=_blinds(small_status="DEFEATED"),
        )
        ante9_blind = _base_gamestate(
            state="BLIND_SELECT",
            ante_num=9,
            round_num=1,
            blinds=_blinds(small_status="SELECT"),
        )
        ante9_blind["won"] = True
        ante9_hand = _base_gamestate(
            state="SELECTING_HAND",
            ante_num=9,
            round_num=1,
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        ante9_hand["won"] = True
        game_won = _base_gamestate(
            state="GAME_WON",
            ante_num=9,
            round_num=1,
            blinds=_blinds(small_status="DEFEATED"),
        )
        game_won["won"] = True
        handler, _events = _make_handler([ante8, ante9_blind, ante9_hand, game_won])
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _requests = self._run_agent(
                    handler,
                    max_steps=4,
                    auto_log=True,
                )
            self.assertEqual(code, 0, combined)
            self.assertIn("Ante 8 cleared -> Endless", combined)
            self.assertIn("duplicate win terminal suppressed", combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            records = _read_jsonl(files[0])
            outcomes = [
                r
                for r in records
                if r.get("event") == "game_over" and r.get("result") == "WIN"
            ]
            self.assertEqual(len(outcomes), 1, records)
            self.assertEqual(outcomes[0]["action"], "RUN_WIN")

    def test_per_run_logs_split_two_runs_headers_and_explicit_log_unchanged(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        hand = _hand_cards_from_fixture()
        state_sequence = [
            _base_gamestate(
                state="SELECTING_HAND",
                hand=hand,
                deck="RED",
                stake="WHITE",
                round_num=2,
            ),
            _base_gamestate(
                state="GAME_OVER",
                hand=[],
                deck="RED",
                stake="WHITE",
                round_num=2,
                blinds=_blinds(small_status="CURRENT"),
            ),
            _base_gamestate(
                state="SELECTING_HAND",
                hand=hand,
                deck="BLUE",
                stake="GREEN",
                round_num=1,
            ),
            _base_gamestate(
                state="GAME_OVER",
                hand=[],
                deck="BLUE",
                stake="GREEN",
                round_num=1,
                blinds=_blinds(small_status="CURRENT"),
            ),
        ]
        for gs in state_sequence:
            gs["won"] = False
        handler, _events = _make_handler(state_sequence)
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            explicit_path = Path(tmp) / "manual.jsonl"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _requests = self._run_agent(
                    handler,
                    max_steps=4,
                    extra_args=["--log-jsonl", str(explicit_path)],
                )
            self.assertEqual(code, 0, combined)
            self.assertFalse(auto_dir.exists())
            self.assertTrue(explicit_path.is_file())
            explicit_records = _read_jsonl(explicit_path)
            self.assertTrue(all("event" not in r for r in explicit_records))
            self.assertTrue(any(r.get("terminal") is True for r in explicit_records))

        # Auto per-run files (no explicit --log-jsonl).
        handler2, _events2 = _make_handler(state_sequence)
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _requests = self._run_agent(
                    handler2,
                    max_steps=4,
                    auto_log=True,
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 2, [p.name for p in files])
            by_deck: dict[str, Path] = {}
            for path in files:
                m = re.match(
                    r"^\d{8}_\d{6}-([A-Z]+)-([A-Z]+)(-\d+)?\.jsonl$",
                    path.name,
                )
                self.assertIsNotNone(m, path.name)
                assert m is not None
                by_deck[m.group(1)] = path
            self.assertEqual(set(by_deck), {"RED", "BLUE"})
            for deck_name, expected_stake in (("RED", "WHITE"), ("BLUE", "GREEN")):
                path = by_deck[deck_name]
                expected_deck = deck_name
                records = _read_jsonl(path)
                self.assertEqual(records[0]["event"], "session_start", records)
                self.assertEqual(len([r for r in records if r["event"] == "session_start"]), 1)
                header = records[0]
                for key in (
                    "git_sha",
                    "checkpoint",
                    "obs_version",
                    "weights",
                    "device",
                    "state_source",
                    "deck",
                    "stake",
                    "auto_restart",
                ):
                    self.assertIn(key, header)
                self.assertEqual(header["checkpoint"], "ckpt.pt")
                self.assertNotIn("/", str(header["checkpoint"]))
                self.assertEqual(header["obs_version"], "v9_all_deck")
                self.assertEqual(header["weights"], "ema")
                self.assertEqual(header["device"], "cpu")
                self.assertEqual(header["state_source"], "balatrobot")
                self.assertEqual(header["deck"], expected_deck)
                self.assertEqual(header["stake"], expected_stake)
                self.assertIsInstance(header["auto_restart"], bool)
                self.assertTrue(
                    re.match(r"^[0-9a-f]{40,64}$", str(header["git_sha"]))
                    or header["git_sha"] == "unknown"
                )
                self.assertEqual(len([r for r in records if r["event"] == "step"]), 1)
                self.assertEqual(
                    len([r for r in records if r["event"] == "game_over"]), 1
                )

    def test_new_run_ante1_round0_rotates_but_initial_repeated_start_polls_do_not(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        # Prior run progressed (ante 2), then a new run starts at ante 1 round 0.
        run1 = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            ante_num=2,
            round_num=3,
        )
        run2_start = _base_gamestate(
            state="BLIND_SELECT",
            ante_num=1,
            round_num=0,
            blinds=_blinds(small_status="SELECT"),
        )
        handler, _events = _make_handler([run1, run2_start])
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _requests = self._run_agent(
                    handler, max_steps=2, auto_log=True
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 2, [p.name for p in files])
            for path in files:
                records = _read_jsonl(path)
                self.assertEqual(records[0]["event"], "session_start")
                self.assertEqual(len([r for r in records if r["event"] == "step"]), 1)

        # Initial repeated ante=1 round=0 polls stay in one run file.
        starts = [
            _base_gamestate(
                state="BLIND_SELECT",
                ante_num=1,
                round_num=0,
                blinds=_blinds(small_status="SELECT"),
            )
            for _ in range(3)
        ]
        handler2, _events2 = _make_handler(starts)
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _requests = self._run_agent(
                    handler2, max_steps=3, auto_log=True
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, [p.name for p in files])
            records = _read_jsonl(files[0])
            self.assertEqual(
                len([r for r in records if r["event"] == "session_start"]), 1
            )
            self.assertEqual(len([r for r in records if r["event"] == "step"]), 3)

    def test_step_error_and_outcome_records_include_timing_fields(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        hand = _hand_cards_from_fixture()
        states = [
            _base_gamestate(state="SELECTING_HAND", hand=hand),
            _base_gamestate(
                state="GAME_OVER",
                hand=[],
                blinds=_blinds(small_status="CURRENT"),
            ),
        ]
        handler, _events = _make_handler(states)
        with tempfile.TemporaryDirectory() as tmp:
            explicit_path = Path(tmp) / "explicit.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=2,
                extra_args=["--log-jsonl", str(explicit_path)],
            )
            self.assertEqual(code, 0, combined)
            explicit = _read_jsonl(explicit_path)
            action_records = [
                r for r in explicit if r.get("action") == ["PlayHand", [0]]
            ]
            self.assertEqual(len(action_records), 1, explicit)
            rec = action_records[0]
            for key in (
                "infer_ms",
                "gamestate_rpc_ms",
                "action_rpc_ms",
                "step_total_ms",
            ):
                self.assertIn(key, rec)
                self.assertIsInstance(rec[key], (int, float), (key, rec))
                self.assertGreaterEqual(rec[key], 0.0)
                self.assertEqual(rec[key], round(rec[key], 2))

        handler_b, _events_b = _make_handler(states)
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code_b, combined_b, _requests_b = self._run_agent(
                    handler_b,
                    max_steps=2,
                    auto_log=True,
                )
            self.assertEqual(code_b, 0, combined_b)
            auto_records = _read_jsonl(sorted(auto_dir.glob("*.jsonl"))[0])
            for r in auto_records:
                if r.get("event") in ("step", "refused", "error"):
                    for key in (
                        "infer_ms",
                        "gamestate_rpc_ms",
                        "action_rpc_ms",
                        "step_total_ms",
                    ):
                        self.assertIn(key, r)
                        if r[key] is not None:
                            self.assertIsInstance(r[key], (int, float))
                            self.assertGreaterEqual(r[key], 0.0)
                            self.assertEqual(r[key], round(r[key], 2))


class PerRunRotatorAndTimingTest(unittest.TestCase):
    def test_same_second_collision_suffix_and_session_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            stamp = datetime(2026, 12, 29, 14, 30, 12, tzinfo=UTC)
            rotator = LiveLogRotator(log_dir, lazy=True)
            rotator.set_session_metadata(
                git_sha="a" * 40,
                checkpoint=r"C:\some\private\dir\ckpt.pt",
                obs_version="v9_all_deck",
                weights="online",
                device="cpu",
                state_source="exporter",
                auto_restart=True,
            )
            p1 = rotator.start_run("RED", "WHITE", timestamp=stamp)
            rotator.write_step(step=1)
            p2 = rotator.start_run("RED", "WHITE", timestamp=stamp)
            rotator.write_step(step=2)
            p3 = rotator.start_run("RED", "WHITE", timestamp=stamp)
            rotator.write_error("boom", step=3)
            rotator.close()
            self.assertEqual(
                p1.name, "20261229_143012-RED-WHITE.jsonl"
            )
            self.assertEqual(
                p2.name, "20261229_143012-RED-WHITE-2.jsonl"
            )
            self.assertEqual(
                p3.name, "20261229_143012-RED-WHITE-3.jsonl"
            )
            for path in (p1, p2, p3):
                records = _read_jsonl(path)
                self.assertEqual(records[0]["event"], "session_start")
                self.assertEqual(records[0]["checkpoint"], "ckpt.pt")
                self.assertEqual(records[0]["deck"], "RED")
                self.assertEqual(records[0]["stake"], "WHITE")
                self.assertTrue(records[0]["auto_restart"])
                self.assertEqual(records[0]["state_source"], "exporter")
                self.assertEqual(records[0]["weights"], "online")

    def test_per_run_rotation_limits_and_timing_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            log_dir.mkdir(parents=True)
            old = []
            for i in range(5):
                path = log_dir / f"20260101_00000{i}-RED-WHITE.jsonl"
                path.write_text('{"event":"step"}\n', encoding="utf-8")
                old.append(path)
            rotator = LiveLogRotator(
                log_dir,
                max_files=3,
                deck="RED",
                stake="WHITE",
                timestamp=datetime(2026, 2, 1, tzinfo=UTC),
            )
            try:
                files = sorted(log_dir.glob("*.jsonl"))
                self.assertEqual(len(files), 3, [p.name for p in files])
                self.assertFalse(old[0].exists())
                self.assertFalse(old[1].exists())
                self.assertFalse(old[2].exists())
                self.assertTrue(rotator.path is not None)
                self.assertEqual(_read_jsonl(rotator.path)[0]["event"], "session_start")
                self.assertTrue(
                    rotator.write_step(
                        step=1,
                        infer_ms=12.345,
                        gamestate_rpc_ms=1.234,
                        action_rpc_ms=2.346,
                        step_total_ms=15.678,
                    )
                )
                rec = _read_jsonl(rotator.path)[-1]
                self.assertEqual(rec["infer_ms"], 12.35)
                self.assertEqual(rec["gamestate_rpc_ms"], 1.23)
                self.assertEqual(rec["action_rpc_ms"], 2.35)
                self.assertEqual(rec["step_total_ms"], 15.68)
                self.assertTrue(
                    rotator.write_error(
                        "x",
                        step=2,
                        infer_ms=None,
                        gamestate_rpc_ms=3.0,
                        action_rpc_ms=None,
                        step_total_ms=4.0,
                    )
                )
                errec = _read_jsonl(rotator.path)[-1]
                self.assertIsNone(errec["infer_ms"])
                self.assertEqual(errec["gamestate_rpc_ms"], 3.0)
                self.assertIsNone(errec["action_rpc_ms"])
                self.assertEqual(errec["step_total_ms"], 4.0)
            finally:
                rotator.close()

    def test_normalize_result_run_outcomes(self) -> None:
        self.assertEqual(normalize_result("RUN_LOSS"), "LOSS")
        self.assertEqual(normalize_result("run_win"), "WIN")
        self.assertEqual(normalize_result("loss"), "LOSS")


if __name__ == "__main__":
    unittest.main()
