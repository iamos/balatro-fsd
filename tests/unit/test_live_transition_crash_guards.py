"""Phase-3 tests: transition cooldown, terminal detection, atomic lock, PS1/Lua guards."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    StateTranslationError,
    is_terminal_gamestate,
    terminal_outcome_for_gamestate,
)

REPO = Path(__file__).resolve().parents[2]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class TransitionStateMachineTest(unittest.TestCase):
    def test_single_owner_flag_and_post_start_cooldown(self) -> None:
        cli = _load_cli_module()
        state = cli.TransitionState(post_start_cooldown_s=4.5)
        self.assertFalse(state.transition_in_progress)
        self.assertTrue(state.try_begin_transition(now=100.0))
        self.assertTrue(state.transition_in_progress)
        self.assertFalse(state.try_begin_transition(now=100.0))
        self.assertEqual(state.blocked_transition_count, 1)
        state.mark_started(now=101.0)
        state.end_transition()
        self.assertFalse(state.transition_in_progress)
        self.assertTrue(state.in_post_start_cooldown(now=103.0))
        self.assertAlmostEqual(state.post_start_cooldown_remaining_s(now=103.0), 2.5)
        self.assertFalse(state.try_begin_transition(now=103.0))
        self.assertFalse(state.in_post_start_cooldown(now=106.0))
        self.assertTrue(state.try_begin_transition(now=106.0))
        state.end_transition()

    def test_restart_requires_stable_menu_polls_and_cooldown(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self, states: list[str]):
                self.states = states
                self.idx = 0
                self.calls: list[tuple[str, float]] = []
                self.start_params: dict[str, Any] | None = None

            def menu(self) -> dict[str, Any]:
                self.calls.append(("menu", time.monotonic()))
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append(("gamestate", time.monotonic()))
                st = self.states[min(self.idx, len(self.states) - 1)]
                self.idx += 1
                return {"state": st}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(("start", time.monotonic()))
                self.start_params = dict(kwargs)
                return {"ok": True}

        f1 = FakeClient(["GAME_OVER", "MENU", "GAME_OVER", "MENU", "MENU"])
        state = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            f1,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=2.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=state,
        )
        self.assertTrue(ok)
        self.assertEqual(
            [c[0] for c in f1.calls],
            ["menu"]
            + ["gamestate"] * 5
            + ["start"],
        )
        self.assertEqual(f1.start_params.get("deck"), "RED")
        self.assertEqual(f1.start_params.get("stake"), "WHITE")
        self.assertFalse(state.transition_in_progress)

        # Wall-clock cooldown must elapse even after MENU stabilizes.
        f2 = FakeClient(["MENU"] * 20)
        state2 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok2 = cli._restart_run(
            f2,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=2.0,
            menu_poll_s=0.02,
            menu_stable_polls=1,
            menu_cooldown_s=0.15,
            transition_state=state2,
        )
        self.assertTrue(ok2)
        menu_t = next(t for name, t in f2.calls if name == "menu")
        start_t = next(t for name, t in f2.calls if name == "start")
        self.assertGreaterEqual(start_t - menu_t, 0.12)
        self.assertGreaterEqual(sum(1 for name, _ in f2.calls if name == "gamestate"), 2)

        # Duplicate call while transition_in_progress must send zero RPCs.
        f3 = FakeClient(["MENU"] * 4)
        busy = cli.TransitionState(post_start_cooldown_s=0.0)
        busy.transition_in_progress = True
        self.assertFalse(
            cli._restart_run(
                f3,
                deck="RED",
                stake="WHITE",
                transition_state=busy,
            )
        )
        self.assertEqual(f3.calls, [])

        # Post-start cooldown blocks an immediate duplicate restart.
        f4 = FakeClient(["MENU"] * 4)
        cool = cli.TransitionState(post_start_cooldown_s=4.5)
        self.assertTrue(
            cli._restart_run(
                f4,
                deck="RED",
                stake="WHITE",
                menu_timeout_s=1.0,
                menu_poll_s=0.0,
                menu_stable_polls=1,
                menu_cooldown_s=0.0,
                transition_state=cool,
            )
        )
        count_before = len(f4.calls)
        self.assertFalse(
            cli._restart_run(
                f4,
                deck="RED",
                stake="WHITE",
                menu_stable_polls=1,
                menu_cooldown_s=0.0,
                transition_state=cool,
            )
        )
        self.assertEqual(len(f4.calls), count_before)

    def test_restart_from_menu_skips_redundant_menu_rpc(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self, states: list[str]):
                self.states = states
                self.idx = 0
                self.calls: list[str] = []

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                st = self.states[min(self.idx, len(self.states) - 1)]
                self.idx += 1
                return {"state": st}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                return {"ok": True}

        client = FakeClient(["MENU", "MENU"])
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
            from_phase="MENU",
        )
        self.assertTrue(ok)
        self.assertNotIn("menu", client.calls)
        self.assertEqual(client.calls, ["gamestate", "gamestate", "start"])
        self.assertFalse(state.transition_in_progress)


class SingleInstanceLockAtomicityTest(unittest.TestCase):
    def _concurrent_acquire(self, lock_path: Path, n: int = 8) -> list[Any]:
        cli = _load_cli_module()
        barrier = threading.Barrier(n)
        locks = [cli.SingleInstanceLock(lock_path) for _ in range(n)]

        def run(lock: Any) -> Any:
            barrier.wait()
            return lock if lock.acquire() else None

        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(run, locks))
        return [r for r in results if r is not None]

    def test_atomic_exclusive_create_concurrent_only_one_wins(self) -> None:
        _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            winners = self._concurrent_acquire(lock_path, n=10)
            self.assertEqual(len(winners), 1)
            self.assertTrue(lock_path.exists())
            payload = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(int(payload["pid"]), os.getpid())
            winners[0].release()
            self.assertFalse(lock_path.exists())

    def test_stale_lock_reclaim_concurrent_only_one_wins_and_live_lock_blocks(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            lock_path.write_text(
                json.dumps({"pid": 999999, "started_at": 1.0}),
                encoding="utf-8",
            )
            winners = self._concurrent_acquire(lock_path, n=8)
            self.assertEqual(len(winners), 1)
            self.assertTrue(lock_path.exists())
            # Live pid lock blocks acquisition (same pid counts as active).
            other = cli.SingleInstanceLock(lock_path)
            self.assertFalse(other.acquire())
            winners[0].release()
            self.assertFalse(lock_path.exists())

    def test_lock_refresh_updates_heartbeat_only_for_owner(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            lock = cli.SingleInstanceLock(lock_path)
            self.assertTrue(lock.acquire())
            first = json.loads(lock_path.read_text(encoding="utf-8"))
            time.sleep(0.01)
            self.assertTrue(lock.refresh())
            second = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(second["updated_at"], first["updated_at"])
            self.assertIn("heartbeat_at", second)
            lock.release()
            self.assertFalse(lock_path.exists())


class TerminalDetectionTest(unittest.TestCase):
    def test_menu_and_unknown_are_near_terminal_but_not_gamestate_terminal(self) -> None:
        for raw in ("MENU", "UNKNOWN", "", "BLIND_SELECT", "SELECTING_HAND"):
            gs = {"state": raw} if raw else {}
            self.assertFalse(is_terminal_gamestate(gs, {"phase": "game_over", "won": True}))
            self.assertIsNone(
                terminal_outcome_for_gamestate(gs, {"phase": "game_over", "won": True})
            )
        self.assertTrue(is_terminal_gamestate({"state": "GAME_OVER"}))
        self.assertTrue(is_terminal_gamestate({"state": "GAME_WON"}))
        self.assertEqual(terminal_outcome_for_gamestate({"state": "GAME_OVER"}, {}), "loss")
        self.assertEqual(
            terminal_outcome_for_gamestate({"state": "GAME_WON"}, {"won": True}), "win"
        )
        # Stale won flag on an active state must not create a terminal outcome.
        self.assertIsNone(
            terminal_outcome_for_gamestate(
                {"state": "BLIND_SELECT"}, {"phase": "game_over", "won": True}
            )
        )

    def test_adapter_rejects_menu_unknown_coercion(self) -> None:
        from balatro_fsd.bridge.balatrobot_adapter import StateTranslator

        tr = StateTranslator()
        for raw in ("MENU", "UNKNOWN"):
            with self.assertRaises(StateTranslationError):
                tr.translate({"state": raw})


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch/numpy required for run_agent tests")
class AgentTransitionAndCooldownTest(unittest.TestCase):
    def _run_agent_with_states(
        self,
        cli: Any,
        gamestate_handler,
        extra_args: list[str],
        max_steps: int = 4,
    ) -> tuple[int, str, str]:
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest import mock

        from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

        server = MockBalatrobotServer(gamestate_handler)
        self.addCleanup(server.close)

        class FakePolicy:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_kw: Any):
                from balatro_fsd.schema import ActionDecision, OperationMode

                action = None
                if snapshot.get("phase") == "blind_select" and mask.get("can_select_blind"):
                    action = ["SelectBlind"]
                elif snapshot.get("phase") == "shop" and mask.get("can_next_round"):
                    action = ["NextRound"]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        import balatro_fsd.strategy.rl_policy  # noqa: F401 - ensure submodule attribute for mock.patch

        stdout = StringIO()
        stderr = StringIO()
        with (
            mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy", FakePolicy
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(Path(tempfile.gettempdir()) / "unused_fake.pt"),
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
                + extra_args
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_unknown_and_menu_do_not_loop_false_auto_restart(self) -> None:
        cli = _load_cli_module()
        from tests.unit.test_balatrobot_adapter import _base_gamestate

        events: list[str] = []
        state_seq = [
            _base_gamestate(state="UNKNOWN"),
            _base_gamestate(state="MENU"),
            _base_gamestate(state="MENU"),
            _base_gamestate(state="MENU"),
        ]
        idx = {"i": 0}
        menu_gs = {"active": False}

        def handler(method: str, params: dict[str, Any]) -> Any:
            events.append(method)
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_gs["active"] = True
                return {"ok": True}
            if method == "gamestate":
                if menu_gs["active"]:
                    menu_gs["active"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(state_seq) - 1)
                idx["i"] += 1
                return state_seq[i]
            if method == "start":
                return {"ok": True}
            return {"ok": True}

        code, out, err = self._run_agent_with_states(
            cli,
            handler,
            [
                "--auto-restart",
                "--restart-delay-s",
                "0",
                "--menu-wait-s",
                "1.0",
                "--menu-poll-s",
                "0.0",
                "--menu-stable-polls",
                "1",
                "--menu-cooldown-s",
                "0.0",
                "--post-start-cooldown-s",
                "10.0",
            ],
            max_steps=4,
        )
        self.assertEqual(code, 0, f"out={out} err={err}")
        # UNKNOWN never restarts; initial MENU startup path skips redundant
        # menu() RPC and starts exactly once; subsequent MENU during post-start
        # cooldown is suppressed.
        self.assertEqual(events.count("menu"), 0)
        self.assertEqual(events.count("start"), 1)
        self.assertIn("startup MENU transition", out)

    def test_post_start_cooldown_suppresses_stale_terminal_restart(self) -> None:
        cli = _load_cli_module()
        from tests.unit.test_balatrobot_adapter import _base_gamestate, _blinds

        events: list[str] = []
        terminal = _base_gamestate(state="GAME_OVER", blinds=_blinds(small_status="CURRENT"))
        active = _base_gamestate(state="BLIND_SELECT", blinds=_blinds(small_status="SELECT"))
        state_seq = [terminal, terminal, active, active]
        idx = {"i": 0}
        menu_gs = {"active": False}

        def handler(method: str, params: dict[str, Any]) -> Any:
            events.append(method)
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_gs["active"] = True
                return {"ok": True}
            if method == "gamestate":
                if menu_gs["active"]:
                    menu_gs["active"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(state_seq) - 1)
                idx["i"] += 1
                return state_seq[i]
            return {"ok": True}

        code, out, err = self._run_agent_with_states(
            cli,
            handler,
            [
                "--auto-restart",
                "--restart-delay-s",
                "0",
                "--menu-wait-s",
                "1.0",
                "--menu-poll-s",
                "0.0",
                "--menu-stable-polls",
                "1",
                "--menu-cooldown-s",
                "0.0",
                "--post-start-cooldown-s",
                "10.0",
            ],
            max_steps=4,
        )
        self.assertEqual(code, 0, f"out={out} err={err}")
        # First actual GAME_OVER restarts once; the stale GAME_OVER immediately after
        # start is suppressed during cooldown (no second restart / loss count).
        self.assertEqual(events.count("menu"), 1)
        self.assertEqual(events.count("start"), 1)
        self.assertIn("loss detected", out)
        self.assertEqual(out.count("loss detected"), 1)


class WindowsLauncherAndLuaGuardTest(unittest.TestCase):
    def test_ps1_manual_and_sync_launchers_always_pass_lock(self) -> None:
        from tests.unit.test_win11_live_autolaunch import _assert_ps_delimiters_balanced

        start_text = (REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1").read_text(
            encoding="utf-8"
        )
        _assert_ps_delimiters_balanced(start_text)
        self.assertIn("--single-instance-lock", start_text)
        self.assertIn("fsd_agent.lock", start_text)
        self.assertIn("Join-Path $HudDir", start_text)
        self.assertIn("APPDATA", start_text)
        self.assertIn("Join-Path $RepoRoot \"artifacts\\fsd_agent.lock\"", start_text)
        self.assertRegex(start_text, r"\$AgentArgs \+= @\(\"--single-instance-lock\"")

        sync_text = (REPO / "scripts" / "win11" / "sync_and_launch_live.ps1").read_text(
            encoding="utf-8"
        )
        _assert_ps_delimiters_balanced(sync_text)
        from tests.unit.test_win11_live_autolaunch import _extract_ps_function

        fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        self.assertIn("$agentLockPath = Join-Path $script:ArtifactsDir \"fsd_agent.lock\"", fn)
        self.assertIn('"--single-instance-lock", $agentLockPath', fn)
        # Lock must be passed outside the HudDirectory-only branch.
        lock_line = fn.index('"--single-instance-lock", $agentLockPath')
        self.assertGreater(lock_line, fn.index("} else {"))

    def test_lua_is_agent_active_uses_heartbeat_margin_and_stale_recovery(self) -> None:
        from tests.unit.test_win11_live_autolaunch import (
            CONFIG_PATH,
            HUD_LOG_PATH,
            MOD_DIR,
            REPO_A,
            LuaRuntime,
            _lua_static_syntax_check,
            _run_hud_lua,
        )

        lua_path = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        source = lua_path.read_text(encoding="utf-8")
        _lua_static_syntax_check(source)
        self.assertIn("HUD.LOCK_FRESH_S = 30.0", source)
        self.assertIn("lock.updated_at", source)
        self.assertIn("heartbeat_at", source)
        self.assertIn("age < margin", source)
        if LuaRuntime is None:
            return
        lock_path = MOD_DIR + r"\fsd_agent.lock"
        cfg = json.dumps(
            {
                "repo_dir": REPO_A,
                "auto_launch": True,
                "pythonw_exe": "pythonw.exe",
                "checkpoint": "ckpt.pt",
            }
        )
        now = int(time.time())
        recent_lock = json.dumps(
            {"pid": 4321, "started_at": now - 20, "updated_at": now - 15}
        )
        fresh = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: cfg, lock_path: recent_lock},
            windows=True,
        )
        call = fresh["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(false) end"
        )
        call()
        launches_table = fresh["lua"].globals().MOCK_LAUNCHES
        self.assertEqual(len(launches_table), 0)
        logs_table = fresh["lua"].globals().MOCK_LOGS
        log_entries = logs_table[HUD_LOG_PATH]
        fresh_log = "".join(str(log_entries[i]) for i in range(1, len(log_entries) + 1))
        self.assertIn("agent already active", fresh_log)
        stale_lock = json.dumps(
            {"pid": 4321, "started_at": now - 120, "updated_at": now - 90}
        )
        stale = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: cfg, lock_path: stale_lock},
            windows=True,
        )
        call2 = stale["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(false) end"
        )
        call2()
        launches_table2 = stale["lua"].globals().MOCK_LAUNCHES
        self.assertGreaterEqual(len(launches_table2), 1)

    def test_exporter_screenwipe_nil_guards_wipe_off_and_wipe_on(self) -> None:
        from tests.unit.test_win11_live_autolaunch import (
            LuaRuntime,
            _lua_static_syntax_check,
        )

        exporter_path = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
        source = exporter_path.read_text(encoding="utf-8")
        _lua_static_syntax_check(source)
        self.assertIn("install_screenwipe_func_guard", source)
        self.assertIn("run_with_screenwipe_add_event_guard", source)
        self.assertIn("pcall(E.install_game_hooks, G)", source)
        if LuaRuntime is None:
            return
        lua = LuaRuntime(unpack_returned_tuples=True)
        lua.globals().EXPORTER_SOURCE = source
        tmp = tempfile.TemporaryDirectory(prefix="fsd_screenwipe_")
        self.addCleanup(tmp.cleanup)
        lua.globals().TEST_FALLBACK_PATH = str(Path(tmp.name) / "fsd_player_view.json")
        result = lua.execute(
            """
            _G._BALATRO_FSD_EXPORTER_LOADED = nil
            BalatroFSD_Exporter = nil
            local orig_wipe_off_calls = 0
            local orig_wipe_on_calls = 0
            local queue = {}
            local EventManager = {}
            EventManager.__index = EventManager
            function EventManager:add_event(ev)
                queue[#queue + 1] = ev
            end
            love = { update = function(dt) end }
            G = {
                E_MANAGER = setmetatable({}, EventManager),
                screenwipe = nil,
                FUNCS = {
                    wipe_off = function()
                        orig_wipe_off_calls = orig_wipe_off_calls + 1
                        G.E_MANAGER:add_event({
                            func = function()
                                -- Simulates Balatro button_callbacks.lua:3200
                                local _ = G.screenwipe.states
                                G.E_MANAGER:add_event({
                                    func = function()
                                        local _nested = G.screenwipe.T
                                        return true
                                    end
                                })
                                return true
                            end
                        })
                    end,
                    wipe_on = function(raise_other)
                        orig_wipe_on_calls = orig_wipe_on_calls + 1
                        G.E_MANAGER:add_event({
                            func = function()
                                if raise_other then
                                    error("unrelated failure")
                                end
                                local _ = G.screenwipe.states
                                return true
                            end
                        })
                    end,
                },
            }
            local chunk, err = load(EXPORTER_SOURCE, "BalatroFSD_Exporter.lua")
            assert(chunk, err)
            local E = chunk()
            E.configure({ fallback_path = TEST_FALLBACK_PATH })
            assert(E.install_hooks())
            -- Running love.update installs screenwipe guards before prev_update.
            love.update(0.016)
            local wrapped_off = G.FUNCS.wipe_off
            local wrapped_on = G.FUNCS.wipe_on
            -- Re-installing hooks must be idempotent (no double-wrap).
            E.install_game_hooks(G)
            assert(G.FUNCS.wipe_off == wrapped_off, "wipe_off double-wrapped")
            assert(G.FUNCS.wipe_on == wrapped_on, "wipe_on double-wrapped")

            -- 1. wipe_off with screenwipe == nil must be a safe no-op.
            G.FUNCS.wipe_off()
            assert(orig_wipe_off_calls == 0, "wipe_off should skip when screenwipe is nil")
            assert(#queue == 0, "wipe_off queued event when screenwipe is nil")
            assert(rawget(G.E_MANAGER, "add_event") == nil, "add_event shadowed on instance")

            -- 2. wipe_off queues event while screenwipe ~= nil, then screenwipe becomes nil.
            G.screenwipe = { states = {}, T = {} }
            G.FUNCS.wipe_off()
            assert(orig_wipe_off_calls == 1, "wipe_off should run when screenwipe exists")
            assert(#queue == 1, "wipe_off should queue event")
            assert(rawget(G.E_MANAGER, "add_event") == nil, "add_event shadowed after wipe_off")
            G.screenwipe = nil
            local done1 = queue[1].func()
            assert(done1 == true, "guarded wipe_off event must return true when screenwipe is nil")

            -- 3. Nested event queued by wipe_off is also guarded.
            queue = {}
            G.screenwipe = { states = {}, T = {} }
            G.FUNCS.wipe_off()
            assert(#queue == 1)
            local done_outer = queue[1].func()
            assert(done_outer == true)
            assert(#queue == 2, "outer event should enqueue nested event")
            G.screenwipe = nil
            local done_nested = queue[2].func()
            assert(
                done_nested == true,
                "nested wipe_off event must return true when screenwipe is nil"
            )

            -- 4. wipe_on still runs when screenwipe == nil, guards screenwipe nil error in event.
            queue = {}
            G.screenwipe = nil
            G.FUNCS.wipe_on(false)
            assert(orig_wipe_on_calls == 1, "wipe_on must run even when screenwipe starts nil")
            assert(#queue == 1)
            assert(rawget(G.E_MANAGER, "add_event") == nil, "add_event shadowed after wipe_on")
            local done_on = queue[1].func()
            assert(done_on == true, "wipe_on event should swallow screenwipe nil index")

            -- 5. Unrelated errors must still propagate.
            queue = {}
            G.FUNCS.wipe_on(true)
            local ok_other, err_other = pcall(queue[1].func)
            assert(not ok_other, "unrelated error must not be swallowed")
            assert(tostring(err_other):find("unrelated failure", 1, true) ~= nil)
            return "ok"
            """
        )
        self.assertEqual(result, "ok")


if __name__ == "__main__":
    unittest.main()
