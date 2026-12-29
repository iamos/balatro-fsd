"""CPU-only unit tests for Win11 process leak & watchdog root-cause fixes."""

from __future__ import annotations

import copy
import json
import socket
import sys
import time
import unittest
from pathlib import Path
from typing import Any

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime in non-venv environments
    LuaRuntime = None  # type: ignore[assignment,misc]

from balatro_fsd.bridge.companion_stream import PlayerViewStreamReceiver
from balatro_fsd.bridge.live_state_source import (
    STATE_SOURCE_EXPORTER,
    LiveStateSample,
    LiveStateSource,
    LiveStateUnavailableError,
)
from tests.unit.test_win11_live_autolaunch import (
    _assert_ps_delimiters_balanced,
    _extract_ps_function,
)

ROOT = Path(__file__).resolve().parents[2]
LUA_PATH = ROOT / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
EXPORTER_LUA_PATH = ROOT / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
SYNC_PS1_PATH = ROOT / "scripts" / "win11" / "sync_and_launch_live.ps1"
AGENT_PATH = ROOT / "scripts" / "run_balatrobot_agent.py"
PLAYER_VIEW_SHOP = ROOT / "tests" / "fixtures" / "player_view" / "player_view_shop.json"


def _load_cli_module():
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _make_round_eval_view() -> dict[str, Any]:
    view = json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))
    view["phase"] = "round_eval"
    view["round_eval_ready"] = False
    return view


class _FakeRoundEvalReceiver:
    def __init__(self, frames: list[dict[str, Any] | None], *, alive: bool) -> None:
        self.frames = list(frames)
        self.alive = alive
        self.port = 47830
        self.last_source = "tcp"
        self.prune_calls = 0

    def start(self) -> _FakeRoundEvalReceiver:
        return self

    def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
        del timeout
        if not self.frames:
            return None
        return self.frames.pop(0)

    def prune_disconnected_clients(self) -> int:
        self.prune_calls += 1
        return 1 if self.alive else 0

    @property
    def active_client_count(self) -> int:
        return 1 if self.alive else 0

    @property
    def has_clients(self) -> bool:
        return self.alive

    def last_frame_age_s(self) -> float | None:
        return 999.0

    def close(self) -> None:
        pass


class _DummyLiveSource:
    def __init__(self, receiver: Any) -> None:
        self._receiver = receiver


class _FakeLuaHarness:
    """Minimal LuaRuntime harness with in-memory filesystem and os.execute capture."""

    def __init__(self, files: dict[str, str], mod_dir: str) -> None:
        assert LuaRuntime is not None
        self.files = dict(files)
        self.executed: list[str] = []
        self.mod_dir = mod_dir
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        g = self.lua.globals()
        g.package.config = "\\\n;\n?\n!\n-\n"
        g.SMODS = self.lua.table(current_mod=self.lua.table(path=mod_dir))

        def _py_open(path: str, mode: str = "r"):
            key = str(path)
            if "w" in mode or "a" in mode:
                buf: list[str] = []
                if "a" in mode and key in self.files:
                    buf.append(self.files[key])

                def _write(_self, data):
                    buf.append(str(data))

                def _close(_self):
                    self.files[key] = "".join(buf)

                return self.lua.table(write=_write, close=_close)
            if key not in self.files:
                return None
            content = self.files[key]
            pos = [0]

            def _read(_self, fmt="*a"):
                if pos[0] >= len(content):
                    return None
                if fmt == "*l":
                    nl = content.find("\n", pos[0])
                    if nl < 0:
                        out = content[pos[0] :]
                        pos[0] = len(content)
                    else:
                        out = content[pos[0] : nl].rstrip("\r")
                        pos[0] = nl + 1
                    return out
                if isinstance(fmt, (int, float)):
                    n = int(fmt)
                    out = content[pos[0] : pos[0] + n]
                    pos[0] += len(out)
                    return out
                out = content[pos[0] :]
                pos[0] = len(content)
                return out

            def _close(_self):
                pass

            return self.lua.table(read=_read, close=_close)

        def _py_exec(cmd: str) -> int:
            self.executed.append(str(cmd))
            return 0

        def _py_getenv(name: str):
            if name == "APPDATA":
                return r"C:\BalatroData\Roaming"
            return None

        g.io = self.lua.table(open=_py_open)
        g.os = self.lua.table(
            execute=_py_exec,
            getenv=_py_getenv,
            time=lambda: 1000,
            rename=lambda _a, _b: True,
            remove=lambda _a: True,
        )
        self.lua.execute(LUA_PATH.read_text(encoding="utf-8"))
        self.hud = g.BalatroFSD_HUD


class Win11ProcessCleanupAndWatchdogTest(unittest.TestCase):
    def test_fix2_prune_disconnected_clients_drops_closed_socket_and_watchdog_sees_zero(
        self,
    ) -> None:
        cli = _load_cli_module()
        receiver = PlayerViewStreamReceiver(host="127.0.0.1", port=0).start()
        self.addCleanup(receiver.close)

        peer = socket.create_connection(("127.0.0.1", receiver.port), timeout=1.0)
        # Accept connection on the receiver side.
        accepted = False
        for _ in range(50):
            receiver.poll(timeout=0.01)
            if receiver.active_client_count == 1:
                accepted = True
                break
        self.assertTrue(accepted, "expected receiver to accept loopback peer")
        self.assertEqual(receiver.active_client_count, 1)

        # Simulate Balatro closing while agent is paused (no poll() loop running).
        peer.close()
        remaining = 1
        for _ in range(50):
            remaining = receiver.prune_disconnected_clients()
            if remaining == 0:
                break
            time.sleep(0.01)
        self.assertEqual(remaining, 0)
        self.assertEqual(receiver.active_client_count, 0)

        # Reconnect a second peer, close it, and verify _probe_game_reachability prunes it.
        peer2 = socket.create_connection(("127.0.0.1", receiver.port), timeout=1.0)
        accepted2 = False
        for _ in range(50):
            receiver.poll(timeout=0.01)
            if receiver.active_client_count == 1:
                accepted2 = True
                break
        self.assertTrue(accepted2)
        peer2.close()
        time.sleep(0.02)

        # Force frame age past watchdog threshold so liveness depends on client count.
        receiver._last_frame_monotonic = time.monotonic() - (
            cli.GAME_CLOSED_WATCHDOG_S + 5.0
        )
        rpc_ok, exporter_ok = cli._probe_game_reachability(
            url="http://127.0.0.1:12346",
            state_source=STATE_SOURCE_EXPORTER,
            live_state_source=_DummyLiveSource(receiver),
            connect_probe=lambda _h, _p, _t: False,
        )
        self.assertFalse(rpc_ok)
        self.assertFalse(exporter_ok)
        self.assertEqual(receiver.active_client_count, 0)

    def test_fix3_round_eval_cached_replay_gated_by_active_client_and_flag(
        self,
    ) -> None:
        view = _make_round_eval_view()
        self.assertFalse(
            LiveStateSample(
                gamestate={"state": "ROUND_EVAL"},
                snapshot=None,
                mask=None,
                source=STATE_SOURCE_EXPORTER,
            ).cached_replay
        )

        # Connected client: replays cached round_eval view and marks cached_replay=True.
        alive_rx = _FakeRoundEvalReceiver([copy.deepcopy(view), None], alive=True)
        alive_source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            exporter_receive_timeout_s=0.0,
            fallback_to_balatrobot=False,
            receiver_factory=lambda _cfg: alive_rx,
        )
        first = alive_source.fetch()
        self.assertFalse(first.cached_replay)
        self.assertEqual(first.gamestate["state"], "ROUND_EVAL")

        replayed = alive_source.fetch()
        self.assertTrue(replayed.cached_replay)
        self.assertEqual(replayed.gamestate["state"], "ROUND_EVAL")
        self.assertGreaterEqual(alive_rx.prune_calls, 1)

        # Disconnected client: must NOT replay cached round_eval view.
        dead_rx = _FakeRoundEvalReceiver([copy.deepcopy(view), None], alive=True)
        dead_source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            exporter_receive_timeout_s=0.0,
            fallback_to_balatrobot=False,
            receiver_factory=lambda _cfg: dead_rx,
        )
        _ = dead_source.fetch()
        dead_rx.alive = False
        with self.assertRaises(LiveStateUnavailableError):
            dead_source.fetch()
        self.assertGreaterEqual(dead_rx.prune_calls, 1)

        # Agent must skip _watchdog_mark_reachable() on cached_replay=True.
        agent_src = AGENT_PATH.read_text(encoding="utf-8")
        self.assertIn('if not bool(getattr(state_sample, "cached_replay", False)):', agent_src)

    def test_fix4_skip_server_start_forwarded_by_hud_and_guarded_in_ps1(self) -> None:
        lua_src = LUA_PATH.read_text(encoding="utf-8")
        self.assertIn('"-SkipServerStart"', lua_src)

        ps_src = SYNC_PS1_PATH.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(ps_src)
        self.assertIn("[switch]$SkipServerStart", ps_src)
        self.assertIn("$script:SkipServerStart = [bool]$SkipServerStart", ps_src)

        ensure_fn = _extract_ps_function(ps_src, "Ensure-BalatroBotServer")
        skip_idx = ensure_fn.index("if ($script:SkipServerStart)")
        spawn_idx = ensure_fn.index('Start-Process -FilePath "uv"')
        self.assertLess(skip_idx, spawn_idx)
        self.assertIn("--wait-for-server", ensure_fn[skip_idx:spawn_idx])
        self.assertIn("return $false", ensure_fn[skip_idx:spawn_idx])

        if LuaRuntime is not None:
            mod_dir = r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
            repo_win = r"C:\repo\balatro-fsd"
            script_path = repo_win + r"\scripts\win11\sync_and_launch_live.ps1"
            cfg_path = mod_dir + r"\fsd_hud_config.json"
            harness = _FakeLuaHarness(
                files={
                    cfg_path: json.dumps({"repo_dir": repo_win, "auto_sync_launch": True}),
                    script_path: "# sync script",
                },
                mod_dir=mod_dir + "\\",
            )
            harness.hud.maybe_launch_auto_sync()
            log_text = harness.files.get(mod_dir + r"\fsd_hud_launch.log", "")
            self.assertIn("-SkipServerStart", log_text)
            self.assertEqual(len(harness.executed), 1)

    def test_fix1_legacy_wscript_run_vbs_without_repo_dir_is_skipped(self) -> None:
        if LuaRuntime is None:
            self.skipTest("lupa not installed")
        mod_dir = r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        cfg_path = mod_dir + r"\fsd_hud_config.json"
        vbs_path = mod_dir + r"\launch_agent.vbs"
        log_path = mod_dir + r"\fsd_hud_launch.log"

        # Legacy WScript.Shell.Run without Win32_Process must be refused.
        legacy_vbs = (
            'Set shell = CreateObject("WScript.Shell")\r\n'
            'shell.Run "pythonw.exe run_balatrobot_agent.py", 0, False\r\n'
        )
        legacy_harness = _FakeLuaHarness(
            files={
                cfg_path: json.dumps({"auto_launch": True}),
                vbs_path: legacy_vbs,
            },
            mod_dir=mod_dir + "\\",
        )
        legacy_harness.hud.launch_agent(True)
        self.assertEqual(legacy_harness.executed, [])
        log_text = legacy_harness.files.get(log_path, "")
        self.assertIn("skipping legacy launch_agent.vbs without repo_dir", log_text)
        self.assertIn("Win32_Process", log_text)

        # Detached Win32_Process.Create VBS without repo_dir must still execute.
        wmi_vbs = (
            'Set shell = CreateObject("WScript.Shell")\r\n'
            'Set wmi = GetObject("winmgmts:\\\\.\\root\\cimv2")\r\n'
            'Set processClass = wmi.Get("Win32_Process")\r\n'
            'Set outParams = processClass.ExecMethod_("Create", inParams)\r\n'
        )
        wmi_harness = _FakeLuaHarness(
            files={
                cfg_path: json.dumps({"auto_launch": True}),
                vbs_path: wmi_vbs,
            },
            mod_dir=mod_dir + "\\",
        )
        wmi_harness.hud.launch_agent(True)
        self.assertEqual(len(wmi_harness.executed), 1)
        self.assertIn("launch_agent.vbs", wmi_harness.executed[0])

    def test_round_eval_event_queue_settled_ignores_non_blocking_events(self) -> None:
        if LuaRuntime is None:
            self.skipTest("lupa not installed")
        lua_src = EXPORTER_LUA_PATH.read_text(encoding="utf-8")
        start_marker = "local function event_queue_settled(queue)"
        end_marker = "\nlocal function ui_has_cash_out_button(g)"
        start_idx = lua_src.index(start_marker)
        end_idx = lua_src.index(end_marker, start_idx)
        fn_src = lua_src[start_idx:end_idx]

        lua = LuaRuntime(unpack_returned_tuples=True)
        lua.execute(
            "local function is_table(v) return type(v) == 'table' end\n"
            + fn_src
            + "\n_event_queue_settled = event_queue_settled\n"
        )
        settled = lua.globals()._event_queue_settled

        # Non-blocking incomplete background/animation event must NOT block readiness.
        self.assertTrue(
            settled(lua.table(lua.table(complete=False, blocking=False)))
        )
        # Blocking incomplete event and default-blocking (nil) must still block.
        self.assertFalse(
            settled(lua.table(lua.table(complete=False, blocking=True)))
        )
        self.assertFalse(settled(lua.table(lua.table(complete=False))))
        # Mixed non-blocking + blocking must still block.
        self.assertFalse(
            settled(
                lua.table(
                    lua.table(complete=False, blocking=False),
                    lua.table(complete=False, blocking=True),
                )
            )
        )
        # Completed events and empty queues are settled.
        self.assertTrue(settled(lua.table(lua.table(complete=True))))
        self.assertTrue(settled(lua.table()))
        # Non-table queue or non-table event entry remains unsettled.
        self.assertFalse(settled(None))
        self.assertFalse(settled(lua.table("not-a-table")))

    def test_round_eval_not_ready_times_out_to_cash_out(self) -> None:
        cli = _load_cli_module()
        self.assertGreater(cli.ROUND_EVAL_READY_MAX_WAIT_S, 0.0)
        # Before timeout, round_eval_not_ready waits.
        self.assertEqual(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys=set(),
                exporter_round_eval_ready=False,
                now_round_eval=10.0 + cli.ROUND_EVAL_READY_MAX_WAIT_S - 0.1,
                round_eval_since=10.0,
            ),
            "round_eval_not_ready",
        )
        # At/after timeout, fall through to attempt CashOut.
        self.assertIsNone(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys=set(),
                exporter_round_eval_ready=False,
                now_round_eval=10.0 + cli.ROUND_EVAL_READY_MAX_WAIT_S,
                round_eval_since=10.0,
            )
        )
        # Already-sent guard still blocks duplicate CashOut after timeout.
        self.assertEqual(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys={(1, 1)},
                exporter_round_eval_ready=False,
                now_round_eval=10.0 + cli.ROUND_EVAL_READY_MAX_WAIT_S + 5.0,
                round_eval_since=10.0,
            ),
            "cash_out_already_sent",
        )
        # When exporter reports ready=True, proceed immediately.
        self.assertIsNone(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys=set(),
                exporter_round_eval_ready=True,
                now_round_eval=10.0,
                round_eval_since=10.0,
            )
        )
        # When exporter_round_eval_ready is None, preserve existing settle window.
        self.assertEqual(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys=set(),
                exporter_round_eval_ready=None,
                now_round_eval=10.0 + cli.ROUND_EVAL_CASH_OUT_SETTLE_S - 0.1,
                round_eval_since=10.0,
            ),
            "round_eval_settle_wait",
        )
        self.assertIsNone(
            cli._round_eval_cash_block_reason(
                cash_key=(1, 1),
                cash_out_sent_keys=set(),
                exporter_round_eval_ready=None,
                now_round_eval=10.0 + cli.ROUND_EVAL_CASH_OUT_SETTLE_S,
                round_eval_since=10.0,
            )
        )

    def test_cached_replay_watchdog_marks_reachable_only_when_client_alive(
        self,
    ) -> None:
        cli = _load_cli_module()
        now = [0.0]

        def _make_watchdog(rx: _FakeRoundEvalReceiver) -> Any:
            return cli.GameClosedWatchdog(
                probe_fn=lambda: (False, rx.alive),
                clock_fn=lambda: now[0],
                threshold_s=10.0,
                probe_interval_s=0.5,
            )

        # Alive exporter client: cached_replay=True marks reachable and prevents
        # false DISCONNECTED even when no fresh frame arrives past threshold_s.
        alive_rx = _FakeRoundEvalReceiver([], alive=True)
        alive_src = _DummyLiveSource(alive_rx)
        wd_alive = _make_watchdog(alive_rx)
        self.assertTrue(cli._exporter_receiver_has_live_client(alive_src))
        for t in (0.0, 4.0, 8.0, 12.0, 16.0):
            now[0] = t
            wd_alive.probe()
            if cli._exporter_receiver_has_live_client(alive_src):
                wd_alive.mark_reachable()
        self.assertFalse(wd_alive.closed)
        self.assertGreaterEqual(alive_rx.prune_calls, 1)

        # Disconnected exporter client: cached_replay=True must NOT mark reachable,
        # preserving game-closed exit when Balatro exits on round_eval.
        now[0] = 0.0
        dead_rx = _FakeRoundEvalReceiver([], alive=False)
        dead_src = _DummyLiveSource(dead_rx)
        wd_dead = _make_watchdog(dead_rx)
        self.assertFalse(cli._exporter_receiver_has_live_client(dead_src))
        for t in (0.0, 4.0, 8.0, 12.0):
            now[0] = t
            wd_dead.probe()
            if cli._exporter_receiver_has_live_client(dead_src):
                wd_dead.mark_reachable()
        self.assertTrue(wd_dead.closed)
        self.assertGreaterEqual(dead_rx.prune_calls, 1)


if __name__ == "__main__":
    unittest.main()
