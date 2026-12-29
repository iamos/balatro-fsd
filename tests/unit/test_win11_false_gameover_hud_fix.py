"""Regression tests for Win11 false game_over, HUD heartbeat/reload, overlap defaults,
auto-restart guards, game-closed watchdog, and round_eval cash-out latency."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.live_state_source import (
    LiveStateSource,
    exporter_game_over_is_nonterminal,
    exporter_view_to_gamestate,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _blinds,
    _hand_cards_from_fixture,
)
from tests.unit.test_lua_companion_exporter import (
    _load_exporter,
    _load_player_view_fixture,
    _lua_table,
    _make_g,
    _mock_card,
)
from tests.unit.test_win11_ante8_cashout_logging_fixes import _read_jsonl
from tests.unit.test_win11_live_autolaunch import (
    CONFIG_PATH,
    MOD_DIR,
    REPO_A,
    _run_hud_lua,
)
from tests.unit.test_win11_live_perf_fixes import (
    _hud_open_count,
    _hud_set_file,
    _load_hud_lua,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
HAS_LUPA = LuaRuntime is not None
_REAL_SLEEP = time.sleep


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class _StubPolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(self, snapshot: Any, mask: Any, **_kwargs: Any) -> ActionDecision:
        phase = snapshot.get("phase")
        action: list[Any] | None = None
        if phase == "blind_select" and mask.get("can_select_blind"):
            action = ["SelectBlind"]
        elif phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0]]
        elif phase == "shop" and mask.get("can_next_round"):
            action = ["NextRound"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.5,
            expected_score=100.0,
        )


def _make_state_rpc_handler(state_name: str, state_counts: dict[str, int]) -> Any:
    def handler(method: str, _params: dict[str, Any]) -> Any:
        if method == "health":
            return {"status": "ok"}
        if method == "gamestate":
            return _base_gamestate(state=state_name)
        if method in state_counts:
            state_counts[method] += 1
            return {"ok": True}
        return {"ok": True}

    return handler


class _QueueStateSource:
    def __init__(self, samples: list[Any], state_source: str = "exporter") -> None:
        self.samples = list(samples)
        self.index = 0
        self.state_source = state_source
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = False
        self.client = None

    def fetch(self) -> Any:
        if self.index < len(self.samples):
            sample = self.samples[self.index]
            self.index += 1
            return sample
        if self.samples:
            return self.samples[-1]
        raise AssertionError("no queued state sample")

    def close(self) -> None:
        pass


class _FakeRPCClient:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.calls: list[tuple[str, Any]] = []

    def check_health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        self.calls.append(("gamestate", None))
        return _base_gamestate(state="SHOP")

    def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
        self.calls.append((method, params))
        return {"ok": True}


def _run_agent_with_cli(
    cli: Any,
    *,
    handler: Any | None = None,
    client_factory: Any | None = None,
    patch_cli: Any | None = None,
    extra_args: list[str] | None = None,
    max_steps: int = 1,
    policy_cls: Any = None,
    mode: str = "auto",
    auto_log: bool = False,
) -> tuple[int, str, Any]:
    fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
    fake_policy_module.TokenTransformerPolicy = policy_cls or _StubPolicy  # type: ignore[attr-defined]
    server = None
    if handler is not None:
        server = MockBalatrobotServer(handler)
    default_client = _FakeRPCClient()
    stdout = io.StringIO()
    stderr = io.StringIO()
    stack = contextlib.ExitStack()
    stack.enter_context(
        mock.patch.dict(
            sys.modules,
            {"balatro_fsd.strategy.rl_policy": fake_policy_module},
        )
    )
    stack.enter_context(contextlib.redirect_stdout(stdout))
    stack.enter_context(contextlib.redirect_stderr(stderr))
    if client_factory is not None:
        stack.enter_context(
            mock.patch.object(cli, "BalatroBotRPCClient", client_factory)
        )
    elif handler is None:
        stack.enter_context(
            mock.patch.object(
                cli,
                "BalatroBotRPCClient",
                lambda *_a, **_k: default_client,
            )
        )
    if patch_cli is not None:
        patch_cli(stack, cli)
    argv = [
        "--checkpoint",
        "dummy.pt",
        "--url",
        server.url if server is not None else "http://127.0.0.1:1",
        "--device",
        "cpu",
        "--mode",
        mode,
        "--delay-ms",
        "0",
        "--timeout-s",
        "2.0",
        "--max-steps",
        str(max_steps),
    ]
    if not auto_log:
        argv.append("--no-auto-log-rotate")
    if extra_args:
        argv.extend(extra_args)
    try:
        code = cli.run_agent(argv)
    finally:
        stack.close()
        if server is not None:
            server.close()
    return code, stdout.getvalue() + stderr.getvalue(), default_client


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class ExporterTransientPhaseFixTest(unittest.TestCase):
    def test_transient_states_never_emit_game_over_and_only_real_terminal_does(self) -> None:
        lua, exporter = _load_exporter()
        transient_states = (
            "HAND_PLAYED",
            "DRAW_TO_HAND",
            "NEW_ROUND",
            "PLAY_TAROT",
            "MENU",
            "UNKNOWN",
        )
        for idx, name in enumerate(transient_states):
            for hands_left in (3, 2, 1):
                exporter.reset()
                g = _make_g(
                    "selecting_hand",
                    current_round={"hands_left": hands_left},
                    hand=[],
                    deck=[],
                )
                # Establish last active phase = selecting_hand.
                lua.globals().G = _lua_table(lua, g)
                base_view = json.loads(exporter.export_json())
                self.assertEqual(base_view["phase"], "selecting_hand")
                g["STATES"][name] = 900 + idx
                g["STATE"] = 900 + idx
                lua.globals().G = _lua_table(lua, g)
                view = json.loads(exporter.export_json())
                self.assertNotEqual(view["phase"], "game_over", name)
                self.assertEqual(view["phase"], "selecting_hand", name)
                self.assertIs(view["fsd_meta"]["terminal_state"], False, name)
                self.assertEqual(view["current_round"]["hands_left"], hands_left)

        # Unrecognized numeric state also maps to safe active phase.
        exporter.reset()
        g_unknown = _make_g("selecting_hand", current_round={"hands_left": 2}, deck=[])
        g_unknown["STATE"] = 424242
        lua.globals().G = _lua_table(lua, g_unknown)
        view_unknown = json.loads(exporter.export_json())
        self.assertNotEqual(view_unknown["phase"], "game_over")
        self.assertIs(view_unknown["fsd_meta"]["terminal_state"], False)

        # Real GAME_OVER maps game_over with terminal_state true.
        exporter.reset()
        g_over = _make_g(
            "game_over",
            current_round={"hands_left": 0},
            game_overrides={"chips": 10},
            deck=[],
        )
        lua.globals().G = _lua_table(lua, g_over)
        view_over = json.loads(exporter.export_json())
        self.assertEqual(view_over["phase"], "game_over")
        self.assertIs(view_over["fsd_meta"]["terminal_state"], True)

    def test_false_game_over_view_is_rejected_by_translation_paths(self) -> None:
        view = copy.deepcopy(_load_player_view_fixture())
        view["phase"] = "game_over"
        view["current_round"]["hands_left"] = 2
        view["fsd_meta"] = {"terminal_state": False}
        self.assertTrue(exporter_game_over_is_nonterminal(view))
        gs = exporter_view_to_gamestate(view, {"won": False, "hands_left": 2})
        self.assertNotEqual(gs["state"], "GAME_OVER")
        self.assertNotEqual(gs["phase"], "game_over")

        # Explicit terminal marker false rejects even without hands_left.
        marker = copy.deepcopy(_load_player_view_fixture())
        marker["phase"] = "game_over"
        marker["current_round"]["hands_left"] = 0
        marker["fsd_meta"] = {"terminal_state": False}
        self.assertTrue(exporter_game_over_is_nonterminal(marker))
        self.assertNotEqual(
            exporter_view_to_gamestate(marker, {"won": False, "hands_left": 0})[
                "state"
            ],
            "GAME_OVER",
        )

        # Genuine terminal view accepted.
        genuine = copy.deepcopy(_load_player_view_fixture())
        genuine["phase"] = "game_over"
        genuine["current_round"]["hands_left"] = 0
        genuine["game"]["chips"] = 10
        genuine["fsd_meta"] = {"terminal_state": True}
        self.assertFalse(exporter_game_over_is_nonterminal(genuine))
        gs_genuine = exporter_view_to_gamestate(
            genuine, {"won": False, "hands_left": 0}
        )
        self.assertEqual(gs_genuine["state"], "GAME_OVER")
        self.assertEqual(gs_genuine["phase"], "game_over")

    def test_draw_to_hand_after_actions_in_agent_no_false_loss_split(self) -> None:
        lua, exporter = _load_exporter()
        small = _mock_card(
            "c_base",
            sort_id=10,
            set_name="Default",
            suit="Hearts",
            rank="Ace",
            card_key="H_A",
        )
        blind = {
            "config": {
                "blind": {
                    "key": "bl_small",
                    "name": "Small Blind",
                    "mult": 1,
                    "dollars": 3,
                }
            },
            "chips": 300,
            "mult": 1,
            "dollars": 3,
            "boss": False,
            "disabled": False,
        }

        def base_view(
            phase: str, hands_left: int, *, hand: list[Any] | None = None
        ) -> dict[str, Any]:
            g = _make_g(
                phase,
                current_round={"hands_left": hands_left, "discards_left": 4},
                hand=hand or [],
                blind=blind if phase == "selecting_hand" else None,
                deck=[],
            )
            lua.globals().G = _lua_table(lua, g)
            return json.loads(exporter.export_json())

        def false_transient(template: dict[str, Any], hands_left: int) -> dict[str, Any]:
            item = copy.deepcopy(template)
            item["phase"] = "game_over"
            item["current_round"]["hands_left"] = hands_left
            item["hand"] = []
            item["fsd_meta"] = {
                "phase_ready": False,
                "anim_idle": False,
                "terminal_state": False,
            }
            return item

        blind_view = base_view("blind_select", 4)
        select_view = base_view("selecting_hand", 3, hand=[small])
        select_view2 = base_view("selecting_hand", 2, hand=[small])
        frames = [
            blind_view,
            false_transient(blind_view, 4),
            select_view,
            false_transient(select_view, 3),
            select_view2,
            false_transient(select_view2, 2),
            false_transient(select_view2, 1),
        ]
        genuine = copy.deepcopy(select_view)
        genuine["phase"] = "game_over"
        genuine["hand"] = []
        genuine["current_round"]["hands_left"] = 0
        genuine["game"]["chips"] = 0
        genuine["run"]["won"] = False
        genuine["fsd_meta"] = {
            "phase_ready": False,
            "anim_idle": False,
            "terminal_state": True,
        }
        frames.extend([genuine, copy.deepcopy(genuine)])

        class _FrameReceiver:
            def __init__(self, queued: list[dict[str, Any]]) -> None:
                self.frames = list(queued)
                self.port = 47830
                self.last_source = "tcp"

            def start(self) -> _FrameReceiver:
                return self

            def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
                del timeout
                return self.frames.pop(0) if self.frames else None

            def close(self) -> None:
                pass

        live_source = LiveStateSource(
            state_source="exporter",
            exporter_port=0,
            fallback_to_balatrobot=False,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: _FrameReceiver(frames),
        )
        self.addCleanup(live_source.close)
        samples = [live_source.fetch() for _ in frames]
        for sample, raw_frame in zip(samples[:7], frames[:7], strict=True):
            if raw_frame.get("phase") == "game_over":
                self.assertNotEqual(sample.gamestate["state"], "GAME_OVER")
                self.assertNotEqual(sample.snapshot["phase"], "game_over")
        self.assertEqual(samples[7].snapshot["phase"], "game_over")
        self.assertEqual(samples[7].gamestate["state"], "GAME_OVER")
        self.assertEqual(samples[8].snapshot["phase"], "game_over")

        class _SelectThenActionPolicy(_StubPolicy):
            selecting_calls = 0

            def decide(self, snapshot: Any, mask: Any, **kwargs: Any) -> ActionDecision:
                if snapshot.get("phase") == "selecting_hand" and snapshot.get("hand"):
                    if _SelectThenActionPolicy.selecting_calls == 0 and mask.get(
                        "can_discard"
                    ):
                        _SelectThenActionPolicy.selecting_calls += 1
                        action: list[Any] | None = ["Discard", [0]]
                    elif mask.get("can_play_hand"):
                        _SelectThenActionPolicy.selecting_calls += 1
                        action = ["PlayHand", [0]]
                    else:
                        action = None
                    return ActionDecision(
                        schema_version="1.0.0",
                        mode=OperationMode.FSD,
                        should_execute=True,
                        action=action,
                        proposals=[],
                        p_win=0.5,
                        expected_score=100.0,
                    )
                return super().decide(snapshot, mask, **kwargs)

        _SelectThenActionPolicy.selecting_calls = 0
        cli = _load_cli_module()
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            fake_client = _FakeRPCClient()

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(
                        mod,
                        "LiveStateSource",
                        lambda *_a, **_k: _QueueStateSource(samples, "exporter"),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod,
                        "BalatroBotRPCClient",
                        lambda *_a, **_k: fake_client,
                    )
                )
                stack.enter_context(
                    mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(True, True)
                    )
                )
                stack.enter_context(
                    mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", log_dir)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                client_factory=fake_client,
                patch_cli=patch_cli,
                extra_args=["--state-source", "exporter"],
                max_steps=len(samples),
                policy_cls=_SelectThenActionPolicy,
                auto_log=True,
            )
            self.assertEqual(code, 0, combined)
            self.assertNotIn("UNSUPPORTED", combined)
            self.assertEqual(combined.count("loss detected"), 1, combined)
            methods = [method for method, _params in fake_client.calls]
            self.assertIn("discard", methods, fake_client.calls)
            self.assertIn("play", methods, fake_client.calls)
            self.assertIn("select", methods, fake_client.calls)
            files = sorted(log_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, [p.name for p in files])
            self.assertTrue(all(p.stat().st_size > 0 for p in files))
            records = _read_jsonl(files[0])
            outcomes = [r for r in records if r.get("event") == "game_over"]
            self.assertEqual(len(outcomes), 1, records)
            self.assertEqual(outcomes[0]["result"], "LOSS")
            self.assertEqual(outcomes[0]["action"], "RUN_LOSS")


class LauncherOverlapDefaultsTest(unittest.TestCase):
    def test_start_ps1_exporter_defaults_live_overlap_pimc(self) -> None:
        from tests.unit.test_win11_live_autolaunch import _assert_ps_delimiters_balanced

        text = (
            REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1"
        ).read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(text)
        self.assertIn('[string]$StateSource = "exporter"', text)
        self.assertIn("[int]$ExporterPort = 47830", text)
        self.assertIn("[switch]$NoLiveOverlapPimc", text)
        self.assertIn('if ($StateSource -eq "exporter")', text)
        self.assertIn("if (-not $NoLiveOverlapPimc)", text)
        self.assertIn('$AgentArgs += "--live-overlap-pimc"', text)
        self.assertIn('$AgentArgs += "--no-auto-restart"', text)

        sync_text = (
            REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        ).read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(sync_text)
        self.assertIn("--live-overlap-pimc", sync_text)

    def test_hud_vbs_and_direct_launch_include_exporter_live_overlap(self) -> None:
        cfg = {
            "repo_dir": REPO_A,
            "pythonw_exe": "pythonw.exe",
            "checkpoint": "ckpt.pt",
            "url": "http://127.0.0.1:12346",
            "device": "cpu",
            "delay_ms": 400,
            "deck": "RED",
            "stake": "WHITE",
            "auto_launch": False,
            "auto_sync_launch": False,
            "state_source": "exporter",
            "exporter_port": 47830,
            "auto_restart": False,
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={CONFIG_PATH: json.dumps(cfg)},
            windows=True,
        )
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        launches = [
            str(res["lua"].globals().MOCK_LAUNCHES[i])
            for i in range(1, len(res["lua"].globals().MOCK_LAUNCHES) + 1)
        ]
        self.assertEqual(len(launches), 1, res)
        direct = launches[0]
        self.assertIn("wscript.exe //B //Nologo", direct)
        self.assertIn("launch_agent_direct.vbs", direct)
        helper_path = MOD_DIR + r"\launch_agent_direct.vbs"
        logs_table = res["lua"].globals().MOCK_LOGS
        entries = logs_table[helper_path]
        helper_text = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        self.assertIn("Win32_Process", helper_text)
        self.assertIn("ShowWindow = 0", helper_text)
        for needle in (
            "--state-source exporter",
            "--exporter-port 47830",
            "--no-auto-restart",
            "--live-overlap-pimc",
        ):
            self.assertIn(needle, helper_text)
        # VBS builder path too.
        vbs_path = MOD_DIR + r"\launch_agent.vbs"
        res_vbs = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(cfg),
                vbs_path: "Option Explicit\r\n' stale\r\n",
            },
            windows=True,
        )
        res_vbs["lua"].eval(
            "function() return BalatroFSD_HUD.launch_agent(true) end"
        )()
        entries = res_vbs["lua"].globals().MOCK_LOGS[vbs_path]
        vbs_text = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        for needle in (
            "--state-source exporter",
            "--exporter-port 47830",
            "--no-auto-restart",
            "--live-overlap-pimc",
        ):
            self.assertIn(needle, vbs_text)

    def test_setup_zero_shell_vbs_exporter_defaults_live_overlap(self) -> None:
        import importlib.util

        path = REPO / "scripts" / "win11" / "setup_zero_shell.py"
        spec = importlib.util.spec_from_file_location("setup_zero_hotfix", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cfg = mod.build_hud_config(REPO, auto_restart=False)
        self.assertTrue(cfg["live_overlap_pimc"])
        vbs = mod.build_launch_vbs(
            cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        for needle in (
            "--state-source exporter",
            "--exporter-port 47830",
            "--no-auto-restart",
            "--live-overlap-pimc",
        ):
            self.assertIn(needle, vbs)
        cfg_off = mod.build_hud_config(REPO, live_overlap_pimc=False)
        vbs_off = mod.build_launch_vbs(
            cfg_off, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertNotIn("--live-overlap-pimc", vbs_off)


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudRefreshAndDisplayFixTest(unittest.TestCase):
    def test_hud_forced_reload_same_size_mtime_and_modern_display_no_ghost(self) -> None:
        lua = _load_hud_lua()
        path = "M:/hud/fsd_hud_state.json"
        now = int(time.time())
        state1 = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": now,
                "p_win": 0.62,
                "wins": 3,
                "losses": 2,
                "ante": 4,
                "round": 7,
                "step": 1,
                "state_source": "exporter",
                "pacing_mode": "turbo",
                "overlap_pimc_status": "on",
                "overlap_pimc_active": True,
                "review_status": "reviewing",
                "action_label": "GhostAction",
                "recent_actions": ["GhostAction"],
            }
        )
        state2 = json.dumps(
            {
                "status": "RUNNING",
                "updated_at": now,
                "p_win": 0.63,
                "wins": 3,
                "losses": 2,
                "ante": 4,
                "round": 7,
                "step": 2,
                "state_source": "exporter",
                "pacing_mode": "turbo",
                "overlap_pimc_status": "on",
                "overlap_pimc_active": True,
                "review_status": "reviewing",
                "action_label": "GhostAction",
                "recent_actions": ["GhostAction"],
            }
        )
        self.assertEqual(len(state1), len(state2))
        _hud_set_file(lua, path, state1, modtime=100.0)
        lua.globals().MOCK_TIME = 10.0
        lua.execute("BalatroFSD_HUD._last_poll_t = -1; love.update(0.016)")
        self.assertEqual(_hud_open_count(lua, path), 1)
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.status), "RUNNING")

        # Same mtime AND same size, but after the periodic forced reload window
        # (>1s) the updated payload must be re-read.
        _hud_set_file(lua, path, state2, modtime=100.0, size=len(state1))
        lua.globals().MOCK_TIME = 11.1
        lua.execute("love.update(0.016)")
        self.assertEqual(_hud_open_count(lua, path), 2)
        self.assertAlmostEqual(
            float(lua.globals().BalatroFSD_HUD.state.p_win), 0.63, places=2
        )
        self.assertEqual(int(lua.globals().BalatroFSD_HUD.state.step), 2)
        self.assertEqual(
            str(lua.globals().BalatroFSD_HUD.state.state_source), "exporter"
        )
        self.assertEqual(str(lua.globals().BalatroFSD_HUD.state.pacing_mode), "turbo")
        self.assertIs(lua.globals().BalatroFSD_HUD.state.overlap_pimc_active, True)

        lines = lua.eval(
            "function() local d = BalatroFSD_HUD._build_display_lines(); "
            "return d.status_line, d.pwin_str, d.meta_line, d.source_line, "
            "d.shortcuts, d.compact_txt end"
        )()
        joined = "\n".join(str(item) for item in lines)
        for needle in (
            "RUNNING",
            "검토 중",
            "Win 63%",
            "Pacing Turbo",
            "W3/L2",
            "A4 R7",
            "Source Exporter",
            "Overlap PIMC ON",
            "[F6]",
            "[F8]",
        ):
            self.assertIn(needle, joined, joined)
        self.assertNotIn("GhostAction", joined)

        source = (
            REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        ).read_text(encoding="utf-8")
        draw_block = source[
            source.index("local function draw_hud()") : source.index(
                "local function handle_keypressed"
            )
        ]
        self.assertNotIn("recent_actions", draw_block)
        self.assertNotIn("action_label", draw_block)


class AutoRestartMenusAndWatchdogTest(unittest.TestCase):
    def test_auto_restart_false_menu_splash_game_over_zero_start_menu(self) -> None:
        cli = _load_cli_module()
        for state in ("MENU", "SPLASH", "GAME_OVER"):
            counts = {"start": 0, "menu": 0}
            handler = _make_state_rpc_handler(state, counts)

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                handler=handler,
                patch_cli=patch_cli,
                max_steps=3,
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(counts, {"start": 0, "menu": 0}, (state, combined))
            if state == "SPLASH":
                self.assertNotIn("unsupported gamestate phase", combined)
            self.assertIn("WAITING_FOR_RUN", combined)

    def test_auto_restart_true_viewed_back_failure_bounded_no_menu_loop(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        cli = _load_cli_module()
        menu_calls = {"n": 0}
        start_calls = {"n": 0}
        started = {"menu": False}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_calls["n"] += 1
                started["menu"] = True
                return {"ok": True}
            if method == "gamestate":
                if started["menu"]:
                    return {"state": "MENU"}
                return _base_gamestate(state="GAME_OVER", blinds=_blinds(small_status="CURRENT"))
            if method == "start":
                start_calls["n"] += 1
                raise _MockRPCError(
                    -32000,
                    "attempt to index a nil value (field 'viewed_back')",
                    "INTERNAL_ERROR",
                )
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        code, combined, _ = _run_agent_with_cli(
            cli,
            handler=handler,
            patch_cli=patch_cli,
            max_steps=12,
            extra_args=[
                "--auto-restart",
                "--restart-start-error-max-retries",
                "2",
                "--restart-retry-base-s",
                "0.0001",
                "--restart-retry-max-s",
                "0.0002",
                "--restart-delay-s",
                "0",
                "--menu-wait-s",
                "0.2",
                "--menu-poll-s",
                "0",
                "--menu-stable-polls",
                "1",
                "--menu-cooldown-s",
                "0",
                "--post-start-cooldown-s",
                "0",
                "--deck",
                "RED",
                "--stake",
                "WHITE",
            ],
        )
        self.assertEqual(code, 0, combined)
        self.assertEqual(start_calls["n"], 2, combined)
        self.assertEqual(menu_calls["n"], 1, combined)
        self.assertIn("auto-restart suspended", combined)

    def test_watchdog_class_10s_both_unreachable_brief_does_not_close(self) -> None:
        cli = _load_cli_module()
        now = [100.0]
        result = [(False, False)]
        wd = cli.GameClosedWatchdog(
            probe_fn=lambda: result[0],
            clock_fn=lambda: now[0],
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        now[0] = 109.9
        self.assertFalse(wd.is_closed(force=True))
        now[0] = 110.0
        self.assertTrue(wd.is_closed(force=True))

        # Brief <10s unreachable then recovery resets the timer.
        now2 = [200.0]
        result2 = [(False, False)]
        wd2 = cli.GameClosedWatchdog(
            probe_fn=lambda: result2[0],
            clock_fn=lambda: now2[0],
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        now2[0] = 205.0
        self.assertFalse(wd2.is_closed(force=True))
        result2[0] = (True, False)
        now2[0] = 206.0
        self.assertFalse(wd2.is_closed(force=True))
        result2[0] = (False, False)
        now2[0] = 211.0
        self.assertFalse(wd2.is_closed(force=True))

        # Exporter alive + RPC down never counts as both-unreachable.
        result3 = [(False, True)]
        wd3 = cli.GameClosedWatchdog(
            probe_fn=lambda: result3[0],
            clock_fn=lambda: 500.0,
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        self.assertFalse(wd3.is_closed(force=True))

    def test_watchdog_agent_exits_zero_releases_lock_and_final_hud(self) -> None:
        cli = _load_cli_module()

        class _DeadRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                raise cli.BalatroBotTransportError("Connection refused (WinError 10061)")

            def call(self, *_a: Any, **_k: Any) -> Any:
                raise cli.BalatroBotTransportError("Connection refused")

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            hud_dir = Path(tmp) / "hud"
            writes: list[dict[str, Any]] = []
            real_write = cli.write_hud_state

            def record_write(path: Any, payload: dict[str, Any]) -> None:
                writes.append(dict(payload))
                real_write(path, payload)

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "BalatroBotRPCClient", _DeadRPC)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(False, False)
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod.time,
                        "sleep",
                        side_effect=lambda s: _REAL_SLEEP(min(float(s), 0.01)),
                    )
                )
                stack.enter_context(
                    mock.patch.object(mod, "write_hud_state", side_effect=record_write)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=0,
                extra_args=[
                    "--single-instance-lock",
                    str(lock_path),
                    "--hud-dir",
                    str(hud_dir),
                    "--game-closed-watchdog-s",
                    "0.15",
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("game closed detected", combined)
            self.assertFalse(lock_path.exists())
            self.assertTrue(writes)
            self.assertEqual(writes[-1]["status"], "DISCONNECTED")
            self.assertEqual(
                sum(1 for p in writes if p.get("status") == "DISCONNECTED"), 1
            )
            final = json.loads((hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(final["status"], "DISCONNECTED")

    def test_watchdog_brief_transport_errors_do_not_exit(self) -> None:
        cli = _load_cli_module()
        gamestate_calls = {"n": 0}

        class _FlakyRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                gamestate_calls["n"] += 1
                if gamestate_calls["n"] <= 2:
                    raise cli.BalatroBotTransportError("Connection refused")
                return _base_gamestate(state="SHOP")

            def call(self, *_a: Any, **_k: Any) -> Any:
                return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(mock.patch.object(mod, "BalatroBotRPCClient", _FlakyRPC))
            stack.enter_context(
                mock.patch.object(
                    mod, "_probe_game_reachability", return_value=(False, False)
                )
            )
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        code, combined, _ = _run_agent_with_cli(
            cli,
            patch_cli=patch_cli,
            max_steps=3,
        )
        self.assertEqual(code, 0, combined)
        self.assertNotIn("game closed detected", combined)
        self.assertGreaterEqual(gamestate_calls["n"], 3)


class HudBackgroundHeartbeatTest(unittest.TestCase):
    def test_background_thread_heartbeat_during_action_and_final_disconnect(self) -> None:
        cli = _load_cli_module()
        hand_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )

        class _BlockingRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return copy.deepcopy(hand_gs)

            def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
                if method == "play":
                    _REAL_SLEEP(0.22)
                return {"ok": True}

        writes: list[tuple[float, str]] = []

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(mock.patch.object(mod, "HUD_BACKGROUND_HEARTBEAT_S", 0.04))
            stack.enter_context(mock.patch.object(mod, "BalatroBotRPCClient", _BlockingRPC))
            stack.enter_context(
                mock.patch.object(
                    mod, "_probe_game_reachability", return_value=(True, True)
                )
            )
            stack.enter_context(
                mock.patch.object(
                    mod.time,
                    "sleep",
                    side_effect=lambda s: _REAL_SLEEP(min(float(s), 0.002)),
                )
            )
            real_write = mod.write_hud_state

            def record(path: Any, payload: dict[str, Any]) -> None:
                writes.append((time.monotonic(), str(payload.get("status"))))
                real_write(path, payload)

            stack.enter_context(mock.patch.object(mod, "write_hud_state", side_effect=record))

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "hud"
            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=1,
                extra_args=["--hud-dir", str(hud_dir)],
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(writes[-1][1], "DISCONNECTED")
            self.assertEqual(
                sum(1 for _t, status in writes if status == "DISCONNECTED"), 1
            )
            animating = [t for t, status in writes if status == "ANIMATING"]
            self.assertGreaterEqual(len(animating), 2, writes)
            self.assertGreaterEqual(animating[-1] - animating[0], 0.04, writes)
            self.assertTrue(
                not any(
                    t.name == "fsd-hud-heartbeat" and t.is_alive()
                    for t in threading.enumerate()
                )
            )
            final = json.loads((hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(final["status"], "DISCONNECTED")
            for key in (
                "state_source",
                "pacing_mode",
                "pacing",
                "overlap_pimc_status",
                "overlap_pimc_active",
            ):
                self.assertIn(key, final)


class RoundEvalCashOutFastPathTest(unittest.TestCase):
    def test_round_eval_cached_public_view_avoids_one_second_blocking_wait(self) -> None:
        view = copy.deepcopy(_load_player_view_fixture())
        view["phase"] = "round_eval"
        view["shop"] = None
        view["current_round"]["cash_out"] = 12
        view["round_eval_ready"] = True

        class _SlowEmptyReceiver:
            def __init__(self, frames: list[dict[str, Any]]) -> None:
                self.frames = list(frames)
                self.port = 47830
                self.last_source = "tcp"
                self.timeouts: list[float] = []

            def start(self) -> _SlowEmptyReceiver:
                return self

            def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
                self.timeouts.append(float(timeout))
                if self.frames:
                    return self.frames.pop(0)
                if timeout > 0.0:
                    time.sleep(timeout)
                return None

            def close(self) -> None:
                pass

        class _Client:
            def gamestate(self) -> dict[str, Any]:
                return {"state": "ROUND_EVAL"}

        receiver = _SlowEmptyReceiver([view])
        source = LiveStateSource(
            state_source="exporter",
            client=_Client(),
            exporter_port=0,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, "exporter")
        self.assertEqual(first.snapshot["phase"], "round_eval")
        start = time.monotonic()
        second = source.fetch()
        elapsed = time.monotonic() - start
        self.assertEqual(second.source, "exporter")
        self.assertEqual(second.snapshot["phase"], "round_eval")
        self.assertLess(elapsed, 0.35, receiver.timeouts)
        self.assertTrue(all(t <= 0.05 for t in receiver.timeouts[1:]))


if __name__ == "__main__":
    unittest.main()
