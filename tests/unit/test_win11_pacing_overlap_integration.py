"""Integrated Windows 11 pacing / fsd_meta / overlap-PIMC / launcher tests (CPU-only)."""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.live_state_source import (
    LiveStateSample,
    LiveStateSource,
    exporter_view_to_gamestate,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    extract_fsd_meta,
    sanitize_public_player_view,
)
from balatro_fsd.live.overlap_scheduler import resolve_pacing_mode
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    StateTranslator,
    _base_gamestate,
    _blinds,
)
from tests.unit.test_lua_companion_exporter import (
    _configure,
    _load_exporter,
    _lua_table,
    _make_g,
)
from tests.unit.test_win11_ante8_cashout_logging_fixes import (
    _load_cli_module,
    _read_jsonl,
)
from tests.unit.test_win11_live_autolaunch import (
    CONFIG_PATH,
    HUD_LOG_PATH,
    MOD_DIR,
    REPO_A,
    _assert_ps_delimiters_balanced,
    _extract_ps_function,
    _run_hud_lua,
    _script_path,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None
REPO = Path(__file__).resolve().parents[2]
PLAYER_VIEW_SHOP = REPO / "tests" / "fixtures" / "player_view" / "player_view_shop.json"


def _load_shop_view() -> dict[str, Any]:
    return json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))


class FsdMetaPropagationTest(unittest.TestCase):
    def _fsd_meta(self, **overrides: Any) -> dict[str, Any]:
        meta = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-abc123",
            "pacing_mode_override": "turbo",
            "state_complete": True,
            "controller_locked": False,
            "queues_base_len": 0,
            "queues_main_len": 0,
            "queues_other_len": 0,
            "queues_pending_n": 0,
            "pack_cards_n": 0,
            "shop_jokers_n": 2,
            "shop_vouchers_n": 0,
            "shop_booster_n": 2,
            "hand_cards_n": 0,
            "joker_cards_n": 0,
            "round_eval_ready": False,
        }
        meta.update(overrides)
        return meta

    def test_adapter_extracts_only_public_fsd_meta_and_sanitizes_view(self) -> None:
        view = _load_shop_view()
        view["fsd_meta"] = self._fsd_meta()
        view["fsd_meta"]["hidden_secret"] = "must-drop"
        view["fsd_meta"]["nested"] = {"hidden": [1, 2]}
        view["fsd_meta"]["nan_field"] = float("nan")
        extracted = extract_fsd_meta(view)
        assert extracted is not None
        self.assertNotIn("hidden_secret", extracted)
        self.assertNotIn("nested", extracted)
        self.assertNotIn("nan_field", extracted)
        self.assertIs(extracted["phase_ready"], True)
        self.assertIs(extracted["anim_idle"], False)
        self.assertEqual(extracted["state_fingerprint"], "fp-abc123")
        self.assertEqual(extracted["pacing_mode_override"], "turbo")
        self.assertIsNone(extract_fsd_meta({"phase": "shop"}))
        self.assertIsNone(extract_fsd_meta({"fsd_meta": "invalid"}))

        sanitized = sanitize_public_player_view(view)
        for key in ("fsd_meta", "round_eval_ready", "win_verified"):
            self.assertNotIn(key, sanitized)
        self.assertEqual(sanitized["format"], "jackdaw.player_view/1")
        snapshot, mask = PlayerViewAdapter(strict=False).translate(view)
        self.assertEqual(snapshot["phase"], "shop")
        self.assertEqual(mask["phase"], "shop")

    def test_live_state_source_propagates_fsd_meta_and_fallback_none(self) -> None:
        class _Receiver:
            def __init__(self, frames: list[dict[str, Any] | None]) -> None:
                self.frames = list(frames)
                self.port = 47830
                self.last_source = "tcp"

            def start(self) -> _Receiver:
                return self

            def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
                del timeout
                return self.frames.pop(0) if self.frames else None

            def close(self) -> None:
                pass

        class _Client:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                return {"state": "SHOP"}

        view = _load_shop_view()
        view["fsd_meta"] = self._fsd_meta()
        receiver = _Receiver([view, None])
        client = _Client()
        source = LiveStateSource(
            state_source="exporter",
            client=client,
            exporter_port=0,
            exporter_receive_timeout_s=0.1,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg: receiver,
            validate_exporter_freshness=False,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, "exporter")
        self.assertFalse(sample.fallback_used)
        self.assertIsNotNone(sample.fsd_meta)
        assert sample.fsd_meta is not None
        self.assertEqual(sample.fsd_meta["state_fingerprint"], "fp-abc123")
        self.assertEqual(sample.fsd_meta["pacing_mode_override"], "turbo")
        self.assertTrue(sample.fsd_meta["phase_ready"])
        self.assertIn("fsd_meta", sample.player_view or {})

        fallback = source.fetch()
        self.assertEqual(fallback.source, "balatrobot")
        self.assertTrue(fallback.fallback_used)
        self.assertIsNone(fallback.fsd_meta)
        self.assertIsNone(fallback.player_view)
        self.assertEqual(client.calls, ["gamestate"])

        rpc_source = LiveStateSource(
            state_source="balatrobot",
            client=client,
        )
        self.addCleanup(rpc_source.close)
        rpc_sample = rpc_source.fetch()
        self.assertEqual(rpc_sample.source, "balatrobot")
        self.assertIsNone(rpc_sample.fsd_meta)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_exporter_lua_fsd_meta_and_hud_pacing_override_roundtrip(self) -> None:
        lua, exporter = _load_exporter()
        tmp = Path(tempfile.mkdtemp(prefix="fsd_meta_lua_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        control = tmp / "fsd_hud_control.json"
        control.write_text('{"pacing":"turbo","paused":false,"seq":1}', encoding="utf-8")
        _configure(
            lua,
            exporter,
            {
                "fallback_path": str(tmp / "pv.json"),
                "hud_control_path": str(control),
                "min_push_interval_s": 0.0,
            },
        )
        g = _make_g("shop", deck=[])
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        self.assertIn("fsd_meta", view)
        meta = view["fsd_meta"]
        for key in (
            "phase_ready",
            "anim_idle",
            "state_fingerprint",
            "pacing_mode_override",
            "state_complete",
            "controller_locked",
            "queues_pending_n",
            "round_eval_ready",
        ):
            self.assertIn(key, meta)
        self.assertEqual(meta["pacing_mode_override"], "turbo")
        self.assertIsInstance(meta["state_fingerprint"], str)
        self.assertGreaterEqual(len(meta["state_fingerprint"]), 16)
        self.assertIn("round_eval_ready", view)
        self.assertIn("win_verified", view)
        extracted = extract_fsd_meta(view)
        assert extracted is not None
        self.assertEqual(extracted["pacing_mode_override"], "turbo")
        snapshot, _mask = PlayerViewAdapter(strict=False).translate(view)
        self.assertEqual(snapshot["phase"], "shop")
        # Fingerprint changes when a public state field changes.
        g2 = _make_g("shop", game_overrides={"dollars": 25}, deck=[])
        lua.globals().G = _lua_table(lua, g2)
        view2 = json.loads(exporter.export_json())
        self.assertNotEqual(
            view2["fsd_meta"]["state_fingerprint"],
            meta["state_fingerprint"],
        )
        # Malformed/missing control file falls back to null override.
        control.write_text("{bad", encoding="utf-8")
        lua.globals().G = _lua_table(lua, g2)
        lua.execute("BalatroFSD_Exporter._pacing_last_read_at = nil")
        view3 = json.loads(exporter.export_json(None, 2.0))
        self.assertIsNone(view3["fsd_meta"]["pacing_mode_override"])


class HudConfigLaunchForwardingTest(unittest.TestCase):
    def _config(self, **overrides: Any) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "repo_dir": REPO_A,
            "pythonw_exe": "pythonw.exe",
            "checkpoint": "ckpt.pt",
            "url": "http://127.0.0.1:12346",
            "device": "cpu",
            "delay_ms": 400,
            "deck": "RED",
            "stake": "WHITE",
            "auto_launch": True,
            "auto_sync_launch": False,
        }
        cfg.update(overrides)
        return cfg

    def _direct_launch(self, cfg: dict[str, Any]) -> tuple[Any, str]:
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
        self.assertIn("wscript.exe //B //Nologo", launches[0])
        self.assertIn("launch_agent_direct.vbs", launches[0])
        helper_path = MOD_DIR + r"\launch_agent_direct.vbs"
        logs_table = res["lua"].globals().MOCK_LOGS
        entries = logs_table[helper_path]
        helper_text = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        self.assertIn("Win32_Process", helper_text)
        self.assertIn("ShowWindow = 0", helper_text)
        return res, helper_text

    def test_hud_config_exporter_port_and_auto_restart_false_forwarded(self) -> None:
        auto_files = {
            CONFIG_PATH: json.dumps(
                self._config(
                    auto_sync_launch=True,
                    state_source="exporter",
                    exporter_port=47830,
                    auto_restart=False,
                )
            ),
            _script_path(REPO_A): "-- launcher script",
        }
        auto = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=auto_files,
            windows=True,
        )
        self.assertEqual(len(auto["launches"]), 1, auto)
        self.assertIn("wscript.exe //B //Nologo", auto["launches"][0])
        self.assertIn("launch_auto_sync.vbs", auto["launches"][0])
        auto_log = auto["logs"].get(HUD_LOG_PATH, "")
        self.assertIn('-StateSource "exporter"', auto_log)
        self.assertIn("-ExporterPort 47830", auto_log)
        self.assertIn("-NoAutoRestart", auto_log)
        self.assertNotIn("-AutoRestart", auto_log.replace("-NoAutoRestart", ""))

        _res, direct_cmd = self._direct_launch(
            self._config(
                state_source="exporter",
                exporter_port=47830,
                auto_restart=False,
            )
        )
        self.assertIn("--state-source exporter", direct_cmd)
        self.assertIn("--exporter-port 47830", direct_cmd)
        self.assertIn("--no-auto-restart", direct_cmd)
        self.assertNotIn("--auto-restart", direct_cmd.replace("--no-auto-restart", ""))

    def test_hud_omitted_fields_default_exporter_47830_false(self) -> None:
        auto_files = {
            CONFIG_PATH: json.dumps(self._config(auto_sync_launch=True)),
            _script_path(REPO_A): "-- launcher script",
        }
        auto = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=auto_files,
            windows=True,
        )
        self.assertEqual(len(auto["launches"]), 1, auto)
        self.assertIn("launch_auto_sync.vbs", auto["launches"][0])
        auto_log = auto["logs"].get(HUD_LOG_PATH, "")
        self.assertIn('-StateSource "exporter"', auto_log)
        self.assertIn("-ExporterPort 47830", auto_log)
        self.assertIn("-NoAutoRestart", auto_log)

        _res, direct_cmd = self._direct_launch(self._config())
        self.assertIn("--state-source exporter", direct_cmd)
        self.assertIn("--exporter-port 47830", direct_cmd)
        self.assertIn("--no-auto-restart", direct_cmd)
        self.assertNotIn("--auto-restart", direct_cmd.replace("--no-auto-restart", ""))

    def test_hud_balatrobot_custom_port_auto_restart_true_forwarded(self) -> None:
        _res, direct_cmd = self._direct_launch(
            self._config(
                state_source="balatrobot",
                exporter_port=47899,
                auto_restart=True,
            )
        )
        self.assertIn("--state-source balatrobot", direct_cmd)
        self.assertIn("--exporter-port 47899", direct_cmd)
        self.assertIn("--auto-restart", direct_cmd)
        self.assertIn("--repeat-last-run", direct_cmd)
        self.assertNotIn("--no-auto-restart", direct_cmd)

        auto_files = {
            CONFIG_PATH: json.dumps(
                self._config(
                    auto_sync_launch=True,
                    state_source="balatrobot",
                    exporter_port=47899,
                    auto_restart=True,
                )
            ),
            _script_path(REPO_A): "-- launcher script",
        }
        auto = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=auto_files,
            windows=True,
        )
        self.assertEqual(len(auto["launches"]), 1, auto)
        cmd = auto["launches"][0]
        self.assertIn("launch_auto_sync.vbs", cmd)
        auto_log = auto["logs"].get(HUD_LOG_PATH, "")
        self.assertIn('-StateSource "balatrobot"', auto_log)
        self.assertIn("-ExporterPort 47899", auto_log)
        self.assertIn("-AutoRestart", auto_log)
        self.assertNotIn("-NoAutoRestart", auto_log)

    def test_hud_launch_regenerates_stale_vbs_from_current_config(self) -> None:
        vbs_path = MOD_DIR + r"\launch_agent.vbs"
        cfg = self._config(
            state_source="exporter",
            exporter_port=47830,
            auto_restart=False,
        )
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(cfg),
                vbs_path: "Option Explicit\r\n' stale launcher\r\n",
            },
            windows=True,
        )
        res["lua"].eval("function() return BalatroFSD_HUD.launch_agent(true) end")()
        launches = [
            str(res["lua"].globals().MOCK_LAUNCHES[i])
            for i in range(1, len(res["lua"].globals().MOCK_LAUNCHES) + 1)
        ]
        self.assertEqual(len(launches), 1, res)
        self.assertIn("wscript.exe //B //Nologo", launches[0])
        self.assertIn("launch_agent.vbs", launches[0])
        logs_table = res["lua"].globals().MOCK_LOGS
        entries = logs_table[vbs_path]
        vbs_text = "".join(str(entries[i]) for i in range(1, len(entries) + 1))
        self.assertIn("--state-source exporter", vbs_text)
        self.assertIn("--exporter-port 47830", vbs_text)
        self.assertIn("--no-auto-restart", vbs_text)
        self.assertNotIn("--auto-restart", vbs_text.replace("--no-auto-restart", ""))

    def test_hud_json_parser_handles_escaped_bool_false_number_unicode(self) -> None:
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(
                    {"repo_dir": REPO_A, "auto_launch": False, "auto_sync_launch": False}
                )
            },
            windows=True,
        )
        parser = res["lua"].eval(
            "function(t) local x = BalatroFSD_HUD._parse_json_flat(t); "
            "if not x then return nil end; "
            "return x.auto_restart, type(x.auto_restart), x.exporter_port, "
            "x.state_source, x.repo_dir, x.note end"
        )
        parsed = parser(
            r'{"auto_restart": false, "exporter_port": 47830, '
            r'"state_source": "exporter", "repo_dir": "C:\\repo\\a\"b", '
            r'"note": "\uac80\uc815"}'
        )
        self.assertEqual(parsed[0], False)
        self.assertEqual(parsed[1], "boolean")
        self.assertEqual(parsed[2], 47830)
        self.assertEqual(parsed[3], "exporter")
        self.assertEqual(parsed[4], r'C:\repo\a"b')
        self.assertEqual(parsed[5], "검정")
        # Numeric/string boolean coercions for configured_auto_restart.
        cfg_fn = res["lua"].eval(
            "function(v) return BalatroFSD_HUD._configured_auto_restart({auto_restart = v}) end"
        )
        self.assertIs(cfg_fn(False), False)
        self.assertIs(cfg_fn(0), False)
        self.assertIs(cfg_fn("false"), False)
        self.assertIs(cfg_fn(True), True)
        self.assertIs(cfg_fn(1), True)
        self.assertIs(cfg_fn("true"), True)
        self.assertIs(cfg_fn(None), False)

    def test_hud_f6_pacing_review_status_and_no_ghost_feed_contract(self) -> None:
        source = (REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua").read_text(
            encoding="utf-8"
        )
        self.assertIn('if key == "f6" then', source)
        self.assertIn('HUD.control.pacing = (cur == "turbo") and "normal" or "turbo"', source)
        self.assertIn('"pacing":"%s"', source)
        self.assertIn(
            "HUD.state.review_status = normalize_review_status(parsed.review_status)",
            source,
        )
        self.assertIn("검토 중", source)
        self.assertIn("확정", source)
        self.assertNotIn("waiting for first decision", source)
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files={
                CONFIG_PATH: json.dumps(
                    {"repo_dir": REPO_A, "auto_launch": False, "auto_sync_launch": False}
                )
            },
            windows=True,
        )
        review_fn = res["lua"].eval(
            "function(v) return BalatroFSD_HUD._review_status_label("
            "BalatroFSD_HUD._normalize_review_status(v)) end"
        )
        self.assertEqual(review_fn("reviewing"), "검토 중")
        self.assertEqual(review_fn("검토 중"), "검토 중")
        self.assertEqual(review_fn("confirmed"), "확정")
        self.assertEqual(review_fn("확정"), "확정")
        self.assertIsNone(review_fn("idle"))
        pacing_fn = res["lua"].eval(
            "function(v) return BalatroFSD_HUD._normalize_pacing(v) end"
        )
        self.assertEqual(pacing_fn(" Turbo "), "turbo")
        self.assertEqual(pacing_fn("normal"), "normal")
        self.assertIsNone(pacing_fn("fast"))


class Ps1LauncherDefaultsTest(unittest.TestCase):
    def test_start_ps1_defaults_exporter_47830_and_explicit_restart_flag(self) -> None:
        start_text = (
            REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1"
        ).read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(start_text)
        self.assertIn('[ValidateSet("balatrobot", "exporter")]', start_text)
        self.assertIn('[string]$StateSource = "exporter"', start_text)
        self.assertIn("[int]$ExporterPort = 47830", start_text)
        self.assertIn("$AutoRestartEnabled = $false", start_text)
        self.assertIn('$AgentArgs += @("--state-source", $StateSource)', start_text)
        self.assertIn('$AgentArgs += @("--exporter-port", "$ExporterPort")', start_text)
        self.assertIn('$AgentArgs += "--auto-restart"', start_text)
        self.assertIn('$AgentArgs += "--no-auto-restart"', start_text)
        # exporter-port must be propagated regardless of state source.
        port_line = start_text.index('$AgentArgs += @("--exporter-port", "$ExporterPort")')
        exporter_if = start_text.index('if ($StateSource -eq "exporter")')
        self.assertLess(port_line, exporter_if)

        cli = _load_cli_module()
        parser = cli.build_parser()
        default_args = parser.parse_args(["--checkpoint", "ckpt.pt"])
        self.assertEqual(default_args.state_source, "balatrobot")
        self.assertEqual(default_args.exporter_port, 47830)
        self.assertIs(default_args.auto_restart, False)
        parsed = parser.parse_args(
            [
                "--checkpoint",
                "ckpt.pt",
                "--state-source",
                "exporter",
                "--exporter-port",
                "47830",
                "--no-auto-restart",
            ]
        )
        self.assertEqual(parsed.state_source, "exporter")
        self.assertEqual(parsed.exporter_port, 47830)
        self.assertIs(parsed.auto_restart, False)
        parsed_restart = parser.parse_args(
            [
                "--checkpoint",
                "ckpt.pt",
                "--state-source",
                "balatrobot",
                "--exporter-port",
                "47899",
                "--auto-restart",
            ]
        )
        self.assertEqual(parsed_restart.state_source, "balatrobot")
        self.assertEqual(parsed_restart.exporter_port, 47899)
        self.assertIs(parsed_restart.auto_restart, True)

    def test_sync_ps1_forwards_state_port_and_explicit_restart_flag(self) -> None:
        sync_text = (
            REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        ).read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(sync_text)
        self.assertIn("[switch]$AutoRestart", sync_text)
        self.assertIn("[switch]$NoAutoRestart", sync_text)
        fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        self.assertIn('"--state-source", $script:StateSource', fn)
        self.assertIn('"--exporter-port", "$script:ExporterPort"', fn)
        self.assertIn('$agentArgs += "--auto-restart"', fn)
        self.assertIn('$agentArgs += "--no-auto-restart"', fn)
        self.assertIn("$script:AutoRestart", fn)
        self.assertIn("$script:NoAutoRestart", fn)
        # Coherent exporter + opt-in overlap defaults/switches (default OFF).
        self.assertIn('[string]$StateSource = "exporter"', sync_text)
        self.assertIn("[switch]$EnableLiveOverlapPimc", sync_text)
        self.assertIn("[switch]$NoLiveOverlapPimc", sync_text)
        self.assertIn("$script:EnableLiveOverlapPimc", fn)
        self.assertIn("$script:NoLiveOverlapPimc", fn)
        self.assertIn(
            'if (($script:StateSource -eq "exporter") '
            "-and $script:EnableLiveOverlapPimc "
            "-and (-not $script:NoLiveOverlapPimc))",
            fn,
        )
        self.assertIn('$agentArgs += "--live-overlap-pimc"', fn)

    def test_sync_ps1_forwards_agent_launch_config_fields(self) -> None:
        sync_text = (
            REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        ).read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(sync_text)
        for needle in (
            '[string]$Url = "http://127.0.0.1:12346"',
            "[ValidateRange(0, 600000)]",
            "[int]$DelayMs = 400",
            '[string]$Deck = "RED"',
            '[string]$Stake = "WHITE"',
            "[switch]$StartPaused",
            "[switch]$AutoLogRotate",
            "[switch]$NoAutoLogRotate",
            "[switch]$NoRepeatLastRun",
            "$script:Url = [string]$Url",
            "$script:DelayMs = [int]$DelayMs",
            "$script:Deck = [string]$Deck",
            "$script:Stake = [string]$Stake",
            "$script:StartPaused = [bool]$StartPaused",
            "$script:AutoLogRotate = [bool]$AutoLogRotate",
            "$script:NoAutoLogRotate = [bool]$NoAutoLogRotate",
        ):
            self.assertIn(needle, sync_text, needle)
        fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        for needle in (
            '"--url", $script:Url',
            '"--delay-ms", "$script:DelayMs"',
            '"--deck", $script:Deck',
            '"--stake", $script:Stake',
            "if ($script:StartPaused) {",
            '$agentArgs += "--start-paused"',
            "if ($script:NoAutoLogRotate) {",
            '$agentArgs += "--no-auto-log-rotate"',
            "} elseif ($script:AutoLogRotate) {",
            '$agentArgs += "--auto-log-rotate"',
            "if (-not $script:NoRepeatLastRun) {",
            '$agentArgs += "--repeat-last-run"',
        ):
            self.assertIn(needle, fn, needle)
        # Existing defaults preserve previous launcher behavior when flags are omitted.
        self.assertIn('$agentArgs += "--auto-restart"', fn)
        self.assertIn('$agentArgs += "--no-auto-restart"', fn)

    def test_setup_zero_shell_vbs_forwards_explicit_pacing_state_and_restart(self) -> None:
        setup_path = REPO / "scripts" / "win11" / "setup_zero_shell.py"
        spec = importlib.util.spec_from_file_location(
            "setup_zero_shell_pacing_test", setup_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cfg = {
            "repo_dir": "C:/repo/balatro-fsd",
            "pythonw_exe": "C:/repo/balatro-fsd/.venv/Scripts/pythonw.exe",
            "checkpoint": "C:/repo/balatro-fsd/artifacts/ckpt.pt",
            "state_source": "balatrobot",
            "exporter_port": 47999,
            "auto_restart": False,
        }
        vbs = mod.build_launch_vbs(cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD")
        self.assertIn("--state-source balatrobot", vbs)
        self.assertIn("--exporter-port 47999", vbs)
        self.assertIn("--no-auto-restart", vbs)
        self.assertNotIn("--auto-restart", vbs.replace("--no-auto-restart", ""))

        cfg_omitted = copy.deepcopy(cfg)
        cfg_omitted.pop("auto_restart")
        vbs_omitted = mod.build_launch_vbs(
            cfg_omitted, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertIn("--no-auto-restart", vbs_omitted)
        cfg_true = copy.deepcopy(cfg)
        cfg_true["auto_restart"] = True
        vbs_true = mod.build_launch_vbs(
            cfg_true, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertIn("--auto-restart", vbs_true)
        self.assertNotIn("--no-auto-restart", vbs_true)
        for value, expected in (
            (False, False),
            (0, False),
            ("false", False),
            (True, True),
            (1, True),
            ("true", True),
        ):
            self.assertIs(mod._coerce_bool(value), expected)
        # state_source=balatrobot constrains overlap flag off in stored config/VBS.
        cfg_bal = mod.build_hud_config(REPO, state_source="balatrobot")
        self.assertFalse(cfg_bal["live_overlap_pimc"])
        vbs_bal = mod.build_launch_vbs(
            cfg_bal, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
        )
        self.assertNotIn("--live-overlap-pimc", vbs_bal)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_hud_auto_sync_forwards_no_live_overlap_opt_out(self) -> None:
        files = {
            CONFIG_PATH: json.dumps(
                {
                    "repo_dir": REPO_A,
                    "auto_launch": True,
                    "auto_sync_launch": True,
                    "state_source": "exporter",
                    "exporter_port": 47830,
                    "live_overlap_pimc": False,
                }
            ),
            _script_path(REPO_A): "-- launcher script",
        }
        res = _run_hud_lua(
            env_vars={"APPDATA": r"C:\BalatroData\Roaming"},
            files=files,
            windows=True,
        )
        self.assertGreaterEqual(len(res["launches"]), 1, res)
        cmd = str(res["launches"][0])
        self.assertIn("wscript.exe //B //Nologo", cmd)
        self.assertIn("launch_auto_sync.vbs", cmd)
        auto_log = res["logs"].get(HUD_LOG_PATH, "")
        self.assertIn('-StateSource "exporter"', auto_log)
        self.assertIn("-NoLiveOverlapPimc", auto_log)


class SchedulerNativeLookupTest(unittest.TestCase):
    def test_default_lookup_prefers_native_anytime_symbols_and_degrades(self) -> None:
        import balatro_fsd.live.overlap_scheduler as overlap_mod

        fake_native = types.ModuleType("balatro_fsd._native")

        class _NativeSession:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.args = args
                self.kwargs = kwargs

        class _NativeCancel:
            def __init__(self) -> None:
                self.cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

            def is_cancelled(self) -> bool:
                return self.cancelled

            def reset(self) -> None:
                self.cancelled = False

        fake_native.AnytimePimcSession = _NativeSession  # type: ignore[attr-defined]
        fake_native.PimcCancelHandle = _NativeCancel  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"balatro_fsd._native": fake_native}):
            resolved = overlap_mod._default_anytime_module()
            self.assertIs(resolved, fake_native)
            session = overlap_mod._default_session_factory()
            self.assertIsInstance(session, _NativeSession)
            handle = overlap_mod._default_cancel_handle_factory()
            self.assertIsInstance(handle, _NativeCancel)

        fake_missing = types.ModuleType("balatro_fsd._native")
        with mock.patch.dict(sys.modules, {"balatro_fsd._native": fake_missing}):
            self.assertIsNone(overlap_mod._default_anytime_module())
            fallback_handle = overlap_mod._default_cancel_handle_factory()
            self.assertIsInstance(fallback_handle, overlap_mod.LocalPimcCancelHandle)
            with self.assertRaises(RuntimeError):
                overlap_mod._default_session_factory()

        cli = _load_cli_module()
        with mock.patch.dict(sys.modules, {"balatro_fsd._native": fake_missing}):
            session_cls, cancel_cls, reason = cli._load_native_anytime_symbols()
            self.assertIsNone(session_cls)
            self.assertIsNone(cancel_cls)
            self.assertIn("AnytimePimcSession", str(reason))

        # Graceful fallback when native import itself fails.
        with mock.patch.dict(sys.modules, {"balatro_fsd._native": None}):
            session_cls2, cancel_cls2, reason2 = cli._load_native_anytime_symbols()
            self.assertIsNone(session_cls2)
            self.assertIsNone(cancel_cls2)
            self.assertIsNotNone(reason2)


class _FakeRPCClient:
    def __init__(self, *_args: Any, **kwargs: Any) -> None:
        self.timeout = kwargs.get("timeout", 30.0)
        self.calls: list[tuple[str, Any]] = []

    def check_health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        return {"state": "SHOP"}

    def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
        self.calls.append((method, params))
        return {"ok": True}


class _FakeStateSource:
    def __init__(self, samples: list[Any], *, state_source: str = "exporter") -> None:
        self._samples = list(samples)
        self._index = 0
        self.state_source = state_source
        self.closed = False
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = True
        self.exporter_count = 0
        self.fallback_count = 0

    def fetch(self) -> LiveStateSample:
        if self._index < len(self._samples):
            sample = self._samples[self._index]
            self._index += 1
        else:
            sample = self._samples[-1]
        if callable(sample):
            sample = sample()
        if isinstance(sample, BaseException):
            raise sample
        return sample

    def close(self) -> None:
        self.closed = True


class _FakeCandidate:
    def __init__(
        self,
        action: list[Any],
        *,
        action_type: int,
        entity_slot: int = 0,
        card_mask: int = 0,
        target_mask: int = 0,
        label: str = "",
        is_baseline: bool = False,
    ) -> None:
        self.action = tuple(action)
        self.action_type = action_type
        self.entity_slot = entity_slot
        self.card_mask = card_mask
        self.target_mask = target_mask
        self.logp = -0.1
        self.label = label or str(action)
        self.is_baseline = is_baseline


class _FakeOverlapPolicy:
    obs_version = "v9_all_deck"
    used_ema = True
    instances: list[_FakeOverlapPolicy] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}
        self.last_timing_info = {
            "probe_ms": 0.0,
            "subset_ms": 0.1,
            "model_ms": 0.2,
        }
        self.rerolls_this_shop = 0
        self.candidate_calls = 0
        self.instances.append(self)

    @staticmethod
    def _baseline_action(snapshot: dict[str, Any], mask: dict[str, Any]) -> list[Any]:
        if mask.get("can_reroll"):
            return ["Reroll"]
        if mask.get("can_next_round"):
            return ["NextRound"]
        return ["CashOut"]

    def _baseline(self, snapshot: dict[str, Any], mask: dict[str, Any]) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=self._baseline_action(snapshot, mask),
            proposals=[],
            p_win=0.41,
            expected_score=123.0,
            source="fake_policy",
        )

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        **_kwargs: Any,
    ) -> ActionDecision:
        return self._baseline(snapshot, mask)

    def decide_with_pimc_candidates(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        **_kwargs: Any,
    ) -> tuple[ActionDecision, list[_FakeCandidate]]:
        self.candidate_calls += 1
        baseline = self._baseline(snapshot, mask)
        if mask.get("can_next_round"):
            alternate = ["NextRound"]
        else:
            alternate = ["Reroll"]
        if int(snapshot.get("dollars") or 0) >= 20:
            alt2 = ["NextRound"]
        else:
            alt2 = ["BuyCard", 0]
        candidates = [
            _FakeCandidate(
                list(baseline.action or []),
                action_type=3,
                label="baseline",
                is_baseline=True,
            ),
            _FakeCandidate(alt2, action_type=4, label="alt1"),
            _FakeCandidate(alternate, action_type=5, label="alt2"),
        ]
        return baseline, candidates


class _FakePimcResult:
    def __init__(
        self,
        best_action: int,
        *,
        chunks_done: int = 2,
        rollouts_done: int = 8,
        early_stopped: bool = False,
        cancelled: bool = False,
        finished: bool = True,
    ) -> None:
        self.best_action = best_action
        self.scores = [0.1, 0.9, 0.2]
        self.q_values = [0.1, 0.9, 0.2]
        self.chunks_done = chunks_done
        self.rollouts_done = rollouts_done
        self.early_stopped = early_stopped
        self.cancelled = cancelled
        self.finished = finished
        self.top1_top2_margin = 0.8


class _FakePimcSession:
    calls: list[dict[str, Any]] = []
    results: list[int] = [1]
    events: list[threading.Event] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.closed = False

    def start_or_run_chunks(
        self,
        obs_payload: Any,
        legal_mask: Any,
        chunk_size: int,
        max_chunks: int,
        early_stop_margin: float,
        cancel_handle: Any = None,
    ) -> _FakePimcResult:
        del cancel_handle
        idx = len(type(self).calls)
        type(self).calls.append(
            {
                "obs_payload": copy.deepcopy(obs_payload),
                "legal_mask": list(legal_mask or []),
                "chunk_size": chunk_size,
                "max_chunks": max_chunks,
                "early_stop_margin": early_stop_margin,
            }
        )
        best = (
            type(self).results[idx]
            if idx < len(type(self).results)
            else type(self).results[-1]
        )
        result = _FakePimcResult(best)
        if idx < len(type(self).events):
            type(self).events[idx].set()
        return result

    def close(self) -> None:
        self.closed = True


class _FakeCancelHandle:
    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def is_cancelled(self) -> bool:
        return self.cancelled

    def reset(self) -> None:
        self.cancelled = False


def _exporter_sample(
    view: dict[str, Any],
    *,
    fsd_meta: dict[str, Any] | None = None,
    include_meta: bool = True,
    source: str = "exporter",
) -> LiveStateSample:
    if include_meta:
        if fsd_meta is not None:
            view = copy.deepcopy(view)
            view["fsd_meta"] = fsd_meta
        snapshot, mask = PlayerViewAdapter(strict=False).translate(view)
        meta = extract_fsd_meta(view)
    else:
        snapshot, mask = PlayerViewAdapter(strict=False).translate(view)
        meta = None
    gamestate = exporter_view_to_gamestate(view, snapshot)
    return LiveStateSample(
        gamestate=gamestate,
        snapshot=snapshot,
        mask=mask,
        source=source,
        player_view=dict(view),
        fsd_meta=meta,
    )


def _rpc_shop_sample() -> LiveStateSample:
    gamestate = _base_gamestate(state="SHOP", blinds=_blinds(small_status="DEFEATED"))
    snapshot, mask = StateTranslator().translate(gamestate)
    return LiveStateSample(
        gamestate=gamestate,
        snapshot=snapshot,
        mask=mask,
        source="balatrobot",
        player_view=None,
        fsd_meta=None,
    )


class RunnerPacingAndOverlapTest(unittest.TestCase):
    def setUp(self) -> None:
        _FakeOverlapPolicy.instances.clear()
        _FakePimcSession.calls = []
        _FakePimcSession.results = [1]
        _FakePimcSession.events = []
        self.cli = _load_cli_module()

    def _run_agent(
        self,
        samples: list[Any],
        *,
        extra_args: list[str] | None = None,
        max_steps: int = 1,
        state_source: str = "exporter",
        native: Any = None,
        patch_cli: Any = None,
        auto_log: bool = False,
        policy_cls: Any = None,
    ) -> tuple[int, str, _FakeRPCClient, dict[str, Any]]:
        cli = self.cli
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = (  # type: ignore[attr-defined]
            policy_cls or _FakeOverlapPolicy
        )
        rpc_client = _FakeRPCClient()
        holder: dict[str, Any] = {}

        def fake_state_source(*_args: Any, **kwargs: Any) -> _FakeStateSource:
            src = _FakeStateSource(samples, state_source=state_source)
            holder["source"] = src
            return src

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
        stack.enter_context(
            mock.patch.object(cli, "BalatroBotRPCClient", lambda *_a, **_k: rpc_client)
        )
        stack.enter_context(mock.patch.object(cli, "LiveStateSource", fake_state_source))
        stack.enter_context(
            mock.patch.object(cli.time, "sleep", side_effect=lambda *_a, **_k: None)
        )
        if native is not None:
            stack.enter_context(
                mock.patch.object(cli, "_load_native_anytime_symbols", lambda: native)
            )
        if patch_cli is not None:
            patch_cli(stack, cli)
        argv = [
            "--checkpoint",
            "/local/private/path/ckpt.pt",
            "--url",
            "http://127.0.0.1:1",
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
            "--state-source",
            state_source,
        ]
        if extra_args:
            argv.extend(extra_args)
        if not auto_log and "--log-jsonl" not in argv and "--no-auto-log-rotate" not in argv:
            argv.append("--no-auto-log-rotate")
        try:
            code = cli.run_agent(argv)
        finally:
            stack.close()
        return code, stdout.getvalue() + stderr.getvalue(), rpc_client, holder

    def test_overlap_phase_ready_background_done_adopts_candidate_zero_wait_turbo(self) -> None:
        done = threading.Event()
        _FakePimcSession.results = [1]
        _FakePimcSession.events = [done]
        view = _load_shop_view()
        meta_ready = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-turbo-A",
            "pacing_mode_override": None,
        }
        meta_idle = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-turbo-A",
            "pacing_mode_override": None,
        }

        def second_sample() -> LiveStateSample:
            done.wait(1.0)
            return _exporter_sample(view, fsd_meta=meta_idle)

        samples = [
            _exporter_sample(view, fsd_meta=meta_ready),
            second_sample,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "overlap.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                samples,
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=2,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("live_overlap_pimc=on", combined)
            self.assertEqual(len(_FakePimcSession.calls), 1)
            methods = [c[0] for c in rpc.calls]
            self.assertIn("buy", methods, rpc.calls)
            self.assertNotIn("reroll", methods, rpc.calls)
            records = _read_jsonl(log_path)
            pending = [r for r in records if r.get("wait") == "overlap_pimc_pending"]
            self.assertGreaterEqual(len(pending), 1, records)
            self.assertEqual(pending[0]["pacing_mode"], "turbo")
            action_records = [r for r in records if r.get("action")]
            self.assertEqual(len(action_records), 1, records)
            rec = action_records[0]
            self.assertEqual(rec["action"], ["BuyCard", 0])
            self.assertEqual(rec["pacing_mode"], "turbo")
            self.assertEqual(rec["dwell_pad_ms"], 0.0)
            self.assertGreaterEqual(rec["anim_overlap_ms"], 0.0)
            self.assertEqual(rec["overlap_pimc_status"], "ready")
            self.assertEqual(rec["overlap_pimc_chunks"], 2)
            self.assertEqual(rec["overlap_pimc_rollouts"], 8)
            for key in ("infer_ms", "gamestate_rpc_ms", "action_rpc_ms", "step_total_ms"):
                self.assertIn(key, rec)

    def test_overlap_normal_pacing_pads_only_to_dwell_min(self) -> None:
        done = threading.Event()
        _FakePimcSession.results = [1]
        _FakePimcSession.events = [done]
        view = _load_shop_view()
        meta_ready = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-normal-A",
        }
        meta_idle = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-normal-A",
        }

        def second_sample() -> LiveStateSample:
            done.wait(1.0)
            return _exporter_sample(view, fsd_meta=meta_idle)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "normal.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [
                    _exporter_sample(view, fsd_meta=meta_ready),
                    second_sample,
                ],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--live-overlap-normal-dwell-min-ms",
                    "25",
                    "--live-overlap-normal-dwell-max-ms",
                    "50",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=2,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            methods = [c[0] for c in rpc.calls]
            self.assertIn("buy", methods, rpc.calls)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "normal")
            self.assertEqual(rec["overlap_pimc_status"], "ready")
            self.assertGreaterEqual(rec["dwell_pad_ms"], 15.0, rec)
            self.assertLessEqual(rec["dwell_pad_ms"], 60.0, rec)

    def test_overlap_fingerprint_mismatch_discards_stale_and_uses_fresh_fallback(self) -> None:
        done = threading.Event()
        _FakePimcSession.results = [1, 0]
        _FakePimcSession.events = [done, threading.Event()]
        view_a = _load_shop_view()
        view_a["game"]["dollars"] = 9
        view_b = copy.deepcopy(view_a)
        view_b["game"]["dollars"] = 25
        meta_a = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-state-A",
        }
        # Omit phase_ready so ActionBarrierFSM allows RPC dispatch (explicit
        # False blocks) while OverlapScheduler still routes through
        # _handle_mismatch (True replaces job A in _maybe_start_background).
        meta_b = {
            "anim_idle": True,
            "state_fingerprint": "fp-state-B",
        }

        def second_sample() -> LiveStateSample:
            done.wait(1.0)
            return _exporter_sample(view_b, fsd_meta=meta_b)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "mismatch.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [
                    _exporter_sample(view_a, fsd_meta=meta_a),
                    second_sample,
                ],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=2,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            # First background job on state A finished (stale) but was discarded;
            # state B short fallback ran and its candidate index 1 -> NextRound.
            self.assertEqual(len(_FakePimcSession.calls), 2)
            self.assertEqual(
                _FakePimcSession.calls[0]["obs_payload"]["snapshot"]["game"]["dollars"], 9
            )
            self.assertEqual(
                _FakePimcSession.calls[1]["obs_payload"]["snapshot"]["game"]["dollars"], 25
            )
            methods = [c[0] for c in rpc.calls]
            self.assertIn("reroll", methods, rpc.calls)
            self.assertNotIn("buy", methods, rpc.calls)
            self.assertNotIn("next_round", methods, rpc.calls)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["action"], ["Reroll"])
            self.assertEqual(rec["overlap_pimc_status"], "fallback")
            self.assertIs(rec["overlap_pimc_fingerprint_mismatch"], True)
            self.assertEqual(rec["overlap_pimc_fallback_reason"], "fingerprint_mismatch")
            self.assertEqual(rec["pacing_mode"], "turbo")

    def test_overlap_policy_candidates_snapshot_unsanitized_meta_dropped(self) -> None:
        done = threading.Event()
        _FakePimcSession.results = [0]
        _FakePimcSession.events = [done]
        view = _load_shop_view()
        meta_ready = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-payload",
            "pacing_mode_override": "turbo",
        }
        meta_idle = dict(meta_ready, anim_idle=True)

        def second_sample() -> LiveStateSample:
            done.wait(1.0)
            return _exporter_sample(view, fsd_meta=meta_idle)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "payload.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(view, fsd_meta=meta_ready), second_sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=2,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            payload = _FakePimcSession.calls[0]["obs_payload"]
            self.assertNotIn("fsd_meta", payload["snapshot"])
            self.assertNotIn("round_eval_ready", payload["snapshot"])
            self.assertEqual(payload["worlds_per_candidate"], 16)
            self.assertEqual(len(payload["candidates"]), 3)
            self.assertEqual(_FakePimcSession.calls[0]["legal_mask"], [True, True, True])

    def test_native_missing_graceful_legacy_fallback(self) -> None:
        view = _load_shop_view()
        sample = _exporter_sample(
            view,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-native-missing",
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "native_missing.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=1,
                native=(None, None, "AttributeError: AnytimePimcSession missing"),
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("live_overlap_pimc=fallback", combined)
            self.assertIn("AttributeError", combined)
            methods = [c[0] for c in rpc.calls]
            self.assertIn("reroll", methods, rpc.calls)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "turbo")
            self.assertEqual(rec["overlap_pimc_status"], "fallback")
            self.assertEqual(rec["anim_overlap_ms"], 0.0)
            self.assertEqual(rec["dwell_pad_ms"], 0.0)

    def test_balatrobot_only_and_missing_fsd_meta_graceful_fallback(self) -> None:
        rpc_sample = _rpc_shop_sample()
        with tempfile.TemporaryDirectory() as tmp:
            log_rpc = Path(tmp) / "rpc.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [rpc_sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_rpc),
                ],
                max_steps=1,
                state_source="balatrobot",
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("live_overlap_pimc=fallback", combined)
            self.assertIn("state_source_not_exporter", combined)
            self.assertGreaterEqual(len(rpc.calls), 1)
            rec = [r for r in _read_jsonl(log_rpc) if r.get("action")][0]
            self.assertEqual(rec["overlap_pimc_status"], "fallback")
            self.assertEqual(rec["overlap_pimc_fallback_reason"], "state_source_not_exporter")

            view = _load_shop_view()
            legacy_sample = _exporter_sample(view, include_meta=False)
            log_meta = Path(tmp) / "no_meta.jsonl"
            code2, combined2, rpc2, _holder2 = self._run_agent(
                [legacy_sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--log-jsonl",
                    str(log_meta),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code2, 0, combined2)
            self.assertEqual(_FakePimcSession.calls, [])
            self.assertGreaterEqual(len(rpc2.calls), 1)
            rec2 = [r for r in _read_jsonl(log_meta) if r.get("action")][0]
            self.assertEqual(rec2["overlap_pimc_status"], "fallback_no_fsd_meta")
            self.assertEqual(rec2["overlap_pimc_fallback_reason"], "no_fsd_meta")
            self.assertEqual(rec2["pacing_mode"], "normal")

    def test_scheduler_exception_is_graceful(self) -> None:
        class _RaisingScheduler:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def on_public_state(self, *_a: Any, **_k: Any) -> Any:
                raise RuntimeError("scheduler boom")

            def close(self) -> None:
                pass

        view = _load_shop_view()
        sample = _exporter_sample(
            view,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-boom",
            },
        )

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(
                mock.patch.object(cli, "OverlapPimcScheduler", _RaisingScheduler)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "boom.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
                patch_cli=patch_cli,
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("overlap PIMC scheduler error", combined)
            methods = [c[0] for c in rpc.calls]
            self.assertIn("reroll", methods, rpc.calls)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["overlap_pimc_status"], "error")
            self.assertIn("scheduler boom", rec["overlap_pimc_error"])

    def test_pacing_precedence_cli_default_hud_control_and_exporter_override(self) -> None:
        view = _load_shop_view()
        base_meta = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-pacing",
        }
        # Default normal with no overrides.
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "default.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(view, fsd_meta=base_meta)],
                extra_args=["--log-jsonl", str(log_path)],
                max_steps=1,
            )
            self.assertEqual(code, 0, combined)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "normal")

            # CLI turbo.
            log_cli = Path(tmp) / "cli.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(view, fsd_meta=base_meta)],
                extra_args=["--turbo", "--log-jsonl", str(log_cli)],
                max_steps=1,
            )
            self.assertEqual(code, 0, combined)
            rec = [r for r in _read_jsonl(log_cli) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "turbo")

            # HUD control file override beats CLI.
            hud_dir = Path(tmp) / "hud"
            hud_dir.mkdir()
            (hud_dir / "fsd_hud_control.json").write_text(
                json.dumps({"pacing": "turbo", "paused": False, "seq": 1}),
                encoding="utf-8",
            )
            log_hud = Path(tmp) / "hud.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(view, fsd_meta=base_meta)],
                extra_args=[
                    "--pacing",
                    "normal",
                    "--hud-state-path",
                    str(hud_dir / "fsd_hud_state.json"),
                    "--log-jsonl",
                    str(log_hud),
                ],
                max_steps=1,
            )
            self.assertEqual(code, 0, combined)
            rec = [r for r in _read_jsonl(log_hud) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "turbo")

            # Exporter fsd_meta override beats HUD/CLI.
            meta_normal = dict(base_meta, pacing_mode_override="normal")
            log_exporter = Path(tmp) / "exporter.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(view, fsd_meta=meta_normal)],
                extra_args=[
                    "--turbo",
                    "--hud-state-path",
                    str(hud_dir / "fsd_hud_state.json"),
                    "--log-jsonl",
                    str(log_exporter),
                ],
                max_steps=1,
            )
            self.assertEqual(code, 0, combined)
            rec = [r for r in _read_jsonl(log_exporter) if r.get("action")][0]
            self.assertEqual(rec["pacing_mode"], "normal")
        self.assertEqual(resolve_pacing_mode("turbo", "normal", "normal"), "turbo")
        self.assertEqual(resolve_pacing_mode(None, "turbo", "normal"), "turbo")
        self.assertEqual(resolve_pacing_mode(None, None, "normal"), "normal")
        self.assertEqual(resolve_pacing_mode("normal", "turbo", "normal"), "normal")

    def test_per_run_log_and_explicit_jsonl_keep_schema_with_pacing_fields(self) -> None:
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        view = _load_shop_view()
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            with mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir):
                code, combined, _rpc, _holder = self._run_agent(
                    [_exporter_sample(view, include_meta=False)],
                    extra_args=["--pacing", "turbo"],
                    max_steps=1,
                    auto_log=True,
                )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            records = _read_jsonl(files[0])
            header = records[0]
            self.assertEqual(header["event"], "session_start")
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
            step_records = [r for r in records if r.get("event") == "step"]
            self.assertEqual(len(step_records), 1, records)
            step = step_records[0]
            self.assertEqual(step["pacing_mode"], "turbo")
            self.assertIn("anim_overlap_ms", step)
            self.assertIn("dwell_pad_ms", step)
            for key in ("infer_ms", "gamestate_rpc_ms", "action_rpc_ms", "step_total_ms"):
                self.assertIn(key, step)

    def test_round_eval_ready_guard_preserved_with_overlap_enabled(self) -> None:
        view = _load_shop_view()
        view["phase"] = "round_eval"
        view["shop"] = None
        view["current_round"]["cash_out"] = 12
        view["round_eval_ready"] = False
        view["fsd_meta"] = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-round-eval-not-ready",
            "round_eval_ready": False,
        }
        sample = _exporter_sample(view)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "cash_guard.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(_FakePimcSession.calls, [])
            methods = [c[0] for c in rpc.calls]
            self.assertNotIn("cash_out", methods, rpc.calls)
            records = _read_jsonl(log_path)
            waits = [r for r in records if r.get("wait") == "round_eval_not_ready"]
            self.assertGreaterEqual(len(waits), 1, records)
            self.assertIn("pacing_mode", waits[0])
            self.assertIn("anim_overlap_ms", waits[0])
            self.assertIn("dwell_pad_ms", waits[0])

    def test_true_win_terminal_semantics_preserved_with_fsd_meta(self) -> None:
        # Raw won=true at Ante 8 boss loss is still a loss.
        loss_view = _load_shop_view()
        loss_view["phase"] = "game_over"
        loss_view["shop"] = None
        loss_view["blind"] = None
        loss_view["run"]["won"] = True
        loss_view["game"]["ante"] = 8
        loss_view["game"]["chips"] = 36833
        loss_view["current_round"]["hands_left"] = 0
        loss_view["fsd_meta"] = {
            "phase_ready": False,
            "anim_idle": False,
            "state_fingerprint": "fp-loss",
        }
        with tempfile.TemporaryDirectory() as tmp:
            log_loss = Path(tmp) / "loss.jsonl"
            code, combined, _rpc, _holder = self._run_agent(
                [_exporter_sample(loss_view)],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_loss),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("loss detected", combined)
            self.assertNotIn("win detected", combined)
            outcomes = [r for r in _read_jsonl(log_loss) if r.get("terminal")]
            self.assertEqual(len(outcomes), 1)
            self.assertEqual(outcomes[0]["outcome"], "loss")

            win_view = copy.deepcopy(loss_view)
            win_view["run"]["won"] = True
            win_view["win_verified"] = True
            win_view["fsd_meta"]["state_fingerprint"] = "fp-win"
            log_win = Path(tmp) / "win.jsonl"
            code2, combined2, _rpc2, _holder2 = self._run_agent(
                [_exporter_sample(win_view)],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--log-jsonl",
                    str(log_win),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code2, 0, combined2)
            self.assertIn("win detected", combined2)
            outcomes2 = [r for r in _read_jsonl(log_win) if r.get("terminal")]
            self.assertEqual(len(outcomes2), 1)
            self.assertEqual(outcomes2[0]["outcome"], "win")

    def test_legacy_live_pimc_flag_unregressed_with_new_pacing_flags(self) -> None:
        sample = _rpc_shop_sample()
        # --live-pimc with exporter sample/no player_view path should still fall back safely.
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "legacy_live_pimc.jsonl"
            code, combined, rpc, _holder = self._run_agent(
                [sample],
                extra_args=[
                    "--live-pimc",
                    "--pacing",
                    "normal",
                    "--log-jsonl",
                    str(log_path),
                ],
                max_steps=1,
                state_source="balatrobot",
            )
            self.assertEqual(code, 0, combined)
            methods = [c[0] for c in rpc.calls]
            self.assertIn("next_round", methods, rpc.calls)
            rec = [r for r in _read_jsonl(log_path) if r.get("action")][0]
            self.assertEqual(rec["action"], ["NextRound"])
            self.assertEqual(rec["pacing_mode"], "normal")
            self.assertEqual(rec["overlap_pimc_status"], "off")

    def test_hud_payload_overlap_inactive_on_fallback_no_fsd_meta_and_dwell_fields(self) -> None:
        view = _load_shop_view()
        sample = _exporter_sample(view, include_meta=False)
        with tempfile.TemporaryDirectory() as tmp:
            hud_state = Path(tmp) / "fsd_hud_state.json"
            code, combined, _rpc, _holder = self._run_agent(
                [sample],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--hud-state-path",
                    str(hud_state),
                ],
                max_steps=1,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            payload = json.loads(hud_state.read_text(encoding="utf-8"))
            # Final exit payload marks the closed scheduler inactive (no stale on).
            self.assertEqual(payload["overlap_pimc_status"], "closed")
            self.assertIs(payload["overlap_pimc_active"], False)
            self.assertIn("dwell_pad_ms", payload)
            self.assertIn("dwell_active", payload)
            self.assertEqual(payload["dwell_pad_ms"], 0.0)
            self.assertIs(payload["dwell_active"], False)

    def test_hud_payload_emits_dwell_pad_and_active_for_normal_pacing(self) -> None:
        done = threading.Event()
        _FakePimcSession.results = [1]
        _FakePimcSession.events = [done]
        view = _load_shop_view()
        meta_ready = {
            "phase_ready": True,
            "anim_idle": False,
            "state_fingerprint": "fp-hud-dwell",
        }
        meta_idle = dict(meta_ready, anim_idle=True)

        def second_sample() -> LiveStateSample:
            done.wait(1.0)
            return _exporter_sample(view, fsd_meta=meta_idle)

        with tempfile.TemporaryDirectory() as tmp:
            hud_state = Path(tmp) / "fsd_hud_state.json"
            code, combined, _rpc, _holder = self._run_agent(
                [
                    _exporter_sample(view, fsd_meta=meta_ready),
                    second_sample,
                ],
                extra_args=[
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--live-overlap-normal-dwell-min-ms",
                    "25",
                    "--live-overlap-normal-dwell-max-ms",
                    "50",
                    "--hud-state-path",
                    str(hud_state),
                ],
                max_steps=2,
                native=(_FakePimcSession, _FakeCancelHandle, None),
            )
            self.assertEqual(code, 0, combined)
            payload = json.loads(hud_state.read_text(encoding="utf-8"))
            # Final disconnect payload marks the closed scheduler inactive while
            # preserving the last dwell_pad_ms telemetry value.
            self.assertIs(payload["overlap_pimc_active"], False)
            self.assertEqual(payload["overlap_pimc_status"], "closed")
            self.assertGreaterEqual(payload["dwell_pad_ms"], 15.0)
            self.assertIs(payload["dwell_active"], False)


if __name__ == "__main__":
    unittest.main()
