"""CPU-only tests for live state-source selection (exporter vs BalatroBot RPC)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.companion_stream import (
    PlayerViewStreamReceiver,
    write_atomic_json,
)
from balatro_fsd.bridge.live_state_source import (
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateError,
    LiveStateSource,
    LiveStateUnavailableError,
    exporter_view_to_gamestate,
)
from balatro_fsd.schema import ActionDecision, OperationMode

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "player_view"
PLAYER_VIEW_SHOP = FIXTURES / "player_view_shop.json"
AGENT_PATH = ROOT / "scripts" / "run_balatrobot_agent.py"


def _load_shop_view() -> dict[str, Any]:
    return json.loads(PLAYER_VIEW_SHOP.read_text(encoding="utf-8"))


def _load_cli_module():
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class _FakeClient:
    def __init__(self, gamestate: dict[str, Any] | None = None) -> None:
        self.gamestate_value = gamestate or {"state": "SHOP"}
        self.calls: list[tuple[str, Any]] = []

    def check_health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        self.calls.append(("gamestate", None))
        return copy.deepcopy(self.gamestate_value)

    def call(self, method: str, params: Any = None) -> Any:
        self.calls.append((method, params))
        return {"ok": True}


class _FakeReceiver:
    def __init__(self, frames: list[dict[str, Any] | None]) -> None:
        self.frames = list(frames)
        self.port = 47830
        self.closed = False

    def start(self) -> _FakeReceiver:
        return self

    def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
        del timeout
        if not self.frames:
            return None
        return self.frames.pop(0)

    def close(self) -> None:
        self.closed = True


class _FakeLiveReceiver(_FakeReceiver):
    def __init__(
        self,
        frames: list[dict[str, Any] | None],
        *,
        alive: bool = True,
        last_source: str = "tcp",
        frame_age_s: float | None = None,
    ) -> None:
        super().__init__(frames)
        self.alive = alive
        self.last_source = last_source
        self.frame_age_s = frame_age_s
        self.timeouts: list[float] = []
        self.prune_calls = 0

    def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
        self.timeouts.append(timeout)
        if not self.frames:
            return None
        return self.frames.pop(0)

    def prune_disconnected_clients(self) -> int:
        self.prune_calls += 1
        return 1 if self.alive else 0

    def last_frame_age_s(self) -> float | None:
        return self.frame_age_s


def _make_blind_select_view(
    *, ante: int = 1, round_num: int = 1, drawn_hand: bool = False
) -> dict[str, Any]:
    view = _make_selecting_hand_view(ante=ante, round_num=round_num)
    view["phase"] = "blind_select"
    view["shop"] = None
    view["game"]["blind_on_deck"] = "Small"
    view["blinds"]["Small"]["state"] = "Select"
    view["blind"] = None
    if drawn_hand:
        source_view = _load_shop_view()
        view["hand"] = [copy.deepcopy(source_view["shop"]["jokers"][0])]
    return view


def _make_selecting_hand_view(
    *, ante: int = 1, round_num: int = 1, hands_left: int = 4
) -> dict[str, Any]:
    view = _load_shop_view()
    view["phase"] = "selecting_hand"
    view["shop"] = None
    view["game"]["ante"] = ante
    view["game"]["round"] = round_num
    view["current_round"]["hands_left"] = hands_left
    view["blind"] = {
        "key": "bl_small",
        "name": "Small Blind",
        "chips": 300,
        "mult": 1.0,
        "dollars": 3,
        "boss": False,
        "disabled": False,
        "eye_hands": [],
        "mouth_hand": None,
    }
    return view


class _FakePolicy:
    last_observation = None

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True

    def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any):
        _FakePolicy.last_observation = (snapshot.get("phase"), mask.get("phase"))
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["NextRound"],
            proposals=[],
            p_win=0.5,
            source="fake",
        )


def _wait_and_send_view(port: int, view: dict[str, Any]) -> None:
    payload = (json.dumps(view, separators=(",", ":")) + "\n").encode("utf-8")
    for _ in range(200):
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=0.2)
        except OSError:
            time.sleep(0.01)
            continue
        try:
            sock.sendall(payload)
            time.sleep(0.05)
        finally:
            sock.close()
        return


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveStateSourceTest(unittest.TestCase):
    def test_exporter_view_gamestate_phase_mapping_has_no_hidden_fields(self) -> None:
        view = _load_shop_view()
        snapshot = {"won": False}
        gs = exporter_view_to_gamestate(view, snapshot)
        self.assertEqual(gs["state"], "SHOP")
        self.assertEqual(gs["phase"], "shop")
        self.assertFalse(gs["won"])
        self.assertEqual(set(gs), {"state", "phase", "won"})

        for phase, expected in (
            ("blind_select", "BLIND_SELECT"),
            ("selecting_hand", "SELECTING_HAND"),
            ("round_eval", "ROUND_EVAL"),
            ("pack_opening", "SMODS_BOOSTER_OPENED"),
        ):
            mapped = exporter_view_to_gamestate({"phase": phase}, {"won": False})
            self.assertEqual(mapped["state"], expected)
        # Raw won on game_over is not a win (Ante-8 boss loss shares G.GAME.won).
        self.assertEqual(
            exporter_view_to_gamestate({"phase": "game_over"}, {"won": True})["state"],
            "GAME_OVER",
        )
        self.assertEqual(
            exporter_view_to_gamestate(
                {
                    "phase": "game_over",
                    "run": {"won": True},
                    "win_verified": True,
                },
                {"won": True},
            )["state"],
            "GAME_WON",
        )
        self.assertEqual(
            exporter_view_to_gamestate({"phase": "game_over"}, {"won": False})["state"],
            "GAME_OVER",
        )

    def test_exporter_inactive_menu_splash_maps_to_non_run_gamestate(self) -> None:
        from balatro_fsd.bridge.live_state_source import exporter_inactive_phase
        from balatro_fsd.bridge.player_view_adapter import extract_fsd_meta

        for inactive, expected_state in (("menu", "MENU"), ("splash", "SPLASH")):
            view = _load_shop_view()
            view["phase"] = "selecting_hand"
            view["fsd_meta"] = {
                "terminal_state": False,
                "inactive_phase": inactive,
            }
            self.assertEqual(exporter_inactive_phase(view), inactive)
            meta = extract_fsd_meta(view)
            self.assertEqual(meta["inactive_phase"], inactive)
            gs = exporter_view_to_gamestate(
                view, {"phase": "selecting_hand", "won": False, "hands_left": 3}
            )
            self.assertEqual(set(gs), {"state", "phase", "won"})
            self.assertEqual(gs["state"], expected_state)
            self.assertEqual(gs["phase"], inactive)
            self.assertFalse(gs["won"])

        # Missing/invalid markers stay backward compatible (no behavior change).
        view = _load_shop_view()
        self.assertIsNone(exporter_inactive_phase(view))
        view["fsd_meta"] = {"inactive_phase": "game_over"}
        self.assertIsNone(exporter_inactive_phase(view))
        self.assertEqual(
            exporter_view_to_gamestate(view, {"phase": "shop", "won": False})[
                "state"
            ],
            "SHOP",
        )

    def test_exporter_tcp_receiver_translates_public_player_view(self) -> None:
        port = _free_port()
        view = _load_shop_view()
        client = _FakeClient()
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_host="127.0.0.1",
            exporter_port=port,
            exporter_receive_timeout_s=2.0,
            log=logs.append,
        )
        self.addCleanup(source.close)
        self.assertEqual(source.receiver_port, port)
        sender = threading.Thread(target=_wait_and_send_view, args=(port, view), daemon=True)
        sender.start()
        sample = source.fetch()
        sender.join(timeout=2.0)
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertIsNotNone(sample.snapshot)
        self.assertIsNotNone(sample.mask)
        assert sample.snapshot is not None and sample.mask is not None
        self.assertEqual(sample.snapshot["phase"], "shop")
        self.assertEqual(sample.mask["phase"], "shop")
        self.assertEqual(sample.gamestate["state"], "SHOP")
        self.assertNotIn("seed", sample.snapshot)
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])
        self.assertEqual(source.exporter_count, 1)
        self.assertEqual(source.fallback_count, 0)

    def test_exporter_fallback_to_rpc_logs_once_and_recovers(self) -> None:
        view = _load_shop_view()
        receiver = _FakeReceiver([None, copy.deepcopy(view), copy.deepcopy(view)])
        client = _FakeClient()
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_receive_timeout_s=0.1,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        first = source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(first.fallback_used)
        self.assertIn("no new PlayerView", first.fallback_reason or "")
        self.assertIsNone(first.snapshot)
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(len(logs), 1)
        self.assertIn("falling back to balatrobot RPC state source", logs[0])

        second = source.fetch()
        self.assertEqual(second.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(second.fallback_used)
        self.assertEqual(second.gamestate["state"], "SHOP")
        self.assertEqual(len(logs), 2)
        self.assertIn("exporter state source recovered", logs[1])
        self.assertEqual(client.calls, [("gamestate", None)])

        third = source.fetch()
        self.assertEqual(third.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(len(logs), 2)
        self.assertEqual(source.fallback_count, 1)
        self.assertEqual(source.exporter_count, 2)
        source.close()
        self.assertTrue(receiver.closed)

    def test_exporter_invalid_view_and_bind_failure_fallback(self) -> None:
        invalid = {"format": "wrong"}
        receiver = _FakeReceiver([invalid])
        client = _FakeClient()
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.1,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertIn("PlayerView translation failed", sample.fallback_reason or "")
        self.assertEqual(len(logs), 1)

        non_loopback = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_host="0.0.0.0",
            exporter_receive_timeout_s=0.1,
            fallback_to_balatrobot=True,
            log=logs.append,
        )
        self.assertIn("loopback", non_loopback.receiver_error or "")
        sample2 = non_loopback.fetch()
        self.assertEqual(sample2.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample2.fallback_used)
        self.assertIn("loopback", sample2.fallback_reason or "")
        self.assertEqual(len(client.calls), 2)

    def test_exporter_fallback_disabled_raises_without_rpc_call(self) -> None:
        receiver = _FakeReceiver([None])
        client = _FakeClient()
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=False,
            receiver_factory=lambda _cfg: receiver,
        )
        with self.assertRaises(LiveStateUnavailableError):
            source.fetch()
        self.assertEqual(client.calls, [])

    def test_exporter_atomic_json_fallback_file_is_read(self) -> None:
        view = _load_shop_view()
        path = Path(tempfile.mkdtemp()) / "fsd_player_view.json"
        write_atomic_json(path, view)
        client = _FakeClient()
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_fallback_path=path,
            exporter_receive_timeout_s=0.5,
            fallback_to_balatrobot=True,
            log=logs.append,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(sample.snapshot["phase"], "shop")
        self.assertEqual(sample.gamestate["state"], "SHOP")
        self.assertIsNotNone(sample.player_view)
        # File fallback is freshness-checked against the latest BalatroBot state.
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(logs, [])

    def test_balatrobot_default_source_and_unknown_source(self) -> None:
        client = _FakeClient({"state": "SHOP"})
        source = LiveStateSource(state_source=STATE_SOURCE_BALATROBOT, client=client)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertIsNone(sample.snapshot)
        self.assertEqual(client.calls, [("gamestate", None)])
        with self.assertRaises(ValueError):
            LiveStateSource(state_source="invalid", client=client)
        with self.assertRaises(LiveStateError):
            LiveStateSource(state_source=STATE_SOURCE_BALATROBOT).fetch()

    def test_agent_cli_parser_state_source_defaults_and_flags(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        default = parser.parse_args(["--checkpoint", "dummy.pt"])
        self.assertEqual(default.state_source, "balatrobot")
        self.assertEqual(default.exporter_host, "127.0.0.1")
        self.assertEqual(default.exporter_port, 47830)
        self.assertTrue(default.exporter_fallback_balatrobot)
        self.assertEqual(default.exporter_receive_timeout_s, 1.0)
        self.assertIsNone(default.exporter_fallback_path)

        parsed = parser.parse_args(
            [
                "--checkpoint",
                "dummy.pt",
                "--state-source",
                "exporter",
                "--exporter-host",
                "127.0.0.1",
                "--exporter-port",
                "47999",
                "--exporter-fallback-path",
                "artifacts/fallback.json",
                "--exporter-receive-timeout-s",
                "0.25",
                "--no-exporter-fallback-balatrobot",
            ]
        )
        self.assertEqual(parsed.state_source, "exporter")
        self.assertEqual(parsed.exporter_port, 47999)
        self.assertEqual(parsed.exporter_fallback_path, "artifacts/fallback.json")
        self.assertEqual(parsed.exporter_receive_timeout_s, 0.25)
        self.assertFalse(parsed.exporter_fallback_balatrobot)

        # Invalid exporter port is rejected by run_agent validation.
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            cli.run_agent(
                [
                    "--checkpoint",
                    "dummy.pt",
                    "--state-source",
                    "exporter",
                    "--exporter-port",
                    "70000",
                ]
            )
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--exporter-port", stderr.getvalue())

    def test_agent_run_uses_exporter_state_without_gamestate_rpc(self) -> None:
        cli = _load_cli_module()
        view = _load_shop_view()
        port = _free_port()
        client = _FakeClient()
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        sender = threading.Thread(target=_wait_and_send_view, args=(port, view), daemon=True)
        sender.start()
        with (
            mock.patch.dict(sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}),
            mock.patch.object(cli, "BalatroBotRPCClient", lambda **_kwargs: client),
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
                    "--dry-run",
                    "--state-source",
                    "exporter",
                    "--exporter-port",
                    str(port),
                    "--exporter-receive-timeout-s",
                    "2.0",
                ]
            )
        sender.join(timeout=2.0)
        self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
        self.assertIn("state_source=exporter", stdout.getvalue())
        self.assertIn('action=["NextRound"]', stdout.getvalue())
        self.assertEqual(_FakePolicy.last_observation, ("shop", "shop"))
        self.assertEqual(client.calls, [("health", None)])
        self.assertNotIn("falling back", stderr.getvalue())

    def test_agent_run_exporter_failure_falls_back_to_balatrobot_rpc(self) -> None:
        cli = _load_cli_module()
        # Occupy the advertised exporter port so the receiver cannot bind.
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        self.addCleanup(occupied.close)
        port = int(occupied.getsockname()[1])
        client = _FakeClient({"state": "SHOP"})
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}),
            mock.patch.object(cli, "BalatroBotRPCClient", lambda **_kwargs: client),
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
                    "--dry-run",
                    "--state-source",
                    "exporter",
                    "--exporter-port",
                    str(port),
                    "--exporter-receive-timeout-s",
                    "0.05",
                ]
            )
        self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
        self.assertIn("falling back to balatrobot RPC state source", stderr.getvalue())
        self.assertIn(("gamestate", None), client.calls)
        self.assertEqual(client.calls[0], ("health", None))
        self.assertEqual(_FakePolicy.last_observation, ("shop", "shop"))

    def test_agent_run_exporter_failure_without_fallback_exits_nonzero(self) -> None:
        cli = _load_cli_module()
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        self.addCleanup(occupied.close)
        port = int(occupied.getsockname()[1])
        client = _FakeClient({"state": "SHOP"})
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePolicy  # type: ignore[attr-defined]
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}),
            mock.patch.object(cli, "BalatroBotRPCClient", lambda **_kwargs: client),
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
                    "--dry-run",
                    "--state-source",
                    "exporter",
                    "--exporter-port",
                    str(port),
                    "--exporter-receive-timeout-s",
                    "0.05",
                    "--no-exporter-fallback-balatrobot",
                ]
            )
        self.assertEqual(code, 1, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
        self.assertIn("state source unavailable", stderr.getvalue())
        self.assertEqual(client.calls, [("health", None)])

    def test_powershell_wrappers_wire_state_source_flags(self) -> None:
        from tests.unit.test_win11_live_autolaunch import (
            _assert_ps_delimiters_balanced,
            _extract_ps_function,
        )

        start_path = ROOT / "scripts" / "win11" / "start_balatrobot_agent.ps1"
        sync_path = ROOT / "scripts" / "win11" / "sync_and_launch_live.ps1"
        start_text = start_path.read_text(encoding="utf-8")
        sync_text = sync_path.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(start_text)
        _assert_ps_delimiters_balanced(sync_text)
        self.assertIn('[ValidateSet("balatrobot", "exporter")]', start_text)
        self.assertIn('[string]$StateSource = "exporter"', start_text)
        self.assertIn('$AgentArgs += @("--state-source", $StateSource)', start_text)
        self.assertIn('$AgentArgs += @("--exporter-port", "$ExporterPort")', start_text)
        self.assertIn("--no-exporter-fallback-balatrobot", start_text)
        args_fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        self.assertIn('"--state-source", $script:StateSource', args_fn)
        self.assertIn('[string]$StateSource = "exporter"', sync_text)
        self.assertIn("[switch]$NoLiveOverlapPimc", sync_text)

    def test_agent_module_source_has_state_source_wiring(self) -> None:
        source = AGENT_PATH.read_text(encoding="utf-8")
        self.assertIn("LiveStateSource", source)
        self.assertIn("LiveStateUnavailableError", source)
        self.assertIn("--state-source", source)
        self.assertIn("--exporter-fallback-balatrobot", source)
        self.assertIn("live_state_source.fetch()", source)
        self.assertIn("live_state_source.close()", source)

    def test_selecting_hand_cached_replay_avoids_timeout_loop_when_client_alive(self) -> None:
        first_view = _make_selecting_hand_view(hands_left=4)
        updated_view = _make_selecting_hand_view(hands_left=3)
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(first_view), None, None, copy.deepcopy(updated_view)],
            alive=True,
        )
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        s1 = source.fetch()
        self.assertEqual(s1.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(s1.cached_replay)
        self.assertEqual(s1.gamestate["state"], "SELECTING_HAND")

        # Unchanged board poll: fast-polls (0.0 + 0.05s) instead of blocking 1.0s,
        # replays cached view, makes 0 RPC calls, logs no fallback/recovery churn.
        s2 = source.fetch()
        self.assertEqual(s2.source, STATE_SOURCE_EXPORTER)
        self.assertTrue(s2.cached_replay)
        self.assertEqual(s2.gamestate["state"], "SELECTING_HAND")
        self.assertEqual(s2.snapshot["hands_left"], 4)
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])
        self.assertEqual(source.fallback_count, 0)
        self.assertGreaterEqual(receiver.prune_calls, 1)
        self.assertEqual(receiver.timeouts[1:], [0.0, 0.05])

        # Fresh frame arriving immediately replaces cached replay.
        s3 = source.fetch()
        self.assertEqual(s3.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(s3.cached_replay)
        self.assertEqual(s3.snapshot["hands_left"], 3)
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])

    def test_selecting_hand_does_not_replay_when_client_disconnected(self) -> None:
        view = _make_selecting_hand_view()
        receiver = _FakeLiveReceiver([copy.deepcopy(view), None, None], alive=True)
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=False,
            receiver_factory=lambda _cfg: receiver,
        )
        _ = source.fetch()
        receiver.alive = False
        with self.assertRaises(LiveStateUnavailableError):
            source.fetch()
        self.assertGreaterEqual(receiver.prune_calls, 1)

    def test_selecting_hand_cached_replay_rejected_when_stale_vs_recent_rpc(self) -> None:
        view = _make_selecting_hand_view(ante=1, round_num=1)
        receiver = _FakeLiveReceiver([copy.deepcopy(view), None, None], alive=True)
        client = _FakeClient({"state": "SHOP", "ante_num": 1, "round_num": 1})
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        _ = source.fetch()
        # Simulate a recent RPC reference showing the game progressed to SHOP.
        source._last_rpc_gamestate = {"state": "SHOP", "ante_num": 1, "round_num": 1}
        source._last_rpc_at = time.monotonic()

        stale = source.fetch()
        self.assertEqual(stale.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(stale.fallback_used)
        self.assertIn("exporter state stale", stale.fallback_reason or "")
        self.assertEqual(stale.gamestate["state"], "SHOP")

    def test_inactive_and_terminal_cached_views_do_not_replay(self) -> None:
        for label in ("menu", "game_over"):
            view = _make_selecting_hand_view()
            if label == "menu":
                view["fsd_meta"] = {"terminal_state": False, "inactive_phase": "menu"}
            else:
                view["phase"] = "game_over"
                view["current_round"]["hands_left"] = 0
                view["run"]["won"] = False
            receiver = _FakeLiveReceiver([copy.deepcopy(view), None], alive=True)
            source = LiveStateSource(
                state_source=STATE_SOURCE_EXPORTER,
                exporter_receive_timeout_s=0.05,
                fallback_to_balatrobot=False,
                receiver_factory=lambda _cfg, rx=receiver: rx,
            )
            _ = source.fetch()
            with self.assertRaises(LiveStateUnavailableError):
                source.fetch()
            self.assertEqual(receiver.prune_calls, 0, f"label={label}")

    def test_long_idle_reuse_all_active_phases_preserves_fsd_meta(self) -> None:
        phase_views = {
            "selecting_hand": _make_selecting_hand_view(hands_left=4),
            "shop": _load_shop_view(),
            "pack_opening": _make_selecting_hand_view(hands_left=4),
            "blind_select": _make_blind_select_view(),
            "round_eval": _make_selecting_hand_view(hands_left=4),
        }
        for phase, template in phase_views.items():
            view = copy.deepcopy(template)
            view["phase"] = phase
            if phase == "shop":
                view["game"]["ante"] = 1
                view["game"]["round"] = 1
            if phase in ("pack_opening", "round_eval"):
                view["shop"] = None
            if phase == "blind_select":
                view["shop"] = None
            view["fsd_meta"] = {
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": f"fp-{phase}",
                "frame_id": 7,
                "round_eval_ready": phase == "round_eval",
                "inactive_phase": None,
            }
            receiver = _FakeLiveReceiver(
                [copy.deepcopy(view), None, None, None, None], alive=True
            )
            client = _FakeClient({"state": "SHOP", "ante_num": 1, "round_num": 1})
            logs: list[str] = []
            source = LiveStateSource(
                state_source=STATE_SOURCE_EXPORTER,
                client=client,
                exporter_receive_timeout_s=1.0,
                fallback_to_balatrobot=True,
                log=logs.append,
                receiver_factory=lambda _cfg, rx=receiver: rx,
            )
            self.addCleanup(source.close)
            first = source.fetch()
            self.assertEqual(first.source, STATE_SOURCE_EXPORTER, phase)
            self.assertFalse(first.cached_replay, phase)
            self.assertIsNotNone(first.fsd_meta, phase)
            assert first.fsd_meta is not None
            self.assertEqual(first.fsd_meta["state_fingerprint"], f"fp-{phase}")
            for idx in range(4):
                replayed = source.fetch()
                self.assertEqual(replayed.source, STATE_SOURCE_EXPORTER, (phase, idx))
                self.assertTrue(replayed.cached_replay, (phase, idx))
                self.assertEqual(replayed.snapshot["phase"], phase)
                self.assertIsNotNone(replayed.fsd_meta, (phase, idx))
                assert replayed.fsd_meta is not None
                self.assertEqual(
                    replayed.fsd_meta["state_fingerprint"], f"fp-{phase}"
                )
                self.assertIn("fsd_meta", replayed.player_view or {})
            self.assertEqual(client.calls, [], phase)
            self.assertEqual(logs, [], phase)
            self.assertEqual(source.fallback_count, 0, phase)
            self.assertEqual(source.exporter_count, 5, phase)
            # Idle reuse must never fall back to the blocking 1.0s receive.
            self.assertNotIn(1.0, receiver.timeouts[1:], phase)
            self.assertEqual(receiver.timeouts[1:], [0.0, 0.05] * 4, phase)

    def test_cached_replay_client_disconnect_falls_back_to_rpc(self) -> None:
        view = _make_selecting_hand_view(hands_left=4)
        receiver = _FakeLiveReceiver([copy.deepcopy(view), None, None], alive=True)
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_EXPORTER)
        receiver.alive = False
        fallback = source.fetch()
        self.assertEqual(fallback.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(fallback.fallback_used)
        self.assertFalse(fallback.cached_replay)
        self.assertIsNone(fallback.fsd_meta)
        self.assertIn("no new PlayerView", fallback.fallback_reason or "")
        self.assertEqual(fallback.gamestate["state"], "SELECTING_HAND")
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(source.fallback_count, 1)
        self.assertGreaterEqual(receiver.prune_calls, 1)
        self.assertTrue(
            any("falling back to balatrobot RPC state source" in entry for entry in logs),
            logs,
        )

    def test_cached_replay_rejected_when_cached_frame_age_is_stale(self) -> None:
        view = _make_selecting_hand_view(hands_left=4)
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(view), None, None], alive=True, frame_age_s=0.2
        )
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_EXPORTER)
        # Connected TCP socket with no fresh frames beyond the idle bound must
        # not replay forever; fall back to RPC for a fresh reference.
        receiver.frame_age_s = 60.0
        stale = source.fetch()
        self.assertEqual(stale.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(stale.fallback_used)
        self.assertIsNone(stale.fsd_meta)
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(source.fallback_count, 1)
        self.assertTrue(any("stale" in entry for entry in logs), logs)

    def test_unchanged_exporter_heartbeat_keeps_replay_without_fallback_loop(self) -> None:
        class _Clock:
            def __init__(self) -> None:
                self.now = 100.0

            def __call__(self) -> float:
                return self.now

        clock = _Clock()
        view = _make_blind_select_view(ante=1, round_num=1)
        view["game"]["blind_on_deck"] = None
        view["fsd_meta"] = {
            "phase_ready": False,
            "anim_idle": False,
            "blind_on_deck": None,
            "blind_select_ready": False,
            "state_fingerprint": "fp-unprepared",
            "frame_id": 1,
            "terminal_state": False,
            "inactive_phase": None,
            "hand_cards_n": 0,
        }
        # Receiver queued one initial frame; subsequent polls return no new
        # frame (identical heartbeat payloads are deduped by the receiver) but
        # report a fresh heartbeat frame age while the TCP peer stays alive.
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(view), None, None, None], alive=True, frame_age_s=0.2
        )
        client = _FakeClient({"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1})
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
            clock=clock,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(first.cached_replay)
        self.assertFalse(first.fallback_used)

        # Past EXPORTER_IDLE_REPLAY_MAX_AGE_S: fresh receiver heartbeat keeps
        # unchanged cached replay alive (no RPC fallback / EXPORTER_FALLBACK).
        clock.now = 100.0 + 6.0
        for _ in range(3):
            replay = source.fetch()
            self.assertEqual(replay.source, STATE_SOURCE_EXPORTER)
            self.assertTrue(replay.cached_replay)
            self.assertFalse(replay.fallback_used)
            self.assertEqual(replay.snapshot["phase"], "blind_select")
            self.assertIsNone(replay.snapshot["blind_on_deck"])
            assert replay.fsd_meta is not None
            self.assertFalse(replay.fsd_meta["blind_select_ready"])
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])
        self.assertEqual(source.fallback_count, 0)

        # If the heartbeat stops (receiver frame age grows stale), expired
        # cached replay falls back to RPC instead of replaying forever.
        receiver.frame_age_s = 60.0
        stale = source.fetch()
        self.assertEqual(stale.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(stale.fallback_used)
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(source.fallback_count, 1)

    def test_real_receiver_dedupes_unchanged_heartbeat_but_refreshes_frame_age(
        self,
    ) -> None:
        receiver = PlayerViewStreamReceiver(port=0)
        receiver.start()
        self.addCleanup(receiver.close)
        view = _make_blind_select_view(ante=1, round_num=1)
        _wait_and_send_view(receiver.port, view)
        first = receiver.receive(timeout=1.0)
        self.assertIsNotNone(first)
        age_before = receiver.last_frame_age_s()
        self.assertIsNotNone(age_before)
        # Exact duplicate payload (idle heartbeat) is deduped (no new frame),
        # while receiver liveness frame age is refreshed.
        _wait_and_send_view(receiver.port, view)
        duplicate = receiver.receive(timeout=0.15)
        self.assertIsNone(duplicate)
        self.assertGreaterEqual(receiver.stats["frames_received"], 2)
        age_after = receiver.last_frame_age_s()
        self.assertIsNotNone(age_after)
        self.assertLessEqual(float(age_after), 2.0)

    def test_shop_to_blind_select_same_round_progress_is_accepted(self) -> None:
        blind_view = _make_blind_select_view(ante=1, round_num=1)
        blind_view["fsd_meta"] = {
            "phase_ready": True,
            "anim_idle": True,
            "state_fingerprint": "fp-blind",
            "frame_id": 9,
        }
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(blind_view), None, None], alive=True
        )
        client = _FakeClient(
            {"state": "SHOP", "ante_num": 1, "round_num": 1}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        # Simulate an old <=2s RPC reference captured in shop before NextRound.
        source._last_rpc_gamestate = {"state": "SHOP", "ante_num": 1, "round_num": 1}
        source._last_rpc_at = time.monotonic()

        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertFalse(sample.cached_replay)
        self.assertEqual(sample.snapshot["phase"], "blind_select")
        self.assertEqual(sample.fsd_meta["state_fingerprint"], "fp-blind")
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])
        # Accepted transition must invalidate the stale pre-transition RPC cache.
        self.assertIsNone(source._last_rpc_gamestate)
        self.assertIsNone(source._last_rpc_at)

        replayed = source.fetch()
        self.assertEqual(replayed.source, STATE_SOURCE_EXPORTER)
        self.assertTrue(replayed.cached_replay)
        self.assertEqual(replayed.snapshot["phase"], "blind_select")
        self.assertEqual(replayed.fsd_meta["state_fingerprint"], "fp-blind")
        self.assertEqual(client.calls, [])

    def test_still_stale_blind_select_vs_rpc_selecting_hand_is_rejected(self) -> None:
        blind_view = _make_blind_select_view(ante=1, round_num=1)
        receiver = _FakeLiveReceiver([copy.deepcopy(blind_view), None], alive=True)
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.2,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source._last_rpc_gamestate = {
            "state": "SELECTING_HAND",
            "ante_num": 1,
            "round_num": 1,
        }
        source._last_rpc_at = time.monotonic()
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertIn("exporter state stale", sample.fallback_reason or "")
        self.assertIn("blind_select", sample.fallback_reason or "")
        self.assertIn("selecting_hand", sample.fallback_reason or "")
        self.assertEqual(sample.gamestate["state"], "SELECTING_HAND")
        self.assertIsNone(source.latest_player_view)
        # The recent cached RPC reference is reused without an extra RPC call.
        self.assertEqual(client.calls, [])

    def test_blind_select_with_drawn_hand_resyncs_via_next_frame(self) -> None:
        bad_view = _make_blind_select_view(drawn_hand=True)
        good_view = _make_selecting_hand_view(ante=1, round_num=2, hands_left=4)
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(bad_view), copy.deepcopy(good_view)], alive=True
        )
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 2}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertFalse(sample.cached_replay)
        self.assertEqual(sample.snapshot["phase"], "selecting_hand")
        self.assertEqual(sample.snapshot["ante"], 1)
        self.assertEqual(sample.snapshot["round"], 2)
        self.assertEqual(client.calls, [])
        self.assertEqual(logs, [])
        self.assertEqual(source.latest_player_view["phase"], "selecting_hand")

    def test_blind_select_with_drawn_hand_resyncs_via_rpc_and_clears_cache(self) -> None:
        normal_blind = _make_blind_select_view(ante=1, round_num=1)
        bad_blind = _make_blind_select_view(ante=1, round_num=1, drawn_hand=True)
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(normal_blind), copy.deepcopy(bad_blind), None, None],
            alive=True,
        )
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 2}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        first = source.fetch()
        self.assertEqual(first.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(first.snapshot["phase"], "blind_select")
        self.assertIsNotNone(source.latest_player_view)

        # Transition race: stale blind_select frame still has drawn hand cards.
        resynced = source.fetch()
        self.assertEqual(resynced.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(resynced.fallback_used)
        self.assertIn("blind_select", resynced.fallback_reason or "")
        self.assertIn("drawn hand", resynced.fallback_reason or "")
        self.assertEqual(resynced.gamestate["state"], "SELECTING_HAND")
        self.assertIsNone(source.latest_player_view)
        self.assertEqual(client.calls, [("gamestate", None)])

        # The stale cached blind_select must never be replayed again.
        after = source.fetch()
        self.assertEqual(after.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(after.fallback_used)
        self.assertNotEqual(after.gamestate["state"], "BLIND_SELECT")
        self.assertEqual(client.calls, [("gamestate", None), ("gamestate", None)])


def _seed_recent_rpc(source: LiveStateSource, gamestate: dict[str, Any]) -> None:
    source._last_rpc_gamestate = copy.deepcopy(gamestate)
    source._last_rpc_at = time.monotonic()


def _make_pack_view(
    *,
    ante: int = 1,
    round_num: int = 2,
    cards: list[dict[str, Any]] | None = None,
    return_phase: str | None = None,
) -> dict[str, Any]:
    view = _make_selecting_hand_view(ante=ante, round_num=round_num)
    view["phase"] = "pack_opening"
    source_card = _load_shop_view()["shop"]["jokers"][0]
    view["pack"] = {
        "kind": "Arcana",
        "choices_remaining": 1,
        "cards": [copy.deepcopy(source_card)] if cards is None else cards,
    }
    if return_phase is not None:
        view["return_phase"] = return_phase
    return view


class LiveStatePhaseTransitionIntegrationTest(unittest.TestCase):
    def test_shop_to_blind_select_same_round_and_boss_ante_plus_one_accepted(self) -> None:
        cases = (
            (1, 1, 1, 1),
            (1, 3, 2, 3),
        )
        for prev_ante, prev_round, next_ante, next_round in cases:
            with self.subTest(
                prev_ante=prev_ante,
                prev_round=prev_round,
                next_ante=next_ante,
                next_round=next_round,
            ):
                blind_view = _make_blind_select_view(
                    ante=next_ante, round_num=next_round
                )
                receiver = _FakeLiveReceiver(
                    [copy.deepcopy(blind_view)], alive=True
                )
                client = _FakeClient(
                    {
                        "state": "SHOP",
                        "ante_num": prev_ante,
                        "round_num": prev_round,
                    }
                )
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=0.05,
                    fallback_to_balatrobot=True,
                    receiver_factory=lambda _cfg, rx=receiver: rx,
                )
                self.addCleanup(source.close)
                _seed_recent_rpc(source, client.gamestate_value)
                sample = source.fetch()
                self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
                self.assertFalse(sample.fallback_used)
                self.assertEqual(sample.snapshot["phase"], "blind_select")
                self.assertEqual(sample.snapshot["ante"], next_ante)
                self.assertEqual(sample.snapshot["round"], next_round)
                self.assertEqual(client.calls, [])
                self.assertIsNone(source._last_rpc_gamestate)

    def test_shop_to_blind_select_invalid_position_edges_rejected(self) -> None:
        cases = (
            ("round_changed", 1, 2, 1, 3),
            ("ante_jump_two", 1, 2, 3, 2),
            ("ante_backwards", 2, 2, 1, 2),
        )
        for label, prev_ante, prev_round, next_ante, next_round in cases:
            with self.subTest(label=label):
                blind_view = _make_blind_select_view(
                    ante=next_ante, round_num=next_round
                )
                receiver = _FakeLiveReceiver(
                    [copy.deepcopy(blind_view)], alive=True
                )
                client = _FakeClient(
                    {
                        "state": "SHOP",
                        "ante_num": prev_ante,
                        "round_num": prev_round,
                    }
                )
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=0.05,
                    fallback_to_balatrobot=True,
                    receiver_factory=lambda _cfg, rx=receiver: rx,
                )
                self.addCleanup(source.close)
                _seed_recent_rpc(source, client.gamestate_value)
                sample = source.fetch()
                self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
                self.assertTrue(sample.fallback_used)
                self.assertIn("exporter state stale", sample.fallback_reason or "")
                self.assertIn("blind_select", sample.fallback_reason or "")
                self.assertEqual(sample.gamestate["state"], "SHOP")
                self.assertEqual(client.calls, [])

    def test_pack_opening_return_phase_transitions_accepted_and_mismatch_rejected(self) -> None:
        # shop -> pack_opening: return_phase inferred from origin.
        pack_view = _make_pack_view(ante=1, round_num=2)
        receiver = _FakeLiveReceiver([copy.deepcopy(pack_view)], alive=True)
        client = _FakeClient({"state": "SHOP", "ante_num": 1, "round_num": 2})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg, rx=receiver: rx,
        )
        self.addCleanup(source.close)
        _seed_recent_rpc(source, client.gamestate_value)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(sample.snapshot["phase"], "pack_opening")

        # Explicit wrong return_phase is rejected by SM-1.
        bad_pack = _make_pack_view(ante=1, round_num=2, return_phase="blind_select")
        receiver_bad = _FakeLiveReceiver([copy.deepcopy(bad_pack)], alive=True)
        source_bad = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg, rx=receiver_bad: rx,
        )
        self.addCleanup(source_bad.close)
        _seed_recent_rpc(source_bad, {"state": "SHOP", "ante_num": 1, "round_num": 2})
        rejected = source_bad.fetch()
        self.assertEqual(rejected.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(rejected.fallback_used)
        self.assertIn(
            "shop_pack_requires_return_phase_shop",
            rejected.fallback_reason or "",
        )

        # pack_opening -> blind_select same position is an allowed SM-1 wrap.
        blind_view = _make_blind_select_view(ante=1, round_num=2)
        receiver_blind = _FakeLiveReceiver([copy.deepcopy(blind_view)], alive=True)
        client_pack = _FakeClient(
            {"state": "PACK_OPENING", "ante_num": 1, "round_num": 2}
        )
        source_blind = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client_pack,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg, rx=receiver_blind: rx,
        )
        self.addCleanup(source_blind.close)
        _seed_recent_rpc(source_blind, client_pack.gamestate_value)
        accepted = source_blind.fetch()
        self.assertEqual(accepted.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(accepted.snapshot["phase"], "blind_select")

    def test_blind_select_to_selecting_hand_progress_and_transient_frame_skipped(self) -> None:
        # Round advance satisfies the SM-1 blind_select -> selecting_hand edge.
        selecting = _make_selecting_hand_view(ante=1, round_num=2, hands_left=4)
        receiver = _FakeLiveReceiver([copy.deepcopy(selecting)], alive=True)
        client = _FakeClient(
            {"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1}
        )
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg, rx=receiver: rx,
        )
        self.addCleanup(source.close)
        _seed_recent_rpc(source, client.gamestate_value)
        progressed = source.fetch()
        self.assertEqual(progressed.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(progressed.snapshot["phase"], "selecting_hand")

        # Same round with a drawn hand card is also valid progress.
        selecting_hand_card = _make_selecting_hand_view(
            ante=1, round_num=1, hands_left=4
        )
        selecting_hand_card["hand"] = [
            copy.deepcopy(_load_shop_view()["shop"]["jokers"][0])
        ]
        receiver_hand = _FakeLiveReceiver(
            [copy.deepcopy(selecting_hand_card)], alive=True
        )
        source_hand = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=_FakeClient(
                {"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1}
            ),
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg, rx=receiver_hand: rx,
        )
        self.addCleanup(source_hand.close)
        _seed_recent_rpc(
            source_hand,
            {"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1},
        )
        with_hand = source_hand.fetch()
        self.assertEqual(with_hand.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(with_hand.snapshot["phase"], "selecting_hand")

        # In-flight SelectBlind: stale blind_select frame is skipped, transient
        # hand>0 blind_select frame resyncs to the next SELECTING_HAND frame.
        initial = _make_blind_select_view(ante=1, round_num=1)
        bad_blind = _make_blind_select_view(
            ante=1, round_num=1, drawn_hand=True
        )
        good_selecting = _make_selecting_hand_view(
            ante=1, round_num=2, hands_left=4
        )
        good_selecting["hand"] = [
            copy.deepcopy(_load_shop_view()["shop"]["jokers"][0])
        ]
        receiver_flow = _FakeLiveReceiver(
            [
                copy.deepcopy(initial),
                copy.deepcopy(initial),
                copy.deepcopy(bad_blind),
                copy.deepcopy(good_selecting),
            ],
            alive=True,
        )
        flow_source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=_FakeClient({"state": "BLIND_SELECT"}),
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg, rx=receiver_flow: rx,
        )
        self.addCleanup(flow_source.close)
        first = flow_source.fetch()
        self.assertEqual(first.snapshot["phase"], "blind_select")
        flow_source.mark_in_flight(
            "SelectBlind", "blind_select", ["selecting_hand"], ttl_s=1.0
        )
        resynced = flow_source.fetch()
        self.assertEqual(resynced.source, STATE_SOURCE_EXPORTER)
        self.assertEqual(resynced.snapshot["phase"], "selecting_hand")
        self.assertFalse(flow_source.in_flight_active)
        self.assertGreaterEqual(flow_source.in_flight_skipped_count, 1)
        self.assertEqual(flow_source.in_flight_timeout_count, 0)

    def test_true_regressive_stale_frames_blocked(self) -> None:
        cases = (
            (
                "shop_to_selecting_hand",
                {"state": "SHOP", "ante_num": 1, "round_num": 1},
                _make_selecting_hand_view(ante=1, round_num=1),
                "SHOP",
            ),
            (
                "shop_to_round_eval",
                {"state": "SHOP", "ante_num": 1, "round_num": 1},
                _make_selecting_hand_view(ante=1, round_num=1),
                "SHOP",
            ),
            (
                "selecting_hand_to_blind_select",
                {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1},
                _make_blind_select_view(ante=1, round_num=1),
                "SELECTING_HAND",
            ),
        )
        for label, rpc_ref, view, expected_rpc_state in cases:
            if label == "shop_to_round_eval":
                view = copy.deepcopy(view)
                view["phase"] = "round_eval"
                view["shop"] = None
            with self.subTest(label=label):
                receiver = _FakeLiveReceiver([copy.deepcopy(view)], alive=True)
                client = _FakeClient(rpc_ref)
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=0.05,
                    fallback_to_balatrobot=True,
                    receiver_factory=lambda _cfg, rx=receiver: rx,
                )
                self.addCleanup(source.close)
                _seed_recent_rpc(source, rpc_ref)
                sample = source.fetch()
                self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
                self.assertTrue(sample.fallback_used)
                self.assertIn("exporter state stale", sample.fallback_reason or "")
                self.assertEqual(sample.gamestate["state"], expected_rpc_state)
                self.assertEqual(client.calls, [])

    def test_same_phase_same_position_reference_is_not_treated_as_regression(self) -> None:
        for phase, view, rpc_state in (
            ("shop", _load_shop_view(), "SHOP"),
            (
                "round_eval",
                _make_selecting_hand_view(ante=1, round_num=1),
                "ROUND_EVAL",
            ),
        ):
            with self.subTest(phase=phase):
                if phase == "round_eval":
                    view = copy.deepcopy(view)
                    view["phase"] = "round_eval"
                    view["shop"] = None
                receiver = _FakeLiveReceiver([copy.deepcopy(view)], alive=True)
                client = _FakeClient(
                    {"state": rpc_state, "ante_num": 1, "round_num": 1}
                )
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=0.05,
                    fallback_to_balatrobot=True,
                    receiver_factory=lambda _cfg, rx=receiver: rx,
                )
                self.addCleanup(source.close)
                _seed_recent_rpc(source, client.gamestate_value)
                sample = source.fetch()
                self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
                self.assertEqual(sample.snapshot["phase"], phase)

    def test_file_fallback_strict_mismatch_preserved(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_sm2_file_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(temp_dir, ignore_errors=True))
        fallback = temp_dir / "fsd_player_view.json"
        write_atomic_json(fallback, _make_blind_select_view(ante=1, round_num=1))
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
        )
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_port=0,
            exporter_fallback_path=fallback,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertIn("does not match", sample.fallback_reason or "")
        self.assertEqual(client.calls, [("gamestate", None)])


class LiveStateInFlightHookTest(unittest.TestCase):
    def test_mark_in_flight_skips_waiting_frames_then_matches(self) -> None:
        old_shop = _load_shop_view()
        blind_view = _make_blind_select_view(ante=1, round_num=1)
        receiver = _FakeLiveReceiver(
            [
                copy.deepcopy(old_shop),
                copy.deepcopy(blind_view),
            ],
            alive=True,
            last_source="tcp",
        )
        client = _FakeClient({"state": "SHOP", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "NextRound", "shop", ["blind_select"], ttl_s=1.0
        )
        self.assertTrue(source.in_flight_active)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertEqual(sample.snapshot["phase"], "blind_select")
        self.assertFalse(source.in_flight_active)
        self.assertGreaterEqual(source.in_flight_skipped_count, 1)
        self.assertEqual(source.in_flight_timeout_count, 0)
        self.assertEqual(source.exporter_count, 1)
        self.assertEqual(client.calls, [])

    def test_in_flight_timeout_forces_single_rpc_resync(self) -> None:
        old_shop = _load_shop_view()
        receiver = _FakeLiveReceiver([copy.deepcopy(old_shop)], alive=True)
        client = _FakeClient(
            {"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1}
        )
        logs: list[str] = []
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            log=logs.append,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "NextRound", "shop", ["blind_select"], ttl_s=0.04
        )
        started = time.monotonic()
        sample = source.fetch()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertEqual(sample.gamestate["state"], "BLIND_SELECT")
        self.assertIn("in-flight transition timed out", sample.fallback_reason or "")
        self.assertIn("NextRound", sample.fallback_reason or "")
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(source.in_flight_timeout_count, 1)
        self.assertEqual(source.in_flight_resync_count, 1)
        self.assertEqual(source.exporter_count, 0)
        self.assertIsNone(source.latest_player_view)
        self.assertFalse(source.in_flight_active)
        self.assertTrue(any("forcing balatrobot RPC resync" in entry for entry in logs))
        # Recovery is one-shot; a subsequent normal fetch resumes the loop.
        self.assertEqual(source.fetch().source, STATE_SOURCE_BALATROBOT)
        self.assertEqual(client.calls, [("gamestate", None), ("gamestate", None)])

    def test_in_flight_timeout_hard_bound_with_frozen_clock_is_finite(self) -> None:
        class _FrozenClock:
            def __call__(self) -> float:
                return 100.0

        old_shop = _load_shop_view()
        receiver = _FakeLiveReceiver([copy.deepcopy(old_shop)], alive=True)
        client = _FakeClient(
            {"state": "BLIND_SELECT", "ante_num": 1, "round_num": 1}
        )
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg: receiver,
            clock=_FrozenClock(),
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "NextRound", "shop", ["blind_select"], ttl_s=0.04
        )
        started = time.monotonic()
        sample = source.fetch()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.5)
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertEqual(source.in_flight_timeout_count, 1)
        self.assertEqual(source.in_flight_resync_count, 1)

    def test_in_flight_timeout_without_rpc_fallback_is_bounded(self) -> None:
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(_load_shop_view())], alive=True
        )
        client = _FakeClient({"state": "BLIND_SELECT"})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=False,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "NextRound", "shop", ["blind_select"], ttl_s=0.03
        )
        with self.assertRaises(LiveStateUnavailableError) as ctx:
            source.fetch()
        self.assertIn("fallback disabled", str(ctx.exception))
        self.assertEqual(client.calls, [])
        self.assertEqual(source.in_flight_timeout_count, 1)
        self.assertFalse(source.in_flight_active)

    def test_in_flight_timeout_rpc_error_propagates_once(self) -> None:
        class _FailingClient:
            def __init__(self) -> None:
                self.calls = 0

            def gamestate(self) -> dict[str, Any]:
                self.calls += 1
                raise RuntimeError("rpc unavailable")

        client = _FailingClient()
        receiver = _FakeLiveReceiver(
            [copy.deepcopy(_load_shop_view())], alive=True
        )
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=True,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "NextRound", "shop", ["blind_select"], ttl_s=0.03
        )
        started = time.monotonic()
        with self.assertRaises(RuntimeError):
            source.fetch()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertEqual(client.calls, 1)
        self.assertEqual(source.in_flight_timeout_count, 1)
        self.assertEqual(source.in_flight_resync_count, 0)
        self.assertFalse(source.in_flight_active)

    def test_mark_in_flight_validation_and_clear(self) -> None:
        source = LiveStateSource(
            state_source=STATE_SOURCE_BALATROBOT, client=_FakeClient()
        )
        self.addCleanup(source.close)
        with self.assertRaises(ValueError):
            source.mark_in_flight("", "shop", ["blind_select"])
        with self.assertRaises(ValueError):
            source.mark_in_flight("NextRound", "UNKNOWN", ["blind_select"])
        with self.assertRaises(ValueError):
            source.mark_in_flight("NextRound", "shop", [])
        with self.assertRaises(ValueError):
            source.mark_in_flight("NextRound", "shop", ["blind_select"], ttl_s=0.0)
        source.mark_in_flight("NextRound", "shop", ["blind_select"], ttl_s=1.0)
        self.assertTrue(source.in_flight_active)
        self.assertEqual(source.in_flight.action_name, "NextRound")
        with self.assertRaises(RuntimeError):
            source.mark_in_flight("Other", "shop", ["shop"], ttl_s=1.0)
        self.assertTrue(source.clear_in_flight())
        self.assertFalse(source.clear_in_flight())
        self.assertFalse(source.in_flight_active)


class LiveStateActionBarrierPollTest(unittest.TestCase):
    def test_barrier_poll_uses_full_tick_timeout_and_avoids_premature_rpc(self) -> None:
        from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState

        class _Clock:
            def __init__(self) -> None:
                self.t = 100.0

            def __call__(self) -> float:
                return self.t

        clock = _Clock()
        barrier = ActionBarrierFSM(
            commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock
        )
        _pre_view = _make_selecting_hand_view(hands_left=4)
        post_view = _make_selecting_hand_view(hands_left=3)
        post_view["fsd_meta"] = {"state_epoch": 2, "phase_ready": True}
        receiver = _FakeLiveReceiver([None, None, copy.deepcopy(post_view)], alive=True)
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        source._action_barrier = barrier
        self.addCleanup(source.close)
        barrier.begin_dispatch(
            "PlayHand",
            {"phase": "selecting_hand", "hands_left": 4},
            {"state_epoch": 1, "phase_ready": True},
        )
        clock.t = 104.0  # Simulate 4.0s blocking RPC animation.
        barrier.mark_dispatched()
        self.assertEqual(barrier.state, BarrierState.AWAITING_COMMIT)

        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertEqual(sample.snapshot["hands_left"], 3)
        self.assertEqual(barrier.state, BarrierState.IDLE_READY)
        self.assertEqual(client.calls, [])
        self.assertEqual(len(receiver.timeouts), 3)
        self.assertTrue(all(t >= 0.20 for t in receiver.timeouts), receiver.timeouts)
        self.assertEqual(receiver.timeouts[0], 0.25)

    def test_barrier_poll_falls_back_to_rpc_only_after_commit_timeout(self) -> None:
        from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState

        class _StepClock:
            def __init__(self) -> None:
                self.t = 0.0

            def __call__(self) -> float:
                return self.t

        clock = _StepClock()
        barrier = ActionBarrierFSM(
            commit_timeout_s=0.10, settle_timeout_s=0.20, clock=clock
        )
        calls = {"n": 0}

        class _AdvancingEmptyReceiver(_FakeLiveReceiver):
            def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
                self.timeouts.append(timeout)
                calls["n"] += 1
                clock.t += 0.04
                return None

        receiver = _AdvancingEmptyReceiver([], alive=True)
        client = _FakeClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        source._action_barrier = barrier
        self.addCleanup(source.close)
        barrier.begin_dispatch(
            "PlayHand",
            {"phase": "selecting_hand", "hands_left": 4},
            {"state_epoch": 1, "phase_ready": True},
        )
        barrier.mark_dispatched()

        sample = source.fetch()
        # t=0.04 (<0.10), t=0.08 (<0.10), t=0.12 (>=0.10) -> RECOVERING -> RPC.
        self.assertEqual(calls["n"], 3)
        self.assertEqual(barrier.state, BarrierState.RECOVERING)
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(sample.fallback_used)
        self.assertEqual(client.calls, [("gamestate", None)])
        self.assertTrue(all(t >= 0.20 for t in receiver.timeouts), receiver.timeouts)


if __name__ == "__main__":
    unittest.main()
