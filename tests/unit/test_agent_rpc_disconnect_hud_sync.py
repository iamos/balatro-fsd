"""Regression tests for RPC-only disconnect exit and HUD heartbeat disk fallback."""

from __future__ import annotations

import ast
import contextlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.bridge.live_state_source import LiveStateSample
from tests.unit.test_balatrobot_adapter import (
    _base_gamestate,
    _blinds,
    _hand_cards_from_fixture,
)
from tests.unit.test_win11_false_gameover_hud_fix import (
    _REAL_SLEEP,
    _load_cli_module,
    _run_agent_with_cli,
    _StubPolicy,
)
from tests.unit.test_win11_hud_ux_v2 import (
    WALL_NOW,
    _load_hud,
    _poll,
    _set_state,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime in non-venv environments
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
AGENT_PATH = REPO / "scripts" / "run_balatrobot_agent.py"
HAS_LUPA = LuaRuntime is not None


def _guarded_sleep(sleep_log: dict[str, float], deadline_s: float) -> Any:
    started = time.monotonic()

    def _sleep(seconds: float) -> None:
        if time.monotonic() - started > deadline_s:
            raise AssertionError(
                "agent loop did not exit within guard deadline (persistent disconnect)"
            )
        sleep_log["calls"] = sleep_log.get("calls", 0.0) + 1.0
        _REAL_SLEEP(min(max(float(seconds), 0.0), 0.005))

    return _sleep, started


class RpcOnlyDisconnectWatchdogTest(unittest.TestCase):
    def test_rpc_only_persistent_exits_cleanly_releases_lock_and_accurate_log(self) -> None:
        cli = _load_cli_module()

        class _DeadRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                raise cli.BalatroBotTransportError(
                    "Connection refused (WinError 10061)"
                )

            def call(self, *_a: Any, **_k: Any) -> Any:
                return {"ok": True}

        sleep_log: dict[str, float] = {}
        guard_sleep, _started = _guarded_sleep(sleep_log, deadline_s=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            hud_dir = Path(tmp) / "hud"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "BalatroBotRPCClient", _DeadRPC)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(False, True)
                    )
                )
                stack.enter_context(
                    mock.patch.object(mod.time, "sleep", side_effect=guard_sleep)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=0,
                extra_args=[
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "2",
                    "--single-instance-lock",
                    str(lock_path),
                    "--hud-dir",
                    str(hud_dir),
                    "--game-closed-watchdog-s",
                    "0.15",
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("RPC recovery timeout", combined)
            self.assertIn("rpc_ok=False", combined)
            self.assertIn("exporter_ok=True", combined)
            self.assertIn("both_unreachable=False", combined)
            self.assertNotIn("both endpoints unreachable", combined)
            self.assertFalse(lock_path.exists(), "lock must be released on exit")
            final = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final["status"], "DISCONNECTED")
            self.assertGreaterEqual(sleep_log.get("calls", 0.0), 1.0)

    def test_both_unreachable_preserves_watchdog_exit_behavior(self) -> None:
        cli = _load_cli_module()

        class _DeadRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                raise cli.BalatroBotTransportError("Connection refused")

            def call(self, *_a: Any, **_k: Any) -> Any:
                return {"ok": True}

        sleep_log: dict[str, float] = {}
        guard_sleep, _started = _guarded_sleep(sleep_log, deadline_s=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            hud_dir = Path(tmp) / "hud"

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
                    mock.patch.object(mod.time, "sleep", side_effect=guard_sleep)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=0,
                extra_args=[
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "1",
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
            self.assertNotIn("RPC recovery timeout", combined)
            self.assertFalse(lock_path.exists())
            final = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final["status"], "DISCONNECTED")

    def test_brief_rpc_failure_then_recovery_does_not_exit(self) -> None:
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
                    _REAL_SLEEP(0.02)
                    raise cli.BalatroBotTransportError("Connection refused")
                return _base_gamestate(state="SHOP")

            def call(self, *_a: Any, **_k: Any) -> Any:
                return {"ok": True}

        sleep_log: dict[str, float] = {}
        guard_sleep, _started = _guarded_sleep(sleep_log, deadline_s=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            hud_dir = Path(tmp) / "hud"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "BalatroBotRPCClient", _FlakyRPC)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(False, True)
                    )
                )
                stack.enter_context(
                    mock.patch.object(mod.time, "sleep", side_effect=guard_sleep)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=3,
                extra_args=[
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "1",
                    "--single-instance-lock",
                    str(lock_path),
                    "--hud-dir",
                    str(hud_dir),
                    "--game-closed-watchdog-s",
                    "0.5",
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertNotIn("RPC recovery timeout", combined)
            self.assertNotIn("game closed detected", combined)
            self.assertGreaterEqual(gamestate_calls["n"], 3)
            self.assertFalse(lock_path.exists(), "lock must be released on clean exit")


class _SimulatedHudReceiver:
    """Loopback receiver double that fails one TCP send during a blocking RPC."""

    def __init__(self) -> None:
        self.connected = True
        self.fail_next_send = False
        self.failed_once = False
        self.sends: list[tuple[float, dict[str, Any]]] = []
        self._wake = threading.Event()

    @property
    def is_connected(self) -> bool:
        return bool(self.connected)

    @property
    def wake_event(self) -> threading.Event:
        return self._wake

    @property
    def active_client_count(self) -> int:
        return 1 if self.connected else 0

    @property
    def has_clients(self) -> bool:
        return bool(self.connected)

    def send_hud_state(
        self,
        payload: dict[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        del frame_id, board_fingerprint, ui_fingerprint
        if not self.connected:
            return None
        if self.fail_next_send and not self.failed_once:
            self.failed_once = True
            self.connected = False
            raise OSError("simulated TCP send failure during blocking RPC")
        self.sends.append((time.monotonic(), dict(payload)))
        return len(self.sends)

    def send_confirm_ack(self, *_a: Any, **_k: Any) -> int | None:
        return None

    def drain_controls(self) -> list[Any]:
        return []

    def prune_disconnected_clients(self) -> int:
        return 1 if self.connected else 0

    def last_frame_age_s(self) -> float:
        return 0.0

    def close(self) -> None:
        self.connected = False
        self._wake.set()


class _StaticStateSource:
    def __init__(self, sample: LiveStateSample, receiver: Any) -> None:
        self.sample = sample
        self.receiver = receiver
        self._receiver = receiver
        self.state_source = "exporter"
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = False

    def fetch(self) -> LiveStateSample:
        return self.sample

    def close(self) -> None:
        self.receiver.close()


class _PushHudStateOrDiskUnitTest(unittest.TestCase):
    def _load_push_fn(self) -> tuple[Any, dict[str, Any], list[tuple[Any, dict[str, Any]]]]:
        tree = ast.parse(AGENT_PATH.read_text(encoding="utf-8"), filename=str(AGENT_PATH))
        fn_node = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "_push_hud_state_or_disk"
        )
        disk_writes: list[tuple[Any, dict[str, Any]]] = []

        def _write(path: Any, payload: dict[str, Any]) -> None:
            disk_writes.append((path, dict(payload)))

        ns: dict[str, Any] = {
            "Mapping": dict,
            "Any": Any,
            "time": time,
            "_get_duplex_receiver": lambda: None,
            "hud_state_path": "fsd_hud_state.json",
            "write_hud_state": _write,
        }
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(AGENT_PATH), "exec"), ns)
        return ns, ns, disk_writes

    def test_tcp_send_failure_or_drop_falls_back_to_fresh_disk_write(self) -> None:
        ns, _holder, disk_writes = self._load_push_fn()
        push_fn = ns["_push_hud_state_or_disk"]

        class _Rx:
            def __init__(
                self,
                *,
                connected: bool = True,
                result: int | None = 1,
                raises: Exception | None = None,
                drop_after_send: bool = False,
            ) -> None:
                self._connected = connected
                self._result = result
                self._raises = raises
                self._drop_after_send = drop_after_send
                self.sent: list[dict[str, Any]] = []

            @property
            def is_connected(self) -> bool:
                return self._connected

            def send_hud_state(
                self,
                payload: dict[str, Any],
                *,
                frame_id: int = 0,
                board_fingerprint: str = "",
                ui_fingerprint: str = "",
            ) -> int | None:
                del frame_id, board_fingerprint, ui_fingerprint
                if self._raises is not None:
                    raise self._raises
                self.sent.append(dict(payload))
                if self._drop_after_send:
                    self._connected = False
                return self._result

        cases = (
            ("send_returns_none", _Rx(result=None)),
            ("send_raises", _Rx(raises=OSError("broken pipe"))),
            ("drop_during_send", _Rx(drop_after_send=True)),
            ("already_disconnected", _Rx(connected=False)),
        )
        for name, rx in cases:
            with self.subTest(name=name):
                disk_writes.clear()
                ns["_get_duplex_receiver"] = lambda rx=rx: rx
                caller_payload: dict[str, Any] = {
                    "status": "ANIMATING",
                    "step": 7,
                    "frame_id": 7,
                    "board_fingerprint": "bfp",
                    "ui_fingerprint": "ufp",
                }
                before = time.time()
                push_fn(caller_payload)
                after = time.time()
                self.assertNotIn("updated_at", caller_payload)
                self.assertEqual(len(disk_writes), 1, name)
                path, disk_payload = disk_writes[0]
                self.assertEqual(path, "fsd_hud_state.json")
                self.assertEqual(disk_payload["status"], "ANIMATING")
                self.assertIsInstance(disk_payload.get("updated_at"), (int, float))
                self.assertGreaterEqual(float(disk_payload["updated_at"]), before - 0.01)
                self.assertLessEqual(float(disk_payload["updated_at"]), after + 0.01)

        # Healthy TCP send stamps fresh updated_at on wire and avoids disk fallback.
        healthy = _Rx()
        disk_writes.clear()
        ns["_get_duplex_receiver"] = lambda: healthy
        before = time.time()
        push_fn({"status": "ANIMATING", "step": 8})
        after = time.time()
        self.assertEqual(disk_writes, [])
        self.assertEqual(len(healthy.sent), 1)
        wire = healthy.sent[0]
        self.assertIsInstance(wire.get("updated_at"), (int, float))
        self.assertGreaterEqual(float(wire["updated_at"]), before - 0.01)
        self.assertLessEqual(float(wire["updated_at"]), after + 0.01)


class BlockingRpcHudHeartbeatTest(unittest.TestCase):
    def test_long_blocking_rpc_with_tcp_drop_keeps_hud_busy_fresh_on_disk_fallback(
        self,
    ) -> None:
        cli = _load_cli_module()
        receiver = _SimulatedHudReceiver()
        hand_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            blinds=_blinds(small_status="CURRENT"),
        )
        snapshot, mask = StateTranslator().translate(hand_gs)
        sample = LiveStateSample(
            gamestate=hand_gs,
            snapshot=snapshot,
            mask=mask,
            source="balatrobot",
        )
        source = _StaticStateSource(sample, receiver)
        action_window: dict[str, float] = {}

        class _BlockingRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return _base_gamestate(state="SHOP")

            def call(self, method: str, *_a: Any, **_k: Any) -> Any:
                if method == "play":
                    receiver.fail_next_send = True
                    action_window["start_mono"] = time.monotonic()
                    action_window["start_wall"] = time.time()
                    _REAL_SLEEP(0.36)
                    action_window["end_mono"] = time.monotonic()
                    action_window["end_wall"] = time.time()
                return {"ok": True}

        disk_writes: list[tuple[float, dict[str, Any]]] = []
        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "hud"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "HUD_BACKGROUND_HEARTBEAT_S", 0.04)
                )
                stack.enter_context(
                    mock.patch.object(mod, "BalatroBotRPCClient", _BlockingRPC)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod,
                        "LiveStateSource",
                        lambda *_a, **_k: source,
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(True, True)
                    )
                )
                real_write = mod.write_hud_state

                def record_write(path: Any, payload: dict[str, Any]) -> None:
                    disk_writes.append((time.monotonic(), dict(payload)))
                    real_write(path, payload)

                stack.enter_context(
                    mock.patch.object(mod, "write_hud_state", side_effect=record_write)
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=1,
                policy_cls=_StubPolicy,
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--hud-dir",
                    str(hud_dir),
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertTrue(receiver.failed_once, combined)
            self.assertIn("start_mono", action_window, combined)
            start_mono = action_window["start_mono"]
            end_mono = action_window["end_mono"]
            start_wall = action_window["start_wall"]
            end_wall = action_window["end_wall"]
            action_disk = [
                (t_mono, payload)
                for t_mono, payload in disk_writes
                if start_mono - 0.03 <= t_mono <= end_mono + 0.05
                and payload.get("status") == "ANIMATING"
            ]
            self.assertGreaterEqual(
                len(action_disk), 2, [p.get("status") for _t, p in disk_writes]
            )
            stamps = [float(payload["updated_at"]) for _t, payload in action_disk]
            self.assertGreaterEqual(min(stamps), start_wall - 0.25)
            self.assertLessEqual(max(stamps), end_wall + 0.25)
            self.assertGreater(max(stamps) - min(stamps), 0.02)
            # Real agent exit still publishes DISCONNECTED on disk.
            self.assertTrue(disk_writes)
            self.assertEqual(disk_writes[-1][1]["status"], "DISCONNECTED")
            final = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final["status"], "DISCONNECTED")
            self.assertFalse(
                any(
                    t.name == "fsd-hud-heartbeat" and t.is_alive()
                    for t in threading.enumerate()
                )
            )


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class HudDiskFallbackFreshnessTest(unittest.TestCase):
    def test_fresh_busy_disk_state_stays_connected_and_real_10s_disconnect_detected(
        self,
    ) -> None:
        lua = _load_hud()
        _set_state(
            lua,
            {
                "status": "ANIMATING",
                "step": 12,
                "phase": "selecting_hand",
                "updated_at": WALL_NOW,
            },
        )
        _poll(lua, now_s=100.0, wall=WALL_NOW)
        self.assertEqual(
            str(lua.globals().BalatroFSD_HUD.state.status), "ANIMATING"
        )

        # A later heartbeat with a fresh timestamp keeps the HUD connected.
        _set_state(
            lua,
            {
                "status": "ANIMATING",
                "step": 12,
                "phase": "selecting_hand",
                "updated_at": WALL_NOW + 5,
            },
        )
        _poll(lua, now_s=100.1, wall=WALL_NOW + 5)
        self.assertEqual(
            str(lua.globals().BalatroFSD_HUD.state.status), "ANIMATING"
        )

        # No fresh write for > STALE_TIMEOUT_S (10.0s) still trips DISCONNECTED.
        _poll(lua, now_s=100.2, wall=WALL_NOW + 16)
        self.assertEqual(
            str(lua.globals().BalatroFSD_HUD.state.status), "DISCONNECTED"
        )


if __name__ == "__main__":
    unittest.main()
