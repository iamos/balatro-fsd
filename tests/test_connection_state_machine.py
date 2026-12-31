"""CPU-only tests for the live bridge connection-health state machine."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.bridge.connection_state_machine import (
    DEFAULT_GAME_CLOSED_TIMEOUT_S,
    DEFAULT_RPC_DEAD_TIMEOUT_S,
    HUD_STATUS_BY_STATE,
    BridgeHealthMachine,
    BridgeHealthState,
    HealthAction,
    state_for_endpoints,
)
from balatro_fsd.bridge.live_state_source import LiveStateSample
from balatro_fsd.bridge.phase_state_machine import (
    SessionPhase,
    validate_phase_transition,
)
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

REPO = Path(__file__).resolve().parents[1]
AGENT_PATH = REPO / "scripts" / "run_balatrobot_agent.py"

_ALL_COMBOS: tuple[tuple[bool, bool], ...] = (
    (True, True),
    (True, False),
    (False, True),
    (False, False),
)


def _guarded_sleep(deadline_s: float = 3.0) -> Any:
    started = time.monotonic()

    def _sleep(seconds: float) -> None:
        if time.monotonic() - started > deadline_s:
            raise AssertionError("agent loop did not exit within guard deadline")
        _REAL_SLEEP(min(max(float(seconds), 0.0), 0.005))

    return _sleep


class ConnectionStateMachineUnitTest(unittest.TestCase):
    def test_enum_names_and_endpoint_mapping_exact(self) -> None:
        self.assertEqual(
            [member.name for member in BridgeHealthState],
            [
                "CONNECTED",
                "EXPORTER_DEGRADED",
                "RPC_DEAD_GAME_ALIVE",
                "GAME_CLOSED",
            ],
        )
        self.assertEqual(
            [member.name for member in HealthAction],
            ["CONTINUE", "EXIT_RPC_DEAD", "EXIT_GAME_CLOSED"],
        )
        self.assertIs(state_for_endpoints(True, True), BridgeHealthState.CONNECTED)
        self.assertIs(
            state_for_endpoints(True, False),
            BridgeHealthState.EXPORTER_DEGRADED,
        )
        self.assertIs(
            state_for_endpoints(False, True),
            BridgeHealthState.RPC_DEAD_GAME_ALIVE,
        )
        self.assertIs(state_for_endpoints(False, False), BridgeHealthState.GAME_CLOSED)
        self.assertEqual(DEFAULT_RPC_DEAD_TIMEOUT_S, 15.0)
        self.assertEqual(DEFAULT_GAME_CLOSED_TIMEOUT_S, 10.0)
        self.assertEqual(
            HUD_STATUS_BY_STATE[BridgeHealthState.RPC_DEAD_GAME_ALIVE],
            "DISCONNECTED",
        )
        self.assertEqual(
            HUD_STATUS_BY_STATE[BridgeHealthState.GAME_CLOSED], "DISCONNECTED"
        )
        self.assertEqual(
            HUD_STATUS_BY_STATE[BridgeHealthState.EXPORTER_DEGRADED],
            "CONNECTED",
        )

    def test_all_states_times_probe_combinations_transition_matrix(self) -> None:
        for init_rpc, init_exporter in _ALL_COMBOS:
            for next_rpc, next_exporter in _ALL_COMBOS:
                with self.subTest(
                    init=(init_rpc, init_exporter),
                    next=(next_rpc, next_exporter),
                ):
                    machine = BridgeHealthMachine(
                        rpc_dead_timeout_s=15.0,
                        game_closed_timeout_s=10.0,
                        exit_on_disconnect=True,
                    )
                    init_snap = machine.observe(
                        init_rpc, init_exporter, now=100.0
                    )
                    self.assertIs(
                        init_snap.state,
                        state_for_endpoints(init_rpc, init_exporter),
                    )
                    snap = machine.observe(next_rpc, next_exporter, now=101.0)
                    self.assertIs(
                        snap.state,
                        state_for_endpoints(next_rpc, next_exporter),
                    )
                    self.assertEqual(snap.rpc_ok, next_rpc)
                    self.assertEqual(snap.exporter_ok, next_exporter)
                    self.assertEqual(
                        snap.both_unreachable, not next_rpc and not next_exporter
                    )
                    self.assertIs(snap.action, HealthAction.CONTINUE)

    def test_state_timers_recorded_on_entry_and_repeated_obs_idempotent(self) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=True,
        )
        snap = machine.observe(False, True, now=10.0)
        self.assertIs(snap.state, BridgeHealthState.RPC_DEAD_GAME_ALIVE)
        self.assertEqual(machine.rpc_down_since, 10.0)
        self.assertIsNone(machine.both_down_since)
        machine.observe(False, True, now=12.0)
        self.assertEqual(machine.rpc_down_since, 10.0)
        # Entering GAME_CLOSED records both_down_since and clears rpc timer.
        snap = machine.observe(False, False, now=14.0)
        self.assertIs(snap.state, BridgeHealthState.GAME_CLOSED)
        self.assertEqual(machine.both_down_since, 14.0)
        self.assertIsNone(machine.rpc_down_since)
        machine.observe(False, False, now=15.0)
        self.assertEqual(machine.both_down_since, 14.0)

    def test_rpc_dead_timeout_boundaries_and_exit_on_disconnect_gate(self) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=True,
        )
        self.assertIs(
            machine.update(False, True, now=100.0), HealthAction.CONTINUE
        )
        self.assertIs(
            machine.update(False, True, now=114.999), HealthAction.CONTINUE
        )
        self.assertIs(
            machine.update(False, True, now=115.0), HealthAction.EXIT_RPC_DEAD
        )
        # Repeated evaluation at/after threshold stays idempotently EXIT_RPC_DEAD.
        self.assertIs(
            machine.update(False, True, now=116.0), HealthAction.EXIT_RPC_DEAD
        )

        no_exit = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=False,
        )
        self.assertIs(
            no_exit.update(False, True, now=0.0), HealthAction.CONTINUE
        )
        self.assertIs(
            no_exit.update(False, True, now=999.0), HealthAction.CONTINUE
        )
        self.assertIs(no_exit.action(now=999.0), HealthAction.CONTINUE)

    def test_rpc_recovery_resets_rpc_and_both_timers(self) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=True,
        )
        machine.update(False, True, now=0.0)
        self.assertIs(machine.update(False, True, now=10.0), HealthAction.CONTINUE)
        snap = machine.observe(True, True, now=11.0)
        self.assertIs(snap.state, BridgeHealthState.CONNECTED)
        self.assertIsNone(machine.rpc_down_since)
        self.assertIsNone(machine.both_down_since)
        # A new RPC-only episode restarts the timer from 20.0, not 0.0.
        machine.observe(False, True, now=20.0)
        self.assertEqual(machine.rpc_down_since, 20.0)
        self.assertIs(
            machine.update(False, True, now=34.9), HealthAction.CONTINUE
        )
        self.assertIs(
            machine.update(False, True, now=35.0), HealthAction.EXIT_RPC_DEAD
        )

        # Recovery from GAME_CLOSED also clears both timers.
        machine.observe(False, False, now=40.0)
        self.assertEqual(machine.both_down_since, 40.0)
        snap = machine.observe(True, False, now=41.0)
        self.assertIs(snap.state, BridgeHealthState.EXPORTER_DEGRADED)
        self.assertIsNone(machine.rpc_down_since)
        self.assertIsNone(machine.both_down_since)

    def test_exporter_degraded_never_exits_and_continues_rpc_fallback(self) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=5.0,
            game_closed_timeout_s=3.0,
            exit_on_disconnect=True,
        )
        snap = machine.observe(True, False, now=0.0)
        self.assertIs(snap.state, BridgeHealthState.EXPORTER_DEGRADED)
        self.assertIs(snap.action, HealthAction.CONTINUE)
        self.assertIsNone(machine.rpc_down_since)
        self.assertIsNone(machine.both_down_since)
        for ts in (1.0, 100.0, 10_000.0):
            snap = machine.observe(True, False, now=ts)
            self.assertIs(snap.action, HealthAction.CONTINUE)
            self.assertIs(snap.state, BridgeHealthState.EXPORTER_DEGRADED)
        self.assertIn("exporter degraded", machine.diagnostic_message())
        self.assertNotIn("both endpoints unreachable", machine.diagnostic_message())
        self.assertNotIn("(both endpoints unreachable)", machine.diagnostic_message())
        self.assertNotEqual(machine.hud_status, "DISCONNECTED")

    def test_game_closed_timeout_boundaries_both_down_and_configurable(self) -> None:
        for exit_on_disconnect in (False, True):
            with self.subTest(exit_on_disconnect=exit_on_disconnect):
                machine = BridgeHealthMachine(
                    rpc_dead_timeout_s=15.0,
                    game_closed_timeout_s=3.0,
                    exit_on_disconnect=exit_on_disconnect,
                )
                self.assertIs(
                    machine.update(False, False, now=50.0), HealthAction.CONTINUE
                )
                self.assertIs(
                    machine.update(False, False, now=52.999), HealthAction.CONTINUE
                )
                self.assertIs(
                    machine.update(False, False, now=53.0),
                    HealthAction.EXIT_GAME_CLOSED,
                )
                self.assertIs(
                    machine.update(False, False, now=54.0),
                    HealthAction.EXIT_GAME_CLOSED,
                )
                self.assertTrue(machine.closed)

        default_machine = BridgeHealthMachine(exit_on_disconnect=True)
        self.assertEqual(default_machine.game_closed_timeout_s, 10.0)
        self.assertEqual(default_machine.rpc_dead_timeout_s, 15.0)
        default_machine.update(False, False, now=0.0)
        self.assertIs(
            default_machine.update(False, False, now=9.999), HealthAction.CONTINUE
        )
        self.assertIs(
            default_machine.update(False, False, now=10.0),
            HealthAction.EXIT_GAME_CLOSED,
        )

    def test_diagnostic_and_hud_statuses_are_exact_and_rpc_dead_not_both_down(
        self,
    ) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=True,
        )
        machine.observe(False, True, now=0.0)
        rpc_msg = machine.diagnostic_message()
        self.assertEqual(machine.hud_status, "DISCONNECTED")
        self.assertIn("RPC unreachable", rpc_msg)
        self.assertIn("rpc_ok=False", rpc_msg)
        self.assertIn("exporter_ok=True", rpc_msg)
        self.assertIn("both_unreachable=False", rpc_msg)
        self.assertNotIn("both endpoints unreachable", rpc_msg)
        self.assertNotIn("both_unreachable=True", rpc_msg)

        machine.observe(False, False, now=1.0)
        game_msg = machine.diagnostic_message()
        self.assertEqual(machine.hud_status, "DISCONNECTED")
        self.assertIn("game closed", game_msg)
        self.assertIn("both endpoints unreachable", game_msg)
        self.assertNotEqual(rpc_msg, game_msg)

        machine.observe(True, True, now=2.0)
        self.assertEqual(machine.hud_status, "CONNECTED")
        self.assertIn("bridge connected", machine.diagnostic_message())
        self.assertNotEqual(machine.diagnostic_message(), rpc_msg)

    def test_probe_cache_clock_injection_and_probe_exception(self) -> None:
        now = [0.0]
        probe_result = [(False, True)]
        calls = {"n": 0}

        def probe() -> tuple[bool, bool]:
            calls["n"] += 1
            return probe_result[0]

        machine = BridgeHealthMachine(
            probe_fn=probe,
            clock_fn=lambda: now[0],
            rpc_dead_timeout_s=5.0,
            game_closed_timeout_s=4.0,
            exit_on_disconnect=True,
            probe_interval_s=1.0,
        )
        first = machine.probe(force=True)
        self.assertTrue(first.checked)
        self.assertIs(first.state, BridgeHealthState.RPC_DEAD_GAME_ALIVE)
        self.assertEqual(machine.rpc_down_since, 0.0)
        self.assertEqual(calls["n"], 1)

        now[0] = 0.5
        cached = machine.probe()
        self.assertFalse(cached.checked)
        self.assertIs(cached.state, BridgeHealthState.RPC_DEAD_GAME_ALIVE)
        self.assertEqual(calls["n"], 1)

        now[0] = 1.0
        fresh = machine.probe()
        self.assertTrue(fresh.checked)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(machine.rpc_down_since, 0.0)

        now[0] = 4.999
        self.assertIs(machine.action(), HealthAction.CONTINUE)
        now[0] = 5.0
        self.assertIs(machine.action(), HealthAction.EXIT_RPC_DEAD)

        # Cached probe still evaluates timeout at current clock (no infinite wait).
        cached_clock = [0.0]
        cached_machine = BridgeHealthMachine(
            probe_fn=lambda: (False, True),
            clock_fn=lambda: cached_clock[0],
            rpc_dead_timeout_s=5.0,
            exit_on_disconnect=True,
            probe_interval_s=10.0,
        )
        self.assertTrue(cached_machine.probe().checked)
        cached_clock[0] = 5.2
        after = cached_machine.probe()
        self.assertFalse(after.checked)
        self.assertIs(after.action, HealthAction.EXIT_RPC_DEAD)

        def broken_probe() -> tuple[bool, bool]:
            raise RuntimeError("probe failure")

        broken = BridgeHealthMachine(
            probe_fn=broken_probe,
            clock_fn=lambda: now[0],
            rpc_dead_timeout_s=1.0,
            game_closed_timeout_s=1.0,
            exit_on_disconnect=True,
        )
        snap = broken.probe(force=True, now=10.0)
        self.assertIs(snap.state, BridgeHealthState.GAME_CLOSED)
        self.assertEqual(broken.both_down_since, 10.0)

    def test_diagnostic_message_respects_exit_on_disconnect_flag(self) -> None:
        no_exit = BridgeHealthMachine(
            rpc_dead_timeout_s=5.0,
            exit_on_disconnect=False,
        )
        no_exit.observe(False, True, now=0.0)
        message = no_exit.diagnostic_message()
        self.assertIn("exit_on_disconnect disabled", message)
        self.assertNotIn("waiting up to", message)
        self.assertIn("rpc_ok=False", message)
        self.assertIn("exporter_ok=True", message)
        self.assertIn("both_unreachable=False", message)
        self.assertNotIn("both endpoints unreachable", message)

        with_exit = BridgeHealthMachine(
            rpc_dead_timeout_s=5.0,
            exit_on_disconnect=True,
        )
        with_exit.observe(False, True, now=0.0)
        timed_message = with_exit.diagnostic_message()
        self.assertIn("waiting up to 5.0s", timed_message)
        self.assertIn("clean exit", timed_message)

    def test_non_finite_now_rejected_without_poisoning_timers(self) -> None:
        machine = BridgeHealthMachine(
            rpc_dead_timeout_s=15.0,
            game_closed_timeout_s=10.0,
            exit_on_disconnect=True,
            clock_fn=lambda: 0.0,
        )
        machine.observe(False, True, now=10.0)
        self.assertEqual(machine.rpc_down_since, 10.0)
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                machine.observe(False, True, now=bad)
            with self.assertRaises(ValueError):
                machine.update(False, True, now=bad)
            with self.assertRaises(ValueError):
                machine.action(now=bad)
            with self.assertRaises(ValueError):
                machine.snapshot(now=bad)
        self.assertEqual(machine.rpc_down_since, 10.0)
        self.assertTrue(math.isfinite(machine.rpc_down_since))
        self.assertIs(
            machine.update(False, True, now=25.0), HealthAction.EXIT_RPC_DEAD
        )

        # GAME_CLOSED with an infinite timestamp must be rejected, then still
        # exit once a real finite deadline is observed.
        machine.observe(False, False, now=50.0)
        self.assertEqual(machine.both_down_since, 50.0)
        with self.assertRaises(ValueError):
            machine.update(False, False, now=math.inf)
        self.assertEqual(machine.both_down_since, 50.0)
        self.assertIs(
            machine.update(False, False, now=60.0),
            HealthAction.EXIT_GAME_CLOSED,
        )

        # A broken clock returning NaN/Inf falls back to the last finite time
        # instead of poisoning timers or creating an absorbing state.
        broken_clock = BridgeHealthMachine(
            rpc_dead_timeout_s=5.0,
            game_closed_timeout_s=4.0,
            exit_on_disconnect=True,
            clock_fn=lambda: math.nan,
        )
        broken_clock.observe(False, False, now=20.0)
        self.assertEqual(broken_clock.both_down_since, 20.0)
        self.assertIs(broken_clock.action(), HealthAction.CONTINUE)
        broken_clock.update(False, False, now=24.0)
        self.assertIs(broken_clock.action(), HealthAction.EXIT_GAME_CLOSED)

    def test_invalid_thresholds_rejected(self) -> None:
        for kwargs in (
            {"rpc_dead_timeout_s": -1.0},
            {"game_closed_timeout_s": float("nan")},
            {"rpc_dead_timeout_s": float("inf")},
            {"probe_interval_s": -0.1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                BridgeHealthMachine(**kwargs)

    def test_legacy_game_closed_watchdog_wrapper_uses_machine(self) -> None:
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
        self.assertTrue(wd.closed)

        # RPC-only down is never game-closed.
        wd_rpc = cli.GameClosedWatchdog(
            probe_fn=lambda: (False, True),
            clock_fn=lambda: 500.0,
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        self.assertFalse(wd_rpc.is_closed(force=True))

    def test_cli_help_describes_time_bounded_disconnect_semantics(self) -> None:
        cli = _load_cli_module()
        help_text = cli.build_parser().format_help()
        self.assertIn("--rpc-dead-timeout-s", help_text)
        self.assertIn("--game-closed-watchdog-s", help_text)
        self.assertIn("Deprecated compatibility flag", help_text)
        self.assertIn("time-bounded", help_text)
        self.assertIn("bounded health-state", help_text)
        self.assertIn("health-state", help_text)
        self.assertNotIn(
            "Exit cleanly (code 0) after --disconnect-threshold consecutive RPC failures.",
            help_text,
        )
        parser = cli.build_parser()
        default_args = parser.parse_args(["--checkpoint", "dummy.pt"])
        self.assertEqual(default_args.disconnect_threshold, 5)
        self.assertIsNone(default_args.rpc_dead_timeout_s)
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            cli.run_agent(
                ["--checkpoint", "dummy.pt", "--disconnect-threshold", "0"]
            )

    def test_legacy_watchdog_explicit_now_and_closed_latch(self) -> None:
        cli = _load_cli_module()
        wd = cli.GameClosedWatchdog(
            probe_fn=lambda: (False, False),
            clock_fn=lambda: 0.0,
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        self.assertFalse(wd.closed)
        self.assertTrue(wd.is_closed(now=100.0, force=True))
        self.assertTrue(wd.closed)
        # Once latched, legacy closed stays true even when explicit now retreats.
        self.assertTrue(wd.is_closed(now=1.0, force=True))
        self.assertTrue(wd.closed)

        wd2 = cli.GameClosedWatchdog(
            probe_fn=lambda: (False, False),
            clock_fn=lambda: 0.0,
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        checked, rpc_ok, exporter_ok, both = wd2.probe(now=100.0, force=True)
        self.assertTrue(checked)
        self.assertFalse(rpc_ok)
        self.assertFalse(exporter_ok)
        self.assertTrue(both)
        self.assertTrue(wd2.closed)

        # Just before threshold with explicit now does not latch.
        wd3 = cli.GameClosedWatchdog(
            probe_fn=lambda: (False, False),
            clock_fn=lambda: 0.0,
            threshold_s=10.0,
            probe_interval_s=0.0,
        )
        self.assertFalse(wd3.is_closed(now=9.999, force=True))
        self.assertFalse(wd3.closed)
        self.assertTrue(wd3.is_closed(now=10.0, force=True))
        self.assertTrue(wd3.closed)


class AgentConnectionMachineIntegrationTest(unittest.TestCase):
    def test_agent_rpc_dead_timeout_exits_cleanly_and_releases_lock(self) -> None:
        cli = _load_cli_module()

        class _DeadRPC:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                raise cli.BalatroBotTransportError("Connection refused")

            def call(self, *_args: Any, **_kwargs: Any) -> Any:
                return {"ok": True}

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
                    mock.patch.object(mod.time, "sleep", side_effect=_guarded_sleep())
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=0,
                extra_args=[
                    "--exit-on-disconnect",
                    "--rpc-dead-timeout-s",
                    "0.12",
                    "--disconnect-threshold",
                    "99",
                    "--single-instance-lock",
                    str(lock_path),
                    "--hud-dir",
                    str(hud_dir),
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("RPC recovery timeout", combined)
            self.assertIn("rpc_ok=False", combined)
            self.assertIn("exporter_ok=True", combined)
            self.assertIn("both_unreachable=False", combined)
            self.assertNotIn("both endpoints unreachable", combined)
            self.assertNotIn("game closed detected", combined)
            self.assertFalse(lock_path.exists(), "lock must be released on exit")
            final = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final["status"], "DISCONNECTED")

    def test_agent_rpc_recovery_resets_timer_and_does_not_exit(self) -> None:
        cli = _load_cli_module()
        calls = {"n": 0}

        class _FlakyRPC:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                calls["n"] += 1
                if calls["n"] <= 2:
                    _REAL_SLEEP(0.01)
                    raise cli.BalatroBotTransportError("Connection refused")
                return _base_gamestate(state="SHOP")

            def call(self, *_args: Any, **_kwargs: Any) -> Any:
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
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
                    mock.patch.object(mod.time, "sleep", side_effect=_guarded_sleep())
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=3,
                extra_args=[
                    "--exit-on-disconnect",
                    "--rpc-dead-timeout-s",
                    "0.5",
                    "--single-instance-lock",
                    str(Path(tmp) / "fsd_agent.lock"),
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertNotIn("RPC recovery timeout", combined)
            self.assertNotIn("game closed detected", combined)
            self.assertGreaterEqual(calls["n"], 3)

    def test_agent_exporter_degraded_continues_rpc_fallback_without_exit(self) -> None:
        cli = _load_cli_module()
        calls = {"n": 0}

        class _RpcFallback:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                calls["n"] += 1
                return _base_gamestate(state="SHOP")

            def call(self, *_args: Any, **_kwargs: Any) -> Any:
                return {"ok": True}

        writes: list[str] = []

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod, "BalatroBotRPCClient", _RpcFallback)
            )
            stack.enter_context(
                mock.patch.object(
                    mod, "_probe_game_reachability", return_value=(True, False)
                )
            )
            real_write = mod.write_hud_state

            def record(path: Any, payload: dict[str, Any]) -> None:
                writes.append(str(payload.get("status")))
                real_write(path, payload)

            stack.enter_context(
                mock.patch.object(mod, "write_hud_state", side_effect=record)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=3,
                policy_cls=_StubPolicy,
                extra_args=[
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                    "--exit-on-disconnect",
                    "--rpc-dead-timeout-s",
                    "0.01",
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertGreaterEqual(calls["n"], 3, combined)
            self.assertNotIn("RPC recovery timeout", combined)
            self.assertNotIn("game closed detected", combined)
            self.assertNotIn("(both endpoints unreachable)", combined)
            self.assertTrue(writes)
            self.assertEqual(writes[-1], "DISCONNECTED")
            self.assertTrue(all(status != "DISCONNECTED" for status in writes[:-1]))

    def test_action_transport_recovery_clears_rpc_failure_latch_for_probe(
        self,
    ) -> None:
        cli = _load_cli_module()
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
            source="exporter",
        )
        shop_gs = _base_gamestate(state="SHOP")

        class _ExporterStaticSource:
            state_source = "exporter"
            exporter_host = "127.0.0.1"
            exporter_port = 47830
            receiver_port = 47830
            fallback_to_balatrobot = False

            def fetch(self) -> LiveStateSample:
                return sample

            def close(self) -> None:
                pass

        source = _ExporterStaticSource()
        state = {"play_calls": 0, "recovery_calls": 0}

        class _FakeRPC:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                state["recovery_calls"] += 1
                if state["play_calls"] <= 1:
                    # First transport failure recovery stays unchanged -> fails.
                    return copy.deepcopy(hand_gs)
                # Second transport failure recovery advances phase -> recovered.
                return copy.deepcopy(shop_gs)

            def call(self, method: str, *_args: Any, **_kwargs: Any) -> Any:
                if method == "play":
                    state["play_calls"] += 1
                    if state["play_calls"] <= 2:
                        raise cli.BalatroBotTransportError("connection reset")
                return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod, "BalatroBotRPCClient", _FakeRPC)
            )
            stack.enter_context(
                mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
            )
            stack.enter_context(
                mock.patch.object(
                    mod, "_probe_game_reachability", return_value=(True, True)
                )
            )
            stack.enter_context(
                mock.patch.object(mod, "GAME_CLOSED_PROBE_INTERVAL_S", 0.0)
            )
            stack.enter_context(
                mock.patch.object(
                    mod, "ACTION_TRANSPORT_RECOVERY_INTERVAL_S", 0.0
                )
            )
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=3,
                policy_cls=_StubPolicy,
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--exit-on-disconnect",
                    "--rpc-dead-timeout-s",
                    "30.0",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
            )
        self.assertEqual(code, 0, combined)
        self.assertEqual(state["play_calls"], 3, combined)
        self.assertNotIn("RPC recovery timeout", combined)
        # Only the initial RPC failure may log RPC_DEAD; if the action-transport
        # recovery left the latch set, the next watchdog probe would log it again.
        self.assertEqual(
            combined.count("RPC unreachable while game exporter alive"),
            1,
            combined,
        )
        self.assertNotIn("both endpoints unreachable", combined)

    def test_agent_game_closed_exits_after_configured_timeout(self) -> None:
        cli = _load_cli_module()

        class _DeadRPC:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                raise cli.BalatroBotTransportError("Connection refused")

            def call(self, *_args: Any, **_kwargs: Any) -> Any:
                return {"ok": True}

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
                    mock.patch.object(mod.time, "sleep", side_effect=_guarded_sleep())
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=0,
                extra_args=[
                    "--game-closed-watchdog-s",
                    "0.12",
                    "--single-instance-lock",
                    str(lock_path),
                    "--hud-dir",
                    str(hud_dir),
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


class RestartTwoStepPhaseTest(unittest.TestCase):
    def test_sm1_two_step_rule_forbids_direct_game_over_to_blind_select(self) -> None:
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.GAME_OVER, SessionPhase.MENU
            )
        )
        self.assertTrue(
            validate_phase_transition(
                SessionPhase.MENU, SessionPhase.BLIND_SELECT
            )
        )
        self.assertFalse(
            validate_phase_transition(
                SessionPhase.GAME_OVER, SessionPhase.BLIND_SELECT
            )
        )

    def test_restart_run_game_over_requires_settled_menu_before_start(self) -> None:
        cli = _load_cli_module()

        class _FakeClient:
            def __init__(self, states: list[str]) -> None:
                self.states = states
                self.idx = 0
                self.calls: list[str] = []
                self.start_params: dict[str, Any] | None = None

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                state = self.states[min(self.idx, len(self.states) - 1)]
                self.idx += 1
                return {"state": state}

            def start(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                self.start_params = dict(kwargs)
                return {"ok": True}

        client = _FakeClient(["GAME_OVER", "MENU", "MENU"])
        transition = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            client,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=transition,
            from_phase="GAME_OVER",
        )
        self.assertTrue(ok)
        self.assertEqual(client.start_params, {"deck": "RED", "stake": "WHITE", "seed": None})
        self.assertEqual(client.calls[:4], ["menu", "gamestate", "gamestate", "gamestate"])
        self.assertEqual(client.calls[4], "start")
        self.assertFalse(transition.transition_in_progress)

        # A direct GAME_OVER -> BLIND_SELECT observation is treated as an
        # already-running manual run and never calls start().
        direct = _FakeClient(["GAME_OVER", "BLIND_SELECT"])
        transition2 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok2 = cli._restart_run(
            direct,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=1,
            menu_cooldown_s=0.0,
            transition_state=transition2,
            from_phase="GAME_OVER",
        )
        self.assertFalse(ok2)
        self.assertIsNone(direct.start_params)
        self.assertEqual(transition2.last_cancel_reason, "manual_run_detected")

        # Non-active forbidden GAME_OVER transition is rejected explicitly by
        # the SM-1 edge table (not merely by active-run detection).
        splash = _FakeClient(["GAME_OVER", "SPLASH"])
        transition3 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok3 = cli._restart_run(
            splash,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=1,
            menu_cooldown_s=0.0,
            transition_state=transition3,
            from_phase="GAME_OVER",
        )
        self.assertFalse(ok3)
        self.assertIsNone(splash.start_params)
        self.assertEqual(
            transition3.last_cancel_reason,
            "invalid_phase_transition:game_over->splash",
        )

    def test_restart_from_game_over_bounded_when_menu_never_arrives(self) -> None:
        cli = _load_cli_module()

        class _StuckGameOverClient:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                return {"state": "GAME_OVER"}

            def start(self, **_kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                return {"ok": True}

        client = _StuckGameOverClient()
        transition = cli.TransitionState(post_start_cooldown_s=0.0)
        started = time.monotonic()
        with self.assertRaises(cli.BalatroBotTransportError):
            cli._restart_run(
                client,
                deck="RED",
                stake="WHITE",
                menu_timeout_s=0.05,
                menu_poll_s=0.0,
                menu_stable_polls=1,
                menu_cooldown_s=0.0,
                transition_state=transition,
                from_phase="GAME_OVER",
            )
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.04)
        self.assertLess(elapsed, 1.0)
        self.assertNotIn("start", client.calls)
        self.assertFalse(transition.transition_in_progress)

    def test_auto_restart_timeline_game_over_menu_polls_then_blind_select(self) -> None:
        cli = _load_cli_module()
        state = {
            "phase": "blind_select",
            "menu_calls": 0,
            "start_calls": 0,
            "gamestate_calls": 0,
        }
        timeline: list[tuple[str, str]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                state["menu_calls"] += 1
                state["phase"] = "menu"
                timeline.append(("menu", "menu"))
                return {"ok": True}
            if method == "start":
                state["start_calls"] += 1
                state["phase"] = "blind_select"
                timeline.append(("start", "blind_select"))
                return {"ok": True}
            if method == "gamestate":
                state["gamestate_calls"] += 1
                phase = state["phase"]
                if phase == "blind_select":
                    if state["start_calls"] == 0 and state["menu_calls"] == 0:
                        # Initial in-run state establishes identity for restart.
                        gs = _base_gamestate(
                            state="SHOP",
                            blinds=_blinds(small_status="CURRENT"),
                        )
                        timeline.append(("gamestate", "SHOP"))
                        state["phase"] = "game_over"
                        return gs
                    if state["menu_calls"] == 0:
                        timeline.append(("gamestate", "GAME_OVER"))
                        state["phase"] = "game_over"
                        return _base_gamestate(
                            state="GAME_OVER",
                            blinds=_blinds(small_status="CURRENT"),
                        )
                    timeline.append(("gamestate", "BLIND_SELECT"))
                    return _base_gamestate(
                        state="BLIND_SELECT",
                        blinds=_blinds(small_status="SELECT"),
                    )
                if phase == "game_over":
                    timeline.append(("gamestate", "GAME_OVER"))
                    return _base_gamestate(
                        state="GAME_OVER",
                        blinds=_blinds(small_status="CURRENT"),
                    )
                state["phase"] = "menu"
                timeline.append(("gamestate", "MENU"))
                return {"state": "MENU"}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda *_a: None)
            )

        code, combined, _ = _run_agent_with_cli(
            cli,
            handler=handler,
            patch_cli=patch_cli,
            max_steps=8,
            policy_cls=_StubPolicy,
            extra_args=[
                "--auto-restart",
                "--restart-delay-s",
                "0",
                "--restart-retry-base-s",
                "0.001",
                "--restart-retry-max-s",
                "0.002",
                "--menu-wait-s",
                "0.2",
                "--menu-poll-s",
                "0",
                "--menu-stable-polls",
                "2",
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
        self.assertEqual(state["menu_calls"], 1, combined)
        self.assertEqual(state["start_calls"], 1, combined)
        menu_idx = next(i for i, e in enumerate(timeline) if e[0] == "menu")
        start_idx = next(i for i, e in enumerate(timeline) if e[0] == "start")
        self.assertLess(menu_idx, start_idx)
        menu_polls = [
            e for e in timeline[menu_idx + 1 : start_idx] if e[0] == "gamestate"
        ]
        self.assertGreaterEqual(len(menu_polls), 2, timeline)
        self.assertEqual(menu_polls[-2:], [("gamestate", "MENU"), ("gamestate", "MENU")])
        self.assertIn(("start", "blind_select"), timeline)


if __name__ == "__main__":
    unittest.main()
