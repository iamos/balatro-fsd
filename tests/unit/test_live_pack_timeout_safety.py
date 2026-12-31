"""CPU-only regression tests for live pack timeout and backend safety.

Covers:
1. P0: a timed-out mutating ``pack`` RPC is never blindly resent; the agent
   reconciles with read-only gamestate probes and enters a bounded safe
   re-evaluation loop when the public state is unchanged.
2. P1: metadata-less ``fsd_meta=None`` mode (default ``--state-source
   balatrobot``) has no pause/overlay field in the real BalatroBot gamestate
   contract, so it fails open there and relies on bounded action RPC waits /
   fail-closed timeout handling.
3. P1: Lua action dispatcher exceptions are caught in the live loop and
   recover/fallback instead of terminating the agent abnormally.
4. P1: real ``TcpActionDispatcher`` retries share one total deadline and a
   mutating ``pack`` request is never retried on any ambiguous failure.
5. P1: metadata-less restart ``menu()``/``start()`` calls use a bounded timeout
   via real ``TcpActionDispatcher`` + stalled TCP server.
"""

from __future__ import annotations

import contextlib
import copy
import io
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_dispatcher import (
    ActionProtocolError,
    ActionRefusalError,
    ActionTransportError,
    TcpActionDispatcher,
    build_action_result_envelope,
    encode_action_envelope,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_action_dispatcher import _LoopbackMockServer
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _blinds,
    _hand_cards_from_fixture,
    _pack_case,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_cli_module() -> Any:
    import run_balatrobot_agent as cli  # type: ignore[import-not-found]

    return cli


def _selecting_hand_gamestate() -> dict[str, Any]:
    return _base_gamestate(
        state="SELECTING_HAND",
        hand=_hand_cards_from_fixture(),
        blinds=_blinds(small_status="CURRENT"),
    )


class _BasePolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}
        self.calls: list[Any] = []


class LiveSafetyTestBase(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        extra_args: list[str],
        *,
        max_steps: int = 0,
        timeout_s: str = "2.0",
        policy_cls: Any = None,
        patch_cli: Any = None,
        backend: Any = None,
    ) -> tuple[int, str, str]:
        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")

        class _StubPolicy(_BasePolicy):
            def decide(
                self, _snap: Any, _mask: Any, **_kw: Any
            ) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["NextRound"],
                    proposals=[],
                    p_win=0.5,
                )

        fake_policy_module.TokenTransformerPolicy = policy_cls or _StubPolicy  # type: ignore[attr-defined]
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
            mock.patch.object(
                cli, "compute_physics_probe_py", return_value=(None, None)
            )
        )
        if backend is not None:
            stack.enter_context(
                mock.patch.object(cli, "create_action_backend", return_value=backend)
            )
        if patch_cli is not None:
            patch_cli(stack, cli)
        try:
            code = cli.run_agent(
                [
                    "--checkpoint",
                    "dummy.pt",
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    "auto",
                    "--delay-ms",
                    "0",
                    "--timeout-s",
                    timeout_s,
                    "--max-steps",
                    str(max_steps),
                ]
                + extra_args
            )
        finally:
            stack.close()
        return code, stdout.getvalue(), stderr.getvalue()


class PackTimeoutNoRetryTest(LiveSafetyTestBase):
    def test_pack_timeout_never_resends_mutating_pack_rpc(self) -> None:
        cli = _load_cli_module()
        pack_gs = _pack_case()[0]
        observed = {"pack_calls": 0, "gamestate_calls": 0, "timeouts": []}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                observed["gamestate_calls"] += 1
                return copy.deepcopy(pack_gs)
            return {"ok": True}

        class _PickPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, _mask: Any, **_kw: Any
            ) -> ActionDecision:
                self.calls.append(snapshot.get("phase"))
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PickPackCard", 0, None],
                    proposals=[],
                    p_win=0.5,
                )

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod.time, "sleep", side_effect=lambda _s: None)
            )
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed["pack_calls"] += 1
                    observed["timeouts"].append(kwargs.get("timeout"))
                    raise mod.BalatroBotTransportError(
                        "timeout calling balatrobot method 'pack'"
                    )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_agent(
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=0,
                timeout_s="30.0",
                policy_cls=_PickPolicy,
                patch_cli=patch_cli,
            )
        combined = out + err
        self.assertEqual(code, 1, combined)
        self.assertEqual(observed["pack_calls"], 1)
        self.assertGreaterEqual(observed["gamestate_calls"], 3)
        self.assertIn("refusing to resend mutating pack RPC", combined)
        self.assertIn("read-only", combined)
        self.assertNotIn("bounded retry", combined)
        self.assertNotIn("Traceback", combined)
        self.assertEqual(len(observed["timeouts"]), 1)
        self.assertLessEqual(
            observed["timeouts"][0], cli.NO_META_ACTION_RPC_TIMEOUT_S
        )

    def test_pack_timeout_recovers_on_read_only_progress(self) -> None:
        pack_gs = _pack_case()[0]
        blind_gs = _base_gamestate(
            state="BLIND_SELECT", blinds=_blinds(small_status="SELECT")
        )
        observed = {"pack_calls": 0, "gamestate_calls": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                observed["gamestate_calls"] += 1
                if observed["gamestate_calls"] == 1:
                    return copy.deepcopy(pack_gs)
                return copy.deepcopy(blind_gs)
            return {"ok": True}

        class _PickPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, _mask: Any, **_kw: Any
            ) -> ActionDecision:
                action = (
                    ["PickPackCard", 0, None]
                    if snapshot.get("phase") == "pack_opening"
                    else ["SelectBlind"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "pack":
                    observed["pack_calls"] += 1
                    raise mod.BalatroBotTransportError(
                        "timeout calling balatrobot method 'pack'"
                    )
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_agent(
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=2,
                timeout_s="30.0",
                policy_cls=_PickPolicy,
                patch_cli=patch_cli,
            )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(observed["pack_calls"], 1)
        self.assertIn("auto-recovered on pack timeout grace", combined)
        self.assertNotIn("Traceback", combined)


class NoMetaSafetyTest(LiveSafetyTestBase):
    def test_no_meta_fail_open_overlay_and_bounded_timeout_helpers(self) -> None:
        cli = _load_cli_module()

        class _Client:
            timeout = 30.0

        # Real BalatroBot v1.5.2 gamestate has no pause/overlay contract field;
        # metadata-less views fail open and rely on bounded RPC timeout.
        real_gs = _selecting_hand_gamestate()
        self.assertNotIn("paused", real_gs)
        self.assertNotIn("overlay_open", real_gs)
        self.assertIsNone(cli._overlay_hold_reason(None, "selecting_hand", None))
        bounded = cli._bounded_action_call_timeout_s(
            _Client(),
            "play",
            {},
            default_timeout_s=30.0,
            fsd_meta=None,
        )
        self.assertIsNotNone(bounded)
        self.assertLessEqual(bounded, cli.NO_META_ACTION_RPC_TIMEOUT_S)
        self.assertGreater(bounded, 0.0)
        self.assertIsNone(
            cli._bounded_action_call_timeout_s(
                _Client(),
                "play",
                {},
                default_timeout_s=30.0,
                fsd_meta={"phase_ready": True},
            )
        )

    def test_no_meta_real_gamestate_bounds_rpc_timeout(self) -> None:
        cli = _load_cli_module()
        hand_gs = _selecting_hand_gamestate()
        observed = {"play_timeouts": []}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(hand_gs)
            return {"ok": True}

        class _PlayPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, mask: Any, **_kw: Any
            ) -> ActionDecision:
                action = (
                    ["PlayHand", [0, 1]]
                    if snapshot.get("phase") == "selecting_hand"
                    and mask.get("can_play_hand")
                    else ["NextRound"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
            real_call = mod.BalatroBotRPCClient.call

            def wrapped(
                client_self: Any,
                method: str,
                params: Any = None,
                **kwargs: Any,
            ) -> Any:
                if method == "play":
                    observed["play_timeouts"].append(kwargs.get("timeout"))
                return real_call(client_self, method, params, **kwargs)

            stack.enter_context(
                mock.patch.object(mod.BalatroBotRPCClient, "call", wrapped)
            )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_agent(
                handler,
                ["--hud-dir", str(Path(tmp) / "hud")],
                max_steps=1,
                timeout_s="30.0",
                policy_cls=_PlayPolicy,
                patch_cli=patch_cli,
            )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(len(observed["play_timeouts"]), 1)
        timeout = observed["play_timeouts"][0]
        self.assertIsNotNone(timeout)
        self.assertGreater(timeout, 0.0)
        self.assertLessEqual(timeout, cli.NO_META_ACTION_RPC_TIMEOUT_S)
        self.assertNotIn("Traceback", combined)


class RealTcpDispatcherDeadlineTest(LiveSafetyTestBase):
    def test_real_tcp_dispatcher_single_deadline_across_retries(self) -> None:
        received: list[dict[str, Any]] = []

        def handler(env: dict[str, Any], _conn: Any, _cid: int) -> None:
            received.append(env)

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(
                port=srv.port,
                timeout_s=0.25,
                max_retries=2,
                reconnect_backoff_s=0.05,
            ) as disp:
                t0 = time.monotonic()
                with self.assertRaises(ActionTransportError):
                    disp.play([0, 1])
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.55, elapsed)
                self.assertEqual(disp.stats["commands_sent"], 1)
                self.assertEqual(disp.stats["retries"], 0)
                self.assertEqual(
                    [env["action"] for env in received], ["play"]
                )

    def test_real_tcp_dispatcher_never_retries_timed_out_pack(self) -> None:
        received: list[dict[str, Any]] = []

        def handler(env: dict[str, Any], _conn: Any, _cid: int) -> None:
            received.append(env)

        with _LoopbackMockServer(handler) as srv:
            with TcpActionDispatcher(
                port=srv.port,
                timeout_s=0.25,
                max_retries=2,
                reconnect_backoff_s=0.05,
            ) as disp:
                t0 = time.monotonic()
                with self.assertRaises(ActionTransportError) as ctx:
                    disp.pack(skip=True)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.55, elapsed)
                self.assertTrue(
                    getattr(ctx.exception, "unsafe_to_retry", False)
                )
                self.assertEqual(disp.stats["commands_sent"], 1)
                self.assertEqual(disp.stats["retries"], 0)
                self.assertEqual(
                    [env["action"] for env in received], ["pack"]
                )

    def test_agent_real_tcp_dispatcher_pack_timeout_single_rpc(self) -> None:
        pack_gs = _pack_case()[0]
        received_actions: list[str] = []

        def tcp_handler(
            env: dict[str, Any], conn: Any, _cid: int
        ) -> None:
            action = str(env.get("action") or "")
            received_actions.append(action)
            if action in ("health", "gamestate"):
                result = (
                    {"status": "ok"}
                    if action == "health"
                    else copy.deepcopy(pack_gs)
                )
                resp = build_action_result_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=action,
                    result=result,
                )
                conn.sendall(encode_action_envelope(resp))
            # Mutating pack: intentionally unresponsive (timeout).

        class _PickPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, _mask: Any, **_kw: Any
            ) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PickPackCard", 0, None],
                    proposals=[],
                    p_win=0.5,
                )

        with _LoopbackMockServer(tcp_handler) as tcp_srv:
            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(
                        mod, "NO_META_ACTION_RPC_TIMEOUT_S", 0.25
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "PACK_TIMEOUT_RETRY_WAIT_S", 0.01
                    )
                )

            with tempfile.TemporaryDirectory() as tmp:
                code, out, err = self._run_agent(
                    lambda _m, _p: {"status": "ok"},
                    [
                        "--action-backend",
                        "lua",
                        "--action-dispatcher-host",
                        "127.0.0.1",
                        "--action-dispatcher-port",
                        str(tcp_srv.port),
                        "--hud-dir",
                        str(Path(tmp) / "hud"),
                    ],
                    max_steps=2,
                    timeout_s="30.0",
                    policy_cls=_PickPolicy,
                    patch_cli=patch_cli,
                )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(received_actions.count("pack"), 1)
        self.assertIn("refusing to resend mutating pack RPC", combined)
        self.assertNotIn("Traceback", combined)

    def test_agent_real_tcp_pack_eof_exit_on_disconnect_single_rpc(self) -> None:
        pack_gs = _pack_case()[0]
        received_actions: list[str] = []

        def tcp_handler(
            env: dict[str, Any], conn: Any, _cid: int
        ) -> None:
            action = str(env.get("action") or "")
            received_actions.append(action)
            if action in ("health", "gamestate"):
                result = (
                    {"status": "ok"}
                    if action == "health"
                    else copy.deepcopy(pack_gs)
                )
                resp = build_action_result_envelope(
                    seq=env["seq"],
                    idempotency_key=env["idempotency_key"],
                    action=action,
                    result=result,
                )
                conn.sendall(encode_action_envelope(resp))
            elif action == "pack":
                # Connection closed without any response (EOF ambiguity).
                try:
                    conn.close()
                except OSError:
                    pass

        class _PickPolicy(_BasePolicy):
            def decide(
                self, _snapshot: Any, _mask: Any, **_kw: Any
            ) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PickPackCard", 0, None],
                    proposals=[],
                    p_win=0.5,
                )

        with _LoopbackMockServer(tcp_handler) as tcp_srv:
            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(
                        mod, "NO_META_ACTION_RPC_TIMEOUT_S", 0.25
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "PACK_TIMEOUT_RETRY_WAIT_S", 0.01
                    )
                )

            with tempfile.TemporaryDirectory() as tmp:
                code, out, err = self._run_agent(
                    lambda _m, _p: {"status": "ok"},
                    [
                        "--action-backend",
                        "lua",
                        "--action-dispatcher-host",
                        "127.0.0.1",
                        "--action-dispatcher-port",
                        str(tcp_srv.port),
                        "--exit-on-disconnect",
                        "--hud-dir",
                        str(Path(tmp) / "hud"),
                    ],
                    max_steps=2,
                    timeout_s="30.0",
                    policy_cls=_PickPolicy,
                    patch_cli=patch_cli,
                )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertEqual(received_actions.count("pack"), 1)
        self.assertIn("refusing to resend mutating pack RPC", combined)
        self.assertNotIn("Traceback", combined)


class RestartBoundedTimeoutTest(LiveSafetyTestBase):
    def test_real_tcp_restart_menu_and_start_timeouts_bounded(self) -> None:
        cli = _load_cli_module()
        stall_action = {"value": "menu"}
        received: list[str] = []

        def handler(env: dict[str, Any], conn: Any, _cid: int) -> None:
            action = str(env.get("action") or "")
            received.append(action)
            if action == stall_action["value"]:
                return
            if action == "gamestate":
                result: dict[str, Any] = {"state": "MENU"}
            elif action == "health":
                result = {"status": "ok"}
            else:
                result = {"ok": True}
            resp = build_action_result_envelope(
                seq=env["seq"],
                idempotency_key=env["idempotency_key"],
                action=action,
                result=result,
            )
            conn.sendall(encode_action_envelope(resp))

        for action_name in ("menu", "start"):
            with self.subTest(stall_action=action_name):
                stall_action["value"] = action_name
                received.clear()
                with _LoopbackMockServer(handler) as srv:
                    with mock.patch.object(
                        cli, "NO_META_ACTION_RPC_TIMEOUT_S", 0.25
                    ):
                        with TcpActionDispatcher(
                            port=srv.port,
                            timeout_s=30.0,
                            max_retries=2,
                            reconnect_backoff_s=0.05,
                        ) as disp:
                            state = cli.TransitionState(
                                post_start_cooldown_s=0.0
                            )
                            t0 = time.monotonic()
                            with self.assertRaises(ActionTransportError):
                                cli._restart_run(
                                    disp,
                                    deck="RED",
                                    stake="WHITE",
                                    menu_timeout_s=1.0,
                                    menu_poll_s=0.0,
                                    menu_stable_polls=1,
                                    menu_cooldown_s=0.0,
                                    transition_state=state,
                                )
                            elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 0.8, elapsed)
                self.assertEqual(received.count(action_name), 1)
                self.assertFalse(state.transition_in_progress)


class _FakeLuaBackend:
    def __init__(self, gamestate: dict[str, Any], *, fail_method: str, exc: Any) -> None:
        self.timeout = 30.0
        self._gamestate = gamestate
        self._fail_method = fail_method
        self._exc = exc
        self._failed = False
        self.calls: list[str] = []
        self.closed = False

    def health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def check_health(self) -> None:
        return None

    def gamestate(self) -> dict[str, Any]:
        return copy.deepcopy(self._gamestate)

    def menu(self) -> dict[str, Any]:
        return {"ok": True}

    def start(self, deck: str, stake: str, seed: str | None = None) -> dict[str, Any]:
        return {"ok": True}

    def call(
        self,
        method: str,
        params: Any = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        _ = (params, timeout)
        self.calls.append(method)
        if method == self._fail_method and not self._failed:
            self._failed = True
            raise self._exc
        if method == self._fail_method and isinstance(self._exc, ActionProtocolError):
            raise self._exc
        return {"status": "ok"}

    def close(self) -> None:
        self.closed = True


class LuaBackendExceptionSafetyTest(LiveSafetyTestBase):
    def test_action_refusal_recovers_without_crashing_agent(self) -> None:
        backend = _FakeLuaBackend(
            _selecting_hand_gamestate(),
            fail_method="play",
            exc=ActionRefusalError("lua dispatcher refused play", code="refused"),
        )

        class _PlayPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, mask: Any, **_kw: Any
            ) -> ActionDecision:
                action = (
                    ["PlayHand", [0, 1]]
                    if snapshot.get("phase") == "selecting_hand"
                    and mask.get("can_play_hand")
                    else ["NextRound"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_agent(
                lambda method, _params: {"status": "ok"},
                [
                    "--action-backend",
                    "lua",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
                max_steps=3,
                timeout_s="30.0",
                policy_cls=_PlayPolicy,
                backend=backend,
            )
        combined = out + err
        self.assertEqual(code, 0, combined)
        self.assertIn("action refused (non-fatal)", combined)
        self.assertNotIn("Traceback", combined)
        self.assertEqual(backend.calls[0], "play")
        self.assertGreaterEqual(len(backend.calls), 2)
        self.assertTrue(backend.closed)

    def test_action_protocol_error_exits_safely_without_traceback(self) -> None:
        backend = _FakeLuaBackend(
            _selecting_hand_gamestate(),
            fail_method="play",
            exc=ActionProtocolError("malformed lua dispatcher envelope"),
        )

        class _PlayPolicy(_BasePolicy):
            def decide(
                self, snapshot: Any, mask: Any, **_kw: Any
            ) -> ActionDecision:
                action = (
                    ["PlayHand", [0, 1]]
                    if snapshot.get("phase") == "selecting_hand"
                    and mask.get("can_play_hand")
                    else ["NextRound"]
                )
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[],
                    p_win=0.5,
                )

        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = self._run_agent(
                lambda method, _params: {"status": "ok"},
                [
                    "--action-backend",
                    "lua",
                    "--hud-dir",
                    str(Path(tmp) / "hud"),
                ],
                max_steps=1,
                timeout_s="30.0",
                policy_cls=_PlayPolicy,
                backend=backend,
            )
        combined = out + err
        self.assertEqual(code, 1, combined)
        self.assertIn("action transport failed", combined)
        self.assertNotIn("Traceback", combined)
        self.assertEqual(backend.calls, ["play"])
        self.assertTrue(backend.closed)


if __name__ == "__main__":
    unittest.main()
