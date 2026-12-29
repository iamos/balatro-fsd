"""Phase-5 tests: repeat-last-run live restarts, HUD controls, and launcher defaults."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import (
    BalatroBotRPCClient,
    is_active_run_raw_state,
    normalize_deck_for_start,
    normalize_stake_for_start,
    run_identity_from_snapshot,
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


def _active_gamestate(*, deck: str = "b_blue", stake: int | str = 3) -> dict[str, Any]:
    from tests.unit.test_balatrobot_adapter import _base_gamestate, _blinds

    return _base_gamestate(
        state="BLIND_SELECT",
        blinds=_blinds(small_status="SELECT"),
        deck=deck,
        stake=stake,
    )


def _terminal_gamestate(*, won: bool = False) -> dict[str, Any]:
    from tests.unit.test_balatrobot_adapter import _base_gamestate, _blinds

    gs = _base_gamestate(
        state="GAME_OVER",
        blinds=_blinds(small_status="CURRENT"),
        deck="b_red",
        stake=1,
    )
    gs["won"] = won
    return gs


class RunIdentityNormalizationTest(unittest.TestCase):
    def test_deck_normalization_accepts_names_keys_and_deck_suffix(self) -> None:
        self.assertEqual(normalize_deck_for_start("RED"), "RED")
        self.assertEqual(normalize_deck_for_start("red"), "RED")
        self.assertEqual(normalize_deck_for_start("b_red"), "RED")
        self.assertEqual(normalize_deck_for_start(" B_Blue "), "BLUE")
        self.assertEqual(normalize_deck_for_start("Red Deck"), "RED")
        self.assertEqual(normalize_deck_for_start("plasma deck"), "PLASMA")
        for bad in (None, "", "   ", "unknown", "b_unknown", 3, True, ["RED"]):
            self.assertIsNone(normalize_deck_for_start(bad), repr(bad))

    def test_stake_normalization_accepts_levels_names_and_rejects_invalid(self) -> None:
        self.assertEqual(normalize_stake_for_start(1), "WHITE")
        self.assertEqual(normalize_stake_for_start(8), "GOLD")
        self.assertEqual(normalize_stake_for_start(6), "PURPLE")
        self.assertEqual(normalize_stake_for_start(3.0), "GREEN")
        self.assertEqual(normalize_stake_for_start("6"), "PURPLE")
        self.assertEqual(normalize_stake_for_start(" purple "), "PURPLE")
        for bad in (
            None,
            True,
            False,
            0,
            9,
            1.5,
            float("nan"),
            float("inf"),
            "",
            "0",
            "9",
            "bogus",
            3.5,
        ):
            self.assertIsNone(normalize_stake_for_start(bad), repr(bad))

    def test_snapshot_identity_and_active_state_detection(self) -> None:
        self.assertEqual(
            run_identity_from_snapshot({"back": "b_blue", "stake": 3}),
            ("BLUE", "GREEN"),
        )
        self.assertEqual(
            run_identity_from_snapshot({"back": "b_green", "stake": "GOLD"}),
            ("GREEN", "GOLD"),
        )
        self.assertEqual(
            run_identity_from_snapshot({"deck": "b_yellow", "stake": 4}),
            ("YELLOW", "BLACK"),
        )
        self.assertEqual(
            run_identity_from_snapshot({"back": "bogus", "stake": 1}),
            (None, "WHITE"),
        )
        self.assertEqual(run_identity_from_snapshot(None), (None, None))
        for raw in (
            "BLIND_SELECT",
            "SELECTING_HAND",
            "ROUND_EVAL",
            "SHOP",
            "SMODS_BOOSTER_OPENED",
            "blind_select",
        ):
            self.assertTrue(is_active_run_raw_state(raw), raw)
        for raw in ("MENU", "GAME_OVER", "GAME_WON", "UNKNOWN", ""):
            self.assertFalse(is_active_run_raw_state(raw), raw)

    def test_client_start_rpc_normalizes_schema_and_rejects_invalid(self) -> None:
        client = BalatroBotRPCClient(timeout=2.0)
        with mock.patch.object(client, "call", return_value={"ok": True}) as call:
            self.assertEqual(client.start("b_blue", 6), {"ok": True})
            call.assert_called_once_with(
                "start", {"deck": "BLUE", "stake": "PURPLE"}
            )
        with mock.patch.object(client, "call", return_value={"ok": True}) as call:
            client.start(deck="Red Deck", stake="gold")
            call.assert_called_once_with(
                "start", {"deck": "RED", "stake": "GOLD"}
            )
        with mock.patch.object(client, "call", return_value={"ok": True}) as call:
            with self.assertRaises(ValueError):
                client.start("bogus", "WHITE")
            with self.assertRaises(ValueError):
                client.start("RED", "9")
            self.assertEqual(call.call_count, 0)


class RepeatLastRunRestartUnitTest(unittest.TestCase):
    def test_restart_run_accepts_snapshot_identity_and_abort_checks(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self, states: list[str]):
                self.states = states
                self.idx = 0
                self.calls: list[str] = []
                self.start_params: dict[str, Any] | None = None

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
                self.start_params = dict(kwargs)
                return {"ok": True}

        client = FakeClient(["GAME_OVER", "MENU", "MENU"])
        state = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            client,
            deck="b_blue",
            stake=3,
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=state,
        )
        self.assertTrue(ok)
        assert client.start_params is not None
        self.assertEqual(client.start_params["deck"], "BLUE")
        self.assertEqual(client.start_params["stake"], "GREEN")
        self.assertFalse(state.transition_in_progress)

        # Abort check (e.g. F8 pause) blocks before menu/start and releases state.
        client2 = FakeClient(["GAME_OVER", "MENU"])
        state2 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok2 = cli._restart_run(
            client2,
            deck="b_blue",
            stake=3,
            menu_stable_polls=1,
            menu_cooldown_s=0.0,
            transition_state=state2,
            abort_check=lambda: "paused",
        )
        self.assertFalse(ok2)
        self.assertEqual(client2.calls, [])
        self.assertEqual(state2.last_cancel_reason, "paused")
        self.assertFalse(state2.transition_in_progress)

        # Manual new run appearing during MENU wait cancels before start().
        client3 = FakeClient(["MENU", "BLIND_SELECT", "MENU"])
        state3 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok3 = cli._restart_run(
            client3,
            deck="BLUE",
            stake="GREEN",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=state3,
        )
        self.assertFalse(ok3)
        self.assertEqual(client3.start_params, None)
        self.assertEqual(state3.last_cancel_reason, "manual_run_detected")
        self.assertFalse(state3.transition_in_progress)


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch/numpy required for run_agent tests")
class RepeatLastRunAgentTest(unittest.TestCase):
    def _fake_policy_cls(self):
        from balatro_fsd.schema import ActionDecision, OperationMode

        class FakePolicy:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}

            def decide(self, snapshot: dict[str, Any], mask: dict[str, Any], **_kw: Any):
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

        return FakePolicy

    def _run_agent(
        self,
        handler: Any,
        *,
        extra_args: list[str],
        max_steps: int = 4,
    ) -> tuple[int, str, str]:
        from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        stdout = StringIO()
        stderr = StringIO()
        with (
            mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                self._fake_policy_cls(),
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = _load_cli_module().run_agent(
                [
                    "--checkpoint",
                    str(Path(tempfile.gettempdir()) / "unused_repeat_fake.pt"),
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
                    "--restart-delay-s",
                    "0",
                    "--menu-wait-s",
                    "1.0",
                    "--menu-poll-s",
                    "0",
                    "--menu-stable-polls",
                    "1",
                    "--menu-cooldown-s",
                    "0",
                    "--post-start-cooldown-s",
                    "0",
                ]
                + extra_args
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def _jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_repeat_last_run_learns_restarts_and_updates_manual_run_memory(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate(won=False)
        active_green_purple = _active_gamestate(deck="b_green", stake=6)
        main_states = [
            active_blue_green,
            terminal,
            active_green_purple,
            active_green_purple,
            active_green_purple,
        ]
        idx = {"i": 0}
        menu_active = {"flag": False}
        start_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_active["flag"] = True
                return {"ok": True}
            if method == "gamestate":
                if menu_active["flag"]:
                    menu_active["flag"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                return copy.deepcopy(main_states[i])
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            if method.startswith("select"):
                return {"ok": True}
            if method == "call":
                return {"ok": True}
            raise _MockRPCError(-32002, f"unsupported {method}", "INVALID_STATE")

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            jsonl_path = Path(tmp) / "repeat.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--deck",
                    "RED",
                    "--stake",
                    "WHITE",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=4,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            # CLI deck/stake (RED/WHITE) must never be used; observed run repeated.
            self.assertEqual(start_calls, [{"deck": "BLUE", "stake": "GREEN"}])
            hud_state = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertTrue(hud_state["repeat_last_run"])
            self.assertEqual(hud_state["last_deck"], "GREEN")
            self.assertEqual(hud_state["last_stake"], "PURPLE")
            records = self._jsonl(jsonl_path)
            terminal_records = [r for r in records if r.get("terminal")]
            self.assertEqual(len(terminal_records), 1)
            self.assertEqual(terminal_records[0]["outcome"], "loss")
            self.assertEqual(terminal_records[0]["last_deck"], "BLUE")
            self.assertEqual(terminal_records[0]["last_stake"], "GREEN")
            self.assertIn("last run identity updated: deck=BLUE stake=GREEN", out)

    def test_menu_startup_without_seen_run_stays_idle_no_start_and_heartbeats(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        observed_statuses: list[str] = []
        observed_updated: list[float] = []
        lock_seen: list[bool] = []
        calls = {"gamestate": 0}
        started_at = time.monotonic()
        temp_box: dict[str, Path] = {}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                state_path = temp_box.get("state_path")
                lock_path = temp_box.get("lock_path")
                if state_path is not None and state_path.exists():
                    try:
                        st = json.loads(state_path.read_text(encoding="utf-8"))
                        observed_statuses.append(str(st.get("status")))
                        observed_updated.append(float(st.get("updated_at") or 0.0))
                    except Exception:
                        pass
                if lock_path is not None:
                    lock_seen.append(lock_path.exists())
                # Heartbeats are intentionally ~1Hz; observe for >1s before exit.
                if (
                    calls["gamestate"] >= 5
                    and (time.monotonic() - started_at) >= 2.0
                ):
                    raise _MockRPCError(-32000, "gone", "INTERNAL_ERROR")
                return {"state": "MENU"}
            if method in ("menu", "start"):
                raise AssertionError(f"arbitrary {method} RPC sent during MENU wait")
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            lock_path = Path(tmp) / "fsd_agent.lock"
            jsonl_path = Path(tmp) / "wait.jsonl"
            temp_box["state_path"] = hud_dir / "fsd_hud_state.json"
            temp_box["lock_path"] = lock_path
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "1",
                    "--game-closed-watchdog-s",
                    "0.0",
                    "--hud-dir",
                    str(hud_dir),
                    "--single-instance-lock",
                    str(lock_path),
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=0,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertIn("game closed detected", out)
            self.assertNotIn("RPC recovery timeout", out)
            self.assertFalse(lock_path.exists(), "lock must be released on clean exit")
            self.assertTrue(any(observed_statuses), observed_statuses)
            self.assertNotIn("DISCONNECTED", observed_statuses)
            self.assertIn("IDLE", observed_statuses)
            self.assertTrue(all(lock_seen), lock_seen)
            self.assertGreaterEqual(len(set(observed_updated)), 2)
            records = self._jsonl(jsonl_path)
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("waiting_for_last_run_identity", waits)
            hud_state = json.loads(
                temp_box["state_path"].read_text(encoding="utf-8")
            )
            self.assertIsNone(hud_state["last_deck"])
            self.assertIsNone(hud_state["last_stake"])

    def test_terminal_without_seen_run_waits_and_never_starts(self) -> None:
        terminal = _terminal_gamestate()
        counts = {"menu": 0, "start": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(terminal)
            if method in ("menu", "start"):
                counts[method] += 1
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "no_identity.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=2,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertEqual(counts, {"menu": 0, "start": 0})
            records = self._jsonl(jsonl_path)
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("waiting_for_last_run_identity", waits)
            terminal_records = [r for r in records if r.get("terminal")]
            self.assertEqual(len(terminal_records), 1)
            self.assertIsNone(terminal_records[0]["last_deck"])
            self.assertIsNone(terminal_records[0]["last_stake"])

    def test_f8_pause_keeps_heartbeat_paused_and_resumes_safe_restart(self) -> None:
        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        main_states = [active_blue_green, terminal, terminal, terminal]
        idx = {"i": 0}
        menu_active = {"flag": False}
        start_calls: list[dict[str, Any]] = []
        pause_written = {"flag": False}
        ctrl_box: dict[str, Path] = {}
        state_box: dict[str, Path] = {}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                if menu_active["flag"]:
                    menu_active["flag"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                gs = copy.deepcopy(main_states[i])
                if gs.get("state") == "GAME_OVER" and not pause_written["flag"]:
                    pause_written["flag"] = True
                    # Simulate F8 exactly as terminal is reached.
                    ctrl_box["path"].write_text(
                        json.dumps(
                            {"paused": True, "auto_restart": True, "seq": 1}
                        ),
                        encoding="utf-8",
                    )
                return gs
            if method == "menu":
                menu_active["flag"] = True
                return {"ok": True}
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            ctrl_box["path"] = hud_dir / "fsd_hud_control.json"
            state_box["path"] = hud_dir / "fsd_hud_state.json"
            paused_seen = threading.Event()
            unpause_at = {"t": 0.0}
            observed_paused: list[tuple[str, float]] = []

            def _resume_later() -> None:
                deadline = time.monotonic() + 5.0
                last_updates: set[float] = set()
                while time.monotonic() < deadline:
                    try:
                        st = json.loads(
                            state_box["path"].read_text(encoding="utf-8")
                        )
                        if st.get("status") == "PAUSED":
                            observed_paused.append(
                                (str(st.get("status")), float(st.get("updated_at")))
                            )
                            last_updates.add(float(st.get("updated_at")))
                            if len(last_updates) >= 2:
                                paused_seen.set()
                                unpause_at["t"] = time.monotonic()
                                ctrl_box["path"].write_text(
                                    json.dumps(
                                        {
                                            "paused": False,
                                            "auto_restart": True,
                                            "seq": 2,
                                        }
                                    ),
                                    encoding="utf-8",
                                )
                                return
                    except Exception:
                        pass
                    time.sleep(0.05)

            t = threading.Thread(target=_resume_later, daemon=True)
            t.start()
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--hud-dir",
                    str(hud_dir),
                ],
                max_steps=3,
            )
            t.join(timeout=2.0)
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertTrue(paused_seen.is_set(), observed_paused)
            self.assertTrue(observed_paused)
            self.assertTrue(all(s == "PAUSED" for s, _ in observed_paused))
            self.assertGreaterEqual(len({u for _, u in observed_paused}), 2)
            # No start while paused; safe restart only after resume.
            self.assertEqual(start_calls, [{"deck": "BLUE", "stake": "GREEN"}])
            self.assertGreater(unpause_at["t"], 0.0)

    def test_f9_auto_off_shows_auto_off_heartbeat_and_reenables_restart(self) -> None:
        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        main_states = [active_blue_green, terminal, terminal, terminal]
        idx = {"i": 0}
        menu_active = {"flag": False}
        start_calls: list[dict[str, Any]] = []
        auto_off_written = {"flag": False}
        ctrl_box: dict[str, Path] = {}
        state_box: dict[str, Path] = {}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                if menu_active["flag"]:
                    menu_active["flag"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                gs = copy.deepcopy(main_states[i])
                if gs.get("state") == "GAME_OVER" and not auto_off_written["flag"]:
                    auto_off_written["flag"] = True
                    # Simulate F9 Auto OFF exactly as terminal is reached.
                    ctrl_box["path"].write_text(
                        json.dumps(
                            {"paused": False, "auto_restart": False, "seq": 10}
                        ),
                        encoding="utf-8",
                    )
                return gs
            if method == "menu":
                menu_active["flag"] = True
                return {"ok": True}
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            ctrl_box["path"] = hud_dir / "fsd_hud_control.json"
            state_box["path"] = hud_dir / "fsd_hud_state.json"
            auto_off_seen = threading.Event()
            observed_auto_off: list[tuple[str, float]] = []

            def _reenable_later() -> None:
                deadline = time.monotonic() + 5.0
                last_updates: set[float] = set()
                while time.monotonic() < deadline:
                    try:
                        st = json.loads(
                            state_box["path"].read_text(encoding="utf-8")
                        )
                        status = str(st.get("status"))
                        if status in ("AUTO:OFF", "AUTO_OFF"):
                            observed_auto_off.append(
                                (status, float(st.get("updated_at")))
                            )
                            last_updates.add(float(st.get("updated_at")))
                            if len(last_updates) >= 2:
                                auto_off_seen.set()
                                ctrl_box["path"].write_text(
                                    json.dumps(
                                        {
                                            "paused": False,
                                            "auto_restart": True,
                                            "seq": 11,
                                        }
                                    ),
                                    encoding="utf-8",
                                )
                                return
                    except Exception:
                        pass
                    time.sleep(0.05)

            t = threading.Thread(target=_reenable_later, daemon=True)
            t.start()
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--hud-dir",
                    str(hud_dir),
                ],
                max_steps=10,
            )
            t.join(timeout=2.0)
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertTrue(auto_off_seen.is_set(), observed_auto_off)
            self.assertTrue(all(s != "DISCONNECTED" for s, _ in observed_auto_off))
            self.assertGreaterEqual(
                len({u for _, u in observed_auto_off}), 2
            )
            self.assertEqual(start_calls, [{"deck": "BLUE", "stake": "GREEN"}])

    def test_manual_new_run_during_menu_wait_cancels_scheduled_restart(self) -> None:
        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        active_manual = _active_gamestate(deck="b_yellow", stake=4)
        main_states = [
            active_blue_green,
            terminal,
            active_manual,
            active_manual,
            active_manual,
            active_manual,
        ]
        idx = {"i": 0}
        menu_polls = {"n": 0}
        menu_called = {"flag": False}
        start_calls: list[dict[str, Any]] = []
        menu_calls = {"n": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_calls["n"] += 1
                menu_called["flag"] = True
                return {"ok": True}
            if method == "gamestate":
                if menu_called["flag"]:
                    menu_polls["n"] += 1
                    if menu_polls["n"] == 1:
                        # One stable MENU poll is insufficient (requires 2);
                        # manual new run appears during the wait.
                        return {"state": "MENU"}
                    return copy.deepcopy(active_manual)
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                return copy.deepcopy(main_states[i])
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            jsonl_path = Path(tmp) / "manual_cancel.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--menu-stable-polls",
                    "2",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=4,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertEqual(menu_calls["n"], 1)
            self.assertEqual(start_calls, [])
            records = self._jsonl(jsonl_path)
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("auto_restart_cancelled_manual_run", waits)
            hud_state = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(hud_state["last_deck"], "YELLOW")
            self.assertEqual(hud_state["last_stake"], "BLACK")
            self.assertIn("cancelling scheduled auto-restart", out)

    def test_manual_new_run_during_restart_delay_cancels_before_menu_and_start(self) -> None:
        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        active_manual = _active_gamestate(deck="b_yellow", stake=4)
        main_states = [
            active_blue_green,
            terminal,
            active_manual,
            active_manual,
            active_manual,
            active_manual,
        ]
        idx = {"i": 0}
        menu_calls = {"n": 0}
        start_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_calls["n"] += 1
                return {"ok": True}
            if method == "gamestate":
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                return copy.deepcopy(main_states[i])
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            jsonl_path = Path(tmp) / "delay_cancel.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--restart-delay-s",
                    "0.05",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=3,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertEqual(menu_calls["n"], 0)
            self.assertEqual(start_calls, [])
            records = self._jsonl(jsonl_path)
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("auto_restart_cancelled_manual_run", waits)
            hud_state = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(hud_state["last_deck"], "YELLOW")
            self.assertEqual(hud_state["last_stake"], "BLACK")

    def test_start_failure_bounded_backoff_telemetry_and_recovery(self) -> None:
        from tests.unit.test_balatrobot_adapter import _MockRPCError

        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        main_states = [active_blue_green, terminal]
        idx = {"i": 0}
        menu_active = {"flag": False}
        start_times: list[float] = []
        start_params: list[dict[str, Any]] = []
        start_failures = {"remaining": 2}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                menu_active["flag"] = True
                return {"ok": True}
            if method == "gamestate":
                if menu_active["flag"]:
                    menu_active["flag"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                return copy.deepcopy(main_states[i])
            if method == "start":
                start_times.append(time.monotonic())
                start_params.append(dict(params))
                if start_failures["remaining"] > 0:
                    start_failures["remaining"] -= 1
                    raise _MockRPCError(-32000, "start failed", "INTERNAL_ERROR")
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "backoff.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--restart-retry-base-s",
                    "0.05",
                    "--restart-retry-max-s",
                    "0.1",
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=4,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertEqual(len(start_params), 3)
            self.assertTrue(
                all(p == {"deck": "BLUE", "stake": "GREEN"} for p in start_params)
            )
            self.assertEqual(len(start_times), 3)
            self.assertGreaterEqual(start_times[1] - start_times[0], 0.04)
            self.assertGreaterEqual(start_times[2] - start_times[1], 0.08)
            records = self._jsonl(jsonl_path)
            failed = [r for r in records if r.get("wait") == "restart_failed"]
            self.assertEqual(len(failed), 2)
            self.assertEqual(failed[0]["restart_failure_count"], 1)
            self.assertEqual(failed[0]["backoff_s"], 0.05)
            self.assertEqual(failed[1]["restart_failure_count"], 2)
            self.assertEqual(failed[1]["backoff_s"], 0.1)
            for rec in failed:
                self.assertIn("BalatroBotRPCError", rec["error"])
                self.assertEqual(rec["last_deck"], "BLUE")
                self.assertEqual(rec["last_stake"], "GREEN")
                self.assertTrue(rec["repeat_last_run"])
                self.assertFalse(rec["transition_in_progress"])
                self.assertFalse(rec["post_start_cooldown"])

    def test_stale_terminal_after_successful_restart_does_not_double_start(self) -> None:
        active_blue_green = _active_gamestate(deck="b_blue", stake=3)
        terminal = _terminal_gamestate()
        main_states = [active_blue_green, terminal, terminal, terminal]
        idx = {"i": 0}
        menu_active = {"flag": False}
        start_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                if menu_active["flag"]:
                    menu_active["flag"] = False
                    return {"state": "MENU"}
                i = min(idx["i"], len(main_states) - 1)
                idx["i"] += 1
                return copy.deepcopy(main_states[i])
            if method == "menu":
                menu_active["flag"] = True
                return {"ok": True}
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "stale.jsonl"
            code, out, err = self._run_agent(
                handler,
                extra_args=[
                    "--auto-restart",
                    "--repeat-last-run",
                    "--log-jsonl",
                    str(jsonl_path),
                ],
                max_steps=4,
            )
            self.assertEqual(code, 0, f"out={out}\nerr={err}")
            self.assertEqual(start_calls, [{"deck": "BLUE", "stake": "GREEN"}])
            records = self._jsonl(jsonl_path)
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("waiting_active_run", waits)


class Phase5LauncherDefaultsTest(unittest.TestCase):
    def test_ps1_launchers_default_single_run_and_preserve_opt_out(self) -> None:
        from tests.unit.test_win11_live_autolaunch import (
            _assert_ps_delimiters_balanced,
            _extract_ps_function,
        )

        start_path = REPO / "scripts" / "win11" / "start_balatrobot_agent.ps1"
        start_text = start_path.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(start_text)
        self.assertIn("[switch]$NoAutoRestart", start_text)
        self.assertIn("[switch]$NoRepeatLastRun", start_text)
        # Default is single-run; auto-restart only with explicit -AutoRestart.
        self.assertIn("$AutoRestartEnabled = $false", start_text)
        self.assertIn(
            'if ($PSBoundParameters.ContainsKey("AutoRestart") -and $AutoRestart)', start_text
        )
        self.assertIn("if ($NoAutoRestart)", start_text)
        self.assertNotIn("$AutoRestartEnabled = -not $NoAutoRestart", start_text)
        self.assertIn(
            "$RepeatLastRunEnabled = (-not $NoRepeatLastRun) -and $AutoRestartEnabled",
            start_text,
        )
        self.assertIn('$AgentArgs += "--auto-restart"', start_text)
        self.assertIn('$AgentArgs += "--repeat-last-run"', start_text)
        self.assertIn("[switch]$AutoRestart", start_text)

        sync_path = REPO / "scripts" / "win11" / "sync_and_launch_live.ps1"
        sync_text = sync_path.read_text(encoding="utf-8")
        _assert_ps_delimiters_balanced(sync_text)
        self.assertIn("[switch]$NoAutoRestart", sync_text)
        self.assertIn("[switch]$NoRepeatLastRun", sync_text)
        fn = _extract_ps_function(sync_text, "Build-AgentArguments")
        self.assertIn("$script:NoAutoRestart", fn)
        self.assertIn("$script:NoRepeatLastRun", fn)
        self.assertIn('$agentArgs += "--auto-restart"', fn)
        self.assertIn('$agentArgs += "--repeat-last-run"', fn)

        setup_text = (REPO / "scripts" / "win11" / "setup_zero_shell.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('args.append("--repeat-last-run")', setup_text)
        lua_text = (
            REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        ).read_text(encoding="utf-8")
        self.assertIn("--auto-restart --repeat-last-run", lua_text)


if __name__ == "__main__":
    unittest.main()
