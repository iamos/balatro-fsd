"""CPU-only regression tests for LIVE-FSM-WAVE1 P0/P1 and JSONL durability."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState
from balatro_fsd.bridge.live_log_rotator import LiveLogRotator
from balatro_fsd.bridge.live_state_source import (
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateSample,
    LiveStateSource,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    extract_fsd_meta,
)
from balatro_fsd.live.anomaly_logger import (
    CODE_ACTION_DEADLOCK,
    AsyncRunLogger,
    LiveAnomalyDetector,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_exporter_playhand_stall_fix import _make_selecting_hand_view

REPO = Path(__file__).resolve().parents[2]
REPO_META = REPO
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None


def _load_cli_module() -> Any:
    import run_balatrobot_agent as cli  # type: ignore[import-not-found]

    return cli


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _selecting_sample(
    *,
    hands_left: int = 4,
    chips: int = 0,
    state_epoch: int = 1,
    fp: str = "fp-hand",
    raw_state: str = "SELECTING_HAND",
    actionable: bool = True,
    phase_ready: bool = True,
    anim_idle: bool = True,
    overlay_open: bool = False,
    settings_paused: bool = False,
) -> LiveStateSample:
    view = _make_selecting_hand_view(
        hands_left=hands_left,
        chips=chips,
        state_epoch=state_epoch,
        phase_ready=phase_ready,
        anim_idle=anim_idle,
        state_fingerprint=fp,
    )
    view["fsd_meta"].update(
        {
            "raw_state": raw_state,
            "actionable": actionable,
            "overlay_open": overlay_open,
            "settings_paused": settings_paused,
        }
    )
    snap, mask = PlayerViewAdapter(strict=False).translate(view)
    return LiveStateSample(
        gamestate={
            "state": raw_state,
            "phase": snap["phase"],
            "won": False,
        },
        snapshot=snap,
        mask=mask,
        source=STATE_SOURCE_EXPORTER,
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


def _round_eval_sample(
    *,
    ready: bool,
    ante: int = 1,
    round_num: int = 1,
    state_epoch: int = 2,
    fp: str = "fp-eval",
) -> LiveStateSample:
    view = _make_selecting_hand_view(
        hands_left=0,
        chips=150,
        state_epoch=state_epoch,
        phase_ready=ready,
        anim_idle=ready,
        state_fingerprint=fp,
    )
    view["phase"] = "round_eval"
    view["shop"] = None
    view["pack"] = None
    view["round_eval_ready"] = ready
    view["game"]["ante"] = ante
    view["game"]["round"] = round_num
    view["current_round"]["cash_out"] = 12
    view["fsd_meta"].update(
        {
            "raw_state": "ROUND_EVAL",
            "actionable": bool(ready),
            "phase_ready": bool(ready),
            "anim_idle": bool(ready),
            "round_eval_ready": bool(ready),
            "overlay_open": False,
            "settings_paused": False,
        }
    )
    snap, mask = PlayerViewAdapter(strict=False).translate(view)
    return LiveStateSample(
        gamestate={"state": "ROUND_EVAL", "phase": "round_eval", "won": False},
        snapshot=snap,
        mask=mask,
        source=STATE_SOURCE_EXPORTER,
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


class _QueueStateSource:
    def __init__(self, samples: list[LiveStateSample]) -> None:
        self._samples = [copy.deepcopy(s) for s in samples]
        self._idx = 0
        self.state_source = STATE_SOURCE_EXPORTER
        self.receiver = None
        self._receiver = None
        self._latest_player_view = None
        self.last_recv_timing: dict[str, Any] = {}
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = False

    def fetch(self) -> LiveStateSample:
        idx = min(self._idx, len(self._samples) - 1)
        self._idx += 1
        return copy.deepcopy(self._samples[idx])

    def invalidate_cached_view(self) -> bool:
        self._latest_player_view = None
        return True

    def close(self) -> None:
        return None


class _RecordingPolicy:
    calls: list[tuple[str, str]] = []

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True
        self.last_card_target_info = {}
        self.last_reroll_guard_info = {}

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any
    ) -> ActionDecision:
        phase = str(snapshot.get("phase") or "")
        _RecordingPolicy.calls.append(
            (phase, str(mask.get("legal_action_count")))
        )
        action: list[Any] | None = None
        if phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0, 1]]
        elif phase == "round_eval" and mask.get("can_cash_out"):
            action = ["CashOut"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.5,
            expected_score=100.0,
        )


def _run_agent_with_queue(
    samples: list[LiveStateSample],
    *,
    max_steps: int,
    log_path: Path | None = None,
    extra_args: list[str] | None = None,
    patch_cli: Any = None,
    timeout_s: str = "2.0",
    play_delay_s: float = 0.0,
) -> tuple[int, str, list[tuple[str, Any]]]:
    from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

    cli = _load_cli_module()
    _RecordingPolicy.calls = []
    client_calls: list[tuple[str, Any]] = []

    def handler(method: str, params: dict[str, Any]) -> Any:
        client_calls.append((method, params))
        if method == "health":
            return {"status": "ok"}
        if method == "gamestate":
            return {
                "state": "SELECTING_HAND",
                "ante_num": 1,
                "round_num": 1,
            }
        if method == "play" and play_delay_s > 0.0:
            threading.Event().wait(play_delay_s)
        return {"ok": True}

    server = MockBalatrobotServer(handler)
    fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
    fake_policy_module.TokenTransformerPolicy = _RecordingPolicy  # type: ignore[attr-defined]
    source = _QueueStateSource(samples)
    stdout = io.StringIO()
    stderr = io.StringIO()
    stack = contextlib.ExitStack()
    stack.callback(server.close)
    stack.enter_context(
        mock.patch.dict(
            sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
        )
    )
    stack.enter_context(contextlib.redirect_stdout(stdout))
    stack.enter_context(contextlib.redirect_stderr(stderr))
    stack.enter_context(
        mock.patch.object(cli, "LiveStateSource", lambda *_a, **_k: source)
    )
    stack.enter_context(
        mock.patch.object(cli, "_probe_game_reachability", return_value=(True, True))
    )
    stack.enter_context(
        mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None)
    )
    if patch_cli is not None:
        patch_cli(stack, cli)
    argv = [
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
        "--no-auto-log-rotate",
        "--no-auto-joker-reorder",
    ]
    if log_path is not None:
        argv.extend(["--log-jsonl", str(log_path)])
    if extra_args:
        argv.extend(extra_args)
    try:
        code = cli.run_agent(argv)
    finally:
        stack.close()
    return code, stdout.getvalue() + stderr.getvalue(), client_calls


class TransitionalFrameAdapterTest(unittest.TestCase):
    def test_exporter_meta_raw_state_and_actionable_are_extracted(self) -> None:
        view = _make_selecting_hand_view()
        view["fsd_meta"]["raw_state"] = "SELECTING_HAND"
        view["fsd_meta"]["actionable"] = True
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertEqual(meta["raw_state"], "SELECTING_HAND")
        self.assertIs(meta["actionable"], True)
        view["fsd_meta"]["actionable"] = False
        meta2 = extract_fsd_meta(view)
        assert meta2 is not None
        self.assertIs(meta2["actionable"], False)

    def test_transitional_selecting_hand_non_actionable_even_with_hand_cards(self) -> None:
        adapter = PlayerViewAdapter(strict=False)
        base = _make_selecting_hand_view()
        base["fsd_meta"].update(
            {
                "raw_state": "SELECTING_HAND",
                "actionable": True,
                "phase_ready": True,
                "anim_idle": True,
            }
        )
        snap, mask = adapter.translate(base)
        self.assertEqual(snap["phase"], "selecting_hand")
        self.assertGreater(int(mask["legal_action_count"]), 0)

        for raw_state in ("HAND_PLAYED", "DRAW_TO_HAND", "NEW_ROUND", "PLAY_TAROT"):
            with self.subTest(raw_state=raw_state):
                view = copy.deepcopy(base)
                view["fsd_meta"].update(
                    {
                        "raw_state": raw_state,
                        "actionable": False,
                        "phase_ready": False,
                        "anim_idle": False,
                    }
                )
                snap_t, mask_t = adapter.translate(view)
                self.assertEqual(snap_t["phase"], "selecting_hand")
                self.assertEqual(mask_t["legal_action_count"], 0)
                self.assertFalse(mask_t["can_play_hand"])
                self.assertFalse(mask_t["can_discard"])
                self.assertFalse(mask_t["can_select_blind"])
                self.assertEqual(mask_t["buyable_shop_indices"], [])

        # Even if a buggy producer says actionable=true, transitional raw
        # state cannot advertise actions.
        view = copy.deepcopy(base)
        view["fsd_meta"]["raw_state"] = "HAND_PLAYED"
        view["fsd_meta"]["actionable"] = True
        _snap, mask_buggy = adapter.translate(view)
        self.assertEqual(mask_buggy["legal_action_count"], 0)

    def test_round_eval_actionable_false_zeroes_mask(self) -> None:
        adapter = PlayerViewAdapter(strict=False)
        view = _make_selecting_hand_view()
        view["phase"] = "round_eval"
        view["shop"] = None
        view["current_round"]["cash_out"] = 12
        view["round_eval_ready"] = False
        view["fsd_meta"].update(
            {
                "raw_state": "ROUND_EVAL",
                "actionable": False,
                "phase_ready": False,
                "anim_idle": False,
                "round_eval_ready": False,
            }
        )
        _snap, mask = adapter.translate(view)
        self.assertEqual(mask["legal_action_count"], 0)
        self.assertFalse(mask["can_cash_out"])

    def test_transition_wait_reason_helper(self) -> None:
        cli = _load_cli_module()
        meta = {
            "raw_state": "HAND_PLAYED",
            "actionable": False,
            "phase_ready": False,
        }
        self.assertEqual(
            cli._transition_wait_reason(
                "HAND_PLAYED", "selecting_hand", meta, {"legal_action_count": 0}
            ),
            "actionable_false",
        )
        self.assertEqual(
            cli._transition_wait_reason(
                "HAND_PLAYED",
                "selecting_hand",
                {"raw_state": "HAND_PLAYED"},
                {"legal_action_count": 0},
            ),
            "transient_raw_state_hand_played",
        )
        self.assertIsNone(
            cli._transition_wait_reason(
                "SELECTING_HAND",
                "selecting_hand",
                {"raw_state": "SELECTING_HAND", "actionable": True, "phase_ready": True},
                {"legal_action_count": 3},
            )
        )


class AgentTransitionalWaitTest(unittest.TestCase):
    def test_transitional_frame_skips_inference_dispatch_and_deadlock(self) -> None:
        transitional = _selecting_sample(
            raw_state="HAND_PLAYED",
            actionable=False,
            phase_ready=False,
            anim_idle=False,
        )
        normal = _selecting_sample()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "transition.jsonl"
            code, combined, calls = _run_agent_with_queue(
                [transitional, normal],
                max_steps=2,
                log_path=log_path,
            )
            rows = _read_jsonl(log_path)
            self.assertEqual(code, 0, combined)
            # Transitional poll skipped policy/dispatch entirely; normal poll
            # inferred and dispatched once.
            self.assertEqual(len(_RecordingPolicy.calls), 1, rows)
            self.assertIn("play", [m for m, _p in calls], calls)
            waits = [r for r in rows if r.get("wait") == "WAIT_TRANSITION"]
            self.assertTrue(waits, rows)
            self.assertEqual(waits[0]["transition_reason"], "actionable_false")
            self.assertIn("backoff_s", waits[0])

    def test_round_eval_ready_false_persists_wait_transition_bounded_backoff(self) -> None:
        unready = _round_eval_sample(ready=False)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "round_eval_wait.jsonl"
            code, combined, calls = _run_agent_with_queue(
                [unready] * 7,
                max_steps=6,
                log_path=log_path,
            )
            rows = _read_jsonl(log_path)
            self.assertEqual(code, 0, combined)
            self.assertEqual(len(_RecordingPolicy.calls), 0, rows)
            self.assertNotIn("cash_out", [m for m, _p in calls], calls)
            waits = [r for r in rows if r.get("wait") == "round_eval_not_ready"]
            self.assertTrue(waits, rows)
            self.assertTrue(
                all(r.get("transition_wait") == "WAIT_TRANSITION" for r in waits),
                waits,
            )
            backoffs = [float(r["backoff_s"]) for r in waits if r.get("backoff_s") is not None]
            self.assertTrue(backoffs, waits)
            self.assertAlmostEqual(backoffs[0], 0.1, places=3)
            self.assertTrue(all(0.1 <= b <= 0.5 for b in backoffs), backoffs)
            self.assertIn(0.5, backoffs)

    def test_reconcile_unready_round_eval_not_promoted_no_cashout(self) -> None:
        hand = _selecting_sample()
        unready = _round_eval_sample(ready=False, state_epoch=2, fp="fp-unready")
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "reconcile_unready.jsonl"

            def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
                stack.enter_context(
                    mock.patch.object(
                        cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.01
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        cli, "ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION", 0.0
                    )
                )

            code, combined, calls = _run_agent_with_queue(
                [hand, unready, unready, unready, unready],
                max_steps=1,
                log_path=log_path,
                timeout_s="0.15",
                play_delay_s=0.35,
                patch_cli=patch_cli,
            )
            rows = _read_jsonl(log_path)
            self.assertEqual(code, 1, combined)
            self.assertEqual(
                [m for m, _p in calls if m in ("play", "cash_out")], ["play"], calls
            )
            self.assertIn("action transport failed", combined)
            self.assertNotIn("auto-recovered on public transition", combined)
            self.assertFalse(
                any(r.get("action_transition_reconciled") for r in rows), rows
            )
            self.assertFalse(
                any(r.get("action") == ["CashOut"] for r in rows), rows
            )

    def test_metadata_less_fallback_after_hold_blocks_actions(self) -> None:
        held_fallback = dataclasses.replace(
            _selecting_sample(),
            source=STATE_SOURCE_BALATROBOT,
            fallback_used=True,
            fallback_reason="exporter hold fallback",
            hold_untrusted=True,
        )
        normal = _selecting_sample()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "hold_fallback.jsonl"
            code, combined, calls = _run_agent_with_queue(
                [held_fallback, normal],
                max_steps=2,
                log_path=log_path,
            )
            rows = _read_jsonl(log_path)
            self.assertEqual(code, 0, combined)
            self.assertEqual(len(_RecordingPolicy.calls), 1, rows)
            waits = [r for r in rows if r.get("wait") == "WAIT_TRANSITION"]
            self.assertTrue(waits, rows)
            self.assertEqual(waits[0]["transition_reason"], "exporter_hold_untrusted")
            self.assertTrue(waits[0]["hold_untrusted"])

    def test_delayed_play_over_4s_no_2s_ack_drop_and_unready_round_eval_no_cashout(self) -> None:
        hand = _selecting_sample()
        unready = _round_eval_sample(ready=False, state_epoch=2, fp="fp-eval-unready")
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "delayed_play.jsonl"

            def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
                stack.enter_context(
                    mock.patch.object(cli, "ACTION_RPC_ACK_TIMEOUT_S", 0.05)
                )

            from tests.unit.test_balatrobot_adapter import MockBalatrobotServer

            cli = _load_cli_module()
            _RecordingPolicy.calls = []
            calls = {"play": 0, "cash_out": 0}

            def handler(method: str, _params: dict[str, Any]) -> Any:
                if method == "health":
                    return {"status": "ok"}
                if method == "gamestate":
                    return {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
                if method == "play":
                    calls["play"] += 1
                    threading.Event().wait(4.05)
                    return {"ok": True}
                if method == "cash_out":
                    calls["cash_out"] += 1
                    return {"ok": True}
                return {"ok": True}

            server = MockBalatrobotServer(handler)
            source = _QueueStateSource([hand, unready, unready, unready])
            fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
            fake_policy_module.TokenTransformerPolicy = _RecordingPolicy  # type: ignore[attr-defined]
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                contextlib.closing(server),
                mock.patch.dict(
                    sys.modules,
                    {"balatro_fsd.strategy.rl_policy": fake_policy_module},
                ),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
                mock.patch.object(cli, "LiveStateSource", lambda *_a, **_k: source),
                mock.patch.object(
                    cli, "_probe_game_reachability", return_value=(True, True)
                ),
                mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None),
            ):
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
                        "30.0",
                        "--max-steps",
                        "3",
                        "--no-auto-log-rotate",
                        "--no-auto-joker-reorder",
                        "--log-jsonl",
                        str(log_path),
                    ]
                )
            rows = _read_jsonl(log_path)
            combined = stdout.getvalue() + stderr.getvalue()
            self.assertEqual(code, 0, combined)
            self.assertEqual(calls["play"], 1, combined)
            self.assertEqual(calls["cash_out"], 0, combined)
            self.assertNotIn("action transport failed", combined)
            decisions = [
                r
                for r in rows
                if r.get("action") is not None and r.get("wait") is None
            ]
            self.assertEqual(len(decisions), 1, rows)
            self.assertFalse(decisions[0].get("action_transition_reconciled"))
            self.assertGreaterEqual(float(decisions[0]["action_rpc_ms"]), 4000.0)
            self.assertTrue(
                any(r.get("wait") == "round_eval_not_ready" for r in rows), rows
            )


class ActionBarrierPauseHoldTest(unittest.TestCase):
    class _Clock:
        def __init__(self, start: float = 0.0) -> None:
            self.t = start

        def __call__(self) -> float:
            return self.t

        def advance(self, dt: float) -> None:
            self.t += dt

    def test_commit_timeout_frozen_during_overlay_and_settings_hold(self) -> None:
        clock = self._Clock(0.0)
        fsm = ActionBarrierFSM(
            commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock
        )
        pre_obs = {"phase": "selecting_hand", "hands_left": 4}
        pre_meta = {"state_epoch": 1, "phase_ready": True}
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(2.0)
        hold_meta_overlay = {
            **pre_meta,
            "overlay_open": True,
            "settings_paused": False,
        }
        self.assertEqual(
            fsm.observe(pre_obs, hold_meta_overlay), BarrierState.AWAITING_COMMIT
        )
        clock.advance(20.0)
        self.assertEqual(
            fsm.observe(pre_obs, hold_meta_overlay), BarrierState.AWAITING_COMMIT
        )
        # Settings pause hold also freezes the commit clock.
        hold_meta_pause = {
            **pre_meta,
            "overlay_open": False,
            "settings_paused": True,
        }
        self.assertEqual(
            fsm.observe(pre_obs, hold_meta_pause), BarrierState.AWAITING_COMMIT
        )
        clock.advance(10.0)
        self.assertEqual(
            fsm.observe(pre_obs, hold_meta_pause), BarrierState.AWAITING_COMMIT
        )
        # Release: effective time continues near t=2.0 (<3.0 timeout).
        released_meta = {**pre_meta, "overlay_open": False, "settings_paused": False}
        self.assertEqual(
            fsm.observe(pre_obs, released_meta), BarrierState.AWAITING_COMMIT
        )
        clock.advance(1.2)
        self.assertEqual(
            fsm.observe(pre_obs, released_meta), BarrierState.RECOVERING
        )

    def test_settle_and_recovering_never_promote_while_held(self) -> None:
        clock = self._Clock(10.0)
        fsm = ActionBarrierFSM(
            commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock
        )
        pre_obs = {"phase": "selecting_hand", "hands_left": 4}
        pre_meta = {"state_epoch": 1, "phase_ready": True}
        post_obs = {"phase": "selecting_hand", "hands_left": 3}
        post_meta = {"state_epoch": 2, "phase_ready": True}
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(0.5)
        self.assertEqual(fsm.observe(post_obs, post_meta), BarrierState.IDLE_READY)

        # Start another dispatch and enter AWAITING_SETTLE.
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(0.2)
        self.assertEqual(fsm.observe(post_obs, post_meta), BarrierState.IDLE_READY)

        # Explicit AWAITING_SETTLE hold test: use post_meta with phase_ready
        # false first so commit goes to AWAITING_SETTLE without settling.
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(0.2)
        intermediate_meta = {**post_meta, "phase_ready": False}
        self.assertEqual(
            fsm.observe(post_obs, intermediate_meta), BarrierState.AWAITING_SETTLE
        )
        held_ready_meta = {
            **post_meta,
            "overlay_open": True,
            "settings_paused": False,
        }
        clock.advance(1.0)
        self.assertEqual(
            fsm.observe(post_obs, held_ready_meta), BarrierState.AWAITING_SETTLE
        )
        clock.advance(30.0)
        self.assertEqual(
            fsm.observe(post_obs, held_ready_meta), BarrierState.AWAITING_SETTLE
        )
        released = {**post_meta, "overlay_open": False, "settings_paused": False}
        self.assertEqual(fsm.observe(post_obs, released), BarrierState.IDLE_READY)

        # RECOVERING must not promote to IDLE_READY while held even with
        # settled post state.
        fsm.begin_dispatch("PlayHand", pre_obs, pre_meta)
        fsm.mark_dispatched()
        clock.advance(3.5)
        self.assertEqual(fsm.observe(pre_obs, pre_meta), BarrierState.RECOVERING)
        self.assertEqual(
            fsm.observe(post_obs, held_ready_meta), BarrierState.RECOVERING
        )
        clock.advance(5.0)
        self.assertEqual(
            fsm.observe(post_obs, held_ready_meta), BarrierState.RECOVERING
        )
        self.assertEqual(fsm.observe(post_obs, released), BarrierState.IDLE_READY)


class LiveStateSourceHoldTest(unittest.TestCase):
    class _FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []

        def gamestate(self) -> dict[str, Any]:
            self.calls.append(("gamestate", None))
            return {
                "state": "SELECTING_HAND",
                "ante_num": 1,
                "round_num": 1,
            }

        def check_health(self) -> dict[str, Any]:
            self.calls.append(("health", None))
            return {"status": "ok"}

        def call(self, method: str, params: Any = None) -> Any:
            self.calls.append((method, params))
            return {"ok": True}

    class _Receiver:
        def __init__(self, frames: list[dict[str, Any] | None]) -> None:
            self.frames = list(frames)
            self.port = 47830
            self.last_source = "tcp"
            self.timeouts: list[float] = []
            self.prune_calls = 0

        def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
            self.timeouts.append(timeout)
            if not self.frames:
                return None
            frame = self.frames.pop(0)
            return copy.deepcopy(frame) if frame is not None else None

        def prune_disconnected_clients(self) -> int:
            self.prune_calls += 1
            return 1

        def last_frame_age_s(self) -> float:
            return 0.01

    def _view(self, *, overlay: bool = False, settings: bool = False) -> dict[str, Any]:
        view = _make_selecting_hand_view()
        view["fsd_meta"].update(
            {
                "raw_state": "SELECTING_HAND",
                "actionable": not (overlay or settings),
                "phase_ready": not (overlay or settings),
                "anim_idle": not (overlay or settings),
                "overlay_open": overlay,
                "settings_paused": settings,
                "overlay_kind": "options" if overlay else "none",
            }
        )
        return view

    def test_hold_transition_invalidates_cache_and_rpc_fallback_stays_fail_closed(self) -> None:
        first = self._view()
        hold = self._view(overlay=True)
        fresh = self._view()
        receiver = self._Receiver(
            [first, hold, None, None, fresh]
        )
        client = self._FakeClient()
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=0.01,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        s1 = source.fetch()
        self.assertEqual(s1.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(source.hold_active)
        self.assertFalse(s1.hold_untrusted)
        self.assertFalse(source.hold_guard_active)

        s2 = source.fetch()
        self.assertEqual(s2.source, STATE_SOURCE_EXPORTER)
        self.assertTrue(source.hold_active)
        self.assertIsNotNone(source.latest_player_view)
        assert source.latest_player_view is not None
        # Hold frame is cached for state visibility but can never idle-replay.
        self.assertFalse(
            source._cached_view_idle_replayable(source.latest_player_view)
        )

        s3 = source.fetch()
        self.assertEqual(s3.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(s3.fallback_used)
        self.assertTrue(s3.hold_untrusted)
        self.assertTrue(source.hold_untrusted)
        self.assertTrue(source.hold_guard_active)
        self.assertIsNone(source.latest_player_view)

        s4 = source.fetch()
        self.assertEqual(s4.source, STATE_SOURCE_BALATROBOT)
        self.assertTrue(s4.hold_untrusted)

        s5 = source.fetch()
        self.assertEqual(s5.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(s5.hold_untrusted)
        self.assertFalse(source.hold_active)
        self.assertFalse(source.hold_untrusted)
        self.assertFalse(source.hold_guard_active)
        assert s5.fsd_meta is not None
        self.assertIs(s5.fsd_meta["actionable"], True)

    def test_pure_balatrobot_state_source_never_marks_hold_untrusted(self) -> None:
        client = self._FakeClient()
        source = LiveStateSource(
            state_source=STATE_SOURCE_BALATROBOT,
            client=client,
        )
        self.addCleanup(source.close)
        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
        self.assertFalse(sample.hold_untrusted)
        self.assertFalse(source.hold_guard_active)


class JsonlDurabilityTest(unittest.TestCase):
    def test_rotator_flushes_every_line_and_fsyncs_durable_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            with mock.patch("os.fsync", wraps=os.fsync) as fsync_mock:
                with LiveLogRotator(
                    log_dir, pid=11, deck="RED", stake="WHITE"
                ) as rotator:
                    assert rotator.path is not None
                    path = rotator.path
                    # session_start header is durable before any close.
                    self.assertGreater(path.stat().st_size, 0)
                    self.assertGreaterEqual(fsync_mock.call_count, 1)
                    start_fsync = fsync_mock.call_count

                    self.assertTrue(rotator.write_step(step=1, phase="selecting_hand"))
                    size_step = path.stat().st_size
                    self.assertGreater(size_step, 0)
                    self.assertEqual(
                        fsync_mock.call_count, start_fsync
                    )  # normal step not fsynced

                    self.assertTrue(rotator.write_outcome("loss", step=2))
                    size_outcome = path.stat().st_size
                    self.assertGreater(size_outcome, size_step)
                    self.assertGreater(fsync_mock.call_count, start_fsync)
                    outcome_fsync = fsync_mock.call_count

                    self.assertTrue(
                        rotator.write_record(
                            {
                                "event": "critical",
                                "severity": "critical",
                                "code": "TEST",
                                "message": "critical",
                            }
                        )
                    )
                    self.assertGreater(fsync_mock.call_count, outcome_fsync)
                    critical_fsync = fsync_mock.call_count
                    self.assertTrue(
                        rotator.write_record({"event": "session_end"})
                    )
                    self.assertGreater(fsync_mock.call_count, critical_fsync)
            records = _read_jsonl(path)
            self.assertGreaterEqual(len(records), 5, records)

    def test_async_logger_session_outcome_critical_end_sync_before_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            logger = AsyncRunLogger(
                log_dir,
                lazy=True,
                install_hooks=False,
                enable_faulthandler=False,
            )
            try:
                with mock.patch("os.fsync", wraps=os.fsync) as fsync_mock:
                    path = logger.start_run("RED", "WHITE")
                    assert path is not None
                    self.assertGreater(path.stat().st_size, 0)
                    self.assertGreaterEqual(fsync_mock.call_count, 1)
                    c0 = fsync_mock.call_count

                    self.assertTrue(logger.write_step(step=1, phase="selecting_hand"))
                    self.assertTrue(logger.drain(timeout=2.0))
                    self.assertGreater(path.stat().st_size, 0)

                    logger.mark_clean_exit(False)
                    before_outcome = fsync_mock.call_count
                    self.assertTrue(logger.write_outcome("loss", step=2))
                    # Synchronously visible + fsynced before close.
                    records_before_close = _read_jsonl(path)
                    self.assertTrue(
                        any(r.get("event") == "game_over" for r in records_before_close)
                    )
                    self.assertGreater(fsync_mock.call_count, before_outcome)

                    before_critical = fsync_mock.call_count
                    self.assertTrue(
                        logger.write_anomaly(
                            "critical",
                            "TEST_CRITICAL",
                            "boom",
                            context={"step": 3},
                        )
                    )
                    records_after_critical = _read_jsonl(path)
                    self.assertTrue(
                        any(
                            r.get("event") == "critical"
                            for r in records_after_critical
                        )
                    )
                    self.assertGreater(fsync_mock.call_count, before_critical)

                    before_end = fsync_mock.call_count
                    self.assertTrue(logger.write_session_end(clean_exit=True))
                    records_after_end = _read_jsonl(path)
                    self.assertTrue(
                        any(r.get("event") == "session_end" for r in records_after_end)
                    )
                    self.assertGreater(fsync_mock.call_count, before_end)
                    self.assertGreater(fsync_mock.call_count, c0)
            finally:
                logger.close()

    def test_agent_append_jsonl_line_flush_and_durable_fsync(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.jsonl"
            with mock.patch.object(cli.os, "fsync", wraps=os.fsync) as fsync_mock:
                cli._append_jsonl(
                    str(path),
                    {"event": "session_start", "step": 0},
                )
                self.assertGreater(path.stat().st_size, 0)
                self.assertEqual(fsync_mock.call_count, 1)

                cli._append_jsonl(
                    str(path),
                    {"step": 1, "wait": "WAIT_TRANSITION", "action": None},
                )
                self.assertEqual(fsync_mock.call_count, 1)  # normal wait flushed only
                self.assertGreater(path.stat().st_size, 0)

                cli._append_jsonl(
                    str(path),
                    {"step": 2, "terminal": True, "outcome": "loss", "result": "LOSS"},
                )
                self.assertGreaterEqual(fsync_mock.call_count, 2)

                cli._append_jsonl(
                    str(path),
                    {"event": "critical", "severity": "critical", "code": "X"},
                )
                self.assertGreaterEqual(fsync_mock.call_count, 3)
                cli._append_jsonl(str(path), {"event": "session_end"})
                self.assertGreaterEqual(fsync_mock.call_count, 4)
            records = _read_jsonl(path)
            self.assertEqual(len(records), 5, records)


class DeadlockDetectorRateLimitTest(unittest.TestCase):
    def test_deadlock_requires_candidates_and_is_rate_limited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "live_logs"
            logger = AsyncRunLogger(
                log_dir,
                lazy=True,
                install_hooks=False,
                enable_faulthandler=False,
            )
            detector = LiveAnomalyDetector(logger)
            logger.attach_detector(detector)
            path = logger.start_run("RED", "WHITE")
            assert path is not None
            try:
                clock = {"t": 1000.0}
                with mock.patch(
                    "balatro_fsd.live.anomaly_logger.time.monotonic",
                    side_effect=lambda: clock["t"],
                ):
                    # No legal candidates / transitional: never critical.
                    self.assertFalse(
                        detector.observe_action_deadlock(
                            "transitional",
                            step=1,
                            legal_action_count=0,
                            had_legal_candidates=False,
                        )
                    )
                    self.assertFalse(
                        detector.observe_action_deadlock(
                            "no candidates", step=1, legal_action_count=0
                        )
                    )
                    self.assertGreaterEqual(detector.suppressed_count, 2)
                    # Real legal candidates all refused: first emits critical.
                    self.assertTrue(
                        detector.observe_action_deadlock(
                            "all refused",
                            step=2,
                            legal_action_count=3,
                            had_legal_candidates=True,
                        )
                    )
                    # Same-step repeat suppressed by cooldown/cooldown rate limit.
                    clock["t"] = 1000.0
                    self.assertFalse(
                        detector.observe_action_deadlock(
                            "same step repeat", step=2, legal_action_count=3
                        )
                    )
                    # Consecutive different step within cooldown suppressed.
                    clock["t"] = 1001.0
                    self.assertFalse(
                        detector.observe_action_deadlock(
                            "cooldown", step=3, legal_action_count=2
                        )
                    )
                    # After cooldown a new step emits again.
                    clock["t"] = 1006.0
                    self.assertTrue(
                        detector.observe_action_deadlock(
                            "after cooldown", step=4, legal_action_count=1
                        )
                    )
                logger.drain(timeout=2.0)
                records = _read_jsonl(path)
                deadlocks = [
                    r
                    for r in records
                    if r.get("event") == "critical"
                    and r.get("code") == CODE_ACTION_DEADLOCK
                ]
                self.assertEqual(len(deadlocks), 2, records)
                self.assertEqual(deadlocks[0].get("step"), 2)
                self.assertEqual(deadlocks[1].get("step"), 4)
                self.assertEqual(detector.criticals_count, 2)
                self.assertGreaterEqual(detector.suppressed_count, 4)
            finally:
                logger.close()


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class ExporterRawStateActionableLuaTest(unittest.TestCase):
    def test_transitional_raw_states_set_phase_ready_false_actionable_false(self) -> None:
        from tests.unit.test_lua_companion_exporter import (
            _load_exporter,
            _lua_table,
            _make_g,
        )

        lua, exporter = _load_exporter()
        for raw_name in ("HAND_PLAYED", "DRAW_TO_HAND", "NEW_ROUND", "PLAY_TAROT"):
            with self.subTest(raw_state=raw_name):
                exporter.reset()
                g = _make_g(
                    "selecting_hand",
                    current_round={"hands_left": 3, "discards_left": 3},
                    hand=[],
                    deck=[],
                )
                g["STATES"] = dict(g["STATES"])
                g["STATES"][raw_name] = 902
                g["STATE"] = 902
                lua.globals().G = _lua_table(lua, g)
                view = json.loads(exporter.export_json())
                meta = view["fsd_meta"]
                self.assertEqual(meta["raw_state"], raw_name)
                self.assertIs(meta["actionable"], False)
                self.assertIs(meta["phase_ready"], False)
                self.assertIs(meta["anim_idle"], False)
                _snap, mask = PlayerViewAdapter(strict=False).translate(view)
                self.assertEqual(mask["legal_action_count"], 0)

    def test_round_eval_unready_actionable_false(self) -> None:
        from tests.unit.test_lua_companion_exporter import (
            _load_exporter,
            _lua_table,
            _make_g,
        )

        lua, exporter = _load_exporter()
        g = _make_g("round_eval", deck=[])
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        meta = view["fsd_meta"]
        self.assertEqual(meta["raw_state"], "ROUND_EVAL")
        self.assertIs(meta["round_eval_ready"], False)
        self.assertIs(meta["phase_ready"], False)
        self.assertIs(meta["actionable"], False)
        _snap, mask = PlayerViewAdapter(strict=False).translate(view)
        self.assertEqual(mask["legal_action_count"], 0)

    def test_stable_selecting_hand_actionable_true(self) -> None:
        from tests.unit.test_lua_companion_exporter import (
            _load_exporter,
            _lua_table,
            _make_g,
            _mock_card,
        )

        lua, exporter = _load_exporter()
        card = _mock_card(
            "c_base",
            sort_id=10,
            set_name="Default",
            suit="Hearts",
            rank="Ace",
            card_key="H_A",
        )
        g = _make_g("selecting_hand", hand=[card], deck=[])
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        meta = view["fsd_meta"]
        self.assertEqual(meta["raw_state"], "SELECTING_HAND")
        self.assertIs(meta["phase_ready"], True)
        self.assertIs(meta["actionable"], True)
        _snap, mask = PlayerViewAdapter(strict=False).translate(view)
        self.assertGreater(mask["legal_action_count"], 0)


class LuaTopLevelLocalCountTest(unittest.TestCase):
    def test_exporter_top_level_local_count_below_luajit_limit(self) -> None:
        path = REPO / "mods" / "BalatroFSD_Exporter" / "BalatroFSD_Exporter.lua"
        source = path.read_text(encoding="utf-8")
        top_level_locals = [
            line for line in source.splitlines() if line.startswith("local ")
        ]
        self.assertLess(len(top_level_locals), 200, len(top_level_locals))


if __name__ == "__main__":
    unittest.main()
