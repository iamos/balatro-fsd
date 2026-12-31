"""CPU-only regression tests for blind-clear PlayHand ack timeout reconciliation.

Root causes covered:
* BalatroBot ``play.lua`` withholds the HTTP response until ROUND_EVAL UI /
  game-over notification; the 30s client timeout fires after blind clear.
* Transition/wait poll iterations used to increment the logged ``step`` counter,
  producing decision-step jumps (43 -> 49, 55 -> 59).

All tests use mock public gamestate/state transitions (no Windows/BalatroBot
server, no Torch/native dependency).
"""

from __future__ import annotations

import contextlib
import copy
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

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.bridge.live_state_source import LiveStateSample
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _blinds,
    _hand_cards_from_fixture,
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_cli_module():
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _selecting_hand_state() -> dict[str, Any]:
    return _base_gamestate(
        state="SELECTING_HAND",
        hand=_hand_cards_from_fixture(),
        blinds=_blinds(small_status="CURRENT"),
    )


def _round_eval_state(*, ante: int = 1, round_num: int = 1) -> dict[str, Any]:
    return _base_gamestate(
        state="ROUND_EVAL",
        hand=[],
        ante_num=ante,
        round_num=round_num,
        blinds=_blinds(small_status="CURRENT"),
    )


def _game_over_state() -> dict[str, Any]:
    gs = _base_gamestate(
        state="GAME_OVER",
        hand=[],
        blinds=_blinds(small_status="CURRENT"),
    )
    gs["won"] = False
    return gs


class _BlindClearPolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(self, snapshot: Any, mask: Any, **_kwargs: Any) -> ActionDecision:
        phase = snapshot.get("phase")
        action: list[Any] | None = None
        if phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0, 1]]
        elif phase == "round_eval" and mask.get("can_cash_out"):
            action = ["CashOut"]
        elif phase == "blind_select" and mask.get("can_select_blind"):
            action = ["SelectBlind"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.5,
        )


class _ExporterTransitionSource:
    """Deterministic exporter-like source: main fetch vs reconcile probe."""

    def __init__(
        self,
        main_samples: list[LiveStateSample],
        probe_samples: list[LiveStateSample],
    ) -> None:
        self._main = list(main_samples)
        self._probe = list(probe_samples)
        self._main_i = 0
        self._probe_i = 0
        self.state_source = "exporter"
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = False
        self.receiver = None
        self._receiver = None
        self.last_recv_timing = None

    def fetch(self) -> LiveStateSample:
        idx = min(self._main_i, len(self._main) - 1)
        self._main_i += 1
        return copy.deepcopy(self._main[idx])

    def _exporter_sample(self, **_kwargs: Any):
        if self._probe_i < len(self._probe):
            sample = copy.deepcopy(self._probe[self._probe_i])
            self._probe_i += 1
            return sample, None, "tcp"
        return None, "no new PlayerView received before timeout", None

    def invalidate_cached_view(self) -> None:
        return None

    def close(self) -> None:
        return None


def _exporter_sample(
    gs: dict[str, Any],
    *,
    fp: str,
    phase_ready: bool = True,
    anim_idle: bool = True,
    round_eval_ready: bool | None = None,
) -> LiveStateSample:
    snapshot, mask = StateTranslator().translate(copy.deepcopy(gs))
    meta = {
        "phase_ready": phase_ready,
        "anim_idle": anim_idle,
        "state_fingerprint": fp,
        "board_fingerprint": fp,
    }
    if round_eval_ready is not None:
        meta["round_eval_ready"] = round_eval_ready
    elif snapshot.get("phase") == "round_eval":
        meta["round_eval_ready"] = True
    view = {"phase": snapshot["phase"], "fsd_meta": meta}
    return LiveStateSample(
        gamestate=copy.deepcopy(gs),
        snapshot=snapshot,
        mask=mask,
        source="exporter",
        player_view=view,
        fsd_meta=meta,
    )


class _AgentRunMixin(unittest.TestCase):
    def _run_agent(
        self,
        handler: Any,
        *,
        extra_args: list[str] | None = None,
        max_steps: int = 2,
        timeout_s: str = "30.0",
        patch_cli: Any = None,
        patch_sleep: bool = True,
    ) -> tuple[int, str, list[dict[str, Any]]]:
        cli = _load_cli_module()
        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _BlindClearPolicy  # type: ignore[attr-defined]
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
        if patch_sleep:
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
        ]
        if extra_args:
            argv.extend(extra_args)
        try:
            code = cli.run_agent(argv)
            requests = [dict(r) for r in server.requests]
        finally:
            stack.close()
        return code, stdout.getvalue() + stderr.getvalue(), requests


class BlindClearAckReconcileTest(_AgentRunMixin):
    def test_selecting_hand_delayed_play_uses_full_timeout_no_early_drop(self) -> None:
        hand_gs = _selecting_hand_state()
        eval_gs = _round_eval_state()
        calls = {
            "gamestate": 0,
            "play": 0,
            "cash_out": 0,
            "play_done": False,
        }

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(eval_gs if calls["play_done"] else hand_gs)
            if method == "play":
                calls["play"] += 1
                # Server withholds the ack through scoring/animation (> old 2s
                # ACK timeout window; full timeout must remain intact).
                threading.Event().wait(0.30)
                calls["play_done"] = True
                return {"ok": True}
            if method == "cash_out":
                calls["cash_out"] += 1
                return {"ok": True}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            # Even if the legacy ACK constant is patched tiny, the full RPC
            # timeout contract must not be shortened.
            stack.enter_context(
                mock.patch.object(cli, "ACTION_RPC_ACK_TIMEOUT_S", 0.05)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.01)
            )
            stack.enter_context(
                mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "blind_clear.jsonl"
            code, combined, requests = self._run_agent(
                handler,
                max_steps=2,
                extra_args=["--log-jsonl", str(log_path)],
                patch_cli=patch_cli,
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(calls["play"], 1)
            self.assertEqual(calls["cash_out"], 1)
            self.assertNotIn("action transport failed", combined)
            self.assertNotIn("auto-recovered on public transition", combined)
            records = _read_jsonl(log_path)
            decisions = [
                r for r in records if r.get("action") is not None and r.get("wait") is None
            ]
            self.assertEqual([r["step"] for r in decisions], [1, 2], records)
            self.assertFalse(decisions[0].get("action_transition_reconciled"))
            self.assertGreaterEqual(float(decisions[0]["action_rpc_ms"]), 250.0)

    def test_selecting_hand_to_game_over_delayed_play_no_early_reconcile(self) -> None:
        hand_gs = _selecting_hand_state()
        game_over_gs = _game_over_state()
        calls = {"gamestate": 0, "play": 0, "play_done": False}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(game_over_gs if calls["play_done"] else hand_gs)
            if method == "play":
                calls["play"] += 1
                threading.Event().wait(0.30)
                calls["play_done"] = True
                return {"ok": True}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(
                mock.patch.object(cli, "ACTION_RPC_ACK_TIMEOUT_S", 0.05)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.01)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "blind_loss.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=2,
                extra_args=["--log-jsonl", str(log_path)],
                patch_cli=patch_cli,
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(calls["play"], 1)
            self.assertNotIn("action transport failed", combined)
            self.assertNotIn("auto-recovered on public transition", combined)
            self.assertIn("game_over", combined)
            records = _read_jsonl(log_path)
            decision = next(
                r
                for r in records
                if r.get("action") == ["PlayHand", [0, 1]]
            )
            self.assertEqual(decision["step"], 1)
            self.assertFalse(decision.get("action_transition_reconciled"))
            outcomes = [r for r in records if r.get("terminal")]
            self.assertEqual(len(outcomes), 1, records)
            self.assertEqual(outcomes[0]["step"], 1)
            self.assertEqual(outcomes[0]["outcome"], "loss")

    def test_wait_polls_do_not_consume_or_jump_decision_step(self) -> None:
        hand_gs = _selecting_hand_state()
        eval_gs = _round_eval_state()
        calls = {"gamestate": 0, "play": 0, "cash_out": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(hand_gs if calls["gamestate"] <= 2 else eval_gs)
            if method == "play":
                calls["play"] += 1
                # Simulate the server withholding the action ack.
                threading.Event().wait(0.30)
                return {"ok": True}
            if method == "cash_out":
                calls["cash_out"] += 1
                return {"ok": True}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(
                mock.patch.object(cli, "ACTION_RPC_ACK_TIMEOUT_S", 0.05)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.01)
            )
            stack.enter_context(
                mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.12)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "steps.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=8,
                extra_args=["--log-jsonl", str(log_path)],
                patch_cli=patch_cli,
                patch_sleep=False,
            )
            self.assertEqual(code, 0, combined)
            records = _read_jsonl(log_path)
            decisions = [
                r
                for r in records
                if r.get("action") is not None and r.get("wait") is None
            ]
            self.assertEqual([r["step"] for r in decisions], [1, 2], records)
            waits = [r for r in records if r.get("wait") == "round_eval_settle_wait"]
            self.assertGreaterEqual(len(waits), 1, records)
            for wait in waits:
                self.assertEqual(wait.get("step"), 1)
                self.assertGreater(int(wait.get("poll_step") or 0), 1)

    def test_true_transport_timeout_unchanged_state_still_fails_safely(self) -> None:
        hand_gs = _selecting_hand_state()
        calls = {"play": 0, "gamestate": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(hand_gs)
            if method == "play":
                calls["play"] += 1
                threading.Event().wait(0.30)
                return {"ok": True}
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(
                mock.patch.object(cli, "ACTION_RPC_ACK_TIMEOUT_S", 0.05)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.005)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_MAX_S", 0.12)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "timeout.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=1,
                timeout_s="0.25",
                extra_args=["--log-jsonl", str(log_path)],
                patch_cli=patch_cli,
            )
            self.assertEqual(code, 1, combined)
            self.assertEqual(calls["play"], 1)
            self.assertIn("action transport failed", combined)
            self.assertIn("recovery failed after 3 attempt(s)", combined)
            records = _read_jsonl(log_path)
            # No decision record is written for the failed transport action;
            # error/recovery logs must not fabricate reconciled transitions.
            self.assertFalse(
                any(r.get("action_transition_reconciled") for r in records),
                records,
            )

    def test_exporter_animation_to_round_eval_reconcile_path(self) -> None:
        hand_gs = _selecting_hand_state()
        eval_gs = _round_eval_state()
        main_samples = [
            _exporter_sample(hand_gs, fp="fp-hand"),
            _exporter_sample(eval_gs, fp="fp-eval"),
            _exporter_sample(eval_gs, fp="fp-eval"),
        ]
        probe_samples = [
            # Unready/animating frame must NOT promote reconcile.
            _exporter_sample(
                hand_gs, fp="fp-anim", phase_ready=False, anim_idle=False
            ),
            # round_eval with round_eval_ready=True + settled readiness promotes.
            _exporter_sample(
                eval_gs,
                fp="fp-eval",
                phase_ready=True,
                anim_idle=True,
                round_eval_ready=True,
            ),
        ]
        source = _ExporterTransitionSource(main_samples, probe_samples)
        calls = {"play": 0, "cash_out": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "play":
                calls["play"] += 1
                # Real full RPC timeout (timeout_s=0.3) while game animates.
                threading.Event().wait(0.55)
                return {"ok": True}
            if method == "cash_out":
                calls["cash_out"] += 1
                return {"ok": True}
            if method == "gamestate":
                return copy.deepcopy(hand_gs)
            return {"ok": True}

        def patch_cli(stack: contextlib.ExitStack, cli: Any) -> None:
            stack.enter_context(
                mock.patch.object(cli, "LiveStateSource", lambda **_kw: source)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_RECONCILE_POLL_S", 0.01)
            )
            stack.enter_context(
                mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0)
            )
            stack.enter_context(
                mock.patch.object(cli, "ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION", 0.0)
            )

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "exporter_blind_clear.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=2,
                timeout_s="0.3",
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--log-jsonl",
                    str(log_path),
                ],
                patch_cli=patch_cli,
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(calls["play"], 1)
            self.assertEqual(calls["cash_out"], 1)
            self.assertIn("auto-recovered on public transition", combined)
            records = _read_jsonl(log_path)
            decisions = [
                r
                for r in records
                if r.get("action") is not None and r.get("wait") is None
            ]
            self.assertEqual([r["step"] for r in decisions], [1, 2], records)
            self.assertTrue(decisions[0].get("action_transition_reconciled"))

    def test_initial_wait_polls_do_not_inflate_first_decision_step(self) -> None:
        hand_gs = _selecting_hand_state()
        menu_gs = {"state": "MENU", "ante_num": 1, "round_num": 0}
        calls = {"gamestate": 0, "play": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                calls["gamestate"] += 1
                return copy.deepcopy(menu_gs if calls["gamestate"] <= 3 else hand_gs)
            if method == "play":
                calls["play"] += 1
                return {"ok": True}
            return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "startup_wait.jsonl"
            code, combined, _requests = self._run_agent(
                handler,
                max_steps=4,
                extra_args=["--log-jsonl", str(log_path)],
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(calls["play"], 1)
            records = _read_jsonl(log_path)
            decisions = [
                r
                for r in records
                if r.get("action") is not None and r.get("wait") is None
            ]
            self.assertEqual([r["step"] for r in decisions], [1], records)
            wait_records = [r for r in records if r.get("wait")]
            self.assertEqual(len(wait_records), 3, records)
            for wait in wait_records:
                self.assertEqual(wait.get("step"), 0)
                self.assertGreaterEqual(int(wait.get("poll_step") or 0), 1)


class TransitionObservationHelperTest(unittest.TestCase):
    def _sample(
        self,
        phase: str,
        *,
        fp: str,
        phase_ready: bool = True,
        anim_idle: bool = True,
        round_eval_ready: bool = True,
        actionable: bool | None = None,
        **extra_meta: Any,
    ) -> LiveStateSample:
        snapshot = {"phase": phase, "chips": fp}
        meta: dict[str, Any] = {
            "phase_ready": phase_ready,
            "anim_idle": anim_idle,
            "state_fingerprint": fp,
            "round_eval_ready": round_eval_ready,
            **extra_meta,
        }
        if actionable is not None:
            meta["actionable"] = actionable
        return LiveStateSample(
            gamestate={"state": phase.upper()},
            snapshot=snapshot,
            mask={},
            source="exporter",
            fsd_meta=meta,
        )

    def test_exporter_animation_not_observed_until_ready_or_phase_change(self) -> None:
        cli = _load_cli_module()
        old_fp = cli._gamestate_fingerprint({"phase": "selecting_hand", "chips": 304.0})
        animating = self._sample(
            "selecting_hand", fp="anim-1", phase_ready=False, anim_idle=False
        )
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand", old_fp, animating, method="play"
            )
        )
        ready_same = self._sample(
            "selecting_hand", fp="anim-1", phase_ready=True, anim_idle=True
        )
        self.assertTrue(
            cli._action_transition_observed(
                "selecting_hand", old_fp, ready_same, method="play"
            )
        )
        round_eval = self._sample(
            "round_eval", fp="eval-1", phase_ready=True, anim_idle=True
        )
        self.assertTrue(
            cli._action_transition_observed(
                "selecting_hand", old_fp, round_eval, method="play"
            )
        )
        game_over = self._sample(
            "game_over", fp="over-1", phase_ready=True, anim_idle=True
        )
        self.assertTrue(
            cli._action_transition_observed(
                "selecting_hand", old_fp, game_over, method="play"
            )
        )
        # CashOut must reach a different phase; same-phase round_eval changes
        # do not prove the cash-out transition completed.
        round_eval_same_phase = self._sample(
            "round_eval", fp="eval-money", phase_ready=True, anim_idle=True
        )
        self.assertFalse(
            cli._action_transition_observed(
                "round_eval", old_fp, round_eval_same_phase, method="cash_out"
            )
        )

    def test_phase_change_requires_settled_metadata_and_not_paused_overlay(self) -> None:
        cli = _load_cli_module()
        old_fp = cli._gamestate_fingerprint({"phase": "selecting_hand", "chips": 304.0})
        # round_eval ready=false must NOT promote despite phase change.
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample(
                    "round_eval",
                    fp="eval-unready",
                    phase_ready=False,
                    anim_idle=False,
                    round_eval_ready=False,
                    actionable=False,
                ),
                method="play",
            )
        )
        # phase_ready true + anim_idle true but round_eval_ready false -> false.
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample(
                    "round_eval", fp="eval-not-ready", round_eval_ready=False
                ),
                method="play",
            )
        )
        # paused/overlay holds block promotion even with ready metadata.
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample("round_eval", fp="eval-paused", settings_paused=True),
                method="play",
            )
        )
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample("round_eval", fp="eval-overlay", overlay_open=True),
                method="play",
            )
        )
        # Missing metadata (metadata-less RPC phase change) fails conservatively.
        no_meta = LiveStateSample(
            gamestate={"state": "ROUND_EVAL"},
            snapshot={"phase": "round_eval", "chips": 1.0},
            mask={},
            source="balatrobot",
            fsd_meta=None,
        )
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand", old_fp, no_meta, method="play"
            )
        )
        # Same-phase fingerprint transition also requires readiness and no hold.
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample(
                    "selecting_hand", fp="new-fp", phase_ready=False, anim_idle=False
                ),
                method="play",
            )
        )
        self.assertFalse(
            cli._action_transition_observed(
                "selecting_hand",
                old_fp,
                self._sample("selecting_hand", fp="new-fp", overlay_open=True),
                method="play",
            )
        )


if __name__ == "__main__":
    unittest.main()
