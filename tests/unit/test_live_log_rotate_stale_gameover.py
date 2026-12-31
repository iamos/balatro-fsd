"""Regression tests for stale terminal frames after --auto-log-rotate / --auto-restart."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import balatro_fsd.bridge.live_log_rotator as rotator_mod
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _base_gamestate,
    _blinds,
    _hand_cards_from_fixture,
)

REPO = Path(__file__).resolve().parents[2]


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


class _FakePolicy:
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info: dict[str, Any] = {}
        self.last_reroll_guard_info: dict[str, Any] = {}

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **_kwargs: Any
    ) -> ActionDecision:
        phase = snapshot.get("phase")
        action: list[Any] | None = None
        if phase == "blind_select" and mask.get("can_select_blind"):
            action = ["SelectBlind"]
        elif phase == "selecting_hand" and mask.get("can_play_hand"):
            action = ["PlayHand", [0]]
        elif phase == "shop" and mask.get("can_next_round"):
            action = ["NextRound"]
        elif phase == "round_eval" and mask.get("can_cash_out"):
            action = ["CashOut"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.5,
            expected_score=1000.0,
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _round_eval_win(
    *,
    deck: str = "RED",
    stake: str = "PURPLE",
    ante: int = 9,
    round_num: int = 23,
    won: bool = True,
) -> dict[str, Any]:
    gs = _base_gamestate(
        state="ROUND_EVAL",
        hand=[],
        deck=deck,
        stake=stake,
        ante_num=ante,
        round_num=round_num,
        blinds=_blinds(small_status="CURRENT"),
    )
    gs["won"] = won
    gs["round"]["chips"] = 419022
    gs["blinds"]["small"]["score"] = 400000
    return gs


def _game_over_loss(
    *,
    deck: str = "RED",
    stake: str = "PURPLE",
    ante: int = 1,
    round_num: int = 1,
) -> dict[str, Any]:
    gs = _base_gamestate(
        state="GAME_OVER",
        hand=[],
        deck=deck,
        stake=stake,
        ante_num=ante,
        round_num=round_num,
        blinds=_blinds(small_status="CURRENT"),
    )
    gs["won"] = False
    gs["round"]["hands_left"] = 0
    return gs


def _run_agent_sequence(
    states: list[dict[str, Any]],
    *,
    auto_dir: Path,
    max_steps: int,
    extra_args: list[str] | None = None,
    restart_delay_s: float = 0.0,
    restart_poll_states: list[dict[str, Any]] | None = None,
) -> tuple[int, str, list[dict[str, Any]]]:
    cli = _load_cli_module()
    idx = {"gs": 0, "restart_gs": 0, "in_menu_flow": False}
    events: list[dict[str, Any]] = []

    def handler(method: str, params: dict[str, Any]) -> Any:
        events.append({"method": method, "params": dict(params or {})})
        if method == "health":
            return {"status": "ok"}
        if method == "menu":
            idx["in_menu_flow"] = True
            idx["restart_gs"] = 0
            return {"ok": True}
        if method == "start":
            idx["in_menu_flow"] = False
            return {"ok": True}
        if method == "gamestate":
            if idx["in_menu_flow"]:
                seq = restart_poll_states or [{"state": "MENU"}, {"state": "MENU"}]
                pos = min(idx["restart_gs"], len(seq) - 1)
                idx["restart_gs"] += 1
                return copy.deepcopy(seq[pos])
            pos = min(idx["gs"], len(states) - 1)
            idx["gs"] += 1
            return copy.deepcopy(states[pos])
        return {"ok": True}

    server = MockBalatrobotServer(handler)
    fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
    fake_policy_module.TokenTransformerPolicy = _FakePolicy  # type: ignore[attr-defined]
    stdout = io.StringIO()
    stderr = io.StringIO()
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
        "2.0",
        "--max-steps",
        str(max_steps),
        "--auto-restart",
        "--auto-log-rotate",
        "--restart-delay-s",
        str(restart_delay_s),
        "--menu-wait-s",
        "1.0",
        "--menu-poll-s",
        "0.0",
        "--menu-stable-polls",
        "1",
        "--menu-cooldown-s",
        "0.0",
        "--post-start-cooldown-s",
        "0.0",
    ]
    if extra_args:
        argv.extend(extra_args)

    try:
        with (
            mock.patch.object(rotator_mod, "DEFAULT_LIVE_LOG_DIR", auto_dir),
            mock.patch.dict(
                sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
            ),
            mock.patch.object(cli.time, "sleep", side_effect=lambda _s: None),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = cli.run_agent(argv)
    finally:
        server.close()
    return code, stdout.getvalue() + stderr.getvalue(), events


class LiveLogRotateStaleGameOverTest(unittest.TestCase):
    def test_helpers_distinguish_terminal_round_eval_from_active_play(self) -> None:
        cli = _load_cli_module()
        self.assertTrue(
            cli._is_terminal_round_eval_snapshot(
                {"phase": "round_eval", "ante": 8, "won": True}
            )
        )
        self.assertTrue(
            cli._is_terminal_round_eval_snapshot(
                {"phase": "round_eval", "ante": 9, "won": False},
                verified_win=True,
            )
        )
        # New run at Ante 1 round_eval (won=False) must NOT be suppressed even
        # if a previous run left verified_win=True.
        self.assertFalse(
            cli._is_terminal_round_eval_snapshot(
                {"phase": "round_eval", "ante": 1, "won": False},
                verified_win=True,
            )
        )
        self.assertFalse(
            cli._is_terminal_round_eval_snapshot(
                {"phase": "blind_select", "ante": 9, "won": True},
                verified_win=True,
            )
        )
        self.assertFalse(
            cli._is_active_nonterminal_raw_state(_round_eval_win(won=True))
        )
        self.assertFalse(
            cli._is_active_nonterminal_raw_state(
                _round_eval_win(won=False, ante=9), verified_win=True
            )
        )
        self.assertTrue(
            cli._is_active_nonterminal_raw_state(
                _round_eval_win(won=False, ante=1), verified_win=True
            )
        )
        self.assertTrue(
            cli._is_active_nonterminal_raw_state(
                _base_gamestate(state="BLIND_SELECT", ante_num=1)
            )
        )

    def test_restart_run_ignores_stale_round_eval_win_before_menu(self) -> None:
        cli = _load_cli_module()

        class FakeClient:
            def __init__(self, states: list[dict[str, Any]]) -> None:
                self.states = states
                self.idx = 0
                self.calls: list[str] = []

            def menu(self) -> dict[str, Any]:
                self.calls.append("menu")
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.calls.append("gamestate")
                pos = min(self.idx, len(self.states) - 1)
                self.idx += 1
                return copy.deepcopy(self.states[pos])

            def start(self, **_kwargs: Any) -> dict[str, Any]:
                self.calls.append("start")
                return {"ok": True}

        stale_client = FakeClient(
            [_round_eval_win(), _round_eval_win(), {"state": "MENU"}, {"state": "MENU"}]
        )
        state = cli.TransitionState(post_start_cooldown_s=0.0)
        ok = cli._restart_run(
            stale_client,
            deck="RED",
            stake="PURPLE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
            transition_state=state,
            from_phase="ROUND_EVAL",
            verified_win=True,
        )
        self.assertTrue(ok)
        self.assertIn("start", stale_client.calls)
        self.assertNotEqual(state.last_cancel_reason, "manual_run_detected")

        manual_client = FakeClient(
            [_base_gamestate(state="BLIND_SELECT", ante_num=1)]
        )
        state2 = cli.TransitionState(post_start_cooldown_s=0.0)
        ok2 = cli._restart_run(
            manual_client,
            deck="RED",
            stake="PURPLE",
            menu_timeout_s=1.0,
            menu_poll_s=0.0,
            menu_stable_polls=1,
            menu_cooldown_s=0.0,
            transition_state=state2,
            from_phase="ROUND_EVAL",
            verified_win=True,
        )
        self.assertFalse(ok2)
        self.assertEqual(state2.last_cancel_reason, "manual_run_detected")

    def test_stale_round_eval_win_does_not_create_ghost_log_or_double_count(self) -> None:
        hand = _hand_cards_from_fixture()
        run1_active = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck="RED",
            stake="PURPLE",
            ante_num=9,
            round_num=23,
        )
        run1_win = _round_eval_win(deck="RED", stake="PURPLE", ante=9, round_num=23, won=True)
        run2_start = _base_gamestate(
            state="BLIND_SELECT",
            deck="RED",
            stake="PURPLE",
            ante_num=1,
            round_num=0,
            blinds=_blinds(small_status="SELECT"),
        )
        run2_active = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck="RED",
            stake="PURPLE",
            ante_num=9,
            round_num=23,
        )
        run2_win = _round_eval_win(deck="RED", stake="PURPLE", ante=9, round_num=23, won=True)

        # Sequence:
        # 1. Run 1 active (opens file 1)
        # 2. Run 1 ROUND_EVAL win (logs WIN #1, closes file 1, restarts)
        # 3. restart_delay_s pre-start poll returns stale ROUND_EVAL win (must NOT cancel!)
        # 4-5. Two stale ROUND_EVAL win frames delivered after restart with cooldown=0
        # 6. Genuine Run 2 starts at ante=1, round=0 (opens file 2)
        # 7. Run 2 active
        # 8. Run 2 finishes with genuine WIN #2 (logs WIN #2, closes file 2)
        states = [
            run1_active,
            run1_win,
            run1_win,  # pre-start gamestate() poll during restart_delay_s
            run1_win,  # stale frame #1 after rotation/restart
            run1_win,  # stale frame #2 after rotation/restart
            run2_start,
            run2_active,
            run2_win,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            code, combined, events = _run_agent_sequence(
                states,
                auto_dir=auto_dir,
                max_steps=8,
                restart_delay_s=0.05,
                restart_poll_states=[run1_win, {"state": "MENU"}, {"state": "MENU"}],
            )
            self.assertEqual(code, 0, combined)
            self.assertNotIn("manual new run detected", combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 2, [p.name for p in files])

            records_by_file = [_read_jsonl(p) for p in files]
            for recs in records_by_file:
                self.assertEqual(recs[0]["event"], "session_start", recs)
                self.assertEqual(recs[-1]["event"], "session_end", recs)
                self.assertGreater(len(recs), 3, recs)

            all_game_overs = sorted(
                (
                    r
                    for recs in records_by_file
                    for r in recs
                    if r.get("event") == "game_over"
                ),
                key=lambda r: str(r.get("timestamp") or ""),
            )
            self.assertEqual(len(all_game_overs), 2, all_game_overs)
            self.assertEqual(all_game_overs[0]["result"], "WIN")
            self.assertEqual(all_game_overs[0]["wins"], 1)
            self.assertEqual(all_game_overs[0]["losses"], 0)
            self.assertEqual(all_game_overs[1]["result"], "WIN")
            self.assertEqual(all_game_overs[1]["wins"], 2)
            self.assertEqual(all_game_overs[1]["losses"], 0)
            # Restart triggered once per genuine terminal outcome.
            start_calls = [e for e in events if e["method"] == "start"]
            self.assertEqual(len(start_calls), 2, start_calls)

    def test_stale_round_eval_without_won_flag_latched_win_suppressed(self) -> None:
        hand = _hand_cards_from_fixture()
        run1_active = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck="RED",
            stake="PURPLE",
            ante_num=9,
            round_num=23,
        )
        run1_win = _round_eval_win(won=True, ante=9, round_num=23)
        stale_unflagged = _round_eval_win(won=False, ante=9, round_num=23)
        states = [run1_active, run1_win, stale_unflagged, stale_unflagged]
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            code, combined, _events = _run_agent_sequence(
                states,
                auto_dir=auto_dir,
                max_steps=4,
            )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 1, [p.name for p in files])
            recs = _read_jsonl(files[0])
            game_overs = [r for r in recs if r.get("event") == "game_over"]
            self.assertEqual(len(game_overs), 1, game_overs)
            self.assertEqual(game_overs[0]["wins"], 1)
            self.assertEqual(game_overs[0]["losses"], 0)

    def test_stale_game_over_loss_suppressed_and_consecutive_ante1_loss_logged(self) -> None:
        hand = _hand_cards_from_fixture()
        run1_active = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck="RED",
            stake="PURPLE",
            ante_num=1,
            round_num=1,
        )
        run1_loss = _game_over_loss(deck="RED", stake="PURPLE", ante=1, round_num=1)
        run2_start = _base_gamestate(
            state="BLIND_SELECT",
            deck="RED",
            stake="PURPLE",
            ante_num=1,
            round_num=0,
            blinds=_blinds(small_status="SELECT"),
        )
        run2_active = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            deck="RED",
            stake="PURPLE",
            ante_num=1,
            round_num=1,
        )
        run2_loss = _game_over_loss(deck="RED", stake="PURPLE", ante=1, round_num=1)
        states = [
            run1_active,
            run1_loss,
            run1_loss,  # stale GAME_OVER #1
            run1_loss,  # stale GAME_OVER #2
            run2_start,
            run2_active,
            run2_loss,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            auto_dir = Path(tmp) / "live_logs"
            code, combined, _events = _run_agent_sequence(
                states,
                auto_dir=auto_dir,
                max_steps=7,
            )
            self.assertEqual(code, 0, combined)
            files = sorted(auto_dir.glob("*.jsonl"))
            self.assertEqual(len(files), 2, [p.name for p in files])
            all_game_overs = sorted(
                (
                    r
                    for p in files
                    for r in _read_jsonl(p)
                    if r.get("event") == "game_over"
                ),
                key=lambda r: str(r.get("timestamp") or ""),
            )
            self.assertEqual(len(all_game_overs), 2, all_game_overs)
            self.assertEqual(all_game_overs[0]["result"], "LOSS")
            self.assertEqual(all_game_overs[0]["losses"], 1)
            self.assertEqual(all_game_overs[0]["wins"], 0)
            self.assertEqual(all_game_overs[1]["result"], "LOSS")
            self.assertEqual(all_game_overs[1]["losses"], 2)
            self.assertEqual(all_game_overs[1]["wins"], 0)


if __name__ == "__main__":
    unittest.main()
