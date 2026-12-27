"""CPU-only tests for Rust-parity live joker reorder (Phase 2/3)."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
from balatro_fsd.schema import ActionDecision, OperationMode
from balatro_fsd.strategy.joker_reorder import (
    compute_joker_reorder,
    format_joker_reorder_log,
)
from tests.unit.test_balatrobot_adapter import (
    MockBalatrobotServer,
    _MockRPCError,
    _base_gamestate,
    _bcard,
    _hand_cards_from_fixture,
)

try:
    from balatro_fsd._native import joker_reorder_json as _native_joker_reorder
except Exception:  # pragma: no cover - lightweight env without built native
    _native_joker_reorder = None

HAS_NATIVE_REORDER = _native_joker_reorder is not None

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_cli_module():
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _joker(name: str, key: str, sort_id: int) -> dict[str, Any]:
    return _bcard(
        key,
        sort_id=sort_id,
        set_name="JOKER",
        label=name,
        cost={"sell": 5, "buy": 10},
    )


def _snapshot_for_jokers(specs: list[tuple[str, str]]) -> dict[str, Any]:
    jokers = [_joker(name, key, 100 + i) for i, (key, name) in enumerate(specs)]
    gs = _base_gamestate(
        state="SELECTING_HAND",
        hand=_hand_cards_from_fixture(),
        jokers=jokers,
    )
    snapshot, _mask = StateTranslator().translate(gs)
    return snapshot


@unittest.skipUnless(HAS_NATIVE_REORDER, "native joker_reorder_json required")
class TestLiveJokerReorderPlan(unittest.TestCase):
    def test_parity_cases_match_rust_solver_orders(self) -> None:
        cases = [
            ([("j_cavendish", "Cavendish"), ("j_joker", "Joker")], [1, 0], True),
            ([("j_joker", "Joker"), ("j_cavendish", "Cavendish")], [0, 1], False),
            (
                [
                    ("j_blueprint", "Blueprint"),
                    ("j_joker", "Joker"),
                    ("j_cavendish", "Cavendish"),
                ],
                [1, 0, 2],
                True,
            ),
            (
                [
                    ("j_joker", "Joker"),
                    ("j_cavendish", "Cavendish"),
                    ("j_brainstorm", "Brainstorm"),
                ],
                [0, 2, 1],
                True,
            ),
            (
                [
                    ("j_brainstorm", "Brainstorm"),
                    ("j_joker", "Joker"),
                    ("j_cavendish", "Cavendish"),
                ],
                [1, 0, 2],
                True,
            ),
            ([("j_joker", "Joker")], [0], False),
            (
                [
                    ("j_cavendish", "Cavendish"),
                    ("j_joker", "Joker"),
                    ("j_joker", "Joker"),
                    ("j_cavendish", "Cavendish"),
                ],
                [0, 1, 2, 3],
                False,
            ),
            ([], [], False),
        ]
        for specs, expected_order, expected_should in cases:
            snapshot = _snapshot_for_jokers(specs)
            plan = compute_joker_reorder(snapshot)
            self.assertTrue(plan["available"], plan)
            self.assertEqual(plan["target_order"], expected_order, specs)
            self.assertEqual(plan["should_rearrange"], expected_should, specs)
            self.assertLessEqual(len(plan["swaps"]), 4)
            if expected_should:
                self.assertGreater(plan["after_score"], plan["before_score"], specs)
                self.assertEqual(plan["reason"], "reordered")
                self.assertEqual(len(plan["swaps"]), 1)

    def test_reorder_log_format_and_describe_action(self) -> None:
        cli = _load_cli_module()
        snapshot = _snapshot_for_jokers(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")]
        )
        plan = compute_joker_reorder(snapshot)
        line = format_joker_reorder_log(plan)
        self.assertTrue(
            line.startswith(
                "[JOKER_REORDER] before=[Cavendish, Joker] -> after=[Joker, Cavendish] "
                "(swaps=1, est_score="
            ),
            line,
        )
        self.assertIn("->", line)
        desc = cli.describe_action(["PlayHand", [0, 1]], snapshot, joker_reorder=plan)
        self.assertEqual(desc["action_kind"], "play")
        self.assertEqual(desc["joker_reorder"]["target_order"], [1, 0])
        self.assertEqual(desc["joker_reorder_log"], line)
        self.assertTrue(desc["action_label"].startswith("Play "))

    def test_parser_auto_joker_reorder_default_and_disable(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        default = parser.parse_args(["--checkpoint", "dummy.pt"])
        self.assertTrue(default.auto_joker_reorder)
        disabled = parser.parse_args(
            ["--checkpoint", "dummy.pt", "--no-auto-joker-reorder"]
        )
        self.assertFalse(disabled.auto_joker_reorder)
        enabled = parser.parse_args(
            ["--checkpoint", "dummy.pt", "--auto-joker-reorder"]
        )
        self.assertTrue(enabled.auto_joker_reorder)


class _FakePolicy:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.obs_version = "v9_all_deck"
        self.used_ema = True

    def decide(self, *_args: Any, **_kwargs: Any) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["PlayHand", [0, 1]],
            proposals=[],
            p_win=0.5,
        )


@unittest.skipUnless(HAS_NATIVE_REORDER, "native joker_reorder_json required")
class TestLiveJokerReorderMockRPC(unittest.TestCase):
    def _run_agent(
        self,
        specs: list[tuple[str, str]],
        extra_args: list[str] | None = None,
        *,
        fail_rearrange: bool = False,
        delay_rearrange_s: float = 0.0,
        fail_play_once: bool = False,
    ) -> tuple[int, list[str], list[dict[str, Any]], list[dict[str, Any]], str, str, Path]:
        cli = _load_cli_module()
        gamestate = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            jokers=[
                _joker(name, key, 100 + i) for i, (key, name) in enumerate(specs)
            ],
        )
        rearrange_calls: list[dict[str, Any]] = []
        play_calls: list[dict[str, Any]] = []
        play_failures = {"count": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gamestate)
            if method == "rearrange":
                rearrange_calls.append(dict(params))
                if delay_rearrange_s > 0:
                    time.sleep(delay_rearrange_s)
                if fail_rearrange:
                    raise _MockRPCError(-32000, "rearrange boom", "INTERNAL_ERROR")
                return {"ok": True}
            if method == "play":
                play_calls.append(dict(params))
                if fail_play_once and play_failures["count"] == 0:
                    play_failures["count"] += 1
                    raise _MockRPCError(-32002, "play refused", "INVALID_STATE")
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log_path = Path(tmp.name) / "live.jsonl"
        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "--checkpoint",
            "unused.pt",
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
            "1",
            "--log-jsonl",
            str(log_path),
        ]
        if extra_args:
            argv.extend(extra_args)
        with (
            mock.patch("balatro_fsd.strategy.rl_policy.TokenTransformerPolicy", _FakePolicy),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = cli.run_agent(argv)
        methods = [req["method"] for req in server.requests]
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(lines)
        return (
            code,
            methods,
            rearrange_calls,
            play_calls,
            stdout.getvalue(),
            stderr.getvalue(),
            log_path,
        )

    def test_rearrange_rpc_before_play_with_zero_based_permutation(self) -> None:
        code, methods, rearranges, plays, out, err, log_path = self._run_agent(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "gamestate", "rearrange", "play"])
        self.assertEqual(rearranges, [{"jokers": [1, 0]}])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn(
            "[JOKER_REORDER] before=[Cavendish, Joker] -> after=[Joker, Cavendish] "
            "(swaps=1, est_score=",
            out,
        )
        self.assertIn('"joker_reorders_attempted":1', out)
        self.assertIn('"joker_reorders_succeeded":1', out)
        line = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(line["commands"][0]["method"], "rearrange")
        self.assertEqual(line["commands"][0]["params"], {"jokers": [1, 0]})
        self.assertEqual(line["commands"][1]["method"], "play")
        self.assertEqual(line["joker_reorder"]["target_order"], [1, 0])
        self.assertEqual(line["joker_reorder_counters"]["joker_reorders_succeeded"], 1)

    def test_no_rearrange_when_already_optimal_or_few_jokers(self) -> None:
        for specs in (
            [("j_joker", "Joker"), ("j_cavendish", "Cavendish")],
            [("j_joker", "Joker")],
            [],
        ):
            code, methods, rearranges, plays, out, err, log_path = self._run_agent(specs)
            self.assertEqual(code, 0, err)
            self.assertEqual(methods, ["health", "gamestate", "play"], specs)
            self.assertEqual(rearranges, [])
            self.assertEqual(plays, [{"cards": [0, 1]}])
            self.assertIn('"joker_reorders_noop":1', out)
            self.assertIn('"joker_reorders_attempted":0', out)
            line = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertFalse(line["joker_reorder"]["should_rearrange"])

    def test_no_auto_joker_reorder_disables_rpc(self) -> None:
        code, methods, rearranges, plays, out, err, _lp = self._run_agent(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")],
            ["--no-auto-joker-reorder"],
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "gamestate", "play"])
        self.assertEqual(rearranges, [])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn('"joker_reorders_attempted":0', out)

    def test_rearrange_rpc_error_falls_back_to_play(self) -> None:
        code, methods, rearranges, plays, out, err, log_path = self._run_agent(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")],
            fail_rearrange=True,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "gamestate", "rearrange", "play"])
        self.assertEqual(rearranges, [{"jokers": [1, 0]}])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn("joker rearrange refused", err)
        self.assertIn('"joker_reorders_attempted":1', out)
        self.assertIn('"joker_reorders_succeeded":0', out)
        self.assertIn('"joker_reorders_failed":1', out)
        line = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(line["error"], None)
        self.assertEqual(line["joker_reorder_counters"]["joker_reorders_failed"], 1)

    def test_rearrange_timeout_falls_back_to_play(self) -> None:
        code, methods, rearranges, plays, out, err, _lp = self._run_agent(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")],
            ["--timeout-s", "0.15"],
            delay_rearrange_s=0.5,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "gamestate", "rearrange", "play"])
        self.assertEqual(rearranges, [{"jokers": [1, 0]}])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn("joker rearrange transport/protocol failed", err)
        self.assertIn('"joker_reorders_failed":1', out)

    def test_max_one_rearrange_per_state_on_play_refusal_retry(self) -> None:
        code, methods, rearranges, plays, out, err, _lp = self._run_agent(
            [("j_cavendish", "Cavendish"), ("j_joker", "Joker")],
            fail_play_once=True,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods.count("rearrange"), 1)
        self.assertEqual(len(rearranges), 1)
        self.assertGreaterEqual(len(plays), 1)
        self.assertIn('"joker_reorders_attempted":1', out)
        self.assertIn('"joker_reorders_succeeded":1', out)
