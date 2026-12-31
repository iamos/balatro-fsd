"""CPU-only tests for live played-card reorder before PlayHand.

Covers the Rust ``_native`` physics scorer path through
``compute_hand_reorder`` and the live agent ``rearrange(kind="hand")``
pre-PlayHand integration, including fail-safe fallback to the original order.
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.schema import ActionDecision, OperationMode
from balatro_fsd.strategy import hand_reorder
from balatro_fsd.strategy.hand_reorder import (
    MAX_HAND_REORDER_EVALUATIONS,
    apply_joker_order_to_player_view,
    compute_hand_reorder,
    format_hand_reorder_log,
)
from tests.unit.test_balatrobot_adapter import MockBalatrobotServer, _MockRPCError
from tests.unit.test_exporter_playhand_stall_fix import (
    _FakeReceiver,
    _make_selecting_hand_view,
)

try:
    from balatro_fsd import _native as _native_mod
except Exception:  # pragma: no cover - environment dependent
    _native_mod = None

HAS_NATIVE_HAND_SCORE = callable(
    getattr(_native_mod, "score_hand_subset_from_player_view_json", None)
)

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

SUIT_LETTER = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
RANK_LETTER = {
    "Ace": "A",
    "King": "K",
    "Queen": "Q",
    "Jack": "J",
    "10": "T",
}


def _load_cli_module():
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _card_spec(
    rank: str,
    suit: str,
    key: str = "c_base",
    ability: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {"rank": rank, "suit": suit, "key": key, "ability": ability or {}}


def _make_player_view(
    cards: list[dict[str, Any]],
    *,
    jokers: tuple[str, ...] = (),
    state_epoch: int = 1,
) -> dict[str, Any]:
    view = _make_selecting_hand_view(
        joker_keys=jokers,
        consumable_keys=(),
        state_epoch=state_epoch,
    )
    template = copy.deepcopy(view["hand"][0])
    view["hand"] = []
    for idx, spec in enumerate(cards):
        card = copy.deepcopy(template)
        rank = str(spec["rank"])
        suit = str(spec["suit"])
        key = str(spec.get("key") or "c_base")
        card["id"] = idx + 1
        card["key"] = key
        card["kind"] = "playing"
        card["front"] = f"{SUIT_LETTER[suit]}_{RANK_LETTER.get(rank, rank)}"
        card["suit"] = suit
        card["rank"] = rank
        card["face_down"] = False
        card["debuff"] = False
        ability = copy.deepcopy(template.get("ability") or {})
        ability.update(copy.deepcopy(spec.get("ability") or {}))
        card["ability"] = ability
        view["hand"].append(card)
    hand_by_pos = {(c["suit"], c["rank"]): c for c in view["hand"]}
    for entry in view["deck"]:
        entry["remaining"] = True
        entry["key"] = "c_base"
    for entry in view["deck"]:
        matched = hand_by_pos.get((entry["suit"], entry["rank"]))
        if matched is not None:
            entry["key"] = matched["key"]
            entry["remaining"] = False
    view["deck_size"] = sum(1 for entry in view["deck"] if entry["remaining"])
    for joker in view.get("jokers") or []:
        key = str(joker.get("key") or "")
        ability = copy.deepcopy(joker.get("ability") or {})
        if key == "j_cavendish":
            ability["extra"] = {"Xmult": 3.0, "odds": 1000.0}
        elif key == "j_joker":
            ability["mult"] = 4.0
        joker["ability"] = ability
    view["fsd_meta"]["hand_cards_n"] = len(view["hand"])
    view["fsd_meta"]["joker_cards_n"] = len(view["jokers"])
    return view


def _mult_glass_pair() -> list[dict[str, Any]]:
    return [
        _card_spec("Ace", "Hearts", "m_glass", {"x_mult": 2.0}),
        _card_spec("Ace", "Spades", "m_mult", {"mult": 4.0}),
        _card_spec("King", "Hearts"),
    ]


def _seven_card_noncontiguous_hand() -> list[dict[str, Any]]:
    return [
        _card_spec("King", "Hearts"),
        _card_spec("Ace", "Hearts", "m_glass", {"x_mult": 2.0}),
        _card_spec("Queen", "Hearts"),
        _card_spec("Jack", "Hearts"),
        _card_spec("Ace", "Spades", "m_mult", {"mult": 4.0}),
        _card_spec("10", "Hearts"),
        _card_spec("King", "Spades"),
    ]


def _minimal_view(cards: list[dict[str, Any]]) -> dict[str, Any]:
    return {"phase": "selecting_hand", "hand": cards}


def _minimal_card(key: str, rank: str = "Ace", suit: str = "Hearts") -> dict[str, Any]:
    return {
        "key": key,
        "front": f"{SUIT_LETTER[suit]}_{RANK_LETTER.get(rank, rank)}",
        "suit": suit,
        "rank": rank,
        "edition": None,
        "seal": None,
        "debuff": False,
        "face_down": False,
        "ability": {"mult": 0, "x_mult": 1},
    }


class _FakePolicy:
    def __init__(self, action: list[Any], *_args: Any, **_kwargs: Any) -> None:
        self.action = action
        self.obs_version = "v9_all_deck"
        self.used_ema = True

    def decide(self, *_args: Any, **_kwargs: Any) -> ActionDecision:
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=copy.deepcopy(self.action),
            proposals=[],
            p_win=0.5,
        )


class TestLiveCardReorderModule(unittest.TestCase):
    def test_fewer_than_two_and_uniform_cards_are_immediate_noop(self) -> None:
        scorer = mock.Mock(side_effect=AssertionError("scorer must not be called"))
        single = compute_hand_reorder(
            _minimal_view([_minimal_card("c_base")]), [0], scorer=scorer
        )
        self.assertEqual(single["reason"], "noop_few_cards")
        self.assertFalse(single["should_rearrange"])
        self.assertEqual(single["evaluations"], 0)
        uniform_cards = [
            _minimal_card("m_mult"),
            _minimal_card("m_mult"),
            _minimal_card("m_mult"),
        ]
        uniform = compute_hand_reorder(
            _minimal_view(uniform_cards), [0, 1, 2], scorer=scorer
        )
        self.assertTrue(uniform["available"])
        self.assertEqual(uniform["reason"], "noop_uniform_cards")
        self.assertFalse(uniform["should_rearrange"])
        self.assertEqual(uniform["evaluations"], 0)
        scorer.assert_not_called()

    def test_tie_keeps_original_order(self) -> None:
        calls: list[list[int]] = []

        def scorer(_json: str, indices: list[int]) -> float:
            calls.append(list(indices))
            return 42.0

        view = _minimal_view(
            [_minimal_card("c_base", "Ace", "Hearts"), _minimal_card("c_base", "King", "Spades")]
        )
        plan = compute_hand_reorder(view, [0, 1], scorer=scorer)
        self.assertTrue(plan["available"])
        self.assertFalse(plan["should_rearrange"])
        self.assertEqual(plan["target_order"], [0, 1])
        self.assertEqual(plan["before_score"], 42.0)
        self.assertEqual(plan["after_score"], 42.0)
        self.assertEqual(plan["score_gain"], 0.0)
        self.assertEqual(plan["reason"], "noop_optimal")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], [0, 1])
        self.assertEqual(calls[1], [0, 1])

    def test_duplicate_cards_dedup_permutations(self) -> None:
        calls: list[str] = []

        def scorer(view_json: str, _indices: list[int]) -> float:
            calls.append(view_json)
            return 1.0

        view = _minimal_view(
            [
                _minimal_card("m_mult", "Ace", "Hearts"),
                _minimal_card("m_mult", "Ace", "Hearts"),
                _minimal_card("m_glass", "King", "Spades"),
            ]
        )
        plan = compute_hand_reorder(view, [0, 1, 2], scorer=scorer)
        # AAB has exactly 3 distinct signature permutations including current.
        self.assertEqual(plan["evaluations"], 3)
        self.assertEqual(len(calls), 3)
        self.assertFalse(plan["should_rearrange"])

    def test_evaluation_cap_bounds_search(self) -> None:
        calls: list[str] = []

        def scorer(view_json: str, _indices: list[int]) -> float:
            calls.append(view_json)
            return 1.0

        view = _minimal_view(
            [
                _minimal_card("m_mult", "Ace", "Hearts"),
                _minimal_card("m_glass", "King", "Hearts"),
                _minimal_card("m_bonus", "Queen", "Hearts"),
                _minimal_card("m_wild", "Jack", "Hearts"),
                _minimal_card("m_steel", "10", "Hearts"),
            ]
        )
        capped = compute_hand_reorder(
            view, [0, 1, 2, 3, 4], max_evaluations=7, scorer=scorer
        )
        self.assertEqual(capped["evaluations"], 7)
        self.assertEqual(len(calls), 7)
        calls.clear()
        full = compute_hand_reorder(
            view,
            [0, 1, 2, 3, 4],
            max_evaluations=MAX_HAND_REORDER_EVALUATIONS,
            scorer=scorer,
        )
        self.assertLessEqual(MAX_HAND_REORDER_EVALUATIONS, 120)
        self.assertEqual(full["evaluations"], 120)
        self.assertEqual(len(calls), 120)

    def test_native_exception_returns_unavailable_without_raising(self) -> None:
        view = _minimal_view(
            [
                _minimal_card("m_glass", "Ace", "Hearts"),
                _minimal_card("m_mult", "Ace", "Spades"),
            ]
        )
        with mock.patch.object(
            hand_reorder,
            "_native_score_subset",
            side_effect=RuntimeError("native boom"),
        ):
            plan = compute_hand_reorder(view, [0, 1])
        self.assertFalse(plan["available"])
        self.assertFalse(plan["should_rearrange"])
        self.assertIn("RuntimeError: native boom", str(plan["error"]))
        self.assertEqual(plan["target_order"], [0, 1])

    def test_apply_joker_order_to_player_view_copies_and_validates(self) -> None:
        view = {
            "phase": "selecting_hand",
            "hand": [],
            "jokers": [{"key": "j_a"}, {"key": "j_b"}, {"key": "j_c"}],
        }
        reordered = apply_joker_order_to_player_view(view, [2, 0, 1])
        self.assertIsNotNone(reordered)
        assert reordered is not None
        self.assertEqual(
            [j["key"] for j in reordered["jokers"]], ["j_c", "j_a", "j_b"]
        )
        self.assertEqual(
            [j["key"] for j in view["jokers"]], ["j_a", "j_b", "j_c"]
        )
        self.assertIsNone(apply_joker_order_to_player_view(view, [0, 0, 1]))
        self.assertIsNone(apply_joker_order_to_player_view(None, [0]))


class TestLiveCardReorderParser(unittest.TestCase):
    def test_parser_auto_card_reorder_default_and_disable(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        default = parser.parse_args(["--checkpoint", "dummy.pt"])
        self.assertTrue(default.auto_card_reorder)
        self.assertTrue(default.auto_joker_reorder)
        disabled = parser.parse_args(
            ["--checkpoint", "dummy.pt", "--no-auto-card-reorder"]
        )
        self.assertFalse(disabled.auto_card_reorder)
        self.assertTrue(disabled.auto_joker_reorder)
        joker_off = parser.parse_args(
            ["--checkpoint", "dummy.pt", "--no-auto-joker-reorder"]
        )
        self.assertFalse(joker_off.auto_joker_reorder)
        enabled = parser.parse_args(
            ["--checkpoint", "dummy.pt", "--auto-card-reorder"]
        )
        self.assertTrue(enabled.auto_card_reorder)


@unittest.skipUnless(
    HAS_NATIVE_HAND_SCORE, "native score_hand_subset_from_player_view_json required"
)
class TestLiveCardReorderNative(unittest.TestCase):
    def test_mult_glass_ordering_increases_score_with_exact_hand_order(self) -> None:
        view = _make_player_view(_mult_glass_pair())
        plan = compute_hand_reorder(view, [0, 1])
        self.assertTrue(plan["available"], plan)
        self.assertTrue(plan["should_rearrange"], plan)
        self.assertEqual(plan["target_order"], [1, 0, 2])
        self.assertEqual(plan["before_score"], 256.0)
        self.assertEqual(plan["after_score"], 384.0)
        self.assertEqual(plan["score_gain"], 128.0)
        self.assertIn("[HAND_REORDER] cards=[0, 1] -> [1, 0]", format_hand_reorder_log(plan))
        reordered = copy.deepcopy(view)
        reordered["hand"] = [view["hand"][i] for i in plan["target_order"]]
        after_json = json.dumps(reordered)
        self.assertEqual(
            json.loads(
                _native_mod.score_hand_subset_from_player_view_json(after_json, [0, 1])
            )["score"],
            384.0,
        )

    def test_noncontiguous_slots_keep_play_indices_valid(self) -> None:
        view = _make_player_view(_seven_card_noncontiguous_hand())
        selected = [1, 4, 6]
        plan = compute_hand_reorder(view, selected)
        self.assertTrue(plan["available"], plan)
        self.assertTrue(plan["should_rearrange"], plan)
        self.assertEqual(plan["target_order"], [0, 4, 2, 3, 1, 5, 6])
        self.assertEqual(plan["selected_indices"], selected)
        self.assertEqual(plan["before_score"], 256.0)
        self.assertEqual(plan["after_score"], 384.0)
        target = plan["target_order"]
        for slot in (0, 2, 3, 5):
            self.assertEqual(target[slot], slot)
        reordered = copy.deepcopy(view)
        reordered["hand"] = [view["hand"][i] for i in target]
        self.assertEqual(
            [reordered["hand"][i]["key"] for i in selected],
            ["m_mult", "m_glass", "c_base"],
        )
        after_json = json.dumps(reordered)
        after = json.loads(
            _native_mod.score_hand_subset_from_player_view_json(after_json, selected)
        )
        self.assertEqual(after["score"], plan["after_score"])

    def _malformed_castle_view(self, mode: str) -> dict[str, Any]:
        view = _make_player_view(_mult_glass_pair(), jokers=("j_castle",))
        ability = view["jokers"][0]["ability"]
        if mode == "none":
            ability["extra"] = None
        elif mode == "missing":
            ability.pop("extra", None)
        elif mode == "malformed":
            ability["extra"] = {"chip_mod": 3.0, "chips": None}
        elif mode == "numeric":
            ability["extra"] = 5.0
        elif mode == "inf":
            ability["extra"] = {"$f": "inf"}
        else:  # pragma: no cover - test helper guard
            raise AssertionError(mode)
        return view

    def test_malformed_joker_extra_is_sanitized_with_real_native(self) -> None:
        baseline_view = self._malformed_castle_view("none")
        baseline_view["jokers"][0]["ability"]["extra"] = {
            "chip_mod": 3.0,
            "chips": 0.0,
        }
        expected = compute_hand_reorder(baseline_view, [0, 1])
        self.assertTrue(expected["available"], expected)
        self.assertTrue(expected["should_rearrange"], expected)
        self.assertEqual(expected["target_order"], [1, 0, 2])
        self.assertEqual(expected["before_score"], 256.0)
        self.assertEqual(expected["after_score"], 384.0)
        for mode in ("none", "missing", "malformed", "numeric", "inf"):
            view = self._malformed_castle_view(mode)
            plan = compute_hand_reorder(view, [0, 1])
            self.assertTrue(plan["available"], f"{mode}: {plan}")
            self.assertIsNone(plan["error"], mode)
            self.assertEqual(plan["reason"], "reordered", mode)
            self.assertTrue(plan["should_rearrange"], mode)
            self.assertEqual(plan["target_order"], [1, 0, 2], mode)
            self.assertEqual(plan["before_score"], 256.0, mode)
            self.assertEqual(plan["after_score"], 384.0, mode)
            self.assertEqual(plan["score_gain"], 128.0, mode)
            self.assertEqual(plan, expected, mode)

    def test_agent_sanitizes_malformed_joker_extra_and_rearranges(self) -> None:
        base_view = _make_player_view(_mult_glass_pair(), jokers=("j_castle",))
        base_view["jokers"][0]["ability"]["extra"] = {
            "chip_mod": 3.0,
            "chips": 0.0,
        }
        for mode in ("none", "missing", "malformed", "numeric", "inf"):
            malformed_view = self._malformed_castle_view(mode)
            code, methods, rearranges, plays, out, err, lines = self._run_agent(
                base_view,
                ["PlayHand", [0, 1]],
                player_view_override=malformed_view,
            )
            self.assertEqual(code, 0, f"{mode}: {err}")
            self.assertEqual(methods, ["health", "rearrange", "play"], mode)
            self.assertEqual(rearranges, [{"hand": [1, 0, 2]}], mode)
            self.assertEqual(plays, [{"cards": [0, 1]}], mode)
            self.assertNotIn("hand reorder solver unavailable", err, mode)
            self.assertNotIn("PanicException", err, mode)
            self.assertIn("[HAND_REORDER] cards=[0, 1] -> [1, 0]", out, mode)
            step_rows = [row for row in lines if row.get("action")]
            self.assertEqual(len(step_rows), 1, mode)
            row = step_rows[0]
            self.assertIsNone(row["error"], mode)
            self.assertTrue(row["hand_reorder"]["available"], mode)
            self.assertTrue(row["hand_reorder"]["should_rearrange"], mode)
            self.assertEqual(
                row["hand_reorder"]["target_order"], [1, 0, 2], mode
            )
            self.assertEqual(
                row["hand_reorder_counters"]["hand_reorders_failed"], 0, mode
            )
            self.assertEqual(
                row["hand_reorder_counters"]["hand_reorders_succeeded"], 1, mode
            )

    def test_agent_joker_rearrange_failure_skips_hand_rearrange(self) -> None:
        view = _make_player_view(
            _mult_glass_pair(),
            jokers=("j_cavendish", "j_joker"),
        )
        code, methods, rearranges, plays, _out, err, lines = self._run_agent(
            view,
            ["PlayHand", [0, 1]],
            rearrange_joker_fail=True,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "rearrange", "play"])
        self.assertEqual(rearranges, [{"jokers": [1, 0]}])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn("joker rearrange refused", err)
        self.assertIn("skipping hand rearrange", err)
        step_rows = [row for row in lines if row.get("action")]
        self.assertIsNone(step_rows[0]["error"])
        self.assertEqual(step_rows[0]["joker_reorder_counters"]["joker_reorders_failed"], 1)
        self.assertEqual(step_rows[0]["hand_reorder_counters"]["hand_reorders_failed"], 1)

    def test_real_tie_is_noop(self) -> None:
        view = _make_player_view(
            [
                _card_spec("Ace", "Hearts"),
                _card_spec("King", "Spades"),
            ]
        )
        plan = compute_hand_reorder(view, [0, 1])
        self.assertTrue(plan["available"], plan)
        self.assertFalse(plan["should_rearrange"], plan)
        self.assertEqual(plan["target_order"], [0, 1])

    def _run_agent(
        self,
        view: dict[str, Any],
        action: list[Any],
        *,
        extra_args: list[str] | None = None,
        rearrange_hand_fail: bool = False,
        rearrange_joker_fail: bool = False,
        player_view_override: dict[str, Any] | None = None,
        compute_hand_patch: Any | None = None,
    ) -> tuple[
        int,
        list[str],
        list[dict[str, Any]],
        list[dict[str, Any]],
        str,
        str,
        list[dict[str, Any]],
    ]:
        cli = _load_cli_module()
        rearrange_calls: list[dict[str, Any]] = []
        play_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return {
                    "state": "SELECTING_HAND",
                    "ante_num": 1,
                    "round_num": 1,
                    "dollars": 4,
                    "chips": 0,
                    "round": {"hands_left": 4, "discards_left": 3, "chips": 0},
                    "blinds": {
                        "small": {"name": "Small Blind", "status": "SELECT", "score": 300}
                    },
                    "hand": {"cards": []},
                    "jokers": {"cards": []},
                    "consumeables": {"cards": []},
                }
            if method == "rearrange":
                rearrange_calls.append(dict(params))
                if rearrange_hand_fail and "hand" in params:
                    raise _MockRPCError(
                        -32000, "hand rearrange boom", "INTERNAL_ERROR"
                    )
                if rearrange_joker_fail and "jokers" in params:
                    raise _MockRPCError(
                        -32000, "joker rearrange boom", "INTERNAL_ERROR"
                    )
                return {"ok": True}
            if method == "play":
                play_calls.append(dict(params))
                return {"ok": True}
            raise _MockRPCError(-32601, f"unknown method {method}", "BAD_REQUEST")

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log_path = Path(tmp.name) / "live.jsonl"
        receiver = _FakeReceiver([copy.deepcopy(view), copy.deepcopy(view)], alive=True)
        orig_source_cls = cli.LiveStateSource

        def _make_source(**kwargs: Any) -> Any:
            kwargs["receiver_factory"] = lambda _cfg: receiver
            kwargs["validate_exporter_freshness"] = False
            source = orig_source_cls(**kwargs)
            if player_view_override is not None:
                orig_fetch = source.fetch

                def _fetch_with_override() -> Any:
                    sample = orig_fetch()
                    if sample is not None:
                        return replace(
                            sample,
                            player_view=copy.deepcopy(player_view_override),
                        )
                    return sample

                source.fetch = _fetch_with_override
            return source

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
            "--state-source",
            "exporter",
            "--exporter-port",
            "47830",
            "--exporter-receive-timeout-s",
            "1.0",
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
            mock.patch(
                "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                lambda *_a, **_kw: _FakePolicy(action),
            ),
            mock.patch.object(cli, "LiveStateSource", _make_source),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            if compute_hand_patch is not None:
                with mock.patch.object(cli, "compute_hand_reorder", compute_hand_patch):
                    code = cli.run_agent(argv)
            else:
                code = cli.run_agent(argv)
        methods = [req["method"] for req in server.requests]
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return (
            code,
            methods,
            rearrange_calls,
            play_calls,
            stdout.getvalue(),
            stderr.getvalue(),
            lines,
        )

    def test_agent_applies_hand_rearrange_preserving_noncontiguous_play_indices(
        self,
    ) -> None:
        view = _make_player_view(_seven_card_noncontiguous_hand())
        code, methods, rearranges, plays, out, err, lines = self._run_agent(
            view, ["PlayHand", [1, 4, 6]]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "rearrange", "play"])
        self.assertEqual(rearranges, [{"hand": [0, 4, 2, 3, 1, 5, 6]}])
        self.assertEqual(plays, [{"cards": [1, 4, 6]}])
        self.assertIn("[HAND_REORDER] cards=[1, 4, 6] -> [4, 1, 6]", out)
        self.assertIn('"hand_reorders_attempted":1', out)
        self.assertIn('"hand_reorders_succeeded":1', out)
        step_rows = [row for row in lines if row.get("action")]
        self.assertEqual(len(step_rows), 1, lines)
        row = step_rows[0]
        self.assertEqual(row["commands"][0]["method"], "rearrange")
        self.assertEqual(
            row["commands"][0]["params"], {"hand": [0, 4, 2, 3, 1, 5, 6]}
        )
        self.assertEqual(row["commands"][1]["method"], "play")
        self.assertEqual(row["commands"][1]["params"], {"cards": [1, 4, 6]})
        self.assertEqual(row["hand_reorder"]["target_order"], [0, 4, 2, 3, 1, 5, 6])
        self.assertEqual(row["hand_reorder"]["score_gain"], 128.0)
        self.assertEqual(row["hand_reorder_counters"]["hand_reorders_succeeded"], 1)
        self.assertIsNone(row["error"])

    def test_agent_tie_sends_zero_rearrange_rpc(self) -> None:
        view = _make_player_view(
            [
                _card_spec("Ace", "Hearts"),
                _card_spec("King", "Spades"),
            ]
        )
        code, methods, rearranges, plays, out, err, lines = self._run_agent(
            view, ["PlayHand", [0, 1]]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "play"])
        self.assertEqual(rearranges, [])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn('"hand_reorders_noop":1', out)
        self.assertIn('"hand_reorders_attempted":0', out)
        step_rows = [row for row in lines if row.get("action")]
        self.assertFalse(step_rows[0]["hand_reorder"]["should_rearrange"])

    def test_agent_rearrange_rpc_failure_continues_original_play(self) -> None:
        view = _make_player_view(_mult_glass_pair())
        code, methods, rearranges, plays, _out, err, lines = self._run_agent(
            view,
            ["PlayHand", [0, 1]],
            rearrange_hand_fail=True,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "rearrange", "play"])
        self.assertEqual(rearranges, [{"hand": [1, 0, 2]}])
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertIn("hand rearrange refused", err)
        self.assertIn("non-fatal, continuing PlayHand", err)
        self.assertIn('"hand_reorders_attempted":1', _out)
        self.assertIn('"hand_reorders_succeeded":0', _out)
        self.assertIn('"hand_reorders_failed":1', _out)
        step_rows = [row for row in lines if row.get("action")]
        self.assertIsNone(step_rows[0]["error"])
        self.assertEqual(step_rows[0]["hand_reorder_counters"]["hand_reorders_failed"], 1)

    def test_agent_no_auto_card_reorder_disables_hand_rearrange(self) -> None:
        view = _make_player_view(_mult_glass_pair())
        code, methods, rearranges, plays, _out, err, _lines = self._run_agent(
            view,
            ["PlayHand", [0, 1]],
            extra_args=["--no-auto-card-reorder"],
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(methods, ["health", "play"])
        self.assertEqual(rearranges, [])
        self.assertEqual(plays, [{"cards": [0, 1]}])

    def test_agent_uses_updated_joker_order_for_card_reorder_view(self) -> None:
        view = _make_player_view(
            _mult_glass_pair(),
            jokers=("j_cavendish", "j_joker"),
        )
        captured_jokers: list[list[str]] = []

        def capture_compute(player_view: Any, selected: Any, **_kwargs: Any):
            assert isinstance(player_view, dict)
            captured_jokers.append(
                [str(j.get("key")) for j in player_view.get("jokers") or []]
            )
            return {
                "available": True,
                "error": None,
                "reason": "reordered",
                "selected_indices": [0, 1],
                "target_order": [1, 0, 2],
                "before_score": 1.0,
                "after_score": 2.0,
                "score_gain": 1.0,
                "evaluations": 2,
                "improved": True,
                "should_rearrange": True,
            }

        code, methods, rearranges, plays, _out, err, _lines = self._run_agent(
            view,
            ["PlayHand", [0, 1]],
            compute_hand_patch=capture_compute,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(captured_jokers, [["j_joker", "j_cavendish"]])
        self.assertEqual(
            rearranges, [{"jokers": [1, 0]}, {"hand": [1, 0, 2]}]
        )
        self.assertEqual(plays, [{"cards": [0, 1]}])
        self.assertEqual(methods[-1], "play")


if __name__ == "__main__":
    unittest.main()
