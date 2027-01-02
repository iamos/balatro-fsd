"""Regression tests for post-PlayHand / SellCard / UseConsumable 3.0s stall fix.

Covers:
1. PlayHand ~4s action_rpc where BalatroFSD_Exporter pushes the post-action
   SELECTING_HAND frame during the RPC (direct return AND ack-timeout reconcile
   loop draining the frame without observing it on ActionBarrierFSM).
2. SellCard and UseConsumable inside selecting_hand (immediate commit on
   post-action frame + fast bounded <1.0s recovery if frame is missing).
3. Stale pre-action frame rejection (26d5a56 non-regression) in both
   ActionBarrierFSM and LiveStateSource.fetch().
4. Exporter sends no frame at all after action_rpc returns with
   commit_timeout_s=3.0 -> bounded fallback recovery completes in <1.0s.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState
from balatro_fsd.bridge.balatrobot_adapter import BalatroBotTransportError
from balatro_fsd.bridge.live_state_source import (
    EXPORTER_POST_RPC_COMMIT_TIMEOUT_S,
    STATE_SOURCE_BALATROBOT,
    STATE_SOURCE_EXPORTER,
    LiveStateSource,
)
from balatro_fsd.schema import ActionDecision, OperationMode


def _load_agent_module() -> Any:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_balatrobot_agent.py"
    spec = importlib.util.spec_from_file_location(
        "run_balatrobot_agent_stall_fix_test", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_FIXTURE_SHOP = (
    Path(__file__).resolve().parents[1] / "fixtures" / "player_view" / "player_view_shop.json"
)


def _make_selecting_hand_view(
    *,
    hands_left: int = 4,
    discards_left: int = 3,
    dollars: int = 4,
    chips: int = 0,
    joker_keys: tuple[str, ...] = ("j_joker",),
    consumable_keys: tuple[str, ...] = ("c_mercury",),
    state_epoch: int = 1,
    phase_ready: bool = True,
    anim_idle: bool = True,
    state_fingerprint: str | None = None,
) -> dict[str, Any]:
    view = json.loads(_FIXTURE_SHOP.read_text(encoding="utf-8"))
    shop_jokers = list((view.get("shop") or {}).get("jokers") or [])
    card_template = copy.deepcopy(shop_jokers[0]) if shop_jokers else {}
    view["phase"] = "selecting_hand"
    view["shop"] = None
    view["pack"] = None
    view["game"]["ante"] = 1
    view["game"]["round"] = 1
    view["game"]["dollars"] = dollars
    view["game"]["chips"] = chips
    view["game"]["skips"] = 0
    view["current_round"]["hands_left"] = hands_left
    view["current_round"]["discards_left"] = discards_left
    view["current_round"]["hands_played"] = 4 - hands_left
    view["current_round"]["discards_used"] = 3 - discards_left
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
    view["hand"] = []
    for i, rank in enumerate(("A", "K", "Q", "J", "9")):
        hc = copy.deepcopy(card_template)
        hc["id"] = i + 1
        hc["key"] = "c_base"
        hc["kind"] = "playing"
        hc["front"] = f"H_{rank}"
        hc["suit"] = "Hearts"
        hc["rank"] = rank
        hc["face_down"] = False
        hc["sellable"] = False
        view["hand"].append(hc)
    view["jokers"] = []
    for i, key in enumerate(joker_keys):
        jc = copy.deepcopy(card_template)
        jc["id"] = 100 + i
        jc["key"] = key
        jc["kind"] = "joker"
        jc["front"] = None
        jc["suit"] = None
        jc["rank"] = None
        jc["face_down"] = False
        jc["sellable"] = True
        jc["sell_cost"] = 2
        view["jokers"].append(jc)
    view["consumables"] = []
    for i, key in enumerate(consumable_keys):
        cc = copy.deepcopy(card_template)
        cc["id"] = 200 + i
        cc["key"] = key
        cc["kind"] = "planet"
        cc["front"] = None
        cc["suit"] = None
        cc["rank"] = None
        cc["face_down"] = False
        cc["sellable"] = True
        cc["sell_cost"] = 1
        view["consumables"].append(cc)
    fp = state_fingerprint or (
        f"fp-h{hands_left}-d{discards_left}-m{dollars}-c{chips}"
        f"-j{len(joker_keys)}-u{len(consumable_keys)}"
    )
    view["fsd_meta"] = {
        "state_epoch": state_epoch,
        "phase_ready": phase_ready,
        "anim_idle": anim_idle,
        "state_complete": True,
        "controller_locked": False,
        "queues_pending_n": 0,
        "hand_cards_n": len(view["hand"]),
        "joker_cards_n": len(view["jokers"]),
        "state_fingerprint": fp,
        "board_fingerprint": fp,
    }
    return view


class _FakeReceiver:
    def __init__(self, frames: list[dict[str, Any] | None], *, alive: bool = True) -> None:
        self._frames = list(frames)
        self._alive = alive
        self.last_source = "tcp"
        self.last_recv_timing: dict[str, Any] = {}
        self.timeouts: list[float] = []
        self.port = 47830

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    def prune_disconnected_clients(self) -> int:
        return 1 if self._alive else 0

    def last_frame_age_s(self) -> float:
        return 0.05

    def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
        self.timeouts.append(float(timeout))
        if not self._frames:
            if timeout > 0.0:
                time.sleep(min(timeout, 0.25))
            self.last_recv_timing = {
                "recv_wait_ms": round(timeout * 1000.0, 3),
                "json_parse_ms": 0.0,
                "source": "tcp",
            }
            return None
        frame = self._frames.pop(0)
        self.last_recv_timing = {
            "recv_wait_ms": 0.01,
            "json_parse_ms": 0.02,
            "source": "tcp",
        }
        if frame is None and timeout > 0.0:
            time.sleep(min(timeout, 0.25))
        return copy.deepcopy(frame) if frame is not None else None


class _FakeRpcClient:
    def __init__(self, gamestate_payload: dict[str, Any]) -> None:
        self._gamestate = gamestate_payload
        self.calls: list[tuple[str, Any]] = []
        self.timeout = 30.0

    def gamestate(self) -> dict[str, Any]:
        self.calls.append(("gamestate", None))
        return copy.deepcopy(self._gamestate)


class ExporterPlayHandStallFixTest(unittest.TestCase):
    def test_playhand_4s_rpc_with_post_action_frame_accepts_immediately(self) -> None:
        class _Clock:
            def __init__(self) -> None:
                self.t = 50.0

            def __call__(self) -> float:
                return self.t

        clock = _Clock()
        barrier = ActionBarrierFSM(commit_timeout_s=3.0, settle_timeout_s=5.0, clock=clock)
        post_view = _make_selecting_hand_view(hands_left=3, chips=120, state_epoch=2)
        receiver = _FakeReceiver([post_view], alive=True)
        client = _FakeRpcClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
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
            {"phase": "selecting_hand", "hands_left": 4, "chips": 0},
            {"state_epoch": 1, "phase_ready": True, "state_fingerprint": "pre"},
        )
        clock.t = 54.0  # Simulate 4.0s blocking play RPC animation.
        barrier.mark_dispatched()

        t0 = time.monotonic()
        sample = source.fetch()
        elapsed_s = time.monotonic() - t0

        self.assertLess(elapsed_s, 0.25)
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertEqual(sample.snapshot["hands_left"], 3)
        self.assertEqual(barrier.state, BarrierState.IDLE_READY)
        self.assertEqual(client.calls, [])

    def test_sell_card_and_use_consumable_immediate_commit_and_aliases(self) -> None:
        # Both with exporter metadata and without metadata (RPC recovery path).
        for action_kind, pre_obs, post_obs in (
            (
                "SellCard",
                {"phase": "selecting_hand", "jokers": [{"key": "j_joker"}], "dollars": 4},
                {"phase": "selecting_hand", "jokers": [], "dollars": 6},
            ),
            (
                "UseConsumable",
                {"phase": "selecting_hand", "consumables": [{"key": "c_mercury"}]},
                {"phase": "selecting_hand", "consumables": []},
            ),
            (
                "SwapJokersLeft",
                {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
                {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
            ),
            (
                "SwapJokersRight",
                {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
                {"phase": "selecting_hand", "jokers": [{"key": "j_a"}, {"key": "j_b"}]},
            ),
        ):
            with self.subTest(action_kind=action_kind, with_meta=False):
                fsm = ActionBarrierFSM(commit_timeout_s=3.0, settle_timeout_s=5.0)
                fsm.begin_dispatch(action_kind, pre_obs, None)
                fsm.mark_dispatched()
                self.assertEqual(
                    fsm.observe(post_obs, None, source=STATE_SOURCE_BALATROBOT),
                    BarrierState.IDLE_READY,
                )

        # End-to-end LiveStateSource immediate commit for SellCard and UseConsumable.
        for action_kind, pre_view, post_view in (
            (
                "SellCard",
                _make_selecting_hand_view(joker_keys=("j_joker",), dollars=4, state_epoch=10),
                _make_selecting_hand_view(joker_keys=(), dollars=6, state_epoch=11),
            ),
            (
                "UseConsumable",
                _make_selecting_hand_view(consumable_keys=("c_mercury",), state_epoch=20),
                _make_selecting_hand_view(consumable_keys=(), state_epoch=21),
            ),
        ):
            with self.subTest(action_kind=action_kind, with_meta=True):
                receiver = _FakeReceiver([post_view], alive=True)
                client = _FakeRpcClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=1.0,
                    fallback_to_balatrobot=True,
                    validate_exporter_freshness=False,
                    receiver_factory=lambda _cfg, _receiver=receiver: _receiver,
                )
                self.addCleanup(source.close)
                source.action_barrier.begin_dispatch(action_kind, pre_view, pre_view["fsd_meta"])
                source.action_barrier.mark_dispatched()

                t0 = time.monotonic()
                sample = source.fetch()
                elapsed_s = time.monotonic() - t0

                self.assertLess(elapsed_s, 0.25)
                self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
                self.assertFalse(sample.fallback_used)
                self.assertEqual(source.action_barrier.state, BarrierState.IDLE_READY)
                self.assertEqual(client.calls, [])

    def test_stale_pre_action_frame_is_still_rejected(self) -> None:
        pre_view = _make_selecting_hand_view(
            hands_left=4, chips=0, state_epoch=7, state_fingerprint="pre-fp"
        )
        stale_view = copy.deepcopy(pre_view)
        post_view = _make_selecting_hand_view(
            hands_left=3, chips=150, state_epoch=8, state_fingerprint="post-fp"
        )
        receiver = _FakeReceiver([stale_view, post_view], alive=True)
        client = _FakeRpcClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
        source = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)

        source.action_barrier.begin_dispatch("PlayHand", pre_view, pre_view["fsd_meta"])
        source.action_barrier.mark_dispatched()

        sample = source.fetch()
        self.assertEqual(sample.source, STATE_SOURCE_EXPORTER)
        self.assertFalse(sample.fallback_used)
        self.assertEqual(sample.snapshot["hands_left"], 3)
        self.assertEqual(source.action_barrier.state, BarrierState.IDLE_READY)
        self.assertEqual(client.calls, [])

        # If ONLY stale pre-action frames arrive, never cache/return them and
        # recover cleanly within the bounded post-RPC window (< 1.0s).
        stale_only_receiver = _FakeReceiver([stale_view, stale_view], alive=True)
        source2 = LiveStateSource(
            state_source=STATE_SOURCE_EXPORTER,
            client=client,
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=True,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: stale_only_receiver,
        )
        self.addCleanup(source2.close)
        source2.action_barrier.begin_dispatch("PlayHand", pre_view, pre_view["fsd_meta"])
        source2.action_barrier.mark_dispatched()

        t0 = time.monotonic()
        fallback = source2.fetch()
        elapsed_s = time.monotonic() - t0

        self.assertLess(elapsed_s, 1.0)
        self.assertTrue(fallback.fallback_used)
        self.assertEqual(fallback.source, STATE_SOURCE_BALATROBOT)
        self.assertIsNone(source2.latest_player_view)
        self.assertEqual(len(client.calls), 1)

    def test_missing_frame_after_rpc_recovers_in_under_one_second(self) -> None:
        for action_kind in ("PlayHand", "SellCard", "UseConsumable"):
            with self.subTest(action_kind=action_kind):
                pre_view = _make_selecting_hand_view(hands_left=4, state_epoch=3)
                receiver = _FakeReceiver([], alive=True)
                client = _FakeRpcClient({"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1})
                source = LiveStateSource(
                    state_source=STATE_SOURCE_EXPORTER,
                    client=client,
                    exporter_receive_timeout_s=1.0,
                    fallback_to_balatrobot=True,
                    validate_exporter_freshness=False,
                    receiver_factory=lambda _cfg, _receiver=receiver: _receiver,
                )
                self.addCleanup(source.close)
                self.assertEqual(source.action_barrier.commit_timeout_s, 3.0)
                source.action_barrier.begin_dispatch(action_kind, pre_view, pre_view["fsd_meta"])
                source.action_barrier.mark_dispatched()

                t0 = time.monotonic()
                sample = source.fetch()
                elapsed_s = time.monotonic() - t0

                self.assertLess(elapsed_s, 1.0)
                self.assertGreaterEqual(elapsed_s, EXPORTER_POST_RPC_COMMIT_TIMEOUT_S - 0.1)
                self.assertTrue(sample.fallback_used)
                self.assertEqual(sample.source, STATE_SOURCE_BALATROBOT)
                self.assertIn(
                    "no new PlayerView received before timeout", sample.fallback_reason or ""
                )
                self.assertEqual(client.calls, [("gamestate", None)])

    def test_agent_reconcile_advances_barrier_and_preserves_t1_telemetry(self) -> None:
        """End-to-end run_agent(): PlayHand ack-timeout reconcile must observe
        probe_sample on ActionBarrierFSM, commit it so step 2 has zero 3.0s stall
        and zero gamestate() fallback RPC, and preserve step 1 t1_source telemetry."""
        agent = _load_agent_module()
        pre_view = _make_selecting_hand_view(
            hands_left=4, chips=0, state_epoch=1, state_fingerprint="pre-play"
        )
        post_view = _make_selecting_hand_view(
            hands_left=3, chips=150, state_epoch=2, state_fingerprint="post-play"
        )
        # Step 1 fetch -> pre_view; step 1 play() ack-timeout reconcile -> post_view;
        # step 2 fetch -> replays committed post_view immediately (no 3.0s wait!).
        receiver = _FakeReceiver([pre_view, post_view], alive=True)

        class _PlayTimeoutClient:
            def __init__(self, **_kwargs: Any) -> None:
                self.timeout = 30.0
                self.play_calls = 0
                self.gamestate_calls = 0

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def health(self) -> dict[str, Any]:
                return {"ok": True}

            def gamestate(self) -> dict[str, Any]:
                self.gamestate_calls += 1
                return {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}

            def play(self, *_args: Any, **_kwargs: Any) -> Any:
                self.play_calls += 1
                if self.play_calls == 1:
                    time.sleep(0.05)
                    raise BalatroBotTransportError("play read timeout")
                return {"ok": True}

            def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
                if method == "play":
                    return self.play(params)
                if method == "gamestate":
                    return self.gamestate()
                if method == "health":
                    return self.health()
                return {"ok": True}

            def close(self) -> None:
                return None

        client = _PlayTimeoutClient()

        class _FakePlayPolicy:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True

            def decide(
                self, snapshot: dict[str, Any], _mask: dict[str, Any], **_kwargs: Any
            ) -> ActionDecision:
                _ = snapshot
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PlayHand", [0, 1, 2, 3, 4]],
                    proposals=[],
                    p_win=0.5,
                    source="fake",
                )

        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePlayPolicy  # type: ignore[attr-defined]
        orig_source_cls = agent.LiveStateSource

        def _make_source(**kwargs: Any) -> LiveStateSource:
            kwargs["receiver_factory"] = lambda _cfg: receiver
            kwargs["validate_exporter_freshness"] = False
            return orig_source_cls(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "agent.jsonl"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.dict(
                    sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
                ),
                mock.patch.object(agent, "BalatroBotRPCClient", lambda **_kwargs: client),
                mock.patch.object(agent, "LiveStateSource", _make_source),
                mock.patch.object(agent, "ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION", 0.0),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                t0 = time.monotonic()
                code = agent.run_agent(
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
                        "2",
                        "--state-source",
                        "exporter",
                        "--exporter-port",
                        "47830",
                        "--exporter-receive-timeout-s",
                        "1.0",
                        "--timeout-s",
                        "2.0",
                        "--no-auto-joker-reorder",
                        "--log-jsonl",
                        str(log_path),
                    ]
                )
                elapsed_s = time.monotonic() - t0

            self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
            # 2 play calls * ~0.55s each = ~1.1s total; MUST be well below 3.0s stall!
            self.assertLess(
                elapsed_s, 2.5, f"unexpected stall: {elapsed_s:.3f}s stderr={stderr.getvalue()}"
            )
            self.assertEqual(
                client.gamestate_calls,
                0,
                f"unexpected gamestate fallback: stderr={stderr.getvalue()}",
            )
            self.assertEqual(client.play_calls, 2)
            rows = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            step_rows = [r for r in rows if r.get("action")]
            self.assertEqual(len(step_rows), 2, rows)
            self.assertTrue(step_rows[0]["action_transition_reconciled"])
            self.assertEqual(step_rows[1]["state"]["hands_left"], 3)
            self.assertLess(step_rows[1]["gamestate_rpc_ms"], 500.0)
            self.assertEqual(step_rows[1]["t1_source"], "cached_replay")
            self.assertEqual(step_rows[0]["t1_source"], "tcp")

    def test_reconcile_does_not_clobber_step_rpc_t1_source_telemetry(self) -> None:
        """If step 1 started with an RPC fallback fetch and ended with a PlayHand
        ack-timeout reconcile reading a TCP frame, step 1's t1_source must remain 'rpc'."""
        agent = _load_agent_module()
        post_view = _make_selecting_hand_view(
            hands_left=3, chips=150, state_epoch=2, state_fingerprint="post-play-rpc"
        )
        # Step 1 fetch sees empty queue -> falls back to RPC (t1_source='rpc');
        # step 1 play() ack-timeout reconcile receives post_view over TCP.
        receiver = _FakeReceiver([None, None, None, post_view], alive=True)

        class _RpcThenReconcileClient:
            def __init__(self, **_kwargs: Any) -> None:
                self.timeout = 30.0
                self.play_calls = 0
                self.gamestate_calls = 0

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                self.gamestate_calls += 1
                return {
                    "state": "SELECTING_HAND",
                    "ante_num": 1,
                    "round_num": 1,
                    "dollars": 4,
                    "chips": 0,
                    "blind": {"name": "Small Blind", "chips": 300, "boss": False},
                    "round": {
                        "hands_left": 4,
                        "discards_left": 3,
                        "hands_played": 0,
                        "discards_used": 0,
                        "reroll_cost": 5,
                    },
                    "hand": {
                        "cards": [
                            {"id": i + 1, "suit": "Hearts", "rank": r}
                            for i, r in enumerate(("A", "K", "Q", "J", "9"))
                        ]
                    },
                    "jokers": {"cards": []},
                    "consumables": {"cards": []},
                    "deck": {"count": 47},
                    "discard": {"count": 0},
                }

            def play(self, *_args: Any, **_kwargs: Any) -> Any:
                self.play_calls += 1
                if self.play_calls == 1:
                    time.sleep(0.05)
                    raise BalatroBotTransportError("play read timeout")
                return {"ok": True}

            def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
                if method == "play":
                    return self.play(params)
                if method == "gamestate":
                    return self.gamestate()
                return {"ok": True}

            def close(self) -> None:
                return None

        client = _RpcThenReconcileClient()

        class _FakePlayPolicy:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                self.obs_version = "v9_all_deck"
                self.used_ema = True

            def decide(
                self, _snapshot: dict[str, Any], _mask: dict[str, Any], **_kwargs: Any
            ) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["PlayHand", [0, 1, 2, 3, 4]],
                    proposals=[],
                    p_win=0.5,
                    source="fake",
                )

        fake_policy_module = types.ModuleType("balatro_fsd.strategy.rl_policy")
        fake_policy_module.TokenTransformerPolicy = _FakePlayPolicy  # type: ignore[attr-defined]
        orig_source_cls = agent.LiveStateSource

        def _make_source(**kwargs: Any) -> LiveStateSource:
            kwargs["receiver_factory"] = lambda _cfg: receiver
            kwargs["validate_exporter_freshness"] = False
            return orig_source_cls(**kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "agent.jsonl"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                mock.patch.dict(
                    sys.modules, {"balatro_fsd.strategy.rl_policy": fake_policy_module}
                ),
                mock.patch.object(agent, "BalatroBotRPCClient", lambda **_kwargs: client),
                mock.patch.object(agent, "LiveStateSource", _make_source),
                mock.patch.object(agent, "ACTION_TRANSITION_IMMEDIATE_ERROR_FRACTION", 0.0),
                contextlib.redirect_stdout(stdout),
                contextlib.redirect_stderr(stderr),
            ):
                code = agent.run_agent(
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
                        "--state-source",
                        "exporter",
                        "--exporter-port",
                        "47830",
                        "--exporter-receive-timeout-s",
                        "0.1",
                        "--timeout-s",
                        "2.0",
                        "--no-auto-joker-reorder",
                        "--log-jsonl",
                        str(log_path),
                    ]
                )
            self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
            rows = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            step_rows = [r for r in rows if r.get("action")]
            self.assertEqual(len(step_rows), 1, rows)
            self.assertTrue(step_rows[0]["action_transition_reconciled"])
            self.assertEqual(step_rows[0]["t1_source"], "rpc")


if __name__ == "__main__":
    unittest.main()
