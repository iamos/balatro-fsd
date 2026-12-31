"""Regression tests for SelectBlind -> selecting_hand live loop hangs.

Covers the combination that previously stalled the Windows live agent:
  * exporter state transition blind_select -> selecting_hand (8-card hand)
  * --live-overlap-pimc enabled (native/background worker) with bounded waits
  * HUD heartbeat/push path isolated from a stalled receiver
  * no absorbing pending/idle overlap loop
  * bounded SM-2 in-flight receiver waits and post-action cache invalidation
"""

from __future__ import annotations

import contextlib
import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.live_state_source import (
    IN_FLIGHT_HARD_RECEIVE_CAP_S,
    LiveStateSample,
    LiveStateSource,
    LiveStateUnavailableError,
    exporter_view_to_gamestate,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    extract_fsd_meta,
)
from balatro_fsd.live.overlap_scheduler import (
    MAX_RETIRED_JOBS,
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
)
from balatro_fsd.schema import ActionDecision, OperationMode
from tests.unit.test_live_state_source import (
    _FakeClient,
    _FakeLiveReceiver,
    _make_blind_select_view,
    _make_selecting_hand_view,
)
from tests.unit.test_overlap_scheduler import (
    make_result,
    meta,
    normal_snapshot,
    wait_until,
)
from tests.unit.test_win11_false_gameover_hud_fix import (
    _REAL_SLEEP,
    _load_cli_module,
    _run_agent_with_cli,
    _StubPolicy,
)


def _add_hand_cards(view: dict[str, Any]) -> dict[str, Any]:
    cards: list[dict[str, Any]] = []
    specs = (
        ("Ace", "Hearts"),
        ("King", "Spades"),
        ("Queen", "Hearts"),
        ("Jack", "Clubs"),
        ("10", "Diamonds"),
        ("9", "Spades"),
        ("8", "Hearts"),
        ("7", "Clubs"),
    )
    for index, (rank, suit) in enumerate(specs):
        cards.append(
            {
                "id": index + 1,
                "sort_id": index + 1,
                "key": "c_base",
                "label": "Base",
                "face_down": False,
                "suit": suit,
                "rank": rank,
                "edition": None,
                "seal": None,
                "debuff": False,
                "cost": {"sell": 1, "buy": 1},
                "sell_cost": 1,
                "stickers": None,
                "ability": None,
                "shape": None,
                "sellable": True,
                "shaking": False,
                "forced": False,
                "front": {"key": "c_base"},
                "set": "Default",
                "name": "Card",
                "enhancement": None,
                "seal_name": None,
            }
        )
    view["hand"] = cards
    return view


def _exporter_sample(
    view: dict[str, Any],
    *,
    fsd_meta: dict[str, Any] | None = None,
) -> LiveStateSample:
    view = copy.deepcopy(view)
    if fsd_meta is not None:
        view["fsd_meta"] = dict(fsd_meta)
    snapshot, mask = PlayerViewAdapter(strict=False).translate(view)
    return LiveStateSample(
        gamestate=exporter_view_to_gamestate(view, snapshot),
        snapshot=snapshot,
        mask=mask,
        source="exporter",
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


class _SeqStateSource:
    def __init__(
        self,
        samples: list[LiveStateSample],
        *,
        receiver: Any = None,
    ) -> None:
        self._samples = list(samples)
        self._index = 0
        self.receiver = receiver
        self._receiver = receiver
        self.state_source = "exporter"
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = True
        self.closed = False

    def fetch(self) -> LiveStateSample:
        if self._index < len(self._samples):
            sample = self._samples[self._index]
            self._index += 1
        else:
            sample = self._samples[-1]
        return sample

    def close(self) -> None:
        self.closed = True


class _StalledHudReceiver:
    """Receiver double whose TCP send blocks like a backpressured peer."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.connected = True
        self.send_calls = 0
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

    def prune_disconnected_clients(self) -> int:
        return 1 if self.connected else 0

    def send_hud_state(
        self,
        payload: dict[str, Any],
        *,
        frame_id: int = 0,
        board_fingerprint: str = "",
        ui_fingerprint: str = "",
    ) -> int | None:
        del payload, frame_id, board_fingerprint, ui_fingerprint
        self.send_calls += 1
        self.release.wait(timeout=5.0)
        return 1 if self.connected else None

    def send_confirm_ack(self, *_a: Any, **_k: Any) -> int | None:
        return None

    def drain_controls(self) -> list[Any]:
        return []

    def last_frame_age_s(self) -> float:
        return 0.0

    def close(self) -> None:
        self.connected = False
        self.release.set()
        self._wake.set()


class _PhasePolicy(_StubPolicy):
    obs_version = "v9_all_deck"
    used_ema = True

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.last_card_target_info = {}
        self.last_reroll_guard_info = {}
        self.last_timing_info = {"probe_ms": 0.0, "subset_ms": 0.0, "model_ms": 0.0}
        self.rerolls_this_shop = 0
        self.candidate_calls = 0

    def decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **kwargs: Any
    ) -> ActionDecision:
        del mask, kwargs
        phase = str(snapshot.get("phase") or "")
        if phase == "blind_select":
            action: list[Any] = ["SelectBlind"]
        elif phase == "selecting_hand":
            action = ["PlayHand", [0, 1]]
        else:
            action = ["NextRound"]
        return ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=action,
            proposals=[],
            p_win=0.5,
            expected_score=10.0,
            source="fake_policy",
        )

    def decide_with_pimc_candidates(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **kwargs: Any
    ) -> tuple[ActionDecision, list[Any]]:
        del kwargs
        self.candidate_calls += 1
        baseline = self.decide(snapshot, mask)

        class _Candidate:
            def __init__(self, action: list[Any]) -> None:
                self.action = tuple(action)
                self.action_type = 3
                self.entity_slot = 0
                self.card_mask = 0
                self.target_mask = 0
                self.logp = -0.1
                self.label = str(action)

        return baseline, [_Candidate(list(baseline.action or []))]


class _FastSession:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        self.closed = False

    def start_or_run_chunks(
        self,
        obs_payload: Any,
        legal_mask: Any,
        chunk_size: int,
        max_chunks: int,
        early_stop_margin: float,
        cancel_handle: Any = None,
    ) -> Any:
        del obs_payload, legal_mask, chunk_size, max_chunks, early_stop_margin
        del cancel_handle
        result = make_result(("PlayHand", [0, 1]), chunks=1, rollouts=2)
        result.best_action = 0
        return result

    def close(self) -> None:
        self.closed = True


class _FastCancel:
    def cancel(self) -> None:
        pass

    def reset(self) -> None:
        pass


class _BlockingRpcClient:
    def __init__(self, action_calls: list[tuple[str, Any]], sleep_s: float) -> None:
        self.action_calls = action_calls
        self.sleep_s = sleep_s

    def check_health(self) -> dict[str, Any]:
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        return {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}

    def call(self, method: str, params: Any = None, **_kwargs: Any) -> Any:
        self.action_calls.append((method, params))
        if method == "play" and self.sleep_s > 0:
            _REAL_SLEEP(self.sleep_s)
        return {"ok": True}


def _run_in_thread_with_timeout(
    fn: Any, timeout_s: float
) -> tuple[bool, Any, BaseException | None, float]:
    box: dict[str, Any] = {"result": None, "error": None}
    done = threading.Event()

    def _target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - test surface
            box["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=_target, name="test-agent-runner", daemon=True)
    started = time.monotonic()
    thread.start()
    finished = done.wait(timeout_s)
    if not finished:
        return False, None, None, time.monotonic() - started
    thread.join(timeout=0.1)
    return True, box["result"], box["error"], time.monotonic() - started


class SelectBlindToSelectingHandHangRegressionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli_module()

    def test_stalled_hud_receiver_does_not_block_selectblind_to_selecting_hand(self) -> None:
        cli = self.cli
        receiver = _StalledHudReceiver()
        blind = _make_blind_select_view(ante=1, round_num=1)
        blind_sample = _exporter_sample(
            blind,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-blind-select",
                "terminal_state": False,
                "inactive_phase": None,
                "hand_cards_n": 0,
            },
        )
        hand = _add_hand_cards(
            _make_selecting_hand_view(ante=1, round_num=1, hands_left=4)
        )
        hand_sample = _exporter_sample(
            hand,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-selecting-hand",
                "terminal_state": False,
                "inactive_phase": None,
                "hand_cards_n": 8,
            },
        )
        source = _SeqStateSource([blind_sample, hand_sample], receiver=receiver)
        action_calls: list[tuple[str, Any]] = []
        rpc = _BlockingRpcClient(action_calls, sleep_s=0.32)
        disk_writes: list[tuple[float, dict[str, Any]]] = []
        real_write = cli.write_hud_state

        def _record_write(path: Any, payload: dict[str, Any]) -> None:
            disk_writes.append((time.monotonic(), dict(payload)))
            real_write(path, payload)

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "hud"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "BalatroBotRPCClient", lambda *_a, **_k: rpc
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(True, True)
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod,
                        "_load_native_anytime_symbols",
                        lambda: (_FastSession, _FastCancel, None),
                    )
                )
                stack.enter_context(
                    mock.patch.object(mod, "HUD_BACKGROUND_HEARTBEAT_S", 0.03)
                )
                stack.enter_context(
                    mock.patch.object(mod, "HUD_PUSH_IO_TIMEOUT_S", 0.04)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "write_hud_state", side_effect=_record_write
                    )
                )

            def run() -> tuple[int, str, Any]:
                return _run_agent_with_cli(
                    cli,
                    patch_cli=patch_cli,
                    max_steps=2,
                    policy_cls=_PhasePolicy,
                    extra_args=[
                        "--state-source",
                        "exporter",
                        "--exporter-port",
                        "0",
                        "--hud-dir",
                        str(hud_dir),
                        "--live-overlap-pimc",
                        "--pacing",
                        "normal",
                        "--live-overlap-normal-dwell-min-ms",
                        "0",
                        "--live-overlap-normal-dwell-max-ms",
                        "20",
                        "--delay-ms",
                        "0",
                    ],
                )

            try:
                finished, result, error, elapsed = _run_in_thread_with_timeout(
                    run, timeout_s=6.0
                )
            finally:
                receiver.release.set()
            self.assertTrue(
                finished,
                "agent main loop hung after SelectBlind -> selecting_hand with HUD "
                "heartbeat/overlap enabled",
            )
            self.assertIsNone(error)
            assert result is not None
            code, combined, _client = result
            self.assertEqual(code, 0, combined)
            self.assertLess(elapsed, 5.0)
            methods = [method for method, _params in action_calls]
            self.assertIn("select", methods)
            self.assertIn("play", methods)
            self.assertGreaterEqual(receiver.send_calls, 1)
            statuses = [payload.get("status") for _t, payload in disk_writes]
            self.assertGreaterEqual(
                statuses.count("ANIMATING"),
                1,
                "HUD heartbeat disk fallback must stay active while TCP push stalls",
            )
            self.assertEqual(statuses[-1], "DISCONNECTED")
            self.assertFalse(
                any(
                    t.name == "fsd-hud-heartbeat" and t.is_alive()
                    for t in threading.enumerate()
                )
            )
            final = json.loads(
                (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(final["status"], "DISCONNECTED")

    def test_overlap_pending_or_idle_loop_times_out_to_policy_baseline(self) -> None:
        cli = self.cli
        hand = _add_hand_cards(
            _make_selecting_hand_view(ante=1, round_num=1, hands_left=4)
        )
        # Phase is ready for decision but animation never idles, so the
        # background overlap scheduler stays pending forever.
        pending_sample = _exporter_sample(
            hand,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": False,
                "state_fingerprint": "fp-hand-pending",
                "terminal_state": False,
                "inactive_phase": None,
                "hand_cards_n": 8,
            },
        )
        source = _SeqStateSource([pending_sample])
        action_calls: list[tuple[str, Any]] = []
        rpc = _BlockingRpcClient(action_calls, sleep_s=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "pending.jsonl"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "BalatroBotRPCClient", lambda *_a, **_k: rpc
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod, "_probe_game_reachability", return_value=(True, True)
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        mod,
                        "_load_native_anytime_symbols",
                        lambda: (_FastSession, _FastCancel, None),
                    )
                )

            code, combined, _ = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=13,
                policy_cls=_PhasePolicy,
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--exporter-port",
                    "0",
                    "--live-overlap-pimc",
                    "--pacing",
                    "turbo",
                    "--delay-ms",
                    "0",
                    "--log-jsonl",
                    str(log_path),
                ],
            )
            self.assertEqual(code, 0, combined)
            self.assertIn("overlap PIMC", combined)
            self.assertIn("falling back to policy baseline", combined)
            records = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            waits = [r for r in records if r.get("wait") == "overlap_pimc_pending"]
            self.assertGreaterEqual(len(waits), 1, records)
            timeouts = [
                r
                for r in records
                if r.get("wait") == "overlap_pimc_pending_timeout"
            ]
            self.assertEqual(len(timeouts), 1, records)
            methods = [method for method, _params in action_calls]
            self.assertIn("play", methods, "pending/idle overlap must not absorb loop")

    def test_stuck_overlap_worker_times_out_session_lock_and_close_is_bounded(self) -> None:
        release = threading.Event()

        class _StuckSession:
            def __init__(self) -> None:
                self.calls = 0
                self.closed = 0

            def start_or_run_chunks(self, *_a: Any, **_k: Any) -> Any:
                self.calls += 1
                release.wait(timeout=2.0)
                return make_result(("PlayHand", [0]), chunks=1, cancelled=True)

            def close(self) -> None:
                self.closed += 1

        session = _StuckSession()
        cfg = OverlapSchedulerConfig(
            dwell_windows_s={"selecting_hand": (0.0, 0.05)},
            cancel_join_timeout_s=0.005,
            worker_acquire_timeout_s=0.02,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            first = scheduler.on_public_state(
                normal_snapshot(),
                "obs-A",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp-A"),
            )
            self.assertEqual(first.status, "pending")
            wait_until(lambda: session.calls >= 1)
            start = time.monotonic()
            second = scheduler.on_public_state(
                normal_snapshot(),
                "obs-B",
                {},
                fsd_meta=meta(phase_ready=True, anim_idle=True, fingerprint="fp-B"),
            )
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 0.5)
            self.assertEqual(second.status, "fallback")
            self.assertIn("session_busy", second.error or "")

            # Repeated fingerprint churn must not grow retired jobs unbounded.
            for idx in range(12):
                scheduler.on_public_state(
                    normal_snapshot(chips=float(idx)),
                    f"obs-{idx}",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint=f"fp-churn-{idx}"),
                )
            self.assertLessEqual(len(scheduler._retired_jobs), MAX_RETIRED_JOBS)
            close_start = time.monotonic()
            scheduler.close()
            self.assertLess(time.monotonic() - close_start, 0.5)
            self.assertEqual(session.closed, 1)
        finally:
            release.set()
            scheduler.close()

    def test_live_state_in_flight_receive_timeout_is_capped_and_cache_invalidatable(self) -> None:
        class _RecordingReceiver:
            def __init__(self, frames: list[dict[str, Any] | None] | None = None) -> None:
                self.frames = list(frames or [])
                self.timeouts: list[float] = []
                self.alive = True
                self.last_source = "tcp"

            def start(self) -> _RecordingReceiver:
                return self

            def receive(self, timeout: float = 0.0) -> dict[str, Any] | None:
                self.timeouts.append(float(timeout))
                if not self.frames:
                    return None
                return self.frames.pop(0)

            def prune_disconnected_clients(self) -> int:
                return 1 if self.alive else 0

            def last_frame_age_s(self) -> float | None:
                return 0.0

            def close(self) -> None:
                pass

        receiver = _RecordingReceiver()
        source = LiveStateSource(
            state_source="exporter",
            client=_FakeClient({"state": "SELECTING_HAND"}),
            exporter_receive_timeout_s=1.0,
            fallback_to_balatrobot=False,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver,
        )
        self.addCleanup(source.close)
        source.mark_in_flight(
            "SelectBlind", "blind_select", ["selecting_hand"], ttl_s=0.3
        )
        with self.assertRaises(LiveStateUnavailableError):
            source.fetch()
        self.assertEqual(source.in_flight_timeout_count, 1)
        self.assertTrue(receiver.timeouts)
        self.assertLessEqual(
            max(receiver.timeouts), IN_FLIGHT_HARD_RECEIVE_CAP_S + 1e-9
        )

        # Post-action cache invalidation prevents stale blind_select replay.
        view = _make_selecting_hand_view(ante=1, round_num=1)
        receiver2 = _FakeLiveReceiver([copy.deepcopy(view), None], alive=True)
        client = _FakeClient(
            {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
        )
        source2 = LiveStateSource(
            state_source="exporter",
            client=client,
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=False,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver2,
        )
        self.addCleanup(source2.close)
        first = source2.fetch()
        self.assertEqual(first.source, "exporter")
        self.assertTrue(source2.invalidate_cached_view())
        self.assertIsNone(source2.latest_player_view)
        with self.assertRaises(LiveStateUnavailableError):
            source2.fetch()

        # Source-side idle replay age cap stops stale cached replay even when
        # exporter heartbeats keep the receiver timestamp fresh.
        class _Clock:
            def __init__(self) -> None:
                self.now = 100.0

            def __call__(self) -> float:
                return self.now

        clock = _Clock()
        receiver3 = _FakeLiveReceiver([copy.deepcopy(view), None], alive=True)
        source3 = LiveStateSource(
            state_source="exporter",
            client=_FakeClient(
                {"state": "SELECTING_HAND", "ante_num": 1, "round_num": 1}
            ),
            exporter_receive_timeout_s=0.05,
            fallback_to_balatrobot=False,
            validate_exporter_freshness=False,
            receiver_factory=lambda _cfg: receiver3,
            clock=clock,
        )
        self.addCleanup(source3.close)
        source3.fetch()
        clock.now = 100.0 + 6.0
        with self.assertRaises(LiveStateUnavailableError):
            source3.fetch()


if __name__ == "__main__":
    unittest.main()
