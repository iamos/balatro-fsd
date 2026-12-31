"""Regression tests for live SelectBlind no-blind-on-deck precondition loop."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from balatro_fsd.bridge.action_barrier import ActionBarrierFSM, BarrierState
from balatro_fsd.bridge.balatrobot_adapter import BalatroBotRPCError
from balatro_fsd.bridge.live_state_source import (
    LiveStateSample,
    exporter_view_to_gamestate,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    extract_fsd_meta,
)
from tests.unit.test_live_state_source import _make_blind_select_view
from tests.unit.test_win11_false_gameover_hud_fix import (
    _load_cli_module,
    _run_agent_with_cli,
)


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, float(dt))


class _SeqStateSource:
    def __init__(
        self,
        samples: list[LiveStateSample],
        *,
        clock: _FakeClock | None = None,
    ) -> None:
        self._samples = list(samples)
        self._index = 0
        self.state_source = "exporter"
        self.exporter_host = "127.0.0.1"
        self.exporter_port = 47830
        self.receiver_port = 47830
        self.fallback_to_balatrobot = True
        self.receiver = None
        self._receiver = None
        self.closed = False
        self.invalidated = 0
        self.clock = clock
        self.action_barrier = ActionBarrierFSM(clock=clock)

    def fetch(self) -> LiveStateSample:
        if self._index < len(self._samples):
            sample = self._samples[self._index]
            self._index += 1
            return sample
        return self._samples[-1]

    def invalidate_cached_view(self) -> bool:
        self.invalidated += 1
        return True

    def close(self) -> None:
        self.closed = True


class _RecordingRPCClient:
    def __init__(self, *, refuse_select: bool = False) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.action_calls: list[str] = []
        self.refuse_select = refuse_select
        self.gamestate_value = {
            "state": "BLIND_SELECT",
            "ante_num": 1,
            "round_num": 0,
            "blinds": {
                "small": {"score": 300, "type": "SMALL", "status": "SELECT"},
                "big": {"score": 450, "type": "BIG", "status": "UPCOMING"},
                "boss": {"score": 600, "type": "BOSS", "status": "UPCOMING"},
            },
        }

    def check_health(self) -> dict[str, Any]:
        self.calls.append(("health", None))
        return {"status": "ok"}

    def gamestate(self) -> dict[str, Any]:
        self.calls.append(("gamestate", None))
        return copy.deepcopy(self.gamestate_value)

    def call(
        self,
        method: str,
        params: Any = None,
        **_kwargs: Any,
    ) -> Any:
        self.calls.append((method, params))
        if method in ("select", "skip"):
            self.action_calls.append(method)
            if self.refuse_select:
                raise BalatroBotRPCError(
                    -32000,
                    "endpoints/select.lua:30: select() called with no blind on deck",
                    {"name": "INTERNAL_ERROR"},
                )
        return {"ok": True}


def _blind_select_sample(
    *,
    blind_on_deck: str | None,
    blind_select_ready: bool | None,
    phase_ready: bool = False,
    fingerprint: str = "fp-blind-select",
) -> LiveStateSample:
    view = _make_blind_select_view(ante=1, round_num=1)
    if blind_on_deck is None:
        view["game"]["blind_on_deck"] = None
    else:
        view["game"]["blind_on_deck"] = blind_on_deck
    meta: dict[str, Any] = {
        "phase_ready": phase_ready,
        "anim_idle": phase_ready,
        "state_fingerprint": fingerprint,
        "frame_id": 1,
        "terminal_state": False,
        "inactive_phase": None,
        "hand_cards_n": 0,
    }
    if blind_on_deck is not None:
        meta["blind_on_deck"] = blind_on_deck
    if blind_select_ready is not None:
        meta["blind_select_ready"] = blind_select_ready
    view["fsd_meta"] = meta
    snapshot, mask = PlayerViewAdapter(strict=False).translate(view)
    return LiveStateSample(
        gamestate=exporter_view_to_gamestate(view, snapshot),
        snapshot=snapshot,
        mask=mask,
        source="exporter",
        player_view=view,
        fsd_meta=extract_fsd_meta(view),
    )


class LiveBlindOnDeckPreconditionAgentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli_module()

    def _run_agent(
        self,
        source: _SeqStateSource,
        client: _RecordingRPCClient,
        *,
        max_steps: int,
        jsonl_path: Path,
        patch_extra: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        def patch_cli(stack: Any, mod: Any) -> None:
            stack.enter_context(
                mock.patch.object(mod, "LiveStateSource", lambda *_a, **_k: source)
            )
            stack.enter_context(
                mock.patch.object(mod, "BalatroBotRPCClient", lambda *_a, **_k: client)
            )
            stack.enter_context(
                mock.patch.object(mod, "_probe_game_reachability", return_value=(True, True))
            )
            stack.enter_context(
                mock.patch.object(
                    mod.time,
                    "sleep",
                    side_effect=(
                        source.clock.sleep
                        if source.clock is not None
                        else (lambda *_a, **_k: None)
                    ),
                )
            )
            if source.clock is not None:
                stack.enter_context(
                    mock.patch.object(mod.time, "monotonic", side_effect=source.clock)
                )
            for attr, value in (patch_extra or {}).items():
                stack.enter_context(mock.patch.object(mod, attr, value))

        return _run_agent_with_cli(
            self.cli,
            client_factory=lambda *_a, **_k: client,
            patch_cli=patch_cli,
            extra_args=[
                "--state-source",
                "exporter",
                "--exporter-port",
                "0",
                "--log-jsonl",
                str(jsonl_path),
            ],
            max_steps=max_steps,
            auto_log=False,
        )[:2]

    def test_selectblind_blocked_while_blind_on_deck_missing_then_allowed(self) -> None:
        unprepared = _blind_select_sample(
            blind_on_deck=None,
            blind_select_ready=False,
            phase_ready=True,
            fingerprint="fp-unprepared",
        )
        ready = _blind_select_sample(
            blind_on_deck="Small",
            blind_select_ready=True,
            phase_ready=True,
            fingerprint="fp-ready",
        )
        source = _SeqStateSource([unprepared, ready], clock=_FakeClock())
        client = _RecordingRPCClient()
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "agent.jsonl"
            code, combined = self._run_agent(
                source, client, max_steps=1, jsonl_path=jsonl_path
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(client.action_calls, ["select"], combined)
            self.assertEqual(source.action_barrier.state, BarrierState.AWAITING_COMMIT)
            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            waits = [r for r in records if r.get("wait")]
            self.assertTrue(
                any(
                    w.get("wait") == "blind_select_precondition_pending"
                    and w.get("reason") == "blind_on_deck_missing"
                    for w in waits
                ),
                records,
            )
            self.assertIn("pre_dispatch_hold:blind_on_deck_missing", combined)

    def test_precondition_hold_timeout_resyncs_and_never_dispatches_stuck_select(
        self,
    ) -> None:
        stuck = _blind_select_sample(
            blind_on_deck=None,
            blind_select_ready=False,
            phase_ready=True,
            fingerprint="fp-stuck",
        )
        source = _SeqStateSource([stuck])
        client = _RecordingRPCClient()
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "stuck.jsonl"
            code, combined = self._run_agent(
                source,
                client,
                max_steps=3,
                jsonl_path=jsonl_path,
                patch_extra={"BLIND_SELECT_PRECONDITION_HOLD_MAX_S": 0.0},
            )
            self.assertEqual(code, 0, combined)
            self.assertEqual(client.action_calls, [], combined)
            self.assertGreaterEqual(source.invalidated, 1)
            self.assertGreaterEqual(
                sum(1 for m, _ in client.calls if m == "gamestate"), 1
            )
            self.assertEqual(source.action_barrier.state, BarrierState.IDLE_READY)
            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            waits = [r.get("wait") for r in records if r.get("wait")]
            self.assertIn("blind_select_precondition_timeout_resync", waits)
            self.assertTrue(
                any(
                    w in (
                        "blind_select_precondition_cooldown",
                        "blind_select_precondition_pending",
                    )
                    for w in waits
                ),
                waits,
            )
            self.assertIn("hold timed out", combined)

    def test_repeated_no_blind_on_deck_refusals_resync_and_stop_hot_loop(self) -> None:
        synthesized = _blind_select_sample(
            blind_on_deck="Small",
            blind_select_ready=None,
            phase_ready=True,
            fingerprint="fp-synthesized",
        )
        source = _SeqStateSource([synthesized], clock=_FakeClock())
        client = _RecordingRPCClient(refuse_select=True)
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "refusal.jsonl"
            code, combined = self._run_agent(
                source,
                client,
                max_steps=8,
                jsonl_path=jsonl_path,
                patch_extra={
                    "BLIND_SELECT_PRECONDITION_LOG_INTERVAL_S": 0.0,
                    "NO_BLIND_ON_DECK_RESYNC_COOLDOWN_BASE_S": 1.0,
                    "NO_BLIND_ON_DECK_RESYNC_COOLDOWN_MAX_S": 1.0,
                },
            )
            self.assertEqual(code, 0, combined)
            # Single refusal circuit breaker threshold=3, then bounded
            # resync/cooldown; never 8 blind retries and never a deadlock latch.
            self.assertEqual(client.action_calls, ["select"] * 3, combined)
            self.assertEqual(
                sum(1 for m, _ in client.calls if m == "gamestate"), 1
            )
            self.assertGreaterEqual(source.invalidated, 1)
            self.assertEqual(source.action_barrier.state, BarrierState.IDLE_READY)
            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            resync = [r for r in records if r.get("wait") == "no_blind_on_deck_resync"]
            self.assertEqual(len(resync), 1, records)
            self.assertEqual(resync[0].get("refusal_count"), 3)
            self.assertTrue(resync[0].get("resync_ok"))
            self.assertTrue(
                any(
                    r.get("wait") == "no_blind_on_deck_refusal_cooldown"
                    for r in records
                ),
                records,
            )
            self.assertIn(
                "deterministic no-blind-on-deck transition refusal repeated 3 times",
                combined,
            )


if __name__ == "__main__":
    unittest.main()
