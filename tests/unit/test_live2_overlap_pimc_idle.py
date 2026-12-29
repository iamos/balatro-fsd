"""Regression tests for LIVE-2: exporter readiness & overlap PIMC idle loop."""

from __future__ import annotations

import copy
import json
import unittest
from typing import Any

from balatro_fsd.bridge.player_view_adapter import extract_fsd_meta
from balatro_fsd.live.overlap_scheduler import (
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
)
from tests.unit.test_lua_companion_exporter import (
    _load_exporter,
    _lua_table,
    _make_g,
)
from tests.unit.test_overlap_scheduler import (
    FakeSession,
    make_result,
    wait_until,
)

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

HAS_LUPA = LuaRuntime is not None


class Live2ExporterReadinessTest(unittest.TestCase):
    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_nonblocking_queue_events_do_not_pin_phase_ready_or_anim_idle_false(self) -> None:
        lua, exporter = _load_exporter()
        nonblocking_queues = {
            "base": [{"blocking": False, "complete": False}],
            "main": [{"blocking": False, "complete": False}],
            "other": [{"blocking": False, "complete": False}],
        }
        cases: list[tuple[str, dict[str, Any]]] = [
            (
                "selecting_hand",
                {
                    "STATE_COMPLETE": True,
                    "CONTROLLER": {"locked": False},
                    "E_MANAGER": {"queues": nonblocking_queues},
                    "hand": {"cards": [{"base": {"suit": "Hearts", "value": "Ace"}}]},
                },
            ),
            (
                "shop",
                {
                    "STATE_COMPLETE": True,
                    "CONTROLLER": {"locked": False},
                    "E_MANAGER": {"queues": nonblocking_queues},
                    "shop": {},
                },
            ),
            (
                "pack_opening",
                {
                    "STATE_COMPLETE": True,
                    "CONTROLLER": {"locked": False},
                    "E_MANAGER": {"queues": nonblocking_queues},
                    "pack_cards": {"cards": [{"key": "c_fool"}]},
                },
            ),
        ]
        for phase, overrides in cases:
            with self.subTest(phase=phase):
                g = _make_g(phase, deck=[])
                g.update(copy.deepcopy(overrides))
                lua.globals().G = _lua_table(lua, g)
                view = json.loads(exporter.export_json())
                meta = extract_fsd_meta(view)
                assert meta is not None
                self.assertTrue(meta["phase_ready"], f"{phase}: {meta}")
                self.assertTrue(meta["anim_idle"], f"{phase}: {meta}")
                self.assertEqual(meta["queues_pending_n"], 0, f"{phase}: {meta}")

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_blocking_incomplete_event_still_blocks_readiness(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g("selecting_hand", deck=[])
        g.update(
            {
                "STATE_COMPLETE": True,
                "CONTROLLER": {"locked": False},
                "E_MANAGER": {
                    "queues": {
                        "base": [{"blocking": True, "complete": False}],
                        "main": [],
                    }
                },
                "hand": {"cards": [{"base": {"suit": "Hearts", "value": "Ace"}}]},
            }
        )
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertFalse(meta["phase_ready"])
        self.assertFalse(meta["anim_idle"])
        self.assertEqual(meta["queues_pending_n"], 1)

    @unittest.skipUnless(HAS_LUPA, "lupa unavailable")
    def test_blocking_main_event_keeps_phase_ready_but_blocks_anim_idle(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g("selecting_hand", deck=[])
        g.update(
            {
                "STATE_COMPLETE": True,
                "CONTROLLER": {"locked": False},
                "E_MANAGER": {
                    "queues": {
                        "base": [{"blocking": False, "complete": False}],
                        "main": [{"blocking": True, "complete": False}],
                    }
                },
                "hand": {"cards": [{"base": {"suit": "Hearts", "value": "Ace"}}]},
            }
        )
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        meta = extract_fsd_meta(view)
        assert meta is not None
        self.assertTrue(meta["phase_ready"])
        self.assertFalse(meta["anim_idle"])
        self.assertEqual(meta["queues_pending_n"], 1)


class Live2OverlapSchedulerTest(unittest.TestCase):
    def test_eligible_exporter_meta_launches_and_completes_without_idle(self) -> None:
        session = FakeSession(
            lambda *_a, **_k: make_result(("PlayHand", [0, 1]), chunks=1, rollouts=2)
        )
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(
                pacing_mode="turbo",
                dwell_windows_s={"selecting_hand": (0.0, 0.05)},
            ),
            session=session,
        )
        try:
            snap = {"phase": "selecting_hand", "ante": 1, "round": 1, "hands_left": 4}
            fsd = {
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-live2-hand",
            }
            decision = scheduler.on_public_state(snap, {"snapshot": snap}, [True], fsd_meta=fsd)
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("PlayHand", [0, 1]))
            wait_until(lambda: session.call_count == 1)
        finally:
            scheduler.close()

    def test_ineligible_phases_skip_immediately_with_zero_wait(self) -> None:
        session = FakeSession(lambda *_a, **_k: make_result(("NextRound",), chunks=1, rollouts=1))
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(pacing_mode="normal"),
            session=session,
        )
        try:
            for snap, expected_reason in (
                ({"phase": "round_eval"}, "cash_out"),
                ({"phase": "blind_select"}, "simple_blind_select"),
                ({"phase": "game_over"}, "inactive_phase"),
                ({"phase": "menu"}, "inactive_phase"),
                (
                    {
                        "phase": "selecting_hand",
                        "chips": 100.0,
                        "blind_chips": 300.0,
                        "est_score": 250.0,
                    },
                    "safe_hand_score",
                ),
            ):
                with self.subTest(phase=snap["phase"], reason=expected_reason):
                    decision = scheduler.on_public_state(
                        snap,
                        None,
                        None,
                        fsd_meta={
                            "phase_ready": False,
                            "anim_idle": False,
                            "state_fingerprint": f"fp-{snap['phase']}-{expected_reason}",
                        },
                        policy_action=["Baseline"],
                    )
                    self.assertEqual(decision.status, "skip")
                    self.assertEqual(decision.skip_reason, expected_reason)
                    self.assertEqual(decision.best_action, ["Baseline"])
            self.assertEqual(session.call_count, 0)
        finally:
            scheduler.close()


if __name__ == "__main__":
    unittest.main()
