"""Targeted unit tests for sticky HUD decision payload and p_win delta tracking."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT_PATH = ROOT / "scripts" / "run_balatrobot_agent.py"


def _load_agent_module():
    spec = importlib.util.spec_from_file_location("run_balatrobot_agent_ux2", AGENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_AGENT = _load_agent_module()


class TestHudStickyPayload(unittest.TestCase):
    def test_internal_strings_never_leak_into_action_label(self) -> None:
        forbidden = (
            "state_changed",
            "State changed - waiting for next action",
            "waiting_for_run",
            "WAITING_FOR_RUN",
            "STATE_CHANGED",
        )
        for bad in forbidden:
            self.assertEqual(_AGENT._sanitize_hud_action_label(bad), "-")

        state = _AGENT.HudStickyDecisionState()
        for bad in forbidden:
            state.update(
                action_label=bad,
                action_kind="other",
                top_candidates=[{"label": bad, "prob": 0.5}],
                p_win=None,
            )
            fields = state.payload_fields(
                status="RUNNING",
                action_label=bad,
                action_kind="other",
                top_candidates=[{"label": bad, "prob": 0.5}],
                p_win=None,
            )
            self.assertEqual(fields["action_label"], "-")
            self.assertNotIn(bad.lower(), fields["action_label"].lower())
            self.assertEqual(fields["top_candidates"][0]["label"], "-")

        state.update(
            action_label="Play Hand [0, 1]",
            action_kind="play",
            top_candidates=[
                {"label": "Play Hand [0, 1]", "prob": 0.85},
                {"label": "State changed - waiting for next action", "prob": 0.15},
            ],
            p_win=0.5,
        )
        self.assertEqual(state.top_candidates[1]["label"], "-")
        # Passing a forbidden label during a transition keeps the last valid decision.
        transition_fields = state.payload_fields(
            status="THINKING",
            action_label="State changed - waiting for next action",
            action_kind="other",
            top_candidates=[],
            p_win=None,
        )
        self.assertEqual(transition_fields["action_label"], "Play Hand [0, 1]")
        self.assertEqual(transition_fields["action_kind"], "play")
        self.assertTrue(transition_fields["transitioning"])
        self.assertTrue(transition_fields["is_stale_decision"])

    def test_thinking_and_transitions_preserve_sticky_decision(self) -> None:
        state = _AGENT.HudStickyDecisionState()
        candidates = [
            {"label": "Discard [2, 3, 4]", "prob": 0.72},
            {"label": "Play Hand [0, 1]", "prob": 0.28},
        ]
        state.update(
            action_label="Discard [2, 3, 4]",
            action_kind="discard",
            top_candidates=candidates,
            p_win=0.4123,
        )

        # Fresh non-transition emit reports is_stale_decision=False.
        fresh = state.payload_fields(
            status="RUNNING",
            action_label="Discard [2, 3, 4]",
            action_kind="discard",
            top_candidates=candidates,
            p_win=0.4123,
        )
        self.assertEqual(fresh["action_label"], "Discard [2, 3, 4]")
        self.assertEqual(fresh["action_kind"], "discard")
        self.assertEqual(fresh["top_candidates"], candidates)
        self.assertFalse(fresh["transitioning"])
        self.assertFalse(fresh["is_stale_decision"])

        # THINKING / IDLE / AUTO:OFF preserve last valid label, kind, and candidates.
        for status in ("THINKING", "IDLE", "AUTO:OFF", "LAUNCHING..."):
            sticky = state.payload_fields(
                status=status,
                action_label="-",
                action_kind="other",
                top_candidates=[],
                p_win=None,
            )
            self.assertEqual(sticky["action_label"], "Discard [2, 3, 4]")
            self.assertEqual(sticky["action_kind"], "discard")
            self.assertEqual(sticky["top_candidates"], candidates)
            self.assertEqual(sticky["p_win"], 0.4123)
            self.assertTrue(sticky["transitioning"])
            self.assertTrue(sticky["is_stale_decision"])

    def test_p_win_none_stays_none_and_never_coerced_to_zero(self) -> None:
        state = _AGENT.HudStickyDecisionState()
        fields = state.payload_fields(
            status="THINKING",
            action_label="-",
            action_kind="other",
            top_candidates=[],
            p_win=None,
        )
        self.assertIsNone(fields["p_win"])
        self.assertIsNone(fields["p_win_delta"])
        encoded = json.dumps(fields)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["p_win"])
        self.assertIsNone(decoded["p_win_delta"])

        cur, delta = _AGENT._compute_p_win_fields(None, 0.5)
        self.assertIsNone(cur)
        self.assertIsNone(delta)

        state.update(
            action_label="Select Small Blind",
            action_kind="select",
            top_candidates=[{"label": "Select Small Blind", "prob": 1.0}],
            p_win=None,
        )
        self.assertIsNone(state.p_win)
        self.assertIsNone(state.p_win_delta)
        after = state.payload_fields(
            status="RUNNING",
            action_label="Select Small Blind",
            action_kind="select",
            top_candidates=[{"label": "Select Small Blind", "prob": 1.0}],
            p_win=None,
        )
        self.assertIsNone(after["p_win"])
        self.assertIsNone(after["p_win_delta"])

    def test_p_win_delta_tracks_updates_and_resets_cleanly(self) -> None:
        state = _AGENT.HudStickyDecisionState()

        # First valid p_win has no previous value -> delta is None.
        state.update(
            action_label="Play Hand [0, 1]",
            action_kind="play",
            top_candidates=[{"label": "Play Hand [0, 1]", "prob": 0.9}],
            p_win=0.35,
        )
        self.assertEqual(state.p_win, 0.35)
        self.assertIsNone(state.p_win_delta)

        # Second valid p_win computes exact delta.
        state.update(
            action_label="Play Hand [2, 3]",
            action_kind="play",
            top_candidates=[{"label": "Play Hand [2, 3]", "prob": 0.8}],
            p_win=0.525,
        )
        self.assertEqual(state.p_win, 0.525)
        self.assertAlmostEqual(state.p_win_delta, 0.175, places=4)

        # Intermediate None p_win stays None and emits delta=None.
        state.update(
            action_label="Cash Out",
            action_kind="cash_out",
            top_candidates=[{"label": "Cash Out", "prob": 1.0}],
            p_win=None,
        )
        self.assertIsNone(state.p_win)
        self.assertIsNone(state.p_win_delta)

        # Next valid p_win computes delta against last valid p_win (0.525).
        state.update(
            action_label="Reroll Shop",
            action_kind="reroll",
            top_candidates=[{"label": "Reroll Shop", "prob": 0.6}],
            p_win=0.425,
        )
        self.assertEqual(state.p_win, 0.425)
        self.assertAlmostEqual(state.p_win_delta, -0.1, places=4)

        # Reset (new run / game over / disconnect) clears sticky decision & p_win history.
        state.reset()
        self.assertEqual(state.action_label, "-")
        self.assertEqual(state.action_kind, "other")
        self.assertEqual(state.top_candidates, [])
        self.assertIsNone(state.p_win)
        self.assertIsNone(state.prev_p_win)
        self.assertIsNone(state.p_win_delta)

        # First decision of new run has no stale label or delta from previous run.
        after_reset = state.payload_fields(
            status="THINKING",
            action_label="-",
            action_kind="other",
            top_candidates=[],
            p_win=None,
        )
        self.assertEqual(after_reset["action_label"], "-")
        self.assertEqual(after_reset["top_candidates"], [])
        self.assertIsNone(after_reset["p_win"])
        self.assertIsNone(after_reset["p_win_delta"])
        self.assertFalse(after_reset["is_stale_decision"])

        state.update(
            action_label="Select Small Blind",
            action_kind="select",
            top_candidates=[{"label": "Select Small Blind", "prob": 1.0}],
            p_win=0.25,
        )
        self.assertEqual(state.p_win, 0.25)
        self.assertIsNone(state.p_win_delta)

    def test_agent_wires_sticky_reset_and_payload_fields(self) -> None:
        src = AGENT_PATH.read_text(encoding="utf-8")
        self.assertIn("sticky_hud = HudStickyDecisionState()", src)
        self.assertIn("sticky_fields = sticky_hud.payload_fields(", src)
        self.assertIn('"p_win_delta": sticky_fields["p_win_delta"]', src)
        self.assertIn('"transitioning": sticky_fields["transitioning"]', src)
        self.assertIn('"is_stale_decision": sticky_fields["is_stale_decision"]', src)
        self.assertGreaterEqual(src.count("_reset_sticky_hud_decision()"), 4)
        self.assertNotIn("State changed - waiting for next action", src)


if __name__ == "__main__":
    unittest.main()
