"""CPU-only tests for the overlap-PIMC value/confidence override guard."""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from balatro_fsd.live.overlap_scheduler import (
    OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V,
    OVERRIDE_GUARD_MIN_DELTA_V,
    OVERRIDE_GUARD_MIN_ROLLOUTS,
    OVERRIDE_GUARD_MIN_VALID_WORLDS,
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
    SchedulerDecision,
)
from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode
from tests.unit.test_live_state_source import _make_selecting_hand_view
from tests.unit.test_overlap_scheduler import (
    FakeSession,
    normal_snapshot,
    wait_until,
)
from tests.unit.test_selectblind_selecting_hand_live_hang import (
    _add_hand_cards,
    _exporter_sample,
    _SeqStateSource,
)
from tests.unit.test_win11_false_gameover_hud_fix import _run_agent_with_cli

REPO = Path(__file__).resolve().parents[2]


def _load_cli_module() -> Any:
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


def _candidate(action: list[Any], action_type: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        action=tuple(action),
        action_type=action_type,
        entity_slot=0,
        card_mask=0,
        target_mask=0,
        logp=-0.1,
        label=str(action),
    )


def _baseline(
    action: list[Any],
    *,
    prob: float = 0.5,
    expected_score: float | None = 100.0,
) -> ActionDecision:
    return ActionDecision(
        schema_version="1.0.0",
        mode=OperationMode.FSD,
        should_execute=True,
        action=list(action),
        proposals=[
            ActionProposal(
                action=list(action),
                score=0.5,
                prob=float(prob),
                label=str(action),
            )
        ],
        expected_score=expected_score,
        p_win=0.5,
        source="stub_policy",
    )


def _decision(
    *,
    best_action: Any = 1,
    scores: list[float] | None = None,
    chunks: int = 2,
    rollouts: int = 24,
    valid_worlds: int | None = 24,
    cancelled: bool = False,
    early_stopped: bool = False,
    error: str | None = None,
) -> SchedulerDecision:
    scores = scores if scores is not None else [0.50, 0.52]
    return SchedulerDecision(
        status="ready",
        best_action=best_action,
        scores=list(scores),
        q_values=list(scores),
        pimc_chunks=chunks,
        pimc_early_stopped=early_stopped,
        pimc_cancelled=cancelled,
        rollouts_done=rollouts,
        valid_worlds=(
            int(rollouts) if valid_worlds is None else int(valid_worlds)
        ),
        search_delta=scores[1] - scores[0] if len(scores) > 1 else None,
        error=error,
    )


class OverlapPimcOverrideGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_cli_module()

    def _map(
        self,
        decision: SchedulerDecision,
        *,
        baseline: ActionDecision,
        candidates: list[Any],
        snapshot: dict[str, Any] | None = None,
    ) -> ActionDecision:
        snapshot = snapshot if snapshot is not None else normal_snapshot()
        policy = SimpleNamespace(rerolls_this_shop=0)
        return self.cli._map_overlap_scheduler_decision(
            decision,
            candidates=candidates,
            baseline=baseline,
            snapshot=snapshot,
            policy=policy,
        )

    def test_high_confidence_discard_rejects_weak_playhand(self) -> None:
        baseline = _baseline(["Discard", [0, 1]], prob=0.99, expected_score=100.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        # Weak margin 0.02 at high policy confidence (0.99).
        decision = _decision(scores=[0.50, 0.52])
        result = self._map(
            decision,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(chips=0.0, blind_chips=300.0),
        )
        self.assertIs(result, baseline)
        self.assertEqual(result.action, ["Discard", [0, 1]])
        extra = decision.metadata
        self.assertFalse(extra["override_accepted"])
        self.assertEqual(
            extra["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        self.assertAlmostEqual(extra["policy_prob"], 0.99)
        self.assertAlmostEqual(extra["search_delta"], 0.02)
        telemetry = self.cli._overlap_decision_telemetry(
            decision, fallback_pacing="normal", default_status="on"
        )
        self.assertIs(telemetry["override_accepted"], False)
        self.assertEqual(
            telemetry["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        self.assertEqual(
            telemetry["overlap_pimc_override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        self.assertAlmostEqual(telemetry["policy_prob"], 0.99)
        self.assertAlmostEqual(telemetry["search_delta"], 0.02)
        self.assertEqual(telemetry["valid_worlds"], 24)

    def test_incomplete_or_low_world_search_rejected(self) -> None:
        baseline = _baseline(["Discard", [0, 1]], prob=0.99, expected_score=100.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        for decision, expected in (
            (
                _decision(scores=[0.50, 0.30], chunks=0, rollouts=0, valid_worlds=0),
                "insufficient_chunks",
            ),
            (
                _decision(
                    scores=[0.50, 0.30],
                    rollouts=OVERRIDE_GUARD_MIN_ROLLOUTS - 1,
                    valid_worlds=OVERRIDE_GUARD_MIN_VALID_WORLDS - 1,
                ),
                "insufficient_rollouts",
            ),
            (
                _decision(
                    scores=[0.50, 0.30],
                    rollouts=24,
                    valid_worlds=OVERRIDE_GUARD_MIN_VALID_WORLDS - 1,
                ),
                "insufficient_valid_worlds",
            ),
            (
                _decision(
                    scores=[0.50, 0.30],
                    rollouts=3,
                    valid_worlds=3,
                    cancelled=True,
                ),
                "cancelled_insufficient",
            ),
        ):
            with self.subTest(expected=expected):
                result = self._map(
                    decision,
                    baseline=baseline,
                    candidates=candidates,
                    snapshot=normal_snapshot(chips=0.0, blind_chips=300.0),
                )
                self.assertIs(result, baseline)
                self.assertEqual(
                    decision.metadata["override_rejected_reason"], expected
                )

    def test_high_confidence_open_booster_rejects_next_round(self) -> None:
        baseline = _baseline(["OpenBooster", 0], prob=0.85, expected_score=0.0)
        candidates = [
            _candidate(["OpenBooster", 0]),
            _candidate(["NextRound"], action_type=18),
        ]
        snapshot = {
            "phase": "shop",
            "chips": 0.0,
            "blind_chips": 300.0,
            "shop_boosters": [{"key": "p_arcana_normal_1"}],
        }
        decision = _decision(scores=[0.20, 0.21])
        result = self._map(
            decision, baseline=baseline, candidates=candidates, snapshot=snapshot
        )
        self.assertIs(result, baseline)
        self.assertEqual(result.action, ["OpenBooster", 0])
        self.assertFalse(decision.metadata["override_accepted"])
        self.assertEqual(
            decision.metadata["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        self.assertEqual(decision.metadata["search_action_type"], "NextRound")
        # Explicit non-PlayHand lethal flag cannot turn NextRound into lethal.
        decision.search_lethal = True
        decision.extra["clears_blind"] = True
        decision2 = _decision(scores=[0.20, 0.30])
        decision2.search_lethal = True
        decision2.extra["clears_blind"] = True
        result2 = self._map(
            decision2, baseline=baseline, candidates=candidates, snapshot=snapshot
        )
        self.assertIs(result2, baseline)
        self.assertEqual(
            decision2.metadata["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )

    def test_confirmed_immediate_lethal_playhand_overrides_high_confidence_discard(
        self,
    ) -> None:
        baseline = _baseline(["Discard", [0, 1]], prob=0.99, expected_score=100.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        # chips 200 + public snapshot expected 350 >= blind_chips 500 -> lethal.
        decision = _decision(scores=[0.50, 0.05])
        result = self._map(
            decision,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(
                chips=200.0, blind_chips=500.0, est_score=350.0
            ),
        )
        self.assertIsNot(result, baseline)
        self.assertEqual(result.action, ["PlayHand", [0, 1]])
        self.assertIn("overlap_pimc", result.source)
        self.assertTrue(decision.metadata["override_accepted"])
        self.assertEqual(decision.metadata["override_guard_reason"], "accepted_lethal")
        self.assertTrue(decision.metadata["search_lethal"])
        self.assertIsNone(decision.metadata["override_rejected_reason"])
        telemetry = self.cli._overlap_decision_telemetry(
            decision, fallback_pacing="normal", default_status="on"
        )
        self.assertIs(telemetry["override_accepted"], True)
        self.assertIsNone(telemetry["override_rejected_reason"])
        self.assertTrue(telemetry["search_lethal"])

    def test_baseline_expected_score_alone_never_confirms_lethal(self) -> None:
        # Baseline Discard's expected_score is a best-play estimate, not the
        # mapped PlayHand candidate's own expected score: must not be lethal.
        baseline = _baseline(["Discard", [0, 1]], prob=0.99, expected_score=999.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        decision = _decision(scores=[0.50, 0.52])
        result = self._map(
            decision,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(chips=200.0, blind_chips=500.0),
        )
        self.assertIs(result, baseline)
        self.assertEqual(result.action, ["Discard", [0, 1]])
        self.assertFalse(decision.metadata["search_lethal"])
        self.assertEqual(
            decision.metadata["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        # Candidate-specific expected_score OR public snapshot est_score can
        # still confirm lethal.
        candidate_lethal = _candidate(["PlayHand", [0, 1]], action_type=3)
        candidate_lethal.expected_score = 350.0
        decision_c = _decision(scores=[0.50, 0.05])
        baseline_c = _baseline(
            ["Discard", [0, 1]], prob=0.99, expected_score=1.0
        )
        result_c = self._map(
            decision_c,
            baseline=baseline_c,
            candidates=[_candidate(["Discard", [0, 1]]), candidate_lethal],
            snapshot=normal_snapshot(chips=200.0, blind_chips=500.0),
        )
        self.assertIsNot(result_c, baseline_c)
        self.assertEqual(result_c.action, ["PlayHand", [0, 1]])
        self.assertTrue(decision_c.metadata["search_lethal"])

    def test_high_confidence_sufficient_margin_and_worlds_allows_override(self) -> None:
        baseline = _baseline(["Discard", [0, 1]], prob=0.99, expected_score=100.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        delta = OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V + 0.05
        decision = _decision(
            scores=[0.40, 0.40 + delta],
            rollouts=32,
            valid_worlds=32,
        )
        result = self._map(
            decision,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(chips=0.0, blind_chips=300.0),
        )
        self.assertIsNot(result, baseline)
        self.assertEqual(result.action, ["PlayHand", [0, 1]])
        self.assertTrue(decision.metadata["override_accepted"])
        self.assertEqual(
            decision.metadata["override_guard_reason"],
            "accepted_high_confidence_margin",
        )
        self.assertAlmostEqual(decision.metadata["search_delta"], delta)

    def test_low_confidence_normal_margin_allowed(self) -> None:
        baseline = _baseline(["Discard", [0, 1]], prob=0.40, expected_score=100.0)
        candidates = [
            _candidate(["Discard", [0, 1]]),
            _candidate(["PlayHand", [0, 1]], action_type=3),
        ]
        delta = OVERRIDE_GUARD_MIN_DELTA_V + 0.05
        decision = _decision(scores=[0.40, 0.40 + delta])
        result = self._map(
            decision,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(chips=0.0, blind_chips=300.0),
        )
        self.assertIsNot(result, baseline)
        self.assertEqual(result.action, ["PlayHand", [0, 1]])
        self.assertEqual(
            decision.metadata["override_guard_reason"], "accepted_margin"
        )
        # Same low-confidence margin below normal threshold is rejected.
        decision_low = _decision(
            scores=[0.40, 0.40 + (OVERRIDE_GUARD_MIN_DELTA_V * 0.5)]
        )
        result_low = self._map(
            decision_low,
            baseline=baseline,
            candidates=candidates,
            snapshot=normal_snapshot(chips=0.0, blind_chips=300.0),
        )
        self.assertIs(result_low, baseline)
        self.assertEqual(
            decision_low.metadata["override_rejected_reason"],
            "margin_below_threshold",
        )

    def test_next_round_allowed_over_low_confidence_buy_and_same_action_preserved(
        self,
    ) -> None:
        candidates = [
            _candidate(["OpenBooster", 0]),
            _candidate(["NextRound"], action_type=18),
        ]
        snapshot = {"phase": "shop", "shop_boosters": [], "shop_items": []}
        baseline_low = _baseline(["OpenBooster", 0], prob=0.30, expected_score=0.0)
        delta = OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V + 0.05
        decision = _decision(scores=[0.30, 0.30 + delta])
        result = self._map(
            decision,
            baseline=baseline_low,
            candidates=candidates,
            snapshot=snapshot,
        )
        self.assertIsNot(result, baseline_low)
        self.assertEqual(result.action, ["NextRound"])
        self.assertEqual(
            decision.metadata["override_guard_reason"], "accepted_margin"
        )
        # Baseline already NextRound: no override, baseline action retained.
        baseline_next = _baseline(["NextRound"], prob=0.99, expected_score=None)
        decision_next = _decision(scores=[0.50, 0.50])
        result_next = self._map(
            decision_next,
            baseline=baseline_next,
            candidates=[_candidate(["NextRound"]), _candidate(["NextRound"])],
            snapshot=snapshot,
        )
        self.assertEqual(result_next.action, ["NextRound"])

    def test_scheduler_extracts_search_credibility_and_margin(self) -> None:
        class _ResultSession(FakeSession):
            def start_or_run_chunks(self, *args: Any, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    best_action=1,
                    scores=[0.40, 0.65],
                    q_values=[0.40, 0.65],
                    chunks_done=2,
                    rollouts_done=20,
                    valid_rollout_counts=[10, 10],
                    elapsed_ms=1.0,
                    early_stopped=False,
                    cancelled=False,
                    finished=True,
                    top1_top2_margin=0.25,
                    early_stop_reason=None,
                )

        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(
                pacing_mode="turbo",
                dwell_windows_s={"selecting_hand": (0.0, 0.0)},
            ),
            session=_ResultSession(),
        )
        try:
            snap = normal_snapshot()
            pending = scheduler.on_public_state(
                snap,
                {"snapshot": snap},
                [True, True],
                fsd_meta={
                    "phase_ready": True,
                    "anim_idle": False,
                    "state_fingerprint": "fp-guard-metrics",
                },
            )
            self.assertEqual(pending.status, "pending")
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            ready = scheduler.on_public_state(
                snap,
                {"snapshot": snap},
                [True, True],
                fsd_meta={
                    "phase_ready": False,
                    "anim_idle": True,
                    "state_fingerprint": "fp-guard-metrics",
                },
            )
            self.assertEqual(ready.status, "ready")
            self.assertEqual(ready.valid_worlds, 20)
            self.assertAlmostEqual(ready.search_delta, 0.25)
            self.assertAlmostEqual(ready.search_top1_top2_margin, 0.25)
            self.assertTrue(ready.search_finished)
            self.assertEqual(ready.metadata["valid_worlds"], 20)
            self.assertAlmostEqual(ready.metadata["search_delta"], 0.25)
        finally:
            scheduler.close()


class LiveLoopOverrideGuardTelemetryTest(unittest.TestCase):
    """Exercises production order: telemetry before mapping, then merged."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_cli_module()

    def _run_live_step(
        self,
        *,
        scores: list[float],
        candidate_expected_score: float | None = None,
    ) -> tuple[int, Any, list[dict[str, Any]]]:
        cli = self.cli
        view = _add_hand_cards(
            _make_selecting_hand_view(ante=1, round_num=1, hands_left=4)
        )
        sample = _exporter_sample(
            view,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-live-guard-order",
                "terminal_state": False,
                "inactive_phase": None,
                "hand_cards_n": 8,
            },
        )
        source = _SeqStateSource([sample])

        class _OkRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.calls: list[tuple[str, Any]] = []

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return {"state": "SELECTING_HAND"}

            def call(self, method: str, params: Any = None, **_kw: Any) -> Any:
                self.calls.append((method, params))
                return {"ok": True}

        rpc = _OkRPC()

        class _GuardPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}
                self.last_timing_info = {"infer_ms": 0.1}
                self.rerolls_this_shop = 0

            def _decide(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **_k: Any
            ) -> ActionDecision:
                action = ["Discard", [0, 1]]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[
                        ActionProposal(
                            action=list(action),
                            score=0.5,
                            prob=0.99,
                            label="Discard",
                        )
                    ],
                    p_win=0.5,
                    expected_score=100.0,
                    source="stub_policy",
                )

            def decide(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **kw: Any
            ) -> ActionDecision:
                return self._decide(snapshot, mask, **kw)

            def decide_with_pimc_candidates(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **kw: Any
            ) -> tuple[ActionDecision, list[Any]]:
                baseline = self._decide(snapshot, mask, **kw)
                play_candidate = SimpleNamespace(
                    action=("PlayHand", [0, 1]),
                    action_type=3,
                    entity_slot=0,
                    card_mask=0,
                    target_mask=0,
                    logp=-0.1,
                    label="PlayHand",
                )
                if candidate_expected_score is not None:
                    play_candidate.expected_score = float(candidate_expected_score)
                return baseline, [
                    SimpleNamespace(
                        action=("Discard", [0, 1]),
                        action_type=4,
                        entity_slot=0,
                        card_mask=0,
                        target_mask=0,
                        logp=-0.05,
                        label="Discard",
                    ),
                    play_candidate,
                ]

        class _GuardSession:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def start_or_run_chunks(self, *_a: Any, **_k: Any) -> Any:
                return SimpleNamespace(
                    best_action=1,
                    scores=list(scores),
                    q_values=list(scores),
                    chunks_done=2,
                    rollouts_done=24,
                    valid_rollout_counts=[12, 12],
                    elapsed_ms=1.0,
                    early_stopped=False,
                    cancelled=False,
                    finished=True,
                    top1_top2_margin=float(scores[1] - scores[0]),
                    early_stop_reason=None,
                )

            def close(self) -> None:
                pass

        class _GuardCancel:
            def cancel(self) -> None:
                pass

            def reset(self) -> None:
                pass

            def is_cancelled(self) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hud_dir = tmp_path / "hud"
            log_path = tmp_path / "live_guard.jsonl"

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
                        lambda: (_GuardSession, _GuardCancel, None),
                    )
                )

            code, combined, _client = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=1,
                policy_cls=_GuardPolicy,
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--live-overlap-normal-dwell-min-ms",
                    "0",
                    "--live-overlap-normal-dwell-max-ms",
                    "400",
                    "--hud-dir",
                    str(hud_dir),
                    "--log-jsonl",
                    str(log_path),
                    "--delay-ms",
                    "0",
                ],
            )
            records: list[dict[str, Any]] = []
            if log_path.exists():
                records = [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            return code, (combined, rpc, records), records

    def test_live_loop_rejected_override_telemetry_in_step_record(self) -> None:
        code, bundle, records = self._run_live_step(scores=[0.50, 0.52])
        combined, rpc, _records = bundle
        self.assertEqual(code, 0, combined)
        methods = [method for method, _params in rpc.calls]
        self.assertIn("discard", methods, f"baseline Discard must be retained: {methods}")
        self.assertNotIn("play", methods)
        matching = [
            r for r in records if r.get("override_rejected_reason") is not None
        ]
        self.assertTrue(
            matching,
            f"live step record missing rejected-reason telemetry: {records}",
        )
        rec = matching[0]
        self.assertIs(rec.get("override_accepted"), False)
        self.assertEqual(
            rec.get("override_rejected_reason"),
            "margin_below_high_confidence_threshold",
        )
        self.assertAlmostEqual(float(rec["policy_prob"]), 0.99)
        self.assertAlmostEqual(float(rec["search_delta"]), 0.02)
        self.assertEqual(rec.get("overlap_pimc_override_rejected_reason"),
                         "margin_below_high_confidence_threshold")

    def test_live_loop_accepted_sufficient_margin_telemetry_in_step_record(self) -> None:
        code, bundle, records = self._run_live_step(scores=[0.40, 0.70])
        combined, rpc, _records = bundle
        self.assertEqual(code, 0, combined)
        methods = [method for method, _params in rpc.calls]
        self.assertIn("play", methods, f"sufficient margin should override: {methods}")
        matching = [r for r in records if r.get("override_accepted") is True]
        self.assertTrue(
            matching,
            f"live step record missing accepted-override telemetry: {records}",
        )
        rec = matching[0]
        self.assertIsNone(rec.get("override_rejected_reason"))
        self.assertEqual(rec.get("override_guard_reason"), "accepted_high_confidence_margin")
        self.assertAlmostEqual(float(rec["search_delta"]), 0.30)

    def _run_live_step_rotating_log(
        self,
        *,
        scores: list[float],
        best_action: int = 1,
    ) -> tuple[int, str, list[str], list[dict[str, Any]]]:
        """Run the real auto-rotate AsyncRunLogger/LiveLogRotator JSONL path."""
        import balatro_fsd.bridge.live_log_rotator as rotator_mod

        cli = self.cli
        view = _add_hand_cards(
            _make_selecting_hand_view(ante=1, round_num=1, hands_left=4)
        )
        sample = _exporter_sample(
            view,
            fsd_meta={
                "phase_ready": True,
                "anim_idle": True,
                "state_fingerprint": "fp-live-guard-rotating",
                "terminal_state": False,
                "inactive_phase": None,
                "hand_cards_n": 8,
            },
        )
        source = _SeqStateSource([sample])

        class _OkRPC:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.calls: list[tuple[str, Any]] = []

            def check_health(self) -> dict[str, Any]:
                return {"status": "ok"}

            def gamestate(self) -> dict[str, Any]:
                return {"state": "SELECTING_HAND"}

            def call(self, method: str, params: Any = None, **_kw: Any) -> Any:
                self.calls.append((method, params))
                return {"ok": True}

        rpc = _OkRPC()

        class _GuardPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_a: Any, **_k: Any) -> None:
                self.last_card_target_info: dict[str, Any] = {}
                self.last_reroll_guard_info: dict[str, Any] = {}
                self.last_timing_info = {"infer_ms": 0.1}
                self.rerolls_this_shop = 0

            def _decide(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **_k: Any
            ) -> ActionDecision:
                action = ["Discard", [0, 1]]
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=action,
                    proposals=[
                        ActionProposal(
                            action=list(action),
                            score=0.5,
                            prob=0.99,
                            label="Discard",
                        )
                    ],
                    p_win=0.5,
                    expected_score=100.0,
                    source="stub_policy",
                )

            def decide(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **kw: Any
            ) -> ActionDecision:
                return self._decide(snapshot, mask, **kw)

            def decide_with_pimc_candidates(
                self, snapshot: dict[str, Any], mask: dict[str, Any], **kw: Any
            ) -> tuple[ActionDecision, list[Any]]:
                baseline = self._decide(snapshot, mask, **kw)
                return baseline, [
                    SimpleNamespace(
                        action=("Discard", [0, 1]),
                        action_type=4,
                        entity_slot=0,
                        card_mask=0,
                        target_mask=0,
                        logp=-0.05,
                        label="Discard",
                    ),
                    SimpleNamespace(
                        action=("PlayHand", [0, 1]),
                        action_type=3,
                        entity_slot=0,
                        card_mask=0,
                        target_mask=0,
                        logp=-0.1,
                        label="PlayHand",
                    ),
                ]

        class _GuardSession:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def start_or_run_chunks(self, *_a: Any, **_k: Any) -> Any:
                return SimpleNamespace(
                    best_action=best_action,
                    scores=list(scores),
                    q_values=list(scores),
                    chunks_done=2,
                    rollouts_done=24,
                    valid_rollout_counts=[12, 12],
                    elapsed_ms=1.0,
                    early_stopped=False,
                    cancelled=False,
                    finished=True,
                    top1_top2_margin=abs(float(scores[1] - scores[0])),
                    early_stop_reason=None,
                )

            def close(self) -> None:
                pass

        class _GuardCancel:
            def cancel(self) -> None:
                pass

            def reset(self) -> None:
                pass

            def is_cancelled(self) -> bool:
                return False

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hud_dir = tmp_path / "hud"
            live_log_dir = tmp_path / "live_logs"

            def patch_cli(stack: contextlib.ExitStack, mod: Any) -> None:
                stack.enter_context(
                    mock.patch.object(
                        rotator_mod, "DEFAULT_LIVE_LOG_DIR", live_log_dir
                    )
                )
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
                        lambda: (_GuardSession, _GuardCancel, None),
                    )
                )

            code, combined, _client = _run_agent_with_cli(
                cli,
                patch_cli=patch_cli,
                max_steps=1,
                policy_cls=_GuardPolicy,
                auto_log=True,
                extra_args=[
                    "--state-source",
                    "exporter",
                    "--exporter-host",
                    "127.0.0.1",
                    "--exporter-port",
                    "0",
                    "--exporter-receive-timeout-s",
                    "0.1",
                    "--live-overlap-pimc",
                    "--pacing",
                    "normal",
                    "--live-overlap-normal-dwell-min-ms",
                    "0",
                    "--live-overlap-normal-dwell-max-ms",
                    "400",
                    "--hud-dir",
                    str(hud_dir),
                    "--delay-ms",
                    "0",
                ],
            )
            log_files = sorted(live_log_dir.glob("*.jsonl"))
            self.assertEqual(
                len(log_files),
                1,
                f"expected exactly one rotating live log in {live_log_dir}: {log_files}",
            )
            records = [
                json.loads(line)
                for line in log_files[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            methods = [method for method, _params in rpc.calls]
            return code, combined, methods, records

    def test_rotating_live_log_writes_guard_fields_on_rejected_ready_step(self) -> None:
        code, combined, methods, records = self._run_live_step_rotating_log(
            scores=[0.50, 0.52], best_action=1
        )
        self.assertEqual(code, 0, combined)
        self.assertIn("discard", methods, methods)
        self.assertNotIn("play", methods, methods)
        steps = [
            r
            for r in records
            if r.get("event") == "step" and r.get("overlap_pimc_status") == "ready"
        ]
        self.assertEqual(len(steps), 1, records)
        rec = steps[0]
        for key in (
            "override_accepted",
            "override_rejected_reason",
            "policy_prob",
            "search_delta",
        ):
            self.assertIn(key, rec, f"missing {key} in rotating live log: {rec}")
        self.assertIs(rec["override_accepted"], False)
        self.assertEqual(
            rec["override_rejected_reason"],
            "margin_below_high_confidence_threshold",
        )
        self.assertAlmostEqual(float(rec["policy_prob"]), 0.99)
        self.assertAlmostEqual(float(rec["search_delta"]), 0.02)

    def test_rotating_live_log_writes_guard_fields_on_accepted_ready_step(self) -> None:
        code, combined, methods, records = self._run_live_step_rotating_log(
            scores=[0.40, 0.70], best_action=1
        )
        self.assertEqual(code, 0, combined)
        self.assertIn("play", methods, methods)
        steps = [
            r
            for r in records
            if r.get("event") == "step" and r.get("overlap_pimc_status") == "ready"
        ]
        self.assertEqual(len(steps), 1, records)
        rec = steps[0]
        for key in (
            "override_accepted",
            "override_rejected_reason",
            "policy_prob",
            "search_delta",
        ):
            self.assertIn(key, rec, f"missing {key} in rotating live log: {rec}")
        self.assertIs(rec["override_accepted"], True)
        self.assertIsNone(rec["override_rejected_reason"])
        self.assertAlmostEqual(float(rec["policy_prob"]), 0.99)
        self.assertAlmostEqual(float(rec["search_delta"]), 0.30)

    def test_rotating_live_log_writes_guard_fields_on_same_action_ready_step(self) -> None:
        code, combined, methods, records = self._run_live_step_rotating_log(
            scores=[0.60, 0.50], best_action=0
        )
        self.assertEqual(code, 0, combined)
        self.assertIn("discard", methods, methods)
        steps = [
            r
            for r in records
            if r.get("event") == "step" and r.get("overlap_pimc_status") == "ready"
        ]
        self.assertEqual(len(steps), 1, records)
        rec = steps[0]
        for key in (
            "override_accepted",
            "override_rejected_reason",
            "policy_prob",
            "search_delta",
        ):
            self.assertIn(key, rec, f"missing {key} in rotating live log: {rec}")
        self.assertIs(rec["override_accepted"], False)
        self.assertEqual(rec["override_rejected_reason"], "same_action")
        self.assertAlmostEqual(float(rec["policy_prob"]), 0.99)
        self.assertAlmostEqual(float(rec["search_delta"]), 0.0)


if __name__ == "__main__":
    unittest.main()
