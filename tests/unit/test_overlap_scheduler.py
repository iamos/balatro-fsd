"""CPU-only tests for the live adaptive overlap PIMC scheduler.

All Worker-1 anytime PIMC session/cancel-handle dependencies are injected
mocks, so this module needs no native extension, torch, or GPU.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any

from balatro_fsd.live.overlap_scheduler import (
    DEFAULT_DWELL_WINDOWS_S,
    NORMAL_DWELL_WINDOWS_S,
    TURBO_CRISIS_GRACE_CAP_MS,
    LocalPimcCancelHandle,
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
    decide_compute_eligibility,
    dwell_window_for_phase,
    is_turbo_grace_eligible,
    normalize_pacing_mode,
    resolve_pacing_mode,
    turbo_grace_budget_ms,
)

REQUIRED_METADATA_KEYS = {
    "pacing_mode",
    "anim_overlap_ms",
    "dwell_pad_ms",
    "pimc_chunks",
    "pimc_early_stopped",
    "pimc_cancelled",
    "fingerprint_mismatch",
    "best_action",
    "fallback",
    "skip_reason",
}


def make_result(
    action: Any = ("PlayHand", [0]),
    *,
    chunks: int = 3,
    rollouts: int = 12,
    early: bool = False,
    cancelled: bool = False,
    scores: list[float] | None = None,
) -> SimpleNamespace:
    scores = scores if scores is not None else [0.5, 0.2]
    return SimpleNamespace(
        best_action=action,
        scores=scores,
        q_values=scores,
        chunks_done=chunks,
        rollouts_done=rollouts,
        elapsed_ms=1.5,
        early_stopped=early,
        cancelled=cancelled,
    )


def wait_until(predicate: Any, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for condition")
        time.sleep(0.001)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = float(start)
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += float(seconds)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.t += float(seconds)


class FakeCancelHandle:
    def __init__(self, *, initially_cancelled: bool = False) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self.cancel_count = 0
        self.reset_count = 0
        if initially_cancelled:
            self._event.set()

    def cancel(self) -> None:
        with self._lock:
            self.cancel_count += 1
            self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def reset(self) -> None:
        with self._lock:
            self.reset_count += 1
            self._event.clear()


class FakeSession:
    """Scripted anytime session with call capture and optional per-call handler."""

    def __init__(self, handler: Any = None) -> None:
        self._handler = handler or (lambda idx, call: make_result())
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.entered = threading.Event()
        self.call_count = 0
        self.close_count = 0

    def start_or_run_chunks(
        self,
        obs_payload: Any,
        legal_mask: Any,
        chunk_size: int,
        max_chunks: int,
        early_stop_margin: float,
        cancel_handle: Any,
    ) -> Any:
        with self._lock:
            idx = self.call_count
            self.call_count += 1
            call = {
                "index": idx,
                "obs_payload": obs_payload,
                "legal_mask": legal_mask,
                "chunk_size": chunk_size,
                "max_chunks": max_chunks,
                "early_stop_margin": early_stop_margin,
                "cancel_handle": cancel_handle,
                "was_cancelled_at_start": bool(
                    getattr(cancel_handle, "is_cancelled", lambda: False)()
                ),
            }
            self.calls.append(call)
        self.entered.set()
        result = self._handler(idx, call)
        call["result"] = result
        return result

    def close(self) -> None:
        self.close_count += 1


def blocking_until_cancel_result(
    action: Any = ("PlayHand", [0]),
    *,
    chunks: int = 2,
    rollouts: int = 8,
) -> Any:
    def handler(_idx: int, call: dict[str, Any]) -> SimpleNamespace:
        handle = call["cancel_handle"]
        deadline = time.monotonic() + 2.0
        while not handle.is_cancelled() and time.monotonic() < deadline:
            time.sleep(0.0005)
        return make_result(action, chunks=chunks, rollouts=rollouts, cancelled=True)

    return handler


def normal_snapshot(**overrides: Any) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "phase": "selecting_hand",
        "ante": 1,
        "round": 1,
        "hands_left": 4,
        "chips": 0.0,
        "blind_chips": 300.0,
        "blind": {"key": "bl_small", "is_boss": False, "chips_required": 300.0},
    }
    snap.update(overrides)
    return snap


def meta(
    *,
    phase_ready: bool = False,
    anim_idle: bool = False,
    fingerprint: str | None = None,
    pacing_override: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "phase_ready": phase_ready,
        "anim_idle": anim_idle,
    }
    if fingerprint is not None:
        out["state_fingerprint"] = fingerprint
    if pacing_override is not None:
        out["pacing_mode_override"] = pacing_override
    return out


class TestPureHelpers(unittest.TestCase):
    def test_pacing_mode_resolution_and_normalization(self) -> None:
        self.assertEqual(normalize_pacing_mode(" TURBO "), "turbo")
        self.assertEqual(normalize_pacing_mode("normal"), "normal")
        self.assertIsNone(normalize_pacing_mode("warp"))
        self.assertIsNone(normalize_pacing_mode(None))
        self.assertEqual(resolve_pacing_mode("turbo", "normal", "normal"), "turbo")
        self.assertEqual(resolve_pacing_mode(None, "turbo", "normal"), "turbo")
        self.assertEqual(resolve_pacing_mode(None, None, "turbo"), "turbo")
        self.assertEqual(resolve_pacing_mode(None, None, "normal"), "normal")
        self.assertEqual(resolve_pacing_mode("bogus", None, "turbo"), "turbo")

    def test_dwell_windows_defaults_and_custom(self) -> None:
        self.assertEqual(NORMAL_DWELL_WINDOWS_S["pack_opening"], (0.8, 1.2))
        self.assertEqual(NORMAL_DWELL_WINDOWS_S["shop"], (0.5, 0.8))
        self.assertEqual(NORMAL_DWELL_WINDOWS_S["blind_select"], (0.5, 0.8))
        self.assertEqual(NORMAL_DWELL_WINDOWS_S["selecting_hand"], (0.5, 0.8))
        self.assertEqual(DEFAULT_DWELL_WINDOWS_S["pack_opening"], (0.8, 1.2))
        self.assertEqual(dwell_window_for_phase("pack_opening"), (0.8, 1.2))
        self.assertEqual(dwell_window_for_phase("unknown_phase"), (0.5, 0.8))
        cfg = OverlapSchedulerConfig(dwell_windows_s={"shop": (0.1, 0.3)})
        self.assertEqual(dwell_window_for_phase("shop", cfg), (0.1, 0.3))
        self.assertEqual(dwell_window_for_phase("pack_opening", cfg), (0.8, 1.2))

    def test_eligibility_skip_cases(self) -> None:
        cash_phase = decide_compute_eligibility({"phase": "round_eval"})
        self.assertFalse(cash_phase.run_pimc)
        self.assertEqual(cash_phase.tier, "skip")
        self.assertEqual(cash_phase.skip_reason, "cash_out")
        self.assertTrue(cash_phase.policy_only)

        cash_action = decide_compute_eligibility(
            {"phase": "shop", "action": ["CashOut"]}
        )
        self.assertFalse(cash_action.run_pimc)
        self.assertEqual(cash_action.skip_reason, "cash_out")

        simple_blind = decide_compute_eligibility({"phase": "blind_select"})
        self.assertFalse(simple_blind.run_pimc)
        self.assertEqual(simple_blind.skip_reason, "simple_blind_select")

        ambiguous_blind = decide_compute_eligibility(
            {"phase": "blind_select", "blind_choices": ["small", "big"]}
        )
        self.assertTrue(ambiguous_blind.run_pimc)
        self.assertEqual(ambiguous_blind.tier, "standard")
        self.assertIn("ambiguous_blind_select", ambiguous_blind.reasons)

        safe = decide_compute_eligibility(
            {
                "phase": "selecting_hand",
                "hands_left": 4,
                "chips": 100.0,
                "blind_chips": 300.0,
                "est_score": 200.0,
            }
        )
        self.assertFalse(safe.run_pimc)
        self.assertEqual(safe.skip_reason, "safe_hand_score")

        below_safe = decide_compute_eligibility(
            {
                "phase": "selecting_hand",
                "hands_left": 4,
                "chips": 100.0,
                "blind_chips": 300.0,
                "est_score": 199.0,
            }
        )
        self.assertTrue(below_safe.run_pimc)

        ratio_cfg = OverlapSchedulerConfig(safe_score_ratio=1.1)
        ratio_not_safe = decide_compute_eligibility(
            {
                "phase": "selecting_hand",
                "hands_left": 4,
                "chips": 100.0,
                "blind_chips": 300.0,
                "est_score": 210.0,
            },
            config=ratio_cfg,
        )
        self.assertTrue(ratio_not_safe.run_pimc)

        margin_cfg = OverlapSchedulerConfig(safe_score_margin=10.0)
        margin_not_safe = decide_compute_eligibility(
            {
                "phase": "selecting_hand",
                "hands_left": 4,
                "chips": 100.0,
                "blind_chips": 300.0,
                "est_score": 205.0,
            },
            config=margin_cfg,
        )
        self.assertTrue(margin_not_safe.run_pimc)

        inactive = decide_compute_eligibility({"phase": "game_over"})
        self.assertFalse(inactive.run_pimc)
        self.assertEqual(inactive.skip_reason, "inactive_phase")

    def test_eligibility_full_cases(self) -> None:
        crisis = decide_compute_eligibility(
            normal_snapshot(hands_left=2, ante=2, blind={"is_boss": False})
        )
        self.assertTrue(crisis.run_pimc)
        self.assertEqual(crisis.tier, "full")
        self.assertTrue(crisis.crisis)
        self.assertIn("crisis_hands_left", crisis.reasons)

        boss = decide_compute_eligibility(
            normal_snapshot(
                hands_left=4,
                ante=6,
                blind={"key": "bl_goad", "is_boss": True},
            )
        )
        self.assertTrue(boss.run_pimc)
        self.assertEqual(boss.tier, "full")
        self.assertTrue(boss.boss_danger)
        self.assertIn("ante6_8_boss", boss.reasons)

        boss8 = decide_compute_eligibility(
            normal_snapshot(
                hands_left=4,
                ante=8,
                blind={"key": "bl_ox", "is_boss": True},
            )
        )
        self.assertTrue(boss8.boss_danger)
        self.assertTrue(boss8.full)

        key_shop = decide_compute_eligibility(
            {
                "phase": "shop",
                "ante": 2,
                "shop_items": [{"key": "c_fool"}],
            }
        )
        self.assertTrue(key_shop.run_pimc)
        self.assertEqual(key_shop.tier, "full")
        self.assertTrue(key_shop.key_decision)
        self.assertIn("key_shop", key_shop.reasons)

        pack = decide_compute_eligibility(
            {"phase": "pack_opening", "pack_cards": [{"key": "j_ring_master"}]}
        )
        self.assertTrue(pack.run_pimc)
        self.assertEqual(pack.tier, "full")
        self.assertIn("key_pack", pack.reasons)

        standard = decide_compute_eligibility(
            normal_snapshot(hands_left=4, ante=1, blind={"is_boss": False})
        )
        self.assertTrue(standard.run_pimc)
        self.assertEqual(standard.tier, "standard")
        self.assertFalse(standard.crisis)

    def test_turbo_grace_budget_is_bounded(self) -> None:
        default_cfg = OverlapSchedulerConfig()
        self.assertGreaterEqual(default_cfg.turbo_crisis_grace_ms, 50.0)
        self.assertLessEqual(default_cfg.turbo_crisis_grace_ms, 80.0)
        self.assertEqual(
            default_cfg.turbo_crisis_bonus_ms,
            default_cfg.turbo_crisis_grace_ms,
        )
        capped = OverlapSchedulerConfig(turbo_crisis_grace_ms=500.0)
        self.assertEqual(capped.turbo_crisis_grace_ms, TURBO_CRISIS_GRACE_CAP_MS)
        zero = OverlapSchedulerConfig(turbo_crisis_grace_ms=-5.0)
        self.assertEqual(zero.turbo_crisis_grace_ms, 0.0)

        crisis = decide_compute_eligibility(normal_snapshot(hands_left=1))
        non_crisis = decide_compute_eligibility(normal_snapshot(hands_left=4))
        boss_danger = decide_compute_eligibility(
            normal_snapshot(hands_left=4, ante=7, blind={"is_boss": True})
        )
        pack = decide_compute_eligibility({"phase": "pack_opening"})
        for eligible in (crisis, boss_danger, pack):
            self.assertTrue(is_turbo_grace_eligible(eligible))
            budget = turbo_grace_budget_ms(eligible, default_cfg)
            self.assertGreater(budget, 0.0)
            self.assertLessEqual(budget, TURBO_CRISIS_GRACE_CAP_MS)
        self.assertFalse(is_turbo_grace_eligible(non_crisis))
        self.assertEqual(turbo_grace_budget_ms(non_crisis, default_cfg), 0.0)

    def test_local_cancel_handle_contract(self) -> None:
        handle = LocalPimcCancelHandle()
        self.assertFalse(handle.is_cancelled())
        handle.cancel()
        handle.cancel()
        self.assertTrue(handle.is_cancelled())
        handle.reset()
        self.assertFalse(handle.is_cancelled())


class TestSchedulerLifecycle(unittest.TestCase):
    def test_phase_ready_starts_single_background_and_matching_idle_ready(self) -> None:
        cancel_handles: list[FakeCancelHandle] = []

        def cancel_factory() -> FakeCancelHandle:
            handle = FakeCancelHandle()
            cancel_handles.append(handle)
            return handle

        clock = FakeClock(100.0)
        session = FakeSession(
            lambda _idx, _call: make_result(
                ("PlayHand", [0]), chunks=5, rollouts=20, early=True
            )
        )
        cfg = OverlapSchedulerConfig(
            dwell_windows_s={"selecting_hand": (0.0, 0.0)},
            chunk_size=4,
            max_chunks=24,
            early_stop_margin=0.05,
        )
        scheduler = OverlapPimcScheduler(
            cfg,
            session=session,
            cancel_handle_factory=cancel_factory,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        try:
            pending = scheduler.on_public_state(
                normal_snapshot(),
                "obs_A",
                {"can_play_hand": True},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_A"),
            )
            self.assertEqual(pending.status, "pending")
            self.assertEqual(session.call_count, 1)
            self.assertIn("pacing_mode", pending.metadata)
            self.assertTrue(pending.metadata.keys() >= REQUIRED_METADATA_KEYS)
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )

            duplicate = scheduler.on_public_state(
                normal_snapshot(),
                "obs_A",
                {"can_play_hand": True},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_A"),
            )
            self.assertEqual(duplicate.status, "pending")
            self.assertEqual(session.call_count, 1)

            clock.advance(0.05)
            ready = scheduler.on_public_state(
                normal_snapshot(),
                "obs_A",
                {"can_play_hand": True},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_A"),
            )
            self.assertEqual(ready.status, "ready")
            self.assertEqual(ready.best_action, ("PlayHand", [0]))
            self.assertEqual(ready.pimc_chunks, 5)
            self.assertEqual(ready.rollouts_done, 20)
            self.assertTrue(ready.pimc_early_stopped)
            self.assertFalse(ready.pimc_cancelled)
            self.assertFalse(ready.fingerprint_mismatch)
            self.assertAlmostEqual(ready.anim_overlap_ms, 50.0, places=3)
            self.assertEqual(ready.dwell_pad_ms, 0.0)
            self.assertEqual(session.calls[0]["obs_payload"], "obs_A")
            self.assertEqual(session.calls[0]["legal_mask"], {"can_play_hand": True})
            self.assertEqual(session.calls[0]["chunk_size"], 4)
            self.assertEqual(session.calls[0]["max_chunks"], 24)
            self.assertAlmostEqual(session.calls[0]["early_stop_margin"], 0.05)
            self.assertFalse(session.calls[0]["was_cancelled_at_start"])
            self.assertGreaterEqual(cancel_handles[0].reset_count, 1)
            self.assertGreaterEqual(cancel_handles[0].cancel_count, 1)
        finally:
            scheduler.close()

    def test_zero_extra_wait_when_already_done_and_overrun_no_pad(self) -> None:
        clock = FakeClock(100.0)
        session = FakeSession()
        cfg = OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.5, 0.8)})
        scheduler = OverlapPimcScheduler(
            cfg,
            session=session,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_done"),
            )
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            # Overrun past min dwell: no pad and no added wait.
            clock.advance(0.6)
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_done"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertEqual(clock.sleeps, [])
            self.assertLess(elapsed, 0.05)
            self.assertAlmostEqual(decision.anim_overlap_ms, 600.0, places=3)
        finally:
            scheduler.close()

    def test_normal_pads_early_completion_to_min_dwell_only(self) -> None:
        clock = FakeClock(100.0)
        session = FakeSession()
        cfg = OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.5, 0.8)})
        scheduler = OverlapPimcScheduler(
            cfg,
            session=session,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_early",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_early"),
            )
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            clock.advance(0.1)
            early = scheduler.on_public_state(
                normal_snapshot(),
                "obs_early",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_early"),
            )
            self.assertEqual(early.status, "ready")
            self.assertAlmostEqual(early.dwell_pad_ms, 400.0, places=3)
            self.assertEqual(len(clock.sleeps), 1)
            self.assertAlmostEqual(clock.sleeps[0], 0.4, places=4)
            self.assertAlmostEqual(clock(), 100.5, places=4)

            # New phase at 200, finish after min dwell -> no pad.
            scheduler.reset()
            clock.t = 200.0
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_slow",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_slow"),
            )
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            clock.advance(0.7)
            overrun = scheduler.on_public_state(
                normal_snapshot(),
                "obs_slow",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_slow"),
            )
            self.assertEqual(overrun.status, "ready")
            self.assertEqual(overrun.dwell_pad_ms, 0.0)
            self.assertEqual(len(clock.sleeps), 1)
        finally:
            scheduler.close()

    def test_normal_waits_for_background_within_dwell_budget(self) -> None:
        release = threading.Event()

        def handler(_idx: int, _call: dict[str, Any]) -> SimpleNamespace:
            release.wait(1.0)
            return make_result(("Discard", [0, 1]), chunks=6)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(
            dwell_windows_s={"selecting_hand": (0.0, 0.5)},
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_wait"),
            )
            self.assertTrue(session.entered.wait(1.0))
            threading.Timer(0.03, release.set).start()
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_wait"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("Discard", [0, 1]))
            self.assertGreaterEqual(elapsed, 0.02)
            self.assertLess(elapsed, 0.4)
            self.assertEqual(decision.dwell_pad_ms, 0.0)
        finally:
            scheduler.close()

    def test_normal_overrun_cancels_at_dwell_budget(self) -> None:
        session = FakeSession(blocking_until_cancel_result(("Discard", [2, 3])))
        cfg = OverlapSchedulerConfig(
            dwell_windows_s={"selecting_hand": (0.0, 0.03)},
            cancel_join_timeout_s=0.01,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_overrun"),
            )
            self.assertTrue(session.entered.wait(1.0))
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_overrun"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("Discard", [2, 3]))
            self.assertTrue(decision.pimc_cancelled)
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertGreaterEqual(elapsed, 0.02)
            self.assertLess(elapsed, 0.2)
        finally:
            scheduler.close()

    def test_turbo_match_still_running_cancels_and_returns_partial(self) -> None:
        session = FakeSession(blocking_until_cancel_result(("Discard", [1])))
        cfg = OverlapSchedulerConfig(
            pacing_mode="normal",
            cancel_join_timeout_s=0.02,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            pending = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(
                    phase_ready=True,
                    fingerprint="fp_turbo",
                    pacing_override="turbo",
                ),
            )
            self.assertEqual(pending.status, "pending")
            self.assertEqual(pending.pacing_mode, "turbo")
            self.assertTrue(session.entered.wait(1.0))
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(
                    anim_idle=True,
                    fingerprint="fp_turbo",
                    pacing_override="turbo",
                ),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("Discard", [1]))
            self.assertEqual(decision.pacing_mode, "turbo")
            self.assertTrue(decision.pimc_cancelled)
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertFalse(decision.fingerprint_mismatch)
            self.assertLess(elapsed, 0.1)
        finally:
            scheduler.close()


class TestTurboAndMismatch(unittest.TestCase):
    def test_turbo_non_urgent_does_not_wait_for_blocked_worker(self) -> None:
        release = threading.Event()

        def handler(_idx: int, _call: dict[str, Any]) -> SimpleNamespace:
            release.wait(0.2)
            return make_result(("PlayHand", [0]), cancelled=True)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(
            pacing_mode="turbo",
            cancel_join_timeout_s=0.005,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(hands_left=4),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_t0"),
            )
            self.assertTrue(session.entered.wait(1.0))
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(hands_left=4),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_t0"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "fallback")
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.fallback_reason, "turbo_zero_wait_cancelled")
            self.assertTrue(decision.pimc_cancelled)
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertLess(elapsed, 0.04)
        finally:
            release.set()
            scheduler.close()

    def test_turbo_crisis_waits_bounded_grace(self) -> None:
        release = threading.Event()

        def handler(_idx: int, _call: dict[str, Any]) -> SimpleNamespace:
            release.wait(1.0)
            return make_result(("PlayHand", [4]), chunks=7)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(
            pacing_mode="turbo",
            turbo_crisis_grace_ms=50.0,
            cancel_join_timeout_s=0.005,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(hands_left=1),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_crisis"),
            )
            self.assertTrue(session.entered.wait(1.0))
            threading.Timer(0.03, release.set).start()
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(hands_left=1),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_crisis"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("PlayHand", [4]))
            self.assertEqual(decision.pimc_chunks, 7)
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertGreaterEqual(elapsed, 0.015)
            self.assertLess(elapsed, 0.1)
        finally:
            release.set()
            scheduler.close()

    def test_turbo_crisis_grace_exhaustion_is_capped(self) -> None:
        release = threading.Event()

        def handler(_idx: int, _call: dict[str, Any]) -> SimpleNamespace:
            release.wait(1.0)
            return make_result(("PlayHand", [0]), cancelled=True)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(
            pacing_mode="turbo",
            turbo_crisis_grace_ms=50.0,
            cancel_join_timeout_s=0.005,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(hands_left=1),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_cap"),
            )
            self.assertTrue(session.entered.wait(1.0))
            start = time.monotonic()
            decision = scheduler.on_public_state(
                normal_snapshot(hands_left=1),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_cap"),
            )
            elapsed = time.monotonic() - start
            self.assertEqual(decision.status, "fallback")
            self.assertEqual(decision.fallback_reason, "turbo_crisis_grace_exhausted")
            self.assertEqual(decision.dwell_pad_ms, 0.0)
            self.assertTrue(decision.pimc_cancelled)
            self.assertGreaterEqual(elapsed, 0.035)
            self.assertLess(elapsed, 0.09)
        finally:
            release.set()
            scheduler.close()

    def test_fingerprint_mismatch_discards_stale_and_runs_latest_fallback(self) -> None:
        stale_returned = threading.Event()

        def handler(idx: int, call: dict[str, Any]) -> SimpleNamespace:
            if idx == 0:
                handle = call["cancel_handle"]
                deadline = time.monotonic() + 2.0
                while not handle.is_cancelled() and time.monotonic() < deadline:
                    time.sleep(0.0005)
                stale_returned.set()
                return make_result(("PlayHand", [9]), chunks=4, cancelled=True)
            self.assertEqual(call["obs_payload"], "obs_latest")
            self.assertEqual(call["legal_mask"], {"latest": True})
            return make_result(("PlayHand", [1]), chunks=1, rollouts=4)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(
            chunk_size=4,
            max_chunks=32,
            fallback_chunk_size=1,
            fallback_max_chunks=2,
            fallback_timeout_ms=500.0,
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_stale",
                {"old": True},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_old"),
            )
            self.assertTrue(session.entered.wait(1.0))
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs_latest",
                {"latest": True},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_new"),
                fallback_action=("Policy", []),
            )
            self.assertTrue(stale_returned.is_set())
            self.assertEqual(session.call_count, 2)
            self.assertEqual(session.calls[1]["obs_payload"], "obs_latest")
            self.assertEqual(session.calls[1]["legal_mask"], {"latest": True})
            self.assertEqual(session.calls[1]["chunk_size"], 1)
            self.assertEqual(session.calls[1]["max_chunks"], 2)
            self.assertEqual(decision.status, "fallback")
            self.assertTrue(decision.fingerprint_mismatch)
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.fallback_reason, "fingerprint_mismatch")
            self.assertEqual(decision.best_action, ("PlayHand", [1]))
            self.assertNotEqual(decision.best_action, ("PlayHand", [9]))
            self.assertTrue(decision.metadata["fingerprint_mismatch"])
            self.assertTrue(decision.metadata["fallback_ran"])
            self.assertEqual(decision.pimc_chunks, 1)
        finally:
            scheduler.close()

    def test_mismatch_without_latest_payload_returns_policy_fallback(self) -> None:
        session = FakeSession(blocking_until_cancel_result(("PlayHand", [8])))
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(cancel_join_timeout_s=0.05),
            session=session,
        )
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_old",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_old"),
            )
            self.assertTrue(session.entered.wait(1.0))
            decision = scheduler.on_public_state(
                normal_snapshot(),
                None,
                None,
                fsd_meta=meta(anim_idle=True, fingerprint="fp_new"),
                fallback_action=("NextRound", []),
            )
            self.assertEqual(session.call_count, 1)
            self.assertEqual(decision.status, "fallback")
            self.assertTrue(decision.fingerprint_mismatch)
            self.assertEqual(decision.fallback_reason, "fingerprint_mismatch_no_payload")
            self.assertEqual(decision.best_action, ("NextRound", []))
        finally:
            scheduler.close()

    def test_worker_exception_is_graceful(self) -> None:
        def handler(_idx: int, _call: dict[str, Any]) -> Any:
            raise RuntimeError("synthetic pimc failure")

        session = FakeSession(handler)
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.0, 0.0)}),
            session=session,
        )
        try:
            pending = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_err"),
            )
            self.assertEqual(pending.status, "pending")
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_err"),
                fallback_action=("NextRound", []),
            )
            self.assertEqual(decision.status, "fallback")
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.fallback_reason, "worker_exception")
            self.assertEqual(decision.best_action, ("NextRound", []))
            self.assertIn("RuntimeError", decision.error or "")
            self.assertFalse(decision.fingerprint_mismatch)
        finally:
            scheduler.close()

    def test_rapid_state_update_cancels_old_and_never_duplicates(self) -> None:
        def handler(idx: int, call: dict[str, Any]) -> SimpleNamespace:
            if idx == 0:
                handle = call["cancel_handle"]
                deadline = time.monotonic() + 2.0
                while not handle.is_cancelled() and time.monotonic() < deadline:
                    time.sleep(0.0005)
                return make_result(("Stale", []), cancelled=True)
            return make_result(("Fresh", [1]), chunks=2)

        session = FakeSession(handler)
        cfg = OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.0, 0.0)})
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_A",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_A"),
            )
            self.assertTrue(session.entered.wait(1.0))
            pending = scheduler.on_public_state(
                normal_snapshot(chips=50.0),
                "obs_B",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_B"),
            )
            self.assertEqual(pending.status, "pending")
            wait_until(lambda: session.call_count >= 2)
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.fingerprint == "fp_B"
                and scheduler._active_job.done.is_set()
            )
            # No duplicate thread for the same fingerprint.
            scheduler.on_public_state(
                normal_snapshot(chips=50.0),
                "obs_B",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_B"),
            )
            self.assertEqual(session.call_count, 2)
            decision = scheduler.on_public_state(
                normal_snapshot(chips=50.0),
                "obs_B",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_B"),
            )
            self.assertEqual(decision.status, "ready")
            self.assertEqual(decision.best_action, ("Fresh", [1]))
            self.assertFalse(decision.fingerprint_mismatch)
        finally:
            scheduler.close()


class TestCancelHandleAndPersistence(unittest.TestCase):
    def test_pre_cancelled_handle_is_reset_and_cancel_after_complete_safe(self) -> None:
        shared_handle = FakeCancelHandle(initially_cancelled=True)
        session = FakeSession()
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.0, 0.0)}),
            session=session,
            cancel_handle_factory=lambda: shared_handle,
        )
        try:
            scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_handle"),
            )
            self.assertTrue(session.entered.wait(1.0))
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            self.assertFalse(session.calls[0]["was_cancelled_at_start"])
            self.assertGreaterEqual(shared_handle.reset_count, 1)
            initial_cancel = shared_handle.cancel_count
            decision = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(anim_idle=True, fingerprint="fp_handle"),
            )
            self.assertEqual(decision.status, "ready")
            # Cleanup cancel after completion is idempotent/safe.
            self.assertGreaterEqual(shared_handle.cancel_count, initial_cancel + 1)
        finally:
            scheduler.close()

    def test_session_reused_across_states_reset_and_close(self) -> None:
        factory_calls = 0
        handles: list[FakeCancelHandle] = []

        def session_factory() -> FakeSession:
            nonlocal factory_calls
            factory_calls += 1
            return FakeSession()

        def cancel_factory() -> FakeCancelHandle:
            handle = FakeCancelHandle()
            handles.append(handle)
            return handle

        cfg = OverlapSchedulerConfig(
            dwell_windows_s={"selecting_hand": (0.0, 0.0)},
            cancel_join_timeout_s=0.02,
        )
        scheduler = OverlapPimcScheduler(
            cfg,
            session_factory=session_factory,
            cancel_handle_factory=cancel_factory,
        )
        try:
            for index in range(2):
                fp = f"fp_{index}"
                scheduler.on_public_state(
                    normal_snapshot(),
                    f"obs_{index}",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint=fp),
                )
                wait_until(
                    lambda: scheduler._active_job is not None
                    and scheduler._active_job.done.is_set()
                )
                decision = scheduler.on_public_state(
                    normal_snapshot(),
                    f"obs_{index}",
                    {},
                    fsd_meta=meta(anim_idle=True, fingerprint=fp),
                )
                self.assertEqual(decision.status, "ready")
                scheduler.reset()
            self.assertEqual(factory_calls, 1)
            # Start blocked job then reset cancels it without closing session.
            blocked_session = scheduler._session
            assert blocked_session is not None
            blocked_session._handler = blocking_until_cancel_result(
                ("PlayHand", [0])
            )
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_blocked",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_blocked"),
            )
            wait_until(lambda: len(handles) >= 3)
            scheduler.reset()
            self.assertFalse(scheduler.has_active_job)
            self.assertGreaterEqual(handles[-1].cancel_count, 1)
            self.assertEqual(blocked_session.close_count, 0)
            # Close cancels active work, closes session once, idempotent.
            scheduler.on_public_state(
                normal_snapshot(),
                "obs_close",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_close"),
            )
            wait_until(lambda: len(handles) >= 4)
            scheduler.close()
            scheduler.close()
            self.assertGreaterEqual(handles[-1].cancel_count, 1)
            self.assertEqual(blocked_session.close_count, 1)
            closed = scheduler.on_public_state(
                normal_snapshot(),
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_closed"),
                fallback_action=("Policy", []),
            )
            self.assertEqual(closed.status, "closed")
            self.assertEqual(closed.fallback_reason, "scheduler_closed")
            self.assertEqual(closed.best_action, ("Policy", []))
        finally:
            scheduler.close()

    def test_skip_cases_do_not_start_background_and_cancel_stale(self) -> None:
        session = FakeSession()
        cfg = OverlapSchedulerConfig(
            fallback_resolver=lambda _snap, _obs, _mask: ("Policy", ["skip"])
        )
        scheduler = OverlapPimcScheduler(cfg, session=session)
        try:
            cases = [
                (
                    {"phase": "round_eval"},
                    "cash_out",
                ),
                (
                    {"phase": "shop", "action": ["CashOut"], "shop_items": [{"key": "x"}]},
                    "cash_out",
                ),
                (
                    {"phase": "blind_select"},
                    "simple_blind_select",
                ),
                (
                    {
                        "phase": "selecting_hand",
                        "hands_left": 4,
                        "chips": 0.0,
                        "blind_chips": 300.0,
                        "est_score": 300.0,
                    },
                    "safe_hand_score",
                ),
            ]
            for idx, (snapshot, reason) in enumerate(cases):
                decision = scheduler.on_public_state(
                    snapshot,
                    "obs",
                    {},
                    fsd_meta=meta(
                        phase_ready=True,
                        fingerprint=f"fp_skip_{idx}",
                    ),
                )
                self.assertEqual(decision.status, "skip")
                self.assertEqual(decision.skip_reason, reason)
                self.assertEqual(decision.best_action, ("Policy", ["skip"]))
                self.assertFalse(decision.pimc_cancelled)
                self.assertEqual(decision.dwell_pad_ms, 0.0)
                self.assertEqual(session.call_count, 0)
                self.assertTrue(decision.metadata.keys() >= REQUIRED_METADATA_KEYS)

            # Skipping while an old background job is active cancels it.
            clock = FakeClock(0.0)
            blocking_session = FakeSession(blocking_until_cancel_result())
            blocking_scheduler = OverlapPimcScheduler(
                OverlapSchedulerConfig(
                    dwell_windows_s={"selecting_hand": (0.0, 0.0)},
                    cancel_join_timeout_s=0.02,
                ),
                session=blocking_session,
                clock=clock,
                sleep_fn=clock.sleep,
            )
            try:
                blocking_scheduler.on_public_state(
                    normal_snapshot(),
                    "obs",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint="fp_active"),
                )
                self.assertTrue(blocking_session.entered.wait(1.0))
                skipped = blocking_scheduler.on_public_state(
                    {"phase": "round_eval"},
                    "obs",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint="fp_cash"),
                    fallback_action=("CashOut", []),
                )
                self.assertEqual(skipped.status, "skip")
                self.assertEqual(skipped.skip_reason, "cash_out")
                self.assertTrue(skipped.fingerprint_mismatch)
                wait_until(lambda: blocking_session.call_count == 1)
            finally:
                blocking_scheduler.close()
        finally:
            scheduler.close()


class TestPacingOverrideAndPublicStateOnly(unittest.TestCase):
    def test_pacing_override_precedence_and_explicit_pacing(self) -> None:
        snapshot = {"phase": "round_eval"}

        def make_scheduler(pacing: str = "normal") -> OverlapPimcScheduler:
            return OverlapPimcScheduler(
                OverlapSchedulerConfig(
                    pacing_mode=pacing,
                    fallback_resolver=lambda _s, _o, _m: ("Policy", []),
                ),
                session=FakeSession(),
            )

        scheduler = make_scheduler("normal")
        try:
            override = scheduler.on_public_state(
                snapshot,
                "obs",
                {},
                fsd_meta=meta(
                    phase_ready=True,
                    fingerprint="fp_pace",
                    pacing_override="turbo",
                ),
                pacing_mode="normal",
            )
            self.assertEqual(override.pacing_mode, "turbo")
            explicit = scheduler.on_public_state(
                snapshot,
                "obs",
                {},
                fsd_meta=meta(
                    phase_ready=True,
                    fingerprint="fp_pace2",
                    pacing_override=None,
                ),
                pacing_mode="turbo",
            )
            self.assertEqual(explicit.pacing_mode, "turbo")
            invalid = scheduler.on_public_state(
                snapshot,
                "obs",
                {},
                fsd_meta=meta(
                    phase_ready=True,
                    fingerprint="fp_pace3",
                    pacing_override="warp",
                ),
            )
            self.assertEqual(invalid.pacing_mode, "normal")
        finally:
            scheduler.close()

        turbo_default = make_scheduler("turbo")
        try:
            decision = turbo_default.on_public_state(
                snapshot,
                "obs",
                {},
                fsd_meta=meta(phase_ready=True, fingerprint="fp_pace4"),
            )
            self.assertEqual(decision.pacing_mode, "turbo")
        finally:
            turbo_default.close()

    def test_hidden_state_fields_never_affect_fingerprint_or_duplicates(self) -> None:
        def public_snapshot(hidden: int) -> dict[str, Any]:
            snap = normal_snapshot(phase="selecting_hand", hands_left=4)
            snap.update(
                {
                    "hand": [
                        {"index": 0, "rank": "Ace", "suit": "Spades", "key": "S_A"}
                    ],
                    "seed": f"SECRET_SEED_{hidden}",
                    "rng_state": hidden * 17,
                    "deck_order": [hidden, hidden + 1],
                    "future_draws": ["H_A", "D_K"],
                    "hidden_deck_count": hidden,
                }
            )
            snap["hand"][0]["sort_id"] = hidden
            return snap

        public_first = public_snapshot(1)
        public_second = public_snapshot(2)
        first_elig = decide_compute_eligibility(public_first)
        second_elig = decide_compute_eligibility(public_second)
        self.assertEqual(first_elig.run_pimc, second_elig.run_pimc)
        self.assertEqual(first_elig.tier, second_elig.tier)

        session = FakeSession(
            blocking_until_cancel_result(("PlayHand", [0]))
        )
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(
                dwell_windows_s={"selecting_hand": (0.0, 0.0)},
                cancel_join_timeout_s=0.02,
            ),
            session=session,
        )
        try:
            first = scheduler.on_public_state(
                public_first,
                "public_obs",
                {"public_mask": True},
                fsd_meta=meta(phase_ready=True),
            )
            self.assertEqual(first.status, "pending")
            self.assertTrue(session.entered.wait(1.0))
            # Different hidden fields, identical public state/fingerprint: no duplicate thread.
            second = scheduler.on_public_state(
                public_second,
                "public_obs",
                {"public_mask": True},
                fsd_meta=meta(phase_ready=True),
            )
            self.assertEqual(second.status, "pending")
            self.assertEqual(second.fingerprint, first.fingerprint)
            self.assertEqual(session.call_count, 1)
            # Matching idle on the second public sample adopts the one job.
            ready = scheduler.on_public_state(
                public_second,
                "public_obs",
                {"public_mask": True},
                fsd_meta=meta(anim_idle=True),
            )
            self.assertEqual(ready.status, "ready")
            self.assertFalse(ready.fingerprint_mismatch)
            self.assertEqual(session.call_count, 1)
        finally:
            scheduler.close()

    def test_metadata_json_serializable_and_values_sane(self) -> None:
        clock = FakeClock(10.0)
        session = FakeSession()
        scheduler = OverlapPimcScheduler(
            OverlapSchedulerConfig(dwell_windows_s={"selecting_hand": (0.0, 0.0)}),
            session=session,
            clock=clock,
            sleep_fn=clock.sleep,
        )
        decisions = []
        try:
            decisions.append(
                scheduler.on_public_state(
                    normal_snapshot(),
                    "obs",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint="fp_json"),
                )
            )
            wait_until(
                lambda: scheduler._active_job is not None
                and scheduler._active_job.done.is_set()
            )
            decisions.append(
                scheduler.on_public_state(
                    normal_snapshot(),
                    "obs",
                    {},
                    fsd_meta=meta(anim_idle=True, fingerprint="fp_json"),
                )
            )
            decisions.append(
                scheduler.on_public_state(
                    {"phase": "round_eval"},
                    "obs",
                    {},
                    fsd_meta=meta(phase_ready=True, fingerprint="fp_skip_json"),
                )
            )
        finally:
            scheduler.close()
        for decision in decisions:
            data = decision.metadata
            self.assertTrue(data.keys() >= REQUIRED_METADATA_KEYS)
            self.assertIsInstance(data["pacing_mode"], str)
            self.assertGreaterEqual(data["anim_overlap_ms"], 0.0)
            self.assertGreaterEqual(data["dwell_pad_ms"], 0.0)
            self.assertIsInstance(data["pimc_chunks"], int)
            self.assertIsInstance(data["pimc_early_stopped"], bool)
            self.assertIsInstance(data["pimc_cancelled"], bool)
            self.assertIsInstance(data["fingerprint_mismatch"], bool)
            self.assertIsInstance(data["fallback"], bool)
            encoded = json.dumps(decision.to_dict())
            self.assertIsInstance(encoded, str)
            self.assertEqual(json.loads(encoded)["status"], decision.status)


if __name__ == "__main__":
    unittest.main()
