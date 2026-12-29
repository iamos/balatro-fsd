"""Live adaptive control utilities (public-state-only)."""

from __future__ import annotations

from balatro_fsd.live.overlap_scheduler import (
    DEFAULT_DWELL_WINDOWS_S,
    NORMAL_DWELL_WINDOWS_S,
    PACING_MODES,
    TURBO_CRISIS_GRACE_CAP_MS,
    ComputeEligibility,
    LocalPimcCancelHandle,
    OverlapPimcScheduler,
    OverlapSchedulerConfig,
    SchedulerDecision,
    decide_compute_eligibility,
    dwell_window_for_phase,
    is_turbo_grace_eligible,
    normalize_pacing_mode,
    resolve_pacing_mode,
    turbo_grace_budget_ms,
)

__all__ = [
    "DEFAULT_DWELL_WINDOWS_S",
    "NORMAL_DWELL_WINDOWS_S",
    "PACING_MODES",
    "TURBO_CRISIS_GRACE_CAP_MS",
    "ComputeEligibility",
    "LocalPimcCancelHandle",
    "OverlapPimcScheduler",
    "OverlapSchedulerConfig",
    "SchedulerDecision",
    "decide_compute_eligibility",
    "dwell_window_for_phase",
    "is_turbo_grace_eligible",
    "normalize_pacing_mode",
    "resolve_pacing_mode",
    "turbo_grace_budget_ms",
]
