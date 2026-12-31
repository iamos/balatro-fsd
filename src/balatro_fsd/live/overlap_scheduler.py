"""Adaptive hidden-background anytime PIMC overlap scheduler for live play.

The scheduler overlaps bounded anytime PIMC chunks with game animations:

* ``phase_ready`` starts/reuses one persistent background worker for the
  current public state fingerprint (never duplicates work for the same state).
* ``anim_idle`` decides/returns the best available action.  Matching results
  are admitted; stale fingerprints are cancelled behind a generation guard and
  replaced with a short bounded fallback run (or a policy fallback metadata
  decision when no safe fallback is possible).
* ``normal`` pacing pads early completions up to the phase minimum dwell window
  (game stays in its natural pacing window) and continues background search up
  to the phase maximum dwell budget.  ``turbo`` pacing has zero dwell and only
  spends a bounded crisis/pack grace window when the background search is not
  complete yet.

Design constraints:
- Public-State-Only: only public snapshot/metadata fields and explicitly
  provided player-view obs/mask payloads are consulted.  No hidden RNG, seed,
  future draw order, or unrevealed deck/shop content is read.
- Dependency injection / lazy import: Worker-1 ``AnytimePimcSession`` and
  ``PimcCancelHandle`` are imported lazily only when no injected session/handle
  factory is supplied, so pure mocks work without native extensions.
- No game-crashing worker exceptions: background/fallback failures are captured
  and surfaced as policy fallback metadata (refusals target 0).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from balatro_fsd.bridge.phase_state_machine import (
    LEGACY_PHASE_ALIASES as _PHASE_ALIASES,
)

PACING_MODES = ("normal", "turbo")
TURBO_CRISIS_GRACE_CAP_MS = 80.0
# Bounded worker/session coordination. A cancelled native search may take a
# while to return; later background workers must never queue indefinitely on
# the shared session lock, and close() must stay bounded regardless of how
# many retired workers accumulated.
SESSION_LOCK_ACQUIRE_TIMEOUT_S = 0.5
CLOSE_JOIN_TOTAL_TIMEOUT_S = 0.5
MAX_RETIRED_JOBS = 8

# Defense-in-depth value/confidence guard for replacing baseline policy top-1
# with an overlap PIMC result.  Thresholds are deliberately explicit, finite,
# and value-based (never action-type allowlists):
# * Search must be credible: >=1 chunk, >=8 total rollouts, >=8 valid worlds
#   (sum of native ``valid_rollout_counts``; falls back to rollouts for legacy
#   mocks without per-candidate validity arrays).
# * Normal override requires search value gain (best candidate q/score minus
#   baseline-candidate q/score) >= 0.05.
# * When the baseline policy proposal probability is >= 0.80, the gain must
#   be >= 0.20 unless public-state immediate lethal evidence confirms a
#   PlayHand clears the current blind.
OVERRIDE_GUARD_MIN_CHUNKS = 1
OVERRIDE_GUARD_MIN_ROLLOUTS = 8
OVERRIDE_GUARD_MIN_VALID_WORLDS = 8
OVERRIDE_GUARD_MIN_DELTA_V = 0.05
OVERRIDE_GUARD_HIGH_CONFIDENCE_PROB = 0.80
OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V = 0.20

# Normal-mode dwell windows in seconds.  ``min`` is the minimum visible phase
# dwell used for early-completion padding; ``max`` is the hidden background
# compute budget.  Pack opening gets a slightly wider natural window.
NORMAL_DWELL_WINDOWS_S: dict[str, tuple[float, float]] = {
    "pack_opening": (0.8, 1.2),
    "shop": (0.5, 0.8),
    "blind_select": (0.5, 0.8),
    "selecting_hand": (0.5, 0.8),
}
DEFAULT_DWELL_WINDOWS_S: dict[str, tuple[float, float]] = {
    **NORMAL_DWELL_WINDOWS_S,
    "default": (0.5, 0.8),
}

_CASH_OUT_PHASES = frozenset({"cash_out", "cashout", "round_eval"})
_COMBAT_PHASES = frozenset({"selecting_hand"})
_PUBLIC_SCALAR_FINGERPRINT_KEYS = (
    "phase",
    "ante",
    "round",
    "dollars",
    "hands_left",
    "discards_left",
    "chips",
    "blind_chips",
    "est_score",
)
_PUBLIC_COLLECTION_FINGERPRINT_KEYS = (
    "hand",
    "jokers",
    "consumables",
    "shop_items",
    "shop_boosters",
    "shop_vouchers",
    "pack_cards",
)
_PUBLIC_CARD_FINGERPRINT_KEYS = (
    "key",
    "name",
    "rank",
    "suit",
    "set",
    "kind",
    "index",
    "edition",
    "enhancement",
    "seal",
    "cost",
    "sell_cost",
    "chips",
    "mult",
    "boss",
    "is_boss",
    "chips_required",
    "state",
)
_MISSING = object()


def normalize_pacing_mode(value: Any) -> str | None:
    """Return canonical ``normal``/``turbo`` or ``None`` for invalid/empty input."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in PACING_MODES:
        return normalized
    return None


def resolve_pacing_mode(
    override: Any = None,
    explicit: Any = None,
    cli_default: Any = "normal",
) -> str:
    """Resolve pacing with precedence HUD override > explicit > CLI > normal."""
    for candidate in (override, explicit, cli_default):
        normalized = normalize_pacing_mode(candidate)
        if normalized is not None:
            return normalized
    return "normal"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _lookup(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
    *keys: str,
    default: Any = None,
) -> Any:
    """Look up metadata keys with explicit fsd_meta > metadata > snapshot fsd_meta > snapshot."""
    sources: list[Mapping[str, Any]] = []
    if isinstance(fsd_meta, Mapping):
        sources.append(fsd_meta)
    if isinstance(metadata, Mapping):
        sources.append(metadata)
        nested_meta_fsd = metadata.get("fsd_meta")
        if isinstance(nested_meta_fsd, Mapping):
            sources.append(nested_meta_fsd)
    nested_fsd = snapshot.get("fsd_meta")
    if isinstance(nested_fsd, Mapping):
        sources.append(nested_fsd)
    if isinstance(snapshot, Mapping):
        sources.append(snapshot)
    for source in sources:
        for key in keys:
            if key in source and source[key] is not None:
                return source[key]
    return default


def _lookup_nested(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
    *keys: str,
    nested_keys: tuple[str, ...] = (),
    default: Any = None,
) -> Any:
    value = _lookup(snapshot, metadata, fsd_meta, *keys, default=_MISSING)
    if value is not _MISSING and value is not None:
        return value
    if isinstance(snapshot, Mapping):
        for nested_key in nested_keys:
            nested = snapshot.get(nested_key)
            if isinstance(nested, Mapping):
                for key in keys:
                    if key in nested and nested[key] is not None:
                        return nested[key]
    return default


def _extract_phase(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    fsd_meta: Mapping[str, Any] | None = None,
) -> str:
    raw = _lookup(
        snapshot,
        metadata,
        fsd_meta,
        "phase",
        "game_phase",
        "raw_state",
        "state",
        default="",
    )
    normalized = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        return "unknown"
    return _PHASE_ALIASES.get(normalized, normalized)


def _action_is_cash_out(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float)):
        return False
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        return normalized in {"cashout", "cash_out"}
    if isinstance(value, Mapping):
        for key in ("action", "op", "type", "kind"):
            if key in value and _action_is_cash_out(value[key]):
                return True
        return False
    if isinstance(value, Sequence):
        if not value:
            return False
        return _action_is_cash_out(value[0])
    return False


def _is_cash_out(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
    phase: str,
) -> bool:
    if phase in _CASH_OUT_PHASES:
        return True
    meta_nested = metadata.get("fsd_meta") if isinstance(metadata, Mapping) else None
    sources: list[Mapping[str, Any]] = [
        source
        for source in (
            fsd_meta,
            metadata,
            meta_nested,
            snapshot.get("fsd_meta"),
            snapshot,
        )
        if isinstance(source, Mapping)
    ]
    for source in sources:
        for flag_key in ("is_cash_out", "cash_out_action"):
            if flag_key in source and _as_bool(source[flag_key]):
                return True
        for action_key in ("action", "pending_action", "next_action", "selected_action"):
            if action_key in source and _action_is_cash_out(source[action_key]):
                return True
        if _action_is_cash_out(source.get("action_kind")):
            return True
    return False


def _collection_non_empty(value: Any) -> bool:
    if isinstance(value, Mapping):
        if not value:
            return False
        return any(_collection_non_empty(item) for item in value.values()) or bool(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        return len(value) > 0
    return False


def _blind_choice_ambiguity(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
) -> bool:
    """Return True when public metadata exposes more than one meaningful blind choice."""
    meta_nested = metadata.get("fsd_meta") if isinstance(metadata, Mapping) else None
    for source in (fsd_meta, metadata, meta_nested, snapshot.get("fsd_meta"), snapshot):
        if not isinstance(source, Mapping):
            continue
        for flag_key in (
            "blind_ambiguous",
            "blind_choice_ambiguous",
            "has_blind_choice_ambiguity",
            "has_multiple_blind_choices",
        ):
            if flag_key in source:
                return _as_bool(source[flag_key])
        for count_key in (
            "blind_choice_count",
            "num_blind_choices",
            "available_blind_count",
            "selectable_blind_count",
            "num_selectable_blinds",
        ):
            if count_key in source:
                count = _as_int(source[count_key])
                if count is not None:
                    return count > 1
        for list_key in (
            "blind_choices",
            "available_blinds",
            "selectable_blinds",
            "blind_options",
        ):
            if list_key in source and isinstance(source[list_key], (list, tuple, set)):
                return len(source[list_key]) > 1
    blinds = _lookup(snapshot, metadata, fsd_meta, "blinds", default=None)
    if isinstance(blinds, Mapping):
        selectable = 0
        for entry in blinds.values():
            if isinstance(entry, Mapping):
                state = str(entry.get("state", "")).strip().lower()
                if state in {"selectable", "available", "current", "active"}:
                    selectable += 1
        if selectable > 1:
            return True
    return False


def _extract_is_boss(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
) -> bool:
    explicit = _lookup(
        snapshot,
        metadata,
        fsd_meta,
        "is_boss",
        "boss_blind",
        default=_MISSING,
    )
    if explicit is not _MISSING:
        return _as_bool(explicit)
    for source in (fsd_meta, metadata, snapshot.get("fsd_meta"), snapshot):
        if isinstance(source, Mapping) and "boss" in source:
            boss_value = source["boss"]
            if isinstance(boss_value, bool):
                return boss_value
            if isinstance(boss_value, str) and boss_value.strip().lower() in {
                "boss",
                "boss_blind",
                "true",
                "1",
            }:
                return True
    blind = snapshot.get("blind")
    if isinstance(blind, Mapping):
        for key in ("is_boss", "boss"):
            if key in blind and _as_bool(blind[key]):
                return True
    elif isinstance(blind, str) and "boss" in blind.strip().lower():
        return True
    blind_kind = _lookup(
        snapshot,
        metadata,
        fsd_meta,
        "blind_type",
        "blind_kind",
        "blind_key",
        default=None,
    )
    if isinstance(blind_kind, str):
        lowered = blind_kind.strip().lower()
        if "boss" in lowered:
            return True
    return False


def _extract_est_score(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
) -> float | None:
    return _as_float(
        _lookup_nested(
            snapshot,
            metadata,
            fsd_meta,
            "est_score",
            "estimated_score",
            "estimated_hand_score",
            "projected_score",
            "best_hand_score",
            "expected_score",
            default=None,
        )
    )


def _extract_remaining_target(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
) -> float | None:
    explicit = _as_float(
        _lookup(
            snapshot,
            metadata,
            fsd_meta,
            "remaining_chips",
            "remaining_score",
            "remaining_target",
            "target_remaining",
            "required_target",
            "score_needed",
            "blind_remaining",
            "chips_needed",
            default=None,
        )
    )
    if explicit is not None:
        return explicit
    blind_chips = _as_float(
        _lookup_nested(
            snapshot,
            metadata,
            fsd_meta,
            "blind_chips",
            "blind_required",
            "required_score",
            "required_chips",
            "blind_target",
            "target_score",
            default=None,
            nested_keys=("blind",),
        )
    )
    if blind_chips is None:
        blind = snapshot.get("blind")
        if isinstance(blind, Mapping):
            for key in ("chips_required", "chips", "target"):
                value = _as_float(blind.get(key))
                if value is not None:
                    blind_chips = value
                    break
    if blind_chips is None:
        return None
    chips = _as_float(
        _lookup_nested(
            snapshot,
            metadata,
            fsd_meta,
            "chips",
            "current_chips",
            default=None,
            nested_keys=("game", "current_round"),
        )
    )
    return blind_chips - (chips if chips is not None else 0.0)


def _is_key_shop_or_pack(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
    phase: str,
) -> tuple[bool, bool]:
    """Return ``(key_shop, key_pack)`` from public inventory/decision fields."""
    meta_nested = metadata.get("fsd_meta") if isinstance(metadata, Mapping) else None
    for source in (fsd_meta, metadata, meta_nested, snapshot.get("fsd_meta"), snapshot):
        if not isinstance(source, Mapping):
            continue
        for flag_key in (
            "key_pack",
            "key_pack_decision",
            "key_decision",
            "key_shop",
            "key_shop_decision",
        ):
            if flag_key in source and _as_bool(source[flag_key]):
                if phase == "pack_opening" or "pack" in flag_key:
                    return False, True
                return True, False
    key_pack = phase == "pack_opening"
    key_shop = False
    if phase == "shop":
        for key in ("shop_items", "shop_boosters", "shop_vouchers", "shop", "boosters"):
            for source in (snapshot, metadata, fsd_meta):
                if (
                    isinstance(source, Mapping)
                    and key in source
                    and _collection_non_empty(source[key])
                ):
                    key_shop = True
                    break
            if key_shop:
                break
    return key_shop, key_pack


@dataclass(frozen=True, slots=True)
class ComputeEligibility:
    """Pure result of adaptive compute eligibility classification."""

    phase: str
    run_pimc: bool
    tier: str  # "skip" | "standard" | "full"
    skip_reason: str | None = None
    reasons: tuple[str, ...] = ()
    crisis: bool = False
    boss_danger: bool = False
    key_decision: bool = False
    hands_left: int | None = None
    ante: int | None = None
    is_boss: bool = False

    @property
    def policy_only(self) -> bool:
        return not self.run_pimc

    @property
    def full(self) -> bool:
        return self.tier == "full"


@dataclass(slots=True)
class OverlapSchedulerConfig:
    """Tunable thresholds for adaptive compute, overlap, and pacing.

    Mismatch fallback latency is bounded by ``fallback_max_chunks *
    fallback_chunk_size`` work plus ``fallback_timeout_ms`` (default 40ms) and
    ``cancel_join_timeout_s`` (default 10ms) for the stale/cancelled worker.
    """

    pacing_mode: str = "normal"
    chunk_size: int = 4
    max_chunks: int = 32
    early_stop_margin: float = 0.02
    fallback_chunk_size: int = 1
    fallback_max_chunks: int = 2
    fallback_timeout_ms: float = 40.0
    cancel_join_timeout_s: float = 0.01
    worker_acquire_timeout_s: float = SESSION_LOCK_ACQUIRE_TIMEOUT_S
    turbo_crisis_grace_ms: float = 60.0
    dwell_windows_s: Mapping[str, tuple[float, float]] | None = None
    crisis_hands_left: int = 2
    boss_ante_min: int = 6
    boss_ante_max: int = 8
    safe_score_ratio: float = 1.0
    safe_score_margin: float = 0.0
    fallback_resolver: Callable[[Mapping[str, Any], Any, Any], Any] | None = None

    def __post_init__(self) -> None:
        self.pacing_mode = normalize_pacing_mode(self.pacing_mode) or "normal"
        if int(self.chunk_size) < 1:
            raise ValueError("chunk_size must be >= 1")
        if int(self.max_chunks) < 1:
            raise ValueError("max_chunks must be >= 1")
        if not math.isfinite(float(self.early_stop_margin)):
            raise ValueError("early_stop_margin must be finite")
        if int(self.fallback_chunk_size) < 1:
            raise ValueError("fallback_chunk_size must be >= 1")
        if int(self.fallback_max_chunks) < 1:
            raise ValueError("fallback_max_chunks must be >= 1")
        if not math.isfinite(float(self.fallback_timeout_ms)):
            raise ValueError("fallback_timeout_ms must be finite")
        self.fallback_timeout_ms = max(0.0, float(self.fallback_timeout_ms))
        if not math.isfinite(float(self.cancel_join_timeout_s)):
            raise ValueError("cancel_join_timeout_s must be finite")
        self.cancel_join_timeout_s = max(0.0, float(self.cancel_join_timeout_s))
        if not math.isfinite(float(self.worker_acquire_timeout_s)):
            raise ValueError("worker_acquire_timeout_s must be finite")
        self.worker_acquire_timeout_s = max(
            0.0, float(self.worker_acquire_timeout_s)
        )
        grace = _as_float(self.turbo_crisis_grace_ms)
        if grace is None:
            raise ValueError("turbo_crisis_grace_ms must be finite")
        # Hard policy cap: Turbo crisis grace may never exceed 80ms.
        self.turbo_crisis_grace_ms = min(max(0.0, grace), TURBO_CRISIS_GRACE_CAP_MS)
        if int(self.crisis_hands_left) < 0:
            raise ValueError("crisis_hands_left must be >= 0")
        if int(self.boss_ante_min) < 1 or int(self.boss_ante_max) < int(self.boss_ante_min):
            raise ValueError("invalid boss ante window")
        ratio = _as_float(self.safe_score_ratio)
        margin = _as_float(self.safe_score_margin)
        if ratio is None or ratio <= 0.0:
            raise ValueError("safe_score_ratio must be finite and > 0")
        if margin is None or margin < 0.0:
            raise ValueError("safe_score_margin must be finite and >= 0")
        self.safe_score_ratio = ratio
        self.safe_score_margin = margin

    @property
    def turbo_crisis_bonus_ms(self) -> float:
        """Crisis budget bonus in Turbo (same bounded window as the grace)."""
        return self.turbo_crisis_grace_ms


def dwell_window_for_phase(
    phase: str,
    config: OverlapSchedulerConfig | None = None,
) -> tuple[float, float]:
    """Return ``(min_dwell_s, max_dwell_s)`` for a normalized phase."""
    custom = config.dwell_windows_s if config is not None else None
    if isinstance(custom, Mapping):
        raw = custom.get(phase)
        if raw is None:
            raw = custom.get("default")
        if raw is not None:
            try:
                low, high = float(raw[0]), float(raw[1])
            except (TypeError, ValueError, IndexError):
                low, high = DEFAULT_DWELL_WINDOWS_S["default"]
            low = max(0.0, low)
            high = max(low, high)
            return low, high
    return NORMAL_DWELL_WINDOWS_S.get(phase, DEFAULT_DWELL_WINDOWS_S["default"])


def decide_compute_eligibility(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    *,
    fsd_meta: Mapping[str, Any] | None = None,
    config: OverlapSchedulerConfig | None = None,
) -> ComputeEligibility:
    """Pure adaptive compute classification from public snapshot/metadata only."""
    cfg = config if config is not None else OverlapSchedulerConfig()
    snap = snapshot if isinstance(snapshot, Mapping) else {}
    phase = _extract_phase(snap, metadata, fsd_meta)
    ante = _as_int(
        _lookup_nested(
            snap,
            metadata,
            fsd_meta,
            "ante",
            default=None,
            nested_keys=("game", "run"),
        )
    )
    hands_left = _as_int(
        _lookup_nested(
            snap,
            metadata,
            fsd_meta,
            "hands_left",
            default=None,
            nested_keys=("current_round",),
        )
    )
    is_boss = _extract_is_boss(snap, metadata, fsd_meta)
    crisis = bool(
        phase in _COMBAT_PHASES
        and hands_left is not None
        and hands_left <= int(cfg.crisis_hands_left)
    )
    boss_in_window = bool(
        is_boss
        and ante is not None
        and int(cfg.boss_ante_min) <= ante <= int(cfg.boss_ante_max)
    )
    boss_danger = bool(is_boss and (crisis or boss_in_window))
    key_shop, key_pack = _is_key_shop_or_pack(snap, metadata, fsd_meta, phase)
    key_decision = bool(key_shop or key_pack)

    if _is_cash_out(snap, metadata, fsd_meta, phase):
        return ComputeEligibility(
            phase=phase,
            run_pimc=False,
            tier="skip",
            skip_reason="cash_out",
            reasons=("cash_out",),
            crisis=crisis,
            boss_danger=boss_danger,
            key_decision=key_decision,
            hands_left=hands_left,
            ante=ante,
            is_boss=is_boss,
        )
    if phase in {"game_over", "menu"}:
        return ComputeEligibility(
            phase=phase,
            run_pimc=False,
            tier="skip",
            skip_reason="inactive_phase",
            reasons=("inactive_phase",),
            crisis=crisis,
            boss_danger=boss_danger,
            key_decision=key_decision,
            hands_left=hands_left,
            ante=ante,
            is_boss=is_boss,
        )
    if phase == "blind_select" and not _blind_choice_ambiguity(snap, metadata, fsd_meta):
        return ComputeEligibility(
            phase=phase,
            run_pimc=False,
            tier="skip",
            skip_reason="simple_blind_select",
            reasons=("simple_blind_select",),
            crisis=crisis,
            boss_danger=boss_danger,
            key_decision=key_decision,
            hands_left=hands_left,
            ante=ante,
            is_boss=is_boss,
        )
    if phase in _COMBAT_PHASES:
        est_score = _extract_est_score(snap, metadata, fsd_meta)
        target = _extract_remaining_target(snap, metadata, fsd_meta)
        if est_score is not None and target is not None:
            threshold = target * float(cfg.safe_score_ratio) + float(
                cfg.safe_score_margin
            )
            if est_score >= threshold:
                return ComputeEligibility(
                    phase=phase,
                    run_pimc=False,
                    tier="skip",
                    skip_reason="safe_hand_score",
                    reasons=("safe_hand_score",),
                    crisis=crisis,
                    boss_danger=boss_danger,
                    key_decision=key_decision,
                    hands_left=hands_left,
                    ante=ante,
                    is_boss=is_boss,
                )

    reasons: list[str] = []
    if phase == "blind_select":
        reasons.append("ambiguous_blind_select")
    if crisis:
        reasons.append("crisis_hands_left")
    if boss_in_window:
        reasons.append("ante6_8_boss")
    if key_shop:
        reasons.append("key_shop")
    if key_pack:
        reasons.append("key_pack")
    tier = "full" if (crisis or boss_in_window or key_decision) else "standard"
    if tier == "standard":
        reasons.append("standard_pimc")
    return ComputeEligibility(
        phase=phase,
        run_pimc=True,
        tier=tier,
        reasons=tuple(reasons),
        crisis=crisis,
        boss_danger=boss_danger,
        key_decision=key_decision,
        hands_left=hands_left,
        ante=ante,
        is_boss=is_boss,
    )


def is_turbo_grace_eligible(eligibility: ComputeEligibility) -> bool:
    """Turbo waits up to the bounded grace only for packs/boss-danger/crisis."""
    return bool(
        eligibility.phase == "pack_opening"
        or eligibility.boss_danger
        or eligibility.crisis
    )


def turbo_grace_budget_ms(
    eligibility: ComputeEligibility,
    config: OverlapSchedulerConfig,
) -> float:
    """Return the bounded Turbo wait budget in milliseconds (0 or <=80ms)."""
    if not is_turbo_grace_eligible(eligibility):
        return 0.0
    return min(
        max(0.0, float(config.turbo_crisis_grace_ms)),
        TURBO_CRISIS_GRACE_CAP_MS,
    )


def _extract_public_fingerprint(
    snapshot: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
    fsd_meta: Mapping[str, Any] | None,
) -> str:
    explicit = _lookup(
        snapshot,
        metadata,
        fsd_meta,
        "state_fingerprint",
        "fingerprint",
        default=None,
    )
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    launch = _lookup(snapshot, metadata, fsd_meta, "phase_launch_id", default=None)
    if launch is not None and str(launch).strip():
        return str(launch)
    return _public_fingerprint(snapshot)


def _primitive_safe(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _public_fingerprint(snapshot: Mapping[str, Any]) -> str:
    """Deterministic digest of documented public fields only (never hidden deck/seed)."""
    payload: dict[str, Any] = {}
    for key in _PUBLIC_SCALAR_FINGERPRINT_KEYS:
        value = snapshot.get(key)
        if _primitive_safe(value):
            payload[key] = value
    for collection_key in _PUBLIC_COLLECTION_FINGERPRINT_KEYS:
        items = snapshot.get(collection_key)
        if not isinstance(items, (list, tuple)):
            continue
        sanitized: list[Any] = []
        for item in items:
            if isinstance(item, Mapping):
                sanitized.append(
                    {
                        key: item[key]
                        for key in _PUBLIC_CARD_FINGERPRINT_KEYS
                        if key in item and _primitive_safe(item[key])
                    }
                )
            elif _primitive_safe(item):
                sanitized.append(item)
            else:
                sanitized.append(str(type(item).__name__))
        payload[collection_key] = sanitized
    blind = snapshot.get("blind")
    if isinstance(blind, Mapping):
        payload["blind"] = {
            key: blind[key]
            for key in _PUBLIC_CARD_FINGERPRINT_KEYS
            if key in blind and _primitive_safe(blind[key])
        }
    elif _primitive_safe(blind):
        payload["blind"] = blind
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class SchedulerDecision:
    """Telemetry-rich decision result returned for every scheduler call."""

    status: str
    best_action: Any = None
    scores: Any = None
    q_values: Any = None
    pacing_mode: str = "normal"
    anim_overlap_ms: float = 0.0
    dwell_pad_ms: float = 0.0
    pimc_chunks: int = 0
    pimc_early_stopped: bool = False
    pimc_cancelled: bool = False
    fingerprint_mismatch: bool = False
    fallback: bool = False
    fallback_reason: str | None = None
    skip_reason: str | None = None
    phase: str = ""
    fingerprint: str = ""
    rollouts_done: int = 0
    valid_worlds: int = 0
    search_best_score: float | None = None
    search_baseline_score: float | None = None
    search_delta: float | None = None
    search_top1_top2_margin: float | None = None
    search_finished: bool | None = None
    search_early_stop_reason: str | None = None
    search_lethal: bool = False
    join_wait_ms: float = 0.0
    compute_elapsed_ms: float = 0.0
    call_elapsed_ms: float = 0.0
    lock_wait_ms: float = 0.0
    unhidden_stall_ms: float = 0.0
    pending_elapsed_ms: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pending(self) -> bool:
        return self.status == "pending"

    @property
    def metadata(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status,
            "pacing_mode": self.pacing_mode,
            "anim_overlap_ms": float(self.anim_overlap_ms),
            "dwell_pad_ms": float(self.dwell_pad_ms),
            "pimc_chunks": int(self.pimc_chunks),
            "pimc_early_stopped": bool(self.pimc_early_stopped),
            "pimc_cancelled": bool(self.pimc_cancelled),
            "fingerprint_mismatch": bool(self.fingerprint_mismatch),
            "best_action": self.best_action,
            "fallback": bool(self.fallback),
            "fallback_reason": self.fallback_reason,
            "skip_reason": self.skip_reason,
            "phase": self.phase,
            "fingerprint": self.fingerprint,
            "rollouts_done": int(self.rollouts_done),
            "valid_worlds": int(self.valid_worlds),
            "search_best_score": self.search_best_score,
            "search_baseline_score": self.search_baseline_score,
            "search_delta": self.search_delta,
            "search_top1_top2_margin": self.search_top1_top2_margin,
            "search_finished": self.search_finished,
            "search_early_stop_reason": self.search_early_stop_reason,
            "search_lethal": bool(self.search_lethal),
            "join_wait_ms": float(self.join_wait_ms),
            "compute_elapsed_ms": float(self.compute_elapsed_ms),
            "call_elapsed_ms": float(self.call_elapsed_ms),
            "lock_wait_ms": float(self.lock_wait_ms),
            "unhidden_stall_ms": float(self.unhidden_stall_ms),
            "pending_elapsed_ms": float(self.pending_elapsed_ms),
        }
        if self.scores is not None:
            data["scores"] = self.scores
        if self.q_values is not None:
            data["q_values"] = self.q_values
        if self.error is not None:
            data["error"] = self.error
        data.update(self.extra)
        return data

    def to_dict(self) -> dict[str, Any]:
        return self.metadata

    def as_dict(self) -> dict[str, Any]:
        return self.metadata


class LocalPimcCancelHandle:
    """Minimal duck-typed cancel handle used when no Worker-1 handle is injected."""

    __slots__ = ("_event", "_lock")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()

    def cancel(self) -> None:
        with self._lock:
            self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def reset(self) -> None:
        with self._lock:
            self._event.clear()


def _safe_call(method: Any, *args: Any) -> Any:
    if not callable(method):
        return None
    try:
        return method(*args)
    except Exception:
        return None


def _result_get(result: Any, name: str, *aliases: str, default: Any = None) -> Any:
    names = (name, *aliases)
    if isinstance(result, Mapping):
        for key in names:
            if key in result and result[key] is not None:
                return result[key]
        return default
    for key in names:
        value = getattr(result, key, _MISSING)
        if value is not _MISSING and value is not None:
            return value
    return default


def _finite_score_vector(value: Any) -> list[float | None] | None:
    if not isinstance(value, (list, tuple)):
        return None
    return [_as_float(item) for item in value]


def _extract_search_evidence(
    result: Any,
    best_action: Any,
    *,
    rollouts: int,
) -> dict[str, Any]:
    """Extract credibility/margin evidence from a Worker-1/mock search result."""
    scores = _result_get(result, "scores", default=None)
    q_values = _result_get(result, "q_values", default=None)
    vector_raw = (
        q_values
        if isinstance(q_values, (list, tuple)) and len(q_values) > 0
        else scores
    )
    vector = _finite_score_vector(vector_raw)
    best_idx: int | None = None
    if isinstance(best_action, int) and not isinstance(best_action, bool):
        best_idx = int(best_action)
    else:
        best_idx = _as_int(_result_get(result, "best_index", default=None))
    baseline_score: float | None = None
    best_score: float | None = None
    if vector:
        baseline_score = vector[0] if vector[0] is not None else None
        if best_idx is not None and 0 <= best_idx < len(vector):
            best_score = vector[best_idx]
        if best_score is None:
            finite = [(idx, val) for idx, val in enumerate(vector) if val is not None]
            if finite:
                best_idx, best_score = max(finite, key=lambda item: item[1])
    search_delta: float | None = None
    if best_score is not None and baseline_score is not None:
        delta = best_score - baseline_score
        if math.isfinite(delta):
            search_delta = float(delta)
    raw_valid = _result_get(result, "valid_rollout_counts", default=None)
    if isinstance(raw_valid, (list, tuple)):
        valid_worlds = 0
        for item in raw_valid:
            count = _as_int(item)
            if count is not None and count > 0:
                valid_worlds += count
    else:
        valid_worlds = max(0, int(rollouts))
    raw_finished = _result_get(result, "finished", "done", default=None)
    finished = bool(raw_finished) if raw_finished is not None else None
    raw_reason = _result_get(result, "early_stop_reason", default=None)
    early_stop_reason = (
        str(raw_reason) if isinstance(raw_reason, str) and raw_reason else None
    )
    raw_lethal = _result_get(
        result,
        "clears_blind",
        "lethal",
        "best_clears_blind",
        default=None,
    )
    lethal = _as_bool(raw_lethal) if raw_lethal is not None else False
    return {
        "valid_worlds": int(valid_worlds),
        "search_best_score": best_score,
        "search_baseline_score": baseline_score,
        "search_delta": search_delta,
        "search_top1_top2_margin": _as_float(
            _result_get(result, "top1_top2_margin", default=None)
        ),
        "search_finished": finished,
        "search_early_stop_reason": early_stop_reason,
        "search_lethal": bool(lethal),
    }


@dataclass(slots=True)
class OverrideGuardResult:
    """Structured decision of the overlap-PIMC override value/confidence guard."""

    accepted: bool
    reason: str
    policy_prob: float | None
    policy_action: Any
    search_action: Any
    search_delta: float | None
    required_margin: float | None
    lethal: bool
    valid_worlds: int
    rollouts_done: int
    chunks_done: int
    cancelled: bool
    early_stopped: bool
    finished: bool | None

    def telemetry_fields(self) -> dict[str, Any]:
        policy_type = _action_type(self.policy_action)
        search_type = _action_type(self.search_action)
        return {
            "override_accepted": bool(self.accepted),
            "override_rejected_reason": None if self.accepted else self.reason,
            "override_guard_reason": self.reason,
            "policy_prob": self.policy_prob,
            "policy_action": _json_safe_action(self.policy_action),
            "policy_action_type": policy_type,
            "search_action": _json_safe_action(self.search_action),
            "search_action_type": search_type,
            "search_delta": self.search_delta,
            "search_required_margin": self.required_margin,
            "valid_worlds": int(self.valid_worlds),
            "rollouts": int(self.rollouts_done),
            "chunks": int(self.chunks_done),
            "search_lethal": bool(self.lethal),
            "search_cancelled": bool(self.cancelled),
            "search_early_stopped": bool(self.early_stopped),
            "search_finished": self.finished,
        }


def _action_type(action: Any) -> str | None:
    if isinstance(action, (list, tuple)) and action:
        token = action[0]
        return token if isinstance(token, str) else str(token)
    return None


def _json_safe_action(action: Any) -> Any:
    if action is None or isinstance(action, (bool, int, float, str)):
        return action
    if isinstance(action, (list, tuple)):
        return [_json_safe_action(item) for item in action]
    if isinstance(action, Mapping):
        return {str(k): _json_safe_action(v) for k, v in action.items()}
    return str(action)


def _action_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _action_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


def _candidate_action(candidate: Any) -> Any:
    if isinstance(candidate, Mapping):
        return candidate.get("action")
    return getattr(candidate, "action", None)


def policy_top_probability(
    baseline_action: Any,
    proposals: Any,
) -> float | None:
    """Best matching baseline proposal prob, else max proposal prob."""
    top: float | None = None
    matched: float | None = None
    if not isinstance(proposals, (list, tuple)):
        return None
    for proposal in proposals:
        if isinstance(proposal, Mapping):
            prob = _as_float(proposal.get("prob"))
            action = proposal.get("action")
        else:
            prob = _as_float(getattr(proposal, "prob", None))
            action = getattr(proposal, "action", None)
        if prob is None:
            continue
        if top is None or prob > top:
            top = prob
        if baseline_action is not None and _action_equal(action, baseline_action):
            if matched is None or prob > matched:
                matched = prob
    return matched if matched is not None else top


def _scheduler_metric(decision: Any, key: str, default: Any = None) -> Any:
    if isinstance(decision, Mapping):
        value = decision.get(key, _MISSING)
    else:
        value = getattr(decision, key, _MISSING)
    if value is not _MISSING and value is not None:
        return value
    extra = (
        decision.get("extra")
        if isinstance(decision, Mapping)
        else getattr(decision, "extra", None)
    )
    if isinstance(extra, Mapping) and extra.get(key) is not None:
        return extra.get(key)
    return default


def _candidate_expected_score(
    mapped_action: Any,
    candidates: Sequence[Any] | None,
    decision: Any,
) -> float | None:
    if candidates:
        for candidate in candidates:
            if not _action_equal(_candidate_action(candidate), mapped_action):
                continue
            if isinstance(candidate, Mapping):
                value = _as_float(
                    candidate.get("expected_score", candidate.get("est_score"))
                )
            else:
                value = _as_float(
                    getattr(
                        candidate,
                        "expected_score",
                        getattr(candidate, "est_score", None),
                    )
                )
            if value is not None:
                return value
    for key in ("search_best_expected_score", "best_expected_score"):
        value = _as_float(_scheduler_metric(decision, key))
        if value is not None:
            return value
    return None


def _scheduler_lethal_flag(decision: Any) -> bool:
    if _as_bool(_scheduler_metric(decision, "search_lethal", False)):
        return True
    for key in ("clears_blind", "lethal", "best_clears_blind"):
        if _as_bool(_scheduler_metric(decision, key, False)):
            return True
    best = _scheduler_metric(decision, "best_action")
    if isinstance(best, Mapping):
        for key in ("clears_blind", "lethal"):
            if _as_bool(best.get(key, False)):
                return True
    return False


def _confirmed_lethal_override(
    mapped_action: Any,
    snapshot: Mapping[str, Any] | None,
    *,
    candidate_expected_score: float | None,
    scheduler_lethal: bool,
) -> tuple[bool, bool]:
    """Return ``(confirmed_lethal, public_condition_met)`` for this action.

    Only a PlayHand can physically clear the current blind.  The scheduler's
    explicit lethal/clears_blind flag is honoured only for PlayHand, and the
    public snapshot condition is ``snapshot.chips + expected_score >=
    blind_chips`` using candidate-specific or public-snapshot expected score.
    The baseline policy's ``expected_score`` is never used here because for a
    discarded baseline it describes a different/best subset, not the mapped
    PlayHand candidate.
    """
    if _action_type(mapped_action) != "PlayHand":
        return False, False
    if not isinstance(mapped_action, (list, tuple)) or len(mapped_action) < 2:
        return False, False
    snap = snapshot if isinstance(snapshot, Mapping) else {}
    chips = _as_float(
        _lookup_nested(
            snap,
            None,
            None,
            "chips",
            "current_chips",
            default=None,
            nested_keys=("game", "current_round"),
        )
    )
    blind_chips = _as_float(
        _lookup_nested(
            snap,
            None,
            None,
            "blind_chips",
            "blind_required",
            "required_score",
            "required_chips",
            default=None,
            nested_keys=("blind",),
        )
    )
    if blind_chips is None:
        blind = snap.get("blind")
        if isinstance(blind, Mapping):
            for key in ("chips_required", "chips", "target"):
                blind_chips = _as_float(blind.get(key))
                if blind_chips is not None:
                    break
    expected = candidate_expected_score
    if expected is None:
        expected = _as_float(
            _lookup_nested(
                snap,
                None,
                None,
                "est_score",
                "estimated_score",
                "estimated_hand_score",
                "projected_score",
                "best_hand_score",
                "expected_score",
                default=None,
            )
        )
    public_met = False
    if (
        chips is not None
        and blind_chips is not None
        and expected is not None
        and math.isfinite(chips + expected)
    ):
        public_met = (chips + expected) >= blind_chips
    return bool(scheduler_lethal or public_met), bool(public_met)


def evaluate_overlap_override_guard(
    decision: Any,
    *,
    baseline_action: Any,
    mapped_action: Any,
    candidates: Sequence[Any] | None = None,
    snapshot: Mapping[str, Any] | None = None,
    baseline_expected_score: float | None = None,
    policy_prob: float | None = None,
    min_chunks: int = OVERRIDE_GUARD_MIN_CHUNKS,
    min_rollouts: int = OVERRIDE_GUARD_MIN_ROLLOUTS,
    min_valid_worlds: int = OVERRIDE_GUARD_MIN_VALID_WORLDS,
    min_delta: float = OVERRIDE_GUARD_MIN_DELTA_V,
    high_confidence_prob: float = OVERRIDE_GUARD_HIGH_CONFIDENCE_PROB,
    high_confidence_delta: float = OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V,
) -> OverrideGuardResult:
    """Value/confidence guard for overlap-PIMC overriding baseline policy top-1."""
    chunks = int(_as_int(_scheduler_metric(decision, "pimc_chunks", 0)) or 0)
    rollouts = int(_as_int(_scheduler_metric(decision, "rollouts_done", 0)) or 0)
    valid_worlds_raw = _scheduler_metric(decision, "valid_worlds", None)
    valid_worlds = (
        int(_as_int(valid_worlds_raw) or 0)
        if valid_worlds_raw is not None
        else 0
    )
    # Legacy/mock scheduler decisions without explicit valid_worlds fall back
    # to rollouts_done, but never below zero.
    if valid_worlds_raw is None:
        valid_worlds = max(0, rollouts)
    cancelled = bool(_scheduler_metric(decision, "pimc_cancelled", False))
    early_stopped = bool(_scheduler_metric(decision, "pimc_early_stopped", False))
    finished_raw = _scheduler_metric(decision, "search_finished", None)
    finished = bool(finished_raw) if finished_raw is not None else None
    error = _scheduler_metric(decision, "error", None)
    fingerprint_mismatch = bool(
        _scheduler_metric(decision, "fingerprint_mismatch", False)
    )
    # Recompute margin from raw candidate scores when possible so candidate
    # ordering/baseline index is exact; fall back to scheduler-extracted delta.
    search_delta = _as_float(_scheduler_metric(decision, "search_delta", None))
    scores = _scheduler_metric(decision, "q_values", None)
    if not isinstance(scores, (list, tuple)) or len(scores) == 0:
        scores = _scheduler_metric(decision, "scores", None)
    vector = _finite_score_vector(scores)
    if vector:
        baseline_idx = 0
        if candidates:
            for idx, candidate in enumerate(candidates):
                if _action_equal(_candidate_action(candidate), baseline_action):
                    baseline_idx = idx
                    break
        best_idx: int | None = None
        best_raw = _scheduler_metric(decision, "best_action", None)
        if isinstance(best_raw, int) and not isinstance(best_raw, bool):
            best_idx = int(best_raw)
        elif candidates:
            for idx, candidate in enumerate(candidates):
                if _action_equal(_candidate_action(candidate), mapped_action):
                    best_idx = idx
                    break
        if (
            best_idx is not None
            and 0 <= best_idx < len(vector)
            and 0 <= baseline_idx < len(vector)
            and vector[best_idx] is not None
            and vector[baseline_idx] is not None
        ):
            delta = float(vector[best_idx]) - float(vector[baseline_idx])
            if math.isfinite(delta):
                search_delta = delta
    if search_delta is not None and not math.isfinite(search_delta):
        search_delta = None

    candidate_expected = _candidate_expected_score(
        mapped_action, candidates, decision
    )
    # ``baseline_expected_score`` is intentionally not used for lethal
    # confirmation: baseline Discard's expected_score may refer to a different
    # (best-play) subset, not the mapped PlayHand candidate.
    _ = baseline_expected_score
    lethal, _public_met = _confirmed_lethal_override(
        mapped_action,
        snapshot,
        candidate_expected_score=candidate_expected,
        scheduler_lethal=_scheduler_lethal_flag(decision),
    )

    high_confidence = (
        policy_prob is not None and policy_prob >= float(high_confidence_prob)
    )
    required_margin = float(high_confidence_delta if high_confidence else min_delta)
    accepted = False
    reason = "rejected"
    if error is not None or fingerprint_mismatch:
        reason = "stale_or_error"
    elif chunks < int(min_chunks):
        reason = "cancelled_insufficient" if cancelled else "insufficient_chunks"
    elif rollouts < int(min_rollouts):
        reason = "cancelled_insufficient" if cancelled else "insufficient_rollouts"
    elif valid_worlds < int(min_valid_worlds):
        reason = (
            "cancelled_insufficient" if cancelled else "insufficient_valid_worlds"
        )
    elif lethal:
        accepted = True
        reason = "accepted_lethal"
    elif search_delta is None:
        reason = "missing_search_delta"
    elif search_delta >= required_margin:
        accepted = True
        reason = (
            "accepted_high_confidence_margin"
            if high_confidence
            else "accepted_margin"
        )
    elif high_confidence:
        reason = "margin_below_high_confidence_threshold"
    else:
        reason = "margin_below_threshold"

    return OverrideGuardResult(
        accepted=accepted,
        reason=reason,
        policy_prob=policy_prob,
        policy_action=baseline_action,
        search_action=mapped_action,
        search_delta=search_delta,
        required_margin=required_margin,
        lethal=lethal,
        valid_worlds=valid_worlds,
        rollouts_done=rollouts,
        chunks_done=chunks,
        cancelled=cancelled,
        early_stopped=early_stopped,
        finished=finished,
    )


def _default_anytime_module() -> Any | None:
    """Lazy import of Worker-1 anytime PIMC module (never at import time).

    Prefers the compiled PyO3 extension ``balatro_fsd._native`` when it exposes
    ``AnytimePimcSession`` (the real Worker-1 PyO3 binding), then falls back to
    pure-Python shim modules.  Missing attributes/import errors return ``None``
    so callers degrade gracefully to policy-only behavior.
    """
    try:
        native = importlib.import_module("balatro_fsd._native")
    except Exception:  # pragma: no cover - optional native extension
        native = None
    if native is not None and getattr(native, "AnytimePimcSession", None) is not None:
        return native
    candidates = (
        "balatro_fsd.strategy.anytime_pimc",
        "balatro_fsd.live.anytime_pimc",
        "balatro_fsd.strategy.pimc_anytime",
        "balatro_fsd.live.pimc_anytime",
    )
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if getattr(module, "AnytimePimcSession", None) is not None:
            return module
    return None


def _default_session_factory() -> Any:
    module = _default_anytime_module()
    if module is None:
        raise RuntimeError(
            "AnytimePimcSession unavailable; inject session/session_factory"
        )
    return module.AnytimePimcSession()


def _default_cancel_handle_factory() -> Any:
    module = _default_anytime_module()
    if module is not None and hasattr(module, "PimcCancelHandle"):
        return module.PimcCancelHandle()
    return LocalPimcCancelHandle()


@dataclass(slots=True)
class _BackgroundJob:
    generation: int
    fingerprint: str
    phase: str
    started_monotonic: float
    cancel_handle: Any
    thread: threading.Thread | None
    obs_payload: Any
    legal_mask: Any
    chunk_size: int
    max_chunks: int
    early_stop_margin: float
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None
    cancel_requested: bool = False
    lock_wait_ms: float = 0.0
    call_elapsed_ms: float = 0.0


class OverlapPimcScheduler:
    """Thread-safe overlap scheduler with injectable session/clock/sleep."""

    def __init__(
        self,
        config: OverlapSchedulerConfig | None = None,
        *,
        session: Any | None = None,
        session_factory: Callable[[], Any] | None = None,
        cancel_handle_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        heartbeat_fn: Callable[[], bool] | None = None,
    ) -> None:
        if session is not None and session_factory is not None:
            raise ValueError("pass either session or session_factory, not both")
        self.config = config if config is not None else OverlapSchedulerConfig()
        self._injected_session = session
        self._session_factory = session_factory
        self._cancel_handle_factory = (
            cancel_handle_factory
            if cancel_handle_factory is not None
            else _default_cancel_handle_factory
        )
        self._clock = clock if clock is not None else time.monotonic
        self._sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
        self._heartbeat_fn = heartbeat_fn
        self._lock = threading.RLock()
        self._session_lock = threading.Lock()
        self._session: Any | None = session
        self._session_error: str | None = None
        self._generation = 0
        self._active_job: _BackgroundJob | None = None
        self._retired_jobs: list[_BackgroundJob] = []
        self._closed = False

    # ------------------------------------------------------------------ public
    @property
    def pacing_mode(self) -> str:
        with self._lock:
            return self.config.pacing_mode

    @property
    def active_job_fingerprint(self) -> str | None:
        with self._lock:
            return self._active_job.fingerprint if self._active_job is not None else None

    @property
    def has_active_job(self) -> bool:
        with self._lock:
            return self._active_job is not None

    def on_public_state(
        self,
        snapshot: Mapping[str, Any] | None = None,
        obs_payload: Any = None,
        legal_mask: Any = None,
        *,
        fsd_meta: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        pacing_mode: str | None = None,
        fallback_action: Any = None,
        policy_action: Any = None,
    ) -> SchedulerDecision:
        """Advance the scheduler from a public state sample.

        Returns ``status="pending"`` when background PIMC was started or is
        already running for this state, a ready/fallback/skip decision when
        ``anim_idle`` is true (or policy-only), and never raises for worker or
        session failures.
        """
        snap = snapshot if isinstance(snapshot, Mapping) else {}
        meta = metadata if isinstance(metadata, Mapping) else None
        fsd = fsd_meta if isinstance(fsd_meta, Mapping) else None
        phase = _extract_phase(snap, meta, fsd)
        fingerprint = _extract_public_fingerprint(snap, meta, fsd)
        override = _lookup(
            snap,
            meta,
            fsd,
            "pacing_mode_override",
            "pacing_override",
            default=None,
        )
        resolved_pacing = resolve_pacing_mode(
            override,
            pacing_mode,
            self.config.pacing_mode,
        )
        phase_ready = _as_bool(
            _lookup(snap, meta, fsd, "phase_ready", "ready_for_decision", default=False)
        )
        anim_idle = _as_bool(
            _lookup(snap, meta, fsd, "anim_idle", "animation_idle", default=False)
        )
        eligibility = decide_compute_eligibility(
            snap, meta, fsd_meta=fsd, config=self.config
        )
        resolved_obs = obs_payload
        if resolved_obs is None:
            resolved_obs = _lookup(snap, meta, fsd, "obs_payload", default=None)
        resolved_mask = legal_mask
        if resolved_mask is None:
            resolved_mask = _lookup(snap, meta, fsd, "legal_mask", default=None)
        policy_fallback = self._resolve_policy_fallback(
            snap,
            resolved_obs,
            resolved_mask,
            fallback_action=fallback_action,
            policy_action=policy_action,
        )

        with self._lock:
            if self._closed:
                return SchedulerDecision(
                    status="closed",
                    best_action=policy_fallback,
                    pacing_mode=resolved_pacing,
                    fallback=True,
                    fallback_reason="scheduler_closed",
                    phase=phase,
                    fingerprint=fingerprint,
                )

        if not eligibility.run_pimc:
            mismatch = False
            with self._lock:
                job = self._active_job
                if job is not None:
                    if job.fingerprint != fingerprint:
                        mismatch = True
                    self._cancel_active_locked(join=False)
            return SchedulerDecision(
                status="skip",
                best_action=policy_fallback,
                pacing_mode=resolved_pacing,
                fingerprint_mismatch=mismatch,
                skip_reason=eligibility.skip_reason,
                phase=phase,
                fingerprint=fingerprint,
                extra={
                    "compute_tier": eligibility.tier,
                    "skip_reasons": list(eligibility.reasons),
                },
            )

        # Phase-ready: ensure one background job per matching fingerprint.
        if phase_ready:
            started_fallback = self._maybe_start_background(
                fingerprint=fingerprint,
                phase=phase,
                obs_payload=resolved_obs,
                legal_mask=resolved_mask,
                pacing_mode=resolved_pacing,
                policy_fallback=policy_fallback,
            )
            if started_fallback is not None:
                return started_fallback

        if anim_idle:
            return self._handle_anim_idle(
                fingerprint=fingerprint,
                phase=phase,
                pacing_mode=resolved_pacing,
                eligibility=eligibility,
                obs_payload=resolved_obs,
                legal_mask=resolved_mask,
                policy_fallback=policy_fallback,
            )

        if phase_ready:
            return self._pending_decision(
                fingerprint=fingerprint,
                phase=phase,
                pacing_mode=resolved_pacing,
            )

        return SchedulerDecision(
            status="idle",
            best_action=policy_fallback,
            pacing_mode=resolved_pacing,
            phase=phase,
            fingerprint=fingerprint,
        )

    # Aliases used by callers that prefer update/step-style names.
    update = on_public_state
    on_state = on_public_state
    step = on_public_state

    def reset(self) -> None:
        """Cancel/retire active work and clear generation state (session reusable)."""
        with self._lock:
            self._generation += 1
            self._cancel_active_locked(join=True)
            self._retire_finished_locked(force_join=False)
            self._active_job = None

    def close(self) -> None:
        """Clean shutdown: cancel, bounded-join every worker, close session if supported."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            self._cancel_active_locked(join=True)
            retired = list(self._retired_jobs)
            self._retired_jobs.clear()
            self._active_job = None
            session = self._session
        join_deadline = time.monotonic() + max(
            0.0, float(CLOSE_JOIN_TOTAL_TIMEOUT_S)
        )
        for job in retired:
            remaining = join_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            self._join_job(
                job, min(self.config.cancel_join_timeout_s, remaining)
            )
        if session is not None:
            closer = getattr(session, "close", None)
            _safe_call(closer)

    def __enter__(self) -> OverlapPimcScheduler:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # --------------------------------------------------------------- internals
    def _resolve_policy_fallback(
        self,
        snapshot: Mapping[str, Any],
        obs_payload: Any,
        legal_mask: Any,
        *,
        fallback_action: Any = None,
        policy_action: Any = None,
    ) -> Any:
        if fallback_action is not None:
            return fallback_action
        if policy_action is not None:
            return policy_action
        resolver = self.config.fallback_resolver
        if resolver is not None:
            try:
                return resolver(snapshot, obs_payload, legal_mask)
            except Exception:
                return None
        return None

    def _get_session(self) -> Any | None:
        with self._lock:
            if self._injected_session is not None:
                return self._injected_session
            if self._session is not None:
                return self._session
            factory = self._session_factory
            if factory is None:
                factory = _default_session_factory
            try:
                self._session = factory()
                self._session_error = None
            except Exception as exc:  # pragma: no cover - depends on optional module
                self._session_error = f"{type(exc).__name__}: {exc}"
                return None
            return self._session

    def _new_cancel_handle(self) -> Any:
        try:
            handle = self._cancel_handle_factory()
        except Exception:
            handle = LocalPimcCancelHandle()
        if handle is None:
            handle = LocalPimcCancelHandle()
        _safe_call(getattr(handle, "reset", None))
        return handle

    def _job_overlap_ms(self, job: _BackgroundJob, now: float) -> float:
        return max(0.0, (now - job.started_monotonic) * 1000.0)

    def _maybe_start_background(
        self,
        *,
        fingerprint: str,
        phase: str,
        obs_payload: Any,
        legal_mask: Any,
        pacing_mode: str,
        policy_fallback: Any,
    ) -> SchedulerDecision | None:
        """Start a background job if needed; return fallback decision on hard failure."""
        with self._lock:
            if self._closed:
                return SchedulerDecision(
                    status="closed",
                    best_action=policy_fallback,
                    pacing_mode=pacing_mode,
                    fallback=True,
                    fallback_reason="scheduler_closed",
                    phase=phase,
                    fingerprint=fingerprint,
                )
            self._retire_finished_locked(force_join=False)
            active = self._active_job
            if active is not None and active.fingerprint == fingerprint:
                # Never duplicate work for the same state fingerprint.
                return None
            if active is not None:
                # Rapid state update: cancel stale generation, spawn new job.
                self._cancel_active_locked(join=False)

        session = self._get_session()
        if session is None:
            with self._lock:
                error = self._session_error
            return SchedulerDecision(
                status="fallback",
                best_action=policy_fallback,
                pacing_mode=pacing_mode,
                fallback=True,
                fallback_reason="session_unavailable",
                phase=phase,
                fingerprint=fingerprint,
                error=error,
            )

        handle = self._new_cancel_handle()
        with self._lock:
            self._generation += 1
            generation = self._generation
            now = self._clock()
            job = _BackgroundJob(
                generation=generation,
                fingerprint=fingerprint,
                phase=phase,
                started_monotonic=now,
                cancel_handle=handle,
                thread=None,
                obs_payload=obs_payload,
                legal_mask=legal_mask,
                chunk_size=int(self.config.chunk_size),
                max_chunks=int(self.config.max_chunks),
                early_stop_margin=float(self.config.early_stop_margin),
            )
            thread = threading.Thread(
                target=self._background_worker,
                args=(job, session),
                name=f"pimc-overlap-{generation}",
                daemon=True,
            )
            job.thread = thread
            self._active_job = job
            thread.start()
        return None

    def _background_worker(self, job: _BackgroundJob, session: Any) -> None:
        try:
            acquire_timeout = max(
                0.0, float(self.config.worker_acquire_timeout_s)
            )
            t_lock0 = time.perf_counter()
            acquired = self._session_lock.acquire(timeout=acquire_timeout)
            job.lock_wait_ms = max(0.0, (time.perf_counter() - t_lock0) * 1000.0)
            if not acquired:
                job.error = TimeoutError(
                    "session_busy: previous overlap PIMC worker still owns the "
                    f"session after {acquire_timeout:.3f}s"
                )
                return
            t_call0 = time.perf_counter()
            try:
                result = session.start_or_run_chunks(
                    job.obs_payload,
                    job.legal_mask,
                    job.chunk_size,
                    job.max_chunks,
                    job.early_stop_margin,
                    job.cancel_handle,
                )
                job.result = result
            finally:
                job.call_elapsed_ms = max(
                    0.0, (time.perf_counter() - t_call0) * 1000.0
                )
                self._session_lock.release()
        except BaseException as exc:  # noqa: BLE001 - worker must never crash game
            job.error = exc
        finally:
            job.done.set()

    def _pending_decision(
        self,
        *,
        fingerprint: str,
        phase: str,
        pacing_mode: str,
        anim_overlap_ms: float = 0.0,
    ) -> SchedulerDecision:
        lock_wait_ms = 0.0
        with self._lock:
            job = self._active_job
            if job is not None and job.fingerprint == fingerprint:
                anim_overlap_ms = self._job_overlap_ms(job, self._clock())
                lock_wait_ms = max(0.0, float(job.lock_wait_ms))
        return SchedulerDecision(
            status="pending",
            pacing_mode=pacing_mode,
            anim_overlap_ms=anim_overlap_ms,
            phase=phase,
            fingerprint=fingerprint,
            lock_wait_ms=lock_wait_ms,
            pending_elapsed_ms=anim_overlap_ms,
        )

    def _cancel_job_handle(self, job: _BackgroundJob) -> None:
        job.cancel_requested = True
        _safe_call(getattr(job.cancel_handle, "cancel", None))

    def _cleanup_job_handle(self, job: _BackgroundJob) -> None:
        """Idempotent cleanup cancel after a completed match (no telemetry flag)."""
        _safe_call(getattr(job.cancel_handle, "cancel", None))

    def _cancel_active_locked(self, *, join: bool) -> _BackgroundJob | None:
        job = self._active_job
        self._active_job = None
        self._generation += 1
        if job is None:
            return None
        self._cancel_job_handle(job)
        if job.thread is not None and job.thread.is_alive():
            self._append_retired_locked(job)
        elif join:
            self._join_job(job, self.config.cancel_join_timeout_s)
        return job

    def _append_retired_locked(self, job: _BackgroundJob) -> None:
        if job not in self._retired_jobs:
            self._retired_jobs.append(job)
        if len(self._retired_jobs) > MAX_RETIRED_JOBS:
            self._retired_jobs = self._retired_jobs[-MAX_RETIRED_JOBS:]

    def _retire_finished_locked(self, *, force_join: bool = False) -> None:
        if force_join:
            self._retired_jobs = []
            return
        alive = [
            job
            for job in self._retired_jobs
            if job.thread is not None and job.thread.is_alive()
        ]
        if len(alive) > MAX_RETIRED_JOBS:
            alive = alive[-MAX_RETIRED_JOBS:]
        self._retired_jobs = alive

    def _join_job(self, job: _BackgroundJob, timeout_s: float) -> bool:
        thread = job.thread
        if thread is None:
            return True
        thread.join(max(0.0, float(timeout_s)))
        return not thread.is_alive()

    def _collect_result(
        self,
        job: _BackgroundJob,
        *,
        pacing_mode: str,
        phase: str,
        fingerprint: str,
        now: float,
        overlap_ms: float,
        join_wait_ms: float,
        cancel_requested: bool,
        cancelled_by_worker: bool = False,
    ) -> SchedulerDecision:
        lock_wait_ms = max(0.0, float(job.lock_wait_ms))
        job_call_ms = max(0.0, float(job.call_elapsed_ms))
        unhidden_stall_ms = max(0.0, float(join_wait_ms))
        pending_elapsed_ms = max(0.0, float(overlap_ms) + float(join_wait_ms))
        if job.error is not None:
            return self._policy_fallback_decision(
                reason="worker_exception",
                fallback_action=None,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                compute_elapsed_ms=job_call_ms,
                call_elapsed_ms=job_call_ms,
                lock_wait_ms=lock_wait_ms,
                unhidden_stall_ms=unhidden_stall_ms,
                pending_elapsed_ms=pending_elapsed_ms,
                error=f"{type(job.error).__name__}: {job.error}",
                cancelled=bool(cancel_requested),
            )
        result = job.result
        if result is None:
            return self._policy_fallback_decision(
                reason="empty_result",
                fallback_action=None,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                compute_elapsed_ms=job_call_ms,
                call_elapsed_ms=job_call_ms,
                lock_wait_ms=lock_wait_ms,
                unhidden_stall_ms=unhidden_stall_ms,
                pending_elapsed_ms=pending_elapsed_ms,
                cancelled=bool(cancel_requested),
            )
        best_action = _result_get(result, "best_action", "action", default=None)
        cancelled = bool(
            _result_get(result, "cancelled", default=False)
            or cancel_requested
            or cancelled_by_worker
        )
        chunks = _as_int(_result_get(result, "chunks_done", "chunks", default=0)) or 0
        rollouts = _as_int(_result_get(result, "rollouts_done", default=0)) or 0
        early = bool(_result_get(result, "early_stopped", default=False))
        raw_compute_ms = _as_float(
            _result_get(result, "elapsed_ms", "compute_elapsed_ms", default=None)
        )
        raw_call_ms = _as_float(_result_get(result, "call_elapsed_ms", default=None))
        compute_elapsed_ms = (
            max(0.0, raw_compute_ms) if raw_compute_ms is not None else job_call_ms
        )
        call_elapsed_ms = (
            max(0.0, raw_call_ms) if raw_call_ms is not None else job_call_ms
        )
        if best_action is None:
            return self._policy_fallback_decision(
                reason="cancelled_no_action" if cancelled else "empty_action",
                fallback_action=None,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                compute_elapsed_ms=compute_elapsed_ms,
                call_elapsed_ms=call_elapsed_ms,
                lock_wait_ms=lock_wait_ms,
                unhidden_stall_ms=unhidden_stall_ms,
                pending_elapsed_ms=pending_elapsed_ms,
                cancelled=cancelled,
                chunks=chunks,
                rollouts=rollouts,
                early_stopped=early,
            )
        search_evidence = _extract_search_evidence(
            result, best_action, rollouts=rollouts
        )
        return SchedulerDecision(
            status="ready",
            best_action=best_action,
            scores=_result_get(result, "scores", default=None),
            q_values=_result_get(result, "q_values", "scores", default=None),
            pacing_mode=pacing_mode,
            anim_overlap_ms=max(0.0, overlap_ms),
            pimc_chunks=chunks,
            pimc_early_stopped=early,
            pimc_cancelled=cancelled,
            fingerprint_mismatch=False,
            fallback=False,
            phase=phase,
            fingerprint=fingerprint,
            rollouts_done=rollouts,
            valid_worlds=search_evidence["valid_worlds"],
            search_best_score=search_evidence["search_best_score"],
            search_baseline_score=search_evidence["search_baseline_score"],
            search_delta=search_evidence["search_delta"],
            search_top1_top2_margin=search_evidence["search_top1_top2_margin"],
            search_finished=search_evidence["search_finished"],
            search_early_stop_reason=search_evidence["search_early_stop_reason"],
            search_lethal=search_evidence["search_lethal"],
            join_wait_ms=max(0.0, join_wait_ms),
            compute_elapsed_ms=compute_elapsed_ms,
            call_elapsed_ms=call_elapsed_ms,
            lock_wait_ms=lock_wait_ms,
            unhidden_stall_ms=unhidden_stall_ms,
            pending_elapsed_ms=pending_elapsed_ms,
        )

    def _policy_fallback_decision(
        self,
        *,
        reason: str,
        fallback_action: Any,
        pacing_mode: str,
        phase: str,
        fingerprint: str,
        overlap_ms: float = 0.0,
        join_wait_ms: float = 0.0,
        compute_elapsed_ms: float = 0.0,
        call_elapsed_ms: float = 0.0,
        lock_wait_ms: float = 0.0,
        unhidden_stall_ms: float | None = None,
        pending_elapsed_ms: float | None = None,
        bridge_action: Any = None,
        fingerprint_mismatch: bool = False,
        cancelled: bool = False,
        chunks: int = 0,
        rollouts: int = 0,
        early_stopped: bool = False,
        error: str | None = None,
    ) -> SchedulerDecision:
        best = bridge_action if bridge_action is not None else fallback_action
        stall_ms = (
            max(0.0, float(unhidden_stall_ms))
            if unhidden_stall_ms is not None
            else max(0.0, float(join_wait_ms))
        )
        pending_ms = (
            max(0.0, float(pending_elapsed_ms))
            if pending_elapsed_ms is not None
            else max(0.0, float(overlap_ms) + float(join_wait_ms))
        )
        return SchedulerDecision(
            status="fallback",
            best_action=best,
            pacing_mode=pacing_mode,
            anim_overlap_ms=max(0.0, overlap_ms),
            pimc_chunks=chunks,
            pimc_early_stopped=early_stopped,
            pimc_cancelled=cancelled,
            fingerprint_mismatch=fingerprint_mismatch,
            fallback=True,
            fallback_reason=reason,
            phase=phase,
            fingerprint=fingerprint,
            rollouts_done=rollouts,
            join_wait_ms=max(0.0, join_wait_ms),
            compute_elapsed_ms=max(0.0, float(compute_elapsed_ms)),
            call_elapsed_ms=max(0.0, float(call_elapsed_ms)),
            lock_wait_ms=max(0.0, float(lock_wait_ms)),
            unhidden_stall_ms=stall_ms,
            pending_elapsed_ms=pending_ms,
            error=error,
        )

    def _pad_normal_dwell(self, elapsed_s: float, phase: str) -> float:
        min_dwell, _max_dwell = dwell_window_for_phase(phase, self.config)
        pad_s = max(0.0, min_dwell - max(0.0, elapsed_s))
        if pad_s <= 0.0:
            return 0.0
        slept = 0.0
        # Heartbeat-aware padding: if a heartbeat callback is present, sleep in
        # short slices so a dead/closed UI loop can stop padding promptly.
        if self._heartbeat_fn is None:
            self._sleep_fn(pad_s)
            return pad_s * 1000.0
        remaining = pad_s
        slice_s = 0.05
        while remaining > 1e-9:
            try:
                alive = bool(self._heartbeat_fn())
            except Exception:
                alive = False
            if not alive:
                break
            step = min(slice_s, remaining)
            self._sleep_fn(step)
            slept += step
            remaining -= step
        return slept * 1000.0

    def _handle_anim_idle(
        self,
        *,
        fingerprint: str,
        phase: str,
        pacing_mode: str,
        eligibility: ComputeEligibility,
        obs_payload: Any,
        legal_mask: Any,
        policy_fallback: Any,
    ) -> SchedulerDecision:
        with self._lock:
            job = self._active_job
            if job is not None and job.fingerprint != fingerprint:
                # Mismatch: detach immediately so stale result can never be adopted.
                self._active_job = None
                self._generation += 1
                self._cancel_job_handle(job)
                stale_job = job
                mismatch = True
            elif job is not None:
                stale_job = None
                mismatch = False
            else:
                stale_job = None
                mismatch = False
                return self._policy_fallback_decision(
                    reason="no_background_job",
                    fallback_action=policy_fallback,
                    pacing_mode=pacing_mode,
                    phase=phase,
                    fingerprint=fingerprint,
                )

        if mismatch and stale_job is not None:
            return self._handle_mismatch(
                stale_job=stale_job,
                fingerprint=fingerprint,
                phase=phase,
                pacing_mode=pacing_mode,
                obs_payload=obs_payload,
                legal_mask=legal_mask,
                policy_fallback=policy_fallback,
            )

        assert job is not None
        entry_now = self._clock()
        overlap_ms = self._job_overlap_ms(job, entry_now)
        elapsed_at_entry = max(0.0, entry_now - job.started_monotonic)
        if job.done.is_set():
            # Already complete before animation idle: 0ms added wait.
            with self._lock:
                if self._active_job is job:
                    self._active_job = None
                    self._generation += 1
            self._cleanup_job_handle(job)
            self._join_job(job, 0.0)
            decision = self._collect_result(
                job,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                now=entry_now,
                overlap_ms=overlap_ms,
                join_wait_ms=0.0,
                cancel_requested=job.cancel_requested,
            )
            if (
                decision.status == "ready"
                and pacing_mode == "normal"
            ):
                decision.dwell_pad_ms = self._pad_normal_dwell(elapsed_at_entry, phase)
            elif decision.status == "fallback":
                decision.best_action = (
                    policy_fallback if policy_fallback is not None else decision.best_action
                )
                decision.fallback = True
            return decision

        if pacing_mode == "normal":
            return self._handle_normal_anim_idle(
                job=job,
                fingerprint=fingerprint,
                phase=phase,
                overlap_ms=overlap_ms,
                entry_now=entry_now,
                policy_fallback=policy_fallback,
            )
        return self._handle_turbo_anim_idle(
            job=job,
            eligibility=eligibility,
            fingerprint=fingerprint,
            phase=phase,
            overlap_ms=overlap_ms,
            policy_fallback=policy_fallback,
        )

    def _handle_normal_anim_idle(
        self,
        *,
        job: _BackgroundJob,
        fingerprint: str,
        phase: str,
        overlap_ms: float,
        entry_now: float,
        policy_fallback: Any,
    ) -> SchedulerDecision:
        _min_dwell, max_dwell = dwell_window_for_phase(phase, self.config)
        # Continue background computation within the phase dwell budget.
        deadline = job.started_monotonic + max_dwell
        remaining = deadline - entry_now
        done = job.done.wait(remaining) if remaining > 0.0 else job.done.is_set()
        now = self._clock()
        join_wait_ms = max(0.0, (now - entry_now) * 1000.0)
        if done or job.done.is_set():
            with self._lock:
                if self._active_job is job:
                    self._active_job = None
                    self._generation += 1
            self._cleanup_job_handle(job)
            self._join_job(job, 0.0)
            decision = self._collect_result(
                job,
                pacing_mode="normal",
                phase=phase,
                fingerprint=fingerprint,
                now=now,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                cancel_requested=job.cancel_requested,
            )
            if decision.status == "ready":
                elapsed = max(0.0, now - job.started_monotonic)
                decision.dwell_pad_ms = self._pad_normal_dwell(elapsed, phase)
            elif decision.status == "fallback":
                decision.best_action = (
                    policy_fallback if policy_fallback is not None else decision.best_action
                )
                decision.fallback = True
            return decision

        # Dwell budget exhausted: cancel at chunk boundary and use partial result if ready.
        with self._lock:
            if self._active_job is job:
                self._active_job = None
                self._generation += 1
        self._cancel_job_handle(job)
        joined = self._join_job(job, self.config.cancel_join_timeout_s)
        now = self._clock()
        join_wait_ms = max(0.0, (now - entry_now) * 1000.0)
        if job.done.is_set():
            decision = self._collect_result(
                job,
                pacing_mode="normal",
                phase=phase,
                fingerprint=fingerprint,
                now=now,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                cancel_requested=True,
            )
            if (
                decision.status == "fallback"
                and policy_fallback is not None
            ):
                decision.best_action = policy_fallback
            return decision
        with self._lock:
            if job in self._retired_jobs:
                self._retired_jobs.remove(job)
            if job.thread is not None and job.thread.is_alive():
                self._append_retired_locked(job)
        decision = self._policy_fallback_decision(
            reason="dwell_budget_exhausted" if not joined else "cancelled_no_action",
            fallback_action=policy_fallback,
            pacing_mode="normal",
            phase=phase,
            fingerprint=fingerprint,
            overlap_ms=overlap_ms,
            join_wait_ms=join_wait_ms,
            cancelled=True,
        )
        return decision

    def _handle_turbo_anim_idle(
        self,
        *,
        job: _BackgroundJob,
        eligibility: ComputeEligibility,
        fingerprint: str,
        phase: str,
        overlap_ms: float,
        policy_fallback: Any,
    ) -> SchedulerDecision:
        grace_s = turbo_grace_budget_ms(eligibility, self.config) / 1000.0
        entry_now = self._clock()
        if grace_s > 0.0:
            # Wait only up to the bounded crisis/pack grace window, reserving
            # room for the bounded cancel/join so total post-idle wait <= grace.
            cancel_budget = min(self.config.cancel_join_timeout_s, grace_s)
            wait_s = max(0.0, grace_s - cancel_budget)
            done = job.done.wait(wait_s) if wait_s > 0.0 else job.done.is_set()
            now = self._clock()
            join_wait_ms = max(0.0, (now - entry_now) * 1000.0)
            if done or job.done.is_set():
                with self._lock:
                    if self._active_job is job:
                        self._active_job = None
                        self._generation += 1
                self._cleanup_job_handle(job)
                self._join_job(job, 0.0)
                decision = self._collect_result(
                    job,
                    pacing_mode="turbo",
                    phase=phase,
                    fingerprint=fingerprint,
                    now=now,
                    overlap_ms=overlap_ms,
                    join_wait_ms=join_wait_ms,
                    cancel_requested=job.cancel_requested,
                )
                if decision.status == "fallback":
                    decision.best_action = (
                        policy_fallback
                        if policy_fallback is not None
                        else decision.best_action
                    )
                return decision
            # Grace exhausted: cancel cleanly and return partial action if it arrives.
            with self._lock:
                if self._active_job is job:
                    self._active_job = None
                    self._generation += 1
            self._cancel_job_handle(job)
            self._join_job(job, cancel_budget)
            now = self._clock()
            join_wait_ms = max(0.0, (now - entry_now) * 1000.0)
            if job.done.is_set():
                decision = self._collect_result(
                    job,
                    pacing_mode="turbo",
                    phase=phase,
                    fingerprint=fingerprint,
                    now=now,
                    overlap_ms=overlap_ms,
                    join_wait_ms=join_wait_ms,
                    cancel_requested=True,
                )
                if decision.status == "fallback" and policy_fallback is not None:
                    decision.best_action = policy_fallback
                return decision
            with self._lock:
                if job.thread is not None and job.thread.is_alive():
                    self._append_retired_locked(job)
            return self._policy_fallback_decision(
                reason="turbo_crisis_grace_exhausted",
                fallback_action=policy_fallback,
                pacing_mode="turbo",
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                cancelled=True,
            )

        # Turbo non-urgent: zero hidden wait; cancel and adopt only a prompt
        # chunk-boundary partial result, otherwise return policy fallback.
        with self._lock:
            if self._active_job is job:
                self._active_job = None
                self._generation += 1
        self._cancel_job_handle(job)
        self._join_job(job, self.config.cancel_join_timeout_s)
        now = self._clock()
        join_wait_ms = max(0.0, (now - entry_now) * 1000.0)
        if job.done.is_set():
            decision = self._collect_result(
                job,
                pacing_mode="turbo",
                phase=phase,
                fingerprint=fingerprint,
                now=now,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                cancel_requested=True,
            )
            if decision.status == "fallback" and policy_fallback is not None:
                decision.best_action = policy_fallback
            return decision
        with self._lock:
            if job.thread is not None and job.thread.is_alive():
                self._append_retired_locked(job)
        return self._policy_fallback_decision(
            reason="turbo_zero_wait_cancelled",
            fallback_action=policy_fallback,
            pacing_mode="turbo",
            phase=phase,
            fingerprint=fingerprint,
            overlap_ms=overlap_ms,
            join_wait_ms=join_wait_ms,
            cancelled=True,
        )

    def _handle_mismatch(
        self,
        *,
        stale_job: _BackgroundJob,
        fingerprint: str,
        phase: str,
        pacing_mode: str,
        obs_payload: Any,
        legal_mask: Any,
        policy_fallback: Any,
    ) -> SchedulerDecision:
        stale_entry = self._clock()
        overlap_ms = self._job_overlap_ms(stale_job, stale_entry)
        joined = self._join_job(stale_job, self.config.cancel_join_timeout_s)
        join_wait_ms = max(0.0, (self._clock() - stale_entry) * 1000.0)
        if not joined or (
            stale_job.thread is not None and stale_job.thread.is_alive()
        ):
            with self._lock:
                self._append_retired_locked(stale_job)
            return self._policy_fallback_decision(
                reason="stale_job_still_running",
                fallback_action=policy_fallback,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                fingerprint_mismatch=True,
                cancelled=True,
            )

        # Stale worker is fully stopped/detached; its result is never adopted.
        if obs_payload is None:
            return self._policy_fallback_decision(
                reason="fingerprint_mismatch_no_payload",
                fallback_action=policy_fallback,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                fingerprint_mismatch=True,
                cancelled=True,
            )
        session = self._get_session()
        if session is None:
            return self._policy_fallback_decision(
                reason="fingerprint_mismatch_session_unavailable",
                fallback_action=policy_fallback,
                pacing_mode=pacing_mode,
                phase=phase,
                fingerprint=fingerprint,
                overlap_ms=overlap_ms,
                join_wait_ms=join_wait_ms,
                fingerprint_mismatch=True,
                cancelled=True,
                error=self._session_error,
            )
        fallback_result, error, timed_out, fb_timing = self._run_short_fallback_timed(
            session=session,
            obs_payload=obs_payload,
            legal_mask=legal_mask,
        )
        now = self._clock()
        total_join_ms = max(0.0, (now - stale_entry) * 1000.0)
        fb_lock_wait_ms = max(0.0, float(fb_timing.get("lock_wait_ms", 0.0)))
        fb_call_ms = max(0.0, float(fb_timing.get("call_elapsed_ms", 0.0)))
        if fallback_result is not None and error is None:
            best_action = _result_get(
                fallback_result, "best_action", "action", default=None
            )
            chunks = (
                _as_int(_result_get(fallback_result, "chunks_done", "chunks", default=0))
                or 0
            )
            rollouts = (
                _as_int(_result_get(fallback_result, "rollouts_done", default=0)) or 0
            )
            early = bool(_result_get(fallback_result, "early_stopped", default=False))
            cancelled = bool(_result_get(fallback_result, "cancelled", default=False))
            raw_compute_ms = _as_float(
                _result_get(
                    fallback_result, "elapsed_ms", "compute_elapsed_ms", default=None
                )
            )
            raw_call_ms = _as_float(
                _result_get(fallback_result, "call_elapsed_ms", default=None)
            )
            compute_elapsed_ms = (
                max(0.0, raw_compute_ms) if raw_compute_ms is not None else fb_call_ms
            )
            call_elapsed_ms = (
                max(0.0, raw_call_ms) if raw_call_ms is not None else fb_call_ms
            )
            if best_action is not None:
                search_evidence = _extract_search_evidence(
                    fallback_result, best_action, rollouts=rollouts
                )
                return SchedulerDecision(
                    status="fallback",
                    best_action=best_action,
                    scores=_result_get(fallback_result, "scores", default=None),
                    q_values=_result_get(
                        fallback_result, "q_values", "scores", default=None
                    ),
                    pacing_mode=pacing_mode,
                    anim_overlap_ms=max(0.0, overlap_ms),
                    pimc_chunks=chunks,
                    pimc_early_stopped=early,
                    pimc_cancelled=cancelled,
                    fingerprint_mismatch=True,
                    fallback=True,
                    fallback_reason="fingerprint_mismatch",
                    phase=phase,
                    fingerprint=fingerprint,
                    rollouts_done=rollouts,
                    valid_worlds=search_evidence["valid_worlds"],
                    search_best_score=search_evidence["search_best_score"],
                    search_baseline_score=search_evidence["search_baseline_score"],
                    search_delta=search_evidence["search_delta"],
                    search_top1_top2_margin=search_evidence[
                        "search_top1_top2_margin"
                    ],
                    search_finished=search_evidence["search_finished"],
                    search_early_stop_reason=search_evidence[
                        "search_early_stop_reason"
                    ],
                    search_lethal=search_evidence["search_lethal"],
                    join_wait_ms=total_join_ms,
                    compute_elapsed_ms=compute_elapsed_ms,
                    call_elapsed_ms=call_elapsed_ms,
                    lock_wait_ms=fb_lock_wait_ms,
                    unhidden_stall_ms=total_join_ms,
                    pending_elapsed_ms=max(0.0, overlap_ms + total_join_ms),
                    extra={"fallback_ran": True},
                )
        reason = "fingerprint_mismatch_timeout" if timed_out else (
            "fingerprint_mismatch_fallback_exception"
            if error is not None
            else "fingerprint_mismatch_fallback_empty"
        )
        return self._policy_fallback_decision(
            reason=reason,
            fallback_action=policy_fallback,
            pacing_mode=pacing_mode,
            phase=phase,
            fingerprint=fingerprint,
            overlap_ms=overlap_ms,
            join_wait_ms=total_join_ms,
            compute_elapsed_ms=fb_call_ms,
            call_elapsed_ms=fb_call_ms,
            lock_wait_ms=fb_lock_wait_ms,
            unhidden_stall_ms=total_join_ms,
            pending_elapsed_ms=max(0.0, overlap_ms + total_join_ms),
            fingerprint_mismatch=True,
            cancelled=True,
            error=error,
        )

    def _run_short_fallback(
        self,
        *,
        session: Any,
        obs_payload: Any,
        legal_mask: Any,
    ) -> tuple[Any | None, str | None, bool]:
        """Run a bounded short PIMC fallback on the latest public state."""
        result, error, timed_out, _timing = self._run_short_fallback_timed(
            session=session,
            obs_payload=obs_payload,
            legal_mask=legal_mask,
        )
        return result, error, timed_out

    def _run_short_fallback_timed(
        self,
        *,
        session: Any,
        obs_payload: Any,
        legal_mask: Any,
    ) -> tuple[Any | None, str | None, bool, dict[str, float]]:
        """Run a bounded short PIMC fallback and return lock/call timing."""
        timeout_ms = float(self.config.fallback_timeout_ms)
        timeout_s = timeout_ms / 1000.0
        handle = self._new_cancel_handle()
        box: dict[str, Any] = {
            "result": None,
            "error": None,
            "lock_wait_ms": 0.0,
            "call_elapsed_ms": 0.0,
        }
        done = threading.Event()

        def _run() -> None:
            try:
                t_lock0 = time.perf_counter()
                acquired = self._session_lock.acquire(timeout=max(0.0, timeout_s))
                box["lock_wait_ms"] = max(
                    0.0, (time.perf_counter() - t_lock0) * 1000.0
                )
                if not acquired:
                    box["error"] = "session_busy"
                    return
                t_call0 = time.perf_counter()
                try:
                    box["result"] = session.start_or_run_chunks(
                        obs_payload,
                        legal_mask,
                        int(self.config.fallback_chunk_size),
                        int(self.config.fallback_max_chunks),
                        float(self.config.early_stop_margin),
                        handle,
                    )
                finally:
                    box["call_elapsed_ms"] = max(
                        0.0, (time.perf_counter() - t_call0) * 1000.0
                    )
                    self._session_lock.release()
            except BaseException as exc:  # noqa: BLE001
                box["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                done.set()

        thread = threading.Thread(
            target=_run,
            name="pimc-overlap-fallback",
            daemon=True,
        )
        thread.start()
        finished = done.wait(timeout_s)
        timing = {
            "lock_wait_ms": float(box["lock_wait_ms"]),
            "call_elapsed_ms": float(box["call_elapsed_ms"]),
        }
        if not finished:
            _safe_call(getattr(handle, "cancel", None))
            _safe_call(getattr(thread, "join", None), self.config.cancel_join_timeout_s)
            timing["lock_wait_ms"] = float(box["lock_wait_ms"])
            timing["call_elapsed_ms"] = float(box["call_elapsed_ms"])
            if not done.is_set():
                return None, None, True, timing
            finished = True
        thread.join(0.0)
        timing["lock_wait_ms"] = float(box["lock_wait_ms"])
        timing["call_elapsed_ms"] = float(box["call_elapsed_ms"])
        if box["error"] is not None:
            return None, str(box["error"]), False, timing
        if box["result"] is None:
            return None, None, False, timing
        return box["result"], None, False, timing


__all__ = [
    "CLOSE_JOIN_TOTAL_TIMEOUT_S",
    "DEFAULT_DWELL_WINDOWS_S",
    "MAX_RETIRED_JOBS",
    "NORMAL_DWELL_WINDOWS_S",
    "OVERRIDE_GUARD_HIGH_CONFIDENCE_DELTA_V",
    "OVERRIDE_GUARD_HIGH_CONFIDENCE_PROB",
    "OVERRIDE_GUARD_MIN_CHUNKS",
    "OVERRIDE_GUARD_MIN_DELTA_V",
    "OVERRIDE_GUARD_MIN_ROLLOUTS",
    "OVERRIDE_GUARD_MIN_VALID_WORLDS",
    "PACING_MODES",
    "SESSION_LOCK_ACQUIRE_TIMEOUT_S",
    "TURBO_CRISIS_GRACE_CAP_MS",
    "ComputeEligibility",
    "LocalPimcCancelHandle",
    "OverrideGuardResult",
    "OverlapPimcScheduler",
    "OverlapSchedulerConfig",
    "SchedulerDecision",
    "evaluate_overlap_override_guard",
    "policy_top_probability",
    "decide_compute_eligibility",
    "dwell_window_for_phase",
    "is_turbo_grace_eligible",
    "normalize_pacing_mode",
    "resolve_pacing_mode",
    "turbo_grace_budget_ms",
]
