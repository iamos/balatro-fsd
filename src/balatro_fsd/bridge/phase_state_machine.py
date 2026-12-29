"""Canonical live-session phase state machine.

This module is the single source of truth for phase normalization, the allowed
live-session transition table, transient phase/snapshot mismatch detection, and
in-flight action transition tracking.  It is shared by the BalatroBot adapter,
the live overlap scheduler, and the live state/control layers.

The canonical run phase values match :class:`balatro_fsd.schema.PhaseKind`
exactly (``blind_select`` .. ``game_over``); :class:`SessionPhase` adds the two
non-run phases ``splash`` and ``menu`` without changing the schema or JSON
format.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class SessionPhase(StrEnum):
    """Canonical live-session phase.

    The six run phases match ``balatro_fsd.schema.PhaseKind`` string values
    one-to-one; ``SPLASH`` and ``MENU`` are non-run phases.
    """

    SPLASH = "splash"
    MENU = "menu"
    BLIND_SELECT = "blind_select"
    SELECTING_HAND = "selecting_hand"
    ROUND_EVAL = "round_eval"
    SHOP = "shop"
    PACK_OPENING = "pack_opening"
    GAME_OVER = "game_over"


# Legacy adapter alias map, preserved byte-for-value for existing callers.
# Adapter's StateTranslator uses this strict table so MENU/UNKNOWN/SPLASH keep
# raising StateTranslationError there.  normalize_session_phase accepts a
# superset (see LEGACY_PHASE_ALIASES).
PHASE_ALIASES: dict[str, str] = {
    "BLIND_SELECT": "blind_select",
    "SELECTING_HAND": "selecting_hand",
    "ROUND_EVAL": "round_eval",
    "SHOP": "shop",
    "SMODS_BOOSTER_OPENED": "pack_opening",
    "BOOSTER_OPENED": "pack_opening",
    "PACK_OPENING": "pack_opening",
    "TAROT_PACK": "pack_opening",
    "PLANET_PACK": "pack_opening",
    "SPECTRAL_PACK": "pack_opening",
    "STANDARD_PACK": "pack_opening",
    "BUFFOON_PACK": "pack_opening",
    "GAME_OVER": "game_over",
    "GAME_WON": "game_over",
    "blind_select": "blind_select",
    "selecting_hand": "selecting_hand",
    "round_eval": "round_eval",
    "shop": "shop",
    "pack_opening": "pack_opening",
    "game_over": "game_over",
}

TERMINAL_RAW_STATES: frozenset[str] = frozenset({"GAME_OVER", "GAME_WON"})
NON_TERMINAL_RAW_STATES: frozenset[str] = frozenset({"MENU", "UNKNOWN"})
ACTIVE_RUN_PHASES: frozenset[str] = frozenset(
    {"blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"}
)
ACTIVE_RUN_SESSION_PHASES: frozenset[SessionPhase] = frozenset(
    {
        SessionPhase.BLIND_SELECT,
        SessionPhase.SELECTING_HAND,
        SessionPhase.ROUND_EVAL,
        SessionPhase.SHOP,
        SessionPhase.PACK_OPENING,
    }
)

# Lowercase normalized alias map used by both normalize_session_phase and the
# overlap scheduler.  Values are legacy canonical phase labels; the overlap
# scheduler still calls the cash-out window ``cash_out`` while normalize maps
# it to SessionPhase.ROUND_EVAL.
LEGACY_PHASE_ALIASES: dict[str, str] = {
    **{key.lower(): value for key, value in PHASE_ALIASES.items()},
    "pack": "pack_opening",
    "cash_out": "cash_out",
    "cashout": "cash_out",
    "cashout_screen": "cash_out",
    "menu": "menu",
    "splash": "splash",
}

_ALIAS_TO_SESSION_PHASE: dict[str, SessionPhase] = {
    alias: (
        SessionPhase.ROUND_EVAL
        if canonical == "cash_out"
        else SessionPhase(canonical)
    )
    for alias, canonical in LEGACY_PHASE_ALIASES.items()
}

_WHITESPACE_RE = re.compile(r"\s+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def normalize_session_phase(raw: Any) -> SessionPhase | None:
    """Normalize a raw phase/state string to :class:`SessionPhase`.

    Accepts:

    * :class:`SessionPhase` members (returned unchanged);
    * all keys of the legacy adapter map (``BLIND_SELECT``, ``GAME_WON``,
      ``SMODS_BOOSTER_OPENED``, pack aliases, etc.);
    * case-, whitespace-, hyphen-, and underscore-insensitive variants of the
      canonical phases and aliases (``" selecting hand "`` -> ``SELECTING_HAND``);
    * legacy overlap aliases (``pack``, ``cashout``/``cash_out`` ->
      ``ROUND_EVAL``);
    * exporter ``inactive_phase`` values ``menu``/``splash``.

    Returns ``None`` for empty, non-string, or unknown values (including
    ``"unknown"``).  Never raises.
    """
    if isinstance(raw, SessionPhase):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip().lower().replace("-", "_")
    if not text:
        return None
    normalized = _WHITESPACE_RE.sub("_", text)
    normalized = _MULTI_UNDERSCORE_RE.sub("_", normalized).strip("_")
    if not normalized:
        return None
    return _ALIAS_TO_SESSION_PHASE.get(normalized)


ALLOWED_PHASE_TRANSITIONS: dict[SessionPhase, frozenset[SessionPhase]] = {
    SessionPhase.SPLASH: frozenset({SessionPhase.MENU}),
    SessionPhase.MENU: frozenset({SessionPhase.BLIND_SELECT}),
    SessionPhase.BLIND_SELECT: frozenset(
        {
            SessionPhase.BLIND_SELECT,
            SessionPhase.SELECTING_HAND,
            SessionPhase.PACK_OPENING,
        }
    ),
    SessionPhase.SELECTING_HAND: frozenset(
        {
            SessionPhase.SELECTING_HAND,
            SessionPhase.ROUND_EVAL,
            SessionPhase.GAME_OVER,
        }
    ),
    SessionPhase.ROUND_EVAL: frozenset({SessionPhase.SHOP}),
    SessionPhase.SHOP: frozenset(
        {
            SessionPhase.SHOP,
            SessionPhase.PACK_OPENING,
            SessionPhase.BLIND_SELECT,
        }
    ),
    SessionPhase.PACK_OPENING: frozenset(
        {
            SessionPhase.PACK_OPENING,
            SessionPhase.SHOP,
            SessionPhase.BLIND_SELECT,
        }
    ),
    SessionPhase.GAME_OVER: frozenset({SessionPhase.MENU}),
}


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _hand_card_count(value: Any) -> int | None:
    """Return a card count for a hand sequence/mapping/int, else ``None``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, Mapping):
        if "hand" in value:
            return _hand_card_count(value["hand"])
        return len(value)
    if isinstance(value, (str, bytes, bytearray)):
        return None
    try:
        return len(value)
    except TypeError:
        return None


def _same_position(
    prev_ante: int | None,
    prev_round: int | None,
    ante: int | None,
    round_num: int | None,
) -> bool:
    if prev_ante is not None and ante is not None and prev_ante != ante:
        return False
    return not (
        prev_round is not None
        and round_num is not None
        and prev_round != round_num
    )


def phase_transition_rejection_reason(
    prev: SessionPhase | str | None,
    next_phase: SessionPhase | str | None,
    *,
    return_phase: SessionPhase | str | None = None,
    ante: int | None = None,
    round: int | None = None,
    prev_ante: int | None = None,
    prev_round: int | None = None,
    hand: Sequence[Any] | Mapping[str, Any] | int | None = None,
) -> str | None:
    """Return a short rejection reason, or ``None`` when the transition is valid.

    Context conventions (all optional; omitted/unknown context never invents a
    rejection beyond the structural edge table):

    * ``prev_ante``/``prev_round`` describe the source snapshot.
    * ``ante``/``round`` describe the destination snapshot.
    * ``hand`` is the destination hand (sequence/mapping of cards, or a count).
    * ``return_phase`` is the recorded pack-return target.  Entering
      ``PACK_OPENING`` from ``BLIND_SELECT``/``SHOP`` requires it to equal the
      origin phase; exiting ``PACK_OPENING`` to ``SHOP``/``BLIND_SELECT``
      requires it to equal the destination when it is supplied.

    Positional checks are enforced when both sides of a pair are supplied:
    same-position edges reject whenever both given values disagree; an
    explicitly contradictory round/hand pair rejects; missing context passes.
    """
    prev_phase = normalize_session_phase(prev)
    next_phase_norm = normalize_session_phase(next_phase)
    if prev_phase is None or next_phase_norm is None:
        return "invalid_phase"
    allowed = ALLOWED_PHASE_TRANSITIONS.get(prev_phase)
    if allowed is None or next_phase_norm not in allowed:
        return f"forbidden_transition:{prev_phase.value}->{next_phase_norm.value}"

    return_phase_norm: SessionPhase | None = None
    if return_phase is not None:
        return_phase_norm = normalize_session_phase(return_phase)
        if return_phase_norm is None:
            return "invalid_return_phase"

    ante_v = _optional_int(ante)
    round_v = _optional_int(round)
    prev_ante_v = _optional_int(prev_ante)
    prev_round_v = _optional_int(prev_round)

    if prev_phase is SessionPhase.SPLASH:
        return None

    if prev_phase is SessionPhase.MENU:
        if ante_v is not None and ante_v != 1:
            return "menu_new_run_requires_ante_1"
        if round_v is not None and round_v != 0:
            return "menu_new_run_requires_round_0"
        return None

    if prev_phase is SessionPhase.GAME_OVER:
        return None

    if (
        prev_phase is SessionPhase.BLIND_SELECT
        and next_phase_norm is SessionPhase.SELECTING_HAND
    ):
        if (
            prev_ante_v is not None
            and ante_v is not None
            and prev_ante_v != ante_v
        ):
            return "blind_select_to_selecting_hand_ante_changed"
        round_delta_ok: bool | None = None
        if prev_round_v is not None and round_v is not None:
            round_delta_ok = (round_v - prev_round_v) >= 1
        hand_size = _hand_card_count(hand)
        hand_ok: bool | None = None if hand_size is None else hand_size > 0
        if round_delta_ok is True or hand_ok is True:
            return None
        if round_delta_ok is False and hand_ok is False:
            return "blind_select_to_selecting_hand_requires_round_advance_or_hand"
        return None

    if (
        prev_phase is SessionPhase.BLIND_SELECT
        and next_phase_norm is SessionPhase.PACK_OPENING
    ):
        if not _same_position(prev_ante_v, prev_round_v, ante_v, round_v):
            return "pack_opening_position_changed"
        if return_phase_norm is not SessionPhase.BLIND_SELECT:
            return "blind_select_pack_requires_return_phase_blind_select"
        return None

    if (
        prev_phase is SessionPhase.SHOP
        and next_phase_norm is SessionPhase.PACK_OPENING
    ):
        if not _same_position(prev_ante_v, prev_round_v, ante_v, round_v):
            return "pack_opening_position_changed"
        if return_phase_norm is not SessionPhase.SHOP:
            return "shop_pack_requires_return_phase_shop"
        return None

    if prev_phase is SessionPhase.SHOP and next_phase_norm is SessionPhase.BLIND_SELECT:
        if (
            prev_round_v is not None
            and round_v is not None
            and prev_round_v != round_v
        ):
            return "shop_to_blind_select_round_changed"
        if prev_ante_v is not None and ante_v is not None:
            delta = ante_v - prev_ante_v
            if delta not in (0, 1):
                return "shop_to_blind_select_requires_same_ante_or_boss_ante_plus_1"
        return None

    if prev_phase is SessionPhase.PACK_OPENING:
        if not _same_position(prev_ante_v, prev_round_v, ante_v, round_v):
            return "pack_opening_position_changed"
        valid_pack_origins = {SessionPhase.SHOP, SessionPhase.BLIND_SELECT}
        if next_phase_norm is SessionPhase.PACK_OPENING:
            if (
                return_phase_norm is not None
                and return_phase_norm not in valid_pack_origins
            ):
                return "invalid_pack_return_phase"
            return None
        if return_phase_norm is not None and return_phase_norm is not next_phase_norm:
            return "pack_exit_return_phase_mismatch"
        return None

    # All remaining edges are same-(ante, round) self/forward transitions.
    if not _same_position(prev_ante_v, prev_round_v, ante_v, round_v):
        return "position_changed"
    return None


def validate_phase_transition(
    prev: SessionPhase | str | None,
    next_phase: SessionPhase | str | None,
    *,
    return_phase: SessionPhase | str | None = None,
    ante: int | None = None,
    round: int | None = None,
    prev_ante: int | None = None,
    prev_round: int | None = None,
    hand: Sequence[Any] | Mapping[str, Any] | int | None = None,
) -> bool:
    """Validate ``prev -> next_phase`` against the allowed transition table.

    The base call form ``validate_phase_transition(prev, next)`` checks the
    structural edge table only.  Supply snapshot context keywords for the
    invariant checks:

    * ``prev_ante``/``prev_round``: source snapshot ante/round.
    * ``ante``/``round``: destination snapshot ante/round.
    * ``hand``: destination hand cards (or card count).
    * ``return_phase``: recorded pack origin (required when entering
      ``PACK_OPENING``; optionally checked when exiting it).

    Returns ``True`` only for an allowed, invariant-consistent transition.
    ``None``/unknown/invalid phase values return ``False`` without raising.
    """
    return (
        phase_transition_rejection_reason(
            prev,
            next_phase,
            return_phase=return_phase,
            ante=ante,
            round=round,
            prev_ante=prev_ante,
            prev_round=prev_round,
            hand=hand,
        )
        is None
    )


def _snapshot_field(
    snapshot: Mapping[str, Any],
    key: str,
    containers: tuple[str, ...] = (),
) -> tuple[bool, Any]:
    if key in snapshot:
        return True, snapshot.get(key)
    for container in containers:
        nested = snapshot.get(container)
        if isinstance(nested, Mapping) and key in nested:
            return True, nested.get(key)
    return False, None


def snapshot_session_phase(
    snapshot: Mapping[str, Any] | None,
) -> SessionPhase | None:
    """Extract and normalize the phase from a canonical/PlayerView snapshot.

    Checks ``phase`` then ``state`` then ``inactive_phase`` (the exporter's
    explicit non-run marker); returns ``None`` when absent or unknown.
    """
    if not isinstance(snapshot, Mapping):
        return None
    for key in ("phase", "state", "inactive_phase"):
        phase = normalize_session_phase(snapshot.get(key))
        if phase is not None:
            return phase
    return None


def validate_snapshot_transition(
    prev_snapshot: Mapping[str, Any] | None,
    next_snapshot: Mapping[str, Any] | None,
    *,
    return_phase: SessionPhase | str | None = None,
) -> bool:
    """Validate a transition between two canonical snapshot mappings.

    Accepted snapshot keys: ``phase`` (or ``state``/``inactive_phase``),
    ``ante``, ``round``, ``hand``.  PlayerView-style nested ``game``/``run``
    for ante/round and ``current_round``/``round`` for hands are not required
    here; buffers should pass canonical snapshots.
    """
    if not isinstance(prev_snapshot, Mapping) or not isinstance(
        next_snapshot, Mapping
    ):
        return False
    prev_phase = snapshot_session_phase(prev_snapshot)
    next_phase = snapshot_session_phase(next_snapshot)
    _, hand = _snapshot_field(next_snapshot, "hand")
    return validate_phase_transition(
        prev_phase,
        next_phase,
        return_phase=return_phase,
        ante=_optional_int(next_snapshot.get("ante")),
        round=_optional_int(next_snapshot.get("round")),
        prev_ante=_optional_int(prev_snapshot.get("ante")),
        prev_round=_optional_int(prev_snapshot.get("round")),
        hand=hand,
    )


def is_transient_phase_mismatch(
    phase: SessionPhase | str | None,
    snapshot: Mapping[str, Any] | None,
) -> bool:
    """Return ``True`` when a frame's phase label lags its snapshot contents.

    This is a diagnostic/guard predicate for single-frame animation or RPC
    capture lags, not a transition validator.  It accepts a canonical snapshot
    mapping (top-level ``phase``/``ante``/``round``/``hand``/``hands_left``/
    ``pack_cards``) or a PlayerView-style mapping with nested ``game``/``run``
    ante+round and ``current_round``/``round`` hands_left.  Missing keys are
    treated as unknown and never mismatch; only explicit evidence flags:

    * ``blind_select`` with non-empty ``hand`` (cards already dealt);
    * ``selecting_hand`` with an explicitly empty ``hand`` or ``hands_left <= 0``;
    * ``round_eval`` with non-empty ``hand``;
    * ``shop`` with non-empty ``pack_cards`` (pack still open);
    * ``pack_opening`` with an explicitly empty ``pack_cards`` list;
    * ``game_over`` with ``hands_left > 0`` (non-terminal transient capture).

    Unknown/invalid phases and non-mapping snapshots return ``False``.
    """
    normalized = normalize_session_phase(phase)
    if normalized is None or not isinstance(snapshot, Mapping):
        return False

    if normalized is SessionPhase.BLIND_SELECT:
        present, hand = _snapshot_field(snapshot, "hand")
        if not present:
            return False
        count = _hand_card_count(hand)
        return count is not None and count > 0

    if normalized is SessionPhase.SELECTING_HAND:
        present_hand, hand = _snapshot_field(snapshot, "hand")
        if present_hand:
            count = _hand_card_count(hand)
            if count is not None and count == 0:
                return True
        present_hands, hands_left = _snapshot_field(
            snapshot, "hands_left", ("current_round", "round", "game")
        )
        if present_hands:
            value = _optional_int(hands_left)
            if value is not None and value <= 0:
                return True
        return False

    if normalized is SessionPhase.ROUND_EVAL:
        present, hand = _snapshot_field(snapshot, "hand")
        if not present:
            return False
        count = _hand_card_count(hand)
        return count is not None and count > 0

    if normalized is SessionPhase.SHOP:
        present, cards = _snapshot_field(snapshot, "pack_cards")
        if not present:
            return False
        count = _hand_card_count(cards)
        return count is not None and count > 0

    if normalized is SessionPhase.PACK_OPENING:
        present, cards = _snapshot_field(snapshot, "pack_cards")
        if not present:
            return False
        count = _hand_card_count(cards)
        return count is not None and count == 0

    if normalized is SessionPhase.GAME_OVER:
        present, hands_left = _snapshot_field(
            snapshot, "hands_left", ("current_round", "round", "game")
        )
        if not present:
            return False
        value = _optional_int(hands_left)
        return value is not None and value > 0

    return False


class InFlightStatus(StrEnum):
    """Result of observing an in-flight action transition."""

    MATCHED = "matched"
    WAITING = "waiting"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True, slots=True)
class _ActiveTransition:
    action_name: str
    from_phase: SessionPhase
    expected_phases: frozenset[SessionPhase]
    started_at: float
    ttl_s: float

    @property
    def expires_at(self) -> float:
        return self.started_at + self.ttl_s


class InFlightTransition:
    """Track one pending action until an expected destination phase arrives.

    Lifecycle contract for live-agent integration:

    1. Immediately after issuing an RPC action, call
       ``begin(action_name, from_phase, expected_phases, ttl_s=5.0)``.
       Expected phases are normalized with :func:`normalize_session_phase`.
    2. After each subsequent state poll, call
       ``observe(phase, snapshot, now)`` (``now`` defaults to the injected
       clock; pass it explicitly in tests or when polling loops already have a
       timestamp).
    3. Interpret the returned :class:`InFlightStatus`:

       * ``MATCHED`` -- the observed phase is expected AND the snapshot is not
         a transient mismatch.  The tracker auto-clears and is ready for the
         next action.
       * ``WAITING`` -- the transition is still pending (phase not expected,
         unknown phase, or transiently inconsistent snapshot).  Keep polling.
       * ``TIMED_OUT`` -- TTL expired (checked before phase matching, so an
         expired transition can never match late or stay stuck in WAITING).
         The tracker auto-clears; callers should force an RPC/state resync.

    Calling ``observe`` with no active transition returns ``MATCHED``
    (nothing to wait for).  A duplicate ``begin`` while an unexpired transition
    is active raises ``RuntimeError``; expired transitions are discarded and a
    new ``begin`` succeeds.  ``clear()``/``cancel()`` explicitly discard any
    active transition and return whether one was cleared.
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock: Callable[[], float] = clock or time.monotonic
        self._active: _ActiveTransition | None = None

    @property
    def active(self) -> bool:
        return self._active is not None

    @property
    def action_name(self) -> str | None:
        return None if self._active is None else self._active.action_name

    @property
    def from_phase(self) -> SessionPhase | None:
        return None if self._active is None else self._active.from_phase

    @property
    def expected_phases(self) -> frozenset[SessionPhase]:
        return (
            frozenset()
            if self._active is None
            else self._active.expected_phases
        )

    @property
    def started_at(self) -> float | None:
        return None if self._active is None else self._active.started_at

    @property
    def ttl_s(self) -> float | None:
        return None if self._active is None else self._active.ttl_s

    @property
    def expires_at(self) -> float | None:
        return None if self._active is None else self._active.expires_at

    def begin(
        self,
        action_name: str,
        from_phase: SessionPhase | str,
        expected_phases: (
            SessionPhase | str | Iterable[SessionPhase | str]
        ),
        ttl_s: float = 5.0,
        *,
        now: float | None = None,
    ) -> None:
        """Arm a transition; raises ``ValueError`` on invalid arguments."""
        if not isinstance(action_name, str) or not action_name.strip():
            raise ValueError("action_name must be a non-empty string")
        from_norm = normalize_session_phase(from_phase)
        if from_norm is None:
            raise ValueError(f"unsupported from_phase: {from_phase!r}")
        if isinstance(expected_phases, (str, SessionPhase)):
            raw_expected: list[Any] = [expected_phases]
        else:
            try:
                raw_expected = list(expected_phases)
            except TypeError:
                raise ValueError(
                    "expected_phases must be an iterable of phases"
                ) from None
        expected_norm: set[SessionPhase] = set()
        for raw in raw_expected:
            normalized = normalize_session_phase(raw)
            if normalized is None:
                raise ValueError(f"unsupported expected phase: {raw!r}")
            expected_norm.add(normalized)
        if not expected_norm:
            raise ValueError("expected_phases must not be empty")
        if isinstance(ttl_s, bool):
            raise ValueError("ttl_s must be a positive finite number")
        try:
            ttl_value = float(ttl_s)
        except (TypeError, ValueError):
            raise ValueError("ttl_s must be a positive finite number") from None
        if not math.isfinite(ttl_value) or ttl_value <= 0.0:
            raise ValueError("ttl_s must be a positive finite number")
        now_value = float(self._clock() if now is None else now)
        if self._active is not None:
            if now_value >= self._active.expires_at:
                self._active = None
            else:
                raise RuntimeError(
                    "transition already in flight: "
                    f"{self._active.action_name!r} "
                    f"({self._active.from_phase.value})"
                )
        self._active = _ActiveTransition(
            action_name=action_name.strip(),
            from_phase=from_norm,
            expected_phases=frozenset(expected_norm),
            started_at=now_value,
            ttl_s=ttl_value,
        )

    def observe(
        self,
        phase: SessionPhase | str | None,
        snapshot: Mapping[str, Any] | None = None,
        now: float | None = None,
    ) -> InFlightStatus:
        """Observe a candidate frame and classify the pending transition."""
        active = self._active
        if active is None:
            return InFlightStatus.MATCHED
        now_value = float(self._clock() if now is None else now)
        if now_value - active.started_at >= active.ttl_s:
            self._active = None
            return InFlightStatus.TIMED_OUT
        normalized = normalize_session_phase(phase)
        if normalized is None or normalized not in active.expected_phases:
            return InFlightStatus.WAITING
        if snapshot is not None and is_transient_phase_mismatch(
            normalized, snapshot
        ):
            return InFlightStatus.WAITING
        self._active = None
        return InFlightStatus.MATCHED

    def clear(self) -> bool:
        """Discard any active transition; returns whether one was cleared."""
        had_active = self._active is not None
        self._active = None
        return had_active

    def cancel(self) -> bool:
        """Alias for :meth:`clear` for explicit abort paths."""
        return self.clear()
