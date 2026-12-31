"""Public-State-Only Amber Acorn hidden-joker deduction tracker.

The Amber Acorn boss blind flips every held Joker face down and shuffles them.
This module remembers only the **public** face-up Joker multiset observed before
entering the boss blind, then narrows beliefs about which remembered Joker sits
in which current hidden slot from public feedback only:

* the Lua exporter's ``last_hand_joker_triggers`` side-channel (slot index +
  public displayed effect category/text), and/or
* public score deltas, hand composition, and the remembered public Joker
  multiset itself.

It never reads a hidden/face-down Joker's internal ``config.center.key``,
``ability``, stats, edition, or any other hidden identity field. While Amber
Acorn is active the hidden Joker list is only counted; even if a caller
mutates the hidden sentinel key/ability in the snapshot, outputs are
unchanged. Normal rounds are a complete no-op (no prior snapshot, no beliefs,
no reorder plan, no estimated-score adjustment).
"""

from __future__ import annotations

import itertools
import json
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_LOGGER = logging.getLogger(__name__)

AMBER_ACORN_BOSS_KEY = "bl_final_acorn"
AMBER_ACORN_BOSS_NAME = "Amber Acorn"

EFFECT_CHIPS = "+Chips"
EFFECT_MULT = "+Mult"
EFFECT_XMULT = "XMult"
EFFECT_AGAIN = "Again"
EFFECT_OTHER = "Other"

_CATEGORY_CHIPS = "chips"
_CATEGORY_MULT = "mult"
_CATEGORY_NEUTRAL = "neutral"
_CATEGORY_XMULT = "xmult"
_CATEGORY_RANK = {
    _CATEGORY_CHIPS: 0,
    _CATEGORY_MULT: 1,
    _CATEGORY_NEUTRAL: 2,
    _CATEGORY_XMULT: 3,
}

_PAIR_HAND_TYPES = frozenset(
    {
        "Pair",
        "Two Pair",
        "Three of a Kind",
        "Full House",
        "Four of a Kind",
        "Five of a Kind",
        "Flush House",
        "Flush Five",
    }
)

# Public ordering category overrides for Jokers whose public arithmetic hint
# can be conditional/inactive while their ordering role is fixed.
_ORDERING_CATEGORY_OVERRIDE = {
    "j_banner": _CATEGORY_CHIPS,
    "j_ice_cream": _CATEGORY_CHIPS,
    "j_jolly": _CATEGORY_MULT,
    "j_group_joker": _CATEGORY_MULT,
    "j_sly": _CATEGORY_CHIPS,
    "j_wily": _CATEGORY_CHIPS,
    "j_clever": _CATEGORY_CHIPS,
    "j_devious": _CATEGORY_CHIPS,
    "j_crafty": _CATEGORY_CHIPS,
    "j_green_joker": _CATEGORY_MULT,
    "j_supernova": _CATEGORY_MULT,
    "j_runner": _CATEGORY_CHIPS,
    "j_square": _CATEGORY_CHIPS,
    "j_acrobat": _CATEGORY_XMULT,
    "j_cavendish": _CATEGORY_XMULT,
    "j_duo": _CATEGORY_XMULT,
    "j_trio": _CATEGORY_XMULT,
    "j_family": _CATEGORY_XMULT,
    "j_order": _CATEGORY_XMULT,
    "j_tribe": _CATEGORY_XMULT,
    "j_hanging_chad": _CATEGORY_NEUTRAL,
    "j_mime": _CATEGORY_NEUTRAL,
    "j_sock_and_buskin": _CATEGORY_NEUTRAL,
}

_KNOWN_STATIC_DEFAULTS: dict[str, dict[str, float]] = {
    "j_banner": {"chips_per_discard": 30.0},
    "j_ice_cream": {"chips": 100.0},
    "j_jolly": {"mult": 8.0},
    "j_acrobat": {"x_mult": 3.0},
}


@dataclass(frozen=True)
class _TriggerProfile:
    condition: str
    effects: tuple[str, ...]
    primary: str


# Only Jokers whose public trigger feedback is observable on the Joker card
# itself (joker_main / before / after / repetition) are listed. Others stay
# wildcard ("unknown") so the tracker conservatively declines to prune them.
_TRIGGER_PROFILES: dict[str, _TriggerProfile] = {
    "j_banner": _TriggerProfile(
        "discards_positive", (EFFECT_CHIPS,), EFFECT_CHIPS
    ),
    "j_ice_cream": _TriggerProfile(
        "always", (EFFECT_CHIPS, EFFECT_OTHER), EFFECT_CHIPS
    ),
    "j_jolly": _TriggerProfile("pair", (EFFECT_MULT,), EFFECT_MULT),
    "j_green_joker": _TriggerProfile(
        "always", (EFFECT_MULT, EFFECT_OTHER), EFFECT_MULT
    ),
    "j_acrobat": _TriggerProfile(
        "last_hand", (EFFECT_XMULT,), EFFECT_XMULT
    ),
    "j_hanging_chad": _TriggerProfile(
        "scoring_card_exists", (EFFECT_AGAIN,), EFFECT_AGAIN
    ),
    "j_sock_and_buskin": _TriggerProfile(
        "face_card_scoring", (EFFECT_AGAIN,), EFFECT_AGAIN
    ),
    "j_abstract": _TriggerProfile("always", (EFFECT_MULT,), EFFECT_MULT),
    "j_blue_joker": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
    "j_cavendish": _TriggerProfile("always", (EFFECT_XMULT,), EFFECT_XMULT),
    "j_joker": _TriggerProfile("always", (EFFECT_MULT,), EFFECT_MULT),
    "j_sly": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
    "j_wily": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
    "j_clever": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
    "j_devious": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
    "j_crafty": _TriggerProfile("always", (EFFECT_CHIPS,), EFFECT_CHIPS),
}


@dataclass(frozen=True)
class _RememberedJoker:
    uid: int
    original_slot: int
    key: str
    name: str
    edition: str | None
    ordering_category: str
    chips_value: float
    mult_value: float
    x_mult_value: float
    public_card: dict[str, Any]
    profile: _TriggerProfile | None
    shape: str | None = None
    sellable: bool | None = None


@dataclass(frozen=True)
class _HandContext:
    hand_type: str | None = None
    hand_has_pair: bool | None = None
    hands_left_before: int | None = None
    discards_left: int | None = None
    played_count: int | None = None
    has_scoring_card: bool | None = None
    has_face_scoring: bool | None = None
    deck_remaining: int | None = None
    hand_size: int | None = None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _to_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            return int(float(text))
        except (TypeError, ValueError, OverflowError):
            return default
    return default


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _to_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _is_silence_marker(effect: Any, text: Any = None) -> bool:
    raw = _to_str(effect).lower()
    if raw in {"silent", "silence", "none", "no_trigger", "no-trigger", "-"}:
        return True
    return "silent" in raw or "no trigger" in raw


def _normalize_effect(effect: Any, text: Any = None) -> str:
    raw = _to_str(effect).lower()
    if not raw and isinstance(text, str):
        raw = text.lower()
    if "again" in raw or "retrigger" in raw or "repetition" in raw:
        return EFFECT_AGAIN
    if "xmult" in raw or "x_mult" in raw or "x mult" in raw or "×mult" in raw:
        return EFFECT_XMULT
    if "chip" in raw:
        return EFFECT_CHIPS
    if "mult" in raw:
        return EFFECT_MULT
    # Text-only public feedback fallback (e.g. localized "+1 Mult" message).
    lowered = _to_str(text).lower()
    if "again" in lowered:
        return EFFECT_AGAIN
    if "xmult" in lowered or "x_mult" in lowered or "×" in lowered:
        return EFFECT_XMULT
    if "chip" in lowered:
        return EFFECT_CHIPS
    if "mult" in lowered:
        return EFFECT_MULT
    return EFFECT_OTHER


def _edition_multiplier(edition: Any) -> float:
    text = _to_str(edition).lower()
    if text == "polychrome":
        return 1.5
    return 1.0


def _arm_snapshot_joker_arithmetic(
    card: Mapping[str, Any], snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    try:
        from balatro_fsd.bridge.balatrobot_adapter import evaluate_joker_arithmetic

        return dict(evaluate_joker_arithmetic(card, snapshot))
    except Exception:
        return {}


def _adjacent_swaps_for_target(target_order: Sequence[int]) -> list[int]:
    arr = list(range(len(target_order)))
    swaps: list[int] = []
    for pos, wanted in enumerate(target_order):
        if pos >= len(arr) or arr[pos] == wanted:
            continue
        try:
            cursor = arr.index(wanted, pos + 1)
        except ValueError:
            break
        while cursor > pos:
            arr[cursor - 1], arr[cursor] = arr[cursor], arr[cursor - 1]
            swaps.append(cursor - 1)
            cursor -= 1
    return swaps


def _emit_plan(
    *,
    joker_count: int,
    before_names: list[str],
    target_order: list[int],
    swaps: list[int],
    before_score: float,
    after_score: float,
    should_rearrange: bool,
    reason: str,
    available: bool = True,
    error: str | None = None,
    slot_beliefs: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    identity = list(range(joker_count))
    after_names = [before_names[i] for i in target_order]
    should = bool(available and should_rearrange and target_order != identity and swaps)
    return {
        "available": bool(available),
        "error": error,
        "joker_count": joker_count,
        "joker_keys": ["hidden"] * joker_count,
        "before_names": list(before_names),
        "after_names": after_names,
        "before_order": identity,
        "target_order": list(target_order),
        "swaps": list(swaps),
        "swap_count": len(swaps),
        "before_score": float(before_score),
        "after_score": float(after_score),
        "hand_type": "",
        "improved": bool(should),
        "score_improved": bool(should and after_score > before_score + 1e-9),
        "tie_break": bool(should and after_score <= before_score + 1e-9),
        "reason": reason,
        "should_rearrange": should,
        "planner": "amber_acorn_belief",
        "slot_beliefs": slot_beliefs or [],
        "proposed_action": ["ReorderJokers", list(target_order)] if should else None,
    }


class AmberAcornTracker:
    """Public-State-Only belief tracker for Amber Acorn hidden Jokers."""

    def __init__(
        self,
        *,
        max_exact_jokers: int = 8,
        min_reorder_confidence: float = 0.5,
        max_proposals_per_round: int = 1,
    ) -> None:
        self.max_exact_jokers = max(1, int(max_exact_jokers))
        self.min_reorder_confidence = max(0.0, min(1.0, float(min_reorder_confidence)))
        self.max_proposals_per_round = max(1, int(max_proposals_per_round))
        self._reset_all()

    # ------------------------------------------------------------------
    # Public state / lifecycle
    # ------------------------------------------------------------------

    def _reset_all(self) -> None:
        self._prior: tuple[_RememberedJoker, ...] = ()
        self._active = False
        self._slot_count = 0
        self._hypotheses: list[tuple[int, ...]] = []
        self._weights: list[float] = []
        self._fallback_candidates: list[dict[int, float]] = []
        self._last_status = "inactive"
        self._last_error: str | None = None
        self._trigger_source = "none"
        self._last_feedback_token: Any = None
        self._pending_pre_hand: dict[str, Any] | None = None
        self._pending_action: dict[str, Any] | None = None
        self._proposal_round_key: tuple[int, int] | None = None
        self._proposal_count_this_round = 0
        self._current_round_key: tuple[int, int] | None = None
        self._last_reorder_target: tuple[int, ...] | None = None
        self._last_snapshot_for_estimate: Mapping[str, Any] | None = None
        self._boss_key_seen: str | None = None

    @property
    def is_active(self) -> bool:
        return bool(self._active)

    @property
    def remembered_jokers(self) -> tuple[_RememberedJoker, ...]:
        return self._prior

    @property
    def remembered_public_keys(self) -> list[str]:
        return [rec.key for rec in self._prior]

    def reset(self) -> None:
        self._reset_all()

    def status(self) -> dict[str, Any]:
        return {
            "active": bool(self._active),
            "boss_key": self._boss_key_seen,
            "slot_count": int(self._slot_count),
            "prior_snapshot_count": len(self._prior),
            "remembered_joker_keys": self.remembered_public_keys,
            "hypothesis_count": len(self._hypotheses),
            "slot_probabilities": self.slot_key_probabilities(),
            "trigger_source": self._trigger_source,
            "last_status": self._last_status,
            "last_error": self._last_error,
            "reorder_proposals_this_round": int(self._proposal_count_this_round),
            "last_reorder_target": (
                list(self._last_reorder_target)
                if self._last_reorder_target is not None
                else None
            ),
        }

    def has_hidden_jokers(self, snapshot: Mapping[str, Any] | None = None) -> bool:
        if not self._active or self._slot_count <= 0 or not self._prior:
            return False
        if isinstance(snapshot, Mapping):
            jokers = snapshot.get("jokers")
            if isinstance(jokers, (list, tuple)) and len(jokers) != self._slot_count:
                return False
        return True

    # ------------------------------------------------------------------
    # Observation update
    # ------------------------------------------------------------------

    def observe(
        self,
        snapshot: Mapping[str, Any] | None,
        player_view: Mapping[str, Any] | None = None,
        *,
        hand_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Observe one public state sample (never raises)."""
        try:
            return self._observe(snapshot, player_view, hand_context)
        except Exception as exc:  # noqa: BLE001 - live loop must never crash
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._last_status = "degraded_error"
            return self.status()

    def _observe(
        self,
        snapshot_raw: Mapping[str, Any] | None,
        player_view_raw: Mapping[str, Any] | None,
        hand_context: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        snapshot = _as_mapping(snapshot_raw)
        pv = _as_mapping(player_view_raw)
        if not snapshot and not pv:
            return self.status()
        self._last_snapshot_for_estimate = snapshot

        phase = _to_str(snapshot.get("phase") or pv.get("phase"))
        round_key = self._extract_round_key(snapshot, pv)
        if round_key is not None:
            if self._current_round_key != round_key:
                self._proposal_count_this_round = 0
                self._proposal_round_key = None
            self._current_round_key = round_key

        if phase == "game_over":
            self._reset_all()
            return self.status()

        active_blind = self._extract_active_blind(snapshot, pv)
        amber_active = self._is_amber_blind(active_blind) and not bool(
            active_blind.get("disabled")
        )
        upcoming_boss_key = self._extract_upcoming_boss_key(snapshot, pv)
        amber_upcoming = upcoming_boss_key == AMBER_ACORN_BOSS_KEY

        if not amber_active and not amber_upcoming:
            if self._active or self._prior:
                self._reset_all()
            self._last_status = "inactive"
            return self.status()

        if amber_upcoming and not amber_active:
            records = self._build_prior_records(snapshot, pv)
            if records:
                self._prior = tuple(records)
                self._active = False
                self._slot_count = 0
                self._hypotheses = []
                self._weights = []
                self._fallback_candidates = []
                self._last_feedback_token = None
                self._boss_key_seen = AMBER_ACORN_BOSS_KEY
                self._last_status = "prior_snapshot_ready"
            else:
                self._last_status = "prior_snapshot_unavailable"
            # Remember public pre-hand context only for upcoming boss if public.
            self._remember_pre_hand(snapshot, pv)
            return self.status()

        # Amber Acorn boss blind is active.
        self._boss_key_seen = AMBER_ACORN_BOSS_KEY
        hidden_count = self._hidden_slot_count(snapshot, pv)
        if not self._prior:
            self._active = True
            self._slot_count = hidden_count
            self._last_status = "degraded_no_prior_snapshot"
            return self.status()
        if hidden_count <= 0 or hidden_count != len(self._prior):
            self._active = True
            if not self._active or self._slot_count != hidden_count:
                self._slot_count = hidden_count
            self._last_status = "degraded_count_mismatch"
            self._hypotheses = []
            self._fallback_candidates = []
            return self.status()

        if not self._active or self._slot_count != hidden_count:
            self._initialize_beliefs(hidden_count)
            self._active = True
            self._last_status = "active_initialized"

        # 1) Exporter trigger feedback (preferred).
        trigger_events, trigger_sig, has_trigger_field = self._extract_triggers(
            pv, hidden_count
        )
        context = self._build_hand_context(snapshot, pv, hand_context)
        updated_feedback = False
        if has_trigger_field and trigger_events is not None:
            token = self._trigger_token(snapshot, pv, trigger_sig)
            evidence = self._has_hand_evidence(
                snapshot, pv, trigger_sig, hand_context
            )
            if token != self._last_feedback_token and evidence:
                self._apply_trigger_observation(trigger_events, context)
                self._last_feedback_token = token
                self._trigger_source = "exporter"
                updated_feedback = True
            self._pending_action = None

        # 2) Balatrobot-only / missing-trigger fallback: public score delta.
        if not updated_feedback and not has_trigger_field:
            score_status = self._try_score_delta_update(snapshot, pv, context)
            if score_status is not None:
                self._last_status = score_status
                self._trigger_source = "score_delta"
            elif not self._pending_action:
                self._last_status = "degraded_no_triggers_insufficient_info"

        # Capture the current public pre-hand context for the next hand.
        self._remember_pre_hand(snapshot, pv)
        self._last_snapshot_for_estimate = snapshot
        return self.status()

    # ------------------------------------------------------------------
    # Input extraction (strictly public)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_round_key(
        snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> tuple[int, int] | None:
        game = _as_mapping(pv.get("game"))
        ante = _to_int(snapshot.get("ante"), _to_int(game.get("ante")))
        round_num = _to_int(snapshot.get("round"), _to_int(game.get("round")))
        if ante is None or round_num is None:
            return None
        return (ante, round_num)

    @staticmethod
    def _extract_active_blind(
        snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> dict[str, Any]:
        blind = _as_mapping(snapshot.get("blind"))
        if blind:
            return {
                "key": _to_str(blind.get("key")),
                "name": _to_str(blind.get("name")),
                "disabled": bool(blind.get("disabled")),
            }
        pv_blind = _as_mapping(pv.get("blind"))
        if pv_blind:
            return {
                "key": _to_str(pv_blind.get("key")),
                "name": _to_str(pv_blind.get("name")),
                "disabled": bool(pv_blind.get("disabled")),
            }
        return {}

    @staticmethod
    def _is_amber_blind(blind: Mapping[str, Any]) -> bool:
        return (
            blind.get("key") == AMBER_ACORN_BOSS_KEY
            or blind.get("name") == AMBER_ACORN_BOSS_NAME
        )

    @staticmethod
    def _extract_upcoming_boss_key(
        snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> str:
        key = _to_str(snapshot.get("upcoming_boss_key"))
        if key:
            return key
        blinds = _as_mapping(pv.get("blinds"))
        boss = _as_mapping(blinds.get("Boss"))
        return _to_str(boss.get("key"))

    @staticmethod
    def _hidden_slot_count(
        snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> int:
        # While Amber Acorn is active we only need the slot count; never inspect
        # hidden Joker identity/ability fields here.
        jokers = snapshot.get("jokers")
        if isinstance(jokers, (list, tuple)):
            return len(jokers)
        pv_jokers = pv.get("jokers")
        if isinstance(pv_jokers, (list, tuple)):
            return len(pv_jokers)
        return 0

    @staticmethod
    def _extract_triggers(
        pv: Mapping[str, Any], slot_count: int
    ) -> tuple[dict[int, set[str]] | None, tuple[Any, ...] | None, bool]:
        if not isinstance(pv, Mapping) or "last_hand_joker_triggers" not in pv:
            return None, None, False
        raw = pv.get("last_hand_joker_triggers")
        events: dict[int, set[str]] = {i: set() for i in range(slot_count)}
        signature: list[tuple[int, str]] = []
        if isinstance(raw, (list, tuple)):
            for item in raw:
                if not isinstance(item, Mapping):
                    continue
                slot = _to_int(item.get("slot"))
                if slot is None or slot < 0 or slot >= slot_count:
                    continue
                if _is_silence_marker(item.get("effect"), item.get("text")):
                    continue
                effect = _normalize_effect(item.get("effect"), item.get("text"))
                events[slot].add(effect)
                signature.append((slot, effect))
        return events, tuple(sorted(signature)), True

    @staticmethod
    def _trigger_token(
        snapshot: Mapping[str, Any],
        pv: Mapping[str, Any],
        trigger_sig: tuple[Any, ...] | None,
    ) -> Any:
        cr = _as_mapping(pv.get("current_round"))
        last_play = _as_mapping(pv.get("last_play"))
        last_score = _as_mapping(pv.get("last_score"))
        game = _as_mapping(pv.get("game"))
        played = last_play.get("played")
        played_tokens = tuple(played) if isinstance(played, (list, tuple)) else ()
        return (
            _to_int(snapshot.get("ante"), _to_int(game.get("ante"), 0)),
            _to_int(snapshot.get("round"), _to_int(game.get("round"), 0)),
            _to_int(cr.get("hands_played")),
            _to_int(snapshot.get("hands_left"), _to_int(cr.get("hands_left"))),
            _to_str(last_play.get("hand")),
            played_tokens,
            _to_float(last_score.get("total"), 0.0),
            trigger_sig,
        )

    @staticmethod
    def _has_hand_evidence(
        snapshot: Mapping[str, Any],
        pv: Mapping[str, Any],
        trigger_sig: tuple[Any, ...] | None,
        hand_context: Mapping[str, Any] | None,
    ) -> bool:
        if trigger_sig:
            return True
        cr = _as_mapping(pv.get("current_round"))
        if (_to_int(cr.get("hands_played"), 0) or 0) > 0:
            return True
        if (_to_int(snapshot.get("round_hands_played"), 0) or 0) > 0:
            return True
        if isinstance(hand_context, Mapping) and hand_context:
            return True
        return False

    def _build_prior_records(
        self, snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> list[_RememberedJoker]:
        snap_jokers = _as_list(snapshot.get("jokers"))
        pv_jokers = _as_list(pv.get("jokers"))
        if pv_jokers:
            if len(snap_jokers) and len(snap_jokers) != len(pv_jokers):
                return []
            count = len(pv_jokers)
        elif snap_jokers:
            count = len(snap_jokers)
        else:
            return []

        records: list[_RememberedJoker] = []
        for idx in range(count):
            snap_j = (
                _as_mapping(snap_jokers[idx]) if idx < len(snap_jokers) else {}
            )
            pv_j = _as_mapping(pv_jokers[idx]) if idx < len(pv_jokers) else {}
            if pv_j:
                if pv_j.get("face_down") is True or pv_j.get("key") is None:
                    return []
                pv_key = _to_str(pv_j.get("key"))
                if pv_key in ("", "hidden"):
                    return []
            if snap_j:
                if snap_j.get("face_down") is True:
                    return []
                snap_key = _to_str(snap_j.get("key"))
                if snap_key in ("", "hidden"):
                    return []
                if _to_str(snap_j.get("name")) == "Hidden Joker":
                    return []
            key = _to_str(snap_j.get("key")) or _to_str(pv_j.get("key"))
            if not key or key == "hidden":
                return []
            public_card: dict[str, Any] = {
                "key": key,
                "name": _to_str(snap_j.get("name"))
                or _to_str(pv_j.get("name"))
                or key,
                "edition": snap_j.get("edition")
                if isinstance(snap_j.get("edition"), str)
                else pv_j.get("edition"),
            }
            for field in (
                "chips_val",
                "mult_val",
                "x_mult_val",
                "is_scaling",
                "scaling_counter",
                "eternal",
                "perishable",
                "perish_tally",
                "rental",
                "debuff",
            ):
                if field in snap_j:
                    public_card[field] = snap_j.get(field)
            eval_res = _arm_snapshot_joker_arithmetic(public_card, snapshot)
            eval_category = _to_str(eval_res.get("category")) or _CATEGORY_NEUTRAL
            ordering = _ORDERING_CATEGORY_OVERRIDE.get(
                key,
                eval_category
                if eval_category in _CATEGORY_RANK
                else _CATEGORY_NEUTRAL,
            )
            if key == "j_acrobat":
                ordering = _CATEGORY_XMULT
            raw_chips = _to_float(public_card.get("chips_val"), 0.0)
            raw_mult = _to_float(public_card.get("mult_val"), 0.0)
            raw_x = max(1.0, _to_float(public_card.get("x_mult_val"), 1.0))
            scaling = max(0.0, _to_float(public_card.get("scaling_counter"), 0.0))
            chips_value = max(0.0, _to_float(eval_res.get("chips"), 0.0))
            mult_value = max(0.0, _to_float(eval_res.get("mult"), 0.0))
            x_mult_value = max(1.0, _to_float(eval_res.get("x_mult"), 1.0))
            defaults = _KNOWN_STATIC_DEFAULTS.get(key, {})
            if key == "j_banner":
                discards_left = max(0, _to_int(snapshot.get("discards_left"), 0) or 0)
                per = defaults.get("chips_per_discard", 30.0)
                chips_value = per * float(discards_left) if discards_left else 0.0
            elif key == "j_ice_cream":
                if chips_value <= 0.0:
                    chips_value = max(raw_chips, defaults.get("chips", 100.0))
            elif key == "j_jolly":
                if mult_value <= 0.0:
                    mult_value = max(raw_mult, defaults.get("mult", 8.0))
            elif key == "j_green_joker":
                # Green Joker's live mult counter is public at entry; keep it
                # conservative (do not invent a positive value when absent).
                mult_value = max(raw_mult, scaling if raw_mult <= 0.0 else raw_mult)
                if mult_value <= 0.0:
                    mult_value = 0.0
            elif key == "j_acrobat":
                base_x = max(raw_x, defaults.get("x_mult", 3.0))
                x_mult_value = base_x * _edition_multiplier(public_card.get("edition"))
            records.append(
                _RememberedJoker(
                    uid=idx,
                    original_slot=idx,
                    key=key,
                    name=str(public_card.get("name") or key),
                    edition=(
                        str(public_card.get("edition"))
                        if isinstance(public_card.get("edition"), str)
                        else None
                    ),
                    ordering_category=ordering,
                    chips_value=chips_value,
                    mult_value=mult_value,
                    x_mult_value=x_mult_value,
                    public_card=public_card,
                    profile=_TRIGGER_PROFILES.get(key),
                    shape=(
                        pv_j.get("shape")
                        if isinstance(pv_j.get("shape"), str)
                        else None
                    ),
                    sellable=(
                        bool(pv_j.get("sellable"))
                        if isinstance(pv_j.get("sellable"), bool)
                        else None
                    ),
                )
            )
        return records

    # ------------------------------------------------------------------
    # Belief initialization / updates
    # ------------------------------------------------------------------

    def _initialize_beliefs(self, n: int) -> None:
        self._slot_count = n
        self._hypotheses = []
        self._weights = []
        self._fallback_candidates = []
        if n <= self.max_exact_jokers:
            perms = [tuple(p) for p in itertools.permutations(range(n))]
            self._hypotheses = perms
            if perms:
                w = 1.0 / float(len(perms))
                self._weights = [w] * len(perms)
        else:
            w = 1.0 / float(max(1, n))
            self._fallback_candidates = [
                {idx: w for idx in range(n)} for _ in range(n)
            ]

    def _remember_pre_hand(
        self, snapshot: Mapping[str, Any], pv: Mapping[str, Any]
    ) -> None:
        phase = _to_str(snapshot.get("phase") or pv.get("phase"))
        if phase != "selecting_hand":
            return
        cr = _as_mapping(pv.get("current_round"))
        hand_raw = _as_list(snapshot.get("hand"))
        hand_cards: list[dict[str, Any]] = []
        for card in hand_raw:
            card_map = _as_mapping(card)
            if not card_map:
                continue
            hand_cards.append(
                {
                    "rank": card_map.get("rank"),
                    "suit": card_map.get("suit"),
                    "enhancement": card_map.get("enhancement"),
                }
            )
        self._pending_pre_hand = {
            "hands_left": _to_int(
                snapshot.get("hands_left"), _to_int(cr.get("hands_left"))
            ),
            "discards_left": _to_int(
                snapshot.get("discards_left"), _to_int(cr.get("discards_left"))
            ),
            "hand_size": _to_int(snapshot.get("hand_size")),
            "deck_remaining": _to_int(snapshot.get("deck_remaining")),
            "hand_cards": hand_cards,
        }

    def note_action(self, action: Any, snapshot: Mapping[str, Any] | None) -> None:
        """Remember the public pre-action state for balatrobot-only inference."""
        try:
            if not self._active or not isinstance(snapshot, Mapping):
                return
            if not isinstance(action, (list, tuple)) or not action:
                return
            if str(action[0]) != "PlayHand":
                self._pending_action = None
                return
            indices: list[int] = []
            if len(action) > 1 and isinstance(action[1], (list, tuple)):
                indices = [
                    int(i)
                    for i in action[1]
                    if isinstance(i, (int, float)) and not isinstance(i, bool)
                ]
            hand = _as_list(snapshot.get("hand"))
            selected: list[dict[str, Any]] = []
            for idx in indices:
                if 0 <= idx < len(hand):
                    card = _as_mapping(hand[idx])
                    selected.append(
                        {
                            "rank": card.get("rank"),
                            "suit": card.get("suit"),
                            "enhancement": card.get("enhancement"),
                        }
                    )
            self._pending_action = {
                "action": list(action),
                "indices": indices,
                "pre_chips": _to_float(snapshot.get("chips"), 0.0),
                "pre_hands_left": _to_int(snapshot.get("hands_left")),
                "pre_discards_left": _to_int(snapshot.get("discards_left")),
                "pre_snapshot": snapshot,
                "selected_cards": selected,
            }
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"

    def _build_hand_context(
        self,
        snapshot: Mapping[str, Any],
        pv: Mapping[str, Any],
        hand_context: Mapping[str, Any] | None,
    ) -> _HandContext:
        explicit = _as_mapping(hand_context)
        pre = _as_mapping(self._pending_pre_hand)
        last_play = _as_mapping(pv.get("last_play"))
        last_score = _as_mapping(pv.get("last_score"))
        cr = _as_mapping(pv.get("current_round"))
        phase = _to_str(snapshot.get("phase") or pv.get("phase"))

        hand_type = (
            _to_str(explicit.get("hand_type"))
            or _to_str(last_play.get("hand"))
            or _to_str(last_score.get("hand_type"))
            or None
        )
        if hand_type is None:
            # Allow explicit snake-case alias.
            hand_type = _to_str(explicit.get("last_hand_played")) or None

        hands_left = explicit.get("hands_left")
        if hands_left is None:
            hands_left = pre.get("hands_left")
        if hands_left is None:
            current_hands_left = _to_int(
                snapshot.get("hands_left"), _to_int(cr.get("hands_left"))
            )
            if (
                current_hands_left is not None
                and phase == "selecting_hand"
                and (
                    bool(last_play)
                    or (_to_int(cr.get("hands_played"), 0) or 0) > 0
                )
            ):
                hands_left = current_hands_left + 1
        hands_left_int = _to_int(hands_left)

        discards_left = explicit.get("discards_left")
        if discards_left is None:
            discards_left = pre.get("discards_left")
        if discards_left is None:
            discards_left = snapshot.get(
                "discards_left", _to_int(cr.get("discards_left"))
            )
        discards_left_int = _to_int(discards_left)

        played_count = explicit.get("played_count")
        if played_count is None:
            played_raw = last_play.get("played")
            if isinstance(played_raw, (list, tuple)):
                played_count = len(played_raw)
            elif self._pending_action is not None:
                played_count = len(self._pending_action.get("indices") or [])
        played_count_int = _to_int(played_count)

        has_scoring = explicit.get("has_scoring_card")
        if has_scoring is None:
            scoring_raw = last_play.get("scoring")
            if isinstance(scoring_raw, (list, tuple)):
                has_scoring = len(scoring_raw) > 0
            elif played_count_int is not None and played_count_int > 0:
                has_scoring = True
            elif hand_type is not None:
                has_scoring = True
        has_scoring_bool = (
            bool(has_scoring) if isinstance(has_scoring, bool) else None
        )

        hand_has_pair = explicit.get("hand_has_pair", explicit.get("pair"))
        if hand_has_pair is None:
            if hand_type is not None:
                hand_has_pair = hand_type in _PAIR_HAND_TYPES
        if hand_has_pair is None:
            ranks = explicit.get("played_ranks")
            if not isinstance(ranks, (list, tuple)):
                selected = (
                    self._pending_action.get("selected_cards")
                    if self._pending_action is not None
                    else None
                )
                if isinstance(selected, list) and selected:
                    ranks = [
                        card.get("rank")
                        for card in selected
                        if isinstance(card, Mapping)
                    ]
            if isinstance(ranks, (list, tuple)) and ranks:
                counts = Counter(str(r) for r in ranks if r is not None)
                if counts:
                    hand_has_pair = any(c >= 2 for c in counts.values())
        hand_has_pair_bool = (
            bool(hand_has_pair) if isinstance(hand_has_pair, bool) else None
        )

        has_face = explicit.get("has_face_scoring")
        if has_face is None and hand_type is None:
            has_face = None
        has_face_bool = bool(has_face) if isinstance(has_face, bool) else None

        deck_remaining = _to_int(
            explicit.get("deck_remaining"),
            _to_int(pre.get("deck_remaining"), _to_int(snapshot.get("deck_remaining"))),
        )
        hand_size = _to_int(
            explicit.get("hand_size"),
            _to_int(pre.get("hand_size"), _to_int(snapshot.get("hand_size"))),
        )
        return _HandContext(
            hand_type=hand_type,
            hand_has_pair=hand_has_pair_bool,
            hands_left_before=hands_left_int,
            discards_left=discards_left_int,
            played_count=played_count_int,
            has_scoring_card=has_scoring_bool,
            has_face_scoring=has_face_bool,
            deck_remaining=deck_remaining,
            hand_size=hand_size,
        )

    def _predict_profile(
        self, record: _RememberedJoker, ctx: _HandContext
    ) -> tuple[bool | None, frozenset[str] | None, str | None]:
        profile = record.profile
        if profile is None:
            return None, None, None
        effects = frozenset(profile.effects)
        condition = profile.condition
        if condition == "always":
            return True, effects, profile.primary
        if condition == "discards_positive":
            if ctx.discards_left is None:
                return None, None, None
            return ctx.discards_left > 0, effects, profile.primary
        if condition == "last_hand":
            if ctx.hands_left_before is None:
                return None, None, None
            return ctx.hands_left_before <= 1, effects, profile.primary
        if condition == "pair":
            if ctx.hand_has_pair is None:
                return None, None, None
            return ctx.hand_has_pair, effects, profile.primary
        if condition == "scoring_card_exists":
            if ctx.has_scoring_card is None:
                return None, None, None
            return ctx.has_scoring_card, effects, profile.primary
        if condition == "face_card_scoring":
            if ctx.has_face_scoring is None:
                return None, None, None
            return ctx.has_face_scoring, effects, profile.primary
        return None, None, None

    def _compatible(
        self,
        record: _RememberedJoker,
        observed_effects: set[str],
        ctx: _HandContext,
    ) -> bool:
        triggers, allowed, primary = self._predict_profile(record, ctx)
        if triggers is None or allowed is None:
            return True
        if not triggers:
            return len(observed_effects) == 0
        if not observed_effects:
            return False
        if primary is None or primary == EFFECT_OTHER:
            return True
        if primary in observed_effects:
            return True
        if primary not in allowed:
            return False
        # Extra public feedback categories (e.g. an edition or another effect)
        # do not by themselves contradict the identity's primary trigger.
        if any(effect in allowed for effect in observed_effects):
            return True
        return False

    def _apply_trigger_observation(
        self, events_by_slot: dict[int, set[str]], ctx: _HandContext
    ) -> None:
        if not self._prior or self._slot_count <= 0:
            self._last_status = "degraded_no_prior_snapshot"
            return
        if self._hypotheses:
            kept: list[tuple[int, ...]] = []
            for hyp in self._hypotheses:
                ok = True
                for slot, rec_idx in enumerate(hyp):
                    if not self._compatible(
                        self._prior[rec_idx],
                        events_by_slot.get(slot, set()),
                        ctx,
                    ):
                        ok = False
                        break
                if ok:
                    kept.append(hyp)
            if kept:
                self._hypotheses = kept
                weight = 1.0 / float(len(kept))
                self._weights = [weight] * len(kept)
                self._last_status = "updated_from_triggers"
            else:
                # Never drop to an empty belief set: conservative no-update.
                self._last_status = "inconsistent_conservative_no_update"
            return
        if self._fallback_candidates:
            new_candidates: list[dict[int, float]] = []
            for slot in range(self._slot_count):
                current = self._fallback_candidates[slot]
                filtered = {
                    rec_idx: weight
                    for rec_idx, weight in current.items()
                    if self._compatible(
                        self._prior[rec_idx],
                        events_by_slot.get(slot, set()),
                        ctx,
                    )
                }
                if not filtered:
                    filtered = dict(current)
                total = sum(filtered.values()) or 1.0
                new_candidates.append(
                    {idx: w / total for idx, w in filtered.items()}
                )
            self._fallback_candidates = new_candidates
            self._last_status = "updated_from_triggers"

    # ------------------------------------------------------------------
    # Public score-delta fallback (balatrobot-only mode)
    # ------------------------------------------------------------------

    def _try_score_delta_update(
        self,
        snapshot: Mapping[str, Any],
        pv: Mapping[str, Any],
        ctx: _HandContext,
    ) -> str | None:
        pending = self._pending_action
        if not isinstance(pending, Mapping):
            return None
        self._pending_action = None
        pre_snapshot = _as_mapping(pending.get("pre_snapshot"))
        if not pre_snapshot:
            return "degraded_score_delta_no_base"
        observed_total = 0.0
        last_score = _as_mapping(pv.get("last_score"))
        if last_score:
            total = _to_float(last_score.get("total"), 0.0)
            if total > 0.0:
                observed_total = total
        if observed_total <= 0.0:
            observed_total = (
                _to_float(snapshot.get("chips"), 0.0)
                - _to_float(pending.get("pre_chips"), 0.0)
            )
        if observed_total <= 0.0:
            return "degraded_no_triggers_insufficient_info"
        indices = [
            int(i)
            for i in (pending.get("indices") or [])
            if isinstance(i, int)
        ]
        if not indices:
            return "degraded_no_triggers_insufficient_info"
        base = self._base_hand_stats_for_indices(pre_snapshot, indices)
        if base is None:
            return "degraded_no_triggers_insufficient_info"
        base_chips, base_mult, hand_type, scoring_count = base
        if base_chips <= 0.0 or base_mult <= 0.0:
            return "degraded_no_triggers_insufficient_info"
        selected_ranks = [
            card.get("rank")
            for card in (pending.get("selected_cards") or [])
            if isinstance(card, Mapping)
        ]
        local_ctx = _HandContext(
            hand_type=hand_type,
            hand_has_pair=(
                hand_type in _PAIR_HAND_TYPES
                if hand_type
                else _ranks_have_pair(selected_ranks)
            ),
            hands_left_before=_to_int(
                pending.get("pre_hands_left"), ctx.hands_left_before
            ),
            discards_left=_to_int(
                pending.get("pre_discards_left"), ctx.discards_left
            ),
            played_count=len(indices),
            has_scoring_card=True,
            deck_remaining=ctx.deck_remaining,
            hand_size=ctx.hand_size,
        )
        return self._apply_score_delta_filter(
            observed_total,
            base_chips,
            base_mult,
            pre_snapshot,
            local_ctx,
            scoring_count,
        )

    @staticmethod
    def _base_hand_stats_for_indices(
        snapshot: Mapping[str, Any],
        indices: Sequence[int],
        *,
        player_view: Mapping[str, Any] | str | None = None,
    ) -> tuple[float, float, str, int] | None:
        if player_view is not None:
            try:
                from balatro_fsd import _native
            except Exception:
                _native = None
            score_fn = (
                getattr(_native, "score_hand_subset_from_player_view_json", None)
                if _native is not None
                else None
            )
            if callable(score_fn):
                try:
                    pv_json = (
                        player_view
                        if isinstance(player_view, str)
                        else json.dumps(player_view)
                    )
                    res = json.loads(
                        score_fn(
                            pv_json,
                            [int(i) for i in indices],
                            strip_jokers=True,
                        )
                    )
                    score = _to_float(res.get("score"), 0.0)
                    chips = _to_float(res.get("chips"), 0.0)
                    mult = _to_float(res.get("mult"), 0.0)
                    if score > 0.0 and chips > 0.0 and mult > 0.0:
                        return (
                            chips,
                            mult,
                            _to_str(res.get("hand_type")) or "High Card",
                            int(res.get("scoring_count") or 0),
                        )
                except Exception as exc:
                    _LOGGER.warning(
                        "AmberAcornTracker: Rust _native base_hand_stats_for_indices failed (%s: %s); falling back to Python",
                        type(exc).__name__,
                        exc,
                    )
            elif _native is not None:
                _LOGGER.warning(
                    "AmberAcornTracker: Rust _native missing score_hand_subset_from_player_view_json; falling back to Python"
                )
        try:
            from balatro_fsd.strategy.combat_physics import evaluate_hand_subset

            base_snap = dict(snapshot)
            base_snap["jokers"] = []
            score, hand_type, scoring_count, chips, mult = evaluate_hand_subset(
                base_snap, list(indices)
            )
            if score > 0.0 and chips > 0.0 and mult > 0.0:
                return float(chips), float(mult), str(hand_type), int(scoring_count)
        except Exception:
            pass
        return None

    def _apply_score_delta_filter(
        self,
        observed_total: float,
        base_chips: float,
        base_mult: float,
        snapshot: Mapping[str, Any],
        ctx: _HandContext,
        scoring_count: int,
    ) -> str:
        if not self._prior:
            return "degraded_score_delta_insufficient_info"
        if not self._hypotheses:
            return "degraded_score_delta_insufficient_info"
        max_eval = 2000
        if len(self._hypotheses) > max_eval:
            return "degraded_score_delta_insufficient_info"
        tolerance = max(1.0, abs(observed_total) * 0.05)
        kept: list[tuple[int, ...]] = []
        for hyp in self._hypotheses:
            min_score, max_score = self._score_range_for_hypothesis(
                hyp, base_chips, base_mult, snapshot, ctx, scoring_count
            )
            if min_score - tolerance <= observed_total <= max_score + tolerance:
                kept.append(hyp)
        if not kept:
            return "score_delta_conservative_no_update"
        if len(kept) == len(self._hypotheses):
            self._last_status = "score_delta_consistent_no_change"
            return self._last_status
        self._hypotheses = kept
        weight = 1.0 / float(len(kept))
        self._weights = [weight] * len(kept)
        self._last_status = "updated_from_score_delta"
        return self._last_status

    def _score_range_for_hypothesis(
        self,
        hyp: tuple[int, ...],
        base_chips: float,
        base_mult: float,
        snapshot: Mapping[str, Any],
        ctx: _HandContext,
        scoring_count: int,
    ) -> tuple[float, float]:
        min_chips, min_mult = base_chips, base_mult
        max_chips, max_mult = base_chips, base_mult
        unmodeled_retrigger = False
        for rec_idx in hyp:
            rec = self._prior[rec_idx]
            triggers, _allowed, _primary = self._predict_profile(rec, ctx)
            if rec.profile is not None and EFFECT_AGAIN in rec.profile.effects:
                if triggers is not False:
                    unmodeled_retrigger = True
                continue
            if triggers is False:
                continue
            contrib = self._record_contribution(rec, snapshot, ctx, active=True)
            if triggers is True:
                min_chips, min_mult = _apply_contribution(
                    min_chips, min_mult, contrib
                )
                max_chips, max_mult = _apply_contribution(
                    max_chips, max_mult, contrib
                )
            else:
                max_chips, max_mult = _apply_contribution(
                    max_chips, max_mult, contrib
                )
        min_total = math.floor(min_chips * min_mult)
        max_total = math.floor(max_chips * max_mult)
        if unmodeled_retrigger and scoring_count > 0:
            max_total = math.inf
        return min_total, max_total

    # ------------------------------------------------------------------
    # Posterior / proposal
    # ------------------------------------------------------------------

    def _marginals(self) -> list[dict[int, float]]:
        n = self._slot_count
        out: list[dict[int, float]] = [{} for _ in range(n)]
        if self._hypotheses and len(self._hypotheses) == len(self._weights):
            total = sum(self._weights) or 1.0
            for hyp, weight in zip(self._hypotheses, self._weights, strict=False):
                w = weight / total
                for slot, rec_idx in enumerate(hyp):
                    if slot >= n:
                        break
                    out[slot][rec_idx] = out[slot].get(rec_idx, 0.0) + w
            return out
        if self._fallback_candidates:
            for slot in range(min(n, len(self._fallback_candidates))):
                cand = self._fallback_candidates[slot]
                total = sum(cand.values()) or 1.0
                out[slot] = {idx: w / total for idx, w in cand.items()}
        return out

    def slot_key_probabilities(self) -> list[dict[str, float]]:
        marginals = self._marginals()
        out: list[dict[str, float]] = []
        for slot_map in marginals:
            by_key: dict[str, float] = {}
            for rec_idx, prob in slot_map.items():
                if 0 <= rec_idx < len(self._prior):
                    key = self._prior[rec_idx].key
                    by_key[key] = by_key.get(key, 0.0) + prob
            out.append(by_key)
        return out

    def _top_record(self, slot: int) -> tuple[_RememberedJoker | None, float]:
        marginals = self._marginals()
        if slot < 0 or slot >= len(marginals) or not marginals[slot]:
            return None, 0.0
        rec_idx, prob = max(
            marginals[slot].items(), key=lambda item: (item[1], -item[0])
        )
        if 0 <= rec_idx < len(self._prior):
            return self._prior[rec_idx], float(prob)
        return None, 0.0

    def _slot_category_probabilities(self) -> list[dict[str, float]]:
        marginals = self._marginals()
        out: list[dict[str, float]] = []
        for slot_map in marginals:
            by_cat = {
                _CATEGORY_CHIPS: 0.0,
                _CATEGORY_MULT: 0.0,
                _CATEGORY_NEUTRAL: 0.0,
                _CATEGORY_XMULT: 0.0,
            }
            for rec_idx, prob in slot_map.items():
                if 0 <= rec_idx < len(self._prior):
                    cat = self._prior[rec_idx].ordering_category
                    by_cat[cat] = by_cat.get(cat, 0.0) + prob
            out.append(by_cat)
        return out

    def propose_reorder(
        self, snapshot: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return a public-only Joker reorder plan (never raises)."""
        try:
            return self._propose_reorder(snapshot)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return _emit_plan(
                joker_count=self._slot_count,
                before_names=[f"Hidden#{i}" for i in range(self._slot_count)],
                target_order=list(range(self._slot_count)),
                swaps=[],
                before_score=0.0,
                after_score=0.0,
                should_rearrange=False,
                reason="tracker_error",
                available=False,
                error=self._last_error,
            )

    def _propose_reorder(
        self, snapshot: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        n = self._slot_count
        identity = list(range(n))
        before_names = [self._display_name_for_slot(i) for i in range(n)]
        if not self._active or n < 2 or not self._prior or not self._hypotheses:
            if not self._active and not self._prior:
                return _emit_plan(
                    joker_count=0,
                    before_names=[],
                    target_order=[],
                    swaps=[],
                    before_score=0.0,
                    after_score=0.0,
                    should_rearrange=False,
                    reason="inactive",
                    available=False,
                )
            return _emit_plan(
                joker_count=n,
                before_names=before_names,
                target_order=identity,
                swaps=[],
                before_score=0.0,
                after_score=0.0,
                should_rearrange=False,
                reason="insufficient_confidence",
            )

        cat_probs = self._slot_category_probabilities()
        best_cat: list[str] = []
        best_conf: list[float] = []
        for slot in range(n):
            probs = cat_probs[slot]
            cat, conf = max(
                probs.items(),
                key=lambda item: (item[1], _CATEGORY_RANK.get(item[0], 0)),
            )
            best_cat.append(cat)
            best_conf.append(float(conf))

        all_confident = all(
            conf >= self.min_reorder_confidence for conf in best_conf
        )
        target_order = list(identity)
        if all_confident:
            target_order = sorted(
                identity,
                key=lambda i: (_CATEGORY_RANK.get(best_cat[i], 2), i),
            )
        else:
            xmult_slots = [
                i
                for i in range(n)
                if best_cat[i] == _CATEGORY_XMULT
                and best_conf[i] >= self.min_reorder_confidence
            ]
            mult_slots = [
                i
                for i in range(n)
                if best_cat[i] == _CATEGORY_MULT
                and best_conf[i] >= self.min_reorder_confidence
            ]
            if xmult_slots and mult_slots and any(
                x < m for x in xmult_slots for m in mult_slots
            ):
                move = set(xmult_slots)
                target_order = [i for i in identity if i not in move] + sorted(
                    move
                )

        if target_order == identity:
            score = self._order_score(snapshot, identity)[0]
            return _emit_plan(
                joker_count=n,
                before_names=before_names,
                target_order=identity,
                swaps=[],
                before_score=score,
                after_score=score,
                should_rearrange=False,
                reason=(
                    "noop_optimal"
                    if all_confident
                    else "insufficient_confidence"
                ),
                slot_beliefs=self.slot_key_probabilities(),
            )

        round_key = self._current_round_key or (0, 0)
        if (
            self._proposal_round_key == round_key
            and self._proposal_count_this_round >= self.max_proposals_per_round
        ):
            score = self._order_score(snapshot, identity)[0]
            return _emit_plan(
                joker_count=n,
                before_names=before_names,
                target_order=identity,
                swaps=[],
                before_score=score,
                after_score=score,
                should_rearrange=False,
                reason="rate_limited",
                slot_beliefs=self.slot_key_probabilities(),
            )

        swaps = _adjacent_swaps_for_target(target_order)
        if not swaps:
            score = self._order_score(snapshot, identity)[0]
            return _emit_plan(
                joker_count=n,
                before_names=before_names,
                target_order=identity,
                swaps=[],
                before_score=score,
                after_score=score,
                should_rearrange=False,
                reason="noop_optimal",
                slot_beliefs=self.slot_key_probabilities(),
            )
        before_score, after_score = self._order_pair_scores(
            snapshot, identity, target_order
        )
        self._proposal_round_key = round_key
        self._proposal_count_this_round += 1
        self._last_status = "reorder_proposed"
        return _emit_plan(
            joker_count=n,
            before_names=before_names,
            target_order=target_order,
            swaps=swaps,
            before_score=before_score,
            after_score=after_score,
            should_rearrange=True,
            reason="reordered",
            slot_beliefs=self.slot_key_probabilities(),
        )

    def _display_name_for_slot(self, slot: int) -> str:
        marginals = self._marginals()
        if slot < 0 or slot >= len(marginals) or not marginals[slot]:
            return f"Hidden#{slot}"
        top = sorted(
            marginals[slot].items(),
            key=lambda item: (-item[1], item[0]),
        )
        if len(top) >= 2 and abs(top[0][1] - top[1][1]) <= 1e-9:
            return f"Hidden#{slot}"
        rec, prob = self._top_record(slot)
        if rec is not None and prob >= self.min_reorder_confidence:
            return rec.name
        return f"Hidden#{slot}"

    def apply_reorder(self, target_order: Sequence[int]) -> bool:
        """Permute belief slot mapping after a successful rearrange RPC."""
        try:
            n = self._slot_count
            order = [int(i) for i in target_order]
            if n <= 0 or len(order) != n or sorted(order) != list(range(n)):
                return False
            if self._hypotheses:
                self._hypotheses = [
                    tuple(hyp[i] for i in order) for hyp in self._hypotheses
                ]
            if self._fallback_candidates:
                old = self._fallback_candidates
                self._fallback_candidates = [old[i] for i in order]
            self._last_reorder_target = tuple(order)
            self._last_status = "reorder_applied"
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return False

    # ------------------------------------------------------------------
    # Conservative hidden-joker estimated score safeguard
    # ------------------------------------------------------------------

    def _record_contribution(
        self,
        rec: _RememberedJoker,
        snapshot: Mapping[str, Any],
        ctx: _HandContext,
        *,
        active: bool,
    ) -> tuple[float, float, float]:
        if not active:
            return 0.0, 0.0, 1.0
        eval_res = _arm_snapshot_joker_arithmetic(rec.public_card, snapshot)
        chips = max(0.0, _to_float(eval_res.get("chips"), rec.chips_value))
        mult = max(0.0, _to_float(eval_res.get("mult"), rec.mult_value))
        x_mult = max(1.0, _to_float(eval_res.get("x_mult"), rec.x_mult_value))
        if rec.key == "j_banner":
            discards = (
                ctx.discards_left
                if ctx.discards_left is not None
                else _to_int(snapshot.get("discards_left"), 0)
            )
            per = _KNOWN_STATIC_DEFAULTS["j_banner"]["chips_per_discard"]
            chips = per * float(max(0, discards or 0))
        elif rec.key == "j_ice_cream":
            chips = rec.chips_value if rec.chips_value > 0.0 else chips
        elif rec.key == "j_jolly":
            mult = rec.mult_value if rec.mult_value > 0.0 else mult
        elif rec.key == "j_green_joker":
            mult = rec.mult_value
        elif rec.key == "j_acrobat":
            base = max(1.0, rec.x_mult_value)
            x_mult = base
        # Unknown/conditional profile but arithmetic signal: keep public value.
        if rec.profile is None and rec.ordering_category == _CATEGORY_NEUTRAL:
            chips = 0.0
            mult = 0.0
            x_mult = 1.0
        return chips, mult, x_mult

    @staticmethod
    def _base_hand_stats(
        snapshot: Mapping[str, Any],
        *,
        player_view: Mapping[str, Any] | str | None = None,
    ) -> tuple[float, float, str, int]:
        if player_view is not None:
            try:
                from balatro_fsd import _native
            except Exception:
                _native = None
            fn = (
                getattr(_native, "build_play_subsets_from_player_view_json", None)
                if _native is not None
                else None
            )
            if callable(fn):
                try:
                    pv_json = (
                        player_view
                        if isinstance(player_view, str)
                        else json.dumps(player_view)
                    )
                    out = json.loads(fn(pv_json, strip_jokers=True))
                    combat = out.get("combat") if isinstance(out, Mapping) else None
                    if isinstance(combat, Mapping):
                        chips = _to_float(combat.get("best_chips"), 0.0)
                        mult = _to_float(combat.get("best_mult"), 0.0)
                        if chips > 0.0 and mult > 0.0:
                            return (
                                chips,
                                mult,
                                _to_str(combat.get("hand_type")) or "High Card",
                                1,
                            )
                except Exception as exc:
                    _LOGGER.warning(
                        "AmberAcornTracker: Rust _native build_play_subsets_from_player_view_json failed (%s: %s); falling back to Python",
                        type(exc).__name__,
                        exc,
                    )
            elif _native is not None:
                _LOGGER.warning(
                    "AmberAcornTracker: Rust _native missing build_play_subsets_from_player_view_json; falling back to Python"
                )
        try:
            from balatro_fsd.strategy.combat_physics import build_play_subsets_py

            base_snap = dict(snapshot)
            base_snap["jokers"] = []
            out = build_play_subsets_py(base_snap, {})
            combat = out.get("combat")
            if isinstance(combat, Mapping):
                chips = _to_float(combat.get("best_chips"), 0.0)
                mult = _to_float(combat.get("best_mult"), 0.0)
                if chips > 0.0 and mult > 0.0:
                    return (
                        chips,
                        mult,
                        _to_str(combat.get("hand_type")) or "High Card",
                        1,
                    )
        except Exception:
            pass
        best_score = 0.0
        best_chips = 0.0
        best_mult = 0.0
        best_name = "High Card"
        for row in _as_list(snapshot.get("poker_hands")):
            row_map = _as_mapping(row)
            chips = max(0.0, _to_float(row_map.get("chips"), 0.0))
            mult = max(0.0, _to_float(row_map.get("mult"), 0.0))
            score = chips * mult
            if score > best_score:
                best_score = score
                best_chips = chips
                best_mult = mult
                best_name = _to_str(row_map.get("name")) or "High Card"
        if best_chips > 0.0 and best_mult > 0.0:
            return best_chips, best_mult, best_name, 1
        return 1.0, 1.0, "High Card", 1

    def _context_for_snapshot(
        self, snapshot: Mapping[str, Any]
    ) -> _HandContext:
        chips, mult, hand_type, _ = self._base_hand_stats(snapshot)
        del chips, mult
        hands_left = _to_int(snapshot.get("hands_left"))
        discards_left = _to_int(snapshot.get("discards_left"))
        return _HandContext(
            hand_type=hand_type,
            hand_has_pair=hand_type in _PAIR_HAND_TYPES,
            hands_left_before=hands_left,
            discards_left=discards_left,
            played_count=None,
            has_scoring_card=True,
            deck_remaining=_to_int(snapshot.get("deck_remaining")),
            hand_size=_to_int(snapshot.get("hand_size")),
        )

    def _score_hypothesis(
        self,
        hyp: tuple[int, ...],
        base_chips: float,
        base_mult: float,
        snapshot: Mapping[str, Any],
        ctx: _HandContext,
    ) -> float:
        chips, mult = base_chips, base_mult
        for rec_idx in hyp:
            if not (0 <= rec_idx < len(self._prior)):
                continue
            rec = self._prior[rec_idx]
            triggers, _allowed, _primary = self._predict_profile(rec, ctx)
            if triggers is False:
                continue
            if triggers is None and rec.profile is not None:
                # Conditional profile without enough public context: keep the
                # contribution out of the conservative lower bound.
                continue
            contrib = self._record_contribution(rec, snapshot, ctx, active=True)
            chips, mult = _apply_contribution(chips, mult, contrib)
        if not math.isfinite(chips) or not math.isfinite(mult):
            return 0.0
        return float(max(0, math.floor(chips * mult)))

    def _order_scores(
        self, snapshot: Mapping[str, Any] | None, order: Sequence[int]
    ) -> list[float]:
        if not isinstance(snapshot, Mapping) or not self._prior:
            return []
        base_chips, base_mult, _hand_type, _ = self._base_hand_stats(snapshot)
        ctx = self._context_for_snapshot(snapshot)
        order_list = list(order)
        scores: list[float] = []
        if self._hypotheses:
            for hyp in self._hypotheses:
                permuted = tuple(
                    hyp[i] for i in order_list if 0 <= i < len(hyp)
                )
                scores.append(
                    self._score_hypothesis(
                        permuted, base_chips, base_mult, snapshot, ctx
                    )
                )
        elif self._fallback_candidates:
            # Approximate expected contribution order for large joker counts.
            chips, mult = base_chips, base_mult
            for old_slot in order_list:
                if not (0 <= old_slot < len(self._fallback_candidates)):
                    continue
                cand = self._fallback_candidates[old_slot]
                total = sum(cand.values()) or 1.0
                for rec_idx, weight in cand.items():
                    rec = self._prior[rec_idx]
                    triggers, _allowed, _primary = self._predict_profile(rec, ctx)
                    if triggers is False:
                        continue
                    contrib = self._record_contribution(
                        rec, snapshot, ctx, active=True
                    )
                    factor = weight / total
                    chips += contrib[0] * factor
                    mult += contrib[1] * factor
                    mult *= 1.0 + (contrib[2] - 1.0) * factor
            scores.append(float(max(0, math.floor(chips * mult))))
        return scores

    def _order_score(
        self, snapshot: Mapping[str, Any] | None, order: Sequence[int]
    ) -> tuple[float, float, float]:
        scores = self._order_scores(snapshot, order)
        if not scores:
            return 0.0, 0.0, 0.0
        mean_score = sum(scores) / float(len(scores))
        return min(scores), mean_score, max(scores)

    def _order_pair_scores(
        self,
        snapshot: Mapping[str, Any] | None,
        identity: Sequence[int],
        target_order: Sequence[int],
    ) -> tuple[float, float]:
        before = self._order_score(snapshot, identity)[0]
        after = self._order_score(snapshot, target_order)[0]
        return before, after

    def conservative_estimated_score(
        self,
        snapshot: Mapping[str, Any] | None,
        *,
        mode: str = "min",
    ) -> dict[str, Any]:
        """Conservative public-only score estimate over remembered Jokers."""
        try:
            if not self.has_hidden_jokers(snapshot) or not isinstance(
                snapshot, Mapping
            ):
                return {"active": False, "score": None, "mode": mode}
            base_chips, base_mult, hand_type, _ = self._base_hand_stats(snapshot)
            scores = self._order_scores(snapshot, list(range(self._slot_count)))
            if not scores:
                return {
                    "active": True,
                    "score": None,
                    "mode": mode,
                    "hidden_joker_count": self._slot_count,
                }
            min_score = min(scores)
            max_score = max(scores)
            mean_score = sum(scores) / float(len(scores))
            score = mean_score if str(mode).lower() == "mean" else min_score
            return {
                "active": True,
                "score": float(score),
                "min_score": float(min_score),
                "mean_score": float(mean_score),
                "max_score": float(max_score),
                "mode": mode,
                "hypothesis_count": len(scores),
                "hidden_joker_count": self._slot_count,
                "base_chips": float(base_chips),
                "base_mult": float(base_mult),
                "base_hand_type": hand_type,
                "public_only": True,
            }
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return {"active": False, "score": None, "mode": mode, "error": self._last_error}

    def guard_estimated_score(
        self,
        snapshot: Mapping[str, Any] | None,
        current_est_score: Any,
        *,
        mode: str = "min",
    ) -> tuple[Any, dict[str, Any]]:
        """Replace a collapsed hidden-Joker est_score with a conservative one."""
        estimate = self.conservative_estimated_score(snapshot, mode=mode)
        info = {
            "applied": False,
            "current_est_score": current_est_score,
            "estimate": estimate,
        }
        if not estimate.get("active") or estimate.get("score") is None:
            return current_est_score, info
        target = float(estimate["score"])
        current = None
        if isinstance(current_est_score, (int, float)) and not isinstance(
            current_est_score, bool
        ):
            value = float(current_est_score)
            if math.isfinite(value):
                current = value
        collapsed = (
            current is None
            or current <= 0.0
            or current < target - 1e-9
        )
        if not collapsed:
            return current_est_score, info
        info["applied"] = True
        info["guarded_est_score"] = target
        return target, info


def _apply_contribution(
    chips: float, mult: float, contrib: tuple[float, float, float]
) -> tuple[float, float]:
    add_chips, add_mult, x_mult = contrib
    chips = max(0.0, chips + max(0.0, add_chips))
    mult = max(0.0, mult + max(0.0, add_mult))
    mult = max(0.0, mult * max(1.0, x_mult))
    return chips, mult


def _ranks_have_pair(ranks: Sequence[Any]) -> bool | None:
    cleaned = [str(r) for r in ranks if r is not None]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    return any(count >= 2 for count in counts.values())
