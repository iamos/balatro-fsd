"""Pure-physics played-card order optimization for the live bridge.

The plan is computed with the read-only Rust ``_native`` physics entrypoint
``score_hand_subset_from_player_view_json``. Python only builds candidate
hand-card permutations, validates the resulting full-hand permutation, and
formats the reorder plan for logging. No scoring formula or order heuristic
lives here.

The returned ``target_order`` uses the exact BalatroBot ``rearrange``
``hand`` convention: a 0-based permutation of the *current* hand positions
where ``target_order[slot]`` is the old index of the card placed at ``slot``.
Only the selected slots are permuted; all non-selected slots keep their
original cards, so the subsequent ``PlayHand`` selected slot indices remain
valid and unchanged.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

HAND_REORDER_LOG_PREFIX = "[HAND_REORDER]"
MAX_HAND_REORDER_EVALUATIONS = 120

Scorer = Callable[[str, list[int]], float]


def _base_plan(
    hand_size: int,
    selected_slots: list[int],
    *,
    reason: str,
    available: bool = True,
    error: str | None = None,
) -> dict[str, Any]:
    identity = list(range(hand_size))
    return {
        "available": available,
        "error": error,
        "reason": reason,
        "hand_size": hand_size,
        "selected_indices": list(selected_slots),
        "before_order": identity,
        "target_order": list(identity),
        "card_permutation": list(range(len(selected_slots))),
        "evaluations": 0,
        "before_score": 0.0,
        "after_score": 0.0,
        "score_gain": 0.0,
        "improved": False,
        "should_rearrange": False,
    }


def _parse_view(player_view: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
    if player_view is None:
        return None
    if isinstance(player_view, str):
        parsed = json.loads(player_view)
        return dict(parsed) if isinstance(parsed, Mapping) else None
    if isinstance(player_view, Mapping):
        return dict(player_view)
    return None


def _card_signature(card: Mapping[str, Any]) -> str:
    """Stable public scoring-relevant card signature for permutation dedup."""
    projection = {
        "key": card.get("key"),
        "front": card.get("front"),
        "suit": card.get("suit"),
        "rank": card.get("rank"),
        "edition": card.get("edition"),
        "seal": card.get("seal"),
        "debuff": bool(card.get("debuff", False)),
        "ability": card.get("ability"),
    }
    return json.dumps(
        projection, sort_keys=True, separators=(",", ":"), default=str
    )


def _native_score_subset(player_view_json: str, indices: list[int]) -> float:
    from balatro_fsd import _native

    fn = getattr(_native, "score_hand_subset_from_player_view_json", None)
    if not callable(fn):
        raise RuntimeError(
            "Rust _native score_hand_subset_from_player_view_json missing"
        )
    raw = fn(player_view_json, list(indices))
    payload = json.loads(raw)
    if not isinstance(payload, Mapping):
        raise ValueError("native score result is not a JSON object")
    score = float(payload.get("score"))
    if not math.isfinite(score):
        raise ValueError(f"native score is not finite: {score!r}")
    return score


def _candidate_view_json(
    base_view: Mapping[str, Any],
    base_hand: list[Any],
    selected_slots: list[int],
    permutation: Sequence[int],
) -> str:
    hand = list(base_hand)
    for slot_pos, selected_slot in enumerate(selected_slots):
        hand[selected_slot] = base_hand[selected_slots[permutation[slot_pos]]]
    candidate_view = dict(base_view)
    candidate_view["hand"] = hand
    return json.dumps(candidate_view, ensure_ascii=False, separators=(",", ":"))


def compute_hand_reorder(
    player_view: Mapping[str, Any] | str | None,
    selected_indices: Sequence[int],
    *,
    max_evaluations: int = MAX_HAND_REORDER_EVALUATIONS,
    scorer: Scorer | None = None,
) -> dict[str, Any]:
    """Return a validated full-hand played-card reorder plan.

    Always returns a dict (never raises) so the live agent can fall back to
    the original PlayHand order gracefully. A reorder is proposed only when
    the best evaluated permutation scores strictly higher than the current
    hand order; ties keep the original order and send no RPC.
    """
    try:
        selected_raw = list(selected_indices)
    except TypeError:
        return _base_plan(
            0, [], reason="invalid_selected_indices", available=False,
            error="selected_indices is not iterable",
        )
    try:
        selected_int = [int(i) for i in selected_raw]
    except (TypeError, ValueError) as exc:
        return _base_plan(
            0, [], reason="invalid_selected_indices", available=False,
            error=f"invalid selected index: {exc}",
        )
    selected_sorted = sorted(selected_int)

    if len(selected_sorted) < 2:
        return _base_plan(
            len(selected_sorted), selected_int, reason="noop_few_cards"
        )
    if len(set(selected_sorted)) != len(selected_sorted):
        return _base_plan(
            len(selected_sorted), selected_sorted,
            reason="invalid_selected_indices", available=False,
            error="duplicate selected indices",
        )
    if len(selected_sorted) > 5:
        return _base_plan(
            len(selected_sorted), selected_sorted, reason="noop_too_many_cards"
        )

    try:
        view = _parse_view(player_view)
    except Exception as exc:  # noqa: BLE001 - fail-safe parse
        return _base_plan(
            len(selected_sorted), selected_sorted,
            reason="invalid_player_view", available=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    if view is None:
        return _base_plan(
            len(selected_sorted), selected_sorted,
            reason="noop_no_player_view", available=False,
        )
    if str(view.get("phase") or "") != "selecting_hand":
        return _base_plan(
            len(selected_sorted), selected_sorted, reason="noop_phase"
        )
    hand_raw = view.get("hand")
    if not isinstance(hand_raw, list):
        return _base_plan(
            len(selected_sorted), selected_sorted,
            reason="invalid_player_view", available=False,
            error="player_view.hand is not a list",
        )
    hand = list(hand_raw)
    hand_size = len(hand)
    if any(i < 0 or i >= hand_size for i in selected_sorted):
        return _base_plan(
            hand_size, selected_sorted,
            reason="invalid_selected_indices", available=False,
            error="selected index out of range",
        )
    for idx in selected_sorted:
        card = hand[idx]
        if not isinstance(card, Mapping):
            return _base_plan(
                hand_size, selected_sorted,
                reason="invalid_player_view", available=False,
                error=f"hand card {idx} is not an object",
            )
        if bool(card.get("face_down")) or card.get("key") is None:
            return _base_plan(
                hand_size, selected_sorted, reason="noop_face_down"
            )

    signatures = [
        _card_signature(hand[idx]) for idx in selected_sorted
    ]
    if len(set(signatures)) <= 1:
        return _base_plan(
            hand_size, selected_sorted, reason="noop_uniform_cards"
        )

    score_fn: Scorer = scorer or _native_score_subset
    max_evals = max(1, int(max_evaluations))
    m = len(selected_sorted)
    identity_perm = tuple(range(m))

    try:
        base_json = json.dumps(view, ensure_ascii=False, separators=(",", ":"))
        base_score = float(score_fn(base_json, list(selected_sorted)))
        if not math.isfinite(base_score):
            raise ValueError(f"non-finite base score: {base_score!r}")
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - fail-safe native/PyO3 panic
        return _base_plan(
            hand_size, selected_sorted,
            reason="score_error", available=False,
            error=f"{type(exc).__name__}: {exc}",
        )

    evaluations = 1
    best_perm = identity_perm
    best_score = base_score
    seen_signatures: set[tuple[str, ...]] = {
        tuple(signatures[p] for p in identity_perm)
    }
    for perm in itertools.permutations(range(m)):
        if perm == identity_perm:
            continue
        if evaluations >= max_evals:
            break
        sig_seq = tuple(signatures[p] for p in perm)
        if sig_seq in seen_signatures:
            continue
        seen_signatures.add(sig_seq)
        try:
            cand_json = _candidate_view_json(
                view, hand, selected_sorted, perm
            )
            cand_score = float(score_fn(cand_json, list(selected_sorted)))
            if not math.isfinite(cand_score):
                raise ValueError(f"non-finite candidate score: {cand_score!r}")
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - fail-safe native/PyO3 panic
            return _base_plan(
                hand_size, selected_sorted,
                reason="score_error", available=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        evaluations += 1
        if cand_score > best_score:
            best_score = cand_score
            best_perm = perm

    target_order = list(range(hand_size))
    for slot_pos, selected_slot in enumerate(selected_sorted):
        target_order[selected_slot] = selected_sorted[best_perm[slot_pos]]

    improved = bool(best_score > base_score)
    should = bool(improved and target_order != list(range(hand_size)))
    plan = _base_plan(hand_size, selected_sorted, reason="noop_optimal")
    plan.update(
        {
            "target_order": target_order,
            "card_permutation": list(best_perm),
            "evaluations": evaluations,
            "before_score": base_score,
            "after_score": best_score,
            "score_gain": max(0.0, best_score - base_score),
            "improved": improved,
            "should_rearrange": should,
            "reason": "reordered" if should else "noop_optimal",
        }
    )
    return plan


def apply_joker_order_to_player_view(
    player_view: Mapping[str, Any] | str | None,
    target_order: Sequence[int],
) -> dict[str, Any] | None:
    """Return a copy of ``player_view`` with jokers in ``target_order``.

    ``target_order`` uses the same 0-based old-index permutation convention as
    the joker ``rearrange`` RPC. Returns ``None`` when the view is absent or
    the permutation does not match the view's joker list.
    """
    try:
        view = _parse_view(player_view)
        if view is None:
            return None
        order = [int(i) for i in target_order]
    except Exception:  # noqa: BLE001 - fail-safe
        return None
    jokers_raw = view.get("jokers")
    if jokers_raw is None:
        jokers: list[Any] = []
    elif isinstance(jokers_raw, list):
        jokers = list(jokers_raw)
    else:
        return None
    if sorted(order) != list(range(len(jokers))) or len(order) != len(jokers):
        return None
    out = dict(view)
    out["jokers"] = [jokers[i] for i in order]
    return out


def format_hand_reorder_log(plan: Mapping[str, Any]) -> str:
    """Format one deterministic log line for a reorder/noop plan."""
    selected = [int(i) for i in (plan.get("selected_indices") or [])]
    target = [int(i) for i in (plan.get("target_order") or [])]
    before_cards = list(selected)
    after_cards = [target[i] for i in selected if 0 <= i < len(target)]
    try:
        before_score = float(plan.get("before_score") or 0.0)
        after_score = float(plan.get("after_score") or 0.0)
        score_txt = f"{before_score:.2f}->{after_score:.2f}"
    except (TypeError, ValueError):
        score_txt = "0.00->0.00"
    evals = int(plan.get("evaluations") or 0)
    if plan.get("should_rearrange"):
        return (
            f"{HAND_REORDER_LOG_PREFIX} cards={before_cards} -> {after_cards} "
            f"(evals={evals}, est_score={score_txt})"
        )
    reason = str(plan.get("reason") or "noop")
    return (
        f"{HAND_REORDER_LOG_PREFIX} cards={before_cards} -> {after_cards} "
        f"(evals={evals}, noop={reason}, est_score={score_txt})"
    )
