"""Rust-solver-backed joker reorder plan for the Windows 11 live bridge.

No joker-order heuristic lives in Python: the plan is computed by the same
pure-physics Rust solver path used by `hybrid_env/single.rs` and
`eval_arena/slot.rs` (`optimize_order=false` legacy greedy `SwapJokersRight`
loop, 4-swap per-hand cap) via the read-only `_native.joker_reorder_json`
helper. Python only validates the returned permutation/adjoining swaps and
formats names/scores for logging.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

JOKER_REORDER_LOG_PREFIX = "[JOKER_REORDER]"


def _joker_names(jokers: list[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for idx, joker in enumerate(jokers):
        if isinstance(joker, Mapping):
            name = str(joker.get("name") or "").strip()
            key = str(joker.get("key") or "").strip()
            names.append(name or key or f"Joker#{idx}")
        else:
            names.append(f"Joker#{idx}")
    return names


def _base_plan(
    jokers: list[Mapping[str, Any]],
    *,
    reason: str,
    error: str | None = None,
) -> dict[str, Any]:
    names = _joker_names(jokers)
    n = len(jokers)
    return {
        "available": False,
        "error": error,
        "joker_count": n,
        "joker_keys": [
            str(j.get("key") or "") if isinstance(j, Mapping) else "" for j in jokers
        ],
        "before_names": names,
        "after_names": list(names),
        "before_order": list(range(n)),
        "target_order": list(range(n)),
        "swaps": [],
        "swap_count": 0,
        "before_score": 0.0,
        "after_score": 0.0,
        "hand_type": "",
        "improved": False,
        "reason": reason,
        "should_rearrange": False,
    }


def compute_joker_reorder(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Return a validated Rust-solver joker reorder plan for ``snapshot``.

    Always returns a dict (never raises) so the live agent can fall back to a
    normal PlayHand gracefully. On native/solver failure ``available`` is False,
    ``should_rearrange`` is False, and ``error`` records the reason.
    """
    jokers_raw = snapshot.get("jokers") if isinstance(snapshot, Mapping) else None
    jokers = [j for j in (jokers_raw or []) if isinstance(j, Mapping)]
    n = len(jokers)
    if str(snapshot.get("phase") or "") != "selecting_hand":
        plan = _base_plan(jokers, reason="noop_phase")
        plan["available"] = True
        return plan
    if n < 2:
        plan = _base_plan(jokers, reason="noop_few_jokers")
        plan["available"] = True
        return plan
    base = _base_plan(jokers, reason="solver_unavailable")
    try:
        from balatro_fsd._native import joker_reorder_json

        raw = joker_reorder_json(
            json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        )
        payload = json.loads(raw)
    except Exception as exc:  # graceful fallback: native solver unavailable/error
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base
    if not isinstance(payload, Mapping):
        base["reason"] = "invalid_solver_result"
        return base
    try:
        target_order = [int(i) for i in (payload.get("target_order") or [])]
        swaps = [int(i) for i in (payload.get("swaps") or [])]
        if sorted(target_order) != list(range(n)) or len(target_order) != n:
            base["reason"] = "invalid_target_order"
            return base
        if len(swaps) > 4 or any(i < 0 or i >= n - 1 for i in swaps):
            base["reason"] = "invalid_swaps"
            return base
        # Safety validation only: replay the solver's adjacent swaps to confirm
        # the declared target permutation is exactly the old-index order.
        replay = list(range(n))
        for idx in swaps:
            replay[idx], replay[idx + 1] = replay[idx + 1], replay[idx]
        if replay != target_order:
            base["reason"] = "swap_target_mismatch"
            return base
    except (TypeError, ValueError):
        base["reason"] = "invalid_solver_result"
        return base
    names = base["before_names"]
    after_names = [names[i] for i in target_order]
    before_score = float(payload.get("before_score") or 0.0)
    after_score = float(payload.get("after_score") or 0.0)
    should = bool(target_order != list(range(n)) and swaps)
    base.update(
        {
            "available": bool(payload.get("available", True)),
            "error": None,
            "target_order": target_order,
            "swaps": swaps,
            "swap_count": len(swaps),
            "before_score": before_score,
            "after_score": after_score,
            "hand_type": str(payload.get("hand_type") or ""),
            "improved": bool(payload.get("improved", should)),
            "reason": str(
                payload.get("reason") or ("reordered" if should else "noop_optimal")
            ),
            "should_rearrange": bool(should and payload.get("available", True)),
            "after_names": after_names,
        }
    )
    return base


def format_joker_reorder_log(plan: Mapping[str, Any]) -> str:
    """Format one deterministic log line for a reorder/noop plan."""
    before = "[" + ", ".join(str(x) for x in (plan.get("before_names") or [])) + "]"
    after = "[" + ", ".join(str(x) for x in (plan.get("after_names") or [])) + "]"
    swaps = int(plan.get("swap_count") or 0)
    try:
        before_score = float(plan.get("before_score") or 0.0)
        after_score = float(plan.get("after_score") or 0.0)
        score_txt = f"{before_score:.2f}->{after_score:.2f}"
    except (TypeError, ValueError):
        score_txt = "0.00->0.00"
    if plan.get("should_rearrange"):
        return (
            f"{JOKER_REORDER_LOG_PREFIX} before={before} -> after={after} "
            f"(swaps={swaps}, est_score={score_txt})"
        )
    reason = str(plan.get("reason") or "noop")
    return (
        f"{JOKER_REORDER_LOG_PREFIX} before={before} -> after={after} "
        f"(swaps={swaps}, noop={reason}, est_score={score_txt})"
    )
