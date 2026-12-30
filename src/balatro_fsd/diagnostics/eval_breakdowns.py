"""Pure-Python stdlib diagnostic breakdowns for eval JSON and postmortem audits.

Provides strictly additive, zero-torch/zero-numpy helpers for:
  1. ``missed_oneshot_audit`` detailed breakdowns (``by_ante``, ``by_hands_left``,
     ``by_blind_type``, ``macro_other_breakdown``).
  2. ``pwin_reliability_bins`` (10 equal-width bins) and ``mean_p_win``.
  3. Offline postmortem ``reroll_boss_audit`` and non-Verdant-Leaf
     ``combat_sell_attribution`` (blind-entry grounded, Red-Team safe).

All helpers operate strictly on public-state telemetry and offline diagnostic
sidecars. No model input, search path, or training loop depends on them.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

# Canonical pointer_v1 action type IDs (crates/balatro-core/src/pointer.rs).
POINTER_ACT_SELECT_BLIND = 0
POINTER_ACT_SKIP_BLIND = 1
POINTER_ACT_CASH_OUT = 2
POINTER_ACT_PLAY = 3
POINTER_ACT_DISCARD = 4
POINTER_ACT_BUY_SHOP_ITEM = 5
POINTER_ACT_BUY_AND_USE_SHOP_ITEM = 6
POINTER_ACT_BUY_VOUCHER = 7
POINTER_ACT_BUY_PACK = 8
POINTER_ACT_REROLL_SHOP = 9
POINTER_ACT_NEXT_ROUND = 10
POINTER_ACT_PICK_PACK_ITEM = 11
POINTER_ACT_SKIP_PACK = 12
POINTER_ACT_SELL_JOKER = 13
POINTER_ACT_SELL_CONSUMABLE = 14
POINTER_ACT_USE_CONSUMABLE = 15
POINTER_ACT_REROLL_BOSS = 16

POINTER_JOKER_TOKEN_START = 17

POINTER_ACTION_TYPE_LABELS: dict[int, str] = {
    POINTER_ACT_SELECT_BLIND: "SelectBlind",
    POINTER_ACT_SKIP_BLIND: "SkipBlind",
    POINTER_ACT_CASH_OUT: "CashOut",
    POINTER_ACT_PLAY: "PlaySubset",
    POINTER_ACT_DISCARD: "DiscardSubset",
    POINTER_ACT_BUY_SHOP_ITEM: "BuyShopItem",
    POINTER_ACT_BUY_AND_USE_SHOP_ITEM: "BuyAndUseShopItem",
    POINTER_ACT_BUY_VOUCHER: "BuyVoucher",
    POINTER_ACT_BUY_PACK: "BuyPack",
    POINTER_ACT_REROLL_SHOP: "RerollShop",
    POINTER_ACT_NEXT_ROUND: "NextRound",
    POINTER_ACT_PICK_PACK_ITEM: "PickPackItem",
    POINTER_ACT_SKIP_PACK: "SkipPack",
    POINTER_ACT_SELL_JOKER: "SellJoker",
    POINTER_ACT_SELL_CONSUMABLE: "SellConsumable",
    POINTER_ACT_USE_CONSUMABLE: "UseConsumable",
    POINTER_ACT_REROLL_BOSS: "RerollBoss",
}

BASE_ANTE_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8")
HANDS_LEFT_BUCKET_KEYS: tuple[str, ...] = ("1", "2", "3+")
BLIND_TYPE_KEYS: tuple[str, ...] = ("Small", "Big", "Boss")

REROLL_BOSS_COST = 10.0
REROLL_BOSS_VOUCHERS: tuple[str, ...] = ("v_directors_cut", "v_retcon")

VERDANT_LEAF_KEYS: frozenset[str] = frozenset({"bl_final_leaf"})
VERDANT_LEAF_NAMES: frozenset[str] = frozenset({"verdant leaf"})

SELL_ANTE_BUCKETS: tuple[str, ...] = ("1-3", "4-5", "6+")
SELL_HANDS_LEFT_BUCKETS: tuple[str, ...] = ("1", ">1")
SELL_STICKER_CLASSES: tuple[str, ...] = ("normal", "stickered", "unknown")

_VALID_MISS_KINDS: frozenset[str] = frozenset(
    {"macro_discard", "macro_sell_joker", "macro_other", "subset"}
)
_NON_COMBAT_ACTIONS: frozenset[int] = frozenset(
    {
        POINTER_ACT_SELECT_BLIND,
        POINTER_ACT_SKIP_BLIND,
        POINTER_ACT_CASH_OUT,
        POINTER_ACT_BUY_SHOP_ITEM,
        POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
        POINTER_ACT_BUY_VOUCHER,
        POINTER_ACT_BUY_PACK,
        POINTER_ACT_REROLL_SHOP,
        POINTER_ACT_NEXT_ROUND,
        POINTER_ACT_PICK_PACK_ITEM,
        POINTER_ACT_SKIP_PACK,
        POINTER_ACT_REROLL_BOSS,
    }
)
_COMBAT_ONLY_ALLOWED_ACTIONS: frozenset[int] = frozenset(
    {
        POINTER_ACT_PLAY,
        POINTER_ACT_DISCARD,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    }
)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(round(value))
    return None


def _empty_miss_counts() -> dict[str, int]:
    return {
        "total": 0,
        "macro": 0,
        "macro_discard": 0,
        "macro_sell_joker": 0,
        "macro_other": 0,
        "subset": 0,
    }


def _bump_miss_counts(bucket: dict[str, int], miss_kind: str) -> None:
    bucket["total"] += 1
    if miss_kind == "subset":
        bucket["subset"] += 1
    else:
        bucket["macro"] += 1
        bucket[miss_kind] += 1


def _normalize_blind_type(blind_type: str | None) -> str:
    raw = str(blind_type or "").strip().lower()
    if raw == "small":
        return "Small"
    if raw == "big":
        return "Big"
    if raw == "boss":
        return "Boss"
    return "Unknown"


def _hands_left_bucket(hands_left: int | None) -> str:
    if hands_left is None:
        return "unknown"
    if hands_left <= 1:
        return "1"
    if hands_left == 2:
        return "2"
    return "3+"


def _sell_ante_bucket(ante: int | None) -> str:
    if ante is None or ante <= 0:
        return "unknown"
    if ante <= 3:
        return "1-3"
    if ante <= 5:
        return "4-5"
    return "6+"


def _sell_hands_left_bucket(hands_left: int | None) -> str:
    if hands_left is None:
        return "unknown"
    return "1" if hands_left <= 1 else ">1"


def missed_oneshot_action_label(action_type: int) -> str:
    """Return canonical CamelCase label for a pointer_v1 action type ID."""
    return POINTER_ACTION_TYPE_LABELS.get(int(action_type), f"Action_{int(action_type)}")


def decode_blind_type_from_boss_features(
    *,
    is_boss: bool,
    is_small_slot: bool = False,
    is_big_slot: bool = False,
    is_boss_slot: bool = False,
) -> str:
    """Decode ``Small`` / ``Big`` / ``Boss`` / ``Unknown`` from public boss-token flags."""
    if is_boss:
        return "Boss"
    if is_small_slot:
        return "Small"
    if is_big_slot:
        return "Big"
    if is_boss_slot:
        return "Boss"
    return "Unknown"


class MissedOneshotBreakdownTracker:
    """Pure-Python tracker emitting additive ``missed_oneshot_audit`` breakdowns.

    Matches :class:`MissedOneshotTracker` filtering semantics: records per-seed
    events during evaluation and aggregates strictly over lost episodes in
    :meth:`finalize`.
    """

    def __init__(self) -> None:
        # seed -> list of (miss_kind, action_type, ante, hands_left, blind_type)
        self._by_seed: dict[
            str, list[tuple[str, int, int | None, int | None, str]]
        ] = defaultdict(list)

    def record_miss(
        self,
        seed: str,
        *,
        miss_kind: str,
        action_type: int,
        ante: int | None = None,
        hands_left: int | None = None,
        blind_type: str | None = None,
    ) -> None:
        """Record one missed one-shot opportunity for ``seed``."""
        if miss_kind not in _VALID_MISS_KINDS:
            return
        ante_i = _safe_int(ante)
        hl_i = _safe_int(hands_left)
        self._by_seed[str(seed)].append(
            (
                str(miss_kind),
                int(action_type),
                ante_i,
                hl_i,
                _normalize_blind_type(blind_type),
            )
        )

    def finalize(self, outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Return additive breakdown dicts filtered to lost episodes."""
        lost_seeds = {
            str(item["seed"])
            for item in outcomes
            if isinstance(item, Mapping)
            and "seed" in item
            and not bool(item.get("won", False))
        }
        by_ante: dict[str, dict[str, int]] = {
            k: _empty_miss_counts() for k in BASE_ANTE_KEYS
        }
        by_hands_left: dict[str, dict[str, int]] = {
            k: _empty_miss_counts() for k in HANDS_LEFT_BUCKET_KEYS
        }
        by_blind_type: dict[str, dict[str, int]] = {
            k: _empty_miss_counts() for k in BLIND_TYPE_KEYS
        }
        macro_other_counts: Counter[str] = Counter()

        for seed in lost_seeds:
            for miss_kind, action_type, ante_i, hl_i, btype in self._by_seed.get(
                seed, ()
            ):
                ante_key = (
                    str(ante_i) if ante_i is not None and ante_i > 0 else "unknown"
                )
                if ante_key not in by_ante:
                    by_ante[ante_key] = _empty_miss_counts()
                _bump_miss_counts(by_ante[ante_key], miss_kind)

                hl_key = _hands_left_bucket(hl_i)
                if hl_key not in by_hands_left:
                    by_hands_left[hl_key] = _empty_miss_counts()
                _bump_miss_counts(by_hands_left[hl_key], miss_kind)

                if btype not in by_blind_type:
                    by_blind_type[btype] = _empty_miss_counts()
                _bump_miss_counts(by_blind_type[btype], miss_kind)

                if miss_kind == "macro_other":
                    macro_other_counts[missed_oneshot_action_label(action_type)] += 1

        # Sort numeric ante keys ascending, keeping "unknown" last if present.
        ordered_ante: dict[str, dict[str, int]] = {}
        numeric_keys = sorted(
            (k for k in by_ante if k.isdigit()), key=lambda s: int(s)
        )
        for k in numeric_keys:
            ordered_ante[k] = by_ante[k]
        if "unknown" in by_ante:
            ordered_ante["unknown"] = by_ante["unknown"]

        return {
            "by_ante": ordered_ante,
            "by_hands_left": by_hands_left,
            "by_blind_type": by_blind_type,
            "macro_other_breakdown": {
                k: int(v) for k, v in sorted(macro_other_counts.items())
            },
        }


def _build_pwin_bins_from_sums(
    bin_cnt: list[int],
    bin_pred_sum: list[float],
    bin_win_sum: list[float],
    *,
    num_bins: int,
    total_n: int,
    total_pred_sum: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for bi in range(num_bins):
        cnt = int(bin_cnt[bi])
        if cnt > 0:
            mean_pred: float | None = round(bin_pred_sum[bi] / float(cnt), 6)
            mean_outcome: float | None = round(bin_win_sum[bi] / float(cnt), 6)
        else:
            mean_pred = None
            mean_outcome = None
        rows.append(
            {
                "bin_lo": round(float(bi) / float(num_bins), 4),
                "bin_hi": round(float(bi + 1) / float(num_bins), 4),
                "count": cnt,
                "mean_pred": mean_pred,
                "mean_outcome": mean_outcome,
            }
        )
    return {
        "mean_p_win": (
            round(total_pred_sum / float(total_n), 6) if total_n > 0 else None
        ),
        "pwin_reliability_bins": rows,
    }


def build_pwin_reliability_bins(
    predictions: Sequence[float],
    outcomes: Sequence[float | int | bool],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width reliability bins and ``mean_p_win`` (pure Python).

    Matches :class:`ValueCalibrationTracker` bin assignment:
    ``min(num_bins - 1, int(clipped_p * num_bins))``. Non-finite pairs are
    ignored. Always emits ``num_bins`` bin entries.
    """
    if len(predictions) != len(outcomes):
        raise ValueError(
            f"predictions/outcomes length mismatch: {len(predictions)} vs {len(outcomes)}"
        )
    bins = max(2, int(num_bins))
    bin_cnt = [0] * bins
    bin_pred_sum = [0.0] * bins
    bin_win_sum = [0.0] * bins
    total_n = 0
    total_pred_sum = 0.0
    for raw_p, raw_y in zip(predictions, outcomes, strict=True):
        p = _finite_float(raw_p)
        if isinstance(raw_y, bool):
            y: float | None = 1.0 if raw_y else 0.0
        else:
            y = _finite_float(raw_y)
        if p is None or y is None:
            continue
        p_clip = min(1.0, max(0.0, p))
        bi = min(bins - 1, int(p_clip * bins))
        bin_cnt[bi] += 1
        bin_pred_sum[bi] += p_clip
        bin_win_sum[bi] += y
        total_n += 1
        total_pred_sum += p_clip
    return _build_pwin_bins_from_sums(
        bin_cnt,
        bin_pred_sum,
        bin_win_sum,
        num_bins=bins,
        total_n=total_n,
        total_pred_sum=total_pred_sum,
    )


def build_pwin_reliability_from_games(
    games: Sequence[tuple[float, Sequence[float]]],
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute equal-width reliability bins from ``(outcome, preds)`` game tuples."""
    bins = max(2, int(num_bins))
    bin_cnt = [0] * bins
    bin_pred_sum = [0.0] * bins
    bin_win_sum = [0.0] * bins
    total_n = 0
    total_pred_sum = 0.0
    for raw_y, preds in games:
        y = 1.0 if bool(raw_y) else 0.0 if isinstance(raw_y, bool) else _finite_float(raw_y)
        if y is None:
            continue
        for raw_p in preds:
            p = _finite_float(raw_p)
            if p is None:
                continue
            p_clip = min(1.0, max(0.0, p))
            bi = min(bins - 1, int(p_clip * bins))
            bin_cnt[bi] += 1
            bin_pred_sum[bi] += p_clip
            bin_win_sum[bi] += y
            total_n += 1
            total_pred_sum += p_clip
    return _build_pwin_bins_from_sums(
        bin_cnt,
        bin_pred_sum,
        bin_win_sum,
        num_bins=bins,
        total_n=total_n,
        total_pred_sum=total_pred_sum,
    )


def _is_losing_record(rec: Mapping[str, Any]) -> bool:
    if "won" in rec:
        return not bool(rec.get("won"))
    return True


def _extract_actions(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = rec.get("action_history")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    return [a for a in raw if isinstance(a, Mapping)]


def _extract_vouchers(rec: Mapping[str, Any], snap: Mapping[str, Any]) -> list[str] | None:
    for src in (rec, snap):
        if "used_vouchers" in src:
            raw = src.get("used_vouchers")
            if isinstance(raw, (list, tuple, set)):
                return [str(v) for v in raw]
    return None


def _determine_reroll_boss_availability(
    rec: Mapping[str, Any],
    snap: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
    *,
    used: bool,
) -> tuple[bool | None, str]:
    """Infer whether ``reroll_boss`` was legal & affordable in a losing run."""
    for src, label in ((rec, "record_flag"), (snap, "snapshot_flag")):
        for key in ("reroll_boss_available", "can_reroll_boss", "reroll_boss_legal"):
            if key in src and isinstance(src.get(key), bool):
                val = bool(src[key])
                return (True if used else val), label

    saw_action_flag = False
    for act in actions:
        if "can_reroll_boss" in act and isinstance(act.get("can_reroll_boss"), bool):
            saw_action_flag = True
            if act["can_reroll_boss"]:
                return True, "action_flag"
    if saw_action_flag:
        return (True if used else False), "action_flag"

    vouchers = _extract_vouchers(rec, snap)
    if vouchers is not None:
        has_retcon = "v_retcon" in vouchers
        has_directors_cut = "v_directors_cut" in vouchers
        boss_rerolled = bool(
            rec.get("boss_rerolled", snap.get("boss_rerolled", False))
        )
        if has_retcon or (has_directors_cut and not boss_rerolled):
            dollars = _finite_float(rec.get("dollars", snap.get("dollars")))
            if dollars is not None:
                affordable = dollars >= REROLL_BOSS_COST
                return (True if used else affordable), "vouchers_and_dollars"
            return (True if used else None), "vouchers_no_dollars"
        return (True if used else False), "vouchers"

    if used:
        return True, "used_action"
    return None, "missing_metadata"


def compute_reroll_boss_audit(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit ``reroll_boss`` availability vs usage across losing postmortem runs."""
    total_losing = 0
    boss_losing = 0
    known_runs = 0
    unknown_runs = 0
    available_runs = 0
    used_runs = 0
    unused_runs = 0
    used_events = 0
    availability_sources: Counter[str] = Counter()
    by_boss_raw: dict[str, dict[str, int]] = {}

    def _boss_bucket(key: str) -> dict[str, int]:
        if key not in by_boss_raw:
            by_boss_raw[key] = {
                "losing_runs": 0,
                "availability_known_runs": 0,
                "availability_unknown_runs": 0,
                "available_runs": 0,
                "used_runs": 0,
                "unused_runs": 0,
            }
        return by_boss_raw[key]

    for rec in records:
        if not isinstance(rec, Mapping) or not _is_losing_record(rec):
            continue
        total_losing += 1
        snap = rec.get("snapshot") if isinstance(rec.get("snapshot"), Mapping) else {}
        actions = _extract_actions(rec)
        is_boss = bool(snap.get("is_boss", rec.get("is_boss", False)))
        if is_boss:
            boss_losing += 1
        raw_boss_key = str(
            snap.get("blind_key")
            or rec.get("blind_key")
            or snap.get("blind_name")
            or ""
        ).strip()
        boss_key = raw_boss_key if (is_boss and raw_boss_key) else (
            "unknown" if is_boss else "non_boss"
        )
        act_used_count = sum(
            1
            for a in actions
            if _safe_int(a.get("action_type")) == POINTER_ACT_REROLL_BOSS
        )
        explicit_used = bool(rec.get("reroll_boss_used", False))
        used = explicit_used or act_used_count > 0
        if used:
            used_events += max(act_used_count, 1)

        available, source = _determine_reroll_boss_availability(
            rec, snap, actions, used=used
        )
        availability_sources[source] += 1

        if available is None:
            unknown_runs += 1
        else:
            known_runs += 1
            if available:
                available_runs += 1
                if used:
                    used_runs += 1
                else:
                    unused_runs += 1
            elif used:
                used_runs += 1

        if is_boss or available is True or used:
            b = _boss_bucket(boss_key)
            b["losing_runs"] += 1
            if available is None:
                b["availability_unknown_runs"] += 1
            else:
                b["availability_known_runs"] += 1
                if available:
                    b["available_runs"] += 1
                    if used:
                        b["used_runs"] += 1
                    else:
                        b["unused_runs"] += 1

    by_boss: dict[str, dict[str, Any]] = {}
    for key in sorted(by_boss_raw):
        b = by_boss_raw[key]
        avail = b["available_runs"]
        by_boss[key] = {
            **b,
            "unused_rate": round(b["unused_runs"] / float(avail), 6)
            if avail > 0
            else None,
        }

    schema_note = (
        "All losing runs carry reroll_boss availability metadata."
        if unknown_runs == 0
        else (
            f"{unknown_runs}/{total_losing} losing runs lack explicit reroll_boss "
            "availability metadata (standard postmortem_v1 omits used_vouchers and "
            "can_reroll_boss mask flags); unused_rate is computed only over runs "
            "where availability is known."
        )
    )
    return {
        "total_losing_runs": int(total_losing),
        "boss_losing_runs": int(boss_losing),
        "availability_known_runs": int(known_runs),
        "availability_unknown_runs": int(unknown_runs),
        "available_runs": int(available_runs),
        "used_runs": int(used_runs),
        "used_events": int(used_events),
        "unused_runs": int(unused_runs),
        "unused_rate": (
            round(unused_runs / float(available_runs), 6)
            if available_runs > 0
            else None
        ),
        "used_rate": (
            round(used_runs / float(available_runs), 6)
            if available_runs > 0
            else None
        ),
        "availability_sources": {
            k: int(v) for k, v in sorted(availability_sources.items())
        },
        "by_boss": by_boss,
        "schema_note": schema_note,
    }


def _is_verdant_leaf(
    action: Mapping[str, Any] | None,
    snap: Mapping[str, Any],
    rec: Mapping[str, Any],
) -> bool:
    if action is not None and isinstance(action.get("is_verdant_leaf"), bool):
        return bool(action["is_verdant_leaf"])
    for src in (action or {}, snap, rec):
        if isinstance(src, Mapping):
            bkey = str(src.get("blind_key") or "").strip().lower()
            bname = str(src.get("blind_name") or "").strip().lower()
            if bkey in VERDANT_LEAF_KEYS or bname in VERDANT_LEAF_NAMES:
                return True
    return False


def _is_combat_phase_label(phase: Any) -> bool:
    return str(phase or "").strip().lower() in ("selecting_hand", "combat")


def _extract_final_combat_actions(
    actions: Sequence[Mapping[str, Any]],
    snap: Mapping[str, Any],
) -> list[tuple[int, Mapping[str, Any]]]:
    """Return ``(index_in_segment, action)`` pairs belonging to combat phase.

    When actions carry explicit ``phase`` labels, filter directly on those.
    Otherwise, follow ``postmortem_v1`` replay-history structure: actions
    strictly after the last ``select_blind`` up to any non-combat transition.
    """
    if not actions:
        return []
    if any("phase" in a for a in actions):
        return [
            (i, a)
            for i, a in enumerate(actions)
            if _is_combat_phase_label(a.get("phase"))
        ]
    last_select_idx = -1
    for i, act in enumerate(actions):
        if _safe_int(act.get("action_type")) == POINTER_ACT_SELECT_BLIND:
            last_select_idx = i
    if last_select_idx >= 0:
        seg: list[tuple[int, Mapping[str, Any]]] = []
        for offset, act in enumerate(actions[last_select_idx + 1 :]):
            at = _safe_int(act.get("action_type"))
            if at in _NON_COMBAT_ACTIONS:
                break
            seg.append((offset, act))
        return seg
    if snap.get("blind_key") and all(
        _safe_int(a.get("action_type")) in _COMBAT_ONLY_ALLOWED_ACTIONS
        for a in actions
    ):
        return list(enumerate(actions))
    return []


def _classify_joker_flags(joker: Mapping[str, Any]) -> tuple[str, list[str]]:
    eternal = bool(joker.get("eternal", False))
    perishable = bool(joker.get("perishable", False))
    rental = bool(joker.get("rental", False))
    flags: list[str] = []
    if eternal:
        flags.append("eternal")
    if perishable:
        flags.append("perishable")
    if rental:
        flags.append("rental")
    if flags:
        return "stickered", flags
    return "normal", []


def _summarize_numeric_values(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None}
    vals = sorted(float(v) for v in values)
    n = len(vals)
    med = vals[n // 2] if (n % 2) else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return {
        "count": int(n),
        "mean": round(sum(vals) / float(n), 6),
        "median": round(float(med), 6),
    }


def _build_joint_effort_summary(
    run_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ratios = [
        float(r["final_blind_score_ratio"])
        for r in run_rows
        if r.get("final_blind_score_ratio") is not None
    ]
    currents = [
        float(r["final_hand_effort_current"])
        for r in run_rows
        if r.get("final_hand_effort_current") is not None
    ]
    retained = [
        float(r["final_hand_effort_retained"])
        for r in run_rows
        if r.get("final_hand_effort_retained") is not None
    ]
    drops = [
        float(r["joker_count_drop"])
        for r in run_rows
        if r.get("joker_count_drop") is not None
    ]
    drop_summary = _summarize_numeric_values(drops)
    drop_summary["gt_0_count"] = int(sum(1 for d in drops if d > 0.0))
    return {
        "runs": int(len(run_rows)),
        "final_blind_score_ratio": _summarize_numeric_values(ratios),
        "final_hand_effort_current": _summarize_numeric_values(currents),
        "final_hand_effort_retained": _summarize_numeric_values(retained),
        "joker_count_drop": drop_summary,
    }


def _extract_run_joint_effort(
    rec: Mapping[str, Any],
    snap: Mapping[str, Any],
) -> dict[str, float | None]:
    ratio = _finite_float(rec.get("final_blind_score_ratio"))
    if ratio is None:
        raw_ratio = _finite_float(snap.get("score_ratio"))
        ratio = min(1.0, max(0.0, raw_ratio)) if raw_ratio is not None else None
    current = _finite_float(rec.get("final_hand_effort_current"))
    retained = _finite_float(rec.get("final_hand_effort_retained"))
    jdrop_raw = rec.get("joker_count_drop")
    jdrop: float | None = None
    if not isinstance(jdrop_raw, bool) and isinstance(jdrop_raw, (int, float)):
        if math.isfinite(float(jdrop_raw)):
            jdrop = float(jdrop_raw)
    elif isinstance(rec.get("blind_entry"), Mapping):
        be = rec["blind_entry"]
        be_count = _safe_int(be.get("joker_count"))
        if be_count is None and isinstance(be.get("jokers"), Sequence):
            be_count = len(be["jokers"])
        snap_jokers = snap.get("jokers")
        if be_count is not None and isinstance(snap_jokers, Sequence):
            jdrop = float(max(0, be_count - len(snap_jokers)))
    return {
        "final_blind_score_ratio": ratio,
        "final_hand_effort_current": current,
        "final_hand_effort_retained": retained,
        "joker_count_drop": jdrop,
    }


def compute_combat_sell_attribution(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Attribute non-Verdant-Leaf combat ``SellJoker`` actions across postmortem runs.

    Breaks down events by sticker class (``normal`` vs ``stickered`` vs
    ``unknown``), ``hands_left`` (``"1"`` vs ``">1"``), and ``ante_bucket``
    (``"1-3"``, ``"4-5"``, ``"6+"``), and reports blind-entry grounded joint
    effort metrics (never ``effort_current`` alone).
    """
    by_sticker: dict[str, int] = {k: 0 for k in SELL_STICKER_CLASSES}
    sticker_subcounts: dict[str, int] = {
        "eternal": 0,
        "perishable": 0,
        "rental": 0,
    }
    by_hands_left: dict[str, int] = {k: 0 for k in SELL_HANDS_LEFT_BUCKETS}
    by_ante: dict[str, int] = {k: 0 for k in SELL_ANTE_BUCKETS}
    by_sticker_x_hl: dict[str, dict[str, int]] = {
        s: {h: 0 for h in SELL_HANDS_LEFT_BUCKETS} for s in SELL_STICKER_CLASSES
    }
    by_sticker_x_ante: dict[str, dict[str, int]] = {
        s: {a: 0 for a in SELL_ANTE_BUCKETS} for s in SELL_STICKER_CLASSES
    }
    hands_left_sources: Counter[str] = Counter()

    verdant_excluded = 0
    total_events = 0
    runs_with_blind_entry = 0
    events_with_blind_entry = 0
    run_efforts: list[dict[str, float | None]] = []
    class_run_efforts: dict[str, list[dict[str, float | None]]] = {
        k: [] for k in SELL_STICKER_CLASSES
    }

    for rec in records:
        if not isinstance(rec, Mapping) or not _is_losing_record(rec):
            continue
        snap = rec.get("snapshot") if isinstance(rec.get("snapshot"), Mapping) else {}
        actions = _extract_actions(rec)
        be = rec.get("blind_entry")
        be_jokers_raw = (
            be.get("jokers")
            if isinstance(be, Mapping)
            and isinstance(be.get("jokers"), Sequence)
            and not isinstance(be.get("jokers"), (str, bytes))
            else None
        )
        has_be = be_jokers_raw is not None
        if has_be:
            runs_with_blind_entry += 1
        remaining_jokers = (
            [j for j in be_jokers_raw if isinstance(j, Mapping)]
            if be_jokers_raw is not None
            else []
        )

        combat_actions = _extract_final_combat_actions(actions, snap)
        if not combat_actions:
            continue

        # Precompute remaining Play actions strictly after each index in segment
        # for standard postmortem_v1 records that omit per-step hands_left.
        plays_after = [0] * len(combat_actions)
        running_plays = 0
        for idx in range(len(combat_actions) - 1, -1, -1):
            plays_after[idx] = running_plays
            if _safe_int(combat_actions[idx][1].get("action_type")) == POINTER_ACT_PLAY:
                running_plays += 1
        final_hl = _safe_int(snap.get("hands_left"))
        record_has_explicit_phase = any("phase" in a for a in actions)

        run_had_event = False
        run_classes: set[str] = set()
        for seg_idx, (_orig_idx, act) in enumerate(combat_actions):
            if _safe_int(act.get("action_type")) != POINTER_ACT_SELL_JOKER:
                continue
            if _is_verdant_leaf(act, snap, rec):
                verdant_excluded += 1
                continue

            # Sticker classification: explicit action metadata -> blind_entry pop -> unknown.
            sticker_cls = "unknown"
            sticker_flags: list[str] = []
            used_be_for_event = False
            action_joker = act.get("joker")
            if isinstance(action_joker, Mapping):
                sticker_cls, sticker_flags = _classify_joker_flags(action_joker)
            elif any(k in act for k in ("eternal", "perishable", "rental")):
                sticker_cls, sticker_flags = _classify_joker_flags(act)
            elif has_be:
                entity_slot = _safe_int(act.get("entity_slot"))
                if entity_slot is not None and entity_slot >= POINTER_JOKER_TOKEN_START:
                    j_idx = entity_slot - POINTER_JOKER_TOKEN_START
                    if 0 <= j_idx < len(remaining_jokers):
                        j_entry = remaining_jokers.pop(j_idx)
                        sticker_cls, sticker_flags = _classify_joker_flags(j_entry)
                        used_be_for_event = True

            # hands_left bucket: explicit action field -> inferred from final snapshot + plays_after.
            hl_val: int | None = None
            hl_source = "unknown"
            if "hands_left" in act:
                hl_val = _safe_int(act.get("hands_left"))
                if hl_val is not None:
                    hl_source = "action"
            elif (not record_has_explicit_phase) and final_hl is not None and final_hl >= 0:
                hl_val = final_hl + plays_after[seg_idx]
                hl_source = "inferred_from_plays"

            ante_val = _safe_int(act.get("ante"))
            if ante_val is None:
                ante_val = _safe_int(snap.get("ante"))

            hl_bucket = _sell_hands_left_bucket(hl_val)
            ante_bucket = _sell_ante_bucket(ante_val)

            total_events += 1
            if used_be_for_event:
                events_with_blind_entry += 1
            run_had_event = True
            run_classes.add(sticker_cls)
            hands_left_sources[hl_source] += 1

            by_sticker[sticker_cls] += 1
            for flag in sticker_flags:
                sticker_subcounts[flag] += 1
            if hl_bucket not in by_hands_left:
                by_hands_left[hl_bucket] = 0
            by_hands_left[hl_bucket] += 1
            if ante_bucket not in by_ante:
                by_ante[ante_bucket] = 0
            by_ante[ante_bucket] += 1

            if hl_bucket not in by_sticker_x_hl[sticker_cls]:
                by_sticker_x_hl[sticker_cls][hl_bucket] = 0
            by_sticker_x_hl[sticker_cls][hl_bucket] += 1
            if ante_bucket not in by_sticker_x_ante[sticker_cls]:
                by_sticker_x_ante[sticker_cls][ante_bucket] = 0
            by_sticker_x_ante[sticker_cls][ante_bucket] += 1

        if run_had_event:
            joint = _extract_run_joint_effort(rec, snap)
            run_efforts.append(joint)
            for cls in run_classes:
                class_run_efforts[cls].append(joint)

    return {
        "total_events": int(total_events),
        "total_runs": int(len(run_efforts)),
        "verdant_leaf_excluded": int(verdant_excluded),
        "runs_with_blind_entry": int(runs_with_blind_entry),
        "events_with_blind_entry": int(events_with_blind_entry),
        "by_sticker_class": by_sticker,
        "sticker_subcounts": sticker_subcounts,
        "by_hands_left": by_hands_left,
        "by_ante_bucket": by_ante,
        "by_sticker_x_hands_left": by_sticker_x_hl,
        "by_sticker_x_ante": by_sticker_x_ante,
        "hands_left_sources": {
            k: int(v) for k, v in sorted(hands_left_sources.items())
        },
        "joint_effort_summary": _build_joint_effort_summary(run_efforts),
        "joint_effort_by_sticker_class": {
            cls: _build_joint_effort_summary(rows)
            for cls, rows in class_run_efforts.items()
        },
    }


def format_postmortem_audits_text(
    reroll_boss_audit: Mapping[str, Any],
    combat_sell_attribution: Mapping[str, Any],
) -> str:
    """Format additive postmortem audit sections for CLI summary output."""
    lines: list[str] = []
    lines.append("RerollBoss audit (losing runs):")
    lines.append(
        f"  losing={reroll_boss_audit.get('total_losing_runs', 0)} "
        f"boss_losing={reroll_boss_audit.get('boss_losing_runs', 0)} "
        f"avail_known={reroll_boss_audit.get('availability_known_runs', 0)} "
        f"avail_unknown={reroll_boss_audit.get('availability_unknown_runs', 0)} "
        f"available={reroll_boss_audit.get('available_runs', 0)} "
        f"used={reroll_boss_audit.get('used_runs', 0)} "
        f"unused={reroll_boss_audit.get('unused_runs', 0)} "
        f"unused_rate={reroll_boss_audit.get('unused_rate')}"
    )
    by_boss = reroll_boss_audit.get("by_boss") or {}
    for boss_key, stats in by_boss.items():
        if not isinstance(stats, Mapping):
            continue
        lines.append(
            f"  boss={boss_key:<24} lost={stats.get('losing_runs', 0):>4} "
            f"avail={stats.get('available_runs', 0):>4} "
            f"used={stats.get('used_runs', 0):>4} "
            f"unused={stats.get('unused_runs', 0):>4} "
            f"unused_rate={stats.get('unused_rate')}"
        )
    if reroll_boss_audit.get("schema_note"):
        lines.append(f"  note: {reroll_boss_audit['schema_note']}")

    lines.append("Combat SellJoker attribution (non-Verdant-Leaf):")
    lines.append(
        f"  events={combat_sell_attribution.get('total_events', 0)} "
        f"runs={combat_sell_attribution.get('total_runs', 0)} "
        f"verdant_excluded={combat_sell_attribution.get('verdant_leaf_excluded', 0)} "
        f"with_blind_entry={combat_sell_attribution.get('events_with_blind_entry', 0)}"
    )
    lines.append(
        f"  by_sticker_class={combat_sell_attribution.get('by_sticker_class', {})}"
    )
    lines.append(
        f"  by_hands_left={combat_sell_attribution.get('by_hands_left', {})}"
    )
    lines.append(
        f"  by_ante_bucket={combat_sell_attribution.get('by_ante_bucket', {})}"
    )
    je = combat_sell_attribution.get("joint_effort_summary") or {}
    if isinstance(je, Mapping):
        lines.append(
            "  joint_effort "
            f"runs={je.get('runs', 0)} "
            f"ratio_mean={(je.get('final_blind_score_ratio') or {}).get('mean')} "
            f"eff_cur_mean={(je.get('final_hand_effort_current') or {}).get('mean')} "
            f"eff_ret_mean={(je.get('final_hand_effort_retained') or {}).get('mean')} "
            f"joker_drop_mean={(je.get('joker_count_drop') or {}).get('mean')} "
            f"joker_drop_gt0={(je.get('joker_count_drop') or {}).get('gt_0_count')}"
        )
    return "\n".join(lines)
