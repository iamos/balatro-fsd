"""Read-only postmortem snapshot sidecar helpers (jsonl.gz, v1 schema).

Physically separate from ExIt training NPZ/JSONL datasets. Records contain only
loss-episode public board snapshots, deterministic replay action history, and
diagnostic pwin-drop / cause-tag summaries. No model input or search path reads
these records.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

SCHEMA_POSTMORTEM = "postmortem_v1"
# Sealed holdout seeds must never be persisted into loss-episode diagnostic sidecars.
FORBIDDEN_POSTMORTEM_SEED_PREFIXES = ("SEALED_HOLDOUT", "GOLD_HOLDOUT")
CAUSE_TAGS = (
    "missed_lethal",
    "boss_counter",
    "scaling_deficit",
    "early_collapse",
    "unsolvable_blind",
    "other",
)
CAUSE_PRIORITY = (
    "early_collapse",
    "unsolvable_blind",
    "missed_lethal",
    "boss_counter",
    "scaling_deficit",
    "other",
)
ROUND_DISTANCE_BUCKETS = ("0", "1", "2-3", "4+", "no_timeline")
PHASE_BUCKETS = ("Combat", "Shop", "PackOpening", "BlindSelect", "Other")

ACTION_NAMES: dict[int, str] = {
    0: "select_blind",
    1: "skip_blind",
    2: "cash_out",
    3: "play_hand",
    4: "discard",
    5: "buy_shop",
    6: "buy_and_use",
    7: "buy_voucher",
    8: "buy_pack",
    9: "reroll_shop",
    10: "next_round",
    11: "pick_pack_item",
    12: "skip_pack",
    13: "sell_joker",
    14: "sell_consumable",
    15: "use_consumable",
    16: "reroll_boss",
}


def action_name(action_type: int) -> str:
    return ACTION_NAMES.get(int(action_type), f"action_{int(action_type)}")


def phase_bucket(phase: str) -> str:
    p = str(phase or "").strip().lower()
    if p in ("selecting_hand", "round_eval", "game_over", "combat"):
        return "Combat"
    if p == "shop":
        return "Shop"
    if p in ("pack_opening", "pack"):
        return "PackOpening"
    if p == "blind_select":
        return "BlindSelect"
    return "Other"


def round_distance_bucket(rounds_before_death: int | None) -> str:
    if rounds_before_death is None:
        return "no_timeline"
    d = max(0, int(rounds_before_death))
    if d == 0:
        return "0"
    if d == 1:
        return "1"
    if d <= 3:
        return "2-3"
    return "4+"


def is_forbidden_postmortem_seed(seed: str) -> bool:
    """Return True for sealed holdout seed namespaces that must not enter sidecars."""
    normalized = str(seed or "").strip().upper()
    return any(
        normalized.startswith(prefix)
        for prefix in FORBIDDEN_POSTMORTEM_SEED_PREFIXES
    )


def validate_postmortem_seed(seed: str) -> str:
    """Reject sealed holdout seeds while allowing benchmark/EXIT_TRAIN/TEST namespaces."""
    seed_s = str(seed)
    if is_forbidden_postmortem_seed(seed_s):
        raise ValueError(
            f"Refusing postmortem sidecar for sealed holdout seed {seed_s!r} "
            f"(forbidden prefixes: {FORBIDDEN_POSTMORTEM_SEED_PREFIXES})"
        )
    return seed_s


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _normalize_action(action: Mapping[str, Any]) -> dict[str, int]:
    return {
        "action_type": int(action.get("action_type", 0)),
        "entity_slot": int(action.get("entity_slot", 0)),
        "card_mask": int(action.get("card_mask", 0)) & 0xFFFFFFFF,
        "target_mask": int(action.get("target_mask", 0)) & 0xFFFFFFFF,
    }


def action_history_digest(action_history: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        [_normalize_action(a) for a in action_history],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_board_snapshot(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project canonical StateSnapshot JSON to the postmortem board snapshot."""
    raw = dict(raw or {})
    blind = raw.get("blind") if isinstance(raw.get("blind"), Mapping) else {}
    blind_key = str(blind.get("key") or raw.get("blind_key") or "") or None
    blind_name = str(blind.get("name") or raw.get("blind_name") or "") or None
    is_boss = bool(blind.get("is_boss")) if blind else bool(raw.get("is_boss"))
    if not is_boss and blind_key:
        is_boss = blind_key not in ("bl_small", "bl_big")
    score_achieved = _finite_float(raw.get("chips")) or 0.0
    score_required = _finite_float(raw.get("blind_chips"))
    if score_required is None and isinstance(blind, Mapping):
        score_required = _finite_float(blind.get("chips_required"))
    score_required = float(score_required or 0.0)
    score_ratio = (
        float(score_achieved / score_required) if score_required > 0.0 else 0.0
    )
    jokers: list[dict[str, Any]] = []
    raw_jokers = raw.get("jokers")
    if isinstance(raw_jokers, Sequence) and not isinstance(raw_jokers, (str, bytes)):
        for item in raw_jokers:
            if not isinstance(item, Mapping):
                continue
            jokers.append(
                {
                    "key": str(item.get("key", "")),
                    "name": str(item.get("name", "")),
                    "sell_cost": int(item.get("sell_cost", 0) or 0),
                    "edition": item.get("edition"),
                    "eternal": bool(item.get("eternal", False)),
                    "perishable": bool(item.get("perishable", False)),
                    "rental": bool(item.get("rental", False)),
                    "debuffed": bool(item.get("debuffed", False)),
                }
            )
    consumables: list[dict[str, Any]] = []
    raw_consumables = raw.get("consumables")
    if isinstance(raw_consumables, Sequence) and not isinstance(
        raw_consumables, (str, bytes)
    ):
        for item in raw_consumables:
            if not isinstance(item, Mapping):
                continue
            consumables.append(
                {
                    "key": str(item.get("key", "")),
                    "name": str(item.get("name", "")),
                    "set": str(item.get("set", "")),
                    "sell_cost": int(item.get("sell_cost", 0) or 0),
                }
            )
    hand: list[dict[str, Any]] = []
    raw_hand = raw.get("hand")
    if isinstance(raw_hand, Sequence) and not isinstance(raw_hand, (str, bytes)):
        for item in raw_hand:
            if not isinstance(item, Mapping):
                continue
            hand.append(
                {
                    "rank": item.get("rank"),
                    "suit": item.get("suit"),
                    "enhancement": item.get("enhancement"),
                    "edition": item.get("edition"),
                    "seal": item.get("seal"),
                    "debuffed": bool(item.get("debuffed", False)),
                    "base_chips": float(_finite_float(item.get("base_chips")) or 0.0),
                }
            )
    hand_levels: dict[str, int] = {}
    raw_hands = raw.get("poker_hands")
    if isinstance(raw_hands, Sequence) and not isinstance(raw_hands, (str, bytes)):
        for item in raw_hands:
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name", "") or "")
            if not name:
                continue
            try:
                hand_levels[name] = int(item.get("level", 0) or 0)
            except (TypeError, ValueError):
                hand_levels[name] = 0
    return {
        "ante": int(raw.get("ante", 0) or 0),
        "round": int(raw.get("round", 0) or 0),
        "blind_name": blind_name,
        "blind_key": blind_key,
        "is_boss": bool(is_boss),
        "score_achieved": float(score_achieved),
        "score_required": float(score_required),
        "score_ratio": round(float(score_ratio), 6),
        "dollars": int(raw.get("dollars", 0) or 0),
        "hands_left": int(raw.get("hands_left", 0) or 0),
        "discards_left": int(raw.get("discards_left", 0) or 0),
        "jokers": jokers,
        "consumables": consumables,
        "hand": hand,
        "hand_levels": hand_levels,
        "joker_slots": int(raw.get("joker_limit", 0) or 0),
        "consumable_slots": int(raw.get("consumable_limit", 0) or 0),
        "deck_remaining": int(raw.get("deck_remaining", 0) or 0),
        "deck_total": int(raw.get("deck_total", 0) or 0),
    }


def build_pwin_drop_timeline(
    trajectory: Sequence[Mapping[str, Any]],
    *,
    final_round: int,
    top_k: int = 3,
    action_history: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract top-k consecutive calibrated pwin drops for one lost episode."""
    points: list[dict[str, Any]] = []
    for idx, item in enumerate(trajectory):
        if not isinstance(item, Mapping):
            continue
        pwin = _finite_float(item.get("p_win"))
        if pwin is None:
            continue
        points.append(
            {
                "step": int(item.get("step", idx)),
                "phase": str(item.get("phase", "unknown")),
                "round": int(item.get("round", 0) or 0),
                "p_win": pwin,
                "action_type": (
                    int(item.get("action_type", 0) or 0)
                    if "action_type" in item
                    else int((action_history or [])[idx].get("action_type", 0))
                    if action_history is not None and idx < len(action_history)
                    else 0
                ),
            }
        )
    drops: list[dict[str, Any]] = []
    for a, b in zip(points, points[1:], strict=False):
        drop = a["p_win"] - b["p_win"]
        if drop <= 0.0:
            continue
        step = int(a["step"])
        rounds_before = max(0, int(final_round) - int(a["round"]))
        drops.append(
            {
                "step": step,
                "phase": a["phase"],
                "rounds_before_death": rounds_before,
                "action": action_name(a["action_type"]),
                "action_type": int(a["action_type"]),
                "p_win_before": round(float(a["p_win"]), 6),
                "p_win_after": round(float(b["p_win"]), 6),
                "delta_p_win": round(float(b["p_win"] - a["p_win"]), 6),
                "_drop": float(drop),
            }
        )
    drops.sort(key=lambda d: (-d["_drop"], d["step"]))
    out: list[dict[str, Any]] = []
    for item in drops[: max(0, int(top_k))]:
        item = dict(item)
        item.pop("_drop", None)
        out.append(item)
    return out


def classify_cause_tags(
    snapshot: Mapping[str, Any],
    timeline: Sequence[Mapping[str, Any]],
    *,
    unsolvable_blind: bool | None = None,
) -> tuple[list[str], str]:
    """Deterministic diagnostic cause tags from final snapshot + top drop event."""
    ante = int(snapshot.get("ante", 0) or 0)
    score_ratio = float(snapshot.get("score_ratio", 0.0) or 0.0)
    is_boss = bool(snapshot.get("is_boss", False))
    top = timeline[0] if timeline else None
    top_bucket = phase_bucket(top.get("phase", "")) if top else None
    top_drop = abs(float(top.get("delta_p_win", 0.0))) if top else 0.0
    tags: set[str] = set()
    if ante <= 3:
        tags.add("early_collapse")
    if is_boss:
        tags.add("boss_counter")
    if score_ratio >= 0.8 or (top_bucket == "Combat" and top_drop >= 0.20):
        tags.add("missed_lethal")
    if (ante >= 4 and score_ratio < 0.5) or top_bucket in (
        "Shop",
        "PackOpening",
        "BlindSelect",
    ):
        tags.add("scaling_deficit")
    if bool(unsolvable_blind):
        tags.add("unsolvable_blind")
    if not tags:
        tags.add("other")
    ordered = [tag for tag in CAUSE_TAGS if tag in tags]
    primary = next((tag for tag in CAUSE_PRIORITY if tag in tags), "other")
    return ordered, primary


def _normalize_entry_joker(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "key": str(item.get("key", "")),
        "name": str(item.get("name", "")),
        "edition": item.get("edition"),
        "eternal": bool(item.get("eternal", False)),
        "perishable": bool(item.get("perishable", False)),
        "rental": bool(item.get("rental", False)),
        "debuffed": bool(item.get("debuffed", False)),
        "chips_val": float(_finite_float(item.get("chips_val")) or 0.0),
        "mult_val": float(_finite_float(item.get("mult_val")) or 0.0),
        "x_mult_val": float(_finite_float(item.get("x_mult_val")) or 1.0),
        "is_scaling": bool(item.get("is_scaling", False)),
        "scaling_counter": float(_finite_float(item.get("scaling_counter")) or 0.0),
        "perish_tally": float(_finite_float(item.get("perish_tally")) or 0.0),
    }


def normalize_blind_entry(raw_entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw_entry, Mapping):
        return None
    jokers_raw = raw_entry.get("jokers")
    jokers = [
        _normalize_entry_joker(item)
        for item in (jokers_raw or [])
        if isinstance(item, Mapping)
    ]
    hands: list[dict[str, Any]] = []
    hands_raw = raw_entry.get("poker_hands")
    if isinstance(hands_raw, Sequence) and not isinstance(hands_raw, (str, bytes)):
        for item in hands_raw:
            if not isinstance(item, Mapping):
                continue
            hands.append(
                {
                    "name": str(item.get("name", "")),
                    "level": int(item.get("level", 0) or 0),
                    "chips": float(_finite_float(item.get("chips")) or 0.0),
                    "mult": float(_finite_float(item.get("mult")) or 0.0),
                    "played": int(item.get("played", 0) or 0),
                }
            )
    joker_count = raw_entry.get("joker_count")
    if joker_count is None:
        joker_count = len(jokers)
    return {
        "joker_count": int(joker_count),
        "jokers": jokers,
        "poker_hands": hands,
    }


def normalize_last_hand_entry(raw_entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw_entry, Mapping):
        return None
    jokers_raw = raw_entry.get("jokers")
    jokers = [
        _normalize_entry_joker(item)
        for item in (jokers_raw or [])
        if isinstance(item, Mapping)
    ]
    hand_raw = raw_entry.get("hand")
    hand: list[dict[str, Any]] = []
    if isinstance(hand_raw, Sequence) and not isinstance(hand_raw, (str, bytes)):
        for item in hand_raw:
            if not isinstance(item, Mapping):
                continue
            hand.append(
                {
                    "rank": item.get("rank"),
                    "suit": item.get("suit"),
                    "enhancement": item.get("enhancement"),
                    "edition": item.get("edition"),
                    "seal": item.get("seal"),
                    "debuffed": bool(item.get("debuffed", False)),
                }
            )
    return {
        "actual_score": _finite_float(raw_entry.get("actual_score")),
        "max_score_current": _finite_float(raw_entry.get("max_score_current")),
        "max_score_retained": _finite_float(raw_entry.get("max_score_retained")),
        "hand": hand,
        "jokers": jokers,
    }


def build_postmortem_record(
    *,
    seed: str,
    deck: str,
    stake: int,
    obs_version: str,
    max_steps: int,
    stop_on_win: bool,
    optimize_order: bool,
    action_history: Sequence[Mapping[str, Any]],
    trajectory: Sequence[Mapping[str, Any]],
    raw_snapshot: Mapping[str, Any],
    pwin_source: str = "p_win_prob",
    top_k: int = 3,
    back: str | None = None,
    unsolvable_blind: bool | None = None,
    solvable_blind: bool | None = None,
    solvability_probe: Mapping[str, Any] | None = None,
    blind_entry: Mapping[str, Any] | None = None,
    last_hand_entry: Mapping[str, Any] | None = None,
    final_blind_score_ratio: float | None = None,
    final_hand_effort_current: float | None = None,
    final_hand_effort_retained: float | None = None,
    joker_count_drop: int | None = None,
) -> dict[str, Any]:
    seed = validate_postmortem_seed(seed)
    actions = [_normalize_action(a) for a in action_history]
    snapshot = normalize_board_snapshot(raw_snapshot)
    timeline = build_pwin_drop_timeline(
        trajectory,
        final_round=int(snapshot["round"]),
        top_k=top_k,
        action_history=actions,
    )
    if solvability_probe is not None:
        if unsolvable_blind is None:
            unsolvable_blind = solvability_probe.get("unsolvable_blind")
        if solvable_blind is None:
            solvable_blind = solvability_probe.get("solvable_blind")
    if unsolvable_blind is True:
        solvability = "unsolvable_blind"
        solvable_blind = False
    elif solvable_blind is True or unsolvable_blind is False:
        solvability = "solvable_blind"
        solvable_blind = True
    else:
        solvability = "unknown"
    tags, primary = classify_cause_tags(
        snapshot, timeline, unsolvable_blind=bool(unsolvable_blind is True)
    )
    record: dict[str, Any] = {
        "schema": SCHEMA_POSTMORTEM,
        "seed": str(seed),
        "deck": str(deck),
        "back": back,
        "stake": int(stake),
        "obs_version": str(obs_version),
        "max_steps": int(max_steps),
        "stop_on_win": bool(stop_on_win),
        "optimize_order": bool(optimize_order),
        "action_count": len(actions),
        "action_history": actions,
        "snapshot": snapshot,
        "replay_key": {
            "seed": str(seed),
            "deck": str(deck),
            "back": back,
            "stake": int(stake),
            "action_history_sha256": action_history_digest(actions),
        },
        "cause_tags": tags,
        "primary_cause": primary,
        "pwin_drop_timeline": timeline,
        "pwin_source": str(pwin_source),
        "solvability": solvability,
        "unsolvable_blind": bool(unsolvable_blind) if unsolvable_blind is not None else None,
    }
    if solvability_probe is not None:
        record["solvability_probe"] = dict(solvability_probe)
    blind_entry_norm = normalize_blind_entry(blind_entry)
    last_hand_norm = normalize_last_hand_entry(last_hand_entry)
    if final_blind_score_ratio is None:
        ratio_raw = _finite_float(snapshot.get("score_ratio"))
        final_blind_score_ratio = (
            min(1.0, max(0.0, float(ratio_raw))) if ratio_raw is not None else 0.0
        )
    if joker_count_drop is None:
        if blind_entry_norm is not None:
            joker_count_drop = max(
                0,
                int(blind_entry_norm["joker_count"]) - len(snapshot["jokers"]),
            )
        else:
            joker_count_drop = 0
    record["final_blind_score_ratio"] = round(
        float(final_blind_score_ratio), 6
    )
    record["final_hand_effort_current"] = (
        round(float(final_hand_effort_current), 6)
        if final_hand_effort_current is not None
        and _finite_float(final_hand_effort_current) is not None
        else None
    )
    record["final_hand_effort_retained"] = (
        round(float(final_hand_effort_retained), 6)
        if final_hand_effort_retained is not None
        and _finite_float(final_hand_effort_retained) is not None
        else None
    )
    record["joker_count_drop"] = int(joker_count_drop)
    if blind_entry_norm is not None:
        record["blind_entry"] = blind_entry_norm
    if last_hand_norm is not None:
        record["last_hand_entry"] = last_hand_norm
    return record


def write_postmortem_record(handle: TextIO, record: Mapping[str, Any]) -> None:
    if "seed" in record:
        validate_postmortem_seed(str(record.get("seed", "")))
    handle.write(
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def load_postmortem_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"postmortem file not found: {p.name}")
    records: list[dict[str, Any]] = []
    last_line = 0
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                last_line = line_no
                text = line.strip()
                if not text:
                    continue
                try:
                    obj = json.loads(text)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"postmortem file {p.name} line {line_no}: invalid JSON: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"postmortem file {p.name} line {line_no}: line is not a "
                        f"JSON object (got {type(obj).__name__})"
                    )
                if obj.get("schema") != SCHEMA_POSTMORTEM:
                    raise ValueError(
                        f"postmortem file {p.name} line {line_no}: unsupported "
                        f"schema {obj.get('schema')!r}"
                    )
                records.append(obj)
    except UnicodeDecodeError as exc:
        line_ctx = f" line {last_line}:" if last_line > 0 else ""
        raise ValueError(
            f"postmortem file {p.name}:{line_ctx} corrupt or unreadable "
            f"gzip/JSONL: {type(exc).__name__}: {exc}"
        ) from exc
    except ValueError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile) as exc:
        line_ctx = f" line {last_line}:" if last_line > 0 else ""
        raise ValueError(
            f"postmortem file {p.name}:{line_ctx} corrupt or unreadable "
            f"gzip/JSONL: {type(exc).__name__}: {exc}"
        ) from exc
    return records


def summarize_postmortem(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ante_dist: Counter[str] = Counter()
    blind_dist: Counter[str] = Counter()
    boss_dist: Counter[str] = Counter()
    primary_dist: Counter[str] = Counter()
    tag_dist: Counter[str] = Counter()
    phase_dist: Counter[str] = Counter()
    round_dist: Counter[str] = Counter()
    cross_tab: Counter[str] = Counter()
    score_ratios: list[float] = []
    max_drops: list[float] = []
    no_timeline = 0
    solvability_dist: Counter[str] = Counter()
    final_ratio_values: list[float] = []
    effort_current_values: list[float] = []
    effort_retained_values: list[float] = []
    joker_drop_values: list[int] = []
    gap_cases: list[dict[str, Any]] = []
    for rec in records:
        snap = rec.get("snapshot") if isinstance(rec.get("snapshot"), Mapping) else {}
        solv = str(rec.get("solvability") or "")
        unsolvable_flag = rec.get("unsolvable_blind")
        if solv in ("solvable_blind", "unsolvable_blind"):
            solvability_dist[solv] += 1
        elif unsolvable_flag is True or "unsolvable_blind" in (rec.get("cause_tags") or []):
            solvability_dist["unsolvable_blind"] += 1
        elif unsolvable_flag is False:
            solvability_dist["solvable_blind"] += 1
        else:
            solvability_dist["unknown"] += 1
        ante_dist[str(int(snap.get("ante", 0) or 0))] += 1
        blind_name = str(snap.get("blind_name") or "Unknown")
        blind_dist[blind_name] += 1
        if bool(snap.get("is_boss", False)):
            boss_dist[blind_name] += 1
        primary = str(rec.get("primary_cause") or "other")
        primary_dist[primary] += 1
        for tag in rec.get("cause_tags") or []:
            tag_dist[str(tag)] += 1
        ratio = _finite_float(snap.get("score_ratio"))
        if ratio is not None:
            score_ratios.append(float(ratio))
        fr = _finite_float(rec.get("final_blind_score_ratio"))
        if fr is None and ratio is not None:
            fr = min(1.0, max(0.0, float(ratio)))
        if fr is not None:
            final_ratio_values.append(float(fr))
        ec = _finite_float(rec.get("final_hand_effort_current"))
        er = _finite_float(rec.get("final_hand_effort_retained"))
        if ec is not None:
            effort_current_values.append(float(ec))
        if er is not None:
            effort_retained_values.append(float(er))
        jd_raw = rec.get("joker_count_drop")
        if isinstance(jd_raw, (int, float)) and not isinstance(jd_raw, bool):
            joker_drop_values.append(int(jd_raw))
        if ec is not None and er is not None:
            lh = rec.get("last_hand_entry")
            lh_map = lh if isinstance(lh, Mapping) else {}
            gap_cases.append(
                {
                    "seed": str(rec.get("seed", "")),
                    "ante": int(snap.get("ante", 0) or 0),
                    "blind_name": str(snap.get("blind_name") or "Unknown"),
                    "final_hand_effort_current": round(float(ec), 6),
                    "final_hand_effort_retained": round(float(er), 6),
                    "gap_retained_minus_current": round(float(er) - float(ec), 6),
                    "joker_count_drop": int(
                        rec.get("joker_count_drop", 0) or 0
                    ),
                    "actual_last_hand_score": _finite_float(
                        lh_map.get("actual_score")
                    ),
                    "max_score_current": _finite_float(
                        lh_map.get("max_score_current")
                    ),
                    "max_score_retained": _finite_float(
                        lh_map.get("max_score_retained")
                    ),
                }
            )
        timeline = rec.get("pwin_drop_timeline")
        if isinstance(timeline, Sequence) and timeline:
            top = timeline[0] if isinstance(timeline[0], Mapping) else None
            if top is not None:
                pbucket = phase_bucket(str(top.get("phase", "")))
                rbucket = round_distance_bucket(
                    top.get("rounds_before_death")
                    if isinstance(top.get("rounds_before_death"), int)
                    else None
                )
                phase_dist[pbucket] += 1
                round_dist[rbucket] += 1
                cross_tab[f"{pbucket}|{rbucket}"] += 1
                drop = _finite_float(top.get("delta_p_win"))
                if drop is not None:
                    max_drops.append(abs(float(drop)))
                continue
        no_timeline += 1
        phase_dist["NoTimeline"] += 1
        round_dist["no_timeline"] += 1
    def _pct(counter: Counter[str], total: int) -> dict[str, dict[str, Any]]:
        return {
            key: {
                "count": int(count),
                "pct": round(100.0 * count / total, 2) if total else 0.0,
            }
            for key, count in sorted(counter.items())
        }
    def _dist(values: list[float], *, lt: float = 0.5) -> dict[str, Any]:
        if not values:
            return {
                "count": 0,
                "mean": None,
                "median": None,
                "lt_threshold": lt,
                "lt_count": 0,
                "lt_pct": 0.0,
                "min": None,
                "max": None,
            }
        vals = sorted(float(v) for v in values)
        m = len(vals)
        med = vals[m // 2] if (m % 2) else 0.5 * (vals[m // 2 - 1] + vals[m // 2])
        lt_count = sum(1 for v in vals if v < lt)
        return {
            "count": m,
            "mean": round(sum(vals) / m, 6),
            "median": round(float(med), 6),
            "lt_threshold": lt,
            "lt_count": int(lt_count),
            "lt_pct": round(100.0 * lt_count / m, 2),
            "min": round(vals[0], 6),
            "max": round(vals[-1], 6),
        }
    gap_cases.sort(
        key=lambda c: (
            -abs(float(c["gap_retained_minus_current"])),
            -float(c["gap_retained_minus_current"]),
            c["seed"],
        )
    )
    positive_gaps = [
        c for c in gap_cases if float(c["gap_retained_minus_current"]) > 1e-9
    ]
    negative_gaps = [
        c for c in gap_cases if float(c["gap_retained_minus_current"]) < -1e-9
    ]
    n = len(records)
    return {
        "total_lost": n,
        "ante_distribution": _pct(ante_dist, n),
        "blind_distribution": _pct(blind_dist, n),
        "boss_distribution": _pct(boss_dist, n),
        "primary_cause_distribution": {
            tag: {
                "count": int(primary_dist.get(tag, 0)),
                "pct": round(100.0 * primary_dist.get(tag, 0) / n, 2) if n else 0.0,
            }
            for tag in CAUSE_TAGS
        },
        "cause_tag_distribution": {
            tag: {
                "count": int(tag_dist.get(tag, 0)),
                "pct": round(100.0 * tag_dist.get(tag, 0) / n, 2) if n else 0.0,
            }
            for tag in CAUSE_TAGS
        },
        "max_drop_phase_distribution": {
            key: {
                "count": int(phase_dist.get(key, 0)),
                "pct": round(100.0 * phase_dist.get(key, 0) / n, 2) if n else 0.0,
            }
            for key in (*PHASE_BUCKETS, "NoTimeline")
            if phase_dist.get(key, 0) or key in PHASE_BUCKETS
        },
        "max_drop_round_distance_distribution": {
            key: {
                "count": int(round_dist.get(key, 0)),
                "pct": round(100.0 * round_dist.get(key, 0) / n, 2) if n else 0.0,
            }
            for key in ROUND_DISTANCE_BUCKETS
        },
        "phase_x_round_distance": {
            key: int(value) for key, value in sorted(cross_tab.items())
        },
        "solvability_distribution": {
            key: {
                "count": int(solvability_dist.get(key, 0)),
                "pct": round(100.0 * solvability_dist.get(key, 0) / n, 2)
                if n
                else 0.0,
            }
            for key in ("solvable_blind", "unsolvable_blind", "unknown")
        },
        "mean_score_ratio": round(sum(score_ratios) / len(score_ratios), 6)
        if score_ratios
        else None,
        "mean_max_drop": round(sum(max_drops) / len(max_drops), 6)
        if max_drops
        else None,
        "no_timeline_count": int(no_timeline),
        "final_blind_score_ratio_distribution": _dist(final_ratio_values),
        "final_hand_effort_current_distribution": _dist(effort_current_values),
        "final_hand_effort_retained_distribution": _dist(effort_retained_values),
        "joker_count_drop_distribution": {
            **_dist([float(v) for v in joker_drop_values], lt=0.5),
            "gt_0_count": int(sum(1 for v in joker_drop_values if v > 0)),
            "gt_0_pct": round(
                100.0 * sum(1 for v in joker_drop_values if v > 0) / len(joker_drop_values),
                2,
            )
            if joker_drop_values
            else 0.0,
        },
        "effort_gap_summary": {
            "paired_count": int(len(gap_cases)),
            "positive_gap_count": int(len(positive_gaps)),
            "positive_gap_pct": round(
                100.0 * len(positive_gaps) / max(1, len(gap_cases)), 2
            )
            if gap_cases
            else 0.0,
            "negative_gap_count": int(len(negative_gaps)),
            "mean_gap": round(
                sum(float(c["gap_retained_minus_current"]) for c in gap_cases)
                / max(1, len(gap_cases)),
                6,
            )
            if gap_cases
            else None,
        },
        "effort_gap_cases": gap_cases[:5],
    }


def format_summary_text(summary: Mapping[str, Any]) -> str:
    lines = [
        f"=== Postmortem Summary: lost_games={summary.get('total_lost')} "
        f"mean_score_ratio={summary.get('mean_score_ratio')} "
        f"no_timeline={summary.get('no_timeline_count')} ==="
    ]

    def _table(title: str, data: Mapping[str, Any]) -> None:
        lines.append(title)
        for key, val in data.items():
            if isinstance(val, Mapping):
                lines.append(
                    f"  {key:<28} {int(val.get('count', 0)):>5}  "
                    f"({float(val.get('pct', 0.0)):.1f}%)"
                )

    _table("Ante distribution:", summary.get("ante_distribution", {}))
    _table("Boss distribution (boss deaths only):", summary.get("boss_distribution", {}))
    _table("Primary cause distribution:", summary.get("primary_cause_distribution", {}))
    _table("Cause tag distribution (non-exclusive):", summary.get("cause_tag_distribution", {}))
    _table(
        "Solvability distribution (solvable combat leak vs unsolvable_blind):",
        summary.get("solvability_distribution", {}),
    )
    _table(
        "Max Delta-p_win drop phase distribution:",
        summary.get("max_drop_phase_distribution", {}),
    )
    _table(
        "Max Delta-p_win drop distance from death (rounds):",
        summary.get("max_drop_round_distance_distribution", {}),
    )
    cross = summary.get("phase_x_round_distance", {}) or {}
    if cross:
        lines.append("Phase x round-distance crosstab:")
        for key, count in cross.items():
            lines.append(f"  {key:<24} {int(count):>5}")
    lines.append("Physical effort metrics (offline diagnostics only):")
    for label, key in (
        ("final_blind_score_ratio", "final_blind_score_ratio_distribution"),
        ("final_hand_effort_current", "final_hand_effort_current_distribution"),
        ("final_hand_effort_retained", "final_hand_effort_retained_distribution"),
    ):
        dist = summary.get(key, {}) or {}
        lines.append(
            f"  {label:<30} mean={dist.get('mean')} median={dist.get('median')} "
            f"<0.5={dist.get('lt_pct', 0.0)}% "
            f"({int(dist.get('lt_count', 0))}/{int(dist.get('count', 0))})"
        )
    jd = summary.get("joker_count_drop_distribution", {}) or {}
    lines.append(
        f"  joker_count_drop               mean={jd.get('mean')} "
        f"median={jd.get('median')} >0={jd.get('gt_0_pct', 0.0)}% "
        f"({int(jd.get('gt_0_count', 0))}/{int(jd.get('count', 0))})"
    )
    gap = summary.get("effort_gap_summary", {}) or {}
    lines.append(
        f"  effort_gap(retained-current)   positive={gap.get('positive_gap_count')}"
        f"/{gap.get('paired_count')} ({gap.get('positive_gap_pct', 0.0)}%) "
        f"mean={gap.get('mean_gap')}"
    )
    for case in summary.get("effort_gap_cases", []) or []:
        lines.append(
            f"    gap_case seed={case.get('seed')} ante={case.get('ante')} "
            f"blind={case.get('blind_name')} "
            f"current={case.get('final_hand_effort_current')} "
            f"retained={case.get('final_hand_effort_retained')} "
            f"gap={case.get('gap_retained_minus_current')} "
            f"joker_drop={case.get('joker_count_drop')} "
            f"actual={case.get('actual_last_hand_score')} "
            f"max_cur={case.get('max_score_current')} "
            f"max_ret={case.get('max_score_retained')}"
        )
    return "\n".join(lines)


def format_single_record_text(record: Mapping[str, Any]) -> str:
    snap = record.get("snapshot", {}) if isinstance(record.get("snapshot"), Mapping) else {}
    lines = [
        f"=== Postmortem Episode: seed={record.get('seed')} index={record.get('_index')} ===",
        f"deck={record.get('deck')} stake={record.get('stake')} "
        f"obs_version={record.get('obs_version')} action_count={record.get('action_count')}",
        f"ante={snap.get('ante')} round={snap.get('round')} "
        f"blind={snap.get('blind_name')} ({snap.get('blind_key')}) boss={snap.get('is_boss')}",
        f"score={snap.get('score_achieved')}/{snap.get('score_required')} "
        f"ratio={snap.get('score_ratio')} dollars={snap.get('dollars')} "
        f"hands_left={snap.get('hands_left')} discards_left={snap.get('discards_left')}",
        "jokers=" + ", ".join(
            f"{j.get('name')}[{j.get('key')}]" for j in (snap.get("jokers") or [])
        ),
        "consumables=" + ", ".join(
            f"{c.get('name')}[{c.get('key')}]" for c in (snap.get("consumables") or [])
        ),
        "hand_levels=" + json.dumps(snap.get("hand_levels", {}), sort_keys=True),
        f"primary_cause={record.get('primary_cause')} cause_tags={record.get('cause_tags')} "
        f"solvability={record.get('solvability', 'unknown')}",
        f"final_blind_score_ratio={record.get('final_blind_score_ratio')} "
        f"final_hand_effort_current={record.get('final_hand_effort_current')} "
        f"final_hand_effort_retained={record.get('final_hand_effort_retained')} "
        f"joker_count_drop={record.get('joker_count_drop')}",
        f"last_hand_entry={json.dumps(record.get('last_hand_entry', {}), sort_keys=True)}",
        f"replay_key={json.dumps(record.get('replay_key', {}), sort_keys=True)}",
        "Top-3 p_win drops:",
    ]
    timeline = record.get("pwin_drop_timeline") or []
    if not timeline:
        lines.append("  (none)")
    lines.extend(
        f"  step={item.get('step')} phase={item.get('phase')} "
        f"rounds_before_death={item.get('rounds_before_death')} "
        f"action={item.get('action')}({item.get('action_type')}) "
        f"pwin {item.get('p_win_before')} -> {item.get('p_win_after')} "
        f"delta={item.get('delta_p_win')}"
        for item in timeline
    )
    actions = record.get("action_history") or []
    action_counts = Counter(
        action_name(int(a.get("action_type", 0))) for a in actions if isinstance(a, Mapping)
    )
    lines.append(
        "Action history summary: "
        + ", ".join(f"{k}={v}" for k, v in sorted(action_counts.items()))
    )
    lines.append(
        "Action history (first 20): "
        + json.dumps(actions[:20], ensure_ascii=False, separators=(",", ":"))
    )
    return "\n".join(lines)


def diff_postmortem(
    old_records: Sequence[Mapping[str, Any]],
    new_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    old_by_seed = {str(r.get("seed")): r for r in old_records}
    new_by_seed = {str(r.get("seed")): r for r in new_records}
    old_seeds = set(old_by_seed)
    new_seeds = set(new_by_seed)
    common = sorted(old_seeds & new_seeds)
    old_only = sorted(old_seeds - new_seeds)
    new_only = sorted(new_seeds - old_seeds)

    def _dist(records: Iterable[Mapping[str, Any]], key: str) -> Counter[str]:
        c: Counter[str] = Counter()
        for rec in records:
            if key == "boss":
                snap = rec.get("snapshot") if isinstance(rec.get("snapshot"), Mapping) else {}
                if bool(snap.get("is_boss", False)):
                    c[str(snap.get("blind_name") or "Unknown")] += 1
            elif key == "primary_cause":
                c[str(rec.get("primary_cause") or "other")] += 1
            elif key == "cause_tag":
                for tag in rec.get("cause_tags") or []:
                    c[str(tag)] += 1
            elif key == "ante":
                snap = rec.get("snapshot") if isinstance(rec.get("snapshot"), Mapping) else {}
                c[str(int(snap.get("ante", 0) or 0))] += 1
            elif key == "solvability":
                c[str(rec.get("solvability") or "unknown")] += 1
        return c

    def _delta_table(before: Counter[str], after: Counter[str]) -> dict[str, dict[str, int]]:
        keys = sorted(set(before) | set(after))
        return {
            k: {
                "old": int(before.get(k, 0)),
                "new": int(after.get(k, 0)),
                "delta": int(after.get(k, 0)) - int(before.get(k, 0)),
            }
            for k in keys
        }

    boss_delta = _delta_table(_dist(old_records, "boss"), _dist(new_records, "boss"))
    cause_delta = _delta_table(
        _dist(old_records, "primary_cause"), _dist(new_records, "primary_cause")
    )
    tag_delta = _delta_table(
        _dist(old_records, "cause_tag"), _dist(new_records, "cause_tag")
    )
    ante_delta = _delta_table(_dist(old_records, "ante"), _dist(new_records, "ante"))
    solvability_delta = _delta_table(
        _dist(old_records, "solvability"), _dist(new_records, "solvability")
    )
    still_lost = []
    for seed in common:
        old_rec = old_by_seed[seed]
        new_rec = new_by_seed[seed]
        still_lost.append(
            {
                "seed": seed,
                "old_primary": old_rec.get("primary_cause"),
                "new_primary": new_rec.get("primary_cause"),
                "old_ante": (old_rec.get("snapshot") or {}).get("ante")
                if isinstance(old_rec.get("snapshot"), Mapping)
                else None,
                "new_ante": (new_rec.get("snapshot") or {}).get("ante")
                if isinstance(new_rec.get("snapshot"), Mapping)
                else None,
                "old_boss": (old_rec.get("snapshot") or {}).get("blind_name")
                if isinstance(old_rec.get("snapshot"), Mapping)
                else None,
                "new_boss": (new_rec.get("snapshot") or {}).get("blind_name")
                if isinstance(new_rec.get("snapshot"), Mapping)
                else None,
            }
        )
    return {
        "old_total_lost": len(old_records),
        "new_total_lost": len(new_records),
        "common_seeds": len(common),
        "lost_before_only_improved": old_only,
        "lost_after_only_regressed": new_only,
        "improved_count": len(old_only),
        "regressed_count": len(new_only),
        "still_lost": still_lost,
        "boss_delta": boss_delta,
        "primary_cause_delta": cause_delta,
        "cause_tag_delta": tag_delta,
        "ante_delta": ante_delta,
        "solvability_delta": solvability_delta,
    }


def format_diff_text(diff: Mapping[str, Any]) -> str:
    lines = [
        "=== Postmortem Diff ===",
        f"lost: {diff.get('old_total_lost')} -> {diff.get('new_total_lost')} "
        f"(common={diff.get('common_seeds')}, improved={diff.get('improved_count')}, "
        f"regressed={diff.get('regressed_count')})",
    ]
    def _table(title: str, data: Mapping[str, Any]) -> None:
        lines.append(title)
        lines.append(f"  {'key':<28} {'old':>6} {'new':>6} {'delta':>7}")
        for key, vals in data.items():
            lines.append(
                f"  {key:<28} {int(vals.get('old', 0)):>6} "
                f"{int(vals.get('new', 0)):>6} {int(vals.get('delta', 0)):>+7d}"
            )
    _table("Boss loss delta:", diff.get("boss_delta", {}))
    _table("Primary cause delta:", diff.get("primary_cause_delta", {}))
    _table("Cause tag delta:", diff.get("cause_tag_delta", {}))
    _table("Solvability delta:", diff.get("solvability_delta", {}))
    _table("Ante loss delta:", diff.get("ante_delta", {}))
    if diff.get("lost_before_only_improved"):
        lines.append(
            "Improved (lost before, not lost after): "
            + ", ".join(str(s) for s in diff["lost_before_only_improved"][:20])
        )
    if diff.get("lost_after_only_regressed"):
        lines.append(
            "Regressed (lost after, not lost before): "
            + ", ".join(str(s) for s in diff["lost_after_only_regressed"][:20])
        )
    return "\n".join(lines)
