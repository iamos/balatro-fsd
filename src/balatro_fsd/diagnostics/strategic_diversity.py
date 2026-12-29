"""Read-only Strategic Diversity Scorecard for offline eval outputs.

Pure evaluation/monitoring helper (project goal #2: strategic diversity).  It
never feeds rewards, training, search, or promotion gates.  All metrics are
derived from public eval outputs (``results.student``) and degrade to explicit
``available=False`` sections when telemetry is absent (older eval JSON).

Sections:
  * ``winning_hands``: winning-hand-type distribution over won runs/games,
    normalized Shannon entropy (0..1, fixed 12-hand Balatro universe),
    ``top1_hand_share``, and the warn-only ``MONO_BUILD_WARN`` flag when
    ``top1_hand_share > 0.80``.
  * ``jokers``: unique jokers held/used across all games and in wins, top-10
    joker concentration (denominator = sum of ``seen_runs`` over joker keys),
    entropy and deterministic top-joker list.
  * ``consumables``: Spectral / Planet / Tarot offer-pick and pick-use rates
    plus average actions/uses per run from ``card_telemetry.consumables``.
  * ``spectator_quality``: combat sell-joker ratio reusing existing eval
    metrics (``missed_oneshot_audit`` / ``effort_summary``) unchanged.

``MONO_BUILD_WARN`` is stored in the scorecard-local ``diagnostic_flags`` list
only; it is never merged into the existing top-level eval ``diagnostic_flags``
or into any promotion gate input.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from balatro_fsd.bridge.player_view_centers import CENTER_KEY_TO_SET

SCORECARD_SCHEMA = "strategic_diversity_scorecard_v1"
MONO_BUILD_WARN = "MONO_BUILD_WARN"
MONO_BUILD_TOP1_THRESHOLD = 0.80
CONSUMABLE_GROUPS: tuple[str, ...] = ("Spectral", "Planet", "Tarot")

CANONICAL_HAND_TYPES: tuple[str, ...] = (
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
)
_HAND_ORDER = {name: idx for idx, name in enumerate(CANONICAL_HAND_TYPES)}
_HAND_ALIASES = {
    re.sub(r"[^a-z0-9]+", "", name.lower()): name for name in CANONICAL_HAND_TYPES
}
_KEY_TO_CONSUMABLE_GROUP: dict[str, str] = {
    key: set_name
    for key, set_name in CENTER_KEY_TO_SET.items()
    if set_name in CONSUMABLE_GROUPS
}


def shannon_entropy_bits(counts: Mapping[str, int]) -> float:
    values = [float(v) for v in counts.values() if v > 0]
    total = sum(values)
    if total <= 0.0:
        return 0.0
    out = 0.0
    for value in values:
        p = value / total
        out -= p * math.log2(p)
    return float(out)


def _ratio(num: float, den: float, *, ndigits: int = 6) -> float | None:
    if den <= 0.0:
        return None
    return round(float(num) / float(den), ndigits)


def _as_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        f = float(value)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(f) or f <= 0:
        return 0
    return int(f)


def canonical_hand_type(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    slug = re.sub(r"[^a-z0-9]+", "", text.lower())
    return _HAND_ALIASES.get(slug, text)


def _add_hand_counts(dst: Counter[str], source: Any) -> int:
    added = 0
    if isinstance(source, Mapping):
        for raw_name, raw_count in source.items():
            name = canonical_hand_type(raw_name)
            count = _as_count(raw_count)
            if name is None or count <= 0:
                continue
            dst[name] += count
            added += count
    elif isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
        for raw_name in source:
            name = canonical_hand_type(raw_name)
            if name is None:
                continue
            dst[name] += 1
            added += 1
    return added


_HAND_SOURCE_KEYS: tuple[str, ...] = (
    "won_hand_type_counts",
    "winning_hand_type_counts",
    "winning_hand_types",
)


def _run_hand_fields(record: Mapping[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for key in (
        "won_hand_type_counts",
        "winning_hand_type_counts",
        "winning_hand_types",
        "hand_type_counts",
        "hand_types",
        "played_hand_types",
    ):
        if key in record:
            _add_hand_counts(counts, record.get(key))
    for list_key in ("hands", "trajectory"):
        events = record.get(list_key)
        if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
            continue
        for event in events:
            if isinstance(event, Mapping):
                _add_hand_counts(counts, event.get("hand_type"))
            else:
                _add_hand_counts(counts, event)
    return counts


def _collect_hand_counts_from_records(
    records: Any,
) -> tuple[Counter[str], int]:
    counts: Counter[str] = Counter()
    covered = 0
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        return counts, covered
    for record in records:
        if not isinstance(record, Mapping) or not bool(record.get("won")):
            continue
        run_counts = _run_hand_fields(record)
        if run_counts:
            counts.update(run_counts)
            covered += 1
    return counts, covered


def _extract_winning_hand_counts(
    student: Mapping[str, Any],
) -> tuple[Counter[str], str | None, int | None]:
    for key in _HAND_SOURCE_KEYS:
        if key in student and student.get(key):
            direct: Counter[str] = Counter()
            if _add_hand_counts(direct, student.get(key)) > 0:
                return direct, f"top_level.{key}", None
    telemetry = student.get("hand_telemetry")
    if isinstance(telemetry, Mapping):
        for key in _HAND_SOURCE_KEYS:
            if key in telemetry and telemetry.get(key):
                direct = Counter()
                if _add_hand_counts(direct, telemetry.get(key)) > 0:
                    return direct, f"hand_telemetry.{key}", None
    outcomes = student.get("outcomes")
    counts, covered = _collect_hand_counts_from_records(outcomes)
    if counts:
        return counts, "outcomes", covered
    trajectories = student.get("trajectories")
    counts, covered = _collect_hand_counts_from_records(trajectories)
    if counts:
        return counts, "trajectories", covered
    return Counter(), None, 0


def _summarize_winning_hands(student: Mapping[str, Any]) -> dict[str, Any]:
    counts, source, covered = _extract_winning_hand_counts(student)
    total = int(sum(counts.values()))
    if total <= 0:
        return {
            "available": False,
            "source": source,
            "total_hands": 0,
            "won_runs_with_hand_telemetry": covered,
            "counts": {},
            "shares": {},
            "normalized_entropy": None,
            "shannon_entropy_bits": None,
            "n_categories_observed": 0,
            "n_categories_universe": len(CANONICAL_HAND_TYPES),
            "top1_hand_type": None,
            "top1_hand_share": None,
            "mono_build_warn": False,
        }
    ordered_names = sorted(
        counts,
        key=lambda name: (_HAND_ORDER.get(name, len(CANONICAL_HAND_TYPES)), name),
    )
    ordered_counts = {name: int(counts[name]) for name in ordered_names}
    shares = {name: round(int(counts[name]) / total, 6) for name in ordered_names}
    ranked = sorted(ordered_names, key=lambda name: (-int(counts[name]), name))
    top_name = ranked[0]
    top_share = round(int(counts[top_name]) / total, 6)
    entropy_bits = shannon_entropy_bits(ordered_counts)
    max_bits = math.log2(len(CANONICAL_HAND_TYPES))
    normalized_entropy = (
        round(entropy_bits / max_bits, 6) if max_bits > 0.0 else 0.0
    )
    warn = bool(int(counts[top_name]) / total > MONO_BUILD_TOP1_THRESHOLD)
    return {
        "available": True,
        "source": source,
        "total_hands": total,
        "won_runs_with_hand_telemetry": covered,
        "counts": ordered_counts,
        "shares": shares,
        "normalized_entropy": normalized_entropy,
        "shannon_entropy_bits": round(entropy_bits, 6),
        "n_categories_observed": int(len(ordered_counts)),
        "n_categories_universe": len(CANONICAL_HAND_TYPES),
        "top1_hand_type": top_name,
        "top1_hand_share": top_share,
        "mono_build_warn": warn,
    }


def _entry_name(key: str, entry: Mapping[str, Any]) -> str:
    raw = entry.get("name")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return key


def _summarize_jokers(student: Mapping[str, Any]) -> dict[str, Any]:
    telemetry = student.get("card_telemetry")
    jokers = telemetry.get("jokers") if isinstance(telemetry, Mapping) else None
    if not isinstance(jokers, Mapping):
        return {
            "available": False,
            "denominator": "sum(seen_runs) over joker keys",
            "unique_jokers_used": None,
            "unique_jokers_in_wins": None,
            "joker_kinds_total": None,
            "total_joker_run_holdings": None,
            "top1_joker_share": None,
            "top10_joker_share": None,
            "joker_entropy_bits": None,
            "joker_normalized_entropy": None,
            "top_jokers": [],
        }
    rows: list[dict[str, Any]] = []
    seen_counts: dict[str, int] = {}
    for raw_key, raw_entry in jokers.items():
        if not isinstance(raw_key, str) or not isinstance(raw_entry, Mapping):
            continue
        seen_runs = _as_count(raw_entry.get("seen_runs"))
        win_runs = _as_count(raw_entry.get("win_runs"))
        picks = _as_count(raw_entry.get("picks"))
        used = _as_count(raw_entry.get("used"))
        offers = _as_count(raw_entry.get("offers"))
        rows.append(
            {
                "key": raw_key,
                "name": _entry_name(raw_key, raw_entry),
                "seen_runs": seen_runs,
                "win_runs": win_runs,
                "picks": picks,
                "used": used,
                "offers": offers,
            }
        )
        if seen_runs > 0:
            seen_counts[raw_key] = seen_runs
    total_holdings = int(sum(seen_counts.values()))
    unique_used = sum(
        1
        for row in rows
        if row["seen_runs"] > 0 or row["picks"] > 0 or row["used"] > 0
    )
    unique_in_wins = sum(1 for row in rows if row["win_runs"] > 0)
    rows.sort(key=lambda row: (-row["seen_runs"], row["key"]))
    top10_count = int(sum(row["seen_runs"] for row in rows[:10]))
    top1_count = int(rows[0]["seen_runs"]) if rows else 0
    entropy_bits = shannon_entropy_bits(seen_counts)
    n_seen_kinds = len(seen_counts)
    max_bits = math.log2(n_seen_kinds) if n_seen_kinds > 1 else 0.0
    norm_ent = round(entropy_bits / max_bits, 6) if max_bits > 0.0 else 0.0
    top_jokers = [
        {
            **row,
            "share": (
                round(row["seen_runs"] / total_holdings, 6)
                if total_holdings > 0
                else 0.0
            ),
        }
        for row in rows[:10]
    ]
    return {
        "available": True,
        "denominator": "sum(seen_runs) over joker keys",
        "unique_jokers_used": int(unique_used),
        "unique_jokers_in_wins": int(unique_in_wins),
        "joker_kinds_total": int(len(rows)),
        "total_joker_run_holdings": total_holdings,
        "top1_joker_share": (
            round(top1_count / total_holdings, 6) if total_holdings > 0 else 0.0
        ),
        "top10_joker_share": (
            round(top10_count / total_holdings, 6) if total_holdings > 0 else 0.0
        ),
        "joker_entropy_bits": round(entropy_bits, 6),
        "joker_normalized_entropy": norm_ent,
        "top_jokers": top_jokers,
    }


def _empty_consumable_group(*, available: bool) -> dict[str, Any]:
    if not available:
        return {
            "available": False,
            "offers": None,
            "picks": None,
            "used": None,
            "unique_cards_picked": None,
            "unique_cards_used": None,
            "offer_pick_rate_pct": None,
            "use_rate_pct": None,
            "avg_picks_per_run": None,
            "avg_uses_per_run": None,
            "avg_actions_per_run": None,
        }
    return {
        "available": True,
        "offers": 0,
        "picks": 0,
        "used": 0,
        "unique_cards_picked": 0,
        "unique_cards_used": 0,
        "offer_pick_rate_pct": None,
        "use_rate_pct": None,
        "avg_picks_per_run": None,
        "avg_uses_per_run": None,
        "avg_actions_per_run": None,
    }


def _summarize_consumables(
    student: Mapping[str, Any], games: int | None
) -> dict[str, Any]:
    telemetry = student.get("card_telemetry")
    consumables = (
        telemetry.get("consumables") if isinstance(telemetry, Mapping) else None
    )
    available = isinstance(consumables, Mapping)
    groups: dict[str, dict[str, Any]] = {
        name: _empty_consumable_group(available=available)
        for name in CONSUMABLE_GROUPS
    }
    if not available:
        return {
            "available": False,
            "source": None,
            "games": games,
            "unclassified_keys": None,
            "groups": groups,
        }
    assert isinstance(consumables, Mapping)
    used_sets: dict[str, set[str]] = {name: set() for name in CONSUMABLE_GROUPS}
    picked_sets: dict[str, set[str]] = {name: set() for name in CONSUMABLE_GROUPS}
    unclassified = 0
    for raw_key, raw_entry in consumables.items():
        if not isinstance(raw_key, str) or not isinstance(raw_entry, Mapping):
            continue
        group = _KEY_TO_CONSUMABLE_GROUP.get(raw_key)
        if group is None:
            entry_set = raw_entry.get("set")
            if isinstance(entry_set, str) and entry_set in CONSUMABLE_GROUPS:
                group = entry_set
        if group is None:
            unclassified += 1
            continue
        bucket = groups[group]
        offers = _as_count(raw_entry.get("offers"))
        picks = _as_count(raw_entry.get("picks"))
        used = _as_count(raw_entry.get("used"))
        bucket["offers"] = int(bucket["offers"]) + offers
        bucket["picks"] = int(bucket["picks"]) + picks
        bucket["used"] = int(bucket["used"]) + used
        if picks > 0:
            picked_sets[group].add(raw_key)
        if used > 0:
            used_sets[group].add(raw_key)
    for group in CONSUMABLE_GROUPS:
        bucket = groups[group]
        offers = int(bucket["offers"])
        picks = int(bucket["picks"])
        used = int(bucket["used"])
        bucket["unique_cards_picked"] = len(picked_sets[group])
        bucket["unique_cards_used"] = len(used_sets[group])
        bucket["offer_pick_rate_pct"] = (
            round(100.0 * picks / offers, 3) if offers > 0 else None
        )
        bucket["use_rate_pct"] = (
            round(100.0 * used / picks, 3) if picks > 0 else None
        )
        bucket["avg_picks_per_run"] = _ratio(picks, games) if games else None
        bucket["avg_uses_per_run"] = _ratio(used, games) if games else None
        bucket["avg_actions_per_run"] = (
            _ratio(picks + used, games) if games else None
        )
    return {
        "available": True,
        "source": "card_telemetry.consumables",
        "games": games,
        "unclassified_keys": unclassified,
        "groups": groups,
    }


def _resolve_games(student: Mapping[str, Any]) -> int | None:
    games = _as_count(student.get("games"))
    if games > 0:
        return games
    outcomes = student.get("outcomes")
    if isinstance(outcomes, Sequence) and not isinstance(outcomes, (str, bytes)):
        return int(len(outcomes)) if outcomes else None
    return None


def _summarize_spectator_quality(
    student: Mapping[str, Any], games: int | None
) -> dict[str, Any]:
    runs: int | None = None
    events: int | None = None
    source: str | None = None
    audit = student.get("missed_oneshot_audit")
    if isinstance(audit, Mapping) and (
        "combat_sell_joker_runs" in audit or "combat_sell_joker_count" in audit
    ):
        runs = _as_count(audit.get("combat_sell_joker_runs"))
        events = _as_count(audit.get("combat_sell_joker_count"))
        source = "missed_oneshot_audit"
    else:
        effort = student.get("effort_summary")
        if isinstance(effort, Mapping) and (
            "csell_runs" in effort or "csell_events" in effort
        ):
            runs = _as_count(effort.get("csell_runs"))
            events = _as_count(effort.get("csell_events"))
            source = "effort_summary"
        elif "combat_sell_joker_runs" in student or "combat_sell_joker_count" in student:
            runs = _as_count(student.get("combat_sell_joker_runs"))
            events = _as_count(student.get("combat_sell_joker_count"))
            source = "top_level"
    if source is None or runs is None or events is None:
        return {
            "available": False,
            "source": None,
            "runs_with_combat_sell": None,
            "combat_sell_events": None,
            "total_runs": games,
            "combat_sell_run_ratio": None,
            "combat_sell_run_pct": None,
        }
    ratio = _ratio(runs, max(1, games)) if games is not None else None
    return {
        "available": True,
        "source": source,
        "runs_with_combat_sell": int(runs),
        "combat_sell_events": int(events),
        "total_runs": games,
        "combat_sell_run_ratio": ratio,
        "combat_sell_run_pct": (
            round(100.0 * ratio, 2) if ratio is not None else None
        ),
    }


def compute_strategic_diversity_scorecard(
    student: Mapping[str, Any] | None,
) -> dict[str, Any]:
    payload: Mapping[str, Any] = student if isinstance(student, Mapping) else {}
    games = _resolve_games(payload)
    winning_hands = _summarize_winning_hands(payload)
    jokers = _summarize_jokers(payload)
    consumables = _summarize_consumables(payload, games)
    spectator = _summarize_spectator_quality(payload, games)
    flags: list[str] = []
    if winning_hands.get("mono_build_warn"):
        flags.append(MONO_BUILD_WARN)
    available = bool(
        winning_hands.get("available")
        or jokers.get("available")
        or consumables.get("available")
        or spectator.get("available")
    )
    return {
        "schema": SCORECARD_SCHEMA,
        "available": available,
        "warn_only": True,
        "diagnostic_flags": flags,
        "mono_build_warn": bool(winning_hands.get("mono_build_warn")),
        "thresholds": {"mono_build_top1_share": MONO_BUILD_TOP1_THRESHOLD},
        "winning_hands": winning_hands,
        "jokers": jokers,
        "consumables": consumables,
        "spectator_quality": spectator,
    }


def _unwrap_student(payload: Any) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    results = payload.get("results")
    if isinstance(results, Mapping):
        student = results.get("student")
        if isinstance(student, Mapping):
            return student
    return payload


def extract_strategic_diversity_scorecard(payload: Any) -> dict[str, Any]:
    """Return scorecard from eval JSON payload, computing fallback if absent."""
    student = _unwrap_student(payload)
    existing = student.get("strategic_diversity")
    if isinstance(existing, Mapping):
        return dict(existing)
    return compute_strategic_diversity_scorecard(student)


def _merge_card_telemetry(
    payloads: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    numeric_keys = ("offers", "picks", "seen_runs", "win_runs", "used")
    for student in payloads:
        telemetry = student.get("card_telemetry")
        if not isinstance(telemetry, Mapping):
            continue
        for section in ("jokers", "consumables"):
            entries = telemetry.get(section)
            if not isinstance(entries, Mapping):
                continue
            section_out = merged.setdefault(section, {})
            for key, raw in entries.items():
                if not isinstance(key, str) or not isinstance(raw, Mapping):
                    continue
                dst = section_out.setdefault(key, {})
                if not dst.get("name") and isinstance(raw.get("name"), str):
                    dst["name"] = raw["name"]
                for field in numeric_keys:
                    dst[field] = int(dst.get(field, 0)) + _as_count(raw.get(field))
    return merged if merged else None


def merge_strategic_diversity_inputs(
    payloads: Sequence[Any],
) -> dict[str, Any]:
    """Combine raw eval student payloads into one scorecard input dict."""
    students = [_unwrap_student(p) for p in payloads]
    merged: dict[str, Any] = {}
    total_games = sum(_as_count(s.get("games")) for s in students)
    if total_games > 0:
        merged["games"] = total_games
    outcomes: list[Any] = []
    for student in students:
        raw_outcomes = student.get("outcomes")
        if isinstance(raw_outcomes, Sequence) and not isinstance(
            raw_outcomes, (str, bytes)
        ):
            outcomes.extend(raw_outcomes)
    if outcomes:
        merged["outcomes"] = outcomes
    telemetry = _merge_card_telemetry(students)
    if telemetry is not None:
        merged["card_telemetry"] = telemetry
    hand_counts: Counter[str] = Counter()
    direct_hands_mapping: dict[str, int] = {}
    for student in students:
        for key in ("won_hand_type_counts", "winning_hand_type_counts"):
            value = student.get(key)
            if isinstance(value, Mapping):
                tmp: Counter[str] = Counter()
                _add_hand_counts(tmp, value)
                hand_counts.update(tmp)
        if isinstance(student.get("winning_hand_types"), Sequence) and not isinstance(
            student.get("winning_hand_types"), (str, bytes)
        ):
            _add_hand_counts(hand_counts, student.get("winning_hand_types"))
        ht = student.get("hand_telemetry")
        if isinstance(ht, Mapping):
            for key in _HAND_SOURCE_KEYS:
                if key in ht:
                    _add_hand_counts(hand_counts, ht.get(key))
    if hand_counts:
        direct_hands_mapping = {
            name: int(count) for name, count in sorted(hand_counts.items())
        }
        merged["winning_hand_type_counts"] = direct_hands_mapping
    csell_runs = 0
    csell_events = 0
    has_csell = False
    for student in students:
        audit = student.get("missed_oneshot_audit")
        if isinstance(audit, Mapping) and (
            "combat_sell_joker_runs" in audit or "combat_sell_joker_count" in audit
        ):
            csell_runs += _as_count(audit.get("combat_sell_joker_runs"))
            csell_events += _as_count(audit.get("combat_sell_joker_count"))
            has_csell = True
            continue
        effort = student.get("effort_summary")
        if isinstance(effort, Mapping) and (
            "csell_runs" in effort or "csell_events" in effort
        ):
            csell_runs += _as_count(effort.get("csell_runs"))
            csell_events += _as_count(effort.get("csell_events"))
            has_csell = True
    if has_csell:
        merged["missed_oneshot_audit"] = {
            "combat_sell_joker_runs": int(csell_runs),
            "combat_sell_joker_count": int(csell_events),
        }
    return merged


def combine_strategic_diversity_payloads(
    payloads: Sequence[Any],
) -> dict[str, Any]:
    return compute_strategic_diversity_scorecard(
        merge_strategic_diversity_inputs(payloads)
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def render_strategic_diversity_markdown(scorecard: Mapping[str, Any]) -> list[str]:
    """Render scorecard as additive Markdown section lines (deterministic)."""
    sd = scorecard if isinstance(scorecard, Mapping) else {}
    hands = sd.get("winning_hands") if isinstance(sd.get("winning_hands"), Mapping) else {}
    jokers = sd.get("jokers") if isinstance(sd.get("jokers"), Mapping) else {}
    cons = sd.get("consumables") if isinstance(sd.get("consumables"), Mapping) else {}
    groups = cons.get("groups") if isinstance(cons.get("groups"), Mapping) else {}
    spec = (
        sd.get("spectator_quality")
        if isinstance(sd.get("spectator_quality"), Mapping)
        else {}
    )
    flags = sd.get("diagnostic_flags")
    flag_list = [str(flag) for flag in flags] if isinstance(flags, list) else []
    lines = [
        "## Strategic Diversity Scorecard",
        "",
        "| Section | Metric | Value |",
        "|---|---|---:|",
        f"| Winning hands | available | {_fmt(hands.get('available'))} |",
        f"| Winning hands | total_hands | {_fmt(hands.get('total_hands'))} |",
        f"| Winning hands | normalized_entropy | {_fmt(hands.get('normalized_entropy'))} |",
        f"| Winning hands | top1_hand_type | {_fmt(hands.get('top1_hand_type'))} |",
        f"| Winning hands | top1_hand_share | {_fmt(hands.get('top1_hand_share'))} |",
        f"| Jokers | available | {_fmt(jokers.get('available'))} |",
        f"| Jokers | unique_jokers_used | {_fmt(jokers.get('unique_jokers_used'))} |",
        f"| Jokers | unique_jokers_in_wins | {_fmt(jokers.get('unique_jokers_in_wins'))} |",
        f"| Jokers | top10_joker_share | {_fmt(jokers.get('top10_joker_share'))} |",
        f"| Jokers | joker_entropy_bits | {_fmt(jokers.get('joker_entropy_bits'))} |",
    ]
    for group in CONSUMABLE_GROUPS:
        bucket = groups.get(group) if isinstance(groups.get(group), Mapping) else {}
        lines.append(
            f"| Consumables:{group} | available | {_fmt(bucket.get('available'))} |"
        )
        lines.append(
            f"| Consumables:{group} | offer_pick_rate_pct | "
            f"{_fmt(bucket.get('offer_pick_rate_pct'))} |"
        )
        lines.append(
            f"| Consumables:{group} | use_rate_pct | "
            f"{_fmt(bucket.get('use_rate_pct'))} |"
        )
        lines.append(
            f"| Consumables:{group} | avg_uses_per_run | "
            f"{_fmt(bucket.get('avg_uses_per_run'))} |"
        )
        lines.append(
            f"| Consumables:{group} | avg_actions_per_run | "
            f"{_fmt(bucket.get('avg_actions_per_run'))} |"
        )
    lines.extend(
        [
            f"| Spectator quality | available | {_fmt(spec.get('available'))} |",
            "| Spectator quality | runs_with_combat_sell | "
            f"{_fmt(spec.get('runs_with_combat_sell'))} |",
            f"| Spectator quality | total_runs | {_fmt(spec.get('total_runs'))} |",
            "| Spectator quality | combat_sell_run_ratio | "
            f"{_fmt(spec.get('combat_sell_run_ratio'))} |",
            "",
        ]
    )
    if MONO_BUILD_WARN in flag_list:
        lines.append(
            f"> **Warn-only: {MONO_BUILD_WARN}** — winning-hand top1 share "
            f"({_fmt(hands.get('top1_hand_share'))}) > "
            f"{MONO_BUILD_TOP1_THRESHOLD}; diagnostic only, never blocks promotion."
        )
    else:
        lines.append(
            "> Diagnostic flags: none. Scorecard is warn-only and never enters "
            "promotion gates."
        )
    return lines
