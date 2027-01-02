"""Pure-Python public-state Balatro combat scoring & subset physics.

Stdlib-only mirror of the pure-physics paths in:
- ``crates/balatro-solver/src/combat.rs`` (PlaySubset enumeration & 10-dim features)
- ``crates/balatro-infer/src/discard_subsets.rs`` (DiscardSubset enumeration & 10-dim features)
- ``crates/balatro-core/src/physics_summary.rs`` (64-dim physics_summary)
- ``crates/balatro-infer/src/hybrid_env/single.rs`` (build_physics_summary)

Zero strategy heuristics and zero hidden state: reads only public ``StateSnapshot`` and
``ActionMask`` fields. Used by ``TokenTransformerPolicy`` when Rust ``_native`` subset or
physics buffers are not supplied (e.g. Windows 11 live BalatroBot inference).
"""

from __future__ import annotations

import itertools
import json
import math
import struct
from typing import Any

from balatro_fsd.strategy.mask_math import indices_to_bitmask as _subset_mask
from balatro_fsd.strategy.physics_formulas import HAND_NAME_TO_ID as _HAND_NAME_TO_ID
from balatro_fsd.strategy.physics_formulas import (
    POKER_HAND_NAMES,
    blue_joker_chips_per_card,
    half_joker_extra,
    mystic_summit_extra,
    odd_todd_chips_per_card,
)
from balatro_fsd.strategy.physics_formulas import RANK_NOMINAL_CHIPS as _RANK_NOMINAL_CHIPS

SUBSET_MAX: int = 256
SUBSET_FEAT_DIM: int = 10
PHYSICS_SUMMARY_DIM: int = 64

_FALLBACK_CHIPS: tuple[float, ...] = (
    160.0,
    140.0,
    120.0,
    100.0,
    60.0,
    40.0,
    35.0,
    30.0,
    30.0,
    20.0,
    10.0,
    5.0,
)
_FALLBACK_MULT: tuple[float, ...] = (
    16.0,
    14.0,
    12.0,
    8.0,
    7.0,
    4.0,
    4.0,
    4.0,
    3.0,
    2.0,
    2.0,
    1.0,
)

_RANK_NUM: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "Jack": 11,
    "Queen": 12,
    "King": 13,
    "Ace": 14,
}
_SUIT_CODE_0: dict[str, int] = {
    "Hearts": 0,
    "Diamonds": 1,
    "Clubs": 2,
    "Spades": 3,
}
_SUIT_ID_1: dict[str, int] = {
    "Hearts": 1,
    "Diamonds": 2,
    "Clubs": 3,
    "Spades": 4,
}

# Canonical Uncommon joker keys (rarity == 2) extracted verbatim from
# vendor/jackdaw-balatro/crates/jackdaw-data/src/generated.rs (64 jokers).
_UNCOMMON_JOKER_KEYS: frozenset[str] = frozenset(
    {
        "j_stencil",
        "j_four_fingers",
        "j_mime",
        "j_ceremonial",
        "j_marble",
        "j_loyalty_card",
        "j_dusk",
        "j_fibonacci",
        "j_steel_joker",
        "j_hack",
        "j_pareidolia",
        "j_space",
        "j_burglar",
        "j_blackboard",
        "j_sixth_sense",
        "j_constellation",
        "j_hiker",
        "j_card_sharp",
        "j_madness",
        "j_seance",
        "j_vampire",
        "j_shortcut",
        "j_hologram",
        "j_cloud_9",
        "j_rocket",
        "j_midas_mask",
        "j_luchador",
        "j_gift",
        "j_turtle_bean",
        "j_erosion",
        "j_to_the_moon",
        "j_stone",
        "j_lucky_cat",
        "j_bull",
        "j_diet_cola",
        "j_trading",
        "j_flash",
        "j_trousers",
        "j_ramen",
        "j_selzer",
        "j_castle",
        "j_mr_bones",
        "j_acrobat",
        "j_sock_and_buskin",
        "j_troubadour",
        "j_certificate",
        "j_smeared",
        "j_throwback",
        "j_rough_gem",
        "j_bloodstone",
        "j_arrowhead",
        "j_onyx_agate",
        "j_glass",
        "j_ring_master",
        "j_flower_pot",
        "j_merry_andy",
        "j_oops",
        "j_idol",
        "j_seeing_double",
        "j_matador",
        "j_satellite",
        "j_cartomancer",
        "j_astronomer",
        "j_bootstraps",
    }
)
_BASEBALL_CARD_DEFAULT_XMULT: float = 1.5
_EDITION_FOIL_CHIPS: float = 50.0
_EDITION_HOLO_MULT: float = 10.0
_EDITION_POLYCHROME_XMULT: float = 1.5
_EDITION_EPS: float = 1e-9
_LUCKY_CARD_MULT: float = 20.0
_LUCKY_CARD_DENOM: float = 5.0
_COPIER_JOKER_KEYS: frozenset[str] = frozenset({"j_blueprint", "j_brainstorm"})
_FACE_RANKS: frozenset[str] = frozenset({"Jack", "Queen", "King"})
_HACK_RANKS: frozenset[str] = frozenset({"2", "3", "4", "5"})


def _is_joker_active(joker: dict[str, Any]) -> bool:
    if joker.get("debuffed"):
        return False
    return not (joker.get("perishable") and float(joker.get("perish_tally", 1.0)) <= 0.0)


def _split_joker_edition_stats(
    joker: dict[str, Any],
) -> tuple[float, float, float, float, float, float]:
    """Decompose a joker dict into ``(base_chips, base_mult, base_x, ed_chips, ed_mult, ed_x)``.

    Snapshot edition contract:
    - Adapter-produced snapshots (``crates/balatro-core/src/extract.rs``,
      ``bridge/player_view_adapter.py``, ``bridge/balatrobot_adapter.py``)
      already fold joker edition bonuses (``foil`` +50 chips, ``holo`` +10 mult,
      ``polychrome`` x1.5) into ``chips_val``, ``mult_val``, and ``x_mult_val``.
    - Synthetic dicts may leave ``chips_val``/``mult_val``/``x_mult_val``
      unfolded while setting ``edition``.
    If a folded bonus is already present (``chips_val >= 50`` for Foil,
    ``mult_val >= 10`` for Holo, ``x_mult_val >= 1.5`` for Polychrome), strip
    it from the base ``JokerMain`` stats and emit it once via ``ed_*`` so:
      1. Adapter-produced snapshots never double-apply Foil/Holo/Polychrome.
      2. Unfolded synthetic dicts still apply Foil/Holo/Polychrome once.
      3. Blueprint/Brainstorm copying a target uses only ``base_*`` and never
         copies the target joker's edition.
    """
    ed = _norm_edition(joker)
    raw_chips = max(0.0, float(joker.get("chips_val", 0.0) or 0.0))
    raw_mult = max(0.0, float(joker.get("mult_val", 0.0) or 0.0))
    raw_x_field = joker.get("x_mult_val", 1.0)
    if raw_x_field is None or isinstance(raw_x_field, bool):
        raw_x = 1.0
    else:
        raw_x = float(raw_x_field)
        if not math.isfinite(raw_x) or raw_x <= 0.0:
            raw_x = 1.0

    base_chips = raw_chips
    base_mult = raw_mult
    base_x = raw_x
    ed_chips = 0.0
    ed_mult = 0.0
    ed_x = 1.0

    if ed == "foil":
        ed_chips = _EDITION_FOIL_CHIPS
        if raw_chips + _EDITION_EPS >= _EDITION_FOIL_CHIPS:
            base_chips = max(0.0, raw_chips - _EDITION_FOIL_CHIPS)
    elif ed == "holo":
        ed_mult = _EDITION_HOLO_MULT
        if raw_mult + _EDITION_EPS >= _EDITION_HOLO_MULT:
            base_mult = max(0.0, raw_mult - _EDITION_HOLO_MULT)
    elif ed == "polychrome":
        ed_x = _EDITION_POLYCHROME_XMULT
        if raw_x + _EDITION_EPS >= _EDITION_POLYCHROME_XMULT:
            base_x = raw_x / _EDITION_POLYCHROME_XMULT

    return base_chips, base_mult, base_x, ed_chips, ed_mult, ed_x


def _lucky_card_expected_mult(
    snapshot: dict[str, Any],
    all_jokers: list[dict[str, Any]],
    active_flags: list[bool],
) -> float:
    """Deterministic expected Lucky Card +Mult (``20 * min(1, p_normal / 5)``).

    Mirrors ``jackdaw-core/src/card.rs:get_chip_mult`` without hidden RNG.
    Reads ``snapshot["probabilities_normal"]`` (or nested
    ``snapshot["game"]["probabilities_normal"]``) when present — which already
    includes ``j_oops`` doubling in the engine — otherwise defaults to ``1.0``
    doubled per active ``j_oops`` joker.
    """
    raw = snapshot.get("probabilities_normal")
    if raw is None and isinstance(snapshot.get("game"), dict):
        raw = snapshot["game"].get("probabilities_normal")
    if raw is not None and not isinstance(raw, bool):
        try:
            prob_normal = float(raw)
        except TypeError, ValueError, OverflowError:
            prob_normal = float("nan")
        if math.isfinite(prob_normal) and prob_normal >= 0.0:
            return _LUCKY_CARD_MULT * min(1.0, prob_normal / _LUCKY_CARD_DENOM)
    oops_count = sum(
        1
        for j, ok in zip(all_jokers, active_flags, strict=True)
        if ok and str(j.get("key") or "") == "j_oops"
    )
    if oops_count <= 0:
        prob_normal = 1.0
    elif oops_count >= 3:
        prob_normal = _LUCKY_CARD_DENOM
    else:
        prob_normal = float(1 << oops_count)
    return _LUCKY_CARD_MULT * min(1.0, prob_normal / _LUCKY_CARD_DENOM)


def _retrigger_count(extra: Any, default: int) -> int:
    """Parse a retrigger count from public ``extra`` (scalar or ``repetitions`` key)."""
    raw = extra.get("repetitions") if isinstance(extra, dict) else extra
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except TypeError, ValueError, OverflowError:
        return default
    if not math.isfinite(val):
        return default
    return max(0, int(val))


def _selzer_is_active(extra: Any) -> bool:
    """True if Seltzer has remaining hands (defaults True when count is omitted)."""
    if isinstance(extra, dict):
        raw = extra.get("left", extra.get("hands_left", extra.get("extra")))
    else:
        raw = extra
    if raw is None or isinstance(raw, bool):
        return True
    try:
        val = float(raw)
    except TypeError, ValueError, OverflowError:
        return True
    if not math.isfinite(val):
        return True
    return val > 0.0


def _resolve_joker_copy_target(
    all_jokers: list[dict[str, Any]],
    active_flags: list[bool],
    idx: int,
) -> int | None:
    """Resolve Blueprint/Brainstorm copy chain to a concrete active joker index.

    Mirrors ``jackdaw-core/src/joker/mod.rs:301-323``:
    - ``j_blueprint`` copies the joker immediately to its right (``idx + 1``).
    - ``j_brainstorm`` copies the leftmost joker (``0``).
    - Rejects self-copy (``other == cur``), inactive/debuffed jokers, and
      enforces ``depth <= len(all_jokers) + 1`` with explicit cycle detection.
    """
    n = len(all_jokers)
    if idx < 0 or idx >= n or not active_flags[idx]:
        return None
    max_depth = n + 1
    cur = idx
    depth = 0
    seen: set[int] = set()
    while True:
        if cur < 0 or cur >= n or not active_flags[cur]:
            return None
        key = str(all_jokers[cur].get("key") or "")
        if key == "j_blueprint":
            nxt = cur + 1
        elif key == "j_brainstorm":
            nxt = 0
        else:
            return cur
        if nxt == cur or nxt < 0 or nxt >= n or nxt in seen:
            return None
        depth += 1
        if depth > max_depth:
            return None
        seen.add(cur)
        cur = nxt


def _apply_joker_main_effect(
    key: str,
    extra: Any,
    stored_chips: float,
    stored_mult: float,
    x_val: float,
    *,
    deck_remaining: float,
    played_len: int,
    discards_left: int,
) -> tuple[float, float, float]:
    """Return ``(chips_delta, mult_delta, x_mult_factor)`` for one JokerMain trigger.

    Callers must pass edition-stripped ``stored_chips``/``stored_mult``/``x_val``
    from ``_split_joker_edition_stats`` so Blueprint/Brainstorm never copy a
    target joker's edition.
    """
    if key == "j_blue_joker":
        dynamic_chips = blue_joker_chips_per_card(extra) * deck_remaining
        base_chips = (
            stored_chips - dynamic_chips if stored_chips + 1e-9 >= dynamic_chips else stored_chips
        )
        out_chips = max(0.0, base_chips) + dynamic_chips
        out_mult = stored_mult
    elif key == "j_half":
        nominal_mult, size = half_joker_extra(extra)
        active_mult = nominal_mult if float(played_len) <= size else 0.0
        base_mult = (
            stored_mult - nominal_mult if stored_mult + 1e-9 >= nominal_mult else stored_mult
        )
        out_chips = stored_chips
        out_mult = max(0.0, base_mult) + active_mult
    elif key == "j_mystic_summit":
        d_remaining, summit_mult = mystic_summit_extra(extra)
        active_mult = summit_mult if discards_left == int(d_remaining) else 0.0
        base_mult = stored_mult - summit_mult if stored_mult + 1e-9 >= summit_mult else stored_mult
        out_chips = stored_chips
        out_mult = max(0.0, base_mult) + active_mult
    else:
        out_chips = stored_chips
        out_mult = stored_mult
    out_x = x_val if (math.isfinite(x_val) and x_val > 0.0 and x_val != 1.0) else 1.0
    return out_chips, out_mult, out_x


def _baseball_card_xmult(extra: Any) -> float:
    """Return Baseball Card's per-Uncommon xMult from public ``extra``."""
    raw = extra.get("x_mult", extra.get("Xmult")) if isinstance(extra, dict) else extra
    if raw is None or isinstance(raw, bool):
        return _BASEBALL_CARD_DEFAULT_XMULT
    try:
        val = float(raw)
    except TypeError, ValueError, OverflowError:
        return _BASEBALL_CARD_DEFAULT_XMULT
    if not math.isfinite(val) or val <= 0.0:
        return _BASEBALL_CARD_DEFAULT_XMULT
    return val


def _f32(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _log1p_scaled(value: float, scale: float) -> float:
    return math.log1p(max(0.0, float(value))) / scale


def _norm_seal(card: dict[str, Any]) -> str:
    s = card.get("seal")
    return str(s).strip().lower() if s else ""


def _norm_enh(card: dict[str, Any]) -> str:
    e = card.get("enhancement")
    return str(e).strip().lower() if e else ""


def _norm_edition(card: dict[str, Any]) -> str:
    ed = card.get("edition")
    return str(ed).strip().lower() if ed else ""


def _is_plasma_deck(snapshot: dict[str, Any]) -> bool:
    """Mirror Rust ``balatro_solver::boss::is_plasma_deck`` (case/space tolerant).

    Accepts the canonical key ``b_plasma`` and display name ``Plasma Deck``
    without matching unrelated deck keys or names.
    """
    raw = snapshot.get("back")
    if not isinstance(raw, str):
        return False
    text = " ".join(raw.strip().lower().split())
    return text in ("b_plasma", "plasma deck")


def _is_odd_rank_for_odd_todd(card: dict[str, Any]) -> bool:
    """True for ranks 3/5/7/9/Ace (jackdaw ``odd_todd`` public rank rule)."""
    rank = _RANK_NUM.get(str(card.get("rank") or ""))
    if rank is None:
        return False
    return (rank <= 10 and rank % 2 == 1) or rank == 14


def _has_active_joker(snapshot: dict[str, Any], key: str) -> bool:
    for j in snapshot.get("jokers") or ():
        if j.get("key") == key and not j.get("debuffed"):
            return True
    return False


def _card_base_chips(card: dict[str, Any]) -> float:
    bc = card.get("base_chips")
    if isinstance(bc, (int, float)) and math.isfinite(bc):
        return float(bc)
    rank = card.get("rank")
    if rank in _RANK_NOMINAL_CHIPS:
        return _RANK_NOMINAL_CHIPS[rank]
    return 0.0


def _poker_hand_stats(snapshot: dict[str, Any], ht_id: int) -> tuple[float, float]:
    poker_hands = snapshot.get("poker_hands") or ()
    name = POKER_HAND_NAMES[ht_id]
    if ht_id < len(poker_hands):
        ph = poker_hands[ht_id]
        if isinstance(ph, dict) and ph.get("name", name) == name:
            chips = float(ph.get("chips", 0.0))
            mult = float(ph.get("mult", 0.0))
            if chips > 0.0 and mult > 0.0:
                return chips, mult
    for ph in poker_hands:
        if isinstance(ph, dict) and ph.get("name") == name:
            chips = float(ph.get("chips", 0.0))
            mult = float(ph.get("mult", 0.0))
            if chips > 0.0 and mult > 0.0:
                return chips, mult
    return _FALLBACK_CHIPS[ht_id], _FALLBACK_MULT[ht_id]


def _suits_match_list(
    cards: list[tuple[int, dict[str, Any]]],
    *,
    needed: int,
    smeared: bool,
) -> list[int] | None:
    """Return played-slot positions forming a flush of length >= ``needed`` if any."""
    non_stone: list[tuple[int, str, bool]] = []
    for pos, (_hand_idx, c) in enumerate(cards):
        if _norm_enh(c) == "m_stone":
            continue
        is_wild = _norm_enh(c) == "m_wild"
        suit = c.get("suit")
        if is_wild:
            non_stone.append((pos, "Wild", True))
        elif suit in _SUIT_CODE_0:
            non_stone.append((pos, str(suit), False))
    if len(non_stone) < needed:
        return None
    if smeared:
        red = [pos for pos, s, w in non_stone if w or s in ("Hearts", "Diamonds")]
        black = [pos for pos, s, w in non_stone if w or s in ("Clubs", "Spades")]
        if len(red) >= needed and len(red) >= len(black):
            return red
        if len(black) >= needed:
            return black
        return None
    best: list[int] | None = None
    for target in ("Hearts", "Diamonds", "Clubs", "Spades"):
        matched = [pos for pos, s, w in non_stone if w or s == target]
        if len(matched) >= needed and (best is None or len(matched) > len(best)):
            best = matched
    return best


def _straight_positions(
    cards: list[tuple[int, dict[str, Any]]],
    *,
    needed: int,
    shortcut: bool,
) -> list[int] | None:
    """Return played-slot positions forming a straight of length >= ``needed`` if any."""
    by_rank: dict[int, list[int]] = {}
    for pos, (_hand_idx, c) in enumerate(cards):
        if _norm_enh(c) == "m_stone":
            continue
        r = _RANK_NUM.get(str(c.get("rank") or ""))
        if r is not None:
            by_rank.setdefault(r, []).append(pos)
    if len(by_rank) < needed:
        return None
    max_gap = 2 if shortcut else 1

    def _find_run(rank_set: dict[int, list[int]]) -> list[int] | None:
        sorted_ranks = sorted(rank_set.keys(), reverse=True)
        n = len(sorted_ranks)
        for start in range(n):
            run = [sorted_ranks[start]]
            prev = sorted_ranks[start]
            for j in range(start + 1, n):
                cur = sorted_ranks[j]
                if prev - cur <= max_gap:
                    run.append(cur)
                    prev = cur
                    if len(run) == needed:
                        pos_out: list[int] = []
                        for rr in run:
                            pos_out.extend(rank_set[rr])
                        return pos_out
                else:
                    break
        return None

    res = _find_run(by_rank)
    if res is not None:
        return res
    if 14 in by_rank:
        low_map = dict(by_rank)
        low_map[1] = low_map.pop(14)
        res = _find_run(low_map)
        if res is not None:
            return res
    return None


def _classify_hand(
    cards: list[tuple[int, dict[str, Any]]],
    *,
    four_fingers: bool,
    shortcut: bool,
    smeared: bool,
    splash: bool,
) -> tuple[int, list[int]]:
    """Return ``(hand_type_id, scoring_positions_into_cards)``."""
    needed = 4 if four_fingers else 5
    flush_pos = _suits_match_list(cards, needed=needed, smeared=smeared)
    straight_pos = _straight_positions(cards, needed=needed, shortcut=shortcut)

    rank_groups: dict[int, list[int]] = {}
    stone_pos: list[int] = []
    for pos, (_hi, c) in enumerate(cards):
        if _norm_enh(c) == "m_stone":
            stone_pos.append(pos)
            continue
        r = _RANK_NUM.get(str(c.get("rank") or ""))
        if r is not None:
            rank_groups.setdefault(r, []).append(pos)

    counts = sorted(
        ((len(ps), r, ps) for r, ps in rank_groups.items()),
        key=lambda t: (t[0], t[1]),
        reverse=True,
    )
    all_pos = list(range(len(cards)))

    def _with_extras(base: list[int]) -> list[int]:
        if splash:
            return all_pos
        if not stone_pos:
            return base
        seen = set(base)
        out = list(base)
        for sp in stone_pos:
            if sp not in seen:
                out.append(sp)
        return out

    # Flush Five
    if counts and counts[0][0] >= 5 and flush_pos is not None:
        return 0, _with_extras(sorted(counts[0][2]))
    # Flush House
    if len(counts) >= 2 and counts[0][0] >= 3 and counts[1][0] >= 2 and flush_pos is not None:
        return 1, _with_extras(sorted(counts[0][2] + counts[1][2]))
    # Five of a Kind
    if counts and counts[0][0] >= 5:
        return 2, _with_extras(sorted(counts[0][2]))
    # Straight Flush
    if flush_pos is not None and straight_pos is not None:
        return 3, _with_extras(sorted(set(flush_pos) | set(straight_pos)))
    # Four of a Kind
    if counts and counts[0][0] >= 4:
        return 4, _with_extras(sorted(counts[0][2]))
    # Full House
    if len(counts) >= 2 and counts[0][0] >= 3 and counts[1][0] >= 2:
        return 5, _with_extras(sorted(counts[0][2] + counts[1][2]))
    # Flush
    if flush_pos is not None:
        return 6, _with_extras(sorted(flush_pos))
    # Straight
    if straight_pos is not None:
        return 7, _with_extras(sorted(straight_pos))
    # Three of a Kind
    if counts and counts[0][0] >= 3:
        return 8, _with_extras(sorted(counts[0][2]))
    # Two Pair
    if len(counts) >= 2 and counts[0][0] >= 2 and counts[1][0] >= 2:
        return 9, _with_extras(sorted(counts[0][2] + counts[1][2]))
    # Pair
    if counts and counts[0][0] >= 2:
        return 10, _with_extras(sorted(counts[0][2]))
    # High Card
    if counts:
        return 11, _with_extras(sorted(counts[0][2]))
    return 11, _with_extras(stone_pos[:1] if stone_pos else [])


def evaluate_hand_subset(
    snapshot: dict[str, Any],
    indices: list[int] | tuple[int, ...],
) -> tuple[float, str, int, float, float]:
    """Pure-physics score estimate for playing ``indices`` from ``snapshot['hand']``.

    Returns ``(score, hand_type_name, scoring_count, total_chips, total_mult)``.
    """
    hand = snapshot.get("hand") or ()
    if not indices or not hand:
        return 0.0, "High Card", 0, 0.0, 0.0

    played: list[tuple[int, dict[str, Any]]] = [
        (int(i), hand[int(i)]) for i in indices if 0 <= int(i) < len(hand)
    ]
    if not played:
        return 0.0, "High Card", 0, 0.0, 0.0

    all_jokers: list[dict[str, Any]] = [
        j for j in (snapshot.get("jokers") or ()) if isinstance(j, dict)
    ]
    active_joker_flags: list[bool] = [_is_joker_active(j) for j in all_jokers]
    resolved_targets: list[int | None] = [
        _resolve_joker_copy_target(all_jokers, active_joker_flags, idx)
        for idx in range(len(all_jokers))
    ]
    joker_stats_split: list[tuple[float, float, float, float, float, float]] = [
        _split_joker_edition_stats(j) for j in all_jokers
    ]
    has_pareidolia = any(
        ok and str(j.get("key") or "") == "j_pareidolia"
        for j, ok in zip(all_jokers, active_joker_flags, strict=True)
    )
    hands_left_val = int(snapshot.get("hands_left", 0) or 0)
    lucky_expected_mult = _lucky_card_expected_mult(snapshot, all_jokers, active_joker_flags)

    baseball_triggers: list[tuple[int, float]] = []
    odd_todd_chips = 0.0
    sock_buskin_retriggers = 0
    hack_retriggers = 0
    dusk_retriggers = 0
    selzer_retriggers = 0
    hanging_chad_retriggers = 0
    mime_retriggers = 0
    for idx, target_idx in enumerate(resolved_targets):
        if target_idx is None:
            continue
        target_j = all_jokers[target_idx]
        target_key = str(target_j.get("key") or "")
        target_extra = target_j.get("extra")
        if target_key == "j_baseball":
            baseball_triggers.append((idx, _baseball_card_xmult(target_extra)))
        elif target_key == "j_odd_todd":
            odd_todd_chips += odd_todd_chips_per_card(target_extra)
        elif target_key == "j_sock_and_buskin":
            sock_buskin_retriggers += _retrigger_count(target_extra, 1)
        elif target_key == "j_hack":
            hack_retriggers += _retrigger_count(target_extra, 1)
        elif target_key == "j_dusk":
            if hands_left_val == 1:
                dusk_retriggers += _retrigger_count(target_extra, 1)
        elif target_key == "j_selzer":
            if _selzer_is_active(target_extra):
                selzer_retriggers += 1
        elif target_key == "j_hanging_chad":
            hanging_chad_retriggers += _retrigger_count(target_extra, 2)
        elif target_key == "j_mime":
            mime_retriggers += _retrigger_count(target_extra, 1)

    four_fingers = _has_active_joker(snapshot, "j_four_fingers")
    shortcut = _has_active_joker(snapshot, "j_shortcut")
    smeared = _has_active_joker(snapshot, "j_smeared")
    splash = _has_active_joker(snapshot, "j_splash")

    ht_id, scoring_positions = _classify_hand(
        played,
        four_fingers=four_fingers,
        shortcut=shortcut,
        smeared=smeared,
        splash=splash,
    )
    hand_type = POKER_HAND_NAMES[ht_id]
    scoring_count = len(scoring_positions)

    blind = snapshot.get("blind")
    blind_disabled = bool(blind.get("disabled")) if isinstance(blind, dict) else True
    blind_key = str(blind.get("key") or "") if isinstance(blind, dict) else ""
    if not blind_disabled and isinstance(blind, dict):
        if blind_key == "bl_psychic" and len(played) < 5:
            return 0.0, hand_type, scoring_count, 0.0, 0.0
        if blind_key == "bl_eye":
            eye_hands = blind.get("eye_hands") or ()
            if hand_type in eye_hands:
                return 0.0, hand_type, scoring_count, 0.0, 0.0
        if blind_key == "bl_mouth":
            mouth_hand = blind.get("mouth_hand")
            if mouth_hand and str(mouth_hand) != hand_type:
                return 0.0, hand_type, scoring_count, 0.0, 0.0

    chips, mult = _poker_hand_stats(snapshot, ht_id)
    if not blind_disabled and blind_key == "bl_flint":
        chips = max(1.0, math.floor(chips * 0.5 + 0.5))
        mult = max(1.0, math.floor(mult * 0.5 + 0.5))

    # Scoring cards
    for scoring_pos_idx, pos in enumerate(scoring_positions):
        _hi, card = played[pos]
        if card.get("debuffed"):
            continue
        enh = _norm_enh(card)
        ed = _norm_edition(card)
        rank_str = str(card.get("rank") or "")
        retriggers = 1 + (1 if _norm_seal(card) == "red" else 0)
        if sock_buskin_retriggers > 0 and (has_pareidolia or rank_str in _FACE_RANKS):
            retriggers += sock_buskin_retriggers
        if hack_retriggers > 0 and rank_str in _HACK_RANKS:
            retriggers += hack_retriggers
        if dusk_retriggers > 0:
            retriggers += dusk_retriggers
        if selzer_retriggers > 0:
            retriggers += selzer_retriggers
        if hanging_chad_retriggers > 0 and scoring_pos_idx == 0:
            retriggers += hanging_chad_retriggers
        card_chips = 50.0 if enh == "m_stone" else _card_base_chips(card)
        for _ in range(retriggers):
            chips += card_chips
            if odd_todd_chips > 0.0 and _is_odd_rank_for_odd_todd(card):
                chips += odd_todd_chips
            if enh == "m_bonus":
                chips += 30.0
            elif enh == "m_mult":
                mult += 4.0
            elif enh == "m_glass":
                mult *= 2.0
            elif enh == "m_lucky":
                mult += lucky_expected_mult
        if ed == "foil":
            chips += 50.0
        elif ed == "holo":
            mult += 10.0
        elif ed == "polychrome":
            mult *= 1.5

    # Held-in-hand effects (Steel cards)
    played_set = {hi for hi, _c in played}
    for hi, card in enumerate(hand):
        if hi in played_set or card.get("debuffed"):
            continue
        if _norm_enh(card) == "m_steel":
            retriggers = 1 + (1 if _norm_seal(card) == "red" else 0) + mime_retriggers
            for _ in range(retriggers):
                mult *= 1.5

    # Public Joker aggregate stats, Blueprint/Brainstorm copies, OtherJoker pass
    # (Baseball Card), & editions. Mirrors jackdaw scoring.rs:517-575 left-to-right:
    # Foil/Holo -> JokerMain (or copied target's edition-stripped JokerMain) ->
    # OtherJoker (fires even if target Uncommon is debuffed, skipped if Baseball
    # Card itself is debuffed) -> Polychrome.
    # Adapter-produced snapshots already fold edition bonuses into
    # chips_val/mult_val/x_mult_val; _split_joker_edition_stats separates them so
    # editions are applied exactly once and never copied by Blueprint/Brainstorm.
    deck_remaining = max(0.0, float(snapshot.get("deck_remaining", 0.0) or 0.0))
    discards_left_joker = max(0, int(snapshot.get("discards_left", 0) or 0))
    for j_idx, (j, j_active) in enumerate(zip(all_jokers, active_joker_flags, strict=True)):
        key = str(j.get("key") or "")
        if j_active:
            own_c, own_m, own_x, ed_c, ed_m, ed_x = joker_stats_split[j_idx]
            if ed_c > 0.0:
                chips += ed_c
            if ed_m > 0.0:
                mult += ed_m
            if key in _COPIER_JOKER_KEYS:
                target_idx = resolved_targets[j_idx]
                if target_idx is not None:
                    t_j = all_jokers[target_idx]
                    t_key = str(t_j.get("key") or "")
                    t_c, t_m, t_x, _t_edc, _t_edm, _t_edx = joker_stats_split[target_idx]
                    dc, dm, xm = _apply_joker_main_effect(
                        t_key,
                        t_j.get("extra"),
                        t_c,
                        t_m,
                        t_x,
                        deck_remaining=deck_remaining,
                        played_len=len(played),
                        discards_left=discards_left_joker,
                    )
                    chips += dc
                    mult += dm
                    if xm != 1.0:
                        mult *= xm
            else:
                dc, dm, xm = _apply_joker_main_effect(
                    key,
                    j.get("extra"),
                    own_c,
                    own_m,
                    own_x,
                    deck_remaining=deck_remaining,
                    played_len=len(played),
                    discards_left=discards_left_joker,
                )
                chips += dc
                mult += dm
                if xm != 1.0:
                    mult *= xm
        if baseball_triggers and key in _UNCOMMON_JOKER_KEYS:
            for b_idx, b_xmult in baseball_triggers:
                if b_idx != j_idx:
                    mult *= b_xmult
        if j_active:
            ed_x = joker_stats_split[j_idx][5]
            if ed_x != 1.0:
                mult *= ed_x

    if _is_plasma_deck(snapshot):
        avg = math.floor((chips + mult) / 2.0)
        chips = avg
        mult = avg
        score = avg * avg
    else:
        score = chips * mult

    if not math.isfinite(score):
        score = 0.0
    score = max(0.0, score)
    chips = max(0.0, chips) if math.isfinite(chips) else 0.0
    mult = max(0.0, mult) if math.isfinite(mult) else 0.0
    return score, hand_type, scoring_count, chips, mult


def _forced_indices(snapshot: dict[str, Any], mask: dict[str, Any]) -> list[int]:
    hand = snapshot.get("hand") or ()
    n = len(hand)
    forced: list[int] = []
    for idx in mask.get("forced_hand_indices") or ():
        i = int(idx)
        if 0 <= i < n and i not in forced:
            forced.append(i)
    for i, card in enumerate(hand):
        if card.get("forced_selection") and i not in forced:
            forced.append(i)
    forced.sort()
    return forced


def _pad_subset_output(
    items: list[tuple[int, list[float]]],
) -> tuple[list[int], list[list[float]], int]:
    cnt = min(len(items), SUBSET_MAX)
    masks = [0] * SUBSET_MAX
    feats = [[0.0] * SUBSET_FEAT_DIM for _ in range(SUBSET_MAX)]
    for i in range(cnt):
        masks[i] = int(items[i][0])
        feats[i] = items[i][1]
    return masks, feats, cnt


def build_play_subsets_py(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
) -> dict[str, Any]:
    """Enumerate pure-physics PlayHand subsets mirroring ``combat.rs:build_play_subsets_into``."""
    empty_summary = {
        "total_subsets": 0,
        "clearing_subsets": 0,
        "best_score": 0.0,
        "best_chips": 0.0,
        "best_mult": 0.0,
        "best_ht_id": 11,
        "best_len": 0,
        "best_scoring_count": 0,
    }
    hand = snapshot.get("hand") or ()
    n = len(hand)
    if (
        snapshot.get("phase") != "selecting_hand"
        or n == 0
        or int(snapshot.get("hands_left", 0)) <= 0
    ):
        masks, feats, cnt = _pad_subset_output([])
        return {
            "masks": masks,
            "feats": feats,
            "count": cnt,
            "summary": empty_summary,
            "combat": None,
        }

    forced = _forced_indices(snapshot, mask)
    if len(forced) > 5 or len(forced) > n:
        masks, feats, cnt = _pad_subset_output([])
        return {
            "masks": masks,
            "feats": feats,
            "count": cnt,
            "summary": empty_summary,
            "combat": None,
        }

    # Precompute hand attribute bitmasks matching combat.rs.
    steel_mask = 0
    gold_mask = 0
    blue_mask = 0
    glass_mask = 0
    for i, card in enumerate(hand[:16]):
        if card.get("debuffed"):
            continue
        bit = 1 << i
        enh = _norm_enh(card)
        if enh == "m_steel":
            steel_mask |= bit
        elif enh == "m_gold":
            gold_mask |= bit
        elif enh == "m_glass":
            glass_mask |= bit
        if _norm_seal(card) == "blue":
            blue_mask |= bit

    cur_chips = float(snapshot.get("chips", 0.0))
    blind = snapshot.get("blind")
    blind_chips = float(snapshot.get("blind_chips", 0.0))
    if blind_chips <= 0.0 and isinstance(blind, dict):
        blind_chips = float(blind.get("chips_required", 0.0))
    remaining_chips = blind_chips - cur_chips
    remaining_denom = max(remaining_chips, 1.0)

    forced_set = set(forced)
    optional = [i for i in range(n) if i not in forced_set]
    max_extra = min(5 - len(forced), len(optional))
    min_extra = 1 if not forced else 0

    entries: list[tuple[float, int, int, int, int, float, float, str, list[int], list[float]]] = []
    for extra in range(min_extra, max_extra + 1):
        for comb in itertools.combinations(optional, extra):
            indices = sorted((*forced, *comb)) if forced else list(comb)
            smask = _subset_mask(indices)
            if smask == 0:
                continue
            score, hand_type, scoring_count, t_chips, t_mult = evaluate_hand_subset(
                snapshot, indices
            )
            score_pos = max(0.0, score)
            clears = score_pos >= remaining_chips
            ht_id = _HAND_NAME_TO_ID.get(hand_type, 11)
            held = ~smask
            feats = [
                _f32(_clamp(math.log1p(score_pos) / 20.0, 0.0, 2.0)),
                _f32(_clamp(score_pos / remaining_denom, 0.0, 2.0)),
                1.0 if clears else 0.0,
                _f32(ht_id / 11.0),
                _f32(len(indices) / 5.0),
                _f32(scoring_count / 5.0),
                _f32(_clamp((steel_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((blue_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((gold_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((glass_mask & smask).bit_count() / 5.0, 0.0, 2.0)),
            ]
            entries.append(
                (
                    score,
                    len(indices),
                    smask,
                    ht_id,
                    scoring_count,
                    t_chips,
                    t_mult,
                    hand_type,
                    indices,
                    feats,
                )
            )

    if not entries:
        masks, feats, cnt = _pad_subset_output([])
        return {
            "masks": masks,
            "feats": feats,
            "count": cnt,
            "summary": empty_summary,
            "combat": None,
        }

    # Exact match to combat.rs:play_subset_cmp: score desc, len asc, mask asc.
    entries.sort(key=lambda e: (-e[0], e[1], e[2]))

    clearing_subsets = sum(1 for e in entries if e[9][2] >= 0.5)
    best = entries[0]
    summary = {
        "total_subsets": len(entries),
        "clearing_subsets": clearing_subsets,
        "best_score": float(best[0]),
        "best_chips": float(best[5]),
        "best_mult": float(best[6]),
        "best_ht_id": int(best[3]),
        "best_len": int(best[1]),
        "best_scoring_count": int(best[4]),
    }
    combat = {
        "expected_score": float(best[0]),
        "clears_blind": bool(cur_chips + float(best[0]) >= blind_chips)
        if blind_chips > 0.0
        else True,
        "hand_type": str(best[7]),
        "best_chips": float(best[5]),
        "best_mult": float(best[6]),
        "play_indices": list(best[8]),
        "best_discard_ev": 0.0,
        "discard_upgrade_prob": 0.0,
    }

    if n <= 8 or len(entries) <= SUBSET_MAX:
        selected_items = [(e[2], e[9]) for e in entries[:SUBSET_MAX]]
    else:
        required = [False] * len(entries)
        seen_type = [False] * 12
        for i, e in enumerate(entries):
            t = min(max(int(e[3]), 0), 11)
            if not seen_type[t]:
                seen_type[t] = True
                required[i] = True
        min_one_idx = None
        min_one_key = None
        for i, e in enumerate(entries):
            if e[1] == 1:
                k = (e[0], e[2])
                if min_one_key is None or k < min_one_key:
                    min_one_key = k
                    min_one_idx = i
        if min_one_idx is not None:
            required[min_one_idx] = True
        selected_count = sum(1 for r in required if r)
        if selected_count > SUBSET_MAX:
            selected_items = [(e[2], e[9]) for i, e in enumerate(entries) if required[i]][
                :SUBSET_MAX
            ]
        else:
            for i in range(len(entries)):
                if selected_count >= SUBSET_MAX:
                    break
                if not required[i]:
                    required[i] = True
                    selected_count += 1
            selected_items = [(e[2], e[9]) for i, e in enumerate(entries) if required[i]]

    masks, feats, cnt = _pad_subset_output(selected_items)
    return {
        "masks": masks,
        "feats": feats,
        "count": cnt,
        "summary": summary,
        "combat": combat,
    }


def _kept_straight_span(ranks: list[int]) -> int:
    if not ranks:
        return 0
    hi_span = max(ranks) - min(ranks)
    if 14 in ranks:
        lo_ranks = [1 if r == 14 else r for r in ranks]
        return min(hi_span, max(lo_ranks) - min(lo_ranks))
    return hi_span


def build_discard_subsets_py(
    snapshot: dict[str, Any],
    mask: dict[str, Any],
) -> dict[str, Any]:
    """Enumerate pure-physics Discard subsets mirroring ``discard_subsets.rs``."""
    if snapshot.get("phase") != "selecting_hand" or not mask.get("can_discard"):
        masks, feats, cnt = _pad_subset_output([])
        return {"masks": masks, "feats": feats, "count": cnt}

    hand = snapshot.get("hand") or ()
    n = len(hand)
    if n == 0:
        masks, feats, cnt = _pad_subset_output([])
        return {"masks": masks, "feats": feats, "count": cnt}

    forced = _forced_indices(snapshot, mask)
    if len(forced) > 5 or len(forced) > n:
        masks, feats, cnt = _pad_subset_output([])
        return {"masks": masks, "feats": feats, "count": cnt}

    card_ranks: list[int] = []
    card_suits: list[int] = []
    steel_mask = 0
    gold_mask = 0
    blue_mask = 0
    purple_mask = 0
    for i, card in enumerate(hand[:16]):
        bit = 1 << i
        if not card.get("debuffed"):
            enh = _norm_enh(card)
            if enh == "m_steel":
                steel_mask |= bit
            elif enh == "m_gold":
                gold_mask |= bit
            seal = _norm_seal(card)
            if seal == "blue":
                blue_mask |= bit
            elif seal == "purple":
                purple_mask |= bit
        card_ranks.append(_RANK_NUM.get(str(card.get("rank") or ""), 0))
        card_suits.append(_SUIT_ID_1.get(str(card.get("suit") or ""), 0))

    valid_mask = 0xFFFF if n >= 16 else (1 << n) - 1
    forced_set = set(forced)
    optional = [i for i in range(n) if i not in forced_set]
    max_extra = min(5 - len(forced), len(optional))
    min_extra = 1 if not forced else 0

    entries: list[tuple[int, int, int, list[float]]] = []
    for extra in range(min_extra, max_extra + 1):
        for comb in itertools.combinations(optional, extra):
            indices = (*forced, *comb) if forced else comb
            smask = _subset_mask(indices)
            if smask == 0:
                continue
            num_disc = len(indices)
            held = (~smask) & valid_mask
            kept_size = n - (smask & valid_mask).bit_count()
            kept_max_rank = 0
            kept_max_suit = 0
            kept_ranks: list[int] = []
            for i in range(min(n, 16)):
                if (held >> i) & 1:
                    r = card_ranks[i]
                    if r > 0:
                        if r > kept_max_rank:
                            kept_max_rank = r
                        kept_ranks.append(r)
                    s = card_suits[i]
                    if s > kept_max_suit:
                        kept_max_suit = s
            span = _kept_straight_span(kept_ranks)
            key = kept_max_rank + kept_max_suit
            feats = [
                _f32(num_disc / 5.0),
                _f32(kept_size / 12.0),
                _f32(kept_max_suit / 5.0),
                _f32(kept_max_rank / 5.0),
                _f32(span / 5.0),
                1.0 if kept_size > 0 else 0.0,
                _f32(_clamp((steel_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((blue_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((gold_mask & held).bit_count() / 5.0, 0.0, 2.0)),
                _f32(_clamp((purple_mask & smask).bit_count() / 5.0, 0.0, 2.0)),
            ]
            entries.append((key, num_disc, smask, feats))

    if not entries:
        masks, feats, cnt = _pad_subset_output([])
        return {"masks": masks, "feats": feats, "count": cnt}

    # Exact match to discard_subsets.rs: key desc, len desc, mask asc.
    entries.sort(key=lambda e: (-e[0], -e[1], e[2]))

    if n > 8 and len(entries) > SUBSET_MAX:
        mandatory = [e for e in entries if e[1] == 1 or e[1] == 5]
        if len(mandatory) >= SUBSET_MAX:
            selected_items = [(e[2], e[3]) for e in mandatory[:SUBSET_MAX]]
        else:
            required = [e[1] == 1 or e[1] == 5 for e in entries]
            sel = len(mandatory)
            for i in range(len(entries)):
                if sel >= SUBSET_MAX:
                    break
                if not required[i]:
                    required[i] = True
                    sel += 1
            selected_items = [(e[2], e[3]) for i, e in enumerate(entries) if required[i]]
    else:
        selected_items = [(e[2], e[3]) for e in entries[:SUBSET_MAX]]

    masks, feats, cnt = _pad_subset_output(selected_items)
    return {"masks": masks, "feats": feats, "count": cnt}


def _rounds_until_boss(snapshot: dict[str, Any]) -> int:
    slot = str(snapshot.get("blind_on_deck") or "").strip()
    if not slot:
        blind = snapshot.get("blind")
        if isinstance(blind, dict):
            slot = str(blind.get("slot") or "").strip()
    if slot == "Small":
        return 2
    if slot == "Big":
        return 1
    return 0


def _average_card_chips(snapshot: dict[str, Any]) -> float:
    ds = snapshot.get("deck_summary") or {}
    counts = ds.get("full_deck_rank_counts") or ()
    total = 0.0
    cards = 0.0
    for i, count in enumerate(counts):
        c = float(count)
        if i == 12:
            chips = 11.0
        elif i >= 9:
            chips = 10.0
        else:
            chips = float(i + 2)
        total += chips * c
        cards += c
    return total / cards if cards > 0.0 else 6.0


def _joker_aggregate(
    snapshot: dict[str, Any], *, rounds_until: int | None = None, include_debuffed: bool = False
) -> tuple[float, float, float, int]:
    chips = 0.0
    mult = 0.0
    x_mult = 1.0
    count = 0
    for j in snapshot.get("jokers") or ():
        if not isinstance(j, dict):
            continue
        if not include_debuffed and j.get("debuffed"):
            continue
        if j.get("perishable") and float(j.get("perish_tally", 0.0) or 0.0) <= 0.0:
            continue
        if rounds_until is not None and j.get("perishable"):
            if float(j.get("perish_tally", 0.0) or 0.0) <= float(rounds_until):
                continue
        chips += max(0.0, float(j.get("chips_val", 0.0) or 0.0))
        mult += max(0.0, float(j.get("mult_val", 0.0) or 0.0))
        x = float(j.get("x_mult_val", 1.0) or 0.0)
        # Mirror Rust `if joker.x_mult_val > 0.0 { ... } else { 1.0 }`
        # (also maps NaN to 1.0 because NaN > 0.0 is false).
        if not (x > 0.0):
            x = 1.0
        x_mult = min(x_mult * x, 1.0e6)
        count += 1
    return chips, mult, x_mult, count


# jackdaw_data::centers::J_BURGLAR config.extra (mirrors `boss.rs::expected_burglar_bonus`).
_BURGLAR_EXTRA_HANDS = 3.0


def _expected_burglar_bonus(snapshot: dict[str, Any]) -> float:
    """Mirror `balatro_solver::boss::expected_burglar_bonus` (Burglar + copies)."""
    extra = _BURGLAR_EXTRA_HANDS
    if extra <= 0.0:
        return 0.0
    jokers = [j for j in (snapshot.get("jokers") or ()) if isinstance(j, dict)]
    if not jokers:
        return 0.0
    n = len(jokers)

    def copies_key(idx: int, target: str, depth: int = 0) -> bool:
        if depth > n:
            return False
        if idx < 0 or idx >= n:
            return False
        joker = jokers[idx]
        if joker.get("debuffed"):
            return False
        key = str(joker.get("key") or "")
        if key == target:
            return True
        if key == "j_blueprint":
            return copies_key(idx + 1, target, depth + 1)
        if key == "j_brainstorm" and n > 0:
            return copies_key(0, target, depth + 1)
        return False

    bonus = 0.0
    for idx in range(n):
        if copies_key(idx, "j_burglar", 0):
            bonus += extra
    return bonus


def _hand_score_proxy(
    snapshot: dict[str, Any],
    j_chips: float,
    j_mult: float,
    j_xmult: float,
    chips: float,
    mult: float,
    card_loss: float,
    avg: float,
) -> float:
    card_chips = 5.0 * avg * (1.0 - _clamp(card_loss, 0.0, 1.0))
    total_chips = max(0.0, chips + card_chips + j_chips)
    total_mult = max(0.0, mult + j_mult)
    if _is_plasma_deck(snapshot):
        p_avg = math.floor((total_chips + total_mult * j_xmult) / 2.0)
        score = p_avg * p_avg
    else:
        score = total_chips * total_mult * j_xmult
    return max(0.0, score) if math.isfinite(score) else 0.0


def _best_proxy_score(
    snapshot: dict[str, Any],
    j_chips: float,
    j_mult: float,
    j_xmult: float,
    avg: float,
    card_loss: float = 0.0,
) -> float:
    best = 0.0
    for h_idx in range(12):
        c, m = _poker_hand_stats(snapshot, h_idx)
        s = _hand_score_proxy(snapshot, j_chips, j_mult, j_xmult, c, m, card_loss, avg)
        if s > best:
            best = s
    return best


_BLIND_AMOUNT_BITS: tuple[tuple[int, ...], ...] = (
    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072C00000000000,
        0x4089000000000000,
        0x409F400000000000,
        0x40B3880000000000,
        0x40C57C0000000000,
        0x40D3880000000000,
        0x40E1170000000000,
        0x40E86A0000000000,
        0x40FADB0000000000,
        0x4121170000000000,
        0x415B774000000000,
        0x41B1E1A300000000,
        0x4225E2D62C000000,
        0x42BA6016B2D00000,
        0x437118F178FB4800,
        0x44474F72E1C329F8,
        0x45415EEC47F6CF7E,
        0x465D07B368ABD53F,
        0x479BAF6C14FE7F6B,
        0x48FED9DA488DD782,
        0x4A84BD9B82A94060,
        0x4C2FDCA16E04B86D,
        0x4E0135F184E48BB8,
        0x4FF61BCCA7119916,
        0x52134DA7C0D0E81C,
        0x54563CEB1F5CD524,
        0x56C1E2288E362B3C,
        0x59535CEAEB2D28C1,
        0x5C0DB7BD6D5C451F,
        0x5EF06C5FDF397456,
        0x61FB81B320BE3616,
        0x6530A849252D9A4E,
        0x688E232B3D968CA8,
        0x6C14E9794E475495,
        0x6FC715C79E65B322,
        0x73A3AA61F30E9A19,
        0x77AA2ACF06CC36E6,
        0x7BDD8D7B7390FEEF,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
    ),
    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072C00000000000,
        0x408C200000000000,
        0x40A4500000000000,
        0x40BF400000000000,
        0x40D3880000000000,
        0x40E1940000000000,
        0x40ED4C0000000000,
        0x40F86A0000000000,
        0x410C138000000000,
        0x4130C8E000000000,
        0x416AB3F000000000,
        0x41C1E1A300000000,
        0x4235E2D62C000000,
        0x42CA6016B2D00000,
        0x4380A741A4627800,
        0x44570A0F5040E504,
        0x45515EEC47F6CF7E,
        0x466C662460D49E87,
        0x47AB1559096844FF,
        0x490ED9DA488DD782,
        0x4A9450218A861777,
        0x4C40BA3B268F4739,
        0x4E10520CC039D3F1,
        0x5006CCAB0C4A25DF,
        0x5223B49B3F7FECF1,
        0x5466D2BB6A4B10A5,
        0x56D108269FD210CB,
        0x59635CEAEB2D28C1,
        0x5C1E449FBFFA6C54,
        0x5F00D07A891C58A1,
        0x620A652FC4EA3E3E,
        0x6540A849252D9A4E,
        0x689E7AD75E49B6FB,
        0x6C25264F0C4252A2,
        0x6FD715C79E65B322,
        0x73B3AA61F30E9A19,
        0x77BAA6DC578424F4,
        0x7BED8D7B7390FEEF,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
    ),
    (
        0x4059000000000000,
        0x4059000000000000,
        0x4072C00000000000,
        0x408F400000000000,
        0x40A9000000000000,
        0x40C1940000000000,
        0x40D86A0000000000,
        0x40ED4C0000000000,
        0x40FADB0000000000,
        0x41086A0000000000,
        0x411C138000000000,
        0x4140C8E000000000,
        0x417BA81400000000,
        0x41D1E1A300000000,
        0x4244F46B04000000,
        0x42D902D7BB380000,
        0x4390A741A4627800,
        0x44670A0F5040E504,
        0x45608B2A2C280291,
        0x467D30172AA1A2EF,
        0x47BBD5F0D7E40E06,
        0x491E7E04657A5501,
        0x4AA450218A861777,
        0x4C50BA3B268F4739,
        0x4E210FF60EC817C2,
        0x5016CCAB0C4A25DF,
        0x5233B49B3F7FECF1,
        0x5476D2BB6A4B10A5,
        0x56E19067D4D0A151,
        0x59739AE10E1DB944,
        0x5C2E449FBFFA6C54,
        0x5F10D07A891C58A1,
        0x621B1701DE4EB925,
        0x654ED8D34E547314,
        0x68AD1C26DB7D0DAE,
        0x6C3432F814565A6D,
        0x6FE6AC3F7B919914,
        0x73C3AA61F30E9A19,
        0x77CAA6DC578424F4,
        0x7BFD8D7B7390FEEF,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
        0xFFF8000000000000,
    ),
)


def _f64_from_bits(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(bits)))[0]


def _blind_amount(scaling: int, ante: int) -> float:
    """Port of `jackdaw_data::blind_amount(scaling, ante)` (LuaJIT `get_blind_amount`)."""
    row = _BLIND_AMOUNT_BITS[min(3, max(1, int(scaling))) - 1]
    index = min(len(row) - 1, max(0, int(ante) + 1))
    return _f64_from_bits(row[index])


def _stake_scaling_level(stake: int) -> int:
    """F1 stake scaling level: 1 White/Red, 2 Green/Blue, 3 Purple/Gold."""
    stake_i = int(stake)
    if stake_i >= 6:
        return 3
    if stake_i >= 3:
        return 2
    return 1


def _boss_chip_mult(key: str | None) -> float:
    if key == "bl_wall":
        return 4.0
    if key == "bl_final_vessel":
        return 6.0
    if key == "bl_needle":
        return 1.0
    return 2.0


def _upcoming_boss_target_chips(snapshot: dict[str, Any], ante: int, key: str | None) -> float:
    """F1 public-state boss target chips matching `balatro_core::rules::boss_target_chips`."""
    scaling = _stake_scaling_level(int(snapshot.get("stake", 1) or 1))
    base = _blind_amount(scaling, max(1, int(ante)))
    if not math.isfinite(base):
        return 0.0
    ante_scaling_raw = snapshot.get("ante_scaling", 1.0)
    ante_scaling = 1.0 if ante_scaling_raw is None else float(ante_scaling_raw)
    if not math.isfinite(ante_scaling):
        return 0.0
    return base * _boss_chip_mult(key) * ante_scaling


def estimate_boss_impact_py(
    snapshot: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float]]:
    """Pure-Python public-state boss impact & detail mirroring ``boss.rs``."""
    blind = snapshot.get("blind")
    active_blind = blind if isinstance(blind, dict) and blind.get("is_boss") else None
    upcoming_key = str(snapshot.get("upcoming_boss_key") or "").strip() or None
    if active_blind is not None:
        key = str(active_blind.get("key") or "").strip() or upcoming_key
        active = True
        disabled = bool(active_blind.get("disabled"))
    else:
        key = upcoming_key
        active = False
        disabled = False

    if not key:
        return (
            {"boss_score_ratio": 1.0, "boss_expected_hands_ratio": 0.0},
            {
                "unrestricted_score": 0.0,
                "under_boss_score": 0.0,
                "chips_target": 0.0,
                "available_hands": 0.0,
                "rounds_until_boss": 0.0,
                "joker_chips": 0.0,
                "joker_mult": 0.0,
                # Rust `BossImpactDetail::default()` leaves joker_x_mult at 0.0.
                "joker_x_mult": 0.0,
                "joker_count": 0.0,
            },
        )

    crimson_active = active and key == "bl_final_heart"
    j_chips, j_mult, j_xmult, j_count = _joker_aggregate(snapshot, include_debuffed=crimson_active)
    rounds_until = _rounds_until_boss(snapshot)
    bj_c, bj_m, bj_x, bj_cnt = _joker_aggregate(snapshot, rounds_until=rounds_until)
    avg = _average_card_chips(snapshot)
    unrestricted = _best_proxy_score(snapshot, j_chips, j_mult, j_xmult, avg)

    if disabled:
        under_boss = _best_proxy_score(snapshot, bj_c, bj_m, bj_x, avg)
    elif key == "bl_flint":
        best_flint = 0.0
        for h_idx in range(12):
            c, m = _poker_hand_stats(snapshot, h_idx)
            s = _hand_score_proxy(
                snapshot,
                bj_c,
                bj_m,
                bj_x,
                max(1.0, math.floor(c * 0.5 + 0.5)),
                max(1.0, math.floor(m * 0.5 + 0.5)),
                0.0,
                avg,
            )
            if s > best_flint:
                best_flint = s
        under_boss = best_flint
    elif (
        key == "bl_final_heart"
        and bj_cnt > 0
        and not (active and any(j.get("debuffed") for j in (snapshot.get("jokers") or ())))
    ):
        keep = (bj_cnt - 1) / bj_cnt
        rx = 1.0 + (bj_x - 1.0) * keep if bj_x > 1.0 else bj_x
        under_boss = _best_proxy_score(snapshot, bj_c * keep, bj_m * keep, rx, avg)
    elif key in ("bl_club", "bl_goad", "bl_window", "bl_head"):
        under_boss = _best_proxy_score(snapshot, bj_c, bj_m, bj_x, avg, card_loss=0.25)
    elif key == "bl_plant":
        ds = snapshot.get("deck_summary") or {}
        dt = max(1.0, float(snapshot.get("deck_total", 52)))
        face_ratio = _clamp(float(ds.get("face_cards", 0)) / dt, 0.0, 1.0)
        under_boss = _best_proxy_score(snapshot, bj_c, bj_m, bj_x, avg, card_loss=face_ratio)
    elif key == "bl_final_leaf":
        under_boss = _best_proxy_score(snapshot, bj_c, bj_m, bj_x, avg, card_loss=1.0)
    else:
        under_boss = _best_proxy_score(snapshot, bj_c, bj_m, bj_x, avg)

    score_ratio = (
        1.0 if disabled or unrestricted <= 0.0 else _clamp(under_boss / unrestricted, 0.0, 2.0)
    )

    ante = max(1, int(snapshot.get("ante", 1) or 1))
    if active and active_blind is not None:
        chips_target = float(active_blind.get("chips_required", 0.0) or 0.0)
        if not math.isfinite(chips_target) or chips_target <= 0.0:
            chips_target = float(snapshot.get("blind_chips", 0.0) or 0.0)
        if not math.isfinite(chips_target) or chips_target <= 0.0:
            chips_target = _upcoming_boss_target_chips(snapshot, ante, key)
    else:
        chips_target = _upcoming_boss_target_chips(snapshot, ante, key)
    if not math.isfinite(chips_target):
        chips_target = 0.0

    hands_left_raw = snapshot.get("hands_left", 0)
    try:
        hands_left_i = int(hands_left_raw or 0)
    except TypeError, ValueError, OverflowError:
        hands_left_i = 0
    if active:
        # Snapshot already reflects The Needle, Burglar, Blueprint/Brainstorm, Black Deck, etc.
        available_hands = float(max(1, hands_left_i))
    elif key == "bl_needle":
        # Upcoming The Needle sets hands to 1 after resolution; add Burglar copies held now.
        available_hands = 1.0 + _expected_burglar_bonus(snapshot)
    else:
        available_hands = float(max(1, hands_left_i))

    if under_boss <= 0.0:
        expected_hands_ratio = 4.0
    elif chips_target <= 0.0:
        expected_hands_ratio = 0.0
    else:
        expected_hands_ratio = _clamp(chips_target / under_boss / available_hands, 0.0, 4.0)

    return (
        {
            "boss_score_ratio": float(score_ratio),
            "boss_expected_hands_ratio": float(expected_hands_ratio),
        },
        {
            "unrestricted_score": float(unrestricted),
            "under_boss_score": float(under_boss),
            "chips_target": float(chips_target),
            "available_hands": float(available_hands),
            "rounds_until_boss": float(rounds_until),
            "joker_chips": float(j_chips),
            "joker_mult": float(j_mult),
            "joker_x_mult": float(j_xmult),
            "joker_count": float(j_count),
        },
    )


_PROBE_RANKS: tuple[str, ...] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "Jack",
    "Queen",
    "King",
    "Ace",
)
_PROBE_SUITS: tuple[str, ...] = ("Hearts", "Diamonds", "Clubs", "Spades")
_PROBE_BASELINE_CACHE: dict[str, list[dict[str, Any]]] = {}
_PROBE_BASELINE_CACHE_MAX = 128


def _probe_cache_key(snapshot: dict[str, Any]) -> str:
    jokers = [
        {
            "key": j.get("key"),
            "chips_val": j.get("chips_val", 0.0),
            "mult_val": j.get("mult_val", 0.0),
            "x_mult_val": j.get("x_mult_val", 1.0),
            "edition": j.get("edition"),
            "debuffed": j.get("debuffed"),
            "eternal": j.get("eternal"),
            "perishable": j.get("perishable"),
            "perish_tally": j.get("perish_tally"),
        }
        for j in (snapshot.get("jokers") or ())
    ]
    poker_hands = [
        {
            "level": h.get("level"),
            "chips": h.get("chips"),
            "mult": h.get("mult"),
        }
        for h in (snapshot.get("poker_hands") or ())
        if isinstance(h, dict)
    ]
    payload = {
        "deck_summary": snapshot.get("deck_summary") or {},
        "deck_total": snapshot.get("deck_total", 52),
        "hand_size": snapshot.get("hand_size", len(snapshot.get("hand") or ()) or 8),
        "back": snapshot.get("back"),
        "ante": snapshot.get("ante"),
        "round": snapshot.get("round"),
        "jokers": jokers,
        "poker_hands": poker_hands,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _probe_seed(snapshot: dict[str, Any]) -> int:
    h = 0xCBF29CE484222325
    for token in (
        str(snapshot.get("ante", 1)),
        str(snapshot.get("round", 1)),
        str(snapshot.get("back", "")),
        _probe_cache_key(snapshot),
    ):
        for b in token.encode("utf-8"):
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    _, out = _splitmix64(h)
    return out


def _reconstruct_probe_deck(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    ds = snapshot.get("deck_summary") or {}
    if not isinstance(ds, dict):
        ds = {}
    rank_counts_raw = ds.get("full_deck_rank_counts") or []
    rank_counts = [
        max(0, int(rank_counts_raw[i])) if i < len(rank_counts_raw) else 4 for i in range(13)
    ]
    if not any(rank_counts):
        rank_counts = [4] * 13
    suit_counts_raw = ds.get("suit_counts") or []
    suit_counts = [
        max(0, int(suit_counts_raw[i])) if i < len(suit_counts_raw) else 13 for i in range(4)
    ]
    if not any(suit_counts):
        suit_counts = [13] * 4
    suit_remaining = list(suit_counts)
    suit_cursor = 0
    cards: list[dict[str, Any]] = []
    for rank_idx, count in enumerate(rank_counts):
        rank = _PROBE_RANKS[rank_idx]
        for _ in range(count):
            suit_idx = None
            for offset in range(4):
                cand = (suit_cursor + offset) % 4
                if suit_remaining[cand] > 0:
                    suit_idx = cand
                    break
            if suit_idx is None:
                break
            suit_remaining[suit_idx] -= 1
            suit_cursor = (suit_idx + 1) % 4
            cards.append(
                {
                    "index": len(cards),
                    "sort_id": len(cards) + 1,
                    "rank": rank,
                    "suit": _PROBE_SUITS[suit_idx],
                    "enhancement": None,
                    "edition": None,
                    "seal": None,
                    "debuffed": False,
                    "forced_selection": False,
                    "base_chips": _RANK_NOMINAL_CHIPS.get(rank, 0.0),
                }
            )
    cards.sort(
        key=lambda c: (
            _RANK_NUM.get(str(c.get("rank") or ""), 0),
            _SUIT_CODE_0.get(str(c.get("suit") or ""), 0),
            str(c.get("enhancement") or ""),
            str(c.get("edition") or ""),
            str(c.get("seal") or ""),
            str(c.get("sort_id")),
        )
    )
    for i, card in enumerate(cards):
        card["index"] = i
        card["sort_id"] = i + 1
    return cards


def _probe_snapshot_for_hand(
    snapshot: dict[str, Any], hand: list[dict[str, Any]]
) -> dict[str, Any]:
    probe_snap = dict(snapshot)
    probe_snap.update(
        {
            "phase": "selecting_hand",
            "hand": hand,
            "chips": 0.0,
            "blind_chips": 0.0,
            "hands_left": 2,
            "discards_left": 0,
            "blind": {
                "key": None,
                "name": "",
                "is_boss": False,
                "disabled": True,
                "chips_required": 0.0,
                "mouth_hand": None,
                "eye_hands": [],
            },
        }
    )
    return probe_snap


def _probe_baseline_hands(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    key = _probe_cache_key(snapshot)
    cached = _PROBE_BASELINE_CACHE.get(key)
    if cached is not None:
        return cached
    deck = _reconstruct_probe_deck(snapshot)
    if not deck:
        _PROBE_BASELINE_CACHE[key] = []
        return []
    hand_size_raw = snapshot.get("hand_size")
    try:
        hand_size = int(hand_size_raw) if hand_size_raw is not None else 8
    except TypeError, ValueError:
        hand_size = 8
    hand_len = max(1, min(hand_size, len(deck)))
    order = list(range(len(deck)))
    state = _probe_seed(snapshot)
    for i in range(len(order) - 1, 0, -1):
        state, rnd = _splitmix64(state)
        j = rnd % (i + 1)
        order[i], order[j] = order[j], order[i]
    hands: list[dict[str, Any]] = []
    for k in range(4):
        start = k * hand_len
        if start + hand_len > len(order):
            break
        chosen = [dict(deck[idx]) for idx in order[start : start + hand_len]]
        for i, card in enumerate(chosen):
            card["index"] = i
            card["forced_selection"] = False
            card["debuffed"] = False
            card["base_chips"] = _card_base_chips(card)
        probe_snap = _probe_snapshot_for_hand(snapshot, chosen)
        subsets = build_play_subsets_py(
            probe_snap,
            {"hand_size": len(chosen), "forced_hand_indices": [], "can_play_hand": True},
        )
        combat = subsets.get("combat")
        if not isinstance(combat, dict):
            continue
        play_indices = [int(i) for i in (combat.get("play_indices") or [])]
        if not play_indices:
            continue
        hands.append(
            {
                "hand": chosen,
                "play_indices": play_indices,
                "base_score": max(0.0, float(combat.get("expected_score", 0.0))),
                "base_chips": max(0.0, float(combat.get("best_chips", 0.0))),
                "base_mult": max(0.0, float(combat.get("best_mult", 0.0))),
            }
        )
    if len(_PROBE_BASELINE_CACHE) >= _PROBE_BASELINE_CACHE_MAX:
        _PROBE_BASELINE_CACHE.clear()
    _PROBE_BASELINE_CACHE[key] = hands
    return hands


def _log_ratio_norm(after: float, base: float) -> float:
    if not (math.isfinite(after) and math.isfinite(base)):
        return float("nan")
    delta = math.log1p(max(0.0, after)) - math.log1p(max(0.0, base))
    return _clamp(delta, -10.0, 10.0) / 5.0


def _probe_delta(
    snapshot: dict[str, Any],
    baseline: list[dict[str, Any]],
    edit_jokers,
) -> tuple[float, float, float]:
    if not baseline:
        return 0.0, 0.0, 0.0
    sum_score = sum_chips = sum_mult = 0.0
    count = 0
    held = list(snapshot.get("jokers") or ())
    for entry in baseline:
        edited = edit_jokers(held)
        if edited is None:
            continue
        probe_snap = _probe_snapshot_for_hand(snapshot, entry["hand"])
        probe_snap["jokers"] = edited
        score, _ht, _cnt, chips, mult = evaluate_hand_subset(probe_snap, entry["play_indices"])
        ds = _log_ratio_norm(score, entry["base_score"])
        dc = _log_ratio_norm(chips, entry["base_chips"])
        dm = _log_ratio_norm(mult, entry["base_mult"])
        if not (math.isfinite(ds) and math.isfinite(dc) and math.isfinite(dm)):
            continue
        sum_score += ds
        sum_chips += dc
        sum_mult += dm
        count += 1
    if count <= 0:
        return 0.0, 0.0, 0.0
    n = float(count)
    return sum_score / n, sum_chips / n, sum_mult / n


def _is_joker_card(card: dict[str, Any]) -> bool:
    set_name = str(card.get("set") or "").strip().lower()
    if set_name == "joker":
        return True
    return str(card.get("key") or "").strip().lower().startswith("j_")


def _offer_as_joker(offer: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    out = dict(offer)
    out.setdefault("debuffed", False)
    out.setdefault("eternal", False)
    out.setdefault("perishable", False)
    out.setdefault("perish_tally", 0.0)
    out.setdefault("chips_val", 0.0)
    out.setdefault("mult_val", 0.0)
    out.setdefault("x_mult_val", 1.0)
    out.setdefault("sell_cost", 0)
    out.setdefault("key", str(offer.get("key") or "j_offer"))
    return out


def _probe_delta_for_joker_offer(
    snapshot: dict[str, Any],
    baseline: list[dict[str, Any]],
    offer: dict[str, Any],
) -> tuple[float, float, float]:
    if not baseline:
        return 0.0, 0.0, 0.0
    held = list(snapshot.get("jokers") or ())
    joker_limit = int(snapshot.get("joker_limit", 5) or 5)
    offer_j = _offer_as_joker(offer, snapshot)
    is_negative = _norm_edition(offer_j) == "negative"
    full = len(held) >= joker_limit
    if (not full) or is_negative:
        return _probe_delta(snapshot, baseline, lambda js: [*js, offer_j])
    best: tuple[float, float, float] | None = None
    seen: list[dict[str, Any]] = []
    for pos, held_j in enumerate(held):
        if held_j.get("eternal"):
            continue
        if any(held_j == prev for prev in seen):
            continue
        seen.append(held_j)
        delta = _probe_delta(
            snapshot,
            baseline,
            lambda js, _pos=pos: [
                *(j for idx, j in enumerate(js) if idx != _pos),
                offer_j,
            ],
        )
        if not all(math.isfinite(v) for v in delta):
            continue
        if best is None or delta[0] > best[0]:
            best = delta
    return best if best is not None else (0.0, 0.0, 0.0)


def compute_physics_probe_py(
    snapshot: dict[str, Any],
    mask: dict[str, Any] | None = None,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Pure-Python public-state physics hint + probe detail fallback.

    Mirrors the Rust ``compute_physics_hint`` / ``probe_detail_from_hands`` structure
    from public snapshot summary fields: K=4 deterministic probe hands, best-play
    baseline, held-joker drop deltas, and shop/pack joker offer log-ratio deltas.
    """
    del mask  # probe uses public snapshot state only
    baseline = _probe_baseline_hands(snapshot)
    hint: dict[str, list[float]] = {
        "joker_drop_delta_score": [0.0] * 10,
        "joker_drop_delta_chips": [0.0] * 10,
        "joker_drop_delta_mult": [0.0] * 10,
        "shop_delta_score": [0.0] * 8,
        "shop_delta_chips": [0.0] * 8,
        "shop_delta_mult": [0.0] * 8,
        "pack_delta_score": [0.0] * 5,
        "pack_delta_chips": [0.0] * 5,
        "pack_delta_mult": [0.0] * 5,
    }
    jokers = list(snapshot.get("jokers") or ())
    for idx in range(min(len(jokers), 10)):
        if jokers[idx].get("eternal"):
            continue
        ds, dc, dm = _probe_delta(
            snapshot,
            baseline,
            lambda js, _idx=idx: [
                *(j for pos, j in enumerate(js) if pos != _idx),
            ],
        )
        hint["joker_drop_delta_score"][idx] = ds
        hint["joker_drop_delta_chips"][idx] = dc
        hint["joker_drop_delta_mult"][idx] = dm

    shop_items = list(snapshot.get("shop_items") or ())
    for idx in range(min(len(shop_items), 8)):
        offer = shop_items[idx]
        if not isinstance(offer, dict) or not _is_joker_card(offer):
            continue
        ds, dc, dm = _probe_delta_for_joker_offer(snapshot, baseline, offer)
        hint["shop_delta_score"][idx] = ds
        hint["shop_delta_chips"][idx] = dc
        hint["shop_delta_mult"][idx] = dm

    pack_cards = list(snapshot.get("pack_cards") or ())
    for idx in range(min(len(pack_cards), 5)):
        offer = pack_cards[idx]
        if not isinstance(offer, dict) or not _is_joker_card(offer):
            continue
        ds, dc, dm = _probe_delta_for_joker_offer(snapshot, baseline, offer)
        hint["pack_delta_score"][idx] = ds
        hint["pack_delta_chips"][idx] = dc
        hint["pack_delta_mult"][idx] = dm

    detail: dict[str, Any] = {
        "base_score_mean": 0.0,
        "base_chips_mean": 0.0,
        "base_mult_mean": 0.0,
        "shop_delta_score_min": 0.0,
        "shop_delta_score_max": 0.0,
        "shop_delta_score_mean": 0.0,
        "shop_sell_required": False,
    }
    if baseline:
        n = float(len(baseline))
        detail["base_score_mean"] = (
            sum(math.log1p(max(0.0, h["base_score"])) / 20.0 for h in baseline) / n
        )
        detail["base_chips_mean"] = (
            sum(math.log1p(max(0.0, h["base_chips"])) / 16.0 for h in baseline) / n
        )
        detail["base_mult_mean"] = (
            sum(math.log1p(max(0.0, h["base_mult"])) / 16.0 for h in baseline) / n
        )
    deltas = []
    for idx in range(min(len(shop_items), 8)):
        offer = shop_items[idx]
        if not isinstance(offer, dict) or not _is_joker_card(offer):
            continue
        ds = hint["shop_delta_score"][idx]
        if math.isfinite(ds):
            deltas.append(ds)
    if deltas:
        detail["shop_delta_score_min"] = min(deltas)
        detail["shop_delta_score_max"] = max(deltas)
        detail["shop_delta_score_mean"] = sum(deltas) / float(len(deltas))
        joker_limit = int(snapshot.get("joker_limit", 5) or 5)
        detail["shop_sell_required"] = len(jokers) >= joker_limit
    return hint, detail


def build_physics_hint_py(
    snapshot: dict[str, Any], mask: dict[str, Any] | None = None
) -> dict[str, list[float]]:
    return compute_physics_probe_py(snapshot, mask)[0]


def build_probe_detail_py(
    snapshot: dict[str, Any], mask: dict[str, Any] | None = None
) -> dict[str, Any]:
    return compute_physics_probe_py(snapshot, mask)[1]


def _ps_set(out: list[float], idx: int, value: float) -> None:
    if 0 <= idx < PHYSICS_SUMMARY_DIM:
        out[idx] = _f32(_clamp(value, -10.0, 10.0)) if math.isfinite(value) else 0.0


def _ps_snapshot_int(snapshot: dict[str, Any], key: str, default: int) -> int:
    raw = snapshot.get(key)
    return default if raw is None else int(raw)


def _ps_snapshot_bool(snapshot: dict[str, Any], key: str, default: bool) -> bool:
    raw = snapshot.get(key)
    return default if raw is None else bool(raw)


def _ps_interest_for_dollars(snapshot: dict[str, Any], dollars: int) -> float:
    if _ps_snapshot_bool(snapshot, "no_interest", False):
        return 0.0
    interest_cap = _ps_snapshot_int(snapshot, "interest_cap", 25)
    if interest_cap <= 0:
        return 0.0
    interest_amount = _ps_snapshot_int(snapshot, "interest_amount", 1)
    ticks = min(
        math.floor(max(0, int(dollars)) / 5.0),
        float(interest_cap) / 5.0,
    )
    return float(interest_amount) * float(ticks)


def build_physics_summary_py(
    snapshot: dict[str, Any],
    combat: dict[str, Any] | None,
    play_summary: dict[str, Any] | None,
    boss_detail: dict[str, Any] | None,
    probe_detail: dict[str, Any] | None = None,
) -> list[float]:
    """Assemble the 64-dim ``physics_summary`` mirroring ``build_physics_summary``."""
    out = [0.0] * PHYSICS_SUMMARY_DIM
    if combat is not None:
        ps = play_summary or {}
        total = max(int(ps.get("total_subsets", 0)), 1)
        clearing = int(ps.get("clearing_subsets", 0))
        any_clears = clearing > 0
        raw_score = float(combat.get("expected_score", 0.0))
        best_score = max(0.0, raw_score) if math.isfinite(raw_score) else 0.0
        raw_chips = float(combat.get("best_chips", 0.0))
        best_chips = max(0.0, raw_chips) if math.isfinite(raw_chips) else 0.0
        raw_mult = float(combat.get("best_mult", 0.0))
        best_mult = max(0.0, raw_mult) if math.isfinite(raw_mult) else 0.0
        blind_chips = max(0.0, float(snapshot.get("blind_chips", 0.0)))
        cur_chips = float(snapshot.get("chips", 0.0))
        chips_remaining = max(0.0, blind_chips - cur_chips)
        hands_left = int(snapshot.get("hands_left", 0))
        discards_left = int(snapshot.get("discards_left", 0))
        hl1 = hands_left == 1

        _ps_set(out, 0, 1.0 if any_clears else 0.0)
        _ps_set(out, 1, _clamp(clearing / float(SUBSET_MAX), 0.0, 1.0))
        _ps_set(out, 2, clearing / float(total))
        _ps_set(out, 3, min(best_score / max(chips_remaining, 1.0), 4.0))
        _ps_set(out, 4, _log1p_scaled(best_score, 20.0))
        _ps_set(out, 5, _log1p_scaled(best_chips, 16.0))
        _ps_set(out, 6, _log1p_scaled(best_mult, 16.0))
        ht_id = _HAND_NAME_TO_ID.get(
            str(combat.get("hand_type") or ""),
            min(int(ps.get("best_ht_id", 11)), 11),
        )
        _ps_set(out, 7, ht_id / 11.0)
        play_indices = combat.get("play_indices") or ()
        best_len = min(len(play_indices), 5) if play_indices else int(ps.get("best_len", 0))
        _ps_set(out, 8, best_len / 5.0)
        _ps_set(out, 9, int(ps.get("best_scoring_count", 0)) / 5.0)
        _ps_set(out, 10, 1.0 if hl1 else 0.0)
        _ps_set(out, 11, 1.0 if discards_left == 0 else 0.0)
        _ps_set(out, 12, hands_left / 6.0)
        _ps_set(out, 13, discards_left / 6.0)
        _ps_set(out, 14, 1.0 if (any_clears and hl1) else 0.0)
        _ps_set(out, 15, _log1p_scaled(chips_remaining, 20.0))
        _ps_set(
            out,
            16,
            1.0
            if (
                bool(combat.get("clears_blind"))
                or (blind_chips > 0.0 and cur_chips + best_score >= blind_chips)
            )
            else 0.0,
        )

    bd = boss_detail or {}
    _ps_set(out, 17, _log1p_scaled(float(bd.get("unrestricted_score", 0.0)), 20.0))
    _ps_set(out, 18, _log1p_scaled(float(bd.get("under_boss_score", 0.0)), 20.0))
    _ps_set(out, 19, _log1p_scaled(float(bd.get("chips_target", 0.0)), 20.0))
    _ps_set(out, 20, max(0.0, float(bd.get("available_hands", 0.0))) / 6.0)
    _ps_set(out, 21, max(0.0, float(bd.get("rounds_until_boss", 0.0))) / 3.0)
    _ps_set(out, 22, _log1p_scaled(float(bd.get("joker_chips", 0.0)), 16.0))
    _ps_set(out, 23, _log1p_scaled(float(bd.get("joker_mult", 0.0)), 16.0))
    _ps_set(out, 24, _log1p_scaled(float(bd.get("joker_x_mult", 0.0)), 8.0))
    _ps_set(out, 25, max(0.0, float(bd.get("joker_count", 0.0))) / 10.0)

    pd = probe_detail or {}
    _ps_set(out, 26, float(pd.get("base_score_mean", 0.0)))
    _ps_set(out, 27, float(pd.get("base_chips_mean", 0.0)))
    _ps_set(out, 28, float(pd.get("base_mult_mean", 0.0)))
    _ps_set(out, 29, float(pd.get("shop_delta_score_min", 0.0)))
    _ps_set(out, 30, float(pd.get("shop_delta_score_max", 0.0)))
    _ps_set(out, 31, float(pd.get("shop_delta_score_mean", 0.0)))
    _ps_set(out, 32, 1.0 if pd.get("shop_sell_required") else 0.0)

    # fill_snapshot_physics (indices 33..49)
    idol_suit = snapshot.get("round_idol_suit")
    if idol_suit in _SUIT_CODE_0:
        _ps_set(out, 33, 1.0)
        _ps_set(out, 34, (_SUIT_CODE_0[idol_suit] + 1.0) / 4.0)
    idol_rank = snapshot.get("round_idol_rank")
    if idol_rank in _RANK_NUM:
        _ps_set(out, 35, 1.0)
        _ps_set(out, 36, _RANK_NUM[idol_rank] / 14.0)
    mail_rank = snapshot.get("round_mail_rank")
    if mail_rank in _RANK_NUM:
        _ps_set(out, 37, 1.0)
        _ps_set(out, 38, _RANK_NUM[mail_rank] / 14.0)
    ancient_suit = snapshot.get("round_ancient_suit")
    if ancient_suit in _SUIT_CODE_0:
        _ps_set(out, 39, 1.0)
        _ps_set(out, 40, (_SUIT_CODE_0[ancient_suit] + 1.0) / 4.0)
    castle_suit = snapshot.get("round_castle_suit")
    if castle_suit in _SUIT_CODE_0:
        _ps_set(out, 41, 1.0)
        _ps_set(out, 42, (_SUIT_CODE_0[castle_suit] + 1.0) / 4.0)
    blind = snapshot.get("blind")
    if isinstance(blind, dict):
        mouth = blind.get("mouth_hand")
        if mouth in _HAND_NAME_TO_ID:
            _ps_set(out, 43, 1.0)
            _ps_set(out, 44, _HAND_NAME_TO_ID[mouth] / 11.0)
        eye_hands = blind.get("eye_hands") or ()
        _ps_set(out, 45, min(len(eye_hands), 12) / 12.0)

    interest_amount = _ps_snapshot_int(snapshot, "interest_amount", 1)
    rental_rate_raw = _ps_snapshot_int(snapshot, "rental_rate", 3)
    dollars = _ps_snapshot_int(snapshot, "dollars", 0)
    _ps_set(out, 46, max(0, interest_amount) / 25.0)
    _ps_set(out, 47, max(0, rental_rate_raw) / 10.0)
    _ps_set(out, 48, dollars / 100.0)
    jokers_raw = snapshot.get("jokers") or ()
    jokers = [j for j in jokers_raw if isinstance(j, dict)]
    free_slots = max(0.0, float(_ps_snapshot_int(snapshot, "joker_limit", 5)) - len(jokers))
    _ps_set(out, 49, free_slots / 8.0)

    # H3 public-state economy / shop / pack / hand / consumable features (50..63).
    rentals = [j for j in jokers if bool(j.get("rental"))]
    perishables = [j for j in jokers if bool(j.get("perishable"))]
    tallies: list[float] = []
    for j in perishables:
        raw_tally = j.get("perish_tally", 0.0)
        tally = 0.0 if raw_tally is None else float(raw_tally)
        if math.isfinite(tally):
            tallies.append(tally)
    rental_rate = max(0, rental_rate_raw)
    _ps_set(out, 50, _clamp(len(rentals) * rental_rate, 0.0, 30.0) / 10.0)
    _ps_set(
        out,
        51,
        1.0 if any(0.0 < tally <= 1.0 for tally in tallies) else 0.0,
    )
    _ps_set(out, 52, _clamp(float(len(rentals)), 0.0, 10.0) / 5.0)
    _ps_set(out, 53, _clamp(float(len(perishables)), 0.0, 10.0) / 5.0)
    _ps_set(
        out,
        54,
        0.0 if not tallies else _clamp(min(tallies), 0.0, 5.0) / 5.0,
    )
    no_interest = _ps_snapshot_bool(snapshot, "no_interest", False)
    interest_cap = _ps_snapshot_int(snapshot, "interest_cap", 25)
    held = _ps_interest_for_dollars(snapshot, dollars)
    _ps_set(out, 55, _clamp(held, 0.0, 20.0) / 10.0)
    _ps_set(out, 56, 1.0 if no_interest else 0.0)
    _ps_set(out, 57, _clamp(float(interest_cap), 0.0, 200.0) / 100.0)
    free_rerolls = _ps_snapshot_int(snapshot, "free_rerolls", 0)
    _ps_set(out, 58, _clamp(float(free_rerolls), 0.0, 3.0) / 3.0)
    reroll_cost = _ps_snapshot_int(snapshot, "reroll_cost", 5)
    _ps_set(out, 59, _clamp(float(reroll_cost), 0.0, 30.0) / 15.0)
    _ps_set(out, 60, 1.0 if _ps_snapshot_bool(snapshot, "shop_free", False) else 0.0)
    pack_choices_left = _ps_snapshot_int(snapshot, "pack_choices_left", 0)
    _ps_set(out, 61, _clamp(float(pack_choices_left), 0.0, 4.0) / 2.0)
    hand_size = _ps_snapshot_int(snapshot, "hand_size", 8)
    _ps_set(out, 62, _clamp(float(hand_size), 0.0, 24.0) / 12.0)
    consumable_limit = _ps_snapshot_int(snapshot, "consumable_limit", 2)
    consumables_raw = snapshot.get("consumables") or ()
    free_consumables = max(float(consumable_limit) - len(consumables_raw), 0.0)
    _ps_set(out, 63, _clamp(free_consumables, 0.0, 8.0) / 4.0)
    return out
