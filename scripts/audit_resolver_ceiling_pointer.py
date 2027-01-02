#!/usr/bin/env python3
"""Read-only Gold resolver ceiling audit for the v29 pointer_v1 / v8_physics policy.

Runs the deterministic argmax pointer policy on `GOLD_BENCH_0..499` (stake 8,
stop_on_win=True, max_steps=2000) using public v8 entity-token observations only and
measures the same three structural axes as `audit_resolver_ceiling.py`:

  1. Scaling joker resets / damage
  2. Planet level vs combat most-played poker hand mismatch
  3. Special card loss / non-preservation

Pointer action types are 17-way: play_subset=3, discard_subset=4, sell_joker=13.
No simulator/Rust code, checkpoint, config, or sealed holdout is touched.
Output defaults to `artifacts/resolver_ceiling_audit_pointer.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import audit_gold_losses as agl  # noqa: E402
from balatro_fsd._native import NativeEvalArena  # noqa: E402

from balatro_fsd.training.encoder import HYBRID_OBS_DIM  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    DEFAULT_OBS_VERSION,
    ENTITY_SLOTS,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
    GROUP_FLAT_OFFSETS,
    GROUP_FLAT_OFFSETS_V8,
    GROUP_FLAT_OFFSETS_V10,
    GROUP_MAX_SLOTS,
    OBS_VERSION_AUTO_CHOICES,
    OBS_VERSION_V8,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_flat_dim_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    POKER_HAND_NAMES,
)
from balatro_fsd.training.token_model import (  # noqa: E402
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)
from balatro_fsd.training.token_online import (  # noqa: E402
    ensure_obs_version_match,
    ensure_policy_head_mode_match,
    load_token_checkpoint,
    native_token_tensors,
    sample_pointer_policy,
    slice_token_inputs_for_model,
)

NUM_MACRO_ACTIONS = 36
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
DEFAULT_CHECKPOINT = agl.DEFAULT_CHECKPOINT
DEFAULT_OUT = "artifacts/resolver_ceiling_audit_pointer.json"

PLAY_HAND_ACTION = 3  # pointer_v1 play_subset
DISCARD_ACTION = 4  # pointer_v1 discard_subset
SELL_JOKER_ACTIONS = (13,)  # pointer_v1 sell_joker
# Minimum counter value in the public JokerView scaling_counter field. Ride the Bus
# resets ability.mult to 0, but the token fallback returns extra=1.0; Obelisk resets
# x_mult to 1.0. All other tracked scaling counters bottom out at 0.
COUNTER_BASE = {"j_obelisk": 1.0, "j_ride_the_bus": 1.0}

ENHANCEMENT_NAMES = {
    0: "none",
    1: "bonus",
    2: "mult",
    3: "wild",
    4: "glass",
    5: "steel",
    6: "stone",
    7: "gold",
    8: "lucky",
    9: "unknown",
}
SEAL_NAMES = {0: "none", 1: "red", 2: "blue", 3: "purple", 4: "gold"}
EDITION_NAMES = {0: "none", 1: "foil", 2: "holo", 3: "polychrome", 4: "negative"}

DECK_STAT_KEYS = ("enhanced", "steel", "glass", "gold", "edition", "seal")
# deck_summary feature indices for the six special-card totals (divided by deck_total)
DECK_STAT_FEAT_IDX = {
    "enhanced": 6,
    "steel": 7,
    "glass": 8,
    "gold": 9,
    "edition": 10,
    "seal": 11,
}


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _rate(num: int | float, den: int | float) -> float | None:
    if den <= 0:
        return None
    return round(100.0 * float(num) / float(den), 2)


def _mean(values: list[float], digits: int = 4) -> float | None:
    if not values:
        return None
    return round(float(sum(values)) / len(values), digits)


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": agl._round(float(arr.mean()), 4),
        "p50": agl._round(float(np.percentile(arr, 50)), 4),
        "p90": agl._round(float(np.percentile(arr, 90)), 4),
        "p95": agl._round(float(np.percentile(arr, 95)), 4),
        "max": agl._round(float(arr.max()), 4),
    }


# ---------------------------------------------------------------------------
# Token decoders (public token observations only)
# ---------------------------------------------------------------------------


def _group_slots_v8(group_row: np.ndarray, name: str) -> np.ndarray:
    """Decode a group from v7 (666), v8/v9 (825), or v10_zero_drop (1497) flat rows."""
    row = np.asarray(group_row, dtype=np.float32)
    width = int(row.shape[-1])
    if width == int(GROUP_FLAT_DIM_V10):
        offsets, dims = GROUP_FLAT_OFFSETS_V10, GROUP_DIMS_V10
    elif width == int(GROUP_FLAT_DIM_V8):
        offsets, dims = GROUP_FLAT_OFFSETS_V8, GROUP_DIMS_V8
    else:
        offsets, dims = GROUP_FLAT_OFFSETS, GROUP_DIMS
    idx = TOKEN_GROUPS.index(name)
    start = offsets[idx]
    slots = int(GROUP_MAX_SLOTS[name])
    dim = int(dims[name])
    return row[start : start + slots * dim].reshape(slots, dim)


def _decode_jokers(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots_v8(group_row, "jokers")
    cats = agl._cat_slots(cat_row)
    start_tok = agl.GROUP_TOKEN_START["jokers"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start_tok + slot]):
            continue
        row = feats[slot]
        ent = 16 + slot
        item_id = int(cats[ent, 0])
        eternal, perishable, rental = float(row[7]), float(row[8]), float(row[9])
        out.append(
            {
                "slot": slot,
                "key": agl.ID_TO_ITEM.get(item_id, f"id_{item_id}"),
                "item_id": item_id,
                "xmult": float(row[2]) > 0.001,
                "xmult_log": float(row[2]),
                "x_mult_val": math.exp(min(30.0, float(row[2]) * 2.0)),
                "mult_val": float(row[1]) * 30.0,
                "chips_val": float(row[0]) * 100.0,
                "is_scaling": float(row[3]) > 0.5,
                "scaling_counter": max(0.0, math.expm1(max(0.0, float(row[4]) * 4.0))),
                "eternal": eternal > 0.5,
                "perishable": perishable > 0.5,
                "rental": rental > 0.5,
                "sticker": agl._sticker_label(eternal, perishable, rental),
                "perish_tally": max(0.0, float(row[10]) * 5.0),
            }
        )
    return out


def _decode_hand_cards(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots_v8(group_row, "hand")
    cats = agl._cat_slots(cat_row)
    start_tok = agl.GROUP_TOKEN_START["hand"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start_tok + slot]):
            continue
        cat = cats[slot]  # hand slots start at entity index 0
        row = feats[slot]
        enh = int(cat[5])
        seal = int(cat[6])
        ed = int(cat[4])
        out.append(
            {
                "slot": slot,
                "rank_id": int(cat[2]),
                "suit_id": int(cat[3]),
                "edition_id": ed,
                "edition": EDITION_NAMES.get(ed, f"unknown_{ed}"),
                "enhancement_id": enh,
                "enhancement": ENHANCEMENT_NAMES.get(enh, f"unknown_{enh}"),
                "seal_id": seal,
                "seal": SEAL_NAMES.get(seal, f"unknown_{seal}"),
                "debuffed": bool(float(row[6]) > 0.5),
                "forced_selection": bool(float(row[7]) > 0.5),
            }
        )
    return out


def _card_identity(card: dict[str, Any]) -> tuple[int, int, int, int, int]:
    return (
        int(card["rank_id"]),
        int(card["suit_id"]),
        int(card["edition_id"]),
        int(card["enhancement_id"]),
        int(card["seal_id"]),
    )


def _card_attributes(card: dict[str, Any]) -> list[str]:
    attrs: list[str] = []
    enh = int(card["enhancement_id"])
    if enh == 5:
        attrs.append("steel")
    elif enh == 4:
        attrs.append("glass")
    elif enh == 7:
        attrs.append("gold")
    elif enh not in (0,):
        attrs.append("other_enhancement")
    seal = int(card["seal_id"])
    if seal == 2:
        attrs.append("blue_seal")
    elif seal == 3:
        attrs.append("purple_seal")
    elif seal == 1:
        attrs.append("red_seal")
    elif seal == 4:
        attrs.append("gold_seal")
    ed = int(card["edition_id"])
    if ed:
        attrs.append(f"edition_{EDITION_NAMES.get(ed, str(ed))}")
    return attrs


def _decode_hand_levels(group_row: np.ndarray) -> dict[str, Any]:
    feats = _group_slots_v8(group_row, "hand_levels")[0]
    feats = np.asarray(feats, dtype=np.float64)
    levels: list[int] = []
    played: list[int] = []
    round_played: list[bool] = []
    level_capped: list[bool] = []
    played_capped: list[bool] = []
    for i in range(12):
        base = i * 4
        lvl_raw = max(0.0, float(feats[base]))
        p_raw = max(0.0, float(feats[base + 2]))
        levels.append(int(round(lvl_raw * 8.0)) + 1)
        played.append(int(round(min(1.5, p_raw) * 20.0)))
        round_played.append(bool(float(feats[base + 3]) > 0.5))
        level_capped.append(lvl_raw >= 1.995)
        played_capped.append(p_raw >= 1.495)
    onehot = np.asarray(feats[48:60], dtype=np.float64)
    most_round = int(np.argmax(onehot)) if onehot.size and float(onehot.max()) > 0.5 else None
    return {
        "levels": levels,
        "played": played,
        "round_played": round_played,
        "most_played_round": most_round,
        "level_capped": level_capped,
        "played_capped": played_capped,
    }


def _infer_deck_total(
    deck_feats: np.ndarray, global_row: np.ndarray, prev_total: int | None
) -> int | None:
    """Recover exact deck_total from integral ratios in the public deck_summary token."""
    feats = np.asarray(deck_feats, dtype=np.float64)
    # Full-deck ratios are divided by deck_total. Remaining-pile ratios are divided by
    # deck_remaining and therefore are not used for inferring deck_total.
    full = feats[:25]
    uncapped = full < 1.495
    deck_rem_ratio = float(global_row[15])
    rem_ratio_2 = float(feats[42])
    candidates: list[tuple[float, int, int]] = []
    for deck_total in range(20, 201):
        if uncapped.any():
            scaled = full[uncapped] * float(deck_total)
            err = float(np.max(np.abs(scaled - np.round(scaled))))
        else:
            err = 0.0
        if err > 0.04:
            continue
        ok = True
        for ratio in (deck_rem_ratio, rem_ratio_2):
            if ratio > 1e-6:
                e = abs(ratio * float(deck_total) - round(ratio * float(deck_total)))
                if e > 0.04:
                    ok = False
                    break
        if ok:
            candidates.append((err, deck_total, abs(deck_total - (prev_total or 52))))
    if not candidates:
        return None
    best_err = min(c[0] for c in candidates)
    near = [c for c in candidates if c[0] <= best_err + 1e-5]
    near.sort(key=lambda x: (x[2], x[1]))
    return int(near[0][1])


def _decode_deck_summary(
    group_row: np.ndarray, global_row: np.ndarray, prev_total: int | None
) -> dict[str, Any]:
    feats = _group_slots_v8(group_row, "deck_summary")[0]
    feats = np.asarray(feats, dtype=np.float64)
    total = _infer_deck_total(feats, global_row, prev_total)
    counts: dict[str, int | None] = {k: None for k in DECK_STAT_KEYS}
    if total is not None:
        for key, idx in DECK_STAT_FEAT_IDX.items():
            counts[key] = int(round(max(0.0, float(feats[idx])) * float(total)))
    return {
        "deck_total": total,
        "counts": counts,
        "remaining_ratio": float(feats[42]),
        "enhanced_ratio": float(feats[6]),
        "steel_ratio": float(feats[7]),
        "glass_ratio": float(feats[8]),
        "gold_ratio": float(feats[9]),
        "edition_ratio": float(feats[10]),
        "seal_ratio": float(feats[11]),
    }


# ---------------------------------------------------------------------------
# Episode audit state
# ---------------------------------------------------------------------------


def _new_key_stats() -> dict[str, Any]:
    return {
        "present_decisions": 0,
        "max_counter": 0.0,
        "last_counter": 0.0,
        "decrease_events": 0,
        "reset_events": 0,
        "large_drop_events": 0,
        "damage_events": 0,
        "total_drop": 0.0,
        "max_drop": 0.0,
        "decrease_by_action": {},
        "sold_positive_events": 0,
        "sold_positive_counter_sum": 0.0,
        "removed_other_positive_events": 0,
    }


def _new_special_stats() -> dict[str, Any]:
    return {
        "exposure_card_decisions": 0,
        "decisions_with_special": 0,
        "at_risk_card_decisions": 0,
        "premium_at_risk_decisions": 0,
        "premium_removed_by_play": 0,
        "premium_removed_by_discard": 0,
        "removed_by_play": 0,
        "removed_by_discard": 0,
        "all_cards_at_risk": 0,
        "all_cards_removed": 0,
        "at_risk_by_attr": defaultdict(int),
        "removed_by_play_attr": defaultdict(int),
        "removed_by_discard_attr": defaultdict(int),
        "removed_attr_total": defaultdict(int),
        "play_actions_compared": 0,
        "discard_actions_compared": 0,
    }


class EpisodeAudit:
    def __init__(
        self,
        *,
        seed_idx: int,
        seed_prefix: str,
        stake: int,
        max_steps: int,
        optimize_order: bool = False,
        obs_version: str = OBS_VERSION_V8,
        deck: str = "b_red",
        back: str | None = None,
    ) -> None:
        self.seed_idx = int(seed_idx)
        self.seed = f"{seed_prefix}{self.seed_idx}"
        self.obs_version = normalize_obs_version(obs_version)
        self.arena = NativeEvalArena(
            n_games=1,
            seed_prefix=seed_prefix,
            seed_offset=self.seed_idx,
            stake=int(stake),
            n_slots=1,
            n_threads=1,
            max_steps=int(max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=bool(optimize_order),
            obs_version=self.obs_version,
            deck=str(deck or "b_red"),
            back=back,
        )
        max_slots = int(self.arena.max_slots)
        if max_slots != 1:
            raise RuntimeError(f"expected max_slots=1, got {max_slots}")
        self.obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
        self.masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
        global_dim = global_token_dim_for_version(self.obs_version)
        self.g = np.empty((max_slots, global_dim), dtype=np.float32)
        self.grp = np.empty(
            (max_slots, group_flat_dim_for_version(self.obs_version)),
            dtype=np.float32,
        )
        self.cat = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
        self.pad = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.physics_summary = np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        self.play_masks = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
        self.play_feats = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        self.play_counts = np.empty((max_slots,), dtype=np.int32)
        self.disc_masks = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
        self.disc_feats = np.empty((max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        self.disc_counts = np.empty((max_slots,), dtype=np.int32)
        c_cards = POINTER_NUM_CARD_ENTITIES
        self.action_type_mask = np.empty((max_slots,), dtype=np.uint32)
        self.entity_mask = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        self.card_active = np.zeros((max_slots, c_cards), dtype=np.uint8)
        self.card_min = np.zeros((max_slots, c_cards), dtype=np.uint8)
        self.card_max = np.zeros((max_slots, c_cards), dtype=np.uint8)
        self.card_allowed = np.zeros((max_slots, c_cards), dtype=np.uint32)
        self.card_forced = np.zeros((max_slots, c_cards), dtype=np.uint32)

        self.n_decisions = 0
        self.last_dollars = 0
        self.last_xmult_count = 0
        self.last_hands_left = 0
        self.last_discards_left = 0
        self.last_score_ratio = 0.0
        self.last_phase = ""
        self.prev_dec: dict[str, Any] | None = None
        self.last_levels: list[int] | None = None
        self.last_played_token: list[int] | None = None
        self.total_played_by_hand = [0] * 12

        self.joker_stats: dict[str, dict[str, Any]] = {}
        self.scaling_sell_events: list[dict[str, Any]] = []
        self.scaling_removed_other_events: list[dict[str, Any]] = []
        self.green_joker_discards = 0
        self.green_joker_discards_decrement = 0
        self.ride_the_bus_resets = 0
        self.obelisk_resets = 0

        self.levelup_events = 0
        self.levelup_by_hand = [0] * 12
        self.levelup_by_action: dict[str, int] = {}
        self.levelup_by_hand_action: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.level_decrease_events = 0
        self.played_events = 0
        self.played_events_non_play_action = 0
        self.play_action_missing_played_delta = 0
        self.played_capped_events = 0
        self.played_by_hand_action: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.decision_mismatch_events = 0
        self.decision_mismatch_den = 0

        self.special = _new_special_stats()
        self.deck_total_start: int | None = None
        self.deck_total_end: int | None = None
        self.deck_counts_start: dict[str, int] | None = None
        self.deck_counts_end: dict[str, int] | None = None
        self.deck_drops_by_stat: dict[str, int] = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_gain_by_stat: dict[str, int] = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_drop_events_by_stat: dict[str, int] = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_total_shrink_events = 0
        self.deck_total_grow_events = 0
        self.deck_decode_failures = 0

    # -- state ingestion -------------------------------------------------
    def observe_state(
        self,
        dec: dict[str, Any],
        jokers: list[dict[str, Any]],
        hand_cards: list[dict[str, Any]],
        hand_levels: dict[str, Any],
        deck: dict[str, Any],
    ) -> None:
        for j in jokers:
            if not j.get("is_scaling"):
                continue
            key = str(j["key"])
            st = self.joker_stats.setdefault(key, _new_key_stats())
            counter = float(j.get("scaling_counter", 0.0))
            st["present_decisions"] += 1
            st["last_counter"] = counter
            if counter > float(st["max_counter"]):
                st["max_counter"] = counter

        if dec["phase"] == "selecting_hand":
            special_count = 0
            for card in hand_cards:
                if _card_attributes(card):
                    special_count += 1
                    self.special["exposure_card_decisions"] += 1
            if special_count > 0:
                self.special["decisions_with_special"] += 1

        if deck["deck_total"] is not None:
            if self.deck_total_start is None:
                self.deck_total_start = int(deck["deck_total"])
                self.deck_counts_start = {
                    k: int(v) if v is not None else 0 for k, v in deck["counts"].items()
                }
            self.deck_total_end = int(deck["deck_total"])
            if all(v is not None for v in deck["counts"].values()):
                self.deck_counts_end = {k: int(v) for k, v in deck["counts"].items()}
        else:
            self.deck_decode_failures += 1

        self.last_levels = list(hand_levels["levels"])
        self.last_played_token = list(hand_levels["played"])

    def observe_transition(
        self,
        prev: dict[str, Any],
        dec: dict[str, Any],
        jokers: list[dict[str, Any]],
        hand_cards: list[dict[str, Any]],
        hand_levels: dict[str, Any],
        deck: dict[str, Any],
    ) -> None:
        action = int(prev["action"])
        self._observe_scaling_transition(prev, action, jokers, dec)
        self._observe_hand_special_transition(prev, dec, hand_cards)
        self._observe_hand_level_transition(prev, action, hand_levels)
        self._observe_deck_transition(prev, deck)

        # Decision-level planet-vs-most-played mismatch after updating the transition.
        if dec["phase"] == "selecting_hand":
            lvls = list(hand_levels["levels"])
            max_lvl = max(lvls) if lvls else 1
            total_played = sum(self.total_played_by_hand)
            if max_lvl > 1 and total_played > 0:
                self.decision_mismatch_den += 1
                top_lvl_set = {i for i, v in enumerate(lvls) if v == max_lvl}
                max_played = max(self.total_played_by_hand)
                top_played_set = {
                    i for i, v in enumerate(self.total_played_by_hand) if v == max_played
                }
                if top_lvl_set.isdisjoint(top_played_set):
                    self.decision_mismatch_events += 1

    def _observe_scaling_transition(
        self,
        prev: dict[str, Any],
        action: int,
        cur_jokers: list[dict[str, Any]],
        dec: dict[str, Any],
    ) -> None:
        prev_scaling = [j for j in prev["jokers"] if j.get("is_scaling")]
        if not prev_scaling:
            return
        cur_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for j in cur_jokers:
            if j.get("is_scaling"):
                cur_by_key[str(j["key"])].append(j)
        used: dict[str, set[int]] = defaultdict(set)
        for pj in prev_scaling:
            key = str(pj["key"])
            st = self.joker_stats.setdefault(key, _new_key_stats())
            pc = float(pj.get("scaling_counter", 0.0))
            base = float(COUNTER_BASE.get(key, 0.0))
            pool = cur_by_key.get(key, [])
            pick_idx: int | None = None
            pick_dist = float("inf")
            for idx, cj in enumerate(pool):
                if idx in used[key]:
                    continue
                d = abs(float(cj.get("scaling_counter", 0.0)) - pc)
                if d < pick_dist:
                    pick_dist = d
                    pick_idx = idx
            if pick_idx is None:
                # Joker disappeared between the two observations.
                if action in SELL_JOKER_ACTIONS:
                    ev = {
                        "ante": dec["ante"],
                        "round": dec["round"],
                        "action": action,
                        "key": key,
                        "counter": pc,
                        "base": base,
                    }
                    self.scaling_sell_events.append(ev)
                    if pc > base + 1e-3:
                        st["sold_positive_events"] += 1
                        st["sold_positive_counter_sum"] += pc
                else:
                    ev = {
                        "ante": dec["ante"],
                        "round": dec["round"],
                        "action": action,
                        "prev_phase": prev["phase"],
                        "cur_phase": dec["phase"],
                        "key": key,
                        "counter": pc,
                    }
                    self.scaling_removed_other_events.append(ev)
                    if pc > base + 1e-3:
                        st["removed_other_positive_events"] += 1
                continue
            used[key].add(pick_idx)
            cj = pool[pick_idx]
            cc = float(cj.get("scaling_counter", 0.0))
            if key == "j_green_joker" and action == DISCARD_ACTION:
                self.green_joker_discards += 1
            tol = max(0.02, 0.001 * abs(pc))
            if cc < pc - tol:
                drop = pc - cc
                st["decrease_events"] += 1
                st["damage_events"] += 1
                st["total_drop"] += drop
                st["max_drop"] = max(float(st["max_drop"]), drop)
                by_act = st["decrease_by_action"]
                by_act[str(action)] = int(by_act.get(str(action), 0)) + 1
                is_reset = cc <= base + tol and pc > base + tol
                if is_reset:
                    st["reset_events"] += 1
                if pc > base + tol and (cc - base) <= 0.5 * (pc - base):
                    st["large_drop_events"] += 1
                if key == "j_green_joker" and action == DISCARD_ACTION and pc > 0.0:
                    self.green_joker_discards_decrement += 1
                if key == "j_ride_the_bus" and action == PLAY_HAND_ACTION:
                    self.ride_the_bus_resets += 1
                if key == "j_obelisk" and action == PLAY_HAND_ACTION and is_reset:
                    self.obelisk_resets += 1

    def _observe_hand_special_transition(
        self,
        prev: dict[str, Any],
        dec: dict[str, Any],
        cur_hand: list[dict[str, Any]],
    ) -> None:
        action = int(prev["action"])
        if action not in (PLAY_HAND_ACTION, DISCARD_ACTION):
            return
        # Only compare within the same combat round; if the action cleared the blind the
        # next decision is RoundEval/Shop and hand contents are not comparable.
        if not (
            prev["phase"] == "selecting_hand"
            and dec["phase"] == "selecting_hand"
            and int(prev["ante"]) == int(dec["ante"])
            and int(prev["round"]) == int(dec["round"])
        ):
            return
        prev_hand: list[dict[str, Any]] = prev["hand_cards"]
        if action == PLAY_HAND_ACTION:
            self.special["play_actions_compared"] += 1
        else:
            self.special["discard_actions_compared"] += 1
        self.special["all_cards_at_risk"] += len(prev_hand)

        prev_ids = [_card_identity(c) for c in prev_hand]
        cur_ids = [_card_identity(c) for c in cur_hand]
        info_by_id = {_card_identity(c): c for c in prev_hand}
        for card in prev_hand:
            attrs = _card_attributes(card)
            if attrs:
                self.special["at_risk_card_decisions"] += 1
                if any(a != "other_enhancement" for a in attrs):
                    self.special["premium_at_risk_decisions"] += 1
                for attr in attrs:
                    self.special["at_risk_by_attr"][attr] += 1

        removed = Counter(prev_ids) - Counter(cur_ids)
        for card_id, count in removed.items():
            card = info_by_id[card_id]
            self.special["all_cards_removed"] += int(count)
            attrs = _card_attributes(card)
            if not attrs:
                continue
            premium = any(a != "other_enhancement" for a in attrs)
            for _ in range(int(count)):
                if action == PLAY_HAND_ACTION:
                    self.special["removed_by_play"] += 1
                    if premium:
                        self.special["premium_removed_by_play"] += 1
                    for attr in attrs:
                        self.special["removed_by_play_attr"][attr] += 1
                        self.special["removed_attr_total"][attr] += 1
                else:
                    self.special["removed_by_discard"] += 1
                    if premium:
                        self.special["premium_removed_by_discard"] += 1
                    for attr in attrs:
                        self.special["removed_by_discard_attr"][attr] += 1
                        self.special["removed_attr_total"][attr] += 1

    def _observe_hand_level_transition(
        self, prev: dict[str, Any], action: int, hand_levels: dict[str, Any]
    ) -> None:
        prev_levels = prev["hand_levels"]["levels"]
        cur_levels = hand_levels["levels"]
        for i in range(12):
            if cur_levels[i] > prev_levels[i]:
                delta = int(cur_levels[i] - prev_levels[i])
                self.levelup_events += delta
                self.levelup_by_hand[i] += delta
                act_key = str(action)
                self.levelup_by_action[act_key] = (
                    int(self.levelup_by_action.get(act_key, 0)) + delta
                )
                self.levelup_by_hand_action[POKER_HAND_NAMES[i]][act_key] += delta
            elif cur_levels[i] < prev_levels[i]:
                self.level_decrease_events += int(prev_levels[i] - cur_levels[i])

        prev_played = prev["hand_levels"]["played"]
        cur_played = hand_levels["played"]
        deltas = [int(cur_played[i] - prev_played[i]) for i in range(12)]
        total_delta = sum(d for d in deltas if d > 0)
        if total_delta > 0:
            self.played_events += total_delta
            if action != PLAY_HAND_ACTION:
                self.played_events_non_play_action += total_delta
            for i, d in enumerate(deltas):
                if d > 0:
                    self.total_played_by_hand[i] += d
                    self.played_by_hand_action[POKER_HAND_NAMES[i]][str(action)] += d
            if any(bool(hand_levels["played_capped"][i]) for i, d in enumerate(deltas) if d > 0):
                self.played_capped_events += 1
        elif action == PLAY_HAND_ACTION:
            self.play_action_missing_played_delta += 1

    def _observe_deck_transition(self, prev: dict[str, Any], deck: dict[str, Any]) -> None:
        prev_deck = prev["deck"]
        prev_total = prev_deck.get("deck_total")
        cur_total = deck.get("deck_total")
        if prev_total is not None and cur_total is not None:
            if int(cur_total) < int(prev_total):
                self.deck_total_shrink_events += int(prev_total) - int(cur_total)
            elif int(cur_total) > int(prev_total):
                self.deck_total_grow_events += int(cur_total) - int(prev_total)
        prev_counts = prev_deck.get("counts") or {}
        cur_counts = deck.get("counts") or {}
        for key in DECK_STAT_KEYS:
            a = prev_counts.get(key)
            b = cur_counts.get(key)
            if a is None or b is None:
                continue
            delta = int(b) - int(a)
            if delta < 0:
                self.deck_drops_by_stat[key] += -delta
                self.deck_drop_events_by_stat[key] += 1
            elif delta > 0:
                self.deck_gain_by_stat[key] += delta

    # -- episode summary ------------------------------------------------
    def summary(self, *, won: bool, ante: int, outcome: dict[str, Any]) -> dict[str, Any]:
        levels = self.last_levels or [1] * 12
        max_lvl = max(levels) if levels else 1
        top_level_set = {i for i, v in enumerate(levels) if v == max_lvl}
        played = self.total_played_by_hand
        max_played = max(played) if played else 0
        top_played_set = {i for i, v in enumerate(played) if v == max_played and v > 0}
        if max_lvl > 1 and top_played_set:
            top_level_hand_not_most_played = top_level_set.isdisjoint(top_played_set)
            top_level_hand = min(top_level_set)
            top_played_hand = min(top_played_set) if top_played_set else None
            strict_argmax_mismatch = top_level_hand != min(range(12), key=lambda i: (-played[i], i))
        else:
            top_level_hand_not_most_played = None
            top_level_hand = min(top_level_set) if top_level_set else None
            top_played_hand = min(top_played_set) if top_played_set else None
            strict_argmax_mismatch = None
        levelup_on_never = sum(self.levelup_by_hand[i] for i in range(12) if played[i] == 0)
        special = self.special
        special_removed = int(special["removed_by_play"]) + int(special["removed_by_discard"])
        return {
            "seed_idx": self.seed_idx,
            "seed": self.seed,
            "won": bool(won),
            "ante": int(ante),
            "n_decisions": int(self.n_decisions),
            "scaling_keys_held": sorted(self.joker_stats.keys()),
            "scaling_decrease_events": sum(
                int(v["decrease_events"]) for v in self.joker_stats.values()
            ),
            "scaling_reset_events": sum(int(v["reset_events"]) for v in self.joker_stats.values()),
            "scaling_large_drop_events": sum(
                int(v["large_drop_events"]) for v in self.joker_stats.values()
            ),
            "scaling_sold_positive_events": sum(
                int(v["sold_positive_events"]) for v in self.joker_stats.values()
            ),
            "green_joker_discards": int(self.green_joker_discards),
            "ride_the_bus_resets": int(self.ride_the_bus_resets),
            "obelisk_resets": int(self.obelisk_resets),
            "levelup_events": int(self.levelup_events),
            "levelup_events_on_never_played": int(levelup_on_never),
            "max_hand_level": int(max_lvl),
            "top_level_hand": POKER_HAND_NAMES[top_level_hand]
            if top_level_hand is not None
            else None,
            "top_played_hand": POKER_HAND_NAMES[top_played_hand]
            if top_played_hand is not None
            else None,
            "planet_played_mismatch": top_level_hand_not_most_played,
            "strict_argmax_mismatch": strict_argmax_mismatch,
            "decision_mismatch_events": int(self.decision_mismatch_events),
            "decision_mismatch_den": int(self.decision_mismatch_den),
            "special_exposures": int(special["exposure_card_decisions"]),
            "special_at_risk": int(special["at_risk_card_decisions"]),
            "special_removed_by_play": int(special["removed_by_play"]),
            "special_removed_by_discard": int(special["removed_by_discard"]),
            "special_removed_total": int(special_removed),
            "special_nonpreservation_pct": _rate(
                special_removed, special["at_risk_card_decisions"]
            ),
            "deck_total_start": self.deck_total_start,
            "deck_total_end": self.deck_total_end,
            "deck_counts_start": self.deck_counts_start,
            "deck_counts_end": self.deck_counts_end,
            "deck_drops_by_stat": dict(self.deck_drops_by_stat),
            "deck_gain_by_stat": dict(self.deck_gain_by_stat),
            "joker_stats": self.joker_stats,
            "hand_levels_final": list(levels),
            "played_by_hand": {
                POKER_HAND_NAMES[i]: int(played[i]) for i in range(12) if played[i] > 0
            },
            "death_boss_key": (outcome.get("death") or {}).get("boss_key"),
            "dollars_last": float(self.last_dollars),
            "xmult_count_last": int(self.last_xmult_count),
            "hands_left_last": int(self.last_hands_left),
            "discards_left_last": int(self.last_discards_left),
            "score_ratio_last": float(self.last_score_ratio),
            "phase_last": str(self.last_phase),
        }


# ---------------------------------------------------------------------------
# Collector / aggregation
# ---------------------------------------------------------------------------


class AuditCollector:
    def __init__(self) -> None:
        self.episodes: list[dict[str, Any]] = []
        self.raw_episodes: dict[int, EpisodeAudit] = {}
        self.safety = {"refused_actions": 0, "softlocks": 0}
        self.scaling_global: dict[str, dict[str, Any]] = {}
        self.levelup_by_hand = [0] * 12
        self.levelup_by_action: dict[str, int] = defaultdict(int)
        self.levelup_by_hand_action: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.played_events = 0
        self.played_events_non_play_action = 0
        self.play_action_missing_played_delta = 0
        self.played_capped_events = 0
        self.level_decrease_events = 0
        self.played_by_hand = [0] * 12
        self.played_by_hand_action: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.decision_mismatch_events = 0
        self.decision_mismatch_den = 0
        self.special = _new_special_stats()
        self.green_joker_discards = 0
        self.green_joker_discards_decrement = 0
        self.ride_the_bus_resets = 0
        self.obelisk_resets = 0
        self.scaling_sell_events: list[dict[str, Any]] = []
        self.scaling_removed_other_events: list[dict[str, Any]] = []
        self.deck_drops_by_stat = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_gain_by_stat = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_drop_events_by_stat = {k: 0 for k in DECK_STAT_KEYS}
        self.deck_total_shrink_events = 0
        self.deck_total_grow_events = 0
        self.deck_decode_failures = 0
        self.deck_start_totals: list[float] = []
        self.deck_end_totals: list[float] = []
        self.deck_start_counts: list[float] = []
        self.deck_end_counts: list[float] = []
        self.order_played_hands = 0
        self.order_improved_hands = 0
        self.order_joker_rearranged_hands = 0
        self.order_card_rearranged_hands = 0
        self.order_score_gain_ratio_sum = 0.0

    def add_episode(self, ep: EpisodeAudit, summary: dict[str, Any]) -> None:
        self.episodes.append(summary)
        self.raw_episodes[int(ep.seed_idx)] = ep
        self.green_joker_discards += int(ep.green_joker_discards)
        self.green_joker_discards_decrement += int(ep.green_joker_discards_decrement)
        self.ride_the_bus_resets += int(ep.ride_the_bus_resets)
        self.obelisk_resets += int(ep.obelisk_resets)
        self.scaling_sell_events.extend(ep.scaling_sell_events)
        self.scaling_removed_other_events.extend(ep.scaling_removed_other_events)
        self.levelup_by_action_add(ep)
        for i in range(12):
            self.levelup_by_hand[i] += int(ep.levelup_by_hand[i])
            self.played_by_hand[i] += int(ep.total_played_by_hand[i])
        for hand, act_map in ep.levelup_by_hand_action.items():
            for act, n in act_map.items():
                self.levelup_by_hand_action[hand][str(act)] += int(n)
        for hand, act_map in ep.played_by_hand_action.items():
            for act, n in act_map.items():
                self.played_by_hand_action[hand][str(act)] += int(n)
        self.played_events += int(ep.played_events)
        self.played_events_non_play_action += int(ep.played_events_non_play_action)
        self.play_action_missing_played_delta += int(ep.play_action_missing_played_delta)
        self.played_capped_events += int(ep.played_capped_events)
        self.level_decrease_events += int(ep.level_decrease_events)
        self.decision_mismatch_events += int(ep.decision_mismatch_events)
        self.decision_mismatch_den += int(ep.decision_mismatch_den)
        sp = ep.special
        for k in (
            "exposure_card_decisions",
            "decisions_with_special",
            "at_risk_card_decisions",
            "premium_at_risk_decisions",
            "premium_removed_by_play",
            "premium_removed_by_discard",
            "removed_by_play",
            "removed_by_discard",
            "all_cards_at_risk",
            "all_cards_removed",
            "play_actions_compared",
            "discard_actions_compared",
        ):
            self.special[k] += int(sp[k])
        for k in (
            "at_risk_by_attr",
            "removed_by_play_attr",
            "removed_by_discard_attr",
            "removed_attr_total",
        ):
            for attr, val in sp[k].items():
                self.special[k][attr] += int(val)
        for key in DECK_STAT_KEYS:
            self.deck_drops_by_stat[key] += int(ep.deck_drops_by_stat[key])
            self.deck_gain_by_stat[key] += int(ep.deck_gain_by_stat[key])
            self.deck_drop_events_by_stat[key] += int(ep.deck_drop_events_by_stat[key])
        self.deck_total_shrink_events += int(ep.deck_total_shrink_events)
        self.deck_total_grow_events += int(ep.deck_total_grow_events)
        self.deck_decode_failures += int(ep.deck_decode_failures)
        if ep.deck_total_start is not None:
            self.deck_start_totals.append(float(ep.deck_total_start))
        if ep.deck_total_end is not None:
            self.deck_end_totals.append(float(ep.deck_total_end))
        if ep.deck_counts_start:
            self.deck_start_counts.append(float(sum(ep.deck_counts_start.values())))
        if ep.deck_counts_end:
            self.deck_end_counts.append(float(sum(ep.deck_counts_end.values())))

        won = bool(summary["won"])
        for key, st in ep.joker_stats.items():
            g = self.scaling_global.setdefault(
                key,
                {
                    "episodes_held": 0,
                    "wins_when_held": 0,
                    "present_decisions": 0,
                    "decrease_events": 0,
                    "reset_events": 0,
                    "large_drop_events": 0,
                    "damage_events": 0,
                    "total_drop": 0.0,
                    "max_drop": 0.0,
                    "decrease_by_action": defaultdict(int),
                    "max_counter_max": 0.0,
                    "max_counter_values": [],
                    "final_counter_values": [],
                    "sold_positive_events": 0,
                    "sold_positive_counter_sum": 0.0,
                    "removed_other_positive_events": 0,
                    "episodes_with_decrease": 0,
                    "episodes_with_reset": 0,
                },
            )
            g["episodes_held"] += 1
            g["wins_when_held"] += int(won)
            g["present_decisions"] += int(st["present_decisions"])
            dec_ev = int(st["decrease_events"])
            g["decrease_events"] += dec_ev
            g["reset_events"] += int(st["reset_events"])
            g["large_drop_events"] += int(st["large_drop_events"])
            g["damage_events"] += int(st["damage_events"])
            g["total_drop"] += float(st["total_drop"])
            g["max_drop"] = max(float(g["max_drop"]), float(st["max_drop"]))
            g["max_counter_max"] = max(float(g["max_counter_max"]), float(st["max_counter"]))
            g["max_counter_values"].append(float(st["max_counter"]))
            g["final_counter_values"].append(float(st["last_counter"]))
            g["sold_positive_events"] += int(st["sold_positive_events"])
            g["sold_positive_counter_sum"] += float(st["sold_positive_counter_sum"])
            g["removed_other_positive_events"] += int(st["removed_other_positive_events"])
            if dec_ev > 0:
                g["episodes_with_decrease"] += 1
            if int(st["reset_events"]) > 0:
                g["episodes_with_reset"] += 1
            for act, n in st["decrease_by_action"].items():
                g["decrease_by_action"][str(act)] += int(n)

    def levelup_by_action_add(self, ep: EpisodeAudit) -> None:
        for act, n in ep.levelup_by_action.items():
            self.levelup_by_action[str(act)] += int(n)

    def build_report(
        self,
        *,
        args: argparse.Namespace,
        cfg: dict[str, Any],
        elapsed_s: float,
        total_decisions: int,
        root: Path,
    ) -> dict[str, Any]:
        episodes = self.episodes
        n = len(episodes)
        wins = sum(1 for e in episodes if e["won"])
        losses = n - wins
        mean_ante = _mean([float(e["ante"]) for e in episodes], 3)
        loss_eps = [e for e in episodes if not e["won"]]
        death_profile = {
            "n_lost_runs": len(loss_eps),
            "mean_dollars_at_death": _mean([float(e.get("dollars_last", 0)) for e in loss_eps], 3),
            "pct_deaths_dollars_ge_15": _rate(
                sum(1 for e in loss_eps if float(e.get("dollars_last", 0)) >= 15.0),
                len(loss_eps),
            ),
            "mean_xmult_count_at_death": _mean(
                [float(e.get("xmult_count_last", 0)) for e in loss_eps], 3
            ),
            "pct_deaths_xmult_zero": _rate(
                sum(1 for e in loss_eps if int(e.get("xmult_count_last", 0)) <= 0),
                len(loss_eps),
            ),
        }

        # Scaling aggregates.
        scaling_keys: dict[str, Any] = {}
        for key in sorted(self.scaling_global):
            g = self.scaling_global[key]
            held = int(g["episodes_held"])
            max_vals = g["max_counter_values"]
            final_vals = g["final_counter_values"]
            scaling_keys[key] = {
                "episodes_held": held,
                "episodes_held_pct": _rate(held, n),
                "wins_when_held": int(g["wins_when_held"]),
                "win_rate_when_held_pct": _rate(g["wins_when_held"], held),
                "present_decisions": int(g["present_decisions"]),
                "episodes_with_decrease": int(g["episodes_with_decrease"]),
                "episodes_with_reset": int(g["episodes_with_reset"]),
                "decrease_events": int(g["decrease_events"]),
                "decrease_events_per_held_episode": round(g["decrease_events"] / held, 4)
                if held
                else None,
                "reset_events": int(g["reset_events"]),
                "large_drop_events": int(g["large_drop_events"]),
                "damage_events": int(g["damage_events"]),
                "total_counter_drop": agl._round(g["total_drop"], 4),
                "max_single_drop": agl._round(g["max_drop"], 4),
                "decrease_by_action": dict(
                    sorted(g["decrease_by_action"].items(), key=lambda kv: int(kv[0]))
                ),
                "max_counter": agl._round(g["max_counter_max"], 4),
                "mean_episode_max_counter": _mean(max_vals, 4),
                "mean_episode_final_counter": _mean(final_vals, 4),
                "sold_positive_events": int(g["sold_positive_events"]),
                "sold_positive_counter_sum": agl._round(g["sold_positive_counter_sum"], 4),
                "removed_other_positive_events": int(g["removed_other_positive_events"]),
            }
        any_scaling_eps = [e for e in episodes if e["scaling_keys_held"]]
        eps_with_decrease = [e for e in episodes if int(e["scaling_decrease_events"]) > 0]
        eps_with_reset = [e for e in episodes if int(e["scaling_reset_events"]) > 0]
        eps_with_large = [e for e in episodes if int(e["scaling_large_drop_events"]) > 0]
        total_scaling_dec = 0
        total_dec_events = 0
        total_reset_events = 0
        total_large_events = 0
        for e in episodes:
            total_dec_events += int(e["scaling_decrease_events"])
            total_reset_events += int(e["scaling_reset_events"])
            total_large_events += int(e["scaling_large_drop_events"])
            for key in e["scaling_keys_held"]:
                total_scaling_dec += int(
                    e.get("joker_stats", {}).get(key, {}).get("present_decisions", 0)
                )
        scaling_summary = {
            "episodes_with_any_scaling_joker": len(any_scaling_eps),
            "episodes_with_any_scaling_joker_pct": _rate(len(any_scaling_eps), n),
            "wins_with_any_scaling_joker": sum(1 for e in any_scaling_eps if e["won"]),
            "win_rate_with_any_scaling_joker_pct": _rate(
                sum(1 for e in any_scaling_eps if e["won"]), len(any_scaling_eps)
            ),
            "scaling_joker_present_decisions": int(total_scaling_dec),
            "total_counter_decrease_events": int(total_dec_events),
            "total_reset_events": int(total_reset_events),
            "total_large_drop_events": int(total_large_events),
            "decrease_events_per_episode": agl._round(total_dec_events / n, 4) if n else None,
            "episodes_with_decrease": len(eps_with_decrease),
            "episodes_with_decrease_pct": _rate(len(eps_with_decrease), n),
            "episodes_with_reset": len(eps_with_reset),
            "episodes_with_reset_pct": _rate(len(eps_with_reset), n),
            "episodes_with_large_drop": len(eps_with_large),
            "episodes_with_large_drop_pct": _rate(len(eps_with_large), n),
            "green_joker_discards_while_held": int(self.green_joker_discards),
            "green_joker_discards_with_positive_counter": int(self.green_joker_discards_decrement),
            "ride_the_bus_resets_on_play": int(self.ride_the_bus_resets),
            "obelisk_resets_on_play": int(self.obelisk_resets),
            "positive_scaling_joker_sell_events": sum(
                1
                for ev in self.scaling_sell_events
                if float(ev["counter"]) > float(ev["base"]) + 1e-3
            ),
            "scaling_joker_sell_events": len(self.scaling_sell_events),
            "positive_scaling_joker_removed_other_events": sum(
                1
                for ev in self.scaling_removed_other_events
                if float(ev["counter"]) > float(COUNTER_BASE.get(ev["key"], 0.0)) + 1e-3
            ),
            "scaling_joker_removed_other_events": len(self.scaling_removed_other_events),
            "sell_event_examples": self.scaling_sell_events[:20],
            "removed_other_event_examples": self.scaling_removed_other_events[:20],
            "by_key": scaling_keys,
        }

        # Planet / hand-level aggregates.
        lvlup_eps = [e for e in episodes if int(e["levelup_events"]) > 0]
        maxlvl_eps = [e for e in episodes if int(e["max_hand_level"]) > 1]
        mismatch_eps = [e for e in maxlvl_eps if e.get("planet_played_mismatch") is True]
        strict_mismatch_eps = [e for e in maxlvl_eps if e.get("strict_argmax_mismatch") is True]
        never_played_lvlup_eps = [
            e for e in maxlvl_eps if int(e["levelup_events_on_never_played"]) > 0
        ]
        total_levelups = int(sum(int(e["levelup_events"]) for e in episodes))
        total_levelups_never = int(sum(int(e["levelup_events_on_never_played"]) for e in episodes))
        top_level_hand_dist: dict[str, int] = {}
        top_played_hand_dist: dict[str, int] = {}
        for e in maxlvl_eps:
            th = e.get("top_level_hand")
            ph = e.get("top_played_hand")
            if th:
                top_level_hand_dist[th] = top_level_hand_dist.get(th, 0) + 1
            if ph:
                top_played_hand_dist[ph] = top_played_hand_dist.get(ph, 0) + 1
        planet_summary = {
            "episodes_with_any_hand_levelup": len(lvlup_eps),
            "episodes_with_any_hand_levelup_pct": _rate(len(lvlup_eps), n),
            "episodes_with_max_hand_level_gt1": len(maxlvl_eps),
            "episodes_with_max_hand_level_gt1_pct": _rate(len(maxlvl_eps), n),
            "levelup_events_total": total_levelups,
            "levelup_events_per_episode": agl._round(total_levelups / n, 4) if n else None,
            "levelup_events_by_hand": {
                POKER_HAND_NAMES[i]: int(self.levelup_by_hand[i])
                for i in range(12)
                if self.levelup_by_hand[i] > 0
            },
            "levelup_events_by_action": {
                k: int(v)
                for k, v in sorted(self.levelup_by_action.items(), key=lambda kv: int(kv[0]))
            },
            "levelup_events_by_hand_action": {
                h: {k: int(v) for k, v in sorted(am.items(), key=lambda kv: int(kv[0]))}
                for h, am in sorted(self.levelup_by_hand_action.items())
            },
            "levelup_events_on_never_played_hands": total_levelups_never,
            "levelup_events_on_never_played_hands_pct": _rate(total_levelups_never, total_levelups),
            "episodes_with_levelup_on_never_played_hand": len(never_played_lvlup_eps),
            "planet_level_top_vs_combat_most_played_mismatch_count": len(mismatch_eps),
            "planet_level_top_vs_combat_most_played_mismatch_pct": _rate(
                len(mismatch_eps), len(maxlvl_eps)
            ),
            "planet_level_top_vs_combat_most_played_mismatch_pct_all_episodes": _rate(
                len(mismatch_eps), n
            ),
            "strict_argmax_mismatch_count": len(strict_mismatch_eps),
            "strict_argmax_mismatch_pct": _rate(len(strict_mismatch_eps), len(maxlvl_eps)),
            "decision_level_mismatch_events": int(self.decision_mismatch_events),
            "decision_level_mismatch_den": int(self.decision_mismatch_den),
            "decision_level_mismatch_pct": _rate(
                self.decision_mismatch_events, self.decision_mismatch_den
            ),
            "top_level_hand_distribution": dict(
                sorted(top_level_hand_dist.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "top_played_hand_distribution": dict(
                sorted(top_played_hand_dist.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "combat_played_hands_total": int(sum(self.played_by_hand)),
            "combat_played_by_hand": {
                POKER_HAND_NAMES[i]: int(self.played_by_hand[i])
                for i in range(12)
                if self.played_by_hand[i] > 0
            },
            "combat_played_by_hand_action": {
                h: {k: int(v) for k, v in sorted(am.items(), key=lambda kv: int(kv[0]))}
                for h, am in sorted(self.played_by_hand_action.items())
            },
            "played_events_total": int(self.played_events),
            "played_events_non_play_action": int(self.played_events_non_play_action),
            "play_action_missing_played_delta": int(self.play_action_missing_played_delta),
            "played_capped_events": int(self.played_capped_events),
            "level_decrease_events": int(self.level_decrease_events),
            "hand_level_played_cap_note": "token played feature is min(1.5, played/20) -> exact up to 30 plays per hand",  # noqa: E501
        }

        # Special-card non-preservation aggregates.
        sp = self.special
        special_removed_total = int(sp["removed_by_play"]) + int(sp["removed_by_discard"])
        attrs = sorted(
            set(sp["at_risk_by_attr"].keys())
            | set(sp["removed_by_play_attr"].keys())
            | set(sp["removed_by_discard_attr"].keys())
        )
        by_attr = {}
        for attr in attrs:
            ar = int(sp["at_risk_by_attr"].get(attr, 0))
            rp = int(sp["removed_by_play_attr"].get(attr, 0))
            rd = int(sp["removed_by_discard_attr"].get(attr, 0))
            by_attr[attr] = {
                "at_risk_card_decisions": ar,
                "removed_by_play": rp,
                "removed_by_discard": rd,
                "removed_total": rp + rd,
                "nonpreservation_pct": _rate(rp + rd, ar),
                "play_removal_pct": _rate(rp, ar),
                "discard_removal_pct": _rate(rd, ar),
            }
        eps_any_special_remove = [e for e in episodes if int(e["special_removed_total"]) > 0]
        deck_start_sum = _mean(self.deck_start_counts, 3)
        deck_end_sum = _mean(self.deck_end_counts, 3)
        premium_at_risk = int(sp["premium_at_risk_decisions"])
        premium_removed = int(sp["premium_removed_by_play"]) + int(sp["premium_removed_by_discard"])
        special_summary = {
            "definition": (
                "Hand-level special card = enhancement in {steel,glass,gold,other}, "
                "any seal, or any edition. Premium special = Steel/Glass/Gold (or any "
                "seal/edition), excluding only generic bonus/mult/wild/lucky enhancements. "
                "Non-preservation = that card identity disappears from the hand after "
                "macro 3 PlayHand or macro 4 Discard while the next decision is still "
                "SelectingHand in the same ante/round (so selection is the only removal "
                "mechanism). Deck-level drops are inferred exact counts from public "
                "deck_summary ratios."
            ),
            "special_card_exposure_decision_instances": int(sp["exposure_card_decisions"]),
            "decisions_with_any_special_card": int(sp["decisions_with_special"]),
            "special_at_risk_instances": int(sp["at_risk_card_decisions"]),
            "premium_special_at_risk_instances": premium_at_risk,
            "premium_special_removed_by_play": int(sp["premium_removed_by_play"]),
            "premium_special_removed_by_discard": int(sp["premium_removed_by_discard"]),
            "premium_special_removed_total": premium_removed,
            "premium_special_nonpreservation_rate_pct": _rate(premium_removed, premium_at_risk),
            "premium_special_play_removal_rate_pct": _rate(
                sp["premium_removed_by_play"], premium_at_risk
            ),
            "premium_special_discard_removal_rate_pct": _rate(
                sp["premium_removed_by_discard"], premium_at_risk
            ),
            "special_removed_by_play": int(sp["removed_by_play"]),
            "special_removed_by_discard": int(sp["removed_by_discard"]),
            "special_removed_total": special_removed_total,
            "special_nonpreservation_rate_pct": _rate(
                special_removed_total, sp["at_risk_card_decisions"]
            ),
            "special_play_removal_rate_pct": _rate(
                sp["removed_by_play"], sp["at_risk_card_decisions"]
            ),
            "special_discard_removal_rate_pct": _rate(
                sp["removed_by_discard"], sp["at_risk_card_decisions"]
            ),
            "all_cards_at_risk": int(sp["all_cards_at_risk"]),
            "all_cards_removed": int(sp["all_cards_removed"]),
            "all_cards_removal_rate_pct": _rate(sp["all_cards_removed"], sp["all_cards_at_risk"]),
            "play_actions_compared": int(sp["play_actions_compared"]),
            "discard_actions_compared": int(sp["discard_actions_compared"]),
            "episodes_with_any_special_removed": len(eps_any_special_remove),
            "episodes_with_any_special_removed_pct": _rate(len(eps_any_special_remove), n),
            "by_attribute": by_attr,
            "deck_level": {
                "episodes_with_deck_total_decodable": len(self.deck_start_totals),
                "deck_decode_failures": int(self.deck_decode_failures),
                "mean_deck_total_start": _mean(self.deck_start_totals, 3),
                "mean_deck_total_end": _mean(self.deck_end_totals, 3),
                "mean_sum_over_six_deck_stat_counts_start": deck_start_sum,
                "mean_sum_over_six_deck_stat_counts_end": deck_end_sum,
                "episodes_with_any_special_deck_drop": sum(
                    1 for e in episodes if sum(int(v) for v in e["deck_drops_by_stat"].values()) > 0
                ),
                "episodes_with_glass_drop": sum(
                    1 for e in episodes if int(e["deck_drops_by_stat"]["glass"]) > 0
                ),
                "episodes_with_steel_drop": sum(
                    1 for e in episodes if int(e["deck_drops_by_stat"]["steel"]) > 0
                ),
                "episodes_with_gold_drop": sum(
                    1 for e in episodes if int(e["deck_drops_by_stat"]["gold"]) > 0
                ),
                "episodes_with_enhanced_drop": sum(
                    1 for e in episodes if int(e["deck_drops_by_stat"]["enhanced"]) > 0
                ),
                "episodes_with_seal_drop": sum(
                    1 for e in episodes if int(e["deck_drops_by_stat"]["seal"]) > 0
                ),
                "drops_by_stat": {k: int(v) for k, v in self.deck_drops_by_stat.items()},
                "gains_by_stat": {k: int(v) for k, v in self.deck_gain_by_stat.items()},
                "drop_events_by_stat": {
                    k: int(v) for k, v in self.deck_drop_events_by_stat.items()
                },
                "deck_total_shrink_events": int(self.deck_total_shrink_events),
                "deck_total_grow_events": int(self.deck_total_grow_events),
            },
        }

        ckpt_display = str(args.checkpoint)
        try:
            ckpt_display = str(args.checkpoint.relative_to(root))
        except ValueError:
            ckpt_display = args.checkpoint.name

        report: dict[str, Any] = {
            "meta": {
                "script": "scripts/audit_resolver_ceiling_pointer.py",
                "checkpoint": ckpt_display,
                "policy_head_mode": "pointer_v1",
                "obs_version": normalize_obs_version(getattr(args, "obs_version", OBS_VERSION_V8)),
                "pointer_action_mode": "argmax",
                "seed_prefix": args.seed_prefix,
                "seed_start": int(args.seed_start),
                "games": n,
                "stake": int(args.stake),
                "deck": str(getattr(args, "deck", "b_red") or "b_red"),
                "back": getattr(args, "back", None),
                "max_steps": int(args.max_steps),
                "stop_on_win": True,
                "deterministic_greedy": True,
                "device": str(args.device),
                "elapsed_s": agl._round(elapsed_s, 2),
                "total_decisions": int(total_decisions),
                "config": {
                    "model_type": cfg.get("model_type"),
                    "d_model": cfg.get("d_model"),
                    "num_layers": cfg.get("num_layers"),
                    "nhead": cfg.get("nhead"),
                    "token_groups": cfg.get("token_groups"),
                    "policy_head_mode": cfg.get("policy_head_mode"),
                    "obs_version": cfg.get("obs_version"),
                    "use_split_phase_heads": cfg.get("use_split_phase_heads"),
                    "readout_fuse_mode": cfg.get("readout_fuse_mode"),
                    "use_physics_skip": cfg.get("use_physics_skip", False),
                },
                "observation_contract": "public entity-token observations only via NativeEvalArena",
                "optimize_order": bool(getattr(args, "optimize_order", False)),
            },
            "summary": {
                "games": n,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": _rate(wins, n),
                "mean_ante": mean_ante,
                "refused_actions": int(self.safety["refused_actions"]),
                "softlocks": int(self.safety["softlocks"]),
                "total_decisions": int(total_decisions),
                "mean_decisions_per_episode": agl._round(total_decisions / n, 2) if n else None,
            },
            "area1_scaling_resets_damage": scaling_summary,
            "area2_planet_vs_combat_hands": planet_summary,
            "area3_special_card_loss_nonpreservation": special_summary,
            "death_profile": death_profile,
            "order_optimization": {
                "enabled": bool(getattr(args, "optimize_order", False)),
                "played_hands": int(self.order_played_hands),
                "improved_hands": int(self.order_improved_hands),
                "pct_hands_improved": _rate(self.order_improved_hands, self.order_played_hands),
                "joker_rearrangement_hands": int(self.order_joker_rearranged_hands),
                "joker_rearrangement_rate_pct": _rate(
                    self.order_joker_rearranged_hands, self.order_played_hands
                ),
                "card_rearrangement_hands": int(self.order_card_rearranged_hands),
                "card_rearrangement_rate_pct": _rate(
                    self.order_card_rearranged_hands, self.order_played_hands
                ),
                "mean_score_gain_ratio": (
                    self.order_score_gain_ratio_sum / self.order_improved_hands
                    if self.order_improved_hands
                    else 0.0
                ),
            },
            "per_episode": [
                {
                    k: v
                    for k, v in e.items()
                    if k
                    not in (
                        "joker_stats",
                        "hand_levels_final",
                        "deck_counts_start",
                        "deck_counts_end",
                    )
                }
                for e in sorted(episodes, key=lambda x: int(x["seed_idx"]))
            ],
        }
        return report


# ---------------------------------------------------------------------------
# Batched runner
# ---------------------------------------------------------------------------


def _choose_batch(
    active: list[EpisodeAudit],
) -> tuple[
    list[EpisodeAudit],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
]:
    eps: list[EpisodeAudit] = []
    g_rows: list[np.ndarray] = []
    grp_rows: list[np.ndarray] = []
    cat_rows: list[np.ndarray] = []
    pad_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    ps_rows: list[np.ndarray] = []
    pm_rows: list[np.ndarray] = []
    pf_rows: list[np.ndarray] = []
    pc_rows: list[np.ndarray] = []
    dm_rows: list[np.ndarray] = []
    df_rows: list[np.ndarray] = []
    dc_rows: list[np.ndarray] = []
    at_rows: list[np.ndarray] = []
    em_rows: list[np.ndarray] = []
    ca_rows: list[np.ndarray] = []
    cmin_rows: list[np.ndarray] = []
    cmax_rows: list[np.ndarray] = []
    call_rows: list[np.ndarray] = []
    cfor_rows: list[np.ndarray] = []
    for ep in active:
        k = int(ep.arena.write_batch_into(ep.obs, ep.masks))
        if k <= 0:
            raise RuntimeError(f"arena returned k={k} for active episode {ep.seed}")
        kt = int(ep.arena.write_token_batch_into(ep.g, ep.grp, ep.cat, ep.pad))
        if kt != k or k != 1:
            raise RuntimeError(f"token batch mismatch k={k} kt={kt} for {ep.seed}")
        kps = int(ep.arena.write_physics_summary_into(ep.physics_summary))
        if kps != k:
            raise RuntimeError(f"physics_summary batch mismatch kps={kps} k={k} for {ep.seed}")
        ks = int(
            ep.arena.write_combat_subsets_into(
                ep.play_masks,
                ep.play_feats,
                ep.play_counts,
                ep.disc_masks,
                ep.disc_feats,
                ep.disc_counts,
            )
        )
        if ks != k:
            raise RuntimeError(f"subset batch mismatch ks={ks} k={k} for {ep.seed}")
        kp = int(
            ep.arena.write_pointer_mask_batch_into(
                ep.action_type_mask,
                ep.entity_mask,
                ep.card_active,
                ep.card_min,
                ep.card_max,
                ep.card_allowed,
                ep.card_forced,
            )
        )
        if kp != k:
            raise RuntimeError(f"pointer mask mismatch kp={kp} k={k} for {ep.seed}")
        eps.append(ep)
        g_rows.append(ep.g[:1])
        grp_rows.append(ep.grp[:1])
        cat_rows.append(ep.cat[:1])
        pad_rows.append(ep.pad[:1])
        mask_rows.append(ep.masks[:1])
        ps_rows.append(ep.physics_summary[:1])
        pm_rows.append(ep.play_masks[:1])
        pf_rows.append(ep.play_feats[:1])
        pc_rows.append(ep.play_counts[:1])
        dm_rows.append(ep.disc_masks[:1])
        df_rows.append(ep.disc_feats[:1])
        dc_rows.append(ep.disc_counts[:1])
        at_rows.append(ep.action_type_mask[:1])
        em_rows.append(ep.entity_mask[:1])
        ca_rows.append(ep.card_active[:1])
        cmin_rows.append(ep.card_min[:1])
        cmax_rows.append(ep.card_max[:1])
        call_rows.append(ep.card_allowed[:1])
        cfor_rows.append(ep.card_forced[:1])
    subset = {
        "play_masks": np.concatenate(pm_rows, axis=0),
        "play_feats": np.concatenate(pf_rows, axis=0),
        "play_counts": np.concatenate(pc_rows, axis=0),
        "disc_masks": np.concatenate(dm_rows, axis=0),
        "disc_feats": np.concatenate(df_rows, axis=0),
        "disc_counts": np.concatenate(dc_rows, axis=0),
    }
    pointer = {
        "action_type_mask": np.concatenate(at_rows, axis=0),
        "entity_mask": np.concatenate(em_rows, axis=0),
        "card_active": np.concatenate(ca_rows, axis=0),
        "card_min": np.concatenate(cmin_rows, axis=0),
        "card_max": np.concatenate(cmax_rows, axis=0),
        "card_allowed": np.concatenate(call_rows, axis=0),
        "card_forced": np.concatenate(cfor_rows, axis=0),
    }
    return (
        eps,
        np.concatenate(g_rows, axis=0),
        np.concatenate(grp_rows, axis=0),
        np.concatenate(cat_rows, axis=0),
        np.concatenate(pad_rows, axis=0),
        np.concatenate(mask_rows, axis=0),
        subset,
        pointer,
        np.concatenate(ps_rows, axis=0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT))
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-prefix", default="DIAG_PROBE_G_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--pool", type=int, default=16)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_AUTO_CHOICES,
        default="auto",
        help="Checkpoint observation layout (default auto: detect from checkpoint).",
    )
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back center key for native audit arena (default b_red).",
    )
    parser.add_argument(
        "--back",
        default=None,
        help="Optional back center alias overriding --deck (default None -> use --deck).",
    )
    parser.add_argument(
        "--optimize-order",
        action="store_true",
        help="Enable pure-physics legal joker/card order optimization.",
    )
    args = parser.parse_args()

    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = torch.device(args.device)
    root = Path(__file__).resolve().parents[1]
    if not args.checkpoint.is_absolute():
        args.checkpoint = root / args.checkpoint
    if not args.out.is_absolute():
        args.out = root / args.out
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    _log(f"loading checkpoint {args.checkpoint.name}")
    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        args.checkpoint,
        device,
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
    )
    if str(args.obs_version).strip().lower() == "auto":
        requested_version = normalize_obs_version(cfg.get("obs_version", DEFAULT_OBS_VERSION))
    else:
        requested_version = ensure_obs_version_match(
            cfg, args.obs_version, source=str(args.checkpoint)
        )
    ensure_policy_head_mode_match(cfg, "pointer_v1", source=str(args.checkpoint))
    args.obs_version = requested_version
    if not bool(getattr(model, "enable_subset_scorer", False)):
        raise RuntimeError("pointer_v1 audit requires a model with enable_subset_scorer=True")
    physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM) if physics_skip else 0
    )
    collector = AuditCollector()

    pool = max(1, int(args.pool))
    n_games = int(args.games)
    next_seed = int(args.seed_start)
    active: list[EpisodeAudit] = []
    finished = 0
    total_decisions = 0
    t0 = time.monotonic()

    while next_seed < int(args.seed_start) + n_games or active:
        while len(active) < pool and next_seed < int(args.seed_start) + n_games:
            active.append(
                EpisodeAudit(
                    seed_idx=next_seed,
                    seed_prefix=args.seed_prefix,
                    stake=int(args.stake),
                    max_steps=int(args.max_steps),
                    optimize_order=bool(args.optimize_order),
                    obs_version=requested_version,
                    deck=str(getattr(args, "deck", "b_red") or "b_red"),
                    back=getattr(args, "back", None),
                )
            )
            next_seed += 1
        (
            eps,
            g_buf,
            grp_buf,
            cat_buf,
            pad_buf,
            mask_buf,
            subset_buf,
            pointer_buf,
            ps_buf,
        ) = _choose_batch(active)
        if not eps:
            break
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            g_buf,
            grp_buf,
            cat_buf,
            pad_buf,
            device=device,
            obs_version=requested_version,
        )
        ps_t = (
            torch.from_numpy(
                np.ascontiguousarray(ps_buf[:, :physics_skip_dim], dtype=np.float32)
            ).to(device)
            if physics_skip
            else None
        )
        subset_kwargs = {
            "play_masks": torch.from_numpy(
                np.ascontiguousarray(subset_buf["play_masks"], dtype=np.int64)
            ).to(device),
            "play_feats": torch.from_numpy(subset_buf["play_feats"]).to(device),
            "play_counts": torch.from_numpy(
                np.ascontiguousarray(subset_buf["play_counts"], dtype=np.int64)
            ).to(device),
            "disc_masks": torch.from_numpy(
                np.ascontiguousarray(subset_buf["disc_masks"], dtype=np.int64)
            ).to(device),
            "disc_feats": torch.from_numpy(subset_buf["disc_feats"]).to(device),
            "disc_counts": torch.from_numpy(
                np.ascontiguousarray(subset_buf["disc_counts"], dtype=np.int64)
            ).to(device),
        }
        at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
        action_type_mask_t = torch.from_numpy(
            ((pointer_buf["action_type_mask"][:, None] >> at_bits[None, :]) & np.uint32(1)).astype(
                bool
            )
        ).to(device)
        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        entity_mask_t = torch.from_numpy(
            (
                (pointer_buf["entity_mask"][:, :, None] >> ent_shifts[None, None, :]) & np.uint64(1)
            ).astype(bool)
        ).to(device)
        card_active_t = torch.from_numpy(pointer_buf["card_active"].astype(np.int64)).to(device)
        card_min_t = torch.from_numpy(pointer_buf["card_min"].astype(np.int64)).to(device)
        card_max_t = torch.from_numpy(pointer_buf["card_max"].astype(np.int64)).to(device)
        card_allowed_t = torch.from_numpy(pointer_buf["card_allowed"].astype(np.int64)).to(device)
        card_forced_t = torch.from_numpy(pointer_buf["card_forced"].astype(np.int64)).to(device)
        with torch.no_grad():
            g_s, grp_s, cat_s, pad_s = slice_token_inputs_for_model(
                model, g_t, list(grp_t), cat_t, pad_t
            )
            fwd_kwargs: dict[str, Any] = {"entity_mask": entity_mask_t}
            if ps_t is not None:
                fwd_kwargs["physics_summary"] = ps_t
            out = model(g_s, grp_s, cat_s, pad_s, **subset_kwargs, **fwd_kwargs)
            pointer_sample = sample_pointer_policy(
                model,
                out,
                action_type_mask=action_type_mask_t,
                entity_mask=entity_mask_t,
                pad_mask=pad_t,
                card_active=card_active_t,
                card_min=card_min_t,
                card_max=card_max_t,
                card_allowed=card_allowed_t,
                card_forced=card_forced_t,
                action_mode="argmax",
            )
            actions_np = (
                pointer_sample["action_types"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            entity_slots_np = (
                pointer_sample["entity_slots"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            card_targets_np = (
                pointer_sample["card_targets"].detach().cpu().numpy().astype(np.int64, copy=False)
            )
            card_masks = np.zeros(len(eps), dtype=np.uint32)
            p_logits = out["play_subset_logits"].detach().float().cpu().numpy()
            d_logits = out["disc_subset_logits"].detach().float().cpu().numpy()
            selecting = g_buf[:, :6].argmax(axis=1) == 1
            for row in np.nonzero(selecting & (actions_np == 3))[0]:
                cnt = int(subset_buf["play_counts"][row])
                if cnt > 0:
                    slot = int(np.argmax(p_logits[row, :cnt]))
                    card_masks[row] = int(subset_buf["play_masks"][row, slot])
            for row in np.nonzero(selecting & (actions_np == 4))[0]:
                cnt = int(subset_buf["disc_counts"][row])
                if cnt > 0:
                    slot = int(np.argmax(d_logits[row, :cnt]))
                    card_masks[row] = int(subset_buf["disc_masks"][row, slot])

        next_active: list[EpisodeAudit] = []
        for r, ep in enumerate(eps):
            action = int(actions_np[r])
            action_type_mask_bits = int(pointer_buf["action_type_mask"][r])
            action_mask = [
                bool((action_type_mask_bits >> t) & 1) for t in range(POINTER_NUM_ACTION_TYPES)
            ]
            g_row = g_buf[r]
            grp_row = grp_buf[r]
            cat_row = cat_buf[r]
            pad_row = pad_buf[r]
            dec = agl._decode_global_row(g_row)
            jokers = _decode_jokers(grp_row, cat_row, pad_row)
            hand_cards = _decode_hand_cards(grp_row, cat_row, pad_row)
            hand_levels = _decode_hand_levels(grp_row)
            deck = _decode_deck_summary(
                grp_row,
                g_row,
                ep.prev_dec["deck"]["deck_total"] if ep.prev_dec is not None else ep.deck_total_end,
            )
            ep.n_decisions += 1
            ep.last_dollars = int(dec.get("dollars", 0))
            ep.last_xmult_count = int(dec.get("xmult_count", 0))
            ep.last_hands_left = int(dec.get("hands_left", 0))
            ep.last_discards_left = int(dec.get("discards_left", 0))
            ep.last_score_ratio = float(dec.get("score_ratio", 0.0))
            ep.last_phase = str(dec.get("phase", ""))
            if ep.prev_dec is not None:
                ep.observe_transition(ep.prev_dec, dec, jokers, hand_cards, hand_levels, deck)
            ep.observe_state(dec, jokers, hand_cards, hand_levels, deck)

            # Store the current decision as the pre-action snapshot for the next transition.
            ep.prev_dec = {
                "phase": dec["phase"],
                "ante": dec["ante"],
                "round": dec["round"],
                "action": action,
                "action_mask": action_mask,
                "jokers": jokers,
                "hand_cards": hand_cards,
                "hand_levels": hand_levels,
                "deck": deck,
            }

            ep.arena.step_batch_pointer(
                np.asarray([action], dtype=np.uint8),
                np.asarray([entity_slots_np[r]], dtype=np.uint8),
                np.ascontiguousarray(card_masks[r : r + 1], dtype=np.uint32),
                np.ascontiguousarray(card_targets_np[r : r + 1], dtype=np.uint32),
                batch_latency_ms=0.0,
            )
            total_decisions += 1
            if ep.arena.is_done:
                summary = json.loads(ep.arena.summary_json())
                collector.safety["refused_actions"] += int(summary.get("refused_actions", 0))
                collector.safety["softlocks"] += int(summary.get("softlocks", 0))
                oo = summary.get("order_optimization") or {}
                collector.order_played_hands += int(oo.get("played_hands", 0))
                collector.order_improved_hands += int(oo.get("improved_hands", 0))
                collector.order_joker_rearranged_hands += int(
                    oo.get("joker_rearrangement_hands", 0)
                )
                collector.order_card_rearranged_hands += int(oo.get("card_rearrangement_hands", 0))
                collector.order_score_gain_ratio_sum += float(
                    oo.get("mean_score_gain_ratio", 0.0)
                ) * int(oo.get("improved_hands", 0))
                raw_outcomes = summary.get("outcomes") or []
                if len(raw_outcomes) != 1:
                    raise RuntimeError(f"expected 1 outcome for {ep.seed}, got {len(raw_outcomes)}")
                outcome = raw_outcomes[0]
                if str(outcome.get("seed")) != ep.seed:
                    raise RuntimeError(
                        f"seed mismatch: expected {ep.seed}, got {outcome.get('seed')}"
                    )
                won = bool(outcome.get("won", False))
                ante = int(outcome.get("ante", 0))
                ep_summary = ep.summary(won=won, ante=ante, outcome=outcome)
                collector.add_episode(ep, ep_summary)
                finished += 1
                if finished % 25 == 0 or finished == n_games:
                    _log(
                        f"finished {finished}/{n_games} decisions={total_decisions} "
                        f"elapsed={time.monotonic() - t0:.1f}s"
                    )
            else:
                next_active.append(ep)
        active = next_active

    report = collector.build_report(
        args=args,
        cfg=cfg,
        elapsed_s=time.monotonic() - t0,
        total_decisions=total_decisions,
        root=root,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(agl._json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _log(f"saved {args.out}")
    _log(
        "headline: "
        + json.dumps(
            {
                "games": len(collector.episodes),
                "wins": sum(1 for e in collector.episodes if e["won"]),
                "mean_ante": agl._mean([float(e["ante"]) for e in collector.episodes], 3),
                "scaling_decrease_events": report["area1_scaling_resets_damage"][
                    "total_counter_decrease_events"
                ],
                "scaling_reset_events": report["area1_scaling_resets_damage"]["total_reset_events"],
                "planet_played_mismatch_pct": report["area2_planet_vs_combat_hands"][
                    "planet_level_top_vs_combat_most_played_mismatch_pct"
                ],
                "special_nonpreservation_pct": report["area3_special_card_loss_nonpreservation"][
                    "special_nonpreservation_rate_pct"
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
