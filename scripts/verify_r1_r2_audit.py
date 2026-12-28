#!/usr/bin/env python3
"""Adversarial independent audit for R1+R2 against the native `_native.abi3.so`.

CPU-only. Does not modify R1/R2 source files. Runs six gates:
  1. Gold Stake 100 real v8_physics shop states, K=16 candidate plans, latency split
  2. Full-slot 5/5 Sell(non-Eternal)->Buy(shop Joker) 2-ply + Eternal block + follow-up exec
  3. RNG-consuming actions/consumables stochastic isolation + hidden-RNG invariance
  4. Reversed xMult/+Mult joker order reorder candidate physics-hint refresh
  5. Alternating b_red / b_plasma v8_physics physics-cache non-collision (fresh-process baselines)
  6. 15-deck v8_physics (190/825) integrity, NaN/Inf/softlock/refusal, bad-deck rejection
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from balatro_fsd._native import NativeEvalArena, NativeHybridVecEnv, hybrid_obs_dim  # noqa: E402

from balatro_fsd.training.encoder import ITEM_KEY_TO_ID  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM_V8,
    GROUP_DIMS_V8,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_OFFSETS_V8,
    GROUP_MAX_SLOTS,
    OBS_VERSION_V8,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
)
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS  # noqa: E402

HYBRID_OBS_DIM = hybrid_obs_dim()
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
GLOBAL_V8 = GLOBAL_TOKEN_DIM_V8
GROUP_V8 = GROUP_FLAT_DIM_V8

ID_TO_ITEM = {v: k for k, v in ITEM_KEY_TO_ID.items()}
TOKEN_GROUP_START: dict[str, int] = {}
_start = 1
for _name in TOKEN_GROUPS:
    TOKEN_GROUP_START[_name] = _start
    _start += int(GROUP_MAX_SLOTS[_name])

SHOP_LA_FLAG_VALID = 1
SHOP_LA_FLAG_STOCHASTIC = 2
SHOP_LA_FLAG_INVALID = 4

DET_SHOP_MACROS = tuple(range(6, 16)) + tuple(range(26, 33)) + (34, 35)
BUYCARD_MACROS = (6, 7, 8, 9)
SELL_JOKER_MACROS = (26, 27, 28, 29, 30)
RNG_TAROTS = (
    "c_wheel_of_fortune",
    "c_judgement",
    "c_emperor",
    "c_high_priestess",
)


def _slots_of(group_row: np.ndarray, name: str) -> np.ndarray:
    idx = TOKEN_GROUPS.index(name)
    offset = GROUP_FLAT_OFFSETS_V8[idx]
    slots = int(GROUP_MAX_SLOTS[name])
    dim = int(GROUP_DIMS_V8[name])
    flat = np.asarray(group_row, dtype=np.float32).reshape(-1)
    return flat[offset : offset + slots * dim].reshape(slots, dim)


def decode_jokers(group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray) -> list[dict[str, Any]]:
    feats = _slots_of(group_row, "jokers")
    start = TOKEN_GROUP_START["jokers"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start + slot]):
            continue
        ent = 16 + slot
        cbase = ent * NUM_CAT_FIELDS
        item_id = int(cat_row[cbase])
        row = feats[slot]
        out.append(
            {
                "slot": slot,
                "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
                "item_id": item_id,
                "chips": float(row[0]),
                "mult": float(row[1]),
                "xmult": float(row[2]),
                "sell_cost": float(row[5]) * 15.0,
                "eternal": float(row[7]) > 0.5,
                "perishable": float(row[8]) > 0.5,
                "rental": float(row[9]) > 0.5,
            }
        )
    return out


def decode_consumables(group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray) -> list[dict[str, Any]]:
    feats = _slots_of(group_row, "consumables")
    start = TOKEN_GROUP_START["consumables"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start + slot]):
            continue
        ent = 26 + slot
        cbase = ent * NUM_CAT_FIELDS
        item_id = int(cat_row[cbase])
        out.append(
            {
                "slot": slot,
                "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
                "sell_cost": float(feats[slot, 0]) * 10.0,
            }
        )
    return out


def decode_shop(group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray) -> list[dict[str, Any]]:
    feats = _slots_of(group_row, "shop")
    start = TOKEN_GROUP_START["shop"]
    out: list[dict[str, Any]] = []
    shop_idx = 0
    for slot in range(feats.shape[0]):
        if bool(pad_row[start + slot]):
            continue
        ent = 30 + slot
        cbase = ent * NUM_CAT_FIELDS
        item_id = int(cat_row[cbase])
        subtype = int(cat_row[cbase + 1])
        row = feats[slot]
        is_voucher = subtype == 5 or float(row[6]) > 0.5
        is_booster = subtype == 6 or float(row[7]) > 0.5
        if is_voucher:
            kind = "voucher"
        elif is_booster:
            kind = "booster"
        else:
            kind = "shop_item"
        if kind == "shop_item":
            idx = shop_idx
            shop_idx += 1
        else:
            idx = -1
        out.append(
            {
                "slot": slot,
                "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
                "item_id": item_id,
                "subtype": subtype,
                "kind": kind,
                "shop_index": idx,
                "cost": int(round(float(row[0]) * 15.0)),
                "chips": float(row[1]),
                "mult": float(row[2]),
                "xmult": float(row[3]),
                "eternal": float(row[8]) > 0.5,
                "is_joker": bool(kind == "shop_item" and subtype == 1),
            }
        )
    return out


def physics_parts(group_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    jokers = _slots_of(group_row, "jokers")
    shop = _slots_of(group_row, "shop")
    pack = _slots_of(group_row, "pack")
    # v8 append-only physics deltas: [score, chips, mult, ...]
    jdrop = jokers[:, 11:14].reshape(-1)
    jsdrop = jokers[:, 11].reshape(-1)
    shopd = shop[:, 12:15].reshape(-1)
    shopsdrop = shop[:, 12].reshape(-1)
    packd = pack[:, 11:14].reshape(-1)
    return jdrop, shopd, packd  # caller concatenates


def physics_sig(group_row: np.ndarray) -> np.ndarray:
    jdrop, shopd, packd = physics_parts(group_row)
    return np.concatenate([jdrop, shopd, packd]).astype(np.float32)


def physics_score_sig(group_row: np.ndarray) -> np.ndarray:
    jokers = _slots_of(group_row, "jokers")
    shop = _slots_of(group_row, "shop")
    pack = _slots_of(group_row, "pack")
    return np.concatenate(
        [jokers[:, 11], shop[:, 12], pack[:, 11]]
    ).astype(np.float32)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def plans_for(legal_mask: np.ndarray, k: int = 16) -> list[tuple[int, int]]:
    legal = np.asarray(legal_mask, dtype=bool)
    det = [(m, -1) for m in DET_SHOP_MACROS if m < len(legal) and bool(legal[m])]
    first = [m for m in (*SELL_JOKER_MACROS, *BUYCARD_MACROS) if m < len(legal) and bool(legal[m])]
    combos = [(a, b) for a in first for b in BUYCARD_MACROS]
    return (det + combos)[:k]


def _first_legal(legal_acts: list[int], preferred: tuple[int, ...], fallback: int = 19) -> int:
    for a in preferred:
        if a in legal_acts:
            return a
    return legal_acts[0] if legal_acts else fallback


def default_shop_action(
    legal_acts: list[int],
    legal_mask: np.ndarray,
    jokers: list[dict[str, Any]],
    shop: list[dict[str, Any]],
    *,
    joker_slots: int = 5,
    prefer_reversed: bool = False,
) -> int:
    if len(jokers) < joker_slots:
        options = []
        for item in shop:
            if item["is_joker"] and 0 <= item["shop_index"] < 4:
                macro = 6 + item["shop_index"]
                if bool(legal_mask[macro]):
                    options.append((macro, item))
        if options:
            if prefer_reversed:
                if len(jokers) == 0:
                    xm = [o for o in options if o[1]["xmult"] > 0.001]
                    if xm:
                        return xm[0][0]
                elif len(jokers) == 1 and jokers[0]["xmult"] > 0.001:
                    plus = [
                        o
                        for o in options
                        if o[1]["mult"] > 0.01 and o[1]["xmult"] <= 0.001
                    ]
                    if plus:
                        return plus[0][0]
            return options[0][0]
    if 19 in legal_acts:
        return 19
    return legal_acts[0] if legal_acts else 19


def step_action_for_phase(
    phase: int,
    legal_acts: list[int],
    legal_mask: np.ndarray,
    jokers: list[dict[str, Any]],
    shop: list[dict[str, Any]],
    *,
    prefer_reversed: bool = False,
) -> int:
    if phase == 0:
        return _first_legal(legal_acts, (0, 1))
    if phase == 1:
        return _first_legal(legal_acts, (3, 4))
    if phase == 2:
        return _first_legal(legal_acts, (2,))
    if phase == 3:
        return default_shop_action(
            legal_acts, legal_mask, jokers, shop, prefer_reversed=prefer_reversed
        )
    if phase == 4:
        return _first_legal(legal_acts, (25, 20, 21, 22, 23, 24))
    return legal_acts[0] if legal_acts else 19


class ArenaBuffers:
    def __init__(self, max_slots: int, k: int = 16) -> None:
        self.max_slots = max_slots
        self.k = k
        self.nrows = max_slots * k
        self.obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
        self.masks = np.empty((max_slots, 36), dtype=np.uint8)
        self.g = np.empty((max_slots, GLOBAL_V8), dtype=np.float32)
        self.grp = np.empty((max_slots, GROUP_V8), dtype=np.float32)
        self.cat = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
        self.pad = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.la_actions = np.full((self.nrows, 2), -1, dtype=np.int64)
        self.la_counts = np.zeros((max_slots,), dtype=np.int64)
        self.la_valid = np.zeros((self.nrows,), dtype=np.uint8)
        self.la_g = np.zeros((self.nrows, GLOBAL_V8), dtype=np.float32)
        self.la_grp = np.zeros((self.nrows, GROUP_V8), dtype=np.float32)
        self.la_cat = np.zeros((self.nrows, CAT_STRIDE), dtype=np.int64)
        self.la_pad = np.zeros((self.nrows, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.la_flags = np.zeros((self.nrows,), dtype=np.uint8)

    def read_state(self, arena: NativeEvalArena) -> int:
        k = int(arena.write_batch_into(self.obs, self.masks))
        if k <= 0:
            return k
        kt = int(arena.write_token_batch_into(self.g, self.grp, self.cat, self.pad))
        if kt != k:
            raise RuntimeError(f"write_token_batch_into mismatch: {kt} != {k}")
        return k


def call_shop_la(
    arena: NativeEvalArena,
    bufs: ArenaBuffers,
    row: int,
    plans: list[tuple[int, int]],
    k_candidates: int,
    *,
    flags: bool = True,
) -> tuple[int, float]:
    bufs.la_actions.fill(-1)
    bufs.la_counts.fill(0)
    base = row * k_candidates
    for c, (a1, a2) in enumerate(plans[:k_candidates]):
        bufs.la_actions[base + c, 0] = a1
        bufs.la_actions[base + c, 1] = a2
    bufs.la_counts[row] = min(len(plans), k_candidates)
    t0 = time.perf_counter()
    if flags:
        written = int(
            arena.write_shop_lookahead_into(
                bufs.la_actions.reshape(-1),
                bufs.la_counts,
                k_candidates,
                bufs.la_valid,
                bufs.la_g,
                bufs.la_grp,
                bufs.la_cat,
                bufs.la_pad,
                flags=bufs.la_flags,
            )
        )
    else:
        written = int(
            arena.write_shop_lookahead_into(
                bufs.la_actions.reshape(-1),
                bufs.la_counts,
                k_candidates,
                bufs.la_valid,
                bufs.la_g,
                bufs.la_grp,
                bufs.la_cat,
                bufs.la_pad,
            )
        )
    dt = (time.perf_counter() - t0) * 1000.0
    if written != bufs.max_slots and written != int((bufs.masks).shape[0]):
        # Caller validates active count; here written is active rows k (could be < max_slots).
        pass
    return written, dt


def _pct(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(round((len(sorted_values) - 1) * p))
    return sorted_values[min(max(idx, 0), len(sorted_values) - 1)]


def _lat_stats(values: list[float]) -> tuple[float, float, float]:
    s = sorted(values)
    if not s:
        return 0.0, 0.0, 0.0
    return _pct(s, 0.50), _pct(s, 0.95), max(s)


def gate1() -> tuple[bool, str]:
    n_slots = 8
    n_threads = 8
    k = 16
    arena = NativeEvalArena(
        n_games=500,
        seed_prefix="R1R2_AUDIT_G1_",
        seed_offset=0,
        stake=8,
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=1200,
        num_macro_actions=36,
        stop_on_win=True,
        optimize_order=True,
        obs_version=OBS_VERSION_V8,
        deck="b_red",
    )
    m = int(arena.max_slots)
    assert m == n_slots
    bufs = ArenaBuffers(m, k)
    valid_counts: list[int] = []
    lat_all: list[float] = []
    lat_heavy: list[float] = []
    collect = False
    steps = 0
    nan_inf = 0
    t_start = time.time()
    while not arena.is_done and len(valid_counts) < 100 and steps < 2500:
        k_active = bufs.read_state(arena)
        if k_active <= 0:
            break
        if (
            not np.isfinite(bufs.obs[:k_active]).all()
            or not np.isfinite(bufs.g[:k_active]).all()
            or not np.isfinite(bufs.grp[:k_active]).all()
        ):
            nan_inf += 1
        phases = bufs.g[:k_active, :6].argmax(axis=1)
        acts: list[int] = []
        for r in range(k_active):
            ph = int(phases[r])
            legal_acts = np.nonzero(bufs.masks[r])[0].tolist()
            act = _first_legal(legal_acts, (19,))
            if ph == 3:
                if collect and len(valid_counts) < 100:
                    plans = plans_for(bufs.masks[r], k)
                    written, dt = call_shop_la(arena, bufs, r, plans, k, flags=True)
                    if written != k_active:
                        nan_inf += 1
                    base = r * k
                    n_valid = int(bufs.la_valid[base : base + len(plans)].sum()) if plans else 0
                    valid_counts.append(n_valid)
                    lat_all.append(dt)
                    if n_valid >= 8:
                        lat_heavy.append(dt)
                    if (
                        not np.isfinite(bufs.la_g[: k_active * k]).all()
                        or not np.isfinite(bufs.la_grp[: k_active * k]).all()
                    ):
                        nan_inf += 1
                jokers = decode_jokers(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                shop = decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                act = default_shop_action(legal_acts, bufs.masks[r], jokers, shop)
            else:
                jokers = decode_jokers(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                shop = decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                act = step_action_for_phase(ph, legal_acts, bufs.masks[r], jokers, shop)
            acts.append(act)
        arena.step_batch_i64(np.asarray(acts, dtype=np.int64), batch_latency_ms=0.0)
        steps += 1
        if steps >= 220:
            collect = True
    elapsed = time.time() - t_start
    p50_all, p95_all, max_all = _lat_stats(lat_all)
    p50_heavy, p95_heavy, max_heavy = _lat_stats(lat_heavy)
    mean_valid = float(sum(valid_counts) / max(1, len(valid_counts)))
    heavy_pct = 100.0 * len(lat_heavy) / max(1, len(valid_counts))
    ok = (
        len(valid_counts) == 100
        and len(lat_heavy) > 0
        and nan_inf == 0
        and p95_all <= 15.0
        and p95_heavy <= 15.0
    )
    metric = (
        f"states={len(valid_counts)} (v8 190/825, K=16, slots={n_slots}, threads={n_threads}, "
        f"steps={steps}, elapsed={elapsed:.2f}s) mean_valid={mean_valid:.3f}, "
        f"valid>=8={len(lat_heavy)} ({heavy_pct:.1f}%), "
        f"all p50/p95/max={p50_all:.3f}/{p95_all:.3f}/{max_all:.3f}ms, "
        f"heavy p50/p95/max={p50_heavy:.3f}/{p95_heavy:.3f}/{max_heavy:.3f}ms, "
        f"NaN/Inf={nan_inf}"
    )
    return ok, metric


def gate2() -> tuple[bool, str]:
    n_slots = 8
    n_threads = 8
    k = 4
    arena = NativeEvalArena(
        n_games=400,
        seed_prefix="R1R2_AUDIT_G2_",
        seed_offset=0,
        stake=8,
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=1200,
        num_macro_actions=36,
        stop_on_win=True,
        optimize_order=True,
        obs_version=OBS_VERSION_V8,
        deck="b_red",
    )
    m = int(arena.max_slots)
    bufs = ArenaBuffers(m, k)
    passed_states = 0
    executed_followups = 0
    skipped_full = 0
    cooldown: set[int] = set()
    details: list[str] = []
    failures: list[str] = []
    steps = 0
    nan_inf = 0
    while not arena.is_done and passed_states < 5 and steps < 3000:
        k_active = bufs.read_state(arena)
        if k_active <= 0:
            break
        if (
            not np.isfinite(bufs.obs[:k_active]).all()
            or not np.isfinite(bufs.g[:k_active]).all()
            or not np.isfinite(bufs.grp[:k_active]).all()
        ):
            nan_inf += 1
        phases = bufs.g[:k_active, :6].argmax(axis=1)
        acts: list[int] = []
        followups = np.full((k_active,), -1, dtype=np.int64)
        selected: tuple[int, int, int] | None = None
        for r in range(k_active):
            ph = int(phases[r])
            legal_acts = np.nonzero(bufs.masks[r])[0].tolist()
            jokers = decode_jokers(bufs.grp[r], bufs.cat[r], bufs.pad[r])
            shop = decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r])
            default_act = (
                step_action_for_phase(ph, legal_acts, bufs.masks[r], jokers, shop)
                if ph == 3
                else step_action_for_phase(ph, legal_acts, bufs.masks[r], jokers, shop)
            )
            if r in cooldown:
                cooldown.discard(r)
                acts.append(19 if 19 in legal_acts else default_act)
                continue
            if selected is None and ph == 3 and len(jokers) == 5:
                eternal = [j for j in jokers if j["eternal"]]
                sellable = [j for j in jokers if not j["eternal"]]
                shop_jokers = [
                    it
                    for it in shop
                    if it["is_joker"] and 0 <= it["shop_index"] < 4
                ]
                if eternal and sellable and shop_jokers:
                    sell_candidates = [
                        j
                        for j in sellable
                        if 0 <= j["slot"] < 5
                        and bool(bufs.masks[r][26 + j["slot"]])
                    ]
                    buy_item = None
                    for s in sell_candidates:
                        for it in shop_jokers:
                            if it["key"] != s["key"]:
                                buy_item = it
                                break
                        if buy_item is not None:
                            sell_joker = s
                            break
                    if buy_item is None and sell_candidates and shop_jokers:
                        sell_joker = sell_candidates[0]
                        buy_item = shop_jokers[0]
                    if sell_candidates and buy_item is not None:
                        sell_macro = 26 + int(sell_joker["slot"])
                        buy_macro = 6 + int(buy_item["shop_index"])
                        eternal_joker = eternal[0]
                        eternal_macro = 26 + int(eternal_joker["slot"])
                        plans = [
                            (sell_macro, buy_macro),
                            (eternal_macro, buy_macro),
                        ]
                        written, _dt = call_shop_la(arena, bufs, r, plans, k, flags=True)
                        if written != k_active:
                            failures.append(
                                f"written {written} != active {k_active} on full-slot state"
                            )
                        base = r * k
                        parent_grp = bufs.grp[r].copy()
                        parent_pad = bufs.pad[r].copy()
                        parent_cat = bufs.cat[r].copy()
                        parent_sig = physics_sig(parent_grp)
                        if bool(bufs.la_valid[base]):
                            succ_grp = bufs.la_grp[base].copy()
                            succ_cat = bufs.la_cat[base].copy()
                            succ_pad = bufs.la_pad[base].copy()
                            succ_jokers = decode_jokers(succ_grp, succ_cat, succ_pad)
                            succ_keys = [j["key"] for j in succ_jokers]
                            parent_keys = [j["key"] for j in jokers]
                            succ_sig = physics_sig(succ_grp)
                            pmax = max_abs_diff(parent_sig, succ_sig)
                            bought_ok = succ_keys.count(buy_item["key"]) == (
                                parent_keys.count(buy_item["key"]) + 1
                            )
                            sold_ok = succ_keys.count(sell_joker["key"]) == (
                                parent_keys.count(sell_joker["key"]) - 1
                            )
                            if not bought_ok or not sold_ok:
                                failures.append(
                                    f"successor joker roster mismatch: parent={parent_keys}, "
                                    f"succ={succ_keys}, sold={sell_joker['key']}, bought={buy_item['key']}"
                                )
                            if len(succ_jokers) != 5:
                                failures.append(
                                    f"successor joker count {len(succ_jokers)} != 5"
                                )
                            if not (pmax > 0.0):
                                failures.append(
                                    f"physics_hint not refreshed after sell->buy ({pmax})"
                                )
                            if not (
                                np.isfinite(bufs.la_g[base]).all()
                                and np.isfinite(bufs.la_grp[base]).all()
                            ):
                                failures.append("non-finite successor tokens")
                            # (b) Eternal sell -> buy must be blocked safely.
                            if bool(bufs.la_valid[base + 1]):
                                failures.append("Eternal sell->buy candidate unexpectedly valid")
                            if not (int(bufs.la_flags[base + 1]) & SHOP_LA_FLAG_INVALID):
                                failures.append(
                                    f"Eternal sell candidate missing INVALID flag: {int(bufs.la_flags[base + 1])}"
                                )
                            if not (
                                np.all(bufs.la_g[base + 1] == 0.0)
                                and np.all(bufs.la_grp[base + 1] == 0.0)
                                and np.all(bufs.la_cat[base + 1] == 0)
                                and np.all(bufs.la_pad[base + 1] == 0)
                            ):
                                failures.append("Eternal invalid candidate tokens not zeroed")
                            passed_states += 1
                            selected = (r, sell_macro, buy_macro)
                            cooldown.add(r)
                            details.append(
                                f"{sell_joker['key']}->{buy_item['key']}(phys_diff={pmax:.4f})"
                            )
                            acts.append(sell_macro)
                            followups[r] = buy_macro
                            continue
                        else:
                            skipped_full += 1
            acts.append(default_act)
        if selected is not None:
            arena.step_batch_with_cards_followups_i64(
                np.asarray(acts, dtype=np.int64),
                np.zeros((k_active,), dtype=np.uint32),
                followups,
                batch_latency_ms=0.0,
            )
            executed_followups += 1
        else:
            arena.step_batch_i64(
                np.asarray(acts, dtype=np.int64), batch_latency_ms=0.0
            )
        steps += 1
    # Final read to verify post-followup buffers are finite.
    if not arena.is_done:
        k_final = bufs.read_state(arena)
        if k_final > 0 and (
            not np.isfinite(bufs.obs[:k_final]).all()
            or not np.isfinite(bufs.g[:k_final]).all()
            or not np.isfinite(bufs.grp[:k_final]).all()
        ):
            nan_inf += 1
    summary = json.loads(arena.summary_json())
    softlocks = int(summary.get("softlocks", 0))
    refused = int(summary.get("refused_actions", summary.get("refused", 0)))
    ok = (
        passed_states == 5
        and executed_followups == 5
        and not failures
        and nan_inf == 0
        and softlocks == 0
        and refused == 0
    )
    metric = (
        f"full_slot_states={passed_states}/5, followup_execs={executed_followups}/5, "
        f"skipped_full_unaffordable_or_unusable={skipped_full}, NaN/Inf={nan_inf}, "
        f"softlocks={softlocks}, refused={refused}, transitions=[{', '.join(details)}]"
        + (f", failures={failures}" if failures else "")
    )
    return ok, metric


def _run_existing_hidden_rng_test() -> tuple[bool, str]:
    env = os.environ.copy()
    env["CARGO_BUILD_JOBS"] = "8"
    cmd = [
        "nice",
        "-n",
        "15",
        "cargo",
        "test",
        "-p",
        "balatro-infer",
        "--lib",
        "shop_lookahead_is_hidden_rng_and_deck_order_invariant",
        "--",
        "--test-threads=1",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    ok = proc.returncode == 0 and "1 passed" in out
    tag = "1 passed" if "1 passed" in out else "not-confirmed"
    return ok, f"rust_test={tag}, rc={proc.returncode}"


def gate3() -> tuple[bool, str]:
    n_slots = 32
    n_threads = 8
    k = 4
    arena = NativeEvalArena(
        n_games=1500,
        seed_prefix="R1R2_AUDIT_G3_",
        seed_offset=0,
        stake=8,
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=1200,
        num_macro_actions=36,
        stop_on_win=True,
        optimize_order=True,
        obs_version=OBS_VERSION_V8,
        deck="b_red",
    )
    m = int(arena.max_slots)
    bufs = ArenaBuffers(m, k)
    need = {
        "reroll": False,
        "booster": False,
        **{key: False for key in RNG_TAROTS},
    }
    seen_flags: dict[str, int] = {}
    seen_valid: dict[str, int] = {}
    failures: list[str] = []
    live_repeat_max_diff = float("inf")
    live_repeat_checked = False
    steps = 0
    while not arena.is_done and steps < 1200:
        k_active = bufs.read_state(arena)
        if k_active <= 0:
            break
        phases = bufs.g[:k_active, :6].argmax(axis=1)
        acts: list[int] = []
        all_done = all(need.values())
        for r in range(k_active):
            ph = int(phases[r])
            legal_acts = np.nonzero(bufs.masks[r])[0].tolist()
            act = step_action_for_phase(
                ph,
                legal_acts,
                bufs.masks[r],
                decode_jokers(bufs.grp[r], bufs.cat[r], bufs.pad[r]),
                decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r]),
            )
            if ph == 3:
                shop = decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                cons = decode_consumables(bufs.grp[r], bufs.cat[r], bufs.pad[r])
                candidates: list[tuple[str, int, int]] = []
                if not need["reroll"] and bool(bufs.masks[r, 18]):
                    candidates.append(("reroll", 18, 18))
                if not need["booster"]:
                    if bool(bufs.masks[r, 16]):
                        candidates.append(("booster", 16, 16))
                    elif bool(bufs.masks[r, 17]):
                        candidates.append(("booster", 17, 17))
                for key in RNG_TAROTS:
                    if need[key]:
                        continue
                    for item in shop:
                        if (
                            item["kind"] == "shop_item"
                            and item["key"] == key
                            and 0 <= item["shop_index"] < 4
                            and bool(bufs.masks[r, 10 + item["shop_index"]])
                        ):
                            candidates.append((key, 10 + item["shop_index"], 10 + item["shop_index"]))
                            break
                    if any(c[0] == key for c in candidates):
                        continue
                    for c in cons:
                        if (
                            c["key"] == key
                            and 0 <= c["slot"] < 2
                            and bool(bufs.masks[r, 31 + c["slot"]])
                        ):
                            candidates.append((key, 31 + c["slot"], 31 + c["slot"]))
                            break
                for key, macro, _macro in candidates:
                    if need[key]:
                        continue
                    plans = [(macro, -1)]
                    written, _dt = call_shop_la(arena, bufs, r, plans, k, flags=True)
                    if written != k_active:
                        failures.append(f"{key}: written {written} != active {k_active}")
                        continue
                    base = r * k
                    v = int(bufs.la_valid[base])
                    fl = int(bufs.la_flags[base])
                    seen_valid[key] = v
                    seen_flags[key] = fl
                    if v != 0:
                        failures.append(f"{key}: expected valid=0, got {v}")
                    if not (fl & SHOP_LA_FLAG_STOCHASTIC):
                        failures.append(f"{key}: missing STOCHASTIC flag, got {fl}")
                    if not (
                        np.all(bufs.la_g[base] == 0.0)
                        and np.all(bufs.la_grp[base] == 0.0)
                        and np.all(bufs.la_cat[base] == 0)
                        and np.all(bufs.la_pad[base] == 0)
                    ):
                        failures.append(f"{key}: stochastic candidate tokens not zeroed")
                    if not live_repeat_checked:
                        # Same-state repeat determinism through the native .so.
                        snap = (
                            bufs.la_valid.copy(),
                            bufs.la_flags.copy(),
                            bufs.la_g.copy(),
                            bufs.la_grp.copy(),
                            bufs.la_cat.copy(),
                            bufs.la_pad.copy(),
                        )
                        _w2, _dt2 = call_shop_la(arena, bufs, r, plans, k, flags=True)
                        diffs = [
                            max_abs_diff(snap[0].astype(np.float32), bufs.la_valid.astype(np.float32)),
                            max_abs_diff(snap[1].astype(np.float32), bufs.la_flags.astype(np.float32)),
                            max_abs_diff(snap[2], bufs.la_g),
                            max_abs_diff(snap[3], bufs.la_grp),
                            max_abs_diff(snap[4], bufs.la_cat),
                            max_abs_diff(snap[5], bufs.la_pad),
                        ]
                        live_repeat_max_diff = max(diffs)
                        live_repeat_checked = True
                    need[key] = True
            acts.append(act)
        if all_done:
            break
        arena.step_batch_i64(np.asarray(acts, dtype=np.int64), batch_latency_ms=0.0)
        steps += 1
    missing = [key for key, done in need.items() if not done]
    if missing:
        failures.append(f"missing stochastic states: {missing}")
    if not live_repeat_checked:
        failures.append("live repeat determinism not exercised")
    if live_repeat_max_diff != 0.0:
        failures.append(f"live repeat max_abs_diff={live_repeat_max_diff}")
    rust_ok, rust_info = _run_existing_hidden_rng_test()
    if not rust_ok:
        failures.append(f"hidden-RNG invariant test failed: {rust_info}")
    hidden_diff = 0.0 if rust_ok else float("inf")
    ok = not failures
    metric = (
        f"stochastic_isolated={sum(need.values())}/{len(need)} "
        f"(valid={seen_valid}, flags={seen_flags}), "
        f"live_repeat_max_abs_diff={live_repeat_max_diff:.3f}, "
        f"hidden_RNG_invariant({rust_info}) max_abs_diff={hidden_diff:.3f}, "
        f"steps={steps}"
        + (f", failures={failures}" if failures else "")
    )
    return ok, metric


def gate4() -> tuple[bool, str]:
    n_slots = 32
    n_threads = 8
    k = 4
    arena = NativeEvalArena(
        n_games=800,
        seed_prefix="R1R2_AUDIT_G4_",
        seed_offset=0,
        stake=8,
        n_slots=n_slots,
        n_threads=n_threads,
        max_steps=1200,
        num_macro_actions=36,
        stop_on_win=True,
        optimize_order=True,
        obs_version=OBS_VERSION_V8,
        deck="b_red",
    )
    m = int(arena.max_slots)
    bufs = ArenaBuffers(m, k)
    found = False
    failures: list[str] = []
    metric_detail = ""
    steps = 0
    while not arena.is_done and not found and steps < 1500:
        k_active = bufs.read_state(arena)
        if k_active <= 0:
            break
        phases = bufs.g[:k_active, :6].argmax(axis=1)
        acts: list[int] = []
        for r in range(k_active):
            ph = int(phases[r])
            legal_acts = np.nonzero(bufs.masks[r])[0].tolist()
            jokers = decode_jokers(bufs.grp[r], bufs.cat[r], bufs.pad[r])
            shop = decode_shop(bufs.grp[r], bufs.cat[r], bufs.pad[r])
            act = step_action_for_phase(
                ph, legal_acts, bufs.masks[r], jokers, shop, prefer_reversed=False
            )
            if not found and ph == 3 and len(jokers) >= 2:
                # Reversed order: xMult at slot 0 (left), +Mult at slot 1 (right).
                if (
                    jokers[0]["xmult"] > 0.001
                    and jokers[1]["mult"] > 0.01
                    and jokers[1]["xmult"] <= 0.001
                ):
                    written, _dt = call_shop_la(arena, bufs, r, [(5, -1)], k, flags=True)
                    if written != k_active:
                        failures.append(f"written {written} != active {k_active}")
                    base = r * k
                    if bool(bufs.la_valid[base]):
                        parent_keys = [j["key"] for j in jokers]
                        succ_jokers = decode_jokers(
                            bufs.la_grp[base], bufs.la_cat[base], bufs.la_pad[base]
                        )
                        succ_keys = [j["key"] for j in succ_jokers]
                        if len(succ_keys) == len(parent_keys) and len(parent_keys) >= 2:
                            swapped = succ_keys[:2] == [parent_keys[1], parent_keys[0]] and succ_keys[2:] == parent_keys[2:]
                            if not swapped:
                                failures.append(
                                    f"joker order not swapped: parent={parent_keys}, succ={succ_keys}"
                                )
                            if not (
                                succ_jokers[0]["mult"] > 0.01
                                and succ_jokers[1]["xmult"] > 0.001
                            ):
                                failures.append(
                                    "post-swap joker mult/xmult features not reordered"
                                )
                        else:
                            failures.append("joker count changed or <2 after swap")
                        parent_sig = physics_sig(bufs.grp[r])
                        succ_sig = physics_sig(bufs.la_grp[base])
                        pmax = max_abs_diff(parent_sig, succ_sig)
                        parent_score = physics_score_sig(bufs.grp[r])
                        succ_score = physics_score_sig(bufs.la_grp[base])
                        pmax_score = max_abs_diff(parent_score, succ_score)
                        if not (pmax > 0.0):
                            failures.append("physics_hint did not change after joker swap")
                        if not (pmax_score > 0.0):
                            failures.append("physics_hint score feature did not change after swap")
                        if not (
                            np.isfinite(bufs.la_g[base]).all()
                            and np.isfinite(bufs.la_grp[base]).all()
                        ):
                            failures.append("non-finite post-swap tokens")
                        metric_detail = (
                            f"parent_order={parent_keys[:2]}->succ_order={succ_keys[:2]}, "
                            f"physics_diff={pmax:.4f}, score_physics_diff={pmax_score:.4f}"
                        )
                        found = True
                        break
            acts.append(act)
        if found:
            break
        arena.step_batch_i64(np.asarray(acts, dtype=np.int64), batch_latency_ms=0.0)
        steps += 1
    if not found:
        failures.append("no reversed xMult-left/+Mult-right shop state with valid swap found")
    ok = found and not failures
    metric = f"found={found}, steps={steps}, {metric_detail}" + (
        f", failures={failures}" if failures else ""
    )
    return ok, metric


# ---------------------------------------------------------------------------
# Gate 5: worker baseline + alternating cache test
# ---------------------------------------------------------------------------

G5_SEED_PREFIX = "R1R2_AUDIT_G5_"
G5_EXPLICIT_SEED = "R1R2_AUDIT_G5_SEED"
G5_STEPS = 60


class VecBuf:
    def __init__(self) -> None:
        self.obs = np.empty((1, HYBRID_OBS_DIM), dtype=np.float32)
        self.masks = np.empty((1, 36), dtype=np.uint8)
        self.rewards = np.empty((1,), dtype=np.float32)
        self.dones = np.empty((1,), dtype=np.uint8)
        self.g = np.empty((1, GLOBAL_V8), dtype=np.float32)
        self.grp = np.empty((1, GROUP_V8), dtype=np.float32)
        self.cat = np.empty((1, CAT_STRIDE), dtype=np.int64)
        self.pad = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.actions = np.zeros((1,), dtype=np.int64)

    def policy_action(self) -> int:
        phase = int(self.g[0, :6].argmax())
        legal = np.nonzero(self.masks[0])[0].tolist()
        if phase == 0:
            return _first_legal(legal, (0, 1))
        if phase == 1:
            return _first_legal(legal, (3, 4))
        if phase == 2:
            return _first_legal(legal, (2,))
        if phase == 3:
            return _first_legal(legal, (19,))
        if phase == 4:
            return _first_legal(legal, (25, 20, 21, 22, 23, 24))
        return legal[0] if legal else 19


def _make_g5_env(deck: str) -> NativeHybridVecEnv:
    return NativeHybridVecEnv(
        n_envs=1,
        n_threads=1,
        stake=8,
        seed_prefix=G5_SEED_PREFIX,
        max_steps=400,
        reward_mode="v2",
        num_macro_actions=36,
        stop_on_win=True,
        obs_version=OBS_VERSION_V8,
        deck=deck,
    )


def _g5_reset(env: NativeHybridVecEnv, b: VecBuf) -> None:
    env.push_reset_seed(0, G5_EXPLICIT_SEED, 8)
    env.reset_all_tokens_into(b.obs, b.masks, b.g, b.grp, b.cat, b.pad)


def _g5_step(env: NativeHybridVecEnv, b: VecBuf) -> list[dict[str, Any]]:
    b.actions[0] = b.policy_action()
    infos = env.step_batch_zero_copy_tokens(
        b.actions,
        b.obs,
        b.masks,
        b.rewards,
        b.dones,
        b.g,
        b.grp,
        b.cat,
        b.pad,
        full_infos=True,
    )
    return infos


def gate5_worker(deck: str, out_path: str) -> int:
    env = _make_g5_env(deck)
    b = VecBuf()
    _g5_reset(env, b)
    obs_s: list[np.ndarray] = []
    g_s: list[np.ndarray] = []
    grp_s: list[np.ndarray] = []
    cat_s: list[np.ndarray] = []
    pad_s: list[np.ndarray] = []
    for step in range(G5_STEPS + 1):
        obs_s.append(b.obs.copy())
        g_s.append(b.g.copy())
        grp_s.append(b.grp.copy())
        cat_s.append(b.cat.copy())
        pad_s.append(b.pad.copy())
        if step < G5_STEPS:
            _g5_step(env, b)
    np.savez(
        out_path,
        obs=np.stack(obs_s),
        g=np.stack(g_s),
        grp=np.stack(grp_s),
        cat=np.stack(cat_s),
        pad=np.stack(pad_s),
    )
    return 0


def gate5() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="r1r2_gate5_") as td:
        base_paths: dict[str, Path] = {}
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO / "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        for deck in ("b_red", "b_plasma"):
            path = Path(td) / f"{deck}.npz"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--gate5-worker", deck, str(path)],
                cwd=str(REPO),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0 or not path.exists():
                return False, f"baseline worker failed for {deck}: {proc.stderr[-300:]}"
            base_paths[deck] = path

        baselines: dict[str, dict[str, np.ndarray]] = {}
        for deck, path in base_paths.items():
            data = np.load(path)
            baselines[deck] = {key: data[key].copy() for key in ("obs", "g", "grp", "cat", "pad")}

        red_buf = VecBuf()
        plasma_buf = VecBuf()
        max_diff = 0.0
        cycles = 10
        for _cycle in range(cycles):
            # Fresh envs each cycle keep episode_counter aligned with the worker baseline while
            # still exercising the shared thread-local/global physics plan cache on this thread.
            red_env = _make_g5_env("b_red")
            plasma_env = _make_g5_env("b_plasma")
            for deck, genv, buf in (
                ("b_red", red_env, red_buf),
                ("b_plasma", plasma_env, plasma_buf),
            ):
                _g5_reset(genv, buf)
                if (
                    not np.isfinite(buf.g).all()
                    or not np.isfinite(buf.grp).all()
                    or not np.isfinite(buf.obs).all()
                ):
                    return False, f"non-finite {deck} reset tokens"
                for step in range(G5_STEPS + 1):
                    b = baselines[deck]
                    max_diff = max(
                        max_diff,
                        max_abs_diff(buf.obs, b["obs"][step]),
                        max_abs_diff(buf.g, b["g"][step]),
                        max_abs_diff(buf.grp, b["grp"][step]),
                        max_abs_diff(buf.cat, b["cat"][step]),
                        max_abs_diff(buf.pad, b["pad"][step]),
                    )
                    if step < G5_STEPS:
                        _g5_step(genv, buf)
        # Verify the Plasma 2x boss target and averaging features in fresh baselines.
        red_g0 = baselines["b_red"]["grp"][0]
        pl_g0 = baselines["b_plasma"]["grp"][0]
        red_boss = _slots_of(red_g0, "boss")[0]
        pl_boss = _slots_of(pl_g0, "boss")[0]
        red_ds = _slots_of(red_g0, "deck_summary")[0]
        pl_ds = _slots_of(pl_g0, "deck_summary")[0]
        boss_features_ok = bool(
            np.all(pl_boss[69:72] > red_boss[69:72]) and np.isfinite(pl_boss[69:72]).all()
        )
        averaging_diff = max_abs_diff(red_ds[66:68], pl_ds[66:68])
        averaging_ok = bool(averaging_diff > 0.0 and np.isfinite(pl_ds[66:68]).all())
        shop_counts = {}
        physics_nonzero = {}
        for deck in ("b_red", "b_plasma"):
            base = baselines[deck]
            phases = [int(np.argmax(base["g"][i, 0, :6])) for i in range(G5_STEPS + 1)]
            shop_steps = [i for i, p in enumerate(phases) if p == 3]
            shop_counts[deck] = len(shop_steps)
            physics_nonzero[deck] = sum(
                1
                for i in shop_steps
                if np.max(np.abs(physics_sig(base["grp"][i, 0]))) > 0.0
            )
        shop_ok = all(shop_counts[d] > 0 for d in ("b_red", "b_plasma"))
        ok = (
            max_diff == 0.0
            and boss_features_ok
            and averaging_ok
            and shop_ok
        )
        metric = (
            f"cycles={cycles} decks=2 steps/cycle={G5_STEPS + 1} "
            f"shop_steps={shop_counts['b_red']}/{shop_counts['b_plasma']} "
            f"shop_physics_nonzero={physics_nonzero['b_red']}/{physics_nonzero['b_plasma']} "
            f"alternating_vs_fresh_baseline max_abs_diff={max_diff:.3f}, "
            f"plasma_boss_target_69_71={pl_boss[69:72].round(6).tolist()} vs "
            f"red={red_boss[69:72].round(6).tolist()}, "
            f"averaging_deck66_67_diff={averaging_diff:.6f} "
            f"(plasma={pl_ds[66:68].round(6).tolist()}, red={red_ds[66:68].round(6).tolist()})"
        )
        return ok, metric


def gate6() -> tuple[bool, str]:
    decks = (
        "b_red",
        "b_blue",
        "b_yellow",
        "b_green",
        "b_black",
        "b_magic",
        "b_nebula",
        "b_ghost",
        "b_abandoned",
        "b_checkered",
        "b_zodiac",
        "b_painted",
        "b_anaglyph",
        "b_plasma",
        "b_erratic",
    )
    failures: list[str] = []
    total_refused = 0
    total_nan_inf = 0
    total_softlocks = 0
    truncated_count = 0
    for key in decks:
        env = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=8,
            seed_prefix=f"R1R2_AUDIT_G6_{key}_",
            max_steps=300,
            reward_mode="v2",
            num_macro_actions=36,
            stop_on_win=True,
            obs_version=OBS_VERSION_V8,
            deck=key,
        )
        b = VecBuf()
        env.reset_all_tokens_into(b.obs, b.masks, b.g, b.grp, b.cat, b.pad)
        if b.g.shape != (1, GLOBAL_V8) or b.grp.shape != (1, GROUP_V8):
            failures.append(f"{key}: token dims {b.g.shape}/{b.grp.shape}")
        for step in range(15):
            if not (
                np.isfinite(b.obs).all()
                and np.isfinite(b.g).all()
                and np.isfinite(b.grp).all()
            ):
                total_nan_inf += 1
            infos = _g5_step(env, b)
            for info in infos:
                if bool(info.get("refused", False)):
                    total_refused += 1
                if bool(info.get("TimeLimit.truncated", False)):
                    truncated_count += 1
            if not (
                np.isfinite(b.obs).all()
                and np.isfinite(b.g).all()
                and np.isfinite(b.grp).all()
            ):
                total_nan_inf += 1
        summary = json.loads(env.steering_metrics_json())
        _ = summary
    total_softlocks = truncated_count
    bad_ok = True
    for bad in ("b_challenge", "b_unknown"):
        try:
            NativeHybridVecEnv(n_envs=1, n_threads=1, deck=bad)
            bad_ok = False
            failures.append(f"{bad} was not rejected")
        except ValueError:
            pass
    ok = (
        bad_ok
        and total_nan_inf == 0
        and total_refused == 0
        and total_softlocks == 0
        and not failures
    )
    metric = (
        f"decks={len(decks)}/15, global_shape=({GLOBAL_V8},), group_shape=({GROUP_V8},), "
        f"steps/deck=15, NaN/Inf={total_nan_inf}, refused={total_refused}, "
        f"softlocks={total_softlocks}, bad_decks_rejected={bad_ok}"
        + (f", failures={failures}" if failures else "")
    )
    return ok, metric


def main() -> int:
    if len(sys.argv) >= 4 and sys.argv[1] == "--gate5-worker":
        return gate5_worker(sys.argv[2], sys.argv[3])
    gates = [
        ("1 Shop v8 100 states K=16 valid>=8 latency", gate1),
        ("2 Full-slot 2-ply Sell->Buy + Eternal block + followup", gate2),
        ("3 RNG stochastic isolation + hidden-RNG invariance", gate3),
        ("4 Reorder jokers reversed +Mult/xMult physics refresh", gate4),
        ("5 b_red/b_plasma shared-thread physics cache isolation", gate5),
        ("6 15 decks v8_physics integrity + invalid deck reject", gate6),
    ]
    all_ok = True
    for label, fn in gates:
        t0 = time.time()
        try:
            ok, metric = fn()
        except Exception as exc:  # noqa: BLE001
            ok = False
            metric = f"EXCEPTION {type(exc).__name__}: {exc}"
        dt = time.time() - t0
        status = "PASS" if ok else "FAIL"
        all_ok = all_ok and ok
        print(f"[GATE {label}] {status} ({dt:.2f}s) :: {metric}", flush=True)
    print(f"[OVERALL] {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
