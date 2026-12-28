#!/usr/bin/env python3
"""Read-only Gold loss forensic audit for the v16 100M final entity-token policy.

Evaluates `DIAG_PROBE_G_0..199` (Gold stake=8, deterministic, stop_on_win, max_steps=2000)
with `NativeEvalArena(n_games=1)` per seed so every decision's public token observation,
action mask, greedy action, and policy probabilities can be audited without touching the
simulator, checkpoint, configs, or sealed holdouts.

Outputs:
  * artifacts/gold_loss_forensic_report.json  (all 200 games aggregate statistics)
  * artifacts/gold_loss_10traces.md           (10 representative Ante 4-6 losses)

Area 1: missed shop opportunities (xMult / scaling +Mult offers, stickers, rental crash,
        reroll safety-bound / amask[18] exits).
Area 2: combat & macro resolver death profile (score ratio buckets, unused consumables,
        remaining discards at death).
Area 3: shop policy confidence (top-1 prob, top1-top2 gap, entropy, NextRound dollars).
Area 4: human-readable round-by-round traces for 10 Ante 4-6 losses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from balatro_fsd._native import NativeEvalArena

from balatro_fsd.training.checkpoint import (
    ensure_obs_version_match,
    load_token_checkpoint,
)
from balatro_fsd.training.encoder import (
    BOSS_BLIND_KEYS,
    ITEM_KEY_TO_ID,
)
from balatro_fsd.training.encoder import ENTITY_DIM as ENCODER_ENTITY_DIM
from balatro_fsd.training.encoder import GLOBAL_DIM as ENCODER_GLOBAL_DIM
from balatro_fsd.training.encoder import HYBRID_OBS_DIM as ENCODER_HYBRID_OBS_DIM
from balatro_fsd.training.encoder import MAX_ENTITIES as ENCODER_MAX_ENTITIES
from balatro_fsd.training.policy_math import group_flat_dim_for_version
from balatro_fsd.training.token_encoder import (
    ENTITY_SLOTS,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
    GROUP_FLAT_OFFSETS_V8,
    GROUP_FLAT_OFFSETS_V10,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    BalatroEntityTokenTransformer,
)
from balatro_fsd.training.token_online import (
    masked_distribution,
    native_token_tensors,
    sample_pointer_policy,
    slice_token_inputs_for_model,
)

NUM_MACRO_ACTIONS = 36
# Mirror Rust action_map.rs::MAX_SHOP_REROLLS_SAFETY_BOUND (artificial 3-reroll cap removed).
SHOP_REROLLS_SAFETY_BOUND = 64
HYBRID_OBS_DIM = ENCODER_HYBRID_OBS_DIM
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
GLOBAL_DIM = 177
NUMERAL_LIMIT = 8
# `obs_vec = global(177) + flat_entities(28*20) + solver_feats(4) + joker_ids(28)`
assert ENCODER_GLOBAL_DIM == GLOBAL_DIM
assert ENCODER_HYBRID_OBS_DIM == HYBRID_OBS_DIM
SOLVER_OFFSET = GLOBAL_DIM + ENCODER_MAX_ENTITIES * ENCODER_ENTITY_DIM
assert SOLVER_OFFSET + 4 + ENCODER_MAX_ENTITIES == HYBRID_OBS_DIM
GROUP_FLAT_OFFSETS_V7 = tuple(
    sum(GROUP_MAX_SLOTS[name] * GROUP_DIMS[name] for name in TOKEN_GROUPS[:i])
    for i in range(len(TOKEN_GROUPS) + 1)
)
PACK_SUBTYPE_PLAYING_CARD = 7
PLAYING_RANKS = ("", "", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
PLAYING_SUITS = ("", "Hearts", "Diamonds", "Clubs", "Spades")

PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
ACTION_NAMES: tuple[str, ...] = (
    "SelectBlind",
    "SkipBlind",
    "CashOut",
    "PlayHand",
    "Discard",
    "SwapJokersRight",
    "BuyCard0",
    "BuyCard1",
    "BuyCard2",
    "BuyCard3",
    "BuyAndUse0",
    "BuyAndUse1",
    "BuyAndUse2",
    "BuyAndUse3",
    "RedeemVoucher0",
    "RedeemVoucher1",
    "OpenBooster0",
    "OpenBooster1",
    "Reroll",
    "NextRound",
    "PickPack0",
    "PickPack1",
    "PickPack2",
    "PickPack3",
    "PickPack4",
    "SkipPack",
    "SellJoker0",
    "SellJoker1",
    "SellJoker2",
    "SellJoker3",
    "SellJoker4",
    "UseConsumable0",
    "UseConsumable1",
    "RerollBoss",
    "SellConsumable0",
    "SellConsumable1",
)

ID_TO_ITEM: dict[int, str] = {v: k for k, v in ITEM_KEY_TO_ID.items()}
ID_TO_BOSS: dict[int, str] = {i: k for i, k in enumerate(BOSS_BLIND_KEYS)}
SUBTYPE_NAMES: dict[int, str] = {
    0: "none",
    1: "joker",
    2: "tarot",
    3: "planet",
    4: "spectral",
    5: "voucher",
    6: "booster",
    7: "playing_card",
}
SUBTYPE_VOUCHER = 5
SUBTYPE_BOOSTER = 6
SUBTYPE_JOKER = 1

GROUP_TOKEN_START: dict[str, int] = {}
_entity_start = 0
for _name in TOKEN_GROUPS:
    GROUP_TOKEN_START[_name] = 1 + _entity_start
    _entity_start += int(GROUP_MAX_SLOTS[_name])

DEFAULT_CHECKPOINT = (
    "artifacts/entity_token_v16_goldfocus_cliff_100m_seg8_100m_512x32k_lr5e5.pt"
)


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _display_path(path: Path, root: Path | None = None) -> str:
    """Display repo-relative paths in logs/reports (never leak absolute home paths)."""
    base = (root or Path(__file__).resolve().parents[1]).resolve()
    try:
        return str(Path(path).resolve().relative_to(base))
    except Exception:
        return Path(path).name


def _round(value: Any, digits: int = 4) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return _round(value, 6)
    if isinstance(value, float):
        return _round(value, 6) if math.isfinite(value) else None
    return value


def load_token_model(
    path: Path,
    device: torch.device,
    obs_version: str | None = None,
) -> tuple[BalatroEntityTokenTransformer, dict[str, Any], str]:
    model, cfg, _stats, _vm, _vs, _online = load_token_checkpoint(
        path, device=device, dropout=0.0
    )
    requested = "" if obs_version is None else str(obs_version).strip().lower()
    if not requested or requested == "auto":
        resolved_version = normalize_obs_version(cfg.get("obs_version", "v7"))
    else:
        resolved_version = ensure_obs_version_match(
            cfg, requested, source=str(path)
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, resolved_version


def _model_out(
    model: BalatroEntityTokenTransformer,
    global_feats: torch.Tensor,
    groups: list[torch.Tensor] | tuple[torch.Tensor, ...],
    cat_ids: torch.Tensor,
    pad_mask: torch.Tensor,
    *,
    physics_summary: torch.Tensor | None = None,
    **extra_kwargs: Any,
) -> dict[str, torch.Tensor]:
    g, grp, c, p = slice_token_inputs_for_model(
        model, global_feats, list(groups), cat_ids, pad_mask
    )
    fwd_kwargs = dict(extra_kwargs)
    if physics_summary is not None:
        fwd_kwargs["physics_summary"] = physics_summary
    return model(g, grp, c, p, **fwd_kwargs)


def _group_slots(group_row: np.ndarray, name: str) -> np.ndarray:
    row = np.asarray(group_row, dtype=np.float32)
    width = int(row.shape[-1])
    if width == int(GROUP_FLAT_DIM_V10):
        offsets, dims = GROUP_FLAT_OFFSETS_V10, GROUP_DIMS_V10
    elif width == int(GROUP_FLAT_DIM_V8):
        offsets, dims = GROUP_FLAT_OFFSETS_V8, GROUP_DIMS_V8
    else:
        offsets, dims = GROUP_FLAT_OFFSETS_V7, GROUP_DIMS
    idx = TOKEN_GROUPS.index(name)
    start = offsets[idx]
    slots = int(GROUP_MAX_SLOTS[name])
    dim = int(dims[name])
    return row[start : start + slots * dim].reshape(slots, dim)


_POINTER_STATIC_MACRO: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    9: 18,
    10: 19,
    12: 25,
    16: 33,
}


def _pointer_to_macro_id(
    action_type: int,
    entity_slot: int,
    *,
    shop_items: list[dict[str, Any]],
    pack_items: list[dict[str, Any]],
    consumables: list[dict[str, Any]],
    jokers: list[dict[str, Any]],
) -> int:
    """Map pointer_v1 `(action_type, entity_slot)` onto the 36-macro audit space."""
    del pack_items, consumables, jokers
    at = int(action_type)
    slot = int(entity_slot)
    if at in _POINTER_STATIC_MACRO:
        return int(_POINTER_STATIC_MACRO[at])
    if at in (5, 6):
        token_shop_slot = slot - 31
        for item in shop_items:
            if item.get("kind") == "shop_item" and int(item.get("slot", -1)) == token_shop_slot:
                idx = int(item.get("shop_index", 0))
                return (6 if at == 5 else 10) + max(0, min(idx, 3))
        return 6 if at == 5 else 10
    if at == 7:
        token_shop_slot = slot - 31
        vouchers = sorted(
            (it for it in shop_items if it.get("kind") == "voucher"),
            key=lambda it: int(it.get("slot", 0)),
        )
        for idx, item in enumerate(vouchers):
            if int(item.get("slot", -1)) == token_shop_slot:
                return 14 + min(idx, 1)
        return 14
    if at == 8:
        token_shop_slot = slot - 31
        boosters = sorted(
            (it for it in shop_items if it.get("kind") == "booster"),
            key=lambda it: int(it.get("slot", 0)),
        )
        for idx, item in enumerate(boosters):
            if int(item.get("slot", -1)) == token_shop_slot:
                return 16 + min(idx, 1)
        return 16
    if at == 11:
        return 20 + max(0, min(slot - 39, 4))
    if at == 13:
        return 26 + max(0, min(slot - 17, 4))
    if at == 14:
        return 34 + max(0, min(slot - 27, 1))
    if at == 15:
        return 31 + max(0, min(slot - 27, 1))
    return 0


def _cat_slots(cat_row: np.ndarray) -> np.ndarray:
    return np.asarray(cat_row, dtype=np.int64).reshape(ENTITY_SLOTS, NUM_CAT_FIELDS)


def _decode_global_row(g: np.ndarray) -> dict[str, Any]:
    g = np.asarray(g, dtype=np.float64)
    phase_idx = int(np.argmax(g[:6]))
    ante = int(round(float(g[6]) * 8.0))
    round_num = int(round(float(g[7]) * 24.0))
    stake = int(round(float(g[8]) * 8.0))
    dollars = int(round(float(g[9]) * 25.0))
    hands_left = int(round(float(g[10]) * 6.0))
    discards_left = int(round(float(g[11]) * 6.0))
    score_ratio = max(0.0, float(g[12]))
    blind_chips = max(0.0, math.expm1(max(0.0, float(g[13]) * 16.0)))
    xmult_count = max(0.0, float(g[48]) * 4.0)
    is_boss = bool(float(g[78]) > 0.5)
    if float(g[115]) > 0.5:
        blind_on_deck = "Small"
    elif float(g[116]) > 0.5:
        blind_on_deck = "Big"
    elif float(g[117]) > 0.5:
        blind_on_deck = "Boss"
    else:
        blind_on_deck = None
    active_boss_idx = np.flatnonzero(g[50:78] > 0.9)
    upcoming_boss_idx = np.flatnonzero((g[50:78] > 0.25) & (g[50:78] < 0.9))
    active_boss_key = (
        ID_TO_BOSS.get(int(active_boss_idx[0])) if active_boss_idx.size else None
    )
    upcoming_boss_key = (
        ID_TO_BOSS.get(int(upcoming_boss_idx[0])) if upcoming_boss_idx.size else None
    )
    reroll_cost = int(round(max(0.0, float(g[119]) * 15.0)))
    return {
        "phase_idx": phase_idx,
        "phase": PHASE_NAMES[phase_idx],
        "ante": ante,
        "round": round_num,
        "stake": stake,
        "dollars": dollars,
        "dollars_raw_capped": bool(float(g[9]) >= 1.999),
        "hands_left": hands_left,
        "discards_left": discards_left,
        "score_ratio_raw": score_ratio,
        "score_ratio": min(score_ratio, 2.0),
        "blind_chips": blind_chips,
        "xmult_count": int(round(xmult_count)),
        "is_boss": is_boss,
        "blind_on_deck": blind_on_deck,
        "active_boss_key": active_boss_key,
        "upcoming_boss_key": upcoming_boss_key,
        "reroll_cost": reroll_cost,
    }


def _sticker_label(eternal: float, perishable: float, rental: float) -> str:
    labels: list[str] = []
    if rental > 0.5:
        labels.append("Rental")
    if perishable > 0.5:
        labels.append("Perishable")
    if eternal > 0.5:
        labels.append("Eternal")
    return "+".join(labels) if labels else "Normal"


def _sticker_bucket(eternal: float, perishable: float, rental: float) -> str:
    if rental > 0.5:
        return "Rental"
    if perishable > 0.5:
        return "Perishable"
    if eternal > 0.5:
        return "Eternal"
    return "Normal"


def _decode_jokers(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots(group_row, "jokers")
    cats = _cat_slots(cat_row)
    start_tok = GROUP_TOKEN_START["jokers"]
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
                "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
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
                "sticker": _sticker_label(eternal, perishable, rental),
                "perish_tally": max(0.0, float(row[10]) * 5.0),
            }
        )
    return out


def _decode_consumables(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots(group_row, "consumables")
    cats = _cat_slots(cat_row)
    start_tok = GROUP_TOKEN_START["consumables"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start_tok + slot]):
            continue
        ent = 26 + slot
        item_id = int(cats[ent, 0])
        subtype = int(cats[ent, 1])
        out.append(
            {
                "slot": slot,
                "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
                "item_id": item_id,
                "subtype": subtype,
                "subtype_name": SUBTYPE_NAMES.get(subtype, "unknown"),
                "sell_cost": float(feats[slot, 0]) * 10.0,
            }
        )
    return out


def _decode_shop(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots(group_row, "shop")
    cats = _cat_slots(cat_row)
    start_tok = GROUP_TOKEN_START["shop"]
    out: list[dict[str, Any]] = []
    shop_idx = 0
    for slot in range(feats.shape[0]):
        if bool(pad_row[start_tok + slot]):
            continue
        row = feats[slot]
        ent = 30 + slot
        item_id = int(cats[ent, 0])
        subtype = int(cats[ent, 1])
        is_voucher = subtype == SUBTYPE_VOUCHER or float(row[6]) > 0.5
        is_booster = subtype == SUBTYPE_BOOSTER or float(row[7]) > 0.5
        kind = "voucher" if is_voucher else ("booster" if is_booster else "shop_item")
        if kind == "shop_item":
            my_shop_index = shop_idx
            shop_idx += 1
        else:
            my_shop_index = -1
        is_joker = subtype == SUBTYPE_JOKER
        eternal, perishable, rental = float(row[8]), float(row[9]), float(row[10])
        item = {
            "key": ID_TO_ITEM.get(item_id, f"id_{item_id}"),
            "item_id": item_id,
            "subtype": subtype,
            "subtype_name": SUBTYPE_NAMES.get(subtype, "unknown"),
            "kind": kind,
            "slot": slot,
            "shop_index": my_shop_index,
            "cost": int(round(float(row[0]) * 15.0)),
            "chips_val": float(row[1]) * 100.0 if is_joker else 0.0,
            "mult_val": float(row[2]) * 30.0 if is_joker else 0.0,
            "xmult": is_joker and float(row[3]) > 0.001,
            "xmult_log": float(row[3]) if is_joker else 0.0,
            "x_mult_val": math.exp(min(30.0, float(row[3]) * 2.0)) if is_joker else 1.0,
            "is_scaling": is_joker and float(row[4]) > 0.5,
            "scaling_counter": (
                max(0.0, math.expm1(max(0.0, float(row[5]) * 4.0))) if is_joker else 0.0
            ),
            "eternal": is_joker and eternal > 0.5,
            "perishable": is_joker and perishable > 0.5,
            "rental": is_joker and rental > 0.5,
            "sticker": _sticker_label(eternal, perishable, rental) if is_joker else "N/A",
            "sticker_bucket": _sticker_bucket(eternal, perishable, rental)
            if is_joker
            else "None",
            "perish_tally": max(0.0, float(row[11]) * 5.0) if is_joker else 0.0,
            "edition": int(cats[ent, 4]),
        }
        item["is_scaling_mult"] = bool(
            item["is_scaling"] and is_joker and item["mult_val"] > 0.01
        )
        item["is_target"] = bool(item["xmult"] or item["is_scaling_mult"])
        out.append(item)
    return out


def _decode_pack(
    group_row: np.ndarray, cat_row: np.ndarray, pad_row: np.ndarray
) -> list[dict[str, Any]]:
    feats = _group_slots(group_row, "pack")
    cats = _cat_slots(cat_row)
    start_tok = GROUP_TOKEN_START["pack"]
    out: list[dict[str, Any]] = []
    for slot in range(feats.shape[0]):
        if bool(pad_row[start_tok + slot]):
            continue
        row = feats[slot]
        ent = 38 + slot
        item_id = int(cats[ent, 0])
        subtype = int(cats[ent, 1])
        rank_id = int(cats[ent, 2])
        suit_id = int(cats[ent, 3])
        if subtype == PACK_SUBTYPE_PLAYING_CARD:
            rank = PLAYING_RANKS[rank_id] if 0 <= rank_id < len(PLAYING_RANKS) else "?"
            suit = PLAYING_SUITS[suit_id] if 0 <= suit_id < len(PLAYING_SUITS) else "?"
            key = f"playing:{rank}{suit}"
        else:
            key = ID_TO_ITEM.get(item_id, f"id_{item_id}")
        is_joker = subtype == SUBTYPE_JOKER
        eternal, perishable, rental = float(row[7]), float(row[8]), float(row[9])
        out.append(
            {
                "slot": slot,
                "pack_index": slot,
                "key": key,
                "item_id": item_id,
                "subtype": subtype,
                "subtype_name": SUBTYPE_NAMES.get(subtype, "unknown"),
                "sticker": _sticker_label(eternal, perishable, rental) if is_joker else "N/A",
                "rank": PLAYING_RANKS[rank_id] if 0 <= rank_id < len(PLAYING_RANKS) else "",
                "suit": PLAYING_SUITS[suit_id] if 0 <= suit_id < len(PLAYING_SUITS) else "",
            }
        )
    return out


def _decode_boss(group_row: np.ndarray) -> dict[str, Any]:
    feats = _group_slots(group_row, "boss")[0]
    active = np.flatnonzero(feats[:28] > 0.5)
    upcoming = np.flatnonzero(feats[28:56] > 0.5)
    active_key = ID_TO_BOSS.get(int(active[0]), None) if active.size else None
    upcoming_key = ID_TO_BOSS.get(int(upcoming[0]), None) if upcoming.size else None
    return {
        "active_key": active_key,
        "upcoming_key": upcoming_key,
        "is_boss": bool(feats[56] > 0.5),
        "disabled": bool(feats[57] > 0.5),
        "has_blind": bool(feats[58] > 0.5),
        "blind_on_deck": (
            "Small"
            if feats[59] > 0.5
            else "Big"
            if feats[60] > 0.5
            else "Boss"
            if feats[61] > 0.5
            else None
        ),
        "has_upcoming": bool(feats[62] > 0.5),
    }


def _offer_display(item: dict[str, Any]) -> str:
    prefix = ""
    if item["kind"] == "voucher":
        prefix = "V:"
    elif item["kind"] == "booster":
        prefix = "B:"
    elif item["subtype"] != SUBTYPE_JOKER:
        prefix = f"{item['subtype_name']}:"
    tags: list[str] = []
    if item["kind"] == "shop_item" and item["subtype"] == SUBTYPE_JOKER:
        if item["xmult"]:
            tags.append("xMult")
        if item["is_scaling_mult"]:
            tags.append("scaling+Mult")
        elif item["is_scaling"]:
            tags.append("scaling")
        if item["sticker"] != "Normal":
            tags.append(item["sticker"])
    tag_str = f",{','.join(tags)}" if tags else ""
    return f"{prefix}{item['key']}(${item['cost']}{tag_str})"


def _joker_display(jokers: list[dict[str, Any]]) -> str:
    if not jokers:
        return "(없음)"
    parts: list[str] = []
    for j in jokers:
        tags: list[str] = []
        if j["xmult"]:
            tags.append("xMult")
        if j["is_scaling"]:
            tags.append("scaling")
        if j["sticker"] != "Normal":
            tags.append(j["sticker"])
        suffix = f"[{','.join(tags)}]" if tags else ""
        parts.append(f"{j['key']}{suffix}")
    return " | ".join(parts)


class AuditCollector:
    def __init__(self) -> None:
        self.offers_all: list[dict[str, Any]] = []
        self.shop_visits: list[dict[str, Any]] = []
        self.shop_decisions: list[dict[str, Any]] = []
        self.rental_purchases: list[dict[str, Any]] = []
        self.episodes: dict[int, dict[str, Any]] = {}
        self.next_offer_id = 0
        self.next_visit_id = 0
        self.safety = {"refused_actions": 0, "softlocks": 0}

    def new_shop_visit(
        self,
        *,
        ep: "EpisodeAudit",
        dec: dict[str, Any],
        jokers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        visit = {
            "visit_id": self.next_visit_id,
            "seed_idx": ep.seed_idx,
            "seed": ep.seed,
            "ante": dec["ante"],
            "round": dec["round"],
            "start_dollars": dec["dollars"],
            "end_dollars": dec["dollars"],
            "start_jokers": jokers,
            "decisions": [],
            "offers": [],
            "rerolls": 0,
            "exit_action": None,
            "exit_rerolls": 0,
            "exit_dollars": None,
            "exit_amask18": None,
            "exit_cap_override": False,
            "exit_cap_reached": False,
        }
        self.next_visit_id += 1
        self.shop_visits.append(visit)
        ep.shop_visits.append(visit)
        if ep.current_round is not None:
            ep.current_round["shops"].append(visit)
        return visit

    def create_offer(
        self,
        *,
        ep: "EpisodeAudit",
        visit: dict[str, Any],
        item: dict[str, Any],
        dec: dict[str, Any],
    ) -> dict[str, Any]:
        offer = {
            "offer_id": self.next_offer_id,
            "visit_id": visit["visit_id"],
            "seed_idx": ep.seed_idx,
            "seed": ep.seed,
            "ante": dec["ante"],
            "round": dec["round"],
            "key": item["key"],
            "item_id": item["item_id"],
            "subtype": item["subtype"],
            "kind": item["kind"],
            "slot": item["slot"],
            "shop_index": item["shop_index"],
            "cost": item["cost"],
            "xmult": item["xmult"],
            "x_mult_val": item.get("x_mult_val", 1.0),
            "edition": int(item.get("edition", 0)),
            "is_scaling": item["is_scaling"],
            "is_scaling_mult": item["is_scaling_mult"],
            "is_target": item["is_target"],
            "is_joker": item["kind"] == "shop_item" and item["subtype"] == SUBTYPE_JOKER,
            "sticker": item["sticker"],
            "sticker_bucket": item["sticker_bucket"],
            "eternal": item["eternal"],
            "perishable": item["perishable"],
            "rental": item["rental"],
            "first_dollars": dec["dollars"],
            "max_dollars_while_offered": dec["dollars"],
            "affordable": dec["dollars"] >= item["cost"],
            "buyable_mask": False,
            "bought": False,
            "bought_dollars": None,
            "bought_action": None,
            "finalized": False,
            "passed": False,
            "close_reason": None,
            "first_visit_offer_index": len(visit["offers"]),
        }
        self.next_offer_id += 1
        self.offers_all.append(offer)
        visit["offers"].append(offer)
        return offer

    def close_offer(self, offer: dict[str, Any], reason: str) -> None:
        if offer["finalized"]:
            return
        offer["finalized"] = True
        offer["close_reason"] = reason
        if not offer["bought"]:
            offer["passed"] = True

    def close_active_offers(self, ep: "EpisodeAudit", reason: str) -> None:
        if ep.active_shop is None:
            return
        for offer in list(ep.active_shop.get("active_offers", [])):
            self.close_offer(offer, reason)
        ep.active_shop["active_offers"] = []

    def close_shop_visit(self, ep: "EpisodeAudit", reason: str) -> None:
        if ep.active_shop is None:
            return
        self.close_active_offers(ep, reason)
        visit = ep.active_shop["visit"]
        visit["end_dollars"] = ep.last_dec_dollars if ep.last_dec_dollars is not None else visit["end_dollars"]
        ep.active_shop = None


class EpisodeAudit:
    def __init__(
        self,
        *,
        seed_idx: int,
        seed_prefix: str,
        stake: int,
        max_steps: int,
        obs_version: str = "v7",
        use_pointer: bool = False,
        use_subset: bool = False,
        use_physics_skip: bool = False,
    ) -> None:
        self.seed_idx = int(seed_idx)
        self.seed = f"{seed_prefix}{self.seed_idx}"
        self.obs_version = normalize_obs_version(obs_version)
        self.use_pointer = bool(use_pointer)
        self.use_subset = bool(use_subset)
        self.use_physics_skip = bool(use_physics_skip)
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
            obs_version=self.obs_version,
        )
        max_slots = int(self.arena.max_slots)
        if max_slots != 1:
            raise RuntimeError(f"expected max_slots=1, got {max_slots}")
        global_dim = global_token_dim_for_version(self.obs_version)
        group_flat_dim = group_flat_dim_for_version(self.obs_version)
        self.obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
        self.masks = np.empty((max_slots, NUM_MACRO_ACTIONS), dtype=np.uint8)
        self.g = np.empty((max_slots, global_dim), dtype=np.float32)
        self.grp = np.empty((max_slots, group_flat_dim), dtype=np.float32)
        self.cat = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
        self.pad = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
        self.physics_summary = (
            np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
            if self.use_physics_skip
            else None
        )
        if self.use_subset:
            self.play_masks = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
            self.play_feats = np.empty(
                (max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
            )
            self.play_counts = np.empty((max_slots,), dtype=np.int32)
            self.disc_masks = np.empty((max_slots, SUBSET_MAX), dtype=np.uint16)
            self.disc_feats = np.empty(
                (max_slots, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32
            )
            self.disc_counts = np.empty((max_slots,), dtype=np.int32)
        else:
            self.play_masks = self.play_feats = self.play_counts = None
            self.disc_masks = self.disc_feats = self.disc_counts = None
        if self.use_pointer:
            c_cards = POINTER_NUM_CARD_ENTITIES
            self.action_type_mask = np.empty((max_slots,), dtype=np.uint32)
            self.entity_mask = np.empty(
                (max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64
            )
            self.card_active = np.zeros((max_slots, c_cards), dtype=np.uint8)
            self.card_min = np.zeros((max_slots, c_cards), dtype=np.uint8)
            self.card_max = np.zeros((max_slots, c_cards), dtype=np.uint8)
            self.card_allowed = np.zeros((max_slots, c_cards), dtype=np.uint32)
            self.card_forced = np.zeros((max_slots, c_cards), dtype=np.uint32)
        else:
            self.action_type_mask = self.entity_mask = None
            self.card_active = self.card_min = self.card_max = None
            self.card_allowed = self.card_forced = None
        self.prev_phase: str | None = None
        self.last_dec_dollars: int | None = None
        self.last_state: dict[str, Any] | None = None
        self.trace_rounds: list[dict[str, Any]] = []
        self.current_round: dict[str, Any] | None = None
        self.in_combat = False
        self.pending_blind_slot: str | None = None
        self.pending_boss_key: str | None = None
        self.blind_seq = 0
        self.active_shop: dict[str, Any] | None = None
        self.shop_visits: list[dict[str, Any]] = []
        self.active_rentals: list[dict[str, Any]] = []
        self.last_consumables: list[dict[str, Any]] = []
        self.last_jokers: list[dict[str, Any]] = []
        self.last_shop_items: list[dict[str, Any]] = []

    def start_round(self, dec: dict[str, Any], jokers: list[dict[str, Any]], consumables: list[dict[str, Any]]) -> None:
        self.blind_seq += 1
        if self.pending_blind_slot == "Boss" or dec["is_boss"]:
            bkey = dec.get("active_boss_key") or self.pending_boss_key or "Boss"
            label = f"Boss ({bkey})"
        else:
            label = (
                self.pending_blind_slot
                or dec.get("blind_on_deck")
                or "Blind"
            )
        rec: dict[str, Any] = {
            "round_index": len(self.trace_rounds),
            "ante": dec["ante"],
            "round_num": dec["round"],
            "blind_label": label,
            "start_dollars": dec["dollars"],
            "end_dollars": dec["dollars"],
            "jokers_start": jokers,
            "jokers_end": jokers,
            "consumables_start": consumables,
            "score_ratio_max": dec["score_ratio"],
            "score_ratio_last": dec["score_ratio"],
            "blind_chips": dec["blind_chips"],
            "score_ratio_clipped": dec["score_ratio_raw"] >= 1.999,
            "cleared": None,
            "combat": {
                "play_hand": 0,
                "discard": 0,
                "use_consumable": 0,
                "other": 0,
                "decisions": 0,
                "hands_left_start": dec["hands_left"],
                "discards_left_start": dec["discards_left"],
                "hands_left_min": dec["hands_left"],
                "discards_left_min": dec["discards_left"],
                "last_play_hand": None,
            },
            "shops": [],
            "pack_actions": 0,
            "pack_decisions": [],
            "estimated_final_score": None,
            "last_play_hand": None,
            "final_death": None,
        }
        self.trace_rounds.append(rec)
        self.current_round = rec
        self.in_combat = True

    def update_round_state(
        self,
        dec: dict[str, Any],
        jokers: list[dict[str, Any]],
        consumables: list[dict[str, Any]],
    ) -> None:
        if self.current_round is None:
            return
        r = self.current_round
        r["end_dollars"] = dec["dollars"]
        r["jokers_end"] = jokers
        r["consumables_last"] = consumables
        if dec["phase"] in ("selecting_hand", "round_eval"):
            r["score_ratio_max"] = max(float(r["score_ratio_max"]), dec["score_ratio"])
            r["score_ratio_last"] = dec["score_ratio"]
            r["score_ratio_clipped"] = bool(r.get("score_ratio_clipped")) or dec["score_ratio_raw"] >= 1.999
            r["blind_chips"] = dec["blind_chips"]
            comb = r["combat"]
            comb["hands_left_min"] = min(int(comb["hands_left_min"]), dec["hands_left"])
            comb["discards_left_min"] = min(int(comb["discards_left_min"]), dec["discards_left"])
        if dec["phase"] == "round_eval":
            r["cleared"] = bool(dec["score_ratio"] >= 0.999)
            self.in_combat = False

    def finalize_cleared_round(self) -> None:
        """Mark the active combat round as cleared and estimate its final score."""
        if self.current_round is None or not self.in_combat:
            return
        r = self.current_round
        r["cleared"] = True
        self.in_combat = False
        lph = (r.get("combat") or {}).get("last_play_hand")
        target = float(r.get("blind_chips", 0.0) or 0.0)
        if lph is not None and target > 0.0:
            est = float(lph.get("chips_before", 0.0)) + float(
                lph.get("solver_hand_score", 0.0)
            )
            r["estimated_final_score"] = est
            r["estimated_final_score_from_solver"] = bool(lph.get("solver_clears", False))
            if bool(lph.get("solver_clears", False)) and est >= target:
                r["cleared_estimate_ok"] = True


def _choose_episode_batch(
    active: list[EpisodeAudit],
) -> tuple[
    list[EpisodeAudit],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    eps: list[EpisodeAudit] = []
    g_rows: list[np.ndarray] = []
    grp_rows: list[np.ndarray] = []
    cat_rows: list[np.ndarray] = []
    pad_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    ps_rows: list[np.ndarray] = []
    subset_rows: dict[str, list[np.ndarray]] = {
        "play_masks": [],
        "play_feats": [],
        "play_counts": [],
        "disc_masks": [],
        "disc_feats": [],
        "disc_counts": [],
    }
    pointer_rows: dict[str, list[np.ndarray]] = {
        "action_type_mask": [],
        "entity_mask": [],
        "card_active": [],
        "card_min": [],
        "card_max": [],
        "card_allowed": [],
        "card_forced": [],
    }
    for ep in active:
        k = int(ep.arena.write_batch_into(ep.obs, ep.masks))
        if k <= 0:
            raise RuntimeError(f"arena returned k={k} for active episode {ep.seed}")
        kt = int(ep.arena.write_token_batch_into(ep.g, ep.grp, ep.cat, ep.pad))
        if kt != k or k != 1:
            raise RuntimeError(f"token batch mismatch k={k} kt={kt} for {ep.seed}")
        if ep.use_physics_skip:
            assert ep.physics_summary is not None
            kps = int(ep.arena.write_physics_summary_into(ep.physics_summary))
            if kps != k:
                raise RuntimeError(
                    f"physics_summary batch mismatch kps={kps} k={k} for {ep.seed}"
                )
            ps_rows.append(ep.physics_summary[:1])
        if ep.use_subset:
            assert ep.play_masks is not None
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
                raise RuntimeError(
                    f"subset batch mismatch ks={ks} k={k} for {ep.seed}"
                )
            subset_rows["play_masks"].append(ep.play_masks[:1])
            subset_rows["play_feats"].append(ep.play_feats[:1])
            subset_rows["play_counts"].append(ep.play_counts[:1])
            subset_rows["disc_masks"].append(ep.disc_masks[:1])
            subset_rows["disc_feats"].append(ep.disc_feats[:1])
            subset_rows["disc_counts"].append(ep.disc_counts[:1])
        if ep.use_pointer:
            assert ep.action_type_mask is not None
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
                raise RuntimeError(
                    f"pointer mask mismatch kp={kp} k={k} for {ep.seed}"
                )
            pointer_rows["action_type_mask"].append(ep.action_type_mask[:1])
            pointer_rows["entity_mask"].append(ep.entity_mask[:1])
            pointer_rows["card_active"].append(ep.card_active[:1])
            pointer_rows["card_min"].append(ep.card_min[:1])
            pointer_rows["card_max"].append(ep.card_max[:1])
            pointer_rows["card_allowed"].append(ep.card_allowed[:1])
            pointer_rows["card_forced"].append(ep.card_forced[:1])
        eps.append(ep)
        g_rows.append(ep.g[:1])
        grp_rows.append(ep.grp[:1])
        cat_rows.append(ep.cat[:1])
        pad_rows.append(ep.pad[:1])
        mask_rows.append(ep.masks[:1])
    aux: dict[str, Any] = {}
    if ps_rows:
        aux["physics_summary"] = np.concatenate(ps_rows, axis=0)
    if subset_rows["play_masks"]:
        aux["subset"] = {
            k: np.concatenate(v, axis=0) for k, v in subset_rows.items()
        }
    if pointer_rows["action_type_mask"]:
        aux["pointer"] = {
            k: np.concatenate(v, axis=0) for k, v in pointer_rows.items()
        }
    return (
        eps,
        np.concatenate(g_rows, axis=0),
        np.concatenate(grp_rows, axis=0),
        np.concatenate(cat_rows, axis=0),
        np.concatenate(pad_rows, axis=0),
        np.concatenate(mask_rows, axis=0),
        aux,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--out-report", type=Path, default=Path("artifacts/gold_loss_forensic_report.json"))
    parser.add_argument("--out-traces", type=Path, default=Path("artifacts/gold_loss_10traces.md"))
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed-prefix", default="DIAG_PROBE_G_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--stake", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--pool", type=int, default=16)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--n-traces", type=int, default=10)
    parser.add_argument(
        "--obs-version",
        choices=["auto", "v7", "v8_physics", "v9_all_deck", "v10_zero_drop"],
        default="auto",
        help="Checkpoint observation layout (default auto: detect from checkpoint).",
    )
    args = parser.parse_args()

    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    device = torch.device(args.device)
    root = Path(__file__).resolve().parents[1]
    if not args.checkpoint.is_absolute():
        args.checkpoint = root / args.checkpoint
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    _log(f"loading checkpoint {_display_path(args.checkpoint, root)}")
    model, cfg, obs_version = load_token_model(
        args.checkpoint, device, args.obs_version
    )
    is_pointer = str(getattr(model, "policy_head_mode", "")) == "pointer_v1"
    use_subset = bool(getattr(model, "enable_subset_scorer", False))
    use_physics_skip = bool(getattr(model, "use_physics_skip", False))
    physics_skip_dim = int(
        getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM)
        if use_physics_skip
        else 0
    )
    if is_pointer and not use_subset:
        raise RuntimeError("pointer_v1 audit requires enable_subset_scorer=True")
    _log(
        f"loaded obs_version={obs_version} head={getattr(model, 'policy_head_mode', '?')} "
        f"subset={use_subset} physics_skip={use_physics_skip}"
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
                    obs_version=obs_version,
                    use_pointer=is_pointer,
                    use_subset=use_subset,
                    use_physics_skip=use_physics_skip,
                )
            )
            next_seed += 1
        eps, g_buf, grp_buf, cat_buf, pad_buf, mask_buf, aux = _choose_episode_batch(
            active
        )
        if not eps:
            break
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            g_buf,
            grp_buf,
            cat_buf,
            pad_buf,
            device=device,
            obs_version=obs_version,
        )
        mask_t = torch.from_numpy(mask_buf.view(np.bool_)).to(device)
        ps_t = None
        if use_physics_skip:
            ps_t = torch.from_numpy(
                np.ascontiguousarray(
                    aux["physics_summary"][:, :physics_skip_dim], dtype=np.float32
                )
            ).to(device)
        subset_buf = aux.get("subset")
        pointer_buf = aux.get("pointer")
        fwd_extra: dict[str, Any] = {}
        if subset_buf is not None:
            fwd_extra.update(
                {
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
            )
        action_type_mask_t = entity_mask_t = None
        card_active_t = card_min_t = card_max_t = card_allowed_t = card_forced_t = None
        if is_pointer:
            assert pointer_buf is not None
            at_bits = np.arange(POINTER_NUM_ACTION_TYPES, dtype=np.uint32)
            action_type_mask_t = torch.from_numpy(
                (
                    (pointer_buf["action_type_mask"][:, None] >> at_bits[None, :])
                    & np.uint32(1)
                ).astype(bool)
            ).to(device)
            ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
            entity_mask_t = torch.from_numpy(
                (
                    (pointer_buf["entity_mask"][:, :, None] >> ent_shifts[None, None, :])
                    & np.uint64(1)
                ).astype(bool)
            ).to(device)
            card_active_t = torch.from_numpy(
                pointer_buf["card_active"].astype(np.int64)
            ).to(device)
            card_min_t = torch.from_numpy(
                pointer_buf["card_min"].astype(np.int64)
            ).to(device)
            card_max_t = torch.from_numpy(
                pointer_buf["card_max"].astype(np.int64)
            ).to(device)
            card_allowed_t = torch.from_numpy(
                pointer_buf["card_allowed"].astype(np.int64)
            ).to(device)
            card_forced_t = torch.from_numpy(
                pointer_buf["card_forced"].astype(np.int64)
            ).to(device)
            fwd_extra["entity_mask"] = entity_mask_t
        with torch.no_grad():
            out = _model_out(
                model,
                g_t,
                grp_t,
                cat_t,
                pad_t,
                physics_summary=ps_t,
                **fwd_extra,
            )
            if is_pointer:
                assert action_type_mask_t is not None and entity_mask_t is not None
                assert (
                    card_active_t is not None
                    and card_min_t is not None
                    and card_max_t is not None
                    and card_allowed_t is not None
                    and card_forced_t is not None
                )
                type_logits = out["policy_logits"].float()
                masked_logits = type_logits.masked_fill(~action_type_mask_t, -1e9)
                log_probs, probs = masked_distribution(
                    type_logits, action_type_mask_t
                )
                top1_prob = masked_logits.softmax(dim=-1).max(dim=-1).values
                top2_prob = torch.topk(probs, k=2, dim=-1).values
                ent = -(probs * log_probs).sum(dim=-1)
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
                actions_t = pointer_sample["action_types"].to(dtype=torch.int64)
                entity_slots_np = (
                    pointer_sample["entity_slots"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=False)
                )
                card_targets_np = (
                    pointer_sample["card_targets"]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=False)
                )
                p_logits_np = (
                    out["play_subset_logits"].detach().float().cpu().numpy()
                    if "play_subset_logits" in out
                    else None
                )
                d_logits_np = (
                    out["disc_subset_logits"].detach().float().cpu().numpy()
                    if "disc_subset_logits" in out
                    else None
                )
            else:
                logits = out["policy_logits"]
                masked_logits = logits.masked_fill(~mask_t, -1e9)
                actions_t = masked_logits.argmax(dim=-1)
                log_probs, probs = masked_distribution(logits, mask_t)
                top1_prob = masked_logits.softmax(dim=-1).max(dim=-1).values
                top2_prob = torch.topk(probs, k=2, dim=-1).values
                ent = -(probs * log_probs).sum(dim=-1)
                entity_slots_np = None
                card_targets_np = None
                p_logits_np = None
                d_logits_np = None
        actions_np = actions_t.detach().cpu().numpy().astype(np.int64, copy=False)
        top1_np = top1_prob.detach().float().cpu().numpy().astype(np.float64)
        top2_np = top2_prob[:, 1].detach().float().cpu().numpy().astype(np.float64)
        ent_np = ent.detach().float().cpu().numpy().astype(np.float64)

        next_active: list[EpisodeAudit] = []
        for r, ep in enumerate(eps):
            pointer_at = int(actions_np[r]) if is_pointer else None
            pointer_slot = int(entity_slots_np[r]) if is_pointer else 0
            pointer_targets = int(card_targets_np[r]) if is_pointer else 0
            action = int(actions_np[r]) if not is_pointer else 0
            top1 = float(top1_np[r])
            top2 = float(top2_np[r])
            gap = max(0.0, top1 - top2)
            entropy = float(ent_np[r])
            mask_bool = mask_buf[r].astype(bool)
            g_row = g_buf[r]
            grp_row = grp_buf[r]
            cat_row = cat_buf[r]
            pad_row = pad_buf[r]
            dec = _decode_global_row(g_row)
            jokers = _decode_jokers(grp_row, cat_row, pad_row)
            consumables = _decode_consumables(grp_row, cat_row, pad_row)
            shop_items = _decode_shop(grp_row, cat_row, pad_row)
            pack_items = _decode_pack(grp_row, cat_row, pad_row)
            boss = _decode_boss(grp_row)
            card_mask = 0
            if is_pointer:
                assert pointer_at is not None and subset_buf is not None
                if pointer_at == 3 and p_logits_np is not None:
                    cnt = int(subset_buf["play_counts"][r])
                    if cnt > 0:
                        slot = int(np.argmax(p_logits_np[r, :cnt]))
                        card_mask = int(subset_buf["play_masks"][r, slot])
                elif pointer_at == 4 and d_logits_np is not None:
                    cnt = int(subset_buf["disc_counts"][r])
                    if cnt > 0:
                        slot = int(np.argmax(d_logits_np[r, :cnt]))
                        card_mask = int(subset_buf["disc_masks"][r, slot])
                action = _pointer_to_macro_id(
                    pointer_at,
                    pointer_slot,
                    shop_items=shop_items,
                    pack_items=pack_items,
                    consumables=consumables,
                    jokers=jokers,
                )
            solver_log_score = max(0.0, float(g_row[GLOBAL_DIM]))
            solver_hand_score = math.expm1(min(12.0, solver_log_score) * 16.0)
            solver_clears = bool(float(g_row[GLOBAL_DIM + 1]) > 0.5)
            ep.last_dec_dollars = dec["dollars"]
            ep.last_consumables = consumables
            ep.last_jokers = jokers
            ep.last_shop_items = shop_items

            # Monitor rental purchases for two subsequent blind rounds.
            for purchase in ep.active_rentals:
                if ep.blind_seq <= int(purchase["base_blind_seq"]) + 2:
                    cur = int(dec["dollars"])
                    if purchase["min_dollars_after"] is None or cur < int(purchase["min_dollars_after"]):
                        purchase["min_dollars_after"] = cur
                    if cur < 10:
                        purchase["crashed_below_10"] = True

            # A combat round is cleared as soon as the next non-combat state appears.
            if ep.in_combat and dec["phase"] != "selecting_hand":
                ep.finalize_cleared_round()

            # Shop stays open across `pack_opening` (opening a booster returns to the
            # same shop visit); only close it when the phase leaves shop/pack.
            if dec["phase"] not in ("shop", "pack_opening") and ep.active_shop is not None:
                collector.close_shop_visit(ep, "phase_change")
                if ep.current_round is not None:
                    ep.current_round["end_dollars"] = dec["dollars"]

            if dec["phase"] == "blind_select":
                ep.pending_blind_slot = boss["blind_on_deck"] or dec["blind_on_deck"]
                ep.pending_boss_key = (
                    dec.get("active_boss_key")
                    or boss["upcoming_key"]
                    or boss["active_key"]
                )
                if ep.current_round is not None:
                    ep.current_round["end_dollars"] = dec["dollars"]
                    ep.current_round["jokers_end"] = jokers
            elif dec["phase"] == "selecting_hand":
                need_new_round = (
                    ep.current_round is None
                    or not ep.in_combat
                    or int(ep.current_round["ante"]) != dec["ante"]
                    or int(ep.current_round["round_num"]) != dec["round"]
                    or (
                        ep.pending_blind_slot
                        and ep.pending_blind_slot not in str(ep.current_round["blind_label"])
                    )
                )
                if need_new_round:
                    if ep.current_round is not None and ep.in_combat:
                        ep.finalize_cleared_round()
                    ep.start_round(dec, jokers, consumables)
                ep.update_round_state(dec, jokers, consumables)
                comb = ep.current_round["combat"]
                comb["decisions"] += 1
                if action == 3:
                    comb["play_hand"] += 1
                    chips_before = (
                        dec["score_ratio"] * dec["blind_chips"]
                        if dec["blind_chips"] > 1.0
                        else 0.0
                    )
                    comb["last_play_hand"] = {
                        "chips_before": chips_before,
                        "blind_chips": dec["blind_chips"],
                        "solver_hand_score": solver_hand_score,
                        "solver_clears": solver_clears,
                    }
                elif action == 4:
                    comb["discard"] += 1
                elif action in (31, 32):
                    comb["use_consumable"] += 1
                else:
                    comb["other"] += 1
            elif dec["phase"] == "round_eval":
                if ep.current_round is not None:
                    ep.update_round_state(dec, jokers, consumables)
            elif dec["phase"] == "shop":
                if ep.current_round is None:
                    # Defensive: attach any orphan shop to a minimal pseudo-round.
                    ep.start_round(dec, jokers, consumables)
                    ep.in_combat = False
                    ep.current_round["cleared"] = None
                if ep.active_shop is None:
                    visit = collector.new_shop_visit(ep=ep, dec=dec, jokers=jokers)
                    ep.active_shop = {
                        "visit": visit,
                        "active_offers": [],
                        "rerolls": 0,
                        "prev_was_reroll": False,
                    }
                ep.update_round_state(dec, jokers, consumables)
                shop_state = ep.active_shop
                visit = shop_state["visit"]
                visit["end_dollars"] = dec["dollars"]

                # Match current shop items to previously active offers by identity
                # (item_id, subtype, cost, sticker, edition), because buying an item
                # compacts the remaining shop item indices.
                current_items = sorted(
                    [x for x in shop_items if x["kind"] == "shop_item"],
                    key=lambda x: int(x["shop_index"]),
                )
                prev_offers = list(shop_state["active_offers"])
                used_offer_ids: set[int] = set()
                active_offers: list[dict[str, Any]] = []
                for item in current_items:
                    chosen: dict[str, Any] | None = None
                    for offer in prev_offers:
                        if offer["offer_id"] in used_offer_ids:
                            continue
                        if (
                            int(offer["item_id"]) == int(item["item_id"])
                            and int(offer["subtype"]) == int(item["subtype"])
                            and int(offer["cost"]) == int(item["cost"])
                            and offer["sticker"] == item["sticker"]
                            and int(offer["edition"]) == int(item.get("edition", 0))
                        ):
                            chosen = offer
                            break
                    if chosen is not None:
                        used_offer_ids.add(int(chosen["offer_id"]))
                        chosen["slot"] = item["slot"]
                        chosen["shop_index"] = item["shop_index"]
                        active_offers.append(chosen)
                    else:
                        offer = collector.create_offer(
                            ep=ep, visit=visit, item=item, dec=dec
                        )
                        used_offer_ids.add(int(offer["offer_id"]))
                        active_offers.append(offer)
                for offer in prev_offers:
                    if int(offer["offer_id"]) not in used_offer_ids:
                        collector.close_offer(offer, "offer_changed")
                shop_state["active_offers"] = active_offers
                for offer in active_offers:
                    if dec["dollars"] >= int(offer["cost"]):
                        offer["affordable"] = True
                    offer["max_dollars_while_offered"] = max(
                        int(offer["max_dollars_while_offered"]), int(dec["dollars"])
                    )
                    idx = int(offer["shop_index"])
                    if idx >= 0 and (bool(mask_bool[6 + idx]) or bool(mask_bool[10 + idx])):
                        offer["buyable_mask"] = True

                rerolls_before = int(shop_state["rerolls"])
                effective_next_round = bool(action == 19 or (action == 18 and rerolls_before >= SHOP_REROLLS_SAFETY_BOUND))
                cap_override = bool(action == 18 and rerolls_before >= SHOP_REROLLS_SAFETY_BOUND)
                buyable_target_indices: list[int] = []
                buyable_shop_indices: list[int] = []
                for item in shop_items:
                    if item["kind"] != "shop_item":
                        continue
                    idx = int(item["shop_index"])
                    if idx >= 0 and (bool(mask_bool[6 + idx]) or bool(mask_bool[10 + idx])):
                        buyable_shop_indices.append(idx)
                        if item.get("is_target"):
                            buyable_target_indices.append(idx)
                chosen_buy_idx = (
                    action - 6 if 6 <= action <= 9 else (action - 10 if 10 <= action <= 13 else None)
                )
                visit_dec = {
                    "seed_idx": ep.seed_idx,
                    "ante": dec["ante"],
                    "round": dec["round"],
                    "dollars": dec["dollars"],
                    "action": action,
                    "action_name": ACTION_NAMES[action],
                    "top1": top1,
                    "top2": top2,
                    "gap": gap,
                    "entropy": entropy,
                    "rerolls_before": rerolls_before,
                    "amask18": bool(mask_bool[18]),
                    "effective_next_round": effective_next_round,
                    "cap_override": cap_override,
                    "buyable_target_shop_indices": buyable_target_indices,
                    "buyable_shop_indices": buyable_shop_indices,
                    "chosen_buy_index": chosen_buy_idx,
                    "missed_buyable_target": bool(buyable_target_indices)
                    and (chosen_buy_idx not in buyable_target_indices),
                    "offers": [dict(x) for x in shop_items],
                    "offers_display": [_offer_display(x) for x in shop_items],
                    "jokers": jokers,
                }
                visit["decisions"].append(visit_dec)
                collector.shop_decisions.append(visit_dec)
                ep.current_round["jokers_end"] = jokers
                ep.current_round["end_dollars"] = dec["dollars"]

                # Apply action side effects to shop offer tracking.
                if action == 18 and rerolls_before < SHOP_REROLLS_SAFETY_BOUND:
                    shop_state["rerolls"] = rerolls_before + 1
                    collector.close_active_offers(ep, "reroll")
                elif 6 <= action <= 13:
                    buy_idx = action - 6 if action <= 9 else action - 10
                    target_offer = None
                    for offer in active_offers:
                        if int(offer["shop_index"]) == int(buy_idx):
                            target_offer = offer
                            break
                    if target_offer is not None:
                        target_offer["bought"] = True
                        target_offer["bought_dollars"] = dec["dollars"]
                        target_offer["bought_action"] = ACTION_NAMES[action]
                        collector.close_offer(target_offer, "bought")
                        shop_state["active_offers"] = [
                            o for o in active_offers if o is not target_offer
                        ]
                        if target_offer["rental"]:
                            purchase = {
                                "seed_idx": ep.seed_idx,
                                "seed": ep.seed,
                                "key": target_offer["key"],
                                "visit_id": visit["visit_id"],
                                "ante": dec["ante"],
                                "round": dec["round"],
                                "base_blind_seq": ep.blind_seq,
                                "purchase_dollars": dec["dollars"],
                                "cost": target_offer["cost"],
                                "min_dollars_after": None,
                                "crashed_below_10": False,
                            }
                            collector.rental_purchases.append(purchase)
                            ep.active_rentals.append(purchase)
                if effective_next_round:
                    visit["exit_action"] = action
                    visit["exit_action_name"] = ACTION_NAMES[action]
                    visit["exit_rerolls"] = rerolls_before
                    visit["exit_dollars"] = dec["dollars"]
                    visit["exit_amask18"] = bool(mask_bool[18])
                    visit["exit_cap_override"] = cap_override
                    visit["exit_cap_reached"] = bool(rerolls_before >= SHOP_REROLLS_SAFETY_BOUND)
                    collector.close_active_offers(ep, "exit")
                    collector.close_shop_visit(ep, "exit")
                    if ep.current_round is not None:
                        ep.current_round["end_dollars"] = dec["dollars"]
                        ep.current_round["jokers_end"] = jokers
            elif dec["phase"] == "pack_opening":
                if ep.active_shop is not None:
                    ep.active_shop["visit"]["end_dollars"] = dec["dollars"]
                if ep.current_round is not None:
                    ep.update_round_state(dec, jokers, consumables)
                    ep.current_round["pack_actions"] += 1
                    ep.current_round["pack_decisions"].append(
                        {
                            "ante": dec["ante"],
                            "round": dec["round"],
                            "dollars": dec["dollars"],
                            "action": action,
                            "action_name": ACTION_NAMES[action],
                            "top1": top1,
                            "top2": top2,
                            "gap": gap,
                            "entropy": entropy,
                            "items": pack_items,
                            "display": [
                                (
                                    f"{it['key']}"
                                    + (
                                        f"[{it['sticker']}]"
                                        if it.get("sticker") not in ("N/A", "Normal", None)
                                        else ""
                                    )
                                )
                                for it in pack_items
                            ],
                        }
                    )

            # Save the pre-action state (used for death profile).
            ep.last_state = {
                "phase": dec["phase"],
                "ante": dec["ante"],
                "round": dec["round"],
                "dollars": dec["dollars"],
                "hands_left": dec["hands_left"],
                "discards_left": dec["discards_left"],
                "score_ratio": dec["score_ratio"],
                "blind_chips": dec["blind_chips"],
                "action": action,
                "action_name": ACTION_NAMES[action],
                "consumables": consumables,
                "jokers": jokers,
                "shop_items": shop_items,
                "amask18": bool(mask_bool[18]),
                "rerolls_this_shop": int(ep.active_shop["rerolls"]) if ep.active_shop is not None else 0,
            }
            ep.prev_phase = dec["phase"]

            if is_pointer:
                assert pointer_at is not None
                ep.arena.step_batch_pointer(
                    np.asarray([pointer_at], dtype=np.uint8),
                    np.asarray([pointer_slot], dtype=np.uint8),
                    np.asarray([card_mask], dtype=np.uint32),
                    np.asarray([pointer_targets], dtype=np.uint32),
                    batch_latency_ms=0.0,
                )
            else:
                ep.arena.step_batch_i64(
                    np.asarray([action], dtype=np.int64), batch_latency_ms=0.0
                )
            total_decisions += 1
            if ep.arena.is_done:
                if ep.active_shop is not None:
                    collector.close_shop_visit(ep, "episode_end")
                summary = json.loads(ep.arena.summary_json())
                collector.safety["refused_actions"] += int(summary.get("refused_actions", 0))
                collector.safety["softlocks"] += int(summary.get("softlocks", 0))
                raw_outcomes = summary.get("outcomes") or []
                if len(raw_outcomes) != 1:
                    raise RuntimeError(
                        f"expected 1 outcome for {ep.seed}, got {len(raw_outcomes)}"
                    )
                outcome = raw_outcomes[0]
                if str(outcome.get("seed")) != ep.seed:
                    raise RuntimeError(
                        f"seed mismatch: expected {ep.seed}, got {outcome.get('seed')}"
                    )
                if ep.current_round is not None:
                    cur = ep.current_round
                    if not bool(outcome.get("won", False)) and len(ep.trace_rounds) > 0:
                        cur = ep.trace_rounds[-1]
                        death = outcome.get("death") or {}
                        cur["final_death"] = {
                            "score_ratio": float(death.get("score_ratio", 0.0)),
                            "final_score": float(death.get("final_score", 0.0)),
                            "blind_chips": float(death.get("blind_chips", 0.0)),
                            "hands_left": int(death.get("hands_left", 0)),
                            "boss_key": death.get("boss_key"),
                            "boss_name": death.get("boss_name"),
                        }
                        cur["cleared"] = False
                        death_key = str(death.get("boss_key") or "")
                        if death_key and death_key not in ("bl_small", "bl_big") and cur["blind_label"] in ("Boss", "Boss (Boss)", "Blind"):
                            cur["blind_label"] = f"Boss ({death_key})"
                collector.episodes[ep.seed_idx] = {
                    "seed_idx": ep.seed_idx,
                    "seed": ep.seed,
                    "won": bool(outcome.get("won", False)),
                    "ante": int(outcome.get("ante", 0)),
                    "outcome": outcome,
                    "last_state": ep.last_state,
                    "trace_rounds": ep.trace_rounds,
                    "n_decisions": 0,
                }
                finished += 1
                if finished % 25 == 0 or finished == n_games:
                    _log(
                        f"finished {finished}/{n_games} games decisions={total_decisions} "
                        f"elapsed={time.monotonic() - t0:.1f}s"
                    )
            else:
                next_active.append(ep)
        active = next_active

    # Fix per-episode decision counts by summing trace combat decisions + shop decisions.
    for ep in collector.episodes.values():
        shop_n = sum(len(v["decisions"]) for r in ep["trace_rounds"] for v in r.get("shops", []))
        combat_n = sum(int(r["combat"]["decisions"]) for r in ep["trace_rounds"])
        ep["n_decisions"] = combat_n + shop_n

    report = _build_report(
        collector=collector,
        args=args,
        cfg=cfg,
        elapsed_s=time.monotonic() - t0,
        total_decisions=total_decisions,
    )
    traces_md = _render_traces_md(collector, args, int(args.n_traces), root=root)
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_traces.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    args.out_traces.write_text(traces_md, encoding="utf-8")
    _log(f"saved {args.out_report}")
    _log(f"saved {args.out_traces}")
    _log(
        "headline: "
        + json.dumps(
            {
                "games": len(collector.episodes),
                "wins": sum(1 for e in collector.episodes.values() if e["won"]),
                "losses": sum(1 for e in collector.episodes.values() if not e["won"]),
                "offers": len(collector.offers_all),
                "shop_decisions": len(collector.shop_decisions),
            },
            ensure_ascii=False,
        )
    )


def _rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(100.0 * float(num) / float(den), 2)


def _mean(values: list[float], digits: int = 4) -> float | None:
    if not values:
        return None
    return _round(float(sum(values)) / len(values), digits)


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": _round(float(arr.mean()), 4),
        "p50": _round(float(np.percentile(arr, 50)), 4),
        "p90": _round(float(np.percentile(arr, 90)), 4),
        "p95": _round(float(np.percentile(arr, 95)), 4),
        "max": _round(float(arr.max()), 4),
    }


def _offer_aggregate(offers: list[dict[str, Any]]) -> dict[str, Any]:
    bought = sum(1 for o in offers if o["bought"])
    affordable = [o for o in offers if o["affordable"]]
    affordable_bought = sum(1 for o in affordable if o["bought"])
    buyable = [o for o in offers if o["buyable_mask"]]
    buyable_bought = sum(1 for o in buyable if o["bought"])
    buyable_unbought = len(buyable) - buyable_bought
    affordable_unbought = len(affordable) - affordable_bought
    return {
        "offers": len(offers),
        "bought": bought,
        "purchase_rate_pct": _rate(bought, len(offers)),
        "affordable_offers": len(affordable),
        "affordable_bought": affordable_bought,
        "affordable_unbought": affordable_unbought,
        "missed_of_affordable_pct": _rate(affordable_unbought, len(affordable)),
        "buyable_mask_offers": len(buyable),
        "buyable_mask_bought": buyable_bought,
        "buyable_mask_unbought": buyable_unbought,
        "missed_of_buyable_mask_pct": _rate(buyable_unbought, len(buyable)),
    }


def _sticker_aggregate(offers: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bucket in ("Normal", "Eternal", "Perishable", "Rental"):
        group = [o for o in offers if o["is_joker"] and o["sticker_bucket"] == bucket]
        bought = sum(1 for o in group if o["bought"])
        out[bucket] = {
            "offers": len(group),
            "bought": bought,
            "purchase_rate_pct": _rate(bought, len(group)),
        }
    combo: dict[str, int] = {}
    for o in offers:
        if o["is_joker"]:
            combo[o["sticker"]] = combo.get(o["sticker"], 0) + 1
    out["combo_counts"] = combo
    return out


def _build_report(
    *,
    collector: AuditCollector,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    elapsed_s: float,
    total_decisions: int,
) -> dict[str, Any]:
    episodes = [collector.episodes[i] for i in sorted(collector.episodes)]
    wins = sum(1 for e in episodes if e["won"])
    losses = [e for e in episodes if not e["won"]]
    loss_details: list[dict[str, Any]] = []
    for e in losses:
        death = e["outcome"].get("death") or {}
        last = e["last_state"] or {}
        cons = last.get("consumables") or []
        subtypes = {int(c["subtype"]) for c in cons}
        ratio = float(death.get("score_ratio", 0.0))
        loss_details.append(
            {
                "seed_idx": e["seed_idx"],
                "seed": e["seed"],
                "ante": int(e["ante"]),
                "boss_key": death.get("boss_key"),
                "boss_name": death.get("boss_name"),
                "score_ratio": ratio,
                "final_score": death.get("final_score"),
                "blind_chips": death.get("blind_chips"),
                "hands_left": death.get("hands_left"),
                "boss_key_short": str(death.get("boss_key") or "").replace("bl_", ""),
                "has_consumable": len(cons) > 0,
                "consumable_count": len(cons),
                "has_tarot": 2 in subtypes,
                "has_planet": 3 in subtypes,
                "has_spectral": 4 in subtypes,
                "has_discard_left": int(last.get("discards_left", 0) or 0) > 0,
                "discards_left": int(last.get("discards_left", 0) or 0),
                "hands_left_last_state": int(last.get("hands_left", 0) or 0),
                "last_dollars": int(last.get("dollars", 0) or 0),
                "last_action": last.get("action_name"),
                "xmult_count_last": sum(1 for j in (last.get("jokers") or []) if j.get("xmult")),
                "jokers_last": [j.get("key") for j in (last.get("jokers") or [])],
            }
        )

    # Area 1: missed shop opportunities.
    target_offers = [o for o in collector.offers_all if o["is_target"]]
    xmult_offers = [o for o in collector.offers_all if o["xmult"]]
    scaling_offers = [o for o in collector.offers_all if o["is_scaling_mult"]]
    joker_offers = [o for o in collector.offers_all if o["is_joker"]]
    missed_examples = [
        {
            "seed_idx": o["seed_idx"],
            "seed": o["seed"],
            "ante": o["ante"],
            "round": o["round"],
            "key": o["key"],
            "cost": o["cost"],
            "first_dollars": o["first_dollars"],
            "max_dollars_while_offered": o["max_dollars_while_offered"],
            "sticker": o["sticker"],
            "xmult": o["xmult"],
            "is_scaling_mult": o["is_scaling_mult"],
        }
        for o in target_offers
        if o["buyable_mask"] and not o["bought"]
    ][:20]

    shop_exits = [
        v
        for v in collector.shop_visits
        if v["exit_action"] is not None
    ]
    exits_ge10 = [v for v in shop_exits if v["exit_dollars"] is not None and int(v["exit_dollars"]) >= 10]
    exits_ge10_amask18_false = [v for v in exits_ge10 if v["exit_amask18"] is False]
    exits_cap = [v for v in shop_exits if v["exit_cap_reached"]]
    exits_cap_ge10 = [v for v in exits_cap if v["exit_dollars"] is not None and int(v["exit_dollars"]) >= 10]
    exits_cap_ge10_amask18_false = [
        v for v in exits_cap_ge10 if v["exit_amask18"] is False
    ]
    cap_override_visits = [v for v in shop_exits if v["exit_cap_override"]]
    cap_override_ge10 = [
        v for v in cap_override_visits if v["exit_dollars"] is not None and int(v["exit_dollars"]) >= 10
    ]
    exits_ge10_amask18_true = [v for v in exits_ge10 if v["exit_amask18"] is True]
    exits_ge10_action19_amask18_true = [
        v
        for v in exits_ge10
        if v["exit_action"] == 19 and v["exit_amask18"] is True
    ]
    exits_ge10_action19_amask18_false = [
        v
        for v in exits_ge10
        if v["exit_action"] == 19 and v["exit_amask18"] is False
    ]
    cap_reached_visits = [
        v for v in shop_exits if int(v.get("exit_rerolls", 0) or 0) >= SHOP_REROLLS_SAFETY_BOUND
    ]

    # Area 2: combat / macro resolver.
    bucket_ge85 = [d for d in loss_details if d["score_ratio"] >= 0.85]
    bucket_mid = [d for d in loss_details if 0.50 <= d["score_ratio"] < 0.85]
    bucket_lt50 = [d for d in loss_details if d["score_ratio"] < 0.50]
    any_cons = [d for d in loss_details if d["has_consumable"]]
    tarot_cons = [d for d in loss_details if d["has_tarot"]]
    planet_cons = [d for d in loss_details if d["has_planet"]]
    spectral_cons = [d for d in loss_details if d["has_spectral"]]
    disc_left = [d for d in loss_details if d["has_discard_left"]]
    disc_hist: dict[str, int] = {}
    for d in loss_details:
        key = str(d["discards_left"])
        disc_hist[key] = disc_hist.get(key, 0) + 1

    # Area 3: shop policy confidence.
    shop_decs = collector.shop_decisions
    next_decs = [d for d in shop_decs if d["action"] == 19]
    effective_next_decs = [d for d in shop_decs if d["effective_next_round"]]
    buy_decs = [d for d in shop_decs if 6 <= d["action"] <= 13]
    reroll_decs = [d for d in shop_decs if d["action"] == 18]
    missed_target_decs = [d for d in shop_decs if d["missed_buyable_target"]]
    next_richer_decs = [
        d
        for d in next_decs
        if int(d["dollars"]) >= 10 and bool(d["amask18"])
    ]

    def _top1_bucket(p: float) -> str:
        if p < 0.4:
            return "lt_0.40"
        if p < 0.7:
            return "0.40_to_0.70"
        if p < 0.9:
            return "0.70_to_0.90"
        return "ge_0.90"

    top1_bucket_counts: dict[str, int] = {
        "lt_0.40": 0,
        "0.40_to_0.70": 0,
        "0.70_to_0.90": 0,
        "ge_0.90": 0,
    }
    for d in shop_decs:
        top1_bucket_counts[_top1_bucket(float(d["top1"]))] += 1
    next_top1_buckets: dict[str, int] = {
        "lt_0.40": 0,
        "0.40_to_0.70": 0,
        "0.70_to_0.90": 0,
        "ge_0.90": 0,
    }
    for d in next_decs:
        next_top1_buckets[_top1_bucket(float(d["top1"]))] += 1
    missed_top1 = [d["top1"] for d in missed_target_decs]
    missed_confident = [d for d in missed_target_decs if float(d["top1"]) >= 0.7]
    missed_action_dist: dict[str, int] = {}
    for d in missed_target_decs:
        nm = str(d["action_name"])
        missed_action_dist[nm] = missed_action_dist.get(nm, 0) + 1
    death_xmult_zero = [d for d in loss_details if int(d["xmult_count_last"]) == 0]
    death_hands_left_1 = [
        d for d in loss_details if int(d["hands_left_last_state"]) == 1
    ]
    all_top1 = [d["top1"] for d in shop_decs]
    all_gap = [d["gap"] for d in shop_decs]
    all_ent = [d["entropy"] for d in shop_decs]
    next_top1 = [d["top1"] for d in next_decs]
    next_gap = [d["gap"] for d in next_decs]
    next_dollars = [float(d["dollars"]) for d in next_decs]
    all_dollars = [float(d["dollars"]) for d in shop_decs]
    dollar_hist: dict[str, int] = {"<5": 0, "5-9": 0, "10-14": 0, "15-24": 0, "25+": 0}
    for d in next_decs:
        v = int(d["dollars"])
        if v < 5:
            dollar_hist["<5"] += 1
        elif v < 10:
            dollar_hist["5-9"] += 1
        elif v < 15:
            dollar_hist["10-14"] += 1
        elif v < 25:
            dollar_hist["15-24"] += 1
        else:
            dollar_hist["25+"] += 1

    # Offer examples / all offers snapshot for trace-independent audit? Keep concise report.
    report: dict[str, Any] = {
        "meta": {
            "script": "scripts/audit_gold_losses.py",
            "checkpoint": _display_path(args.checkpoint),
            "seed_prefix": args.seed_prefix,
            "seed_start": int(args.seed_start),
            "games": len(episodes),
            "stake": int(args.stake),
            "max_steps": int(args.max_steps),
            "stop_on_win": True,
            "device": str(args.device),
            "elapsed_s": _round(elapsed_s, 2),
            "total_decisions": int(total_decisions),
            "config": {
                "model_type": cfg.get("model_type"),
                "d_model": cfg.get("d_model"),
                "num_layers": cfg.get("num_layers"),
                "nhead": cfg.get("nhead"),
                "token_groups": cfg.get("token_groups"),
                "obs_version": cfg.get("obs_version"),
                "global_token_dim": cfg.get("global_token_dim"),
                "policy_head_mode": cfg.get("policy_head_mode"),
                "use_split_phase_heads": cfg.get("use_split_phase_heads"),
                "readout_fuse_mode": cfg.get("readout_fuse_mode"),
                "use_physics_skip": cfg.get("use_physics_skip", False),
            },
            "opportunity_definition": (
                "xMult joker = public JokerView x_mult_val > 1.0 (token xmult feature > 0); "
                "scaling +Mult joker = is_scaling and mult_val > 0.01; target = union. "
                "All decoding uses public token observations only."
            ),
        },
        "summary": {
            "games": len(episodes),
            "wins": wins,
            "losses": len(losses),
            "win_rate_pct": _rate(wins, len(episodes)),
            "mean_ante": _mean([float(e["ante"]) for e in episodes], 3),
            "refused_actions": int(collector.safety["refused_actions"]),
            "softlocks": int(collector.safety["softlocks"]),
        },
        "area1_missed_shop_opportunities": {
            "shop_visits_total": len(collector.shop_visits),
            "shop_visits_with_exit": len(shop_exits),
            "shop_decisions_total": len(shop_decs),
            "offers_all_shop_items": len(collector.offers_all),
            "opportunity_classes": {
                "xmult_jokers": _offer_aggregate(xmult_offers),
                "scaling_mult_jokers": _offer_aggregate(scaling_offers),
                "target_xmult_or_scaling_mult": _offer_aggregate(target_offers),
                "all_shop_jokers": _offer_aggregate(joker_offers),
            },
            "stickers": {
                "all_shop_jokers": _sticker_aggregate(joker_offers),
                "target_xmult_or_scaling_mult": _sticker_aggregate(target_offers),
            },
            "rental_purchases": {
                "purchases": len(collector.rental_purchases),
                "crashed_below_10_within_2_rounds": sum(
                    1
                    for p in collector.rental_purchases
                    if p["min_dollars_after"] is not None and int(p["min_dollars_after"]) < 10
                ),
                "crash_rate_pct": _rate(
                    sum(
                        1
                        for p in collector.rental_purchases
                        if p["min_dollars_after"] is not None and int(p["min_dollars_after"]) < 10
                    ),
                    len(collector.rental_purchases),
                ),
                "mean_min_dollars_after": _mean(
                    [
                        float(p["min_dollars_after"])
                        for p in collector.rental_purchases
                        if p["min_dollars_after"] is not None
                    ],
                    3,
                ),
                "details": collector.rental_purchases,
            },
            "reroll_cap": {
                "shop_visits_total": len(collector.shop_visits),
                "shop_exits_total": len(shop_exits),
                "exits_dollars_ge_10": len(exits_ge10),
                "exits_dollars_ge_10_amask18_true": len(exits_ge10_amask18_true),
                "exits_dollars_ge_10_amask18_false": len(exits_ge10_amask18_false),
                "pct_exits_dollars_ge_10_amask18_false": _rate(
                    len(exits_ge10_amask18_false), len(shop_exits)
                ),
                "pct_shop_visits_dollars_ge_10_amask18_false": _rate(
                    len(exits_ge10_amask18_false), len(collector.shop_visits)
                ),
                "pct_exits_dollars_ge_10_amask18_true": _rate(
                    len(exits_ge10_amask18_true), len(shop_exits)
                ),
                "exits_ge_10_action19_amask18_false": len(exits_ge10_action19_amask18_false),
                "exits_ge_10_action19_amask18_true": len(exits_ge10_action19_amask18_true),
                "pct_exits_dollars_ge_10_action19_amask18_true": _rate(
                    len(exits_ge10_action19_amask18_true), len(shop_exits)
                ),
                "visits_reaching_3_rerolls": len(cap_reached_visits),
                "visits_reaching_safety_bound": len(cap_reached_visits),
                "pct_visits_reaching_3_rerolls": _rate(
                    len(cap_reached_visits), len(shop_exits)
                ),
                "exits_cap_reached": len(exits_cap),
                "exits_cap_reached_dollars_ge_10": len(exits_cap_ge10),
                "exits_cap_reached_dollars_ge_10_amask18_false": len(
                    exits_cap_ge10_amask18_false
                ),
                "pct_shop_visits_cap_reached_dollars_ge_10": _rate(
                    len(exits_cap_ge10), len(collector.shop_visits)
                ),
                "cap_override_action18_visits": len(cap_override_visits),
                "cap_override_action18_dollars_ge_10": len(cap_override_ge10),
                "note": (
                    "Rust wrapper guards Reroll at the 64-per-shop safety bound by overriding "
                    "action 18 to NextRound; the canonical action mask (amask[18]) reflects game "
                    "legal_actions (dollars >= reroll_cost) and is reported separately from "
                    "wrapper-level safety-bound exits."
                ),
            },
            "missed_target_examples": missed_examples,
        },
        "area2_combat_macro_resolver": {
            "losses": len(losses),
            "death_score_ratio_buckets": {
                "ge_0_85": {
                    "count": len(bucket_ge85),
                    "pct": _rate(len(bucket_ge85), len(losses)),
                },
                "0_50_to_0_85": {
                    "count": len(bucket_mid),
                    "pct": _rate(len(bucket_mid), len(losses)),
                },
                "lt_0_50": {
                    "count": len(bucket_lt50),
                    "pct": _rate(len(bucket_lt50), len(losses)),
                },
            },
            "death_unused_consumables": {
                "any_consumable_count": len(any_cons),
                "any_consumable_pct": _rate(len(any_cons), len(losses)),
                "tarot_count": len(tarot_cons),
                "tarot_pct": _rate(len(tarot_cons), len(losses)),
                "planet_count": len(planet_cons),
                "planet_pct": _rate(len(planet_cons), len(losses)),
                "spectral_count": len(spectral_cons),
                "spectral_pct": _rate(len(spectral_cons), len(losses)),
                "mean_consumables_at_death": _mean(
                    [float(d["consumable_count"]) for d in loss_details], 3
                ),
            },
            "death_remaining_discard": {
                "with_discard_left_count": len(disc_left),
                "with_discard_left_pct": _rate(len(disc_left), len(losses)),
                "mean_discards_left_at_death": _mean(
                    [float(d["discards_left"]) for d in loss_details], 3
                ),
                "discards_left_distribution": dict(sorted(disc_hist.items(), key=lambda kv: int(kv[0]))),
            },
            "death_hands_left": {
                "distribution": _count_distribution(
                    [int(d["hands_left"] or 0) for d in loss_details]
                ),
                "mean": _mean(
                    [float(d["hands_left"] or 0) for d in loss_details], 3
                ),
                "last_state_hands_left_1_count": len(death_hands_left_1),
                "last_state_hands_left_1_pct": _rate(
                    len(death_hands_left_1), len(losses)
                ),
            },
            "death_xmult": {
                "mean_xmult_count_last": _mean(
                    [float(d["xmult_count_last"]) for d in loss_details], 3
                ),
                "zero_xmult_count": len(death_xmult_zero),
                "zero_xmult_pct": _rate(len(death_xmult_zero), len(losses)),
            },
            "losses_ante_distribution": _count_distribution([d["ante"] for d in loss_details]),
            "loss_details": loss_details,
        },
        "area3_shop_policy_confidence": {
            "shop_decisions": len(shop_decs),
            "top1_prob": _quantiles(all_top1),
            "top1_top2_gap": _quantiles(all_gap),
            "entropy_nats": _quantiles(all_ent),
            "mean_top1_prob": _mean(all_top1, 4),
            "mean_top1_top2_gap": _mean(all_gap, 4),
            "mean_entropy_nats": _mean(all_ent, 4),
            "mean_dollars_all_shop_decisions": _mean(all_dollars, 3),
            "next_round_action19": {
                "decisions": len(next_decs),
                "mean_top1_prob": _mean(next_top1, 4),
                "mean_top1_top2_gap": _mean(next_gap, 4),
                "mean_dollars": _mean(next_dollars, 3),
                "top1_prob": _quantiles(next_top1),
                "dollars_histogram": dollar_hist,
            },
            "top1_prob_buckets": top1_bucket_counts,
            "next_round_top1_prob_buckets": next_top1_buckets,
            "action_groups_confidence": {
                "buy_actions_6_to_13": {
                    "decisions": len(buy_decs),
                    "mean_top1_prob": _mean([d["top1"] for d in buy_decs], 4),
                    "mean_top1_top2_gap": _mean([d["gap"] for d in buy_decs], 4),
                    "pct_top1_ge_0_7": _rate(
                        sum(1 for d in buy_decs if float(d["top1"]) >= 0.7),
                        len(buy_decs),
                    ),
                },
                "reroll_action_18": {
                    "decisions": len(reroll_decs),
                    "mean_top1_prob": _mean([d["top1"] for d in reroll_decs], 4),
                    "mean_top1_top2_gap": _mean([d["gap"] for d in reroll_decs], 4),
                    "pct_top1_ge_0_7": _rate(
                        sum(1 for d in reroll_decs if float(d["top1"]) >= 0.7),
                        len(reroll_decs),
                    ),
                },
                "next_round_action_19": {
                    "decisions": len(next_decs),
                    "mean_top1_prob": _mean(next_top1, 4),
                    "mean_top1_top2_gap": _mean(next_gap, 4),
                    "pct_top1_ge_0_7": _rate(
                        sum(1 for d in next_decs if float(d["top1"]) >= 0.7),
                        len(next_decs),
                    ),
                },
                "next_round_with_dollars_ge_10_and_amask18": {
                    "decisions": len(next_richer_decs),
                    "mean_top1_prob": _mean(
                        [d["top1"] for d in next_richer_decs], 4
                    ),
                    "pct_top1_ge_0_7": _rate(
                        sum(1 for d in next_richer_decs if float(d["top1"]) >= 0.7),
                        len(next_richer_decs),
                    ),
                },
            },
            "missed_buyable_target_decisions": {
                "decisions": len(missed_target_decs),
                "mean_top1_prob": _mean(missed_top1, 4),
                "median_top1_prob": _quantiles(missed_top1).get("p50"),
                "top1_ge_0_7_count": len(missed_confident),
                "top1_ge_0_7_pct": _rate(
                    len(missed_confident), len(missed_target_decs)
                ),
                "action_distribution": missed_action_dist,
            },
            "effective_next_round": {
                "decisions": len(effective_next_decs),
                "mean_top1_prob": _mean([d["top1"] for d in effective_next_decs], 4),
                "mean_dollars": _mean([float(d["dollars"]) for d in effective_next_decs], 3),
            },
            "action_distribution": _count_distribution(
                [d["action_name"] for d in shop_decs]
            ),
        },
        "area4_traces": {
            "trace_file": str(args.out_traces),
            "selection_rule": "losses with final ante 4..6 stratified across ante and score-ratio buckets",
        },
    }
    return report


def _count_distribution(values: list[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        key = str(v)
        out[key] = out.get(key, 0) + 1

    def _sort_key(kv: tuple[str, int]) -> tuple[int, float, str]:
        try:
            return (0, float(kv[0]), kv[0])
        except ValueError:
            return (1, 0.0, kv[0])

    return dict(sorted(out.items(), key=_sort_key))


def _select_trace_episodes(
    collector: AuditCollector, n_traces: int
) -> list[dict[str, Any]]:
    losses = [
        e
        for e in sorted(collector.episodes.values(), key=lambda x: x["seed_idx"])
        if not e["won"]
    ]
    candidates = [e for e in losses if 4 <= int(e["ante"]) <= 6]
    if len(candidates) < n_traces:
        # Fill with closest-ante losses if the sample is unusually small.
        extra = sorted(
            [e for e in losses if e not in candidates],
            key=lambda e: (abs(int(e["ante"]) - 5), e["seed_idx"]),
        )
        candidates.extend(extra[: n_traces - len(candidates)])

    def bucket(e: dict[str, Any]) -> str:
        r = float((e["outcome"].get("death") or {}).get("score_ratio", 0.0))
        if r >= 0.85:
            return "ge85"
        if r >= 0.50:
            return "mid"
        return "lt50"

    # Deterministic stratified round-robin across (ante, bucket).
    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for e in candidates:
        groups.setdefault((int(e["ante"]), bucket(e)), []).append(e)
    keys = sorted(groups.keys())
    selected: list[dict[str, Any]] = []
    used: set[int] = set()
    while len(selected) < n_traces and any(groups[k] for k in keys):
        for k in keys:
            if len(selected) >= n_traces:
                break
            while groups[k]:
                e = groups[k].pop(0)
                if e["seed_idx"] in used:
                    continue
                selected.append(e)
                used.add(e["seed_idx"])
                break
    selected.sort(key=lambda e: (int(e["ante"]), e["seed_idx"]))
    return selected


def _render_traces_md(
    collector: AuditCollector,
    args: argparse.Namespace,
    n_traces: int,
    root: Path | None = None,
) -> str:
    selected = _select_trace_episodes(collector, n_traces)
    lines: list[str] = []
    lines.append("# Gold Loss Forensic Traces (Entity-Token Policy)")
    lines.append("")
    lines.append(
        f"- Checkpoint: `{_display_path(args.checkpoint, root)}`"
    )
    lines.append(
        f"- Seeds: `{args.seed_prefix}{args.seed_start}..{args.seed_prefix}{int(args.seed_start) + int(args.games) - 1}` "
        f"(stake={args.stake}, deterministic greedy, `stop_on_win`, `max_steps={args.max_steps}`)"
    )
    lines.append(
        f"- Selected: {len(selected)} losses in Ante 4-6 (stratified by ante and score-ratio bucket)."
    )
    lines.append("")
    lines.append("Format per round: `[Ante/Blind | 보유 $ | 보유 조커(스티커)]`, combat summary, shop offers & chosen action, and achieved/target blind score.")
    lines.append("")
    for gi, ep in enumerate(selected, start=1):
        outcome = ep["outcome"]
        death = outcome.get("death") or {}
        ratio = float(death.get("score_ratio", 0.0))
        last_round = ep["trace_rounds"][-1] if ep["trace_rounds"] else {}
        death_key = str(death.get("boss_key") or "")
        death_blind = last_round.get("blind_label") or death_key or "?"
        if death_key not in ("", "bl_small", "bl_big"):
            death_blind = f"{death_blind} / key={death_key} / name={death.get('boss_name')}"
        lines.append(
            f"## Game {gi} — `{ep['seed']}` | Loss | Final Ante {ep['ante']} | "
            f"Blind: {death_blind} | "
            f"Death score `{float(death.get('final_score', 0.0)):.0f} / {float(death.get('blind_chips', 0.0)):.0f}` "
            f"({ratio * 100:.1f}%) | hands_left {death.get('hands_left', '?')}"
        )
        last = ep.get("last_state") or {}
        if last:
            cons_txt = ", ".join(
                f"{c['key']}({c['subtype_name']})" for c in (last.get("consumables") or [])
            ) or "없음"
            lines.append(
                f"- Death pre-action state: phase=`{last.get('phase')}`, $={last.get('dollars')}, "
                f"hands_left={last.get('hands_left')}, discards_left={last.get('discards_left')}, "
                f"action=`{last.get('action_name')}`, 미사용 소모품: [{cons_txt}]"
            )
            lines.append(
                f"- Death jokers: {_joker_display(last.get('jokers') or [])}"
            )
        lines.append("")
        for r in ep["trace_rounds"]:
            final_death = r.get("final_death")
            if final_death is not None:
                sr = float(final_death["score_ratio"])
                score_str = (
                    f"{float(final_death['final_score']):.0f} / {float(final_death['blind_chips']):.0f} "
                    f"({sr * 100:.1f}%, LOSS)"
                )
            elif r.get("cleared"):
                target = float(r.get("blind_chips", 0.0))
                est = r.get("estimated_final_score")
                if est is not None and target > 0.0:
                    score_str = (
                        f"~{float(est):.0f} / {target:.0f} ({float(est) / target:.2f}x, "
                        f"CLEARED; solver PlayHand 추정)"
                    )
                else:
                    sr = float(r.get("score_ratio_max", 0.0))
                    clipped = bool(r.get("score_ratio_clipped"))
                    prog = min(2.0, sr) * target
                    score_str = (
                        f">= {target:.0f} / {target:.0f} (CLEARED; 마지막 결정 전 "
                        f"{prog:.0f}/{target:.0f}{', clipped' if clipped else ''})"
                    )
            else:
                sr = float(r.get("score_ratio_max", 0.0))
                target = float(r.get("blind_chips", 0.0))
                clipped = bool(r.get("score_ratio_clipped"))
                score_str = (
                    f"~{target * min(sr, 2.0):.0f} / {target:.0f} "
                    f"({sr:.3f}x{', clipped' if clipped else ''})"
                )
            comb = r.get("combat") or {}
            lines.append(
                f"### [{r['ante']}/{r['blind_label']}] | 보유 $ {r.get('start_dollars', '?')} → ${r.get('end_dollars', '?')} | "
                f"조커: {_joker_display(r.get('jokers_end') or [])}"
            )
            lines.append(
                f"- 전투: PlayHand {comb.get('play_hand', 0)}, Discard {comb.get('discard', 0)}, "
                f"UseConsumable {comb.get('use_consumable', 0)}, decisions {comb.get('decisions', 0)} | "
                f"달성/목표: {score_str}"
            )
            pack_decs = r.get("pack_decisions") or []
            if pack_decs:
                lines.append(f"- 팩: decisions {len(pack_decs)}")
                for pd in pack_decs:
                    items_txt = " ; ".join(pd.get("display") or []) or "(없음)"
                    lines.append(
                        f"  - ${pd['dollars']} | 팩 진열: {items_txt} | 선택: **{pd['action_name']}** "
                        f"(top1={pd['top1']:.3f}, gap={pd['gap']:.3f})"
                    )
            shops = r.get("shops") or []
            if not shops:
                lines.append("- 상점: 없음")
            for shop in shops:
                lines.append(
                    f"- 상점 (visit {shop['visit_id']}, start ${shop.get('start_dollars')} → exit ${shop.get('exit_dollars')}, "
                    f"exit={shop.get('exit_action_name') or shop.get('exit_action')}, "
                    f"rerolls {shop.get('exit_rerolls')}):"
                )
                for d in shop.get("decisions") or []:
                    offers = " ; ".join(d.get("offers_display") or []) or "(진열 없음)"
                    act = d["action_name"]
                    act_idx = int(d["action"])
                    chosen_target = ""
                    if 6 <= act_idx <= 13:
                        buy_idx = act_idx - 6 if act_idx <= 9 else act_idx - 10
                        for item in d.get("offers") or []:
                            if (
                                item.get("kind") == "shop_item"
                                and int(item.get("shop_index", -1)) == int(buy_idx)
                            ):
                                chosen_target = f" → {item.get('key')}"
                                break
                    elif act_idx in (16, 17):
                        bidx = act_idx - 16
                        boosters = [
                            x
                            for x in (d.get("offers") or [])
                            if x.get("kind") == "booster"
                        ]
                        if 0 <= bidx < len(boosters):
                            chosen_target = f" → {boosters[bidx].get('key')}"
                    if d.get("cap_override"):
                        act = f"{act} ({SHOP_REROLLS_SAFETY_BOUND}-reroll cap override → NextRound)"
                    extra = ""
                    if not d["amask18"]:
                        extra += ", amask18=0"
                    if d.get("rerolls_before", 0) >= SHOP_REROLLS_SAFETY_BOUND:
                        extra += f", rerolls_before={d['rerolls_before']}"
                    lines.append(
                        f"  - ${d['dollars']} | 진열: {offers} | 선택: **{act}{chosen_target}** "
                        f"(top1={d['top1']:.3f}, gap={d['gap']:.3f}, ent={d['entropy']:.3f}{extra})"
                    )
            lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
