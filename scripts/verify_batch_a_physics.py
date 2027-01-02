#!/usr/bin/env python3
"""Independent adversarial verification for Batch A physics patches.

This script intentionally only reads existing repository artifacts/code and
writes no repository files. It exercises the real `_native.abi3.so` bindings,
`balatro_fsd.training.token_encoder`, the real Rust solver via a temporary
compiled helper (using the vendored path snapshot at `vendor/jackdaw-balatro`),
and the actual jackdaw engine deck configuration.

Run with a Python environment that has the project dependencies and the
`jackdaw` Python package installed (for the read-only deck-config probe):
  python scripts/verify_batch_a_physics.py

Known limitation: the vendored snapshot includes only upstream tracked source
files (no compiled `jackdaw._core` extension), so the Python `from jackdaw.core.game
import Game` probe still requires an externally installed `jackdaw` Python package.
This is not a required CI/sign-off gate; the Rust helper portion resolves the
vendored crates offline.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from balatro_fsd._native import (  # noqa: E402
    NativeHybridVecEnv,
    encode_entity_tokens_json,
    estimate_boss_impact_json,
)

from balatro_fsd.env.hybrid_env import BalatroHybridEnv  # noqa: E402
from balatro_fsd.training.encoder import (  # noqa: E402
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
)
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
from balatro_fsd.training.token_encoder import (  # noqa: E402
    NUM_CAT_FIELDS,
    POKER_HAND_NAMES,
    SUBTYPE_PLAYING_CARD,
    SUBTYPE_SPECTRAL,
    _blind_amount,
    _boss_target_chips,
    _interest_held,
    _interest_loss_if_bought,
    _stake_scaling_level,
    encode_entity_tokens,
)

FIXTURES = REPO / "tests" / "fixtures"
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS
SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
JACKDAW_VENDOR = REPO / "vendor" / "jackdaw-balatro"

SPECTRAL_KEYS = (
    "c_familiar",
    "c_grim",
    "c_incantation",
    "c_talisman",
    "c_aura",
    "c_wraith",
    "c_sigil",
    "c_ouija",
    "c_ectoplasm",
    "c_immolate",
    "c_ankh",
    "c_deja_vu",
    "c_hex",
    "c_trance",
    "c_medium",
    "c_cryptid",
    "c_soul",
    "c_black_hole",
)

DECK_OVERLAYS: dict[str, dict[str, Any]] = {
    "Red": {
        "back": "b_red",
        "no_interest": False,
        "ante_scaling": 1.0,
        "spectral_rate": 0.0,
        "money_per_hand": 1,
        "money_per_discard": 0,
    },
    "Green": {
        "back": "b_green",
        "no_interest": True,
        "ante_scaling": 1.0,
        "spectral_rate": 0.0,
        "money_per_hand": 2,
        "money_per_discard": 1,
    },
    "Plasma": {
        "back": "b_plasma",
        "no_interest": False,
        "ante_scaling": 2.0,
        "spectral_rate": 0.0,
        "money_per_hand": 1,
        "money_per_discard": 0,
    },
    "Ghost": {
        "back": "b_ghost",
        "no_interest": False,
        "ante_scaling": 1.0,
        "spectral_rate": 2.0,
        "money_per_hand": 1,
        "money_per_discard": 0,
    },
}


def load_fixture_snapshot(name: str) -> dict[str, Any]:
    path = FIXTURES / f"{name}.json"
    return copy.deepcopy(json.loads(path.read_text(encoding="utf-8"))["snapshot"])


def controlled_snapshot() -> dict[str, Any]:
    """Deterministic canonical snapshot with valid schema and controlled poker hands."""
    snap = load_fixture_snapshot("selecting_hand")
    snap.update(
        {
            "schema_version": "1.0.0",
            "phase": "shop",
            "ante": 2,
            "round": 2,
            "stake": 1,
            "won": False,
            "dollars": 25,
            "interest_cap": 25,
            "reroll_cost": 5,
            "hands_left": 4,
            "discards_left": 0,
            "chips": 0.0,
            "blind_chips": 0.0,
            "blind": None,
            "hand": [],
            "jokers": [],
            "joker_limit": 5,
            "consumables": [],
            "consumable_limit": 2,
            "shop_items": [],
            "shop_vouchers": [],
            "shop_boosters": [],
            "pack_cards": [],
            "deck_remaining": 40,
            "deck_total": 52,
            "poker_hands": [
                {"name": name, "level": 1, "chips": 1000.0, "mult": 10.0, "played": 0}
                for name in POKER_HAND_NAMES
            ],
            "deck_summary": {
                "suit_counts": [13, 13, 13, 13],
                "remaining_suit_counts": [10, 10, 10, 10],
                "face_cards": 12,
                "aces": 4,
                "enhanced_cards": 0,
                "steel_cards": 0,
                "glass_cards": 0,
                "gold_cards": 0,
                "edition_cards": 0,
                "seal_cards": 0,
                "full_deck_rank_counts": [4] * 13,
                "remaining_rank_counts": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4],
                "full_enhancement_counts": [0] * 8,
                "full_seal_counts": [0] * 4,
                "full_edition_counts": [0] * 4,
                "remaining_enhancement_counts": [0] * 8,
                "remaining_seal_counts": [0] * 4,
                "remaining_edition_counts": [0] * 4,
            },
            "upcoming_boss_key": None,
            "blind_tags": [None, None],
            "used_vouchers": [],
            "free_rerolls": 0,
            "held_tags": [],
            "blind_on_deck": "Small",
            "pack_choices_left": 0,
            "last_tarot_planet": None,
            "round_played_hands": [False] * 12,
            "most_played_hand": "High Card",
            "round_idol_suit": None,
            "round_idol_rank": None,
            "round_mail_rank": None,
            "round_ancient_suit": None,
            "round_castle_suit": None,
            "skips": 0,
            "hands_played": 0,
            "unused_discards": 0,
            "hand_size": 8,
            "bankrupt_at": 0,
            "shop_free": False,
            "back": "b_red",
            "no_blind_reward_small": False,
            "stake_scaling": 0.0,
            "enable_eternals_in_shop": False,
            "enable_perishables_in_shop": False,
            "enable_rentals_in_shop": False,
            "no_interest": False,
            "interest_amount": 1,
            "rental_rate": 3,
            "ante_scaling": 1.0,
            "money_per_hand": 1,
            "money_per_discard": 0,
            "spectral_rate": 0.0,
        }
    )
    return snap


def shop_item_template() -> dict[str, Any]:
    return {
        "index": 0,
        "key": "j_joker",
        "name": "Joker",
        "set": "Joker",
        "cost": 5,
        "edition": None,
        "chips_val": 0.0,
        "mult_val": 4.0,
        "x_mult_val": 1.0,
        "is_scaling": False,
        "scaling_counter": 0.0,
        "eternal": False,
        "perishable": False,
        "rental": False,
        "perish_tally": 0.0,
    }


def make_joker(
    *,
    key: str = "j_joker",
    mult_val: float = 4.0,
    chips_val: float = 0.0,
    x_mult_val: float = 1.0,
    perishable: bool = False,
    perish_tally: float = 0.0,
    eternal: bool = False,
) -> dict[str, Any]:
    return {
        "index": 0,
        "sort_id": 1,
        "key": key,
        "name": key,
        "edition": None,
        "sell_cost": 2,
        "eternal": eternal,
        "perishable": perishable,
        "rental": False,
        "debuffed": False,
        "chips_val": chips_val,
        "mult_val": mult_val,
        "x_mult_val": x_mult_val,
        "is_scaling": False,
        "scaling_counter": 0.0,
        "perish_tally": perish_tally,
    }


def estimate_boss_impact(snap: dict[str, Any]) -> dict[str, float]:
    return json.loads(estimate_boss_impact_json(json.dumps(snap)))


def native_encode(
    snap: dict[str, Any],
    *,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    physics: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    rs_global, rs_group, rs_cat, rs_pad, rs_trunc = encode_entity_tokens_json(
        json.dumps(snap),
        json.dumps(combat) if combat is not None else None,
        json.dumps(boss_impact) if boss_impact is not None else None,
        OBS_VERSION_V8,
        json.dumps(physics) if physics is not None else None,
    )
    return {
        "global": np.asarray(rs_global, dtype=np.float32),
        "group": np.asarray(rs_group, dtype=np.float32),
        "cat": np.asarray(rs_cat, dtype=np.int64).reshape(ENTITY_SLOTS, NUM_CAT_FIELDS),
        "pad": np.asarray(rs_pad, dtype=bool),
        "trunc": np.asarray(rs_trunc, dtype=np.int64),
    }


def python_encode(
    snap: dict[str, Any],
    *,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    physics: dict[str, Any] | None = None,
    mask: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obs_vec, _ = encode_hybrid_obs_and_mask(snap, mask or {}, combat)
    obs_arr = np.asarray(obs_vec, dtype=np.float32)
    payload = encode_entity_tokens(
        snap,
        global_feats=obs_arr[:GLOBAL_DIM],
        solver_feats=obs_arr[SOLVER_START : SOLVER_START + 4],
        combat=combat,
        boss_impact=boss_impact,
        obs_version=OBS_VERSION_V8,
        physics=physics,
    )
    payload["group_flat"] = np.concatenate(
        [np.asarray(payload["groups"][name], dtype=np.float32).reshape(-1) for name in TOKEN_GROUPS]
    )
    payload["global_arr"] = np.asarray(payload["global"], dtype=np.float32)
    payload["cat_arr"] = np.asarray(payload["cat_ids"], dtype=np.int64).reshape(
        ENTITY_SLOTS, NUM_CAT_FIELDS
    )
    return payload


def encode_pair(snap: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
    boss = estimate_boss_impact(snap)
    py = python_encode(snap, boss_impact=boss)
    rs = native_encode(snap, boss_impact=boss)
    diff = float(
        max(
            float(np.max(np.abs(py["global_arr"] - rs["global"]))),
            float(np.max(np.abs(py["group_flat"] - rs["group"]))),
        )
    )
    return py, rs, diff


def group_slice(flat: np.ndarray, group: str, slot: int = 0) -> np.ndarray:
    gi = TOKEN_GROUPS.index(group)
    off = GROUP_FLAT_OFFSETS_V8[gi] + slot * GROUP_DIMS_V8[group]
    return flat[off : off + GROUP_DIMS_V8[group]]


def group_slot_off(group: str, slot: int = 0) -> int:
    gi = TOKEN_GROUPS.index(group)
    return GROUP_FLAT_OFFSETS_V8[gi] + slot * GROUP_DIMS_V8[group]


def check_item_1() -> tuple[bool, str]:
    baseline = load_fixture_snapshot("shop")
    _template = baseline["shop_items"][0]
    # White/Gold no_interest=False progress cases.
    cases = [
        (25, 25, 1.0),
        (25, 50, 0.5),
        (50, 50, 1.0),
        (100, 100, 1.0),
    ]
    observed: list[str] = []
    for dollars, cap, expected in cases:
        snap = copy.deepcopy(baseline)
        snap.update(
            {
                "dollars": dollars,
                "interest_cap": cap,
                "no_interest": False,
                "interest_amount": 1,
                "rental_rate": 3,
            }
        )
        item = shop_item_template()
        item["cost"] = 5
        snap["shop_items"] = [item]
        py, rs, diff = encode_pair(snap)
        py_prog = float(py["global_arr"][188])
        rs_prog = float(rs["global"][188])
        observed.append(f"${dollars}/cap${cap}: py={py_prog:.6f} rs={rs_prog:.6f} diff={diff:.2e}")
        if abs(py_prog - expected) > 1e-6 or abs(rs_prog - expected) > 1e-6:
            raise AssertionError(
                f"interest_progress mismatch ${dollars}/${cap}: expected {expected}, "
                f"py={py_prog}, rs={rs_prog}"
            )
        if abs(py_prog - 0.2) < 1e-7 or abs(rs_prog - 0.2) < 1e-7:
            raise AssertionError("stale 0.2 interest_progress detected")

    # Green Deck no_interest=True.
    green = copy.deepcopy(baseline)
    green.update({"dollars": 25, "interest_cap": 25, "no_interest": True})
    item = shop_item_template()
    item["cost"] = 5
    green["shop_items"] = [item]
    py_g, rs_g, diff_g = encode_pair(green)
    py_held = float(_interest_held(green))
    py_loss_green = float(_interest_loss_if_bought(green, 5, False))
    py_prog_g = float(py_g["global_arr"][188])
    rs_prog_g = float(rs_g["global"][188])
    py_loss_feat_g = float(py_g["groups"]["shop"][0][15])
    rs_loss_feat_g = float(group_slice(rs_g["group"], "shop")[15])
    if not (
        py_held == 0.0
        and py_loss_green == 0.0
        and py_prog_g == 0.0
        and rs_prog_g == 0.0
        and py_loss_feat_g == 0.0
        and rs_loss_feat_g == 0.0
    ):
        raise AssertionError(
            f"Green no_interest failed: held={py_held} loss={py_loss_green} "
            f"py_prog={py_prog_g} rs_prog={rs_prog_g} "
            f"py_loss_feat={py_loss_feat_g} rs_loss_feat={rs_loss_feat_g}"
        )

    # cap=0 and cap=-5 boundary.
    cap_obs: list[str] = []
    for cap in (0, -5):
        snap = copy.deepcopy(baseline)
        snap.update(
            {
                "dollars": 25,
                "interest_cap": cap,
                "no_interest": False,
                "interest_amount": 1,
            }
        )
        item = shop_item_template()
        item["cost"] = 5
        snap["shop_items"] = [item]
        py, rs, diff = encode_pair(snap)
        py_prog = float(py["global_arr"][188])
        rs_prog = float(rs["global"][188])
        py_loss = float(_interest_loss_if_bought(snap, 5, False))
        rs_loss = float(group_slice(rs["group"], "shop")[15])
        py_held = float(_interest_held(snap))
        if any(abs(v) > 1e-9 for v in (py_prog, rs_prog, py_loss, rs_loss, py_held)):
            raise AssertionError(
                f"cap={cap} boundary failed: py_prog={py_prog} rs_prog={rs_prog} "
                f"py_loss={py_loss} rs_loss={rs_loss} py_held={py_held}"
            )
        cap_obs.append(
            f"cap={cap}: prog(py/rs)={py_prog:.1f}/{rs_prog:.1f} "
            f"held={py_held:.1f} loss(py/rs)={py_loss:.1f}/{rs_loss:.1f}"
        )

    metric = (
        f"White/Gold progress: {'; '.join(observed)}; "
        f"Green: held/loss/prog(py/rs)={py_held:.1f}/{py_loss_green:.1f}/{py_prog_g:.1f}/{rs_prog_g:.1f}, "  # noqa: E501
        f"Rust loss feat={rs_loss_feat_g:.1f}; cap boundary: {'; '.join(cap_obs)}"
    )
    return True, metric


def check_item_2() -> tuple[bool, str]:
    snap = copy.deepcopy(load_fixture_snapshot("shop"))
    snap.update(
        {
            "dollars": 27,
            "interest_cap": 25,
            "interest_amount": 1,
            "rental_rate": 3,
            "no_interest": False,
            "stake": 8,
        }
    )
    non_rental = shop_item_template()
    non_rental.update({"index": 0, "cost": 1, "rental": False})
    rental = shop_item_template()
    rental.update({"index": 1, "cost": 1, "rental": True})
    snap["shop_items"] = [non_rental, rental]

    py_non = float(_interest_loss_if_bought(snap, 1, False))
    py_rent = float(_interest_loss_if_bought(snap, 1, True))
    py, rs, diff = encode_pair(snap)
    py_non_feat = float(py["groups"]["shop"][0][15])
    rs_non_feat = float(group_slice(rs["group"], "shop", 0)[15])
    py_rent_feat = float(py["groups"]["shop"][1][15])
    rs_rent_feat = float(group_slice(rs["group"], "shop", 1)[15])
    if abs(py_non) > 1e-9 or abs(py_rent) <= 1e-9:
        raise AssertionError(f"$27 blade test failed: non_rental={py_non} rental={py_rent}")
    if abs(py_non - rs_non_feat) > 1e-6 or abs(py_rent - rs_rent_feat) > 1e-6:
        raise AssertionError(
            f"Rust/Python rental mismatch: py={py_non}/{py_rent} rs={rs_non_feat}/{rs_rent_feat}"
        )
    if abs(py_non_feat - rs_non_feat) > 1e-6 or abs(py_rent_feat - rs_rent_feat) > 1e-6:
        raise AssertionError(
            f"encoder shop interest mismatch: py={py_non_feat}/{py_rent_feat} "
            f"rs={rs_non_feat}/{rs_rent_feat}"
        )
    metric = (
        f"$27,cost=$1,cap=$25,rental_rate=$3: rental=False py/rs={py_non:.6f}/{rs_non_feat:.6f}; "
        f"rental=True py/rs={py_rent:.6f}/{rs_rent_feat:.6f}; "
        f"feature diff py_non/rent={abs(py_non_feat - rs_non_feat):.2e}/{abs(py_rent_feat - rs_rent_feat):.2e}"  # noqa: E501
    )
    return True, metric


def _fresh_rollout_buffers() -> dict[str, np.ndarray]:
    return {
        "obs": np.empty((1, 769), dtype=np.float32),
        "masks": np.empty((1, 36), dtype=np.uint8),
        "rewards": np.empty((1,), dtype=np.float32),
        "dones": np.empty((1,), dtype=np.uint8),
        "global": np.empty((1, GLOBAL_TOKEN_DIM_V8), dtype=np.float32),
        "group": np.empty((1, GROUP_FLAT_DIM_V8), dtype=np.float32),
        "cat": np.empty((1, CAT_STRIDE), dtype=np.int64),
        "pad": np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8),
    }


def _native_physics_from_buffer(group_flat: np.ndarray) -> dict[str, list[float]]:
    """Recover the v8 physics hint carried in native token rows for exact parity."""
    joker_drop_score = [float(group_slice(group_flat, "jokers", s)[11]) for s in range(10)]
    joker_drop_chips = [float(group_slice(group_flat, "jokers", s)[12]) for s in range(10)]
    joker_drop_mult = [float(group_slice(group_flat, "jokers", s)[13]) for s in range(10)]
    shop_score = [float(group_slice(group_flat, "shop", s)[12]) for s in range(8)]
    shop_chips = [float(group_slice(group_flat, "shop", s)[13]) for s in range(8)]
    shop_mult = [float(group_slice(group_flat, "shop", s)[14]) for s in range(8)]
    pack_score = [float(group_slice(group_flat, "pack", s)[11]) for s in range(5)]
    pack_chips = [float(group_slice(group_flat, "pack", s)[12]) for s in range(5)]
    pack_mult = [float(group_slice(group_flat, "pack", s)[13]) for s in range(5)]
    return {
        "joker_drop_delta_score": joker_drop_score,
        "joker_drop_delta_chips": joker_drop_chips,
        "joker_drop_delta_mult": joker_drop_mult,
        "shop_delta_score": shop_score,
        "shop_delta_chips": shop_chips,
        "shop_delta_mult": shop_mult,
        "pack_delta_score": pack_score,
        "pack_delta_chips": pack_chips,
        "pack_delta_mult": pack_mult,
    }


def check_item_3() -> tuple[bool, str]:
    # Actual native rollout lockstepped with the stdio engine to guarantee the
    # exact snapshot corresponding to native token buffers.
    sidecar = BalatroHybridEnv(seed_prefix="BATCH_A_PACK_W0_", reward_mode="v2", max_steps=1500)
    native = NativeHybridVecEnv(
        n_envs=1,
        n_threads=1,
        stake=1,
        seed_prefix="BATCH_A_PACK_",
        max_steps=1500,
        reward_mode="v2",
        num_macro_actions=36,
        obs_version=OBS_VERSION_V8,
    )
    bufs = _fresh_rollout_buffers()
    rng = np.random.default_rng(1000)
    found_snap: dict[str, Any] | None = None
    found_step = -1
    found_playing: list[dict[str, Any]] = []
    found_native_pack = np.zeros((GROUP_MAX_SLOTS["pack"], GROUP_DIMS_V8["pack"]), dtype=np.float32)
    try:
        sidecar.reset()
        native.reset_all_tokens_into(
            bufs["obs"],
            bufs["masks"],
            bufs["global"],
            bufs["group"],
            bufs["cat"].reshape(1, -1),
            bufs["pad"],
        )
        for step_i in range(300):
            snap = sidecar._state["snapshot"]
            pack_cards = snap.get("pack_cards") or []
            playing = [
                c
                for c in pack_cards
                if c.get("is_playing_card")
                and c.get("rank")
                and c.get("base_chips", 0.0) > 0
                and c.get("suit") in ("Hearts", "Diamonds", "Clubs", "Spades")
            ]
            if playing:
                found_snap = copy.deepcopy(snap)
                found_step = step_i
                found_playing = playing
                pack_gi = TOKEN_GROUPS.index("pack")
                pack_off = GROUP_FLAT_OFFSETS_V8[pack_gi]
                found_native_pack = (
                    bufs["group"][0][
                        pack_off : pack_off + GROUP_MAX_SLOTS["pack"] * GROUP_DIMS_V8["pack"]
                    ]
                    .reshape(GROUP_MAX_SLOTS["pack"], GROUP_DIMS_V8["pack"])
                    .copy()
                )
                break
            legal = np.flatnonzero(np.asarray(sidecar._action_mask, dtype=bool))
            if len(legal) == 0:
                raise AssertionError("no legal action during pack search")
            action = int(legal[rng.integers(0, len(legal))])
            _obs, _rew, terminated, truncated, _info = sidecar.step(action)
            native.step_batch_zero_copy_tokens(
                np.asarray([action], dtype=np.int64),
                bufs["obs"],
                bufs["masks"],
                bufs["rewards"],
                bufs["dones"],
                bufs["global"],
                bufs["group"],
                bufs["cat"].reshape(1, -1),
                bufs["pad"],
                full_infos=False,
            )
            if terminated or truncated:
                sidecar.reset()
    finally:
        sidecar.close()

    if found_snap is None:
        raise AssertionError("could not reach an actual Standard Pack playing-card state")

    # Native buffer already encoded the actual pack state on-device.
    pack_rows = []
    for slot in range(GROUP_MAX_SLOTS["pack"]):
        row = found_native_pack[slot]
        cats = bufs["cat"][0].reshape(ENTITY_SLOTS, NUM_CAT_FIELDS)
        pack_cat_off = (
            sum(GROUP_MAX_SLOTS[g] for g in TOKEN_GROUPS[: TOKEN_GROUPS.index("pack")]) + slot
        )
        cats_row = cats[pack_cat_off]
        if np.any(row != 0.0):
            is_play = 1.0 if int(cats_row[1]) == SUBTYPE_PLAYING_CARD else 0.0
            rank = float(row[0])
            suit_onehot = row[1:5]
            base_chips = float(row[5])
            pack_rows.append(
                {
                    "slot": slot,
                    "is_playing_card": is_play,
                    "rank": rank,
                    "base_chips": base_chips,
                    "suit_valid": bool(np.sum(suit_onehot) == 1.0),
                    "subtype": int(cats_row[1]),
                }
            )
    qualifying = [
        r
        for r in pack_rows
        if r["is_playing_card"] == 1.0
        and r["rank"] > 0.0
        and r["base_chips"] > 0.0
        and r["suit_valid"]
    ]
    if not qualifying:
        raise AssertionError(f"no qualifying playing-card pack token: {pack_rows}")

    # Same snapshot encoded through Rust JSON and Python token_encoder.
    boss = estimate_boss_impact(found_snap)
    py = python_encode(found_snap, boss_impact=boss)
    rs = native_encode(found_snap, boss_impact=boss)
    py_pack = np.asarray(py["groups"]["pack"], dtype=np.float32)
    _rs_pack = group_slice(rs["group"], "pack", 0)
    # group_slice only gets one row; take full pack block.
    pack_gi = TOKEN_GROUPS.index("pack")
    pack_off = GROUP_FLAT_OFFSETS_V8[pack_gi]
    pack_len = GROUP_MAX_SLOTS["pack"] * GROUP_DIMS_V8["pack"]
    rs_pack_all = rs["group"][pack_off : pack_off + pack_len].reshape(
        GROUP_MAX_SLOTS["pack"], GROUP_DIMS_V8["pack"]
    )
    max_diff = float(np.max(np.abs(py_pack - rs_pack_all)))
    if max_diff >= 1e-6:
        raise AssertionError(f"pack token Rust/Python max diff {max_diff}")
    playing_desc = ", ".join(
        f"slot{r['slot']}:is_play={r['is_playing_card']:.0f},rank={r['rank']:.3f},"
        f"chips={r['base_chips']:.3f},suit_ok={r['suit_valid']},subtype={r['subtype']}"
        for r in qualifying
    )
    metric = (
        f"actual_engine_step={found_step}, pack_choices_left={found_snap.get('pack_choices_left')}, "  # noqa: E501
        f"playing_cards={len(found_playing)}, native_tokens=[{playing_desc}], "
        f"Rust/Python pack max_abs_diff={max_diff:.2e}, dims(pack={GROUP_DIMS_V8['pack']})"
    )
    return True, metric


def run_solver_probe_helper() -> dict[str, float]:
    """Compile and run a temporary Rust helper that calls real compute_physics_hint."""
    solver_dir = REPO / "crates" / "balatro-solver"
    core_dir = REPO / "crates" / "balatro-core"
    jackdaw_core_dir = JACKDAW_VENDOR / "crates" / "jackdaw-core"
    jackdaw_data_dir = JACKDAW_VENDOR / "crates" / "jackdaw-data"
    cargo_toml = textwrap.dedent(
        f"""
        [package]
        name = "batch_a_probe_helper"
        version = "0.1.0"
        edition = "2024"

        [workspace]

        [dependencies]
        balatro-solver = {{ path = "{solver_dir}" }}
        balatro-core = {{ path = "{core_dir}" }}
        jackdaw-core = {{ path = "{jackdaw_core_dir}" }}
        jackdaw-data = {{ path = "{jackdaw_data_dir}" }}
        """
    )
    main_rs = textwrap.dedent(
        r"""
        use balatro_solver::compute_physics_hint;
        use jackdaw_core::action::Action;
        use jackdaw_core::area::AreaId;
        use jackdaw_core::card::{Card, CostContext, Edition, EditionKind};
        use jackdaw_core::game::Game;
        use jackdaw_core::run::RunSpec;
        use jackdaw_data::centers;

        fn new_game(seed: &str) -> Game {
            let mut g = Game::new_run(&RunSpec {
                back: centers::B_RED,
                stake: 1,
                seed: seed.to_string(),
                challenge: None,
            })
            .expect("new_run");
            g.step(&Action::SelectBlind).expect("select blind");
            g
        }

        fn add_held(g: &mut Game, center: jackdaw_data::CenterId, eternal: bool) {
            let ctx = CostContext::default();
            let mut card = Card::new(g.gs.next_sort_id(), center, None, 0.0, &ctx);
            card.ability.eternal = eternal;
            g.gs.areas.emplace(AreaId::Jokers, card, false, false);
        }

        fn add_shop(g: &mut Game, center: jackdaw_data::CenterId, negative: bool) {
            let ctx = CostContext::default();
            let mut card = Card::new(g.gs.next_sort_id(), center, None, 0.0, &ctx);
            if negative {
                card.edition = Some(Edition::new(EditionKind::Negative));
            }
            g.gs.areas.emplace(AreaId::ShopJokers, card, false, false);
        }

        fn main() {
            // Case A: Eternal drop delta == 0.0
            let mut game_a = new_game("BATCH_A_SOLVER_A");
            add_held(&mut game_a, centers::J_JOKER, true);
            let ha = compute_physics_hint(&game_a);
            println!("caseA_drop={:.12}", ha.joker_drop_delta_score[0]);

            // Case B: 5/5 non-Eternal full vs 4/5 non-full add vs mixed replaceable selection.
            let mut full = new_game("BATCH_A_SOLVER_B");
            for _ in 0..5 { add_held(&mut full, centers::J_JOKER, false); }
            full.gs.joker_slots = 5.0;
            add_shop(&mut full, centers::J_JOKER, false);
            let h_full = compute_physics_hint(&full);
            println!("caseB_full_replace={:.12}", h_full.shop_delta_score[0]);

            let mut nonfull = new_game("BATCH_A_SOLVER_B_NONFULL");
            for _ in 0..4 { add_held(&mut nonfull, centers::J_JOKER, false); }
            nonfull.gs.joker_slots = 5.0;
            add_shop(&mut nonfull, centers::J_JOKER, false);
            let h_nonfull = compute_physics_hint(&nonfull);
            println!("caseB_nonfull_add={:.12}", h_nonfull.shop_delta_score[0]);

            let mut mixed = new_game("BATCH_A_SOLVER_B_MIXED");
            for _ in 0..4 { add_held(&mut mixed, centers::J_JOKER, false); }
            add_held(&mut mixed, centers::J_CREDIT_CARD, false);
            mixed.gs.joker_slots = 5.0;
            add_shop(&mut mixed, centers::J_JOKER, false);
            let h_mixed = compute_physics_hint(&mixed);
            println!("caseB_mixed_replace={:.12}", h_mixed.shop_delta_score[0]);

            // Case C: 5/5 all Eternal + non-Negative offer -> 0.0
            let mut eternal_only = new_game("BATCH_A_SOLVER_C");
            for _ in 0..5 { add_held(&mut eternal_only, centers::J_JOKER, true); }
            eternal_only.gs.joker_slots = 5.0;
            add_shop(&mut eternal_only, centers::J_JOKER, false);
            let h_c = compute_physics_hint(&eternal_only);
            println!("caseC_all_eternal_nonneg={:.12}", h_c.shop_delta_score[0]);

            // Case D: 5/5 all Eternal + Negative offer -> allowed non-zero finite delta.
            let mut negative_offer = new_game("BATCH_A_SOLVER_D");
            for _ in 0..5 { add_held(&mut negative_offer, centers::J_JOKER, true); }
            negative_offer.gs.joker_slots = 5.0;
            add_shop(&mut negative_offer, centers::J_JOKER, true);
            let h_d = compute_physics_hint(&negative_offer);
            println!("caseD_all_eternal_negative={:.12}", h_d.shop_delta_score[0]);
            println!("caseD_finite={}", h_d.shop_delta_score[0].is_finite() as u8);
        }
        """
    )
    env = os.environ.copy()
    env["CARGO_NET_OFFLINE"] = "true"
    with tempfile.TemporaryDirectory(prefix="batch_a_probe_") as td:
        tmp = Path(td)
        (tmp / "src").mkdir()
        (tmp / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
        (tmp / "src" / "main.rs").write_text(main_rs, encoding="utf-8")
        env["CARGO_TARGET_DIR"] = str(tmp / "target")
        proc = subprocess.run(
            ["cargo", "run", "--quiet", "--manifest-path", str(tmp / "Cargo.toml")],
            cwd=str(tmp),
            env=env,
            text=True,
            capture_output=True,
            timeout=240,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rust solver helper failed ({proc.returncode}):\n{proc.stderr[-4000:]}"
            )
        out: dict[str, float] = {}
        for line in proc.stdout.splitlines():
            m = re.match(r"^([A-Za-z0-9_]+)=([-+0-9.eE]+)$", line.strip())
            if m:
                out[m.group(1)] = float(m.group(2))
        required = {
            "caseA_drop",
            "caseB_full_replace",
            "caseB_nonfull_add",
            "caseB_mixed_replace",
            "caseC_all_eternal_nonneg",
            "caseD_all_eternal_negative",
            "caseD_finite",
        }
        missing = required - set(out)
        if missing:
            raise RuntimeError(f"missing helper outputs {missing}; stdout={proc.stdout!r}")
        return out


def check_item_4() -> tuple[bool, str]:
    vals = run_solver_probe_helper()
    a = vals["caseA_drop"]
    full = vals["caseB_full_replace"]
    nonfull = vals["caseB_nonfull_add"]
    mixed = vals["caseB_mixed_replace"]
    c = vals["caseC_all_eternal_nonneg"]
    d = vals["caseD_all_eternal_negative"]
    finite = vals["caseD_finite"] == 1.0
    if not math.isfinite(a) or abs(a) > 1e-9:
        raise AssertionError(f"Eternal drop delta not 0: {a}")
    if not math.isfinite(full) or abs(full) > 1e-6:
        raise AssertionError(f"full-slot replace delta expected 0 for identical offer: {full}")
    if not math.isfinite(nonfull) or not (nonfull > 1e-6):
        raise AssertionError(f"non-full add reference delta should be >0: {nonfull}")
    if full >= nonfull:
        raise AssertionError(
            f"full-slot delta {full} must be smaller than virtual 6-slot add {nonfull}"
        )
    if not math.isfinite(mixed) or not (mixed > 1e-6):
        raise AssertionError(f"mixed full-slot best replacement delta should be >0: {mixed}")
    if not (mixed > full + 1e-6):
        raise AssertionError(
            f"mixed best replacement {mixed} should exceed no-loss identical replacement {full}"
        )
    if abs(mixed - nonfull) > max(0.01, 0.25 * abs(nonfull)):
        raise AssertionError(
            f"mixed best-replacement {mixed} should be near replacing non-scoring card ({nonfull})"
        )
    if abs(c) > 1e-9:
        raise AssertionError(f"all-Eternal full-slot non-Negative must be 0: {c}")
    if not finite or not math.isfinite(d) or abs(d) < 1e-9:
        raise AssertionError(f"all-Eternal full-slot Negative offer invalid: {d} finite={finite}")
    metric = (
        f"A drop={a:.6f}; B full_replace={full:.6f}, nonfull_add={nonfull:.6f}, "
        f"mixed_best_replace={mixed:.6f}; C all_eternal_nonneg={c:.6f}; "
        f"D all_eternal_negative={d:.6f} (finite={finite})"
    )
    return True, metric


def check_item_5() -> tuple[bool, str]:
    def score_for(perishable: bool, tally: float) -> tuple[float, float]:
        snap = controlled_snapshot()
        snap.update(
            {
                "phase": "shop",
                "ante": 2,
                "stake": 1,
                "hands_left": 4,
                "blind": None,
                "blind_chips": 0.0,
                "upcoming_boss_key": "bl_ox",
                "blind_on_deck": "Small",
                "jokers": [
                    make_joker(
                        key="j_joker",
                        mult_val=10.0,
                        perishable=perishable,
                        perish_tally=tally,
                    )
                ],
            }
        )
        impact = estimate_boss_impact(snap)
        ratio = float(impact["boss_expected_hands_ratio"])
        chips_target = _blind_amount(_stake_scaling_level(1), 2) * 2.0
        available_hands = 4.0
        under_boss = chips_target / (ratio * available_hands)
        return under_boss, ratio

    score_tally2, ratio2 = score_for(True, 2.0)
    score_tally3, ratio3 = score_for(True, 3.0)
    score_nonperish, ratio_np = score_for(False, 0.0)
    if not (score_tally2 < score_tally3):
        raise AssertionError(f"tally2={score_tally2} not < tally3={score_tally3}")
    if abs(score_tally3 - score_nonperish) > 1e-6 * max(1.0, abs(score_nonperish)):
        raise AssertionError(f"tally3={score_tally3} != non-perishable={score_nonperish}")
    metric = (
        f"Small(rounds=2): score(tally=2)={score_tally2:.4f} (hands_ratio={ratio2:.8f}) < "
        f"score(tally=3)={score_tally3:.4f} (ratio={ratio3:.8f}); "
        f"score(non_perishable)={score_nonperish:.4f} (ratio={ratio_np:.8f}); "
        f"delta(tally3-nonperish)={abs(score_tally3 - score_nonperish):.3e}"
    )
    return True, metric


def _jackdaw_deck_configs() -> dict[str, dict[str, Any]]:
    """Read actual jackdaw deck configuration in an isolated subprocess.

    Loading jackdaw's PyO3 extension in the same process as balatro-fsd's
    `_native` extension can interpose allocator symbols on macOS, so keep the
    two native extension modules process-isolated.
    """
    probe = textwrap.dedent(
        """
        import json
        from jackdaw.core.game import Game
        out = {}
        for label, back in (("Red", "b_red"), ("Green", "b_green"),
                            ("Plasma", "b_plasma"), ("Ghost", "b_ghost")):
            d = Game.new(back, 8, "BATCH_A_DECK_CONFIG").to_dict()
            out[label] = {
                "back": d["run"]["back"],
                "stake": d["run"]["stake"],
                "ante_scaling": float(d["starting_params"]["ante_scaling"]),
                "no_interest": bool(d["modifiers"].get("no_interest", False)),
                "money_per_hand": int(d["modifiers"].get("money_per_hand", 1)),
                "money_per_discard": int(d["modifiers"].get("money_per_discard", 0)),
                "spectral_rate": float(d["game"].get("spectral_rate", 0.0)),
            }
        print(json.dumps(out))
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO),
            text=True,
            capture_output=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return {}
        return json.loads(proc.stdout)
    except Exception:
        return {}


def check_item_6() -> tuple[bool, str]:
    # Confirm actual jackdaw engine deck parameters (read-only import).
    engine_cfg = _jackdaw_deck_configs()
    if "Plasma" not in engine_cfg:
        raise AssertionError("could not read actual jackdaw Plasma deck configuration")
    plasma_cfg = engine_cfg["Plasma"]
    red_cfg = engine_cfg["Red"]
    if abs(float(plasma_cfg["ante_scaling"]) - 2.0) > 1e-9:
        raise AssertionError(f"actual Plasma deck ante_scaling != 2.0: {plasma_cfg}")

    def target_snapshot(back: str, ante_scaling: float) -> dict[str, Any]:
        snap = controlled_snapshot()
        snap.update(
            {
                "phase": "shop",
                "ante": 2,
                "stake": 8,
                "dollars": 25,
                "blind": None,
                "upcoming_boss_key": "bl_wall",
                "blind_on_deck": "Small",
                "back": back,
                "ante_scaling": ante_scaling,
                "jokers": [],
            }
        )
        return snap

    red_snap = target_snapshot("b_red", float(red_cfg["ante_scaling"]))
    plasma_snap = target_snapshot("b_plasma", float(plasma_cfg["ante_scaling"]))
    if abs(float(plasma_snap["ante_scaling"]) - 2.0) > 1e-12:
        raise AssertionError("Plasma snapshot ante_scaling != 2.0")

    red_target_py = float(_boss_target_chips(red_snap, 2, "bl_wall", None))
    plasma_target_py = float(_boss_target_chips(plasma_snap, 2, "bl_wall", None))
    ratio_py = plasma_target_py / red_target_py

    # Rust token boss feature 69 = log1p(curr_boss_target)/16.
    rs_red_tok = native_encode(red_snap, boss_impact=estimate_boss_impact(red_snap))
    rs_pl_tok = native_encode(plasma_snap, boss_impact=estimate_boss_impact(plasma_snap))
    boss_off = group_slot_off("boss")
    red_feat69 = float(rs_red_tok["group"][boss_off + 69])
    pl_feat69 = float(rs_pl_tok["group"][boss_off + 69])
    red_target_rs = math.expm1(red_feat69 * 16.0)
    plasma_target_rs = math.expm1(pl_feat69 * 16.0)
    ratio_rs = plasma_target_rs / red_target_rs
    if abs(ratio_py - 2.0) > 1e-6 or abs(ratio_rs - 2.0) > 1e-6:
        raise AssertionError(
            f"Plasma boss target ratio failed: py={ratio_py} rs={ratio_rs} "
            f"targets red/plasma py={red_target_py}/{plasma_target_py} "
            f"rs={red_target_rs}/{plasma_target_rs}"
        )

    # Asymmetric high-chips / low-mult hand: infer boss expected one-hand score
    # from active neutral boss (bl_fish) expected-hands ratio.
    def plasma_impact(back: str, ante_scaling: float) -> tuple[float, float]:
        snap = controlled_snapshot()
        snap.update(
            {
                "phase": "selecting_hand",
                "ante": 2,
                "stake": 1,
                "hands_left": 4,
                "dollars": 25,
                "back": back,
                "ante_scaling": ante_scaling,
                "jokers": [],
                "upcoming_boss_key": "bl_fish",
                "blind_on_deck": "Boss",
                "blind": {
                    "key": "bl_fish",
                    "name": "The Fish",
                    "slot": "Boss",
                    "chips_required": 1000.0,
                    "is_boss": True,
                    "disabled": False,
                },
                "blind_chips": 1000.0,
                "poker_hands": [
                    {"name": name, "level": 1, "chips": 1000.0, "mult": 2.0, "played": 0}
                    for name in POKER_HAND_NAMES
                ],
                "deck_total": 52,
                "deck_remaining": 40,
            }
        )
        ds = copy.deepcopy(snap["deck_summary"])
        ds.update(
            {
                "suit_counts": [13, 13, 13, 13],
                "remaining_suit_counts": [10, 10, 10, 10],
                "face_cards": 12,
                "aces": 4,
                "full_deck_rank_counts": [4] * 13,
                "remaining_rank_counts": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4],
            }
        )
        snap["deck_summary"] = ds
        impact = estimate_boss_impact(snap)
        ratio = float(impact["boss_expected_hands_ratio"])
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise AssertionError(f"invalid boss expected-hands ratio: {impact}")
        inferred_score = 1000.0 / (ratio * 4.0)
        return inferred_score, ratio

    red_score, red_ratio = plasma_impact("b_red", 1.0)
    plasma_score, plasma_ratio = plasma_impact("b_plasma", 2.0)
    if not (plasma_score > red_score * 10.0):
        raise AssertionError(
            f"Plasma balanced hand score should exceed Red substantially: "
            f"red={red_score} plasma={plasma_score}"
        )
    if not (plasma_ratio < red_ratio):
        raise AssertionError(
            f"Plasma boss expected-hands ratio should be lower: red={red_ratio} plasma={plasma_ratio}"  # noqa: E501
        )
    metric = (
        f"engine Plasma ante_scaling={plasma_cfg['ante_scaling']} vs Red={red_cfg['ante_scaling']}; "  # noqa: E501
        f"boss_target Plasma/Red py={plasma_target_py:.1f}/{red_target_py:.1f} ratio={ratio_py:.6f} "  # noqa: E501
        f"(Rust log-feature ratio={ratio_rs:.6f}); asymmetric hand (1000 chips, 2 mult): "
        f"Red score={red_score:.2f} ratio={red_ratio:.6f} -> Plasma score={plasma_score:.2f} "
        f"ratio={plasma_ratio:.6f} (Plasma/Red={plasma_score / red_score:.1f}x)"
    )
    return True, metric


def check_item_7() -> tuple[bool, str]:
    baseline = load_fixture_snapshot("shop")
    max_diff_all = 0.0
    mismatches: list[str] = []
    for key in SPECTRAL_KEYS:
        for set_value in ("", "  "):
            snap = copy.deepcopy(baseline)
            item = shop_item_template()
            item.update({"key": key, "name": key, "set": set_value, "cost": 3})
            snap["shop_items"] = [item]
            py, rs, diff = encode_pair(snap)
            shop_cat_off = sum(
                GROUP_MAX_SLOTS[g] for g in TOKEN_GROUPS[: TOKEN_GROUPS.index("shop")]
            )
            py_subtype = int(py["cat_arr"][shop_cat_off][1])
            rs_subtype = int(rs["cat"][shop_cat_off][1])
            max_diff_all = max(max_diff_all, diff)
            if py_subtype != SUBTYPE_SPECTRAL or rs_subtype != SUBTYPE_SPECTRAL:
                mismatches.append(f"{key} set={set_value!r}: py={py_subtype} rs={rs_subtype}")
    if mismatches:
        raise AssertionError("Ghost spectral fallback mismatches: " + "; ".join(mismatches[:5]))
    if max_diff_all != 0.0:
        raise AssertionError(f"Ghost spectral Rust/Python max_abs_diff != 0.0: {max_diff_all}")
    metric = (
        f"18 keys x 2 variants (set='' and set='  '): all mapped to SUBTYPE_SPECTRAL=4; "
        f"Rust/Python max_abs_diff={max_diff_all:.1f}"
    )
    return True, metric


def check_item_8() -> tuple[bool, str]:
    # 4 deck variants, each 20 real native-env steps lockstepped with the stdio
    # engine (for the canonical snapshot), plus deck-specific public-state overlay
    # parity and invariant dimension/finite checks. Note: NativeHybridVecEnv's
    # current Rust core constructs B_RED; the actual deck fields are applied to
    # the rollout snapshot for deck-aware encoder verification.
    per_deck: list[str] = []
    total_nan = 0
    total_inf = 0
    max_diff_all = 0.0
    for label, overlay in DECK_OVERLAYS.items():
        sidecar = BalatroHybridEnv(
            seed_prefix=f"BATCH_A_RL_{label}_W0_",
            stake=8,
            reward_mode="v2",
            max_steps=1500,
        )
        native = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=8,
            seed_prefix=f"BATCH_A_RL_{label}_",
            max_steps=1500,
            reward_mode="v2",
            num_macro_actions=36,
            obs_version=OBS_VERSION_V8,
        )
        bufs = _fresh_rollout_buffers()
        rng = np.random.default_rng(20261222 + len(label))
        deck_max_diff = 0.0
        steps_done = 0
        try:
            sidecar.reset()
            native.reset_all_tokens_into(
                bufs["obs"],
                bufs["masks"],
                bufs["global"],
                bufs["group"],
                bufs["cat"].reshape(1, -1),
                bufs["pad"],
            )
            for step_i in range(20):
                state = sidecar._state
                snap = state["snapshot"]
                combat = state.get("combat")
                mask = state.get("mask") or {}
                boss = estimate_boss_impact(snap)
                physics = _native_physics_from_buffer(bufs["group"][0])
                py = python_encode(
                    snap,
                    combat=combat,
                    boss_impact=boss,
                    physics=physics,
                    mask=mask,
                )
                # 1) actual native rollout buffer vs Python/Rust encoder parity.
                if bufs["global"].shape != (1, GLOBAL_TOKEN_DIM_V8):
                    raise AssertionError(f"{label} global shape {bufs['global'].shape}")
                if bufs["group"].shape != (1, GROUP_FLAT_DIM_V8):
                    raise AssertionError(f"{label} group shape {bufs['group'].shape}")
                if (
                    GROUP_DIMS_V8["jokers"] != 15
                    or GROUP_DIMS_V8["shop"] != 16
                    or GROUP_DIMS_V8["pack"] != 15
                ):
                    raise AssertionError(f"dimension constants changed: {GROUP_DIMS_V8}")
                native_global = bufs["global"][0]
                native_group = bufs["group"][0]
                for arr in (native_global, native_group, py["global_arr"], py["group_flat"]):
                    if np.isnan(arr).any():
                        total_nan += int(np.isnan(arr).sum())
                    if np.isinf(arr).any():
                        total_inf += int(np.isinf(arr).sum())
                d1 = max(
                    float(np.max(np.abs(native_global - py["global_arr"]))),
                    float(np.max(np.abs(native_group - py["group_flat"]))),
                )

                # 2) deck-aware overlay snapshot on actual rollout state.
                overlay_snap = copy.deepcopy(snap)
                overlay_snap.update(overlay)
                py_ov = python_encode(
                    overlay_snap,
                    combat=combat,
                    boss_impact=estimate_boss_impact(overlay_snap),
                    physics=None,
                    mask=mask,
                )
                rs_ov = native_encode(
                    overlay_snap,
                    combat=combat,
                    boss_impact=estimate_boss_impact(overlay_snap),
                    physics=None,
                )
                d2 = max(
                    float(np.max(np.abs(py_ov["global_arr"] - rs_ov["global"]))),
                    float(np.max(np.abs(py_ov["group_flat"] - rs_ov["group"]))),
                )
                if rs_ov["global"].shape != (GLOBAL_TOKEN_DIM_V8,):
                    raise AssertionError(
                        f"{label} overlay Rust global shape {rs_ov['global'].shape}"
                    )
                if rs_ov["group"].shape != (GROUP_FLAT_DIM_V8,):
                    raise AssertionError(f"{label} overlay Rust group shape {rs_ov['group'].shape}")
                for arr in (
                    rs_ov["global"],
                    rs_ov["group"],
                    py_ov["global_arr"],
                    py_ov["group_flat"],
                ):
                    if np.isnan(arr).any():
                        total_nan += int(np.isnan(arr).sum())
                    if np.isinf(arr).any():
                        total_inf += int(np.isinf(arr).sum())
                step_diff = max(d1, d2)
                deck_max_diff = max(deck_max_diff, step_diff)
                max_diff_all = max(max_diff_all, step_diff)
                if step_diff >= 1e-6:
                    raise AssertionError(
                        f"{label} step {step_i} parity max_abs_diff={step_diff} (d1={d1}, d2={d2})"
                    )

                legal = np.flatnonzero(np.asarray(sidecar._action_mask, dtype=bool))
                if len(legal) == 0:
                    raise AssertionError(f"{label} no legal action at step {step_i}")
                action = int(legal[rng.integers(0, len(legal))])
                _obs, _rew, terminated, truncated, _info = sidecar.step(action)
                native.step_batch_zero_copy_tokens(
                    np.asarray([action], dtype=np.int64),
                    bufs["obs"],
                    bufs["masks"],
                    bufs["rewards"],
                    bufs["dones"],
                    bufs["global"],
                    bufs["group"],
                    bufs["cat"].reshape(1, -1),
                    bufs["pad"],
                    full_infos=False,
                )
                steps_done += 1
                if terminated or truncated:
                    sidecar.reset()
        finally:
            sidecar.close()
        if steps_done < 20:
            raise AssertionError(f"{label} only ran {steps_done} steps")
        per_deck.append(
            f"{label}:steps={steps_done},max_diff={deck_max_diff:.2e},"
            f"dims={GLOBAL_TOKEN_DIM_V8}/{GROUP_FLAT_DIM_V8}/"
            f"J{GROUP_DIMS_V8['jokers']}/S{GROUP_DIMS_V8['shop']}/P{GROUP_DIMS_V8['pack']}"
        )

    if max_diff_all >= 1e-6:
        raise AssertionError(f"multi-deck max diff {max_diff_all}")
    if total_nan != 0 or total_inf != 0:
        raise AssertionError(f"NaN/Inf in multi-deck rollout: NaN={total_nan}, Inf={total_inf}")

    # Read Seg 12 / Seg 13 scores from existing report/progress (no writes).
    progress = json.loads(
        (REPO / "artifacts" / "v29_main_progress.json").read_text(encoding="utf-8")
    )
    seg12 = progress["segments"]["seg12"]
    seg13 = progress["segments"]["seg13"]
    report_md = (REPO / "artifacts" / "v29_main_report.md").read_text(encoding="utf-8")
    best_line = next(
        (line for line in report_md.splitlines() if line.startswith("- Best main checkpoint:")),
        "best checkpoint line not found",
    )

    def seg_summary(seg: dict[str, Any]) -> dict[str, Any]:
        return {
            "white100": seg["white_100"]["win_rate_pct"],
            "white_ante": seg["white_100"]["mean_ante"],
            "gold500": seg["gold_bench_500"]["win_rate_pct"],
            "gold_mean_ante": seg["gold_bench_500"]["mean_ante"],
            "audit_win": seg["audit"]["win_rate_pct"],
            "audit_mean_ante": seg["audit"]["mean_ante"],
            "xmult_zero_pct": seg["audit"]["death_profile"]["pct_deaths_xmult_zero"],
            "mean_dollars_death": seg["audit"]["death_profile"]["mean_dollars_at_death"],
            "checkpoint": seg["checkpoint"],
        }

    s12 = seg_summary(seg12)
    s13 = seg_summary(seg13)
    seg_metric = (
        f"4 decks x 20 steps: {'; '.join(per_deck)}; parity max_abs_diff={max_diff_all:.2e}; "
        f"NaN={total_nan}, Inf={total_inf}; Seg12: White100={s12['white100']}%/ante={s12['white_ante']}, "  # noqa: E501
        f"Gold500={s12['gold500']}%/ante={s12['gold_mean_ante']}, audit={s12['audit_win']}%/ante={s12['audit_mean_ante']}, "  # noqa: E501
        f"xMult0={s12['xmult_zero_pct']}%, $@death={s12['mean_dollars_death']}; "
        f"Seg13: White100={s13['white100']}%/ante={s13['white_ante']}, "
        f"Gold500={s13['gold500']}%/ante={s13['gold_mean_ante']}, audit={s13['audit_win']}%/ante={s13['audit_mean_ante']}, "  # noqa: E501
        f"xMult0={s13['xmult_zero_pct']}%, $@death={s13['mean_dollars_death']}; "
        f"best={s13['checkpoint']} | {best_line}"
    )
    return True, seg_metric


CHECKS = [
    ("1 interest_progress/Green/cap boundary", check_item_1),
    ("2 Rental -$3 $27 blade test", check_item_2),
    ("3 Standard Pack playing-card features", check_item_3),
    ("4 Eternal & full-slot solver probes", check_item_4),
    ("5 Perishable boss expiry projection", check_item_5),
    ("6 Plasma 2x boss target & averaging", check_item_6),
    ("7 Ghost 18 spectral key fallback", check_item_7),
    ("8 Multi-deck parity/dims + Seg12/13", check_item_8),
]


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    for name, fn in CHECKS:
        try:
            passed, metric = fn()
        except Exception as exc:  # noqa: BLE001
            passed = False
            metric = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        results.append((name, passed, metric))
        print(f"[{name}] {'PASS' if passed else 'FAIL'} :: {metric}")

    print("\n=== Batch A Physics Verification Table ===")
    print("| 항목 | 실측 수치 | 판정 |")
    print("|---|---|---|")
    for name, passed, metric in results:
        safe = metric.replace("|", "\\|").replace("\n", " ")
        print(f"| {name} | {safe} | {'PASS' if passed else 'FAIL'} |")

    # Explicit Seg 12 vs Seg 13 final comparison.
    progress = json.loads(
        (REPO / "artifacts" / "v29_main_progress.json").read_text(encoding="utf-8")
    )
    seg12 = progress["segments"]["seg12"]
    seg13 = progress["segments"]["seg13"]

    def row(seg: dict[str, Any]) -> str:
        return (
            f"White100={seg['white_100']['win_rate_pct']}% "
            f"(ante {seg['white_100']['mean_ante']}), "
            f"Gold500={seg['gold_bench_500']['win_rate_pct']}% "
            f"(ante {seg['gold_bench_500']['mean_ante']}), "
            f"audit={seg['audit']['win_rate_pct']}% "
            f"(ante {seg['audit']['mean_ante']}), "
            f"xMult0={seg['audit']['death_profile']['pct_deaths_xmult_zero']}%, "
            f"$@death={seg['audit']['death_profile']['mean_dollars_at_death']}, "
            f"checkpoint={seg['checkpoint']}"
        )

    print("\n=== v29_main Seg 12 vs Seg 13 ===")
    print(f"Seg 12: {row(seg12)}")
    print(f"Seg 13: {row(seg13)}")
    best = progress.get("best_checkpoint") or {}
    print(
        "Best current checkpoint: "
        f"{best.get('label')} -> {best.get('checkpoint')} "
        f"(Gold500={best.get('gold_bench_500_win_rate_pct')}%, "
        f"mean_ante={best.get('gold_bench_500_mean_ante')})"
    )
    return 0 if all(p for _, p, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
