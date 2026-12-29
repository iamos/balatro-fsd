"""Zero-drop public-state sensitivity, dead-slot scan, and pointer mask contract.

CPU-only. Uses the native Rust entity-token encoder via ``balatro_fsd._native`` (and the Python
mirror where useful) on canonical snapshots. F1 (hidden RNG round-card leak), F2/F3/F8 (P1
fields), and F6/F10 (v11_zero_drop_p2 round/usage scalars + last_tarot_planet one-hot) are
sealed/mapped. EXPLICIT_EXCLUDE tags F4/F9/F11/F13/F14/F15 are closed with
mapped/intentional_omit statuses; F5/F7/F12/F16/F17 remain OPTIONAL_LOW known gaps pinned as
explicit current-behavior contracts instead of xfail/skip. F24 shop-overflow Rust/Python
pointer mask parity is fixed and pinned with zero pointer known gaps.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import struct as _struct
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from balatro_fsd.schema import REQUIRED_MASK_KEYS, REQUIRED_SNAPSHOT_KEYS
from balatro_fsd.training.obs_versions import obs_layout_for_version
from balatro_fsd.training.token_encoder import (
    BOSS_ORBITAL_FEAT_DIM,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GLOBAL_TOKEN_DIM_V10,
    GLOBAL_TOKEN_DIM_V11,
    GROUP_DIMS_V8,
    GROUP_DIMS_V10,
    GROUP_DIMS_V11,
    GROUP_FLAT_DIM_V10,
    GROUP_FLAT_DIM_V11,
    GROUP_FLAT_OFFSETS_V10,
    GROUP_FLAT_OFFSETS_V11,
    GROUP_MAX_SLOTS,
    JOKER_ABILITY_FEAT_DIM,
    OBS_VERSION_V10,
    OBS_VERSION_V11,
    PACK_JOKER_FUNC_FEAT_DIM,
    PHYSICS_SUMMARY_DIM,
    POKER_HAND_NAMES,
    TOKEN_GROUPS,
    V9_DECK_KEYS,
    V11_LAST_TAROT_PLANET_DIM,
    V11_LAST_TAROT_PLANET_KEYS,
    V11_PLANET_KEYS,
    V11_ROUND_USAGE_FEAT_DIM,
    V11_TAROT_KEYS,
    encode_entity_tokens,
    group_dims_for_version,
    group_flat_dim_for_version,
)
from balatro_fsd.training.vocab import BOSS_BLIND_KEYS, TAG_KEYS, VOUCHER_KEYS

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

try:
    from balatro_fsd import _native as _native_module
except Exception:  # pragma: no cover - native module is built separately
    _native_module = None

HAS_NATIVE_TOKENS = _native_module is not None and hasattr(
    _native_module, "encode_entity_tokens_json"
)
HAS_NATIVE_PHYSICS = _native_module is not None and hasattr(
    _native_module, "physics_summary_json"
)
HAS_NATIVE_ARENA = _native_module is not None and hasattr(_native_module, "NativeEvalArena")

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
PUBLIC_FIELD_MANIFEST = (
    REPO
    / "crates"
    / "balatro-core"
    / "tests"
    / "manifests"
    / "public_field_allowlist.json"
)

POINTER_KNOWN_GAP_ALLOWLIST: dict[str, dict[str, str]] = {}

KNOWN_GAP_ALLOWLIST: dict[str, dict[str, str]] = {
    "F5": {"severity": "P2", "summary": "entity slot caps truncate excess public entities"},
    "F7": {"severity": "P2", "summary": "deck card-level details/discard composition loss"},
    "F12": {"severity": "P2", "summary": "numeric clamps"},
    "F16": {"severity": "P2", "summary": "tag slot attribution/duplicates collapse in tags token"},
    "F17": {"severity": "P2", "summary": "scaling joker key list/counter mixing"},
}

EXPLICIT_EXCLUDE_ALLOWLIST: dict[str, dict[str, str]] = {
    "F4": {"status": "intentional_omit", "summary": "consumable edition omitted"},
    "F9": {"status": "intentional_omit", "summary": "card meta fields omitted"},
    "F11": {"status": "mapped", "summary": "deck/economy globals mapped in v9+ layout"},
    "F13": {"status": "intentional_omit", "summary": "legacy dead slots frozen in prefixes"},
    "F14": {"status": "intentional_omit", "summary": "Lua bridge required subset"},
    "F15": {"status": "intentional_omit", "summary": "deck remaining semantic mismatch excluded"},
}

# Explicit dead-slot allowlist: version -> group -> feature index -> audit tag.
# `global` is separate; feature slots only (not cat ids). Keep exact and minimal.
DEAD_SLOT_ALLOWLIST: dict[str, dict[str, dict[int, str]]] = {
    "v7": {
        "global": {},
        "groups": {
            "deck_summary": {44: "F13", 45: "F13", 46: "F13", 47: "F13"},
            "boss": {63: "F13"},
        },
    },
    "v8_physics": {
        "global": {},
        "groups": {
            "jokers": {14: "F13"},
            "pack": {14: "F13"},
            "deck_summary": {44: "F13", 45: "F13", 46: "F13", 47: "F13"},
            "boss": {63: "F13"},
        },
    },
    "v9_all_deck": {
        "global": {},
        "groups": {
            "jokers": {14: "F13"},
            "pack": {14: "F13"},
            "deck_summary": {44: "F13", 45: "F13", 46: "F13", 47: "F13"},
            "boss": {63: "F13"},
        },
    },
    "v10_zero_drop": {
        "global": {},
        "groups": {
            "jokers": {14: "F13"},
            "pack": {14: "F13"},
            "deck_summary": {44: "F13", 45: "F13", 46: "F13", 47: "F13"},
            "boss": {63: "F13"},
        },
    },
    "v11_zero_drop_p2": {
        "global": {},
        "groups": {
            "jokers": {14: "F13"},
            "pack": {14: "F13"},
            "deck_summary": {44: "F13", 45: "F13", 46: "F13", 47: "F13"},
            "boss": {63: "F13"},
        },
    },
    "physics_summary": {
        "physics": {
            0: "F13",
            1: "F13",
            2: "F13",
            8: "F13",
            9: "F13",
            14: "F13",
            26: "F13",
            27: "F13",
            28: "F13",
            29: "F13",
            30: "F13",
            31: "F13",
            32: "F13",
        },
    },
}


def _load_fixture_snapshot(name: str = "selecting_hand") -> dict[str, Any]:
    payload = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return copy.deepcopy(payload["snapshot"])


def _joker_item(
    index: int,
    key: str,
    *,
    name: str | None = None,
    edition: str | None = None,
    sell_cost: int = 2,
    eternal: bool = False,
    perishable: bool = False,
    rental: bool = False,
    debuffed: bool = False,
    chips_val: float = 0.0,
    mult_val: float = 4.0,
    x_mult_val: float = 1.0,
    is_scaling: bool = False,
    scaling_counter: float = 0.0,
    perish_tally: float = 0.0,
) -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": 100 + index,
        "key": key,
        "name": name or key,
        "edition": edition,
        "sell_cost": sell_cost,
        "eternal": eternal,
        "perishable": perishable,
        "rental": rental,
        "debuffed": debuffed,
        "chips_val": float(chips_val),
        "mult_val": float(mult_val),
        "x_mult_val": float(x_mult_val),
        "is_scaling": is_scaling,
        "scaling_counter": float(scaling_counter),
        "perish_tally": float(perish_tally),
    }


def _consumable_item(
    index: int,
    key: str,
    name: str,
    set_name: str,
    sell_cost: int = 1,
) -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": 200 + index,
        "key": key,
        "name": name,
        "set": set_name,
        "sell_cost": sell_cost,
    }


def _shop_item(
    index: int,
    key: str,
    name: str,
    set_name: str,
    *,
    cost: int = 2,
    edition: str | None = None,
    chips_val: float = 0.0,
    mult_val: float = 0.0,
    x_mult_val: float = 1.0,
    is_scaling: bool = False,
    scaling_counter: float = 0.0,
    eternal: bool = False,
    perishable: bool = False,
    rental: bool = False,
    perish_tally: float = 0.0,
    rank: str | None = None,
    suit: str | None = None,
    base_chips: float = 0.0,
    is_playing_card: bool = False,
    enhancement: str | None = None,
    seal: str | None = None,
) -> dict[str, Any]:
    return {
        "index": index,
        "key": key,
        "name": name,
        "set": set_name,
        "cost": cost,
        "edition": edition,
        "chips_val": float(chips_val),
        "mult_val": float(mult_val),
        "x_mult_val": float(x_mult_val),
        "is_scaling": is_scaling,
        "scaling_counter": float(scaling_counter),
        "eternal": eternal,
        "perishable": perishable,
        "rental": rental,
        "perish_tally": float(perish_tally),
        "rank": rank,
        "suit": suit,
        "base_chips": float(base_chips),
        "is_playing_card": is_playing_card,
        "enhancement": enhancement,
        "seal": seal,
    }


def _base_snapshot() -> dict[str, Any]:
    snap = _load_fixture_snapshot("selecting_hand")
    snap.update(
        {
            "schema_version": "1.0.0",
            "phase": "selecting_hand",
            "ante": 3,
            "round": 7,
            "stake": 2,
            "won": False,
            "dollars": 37,
            "interest_cap": 25,
            "reroll_cost": 5,
            "hands_left": 2,
            "discards_left": 1,
            "chips": 0.0,
            "blind_chips": 1200.0,
            "joker_limit": 5,
            "consumable_limit": 2,
            "deck_remaining": 30,
            "deck_total": 52,
            "hand_size": 8,
            "blind": {
                "key": "bl_wall",
                "name": "The Wall",
                "slot": "Boss",
                "chips_required": 1200.0,
                "is_boss": True,
                "disabled": False,
                "mouth_hand": "Flush",
                "eye_hands": ["Pair", "Flush"],
            },
            "blind_on_deck": "Boss",
            "upcoming_boss_key": "bl_needle",
            "blind_tags": ["tag_orbital", "tag_skip"],
            "held_tags": ["tag_double", "tag_handy"],
            "used_vouchers": ["v_hone", "v_telescope"],
            "free_rerolls": 1,
            "pack_choices_left": 1,
            "last_tarot_planet": "c_pluto",
            "round_played_hands": [True] * 12,
            "most_played_hand": "Flush",
            # F1 sealed: no relevant joker is visible in this snapshot, so extract emits None.
            "round_idol_suit": None,
            "round_idol_rank": None,
            "round_mail_rank": None,
            "round_ancient_suit": None,
            "round_castle_suit": None,
            "skips": 2,
            "hands_played": 10,
            "unused_discards": 3,
            "bankrupt_at": 0,
            "shop_free": False,
            "back": "b_red",
            "no_blind_reward_small": False,
            "stake_scaling": 0.0,
            "enable_eternals_in_shop": False,
            "enable_perishables_in_shop": False,
            "enable_rentals_in_shop": False,
            "no_interest": False,
            "interest_amount": 2,
            "rental_rate": 3,
            "ante_scaling": 1.0,
            "money_per_hand": 1,
            "money_per_discard": 0,
            "spectral_rate": 0.0,
        }
    )
    snap["jokers"] = [
        _joker_item(
            0,
            "j_green_joker",
            name="Green Joker",
            edition="foil",
            sell_cost=3,
            chips_val=0.0,
            mult_val=12.0,
            x_mult_val=1.0,
            is_scaling=True,
            scaling_counter=12.0,
        ),
        _joker_item(
            1,
            "j_joker",
            name="Joker",
            edition="holo",
            sell_cost=2,
            eternal=True,
            perishable=True,
            rental=True,
            debuffed=True,
            chips_val=30.0,
            mult_val=4.0,
            x_mult_val=2.0,
            perish_tally=2.0,
        ),
    ]
    snap["consumables"] = [
        _consumable_item(0, "c_fool", "The Fool", "Tarot", 1),
        _consumable_item(1, "c_pluto", "Pluto", "Planet", 2),
    ]
    snap["shop_items"] = [
        _shop_item(
            0,
            "j_joker",
            "Joker",
            "Joker",
            cost=2,
            edition="foil",
            chips_val=40.0,
            mult_val=4.0,
            x_mult_val=2.0,
            is_scaling=True,
            scaling_counter=3.0,
            eternal=True,
            perishable=True,
            rental=True,
            perish_tally=2.0,
        ),
        _shop_item(1, "c_jupiter", "Jupiter", "Planet", cost=3, edition="holo"),
    ]
    snap["shop_vouchers"] = [
        _shop_item(0, "v_hone", "Hone", "Voucher", cost=10, edition="polychrome")
    ]
    snap["shop_boosters"] = [
        _shop_item(0, "p_arcana_normal_1", "Arcana Pack", "Booster", cost=4)
    ]
    snap["pack_cards"] = [
        _shop_item(
            0,
            "j_joker",
            "Joker",
            "Joker",
            cost=2,
            edition="holo",
            mult_val=4.0,
            x_mult_val=2.0,
            eternal=True,
            perishable=True,
            rental=True,
            perish_tally=2.0,
        ),
        _shop_item(
            1,
            "S_A",
            "Ace of Spades",
            "Default",
            cost=1,
            rank="Ace",
            suit="Spades",
            base_chips=11.0,
            is_playing_card=True,
            enhancement="m_steel",
            edition="foil",
            seal="Blue",
        ),
        _shop_item(
            2,
            "H_K",
            "King of Hearts",
            "Default",
            cost=1,
            rank="King",
            suit="Hearts",
            base_chips=10.0,
            is_playing_card=True,
        ),
        _shop_item(
            3,
            "D_Q",
            "Queen of Diamonds",
            "Default",
            cost=1,
            rank="Queen",
            suit="Diamonds",
            base_chips=10.0,
            is_playing_card=True,
        ),
        _shop_item(
            4,
            "C_J",
            "Jack of Clubs",
            "Default",
            cost=1,
            rank="Jack",
            suit="Clubs",
            base_chips=10.0,
            is_playing_card=True,
        ),
    ]
    snap["poker_hands"] = [
        {
            "name": name,
            "level": 2 + (i % 3),
            "chips": 10.0 + 5.0 * i,
            "mult": 2.0 + float(i % 4),
            "played": 1 + (i % 5),
        }
        for i, name in enumerate(POKER_HAND_NAMES)
    ]
    snap["deck_summary"] = {
        "suit_counts": [13, 13, 13, 13],
        "face_cards": 12,
        "aces": 4,
        "enhanced_cards": 2,
        "steel_cards": 1,
        "glass_cards": 1,
        "gold_cards": 1,
        "edition_cards": 2,
        "seal_cards": 2,
        "full_deck_rank_counts": [4] * 13,
        "remaining_suit_counts": [8, 7, 8, 7],
        "remaining_rank_counts": [2, 2, 2, 3, 2, 2, 2, 3, 2, 2, 2, 3, 2],
        "full_enhancement_counts": [1, 1, 0, 1, 1, 0, 0, 0],
        "full_seal_counts": [1, 1, 0, 0],
        "full_edition_counts": [1, 1, 0, 0],
        "remaining_enhancement_counts": [1, 0, 0, 1, 0, 0, 0, 0],
        "remaining_seal_counts": [1, 0, 0, 0],
        "remaining_edition_counts": [1, 0, 0, 0],
    }
    # Ensure the hand covers all suits, debuffed, and forced_selection features.
    hand = snap["hand"]
    suits = ["Hearts", "Diamonds", "Clubs", "Spades", "Hearts", "Diamonds", "Clubs", "Spades"]
    ranks = ["Ace", "King", "Queen", "Jack", "10", "9", "8", "7"]
    for i, card in enumerate(hand[:8]):
        card["rank"] = ranks[i]
        card["suit"] = suits[i]
        card["base_chips"] = 10.0 + float(i)
        card["debuffed"] = i == 2
        card["forced_selection"] = i == 3
    return snap


def _native_encode(
    snapshot: dict[str, Any],
    version: str = "v8_physics",
    *,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    physics: dict[str, Any] | None = None,
) -> tuple[list[float], list[float], list[int], list[bool], list[int]]:
    assert _native_module is not None
    combat_json = json.dumps(combat) if combat is not None else None
    boss_json = json.dumps(boss_impact) if boss_impact is not None else None
    physics_json = json.dumps(physics) if physics is not None else None
    global_feats, group_feats, cat_ids, pad_mask, trunc = (
        _native_module.encode_entity_tokens_json(
            json.dumps(snapshot),
            combat_json,
            boss_json,
            version,
            physics_json,
        )
    )
    return (
        list(global_feats),
        list(group_feats),
        list(cat_ids),
        list(pad_mask),
        list(trunc),
    )


def _decode_native(
    snapshot: dict[str, Any],
    version: str = "v8_physics",
    *,
    combat: dict[str, Any] | None = None,
    boss_impact: dict[str, Any] | None = None,
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    global_feats, group_feats, cat_ids, pad_mask, trunc = _native_encode(
        snapshot,
        version,
        combat=combat,
        boss_impact=boss_impact,
        physics=physics,
    )
    dims = group_dims_for_version(version)
    groups: dict[str, list[list[float]]] = {}
    offset = 0
    for name in TOKEN_GROUPS:
        width = int(dims[name])
        slots = int(GROUP_MAX_SLOTS[name])
        rows = [
            list(group_feats[offset + slot * width : offset + (slot + 1) * width])
            for slot in range(slots)
        ]
        groups[name] = rows
        offset += slots * width
    return {
        "global": global_feats,
        "group_flat": group_feats,
        "groups": groups,
        "cat_ids": cat_ids,
        "cat_rows": [cat_ids[i * 7 : (i + 1) * 7] for i in range(48)],
        "pad_mask": pad_mask,
        "trunc": trunc,
    }


def _changed(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return any(
        a[key] != b[key] for key in ("global", "group_flat", "cat_ids", "pad_mask")
    )


def _diff_keys(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    keys = []
    if a["global"] != b["global"]:
        keys.append("global")
    if a["group_flat"] != b["group_flat"]:
        keys.append("group")
    if a["cat_ids"] != b["cat_ids"]:
        keys.append("cat")
    if a["pad_mask"] != b["pad_mask"]:
        keys.append("pad")
    return keys


def _mutate(
    base: dict[str, Any],
    mutator: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    snap = copy.deepcopy(base)
    mutator(snap)
    return snap


def _combat_hint() -> dict[str, Any]:
    return {
        "expected_score": 500.0,
        "clears_blind": True,
        "hand_type": "Flush",
        "best_discard_ev": 100.0,
        "discard_upgrade_prob": 0.5,
        "best_chips": 50.0,
        "best_mult": 10.0,
    }


def _boss_impact_hint() -> dict[str, Any]:
    return {"boss_score_ratio": 0.8, "boss_expected_hands_ratio": 1.5}


def _physics_hint() -> dict[str, Any]:
    return {
        "joker_drop_delta_score": [0.1 * (i + 1) for i in range(10)],
        "joker_drop_delta_chips": [0.05 * (i + 1) for i in range(10)],
        "joker_drop_delta_mult": [0.02 * (i + 1) for i in range(10)],
        "shop_delta_score": [0.1 * (i + 1) for i in range(8)],
        "shop_delta_chips": [0.05 * (i + 1) for i in range(8)],
        "shop_delta_mult": [0.02 * (i + 1) for i in range(8)],
        "pack_delta_score": [0.1 * (i + 1) for i in range(5)],
        "pack_delta_chips": [0.05 * (i + 1) for i in range(5)],
        "pack_delta_mult": [0.02 * (i + 1) for i in range(5)],
    }


@unittest.skipUnless(HAS_NATIVE_TOKENS, "native token encoder required")
class ZeroDropSensitivityTest(unittest.TestCase):
    def _assert_known_gap(
        self,
        fid: str,
        condition: bool,
        detail: str,
    ) -> None:
        self.assertIn(fid, KNOWN_GAP_ALLOWLIST)
        self.assertTrue(condition, f"{fid} known-gap contract failed: {detail}")

    def _assert_f32_close(self, py_values: list[float], native_values: list[float]) -> None:
        self.assertEqual(len(py_values), len(native_values))
        for idx, (py_v, native_v) in enumerate(zip(py_values, native_values, strict=True)):
            self.assertAlmostEqual(
                float(py_v), float(native_v), places=6, msg=f"f32 parity mismatch at {idx}"
            )

    def test_known_gap_allowlist_covers_optional_low_and_explicit_exclude(self) -> None:
        expected = {"F5", "F7", "F12", "F16", "F17"}
        self.assertEqual(set(KNOWN_GAP_ALLOWLIST), expected)
        self.assertEqual(POINTER_KNOWN_GAP_ALLOWLIST, {})
        pointer_manifest = json.loads(
            (
                REPO
                / "crates"
                / "balatro-core"
                / "tests"
                / "manifests"
                / "unrepresentable_actions.json"
            ).read_text(encoding="utf-8")
        )
        self.assertTrue(
            all(
                entry["status"] == "intentional_omit"
                for entry in pointer_manifest["resolution_exceptions"]
            )
        )
        self.assertNotIn("known_gap_p2", pointer_manifest["classification_rules"])
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        registry = {entry["id"]: entry for entry in manifest["known_gap_registry"]}
        self.assertEqual(set(registry), set(KNOWN_GAP_ALLOWLIST))
        for fid, meta in KNOWN_GAP_ALLOWLIST.items():
            self.assertTrue(meta["summary"])
            self.assertEqual(registry[fid]["severity"], meta["severity"])
            self.assertEqual(registry[fid]["priority"], "OPTIONAL_LOW")
        explicit = {
            entry["id"]: entry
            for entry in manifest["explicit_exclude_registry"]
        }
        self.assertEqual(set(explicit), set(EXPLICIT_EXCLUDE_ALLOWLIST))
        for fid, meta in EXPLICIT_EXCLUDE_ALLOWLIST.items():
            self.assertEqual(explicit[fid]["status"], meta["status"])
            self.assertTrue(explicit[fid]["rationale"].strip())
            self.assertNotIn(fid, registry)
        closed_tags = set(EXPLICIT_EXCLUDE_ALLOWLIST) | {
            "F1",
            "F2",
            "F3",
            "F6",
            "F8",
            "F10",
        }
        for entry in manifest["player_view_leaves"] + manifest["schema_fields"]:
            self.assertNotIn(entry.get("f_tag"), closed_tags, entry)
            if entry["status"] == "intentional_omit":
                self.assertTrue(str(entry.get("note", "")).strip(), entry)

    def test_public_field_perturbations_change_observations(self) -> None:
        base = _base_snapshot()
        base_enc = _decode_native(base)

        cases: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
            ("phase", lambda s: s.update(phase="shop")),
            ("ante", lambda s: s.update(ante=7)),
            ("round", lambda s: s.update(round=11)),
            ("stake", lambda s: s.update(stake=6)),
            ("dollars", lambda s: s.update(dollars=18)),
            ("hands_left", lambda s: s.update(hands_left=1)),
            ("discards_left", lambda s: s.update(discards_left=0)),
            ("chips", lambda s: s.update(chips=123.0)),
            ("blind_chips", lambda s: s.update(blind_chips=900.0)),
            ("blind_key", lambda s: s["blind"].update(key="bl_needle")),
            ("blind_boss", lambda s: s["blind"].update(is_boss=False)),
            ("blind_disabled", lambda s: s["blind"].update(disabled=True)),
            ("blind_on_deck", lambda s: s.update(blind_on_deck="Big")),
            ("upcoming_boss", lambda s: s.update(upcoming_boss_key="bl_club")),
            ("blind_tags", lambda s: s.update(blind_tags=["tag_handy", None])),
            ("held_tags", lambda s: s.update(held_tags=["tag_investment"])),
            ("used_vouchers", lambda s: s.update(used_vouchers=["v_hone"])),
            ("hand_rank", lambda s: s["hand"][0].update(rank="King")),
            ("hand_suit", lambda s: s["hand"][0].update(suit="Clubs")),
            ("hand_base_chips", lambda s: s["hand"][0].update(base_chips=25.0)),
            ("hand_edition", lambda s: s["hand"][0].update(edition="foil")),
            ("hand_enhancement", lambda s: s["hand"][0].update(enhancement="m_glass")),
            ("hand_seal", lambda s: s["hand"][0].update(seal="Red")),
            ("hand_debuffed", lambda s: s["hand"][0].update(debuffed=True)),
            ("hand_forced", lambda s: s["hand"][0].update(forced_selection=True)),
            ("joker_key", lambda s: s["jokers"][0].update(key="j_blue_joker")),
            ("joker_edition", lambda s: s["jokers"][0].update(edition="polychrome")),
            ("joker_chips", lambda s: s["jokers"][1].update(chips_val=80.0)),
            ("joker_mult", lambda s: s["jokers"][0].update(mult_val=30.0)),
            ("joker_xmult", lambda s: s["jokers"][0].update(x_mult_val=2.5)),
            ("joker_scaling_flag", lambda s: s["jokers"][0].update(is_scaling=False)),
            ("joker_scaling_counter", lambda s: s["jokers"][0].update(scaling_counter=3.0)),
            ("joker_sell_cost", lambda s: s["jokers"][0].update(sell_cost=9)),
            ("joker_eternal", lambda s: s["jokers"][0].update(eternal=True)),
            ("joker_perishable", lambda s: s["jokers"][0].update(perishable=True)),
            ("joker_rental", lambda s: s["jokers"][0].update(rental=True)),
            ("joker_perish_tally", lambda s: s["jokers"][1].update(perish_tally=4.0)),
            ("joker_debuffed", lambda s: s["jokers"][0].update(debuffed=True)),
            ("consumable_key", lambda s: s["consumables"][0].update(key="c_strength")),
            ("consumable_sell_cost", lambda s: s["consumables"][0].update(sell_cost=4)),
            ("shop_cost", lambda s: s["shop_items"][0].update(cost=8)),
            ("shop_chips", lambda s: s["shop_items"][0].update(chips_val=60.0)),
            ("shop_mult", lambda s: s["shop_items"][0].update(mult_val=12.0)),
            ("shop_edition", lambda s: s["shop_items"][0].update(edition="negative")),
            ("shop_eternal", lambda s: s["shop_items"][0].update(eternal=False)),
            ("voucher_key", lambda s: s["shop_vouchers"][0].update(key="v_telescope")),
            ("booster_key", lambda s: s["shop_boosters"][0].update(key="p_celestial_normal_1")),
            ("pack_joker_edition", lambda s: s["pack_cards"][0].update(edition="polychrome")),
            ("pack_joker_key", lambda s: s["pack_cards"][0].update(key="j_greedy_joker")),
            ("pack_play_rank", lambda s: s["pack_cards"][1].update(rank="King")),
            ("pack_play_suit", lambda s: s["pack_cards"][1].update(suit="Hearts")),
            ("pack_play_base_chips", lambda s: s["pack_cards"][1].update(base_chips=20.0)),
            ("pack_play_edition", lambda s: s["pack_cards"][1].update(edition="negative")),
            ("pack_play_enhancement", lambda s: s["pack_cards"][1].update(enhancement="m_gold")),
            ("pack_play_seal", lambda s: s["pack_cards"][1].update(seal="Red")),
            ("poker_hand_level", lambda s: s["poker_hands"][0].update(level=5)),
            ("poker_hand_chips", lambda s: s["poker_hands"][0].update(chips=50.0)),
            ("poker_hand_mult", lambda s: s["poker_hands"][0].update(mult=9.0)),
            ("poker_hand_played", lambda s: s["poker_hands"][0].update(played=8)),
            (
                "round_played_hands",
                lambda s: s["round_played_hands"].__setitem__(0, False),
            ),
            ("most_played_hand", lambda s: s.update(most_played_hand="Pair")),
            (
                "deck_suit_counts",
                lambda s: s["deck_summary"].update(suit_counts=[20, 10, 10, 12]),
            ),
            (
                "deck_face_cards",
                lambda s: s["deck_summary"].update(face_cards=8),
            ),
            (
                "deck_full_rank",
                lambda s: s["deck_summary"]["full_deck_rank_counts"].__setitem__(0, 2),
            ),
            (
                "deck_full_enh",
                lambda s: s["deck_summary"]["full_enhancement_counts"].__setitem__(2, 3),
            ),
            (
                "deck_full_seal",
                lambda s: s["deck_summary"]["full_seal_counts"].__setitem__(3, 2),
            ),
            (
                "deck_full_edition",
                lambda s: s["deck_summary"]["full_edition_counts"].__setitem__(3, 2),
            ),
            (
                "deck_rem_suit",
                lambda s: s["deck_summary"]["remaining_suit_counts"].__setitem__(0, 2),
            ),
            (
                "deck_rem_rank",
                lambda s: s["deck_summary"]["remaining_rank_counts"].__setitem__(0, 1),
            ),
            (
                "deck_rem_enh",
                lambda s: s["deck_summary"]["remaining_enhancement_counts"].__setitem__(
                    3, 2
                ),
            ),
            (
                "deck_rem_seal",
                lambda s: s["deck_summary"]["remaining_seal_counts"].__setitem__(1, 2),
            ),
            (
                "deck_rem_edition",
                lambda s: s["deck_summary"]["remaining_edition_counts"].__setitem__(
                    1, 2
                ),
            ),
            ("deck_remaining", lambda s: s.update(deck_remaining=20)),
            ("hand_size", lambda s: s.update(hand_size=10)),
            ("free_rerolls", lambda s: s.update(free_rerolls=3)),
            ("pack_choices", lambda s: s.update(pack_choices_left=2)),
            ("reroll_cost", lambda s: s.update(reroll_cost=9)),
            ("interest_cap", lambda s: s.update(interest_cap=50)),
            ("shop_free", lambda s: s.update(shop_free=True)),
            ("skips", lambda s: s.update(skips=5)),
            ("hands_played", lambda s: s.update(hands_played=20)),
            ("unused_discards", lambda s: s.update(unused_discards=7)),
            ("bankrupt_at", lambda s: s.update(bankrupt_at=-10)),
            ("no_blind_reward", lambda s: s.update(no_blind_reward_small=True)),
            ("stake_scaling", lambda s: s.update(stake_scaling=2.0)),
            ("eternals_flag", lambda s: s.update(enable_eternals_in_shop=True)),
            ("perishables_flag", lambda s: s.update(enable_perishables_in_shop=True)),
            ("rentals_flag", lambda s: s.update(enable_rentals_in_shop=True)),
            ("last_tarot_planet", lambda s: s.update(last_tarot_planet=None)),
            ("joker_count", lambda s: s["jokers"].pop()),
            ("consumable_count", lambda s: s["consumables"].pop()),
            ("dollars_mod5", lambda s: s.update(dollars=38)),
        ]
        for name, mutator in cases:
            mutated = _mutate(base, mutator)
            mutated_enc = _decode_native(mutated)
            self.assertTrue(
                _changed(base_enc, mutated_enc),
                f"{name}: public field perturbation did not change entity tokens "
                f"(diff={_diff_keys(base_enc, mutated_enc)})",
            )

    def test_f1_round_card_manifest_marks_mapped(self) -> None:
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        leaves = {entry["path"]: entry for entry in manifest["player_view_leaves"]}
        fields = {
            (entry["struct"], entry["field"]): entry
            for entry in manifest["schema_fields"]
        }
        for path in (
            "current_round.idol_card.suit",
            "current_round.idol_card.rank",
            "current_round.mail_card.rank",
            "current_round.ancient_card.suit",
            "current_round.castle_card.suit",
        ):
            self.assertEqual(leaves[path]["status"], "mapped")
            self.assertIsNone(leaves[path]["f_tag"])
        for field in (
            "round_idol_suit",
            "round_idol_rank",
            "round_mail_rank",
            "round_ancient_suit",
            "round_castle_suit",
        ):
            entry = fields[("StateSnapshot", field)]
            self.assertEqual(entry["status"], "mapped")
            self.assertIsNone(entry["f_tag"])

    def test_v10_zero_drop_layout_prefix_parity_and_manifest(self) -> None:
        self.assertEqual(OBS_VERSION_V10, "v10_zero_drop")
        self.assertEqual(GLOBAL_TOKEN_DIM_V10, 211)
        self.assertEqual(
            GROUP_DIMS_V10,
            {
                "hand": 8,
                "jokers": 15 + JOKER_ABILITY_FEAT_DIM,
                "consumables": 1,
                "shop": 16 + JOKER_ABILITY_FEAT_DIM,
                "pack": 15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM,
                "boss": 75 + BOSS_ORBITAL_FEAT_DIM,
                "hand_levels": 84,
                "deck_summary": 100,
                "vouchers": 33,
                "tags": 48,
            },
        )
        self.assertEqual(GROUP_FLAT_DIM_V10, 1497)
        self.assertEqual(GROUP_FLAT_OFFSETS_V10[-1], GROUP_FLAT_DIM_V10)
        self.assertEqual(group_flat_dim_for_version("v10_zero_drop"), GROUP_FLAT_DIM_V10)
        self.assertEqual(group_dims_for_version("v10_zero_drop"), GROUP_DIMS_V10)
        base = _base_snapshot()
        v9 = _decode_native(base, "v9_all_deck")
        v10 = _decode_native(base, "v10_zero_drop")
        self.assertEqual(v9["global"], v10["global"])
        self.assertEqual(v9["cat_ids"], v10["cat_ids"])
        self.assertEqual(v9["pad_mask"], v10["pad_mask"])
        for name in TOKEN_GROUPS:
            old_dim = GROUP_DIMS_V8[name]
            for slot, (old_row, new_row) in enumerate(
                zip(v9["groups"][name], v10["groups"][name], strict=True)
            ):
                self.assertEqual(
                    new_row[:old_dim],
                    old_row[:old_dim],
                    f"v10 prefix mismatch group={name} slot={slot}",
                )
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        leaves = {entry["path"]: entry for entry in manifest["player_view_leaves"]}
        for path in (
            "blinds.Small.orbital_hand",
            "blinds.Big.orbital_hand",
            "blinds.Boss.orbital_hand",
            "jokers[].ability.h_mult",
            "jokers[].ability.to_do_poker_hand",
            "shop.jokers[].ability.h_mult",
            "pack.cards[].ability.h_mult",
        ):
            self.assertEqual(leaves[path]["status"], "mapped", path)
            self.assertIsNone(leaves[path]["f_tag"], path)
        fields = {
            (entry["struct"], entry["field"]): entry
            for entry in manifest["schema_fields"]
        }
        for struct, field in (
            ("StateSnapshot", "orbital_hand_small"),
            ("StateSnapshot", "orbital_hand_big"),
            ("StateSnapshot", "orbital_hand_boss"),
            ("JokerView", "h_mult"),
            ("JokerView", "to_do_poker_hand"),
            ("JokerView", "extra"),
            ("ShopItemView", "h_mult"),
            ("ShopItemView", "extra"),
        ):
            self.assertEqual(fields[(struct, field)]["status"], "mapped")
            self.assertIsNone(fields[(struct, field)]["f_tag"])
        registry = {entry["id"]: entry for entry in manifest["known_gap_registry"]}
        for resolved in ("F2", "F3", "F8"):
            self.assertNotIn(resolved, registry)

    def test_v11_zero_drop_p2_layout_prefix_parity_and_manifest(self) -> None:
        self.assertEqual(OBS_VERSION_V11, "v11_zero_drop_p2")
        self.assertEqual(GLOBAL_TOKEN_DIM_V11, 252)
        self.assertEqual(GLOBAL_TOKEN_DIM_V11, GLOBAL_TOKEN_DIM_V10 + 7 + 34)
        self.assertEqual(V11_ROUND_USAGE_FEAT_DIM, 7)
        self.assertEqual(V11_LAST_TAROT_PLANET_DIM, 34)
        self.assertEqual(len(V11_TAROT_KEYS), 22)
        self.assertEqual(len(V11_PLANET_KEYS), 12)
        self.assertEqual(GROUP_DIMS_V11, GROUP_DIMS_V10)
        self.assertEqual(GROUP_FLAT_DIM_V11, GROUP_FLAT_DIM_V10)
        self.assertEqual(GROUP_FLAT_OFFSETS_V11, GROUP_FLAT_OFFSETS_V10)
        self.assertEqual(GROUP_FLAT_DIM_V11, 1497)
        self.assertEqual(
            group_flat_dim_for_version("v11_zero_drop_p2"), GROUP_FLAT_DIM_V11
        )
        self.assertEqual(group_dims_for_version("v11_zero_drop_p2"), GROUP_DIMS_V11)
        layout = obs_layout_for_version("v11_zero_drop_p2")
        self.assertEqual(layout.global_token_dim, 252)
        self.assertEqual(layout.group_flat_dim, 1497)
        self.assertEqual(layout.group_dims, GROUP_DIMS_V10)
        # No new token slots: 49 tokens preserved.
        self.assertEqual(layout.group_flat_offsets[-1], 1497)
        base = _base_snapshot()
        v10 = _decode_native(base, "v10_zero_drop")
        v11 = _decode_native(base, "v11_zero_drop_p2")
        self.assertEqual(len(v10["global"]), GLOBAL_TOKEN_DIM_V10)
        self.assertEqual(len(v11["global"]), GLOBAL_TOKEN_DIM_V11)
        self.assertEqual(
            b"".join(_struct.pack("<f", v) for v in v11["global"][:GLOBAL_TOKEN_DIM_V10]),
            b"".join(_struct.pack("<f", v) for v in v10["global"]),
        )
        self.assertEqual(v11["group_flat"], v10["group_flat"])
        self.assertEqual(v11["cat_ids"], v10["cat_ids"])
        self.assertEqual(v11["pad_mask"], v10["pad_mask"])
        self.assertEqual(len(v11["pad_mask"]), 49)
        self.assertEqual(len(v11["cat_ids"]), 48 * 7)
        # Prefix groups are bit-exact in float32 bit patterns.
        v11_group_bits = b"".join(_struct.pack("<f", v) for v in v11["group_flat"])
        v10_group_bits = b"".join(_struct.pack("<f", v) for v in v10["group_flat"])
        self.assertEqual(v11_group_bits, v10_group_bits)

        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        fields = {
            (entry["struct"], entry["field"]): entry
            for entry in manifest["schema_fields"]
        }
        for field in (
            "round_hands_played",
            "round_discards_used",
            "round_cash_out",
            "usage_tarot",
            "usage_planet",
            "usage_spectral",
            "usage_all",
        ):
            self.assertEqual(
                fields[("StateSnapshot", field)]["status"], "mapped", field
            )
            self.assertIsNone(fields[("StateSnapshot", field)]["f_tag"], field)
        registry = {entry["id"]: entry for entry in manifest["known_gap_registry"]}
        for resolved in ("F4", "F6", "F9", "F10", "F11", "F13", "F14", "F15"):
            self.assertNotIn(resolved, registry)

    def test_v10_negative_zero_bitwise_parity(self) -> None:
        base = _base_snapshot()
        direct_negative_zero_fields = (
            "mult",
            "h_mult",
            "h_dollars",
            "p_dollars",
            "t_mult",
            "t_chips",
            "h_size",
            "d_size",
            "extra_value",
            "perma_bonus",
            "bonus",
            "hands_played_at_create",
            "invis_rounds",
            "yorick_discards",
            "burnt_hand",
            "loyalty_remaining",
        )
        mutated = _mutate(
            base,
            lambda s: s["jokers"][0].update(
                {key: -0.0 for key in direct_negative_zero_fields}
            ),
        )
        py = encode_entity_tokens(mutated, obs_version="v10_zero_drop")
        native = _decode_native(mutated, "v10_zero_drop")
        py_flat = [
            float(value)
            for name in TOKEN_GROUPS
            for row in py["groups"][name]
            for value in row
        ]
        native_flat = [float(value) for value in native["group_flat"]]
        self.assertEqual(len(py_flat), len(native_flat))
        py_bits = b"".join(_struct.pack("<f", value) for value in py_flat)
        native_bits = b"".join(_struct.pack("<f", value) for value in native_flat)
        self.assertEqual(
            py_bits,
            native_bits,
            "v10 Rust/Python group token bits differ (including -0.0 sign bits)",
        )
        # Explicitly prove the negative-zero sign survived in a clamped slot.
        joker_off = int(GROUP_FLAT_OFFSETS_V10[1])
        self.assertEqual(
            _struct.pack("<f", py_flat[joker_off + 15]),
            _struct.pack("<f", -0.0),
        )

    def test_reroll_boss_schema_and_pointer_slot_alignment(self) -> None:
        self.assertIn("can_reroll_boss", REQUIRED_MASK_KEYS)
        self.assertIn("sellable_consumable_indices", REQUIRED_MASK_KEYS)
        lua = (
            REPO / "mods" / "balatro_fsd_bridge" / "BalatroFSD.lua"
        ).read_text(encoding="utf-8")
        self.assertIn("can_reroll_boss", lua)
        self.assertIn("sellable_consumable_indices", lua)
        base = _base_snapshot()
        mask = {
            "phase": "blind_select",
            "can_select_blind": True,
            "can_skip_blind": True,
            "can_reroll_boss": True,
            "can_play_hand": False,
            "can_discard": False,
            "hand_size": 0,
            "forced_hand_indices": [],
            "can_cash_out": False,
            "can_reroll": False,
            "can_next_round": False,
            "buyable_shop_indices": [],
            "redeemable_voucher_indices": [],
            "openable_booster_indices": [],
            "sellable_joker_indices": [],
            "sellable_consumable_indices": [],
            "usable_consumable_indices": [],
            "usable_consumable_choices": [],
            "buy_and_use_choices": [],
            "pickable_pack_indices": [],
            "pickable_pack_choices": [],
            "can_skip_pack": False,
            "legal_action_count": 3,
        }
        obs, amask = _native_module.encode_hybrid_obs_and_mask_json(
            json.dumps(base), json.dumps(mask), None, 36
        )
        self.assertEqual(len(obs), 769)
        self.assertTrue(amask[33], "native macro bit 33 must reflect can_reroll_boss")
        from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

        at_mask, ent_mask = _pointer_legal_masks(base, list(amask), mask)
        self.assertTrue(at_mask[16])
        # Zero-entity action types match Rust pointer.rs: entity mask stays all-false.
        self.assertFalse(any(ent_mask[16]))
        for static_type in (0, 1, 16):
            self.assertTrue(at_mask[static_type])
            self.assertFalse(any(ent_mask[static_type]), f"static type {static_type}")
        # All zero-entity static types stay entity-free even when every flag is legal.
        all_static_mask = dict(mask)
        all_static_mask.update(
            {
                "can_cash_out": True,
                "can_play_hand": True,
                "can_discard": True,
                "can_reroll": True,
                "can_next_round": True,
                "can_skip_pack": True,
            }
        )
        all_at, all_ent = _pointer_legal_masks(base, [False] * 36, all_static_mask)
        for static_type in (0, 1, 2, 3, 4, 9, 10, 12, 16):
            self.assertTrue(all_at[static_type])
            self.assertFalse(
                any(all_ent[static_type]), f"static type {static_type} must stay entity-free"
            )

    @unittest.skipUnless(HAS_NATIVE_PHYSICS, "native physics_summary required")
    def test_physics_summary_public_field_perturbations_and_f1_gating(self) -> None:
        base = _base_snapshot()
        self.assertGreaterEqual(_native_module.physics_summary_version(), 2)
        base_p = list(
            _native_module.physics_summary_json(json.dumps(base), json.dumps(_combat_hint()))
        )
        self.assertEqual(len(base_p), PHYSICS_SUMMARY_DIM)
        self.assertGreater(max(base_p[50:64]), 0.0)

        slot_cases: list[tuple[str, Callable[[dict[str, Any]], None], set[int]]] = [
            ("interest_amount", lambda s: s.update(interest_amount=5), {46}),
            ("rental_rate", lambda s: s.update(rental_rate=5), {47}),
            ("joker_rental", lambda s: s["jokers"][1].update(rental=False), {50, 52}),
            (
                "joker_perish_tally",
                lambda s: s["jokers"][1].update(perish_tally=1.0),
                {51, 54},
            ),
            ("no_interest", lambda s: s.update(no_interest=True), {56}),
            ("interest_cap", lambda s: s.update(interest_cap=50), {57}),
            ("free_rerolls", lambda s: s.update(free_rerolls=2), {58}),
            ("reroll_cost", lambda s: s.update(reroll_cost=9), {59}),
            ("shop_free", lambda s: s.update(shop_free=True), {60}),
            ("pack_choices", lambda s: s.update(pack_choices_left=2), {61}),
            ("hand_size", lambda s: s.update(hand_size=10), {62}),
            (
                "consumable_limit",
                lambda s: s.update(consumable_limit=4),
                {63},
            ),
            ("blind_mouth", lambda s: s["blind"].update(mouth_hand="Pair"), {44}),
            (
                "blind_eyes",
                lambda s: s["blind"].update(eye_hands=["Flush"]),
                {45},
            ),
        ]
        for name, mutator, expected_slots in slot_cases:
            mutated = _mutate(base, mutator)
            out = list(
                _native_module.physics_summary_json(
                    json.dumps(mutated), json.dumps(_combat_hint())
                )
            )
            diffs = {
                i for i, (a, b) in enumerate(zip(base_p, out, strict=True)) if a != b
            }
            self.assertTrue(
                diffs & expected_slots,
                f"{name}: expected physics_summary slot change in {expected_slots}, got {diffs}",
            )

        # F1 sealed: extract_snapshot emits round_* only while the matching joker is face-up
        # in Jokers/ShopJokers/PackCards (vendor player_view::round_cards). physics_summary
        # remains a pure StateSnapshot projection with dim 64 unchanged, so sealed no-joker
        # snapshots leave slots 33..42 zero.
        self.assertTrue(
            all(
                j["key"] not in ("j_idol", "j_mail", "j_ancient", "j_castle")
                for j in base["jokers"]
            ),
            "base snapshot must not contain a relevant joker",
        )
        self.assertEqual(base_p[33:43], [0.0] * 10)

        # Face-down relevant joker is represented in StateSnapshot as the hidden sentinel with
        # round_* = None; absent or face-down jokers both keep F1 slots zero.
        hidden = _mutate(
            base,
            lambda s: s["jokers"].append(
                _joker_item(10, "hidden", name="Hidden Joker")
            ),
        )
        hidden_out = list(
            _native_module.physics_summary_json(
                json.dumps(hidden), json.dumps(_combat_hint())
            )
        )
        self.assertEqual(hidden_out[33:43], [0.0] * 10)

        f1_cases: list[
            tuple[str, dict[str, Any], str, dict[str, Any], dict[str, Any], set[int]]
        ] = [
            (
                "idol",
                _joker_item(10, "j_idol", name="The Idol"),
                "j_idol",
                {"round_idol_suit": "Hearts", "round_idol_rank": "Ace"},
                {"round_idol_suit": "Spades", "round_idol_rank": "King"},
                {33, 34, 35, 36},
            ),
            (
                "mail",
                _joker_item(10, "j_mail", name="Mail-In Rebate"),
                "j_mail",
                {"round_mail_rank": "10"},
                {"round_mail_rank": "Ace"},
                {37, 38},
            ),
            (
                "ancient",
                _joker_item(10, "j_ancient", name="Ancient Joker"),
                "j_ancient",
                {"round_ancient_suit": "Spades"},
                {"round_ancient_suit": "Hearts"},
                {39, 40},
            ),
            (
                "castle",
                _joker_item(10, "j_castle", name="Castle"),
                "j_castle",
                {"round_castle_suit": "Clubs"},
                {"round_castle_suit": "Diamonds"},
                {41, 42},
            ),
        ]
        for name, joker, joker_key, fields, alt_fields, expected_slots in f1_cases:
            visible = _mutate(
                base,
                lambda s, joker=joker, fields=fields: (
                    s["jokers"].append(dict(joker)),
                    s.update(fields),
                ),
            )
            visible_out = list(
                _native_module.physics_summary_json(
                    json.dumps(visible), json.dumps(_combat_hint())
                )
            )
            f1_diffs = {
                i for i in range(33, 43) if visible_out[i] != base_p[i]
            }
            self.assertEqual(
                f1_diffs,
                expected_slots,
                f"{name}: face-up {joker_key} must activate only its round-card slots",
            )
            valid_slots = {i for i in expected_slots if i % 2 == 1}
            id_slots = expected_slots - valid_slots
            for i in valid_slots:
                self.assertEqual(visible_out[i], 1.0)
            for i in id_slots:
                self.assertGreater(visible_out[i], 0.0)

            # Changing the public round value while the joker is face-up changes only the id
            # slot, not the valid bit.
            alt = _mutate(visible, lambda s, alt_fields=alt_fields: s.update(alt_fields))
            alt_out = list(
                _native_module.physics_summary_json(
                    json.dumps(alt), json.dumps(_combat_hint())
                )
            )
            self.assertEqual(
                {i for i in expected_slots if alt_out[i] != visible_out[i]},
                id_slots,
                f"{name}: public value change must move only round-card id slots",
            )

        # H3 economy/blind/joker-group slots are active under native build.
        combat_off = list(_native_module.physics_summary_json(json.dumps(base), None))
        diffs = {
            i
            for i, (a, b) in enumerate(zip(combat_off, base_p, strict=True))
            if a != b
        }
        self.assertTrue(diffs & {3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16})
        no_jokers = _mutate(base, lambda s: s.update(jokers=[]))
        no_jokers_out = list(
            _native_module.physics_summary_json(
                json.dumps(no_jokers), json.dumps(_combat_hint())
            )
        )
        joker_diffs = {
            i
            for i, (a, b) in enumerate(zip(no_jokers_out, base_p, strict=True))
            if a != b
        }
        self.assertTrue(joker_diffs & {22, 23, 24, 25})

    def test_f2_joker_internal_fields_observed(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base, "v10_zero_drop")
        fields: dict[str, Any] = {
            "mult": 5.0,
            "h_mult": 9.0,
            "h_x_mult": 2.0,
            "h_dollars": 3.0,
            "p_dollars": 4.0,
            "t_mult": 6.0,
            "t_chips": 40.0,
            "x_mult": 2.0,
            "h_size": 2.0,
            "d_size": 2.0,
            "extra_value": 7.0,
            "perma_bonus": 11.0,
            "bonus": 15.0,
            "hands_played_at_create": 8.0,
            "extra": 5.0,
            "forced_selection": True,
            "invis_rounds": 1.0,
            "caino_xmult": 2.0,
            "yorick_discards": 5.0,
            "burnt_hand": 1.0,
            "loyalty_remaining": 2.0,
            "to_do_poker_hand": "Flush",
            "couponed": True,
            "played_this_ante": True,
            "perma_debuff": True,
            "queue_negative_removal": True,
        }
        for key, value in fields.items():
            mutated = _mutate(
                base, lambda s, key=key, value=value: s["jokers"][0].update({key: value})
            )
            after = _decode_native(mutated, "v10_zero_drop")
            self.assertTrue(
                _changed(before, after),
                f"F2: joker public ability field {key!r} did not change v10 tokens",
            )
        mutated = _mutate(base, lambda s: s["jokers"][0].update(fields))
        after = _decode_native(mutated, "v10_zero_drop")
        py_after = encode_entity_tokens(mutated, obs_version="v10_zero_drop")
        self.assertTrue(_changed(before, after))
        joker_before = before["groups"]["jokers"][0]
        joker_after = after["groups"]["jokers"][0]
        self.assertEqual(len(joker_before), GROUP_DIMS_V10["jokers"])
        self.assertEqual(
            len(joker_after), 15 + JOKER_ABILITY_FEAT_DIM
        )
        # Appended ability block starts at index 15; h_mult 9/30 = 0.3 at 15+1.
        self.assertEqual(joker_before[15:], [0.0] * JOKER_ABILITY_FEAT_DIM)
        self.assertAlmostEqual(joker_after[16], 9.0 / 30.0, places=5)
        self.assertEqual(joker_after[15 + 20], 1.0)  # to_do_poker_hand valid
        self.assertEqual(joker_after[15 + 22], 1.0)  # couponed
        self.assertEqual(joker_after[15 + 27], 1.0)  # extra present
        self._assert_f32_close(
            py_after["groups"]["jokers"][0][15:],
            joker_after[15:],
        )

    def test_f3_pack_joker_functional_stats_observed(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base, "v10_zero_drop")
        py_before = encode_entity_tokens(base, obs_version="v10_zero_drop")
        mutated = _mutate(
            base,
            lambda s: s["pack_cards"][0].update(
                {
                    "chips_val": 90.0,
                    "mult_val": 25.0,
                    "x_mult_val": 2.5,
                    "is_scaling": True,
                    "scaling_counter": 11.0,
                }
            ),
        )
        after = _decode_native(mutated, "v10_zero_drop")
        py_after = encode_entity_tokens(mutated, obs_version="v10_zero_drop")
        self.assertTrue(_changed(before, after))
        self.assertNotEqual(py_before, py_after)
        pack_before = before["groups"]["pack"][0]
        pack_after = after["groups"]["pack"][0]
        self.assertEqual(
            len(pack_after), 15 + PACK_JOKER_FUNC_FEAT_DIM + JOKER_ABILITY_FEAT_DIM
        )
        self.assertAlmostEqual(pack_before[16], 4.0 / 30.0, places=5)
        self.assertEqual(pack_before[18], 0.0)
        self.assertAlmostEqual(pack_after[15], 90.0 / 100.0, places=5)
        self.assertAlmostEqual(pack_after[16], 25.0 / 30.0, places=5)
        self.assertEqual(pack_after[18], 1.0)
        self.assertAlmostEqual(pack_after[19], 0.621, places=3)
        # Rust native and Python mirror are bit-identical on the appended v10 block.
        self._assert_f32_close(
            py_after["groups"]["pack"][0][15:], pack_after[15:]
        )

    def test_f4_consumable_edition_explicit_exclude(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base)
        py_before = encode_entity_tokens(base, obs_version="v8_physics")
        mutated = _mutate(
            base,
            lambda s: s["consumables"][0].update({"edition": "foil"}),
        )
        after = _decode_native(mutated)
        py_after = encode_entity_tokens(mutated, obs_version="v8_physics")
        self.assertTrue(not _changed(before, after) and py_before == py_after)
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn(
            "F4", {e["id"] for e in manifest["known_gap_registry"]}
        )
        explicit = {e["id"]: e for e in manifest["explicit_exclude_registry"]}
        self.assertEqual(explicit["F4"]["status"], "intentional_omit")
        entries = {e["path"]: e for e in manifest["player_view_leaves"]}
        self.assertEqual(entries["consumables[].edition"]["status"], "intentional_omit")
        self.assertIsNone(entries["consumables[].edition"]["f_tag"])
        self.assertIn("F4", entries["consumables[].edition"]["note"])

    def test_f5_slot_cap_truncation_known_gap(self) -> None:
        base = _base_snapshot()
        # (group name, group index in truncation vector, entity list key, new item builder)
        builders: dict[str, tuple[int, Callable[[int], dict[str, Any]]]] = {
            "hand": (
                0,
                lambda i: {
                    "index": 100 + i,
                    "sort_id": 9000 + i,
                    "rank": "Ace",
                    "suit": "Spades",
                    "enhancement": None,
                    "edition": "foil",
                    "seal": "Red",
                    "debuffed": False,
                    "forced_selection": False,
                    "base_chips": 40.0 + float(i),
                },
            ),
            "jokers": (
                1,
                lambda i: _joker_item(
                    100 + i,
                    "j_blue_joker",
                    chips_val=40.0 + float(i),
                    mult_val=9.0,
                ),
            ),
            "consumables": (
                2,
                lambda i: _consumable_item(
                    100 + i, "c_strength", "Strength", "Tarot", 3 + i
                ),
            ),
            "shop": (
                3,
                lambda i: _shop_item(
                    100 + i,
                    "j_joker",
                    "Joker",
                    "Joker",
                    cost=5 + i,
                    mult_val=10.0 + float(i),
                ),
            ),
            "pack": (
                4,
                lambda i: _shop_item(
                    100 + i,
                    "H_2" if i % 2 else "j_greedy_joker",
                    "Pack Card",
                    "Default" if i % 2 else "Joker",
                    cost=2,
                    rank="2" if i % 2 else None,
                    suit="Hearts" if i % 2 else None,
                    base_chips=2.0 if i % 2 else 0.0,
                    is_playing_card=bool(i % 2),
                ),
            ),
        }
        snapshot_keys = {
            "hand": "hand",
            "jokers": "jokers",
            "consumables": "consumables",
            "shop": "shop_items",
            "pack": "pack_cards",
        }
        for group, (trunc_idx, builder) in builders.items():
            cap = GROUP_MAX_SLOTS[group]
            at_cap = copy.deepcopy(base)
            if group == "shop":
                at_cap["shop_items"] = [builder(i) for i in range(cap)]
                at_cap["shop_vouchers"] = []
                at_cap["shop_boosters"] = []
            else:
                at_cap[snapshot_keys[group]] = [builder(i) for i in range(cap)]
            if group == "jokers":
                at_cap["joker_limit"] = max(at_cap["joker_limit"], cap + 1)
            if group == "consumables":
                at_cap["consumable_limit"] = max(at_cap["consumable_limit"], cap + 1)
            over_cap = copy.deepcopy(at_cap)
            if group == "shop":
                over_cap["shop_items"] = [builder(i) for i in range(cap + 1)]
            else:
                over_cap[snapshot_keys[group]] = [builder(i) for i in range(cap + 1)]
            enc_cap = _decode_native(at_cap)
            enc_over = _decode_native(over_cap)
            self.assertEqual(enc_over["trunc"][trunc_idx], 1)
            self.assertEqual(enc_cap["trunc"][trunc_idx], 0)
            same_entity_tokens = all(
                enc_cap[key] == enc_over[key]
                for key in ("group_flat", "cat_ids", "pad_mask")
            )
            self._assert_known_gap(
                "F5",
                same_entity_tokens,
                f"{group}: cap={cap} silently drops the {cap + 1}th entity from entity "
                "features/cats/pad (global count scalars may still move)",
            )

    def test_f6_round_usage_fields_mapped_in_v11(self) -> None:
        base = _base_snapshot()
        v10_before = _decode_native(base, "v10_zero_drop")
        v11_before = _decode_native(base, "v11_zero_drop_p2")
        self.assertEqual(len(v11_before["global"]), GLOBAL_TOKEN_DIM_V11)
        self.assertEqual(v11_before["global"][:GLOBAL_TOKEN_DIM_V10], v10_before["global"])
        f6_fields: tuple[tuple[str, Any, int, float], ...] = (
            ("round_hands_played", 5, 211, 5.0 / 8.0),
            ("round_discards_used", 3, 212, 3.0 / 6.0),
            ("round_cash_out", 12.0, 213, math.log1p(12.0) / 4.0),
            ("usage_tarot", 1, 214, math.log1p(1.0) / 4.0),
            ("usage_planet", 2, 215, math.log1p(2.0) / 4.0),
            ("usage_spectral", 3, 216, math.log1p(3.0) / 4.0),
            ("usage_all", 6, 217, math.log1p(6.0) / 4.0),
        )
        for field_name, value, idx, expected in f6_fields:
            mutated = _mutate(
                base,
                lambda s, f=field_name, v=value: s.update({f: v}),
            )
            v10_after = _decode_native(mutated, "v10_zero_drop")
            v11_after = _decode_native(mutated, "v11_zero_drop_p2")
            self.assertEqual(v10_before["global"], v10_after["global"], field_name)
            self.assertEqual(
                v11_before["global"][:GLOBAL_TOKEN_DIM_V10],
                v11_after["global"][:GLOBAL_TOKEN_DIM_V10],
                field_name,
            )
            self.assertAlmostEqual(
                v11_after["global"][idx], expected, places=5, msg=field_name
            )
            for other in range(211, 218):
                if other != idx:
                    self.assertEqual(v11_after["global"][other], 0.0, field_name)
            py = encode_entity_tokens(mutated, obs_version="v11_zero_drop_p2")
            self._assert_f32_close(py["global"], v11_after["global"])

        # Saturation bounds are bounded to [0,2] / [0,3].
        saturated = _mutate(
            base,
            lambda s: s.update(
                {
                    "round_hands_played": 99,
                    "round_discards_used": 99,
                    "round_cash_out": 1.0e9,
                    "usage_all": 1_000_000,
                }
            ),
        )
        enc_sat = _decode_native(saturated, "v11_zero_drop_p2")
        self.assertEqual(enc_sat["global"][211], 2.0)
        self.assertEqual(enc_sat["global"][212], 2.0)
        self.assertEqual(enc_sat["global"][213], 3.0)
        self.assertEqual(enc_sat["global"][217], 3.0)

        # Remaining F6 PlayerView-only fields stay intentionally ignored.
        def mutate_legacy(s: dict[str, Any]) -> None:
            s.update(
                {
                    "challenge": "c_omelette_1",
                    "win_ante": 8,
                    "discount_percent": 25,
                    "inflation": 2,
                    "probabilities_normal": 2,
                    "last_hand_played": "Flush",
                    "boss_rerolled": True,
                    "last_score": {"hand_type": "Flush", "chips": 10, "mult": 2},
                    "last_play": {"hand": "Flush", "played": [1, 2]},
                }
            )
            s["blind"].update({"mult": 2.0, "dollars": 3.0})
            s["poker_hands"][0]["visible"] = False

        ignored = _decode_native(_mutate(base, mutate_legacy), "v11_zero_drop_p2")
        self.assertEqual(v11_before["global"], ignored["global"])
        self.assertEqual(v11_before["group_flat"], ignored["group_flat"])

        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        entries = {entry["path"]: entry for entry in manifest["player_view_leaves"]}
        for path in (
            "current_round.hands_played",
            "current_round.discards_used",
            "current_round.cash_out",
            "consumable_usage.*",
        ):
            self.assertEqual(entries[path]["status"], "mapped", path)
            self.assertIsNone(entries[path]["f_tag"])
        for path in (
            "run.challenge",
            "blind.mult",
            "pack.kind",
            "hands.*.visible",
            "last_score",
            "last_play",
        ):
            self.assertEqual(entries[path]["status"], "intentional_omit")
            self.assertIsNone(entries[path]["f_tag"])
        fields = {
            (entry["struct"], entry["field"]): entry
            for entry in manifest["schema_fields"]
        }
        for field_name in (
            "round_hands_played",
            "round_discards_used",
            "round_cash_out",
            "usage_tarot",
            "usage_planet",
            "usage_spectral",
            "usage_all",
        ):
            self.assertEqual(
                fields[("StateSnapshot", field_name)]["status"], "mapped"
            )
            self.assertIsNone(fields[("StateSnapshot", field_name)]["f_tag"])
        self.assertNotIn(
            "F6", {e["id"] for e in manifest["known_gap_registry"]}
        )
        self.assertNotIn(
            "F6", {e["id"] for e in manifest["explicit_exclude_registry"]}
        )

    def test_f7_deck_and_discard_composition_known_gap(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base)
        mutated = _mutate(
            base,
            lambda s: s.update(
                {
                    "deck_cards": [
                        {"key": "S_A", "remaining": True},
                        {"key": "H_K", "remaining": False},
                    ],
                    "discard": [{"key": "C_2"}],
                    "discard_size": 5,
                }
            ),
        )
        after = _decode_native(mutated)
        self._assert_known_gap(
            "F7",
            not _changed(before, after),
            "deck/discard card-level composition is not part of StateSnapshot",
        )

    def test_f8_orbital_hand_observed(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base, "v10_zero_drop")
        py_before = encode_entity_tokens(base, obs_version="v10_zero_drop")
        for key, hand in (
            ("orbital_hand_small", "Flush"),
            ("orbital_hand_big", "Pair"),
            ("orbital_hand_boss", "High Card"),
        ):
            mutated = _mutate(base, lambda s, key=key, hand=hand: s.update({key: hand}))
            after = _decode_native(mutated, "v10_zero_drop")
            py_after = encode_entity_tokens(mutated, obs_version="v10_zero_drop")
            self.assertTrue(
                _changed(before, after),
                f"F8: {key} did not change v10 tokens",
            )
            self.assertNotEqual(py_before, py_after)
        mutated = _mutate(
            base,
            lambda s: s.update(
                {
                    "orbital_hand_small": "Flush",
                    "orbital_hand_big": "Pair",
                    "orbital_hand_boss": "High Card",
                }
            ),
        )
        after = _decode_native(mutated, "v10_zero_drop")
        py_after = encode_entity_tokens(mutated, obs_version="v10_zero_drop")
        boss_before = before["groups"]["boss"][0]
        boss_after = after["groups"]["boss"][0]
        self.assertEqual(len(boss_after), 75 + BOSS_ORBITAL_FEAT_DIM)
        self.assertEqual(boss_before[75:], [0.0] * BOSS_ORBITAL_FEAT_DIM)
        self.assertAlmostEqual(boss_after[75], 7.0 / 12.0, places=5)
        self.assertAlmostEqual(boss_after[76], 11.0 / 12.0, places=5)
        self.assertAlmostEqual(boss_after[77], 1.0, places=5)
        self._assert_f32_close(
            py_after["groups"]["boss"][0][75:], boss_after[75:]
        )

    def test_f9_card_meta_loss_explicit_exclude(self) -> None:
        base = _base_snapshot()
        before = _decode_native(base)
        mutated = _mutate(
            base,
            lambda s: s["hand"][0].update(
                {
                    "sort_id": 99999,
                    "index": 7,
                    "cost": 5,
                    "sell_cost": 7,
                    "perma_bonus": 11.0,
                }
            ),
        )
        after = _decode_native(mutated)
        self.assertTrue(not _changed(before, after))
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn(
            "F9", {e["id"] for e in manifest["known_gap_registry"]}
        )
        explicit = {e["id"]: e for e in manifest["explicit_exclude_registry"]}
        self.assertEqual(explicit["F9"]["status"], "intentional_omit")
        f9_paths = [
            entry
            for entry in manifest["player_view_leaves"]
            if str(entry.get("note", "")).startswith("F9")
        ]
        self.assertTrue(f9_paths)
        for entry in f9_paths:
            self.assertEqual(entry["status"], "intentional_omit", entry["path"])
            self.assertIsNone(entry["f_tag"], entry["path"])
            self.assertIn("F9", entry["note"], entry["path"])

    def test_f10_last_tarot_planet_one_hot_v11(self) -> None:
        base = _base_snapshot()
        base["last_tarot_planet"] = "c_pluto"
        enc_pluto = _decode_native(base, "v10_zero_drop")
        enc_jupiter = _decode_native(
            _mutate(base, lambda s: s.update(last_tarot_planet="c_jupiter")),
            "v10_zero_drop",
        )
        self.assertEqual(enc_pluto["global"][176], 1.0)
        self.assertEqual(enc_jupiter["global"][176], 1.0)
        self.assertEqual(enc_pluto, enc_jupiter)
        self.assertEqual(len(V11_LAST_TAROT_PLANET_KEYS), 34)
        self.assertEqual(len(V11_TAROT_KEYS), 22)
        self.assertEqual(len(V11_PLANET_KEYS), 12)
        self.assertEqual(V11_LAST_TAROT_PLANET_DIM, 34)
        onehot_start = GLOBAL_TOKEN_DIM_V10 + V11_ROUND_USAGE_FEAT_DIM
        self.assertEqual(onehot_start + V11_LAST_TAROT_PLANET_DIM, GLOBAL_TOKEN_DIM_V11)
        enc_v11_pluto = _decode_native(base, "v11_zero_drop_p2")
        self.assertEqual(len(enc_v11_pluto["global"]), GLOBAL_TOKEN_DIM_V11)
        self.assertEqual(
            enc_v11_pluto["global"][:GLOBAL_TOKEN_DIM_V10], enc_pluto["global"]
        )
        self.assertEqual(
            enc_v11_pluto["group_flat"], enc_pluto["group_flat"]
        )
        self.assertEqual(enc_v11_pluto["cat_ids"], enc_pluto["cat_ids"])
        self.assertEqual(enc_v11_pluto["pad_mask"], enc_pluto["pad_mask"])
        for idx, key in enumerate(V11_LAST_TAROT_PLANET_KEYS):
            mutated = _mutate(
                base, lambda s, k=key: s.update(last_tarot_planet=k)
            )
            enc = _decode_native(mutated, "v11_zero_drop_p2")
            self.assertEqual(enc["global"][176], 1.0, key)
            self.assertEqual(
                enc["global"][:GLOBAL_TOKEN_DIM_V10],
                enc_pluto["global"],
                key,
            )
            expected = [
                1.0 if j == idx else 0.0
                for j in range(V11_LAST_TAROT_PLANET_DIM)
            ]
            self._assert_f32_close(
                enc["global"][onehot_start : onehot_start + V11_LAST_TAROT_PLANET_DIM],
                expected,
            )
            py = encode_entity_tokens(mutated, obs_version="v11_zero_drop_p2")
            self._assert_f32_close(py["global"], enc["global"])
        enc_none = _decode_native(
            _mutate(base, lambda s: s.update(last_tarot_planet=None)),
            "v11_zero_drop_p2",
        )
        self.assertEqual(enc_none["global"][176], 0.0)
        self.assertEqual(
            enc_none["global"][onehot_start : onehot_start + V11_LAST_TAROT_PLANET_DIM],
            [0.0] * V11_LAST_TAROT_PLANET_DIM,
        )
        # Non Tarot/Planet keys (e.g. Spectral) keep g[176] but leave one-hot zero.
        spectral = _decode_native(
            _mutate(base, lambda s: s.update(last_tarot_planet="c_soul")),
            "v11_zero_drop_p2",
        )
        self.assertEqual(spectral["global"][176], 1.0)
        self.assertEqual(
            spectral["global"][onehot_start : onehot_start + V11_LAST_TAROT_PLANET_DIM],
            [0.0] * V11_LAST_TAROT_PLANET_DIM,
        )
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn(
            "F10", {e["id"] for e in manifest["known_gap_registry"]}
        )
        entries = {e["path"]: e for e in manifest["player_view_leaves"]}
        self.assertEqual(entries["game.last_tarot_planet"]["status"], "mapped")
        self.assertIsNone(entries["game.last_tarot_planet"]["f_tag"])

    def test_f11_version_global_mask_explicit_exclude(self) -> None:
        base = _base_snapshot()
        mutated = _mutate(
            base,
            lambda s: s.update(
                {
                    "money_per_hand": 3,
                    "money_per_discard": 2,
                    "spectral_rate": 1.0,
                }
            ),
        )
        for version in ("v7", "v8_physics"):
            self.assertFalse(
                _changed(
                    _decode_native(base, version), _decode_native(mutated, version)
                ),
                f"{version} deliberately keeps frozen legacy global layout",
            )
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        self.assertNotIn(
            "F11", {e["id"] for e in manifest["known_gap_registry"]}
        )
        explicit = {e["id"]: e for e in manifest["explicit_exclude_registry"]}
        self.assertEqual(explicit["F11"]["status"], "mapped")
        for version in ("v9_all_deck", "v10_zero_drop", "v11_zero_drop_p2"):
            self.assertTrue(
                _changed(
                    _decode_native(base, version), _decode_native(mutated, version)
                ),
                version,
            )
        enc_v9_before = _decode_native(base, "v9_all_deck")
        enc_v9_after = _decode_native(mutated, "v9_all_deck")
        self.assertTrue(_changed(enc_v9_before, enc_v9_after))
        ante_mutated = _mutate(base, lambda s: s.update(ante_scaling=3.0))
        self.assertNotEqual(
            _decode_native(base, "v9_all_deck")["global"][206],
            _decode_native(ante_mutated, "v9_all_deck")["global"][206],
        )
        self.assertEqual(
            len(enc_v9_before["global"]),
            GLOBAL_TOKEN_DIM_V9,
        )
        self.assertEqual(GLOBAL_TOKEN_DIM, 186)
        self.assertEqual(GLOBAL_TOKEN_DIM_V8, 190)

    def test_f12_numeric_clamp_known_gap(self) -> None:
        base = _base_snapshot()
        base["dollars"] = 100
        high = _mutate(base, lambda s: s.update(dollars=200))
        enc_base = _decode_native(base)
        enc_high = _decode_native(high)
        self._assert_known_gap(
            "F12",
            not _changed(enc_base, enc_high),
            "dollars 100 and 200 both saturate global dollars and interest/spendable features",
        )
        base_card = _base_snapshot()
        base_card["hand"][0]["base_chips"] = 60.0
        card_high = _mutate(
            base_card, lambda s: s["hand"][0].update(base_chips=150.0)
        )
        self._assert_known_gap(
            "F12",
            not _changed(_decode_native(base_card), _decode_native(card_high)),
            "hand card base_chips clamps to 1.0 at >=50",
        )

    def test_f14_lua_required_subset_explicit_exclude(self) -> None:
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        state_fields = {
            entry["field"]
            for entry in manifest["schema_fields"]
            if entry["struct"] == "StateSnapshot"
        }
        self.assertTrue(state_fields > REQUIRED_SNAPSHOT_KEYS)
        self.assertIn("round_idol_suit", state_fields)
        self.assertNotIn("round_idol_suit", REQUIRED_SNAPSHOT_KEYS)
        self.assertNotIn(
            "F14", {e["id"] for e in manifest["known_gap_registry"]}
        )
        explicit = {e["id"]: e for e in manifest["explicit_exclude_registry"]}
        self.assertEqual(explicit["F14"]["status"], "intentional_omit")
        self.assertGreater(len(state_fields - set(REQUIRED_SNAPSHOT_KEYS)), 0)

    def test_f15_deck_remaining_mismatch_explicit_exclude(self) -> None:
        manifest = json.loads(PUBLIC_FIELD_MANIFEST.read_text(encoding="utf-8"))
        entries = {entry["path"]: entry for entry in manifest["player_view_leaves"]}
        self.assertEqual(entries["deck[].remaining"]["status"], "intentional_omit")
        self.assertIsNone(entries["deck[].remaining"]["f_tag"])
        self.assertIn("F15", entries["deck[].remaining"]["note"])
        self.assertNotIn(
            "F15", {e["id"] for e in manifest["known_gap_registry"]}
        )
        explicit = {e["id"]: e for e in manifest["explicit_exclude_registry"]}
        self.assertEqual(explicit["F15"]["status"], "intentional_omit")
        base = _base_snapshot()
        before = _decode_native(base)
        mutated = _mutate(
            base,
            lambda s: s.update(
                {"deck": [{"key": "S_A", "remaining": True}, {"key": "H_K", "remaining": False}]}
            ),
        )
        self.assertTrue(not _changed(before, _decode_native(mutated)))

    def test_f16_tag_slot_attribution_and_duplicates_known_gap(self) -> None:
        base = _base_snapshot()
        base["held_tags"] = ["tag_double"]
        base["blind_tags"] = ["tag_skip", "tag_investment"]
        enc_single = _decode_native(base)
        enc_dup = _decode_native(
            _mutate(
                base,
                lambda s: s.update(held_tags=["tag_double", "tag_double"]),
            )
        )
        # Tags token is multi-hot set-like: duplicate held tags collapse; global count differs.
        self.assertEqual(enc_single["groups"]["tags"], enc_dup["groups"]["tags"])
        self.assertNotEqual(enc_single["global"], enc_dup["global"])
        enc_swapped = _decode_native(
            _mutate(
                base,
                lambda s: s.update(blind_tags=["tag_investment", "tag_skip"]),
            )
        )
        self.assertEqual(enc_single["groups"]["tags"], enc_swapped["groups"]["tags"])
        self.assertNotEqual(enc_single["global"], enc_swapped["global"])
        self._assert_known_gap(
            "F16",
            True,
            "tags token collapses duplicates and Small/Big slot attribution; global keeps "
            "only count and per-slot tag ids",
        )

    def test_f17_scaling_joker_key_and_counter_mixing_known_gap(self) -> None:
        base = _base_snapshot()
        joker_before = _decode_native(base)["groups"]["jokers"]
        # Flat JokerView fields are what the encoder consumes.
        flipped = _mutate(
            base,
            lambda s: s["jokers"][0].update(
                {"is_scaling": False, "scaling_counter": 3.0}
            ),
        )
        self.assertNotEqual(joker_before, _decode_native(flipped)["groups"]["jokers"])
        # Raw ability fields (which extract.rs mixes into scaling_counter by key list) are
        # not represented in StateSnapshot and do not affect encoding.
        raw_ability = _mutate(
            base,
            lambda s: s["jokers"][0].update(
                {"ability": {"mult": 99.0, "x_mult": 5.0, "t_chips": 40.0}}
            ),
        )
        raw_after = _decode_native(raw_ability)
        self.assertEqual(joker_before, raw_after["groups"]["jokers"])
        # Key change alone does not reclassify is_scaling/scaling_counter; only item id changes.
        key_swapped = _mutate(
            base,
            lambda s: s["jokers"][0].update(key="j_blue_joker"),
        )
        enc_swapped = _decode_native(key_swapped)
        self.assertEqual(
            _decode_native(base)["groups"]["jokers"][0],
            enc_swapped["groups"]["jokers"][0],
        )
        self._assert_known_gap(
            "F17",
            joker_before == raw_after["groups"]["jokers"],
            "scaling key list/counter selection is an upstream extraction heuristic; token "
            "encoder only consumes flat is_scaling/scaling_counter and ignores raw ability",
        )

    @unittest.skipUnless(HAS_NATIVE_PHYSICS, "native physics_summary required")
    def test_dead_slot_corpus_scan(self) -> None:
        corpus = _dead_slot_corpus()
        combat = _combat_hint()
        boss_impact = _boss_impact_hint()
        physics = _physics_hint()

        def assert_dead(
            label: str,
            dead: dict[int, str],
            allow: dict[int, str],
        ) -> None:
            expected = set(allow)
            actual = set(dead)
            unexpected = sorted(actual - expected)
            stale = sorted(expected - actual)
            self.assertFalse(
                unexpected,
                f"{label}: unexpected always-zero feature slots (add explicit F13 allowlist "
                f"or activate corpus): {unexpected}",
            )
            self.assertFalse(
                stale,
                f"{label}: allowlisted dead slots are no longer always zero: {stale}",
            )
            for idx in actual:
                self.assertEqual(allow[idx], dead[idx])
                tag = dead[idx]
                self.assertIn(tag, EXPLICIT_EXCLUDE_ALLOWLIST)
                self.assertTrue(
                    tag == "F13"
                    or tag in KNOWN_GAP_ALLOWLIST,
                    f"unexpected dead-slot tag {tag}",
                )

        for version in (
            "v7",
            "v8_physics",
            "v9_all_deck",
            "v10_zero_drop",
            "v11_zero_drop_p2",
        ):
            dims = group_dims_for_version(version)
            global_dead: dict[int, str] = {}
            group_dead: dict[str, dict[int, str]] = {}
            encoded = [
                _decode_native(
                    snap,
                    version,
                    combat=combat,
                    boss_impact=boss_impact,
                    physics=physics,
                )
                for snap in corpus
            ]
            gdim = len(encoded[0]["global"])
            for idx in range(gdim):
                if all(enc["global"][idx] == 0.0 for enc in encoded):
                    global_dead[idx] = "F13"
            assert_dead(
                f"{version}.global",
                global_dead,
                DEAD_SLOT_ALLOWLIST[version]["global"],
            )
            for name in TOKEN_GROUPS:
                width = int(dims[name])
                dead: dict[int, str] = {}
                for idx in range(width):
                    if all(
                        row[idx] == 0.0
                        for enc in encoded
                        for row in enc["groups"][name]
                    ):
                        dead[idx] = "F13"
                group_dead[name] = dead
                assert_dead(
                    f"{version}.groups.{name}",
                    dead,
                    DEAD_SLOT_ALLOWLIST[version]["groups"].get(name, {}),
                )

        # Native physics_summary_json dead slots (default empty PlaySubsets/ProbePhysicsDetail).
        physics_outputs = [
            list(_native_module.physics_summary_json(json.dumps(snap), json.dumps(combat)))
            for snap in corpus
        ]
        physics_dead = {
            idx: "F13"
            for idx in range(PHYSICS_SUMMARY_DIM)
            if all(out[idx] == 0.0 for out in physics_outputs)
        }
        assert_dead(
            "physics_summary",
            physics_dead,
            DEAD_SLOT_ALLOWLIST["physics_summary"]["physics"],
        )

    @unittest.skipUnless(
        HAS_NATIVE_ARENA and HAS_NUMPY, "native eval arena and numpy required"
    )
    def test_f24_pointer_mask_native_parity_and_shop_overflow_aligned(self) -> None:
        self.assertTrue(HAS_NUMPY, "numpy required for native pointer mask buffers")
        self.assertTrue(HAS_NATIVE_ARENA, "NativeEvalArena required")
        from balatro_fsd.card_targets import build_pointer_card_metadata
        from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

        native = _native_module
        assert native is not None
        arena = native.NativeEvalArena(
            n_games=1,
            seed_prefix="DIAG_PROBE_W_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=500,
            num_macro_actions=36,
            stop_on_win=False,
            obs_version="v7",
            deck="b_red",
        )
        seed = arena.active_seeds()[0]

        def read_masks() -> tuple[int, list[list[bool]], dict[str, list[int]], list[int]]:
            atm = np.empty((1,), dtype=np.uint32)
            entm = np.empty((1, 17), dtype=np.uint64)
            ca = np.zeros((1, 9), dtype=np.uint8)
            cmin = np.zeros((1, 9), dtype=np.uint8)
            cmax = np.zeros((1, 9), dtype=np.uint8)
            callow = np.zeros((1, 9), dtype=np.uint32)
            cforce = np.zeros((1, 9), dtype=np.uint32)
            arena.write_pointer_mask_batch_into(atm, entm, ca, cmin, cmax, callow, cforce)
            ent = [
                [bool((int(entm[0, at]) >> slot) & 1) for slot in range(49)]
                for at in range(17)
            ]
            card = {
                "card_active": [int(v) for v in ca[0]],
                "card_min": [int(v) for v in cmin[0]],
                "card_max": [int(v) for v in cmax[0]],
                "card_allowed": [int(v) for v in callow[0]],
                "card_forced": [int(v) for v in cforce[0]],
            }
            return int(atm[0]), ent, card, [int(v) for v in entm[0]]

        def read_macro_mask() -> list[bool]:
            obs = np.empty((1, 769), dtype=np.float32)
            mask = np.empty((1, 36), dtype=np.uint8)
            k = int(arena.write_batch_into(obs, mask))
            self.assertEqual(k, 1)
            return [bool(v) for v in mask[0]]

        def check_state(label: str, actions: list[int]) -> None:
            snap_payload = json.loads(
                arena.replay_pointer_actions_json(
                    seed,
                    actions,
                    [0] * len(actions),
                    [0] * len(actions),
                    [0] * len(actions),
                )
            )
            snapshot = snap_payload["snapshot"]
            amask = read_macro_mask()
            rust_at, rust_ent, rust_card, rust_ent_u64 = read_masks()
            py_at, py_ent = _pointer_legal_masks(snapshot, amask, None)
            py_at_bits = sum(1 << i for i, ok in enumerate(py_at) if ok)
            self.assertEqual(py_at_bits, rust_at, f"{label}: action_type mask parity")
            self.assertEqual(
                build_pointer_card_metadata(snapshot, None),
                rust_card,
                f"{label}: card metadata parity",
            )
            py_ent_u64 = [
                sum((1 << slot) for slot, ok in enumerate(row) if ok)
                for row in py_ent
            ]
            self.assertEqual(
                py_ent_u64,
                rust_ent_u64,
                f"{label}: pointer entity mask parity (zero-entity static types included)",
            )
            for static_type in (0, 1, 2, 3, 4, 9, 10, 12, 16):
                if py_at[static_type]:
                    self.assertEqual(py_ent_u64[static_type], 0)

        # Available states: BlindSelect then SelectingHand (real seed, CPU-only).
        check_state("blind_select", [])
        arena.step_batch_pointer(
            np.array([0], dtype=np.uint8),
            np.array([0], dtype=np.uint8),
            np.array([0], dtype=np.uint32),
            np.array([0], dtype=np.uint32),
        )
        check_state("selecting_hand", [0])

        # Synthetic card-target metadata anchors match Rust F25 contract assertions.
        fixture = _load_fixture_snapshot("selecting_hand")
        fixture["consumables"] = [
            _consumable_item(0, "c_pluto", "Pluto", "Planet", 2),
            _consumable_item(1, "c_strength", "Strength", "Tarot", 1),
            _consumable_item(2, "c_tower", "Tower", "Tarot", 1),
            _consumable_item(3, "c_aura", "Aura", "Spectral", 1),
        ]
        for card in fixture["hand"]:
            card["edition"] = None
        hand_len = len(fixture["hand"])
        all_hand = (1 << hand_len) - 1
        fixture_mask = {
            "usable_consumable_indices": [0, 1, 2, 3],
            "usable_consumable_choices": [
                {"index": 0, "targets": None},
                {"index": 1, "targets": [0, 1]},
                {"index": 2, "targets": [0]},
                {"index": 3, "targets": [0]},
            ],
        }
        meta = build_pointer_card_metadata(fixture, fixture_mask)
        self.assertEqual(meta["card_active"], [0, 1, 1, 1, 0, 0, 0, 0, 0])
        self.assertEqual(meta["card_min"][1:4], [1, 1, 1])
        self.assertEqual(meta["card_max"][1:4], [2, 1, 1])
        self.assertEqual(meta["card_allowed"][1:4], [all_hand, all_hand, all_hand])
        self.assertEqual(meta["card_forced"][1:4], [0, 0, 0])

        # Shop overflow: 10 shop items (planet at index 9) + 1 voucher + 1 booster.
        overflow = _base_snapshot()
        overflow["phase"] = "shop"
        overflow["dollars"] = 1000
        overflow["shop_items"] = [
            _shop_item(i, "j_joker", "Joker", "Joker", cost=2, mult_val=4.0)
            for i in range(9)
        ] + [_shop_item(9, "c_jupiter", "Jupiter", "Planet", cost=3)]
        overflow["shop_vouchers"] = [
            _shop_item(0, "v_hone", "Hone", "Voucher", cost=10)
        ]
        overflow["shop_boosters"] = [
            _shop_item(0, "p_arcana_normal_1", "Arcana Pack", "Booster", cost=4)
        ]
        overflow["pack_cards"] = []
        overflow["hand"] = []
        overflow["consumables"] = []
        overflow["jokers"] = []
        overflow["blind"] = None
        overflow["blind_tags"] = [None, None]
        overflow["held_tags"] = []
        overflow["used_vouchers"] = []
        overflow_mask = {
            "can_select_blind": False,
            "can_skip_blind": False,
            "can_cash_out": False,
            "can_play_hand": False,
            "can_discard": False,
            "can_reroll": True,
            "can_next_round": True,
            "can_skip_pack": False,
            "buyable_shop_indices": list(range(10)),
            "buy_and_use_choices": [{"index": 9, "targets": None}],
            "redeemable_voucher_indices": [0],
            "openable_booster_indices": [0],
            "sellable_joker_indices": [],
            "sellable_consumable_indices": [],
            "usable_consumable_indices": [],
            "usable_consumable_choices": [],
            "pickable_pack_indices": [],
            "pickable_pack_choices": [],
            "can_reroll_boss": False,
        }
        py_at, py_ent = _pointer_legal_masks(
            overflow, [False] * 36, overflow_mask
        )
        py_at_bits = sum(1 << i for i, ok in enumerate(py_at) if ok)
        py_ent_u64 = [
            sum((1 << slot) for slot, ok in enumerate(row) if ok) for row in py_ent
        ]
        # Rust contract: pointer_action_contract.rs::f24_shop_overflow_rust_pointer_contract.
        # F24 parity: overflow offer classes without a representable shop token slot are
        # omitted from action_type_mask in both Rust and Python (no dangling action bit).
        expected_at_bits = (1 << 5) | (1 << 9) | (1 << 10)
        self.assertEqual(expected_at_bits, 0x620)
        expected_buy_ent = ((1 << 8) - 1) << 31
        self.assertEqual(py_at_bits, expected_at_bits)
        self.assertEqual(py_ent_u64[5], expected_buy_ent)
        for at in (6, 7, 8):
            self.assertFalse(py_at[at], f"overflow action type {at} must be omitted")
            self.assertEqual(py_ent_u64[at], 0)
        for static_type in (0, 1, 2, 3, 4, 9, 10, 12, 16):
            self.assertFalse(any(py_ent[static_type]))
        self.assertNotIn("F24", POINTER_KNOWN_GAP_ALLOWLIST)
        # Cross-check the canonical overflow mask expectation pinned in the Rust manifest.
        pointer_manifest = json.loads(
            (
                REPO
                / "crates"
                / "balatro-core"
                / "tests"
                / "manifests"
                / "unrepresentable_actions.json"
            ).read_text(encoding="utf-8")
        )
        f24_entries = [
            entry
            for entry in pointer_manifest["resolution_exceptions"]
            if entry.get("f_tag") == "F24"
        ]
        self.assertEqual(len(f24_entries), 1)
        self.assertEqual(f24_entries[0]["status"], "intentional_omit")
        self.assertIn("0x620", f24_entries[0]["expected"])
        self.assertIn("0x7f80000000", f24_entries[0]["expected"])
        self.assertNotIn("known_gap_p2", pointer_manifest["classification_rules"])


def _dead_slot_corpus() -> list[dict[str, Any]]:
    base = _base_snapshot()
    corpus: list[dict[str, Any]] = []

    def add(mutator: Callable[[dict[str, Any]], None]) -> None:
        corpus.append(_mutate(base, mutator))

    # Phases.
    for phase in (
        "blind_select",
        "selecting_hand",
        "round_eval",
        "shop",
        "pack_opening",
        "game_over",
    ):
        add(lambda s, phase=phase: s.update(phase=phase))

    # All deck backs + v9 globals; vary economy flags.
    for idx, back in enumerate(V9_DECK_KEYS):
        def mutate_back(s: dict[str, Any], back: str = back, idx: int = idx) -> None:
            s["back"] = back
            s["no_interest"] = idx % 2 == 0
            s["ante_scaling"] = 2.0
            s["money_per_hand"] = 3
            s["money_per_discard"] = 2 if idx == 0 else 0
            s["spectral_rate"] = 1.0 if idx == 0 else 0.0

        add(mutate_back)

    # All bosses active/upcoming + blind flags + blind_on_deck + ante 8.
    for idx, boss in enumerate(BOSS_BLIND_KEYS):
        def mutate_boss(s: dict[str, Any], boss: str = boss, idx: int = idx) -> None:
            s["blind"] = {
                "key": boss,
                "name": boss,
                "slot": "Boss",
                "chips_required": 1000.0 + idx,
                "is_boss": True,
                "disabled": idx % 2 == 0,
                "mouth_hand": "Flush",
                "eye_hands": ["Pair", "Flush"],
            }
            s["upcoming_boss_key"] = boss
            s["blind_on_deck"] = ("Small", "Big", "Boss")[idx % 3]
            s["ante"] = 8 if idx == 0 else 3

        add(mutate_boss)

    # All most_played_hand one-hots + varied poker hand stats.
    for idx, hand_name in enumerate(POKER_HAND_NAMES):
        def mutate_hand(s: dict[str, Any], hand_name: str = hand_name, idx: int = idx) -> None:
            s["most_played_hand"] = hand_name
            s["round_played_hands"] = [True] * 12
            s["poker_hands"] = [
                {
                    "name": name,
                    "level": 2 + ((i + idx) % 4),
                    "chips": 10.0 + 5.0 * i,
                    "mult": 2.0 + float((i + idx) % 5),
                    "played": 1 + ((i + idx) % 7),
                }
                for i, name in enumerate(POKER_HAND_NAMES)
            ]

        add(mutate_hand)

    # Tags/vouchers all keys.
    def mutate_all_tags(s: dict[str, Any]) -> None:
        s["held_tags"] = list(TAG_KEYS)
        s["used_vouchers"] = list(VOUCHER_KEYS)
        s["blind_tags"] = ["tag_double", "tag_skip"]

    add(mutate_all_tags)
    for i in range(0, len(TAG_KEYS), 2):
        pair = list(TAG_KEYS[i : i + 2])
        while len(pair) < 2:
            pair.append(None)

        def mutate_blind_tags(s: dict[str, Any], pair: list[Any] = pair) -> None:
            s["blind_tags"] = pair

        add(mutate_blind_tags)

    # All global modifiers/flags and v8 extras.
    def mutate_modifiers(s: dict[str, Any]) -> None:
        s.update(
            {
                "no_blind_reward_small": True,
                "stake_scaling": 2.0,
                "enable_eternals_in_shop": True,
                "enable_perishables_in_shop": True,
                "enable_rentals_in_shop": True,
                "shop_free": True,
                "free_rerolls": 3,
                "skips": 5,
                "hands_played": 20,
                "unused_discards": 7,
                "hand_size": 10,
                "bankrupt_at": -20,
                "pack_choices_left": 2,
                "interest_cap": 50,
                "reroll_cost": 9,
                "consumables": s["consumables"][:1],
                "last_tarot_planet": "c_pluto",
                "chips": 900.0,
                "hands_left": 1,
                "discards_left": 0,
            }
        )
        s["jokers"][1]["perishable"] = True
        s["jokers"][1]["perish_tally"] = 1.0

    add(mutate_modifiers)

    # Deck summary all full/remaining enhancement/seal/edition counts + suit dominance.
    for dominant in range(4):
        def mutate_suits(s: dict[str, Any], dominant: int = dominant) -> None:
            counts = [6, 6, 6, 6]
            counts[dominant] = 24
            s["deck_summary"]["suit_counts"] = counts
            s["deck_summary"]["remaining_suit_counts"] = counts
            s["deck_summary"]["full_enhancement_counts"] = [1] * 8
            s["deck_summary"]["full_seal_counts"] = [1] * 4
            s["deck_summary"]["full_edition_counts"] = [1] * 4
            s["deck_summary"]["remaining_enhancement_counts"] = [1] * 8
            s["deck_summary"]["remaining_seal_counts"] = [1] * 4
            s["deck_summary"]["remaining_edition_counts"] = [1] * 4
            s["deck_summary"]["full_deck_rank_counts"] = [1] * 13
            s["deck_summary"]["remaining_rank_counts"] = [1] * 13

        add(mutate_suits)

    # Shop interest-loss activation (dollars near breakpoint with non-zero cost).
    def mutate_interest_loss(s: dict[str, Any]) -> None:
        s["dollars"] = 12
        s["interest_amount"] = 2
        s["interest_cap"] = 25
        s["shop_items"][0]["cost"] = 5
        s["shop_items"][0]["rental"] = True

    add(mutate_interest_loss)

    # F1: round-card physics slots are active only while the matching joker is face-up in
    # Jokers/ShopJokers/PackCards (keeps slots 33..42 out of the dead-slot scan).
    def mutate_round_cards_visible(s: dict[str, Any]) -> None:
        s["jokers"] = [
            _joker_item(0, "j_idol", name="The Idol"),
            _joker_item(1, "j_mail", name="Mail-In Rebate"),
            _joker_item(2, "j_ancient", name="Ancient Joker"),
            _joker_item(3, "j_castle", name="Castle"),
        ]
        s.update(
            {
                "round_idol_suit": "Hearts",
                "round_idol_rank": "Ace",
                "round_mail_rank": "10",
                "round_ancient_suit": "Spades",
                "round_castle_suit": "Clubs",
            }
        )

    add(mutate_round_cards_visible)

    # v11_zero_drop_p2 F6 round/usage scalars + F10 all 34 Tarot/Planet keys must be active
    # in the dead-slot scan (no false dead slots in GLOBAL[211..252]).
    def mutate_v11_f6_fields(s: dict[str, Any]) -> None:
        s.update(
            {
                "round_hands_played": 5,
                "round_discards_used": 3,
                "round_cash_out": 12.0,
                "usage_tarot": 1,
                "usage_planet": 2,
                "usage_spectral": 3,
                "usage_all": 6,
            }
        )

    add(mutate_v11_f6_fields)
    for key in V11_LAST_TAROT_PLANET_KEYS:
        add(lambda s, key=key: s.update(last_tarot_planet=key))

    # v10_zero_drop F2/F3/F8 appended feature blocks must be active in the dead-slot scan.
    def mutate_v10_appended_features(s: dict[str, Any]) -> None:
        ability = {
            "mult": 5.0,
            "h_mult": 9.0,
            "h_x_mult": 2.0,
            "h_dollars": 3.0,
            "p_dollars": 4.0,
            "t_mult": 6.0,
            "t_chips": 40.0,
            "x_mult": 2.0,
            "h_size": 2.0,
            "d_size": 2.0,
            "extra_value": 7.0,
            "perma_bonus": 11.0,
            "bonus": 15.0,
            "hands_played_at_create": 8.0,
            "extra": 5.0,
            "forced_selection": True,
            "invis_rounds": 1.0,
            "caino_xmult": 2.0,
            "yorick_discards": 5.0,
            "burnt_hand": 1.0,
            "loyalty_remaining": 2.0,
            "to_do_poker_hand": "Flush",
            "couponed": True,
            "played_this_ante": True,
            "perma_debuff": True,
            "queue_negative_removal": True,
        }
        s["jokers"][0].update(ability)
        s["shop_items"][0].update(ability)
        s["pack_cards"][0].update(
            {
                **ability,
                "chips_val": 90.0,
                "mult_val": 25.0,
                "x_mult_val": 2.5,
                "is_scaling": True,
                "scaling_counter": 11.0,
            }
        )
        s.update(
            {
                "orbital_hand_small": "Flush",
                "orbital_hand_big": "Pair",
                "orbital_hand_boss": "High Card",
            }
        )

    add(mutate_v10_appended_features)
    return corpus


if __name__ == "__main__":
    unittest.main()
