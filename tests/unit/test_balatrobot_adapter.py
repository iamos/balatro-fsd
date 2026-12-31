"""CPU-only tests for the Windows 11 / coder/balatrobot JSON-RPC 2.0 adapter.

All model inference in this module explicitly uses ``device="cpu"``. Torch-dependent
tests skip when torch/numpy are unavailable (lightweight Python discovery still runs
the stdlib client/translator/mock-server tests).
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.balatrobot_adapter import (
    SHOP_REROLL_CAP,
    ActionTranslator,
    BalatroBotProtocolError,
    BalatroBotRPCClient,
    BalatroBotRPCError,
    BalatroBotTransportError,
    IllegalActionError,
    RPCCommand,
    StateTranslationError,
    StateTranslator,
    UnsupportedActionError,
)
from balatro_fsd.schema import validate_mask_dict, validate_snapshot_dict

REPO = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO / "tests" / "fixtures"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

SUIT_NAME_TO_LETTER = {"Hearts": "H", "Diamonds": "D", "Clubs": "C", "Spades": "S"}
RANK_NAME_TO_LETTER = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "T",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}
DECK_SUITS = ("H", "D", "C", "S")
DECK_RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")


def _artifact_path(name: str) -> Path | None:
    candidates = [REPO / "artifacts" / name]
    env_dir = os.environ.get("BALATRO_FSD_ARTIFACTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            common = Path(proc.stdout.strip())
            if not common.is_absolute():
                common = (REPO / common).resolve()
            candidates.append(common.parent / "artifacts" / name)
    except Exception:
        pass
    for path in candidates:
        if path.exists():
            return path
    return None


def _fixture_payload(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _base_hands() -> dict[str, dict[str, Any]]:
    snapshot = _fixture_payload("selecting_hand")["snapshot"]
    out: dict[str, dict[str, Any]] = {}
    for idx, hand in enumerate(snapshot["poker_hands"]):
        out[hand["name"]] = {
            "order": idx + 1,
            "level": hand["level"],
            "chips": hand["chips"],
            "mult": hand["mult"],
            "played": hand["played"],
            "played_this_round": 0,
            "example": [],
        }
    return out


def _bcard(
    key: str,
    *,
    sort_id: int,
    set_name: str,
    label: str,
    suit_letter: str | None = None,
    rank_letter: str | None = None,
    modifier: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    cost: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {"effect": label}
    if suit_letter is not None:
        value["suit"] = suit_letter
    if rank_letter is not None:
        value["rank"] = rank_letter
    return {
        "id": sort_id,
        "key": key,
        "set": set_name,
        "label": label,
        "value": value,
        "modifier": modifier if modifier else [],
        "state": state if state else [],
        "cost": cost if cost is not None else {"sell": 1, "buy": 1},
    }


def _area(cards: list[dict[str, Any]], *, limit: int) -> dict[str, Any]:
    return {
        "count": len(cards),
        "limit": limit,
        "cards": cards,
        "highlighted_limit": 5 if limit == 8 else 1,
    }


def _blinds(
    *,
    small_status: str = "CURRENT",
    big_status: str = "UPCOMING",
    boss_status: str = "UPCOMING",
    small_tag: str = "Polychrome Tag",
    big_tag: str = "Investment Tag",
    boss_name: str = "The Manacle",
    boss_score: float = 600.0,
) -> dict[str, Any]:
    return {
        "small": {
            "type": "SMALL",
            "status": small_status,
            "name": "Small Blind",
            "effect": "",
            "score": 300.0,
            "tag_name": small_tag,
            "tag_effect": small_tag,
        },
        "big": {
            "type": "BIG",
            "status": big_status,
            "name": "Big Blind",
            "effect": "",
            "score": 450.0,
            "tag_name": big_tag,
            "tag_effect": big_tag,
        },
        "boss": {
            "type": "BOSS",
            "status": boss_status,
            "name": boss_name,
            "effect": boss_name,
            "score": boss_score,
            "tag_name": "",
            "tag_effect": "",
        },
    }


def _standard_deck_cards(exclude_keys: set[str], *, start_id: int = 100) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    sort_id = start_id
    for suit in DECK_SUITS:
        for rank in DECK_RANKS:
            key = f"{suit}_{rank}"
            if key in exclude_keys:
                continue
            cards.append(
                _bcard(
                    key,
                    sort_id=sort_id,
                    set_name="DEFAULT",
                    label="Base Card",
                    suit_letter=suit,
                    rank_letter=rank,
                    state={"hidden": True},
                    cost={"sell": 1, "buy": 1},
                )
            )
            sort_id += 1
    return cards


def _hand_cards_from_fixture() -> list[dict[str, Any]]:
    snapshot = _fixture_payload("selecting_hand")["snapshot"]
    cards: list[dict[str, Any]] = []
    for card in snapshot["hand"]:
        suit_letter = SUIT_NAME_TO_LETTER[card["suit"]]
        rank_letter = RANK_NAME_TO_LETTER[card["rank"]]
        cards.append(
            _bcard(
                f"{suit_letter}_{rank_letter}",
                sort_id=int(card["sort_id"]),
                set_name="DEFAULT",
                label="Base Card",
                suit_letter=suit_letter,
                rank_letter=rank_letter,
                cost={"sell": 1, "buy": 1},
            )
        )
    return cards


def _base_gamestate(
    *,
    state: str = "SELECTING_HAND",
    hand: list[dict[str, Any]] | None = None,
    deck_cards: list[dict[str, Any]] | None = None,
    jokers: list[dict[str, Any]] | None = None,
    consumables: list[dict[str, Any]] | None = None,
    shop: list[dict[str, Any]] | None = None,
    vouchers: list[dict[str, Any]] | None = None,
    packs: list[dict[str, Any]] | None = None,
    pack: list[dict[str, Any]] | None = None,
    blinds: dict[str, Any] | None = None,
    money: int = 4,
    round_num: int = 1,
    ante_num: int = 1,
    deck: str = "RED",
    stake: str = "WHITE",
    round_info: dict[str, Any] | None = None,
    used_vouchers: dict[str, str] | None = None,
    hands: dict[str, dict[str, Any]] | None = None,
    joker_limit: int = 5,
    consumable_limit: int = 2,
    hand_limit: int = 8,
) -> dict[str, Any]:
    hand_cards = [] if hand is None else list(hand)
    cards = list(deck_cards) if deck_cards is not None else _standard_deck_cards(set())
    gs: dict[str, Any] = {
        "state": state,
        "round_num": round_num,
        "ante_num": ante_num,
        "money": money,
        "won": False,
        "deck": deck,
        "stake": stake,
        "seed": "PUBLIC_STATE_ONLY_TEST_SEED",
        "used_vouchers": used_vouchers if used_vouchers is not None else {},
        "hands": _base_hands() if hands is None else hands,
        "round": round_info
        if round_info is not None
        else {
            "hands_left": 4,
            "hands_played": 0,
            "discards_left": 4,
            "discards_used": 0,
            "reroll_cost": 5,
            "chips": 0,
        },
        "blinds": _blinds() if blinds is None else blinds,
        "jokers": _area([] if jokers is None else jokers, limit=joker_limit),
        "consumables": _area([] if consumables is None else consumables, limit=consumable_limit),
        "cards": _area(cards, limit=52),
        "hand": _area(hand_cards, limit=hand_limit),
    }
    if shop is not None:
        gs["shop"] = _area(shop, limit=4)
    if vouchers is not None:
        gs["vouchers"] = _area(vouchers, limit=2)
    if packs is not None:
        gs["packs"] = _area(packs, limit=2)
    if pack is not None:
        gs["pack"] = _area(pack, limit=5)
    return gs


def _canonical_defaults_snapshot() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "phase": "game_over",
        "ante": 1,
        "round": 0,
        "stake": 1,
        "won": False,
        "dollars": 0,
        "interest_cap": 25,
        "reroll_cost": 5,
        "hands_left": 0,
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
        "deck_remaining": 0,
        "deck_total": 0,
        "poker_hands": [],
        "deck_summary": {
            "suit_counts": [0, 0, 0, 0],
            "face_cards": 0,
            "aces": 0,
            "enhanced_cards": 0,
            "steel_cards": 0,
            "glass_cards": 0,
            "gold_cards": 0,
            "edition_cards": 0,
            "seal_cards": 0,
            "full_deck_rank_counts": [0] * 13,
            "remaining_suit_counts": [0, 0, 0, 0],
            "remaining_rank_counts": [0] * 13,
            "full_enhancement_counts": [0] * 8,
            "full_seal_counts": [0] * 4,
            "full_edition_counts": [0] * 4,
            "remaining_enhancement_counts": [0] * 8,
            "remaining_seal_counts": [0] * 4,
            "remaining_edition_counts": [0] * 4,
        },
        "upcoming_boss_key": None,
        "blind_tags": [None, None],
        "orbital_hand_small": None,
        "orbital_hand_big": None,
        "orbital_hand_boss": None,
        "used_vouchers": [],
        "free_rerolls": 0,
        "held_tags": [],
        "blind_on_deck": None,
        "pack_choices_left": 0,
        "last_tarot_planet": None,
        "round_played_hands": [],
        "most_played_hand": None,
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
        "back": "",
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
        "round_hands_played": 0,
        "round_discards_used": 0,
        "round_cash_out": 0.0,
        "usage_tarot": 0,
        "usage_planet": 0,
        "usage_spectral": 0,
        "usage_all": 0,
        "probabilities_normal": 1.0,
    }


def _canonical_mask_defaults(phase: str = "selecting_hand") -> dict[str, Any]:
    return {
        "phase": phase,
        "can_select_blind": False,
        "can_skip_blind": False,
        "can_reroll_boss": False,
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
        "legal_action_count": 0,
    }


def _selecting_hand_case() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    fixture = _fixture_payload("selecting_hand")
    hand_cards = _hand_cards_from_fixture()
    hand_keys = {c["key"] for c in hand_cards}
    deck_cards = _standard_deck_cards(hand_keys)
    gamestate = _base_gamestate(
        state="SELECTING_HAND",
        hand=hand_cards,
        deck_cards=deck_cards,
        blinds=_blinds(small_status="CURRENT"),
        money=4,
        round_num=1,
        ante_num=1,
    )
    expected = _canonical_defaults_snapshot()
    for key, value in fixture["snapshot"].items():
        expected[key] = copy.deepcopy(value)
    expected["blind"] = {
        **expected["blind"],
        "mouth_hand": None,
        "eye_hands": [],
    }
    expected["no_interest"] = False
    expected["interest_amount"] = 1
    expected["rental_rate"] = 3
    expected["ante_scaling"] = 1.0
    expected["money_per_hand"] = 1
    expected["money_per_discard"] = 0
    expected["spectral_rate"] = 0.0
    expected["blind_tags"] = ["tag_polychrome", "tag_investment"]
    expected["upcoming_boss_key"] = "bl_manacle"
    expected["round_idol_suit"] = None
    expected["round_idol_rank"] = None
    expected["round_mail_rank"] = None
    expected["round_ancient_suit"] = None
    expected["round_castle_suit"] = None
    expected["round_played_hands"] = [False] * 12
    expected["most_played_hand"] = "High Card"
    # Standard-deck-minus-hand remaining counts match the fixture; full-deck counts are
    # reconstructed from the public starting-deck composition (Red Deck = standard 52).
    ds = fixture["snapshot"]["deck_summary"]
    expected["deck_summary"] = {
        "suit_counts": [13, 13, 13, 13],
        "face_cards": 12,
        "aces": 4,
        "enhanced_cards": 0,
        "steel_cards": 0,
        "glass_cards": 0,
        "gold_cards": 0,
        "edition_cards": 0,
        "seal_cards": 0,
        "full_deck_rank_counts": [4] * 13,
        "remaining_suit_counts": copy.deepcopy(ds["remaining_suit_counts"]),
        "remaining_rank_counts": copy.deepcopy(ds["remaining_rank_counts"]),
        "full_enhancement_counts": [0] * 8,
        "full_seal_counts": [0] * 4,
        "full_edition_counts": [0] * 4,
        "remaining_enhancement_counts": [0] * 8,
        "remaining_seal_counts": [0] * 4,
        "remaining_edition_counts": [0] * 4,
    }
    expected_mask = copy.deepcopy(fixture["mask"])
    expected_mask["sellable_consumable_indices"] = []
    return gamestate, expected, expected_mask


def _joker_blueprint(*, sort_id: int = 101, sell: int = 5, buy: int = 10) -> dict[str, Any]:
    return _bcard(
        "j_blueprint",
        sort_id=sort_id,
        set_name="JOKER",
        label="Blueprint",
        cost={"sell": sell, "buy": buy},
    )


def _consumable_pluto(*, sort_id: int = 102, sell: int = 1, buy: int = 3) -> dict[str, Any]:
    return _bcard(
        "c_pluto",
        sort_id=sort_id,
        set_name="PLANET",
        label="Pluto",
        modifier={"enhancement": "HAND UPGRADE"},
        cost={"sell": sell, "buy": buy},
    )


def _voucher_crystal_ball(*, sort_id: int = 103, buy: int = 10) -> dict[str, Any]:
    return _bcard(
        "v_crystal_ball",
        sort_id=sort_id,
        set_name="VOUCHER",
        label="Crystal Ball",
        cost={"sell": 5, "buy": buy},
    )


def _booster_buffoon(*, sort_id: int = 104, buy: int = 4) -> dict[str, Any]:
    return _bcard(
        "p_buffoon_normal_1",
        sort_id=sort_id,
        set_name="BOOSTER",
        label="Buffoon Pack",
        cost={"sell": 2, "buy": buy},
    )


def _ability_defaults_expected() -> dict[str, Any]:
    return {
        "mult": 0.0,
        "h_mult": 0.0,
        "h_x_mult": 0.0,
        "h_dollars": 0.0,
        "p_dollars": 0.0,
        "t_mult": 0.0,
        "t_chips": 0.0,
        "x_mult": 1.0,
        "h_size": 0.0,
        "d_size": 0.0,
        "extra_value": 0.0,
        "perma_bonus": 0.0,
        "bonus": 0.0,
        "hands_played_at_create": 0.0,
        "extra": None,
        "forced_selection": False,
        "invis_rounds": None,
        "caino_xmult": None,
        "yorick_discards": None,
        "burnt_hand": None,
        "loyalty_remaining": None,
        "to_do_poker_hand": None,
        "couponed": False,
        "played_this_ante": False,
        "perma_debuff": False,
        "queue_negative_removal": False,
    }


def _shop_item_expected(
    index: int,
    key: str,
    name: str,
    set_name: str,
    cost: int,
    *,
    is_joker: bool = False,
) -> dict[str, Any]:
    return {
        "index": index,
        "key": key,
        "name": name,
        "set": set_name,
        "cost": cost,
        "edition": None,
        "chips_val": 0.0,
        "mult_val": 0.0,
        "x_mult_val": 1.0 if is_joker else 0.0,
        "is_scaling": False,
        "scaling_counter": 0.0,
        "eternal": False,
        "perishable": False,
        "rental": False,
        "perish_tally": 0.0,
        "rank": None,
        "suit": None,
        "base_chips": 0.0,
        "is_playing_card": False,
        "enhancement": None,
        "seal": None,
        **_ability_defaults_expected(),
    }


def _full_standard_deck_summary() -> dict[str, Any]:
    ds = _canonical_defaults_snapshot()["deck_summary"]
    ds["suit_counts"] = [13, 13, 13, 13]
    ds["face_cards"] = 12
    ds["aces"] = 4
    ds["full_deck_rank_counts"] = [4] * 13
    ds["remaining_suit_counts"] = [13, 13, 13, 13]
    ds["remaining_rank_counts"] = [4] * 13
    return ds


def _shop_case() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    gamestate = _base_gamestate(
        state="SHOP",
        hand=[],
        deck_cards=_standard_deck_cards(set()),
        jokers=[_joker_blueprint()],
        consumables=[],
        shop=[_joker_blueprint(sort_id=201), _consumable_pluto(sort_id=202)],
        vouchers=[_voucher_crystal_ball()],
        packs=[_booster_buffoon()],
        blinds=_blinds(small_status="DEFEATED"),
        money=20,
        round_num=2,
        ante_num=1,
    )
    expected = _canonical_defaults_snapshot()
    expected.update(
        {
            "phase": "shop",
            "ante": 1,
            "round": 2,
            "stake": 1,
            "won": False,
            "dollars": 20,
            "interest_cap": 25,
            "reroll_cost": 5,
            "hands_left": 4,
            "discards_left": 4,
            "chips": 0.0,
            "blind_chips": 0.0,
            "blind": None,
            "hand": [],
            "jokers": [
                {
                    "index": 0,
                    "sort_id": 101,
                    "key": "j_blueprint",
                    "name": "Blueprint",
                    "edition": None,
                    "sell_cost": 5,
                    "eternal": False,
                    "perishable": False,
                    "rental": False,
                    "debuffed": False,
                    "chips_val": 0.0,
                    "mult_val": 0.0,
                    "x_mult_val": 1.0,
                    "is_scaling": False,
                    "scaling_counter": 0.0,
                    "perish_tally": 0.0,
                    **_ability_defaults_expected(),
                }
            ],
            "joker_limit": 5,
            "consumables": [],
            "consumable_limit": 2,
            "shop_items": [
                _shop_item_expected(0, "j_blueprint", "Blueprint", "Joker", 10, is_joker=True),
                _shop_item_expected(1, "c_pluto", "Pluto", "Planet", 3),
            ],
            "shop_vouchers": [
                _shop_item_expected(0, "v_crystal_ball", "Crystal Ball", "Voucher", 10)
            ],
            "shop_boosters": [
                _shop_item_expected(0, "p_buffoon_normal_1", "Buffoon Pack", "Booster", 4)
            ],
            "pack_cards": [],
            "deck_remaining": 52,
            "deck_total": 52,
            "poker_hands": _fixture_payload("selecting_hand")["snapshot"]["poker_hands"],
            "deck_summary": _full_standard_deck_summary(),
            "upcoming_boss_key": "bl_manacle",
            "blind_tags": ["tag_polychrome", "tag_investment"],
            "used_vouchers": [],
            "blind_on_deck": "Small",
            "most_played_hand": "High Card",
            "round_played_hands": [False] * 12,
            "back": "b_red",
        }
    )
    expected_mask = _canonical_mask_defaults("shop")
    expected_mask.update(
        {
            "can_reroll": True,
            "can_next_round": True,
            "buyable_shop_indices": [0, 1],
            "buy_and_use_choices": [{"index": 1, "targets": None}],
            "redeemable_voucher_indices": [0],
            "openable_booster_indices": [0],
            "sellable_joker_indices": [0],
            "legal_action_count": 8,
        }
    )
    return gamestate, expected, expected_mask


def _pack_case() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    gamestate = _base_gamestate(
        state="SMODS_BOOSTER_OPENED",
        hand=[],
        deck_cards=_standard_deck_cards(set()),
        jokers=[],
        consumables=[],
        shop=[],
        vouchers=[],
        packs=[],
        pack=[_joker_blueprint(sort_id=301, sell=2, buy=5), _consumable_pluto(sort_id=302)],
        blinds=_blinds(small_status="DEFEATED"),
        money=10,
        round_num=1,
        ante_num=1,
    )
    expected = _canonical_defaults_snapshot()
    expected.update(
        {
            "phase": "pack_opening",
            "ante": 1,
            "round": 1,
            "stake": 1,
            "won": False,
            "dollars": 10,
            "interest_cap": 25,
            "reroll_cost": 5,
            "hands_left": 4,
            "discards_left": 4,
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
            "pack_cards": [
                _shop_item_expected(0, "j_blueprint", "Blueprint", "Joker", 5, is_joker=True),
                _shop_item_expected(1, "c_pluto", "Pluto", "Planet", 3),
            ],
            "deck_remaining": 52,
            "deck_total": 52,
            "poker_hands": _fixture_payload("selecting_hand")["snapshot"]["poker_hands"],
            "deck_summary": _full_standard_deck_summary(),
            "upcoming_boss_key": "bl_manacle",
            "blind_tags": ["tag_polychrome", "tag_investment"],
            "used_vouchers": [],
            "blind_on_deck": "Small",
            "pack_choices_left": 0,
            "most_played_hand": "High Card",
            "round_played_hands": [False] * 12,
            "back": "b_red",
        }
    )
    expected_mask = _canonical_mask_defaults("pack_opening")
    expected_mask.update(
        {
            "pickable_pack_indices": [0, 1],
            "pickable_pack_choices": [
                {"index": 0, "targets": None},
                {"index": 1, "targets": None},
            ],
            "can_skip_pack": True,
            "legal_action_count": 3,
        }
    )
    return gamestate, expected, expected_mask


# ---------------------------------------------------------------------------
# Mock JSON-RPC 2.0 HTTP server
# ---------------------------------------------------------------------------


class _MockRPCError(Exception):
    def __init__(self, code: int, message: str, name: str = "INTERNAL_ERROR") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.name = name


class MockBalatrobotServer:
    def __init__(
        self,
        handler: Any | None = None,
        *,
        gamestate: dict[str, Any] | None = None,
        response_delay_s: float = 0.0,
        raw_response: bytes | None = None,
        raw_status: int = 200,
    ) -> None:
        self.handler = handler
        self.gamestate = gamestate
        self.response_delay_s = float(response_delay_s)
        self.raw_response = raw_response
        self.raw_status = int(raw_status)
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"error":"method not allowed"}'
                self.send_response(405)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length)
                    if outer.raw_response is not None:
                        self.send_response(outer.raw_status)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(outer.raw_response)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(outer.raw_response)
                        self.close_connection = True
                        return
                    body = json.loads(raw.decode("utf-8"))
                    with outer.lock:
                        outer.requests.append(body)
                    if outer.response_delay_s > 0:
                        time.sleep(outer.response_delay_s)
                    rid = body.get("id")
                    method = body.get("method")
                    params = body.get("params") or {}
                    try:
                        if outer.handler is None:
                            if method == "health":
                                result: Any = {"status": "ok"}
                            elif method == "gamestate":
                                result = copy.deepcopy(outer.gamestate)
                            else:
                                raise _MockRPCError(
                                    -32002, f"unsupported method {method}", "INVALID_STATE"
                                )
                        else:
                            result = outer.handler(method, params)
                    except _MockRPCError as exc:
                        response = {
                            "jsonrpc": "2.0",
                            "error": {
                                "code": exc.code,
                                "message": exc.message,
                                "data": {"name": exc.name},
                            },
                            "id": rid,
                        }
                    except Exception as exc:
                        response = {
                            "jsonrpc": "2.0",
                            "error": {
                                "code": -32000,
                                "message": f"{type(exc).__name__}: {exc}",
                                "data": {"name": "INTERNAL_ERROR"},
                            },
                            "id": rid,
                        }
                    else:
                        response = {"jsonrpc": "2.0", "result": result, "id": rid}
                    data = json.dumps(response).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(data)
                    self.close_connection = True
                except BrokenPipeError, ConnectionResetError:
                    return
                except Exception:
                    return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


def _make_scripted_chain_handler(states: list[dict[str, Any]]):
    index = {"i": 0}
    allowed = {
        "BLIND_SELECT": {"select", "skip"},
        "SELECTING_HAND": {"play", "discard", "use", "sell"},
        "ROUND_EVAL": {"cash_out"},
        "SHOP": {"buy", "reroll", "next_round", "sell", "use"},
        "SMODS_BOOSTER_OPENED": {"pack"},
        "GAME_OVER": set(),
    }
    lock = threading.Lock()

    def handler(method: str, params: dict[str, Any]) -> Any:
        with lock:
            if method == "health":
                return {"status": "ok"}
            cur = states[min(index["i"], len(states) - 1)]
            if method == "gamestate":
                return copy.deepcopy(cur)
            state_name = str(cur.get("state", "UNKNOWN"))
            if method not in allowed.get(state_name, set()):
                raise _MockRPCError(
                    -32002,
                    f"method {method!r} not allowed in {state_name}",
                    "INVALID_STATE",
                )
            index["i"] = min(index["i"] + 1, len(states) - 1)
            nxt = states[min(index["i"], len(states) - 1)]
            return copy.deepcopy(nxt)

    return handler


def _e2e_states() -> list[dict[str, Any]]:
    hand_cards = _hand_cards_from_fixture()
    hand_keys = {c["key"] for c in hand_cards}
    blind_select = _base_gamestate(
        state="BLIND_SELECT",
        hand=[],
        deck_cards=_standard_deck_cards(set()),
        blinds=_blinds(small_status="SELECT"),
        money=4,
        round_num=0,
        ante_num=1,
    )
    selecting = _selecting_hand_case()[0]
    round_eval = _base_gamestate(
        state="ROUND_EVAL",
        hand=[],
        deck_cards=_standard_deck_cards(hand_keys),
        blinds=_blinds(small_status="DEFEATED"),
        money=4,
        round_num=1,
        ante_num=1,
        round_info={
            "hands_left": 2,
            "hands_played": 1,
            "discards_left": 2,
            "discards_used": 0,
            "reroll_cost": 5,
            "chips": 548,
        },
    )
    shop = _base_gamestate(
        state="SHOP",
        hand=[],
        deck_cards=_standard_deck_cards(set()),
        jokers=[],
        consumables=[],
        shop=[_joker_blueprint(sort_id=401)],
        vouchers=[],
        packs=[_booster_buffoon(sort_id=402)],
        blinds=_blinds(small_status="DEFEATED"),
        money=20,
        round_num=1,
        ante_num=1,
    )
    pack = _pack_case()[0]
    game_over = _base_gamestate(
        state="GAME_OVER",
        hand=[],
        deck_cards=_standard_deck_cards(set()),
        blinds=_blinds(small_status="DEFEATED"),
        money=0,
        round_num=1,
        ante_num=1,
    )
    return [blind_select, selecting, round_eval, shop, pack, shop, game_over]


# ---------------------------------------------------------------------------
# Synthetic v36a checkpoint helper
# ---------------------------------------------------------------------------


def _synthetic_v36a_config() -> dict[str, Any]:
    return {
        "obs_version": "v9_all_deck",
        "d_model": 64,
        "nhead": 2,
        "num_layers": 2,
        "dim_feedforward": 128,
        "num_actions": 36,
        "dropout": 0.0,
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "use_physics_skip": True,
        "physics_skip_dim": 64,
        "separate_physics_skip_heads": True,
        "use_nonlinear_physics_skip": True,
        "use_dual_privileged_critic": True,
        "use_privileged_critic": False,
        "priv_dim": 32,
        "use_split_phase_heads": True,
        "readout_fuse_mode": "concat",
        "use_post_readout_queries": True,
        "num_readout_queries": 4,
        "play_score_prior_init": 10.0,
        "global_token_dim": 211,
        "context_key_visible": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "critic_vmin": 0.0,
        "critic_vmax": 1.0,
        "critic_sigma_ratio": 0.75,
        "use_bf16_autocast": False,
    }


def _write_synthetic_v36a_checkpoint(
    path: Path, *, seed: int = 0
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    from balatro_fsd.training.token_model import (
        BalatroEntityTokenTransformer,
        model_kwargs_from_config,
    )

    torch.manual_seed(seed)
    cfg = _synthetic_v36a_config()
    model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg, dropout=0.0))
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema = {k: v.detach().clone() for k, v in state.items()}
    first_key = next(iter(ema))
    ema[first_key] = ema[first_key] + 0.0001
    torch.save(
        {
            "config": cfg,
            "state_dict": state,
            "ema_state_dict": ema,
            "stats": {},
        },
        path,
    )
    return state, ema


# ---------------------------------------------------------------------------
# Lightweight stdlib tests
# ---------------------------------------------------------------------------


class StateTranslatorUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.translator = StateTranslator()

    def test_selecting_hand_translation_exact(self) -> None:
        gamestate, expected, expected_mask = _selecting_hand_case()
        snapshot, mask = self.translator.translate(gamestate)
        validate_snapshot_dict(snapshot)
        validate_mask_dict(mask)
        self.assertEqual(snapshot, expected)
        self.assertEqual(mask, expected_mask)

    def test_round_usage_fields_translated_from_public_state(self) -> None:
        gs = _base_gamestate(state="SELECTING_HAND")
        gs["round"].update({"hands_played": 5, "discards_used": 2})
        gs["sim"] = {"pending_cashout": 12.0}
        gs["consumable_usage"] = {
            "tarot": 1,
            "planet": 2,
            "spectral": 3,
            "all": 6,
        }
        snap = self.translator.translate_snapshot(gs)
        self.assertEqual(snap["round_hands_played"], 5)
        self.assertEqual(snap["round_discards_used"], 2)
        self.assertEqual(snap["round_cash_out"], 12.0)
        self.assertEqual(snap["usage_tarot"], 1)
        self.assertEqual(snap["usage_planet"], 2)
        self.assertEqual(snap["usage_spectral"], 3)
        self.assertEqual(snap["usage_all"], 6)
        # Direct PlayerView-style current_round cash_out takes precedence.
        gs["current_round"] = {"cash_out": 4.0}
        snap2 = self.translator.translate_snapshot(gs)
        self.assertEqual(snap2["round_cash_out"], 4.0)

    def test_shop_and_pack_translation_exact(self) -> None:
        for builder in (_shop_case, _pack_case):
            gamestate, expected, expected_mask = builder()
            snapshot, mask = self.translator.translate(gamestate)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
            self.assertEqual(snapshot, expected)
            self.assertEqual(mask, expected_mask)

    def test_phase_aliases_and_casing(self) -> None:
        cases = {
            "BLIND_SELECT": "blind_select",
            "SELECTING_HAND": "selecting_hand",
            "ROUND_EVAL": "round_eval",
            "SHOP": "shop",
            "SMODS_BOOSTER_OPENED": "pack_opening",
            "BOOSTER_OPENED": "pack_opening",
            "PACK_OPENING": "pack_opening",
            "GAME_OVER": "game_over",
            "GAME_WON": "game_over",
        }
        for raw, expected_phase in cases.items():
            snapshot, mask = self.translator.translate({"state": raw})
            self.assertEqual(snapshot["phase"], expected_phase)
            self.assertEqual(mask["phase"], expected_phase)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
        # MENU/UNKNOWN are not coerced into terminal game_over phases.
        for raw in ("MENU", "UNKNOWN"):
            with self.assertRaises(StateTranslationError):
                self.translator.translate({"state": raw})

    def test_blind_view_and_boss_info_retained_all_phases(self) -> None:
        # blind_select SELECT slot now retains the on-deck blind view + target chips.
        gs_select = _base_gamestate(
            state="BLIND_SELECT",
            blinds=_blinds(small_status="SELECT"),
            round_num=0,
            ante_num=1,
        )
        snap_select, _mask = self.translator.translate(gs_select)
        validate_snapshot_dict(snap_select)
        self.assertEqual(
            snap_select["blind"],
            {
                "key": "bl_small",
                "name": "Small Blind",
                "slot": "Small",
                "chips_required": 300.0,
                "is_boss": False,
                "disabled": False,
                "mouth_hand": None,
                "eye_hands": [],
            },
        )
        self.assertEqual(snap_select["blind_chips"], 300.0)
        self.assertEqual(snap_select["blind_on_deck"], "Small")

        # Boss SELECT with alias disabled/mouth/eye details is retained phase-independently.
        gs_boss = _base_gamestate(
            state="BLIND_SELECT",
            blinds=_blinds(
                small_status="DEFEATED",
                boss_status="SELECT",
                boss_name="The Mouth",
                boss_score=1000.0,
            ),
            round_num=0,
            ante_num=1,
        )
        gs_boss["blind"] = {
            "disabled": True,
            "mouth_hand": "Flush",
            "eye_hands": ["Pair", "Flush"],
        }
        snap_boss, _ = self.translator.translate(gs_boss)
        validate_snapshot_dict(snap_boss)
        self.assertEqual(snap_boss["blind"]["key"], "bl_mouth")
        self.assertEqual(snap_boss["blind"]["name"], "The Mouth")
        self.assertEqual(snap_boss["blind"]["slot"], "Boss")
        self.assertEqual(snap_boss["blind"]["chips_required"], 1000.0)
        self.assertTrue(snap_boss["blind"]["is_boss"])
        self.assertTrue(snap_boss["blind"]["disabled"])
        self.assertEqual(snap_boss["blind"]["mouth_hand"], "Flush")
        self.assertEqual(snap_boss["blind"]["eye_hands"], ["Pair", "Flush"])
        self.assertEqual(snap_boss["blind_chips"], 1000.0)

        # Shop with canonical blind alias retains upcoming/active boss key & target chips.
        gs_shop_alias = _base_gamestate(
            state="SHOP",
            blinds=_blinds(small_status="DEFEATED"),
        )
        gs_shop_alias["blind"] = {
            "key": "bl_needle",
            "name": "The Needle",
            "slot": "Boss",
            "chips_required": 300.0,
            "is_boss": True,
            "disabled": False,
        }
        snap_alias, mask_alias = self.translator.translate(gs_shop_alias)
        validate_snapshot_dict(snap_alias)
        validate_mask_dict(mask_alias)
        self.assertEqual(snap_alias["blind"]["key"], "bl_needle")
        self.assertTrue(snap_alias["blind"]["is_boss"])
        self.assertFalse(snap_alias["blind"]["disabled"])
        self.assertEqual(snap_alias["blind"]["chips_required"], 300.0)
        self.assertEqual(snap_alias["blind_chips"], 300.0)
        self.assertEqual(snap_alias["blind_on_deck"], "Boss")

        # Shop with nested round.blind_on_deck=Boss retains upcoming boss view.
        gs_shop_round = _base_gamestate(
            state="SHOP",
            blinds=_blinds(
                small_status="DEFEATED",
                boss_status="UPCOMING",
                boss_name="The Wall",
                boss_score=600.0,
            ),
        )
        gs_shop_round["round"] = dict(gs_shop_round["round"])
        gs_shop_round["round"]["blind_on_deck"] = "boss"
        gs_shop_round["round"]["upcoming_boss_key"] = "The Wall"
        snap_round, _ = self.translator.translate(gs_shop_round)
        validate_snapshot_dict(snap_round)
        self.assertEqual(snap_round["blind"]["key"], "bl_wall")
        self.assertEqual(snap_round["blind"]["name"], "The Wall")
        self.assertEqual(snap_round["blind"]["slot"], "Boss")
        self.assertEqual(snap_round["blind"]["chips_required"], 600.0)
        self.assertTrue(snap_round["blind"]["is_boss"])
        self.assertEqual(snap_round["blind_chips"], 600.0)
        self.assertEqual(snap_round["blind_on_deck"], "Boss")
        self.assertEqual(snap_round["upcoming_boss_key"], "bl_wall")

        # Wrong-type/partial aliases fail safe and never raise.
        bad_variants = (
            None,
            "garbage",
            123,
            [],
            {},
            {"key": [], "score": "bad", "is_boss": "maybe", "eye_hands": "x"},
            {"disabled": {"nested": 1}},
        )
        for bad_blind in bad_variants:
            gs_bad = _base_gamestate(state="SHOP", blinds={})
            gs_bad["blind"] = bad_blind
            gs_bad["blind_on_deck"] = 123
            gs_bad["upcoming_boss_key"] = []
            snap_bad, mask_bad = self.translator.translate(gs_bad)
            validate_snapshot_dict(snap_bad)
            validate_mask_dict(mask_bad)
            self.assertIn("blind", snap_bad)
            if snap_bad["blind"] is not None:
                self.assertIn(snap_bad["blind"]["is_boss"], (True, False))
                self.assertIn(snap_bad["blind"]["disabled"], (True, False))
                self.assertIsInstance(snap_bad["blind"]["eye_hands"], list)

    def test_public_economy_and_tag_fields_alias_matrix(self) -> None:
        # Present top-level aliases (including pack_choices alias and tag objects).
        gs = _base_gamestate(state="SHOP", blinds={})
        gs["free_rerolls"] = 2
        gs["shop_free"] = True
        gs["pack_choices"] = 3
        gs["held_tags"] = ["Double Tag", {"key": "tag_investment"}, None]
        gs["blind_tags"] = ["Skip Tag", {"name": "Boss Tag"}]
        snap, mask = self.translator.translate(gs)
        validate_snapshot_dict(snap)
        validate_mask_dict(mask)
        self.assertEqual(snap["free_rerolls"], 2)
        self.assertTrue(snap["shop_free"])
        self.assertEqual(snap["pack_choices_left"], 3)
        self.assertEqual(snap["held_tags"], ["tag_double", "tag_investment"])
        self.assertEqual(snap["blind_tags"], ["tag_skip", "tag_boss"])

        # pack_choices_left takes precedence over pack_choices alias.
        gs_prec = copy.deepcopy(gs)
        gs_prec["pack_choices_left"] = 4
        gs_prec["pack_choices"] = 1
        snap_prec, _ = self.translator.translate(gs_prec)
        self.assertEqual(snap_prec["pack_choices_left"], 4)

        # Nested round/pack/sim/round_resets/fsd alias variants.
        gs_nested = _base_gamestate(state="SHOP", blinds={})
        gs_nested["round"] = dict(gs_nested["round"])
        gs_nested["round"]["free_rerolls"] = 1
        gs_nested["round"]["pack_choices_left"] = 2
        gs_nested["sim"] = {"shop_free": True}
        gs_nested["round_resets"] = {
            "blind_tags": {"Small": "Skip Tag", "Big": "Double Tag"}
        }
        gs_nested["fsd"] = {
            "held_tags": [{"name": "Investment Tag"}, "tag_skip"],
            "pack_choices": 1,
        }
        snap_nested, _ = self.translator.translate(gs_nested)
        validate_snapshot_dict(snap_nested)
        self.assertEqual(snap_nested["free_rerolls"], 1)
        self.assertTrue(snap_nested["shop_free"])
        self.assertEqual(snap_nested["pack_choices_left"], 2)
        self.assertEqual(snap_nested["blind_tags"], ["tag_skip", "tag_double"])
        self.assertEqual(snap_nested["held_tags"], ["tag_investment", "tag_skip"])

        # Old/partial payloads retain safe defaults.
        defaults_gs = _base_gamestate(state="SHOP", blinds={})
        snap_defaults, _ = self.translator.translate(defaults_gs)
        validate_snapshot_dict(snap_defaults)
        self.assertEqual(snap_defaults["free_rerolls"], 0)
        self.assertFalse(snap_defaults["shop_free"])
        self.assertEqual(snap_defaults["pack_choices_left"], 0)
        self.assertEqual(snap_defaults["held_tags"], [])
        self.assertEqual(snap_defaults["blind_tags"], [None, None])

        # Wrong-type matrix: every field must fall back safely without exceptions.
        wrong_values: tuple[Any, ...] = (
            None,
            "bad",
            123,
            [],
            {},
            True,
            float("nan"),
            10**400,
        )
        for field in (
            "free_rerolls",
            "shop_free",
            "pack_choices",
            "pack_choices_left",
            "held_tags",
            "blind_tags",
        ):
            for bad in wrong_values:
                gs_bad = _base_gamestate(state="SHOP", blinds={})
                gs_bad[field] = bad
                snap_bad, mask_bad = self.translator.translate(gs_bad)
                validate_snapshot_dict(snap_bad)
                validate_mask_dict(mask_bad)
                self.assertIsInstance(snap_bad["free_rerolls"], int)
                self.assertGreaterEqual(snap_bad["free_rerolls"], 0)
                self.assertIsInstance(snap_bad["shop_free"], bool)
                self.assertIsInstance(snap_bad["pack_choices_left"], int)
                self.assertGreaterEqual(snap_bad["pack_choices_left"], 0)
                self.assertIsInstance(snap_bad["held_tags"], list)
                self.assertIsInstance(snap_bad["blind_tags"], list)
                self.assertEqual(len(snap_bad["blind_tags"]), 2)

        # Nested wrong-type containers also fail safe.
        gs_nested_bad = _base_gamestate(state="SHOP", blinds={})
        gs_nested_bad["round"] = {
            **gs_nested_bad["round"],
            "free_rerolls": "oops",
            "pack_choices_left": [],
        }
        gs_nested_bad["sim"] = {"shop_free": "nope"}
        gs_nested_bad["pack"] = {"cards": [], "choices_remaining": "bad"}
        gs_nested_bad["held_tags"] = {"junk": 1}
        gs_nested_bad["blind_tags"] = 999
        snap_nb, _ = self.translator.translate(gs_nested_bad)
        validate_snapshot_dict(snap_nb)
        self.assertEqual(snap_nb["free_rerolls"], 0)
        self.assertFalse(snap_nb["shop_free"])
        self.assertEqual(snap_nb["pack_choices_left"], 0)
        self.assertEqual(snap_nb["held_tags"], [])
        self.assertEqual(snap_nb["blind_tags"], [None, None])

    def test_missing_and_empty_fields_are_safe(self) -> None:
        for gs in (
            {},
            {"state": "SELECTING_HAND"},
            {"state": "SHOP"},
            {"state": "SHOP", "shop": [], "vouchers": [], "packs": []},
            {"state": "SELECTING_HAND", "hand": {"cards": []}},
            {"state": "SMODS_BOOSTER_OPENED", "pack": {"cards": []}},
        ):
            snapshot, mask = self.translator.translate(gs)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
            self.assertEqual(snapshot["hand"], [])
        with self.assertRaises(StateTranslationError):
            self.translator.translate([])  # type: ignore[arg-type]
        with self.assertRaises(StateTranslationError):
            self.translator.translate({"state": 123})
        with self.assertRaises(StateTranslationError):
            self.translator.translate({"state": "NOT_A_REAL_STATE"})

    def test_rank_suit_enhancement_edition_seal_and_stickers(self) -> None:
        hand = [
            _bcard(
                "H_A",
                sort_id=7,
                set_name="DEFAULT",
                label="Base Card",
                suit_letter="H",
                rank_letter="A",
                modifier={"enhancement": "GLASS", "edition": "POLYCHROME", "seal": "RED"},
                state={"debuff": True},
            ),
            _bcard(
                "S_T",
                sort_id=8,
                set_name="ENHANCED",
                label="Stone Card",
                suit_letter="S",
                rank_letter="T",
                modifier={"enhancement": "STONE"},
            ),
            _bcard(
                "C_K",
                sort_id=9,
                set_name="DEFAULT",
                label="Base Card",
                suit_letter="C",
                rank_letter="K",
                state={"hidden": True},
            ),
        ]
        gs = _base_gamestate(state="SELECTING_HAND", hand=hand)
        snapshot, _mask = self.translator.translate(gs)
        plain = snapshot["hand"][0]
        self.assertEqual(plain["rank"], "Ace")
        self.assertEqual(plain["suit"], "Hearts")
        self.assertEqual(plain["enhancement"], "m_glass")
        self.assertEqual(plain["edition"], "polychrome")
        self.assertEqual(plain["seal"], "red")
        self.assertTrue(plain["debuffed"])
        self.assertEqual(plain["base_chips"], 11.0)
        stone = snapshot["hand"][1]
        self.assertEqual(stone["enhancement"], "m_stone")
        self.assertIsNone(stone["rank"])
        self.assertIsNone(stone["suit"])
        self.assertEqual(stone["base_chips"], 50.0)
        hidden = snapshot["hand"][2]
        self.assertIsNone(hidden["rank"])
        self.assertIsNone(hidden["suit"])
        self.assertEqual(hidden["sort_id"], 0)
        self.assertEqual(hidden["base_chips"], 0.0)

        joker = _bcard(
            "j_lucky_cat",
            sort_id=20,
            set_name="JOKER",
            label="Lucky Cat",
            modifier={
                "edition": "FOIL",
                "eternal": True,
                "perishable": 3,
                "rental": True,
            },
            state={"debuff": True},
            cost={"sell": 6, "buy": 8},
        )
        consumable = _bcard(
            "c_death",
            sort_id=21,
            set_name="TAROT",
            label="Death",
            cost={"sell": 1, "buy": 3},
        )
        gs2 = _base_gamestate(
            state="SELECTING_HAND", hand=[], jokers=[joker], consumables=[consumable]
        )
        snap2, mask2 = self.translator.translate(gs2)
        j = snap2["jokers"][0]
        self.assertEqual(j["key"], "j_lucky_cat")
        self.assertEqual(j["edition"], "foil")
        self.assertEqual(j["sell_cost"], 6)
        self.assertTrue(j["eternal"])
        self.assertTrue(j["perishable"])
        self.assertEqual(j["perish_tally"], 3.0)
        self.assertTrue(j["rental"])
        self.assertTrue(j["debuffed"])
        self.assertEqual(j["chips_val"], 50.0)  # Foil edition public bonus
        self.assertEqual(j["mult_val"], 0.0)
        self.assertEqual(j["x_mult_val"], 1.0)
        self.assertTrue(j["is_scaling"])
        self.assertEqual(j["scaling_counter"], 0.25)
        self.assertEqual(snap2["consumables"][0]["set"], "Tarot")
        self.assertEqual(mask2["sellable_joker_indices"], [])
        self.assertEqual(mask2["sellable_consumable_indices"], [0])

    def test_card_extra_aliases_and_defaults(self) -> None:
        hand = [
            _bcard(
                "D_Q",
                sort_id=1,
                set_name="DEFAULT",
                label="Base Card",
                suit_letter="D",
                rank_letter="Q",
                cost={"sell": 1, "buy": 1},
            )
        ]
        hand[0]["fsd"] = {"base_chips": 17.0, "forced_selection": True}
        joker = _joker_blueprint()
        joker["fsd"] = {
            "chips_val": 25.0,
            "mult_val": 8.0,
            "x_mult_val": 1.5,
            "is_scaling": True,
            "scaling_counter": 4.0,
            "perishable": True,
            "perish_tally": 2.0,
        }
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=[joker],
            blinds=_blinds(small_status="CURRENT"),
        )
        snap, mask = self.translator.translate(gs)
        self.assertEqual(snap["hand"][0]["base_chips"], 17.0)
        self.assertTrue(snap["hand"][0]["forced_selection"])
        self.assertEqual(mask["forced_hand_indices"], [0])
        j = snap["jokers"][0]
        self.assertEqual(j["chips_val"], 25.0)
        self.assertEqual(j["mult_val"], 8.0)
        self.assertEqual(j["x_mult_val"], 1.5)
        self.assertTrue(j["is_scaling"])
        self.assertEqual(j["scaling_counter"], 4.0)
        self.assertTrue(j["perishable"])
        self.assertEqual(j["perish_tally"], 2.0)

    def test_joker_ability_translation_and_v10_native_encoding(self) -> None:
        ability = {
            "mult": 5.0,
            "h_mult": 9.0,
            "h_x_mult": 2.0,
            "h_dollars": 3.0,
            "p_dollars": 4.0,
            "t_mult": 6.0,
            "t_chips": 40.0,
            "x_mult": 2.5,
            "h_size": 2.0,
            "d_size": 3.0,
            "extra_value": 7.0,
            "perma_bonus": 11.0,
            "bonus": 15.0,
            "hands_played_at_create": 8.0,
            "extra": {"chips": 1.5, "mult": 2.5},
            "forced_selection": True,
            "invis_rounds": 1.0,
            "caino_xmult": 2.0,
            "yorick_discards": 5.0,
            "burnt_hand": 1.5,
            "loyalty_remaining": 2.0,
            "to_do_poker_hand": "Flush",
            "couponed": True,
            "played_this_ante": True,
            "perma_debuff": True,
            "queue_negative_removal": True,
        }
        joker = _joker_blueprint()
        joker["ability"] = dict(ability)
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=[],
            jokers=[joker],
            blinds=_blinds(small_status="CURRENT"),
        )
        snap, _ = self.translator.translate(gs)
        j = snap["jokers"][0]
        self.assertEqual(j["mult"], 5.0)
        self.assertEqual(j["h_mult"], 9.0)
        self.assertEqual(j["h_x_mult"], 2.0)
        self.assertEqual(j["h_dollars"], 3.0)
        self.assertEqual(j["p_dollars"], 4.0)
        self.assertEqual(j["t_mult"], 6.0)
        self.assertEqual(j["t_chips"], 40.0)
        self.assertEqual(j["x_mult"], 2.5)
        self.assertEqual(j["extra_value"], 7.0)
        self.assertEqual(j["hands_played_at_create"], 8.0)
        self.assertEqual(j["extra"], {"chips": 1.5, "mult": 2.5})
        self.assertTrue(j["forced_selection"])
        self.assertEqual(j["invis_rounds"], 1.0)
        self.assertEqual(j["caino_xmult"], 2.0)
        self.assertEqual(j["yorick_discards"], 5.0)
        self.assertEqual(j["burnt_hand"], 1.5)
        self.assertEqual(j["loyalty_remaining"], 2.0)
        self.assertEqual(j["to_do_poker_hand"], "Flush")
        self.assertTrue(j["couponed"])
        self.assertTrue(j["played_this_ante"])
        self.assertTrue(j["perma_debuff"])
        self.assertTrue(j["queue_negative_removal"])

        # Absent ability payload keeps all schema keys at public defaults.
        default_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=[],
            jokers=[_joker_blueprint()],
        )
        default_snap, _ = self.translator.translate(default_gs)
        default_j = default_snap["jokers"][0]
        for key, value in _ability_defaults_expected().items():
            self.assertEqual(default_j[key], value, key)
        # Hidden joker exposes no ability values.
        hidden_joker = _joker_blueprint()
        hidden_joker["state"] = {"hidden": True}
        hidden_joker["ability"] = dict(ability)
        hidden_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=[],
            jokers=[hidden_joker],
        )
        hidden_snap, _ = self.translator.translate(hidden_gs)
        hidden_fields = hidden_snap["jokers"][0]
        self.assertEqual(hidden_fields["mult"], 0.0)
        self.assertEqual(hidden_fields["x_mult"], 0.0)
        self.assertIsNone(hidden_fields["extra"])
        self.assertFalse(hidden_fields["forced_selection"])

        # ShopItemView uses the same public ability translation.
        shop_card = _joker_blueprint(sort_id=210)
        shop_card["ability"] = dict(ability)
        shop_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=[],
            shop=[shop_card],
            vouchers=[],
            packs=[],
        )
        shop_snap, _ = self.translator.translate(shop_gs)
        shop_item = shop_snap["shop_items"][0]
        self.assertEqual(shop_item["mult"], 5.0)
        self.assertEqual(shop_item["h_mult"], 9.0)
        self.assertEqual(shop_item["x_mult"], 2.5)
        self.assertEqual(shop_item["extra"], {"chips": 1.5, "mult": 2.5})
        self.assertEqual(shop_item["to_do_poker_hand"], "Flush")

        # Native Rust v10_zero_drop encoder consumes the translated public fields.
        try:
            from balatro_fsd import _native
        except Exception:  # pragma: no cover - lightweight stdlib-only discovery
            _native = None
        if _native is None:
            return
        from balatro_fsd.training.token_encoder import (
            GROUP_DIMS_V10,
            GROUP_FLAT_OFFSETS_V10,
        )

        global_feats, group_feats, _, _, _ = _native.encode_entity_tokens_json(
            json.dumps(snap), None, None, "v10_zero_drop", None
        )
        self.assertEqual(len(global_feats), 211)
        joker_off = int(GROUP_FLAT_OFFSETS_V10[1])
        joker_stride = int(GROUP_DIMS_V10["jokers"])
        row = [float(v) for v in group_feats[joker_off : joker_off + joker_stride]]
        appended = row[15:]
        self.assertEqual(len(appended), 28)
        self.assertAlmostEqual(appended[0], 5.0 / 30.0, places=5)
        self.assertAlmostEqual(appended[1], 9.0 / 30.0, places=5)
        self.assertAlmostEqual(appended[3], 3.0 / 10.0, places=5)
        self.assertAlmostEqual(
            appended[7], math.log1p(1.5) / 2.0, places=5
        )
        self.assertEqual(appended[14], 1.0)
        self.assertAlmostEqual(appended[15], 1.0 / 5.0, places=5)
        self.assertAlmostEqual(appended[17], 5.0 / 20.0, places=5)
        self.assertEqual(appended[20], 1.0)
        self.assertAlmostEqual(appended[21], 7.0 / 12.0, places=5)
        self.assertEqual(appended[22], 1.0)
        self.assertEqual(appended[23], 1.0)
        self.assertEqual(appended[24], 1.0)
        self.assertEqual(appended[25], 1.0)
        self.assertAlmostEqual(appended[26], math.log1p(4.0) / 4.0, places=5)
        self.assertEqual(appended[27], 1.0)

        shop_global, shop_groups, _, _, _ = _native.encode_entity_tokens_json(
            json.dumps(shop_snap), None, None, "v10_zero_drop", None
        )
        self.assertEqual(len(shop_global), 211)
        shop_off = int(GROUP_FLAT_OFFSETS_V10[3])
        shop_stride = int(GROUP_DIMS_V10["shop"])
        shop_row = [
            float(v) for v in shop_groups[shop_off : shop_off + shop_stride]
        ]
        self.assertAlmostEqual(shop_row[16], 5.0 / 30.0, places=5)
        self.assertAlmostEqual(shop_row[17], 9.0 / 30.0, places=5)
        self.assertAlmostEqual(shop_row[23], math.log1p(1.5) / 2.0, places=5)
        self.assertEqual(shop_row[30], 1.0)
        self.assertEqual(shop_row[36], 1.0)

    def test_public_state_only_seed_and_deck_order_ignored(self) -> None:
        gamestate, expected, _mask = _selecting_hand_case()
        base_snapshot, base_mask = self.translator.translate(gamestate)
        mutated = copy.deepcopy(gamestate)
        mutated["seed"] = "A_TOTALLY_DIFFERENT_SEED"
        mutated["cards"]["cards"] = list(reversed(mutated["cards"]["cards"]))
        mutated["round"]["chips"] = gamestate["round"]["chips"]
        snapshot, mask = self.translator.translate(mutated)
        self.assertNotIn("seed", snapshot)
        self.assertEqual(snapshot, base_snapshot)
        self.assertEqual(mask, base_mask)

    def test_fake_hidden_joker_and_hand_cards_do_not_leak_identity(self) -> None:
        joker = _joker_blueprint()
        joker["state"] = {"hidden": True}
        hand = _hand_cards_from_fixture()[:1]
        hand[0]["state"] = {"hidden": True}
        gs = _base_gamestate(state="SELECTING_HAND", hand=hand, jokers=[joker])
        snap, _ = self.translator.translate(gs)
        self.assertEqual(snap["jokers"][0]["key"], "hidden")
        self.assertEqual(snap["jokers"][0]["name"], "Hidden Joker")
        self.assertIsNone(snap["hand"][0]["rank"])
        self.assertIsNone(snap["hand"][0]["suit"])

    def test_deck_stake_modifiers_derived_from_public_rules(self) -> None:
        gs = _base_gamestate(state="SHOP", money=50, deck="GREEN", stake="GOLD")
        gs["used_vouchers"] = {"v_seed_money": "Seed Money"}
        gs["jokers"]["cards"] = [
            _bcard("j_to_the_moon", sort_id=1, set_name="JOKER", label="To the Moon")
        ]
        snap, _ = self.translator.translate(gs)
        self.assertEqual(snap["back"], "b_green")
        self.assertEqual(snap["stake"], 8)
        self.assertTrue(snap["no_interest"])
        self.assertEqual(snap["money_per_hand"], 2)
        self.assertEqual(snap["money_per_discard"], 1)
        self.assertEqual(snap["interest_cap"], 50)
        self.assertEqual(snap["interest_amount"], 2)
        self.assertTrue(snap["no_blind_reward_small"])
        self.assertEqual(snap["stake_scaling"], 3.0)
        self.assertTrue(snap["enable_eternals_in_shop"])
        self.assertTrue(snap["enable_perishables_in_shop"])
        self.assertTrue(snap["enable_rentals_in_shop"])
        plasma = _base_gamestate(state="SHOP", deck="PLASMA", stake="WHITE")
        plasma_snap, _ = self.translator.translate(plasma)
        self.assertEqual(plasma_snap["ante_scaling"], 2.0)
        ghost = _base_gamestate(state="SHOP", deck="GHOST", stake="WHITE")
        ghost_snap, _ = self.translator.translate(ghost)
        self.assertEqual(ghost_snap["spectral_rate"], 2.0)

    def test_mask_consumable_and_pack_targets(self) -> None:
        consumables = [
            _bcard("c_magician", sort_id=1, set_name="TAROT", label="The Magician"),
            _bcard("c_pluto", sort_id=2, set_name="PLANET", label="Pluto"),
            _bcard("c_ankh", sort_id=3, set_name="SPECTRAL", label="Ankh"),
        ]
        hand = _hand_cards_from_fixture()[:2]
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            consumables=consumables,
            jokers=[_joker_blueprint()],
        )
        snap, mask = self.translator.translate(gs)
        self.assertEqual(mask["usable_consumable_indices"], [0, 1, 2])
        # Adapter masks are metadata-only; hand targets come from the model card head.
        self.assertEqual(mask["usable_consumable_choices"][0], {"index": 0, "targets": None})
        self.assertEqual(mask["usable_consumable_choices"][1], {"index": 1, "targets": None})
        self.assertEqual(mask["usable_consumable_choices"][2], {"index": 2, "targets": None})

        # Targeted consumables cannot be used in SHOP; non-targeted can.
        shop_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            consumables=consumables,
            jokers=[_joker_blueprint()],
            money=10,
        )
        _snap, shop_mask = self.translator.translate(shop_gs)
        self.assertEqual(shop_mask["usable_consumable_indices"], [1, 2])

        pack_gs = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=hand,
            jokers=[_joker_blueprint()],
            pack=[
                _bcard("c_aura", sort_id=10, set_name="SPECTRAL", label="Aura"),
                _bcard("c_pluto", sort_id=11, set_name="PLANET", label="Pluto"),
            ],
        )
        _snap, pack_mask = self.translator.translate(pack_gs)
        self.assertEqual(pack_mask["pickable_pack_indices"], [0, 1])
        self.assertEqual(pack_mask["pickable_pack_choices"][0]["index"], 0)
        self.assertIsNone(pack_mask["pickable_pack_choices"][0]["targets"])
        self.assertIsNone(pack_mask["pickable_pack_choices"][1]["targets"])

    def test_empty_pack_opening_disables_skip_and_has_no_pack_actions(self) -> None:
        for gs in (
            {"state": "SMODS_BOOSTER_OPENED"},
            {"state": "SMODS_BOOSTER_OPENED", "pack": None},
            {"state": "SMODS_BOOSTER_OPENED", "pack": []},
            {"state": "SMODS_BOOSTER_OPENED", "pack": {"cards": []}},
            {"state": "SMODS_BOOSTER_OPENED", "pack_cards": None},
        ):
            snapshot, mask = self.translator.translate(gs)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
            self.assertEqual(snapshot["phase"], "pack_opening")
            self.assertEqual(snapshot["pack_cards"], [])
            self.assertFalse(mask["can_skip_pack"])
            self.assertEqual(mask["pickable_pack_indices"], [])
            self.assertEqual(mask["pickable_pack_choices"], [])
            self.assertEqual(mask["legal_action_count"], 0)
        # Normal populated packs preserve SkipPack/PickPack masking.
        _pop_snap, pop_mask = self.translator.translate(_pack_case()[0])
        self.assertTrue(pop_mask["can_skip_pack"])
        self.assertEqual(pop_mask["pickable_pack_indices"], [0, 1])
        self.assertEqual(pop_mask["legal_action_count"], 3)

    def test_consumable_mask_respects_joker_slots_and_ankh_rules(self) -> None:
        from balatro_fsd.card_targets import build_pointer_card_metadata

        def cons(key: str, sort_id: int, set_name: str) -> dict[str, Any]:
            return _bcard(key, sort_id=sort_id, set_name=set_name, label=key)

        hand = _hand_cards_from_fixture()
        slot_cons = [
            cons("c_judgement", 1, "TAROT"),
            cons("c_wraith", 2, "SPECTRAL"),
            cons("c_soul", 3, "SPECTRAL"),
            cons("c_ankh", 4, "SPECTRAL"),
        ]
        jokers5 = [_joker_blueprint(sort_id=101 + i) for i in range(5)]

        # 5/5 full: Judgement/Wraith/The Soul and Ankh (check_use) are illegal.
        gs_full = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=jokers5,
            consumables=slot_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        snap, mask = self.translator.translate(gs_full)
        self.assertEqual(snap["joker_limit"], 5)
        self.assertEqual(len(snap["jokers"]), 5)
        self.assertEqual(mask["usable_consumable_indices"], [])
        self.assertEqual(mask["usable_consumable_choices"], [])
        translator = ActionTranslator()
        for idx in range(4):
            with self.assertRaises(IllegalActionError):
                translator.translate(
                    ["UseConsumable", idx, None], snapshot=snap, mask=mask
                )
        meta = build_pointer_card_metadata(snap, mask)
        self.assertEqual(meta["card_active"], [0] * 9)
        if HAS_TORCH and HAS_NUMPY:
            from balatro_fsd.strategy.rl_policy import _pointer_legal_masks

            at_mask, ent_mask = _pointer_legal_masks(snap, [False] * 36, mask)
            self.assertFalse(at_mask[15])
            self.assertFalse(any(ent_mask[15]))

        # 4/5: one free slot makes all four legal.
        gs_free = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=jokers5[:4],
            consumables=slot_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        free_snap, free_mask = self.translator.translate(gs_free)
        self.assertEqual(free_snap["joker_limit"], 5)
        self.assertEqual(len(free_snap["jokers"]), 4)
        self.assertEqual(free_mask["usable_consumable_indices"], [0, 1, 2, 3])

        # Ankh exact rules: needs >=1 Joker and joker_slots > 1 and free slot (check_use).
        ankh = [cons("c_ankh", 1, "SPECTRAL")]
        one_joker = [_joker_blueprint(sort_id=150)]
        cases = [
            ([], 5, []),
            (one_joker, 5, [0]),
            (one_joker, 1, []),
        ]
        for jokers, limit, expected in cases:
            gs = _base_gamestate(
                state="SELECTING_HAND",
                hand=hand,
                jokers=jokers,
                consumables=ankh,
                joker_limit=limit,
                consumable_limit=2,
            )
            _s, m = self.translator.translate(gs)
            self.assertEqual(m["usable_consumable_indices"], expected)

        # Negative edition expands slots: 6/6 blocks, 5/6 allows.
        neg = _joker_blueprint(sort_id=200)
        neg["modifier"] = {"edition": "NEGATIVE"}
        plains = [_joker_blueprint(sort_id=201 + i) for i in range(5)]
        gs_6 = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=[neg, *plains],
            consumables=slot_cons,
            joker_limit=6,
            consumable_limit=4,
        )
        snap_6, mask_6 = self.translator.translate(gs_6)
        self.assertEqual(snap_6["joker_limit"], 6)
        self.assertEqual(len(snap_6["jokers"]), 6)
        self.assertEqual(mask_6["usable_consumable_indices"], [])

        gs_5of6 = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=[neg, *plains[:4]],
            consumables=slot_cons,
            joker_limit=6,
            consumable_limit=4,
        )
        snap_5, mask_5 = self.translator.translate(gs_5of6)
        self.assertEqual(snap_5["joker_limit"], 6)
        self.assertEqual(len(snap_5["jokers"]), 5)
        self.assertEqual(mask_5["usable_consumable_indices"], [0, 1, 2, 3])

    def test_consumable_mask_editions_aura_and_targetless_rules(self) -> None:
        from balatro_fsd.card_targets import build_pointer_card_metadata

        def cons(key: str, sort_id: int, set_name: str) -> dict[str, Any]:
            return _bcard(key, sort_id=sort_id, set_name=set_name, label=key)

        hand = _hand_cards_from_fixture()
        hand_ed = copy.deepcopy(hand)
        for card in hand_ed:
            card["modifier"] = {"edition": "FOIL"}
        jokers5 = [_joker_blueprint(sort_id=300 + i) for i in range(5)]
        foil_jokers = copy.deepcopy(jokers5)
        for joker in foil_jokers:
            joker["modifier"] = {"edition": "FOIL"}
        ed_cons = [
            cons("c_ectoplasm", 1, "SPECTRAL"),
            cons("c_hex", 2, "SPECTRAL"),
            cons("c_wheel_of_fortune", 3, "TAROT"),
            cons("c_aura", 4, "SPECTRAL"),
        ]

        # All jokers editioned: Ectoplasm/Hex/Wheel illegal; Aura is also masked out
        # because balatrobot `use` never highlights Aura's hand target.
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=foil_jokers,
            consumables=ed_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        _snap, mask = self.translator.translate(gs)
        self.assertEqual(mask["usable_consumable_indices"], [])

        # All hand cards editioned: Aura has no valid target either.
        gs_ed_hand = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand_ed,
            jokers=foil_jokers,
            consumables=ed_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        _snap, mask_ed_hand = self.translator.translate(gs_ed_hand)
        self.assertEqual(mask_ed_hand["usable_consumable_indices"], [])

        # One editionless Joker makes Ectoplasm/Hex/Wheel legal even at 5/5 full slots.
        jokers_mixed = [_joker_blueprint(sort_id=350), *foil_jokers[1:]]
        gs_mixed = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand_ed,
            jokers=jokers_mixed,
            consumables=ed_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        _snap, mask_mixed = self.translator.translate(gs_mixed)
        self.assertEqual(mask_mixed["usable_consumable_indices"], [0, 1, 2])

        # Pointer card-target metadata stays inactive for forbidden/illegal slots while
        # legal Strength carries target metadata; Planets stay target-less and Aura is
        # excluded from `use`.
        mixed_cons = [
            cons("c_judgement", 1, "TAROT"),
            cons("c_pluto", 2, "PLANET"),
            cons("c_aura", 3, "SPECTRAL"),
            cons("c_strength", 4, "TAROT"),
        ]
        gs_meta = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=jokers5,
            consumables=mixed_cons,
            joker_limit=5,
            consumable_limit=4,
        )
        snap_meta, mask_meta = self.translator.translate(gs_meta)
        self.assertEqual(mask_meta["usable_consumable_indices"], [1, 3])
        meta = build_pointer_card_metadata(snap_meta, mask_meta)
        self.assertEqual(meta["card_active"][:4], [0, 0, 0, 1])
        self.assertEqual(meta["card_min"][3:4], [1])
        self.assertEqual(meta["card_max"][3:4], [2])

        # Target-less spectral cards need hand size > 1 and are selecting_hand/pack only.
        familiar = [cons("c_familiar", 1, "SPECTRAL")]
        for hand_cards, state, expected in [
            (hand[:1], "SELECTING_HAND", []),
            (hand[:2], "SELECTING_HAND", [0]),
            (hand[:2], "SHOP", []),
        ]:
            gs = _base_gamestate(
                state=state,
                hand=hand_cards,
                consumables=familiar,
                joker_limit=5,
                consumable_limit=2,
            )
            _s, m = self.translator.translate(gs)
            self.assertEqual(m["usable_consumable_indices"], expected)
        pack_gs = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=hand[:2],
            jokers=[],
            pack=[cons("c_familiar", 1, "SPECTRAL")],
            joker_limit=5,
            consumable_limit=2,
        )
        _ps, pack_mask = self.translator.translate(pack_gs)
        self.assertEqual(pack_mask["pickable_pack_indices"], [0])
        pack_gs_one = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=hand[:1],
            jokers=[],
            pack=[cons("c_familiar", 1, "SPECTRAL")],
            joker_limit=5,
            consumable_limit=2,
        )
        _ps1, pack_mask_one = self.translator.translate(pack_gs_one)
        self.assertEqual(pack_mask_one["pickable_pack_indices"], [])

    def test_consumable_shop_and_pack_slot_gates(self) -> None:
        def cons(key: str, sort_id: int, set_name: str) -> dict[str, Any]:
            return _bcard(key, sort_id=sort_id, set_name=set_name, label=key)

        jokers5 = [_joker_blueprint(sort_id=400 + i) for i in range(5)]
        shop_cons = [
            cons("c_ankh", 1, "SPECTRAL"),
            cons("c_judgement", 2, "TAROT"),
            cons("c_pluto", 3, "PLANET"),
            cons("c_emperor", 4, "TAROT"),
        ]
        shop_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=jokers5,
            consumables=[],
            shop=shop_cons,
            money=50,
            joker_limit=5,
            consumable_limit=2,
        )
        _snap, shop_mask = self.translator.translate(shop_gs)
        # Ankh at 5/5 fails use.lua check_use; Judgement has no joker room.
        self.assertEqual(
            [c["index"] for c in shop_mask["buy_and_use_choices"]], [2, 3]
        )

        # Negative shop Joker is vanilla-legal at 5/5, but balatrobot buy.lua rejects
        # any Joker purchase at full slots (no Negative exception), so mask it out.
        neg_shop_joker = cons("j_joker", 1, "JOKER")
        neg_shop_joker["modifier"] = {"edition": "NEGATIVE"}
        neg_shop = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=jokers5,
            consumables=[],
            shop=[neg_shop_joker],
            money=50,
            joker_limit=5,
            consumable_limit=2,
        )
        _ns, neg_shop_mask = self.translator.translate(neg_shop)
        self.assertEqual(neg_shop_mask["buyable_shop_indices"], [])

        pack_cards = [
            cons("c_ankh", 1, "SPECTRAL"),
            cons("c_judgement", 2, "TAROT"),
            cons("c_pluto", 3, "PLANET"),
        ]
        pack_gs = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=_hand_cards_from_fixture()[:2],
            jokers=jokers5,
            consumables=[],
            pack=pack_cards,
            joker_limit=5,
            consumable_limit=2,
        )
        _ps, pack_mask = self.translator.translate(pack_gs)
        self.assertEqual(pack_mask["pickable_pack_indices"], [2])


class BalatroBotRPCClientTest(unittest.TestCase):
    def test_health_gamestate_id_increment_and_action_params(self) -> None:
        gamestate, _expected, _mask = _selecting_hand_case()

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return gamestate
            if method == "play":
                return gamestate
            raise _MockRPCError(-32001, f"bad method {method}", "BAD_REQUEST")

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=2.0)
        self.assertEqual(client.health(), {"status": "ok"})
        self.assertEqual(client.gamestate()["state"], "SELECTING_HAND")
        client.play([0, 2])
        ids = [req["id"] for req in server.requests]
        self.assertEqual(ids, [1, 2, 3])
        self.assertEqual(server.requests[2]["method"], "play")
        self.assertEqual(server.requests[2]["params"], {"cards": [0, 2]})
        self.assertTrue(all(req["jsonrpc"] == "2.0" for req in server.requests))

    def test_jsonrpc_error_response_parsed(self) -> None:
        def handler(_method: str, _params: dict[str, Any]) -> Any:
            raise _MockRPCError(-32002, "Action not allowed", "INVALID_STATE")

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=2.0)
        with self.assertRaises(BalatroBotRPCError) as ctx:
            client.gamestate()
        self.assertEqual(ctx.exception.code, -32002)
        self.assertEqual(ctx.exception.error_name, "INVALID_STATE")
        self.assertEqual(ctx.exception.data.get("name"), "INVALID_STATE")

    def test_timeout_raises_transport_error(self) -> None:
        server = MockBalatrobotServer(
            lambda method, _params: {"status": "ok"},
            response_delay_s=0.4,
        )
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=0.08)
        with self.assertRaises(BalatroBotTransportError):
            client.health()

    def test_invalid_json_and_bad_envelope_raise_protocol_error(self) -> None:
        server = MockBalatrobotServer(raw_response=b"not json at all")
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=1.0)
        with self.assertRaises(BalatroBotProtocolError):
            client.call("health", {})

        server2 = MockBalatrobotServer(
            raw_response=json.dumps(
                {"jsonrpc": "2.0", "result": {"status": "ok"}, "id": 999}
            ).encode()
        )
        self.addCleanup(server2.close)
        client2 = BalatroBotRPCClient(server2.url, timeout=1.0)
        with self.assertRaises(BalatroBotProtocolError):
            client2.call("health", {})

        server3 = MockBalatrobotServer(
            raw_response=json.dumps({"jsonrpc": "2.0", "id": 1}).encode()
        )
        self.addCleanup(server3.close)
        client3 = BalatroBotRPCClient(server3.url, timeout=1.0)
        with self.assertRaises(BalatroBotProtocolError):
            client3.call("health", {})

    def test_unreachable_server_raises_transport_error(self) -> None:
        server = MockBalatrobotServer(lambda _method, _params: {"status": "ok"})
        url = server.url
        server.close()
        client = BalatroBotRPCClient(url, timeout=0.5)
        with self.assertRaises(BalatroBotTransportError):
            client.health()


class ActionTranslatorUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.translator = ActionTranslator()

    def test_all_supported_canonical_actions_map_to_expected_methods(self) -> None:
        hand = _hand_cards_from_fixture()
        selecting_snapshot, selecting_mask = StateTranslator().translate(
            _base_gamestate(state="SELECTING_HAND", hand=hand)
        )
        play = self.translator.translate(
            ["PlayHand", [0, 2]], snapshot=selecting_snapshot, mask=selecting_mask
        )
        self.assertEqual([(c.method, c.params) for c in play], [("play", {"cards": [0, 2]})])
        discard = self.translator.translate(
            ["Discard", [1, 3, 5]],
            snapshot=selecting_snapshot,
            mask=selecting_mask,
        )
        self.assertEqual(
            [(c.method, c.params) for c in discard],
            [("discard", {"cards": [1, 3, 5]})],
        )

        blind_snapshot, blind_mask = StateTranslator().translate(
            _base_gamestate(
                state="BLIND_SELECT",
                hand=[],
                blinds=_blinds(small_status="SELECT"),
            )
        )
        self.assertEqual(
            self.translator.translate_one(
                ["SelectBlind"], snapshot=blind_snapshot, mask=blind_mask
            ),
            RPCCommand("select", {}),
        )
        self.assertEqual(
            self.translator.translate_one(
                ["SkipBlind"], snapshot=blind_snapshot, mask=blind_mask
            ).method,
            "skip",
        )

        round_snapshot, round_mask = StateTranslator().translate(
            _base_gamestate(
                state="ROUND_EVAL",
                hand=[],
                blinds=_blinds(small_status="DEFEATED"),
            )
        )
        self.assertEqual(
            self.translator.translate_one(
                ["CashOut"], snapshot=round_snapshot, mask=round_mask
            ).method,
            "cash_out",
        )

        shop_snapshot, shop_mask = StateTranslator().translate(_shop_case()[0])
        expectations = [
            (["BuyCard", 0], [("buy", {"card": 0})]),
            (["RedeemVoucher", 0], [("buy", {"voucher": 0})]),
            (["OpenBooster", 0], [("buy", {"pack": 0})]),
            (["Reroll"], [("reroll", {})]),
            (["NextRound"], [("next_round", {})]),
            (["SellCard", "jokers", 0], [("sell", {"joker": 0})]),
            (["BuyAndUse", 1, None], [("buy", {"card": 1}), ("use", {"consumable": 0})]),
        ]
        for action, expected in expectations:
            cmds = self.translator.translate(action, snapshot=shop_snapshot, mask=shop_mask)
            self.assertEqual([(c.method, c.params) for c in cmds], expected, action)

        pack_snapshot, pack_mask = StateTranslator().translate(_pack_case()[0])
        self.assertEqual(
            self.translator.translate_one(
                ["PickPackCard", 0, None], snapshot=pack_snapshot, mask=pack_mask
            ).as_tuple(),
            ("pack", {"card": 0}),
        )
        self.assertEqual(
            self.translator.translate_one(
                ["SkipPack"], snapshot=pack_snapshot, mask=pack_mask
            ).as_tuple(),
            ("pack", {"skip": True}),
        )

        consumable_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            consumables=[
                _bcard("c_magician", sort_id=1, set_name="TAROT", label="The Magician"),
                _bcard("c_pluto", sort_id=2, set_name="PLANET", label="Pluto"),
            ],
        )
        c_snap, c_mask = StateTranslator().translate(consumable_gs)
        self.assertEqual(
            self.translator.translate_one(
                ["UseConsumable", 0, [0]], snapshot=c_snap, mask=c_mask
            ).as_tuple(),
            ("use", {"consumable": 0, "cards": [0]}),
        )
        self.assertEqual(
            self.translator.translate_one(
                ["UseConsumable", 1, None], snapshot=c_snap, mask=c_mask
            ).as_tuple(),
            ("use", {"consumable": 1}),
        )
        self.assertEqual(
            self.translator.translate_one(
                ["SellCard", "consumables", 0], snapshot=c_snap, mask=c_mask
            ).as_tuple(),
            ("sell", {"consumable": 0}),
        )

    def test_model_output_dict_with_pointer_or_subset_card_indices(self) -> None:
        hand = _hand_cards_from_fixture()
        snapshot, mask = StateTranslator().translate(
            _base_gamestate(state="SELECTING_HAND", hand=hand)
        )
        for payload, expected_cards in (
            ({"macro": "PlayHand", "subset_cards": [0, 4]}, [0, 4]),
            ({"macro_id": 4, "pointer_card_indices": [1, 2, 3]}, [1, 2, 3]),
            ({"action": ["Discard", [7]], "subset_mask": (1 << 5) | (1 << 6)}, [5, 6]),
            ({"macro_action": ["PlayHand", [0]], "cards": [2]}, [2]),
        ):
            cmds = self.translator.translate(payload, snapshot=snapshot, mask=mask)
            self.assertEqual(len(cmds), 1)
            self.assertIn(cmds[0].method, ("play", "discard"))
            self.assertEqual(cmds[0].params["cards"], expected_cards)

    def test_illegal_actions_are_refused_before_any_rpc(self) -> None:
        hand = _hand_cards_from_fixture()
        snapshot, mask = StateTranslator().translate(
            _base_gamestate(state="SELECTING_HAND", hand=hand)
        )
        no_play_mask = dict(mask)
        no_play_mask["can_play_hand"] = False
        for action, mask_override, exc_type in (
            (["PlayHand", [0]], no_play_mask, IllegalActionError),
            (["PlayHand", []], mask, IllegalActionError),
            (["PlayHand", [0, 0]], mask, IllegalActionError),
            (["PlayHand", [0, 99]], mask, IllegalActionError),
            (["PlayHand", [0, 1, 2, 3, 4, 5]], mask, IllegalActionError),
            (["Discard", [-1]], mask, IllegalActionError),
            (["BuyCard", 0], mask, IllegalActionError),
            (["RerollBoss"], mask, IllegalActionError),
            (["NotARealAction", 0], mask, UnsupportedActionError),
            ({"macro": "PlayHand", "subset_mask": -1}, mask, IllegalActionError),
        ):
            use_mask = mask_override
            with self.assertRaises(exc_type):  # type: ignore[arg-type]
                self.translator.translate(action, snapshot=snapshot, mask=use_mask)

    def test_phase_gate_blocks_balatrobot_invalid_sell_in_round_eval(self) -> None:
        joker = _joker_blueprint()
        cons = _consumable_pluto()
        gs = _base_gamestate(
            state="ROUND_EVAL",
            hand=[],
            jokers=[joker],
            consumables=[cons],
            blinds=_blinds(small_status="DEFEATED"),
        )
        snapshot, mask = StateTranslator().translate(gs)
        self.assertEqual(mask["sellable_joker_indices"], [])
        self.assertEqual(mask["sellable_consumable_indices"], [])
        # Even with a forged mask, ActionTranslator still blocks invalid SellCard in round_eval.
        forged = dict(mask)
        forged["sellable_joker_indices"] = [0]
        with self.assertRaises(IllegalActionError):
            self.translator.translate(["SellCard", "jokers", 0], snapshot=snapshot, mask=forged)

    def test_eternal_joker_and_targeted_buy_and_use_guards(self) -> None:
        eternal = _joker_blueprint()
        eternal["modifier"] = {"eternal": True}
        gs = _base_gamestate(state="SHOP", hand=[], jokers=[eternal], money=20)
        snapshot, mask = StateTranslator().translate(gs)
        self.assertEqual(mask["sellable_joker_indices"], [])
        with self.assertRaises(IllegalActionError):
            self.translator.translate(["SellCard", "jokers", 0], snapshot=snapshot, mask=mask)
        shop_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            shop=[_bcard("c_magician", sort_id=1, set_name="TAROT", label="The Magician")],
            money=20,
        )
        shop_snap, shop_mask = StateTranslator().translate(shop_gs)
        self.assertEqual(shop_mask["buyable_shop_indices"], [0])
        self.assertEqual(shop_mask["buy_and_use_choices"], [])
        with self.assertRaises(IllegalActionError):
            self.translator.translate(["BuyAndUse", 0, None], snapshot=shop_snap, mask=shop_mask)

    def test_swap_jokers_right_maps_to_rearrange_permutation(self) -> None:
        gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=[_joker_blueprint(sort_id=1), _joker_blueprint(sort_id=2)],
            money=20,
        )
        snapshot, mask = StateTranslator().translate(gs)
        cmd = self.translator.translate_one(["SwapJokersRight", 0], snapshot=snapshot, mask=mask)
        self.assertEqual(cmd.as_tuple(), ("rearrange", {"jokers": [1, 0]}))
        cmd_left = self.translator.translate_one(
            ["SwapJokersLeft", 1], snapshot=snapshot, mask=mask
        )
        self.assertEqual(cmd_left.as_tuple(), ("rearrange", {"jokers": [1, 0]}))

    def test_fallback_action_is_legal_and_phase_appropriate(self) -> None:
        hand = _hand_cards_from_fixture()
        snapshot, mask = StateTranslator().translate(
            _base_gamestate(state="SELECTING_HAND", hand=hand)
        )
        fallback = self.translator.fallback_action(snapshot, mask)
        self.assertIsNotNone(fallback)
        cmds = self.translator.translate(fallback, snapshot=snapshot, mask=mask)
        self.assertEqual(cmds[0].method, "play")
        shop_snap, shop_mask = StateTranslator().translate(_shop_case()[0])
        self.assertEqual(self.translator.fallback_action(shop_snap, shop_mask), ["NextRound"])

    def test_empty_pack_opening_fallback_waits_and_skip_pack_is_refused(self) -> None:
        empty_gs = _base_gamestate(state="SMODS_BOOSTER_OPENED", hand=[], pack=[])
        snapshot, mask = StateTranslator().translate(empty_gs)
        self.assertFalse(mask["can_skip_pack"])
        self.assertIsNone(self.translator.fallback_action(snapshot, mask))
        forged_mask = dict(mask)
        forged_mask["can_skip_pack"] = True
        self.assertIsNone(self.translator.fallback_action(snapshot, forged_mask))
        for snapshot_override in (
            snapshot,
            {**snapshot, "pack_cards": None},
            {**snapshot, "pack_cards": {}},
            {**snapshot, "pack_cards": {"cards": []}},
        ):
            for use_mask in (mask, forged_mask):
                with self.assertRaises(IllegalActionError):
                    self.translator.translate(
                        ["SkipPack"], snapshot=snapshot_override, mask=use_mask
                    )
                with self.assertRaises(IllegalActionError):
                    self.translator.translate(25, snapshot=snapshot_override, mask=use_mask)
        # Populated packs keep existing SkipPack/PickPackCard translation.
        pack_snapshot, pack_mask = StateTranslator().translate(_pack_case()[0])
        self.assertTrue(pack_mask["can_skip_pack"])
        self.assertEqual(
            self.translator.translate_one(
                ["SkipPack"], snapshot=pack_snapshot, mask=pack_mask
            ).as_tuple(),
            ("pack", {"skip": True}),
        )
        self.assertEqual(
            self.translator.translate_one(
                ["PickPackCard", 0, None], snapshot=pack_snapshot, mask=pack_mask
            ).as_tuple(),
            ("pack", {"card": 0}),
        )
        self.assertEqual(
            self.translator.fallback_action(pack_snapshot, pack_mask),
            ["PickPackCard", 0, None],
        )
        # Non-empty dict-encoded pack_cards is also recognized as materialized.
        dict_snapshot = {
            **pack_snapshot,
            "pack_cards": {"cards": pack_snapshot["pack_cards"]},
        }
        self.assertEqual(
            self.translator.fallback_action(dict_snapshot, pack_mask),
            ["PickPackCard", 0, None],
        )
        self.assertEqual(
            self.translator.translate_one(
                ["SkipPack"], snapshot=dict_snapshot, mask=pack_mask
            ).as_tuple(),
            ("pack", {"skip": True}),
        )


# ---------------------------------------------------------------------------
# Torch / numpy CPU-only tests: 0-ULP parity, checkpoints, mock E2E
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TorchCPUAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ckpt_path = Path(cls._tmp.name) / "synthetic_v36a.pt"
        cls.state_dict, cls.ema_state_dict = _write_synthetic_v36a_checkpoint(
            cls.ckpt_path, seed=11
        )
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        cls.policy = TokenTransformerPolicy(cls.ckpt_path, device="cpu", use_ema=True)
        cls.policy_no_ema = TokenTransformerPolicy(cls.ckpt_path, device="cpu", use_ema=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @staticmethod
    def _observation_bundle(
        policy: Any, snapshot: dict[str, Any], mask: dict[str, Any]
    ) -> dict[str, Any]:
        import numpy as np
        import torch
        from balatro_fsd._native import physics_summary_json

        from balatro_fsd.strategy.rl_policy import _boss_impact_for_snapshot, _pointer_legal_masks
        from balatro_fsd.training.encoder import GLOBAL_DIM, encode_hybrid_obs_and_mask
        from balatro_fsd.training.token_encoder import TOKEN_GROUPS, encode_entity_tokens
        from balatro_fsd.training.token_online import slice_token_inputs_for_model

        obs_vec, amask = encode_hybrid_obs_and_mask(snapshot, mask, None)
        boss_impact = _boss_impact_for_snapshot(snapshot)
        payload = encode_entity_tokens(
            snapshot,
            global_feats=obs_vec[:GLOBAL_DIM],
            solver_feats=obs_vec[policy.SOLVER_START : policy.SOLVER_START + 4],
            boss_impact=boss_impact,
            obs_version=policy.obs_version,
        )
        physics_values = (
            list(physics_summary_json(json.dumps(snapshot), None))
            if policy.use_physics_skip
            else []
        )
        model = policy.model
        g_t = torch.tensor([payload["global"]], dtype=torch.float32, device="cpu")
        groups_t = [
            torch.tensor([payload["groups"][name]], dtype=torch.float32, device="cpu")
            for name in TOKEN_GROUPS
        ]
        cat_t = torch.tensor([payload["cat_ids"]], dtype=torch.long, device="cpu")
        pad_t = torch.tensor([payload["pad_mask"]], dtype=torch.bool, device="cpu")
        g_t, groups_t, cat_t, pad_t = slice_token_inputs_for_model(
            model, g_t, groups_t, cat_t, pad_t
        )
        kwargs: dict[str, Any] = {"privileged": None}
        if policy.use_physics_skip:
            kwargs["physics_summary"] = torch.tensor(
                [physics_values[: policy.physics_skip_dim]],
                dtype=torch.float32,
                device="cpu",
            )
        with torch.no_grad():
            if policy.policy_head_mode == "pointer_v1":
                at_mask, ent_mask = _pointer_legal_masks(snapshot, amask)
                at_mask_t = torch.tensor([at_mask], dtype=torch.bool, device="cpu")
                kwargs["entity_mask"] = torch.tensor([ent_mask], dtype=torch.bool, device="cpu")
                out = model(g_t, groups_t, cat_t, pad_t, **kwargs)
                logits = out["policy_logits"].float().masked_fill(~at_mask_t, -1e9)
                entity_logits = out["pointer_entity_logits"].float()
            else:
                m_t = torch.tensor([amask], dtype=torch.bool, device="cpu")
                out = model(g_t, groups_t, cat_t, pad_t, **kwargs)
                logits = out["policy_logits"].float().masked_fill(~m_t, -1e9)
                entity_logits = out["policy_logits"].float()
            p_win = torch.sigmoid(out["p_win_logit"][0]).float()
            value = out["value"].float()
        group_flat = np.concatenate(
            [
                np.asarray(payload["groups"][name], dtype=np.float32).reshape(-1)
                for name in TOKEN_GROUPS
            ]
        )
        return {
            "obs_vec": np.asarray(obs_vec, dtype=np.float32),
            "amask": np.asarray(amask, dtype=bool),
            "global": np.asarray(payload["global"], dtype=np.float32),
            "group_flat": group_flat,
            "cat_ids": np.asarray(payload["cat_ids"], dtype=np.int64),
            "pad_mask": np.asarray(payload["pad_mask"], dtype=bool),
            "physics_summary": np.asarray(physics_values, dtype=np.float32),
            "policy_logits": logits.detach().cpu().numpy(),
            "pointer_entity_logits": entity_logits.detach().cpu().numpy(),
            "p_win": p_win.detach().cpu().numpy(),
            "value": value.detach().cpu().numpy(),
        }

    def _assert_bundle_zero_ulp(self, a: dict[str, Any], b: dict[str, Any], label: str) -> None:
        import numpy as np

        self.assertEqual(set(a.keys()), set(b.keys()), label)
        for key in a:
            arr_a = a[key]
            arr_b = b[key]
            self.assertEqual(arr_a.shape, arr_b.shape, f"{label}:{key} shape")
            if arr_a.dtype.kind in ("b", "i", "u"):
                self.assertTrue(np.array_equal(arr_a, arr_b), f"{label}:{key} exact mismatch")
                continue
            diff = (
                float(np.max(np.abs(arr_a.astype(np.float64) - arr_b.astype(np.float64))))
                if arr_a.size
                else 0.0
            )
            self.assertEqual(diff, 0.0, f"{label}:{key} max_abs_diff={diff}")
            if arr_a.dtype == np.float32:
                self.assertTrue(
                    np.array_equal(arr_a.view(np.uint32), arr_b.view(np.uint32)),
                    f"{label}:{key} bitwise mismatch",
                )

    def test_synthetic_v36a_ema_load_and_privileged_none_cpu(self) -> None:
        import torch

        policy = self.policy
        self.assertTrue(policy.used_ema)
        self.assertEqual(policy.obs_version, "v9_all_deck")
        self.assertTrue(policy.use_physics_skip)
        self.assertEqual(policy.physics_skip_dim, 64)
        self.assertTrue(policy.use_nonlinear_physics_skip)
        self.assertTrue(policy.use_dual_privileged_critic)
        self.assertFalse(policy.model.use_bf16_autocast)
        self.assertFalse(policy.model.training)
        # Check EMA weights were selected (not the raw state_dict).
        name, tensor = next(iter(policy.model.state_dict().items()))
        self.assertTrue(torch.equal(tensor, self.ema_state_dict[name]))
        self.assertFalse(torch.equal(tensor, self.state_dict[name]))
        # --no-use-ema selects raw weights.
        self.assertFalse(self.policy_no_ema.used_ema)
        name2, tensor2 = next(iter(self.policy_no_ema.model.state_dict().items()))
        self.assertTrue(torch.equal(tensor2, self.state_dict[name2]))

        snapshot, mask = StateTranslator().translate(_selecting_hand_case()[0])
        from balatro_fsd.schema import OperationMode

        decision = policy.decide(snapshot, mask, mode=OperationMode.FSD, combat=None)
        self.assertIsNotNone(decision.action)
        self.assertTrue(decision.proposals)
        self.assertTrue(math.isfinite(decision.p_win))
        self.assertGreaterEqual(decision.p_win, 0.0)
        self.assertLessEqual(decision.p_win, 1.0)

    def test_no_ema_checkpoint_falls_back_safely_when_ema_requested(self) -> None:
        import torch

        ckpt_path = Path(self._tmp.name) / "synthetic_no_ema.pt"
        torch.save(
            {"config": _synthetic_v36a_config(), "state_dict": self.state_dict, "stats": {}},
            ckpt_path,
        )
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(ckpt_path, device="cpu", use_ema=True)
        self.assertTrue(policy.use_ema_requested)
        self.assertFalse(policy.used_ema)
        self.assertEqual(policy.obs_version, "v9_all_deck")
        snapshot, mask = StateTranslator().translate(_selecting_hand_case()[0])
        from balatro_fsd.schema import OperationMode

        decision = policy.decide(snapshot, mask, mode=OperationMode.FSD, combat=None)
        self.assertIsNotNone(decision.action)

    def test_real_v35a_ext_seg6_checkpoint_readonly_cpu(self) -> None:
        ckpt = _artifact_path("entity_token_v35a_ext_seg6.pt")
        if ckpt is None:
            self.skipTest("v35a_ext_seg6.pt artifact unavailable")
        from balatro_fsd.schema import OperationMode
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(ckpt, device="cpu", use_ema=True)
        self.assertTrue(policy.used_ema)
        self.assertEqual(policy.obs_version, "v9_all_deck")
        self.assertTrue(policy.use_dual_privileged_critic)
        self.assertFalse(policy.use_nonlinear_physics_skip)
        snapshot, mask = StateTranslator().translate(_shop_case()[0])
        decision = policy.decide(snapshot, mask, mode=OperationMode.FSD, combat=None)
        self.assertIsNotNone(decision.action)
        self.assertTrue(math.isfinite(decision.p_win))
        # Validate the chosen action is legal and translatable without sending anything.
        ActionTranslator().translate(decision.action, snapshot=snapshot, mask=mask)

    def test_pointer_live_consumable_uses_model_card_targets(self) -> None:
        from balatro_fsd.card_targets import (
            build_pointer_card_metadata,
            decode_target_mask,
        )
        from balatro_fsd.schema import OperationMode

        hand = _hand_cards_from_fixture()[:6]
        strength = _bcard(
            "c_strength", sort_id=51, set_name="TAROT", label="Strength"
        )
        gs = _base_gamestate(
            state="SELECTING_HAND", hand=hand, consumables=[strength]
        )
        snapshot, mask = StateTranslator().translate(gs)
        self.assertEqual(
            mask["usable_consumable_choices"], [{"index": 0, "targets": None}]
        )
        only_mask = dict(mask)
        only_mask.update(
            {
                "can_play_hand": False,
                "can_discard": False,
                "sellable_joker_indices": [],
                "sellable_consumable_indices": [],
                "usable_consumable_indices": [0],
                "usable_consumable_choices": [{"index": 0, "targets": None}],
            }
        )
        decision = self.policy.decide(
            snapshot, only_mask, mode=OperationMode.FSD, combat=None
        )
        self.assertIsNotNone(decision.action)
        assert decision.action is not None
        self.assertEqual(decision.action[0], "UseConsumable")
        self.assertEqual(decision.action[1], 0)
        targets = decision.action[2]
        self.assertIsInstance(targets, list)
        self.assertGreaterEqual(len(targets), 1)
        self.assertLessEqual(len(targets), 2)
        self.assertEqual(targets, sorted(targets))
        info = self.policy.last_card_target_info
        self.assertEqual(info["target_source"], "model")
        self.assertEqual(info["action_type"], 15)
        self.assertEqual(info["hand_targets"], targets)
        self.assertEqual(decode_target_mask(info["card_target_mask"]), targets)
        meta = build_pointer_card_metadata(snapshot, only_mask)
        self.assertEqual(meta["card_active"][0], 1)
        self.assertEqual((meta["card_min"][0], meta["card_max"][0]), (1, 2))
        cmd = ActionTranslator().translate_one(
            decision.action, snapshot=snapshot, mask=only_mask
        )
        self.assertEqual(cmd.method, "use")
        self.assertEqual(cmd.params, {"consumable": 0, "cards": targets})

    def test_pointer_live_pack_targets_and_forced_aura(self) -> None:
        from balatro_fsd.card_targets import decode_target_mask
        from balatro_fsd.schema import OperationMode

        hand = _hand_cards_from_fixture()[:5]
        aura = _bcard("c_aura", sort_id=61, set_name="SPECTRAL", label="Aura")
        gs = _base_gamestate(
            state="SMODS_BOOSTER_OPENED", hand=hand, pack=[aura], jokers=[]
        )
        snapshot, mask = StateTranslator().translate(gs)
        self.assertEqual(snapshot["phase"], "pack_opening")
        # Hand tokens remain present in pack_opening snapshots for card targeting.
        self.assertEqual(len(snapshot["hand"]), 5)
        self.assertEqual(
            mask["pickable_pack_choices"], [{"index": 0, "targets": None}]
        )
        only_mask = dict(mask)
        only_mask.update(
            {
                "can_skip_pack": False,
                "pickable_pack_indices": [0],
                "pickable_pack_choices": [{"index": 0, "targets": None}],
                "sellable_joker_indices": [],
                "sellable_consumable_indices": [],
            }
        )
        decision = self.policy.decide(
            snapshot, only_mask, mode=OperationMode.FSD, combat=None
        )
        self.assertIsNotNone(decision.action)
        assert decision.action is not None
        self.assertEqual(decision.action[0], "PickPackCard")
        self.assertEqual(decision.action[1], 0)
        targets = decision.action[2]
        self.assertIsInstance(targets, list)
        self.assertEqual(len(targets), 1)
        info = self.policy.last_card_target_info
        self.assertEqual(info["target_source"], "model")
        self.assertEqual(info["action_type"], 11)
        self.assertEqual(info["hand_targets"], targets)
        self.assertEqual(decode_target_mask(info["card_target_mask"]), targets)
        cmd = ActionTranslator().translate_one(
            decision.action, snapshot=snapshot, mask=only_mask
        )
        self.assertEqual(cmd.method, "pack")
        self.assertEqual(cmd.params, {"card": 0, "targets": targets})

        # Cerulean Bell forced target (editionless) is the only legal Aura target.
        snapshot_f = copy.deepcopy(snapshot)
        for idx, card in enumerate(snapshot_f["hand"]):
            card["forced_selection"] = idx == 2
            if idx == 1:
                card["edition"] = "Foil"
        only_mask_f = copy.deepcopy(only_mask)
        only_mask_f["forced_hand_indices"] = [2]
        decision_f = self.policy.decide(
            snapshot_f, only_mask_f, mode=OperationMode.FSD, combat=None
        )
        self.assertEqual(decision_f.action, ["PickPackCard", 0, [2]])
        self.assertEqual(self.policy.last_card_target_info["card_target_mask"], 1 << 2)
        cmd_f = ActionTranslator().translate_one(
            decision_f.action, snapshot=snapshot_f, mask=only_mask_f
        )
        self.assertEqual(cmd_f.params, {"card": 0, "targets": [2]})

    def test_live_physics_hint_and_probe_detail_wired(self) -> None:
        from unittest import mock

        from balatro_fsd.schema import OperationMode
        from balatro_fsd.strategy import rl_policy as rlp
        from balatro_fsd.strategy.combat_physics import (
            build_physics_summary_py,
            compute_physics_probe_py,
            estimate_boss_impact_py,
        )

        snapshot, mask = StateTranslator().translate(_shop_case()[0])
        snapshot = copy.deepcopy(snapshot)
        joker = {
            "index": 0,
            "sort_id": 900,
            "key": "j_joker",
            "name": "Joker",
            "edition": None,
            "sell_cost": 2,
            "eternal": False,
            "perishable": False,
            "rental": False,
            "debuffed": False,
            "chips_val": 0.0,
            "mult_val": 4.0,
            "x_mult_val": 1.0,
            "is_scaling": False,
            "scaling_counter": 0.0,
            "perish_tally": 0.0,
        }
        snapshot["jokers"] = [joker]
        snapshot["joker_limit"] = 5
        snapshot["shop_items"] = [
            {
                "index": 0,
                "key": "c_fool",
                "name": "The Fool",
                "set": "Tarot",
                "cost": 3,
                "edition": None,
                "chips_val": 0.0,
                "mult_val": 0.0,
                "x_mult_val": 0.0,
                "is_scaling": False,
                "scaling_counter": 0.0,
                "eternal": False,
                "perishable": False,
                "rental": False,
                "perish_tally": 0.0,
                "rank": None,
                "suit": None,
                "base_chips": 0.0,
                "is_playing_card": False,
                "enhancement": None,
                "seal": None,
            },
            {
                **joker,
                "index": 1,
                "sort_id": 901,
                "set": "Joker",
                "cost": 2,
                "name": "Joker Offer",
            },
        ]
        snapshot["pack_cards"] = [
            {
                **joker,
                "index": 0,
                "sort_id": 902,
                "set": "Joker",
                "name": "Pack Joker",
            }
        ]
        snapshot["phase"] = "shop"
        mask["phase"] = "shop"
        hint, detail = compute_physics_probe_py(snapshot, mask)
        self.assertGreater(detail["base_score_mean"], 0.0)
        self.assertNotEqual(hint["shop_delta_score"][1], 0.0)
        self.assertNotEqual(hint["pack_delta_score"][0], 0.0)
        self.assertNotEqual(hint["joker_drop_delta_score"][0], 0.0)

        captured: dict[str, Any] = {}
        orig_encode = rlp.encode_entity_tokens

        def _spy(*args: Any, **kwargs: Any) -> Any:
            captured["physics"] = kwargs.get("physics")
            return orig_encode(*args, **kwargs)

        with mock.patch.object(rlp, "encode_entity_tokens", side_effect=_spy):
            decision = self.policy.decide(
                snapshot, mask, mode=OperationMode.FSD, combat=None
            )
        self.assertIsNotNone(decision.action)
        self.assertIsInstance(captured.get("physics"), dict)
        phys = captured["physics"]
        self.assertNotEqual(phys["shop_delta_score"][1], 0.0)
        self.assertNotEqual(phys["pack_delta_score"][0], 0.0)
        self.assertNotEqual(phys["joker_drop_delta_score"][0], 0.0)

        _hint, boss_detail = estimate_boss_impact_py(snapshot)
        expected_ps = build_physics_summary_py(
            snapshot, None, None, boss_detail, probe_detail=detail
        )
        ps_t = self.policy._physics_summary_tensor(
            snapshot,
            None,
            boss_detail=boss_detail,
            probe_detail=detail,
        )
        self.assertIsNotNone(ps_t)
        assert ps_t is not None
        arr = ps_t[0].detach().cpu().tolist()
        self.assertGreater(arr[26], 0.0)
        self.assertGreater(arr[27], 0.0)
        self.assertGreater(arr[28], 0.0)
        self.assertNotEqual(arr[29], 0.0)
        self.assertNotEqual(arr[30], 0.0)
        self.assertNotEqual(arr[31], 0.0)
        for idx in range(26, 33):
            self.assertAlmostEqual(arr[idx], expected_ps[idx], places=6)

    def test_pointer_live_dense_slots_and_shop_reroll_guard(self) -> None:
        from unittest import mock

        from balatro_fsd.schema import OperationMode

        hand = _hand_cards_from_fixture()[:5]
        jokers = [
            _bcard(
                "j_joker",
                sort_id=700 + i,
                set_name="JOKER",
                label="Joker",
                cost={"sell": 2, "buy": 2},
            )
            for i in range(7)
        ]
        consumables = [
            _bcard("c_strength", sort_id=800, set_name="TAROT", label="Strength"),
            _bcard("c_pluto", sort_id=801, set_name="PLANET", label="Pluto"),
            _bcard("c_tower", sort_id=802, set_name="TAROT", label="Tower"),
            _bcard("c_jupiter", sort_id=803, set_name="PLANET", label="Jupiter"),
        ]
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=hand,
            jokers=jokers,
            consumables=consumables,
            joker_limit=7,
            consumable_limit=4,
        )
        snapshot, mask = StateTranslator().translate(gs)
        snapshot = copy.deepcopy(snapshot)

        # Only 6th joker sellable.
        only_sell6 = copy.deepcopy(mask)
        only_sell6.update(
            {
                "can_play_hand": False,
                "can_discard": False,
                "sellable_consumable_indices": [],
                "usable_consumable_indices": [],
                "usable_consumable_choices": [],
                "sellable_joker_indices": [6],
            }
        )
        dec6 = self.policy.decide(
            snapshot, only_sell6, mode=OperationMode.FSD, combat=None
        )
        self.assertEqual(dec6.action, ["SellCard", "jokers", 6])
        cmd6 = ActionTranslator().translate_one(
            dec6.action, snapshot=snapshot, mask=only_sell6
        )
        self.assertEqual(cmd6.as_tuple(), ("sell", {"joker": 6}))

        # Only 3rd targeted consumable (Strength) usable.
        only_use2 = copy.deepcopy(mask)
        only_use2.update(
            {
                "can_play_hand": False,
                "can_discard": False,
                "sellable_joker_indices": [],
                "sellable_consumable_indices": [],
                "usable_consumable_indices": [2],
                "usable_consumable_choices": [{"index": 2, "targets": None}],
            }
        )
        dec2 = self.policy.decide(
            snapshot, only_use2, mode=OperationMode.FSD, combat=None
        )
        self.assertIsNotNone(dec2.action)
        assert dec2.action is not None
        self.assertEqual(dec2.action[:2], ["UseConsumable", 2])
        self.assertIsInstance(dec2.action[2], list)
        self.assertTrue(dec2.action[2])
        cmd2 = ActionTranslator().translate_one(
            dec2.action, snapshot=snapshot, mask=only_use2
        )
        self.assertEqual(
            cmd2.as_tuple(), ("use", {"consumable": 2, "cards": dec2.action[2]})
        )

        # 4th non-targeted consumable (Jupiter) usable.
        only_use3 = copy.deepcopy(mask)
        only_use3.update(
            {
                "can_play_hand": False,
                "can_discard": False,
                "sellable_joker_indices": [],
                "sellable_consumable_indices": [],
                "usable_consumable_indices": [3],
                "usable_consumable_choices": [{"index": 3, "targets": None}],
            }
        )
        dec3 = self.policy.decide(
            snapshot, only_use3, mode=OperationMode.FSD, combat=None
        )
        self.assertEqual(dec3.action, ["UseConsumable", 3, None])
        cmd3 = ActionTranslator().translate_one(
            dec3.action, snapshot=snapshot, mask=only_use3
        )
        self.assertEqual(cmd3.as_tuple(), ("use", {"consumable": 3}))

        # Shop reroll safety bound: SHOP_REROLL_CAP (64) executed Rerolls then Reroll
        # selection forces NextRound; the old 3-reroll cap is gone.
        shop_snap, shop_mask = StateTranslator().translate(_shop_case()[0])
        shop_snap = copy.deepcopy(shop_snap)
        shop_mask = copy.deepcopy(shop_mask)
        orig_forward = self.policy.model.forward

        def _force_reroll_forward(*args: Any, **kwargs: Any) -> Any:
            out = dict(orig_forward(*args, **kwargs))
            logits = out["policy_logits"].clone()
            logits.fill_(-1000.0)
            logits[:, 9] = 1000.0
            out["policy_logits"] = logits
            return out

        self.policy._last_phase = ""
        self.policy._last_shop_key = None
        self.policy.rerolls_this_shop = 0
        with mock.patch.object(
            self.policy.model, "forward", side_effect=_force_reroll_forward
        ):
            for expected in range(1, SHOP_REROLL_CAP + 1):
                dec = self.policy.decide(
                    shop_snap, shop_mask, mode=OperationMode.FSD, combat=None
                )
                self.assertEqual(dec.action, ["Reroll"])
                info = self.policy.last_reroll_guard_info
                self.assertFalse(info["guard_overridden"])
                self.assertEqual(info["rerolls_this_shop"], expected)
                self.assertEqual(info["cap"], SHOP_REROLL_CAP)
            guarded = self.policy.decide(
                shop_snap, shop_mask, mode=OperationMode.FSD, combat=None
            )
            self.assertEqual(guarded.action, ["NextRound"])
            ginfo = self.policy.last_reroll_guard_info
            self.assertTrue(ginfo["guard_overridden"])
            self.assertEqual(ginfo["rerolls_this_shop"], SHOP_REROLL_CAP)
            self.assertEqual(ginfo["forced_action"], ["NextRound"])
            self.assertEqual(ginfo["original_action"], ["Reroll"])
            self.assertEqual(
                ActionTranslator().translate_one(
                    guarded.action, snapshot=shop_snap, mask=shop_mask
                ).method,
                "next_round",
            )
            # Next shop (new round key) resets reroll counter.
            next_shop = copy.deepcopy(shop_snap)
            next_shop["round"] = int(next_shop.get("round", 1)) + 1
            dec_next = self.policy.decide(
                next_shop, shop_mask, mode=OperationMode.FSD, combat=None
            )
            self.assertEqual(dec_next.action, ["Reroll"])
            self.assertEqual(
                self.policy.last_reroll_guard_info["rerolls_this_shop"], 1
            )
            self.assertFalse(
                self.policy.last_reroll_guard_info["guard_overridden"]
            )

    def test_zero_ulp_parity_canonical_vs_translated_all_phases(self) -> None:
        from balatro_fsd.schema import OperationMode

        cases = [
            ("selecting_hand", *_selecting_hand_case()),
            ("shop", *_shop_case()),
            ("pack_opening", *_pack_case()),
        ]
        for label, gamestate, expected_snapshot, expected_mask in cases:
            translated_snapshot, translated_mask = StateTranslator().translate(gamestate)
            self.assertEqual(translated_snapshot, expected_snapshot, f"{label} snapshot")
            self.assertEqual(translated_mask, expected_mask, f"{label} mask")

            canon_bundle = self._observation_bundle(self.policy, expected_snapshot, expected_mask)
            trans_bundle = self._observation_bundle(
                self.policy, translated_snapshot, translated_mask
            )
            self._assert_bundle_zero_ulp(canon_bundle, trans_bundle, label)

            canon_dec = self.policy.decide(
                expected_snapshot, expected_mask, mode=OperationMode.FSD, combat=None
            )
            trans_dec = self.policy.decide(
                translated_snapshot, translated_mask, mode=OperationMode.FSD, combat=None
            )
            self.assertEqual(canon_dec.action, trans_dec.action, label)
            self.assertEqual(canon_dec.p_win, trans_dec.p_win, label)
            self.assertEqual(
                [p.action for p in canon_dec.proposals],
                [p.action for p in trans_dec.proposals],
                label,
            )
            self.assertEqual(
                [p.prob for p in canon_dec.proposals],
                [p.prob for p in trans_dec.proposals],
                label,
            )
            if trans_dec.action is not None:
                ActionTranslator().translate(
                    trans_dec.action, snapshot=translated_snapshot, mask=translated_mask
                )


def _load_cli_module():
    scripts_dir = str(REPO / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_balatrobot_agent as cli  # type: ignore

    return cli


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class MockJsonRpcEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ckpt_path = Path(cls._tmp.name) / "synthetic_v36a.pt"
        _write_synthetic_v36a_checkpoint(cls.ckpt_path, seed=5)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_full_loop_health_gamestate_inference_action_all_phases(self) -> None:
        cli = _load_cli_module()
        states = _e2e_states()
        server = MockBalatrobotServer(_make_scripted_chain_handler(states))
        self.addCleanup(server.close)
        log_path = Path(self._tmp.name) / "e2e.jsonl"
        if log_path.exists():
            log_path.unlink()
        stdout = io.StringIO()
        stderr = io.StringIO()
        from unittest import mock

        with (
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            mock.patch.object(cli, "ROUND_EVAL_CASH_OUT_SETTLE_S", 0.0),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--use-ema",
                    "--mode",
                    "auto",
                    "--delay-ms",
                    "0",
                    "--timeout-s",
                    "2.0",
                    "--max-steps",
                    str(len(states)),
                    "--log-jsonl",
                    str(log_path),
                ]
            )
        self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
        methods = [req["method"] for req in server.requests]
        self.assertEqual(methods[0], "health")
        self.assertIn("gamestate", methods)
        action_methods = set(methods) - {"health", "gamestate"}
        self.assertTrue(action_methods & {"select", "skip"}, action_methods)
        self.assertTrue(action_methods & {"play", "discard"}, action_methods)
        self.assertIn("cash_out", action_methods)
        self.assertTrue(action_methods & {"buy", "reroll", "next_round"}, action_methods)
        self.assertIn("pack", action_methods)
        # Each recorded action request carried JSON-RPC params object and matching id.
        for req in server.requests:
            self.assertEqual(req["jsonrpc"], "2.0")
            self.assertIn("id", req)
            self.assertIsInstance(req.get("params"), dict)
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        active_lines = [
            line
            for line in lines
            if line.get("action") is not None and not line.get("terminal")
        ]
        self.assertGreaterEqual(len(active_lines), 5)
        for line in active_lines:
            for key in (
                "timestamp",
                "step",
                "state",
                "action",
                "method",
                "params",
                "inference_ms",
                "probe_ms",
                "subset_ms",
                "model_ms",
                "rpc_ms",
                "hand_targets",
                "target_source",
                "target_mask",
                "rerolls_this_shop",
                "reroll_guard_overridden",
            ):
                self.assertIn(key, line)
            self.assertIsInstance(line["hand_targets"], list)
            self.assertIn(line["target_source"], ("none", "model", "fallback"))
            self.assertIsInstance(line["target_mask"], int)
            self.assertIsInstance(line["rerolls_this_shop"], int)
            self.assertIsInstance(line["reroll_guard_overridden"], bool)
            self.assertGreaterEqual(line["inference_ms"], 0.0)
            for latency_key in ("probe_ms", "subset_ms", "model_ms", "rpc_ms"):
                self.assertIsInstance(line[latency_key], (int, float))
                self.assertTrue(math.isfinite(line[latency_key]), latency_key)
                self.assertGreaterEqual(line[latency_key], 0.0, latency_key)
            self.assertLessEqual(
                line["probe_ms"] + line["subset_ms"] + line["model_ms"],
                line["inference_ms"] + 1.0,
                line,
            )
            self.assertFalse(line["dry_run"])

    def test_dump_gamestate_writes_raw_json_and_sends_no_action(self) -> None:
        cli = _load_cli_module()
        gamestate, _expected, _mask = _selecting_hand_case()
        server = MockBalatrobotServer(gamestate=gamestate)
        self.addCleanup(server.close)
        out_path = Path(self._tmp.name) / "dump" / "gamestate.json"
        if out_path.exists():
            out_path.unlink()
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--dump-gamestate",
                    str(out_path),
                ]
            )
        self.assertEqual(code, 0)
        self.assertTrue(out_path.exists())
        self.assertEqual(json.loads(out_path.read_text(encoding="utf-8")), gamestate)
        self.assertEqual([req["method"] for req in server.requests], ["gamestate"])

    def test_dry_run_sends_no_action_rpc_and_logs_action_and_latency(self) -> None:
        cli = _load_cli_module()
        gamestate = _selecting_hand_case()[0]
        server = MockBalatrobotServer(gamestate=gamestate)
        self.addCleanup(server.close)
        log_path = Path(self._tmp.name) / "dry.jsonl"
        if log_path.exists():
            log_path.unlink()
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--dry-run",
                    "--log-jsonl",
                    str(log_path),
                ]
            )
        self.assertEqual(code, 0)
        methods = [req["method"] for req in server.requests]
        self.assertEqual(methods, ["health", "gamestate"])
        text = stdout.getvalue()
        self.assertIn("dry-run", text)
        self.assertIn("infer=", text)
        self.assertTrue("PlayHand" in text or "Discard" in text, text)
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0]["dry_run"])
        self.assertIsNotNone(lines[0]["action"])
        self.assertIn("inference_ms", lines[0])
        for latency_key in ("probe_ms", "subset_ms", "model_ms", "rpc_ms"):
            self.assertIn(latency_key, lines[0])
            self.assertGreaterEqual(lines[0][latency_key], 0.0)

    def test_latency_breakdown_measures_probe_subset_model_sections(self) -> None:
        from unittest import mock

        import balatro_fsd.strategy.rl_policy as rl_policy_mod
        import balatro_fsd.training.token_model as token_model_mod

        cli = _load_cli_module()
        gamestate = _selecting_hand_case()[0]
        server = MockBalatrobotServer(gamestate=gamestate)
        self.addCleanup(server.close)
        log_path = Path(self._tmp.name) / "latency.jsonl"
        if log_path.exists():
            log_path.unlink()
        hud_dir = Path(self._tmp.name) / "latency_hud"
        hud_dir.mkdir(exist_ok=True)
        orig_probe = cli.compute_physics_probe_py
        orig_build_play = rl_policy_mod.build_play_subsets_py
        orig_forward = token_model_mod.BalatroEntityTokenTransformer.forward

        def slow_probe(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return orig_probe(*args, **kwargs)

        def slow_build_play(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return orig_build_play(*args, **kwargs)

        def slow_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.02)
            return orig_forward(self, *args, **kwargs)

        with (
            mock.patch.object(cli, "compute_physics_probe_py", side_effect=slow_probe),
            mock.patch.object(
                rl_policy_mod, "build_play_subsets_py", side_effect=slow_build_play
            ),
            mock.patch.object(
                token_model_mod.BalatroEntityTokenTransformer,
                "forward",
                slow_forward,
            ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--dry-run",
                    "--log-jsonl",
                    str(log_path),
                    "--hud-dir",
                    str(hud_dir),
                ]
            )
        self.assertEqual(code, 0)
        lines = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 1)
        line = lines[0]
        for key in ("probe_ms", "subset_ms", "model_ms", "rpc_ms", "inference_ms"):
            self.assertIn(key, line)
            self.assertGreaterEqual(line[key], 0.0)
        self.assertGreaterEqual(line["probe_ms"], 15.0, line)
        self.assertGreaterEqual(line["subset_ms"], 15.0, line)
        self.assertGreaterEqual(line["model_ms"], 15.0, line)
        self.assertGreaterEqual(
            line["inference_ms"],
            line["probe_ms"] + line["subset_ms"] + line["model_ms"] - 1.0,
            line,
        )
        hud_state = json.loads(
            (hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8")
        )
        for key in ("probe_ms", "subset_ms", "model_ms", "rpc_ms", "inference_ms"):
            self.assertIn(key, hud_state)
            self.assertGreaterEqual(hud_state[key], 0.0)
        self.assertGreaterEqual(hud_state["probe_ms"], 15.0, hud_state)
        self.assertGreaterEqual(hud_state["subset_ms"], 15.0, hud_state)
        self.assertGreaterEqual(hud_state["model_ms"], 15.0, hud_state)

    def test_step_mode_executes_after_enter_and_quits_on_eof(self) -> None:
        cli = _load_cli_module()
        states = _e2e_states()
        server = MockBalatrobotServer(_make_scripted_chain_handler(states))
        self.addCleanup(server.close)
        # Feed empty input -> step mode should treat EOF as safe stop without action.
        from unittest import mock

        stdout = io.StringIO()
        with (
            mock.patch("builtins.input", side_effect=EOFError),
            redirect_stdout(stdout),
            redirect_stderr(io.StringIO()),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    "step",
                    "--max-steps",
                    "1",
                ]
            )
        self.assertEqual(code, 0)
        methods = [req["method"] for req in server.requests]
        self.assertEqual(methods, ["health", "gamestate"])
        self.assertIn("step aborted", stdout.getvalue())

    def test_cli_handles_gamestate_rpc_error_and_timeout_cleanly(self) -> None:
        cli = _load_cli_module()

        def error_handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            raise _MockRPCError(-32000, "boom", "INTERNAL_ERROR")

        server = MockBalatrobotServer(error_handler)
        self.addCleanup(server.close)
        stdout = io.StringIO()
        stderr = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--game-closed-watchdog-s",
                    "0.1",
                ]
            )
        elapsed = time.monotonic() - started
        self.assertEqual(code, 0)
        self.assertIn("gamestate failed", stderr.getvalue())
        self.assertIn("game closed detected", stdout.getvalue())
        self.assertNotIn("RPC recovery timeout", stdout.getvalue())
        self.assertGreaterEqual(elapsed, 0.09)

        slow = MockBalatrobotServer(lambda method, _params: {"status": "ok"}, response_delay_s=0.4)
        self.addCleanup(slow.close)
        stderr2 = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr2):
            code2 = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    slow.url,
                    "--device",
                    "cpu",
                    "--timeout-s",
                    "0.08",
                    "--max-steps",
                    "1",
                ]
            )
        self.assertEqual(code2, 1)
        self.assertIn("health check failed", stderr2.getvalue())

    def test_cli_falls_back_safely_on_illegal_decision_action(self) -> None:
        cli = _load_cli_module()
        snapshot, mask = StateTranslator().translate(_shop_case()[0])
        from balatro_fsd.schema import ActionDecision, OperationMode

        decision = ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["RerollBoss"],  # unsupported by balatrobot
            proposals=[],
        )
        action, commands, used_fallback, note = cli.select_safe_plan(
            decision, snapshot, mask, ActionTranslator()
        )
        self.assertTrue(used_fallback)
        self.assertEqual(action, ["NextRound"])
        self.assertIsNotNone(commands)
        assert commands is not None
        self.assertEqual(commands[0].method, "next_round")
        self.assertIn("RerollBoss", note or "")

    def test_buy_and_use_partial_failure_never_executes_second_command(self) -> None:
        from unittest import mock

        from balatro_fsd.schema import ActionDecision, OperationMode
        from balatro_fsd.strategy import rl_policy as rl_policy_mod

        cli = _load_cli_module()
        shop_gs = _base_gamestate(
            state="SHOP",
            hand=[],
            jokers=[],
            consumables=[],
            shop=[_consumable_pluto(sort_id=941)],
            money=10,
        )
        calls: list[tuple[str, dict[str, Any]]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            calls.append((method, dict(params)))
            if method in ("health", "gamestate"):
                return shop_gs if method == "gamestate" else {"status": "ok"}
            if method == "buy":
                raise _MockRPCError(-32003, "buy refused", "NOT_ALLOWED")
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        orig_decide = rl_policy_mod.TokenTransformerPolicy.decide

        def forced_decide(
            self: Any, snapshot: dict[str, Any], mask: dict[str, Any], *args: Any, **kwargs: Any
        ) -> ActionDecision:
            if snapshot.get("phase") == "shop":
                self.last_card_target_info = {}
                self.last_reroll_guard_info = {}
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["BuyAndUse", 0, None],
                    proposals=[],
                )
            return orig_decide(self, snapshot, mask, *args, **kwargs)

        with (
            mock.patch.object(
                rl_policy_mod.TokenTransformerPolicy, "decide", forced_decide
            ),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    "auto",
                    "--delay-ms",
                    "0",
                    "--max-steps",
                    "1",
                    "--timeout-s",
                    "2.0",
                ]
            )
        self.assertEqual(code, 0)
        methods = [method for method, _params in calls]
        self.assertIn("buy", methods)
        self.assertNotIn("use", methods, methods)
        buy_params = [params for method, params in calls if method == "buy"]
        self.assertEqual(buy_params, [{"card": 0}])

    def test_empty_pack_select_safe_plan_never_returns_skip_pack(self) -> None:
        from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode

        cli = _load_cli_module()
        snapshot, mask = StateTranslator().translate(
            _base_gamestate(state="SMODS_BOOSTER_OPENED", hand=[], pack=[])
        )
        decision = ActionDecision(
            schema_version="1.0.0",
            mode=OperationMode.FSD,
            should_execute=True,
            action=["SkipPack"],
            proposals=[
                ActionProposal(action=["SkipPack"], score=0.1, prob=0.9, label="Skip Pack")
            ],
        )
        action, commands, used_fallback, note = cli.select_safe_plan(
            decision, snapshot, mask, ActionTranslator()
        )
        self.assertIsNone(action)
        self.assertIsNone(commands)
        self.assertFalse(used_fallback)
        self.assertIn("refused", note or "")
        forged_mask = dict(mask)
        forged_mask["can_skip_pack"] = True
        action2, commands2, _fallback2, note2 = cli.select_safe_plan(
            decision, snapshot, forged_mask, ActionTranslator()
        )
        self.assertIsNone(action2)
        self.assertIsNone(commands2)
        self.assertIn("refused", note2 or "")
        self.assertIn("no materialized pack cards", note2 or "")

    def test_pack_opening_empty_cards_waits_and_resumes_without_premature_action(self) -> None:
        cli = _load_cli_module()
        empty_pack = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=[],
            pack=[],
        )
        populated_pack = _pack_case()[0]
        gamestate_calls = {"n": 0}
        action_calls: list[tuple[str, dict[str, Any], int]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                gamestate_calls["n"] += 1
                cur = empty_pack if gamestate_calls["n"] < 4 else populated_pack
                return copy.deepcopy(cur)
            action_calls.append((method, dict(params), gamestate_calls["n"]))
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    "auto",
                    "--delay-ms",
                    "0",
                    "--max-steps",
                    "1",
                    "--pack-wait-s",
                    "2.0",
                    "--pack-poll-s",
                    "0.01",
                ]
            )
        self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
        self.assertGreaterEqual(gamestate_calls["n"], 4)
        self.assertEqual(len(action_calls), 1)
        method, _params, at_gamestate_call = action_calls[0]
        self.assertEqual(method, "pack")
        self.assertGreaterEqual(at_gamestate_call, 4)
        self.assertIn("pack_opening has 0 pack cards", stdout.getvalue())
        self.assertIn("pack cards materialized", stdout.getvalue())
        self.assertNotIn("warning:", stderr.getvalue())

    def test_pack_opening_empty_cards_timeout_warns_without_action_rpc(self) -> None:
        cli = _load_cli_module()
        empty_pack = _base_gamestate(
            state="SMODS_BOOSTER_OPENED",
            hand=[],
            pack=[],
        )
        action_calls: list[tuple[str, dict[str, Any]]] = []
        gamestate_calls = {"n": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                gamestate_calls["n"] += 1
                return copy.deepcopy(empty_pack)
            action_calls.append((method, dict(params)))
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "pack_wait.jsonl"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--max-steps",
                        "1",
                        "--pack-wait-s",
                        "0.05",
                        "--pack-poll-s",
                        "0.01",
                        "--log-jsonl",
                        str(log_path),
                    ]
                )
            self.assertEqual(code, 0, f"stdout={stdout.getvalue()} stderr={stderr.getvalue()}")
            self.assertEqual(action_calls, [])
            self.assertGreaterEqual(gamestate_calls["n"], 2)
            self.assertIn("warning:", stderr.getvalue())
            self.assertIn("0 pack cards", stderr.getvalue())
            self.assertIn("refusing to send pack actions", stderr.getvalue())
            records = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(records)
            self.assertTrue(all(record.get("action") is None for record in records))
            self.assertTrue(
                any(record.get("wait") == "pack_cards_empty" for record in records)
            )
            request_methods = [req["method"] for req in server.requests]
            self.assertTrue(
                set(request_methods) <= {"health", "gamestate"}, request_methods
            )

    def test_empty_hand_and_shop_policy_and_translator_are_safe(self) -> None:
        from balatro_fsd.schema import OperationMode

        for gs in (
            {"state": "SELECTING_HAND"},
            {"state": "SHOP"},
            {"state": "SMODS_BOOSTER_OPENED"},
        ):
            snapshot, mask = StateTranslator().translate(gs)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
            decision = self.policy_for_edge_case().decide(
                snapshot, mask, mode=OperationMode.FSD, combat=None
            )
            self.assertIsInstance(decision.source, str)
            # Empty-hand fallback may be rejected by the translator; that's the
            # intended safety guard (no illegal action is ever sent).
            with contextlib.suppress(Exception):
                ActionTranslator().translate(decision.action, snapshot=snapshot, mask=mask)

    def policy_for_edge_case(self):
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        return TokenTransformerPolicy(self.ckpt_path, device="cpu", use_ema=True)

    def test_cli_default_timeout_is_30s(self) -> None:
        cli = _load_cli_module()
        parser = cli.build_parser()
        args = parser.parse_args(["--checkpoint", "dummy.pt"])
        self.assertEqual(args.timeout_s, 30.0)
        self.assertFalse(args.auto_restart)
        self.assertEqual(args.restart_delay_s, 2.0)
        self.assertEqual(args.deck, "RED")
        self.assertEqual(args.stake, "WHITE")
        self.assertEqual(BalatroBotRPCClient().timeout, 30.0)

    def test_korean_locale_gamestate_translates_cleanly(self) -> None:
        kr_hand = [
            {
                "id": 1,
                "key": "D_A",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "D", "rank": "A", "effect": "다이아몬드 에이스 (+11 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
            {
                "id": 2,
                "key": "C_K",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "C", "rank": "K", "effect": "클로버 킹 (+10 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
            {
                "id": 3,
                "key": "C_Q",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "C", "rank": "Q", "effect": "클로버 퀸 (+10 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
            {
                "id": 4,
                "key": "C_J",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "C", "rank": "J", "effect": "클로버 잭 (+10 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
            {
                "id": 5,
                "key": "C_T",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "C", "rank": "T", "effect": "클로버 10 (+10 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
            {
                "id": 6,
                "key": "C_9",
                "set": "DEFAULT",
                "label": "기본 카드",
                "value": {"suit": "C", "rank": "9", "effect": "클로버 9 (+9 칩)"},
                "modifier": [],
                "state": [],
                "cost": {"sell": 1, "buy": 1},
            },
        ]
        kr_gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=kr_hand,
            blinds=_blinds(small_status="CURRENT"),
            deck="RED",
            stake="WHITE",
        )
        snapshot, mask = StateTranslator().translate(kr_gs)
        validate_snapshot_dict(snapshot)
        validate_mask_dict(mask)
        self.assertEqual(snapshot["stake"], 1)
        self.assertEqual(snapshot["back"], "b_red")
        self.assertEqual(snapshot["hand"][0]["rank"], "Ace")
        self.assertEqual(snapshot["hand"][0]["suit"], "Diamonds")
        self.assertEqual(snapshot["hand"][1]["rank"], "King")
        self.assertEqual(snapshot["hand"][1]["suit"], "Clubs")

        # Verify CPU policy inference handles Korean locale snapshot without fallback to [0]
        from balatro_fsd.schema import OperationMode

        policy = self.policy_for_edge_case()
        decision = policy.decide(snapshot, mask, mode=OperationMode.FSD, combat=None)
        self.assertIsNotNone(decision.action)
        self.assertNotEqual(decision.action, ["PlayHand", [0]])
        cmds = ActionTranslator().translate(decision.action, snapshot=snapshot, mask=mask)
        self.assertTrue(len(cmds) >= 1)

    def test_cli_auto_restart_and_hud_state_and_controls(self) -> None:
        cli = _load_cli_module()
        states = [
            _base_gamestate(state="BLIND_SELECT", blinds=_blinds(small_status="SELECT")),
            _base_gamestate(state="GAME_OVER", blinds=_blinds(small_status="CURRENT")),
            _base_gamestate(state="GAME_WON", blinds=_blinds(small_status="CURRENT")),
        ]
        states[2]["won"] = True
        idx_box = {"i": 0, "in_menu": False}
        start_calls: list[dict[str, Any]] = []
        rpc_seq: list[str] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            rpc_seq.append(method)
            if method == "health":
                return {"status": "ok"}
            if method == "menu":
                idx_box["in_menu"] = True
                return {"ok": True}
            if method == "gamestate":
                if idx_box["in_menu"]:
                    idx_box["in_menu"] = False
                    return {"state": "MENU"}
                i = min(idx_box["i"], len(states) - 1)
                idx_box["i"] += 1
                return copy.deepcopy(states[i])
            if method == "start":
                start_calls.append(dict(params))
                return {"ok": True}
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            jsonl_path = Path(tmp) / "auto_restart.jsonl"
            stdout = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--auto-restart",
                        "--restart-delay-s",
                        "0",
                        "--menu-wait-s",
                        "2",
                        "--menu-poll-s",
                        "0",
                        "--menu-stable-polls",
                        "1",
                        "--menu-cooldown-s",
                        "0",
                        "--post-start-cooldown-s",
                        "0",
                        "--deck",
                        "RED",
                        "--stake",
                        "WHITE",
                        "--hud-dir",
                        str(hud_dir),
                        "--max-steps",
                        "3",
                        "--log-jsonl",
                        str(jsonl_path),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(start_calls), 2)
            self.assertEqual(start_calls[0], {"deck": "RED", "stake": "WHITE"})
            self.assertEqual(start_calls[1], {"deck": "RED", "stake": "WHITE"})
            # Verify menu() -> gamestate(MENU) -> start() sequence every restart.
            self.assertEqual(rpc_seq.count("menu"), 2)
            for i, m in enumerate(rpc_seq):
                if m == "start":
                    self.assertGreaterEqual(i, 2)
                    self.assertEqual(rpc_seq[i - 2], "menu")
                    self.assertEqual(rpc_seq[i - 1], "gamestate")

            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # Step 1 active, step 2 loss (L=1), step 3 win (W=1)
            self.assertEqual(records[1]["outcome"], "loss")
            self.assertEqual(records[1]["wins"], 0)
            self.assertEqual(records[1]["losses"], 1)
            self.assertEqual(records[2]["outcome"], "win")
            self.assertEqual(records[2]["wins"], 1)
            self.assertEqual(records[2]["losses"], 1)

            hud_state_path = hud_dir / "fsd_hud_state.json"
            self.assertTrue(hud_state_path.exists())
            hud_state = json.loads(hud_state_path.read_text(encoding="utf-8"))
            self.assertEqual(hud_state["status"], "DISCONNECTED")
            self.assertEqual(hud_state["wins"], 1)
            self.assertEqual(hud_state["losses"], 1)

            # Verify F8/F9 control JSON read helper
            ctrl_path = hud_dir / "fsd_hud_control.json"
            ctrl_path.write_text(
                json.dumps({"paused": True, "auto_restart": False, "seq": 5}),
                encoding="utf-8",
            )
            ctrl = cli.read_hud_control(ctrl_path)
            self.assertIsNotNone(ctrl)
            assert ctrl is not None
            self.assertTrue(ctrl["paused"])
            self.assertFalse(ctrl["auto_restart"])
            self.assertEqual(ctrl["seq"], 5)

            # Verify atomic HUD state write
            cli.write_hud_state(hud_state_path, {"status": "PAUSED", "p_win": 0.85})
            updated = json.loads(hud_state_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["status"], "PAUSED")
            self.assertAlmostEqual(updated["p_win"], 0.85)

    def test_auto_restart_calls_menu_polls_until_menu_then_starts(self) -> None:
        cli = _load_cli_module()
        calls: list[str] = []
        poll_states = ["GAME_OVER", "GAME_OVER", "MENU", "GAME_OVER", "MENU", "MENU"]
        idx = {"i": 0}

        def handler(method: str, params: dict[str, Any]) -> Any:
            calls.append(method)
            if method == "menu":
                return {"ok": True}
            if method == "gamestate":
                st = poll_states[min(idx["i"], len(poll_states) - 1)]
                idx["i"] += 1
                return {"state": st}
            if method == "start":
                self.assertEqual(params, {"deck": "RED", "stake": "WHITE"})
                return {"ok": True}
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=5.0)
        ok = cli._restart_run(
            client,
            deck="RED",
            stake="WHITE",
            menu_timeout_s=2.0,
            menu_poll_s=0.0,
            menu_stable_polls=2,
            menu_cooldown_s=0.0,
        )
        self.assertTrue(ok)
        self.assertEqual(
            calls,
            [
                "menu",
                "gamestate",
                "gamestate",
                "gamestate",
                "gamestate",
                "gamestate",
                "gamestate",
                "start",
            ],
        )

    def test_sellable_masked_empty_in_non_sell_phases(self) -> None:
        translator = StateTranslator()
        joker = _joker_blueprint()
        cons = _consumable_pluto()
        for st in ("BLIND_SELECT", "ROUND_EVAL", "SMODS_BOOSTER_OPENED", "GAME_OVER"):
            gs = _base_gamestate(state=st, hand=[], jokers=[joker], consumables=[cons])
            _snap, mask = translator.translate(gs)
            self.assertEqual(mask["sellable_joker_indices"], [], f"state={st}")
            self.assertEqual(mask["sellable_consumable_indices"], [], f"state={st}")
        for st in ("SELECTING_HAND", "SHOP"):
            gs = _base_gamestate(state=st, hand=[], jokers=[joker], consumables=[cons])
            _snap, mask = translator.translate(gs)
            self.assertEqual(mask["sellable_joker_indices"], [0], f"state={st}")
            self.assertEqual(mask["sellable_consumable_indices"], [0], f"state={st}")

    def test_wait_for_server_polls_until_healthy_and_times_out(self) -> None:
        cli = _load_cli_module()
        attempts = {"n": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                attempts["n"] += 1
                if attempts["n"] < 3:
                    raise _MockRPCError(-32000, "starting", "NOT_READY")
                return {"status": "ok"}
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        client = BalatroBotRPCClient(server.url, timeout=5.0)
        self.assertTrue(cli.wait_for_server(client, timeout_s=2.0, poll_s=0.01))
        self.assertEqual(attempts["n"], 3)

        def fail_handler(_method: str, _params: dict[str, Any]) -> Any:
            raise _MockRPCError(-32000, "down", "NOT_READY")

        down = MockBalatrobotServer(fail_handler)
        self.addCleanup(down.close)
        self.assertFalse(
            cli.wait_for_server(
                BalatroBotRPCClient(down.url, timeout=2.0),
                timeout_s=0.05,
                poll_s=0.01,
            )
        )

    def test_exit_on_disconnect_exits_cleanly_after_threshold(self) -> None:
        cli = _load_cli_module()
        gs_calls = {"n": 0}

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                gs_calls["n"] += 1
                raise _MockRPCError(-32000, "gone", "INTERNAL_ERROR")
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        stdout = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            code = cli.run_agent(
                [
                    "--checkpoint",
                    str(self.ckpt_path),
                    "--url",
                    server.url,
                    "--device",
                    "cpu",
                    "--mode",
                    "auto",
                    "--delay-ms",
                    "0",
                    "--exit-on-disconnect",
                    "--disconnect-threshold",
                    "3",
                    "--game-closed-watchdog-s",
                    "0.5",
                ]
            )
        elapsed = time.monotonic() - started
        self.assertEqual(code, 0)
        # Threshold is compatibility-only; exit is bounded by the GAME_CLOSED
        # state-machine timer (0.5s), not by the old 3-failure count.
        self.assertGreaterEqual(elapsed, 0.45)
        self.assertIn("game closed detected", stdout.getvalue())
        self.assertNotIn("RPC recovery timeout", stdout.getvalue())
        self.assertGreaterEqual(gs_calls["n"], 3)
        self.assertLessEqual(gs_calls["n"], 10)

    def test_single_instance_lock_prevents_duplicate_and_cleans_up(self) -> None:
        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "fsd_agent.lock"
            # Live lock held by current PID? Simulate another live PID using os.getppid()
            # (or current PID is ignored by same-process acquire, so use ppid which is alive).
            live_pid = os.getppid()
            if live_pid > 0 and live_pid != os.getpid():
                lock_path.write_text(
                    json.dumps({"pid": live_pid, "started_at": time.time()}),
                    encoding="utf-8",
                )
                lock = cli.SingleInstanceLock(lock_path)
                self.assertFalse(lock.acquire())
            # Stale dead PID lock must be reclaimed and deleted on release.
            lock_path.write_text(
                json.dumps({"pid": 999999, "started_at": 1.0}),
                encoding="utf-8",
            )
            lock2 = cli.SingleInstanceLock(lock_path)
            self.assertTrue(lock2.acquire())
            self.assertTrue(lock_path.exists())
            lock2.release()
            self.assertFalse(lock_path.exists())

    def test_start_paused_waits_for_f8_resume(self) -> None:
        cli = _load_cli_module()
        gs = _base_gamestate(state="BLIND_SELECT", blinds=_blinds(small_status="SELECT"))

        def handler(method: str, _params: dict[str, Any]) -> Any:
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            ctrl_path = hud_dir / "fsd_hud_control.json"
            state_path = hud_dir / "fsd_hud_state.json"

            saw_paused = threading.Event()

            def _resume_later() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if state_path.exists():
                        try:
                            st = json.loads(state_path.read_text(encoding="utf-8"))
                            if st.get("status") == "PAUSED":
                                saw_paused.set()
                                ctrl_path.write_text(
                                    json.dumps({"paused": False, "seq": 1}),
                                    encoding="utf-8",
                                )
                                return
                        except Exception:
                            pass
                    time.sleep(0.05)

            t = threading.Thread(target=_resume_later, daemon=True)
            t.start()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--start-paused",
                        "--hud-dir",
                        str(hud_dir),
                        "--max-steps",
                        "1",
                    ]
                )
            t.join(timeout=2.0)
            self.assertEqual(code, 0)
            self.assertTrue(saw_paused.is_set())

    def test_setup_zero_shell_copies_mod_and_generates_config(self) -> None:
        setup_path = REPO / "scripts" / "win11" / "setup_zero_shell.py"
        spec = importlib.util.spec_from_file_location("setup_zero_shell", setup_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "BalatroFSD_HUD"
            with redirect_stdout(io.StringIO()):
                rc = mod.main(
                    [
                        "--repo-dir",
                        str(REPO),
                        "--target-dir",
                        str(dst),
                        "--device",
                        "cpu",
                        "--delay-ms",
                        "400",
                        "--deck",
                        "RED",
                        "--stake",
                        "WHITE",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((dst / "BalatroFSD_HUD.json").exists())
            self.assertTrue((dst / "BalatroFSD_HUD.lua").exists())
            cfg_path = dst / "fsd_hud_config.json"
            self.assertTrue(cfg_path.exists())
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in (
                "repo_dir",
                "pythonw_exe",
                "checkpoint",
                "url",
                "device",
                "delay_ms",
                "deck",
                "stake",
                "auto_launch",
                "start_paused",
                "auto_restart",
            ):
                self.assertIn(key, cfg)
            self.assertEqual(cfg["device"], "cpu")
            self.assertEqual(cfg["delay_ms"], 400)
            self.assertEqual(cfg["deck"], "RED")
            self.assertEqual(cfg["stake"], "WHITE")
            self.assertTrue(cfg["auto_launch"])
            self.assertFalse(cfg["start_paused"])
            self.assertTrue(cfg["auto_restart"])

            vbs_path = dst / "launch_agent.vbs"
            self.assertTrue(vbs_path.exists())
            vbs_text = vbs_path.read_text(encoding="utf-8")
            self.assertIn('CreateObject("WScript.Shell")', vbs_text)
            self.assertIn("shell.CurrentDirectory =", vbs_text)
            self.assertIn('wmi.Get("Win32_Process")', vbs_text)
            self.assertIn("startup.ShowWindow = 0", vbs_text)
            self.assertIn("startup.CreateFlags = 1024", vbs_text)
            self.assertIn("startup.EnvironmentVariables = envVars", vbs_text)
            self.assertIn("Set inParams.ProcessStartupInformation = startup", vbs_text)
            self.assertIn("Function BuildEnvVars(shell, srcPath)", vbs_text)
            self.assertNotIn("inParams.EnvironmentVariables", vbs_text)
            self.assertNotIn("shell.Run", vbs_text)
            self.assertIn("--log-file", vbs_text)
            self.assertIn("fsd_agent.log", vbs_text)
            self.assertIn('env("PYTHONPATH") =', vbs_text)
            self.assertIn('env("PYTHONUTF8") = "1"', vbs_text)
            self.assertIn("--wait-for-server", vbs_text)
            self.assertIn("--exit-on-disconnect", vbs_text)
            self.assertIn("--single-instance-lock", vbs_text)
            self.assertIn("--auto-restart", vbs_text)

            # Verify Windows path + space + quote escaping in build_launch_vbs
            win_cfg = {
                "repo_dir": "C:/My Repo/balatro-fsd",
                "pythonw_exe": "C:/My Repo/balatro-fsd/.venv/Scripts/pythonw.exe",
                "checkpoint": "C:/My Repo/balatro-fsd/artifacts/entity_token_v36a_seg6.pt",
                "url": "http://127.0.0.1:12346",
                "device": "cuda",
                "delay_ms": 400,
                "deck": "RED",
                "stake": "WHITE",
                "auto_launch": True,
                "start_paused": True,
                "auto_restart": True,
            }
            win_vbs = mod.build_launch_vbs(
                win_cfg, r"C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD"
            )
            self.assertIn(r'shell.CurrentDirectory = "C:\My Repo\balatro-fsd"', win_vbs)
            self.assertIn(r'""C:\My Repo\balatro-fsd\.venv\Scripts\pythonw.exe""', win_vbs)
            self.assertIn(r'""C:\My Repo\balatro-fsd\scripts\run_balatrobot_agent.py""', win_vbs)
            self.assertIn(
                r'""C:\BalatroData\Roaming\Balatro\Mods\BalatroFSD_HUD\fsd_agent.log""',
                win_vbs,
            )
            self.assertIn("--start-paused", win_vbs)

    def test_run_agent_log_file_and_none_stdio_pythonw_safe(self) -> None:
        from unittest import mock

        cli = _load_cli_module()
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "logs" / "fsd_agent.log"
            orig_out, orig_err = sys.stdout, sys.stderr
            try:
                sys.stdout = None  # type: ignore[assignment]
                sys.stderr = None  # type: ignore[assignment]
                # 1. --log-file captures output and survives None stdout/stderr
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        "http://127.0.0.1:1",
                        "--device",
                        "cpu",
                        "--log-file",
                        str(log_path),
                    ]
                )
                self.assertEqual(code, 1)
                self.assertIsNone(sys.stdout)
                self.assertIsNone(sys.stderr)
                log_text = log_path.read_text(encoding="utf-8")
                self.assertIn("health check failed", log_text)

                # 2. Uncaught startup/runtime exception writes full traceback to --log-file
                crash_log = Path(tmp) / "crash.log"
                with mock.patch.object(
                    cli, "_run_agent_locked", side_effect=RuntimeError("synthetic_boom")
                ):
                    code2 = cli.run_agent(
                        [
                            "--checkpoint",
                            str(self.ckpt_path),
                            "--url",
                            "http://127.0.0.1:1",
                            "--device",
                            "cpu",
                            "--log-file",
                            str(crash_log),
                        ]
                    )
                self.assertEqual(code2, 1)
                crash_text = crash_log.read_text(encoding="utf-8")
                self.assertIn("Traceback", crash_text)
                self.assertIn("RuntimeError: synthetic_boom", crash_text)

                # 3. Without --log-file and with None stdout/stderr, no AttributeError occurs
                code3 = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        "http://127.0.0.1:1",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(code3, 1)
                self.assertIsNone(sys.stdout)
                self.assertIsNone(sys.stderr)
            finally:
                sys.stdout = orig_out
                sys.stderr = orig_err

    def test_hud_lua_wscript_launch_unescape_and_dynamic_width(self) -> None:
        lua_path = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        lua = lua_path.read_text(encoding="utf-8")
        # Uses wscript.exe //B //Nologo launch_agent.vbs without nested cmd /c quote stripping
        self.assertIn("wscript.exe //B //Nologo", lua)
        self.assertIn("launch_agent.vbs", lua)
        self.assertNotIn("cmd /c set", lua)
        # Launch log & immediate visual feedback
        self.assertIn("fsd_hud_launch.log", lua)
        self.assertIn("LAUNCHING...", lua)
        # Dynamic width & height calculation via font:getWidth / getHeight
        self.assertIn("getWidth", lua)
        self.assertIn("getHeight", lua)
        self.assertIn("[F7] Mini  [F8] Pause  [F9] Auto  [F10] Run", lua)
        # Pure-Lua JSON string unescape handles backslashes, quotes, \r, \n, \t
        self.assertIn('nxt == "\\\\"', lua)
        self.assertIn('nxt == \'"\'', lua)
        self.assertIn('nxt == "r"', lua)
        self.assertIn('nxt == "n"', lua)
        self.assertIn('nxt == "t"', lua)
        # Dead helper removed
        self.assertNotIn("unescape_json_str", lua)

    def test_unusable_consumables_masked_including_fool_without_prior_tarot(self) -> None:
        translator = StateTranslator()
        fool = _bcard("c_fool", sort_id=501, set_name="TAROT", label="The Fool")
        wheel = _bcard("c_wheel_of_fortune", sort_id=502, set_name="TAROT", label="Wheel")
        gs_empty = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), consumables=[fool])
        _snap, mask = translator.translate(gs_empty)
        self.assertEqual(mask["usable_consumable_indices"], [])

        # c_fool pointing to itself is also unusable
        gs_self = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), consumables=[fool])
        gs_self["last_tarot_planet"] = "c_fool"
        _snap2, mask2 = translator.translate(gs_self)
        self.assertEqual(mask2["usable_consumable_indices"], [])

        # c_fool with a valid prior Tarot/Planet IS usable
        gs_ok = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), consumables=[fool])
        gs_ok["last_tarot_planet"] = "c_magician"
        _snap3, mask3 = translator.translate(gs_ok)
        self.assertEqual(mask3["usable_consumable_indices"], [0])

        # Wheel of Fortune requires at least one non-editioned joker
        gs_no_joker = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), jokers=[], consumables=[wheel])
        _snap4, mask4 = translator.translate(gs_no_joker)
        self.assertEqual(mask4["usable_consumable_indices"], [])

        foil_joker = _joker_blueprint()
        foil_joker["modifier"] = {"edition": "FOIL"}
        gs_all_ed = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), jokers=[foil_joker], consumables=[wheel])
        _snap5, mask5 = translator.translate(gs_all_ed)
        self.assertEqual(mask5["usable_consumable_indices"], [])

        gs_plain_joker = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), jokers=[_joker_blueprint()], consumables=[wheel])
        _snap6, mask6 = translator.translate(gs_plain_joker)
        self.assertEqual(mask6["usable_consumable_indices"], [0])

        # Explicit unusable/debuffed flags mask consumable out
        debuffed = _bcard("c_pluto", sort_id=503, set_name="PLANET", label="Pluto", state={"debuff": True})
        gs_deb = _base_gamestate(state="SELECTING_HAND", hand=_hand_cards_from_fixture(), consumables=[debuffed])
        _snap7, mask7 = translator.translate(gs_deb)
        self.assertEqual(mask7["usable_consumable_indices"], [])

    def test_rpc_action_refusal_is_non_fatal_and_picks_next_legal_action(self) -> None:
        from unittest import mock

        from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode

        cli = _load_cli_module()
        fool = _bcard("c_fool", sort_id=501, set_name="TAROT", label="The Fool")
        gs = _base_gamestate(
            state="SELECTING_HAND",
            hand=_hand_cards_from_fixture(),
            consumables=[fool],
        )
        gs["last_tarot_planet"] = "c_magician"
        rpc_calls: list[str] = []

        def handler(method: str, _params: dict[str, Any]) -> Any:
            rpc_calls.append(method)
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "use":
                raise _MockRPCError(-32003, "cannot use The Fool", "NOT_ALLOWED")
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)

        class _StubPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def decide(self, _snap: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["UseConsumable", 0, None],
                    proposals=[
                        ActionProposal(action=["UseConsumable", 0, None], score=0.5, prob=0.72, label="Use"),
                        ActionProposal(action=["Discard", [0, 1]], score=0.5, prob=0.28, label="Discard"),
                    ],
                    p_win=0.61,
                )

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            with (
                mock.patch("balatro_fsd.strategy.rl_policy.TokenTransformerPolicy", _StubPolicy),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--exit-on-disconnect",
                        "--disconnect-threshold",
                        "1",
                        "--hud-dir",
                        str(hud_dir),
                        "--max-steps",
                        "1",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("use", rpc_calls)
            self.assertIn("discard", rpc_calls)
            self.assertLess(rpc_calls.index("use"), rpc_calls.index("discard"))

            hud_state = json.loads((hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(hud_state["step"], 1)
            self.assertEqual(hud_state["action_kind"], "discard")
            self.assertTrue(hud_state["action_label"].startswith("Discard "))
            self.assertEqual(hud_state["target_area"], "hand")
            self.assertEqual(hud_state["target_indices"], [0, 1])
            self.assertEqual(hud_state["hand_targets"], [])
            self.assertEqual(hud_state["target_source"], "none")
            self.assertEqual(hud_state["target_mask"], 0)

    def test_hud_state_contains_human_readable_diegetic_fields(self) -> None:
        cli = _load_cli_module()
        gs, _exp_snap, _exp_mask = _selecting_hand_case()
        snap, _mask = StateTranslator().translate(gs)
        desc_play = cli.describe_action(["PlayHand", [0, 1]], snap)
        self.assertEqual(desc_play["action_kind"], "play")
        self.assertEqual(desc_play["target_area"], "hand")
        self.assertEqual(desc_play["target_indices"], [0, 1])
        self.assertTrue(desc_play["action_label"].startswith("Play "))

        shop_gs, _s2, _m2 = _shop_case()
        shop_snap, _ = StateTranslator().translate(shop_gs)
        desc_buy = cli.describe_action(["BuyCard", 0], shop_snap)
        self.assertEqual(desc_buy["action_kind"], "buy")
        self.assertEqual(desc_buy["target_area"], "shop")
        self.assertEqual(desc_buy["target_indices"], [0])
        self.assertEqual(desc_buy["action_label"], "Buy Blueprint")

        desc_sel = cli.describe_action(["SelectBlind"], shop_snap)
        self.assertEqual(desc_sel["action_kind"], "select")
        self.assertEqual(desc_sel["action_label"], "Select Small Blind")

        server = MockBalatrobotServer(
            lambda method, _p: {"status": "ok"} if method == "health" else (copy.deepcopy(gs) if method == "gamestate" else {"ok": True})
        )
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--hud-dir",
                        str(hud_dir),
                        "--max-steps",
                        "2",
                    ]
                )
            self.assertEqual(code, 0)
            st = json.loads((hud_dir / "fsd_hud_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["step"], 2)
            self.assertIn(st["action_kind"], ("play", "discard", "use", "sell", "other"))
            self.assertIsInstance(st["action_label"], str)
            self.assertIsInstance(st["target_indices"], list)
            self.assertIsInstance(st["hand_targets"], list)
            self.assertIn(st["target_source"], ("none", "model", "fallback"))
            self.assertIsInstance(st["target_mask"], int)
            self.assertIsInstance(st["top_candidates"], list)
            self.assertLessEqual(len(st["top_candidates"]), 2)
            for cand in st["top_candidates"]:
                self.assertIn("label", cand)
                self.assertIn("prob", cand)
            self.assertIsInstance(st["recent_actions"], list)
            self.assertEqual(len(st["recent_actions"]), 2)
            self.assertEqual(st["recent_actions"][0], st["action_label"])

    def test_target_telemetry_helper_model_and_fallback(self) -> None:
        cli = _load_cli_module()
        model_info = {
            "action_type": 15,
            "entity_slot": 27,
            "card_target_mask": 0b0101,
            "hand_targets": [0, 2],
            "target_source": "model",
        }
        tel = cli._target_telemetry(
            ["UseConsumable", 0, [0, 2]], model_info, used_fallback=False
        )
        self.assertEqual(tel["hand_targets"], [0, 2])
        self.assertEqual(tel["target_source"], "model")
        self.assertEqual(tel["target_mask"], 0b0101)
        # A deterministic fallback action never fabricates leading hand targets.
        tel_fb = cli._target_telemetry(
            ["PickPackCard", 0, None], None, used_fallback=True
        )
        self.assertEqual(tel_fb["hand_targets"], [])
        self.assertEqual(tel_fb["target_source"], "none")
        self.assertEqual(tel_fb["target_mask"], 0)
        # Explicit targets that differ from the model-selected ones are fallback-sourced.
        tel_other = cli._target_telemetry(
            ["PickPackCard", 0, [3]], model_info, used_fallback=True
        )
        self.assertEqual(tel_other["hand_targets"], [3])
        self.assertEqual(tel_other["target_source"], "fallback")
        self.assertEqual(tel_other["target_mask"], 0b1000)

    def test_not_allowed_consumable_refusal_blocks_same_state_retries(self) -> None:
        from unittest import mock

        from balatro_fsd.schema import ActionDecision, ActionProposal, OperationMode

        cli = _load_cli_module()
        denied: set[str] = set()
        for idx in range(cli.MAX_DENIED_CONSUMABLE_ACTIONS + 5):
            cli._record_denied_consumable_action(
                denied, ["UseConsumable", idx, [0]]
            )
        self.assertEqual(len(denied), cli.MAX_DENIED_CONSUMABLE_ACTIONS)

        hand = _hand_cards_from_fixture()[:3]
        strength = _bcard(
            "c_strength", sort_id=701, set_name="TAROT", label="Strength"
        )
        gs = _base_gamestate(
            state="SELECTING_HAND", hand=hand, consumables=[strength]
        )
        rpc_calls: list[str] = []
        use_calls: list[dict[str, Any]] = []

        def handler(method: str, params: dict[str, Any]) -> Any:
            rpc_calls.append(method)
            if method == "health":
                return {"status": "ok"}
            if method == "gamestate":
                return copy.deepcopy(gs)
            if method == "use":
                use_calls.append(dict(params))
                raise _MockRPCError(
                    -32003,
                    "Consumable 'Strength' cannot be used at this time",
                    "NOT_ALLOWED",
                )
            return {"ok": True}

        server = MockBalatrobotServer(handler)
        self.addCleanup(server.close)

        class _StubPolicy:
            obs_version = "v9_all_deck"
            used_ema = True

            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def decide(self, _snap: Any, _mask: Any, **_kw: Any) -> ActionDecision:
                return ActionDecision(
                    schema_version="1.0.0",
                    mode=OperationMode.FSD,
                    should_execute=True,
                    action=["UseConsumable", 0, [1, 2]],
                    proposals=[
                        ActionProposal(
                            action=["UseConsumable", 0, [0]],
                            score=0.4,
                            prob=0.2,
                            label="Use variant",
                        )
                    ],
                    p_win=0.5,
                )

        with tempfile.TemporaryDirectory() as tmp:
            hud_dir = Path(tmp) / "BalatroFSD_HUD"
            hud_dir.mkdir()
            log_path = Path(tmp) / "refusal.jsonl"
            with (
                mock.patch(
                    "balatro_fsd.strategy.rl_policy.TokenTransformerPolicy",
                    _StubPolicy,
                ),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                code = cli.run_agent(
                    [
                        "--checkpoint",
                        str(self.ckpt_path),
                        "--url",
                        server.url,
                        "--device",
                        "cpu",
                        "--mode",
                        "auto",
                        "--delay-ms",
                        "0",
                        "--hud-dir",
                        str(hud_dir),
                        "--log-jsonl",
                        str(log_path),
                        "--max-steps",
                        "1",
                    ]
                )
            records = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        self.assertEqual(code, 0)
        # The same consumable is attempted once; the alternative target proposal is also
        # blocked at the same state, and a safe fallback action executes.
        self.assertEqual(len(use_calls), 1)
        self.assertEqual(rpc_calls.count("use"), 1)
        self.assertIn("play", rpc_calls)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["action"], ["UseConsumable", 0, [1, 2]])
        self.assertIn("-32003", str(records[0]["error"]))
        self.assertEqual(records[1]["action"], ["PlayHand", [0]])
        self.assertIsNone(records[1]["error"])

    def test_hud_lua_diegetic_ui_autolaunch_and_f7_compact(self) -> None:
        lua_path = REPO / "mods" / "BalatroFSD_HUD" / "BalatroFSD_HUD.lua"
        lua = lua_path.read_text(encoding="utf-8")
        # Reliable love.update auto-launch hook
        self.assertIn("love.update", lua)
        self.assertIn("maybe_auto_launch", lua)
        self.assertIn("AUTO_LAUNCH_DELAY_S", lua)
        # Diegetic in-world card feedback (pcall guarded)
        self.assertIn("card_eval_status_text", lua)
        self.assertIn("juice_up", lua)
        for tag in ("AI PLAY", "AI DISCARD", "AI BUY", "AI USE", "AI SELL"):
            self.assertIn(tag, lua)
        # F7 compact/full toggle + mouse drag repositioning + rich array parsing
        self.assertIn('key == "f7"', lua)
        self.assertIn("HUD.ui.compact", lua)
        self.assertIn("love.mousepressed", lua)
        self.assertIn("love.mousemoved", lua)
        self.assertIn("love.mousereleased", lua)
        self.assertIn("top_candidates", lua)
        self.assertIn("recent_actions", lua)
        self.assertIn("target_indices", lua)
        self.assertIn("pcall(", lua)


if __name__ == "__main__":
    unittest.main()
