"""CPU-only tests for the Phase 4 Lua companion exporter, stream receiver, adapter."""

from __future__ import annotations

import copy
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from balatro_fsd.bridge.companion_stream import (
    AtomicJsonFallbackReader,
    CompanionStreamConfig,
    CompanionStreamProtocolError,
    PlayerViewStreamReceiver,
    PlayerViewTcpClient,
    decode_player_view_line,
    write_atomic_json,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    PlayerViewTranslationError,
    normalize_mask_dict,
    normalize_snapshot_dict,
    validate_player_view,
)
from balatro_fsd.schema import validate_mask_dict, validate_snapshot_dict

try:
    from lupa import LuaRuntime  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional runtime
    LuaRuntime = None  # type: ignore[assignment,misc]

REPO = Path(__file__).resolve().parents[2]
MOD_DIR = REPO / "mods" / "BalatroFSD_Exporter"
LUA_PATH = MOD_DIR / "BalatroFSD_Exporter.lua"
MOD_JSON_PATH = MOD_DIR / "BalatroFSD_Exporter.json"
FIXTURES = REPO / "tests" / "fixtures"
HAS_LUPA = LuaRuntime is not None

HAND_NAMES = [
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
]
SUITS = ("Spades", "Hearts", "Clubs", "Diamonds")
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace")
FRONT_SUIT = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
FRONT_RANK = {
    **{str(i): str(i) for i in range(2, 10)},
    "10": "T",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}
STATE_NAMES = {
    "blind_select": "BLIND_SELECT",
    "selecting_hand": "SELECTING_HAND",
    "round_eval": "ROUND_EVAL",
    "shop": "SHOP",
    "pack_opening": "SMODS_BOOSTER_OPENED",
    "game_over": "GAME_OVER",
}
STATE_IDS = {
    "BLIND_SELECT": 1,
    "SELECTING_HAND": 2,
    "ROUND_EVAL": 3,
    "SHOP": 4,
    "SMODS_BOOSTER_OPENED": 5,
    "GAME_OVER": 6,
}


def _lua_table(lua: Any, value: Any) -> Any:
    if isinstance(value, dict):
        table = lua.table()
        for key, item in value.items():
            if item is None:
                continue
            table[key] = _lua_table(lua, item)
        return table
    if isinstance(value, (list, tuple)):
        table = lua.table()
        for index, item in enumerate(value, 1):
            if item is None:
                continue
            table[index] = _lua_table(lua, item)
        return table
    return value


def _mock_card(
    key: str,
    *,
    sort_id: int,
    set_name: str | None = None,
    suit: str | None = None,
    rank: str | None = None,
    ability: dict[str, Any] | None = None,
    cost: int = 1,
    sell_cost: int = 1,
    facing: str = "front",
    edition: str | None = None,
    seal: str | None = None,
    debuff: bool = False,
    card_key: str | None = None,
    juice: Any = None,
    pinned: bool = False,
) -> dict[str, Any]:
    card: dict[str, Any] = {
        "sort_id": sort_id,
        "config": {"center": {"key": key}},
        "ability": {"set": set_name or ("Joker" if key.startswith("j_") else "")},
        "cost": cost,
        "sell_cost": sell_cost,
        "facing": facing,
        "debuff": debuff,
    }
    if ability:
        card["ability"].update(ability)
    if key.startswith("j_"):
        card["config"]["center"]["name"] = key
    if card_key:
        card["config"]["card_key"] = card_key
    if suit is not None and rank is not None:
        card["base"] = {"suit": suit, "value": rank}
    if edition is not None:
        card["edition"] = {"type": edition}
    if seal is not None:
        card["seal"] = seal
    if juice is not None:
        card["juice"] = juice
    if pinned:
        card["pinned"] = True
    return card


def _standard_deck() -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    sort_id = 5000
    for suit in SUITS:
        for rank in RANKS:
            sort_id += 1
            cards.append(
                _mock_card(
                    "c_base",
                    sort_id=sort_id,
                    set_name="Default",
                    suit=suit,
                    rank=rank,
                    card_key=f"{FRONT_SUIT[suit]}_{FRONT_RANK[rank]}",
                )
            )
    return cards


def _make_g(
    phase: str,
    *,
    game_overrides: dict[str, Any] | None = None,
    current_round: dict[str, Any] | None = None,
    round_resets: dict[str, Any] | None = None,
    hands_overrides: dict[str, dict[str, Any]] | None = None,
    hand: list[dict[str, Any]] | None = None,
    play: list[dict[str, Any]] | None = None,
    discard: list[dict[str, Any]] | None = None,
    jokers: list[dict[str, Any]] | None = None,
    consumables: list[dict[str, Any]] | None = None,
    deck: list[dict[str, Any]] | None = None,
    shop_jokers: list[dict[str, Any]] | None = None,
    shop_vouchers: list[dict[str, Any]] | None = None,
    shop_booster: list[dict[str, Any]] | None = None,
    pack_cards: list[dict[str, Any]] | None = None,
    blind: dict[str, Any] | None = None,
    shop_area: bool = False,
) -> dict[str, Any]:
    state_name = STATE_NAMES[phase]
    hands: dict[str, dict[str, Any]] = {}
    for name in HAND_NAMES:
        hands[name] = {
            "level": 1,
            "chips": 0,
            "mult": 0,
            "played": 0,
            "played_this_round": 0,
            "visible": True,
        }
    hands["Full House"].update({"chips": 40, "mult": 4, "played": 1})
    hands["Straight"].update({"chips": 30, "mult": 4, "played": 1})
    for name, patch in (hands_overrides or {}).items():
        hands[name].update(patch)

    game: dict[str, Any] = {
        "ante": 1,
        "round": 1,
        "dollars": 9,
        "stake": 1,
        "won": False,
        "chips": 0,
        "skips": 0,
        "hands_played": 2,
        "unused_discards": 2,
        "hand_size": 8,
        "joker_slots": 5,
        "consumable_slots": 2,
        "interest_cap": 25,
        "interest_amount": 1,
        "discount_percent": 0,
        "inflation": 0,
        "rental_rate": 3,
        "bankrupt_at": 0,
        "probabilities": {"normal": 1},
        "last_tarot_planet": None,
        "last_hand_played": "Straight",
        "blind_on_deck": "Small",
        "round_resets": {
            "ante": 1,
            "blind_choices": {
                "Small": "bl_small",
                "Big": "bl_big",
                "Boss": "bl_goad",
            },
            "blind_states": {
                "Small": "Upcoming",
                "Big": "Upcoming",
                "Boss": "Upcoming",
            },
            "blind_tags": {"Small": "tag_juggle", "Big": "tag_economy"},
            "boss_rerolled": False,
        },
        "current_round": {
            "hands_left": 4,
            "discards_left": 4,
            "hands_played": 0,
            "discards_used": 0,
            "reroll_cost": 5,
            "free_rerolls": 0,
            "dollars": 0,
            "most_played_poker_hand": "High Card",
        },
        "hands": hands,
        "used_vouchers": {},
        "tags": {},
        "selected_back": {"effect": {"center": {"key": "b_red"}}},
        "consumeable_usage_total": {},
    }
    if game_overrides:
        game.update(game_overrides)
    if current_round:
        game["current_round"].update(current_round)
    if round_resets:
        game["round_resets"].update(round_resets)

    g: dict[str, Any] = {
        "STATES": STATE_IDS,
        "STATE": STATE_IDS[state_name],
        "GAME": game,
        "P_BLINDS": {
            "bl_small": {"name": "Small Blind", "mult": 1, "dollars": 3},
            "bl_big": {"name": "Big Blind", "mult": 1.5, "dollars": 4},
            "bl_goad": {"name": "The Goad", "mult": 2, "dollars": 5, "boss": {}},
            "bl_arm": {"name": "The Arm", "mult": 2, "dollars": 5, "boss": {}},
            "bl_eye": {"name": "The Eye", "mult": 2, "dollars": 5, "boss": {}},
            "bl_mouth": {"name": "The Mouth", "mult": 2, "dollars": 5, "boss": {}},
        },
        "jokers": {"cards": jokers or []},
        "consumeables": {"cards": consumables or []},
        "hand": {"cards": hand or []},
        "play": {"cards": play or []},
        "discard": {"cards": discard or []},
        "deck": {"cards": _standard_deck() if deck is None else deck},
        "shop_jokers": {"cards": shop_jokers or []},
        "shop_vouchers": {"cards": shop_vouchers or []},
        "shop_booster": {"cards": shop_booster or []},
        "pack_cards": {"cards": pack_cards or []},
    }
    if blind is not None:
        g["GAME"]["blind"] = blind
    if shop_area:
        g["shop"] = {"cards": []}
    return g


def _load_player_view_fixture() -> dict[str, Any]:
    path = FIXTURES / "player_view" / "player_view_shop.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_sim_state_fixture() -> dict[str, Any]:
    path = FIXTURES / "player_view" / "sim_state_shop.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_exporter(with_mock_socket: bool = False):
    if LuaRuntime is None:
        raise unittest.SkipTest("lupa unavailable")
    lua = LuaRuntime(unpack_returned_tuples=True)
    if with_mock_socket:
        lua.execute(
            """
            MOCK_SOCKET_CALLS = {}
            MOCK_SOCKET_FAIL_CONNECT = false
            MOCK_SOCKET_FAIL_SEND = false
            package.loaded["socket"] = {
              tcp = function()
                local sock = {}
                function sock:settimeout(t) end
                function sock:connect(host, port)
                  table.insert(MOCK_SOCKET_CALLS, {"connect", host, port})
                  if MOCK_SOCKET_FAIL_CONNECT then return nil, "refused" end
                  self.connected = true
                  return 1
                end
                function sock:send(data)
                  table.insert(MOCK_SOCKET_CALLS, {"send", data})
                  if MOCK_SOCKET_FAIL_SEND then return nil, "closed" end
                  return #data
                end
                function sock:close()
                  table.insert(MOCK_SOCKET_CALLS, {"close"})
                end
                return sock
              end,
            }
            """
        )
    source = LUA_PATH.read_text(encoding="utf-8")
    fn = lua.eval(
        "function(src) local f, err = load(src, 'BalatroFSD_Exporter.lua'); "
        "if not f then return false, err end; local mod = f(); return true, mod end"
    )
    ok, result = fn(source)
    if not ok:
        raise AssertionError(f"Lua exporter failed to load: {result}")
    return lua, lua.globals().BalatroFSD_Exporter


def _configure(lua: Any, exporter: Any, opts: dict[str, Any]) -> None:
    exporter.configure(_lua_table(lua, opts))


def _socket_calls(lua: Any) -> list[list[Any]]:
    calls: list[list[Any]] = []
    table = lua.globals().MOCK_SOCKET_CALLS
    for index in range(1, len(table) + 1):
        row = table[index]
        calls.append([row[i] for i in range(1, len(row) + 1)])
    return calls


@unittest.skipUnless(HAS_LUPA, "lupa unavailable")
class LuaCompanionExporterTest(unittest.TestCase):
    def test_static_mod_structure_and_contract_markers(self) -> None:
        self.assertTrue(MOD_JSON_PATH.exists())
        self.assertTrue(LUA_PATH.exists())
        meta = json.loads(MOD_JSON_PATH.read_text(encoding="utf-8"))
        self.assertEqual(meta["id"], "balatro_fsd_exporter")
        self.assertEqual(meta["main_file"], "BalatroFSD_Exporter.lua")
        self.assertIn("Steamodded", meta["dependencies"][0])
        source = LUA_PATH.read_text(encoding="utf-8")
        self.assertIn('PLAYER_VIEW_FORMAT = "jackdaw.player_view/1"', source)
        self.assertIn('SCHEMA_VERSION = "1.0.0"', source)
        self.assertIn("write_atomic", source)
        self.assertIn("os.rename", source)
        self.assertIn("socket.tcp", source)
        # Seed/RNG may be read only inside the single E.extract_run_seed_from_game
        # helper; raw seed is exposed ONLY via the fsd_meta.seed diagnostic
        # side-channel (never on the public PlayerView body or StateSnapshot).
        self.assertIn("run_digest", source)
        self.assertIn('stable_hash_hex("fsd_run|"', source)
        self.assertIn("function E.extract_run_seed_from_game(game)", source)
        pseudorandom_lines = [
            line for line in source.splitlines() if "pseudorandom" in line
        ]
        self.assertEqual(len(pseudorandom_lines), 1, pseudorandom_lines)
        self.assertIn("local pr = game.pseudorandom", pseudorandom_lines[0])
        self.assertNotIn('"pseudorandom"', source)
        self.assertNotIn('"seed"', source)
        self.assertNotIn("out.seed", source)
        self.assertIn("meta.seed = life.run_seed", source)
        self.assertNotIn("sort_id", source)
        self.assertNotIn("vendor/", source)
        self.assertIn("NDJSON", source)
        self.assertIn("loopback", source.lower())

    def test_export_all_phases_valid_player_view_and_adapter(self) -> None:
        lua, exporter = _load_exporter()
        small = _mock_card(
            "c_base", sort_id=10, set_name="Default", suit="Hearts", rank="Ace", card_key="H_A"
        )
        blind_small = {
            "config": {
                "blind": {
                    "key": "bl_small",
                    "name": "Small Blind",
                    "mult": 1,
                    "dollars": 3,
                }
            },
            "chips": 300,
            "mult": 1,
            "dollars": 3,
            "boss": False,
            "disabled": False,
        }
        cases: list[tuple[str, dict[str, Any]]] = [
            ("blind_select", _make_g("blind_select", deck=[small])),
            ("selecting_hand", _make_g("selecting_hand", hand=[small], blind=blind_small, deck=[])),
            (
                "round_eval",
                _make_g(
                    "round_eval",
                    current_round={"dollars": 12},
                    game_overrides={"chips": 548},
                    deck=[],
                ),
            ),
            (
                "shop",
                _make_g(
                    "shop",
                    shop_jokers=[
                        _mock_card("c_fool", sort_id=30, set_name="Tarot", cost=3),
                        _mock_card("j_swashbuckler", sort_id=31, set_name="Joker", cost=4),
                    ],
                    shop_vouchers=[
                        _mock_card("v_crystal_ball", sort_id=32, set_name="Voucher", cost=10)
                    ],
                    shop_booster=[
                        _mock_card("p_buffoon_normal_1", sort_id=33, set_name="Booster", cost=4)
                    ],
                    deck=[],
                ),
            ),
            (
                "pack_opening",
                _make_g(
                    "pack_opening",
                    game_overrides={"pack_choices": 1, "pack_kind": "Arcana"},
                    pack_cards=[
                        _mock_card("j_joker", sort_id=40, set_name="Joker", cost=4),
                        _mock_card("c_strength", sort_id=41, set_name="Tarot", cost=3),
                    ],
                    deck=[],
                ),
            ),
            (
                "game_over",
                _make_g(
                    "game_over",
                    game_overrides={"won": True},
                    deck=[],
                ),
            ),
        ]
        adapter = PlayerViewAdapter()
        for expected_phase, mock_g in cases:
            lua.globals().G = _lua_table(lua, mock_g)
            raw = exporter.export_json()
            view = json.loads(raw)
            issues = validate_player_view(view)
            self.assertEqual(issues, [], f"phase={expected_phase} issues={issues}")
            self.assertEqual(view["phase"], expected_phase)
            self.assertEqual(view["format"], "jackdaw.player_view/1")
            snapshot, mask = adapter.translate(view)
            self.assertEqual(snapshot["phase"], expected_phase)
            validate_snapshot_dict(snapshot)
            validate_mask_dict(mask)
            if expected_phase == "round_eval":
                self.assertEqual(view["current_round"]["cash_out"], 12)
            if expected_phase == "shop":
                self.assertIsInstance(view["shop"], dict)
                self.assertEqual(
                    [c["key"] for c in view["shop"]["jokers"]],
                    ["c_fool", "j_swashbuckler"],
                )
            if expected_phase == "pack_opening":
                self.assertEqual(view["pack"]["kind"], "Arcana")
                self.assertEqual(view["pack"]["choices_remaining"], 1)
                self.assertEqual(
                    [c["key"] for c in view["pack"]["cards"]],
                    ["j_joker", "c_strength"],
                )

    def test_rich_player_view_fields_hidden_masking_and_no_hidden_leaks(self) -> None:
        lua, exporter = _load_exporter()
        hand_cards = [
            _mock_card(
                "m_glass",
                sort_id=111,
                set_name="Enhanced",
                suit="Spades",
                rank="Ace",
                card_key="S_A",
                ability={"bonus": 5, "perma_bonus": 7, "extra": 4},
                edition="polychrome",
                seal="Red",
                debuff=True,
            ),
            _mock_card(
                "c_base",
                sort_id=222,
                set_name="Default",
                suit="Hearts",
                rank="King",
                card_key="H_K",
                ability={"forced_selection": True},
            ),
            _mock_card(
                "m_stone",
                sort_id=333,
                set_name="Enhanced",
                suit="Diamonds",
                rank="5",
                card_key="D_5",
                facing="back",
                ability={"wheel_flipped": True, "bonus": 4, "perma_bonus": 1},
            ),
            _mock_card(
                "c_base",
                sort_id=444,
                set_name="Default",
                suit="Clubs",
                rank="9",
                card_key="C_9",
                facing="back",
                ability={"wheel_flipped": False},
            ),
        ]
        jokers = [
            _mock_card(
                "j_green_joker",
                sort_id=555,
                ability={
                    "mult": 12,
                    "perma_bonus": 2,
                    "extra": {"hand_add": 1, "discard_sub": 1},
                    "eternal": True,
                    "perishable": True,
                    "perish_tally": 3,
                    "rental": True,
                    "invisible_ignore": 99,
                },
                edition="polychrome",
                cost=10,
                sell_cost=5,
                pinned=True,
                juice=True,
            ),
            _mock_card(
                "j_wee",
                sort_id=556,
                facing="back",
                ability={"eternal": True},
            ),
            _mock_card(
                "j_caino",
                sort_id=557,
                ability={"caino_xmult": 4, "x_mult": 2, "played_this_ante": True},
            ),
            _mock_card(
                "j_invisible",
                sort_id=558,
                ability={"invis_rounds": 1, "to_do_poker_hand": "Flush", "couponed": True},
            ),
        ]
        consumables = [
            _mock_card(
                "c_fool",
                sort_id=559,
                set_name="Tarot",
                cost=3,
                sell_cost=1,
                edition="holo",
            ),
            _mock_card(
                "c_pluto",
                sort_id=560,
                set_name="Planet",
                cost=3,
                sell_cost=1,
            ),
        ]
        deck_cards = [
            _mock_card(
                "c_base",
                sort_id=700,
                set_name="Default",
                suit="Spades",
                rank="2",
                card_key="S_2",
                ability={"wheel_flipped": True},
            ),
            _mock_card(
                "m_stone",
                sort_id=701,
                set_name="Enhanced",
                suit="Spades",
                rank="4",
                card_key="S_4",
                ability={"perma_bonus": 2},
            ),
            _mock_card(
                "c_base",
                sort_id=702,
                set_name="Default",
                suit="Hearts",
                rank="Ace",
                card_key="H_A",
            ),
        ]
        discard_cards = [
            _mock_card(
                "c_base",
                sort_id=703,
                set_name="Default",
                suit="Clubs",
                rank="Queen",
                card_key="C_Q",
                facing="back",
                ability={"wheel_flipped": True},
            )
        ]
        round_resets = {
            "ante": 3,
            "blind_choices": {"Small": "bl_small", "Big": "bl_big", "Boss": "bl_arm"},
            "blind_states": {"Small": "Defeated", "Big": "Current", "Boss": "Upcoming"},
            "blind_tags": {"Small": "tag_orbital", "Big": "tag_handy"},
            "boss_rerolled": True,
        }
        game_overrides = {
            "round": 7,
            "dollars": 37,
            "stake": 8,
            "won": True,
            "chips": 1234,
            "skips": 2,
            "hands_played": 9,
            "unused_discards": 4,
            "hand_size": 9,
            "joker_slots": 6,
            "consumable_slots": 3,
            "interest_cap": 50,
            "interest_amount": 2,
            "discount_percent": 10,
            "inflation": 1,
            "rental_rate": 3,
            "bankrupt_at": -20,
            "last_tarot_planet": "c_pluto",
            "last_hand_played": "Flush",
            "blind_on_deck": "Big",
            "challenge": "c_omelette_1",
            "orbitals": None,
            "orbital_choices": {
                "3": {"Small": "Flush", "Big": "Straight", "Boss": "Pair"}
            },
            "used_vouchers": {"v_retcon": {}, "v_crystal_ball": {}},
            "tags": [{"key": "tag_handy"}, {"key": "tag_skip"}],
            "consumeable_usage_total": {"tarot": 2, "planet": 1, "all": 3},
            "selected_back": {"effect": {"center": {"key": "b_plasma"}}},
        }
        blind = {
            "config": {
                "blind": {
                    "key": "bl_eye",
                    "name": "The Eye",
                    "mult": 2,
                    "dollars": 5,
                }
            },
            "chips": 1500,
            "mult": 2,
            "dollars": 5,
            "boss": True,
            "disabled": False,
            "eye_hands": ["Pair", "Flush"],
            "mouth_hand": None,
            "triggered_hands": {"Flush": True, "Pair": True},
        }
        mock_g = _make_g(
            "selecting_hand",
            game_overrides=game_overrides,
            current_round={
                "hands_left": 2,
                "discards_left": 1,
                "hands_played": 2,
                "discards_used": 3,
                "reroll_cost": 7,
                "free_rerolls": 1,
                "dollars": 0,
                "idol_card": {"suit": "Spades", "rank": "Ace"},
                "mail_card": {"rank": "10"},
                "ancient_card": {"suit": "Hearts"},
                "castle_card": {"suit": "Diamonds"},
                "most_played_poker_hand": "Flush",
            },
            round_resets=round_resets,
            hands_overrides={"Flush": {"level": 3, "chips": 60, "mult": 7, "played": 5}},
            hand=hand_cards,
            jokers=jokers,
            consumables=consumables,
            deck=deck_cards,
            discard=discard_cards,
            blind=blind,
            shop_jokers=[
                _mock_card(
                    "j_idol",
                    sort_id=800,
                    ability={},
                )
            ],
            shop_vouchers=[
                _mock_card("v_crystal_ball", sort_id=801, set_name="Voucher", cost=10)
            ],
            shop_booster=[
                _mock_card("p_arcana_normal_1", sort_id=802, set_name="Booster", cost=4)
            ],
            shop_area=True,
        )
        mock_g["GAME"]["selected_back"]["effect"]["center"]["key"] = "b_plasma"
        mock_g["GAME"]["seed"] = "SEED_SHOULD_NOT_LEAK"
        mock_g["GAME"]["pseudorandom"] = {"seed": "RNG_SHOULD_NOT_LEAK"}
        lua.globals().G = _lua_table(lua, mock_g)
        raw = exporter.export_json()
        view = json.loads(raw)
        issues = validate_player_view(view)
        self.assertEqual(issues, [])
        self.assertNotIn("SEED_SHOULD_NOT_LEAK", raw)
        # Raw G.GAME.pseudorandom.seed is restricted solely to fsd_meta.seed for
        # offline JSONL diagnostic logging and MUST NOT appear in the public
        # PlayerView body or sanitized PlayerView.
        self.assertEqual(view["fsd_meta"].get("seed"), "RNG_SHOULD_NOT_LEAK")
        public_only = {k: v for k, v in view.items() if k != "fsd_meta"}
        public_raw = json.dumps(public_only)
        self.assertNotIn("RNG_SHOULD_NOT_LEAK", public_raw)
        self.assertNotIn('"seed"', public_raw)
        self.assertNotIn('"pseudorandom"', raw)
        self.assertNotIn('"sort_id"', raw)
        self.assertNotIn("424242", raw)
        forbidden_key_parts = ("seed", "pseudorandom", "rng")
        stack: list[Any] = [public_only]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for key, value in node.items():
                    low = str(key).lower()
                    for part in forbidden_key_parts:
                        self.assertNotIn(part, low, f"forbidden key {key!r}")
                    stack.append(value)
            elif isinstance(node, list):
                stack.extend(node)
        self.assertRegex(str(view["fsd_meta"].get("run_digest") or ""), r"^[0-9a-f]{24}$")

        # run/game/current_round/blinds/vouchers/tags/usage/phase
        self.assertEqual(view["phase"], "selecting_hand")
        self.assertEqual(view["run"]["back"], "b_plasma")
        self.assertEqual(view["run"]["stake"], 8)
        self.assertEqual(view["run"]["challenge"], "c_omelette_1")
        self.assertEqual(view["run"]["win_ante"], 8)
        self.assertTrue(view["run"]["won"])
        self.assertEqual(view["game"]["ante"], 3)
        self.assertEqual(view["game"]["round"], 7)
        self.assertEqual(view["game"]["dollars"], 37)
        self.assertEqual(view["game"]["hand_size"], 9)
        self.assertEqual(view["game"]["joker_slots"], 6)
        self.assertEqual(view["game"]["consumable_slots"], 3)
        self.assertEqual(view["game"]["interest_cap"], 50)
        self.assertEqual(view["game"]["interest_amount"], 2)
        self.assertEqual(view["game"]["last_tarot_planet"], "c_pluto")
        self.assertEqual(view["game"]["last_hand_played"], "Flush")
        self.assertEqual(view["game"]["most_played_hand"], "Flush")
        self.assertEqual(view["game"]["blind_on_deck"], "Big")
        self.assertTrue(view["game"]["boss_rerolled"])
        self.assertEqual(view["current_round"]["hands_left"], 2)
        self.assertEqual(view["current_round"]["reroll_cost"], 7)
        self.assertEqual(view["current_round"]["free_rerolls"], 1)
        self.assertEqual(view["current_round"]["cash_out"], 0)
        self.assertEqual(view["vouchers"], ["v_crystal_ball", "v_retcon"])
        self.assertEqual(view["tags"], ["tag_handy", "tag_skip"])
        self.assertEqual(view["consumable_usage"], {"all": 3, "planet": 1, "tarot": 2})
        self.assertEqual(view["hands"]["Flush"]["level"], 3)
        self.assertEqual(view["hands"]["Flush"]["played"], 5)
        # Orbital tag hand for Small; non-orbital Big tag has null orbital_hand.
        self.assertEqual(view["blinds"]["Small"]["tag"], "tag_orbital")
        self.assertEqual(view["blinds"]["Small"]["orbital_hand"], "Flush")
        self.assertIsNone(view["blinds"]["Big"]["orbital_hand"])
        self.assertEqual(view["blinds"]["Boss"]["key"], "bl_arm")
        self.assertEqual(view["blinds"]["Small"]["chips"], 2000)
        self.assertEqual(view["blinds"]["Big"]["chips"], 3000)
        self.assertEqual(view["blinds"]["Boss"]["chips"], 4000)

        # Active blind: eye hands sorted, mouth null, boss true.
        self.assertEqual(view["blind"]["key"], "bl_eye")
        self.assertEqual(view["blind"]["name"], "The Eye")
        self.assertEqual(view["blind"]["chips"], 1500)
        self.assertEqual(view["blind"]["eye_hands"], ["Flush", "Pair"])
        self.assertIsNone(view["blind"]["mouth_hand"])
        self.assertTrue(view["blind"]["boss"])

        # Joker ability filtering and public functional state.
        joker0 = view["jokers"][0]
        self.assertEqual(joker0["key"], "j_green_joker")
        self.assertEqual(joker0["edition"], "polychrome")
        self.assertEqual(joker0["sell_cost"], 5)
        self.assertEqual(joker0["stickers"]["eternal"], True)
        self.assertEqual(joker0["stickers"]["perishable"], True)
        self.assertEqual(joker0["stickers"]["perish_tally"], 3)
        self.assertEqual(joker0["stickers"]["rental"], True)
        self.assertEqual(joker0["stickers"]["pinned"], True)
        self.assertTrue(joker0["shaking"])
        self.assertEqual(joker0["shape"], None)
        self.assertEqual(joker0["ability"]["extra"]["hand_add"], 1)
        self.assertNotIn("eternal", joker0["ability"])
        self.assertNotIn("name", joker0["ability"])
        self.assertNotIn("invisible_ignore", joker0["ability"])
        self.assertIsNone(joker0["ability"]["forced_selection"])

        # Face-down joker hides identity but keeps size/sell button.
        joker1 = view["jokers"][1]
        self.assertTrue(joker1["face_down"])
        self.assertEqual(joker1["shape"], "wee")
        self.assertFalse(joker1["sellable"])
        hidden_fields = (
            "key",
            "front",
            "suit",
            "rank",
            "edition",
            "seal",
            "cost",
            "sell_cost",
            "stickers",
            "ability",
        )
        for field in hidden_fields:
            self.assertIsNone(joker1[field], f"hidden joker leaked {field}")

        # Optional ability fields appear only when set/true.
        joker2 = view["jokers"][2]
        self.assertEqual(joker2["shape"], None)
        self.assertEqual(joker2["ability"]["caino_xmult"], 4)
        self.assertTrue(joker2["ability"]["played_this_ante"])
        self.assertNotIn("invis_rounds", joker2["ability"])
        joker3 = view["jokers"][3]
        self.assertEqual(joker3["ability"]["invis_rounds"], 1)
        self.assertEqual(joker3["ability"]["to_do_poker_hand"], "Flush")
        self.assertTrue(joker3["ability"]["couponed"])

        # Hand cards: shown enhanced card, forced card, hidden stone card, seen face-down card.
        hand0 = view["hand"][0]
        self.assertEqual(hand0["key"], "m_glass")
        self.assertEqual(hand0["front"], "S_A")
        self.assertEqual(hand0["suit"], "Spades")
        self.assertEqual(hand0["rank"], "Ace")
        self.assertEqual(hand0["edition"], "polychrome")
        self.assertEqual(hand0["seal"], "Red")
        self.assertNotIn("enhancement", hand0)
        self.assertTrue(hand0["debuff"])
        self.assertEqual(hand0["ability"]["bonus"], 5)
        self.assertEqual(hand0["ability"]["perma_bonus"], 7)
        self.assertEqual(hand0["ability"]["extra"], 4)
        hand1 = view["hand"][1]
        self.assertTrue(hand1["forced"])
        self.assertTrue(hand1["ability"]["forced_selection"])
        hand2 = view["hand"][2]
        self.assertTrue(hand2["face_down"])
        self.assertIsNone(hand2["key"])
        self.assertIsNone(hand2["front"])
        self.assertIsNone(hand2["suit"])
        self.assertIsNone(hand2["ability"])
        self.assertIsNone(hand2["stickers"])
        hand3 = view["hand"][3]
        self.assertTrue(hand3["face_down"])
        self.assertEqual(hand3["key"], "c_base")
        self.assertEqual(hand3["front"], "C_9")
        self.assertEqual(hand3["rank"], "9")
        self.assertEqual(hand3["suit"], "Clubs")

        # Consumables are sellable in the consumables area (not shop/hand).
        self.assertTrue(view["consumables"][0]["sellable"])
        self.assertEqual(view["consumables"][0]["edition"], "holo")
        self.assertFalse(view["hand"][0]["sellable"])

        # Deck view: every playing card (hand + play + discard + deck), sorted by
        # suit row then rank descending, Stones last in their suit row, no ids.
        deck = view["deck"]
        self.assertEqual(len(deck), 8)
        self.assertEqual(
            [(e["suit"], e["front"], e["key"]) for e in deck],
            [
                ("Spades", "S_A", "m_glass"),
                ("Spades", "S_2", "c_base"),
                ("Spades", None, "m_stone"),
                ("Hearts", "H_A", "c_base"),
                ("Hearts", "H_K", "c_base"),
                ("Clubs", "C_Q", "c_base"),
                ("Clubs", "C_9", "c_base"),
                ("Diamonds", None, "m_stone"),
            ],
        )
        self.assertIsNone(deck[2]["rank"])
        self.assertTrue(deck[1]["remaining"])  # deck area card is always remaining
        self.assertFalse(deck[0]["remaining"])  # hand face-up card
        self.assertTrue(deck[2]["remaining"])  # deck area stone
        self.assertTrue(deck[5]["remaining"])  # discard face-down wheel_flipped
        self.assertFalse(deck[6]["remaining"])
        self.assertTrue(deck[7]["remaining"])  # hand face-down wheel_flipped
        self.assertEqual(view["deck_size"], 3)
        self.assertEqual(view["discard_size"], 1)
        for entry in deck:
            self.assertEqual(
                set(entry.keys()),
                {"key", "front", "suit", "rank", "edition", "seal", "perma_bonus", "remaining"},
            )

        # Round cards: Idol/Mail-In/Ancient/Castle visible via shop joker j_idol,
        # j_idol in shop area; current_round fields must be gated by visible joker.
        # Here only j_idol is face up in the shop -> only idol_card is emitted.
        self.assertEqual(view["current_round"]["idol_card"], {"suit": "Spades", "rank": "Ace"})
        self.assertNotIn("mail_card", view["current_round"])
        self.assertNotIn("ancient_card", view["current_round"])
        self.assertNotIn("castle_card", view["current_round"])

        # No hidden identity leakage on the deck view even for face-down hand/discard.
        self.assertNotIn("wheel_flipped", raw)
        self.assertNotIn("triggered_hands", raw)
        self.assertNotIn("eye_hands", view["current_round"])

        # Adapter consumes the full PlayerView and produces canonical state.
        snapshot, mask = PlayerViewAdapter().translate(view)
        validate_snapshot_dict(snapshot)
        validate_mask_dict(mask)
        self.assertEqual(snapshot["deck_total"], 8)
        self.assertEqual(snapshot["deck_remaining"], 3)
        self.assertEqual(snapshot["deck_summary"]["suit_counts"], [2, 0, 2, 2])
        self.assertEqual(snapshot["deck_summary"]["enhanced_cards"], 3)
        self.assertEqual(snapshot["blind"]["eye_hands"], ["Flush", "Pair"])
        self.assertEqual(snapshot["round_idol_suit"], "Spades")
        self.assertEqual(snapshot["round_idol_rank"], "Ace")
        self.assertIsNone(snapshot["round_mail_rank"])
        self.assertTrue(snapshot["used_vouchers"])
        self.assertEqual(snapshot["used_vouchers"], ["v_crystal_ball", "v_retcon"])
        # Hidden joker maps to canonical hidden defaults; hidden hand card sort_id=0.
        self.assertEqual(snapshot["jokers"][1]["key"], "hidden")
        self.assertEqual(snapshot["jokers"][1]["name"], "Hidden Joker")
        self.assertEqual(snapshot["hand"][2]["sort_id"], 0)
        self.assertIsNone(snapshot["hand"][2]["rank"])
        self.assertEqual(snapshot["hand"][0]["enhancement"], "m_glass")
        self.assertEqual(snapshot["hand"][0]["base_chips"], 11.0 + 5.0 + 7.0)
        # Adapter mask reflects public modifiers + free reroll rules.
        self.assertTrue(mask["can_play_hand"])  # 4 hand cards, 2 hands left
        self.assertTrue(mask["can_discard"])
        self.assertEqual(mask["forced_hand_indices"], [1])
        # joker 0 is eternal (not sellable); hidden joker 1 exposes sellable=false.
        self.assertEqual(mask["sellable_joker_indices"], [2, 3])
        self.assertEqual(mask["sellable_consumable_indices"], [0, 1])

    def test_round_card_gating_and_orbital_visibility(self) -> None:
        lua, exporter = _load_exporter()
        g = _make_g(
            "selecting_hand",
            current_round={
                "idol_card": {"suit": "Spades", "rank": "Ace"},
                "mail_card": {"rank": "10"},
                "ancient_card": {"suit": "Hearts"},
                "castle_card": {"suit": "Diamonds"},
            },
            round_resets={
                "blind_tags": {"Small": "tag_orbital", "Big": "tag_skip"},
                "blind_choices": {"Small": "bl_small", "Big": "bl_big", "Boss": "bl_goad"},
            },
            game_overrides={
                "orbital_choices": {"1": {"Small": "Flush", "Big": "Pair", "Boss": "Straight"}}
            },
            deck=[],
        )
        # Hidden joker in jokers, visible jokers in pack area.
        g["jokers"]["cards"] = [
            _mock_card("j_idol", sort_id=1, facing="back"),
        ]
        g["shop_jokers"]["cards"] = []
        g["pack_cards"]["cards"] = [
            _mock_card("j_mail", sort_id=2, facing="front"),
            _mock_card("j_ancient", sort_id=3, facing="front"),
            _mock_card("j_castle", sort_id=4, facing="front"),
        ]
        lua.globals().G = _lua_table(lua, g)
        view = json.loads(exporter.export_json())
        self.assertNotIn("idol_card", view["current_round"])  # face-down joker gate
        self.assertEqual(view["current_round"]["mail_card"], {"rank": "10"})
        self.assertEqual(view["current_round"]["ancient_card"], {"suit": "Hearts"})
        self.assertEqual(view["current_round"]["castle_card"], {"suit": "Diamonds"})
        self.assertEqual(view["blinds"]["Small"]["orbital_hand"], "Flush")
        self.assertIsNone(view["blinds"]["Big"]["orbital_hand"])

        # Visible idol joker in jokers exposes idol_card.
        g["jokers"]["cards"].append(_mock_card("j_idol", sort_id=5, facing="front"))
        lua.globals().G = _lua_table(lua, g)
        view2 = json.loads(exporter.export_json())
        self.assertEqual(view2["current_round"]["idol_card"], {"suit": "Spades", "rank": "Ace"})

    def test_tcp_ndjson_framing_reconnect_and_atomic_fallback(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_lua_export_"))
        fallback = temp_dir / "player_view.json"
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0,
                "tcp_timeout_s": 0.01,
                "reconnect_backoff_s": 0.5,
            },
        )
        g = _make_g("shop", deck=[])
        lua.globals().G = _lua_table(lua, g)
        ok, payload = exporter.push_once(None, 0)
        self.assertTrue(ok)
        self.assertIsNotNone(payload)
        calls = _socket_calls(lua)
        self.assertEqual(calls[0][0], "connect")
        self.assertEqual(calls[0][1], "127.0.0.1")
        self.assertEqual(calls[0][2], 47830)
        sends = [c for c in calls if c[0] == "send"]
        self.assertEqual(len(sends), 1)
        line = sends[0][1]
        self.assertTrue(line.endswith("\n"))
        self.assertFalse(line[:-1].endswith("\n"))
        view = json.loads(line[:-1])
        self.assertEqual(view["format"], "jackdaw.player_view/1")
        self.assertFalse(fallback.exists())

        # Tick: duplicate payload is suppressed; state change pushes exactly once.
        exporter.reset_transport()
        _configure(lua, exporter, {"min_push_interval_s": 0})
        lua.execute("MOCK_SOCKET_CALLS = {}")
        self.assertTrue(exporter.tick(None, 1.0))
        self.assertFalse(exporter.tick(None, 2.0))
        g["GAME"]["dollars"] = 42
        lua.globals().G = _lua_table(lua, g)
        self.assertTrue(exporter.tick(None, 3.0))
        sends = [c for c in _socket_calls(lua) if c[0] == "send"]
        self.assertEqual(len(sends), 2)
        self.assertEqual(json.loads(sends[1][1][:-1])["game"]["dollars"], 42)

        # Connect failure -> atomic fallback file written, temp file cleaned up.
        exporter.reset()
        lua.execute("MOCK_SOCKET_CALLS = {}; MOCK_SOCKET_FAIL_CONNECT = true")
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "min_push_interval_s": 0,
                "reconnect_backoff_s": 0.5,
            },
        )
        ok, _ = exporter.push_once(None, 10.0)
        self.assertTrue(ok)  # fallback succeeded
        self.assertTrue(fallback.exists())
        self.assertFalse(Path(str(fallback) + ".tmp").exists())
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 42)
        stats = exporter.stats
        self.assertEqual(stats["fallback_writes"], 1)
        self.assertEqual(stats["tcp_errors"], 0)

        # Backoff suppresses reconnect attempt before deadline; after deadline retry succeeds.
        connects_before = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
        lua.execute("MOCK_SOCKET_FAIL_CONNECT = false")
        ok2, _payload2 = exporter.push_once(None, 10.1)
        self.assertTrue(ok2)
        connects_mid = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
        self.assertEqual(connects_mid, connects_before)  # still in backoff
        ok3, payload3 = exporter.push_once(None, 10.6)
        self.assertTrue(ok3)
        connects_after = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
        self.assertEqual(connects_after, connects_before + 1)
        self.assertEqual(json.loads(payload3)["game"]["dollars"], 42)

        # Send failure after connect -> reconnect close + fallback write.
        exporter.reset()
        lua.execute(
            "MOCK_SOCKET_CALLS = {}; "
            "MOCK_SOCKET_FAIL_CONNECT = false; "
            "MOCK_SOCKET_FAIL_SEND = true"
        )
        _configure(
            lua,
            exporter,
            {
                "host": "127.0.0.1",
                "port": 47830,
                "fallback_path": str(fallback),
                "reconnect_backoff_s": 0.5,
            },
        )
        ok4, _ = exporter.push_once(None, 20.0)
        self.assertTrue(ok4)  # fallback written
        calls = _socket_calls(lua)
        self.assertTrue(any(c[0] == "close" for c in calls))
        self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 42)

        # Clean up temp directory.
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_idle_tcp_heartbeat_resends_unchanged_payload_without_fallback(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_lua_heartbeat_"))
        fallback = temp_dir / "player_view.json"
        try:
            _configure(
                lua,
                exporter,
                {
                    "host": "127.0.0.1",
                    "port": 47830,
                    "fallback_path": str(fallback),
                    "min_push_interval_s": 0.0,
                    "tcp_heartbeat_interval_s": 0.5,
                    "reconnect_backoff_s": 0.0,
                },
            )
            lua.execute("MOCK_SOCKET_CALLS = {}")
            g = _make_g("shop", deck=[])
            lua.globals().G = _lua_table(lua, g)
            self.assertTrue(exporter.tick(None, 10.0))
            sends = [c for c in _socket_calls(lua) if c[0] == "send"]
            self.assertEqual(len(sends), 1)
            first_line = sends[0][1]

            # Unchanged state before heartbeat interval: no send.
            self.assertFalse(exporter.tick(None, 10.2))
            sends = [c for c in _socket_calls(lua) if c[0] == "send"]
            self.assertEqual(len(sends), 1)

            # Idle heartbeat resends the exact same public payload once due.
            # tick() still reports False (no public state change).
            self.assertFalse(exporter.tick(None, 10.6))
            sends = [c for c in _socket_calls(lua) if c[0] == "send"]
            self.assertEqual(len(sends), 2)
            self.assertEqual(sends[1][1], first_line)
            self.assertEqual(int(exporter.stats.tcp_heartbeats), 1)
            self.assertFalse(fallback.exists())
            heartbeat_view = json.loads(sends[1][1][:-1])
            self.assertEqual(heartbeat_view["format"], "jackdaw.player_view/1")
            self.assertNotIn("seed", heartbeat_view)

            # Real public state change still sends immediately with new payload.
            g["GAME"]["dollars"] = 42
            lua.globals().G = _lua_table(lua, g)
            self.assertTrue(exporter.tick(None, 10.8))
            sends = [c for c in _socket_calls(lua) if c[0] == "send"]
            self.assertEqual(len(sends), 3)
            self.assertEqual(json.loads(sends[2][1][:-1])["game"]["dollars"], 42)
            if fallback.exists():
                self.assertEqual(json.loads(fallback.read_text())["game"]["dollars"], 42)
            # Default heartbeat remains lightweight/positive and reset clears it.
            self.assertGreater(float(exporter.DEFAULT_TCP_HEARTBEAT_INTERVAL_S), 0.0)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_configure_rejects_non_loopback_host_and_blocks_connect(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_lua_host_"))
        fallback = temp_dir / "player_view.json"
        try:
            _configure(
                lua,
                exporter,
                {
                    "host": "127.0.0.1",
                    "port": 47830,
                    "fallback_path": str(fallback),
                    "reconnect_backoff_s": 0.0,
                },
            )
            for bad_host in ("0.0.0.0", "192.168.1.10", "example.com", "127.0.0.2", "::1", " "):
                _configure(lua, exporter, {"host": bad_host})
                self.assertEqual(exporter.config.host, "127.0.0.1", bad_host)
                self.assertIn("rejected", str(exporter.last_error))
            _configure(lua, exporter, {"host": "localhost"})
            self.assertEqual(exporter.config.host, "localhost")
            _configure(lua, exporter, {"host": "127.0.0.1"})
            self.assertEqual(exporter.config.host, "127.0.0.1")

            # Even if config is mutated directly, ensure_socket blocks non-loopback.
            exporter.config.host = "0.0.0.0"
            exporter.reset_transport()
            exporter.config.host = "0.0.0.0"
            lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
            ok, _payload = exporter.push_once(None, 0.0)
            self.assertTrue(ok)  # atomic fallback still works
            self.assertFalse(any(c[0] == "connect" for c in _socket_calls(lua)))
            self.assertIn("blocked", str(exporter.last_error))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_tick_retries_after_total_delivery_failure(self) -> None:
        lua, exporter = _load_exporter(with_mock_socket=True)
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_lua_retry_"))
        missing_dir = temp_dir / "not_yet_created"
        fallback = missing_dir / "player_view.json"
        try:
            lua.execute("MOCK_SOCKET_CALLS = {}; MOCK_SOCKET_FAIL_CONNECT = true")
            _configure(
                lua,
                exporter,
                {
                    "host": "127.0.0.1",
                    "port": 47830,
                    "fallback_path": str(fallback),
                    "min_push_interval_s": 0.0,
                    "reconnect_backoff_s": 0.0,
                },
            )
            lua.globals().G = _lua_table(lua, _make_g("shop", deck=[]))
            self.assertFalse(exporter.tick(None, 1.0))
            connects_first = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
            self.assertEqual(connects_first, 1)
            # Same unchanged state must retry because total delivery failed.
            self.assertFalse(exporter.tick(None, 2.0))
            connects_second = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
            self.assertEqual(connects_second, 2)
            # Once fallback path becomes writable, same payload succeeds and is then suppressed.
            missing_dir.mkdir()
            self.assertTrue(exporter.tick(None, 3.0))
            self.assertTrue(fallback.exists())
            self.assertFalse(exporter.tick(None, 4.0))
            connects_third = sum(1 for c in _socket_calls(lua) if c[0] == "connect")
            self.assertEqual(connects_third, 3)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_install_hooks_chains_love_update(self) -> None:
        lua, exporter = _load_exporter()
        lua.execute(
            """
            LOVE_CALLS = 0
            love = { update = function(dt) LOVE_CALLS = LOVE_CALLS + 1 end }
            """
        )
        self.assertTrue(exporter.install_hooks())
        self.assertTrue(exporter.install_hooks())
        lua.execute("love.update(0.016)")
        self.assertEqual(lua.globals().LOVE_CALLS, 1)


class PlayerViewAdapterTest(unittest.TestCase):
    def test_shop_fixture_adapter_matches_canonical_sim_state(self) -> None:
        view = _load_player_view_fixture()
        sim = _load_sim_state_fixture()
        self.assertEqual(validate_player_view(view), [])
        snapshot, mask = PlayerViewAdapter().translate(view)
        self.assertEqual(
            normalize_snapshot_dict(snapshot),
            normalize_snapshot_dict(sim["snapshot"]),
        )
        self.assertEqual(normalize_mask_dict(mask), sim["mask"])
        validate_snapshot_dict(snapshot)
        validate_mask_dict(mask)
        self.assertEqual(snapshot["shop_items"][0]["name"], "The Fool")
        self.assertEqual(snapshot["shop_items"][1]["name"], "Swashbuckler")
        self.assertTrue(snapshot["shop_items"][1]["is_scaling"])
        self.assertEqual(snapshot["shop_vouchers"][0]["set"], "Voucher")
        self.assertEqual(snapshot["shop_boosters"][0]["set"], "Booster")
        self.assertEqual(mask["buyable_shop_indices"], [0, 1])
        self.assertEqual(mask["openable_booster_indices"], [0, 1])

    def test_missing_field_rejected_with_issue_path(self) -> None:
        view = _load_player_view_fixture()
        bad = copy.deepcopy(view)
        del bad["game"]["dollars"]
        issues = validate_player_view(bad)
        self.assertTrue(any(i["path"] == "game.dollars" and i["kind"] == "missing" for i in issues))
        with self.assertRaises(PlayerViewTranslationError) as ctx:
            PlayerViewAdapter().translate(bad)
        self.assertIn("game.dollars", ctx.exception.missing_fields)

    def test_reroll_boss_and_mask_rules(self) -> None:
        view = _load_player_view_fixture()
        blind_view = copy.deepcopy(view)
        blind_view["phase"] = "blind_select"
        blind_view["shop"] = None
        blind_view["game"]["boss_rerolled"] = False
        blind_view["game"]["dollars"] = 10
        blind_view["vouchers"] = ["v_directors_cut"]
        blind_view["blinds"]["Small"]["key"] = "bl_small"
        blind_view["blinds"]["Small"]["state"] = "Select"
        blind_view["game"]["blind_on_deck"] = "Small"
        _snap, mask = PlayerViewAdapter().translate(blind_view)
        self.assertTrue(mask["can_select_blind"])
        self.assertTrue(mask["can_skip_blind"])
        # Retcon/Director's Cut canonical eligibility is not exposed live: BalatroBot
        # v1.5.2 has no RerollBoss RPC endpoint, so the mask stays RPC-legal False.
        self.assertFalse(mask["can_reroll_boss"])
        self.assertEqual(mask["sellable_joker_indices"], [])
        self.assertEqual(mask["legal_action_count"], 2)
        blind_view["game"]["boss_rerolled"] = True
        _snap2, mask2 = PlayerViewAdapter().translate(blind_view)
        self.assertFalse(mask2["can_reroll_boss"])
        self.assertEqual(mask2["legal_action_count"], 2)
        blind_view["vouchers"] = ["v_retcon"]
        _snap3, mask3 = PlayerViewAdapter().translate(blind_view)
        self.assertFalse(mask3["can_reroll_boss"])
        blind_view["game"]["dollars"] = 9
        _snap4, mask4 = PlayerViewAdapter().translate(blind_view)
        self.assertFalse(mask4["can_reroll_boss"])
        # Boss on deck cannot be skipped.
        blind_view["game"]["blind_on_deck"] = "Boss"
        _snap5, mask5 = PlayerViewAdapter().translate(blind_view)
        self.assertFalse(mask5["can_skip_blind"])
        self.assertEqual(mask5["legal_action_count"], 1)
        # Free rerolls permit Reroll without dollars; Negative joker at full slots is
        # vanilla-legal but balatrobot buy.lua rejects it, so the live mask excludes it.
        shop_view = copy.deepcopy(view)
        shop_view["game"]["dollars"] = 0
        shop_view["current_round"]["free_rerolls"] = 1
        shop_view["jokers"] = copy.deepcopy(view["jokers"])
        # Build 5 simple jokers by cloning a shop card structure.
        template = shop_view["shop"]["jokers"][1]
        for idx in range(5):
            joker = copy.deepcopy(template)
            joker["key"] = "j_greedy_joker"
            joker["id"] = 9000 + idx
            joker["cost"] = 0
            shop_view["jokers"].append(joker)
        shop_view["shop"]["jokers"][0]["cost"] = 0
        shop_view["shop"]["jokers"][1]["cost"] = 0
        _snap6, mask6 = PlayerViewAdapter().translate(shop_view)
        self.assertTrue(mask6["can_reroll"])
        self.assertIn(0, mask6["buyable_shop_indices"])
        self.assertNotIn(1, mask6["buyable_shop_indices"])
        neg_shop = copy.deepcopy(shop_view)
        neg_shop["shop"]["jokers"][1]["edition"] = "negative"
        _snap7, mask7 = PlayerViewAdapter().translate(neg_shop)
        self.assertNotIn(1, mask7["buyable_shop_indices"])

    @staticmethod
    def _pv_card(
        key: str,
        *,
        card_id: int,
        edition: str | None = None,
        rank: str | None = None,
        suit: str | None = None,
        front: str | None = None,
        forced: bool = False,
    ) -> dict[str, Any]:
        template = copy.deepcopy(_load_player_view_fixture()["shop"]["jokers"][0])
        template.update(
            {
                "id": card_id,
                "key": key,
                "edition": edition,
                "front": front,
                "rank": rank,
                "suit": suit,
                "face_down": False,
                "forced": forced,
                "debuff": False,
                "cost": 3,
                "sell_cost": 1,
                "sellable": False,
            }
        )
        return template

    @classmethod
    def _pv_view(
        cls,
        *,
        phase: str = "selecting_hand",
        hand: list[dict[str, Any]] | None = None,
        jokers: list[dict[str, Any]] | None = None,
        consumables: list[dict[str, Any]] | None = None,
        shop: dict[str, Any] | None = None,
        pack: dict[str, Any] | None = None,
        joker_slots: int = 5,
        consumable_slots: int = 4,
        dollars: int = 50,
        last_tarot_planet: str | None = None,
    ) -> dict[str, Any]:
        view = copy.deepcopy(_load_player_view_fixture())
        view["phase"] = phase
        view["hand"] = list(hand or [])
        view["jokers"] = list(jokers or [])
        view["consumables"] = list(consumables or [])
        view["shop"] = shop
        view["pack"] = pack
        view["game"]["joker_slots"] = joker_slots
        view["game"]["consumable_slots"] = consumable_slots
        view["game"]["dollars"] = dollars
        view["game"]["last_tarot_planet"] = last_tarot_planet
        return view

    def _pv_hand(self, count: int, *, edition: str | None = None) -> list[dict[str, Any]]:
        return [
            self._pv_card(
                "c_base",
                card_id=1000 + i,
                edition=edition,
                rank="Ace" if i == 0 else "2",
                suit="Hearts",
                front="H_A" if i == 0 else "H_2",
            )
            for i in range(count)
        ]

    def test_consumable_mask_respects_full_slots_negative_slots_and_ankh(self) -> None:
        adapter = PlayerViewAdapter()
        hand = self._pv_hand(3)
        jokers5 = [
            self._pv_card("j_joker", card_id=2000 + i) for i in range(5)
        ]
        slot_cons = [
            self._pv_card("c_judgement", card_id=2100),
            self._pv_card("c_wraith", card_id=2101),
            self._pv_card("c_soul", card_id=2102),
            self._pv_card("c_ankh", card_id=2103),
        ]
        view = self._pv_view(
            hand=hand,
            jokers=jokers5,
            consumables=slot_cons,
            joker_slots=5,
            consumable_slots=4,
        )
        self.assertEqual(validate_player_view(view), [])
        snap, mask = adapter.translate(view)
        self.assertEqual(snap["joker_limit"], 5)
        self.assertEqual(len(snap["jokers"]), 5)
        self.assertEqual(mask["usable_consumable_indices"], [])

        free_view = self._pv_view(
            hand=hand,
            jokers=jokers5[:4],
            consumables=slot_cons,
            joker_slots=5,
            consumable_slots=4,
        )
        _s, free_mask = adapter.translate(free_view)
        self.assertEqual(free_mask["usable_consumable_indices"], [0, 1, 2, 3])

        # Ankh exact rules: needs >=1 Joker and joker_slots > 1 and a free slot (check_use).
        one_joker = [self._pv_card("j_joker", card_id=2200)]
        for jokers, limit, expected in [
            ([], 5, []),
            (one_joker, 5, [0]),
            (one_joker, 1, []),
        ]:
            v = self._pv_view(
                hand=hand,
                jokers=jokers,
                consumables=[self._pv_card("c_ankh", card_id=2210)],
                joker_slots=limit,
                consumable_slots=2,
            )
            _s, m = adapter.translate(v)
            self.assertEqual(m["usable_consumable_indices"], expected)

        # Negative joker expands slots: 6/6 full blocks, 5/6 allows.
        neg = self._pv_card("j_joker", card_id=2300, edition="negative")
        plains = [
            self._pv_card("j_joker", card_id=2301 + i) for i in range(5)
        ]
        full6 = self._pv_view(
            hand=hand,
            jokers=[neg, *plains],
            consumables=slot_cons,
            joker_slots=6,
            consumable_slots=4,
        )
        snap6, mask6 = adapter.translate(full6)
        self.assertEqual(snap6["joker_limit"], 6)
        self.assertEqual(len(snap6["jokers"]), 6)
        self.assertEqual(mask6["usable_consumable_indices"], [])
        free56 = self._pv_view(
            hand=hand,
            jokers=[neg, *plains[:4]],
            consumables=slot_cons,
            joker_slots=6,
            consumable_slots=4,
        )
        snap56, mask56 = adapter.translate(free56)
        self.assertEqual(snap56["joker_limit"], 6)
        self.assertEqual(len(snap56["jokers"]), 5)
        self.assertEqual(mask56["usable_consumable_indices"], [0, 1, 2, 3])

    def test_consumable_mask_editions_aura_and_shop_pack_rules(self) -> None:
        adapter = PlayerViewAdapter()
        hand = self._pv_hand(3)
        foil_jokers = [
            self._pv_card("j_joker", card_id=2400 + i, edition="foil")
            for i in range(5)
        ]
        ed_cons = [
            self._pv_card("c_ectoplasm", card_id=2500),
            self._pv_card("c_hex", card_id=2501),
            self._pv_card("c_wheel_of_fortune", card_id=2502),
            self._pv_card("c_aura", card_id=2503),
        ]
        view = self._pv_view(
            hand=hand,
            jokers=foil_jokers,
            consumables=ed_cons,
            joker_slots=5,
            consumable_slots=4,
        )
        _s, mask = adapter.translate(view)
        # Aura is excluded from live use (balatrobot use lacks max_highlighted).
        self.assertEqual(mask["usable_consumable_indices"], [])

        hand_ed = self._pv_hand(3, edition="foil")
        view_ed = self._pv_view(
            hand=hand_ed,
            jokers=foil_jokers,
            consumables=ed_cons,
            joker_slots=5,
            consumable_slots=4,
        )
        _s, mask_ed = adapter.translate(view_ed)
        self.assertEqual(mask_ed["usable_consumable_indices"], [])

        mixed_jokers = [self._pv_card("j_joker", card_id=2600), *foil_jokers[1:]]
        view_mixed = self._pv_view(
            hand=hand_ed,
            jokers=mixed_jokers,
            consumables=ed_cons,
            joker_slots=5,
            consumable_slots=4,
        )
        _s, mask_mixed = adapter.translate(view_mixed)
        self.assertEqual(mask_mixed["usable_consumable_indices"], [0, 1, 2])

        # Target-less spectral cards need hand size > 1 in selecting_hand/pack only.
        familiar = [self._pv_card("c_familiar", card_id=2700)]
        for hand_cards, phase, expected in [
            (hand[:1], "selecting_hand", []),
            (hand[:2], "selecting_hand", [0]),
            (hand[:2], "shop", []),
        ]:
            v = self._pv_view(
                phase=phase,
                hand=hand_cards,
                consumables=familiar,
                consumable_slots=2,
            )
            _s, m = adapter.translate(v)
            self.assertEqual(m["usable_consumable_indices"], expected)

        # Shop BuyAndUse: full 5/5 blocks Judgement and Ankh (use.lua check_use);
        # planets and Emperor stay legal.
        shop_view = self._pv_view(
            phase="shop",
            hand=[],
            jokers=[self._pv_card("j_joker", card_id=2800 + i) for i in range(5)],
            shop={
                "jokers": [
                    self._pv_card("c_ankh", card_id=2801),
                    self._pv_card("c_judgement", card_id=2802),
                    self._pv_card("c_pluto", card_id=2803),
                    self._pv_card("c_emperor", card_id=2804),
                ],
                "vouchers": [],
                "boosters": [],
            },
            joker_slots=5,
            consumable_slots=2,
        )
        self.assertEqual(validate_player_view(shop_view), [])
        _ss, shop_mask = adapter.translate(shop_view)
        self.assertEqual(
            [c["index"] for c in shop_mask["buy_and_use_choices"]], [2, 3]
        )

        # Pack picks: full slots block Ankh/Judgement; Aura needs an editionless target.
        pack_cards = [
            self._pv_card("c_ankh", card_id=2900),
            self._pv_card("c_judgement", card_id=2901),
            self._pv_card("c_pluto", card_id=2902),
            self._pv_card("c_aura", card_id=2903),
        ]
        pack_view = self._pv_view(
            phase="pack_opening",
            hand=self._pv_hand(2),
            jokers=[self._pv_card("j_joker", card_id=2910 + i) for i in range(5)],
            pack={"kind": "Spectral", "choices_remaining": 1, "cards": pack_cards},
            joker_slots=5,
            consumable_slots=2,
        )
        self.assertEqual(validate_player_view(pack_view), [])
        _ps, pack_mask = adapter.translate(pack_view)
        self.assertEqual(pack_mask["pickable_pack_indices"], [2, 3])
        pack_ed = copy.deepcopy(pack_view)
        pack_ed["hand"] = self._pv_hand(2, edition="foil")
        _ps2, pack_mask_ed = adapter.translate(pack_ed)
        self.assertEqual(pack_mask_ed["pickable_pack_indices"], [2])

    def test_full_slot_consumable_mask_matches_raw_adapter(self) -> None:
        from balatro_fsd.bridge.balatrobot_adapter import StateTranslator
        from tests.unit.test_balatrobot_adapter import (
            _base_gamestate,
            _bcard,
            _hand_cards_from_fixture,
            _joker_blueprint,
        )

        slot_keys = ["c_judgement", "c_wraith", "c_soul", "c_ankh"]
        sets = ["TAROT", "SPECTRAL", "SPECTRAL", "SPECTRAL"]
        for count in (5, 4):
            jokers5 = [_joker_blueprint(sort_id=3100 + i) for i in range(5)]
            raw_cons = [
                _bcard(key, sort_id=3200 + i, set_name=st, label=key)
                for i, (key, st) in enumerate(zip(slot_keys, sets, strict=True))
            ]
            gs = _base_gamestate(
                state="SELECTING_HAND",
                hand=_hand_cards_from_fixture(),
                jokers=jokers5[:count],
                consumables=raw_cons,
                joker_limit=5,
                consumable_limit=4,
            )
            raw_snap, raw_mask = StateTranslator().translate(gs)
            view = self._pv_view(
                hand=self._pv_hand(3),
                jokers=[
                    self._pv_card("j_joker", card_id=3300 + i)
                    for i in range(count)
                ],
                consumables=[
                    self._pv_card(key, card_id=3400 + i)
                    for i, key in enumerate(slot_keys)
                ],
                joker_slots=5,
                consumable_slots=4,
            )
            pv_snap, pv_mask = PlayerViewAdapter().translate(view)
            self.assertEqual(raw_snap["joker_limit"], pv_snap["joker_limit"])
            self.assertEqual(
                raw_mask["usable_consumable_indices"],
                pv_mask["usable_consumable_indices"],
            )
            self.assertEqual(
                raw_mask["usable_consumable_indices"],
                [] if count == 5 else [0, 1, 2, 3],
            )

    def test_exporter_prefers_area_card_limit_for_negative_slots(self) -> None:
        lua, exporter = _load_exporter()
        mock_g = _make_g(
            "selecting_hand",
            game_overrides={"joker_slots": 5, "consumable_slots": 2},
            hand=[
                _mock_card(
                    "c_base",
                    sort_id=3500,
                    set_name="Default",
                    suit="Hearts",
                    rank="Ace",
                    card_key="H_A",
                )
            ],
            jokers=[_mock_card("j_joker", sort_id=3501)],
            consumables=[_mock_card("c_pluto", sort_id=3502, set_name="Planet")],
        )
        mock_g["jokers"]["config"] = {"card_limit": 6}
        mock_g["consumeables"]["config"] = {"card_limit": 3}
        lua.globals().G = _lua_table(lua, mock_g)
        view = json.loads(exporter.export_json())
        self.assertEqual(view["game"]["joker_slots"], 6)
        self.assertEqual(view["game"]["consumable_slots"], 3)

    def test_adapter_ignores_unknown_fields_and_hidden_cards(self) -> None:
        view = _load_player_view_fixture()
        with_extra = copy.deepcopy(view)
        with_extra["seed"] = "SHOULD_NOT_MATTER"
        with_extra["hidden_rng"] = {"stream": 123}
        snap_a, mask_a = PlayerViewAdapter().translate(view)
        snap_b, mask_b = PlayerViewAdapter().translate(with_extra)
        self.assertEqual(snap_a, snap_b)
        self.assertEqual(mask_a, mask_b)
        self.assertNotIn("SHOULD_NOT_MATTER", json.dumps(snap_b))
        # Hidden hand card -> canonical zeroed identity fields.
        hand_view = copy.deepcopy(view)
        hidden_card = copy.deepcopy(view["shop"]["jokers"][1])
        hidden_card.update(
            {
                "face_down": True,
                "key": None,
                "front": None,
                "suit": None,
                "rank": None,
                "edition": None,
                "seal": None,
                "debuff": None,
                "cost": None,
                "sell_cost": None,
                "stickers": None,
                "ability": None,
                "shape": None,
                "sellable": False,
                "shaking": False,
                "forced": True,
            }
        )
        hand_view["phase"] = "selecting_hand"
        hand_view["blind"] = {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300,
            "mult": 1,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        }
        hand_view["hand"] = [hidden_card]
        hand_view["game"]["blind_on_deck"] = "Small"
        snap, mask = PlayerViewAdapter().translate(hand_view)
        self.assertEqual(snap["hand"][0]["sort_id"], 0)
        self.assertIsNone(snap["hand"][0]["rank"])
        self.assertEqual(snap["hand"][0]["base_chips"], 0.0)
        self.assertTrue(snap["hand"][0]["forced_selection"])
        self.assertEqual(mask["forced_hand_indices"], [0])


class CompanionStreamReceiverTest(unittest.TestCase):
    def _fixture_view(self) -> dict[str, Any]:
        return _load_player_view_fixture()

    def _send_and_wait(
        self,
        receiver: PlayerViewStreamReceiver,
        payloads: list[dict[str, Any]],
        *,
        chunks: bool = False,
        close_after: bool = True,
    ) -> list[dict[str, Any]]:
        raw_views = [json.dumps(p, separators=(",", ":")).encode("utf-8") + b"\n" for p in payloads]
        client = socket.create_connection(("127.0.0.1", receiver.port), timeout=1.0)
        try:
            if chunks:
                for raw in raw_views:
                    mid = max(1, len(raw) // 2)
                    client.sendall(raw[:mid])
                    time.sleep(0.01)
                    client.sendall(raw[mid:])
            else:
                client.sendall(b"".join(raw_views))
        finally:
            if close_after:
                client.close()
        received: list[dict[str, Any]] = []
        deadline = time.monotonic() + 2.0
        while len(received) < len(payloads) and time.monotonic() < deadline:
            view = receiver.receive(timeout=0.1)
            if view is not None:
                received.append(view)
        return received

    def test_loopback_ndjson_framing_reconnect_and_timeout(self) -> None:
        receiver = PlayerViewStreamReceiver(port=0)
        self.addCleanup(receiver.close)
        receiver.start()
        self.assertGreater(receiver.port, 0)
        view_a = self._fixture_view()
        view_b = copy.deepcopy(view_a)
        view_b["game"]["dollars"] = 123
        # Two lines split across TCP writes, reconnect second client afterwards.
        # Pending snapshots coalesce to the latest-only queue (bounded backlog).
        got = self._send_and_wait(receiver, [view_a, view_b], chunks=True)
        self.assertEqual([v["game"]["dollars"] for v in got], [123])
        self.assertEqual(receiver.latest()["game"]["dollars"], 123)
        # Sequential polls still observe each frame in order.
        got_first = self._send_and_wait(receiver, [view_a])
        self.assertEqual([v["game"]["dollars"] for v in got_first], [9])
        got_second = self._send_and_wait(receiver, [view_b])
        self.assertEqual([v["game"]["dollars"] for v in got_second], [123])
        self.assertEqual(receiver.last_source, "tcp")
        stats = receiver.stats
        self.assertGreaterEqual(stats["connections_accepted"], 1)
        self.assertGreaterEqual(stats["frames_received"], 2)
        # Invalid line followed by valid line in same stream.
        view_c = copy.deepcopy(view_a)
        view_c["game"]["dollars"] = 77
        client = socket.create_connection(("127.0.0.1", receiver.port), timeout=1.0)
        try:
            client.sendall(b"not-json\n")
            client.sendall(b'{"format":"wrong"}\n')
            client.sendall(json.dumps(view_c).encode("utf-8") + b"\n")
            got_c = receiver.receive(timeout=1.0)
        finally:
            client.close()
        self.assertIsNotNone(got_c)
        self.assertEqual(got_c["game"]["dollars"], 77)
        self.assertGreaterEqual(receiver.stats["frames_invalid"], 2)
        # Bounded poll returns promptly when idle.
        started = time.monotonic()
        self.assertIsNone(receiver.receive(timeout=0.05))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.5)
        stats = receiver.stats
        self.assertGreaterEqual(stats["disconnects"], 1)
        self.assertGreaterEqual(stats["reconnects"], 0)

    def test_atomic_fallback_reader_and_receiver_fallback(self) -> None:
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_stream_"))
        self.addCleanup(lambda: shutil.rmtree(temp_dir, ignore_errors=True))
        fallback = temp_dir / "fsd_player_view.json"
        view = self._fixture_view()
        write_atomic_json(fallback, view)
        self.assertEqual([p.name for p in temp_dir.iterdir()], [fallback.name])
        reader = AtomicJsonFallbackReader(fallback)
        self.assertEqual(reader.read()["format"], "jackdaw.player_view/1")
        self.assertEqual(reader.read_with_retry(0.0), reader.read())
        # Missing/short/invalid/wrong-format files never return a partial document.
        reader_missing = AtomicJsonFallbackReader(temp_dir / "missing.json")
        self.assertIsNone(reader_missing.read())
        self.assertIsNone(reader_missing.read_with_retry(timeout_s=0.03))
        fallback.write_text("{bad", encoding="utf-8")
        self.assertIsNone(reader.read())
        self.assertIsNotNone(reader.last_error)
        fallback.write_text('{"format": "wrong"}', encoding="utf-8")
        self.assertIsNone(reader.read())
        write_atomic_json(fallback, view)
        # Retry finds a file written shortly after the call starts.
        fallback.unlink()
        def _late_write() -> None:
            time.sleep(0.03)
            write_atomic_json(fallback, view)
        thread = threading.Thread(target=_late_write)
        thread.start()
        try:
            self.assertEqual(
                reader.read_with_retry(timeout_s=1.0, poll_interval_s=0.01)["format"],
                "jackdaw.player_view/1",
            )
        finally:
            thread.join(timeout=1.0)

        # Receiver with no TCP client reads atomic fallback; rewrite emits new snapshot.
        receiver = PlayerViewStreamReceiver(port=0, fallback_path=fallback)
        self.addCleanup(receiver.close)
        receiver.start()
        got = receiver.receive(timeout=0.5)
        self.assertEqual(got["format"], "jackdaw.player_view/1")
        self.assertEqual(receiver.last_source, "file")
        updated = copy.deepcopy(view)
        updated["game"]["dollars"] = 555
        time.sleep(0.01)
        write_atomic_json(fallback, updated)
        receiver.config.fallback_poll_interval_s = 0.01
        receiver._fallback_next_poll = 0.0  # next poll
        got2 = receiver.receive(timeout=0.5)
        self.assertEqual(got2["game"]["dollars"], 555)
        # Stale fallback file older than the last TCP snapshot must not resurrect.
        receiver.close()
        temp_dir2 = Path(tempfile.mkdtemp(prefix="fsd_stream_stale_"))
        self.addCleanup(lambda: shutil.rmtree(temp_dir2, ignore_errors=True))
        stale = temp_dir2 / "fsd_player_view.json"
        old_view = copy.deepcopy(view)
        old_view["game"]["dollars"] = 1
        write_atomic_json(stale, old_view)
        os.utime(stale, (time.time() - 60, time.time() - 60))
        receiver2 = PlayerViewStreamReceiver(port=0, fallback_path=stale)
        self.addCleanup(receiver2.close)
        receiver2.start()
        tcp_view = copy.deepcopy(view)
        tcp_view["game"]["dollars"] = 777
        got_tcp = self._send_and_wait(receiver2, [tcp_view])
        self.assertEqual(got_tcp[0]["game"]["dollars"], 777)
        # Wait past reconnect backoff and fallback poll interval; stale file ignored.
        time.sleep(0.15)
        receiver2.config.fallback_poll_interval_s = 0.01
        receiver2._fallback_next_poll = 0.0
        self.assertIsNone(receiver2.receive(timeout=0.2))

    def test_config_rejects_non_loopback_by_default(self) -> None:
        with self.assertRaises(ValueError):
            CompanionStreamConfig(host="0.0.0.0", port=0)
        cfg = CompanionStreamConfig(host="0.0.0.0", port=0, allow_non_loopback=True)
        self.assertEqual(cfg.port, 0)
        with self.assertRaises(ValueError):
            CompanionStreamConfig(port=70000)
        with self.assertRaises(ValueError):
            CompanionStreamConfig(backoff_initial_s=2.0, backoff_max_s=1.0)

    def test_decode_line_rejects_bad_payloads(self) -> None:
        with self.assertRaises(CompanionStreamProtocolError):
            decode_player_view_line(b"not json")
        with self.assertRaises(CompanionStreamProtocolError):
            decode_player_view_line(b"[]")
        with self.assertRaises(CompanionStreamProtocolError):
            decode_player_view_line(b'{"format": "other"}')
        with self.assertRaises(CompanionStreamProtocolError):
            decode_player_view_line(b'{"x": NaN}')
        self.assertEqual(
            decode_player_view_line(b'{"format": "jackdaw.player_view/1"}\n')["format"],
            "jackdaw.player_view/1",
        )

    def test_tcp_client_reconnect_backoff(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(2)
        port = server.getsockname()[1]
        view = self._fixture_view()
        payloads = []
        for dollars in (11, 22):
            item = copy.deepcopy(view)
            item["game"]["dollars"] = dollars
            payloads.append(json.dumps(item, separators=(",", ":")).encode("utf-8") + b"\n")
        errors: list[BaseException] = []

        def _serve() -> None:
            try:
                for payload in payloads:
                    conn, _addr = server.accept()
                    conn.sendall(payload)
                    conn.close()
            except BaseException as exc:  # pragma: no cover - test guard
                errors.append(exc)
            finally:
                server.close()

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        client = PlayerViewTcpClient(
            port=port,
            connect_timeout_s=0.2,
            read_timeout_s=0.05,
            backoff_initial_s=0.02,
            backoff_max_s=0.1,
        )
        self.addCleanup(client.close)
        got1 = client.read_view(timeout=2.0)
        self.assertIsNotNone(got1)
        self.assertEqual(got1["game"]["dollars"], 11)
        got2 = client.read_view(timeout=2.0)
        self.assertIsNotNone(got2)
        self.assertEqual(got2["game"]["dollars"], 22)
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertGreaterEqual(client.stats["connect_attempts"], 2)
        self.assertGreaterEqual(client.stats["reconnects"], 2)
        # No server: bounded timeout and exponential backoff failures, no hang.
        unused = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        unused.bind(("127.0.0.1", 0))
        closed_port = unused.getsockname()[1]
        unused.close()
        dead = PlayerViewTcpClient(
            port=closed_port,
            connect_timeout_s=0.05,
            backoff_initial_s=0.02,
            backoff_max_s=0.05,
        )
        started = time.monotonic()
        self.assertIsNone(dead.read_view(timeout=0.15))
        self.assertLess(time.monotonic() - started, 0.6)
        self.assertGreaterEqual(dead.stats["connect_errors"], 1)
        dead.close()

    def test_receiver_cli_rejects_invalid_host_port_timeout_without_traceback(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_companion_receiver_validation",
            REPO / "scripts" / "run_companion_receiver.py",
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        invalid_cases = [
            ["--host", "0.0.0.0", "--once"],
            ["--host", "example.com", "--once"],
            ["--port", "-1", "--once"],
            ["--port", "70000", "--once"],
            ["--timeout-s", "nan", "--once"],
            ["--timeout-s", "inf", "--once"],
            ["--timeout-s=-inf", "--once"],
            ["--timeout-s=-1", "--once"],
            ["--poll-timeout-s", "nan", "--once"],
            ["--poll-timeout-s", "0", "--once"],
        ]
        for argv in invalid_cases:
            err = io.StringIO()
            with redirect_stderr(err):
                try:
                    rc = module.main(argv)
                except SystemExit as exc:
                    rc = exc.code
            self.assertEqual(rc, 2, f"argv={argv} stderr={err.getvalue()}")
            self.assertTrue(err.getvalue().strip(), f"argv={argv} missing error message")
            self.assertNotIn("Traceback", err.getvalue())
        # Subprocess path returns exit 2 with no Python traceback.
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO / "src")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(REPO / "scripts" / "run_companion_receiver.py"),
                "--host",
                "0.0.0.0",
                "--once",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn("[FAIL]", proc.stderr)

    def test_receiver_cli_fallback_once(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "run_companion_receiver", REPO / "scripts" / "run_companion_receiver.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        temp_dir = Path(tempfile.mkdtemp(prefix="fsd_cli_stream_"))
        fallback = temp_dir / "fsd_player_view.json"
        try:
            write_atomic_json(fallback, self._fixture_view())
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = module.main(
                    [
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "0",
                        "--fallback",
                        str(fallback),
                        "--once",
                        "--timeout-s",
                        "1.0",
                        "--poll-timeout-s",
                        "0.05",
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("[companion] view=1", out)
            self.assertIn("phase=shop", out)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
