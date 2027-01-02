"""Regression & parity tests for ``balatro_fsd.bridge.rules`` and ``probabilities_normal``.

Verifies:
- ``balatro_fsd.bridge.rules`` is pure Python stdlib (zero torch/numpy or adapter imports).
- ``rl_policy`` imports ``SHOP_REROLL_CAP`` and ``apply_shop_reroll_guard`` from
  ``balatro_fsd.bridge.rules`` and never imports ``balatrobot_adapter`` (AST + runtime).
- ``player_view_adapter`` and ``balatrobot_adapter`` re-export the exact same
  ``bridge.rules`` objects (identity ``is`` checks).
- ``normalize_probabilities_normal`` edge cases.
- End-to-end forwarding of ``probabilities_normal`` (1.0, 2.0, 4.0) through both
  ``PlayerViewAdapter.translate`` and ``StateTranslator.translate`` into
  ``combat_physics.evaluate_hand_subset`` Lucky Card expected +Mult.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

from balatro_fsd.bridge import balatrobot_adapter as ba
from balatro_fsd.bridge import player_view_adapter as pva
from balatro_fsd.bridge import rules as br
from balatro_fsd.bridge.player_view_centers import CENTER_KEY_TO_SET
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT
from balatro_fsd.card_targets import card_target_requirement, has_valid_target_selection
from balatro_fsd.strategy.combat_physics import evaluate_hand_subset
from balatro_fsd.strategy.physics_formulas import (
    ALWAYS_USABLE_CONSUMABLES,
    EDITION_ARITHMETIC_BONUS,
    IS_SCALING_JOKER_KEYS,
    POKER_HAND_NAMES,
    RANK_NOMINAL_CHIPS,
    TARGET_LESS_HAND_CONSUMABLES,
    blue_joker_chips_per_card,
    joker_editionless,
    mystic_summit_extra,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
RULES_PY = SRC_ROOT / "balatro_fsd" / "bridge" / "rules.py"
RL_POLICY_PY = SRC_ROOT / "balatro_fsd" / "strategy" / "rl_policy.py"

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _run_py_check(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _make_pv_selecting_hand(
    *,
    probabilities_normal: Any = 1,
    enhancement: str | None = "m_lucky",
) -> dict[str, Any]:
    hands = {
        name: {
            "level": 1,
            "chips": 10.0,
            "mult": 10.0,
            "played": 0,
            "played_this_round": 0,
            "visible": True,
        }
        for name in POKER_HAND_NAMES
    }
    return {
        "format": PLAYER_VIEW_FORMAT,
        "phase": "selecting_hand",
        "run": {
            "back": "b_red",
            "stake": 1,
            "challenge": None,
            "win_ante": 8,
            "won": False,
        },
        "game": {
            "ante": 1,
            "round": 1,
            "dollars": 4,
            "chips": 0,
            "skips": 0,
            "hands_played": 0,
            "unused_discards": 0,
            "hand_size": 8,
            "joker_slots": 5,
            "consumable_slots": 2,
            "interest_cap": 25,
            "interest_amount": 1,
            "discount_percent": 0,
            "inflation": 0,
            "rental_rate": 3,
            "bankrupt_at": 0,
            "probabilities_normal": probabilities_normal,
            "last_tarot_planet": None,
            "last_hand_played": None,
            "most_played_hand": None,
            "blind_on_deck": "Small",
            "boss_rerolled": False,
        },
        "current_round": {
            "hands_left": 4,
            "discards_left": 3,
            "hands_played": 0,
            "discards_used": 0,
            "reroll_cost": 5,
            "free_rerolls": 0,
            "cash_out": 0,
        },
        "blind": {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300,
            "mult": 1.0,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        },
        "blinds": {
            "Small": {
                "key": "bl_small",
                "state": "Current",
                "chips": 300,
                "tag": None,
                "orbital_hand": None,
            },
            "Big": {
                "key": "bl_big",
                "state": "Upcoming",
                "chips": 450,
                "tag": None,
                "orbital_hand": None,
            },
            "Boss": {
                "key": "bl_goad",
                "state": "Upcoming",
                "chips": 600,
                "tag": None,
                "orbital_hand": None,
            },
        },
        "hands": hands,
        "vouchers": [],
        "tags": [],
        "consumable_usage": {},
        "hand": [
            {
                "id": 1,
                "face_down": False,
                "key": enhancement or "c_base",
                "front": "H_A",
                "suit": "Hearts",
                "rank": "Ace",
                "edition": None,
                "seal": None,
                "debuff": False,
                "cost": 1,
                "sell_cost": 1,
                "stickers": {
                    "eternal": False,
                    "perishable": False,
                    "perish_tally": 0,
                    "rental": False,
                    "pinned": False,
                },
                "ability": {
                    "mult": 0.0,
                    "h_mult": 0.0,
                    "h_x_mult": 0.0,
                    "h_dollars": 0.0,
                    "p_dollars": 0.0,
                    "t_mult": 0.0,
                    "t_chips": 0.0,
                    "x_mult": 0.0,
                    "h_size": 0.0,
                    "d_size": 0.0,
                    "extra_value": 0.0,
                    "perma_bonus": 0.0,
                    "bonus": 0.0,
                    "hands_played_at_create": 0.0,
                    "extra": None,
                    "forced_selection": False,
                },
                "shape": "card",
                "sellable": False,
                "shaking": False,
                "forced": False,
            }
        ],
        "play": [],
        "jokers": [],
        "consumables": [],
        "shop": None,
        "pack": None,
        "deck": [],
        "deck_size": 51,
        "discard_size": 0,
        "last_score": None,
        "last_play": None,
    }


def _make_bb_selecting_hand(
    *,
    probabilities_normal: Any = 1,
    nested_in_game: bool = False,
    enhancement: str | None = "LUCKY",
) -> dict[str, Any]:
    hands = {
        name: {"level": 1, "chips": 10.0, "mult": 10.0, "played": 0} for name in POKER_HAND_NAMES
    }
    card: dict[str, Any] = {
        "id": 1,
        "value": {"suit": "HEARTS", "rank": "ACE"},
        "modifier": {"enhancement": enhancement} if enhancement else {},
        "state": {"debuff": False},
    }
    gs: dict[str, Any] = {
        "state": "SELECTING_HAND",
        "ante_num": 1,
        "round_num": 1,
        "money": 4,
        "round": {"hands_left": 4, "discards_left": 3, "chips": 0, "reroll_cost": 5},
        "hands": hands,
        "hand": {"limit": 8, "count": 1, "cards": [card]},
        "jokers": {"limit": 5, "count": 0, "cards": []},
        "consumables": {"limit": 2, "count": 0, "cards": []},
        "blinds": {
            "small": {"status": "CURRENT", "score": 300},
            "big": {"status": "UPCOMING", "score": 450},
            "boss": {"status": "UPCOMING", "score": 600},
        },
        "cards": {"count": 51},
    }
    if nested_in_game:
        gs["game"] = {"probabilities_normal": probabilities_normal}
    else:
        gs["probabilities_normal"] = probabilities_normal
    return gs


class TestBridgeRulesPurityAndDecoupling(unittest.TestCase):
    def test_rules_module_is_pure_stdlib(self) -> None:
        tree = ast.parse(RULES_PY.read_text(encoding="utf-8"), filename=str(RULES_PY))
        imported_modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module)
        for mod in imported_modules:
            root = mod.split(".", 1)[0]
            self.assertNotIn(root, {"torch", "numpy", "balatro_fsd"}, f"unexpected import {mod}")

    def test_rules_runtime_import_avoids_heavy_and_adapter_modules(self) -> None:
        proc = _run_py_check(
            "import sys\n"
            "import balatro_fsd.bridge.rules\n"
            "for mod in (\n"
            "    'torch',\n"
            "    'numpy',\n"
            "    'balatro_fsd.bridge.balatrobot_adapter',\n"
            "    'balatro_fsd.bridge.player_view_adapter',\n"
            "):\n"
            "    assert mod not in sys.modules, f'unexpectedly imported {mod}'\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")

    def test_rl_policy_ast_does_not_import_balatrobot_adapter(self) -> None:
        source = RL_POLICY_PY.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(RL_POLICY_PY))
        imported_rules_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                self.assertFalse(
                    "balatrobot_adapter" in module,
                    f"rl_policy.py must not import from {module}",
                )
                if module == "balatro_fsd.bridge.rules":
                    imported_rules_names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        "balatrobot_adapter" in alias.name,
                        f"rl_policy.py must not import {alias.name}",
                    )
        self.assertIn("SHOP_REROLL_CAP", imported_rules_names)
        self.assertIn("apply_shop_reroll_guard", imported_rules_names)

    @unittest.skipUnless(_HAS_TORCH, "torch unavailable in current interpreter")
    def test_rl_policy_runtime_import_skips_balatrobot_adapter(self) -> None:
        proc = _run_py_check(
            "import sys\n"
            "import balatro_fsd.strategy.rl_policy\n"
            "assert 'balatro_fsd.bridge.balatrobot_adapter' not in sys.modules, "
            "'rl_policy imported balatrobot_adapter'\n"
            "assert 'balatro_fsd.bridge.rules' in sys.modules\n"
        )
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")


class TestBridgeRulesIdentity(unittest.TestCase):
    def test_adapters_share_exact_rules_objects(self) -> None:
        self.assertIs(pva.SHOP_REROLL_CAP, br.SHOP_REROLL_CAP)
        self.assertIs(ba.SHOP_REROLL_CAP, br.SHOP_REROLL_CAP)
        self.assertIs(pva.REROLL_BOSS_RPC_SUPPORTED, br.REROLL_BOSS_RPC_SUPPORTED)
        self.assertIs(ba.REROLL_BOSS_RPC_SUPPORTED, br.REROLL_BOSS_RPC_SUPPORTED)

        self.assertIs(pva.apply_shop_reroll_guard, br.apply_shop_reroll_guard)
        self.assertIs(ba.apply_shop_reroll_guard, br.apply_shop_reroll_guard)
        self.assertIs(pva.can_reroll_boss_public, br.can_reroll_boss_public)
        self.assertIs(ba.can_reroll_boss_public, br.can_reroll_boss_public)
        self.assertIs(pva.pack_skip_legal, br.pack_skip_legal)
        self.assertIs(ba.pack_skip_legal, br.pack_skip_legal)
        self.assertIs(pva._normalize_key, br.normalize_key)
        self.assertIs(ba._normalize_key, br.normalize_key)
        self.assertIs(pva._snapshot_pack_cards, br.snapshot_pack_cards)
        self.assertIs(ba.snapshot_pack_cards, br.snapshot_pack_cards)
        self.assertIs(pva.normalize_probabilities_normal, br.normalize_probabilities_normal)
        self.assertIs(ba.normalize_probabilities_normal, br.normalize_probabilities_normal)

        self.assertIs(pva.CONSUMABLE_SETS, br.CONSUMABLE_SETS)
        self.assertIs(ba.CONSUMABLE_SETS, br.CONSUMABLE_SETS)
        self.assertIs(ba.DECK_NAME_TO_KEY, br.DECK_NAME_TO_KEY)
        self.assertIs(ba.DECK_KEY_TO_NAME, br.DECK_KEY_TO_NAME)
        self.assertIs(pva.ABILITY_REQUIRED_KEYS, br.ABILITY_REQUIRED_KEYS)
        self.assertIs(pva._ABILITY_NUMERIC_FIELDS, br.ABILITY_NUMERIC_FIELDS)
        self.assertIs(ba._ABILITY_NUMERIC_FIELDS, br.ABILITY_NUMERIC_FIELDS)
        self.assertIs(pva._ABILITY_OPTIONAL_NUMERIC_FIELDS, br.ABILITY_OPTIONAL_NUMERIC_FIELDS)
        self.assertIs(ba._ABILITY_OPTIONAL_NUMERIC_FIELDS, br.ABILITY_OPTIONAL_NUMERIC_FIELDS)
        self.assertIs(pva._ABILITY_BOOL_FIELDS, br.ABILITY_BOOL_FIELDS)
        self.assertIs(ba._ABILITY_BOOL_FIELDS, br.ABILITY_BOOL_FIELDS)


class TestProbabilitiesNormalAndEndToEnd(unittest.TestCase):
    def test_normalize_probabilities_normal_edge_cases(self) -> None:
        cases: list[tuple[Any, float]] = [
            (None, 1.0),
            (0, 1.0),
            (0.0, 1.0),
            (-1, 1.0),
            (-0.5, 1.0),
            (float("nan"), 1.0),
            (float("inf"), 1.0),
            (float("-inf"), 1.0),
            (True, 1.0),
            (False, 1.0),
            ("invalid", 1.0),
            ("", 1.0),
            ("2", 2.0),
            ("4.0", 4.0),
            (1.0, 1.0),
            (2.0, 2.0),
            (4.0, 4.0),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(br.normalize_probabilities_normal(raw), expected)

    def test_player_view_adapter_forwards_probabilities_normal_to_combat_physics(self) -> None:
        adapter = pva.PlayerViewAdapter()
        plain_snap, _ = adapter.translate(
            _make_pv_selecting_hand(probabilities_normal=1.0, enhancement=None)
        )
        base_mult = evaluate_hand_subset(plain_snap, [0])[4]

        for p_norm, expected_add in ((1.0, 4.0), (2.0, 8.0), (4.0, 16.0)):
            with self.subTest(p_norm=p_norm):
                snap, _ = adapter.translate(
                    _make_pv_selecting_hand(probabilities_normal=p_norm, enhancement="m_lucky")
                )
                self.assertEqual(snap["probabilities_normal"], p_norm)
                self.assertEqual(snap["hand"][0]["enhancement"], "m_lucky")
                self.assertAlmostEqual(
                    evaluate_hand_subset(snap, [0])[4] - base_mult,
                    expected_add,
                    places=9,
                )

        # Invalid/missing values normalize to 1.0.
        bad_snap, _ = adapter.translate(
            _make_pv_selecting_hand(probabilities_normal=-3, enhancement="m_lucky")
        )
        self.assertEqual(bad_snap["probabilities_normal"], 1.0)
        self.assertEqual(pva.SNAPSHOT_DEFAULTS["probabilities_normal"], 1.0)

    def test_balatrobot_adapter_forwards_probabilities_normal_to_combat_physics(self) -> None:
        translator = ba.StateTranslator()
        plain_snap, _ = translator.translate(
            _make_bb_selecting_hand(probabilities_normal=1.0, enhancement=None)
        )
        base_mult = evaluate_hand_subset(plain_snap, [0])[4]

        for nested_in_game in (False, True):
            for p_norm, expected_add in ((1.0, 4.0), (2.0, 8.0), (4.0, 16.0)):
                with self.subTest(nested_in_game=nested_in_game, p_norm=p_norm):
                    snap, _ = translator.translate(
                        _make_bb_selecting_hand(
                            probabilities_normal=p_norm,
                            nested_in_game=nested_in_game,
                            enhancement="LUCKY",
                        )
                    )
                    self.assertEqual(snap["probabilities_normal"], p_norm)
                    self.assertEqual(snap["hand"][0]["enhancement"], "m_lucky")
                    self.assertAlmostEqual(
                        evaluate_hand_subset(snap, [0])[4] - base_mult,
                        expected_add,
                        places=9,
                    )

        bad_snap, _ = translator.translate(
            _make_bb_selecting_hand(probabilities_normal=0, enhancement="LUCKY")
        )
        self.assertEqual(bad_snap["probabilities_normal"], 1.0)


def _make_pv_joker_card(
    key: str,
    *,
    edition: str | None = None,
    ability_overrides: dict[str, Any] | None = None,
    card_id: int = 10,
) -> dict[str, Any]:
    ability = br.default_joker_ability_fields()
    if ability_overrides:
        ability.update(ability_overrides)
    return {
        "id": card_id,
        "face_down": False,
        "key": key,
        "front": None,
        "suit": None,
        "rank": None,
        "edition": edition,
        "seal": None,
        "debuff": False,
        "cost": 6,
        "sell_cost": 3,
        "stickers": {
            "eternal": False,
            "perishable": False,
            "perish_tally": 0,
            "rental": False,
            "pinned": False,
        },
        "ability": ability,
        "shape": "joker",
        "sellable": True,
        "shaking": False,
        "forced": False,
    }


class TestExtractedBridgeRulesParity(unittest.TestCase):
    def test_rules_all_exports_complete(self) -> None:
        required = {
            "SHOP_REROLL_CAP",
            "REROLL_BOSS_RPC_SUPPORTED",
            "normalize_key",
            "normalize_deck_key",
            "normalize_probabilities_normal",
            "snapshot_pack_cards",
            "can_reroll_boss_public",
            "apply_shop_reroll_guard",
            "pack_skip_legal",
            "consumable_usable",
            "empty_deck_summary",
            "apply_deck_stake_modifiers",
            "edition_arithmetic_bonus",
            "joker_functional_stats",
            "default_joker_ability_fields",
            "joker_ability_fields",
            "infer_set_from_key",
            "playing_card_base_chips",
            "shop_buy_and_use_masks",
            "voucher_and_booster_masks",
            "sellable_masks",
            "pickable_pack_masks",
            "joker_swap_count",
            "phase_scalar_flags",
            "count_legal_actions",
            "orbital_hand_public",
        }
        self.assertTrue(required.issubset(set(br.__all__)))
        for name in required:
            self.assertTrue(hasattr(br, name), f"missing export {name}")

    def test_j_baseball_guard_parity_and_fix_in_balatrobot_adapter(self) -> None:
        pv_adapter = pva.PlayerViewAdapter()
        bb_translator = ba.StateTranslator()

        for edition, expected_x in ((None, 1.0), ("polychrome", 1.5)):
            with self.subTest(edition=edition):
                pv_view = _make_pv_selecting_hand()
                pv_view["jokers"] = [
                    _make_pv_joker_card(
                        "j_baseball",
                        edition=edition,
                        ability_overrides={"x_mult": 1.5, "extra": {"x_mult": 1.5}},
                    )
                ]
                pv_snap, _ = pv_adapter.translate(pv_view)

                bb_gs = _make_bb_selecting_hand()
                bb_card: dict[str, Any] = {
                    "id": 10,
                    "key": "j_baseball",
                    "ability": {"x_mult": 1.5, "extra": {"x_mult": 1.5}},
                }
                if edition is not None:
                    bb_card["modifier"] = {"edition": edition.upper()}
                bb_gs["jokers"] = {"limit": 5, "count": 1, "cards": [bb_card]}
                bb_snap, _ = bb_translator.translate(bb_gs)

                self.assertEqual(pv_snap["jokers"][0]["x_mult_val"], expected_x)
                self.assertEqual(bb_snap["jokers"][0]["x_mult_val"], expected_x)

        # Even explicit direct x_mult_val alias must not leak onto j_baseball.
        bb_gs_direct = _make_bb_selecting_hand()
        bb_gs_direct["jokers"] = {
            "limit": 5,
            "count": 1,
            "cards": [{"id": 11, "key": "j_baseball", "x_mult_val": 1.5}],
        }
        bb_snap_direct, _ = bb_translator.translate(bb_gs_direct)
        self.assertEqual(bb_snap_direct["jokers"][0]["x_mult_val"], 1.0)

    def test_joker_functional_stats_conditional_guards(self) -> None:
        common_kw = dict(
            edition_table=EDITION_ARITHMETIC_BONUS,
            scaling_keys=IS_SCALING_JOKER_KEYS,
            blue_joker_chips_per_card=blue_joker_chips_per_card,
            mystic_summit_extra=mystic_summit_extra,
        )
        # Acrobat active only on selecting_hand with hands_left <= 1.
        self.assertEqual(
            br.joker_functional_stats(
                key="j_acrobat",
                ability={"extra": 3.0},
                edition="polychrome",
                phase="selecting_hand",
                hands_left=1,
                **common_kw,
            )[2],
            4.5,
        )
        self.assertEqual(
            br.joker_functional_stats(
                key="j_acrobat",
                ability={"extra": 3.0},
                edition="polychrome",
                phase="selecting_hand",
                hands_left=2,
                **common_kw,
            )[2],
            1.5,
        )
        # Mystic Summit only adds +mult when discards_left == d_remaining.
        self.assertEqual(
            br.joker_functional_stats(
                key="j_mystic_summit",
                ability={"extra": {"d_remaining": 0, "mult": 15}},
                discards_left=0,
                **common_kw,
            )[1],
            15.0,
        )
        self.assertEqual(
            br.joker_functional_stats(
                key="j_mystic_summit",
                ability={"extra": {"d_remaining": 0, "mult": 15}},
                discards_left=1,
                **common_kw,
            )[1],
            0.0,
        )
        # Blue Joker scales by remaining deck; Odd Todd/Half stay flat 0.
        self.assertEqual(
            br.joker_functional_stats(
                key="j_blue_joker",
                ability={"extra": {"chips": 2}},
                deck_remaining=40,
                **common_kw,
            )[0],
            80.0,
        )
        self.assertEqual(
            br.joker_functional_stats(
                key="j_odd_todd",
                ability={"extra": {"chips": 31}},
                **common_kw,
            )[0],
            0.0,
        )
        self.assertEqual(
            br.joker_functional_stats(
                key="j_half",
                ability={"extra": {"mult": 20, "size": 3}},
                **common_kw,
            )[1],
            0.0,
        )
        # Non-joker returns zero tuple.
        self.assertEqual(
            br.joker_functional_stats(key="c_fool", ability={}, is_joker=False),
            (0.0, 0.0, 0.0, False, 0.0),
        )

    def test_empty_deck_summary_returns_fresh_dicts(self) -> None:
        a = br.empty_deck_summary()
        b = br.empty_deck_summary()
        self.assertEqual(a, b)
        a["suit_counts"][0] = 9
        self.assertEqual(b["suit_counts"][0], 0)
        self.assertEqual(len(a["full_deck_rank_counts"]), 13)
        self.assertEqual(len(a["full_enhancement_counts"]), 8)
        self.assertEqual(len(a["full_seal_counts"]), 4)
        self.assertEqual(len(a["full_edition_counts"]), 4)

    def test_normalize_deck_key_and_modifiers_parity(self) -> None:
        pv_adapter = pva.PlayerViewAdapter()
        bb_translator = ba.StateTranslator()
        for raw_deck, expected_key in (
            ("Green Deck", "b_green"),
            ("b_plasma", "b_plasma"),
            ("  Ghost   Deck ", "b_ghost"),
            ("RED", "b_red"),
            ("Erratic Deck", "b_erratic"),
        ):
            with self.subTest(raw_deck=raw_deck):
                self.assertEqual(br.normalize_deck_key(raw_deck), expected_key)
                self.assertEqual(
                    br.normalize_deck_key("custom_mod", preserve_unknown=True),
                    "custom_mod",
                )
                self.assertEqual(
                    br.normalize_deck_key("custom_mod", preserve_unknown=False),
                    "",
                )
                self.assertEqual(
                    br.normalize_deck_key("b_custom", preserve_unknown=False),
                    "b_custom",
                )

        # End-to-end deterministic deck/stake modifier parity.
        for deck_name, stake in (("Green Deck", 8), ("Plasma Deck", 4), ("Ghost Deck", 2)):
            with self.subTest(deck_name=deck_name, stake=stake):
                pv_view = _make_pv_selecting_hand()
                pv_view["run"]["back"] = deck_name
                pv_view["run"]["stake"] = stake
                pv_snap, _ = pv_adapter.translate(pv_view)

                bb_gs = _make_bb_selecting_hand()
                bb_gs["back"] = deck_name
                bb_gs["stake"] = stake
                bb_snap, _ = bb_translator.translate(bb_gs)

                for field in (
                    "back",
                    "no_blind_reward_small",
                    "stake_scaling",
                    "enable_eternals_in_shop",
                    "enable_perishables_in_shop",
                    "enable_rentals_in_shop",
                    "no_interest",
                    "ante_scaling",
                    "money_per_hand",
                    "money_per_discard",
                    "spectral_rate",
                ):
                    self.assertEqual(pv_snap[field], bb_snap[field], f"mismatch on {field}")

        # Voucher/joker derived modifiers.
        mods = br.apply_deck_stake_modifiers(
            "b_red",
            1,
            used_vouchers=["v_seed_money"],
            joker_keys=["j_to_the_moon", "j_credit_card"],
        )
        self.assertEqual(mods["interest_cap"], 50)
        self.assertEqual(mods["interest_amount"], 2)
        self.assertEqual(mods["bankrupt_at"], -20)
        self.assertEqual(
            br.apply_deck_stake_modifiers("b_red", 1, used_vouchers=["v_money_tree"])[
                "interest_cap"
            ],
            100,
        )

    def test_edition_set_ability_and_base_chips_rules(self) -> None:
        self.assertEqual(
            br.edition_arithmetic_bonus("FOIL", EDITION_ARITHMETIC_BONUS),
            (50.0, 0.0, 1.0),
        )
        self.assertEqual(
            br.edition_arithmetic_bonus("holo", EDITION_ARITHMETIC_BONUS),
            (0.0, 10.0, 1.0),
        )
        self.assertEqual(
            br.edition_arithmetic_bonus("polychrome", EDITION_ARITHMETIC_BONUS),
            (0.0, 0.0, 1.5),
        )
        self.assertEqual(
            br.edition_arithmetic_bonus(None, EDITION_ARITHMETIC_BONUS),
            (0.0, 0.0, 1.0),
        )

        self.assertEqual(
            br.infer_set_from_key("j_joker", center_key_to_set=CENTER_KEY_TO_SET),
            "Joker",
        )
        self.assertEqual(
            br.infer_set_from_key(
                "c_soul",
                spectral_keys={"c_soul"},
                default="Default",
                include_back_and_enhanced=False,
            ),
            "Spectral",
        )
        self.assertEqual(
            br.infer_set_from_key("m_glass", include_back_and_enhanced=True),
            "Enhanced",
        )
        self.assertEqual(
            br.infer_set_from_key("b_red", include_back_and_enhanced=False, default="Default"),
            "Default",
        )

        ab = br.joker_ability_fields(
            {
                "mult": 4,
                "caino_xmult": float("nan"),
                "yorick_discards": 12,
                "to_do_poker_hand": {"name": "Two Pair"},
                "couponed": True,
                "extra": {"a": 1},
            }
        )
        self.assertEqual(ab["mult"], 4.0)
        self.assertIsNone(ab["caino_xmult"])
        self.assertEqual(ab["yorick_discards"], 12.0)
        self.assertEqual(ab["to_do_poker_hand"], "Two Pair")
        self.assertTrue(ab["couponed"])
        self.assertEqual(
            br.joker_ability_fields(None, hidden=True), br.default_joker_ability_fields()
        )

        # Base chips: PlayerView bonus mode vs BalatroBot enhancement-default mode vs explicit.
        self.assertEqual(
            br.playing_card_base_chips(
                rank="Ace",
                bonus=30.0,
                perma_bonus=5.0,
                rank_nominal_chips=RANK_NOMINAL_CHIPS,
            ),
            46.0,
        )
        self.assertEqual(
            br.playing_card_base_chips(
                rank="Ace",
                enhancement="m_bonus",
                use_enhancement_defaults=True,
                rank_nominal_chips=RANK_NOMINAL_CHIPS,
            ),
            41.0,
        )
        self.assertEqual(
            br.playing_card_base_chips(
                enhancement="m_stone",
                use_enhancement_defaults=True,
                rank_nominal_chips=RANK_NOMINAL_CHIPS,
            ),
            50.0,
        )
        self.assertEqual(
            br.playing_card_base_chips(
                enhancement="m_stone",
                explicit_chips=77,
                has_explicit=True,
            ),
            77.0,
        )

    def test_consumable_usable_and_mask_helpers(self) -> None:
        base_kw = dict(
            always_usable=ALWAYS_USABLE_CONSUMABLES,
            target_less_hand=TARGET_LESS_HAND_CONSUMABLES,
            joker_editionless_fn=joker_editionless,
            card_target_requirement_fn=card_target_requirement,
            has_valid_target_fn=has_valid_target_selection,
        )
        snap = {
            "jokers": [{"index": 0, "key": "j_joker", "edition": None}],
            "consumables": [],
            "joker_limit": 2,
            "consumable_limit": 2,
            "last_tarot_planet": "c_mercury",
            "hand": [{"index": 0, "rank": "Ace", "suit": "Hearts", "edition": None}],
        }
        # Always usable planet in shop, blocked when debuffed.
        self.assertTrue(br.consumable_usable({"key": "c_mercury"}, snap, "shop", **base_kw))
        self.assertFalse(
            br.consumable_usable(
                {"key": "c_mercury"}, snap, "shop", raw_card={"debuff": True}, **base_kw
            )
        )
        self.assertFalse(
            br.consumable_usable({"key": "c_mercury", "usable": False}, snap, "shop", **base_kw)
        )
        # Aura allowed only in pack_opening with compatible pack_kind (or None).
        self.assertFalse(
            br.consumable_usable(
                {"key": "c_aura"}, snap, "selecting_hand", for_pack=False, **base_kw
            )
        )
        self.assertFalse(
            br.consumable_usable(
                {"key": "c_aura"},
                snap,
                "pack_opening",
                pack_kind="Buffoon",
                for_pack=True,
                **base_kw,
            )
        )
        self.assertTrue(
            br.consumable_usable(
                {"key": "c_aura"},
                snap,
                "pack_opening",
                pack_kind="Spectral",
                for_pack=True,
                **base_kw,
            )
        )
        self.assertTrue(
            br.consumable_usable(
                {"key": "c_aura"}, snap, "pack_opening", pack_kind=None, for_pack=True, **base_kw
            )
        )
        # c_fool & c_ankh & c_judgement.
        self.assertTrue(br.consumable_usable({"key": "c_fool"}, snap, "shop", **base_kw))
        self.assertTrue(br.consumable_usable({"key": "c_ankh"}, snap, "shop", **base_kw))
        self.assertTrue(br.consumable_usable({"key": "c_judgement"}, snap, "shop", **base_kw))

        # Shop / voucher / booster / sellable / pack masks.
        shop_items = [
            {"index": 0, "set": "Joker", "cost": 5, "key": "j_joker"},
            {"index": 1, "set": "Planet", "cost": 3, "key": "c_mercury"},
            {"index": 2, "set": "Unknown", "cost": 0, "key": "x_mystery"},
        ]
        buy, bau = br.shop_buy_and_use_masks(
            phase="shop",
            shop_items=shop_items,
            joker_count=1,
            joker_limit=2,
            consumable_count=0,
            consumable_limit=2,
            spendable=4,
            consumable_usable_fn=lambda item, raw: br.consumable_usable(
                item, snap, "shop", raw_card=raw, in_consumables=False, **base_kw
            ),
            free_cost_always_ok=True,
            allow_unknown_set=False,
        )
        self.assertEqual(buy, [1])
        self.assertEqual(bau, [{"index": 1, "targets": None}])

        rv, ob = br.voucher_and_booster_masks(
            phase="shop",
            shop_vouchers=[{"index": 0, "cost": 10}],
            shop_boosters=[{"index": 0, "cost": 0}, {"index": 1, "cost": 6}],
            spendable=-1,
            shop_only=True,
            free_booster_always_ok=True,
        )
        self.assertEqual(rv, [])
        self.assertEqual(ob, [0])

        sj, sc = br.sellable_masks(
            phase="shop",
            jokers=[{"index": 0, "eternal": False}, {"index": 1, "eternal": True}],
            consumables=[{"index": 0}],
            raw_jokers=[{"sellable": False}, {"sellable": False}],
            raw_consumables=[{"sellable": True}],
            respect_raw_sellable=True,
        )
        self.assertEqual(sj, [])
        self.assertEqual(sc, [0])
        sj2, sc2 = br.sellable_masks(
            phase="shop",
            jokers=[{"index": 0, "eternal": False}, {"index": 1, "eternal": True}],
            consumables=[{"index": 0}],
            respect_raw_sellable=False,
        )
        self.assertEqual(sj2, [0])
        self.assertEqual(sc2, [0])

        pk, pkc = br.pickable_pack_masks(
            phase="pack_opening",
            pack_cards=[
                {"index": 0, "set": "Joker", "key": "j_joker"},
                {"index": 1, "set": "Planet", "key": "c_mercury"},
            ],
            joker_count=2,
            joker_limit=2,
            consumable_usable_fn=lambda card, raw: br.consumable_usable(
                card, snap, "pack_opening", for_pack=True, pack_kind="Celestial", **base_kw
            ),
            pack_choices_left=1,
            require_choices_left=True,
        )
        self.assertEqual(pk, [1])
        self.assertEqual(pkc, [{"index": 1, "targets": None}])
        pk_empty, _ = br.pickable_pack_masks(
            phase="pack_opening",
            pack_cards=[{"index": 0, "set": "Planet", "key": "c_mercury"}],
            joker_count=0,
            joker_limit=5,
            consumable_usable_fn=lambda _c, _r: True,
            pack_choices_left=0,
            require_choices_left=True,
        )
        self.assertEqual(pk_empty, [])

    def test_orbital_visibility_phase_flags_and_legal_count(self) -> None:
        self.assertIsNone(br.orbital_hand_public("Flush", "tag_coupon"))
        self.assertEqual(br.orbital_hand_public("  Flush  ", "tag_orbital"), "Flush")
        self.assertEqual(br.orbital_hand_public({"name": "Pair"}, "tag_orbital"), "Pair")
        self.assertEqual(
            br.orbital_hand_public("  Flush  ", "tag_orbital", strip_whitespace=False),
            "  Flush  ",
        )

        # Pinned-aware joker swaps.
        self.assertEqual(br.joker_swap_count([False, False, False]), 4)
        self.assertEqual(br.joker_swap_count([False, True, False]), 0)

        flags = br.phase_scalar_flags(
            phase="selecting_hand",
            blind_on_deck="Small",
            hand_len=3,
            hands_left=2,
            discards_left=1,
            dollars=10,
            bankrupt_at=0,
            used_vouchers=["v_retcon"],
            boss_rerolled=False,
            free_rerolls=0,
            reroll_cost=5,
            snapshot={"pack_cards": []},
        )
        self.assertTrue(flags["can_play_hand"])
        self.assertTrue(flags["can_discard"])
        self.assertFalse(flags["can_reroll_boss"])
        self.assertEqual(
            br.count_legal_actions(
                phase="selecting_hand",
                hand_len=3,
                flags=flags,
                buyable_shop_indices=[],
                buy_and_use_choices=[],
                redeemable_voucher_indices=[],
                openable_booster_indices=[],
                pickable_pack_indices=[],
                sellable_joker_indices=[0, 1],
                sellable_consumable_indices=[],
                usable_consumable_choices=[],
                joker_swaps=2,
                include_pack_hand_swaps=True,
            ),
            # play(1)+discard(1)+sort(2)+hand_swaps(4)+sell_joker(2)+joker_swaps(2) = 12
            12,
        )


def _load_rl_policy_live_frame_helpers() -> dict[str, Any]:
    """Load the pure-stdlib live-frame helpers from rl_policy.py without importing torch."""
    import json
    import math

    source = RL_POLICY_PY.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(RL_POLICY_PY))
    wanted_assigns = {"_LIVE_FRAME_REQUIRED_KEYS"}
    wanted_funcs = {
        "_resolve_native_encode_live_frame_json",
        "validate_live_frame_json_payload",
        "encode_live_frame_json_native",
    }
    selected_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in wanted_assigns:
                selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets):
                selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            selected_nodes.append(node)
    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {
        "Any": Any,
        "json": json,
        "math": math,
        "OBS_VERSION_V11": "v11_zero_drop_p2",
    }
    exec(compile(mod, str(RL_POLICY_PY), "exec"), ns)
    return ns


class TestRlPolicyLiveFrameWrapperContract(unittest.TestCase):
    def test_init_flag_defaults_true(self) -> None:
        source = RL_POLICY_PY.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(RL_POLICY_PY))
        init_fn: ast.FunctionDef | None = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "TokenTransformerPolicy":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        init_fn = item
                        break
        self.assertIsNotNone(init_fn)
        assert init_fn is not None
        kwonly_defaults = {
            arg.arg: default
            for arg, default in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults, strict=False)
        }
        self.assertIn("use_native_live_frame_json", kwonly_defaults)
        default_node = kwonly_defaults["use_native_live_frame_json"]
        self.assertIsInstance(default_node, ast.Constant)
        self.assertIs(default_node.value, True)

    def test_wrapper_validation_and_fallback_behavior(self) -> None:
        import json

        ns = _load_rl_policy_live_frame_helpers()
        validate = ns["validate_live_frame_json_payload"]
        wrapper = ns["encode_live_frame_json_native"]

        valid_payload = {
            "obs_version": "v9_all_deck",
            "has_live_game": True,
            "global": [0.0],
            "group_feats": [0.0],
            "cat_ids": [0],
            "pad_mask": [False],
            "truncation": [0],
            "physics_summary": [0.0] * 64,
            "physics_summary_version": 2,
            "boss_impact": {
                "boss_score_ratio": 1.0,
                "boss_expected_hands_ratio": 0.5,
            },
            "pointer_mask": None,
            "combat": None,
            "joker_reorder": None,
        }
        self.assertTrue(
            validate(valid_payload, obs_version="v9_all_deck", expected_physics_summary_version=2)
        )
        self.assertFalse(
            validate(valid_payload, obs_version="v7", expected_physics_summary_version=2)
        )
        self.assertFalse(
            validate(valid_payload, obs_version="v9_all_deck", expected_physics_summary_version=1)
        )
        for bad_mut in (
            lambda p: p.pop("combat"),
            lambda p: p.update({"has_live_game": "yes"}),
            lambda p: p.update({"global": "not-a-list"}),
            lambda p: p.update(
                {
                    "boss_impact": {
                        "boss_score_ratio": float("nan"),
                        "boss_expected_hands_ratio": 0.0,
                    }
                }
            ),
            lambda p: p.update({"pointer_mask": [1, 2, 3]}),
        ):
            copy_p = dict(valid_payload)
            bad_mut(copy_p)
            self.assertFalse(validate(copy_p, obs_version="v9_all_deck"))

        # Disabled -> never invokes native_fn and returns None.
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def fake_native(*args: Any, **kwargs: Any) -> str:
            calls.append((args, kwargs))
            return json.dumps(valid_payload)

        self.assertIsNone(wrapper({"phase": "shop"}, enabled=False, native_fn=fake_native))
        self.assertEqual(len(calls), 0)

        # Enabled with valid fake native -> forwards exact Rust kwargs and decodes payload.
        out = wrapper(
            {"phase": "selecting_hand"},
            obs_version="v9_all_deck",
            combat={"expected_score": 120.0},
            boss_impact={"boss_score_ratio": 1.0, "boss_expected_hands_ratio": 0.5},
            physics_hint={"shop_delta_score": [0.0]},
            include_joker_reorder=False,
            include_physics_probe=True,
            enabled=True,
            expected_physics_summary_version=2,
            native_fn=fake_native,
        )
        self.assertEqual(out, valid_payload)
        self.assertEqual(len(calls), 1)
        _args, kw = calls[0]
        self.assertEqual(
            set(kw.keys()),
            {
                "obs_version",
                "combat_json",
                "boss_impact_json",
                "physics_json",
                "include_joker_reorder",
                "include_physics_probe",
            },
        )
        self.assertFalse(kw["include_joker_reorder"])
        self.assertTrue(kw["include_physics_probe"])

        # Raising / bad-return / malformed-JSON native -> safe None fallback.
        def boom(*_args: Any, **_kwargs: Any) -> str:
            raise RuntimeError("native error")

        self.assertIsNone(wrapper({}, enabled=True, native_fn=boom))
        self.assertIsNone(wrapper({}, enabled=True, native_fn=lambda *_a, **_k: 123))
        self.assertIsNone(wrapper({}, enabled=True, native_fn=lambda *_a, **_k: "{bad json"))
        self.assertIsNone(wrapper({}, obs_version="v7", enabled=True, native_fn=fake_native))


if __name__ == "__main__":
    unittest.main()
