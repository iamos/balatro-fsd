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
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT
from balatro_fsd.strategy.combat_physics import evaluate_hand_subset
from balatro_fsd.strategy.physics_formulas import POKER_HAND_NAMES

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
            "Small": {"key": "bl_small", "state": "Current", "chips": 300, "tag": None, "orbital_hand": None},
            "Big": {"key": "bl_big", "state": "Upcoming", "chips": 450, "tag": None, "orbital_hand": None},
            "Boss": {"key": "bl_goad", "state": "Upcoming", "chips": 600, "tag": None, "orbital_hand": None},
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
        name: {"level": 1, "chips": 10.0, "mult": 10.0, "played": 0}
        for name in POKER_HAND_NAMES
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


if __name__ == "__main__":
    unittest.main()
