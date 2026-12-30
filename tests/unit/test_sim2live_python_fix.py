"""Regression tests for Order 1 Sim-to-Live Python fixes.

Covers:
1. ``combat_physics.py``: ``j_smeared`` typo fix and ``j_baseball`` canonical
   Uncommon rarity table + ``Kind::OtherJoker`` pass (including debuffed target,
   debuffed/expired Baseball Card, and left-to-right scoring order).
2. ``player_view_adapter.py``: ``j_baseball`` scalar/mapping ``extra`` neutrality
   (0/1/3 Uncommon jokers yield exact 1.0x/1.5x/3.375x end-to-end with no double
   counting) and case/whitespace-insensitive deck normalization for ``b_green``,
   ``b_plasma``, and ``b_ghost``.
3. ``balatrobot_adapter.py``: removal of misleading flat 1.5x ``j_baseball`` hint.
4. ``native_collector.py``: allocation-cleanup 0-ULP/bitwise output equality and
   telemetry invariance (including buffer reuse across multiple rollout steps).
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from balatro_fsd.bridge.balatrobot_adapter import (
    _PUBLIC_JOKER_ARITHMETIC_HINTS,
    evaluate_joker_arithmetic,
)
from balatro_fsd.bridge.player_view_adapter import (
    PlayerViewAdapter,
    _joker_functional_stats,
    _normalize_deck_key,
)
from balatro_fsd.bridge.protocol import PLAYER_VIEW_FORMAT
from balatro_fsd.strategy.combat_physics import (
    _UNCOMMON_JOKER_KEYS,
    evaluate_hand_subset,
)
from balatro_fsd.strategy.physics_formulas import POKER_HAND_NAMES

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_card(
    rank: str = "Ace",
    suit: str = "Hearts",
    *,
    debuffed: bool = False,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "suit": suit,
        "enhancement": None,
        "edition": None,
        "seal": None,
        "debuffed": debuffed,
        "forced_selection": False,
    }


def _make_joker(
    key: str,
    *,
    chips_val: float = 0.0,
    mult_val: float = 0.0,
    x_mult_val: float = 1.0,
    extra: Any = None,
    edition: str | None = None,
    debuffed: bool = False,
    perishable: bool = False,
    perish_tally: float = 5.0,
) -> dict[str, Any]:
    return {
        "key": key,
        "chips_val": chips_val,
        "mult_val": mult_val,
        "x_mult_val": x_mult_val,
        "extra": extra,
        "edition": edition,
        "debuffed": debuffed,
        "perishable": perishable,
        "perish_tally": perish_tally,
    }


def _make_snapshot(
    hand: list[dict[str, Any]],
    jokers: list[dict[str, Any]],
    *,
    back: str = "b_red",
) -> dict[str, Any]:
    return {
        "phase": "selecting_hand",
        "back": back,
        "hand": hand,
        "jokers": jokers,
        "poker_hands": [
            {"name": name, "level": 1, "chips": 10.0, "mult": 10.0}
            for name in POKER_HAND_NAMES
        ],
        "blind": {"key": "bl_small", "disabled": False},
        "deck_remaining": 40,
        "discards_left": 2,
    }


def _make_pv_card(
    card_id: int,
    key: str,
    *,
    rank: str | None = None,
    suit: str | None = None,
    edition: str | None = None,
    debuff: bool = False,
    ability_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ability: dict[str, Any] = {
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
    }
    if ability_overrides:
        ability.update(ability_overrides)
    return {
        "id": card_id,
        "face_down": False,
        "key": key,
        "front": None,
        "suit": suit,
        "rank": rank,
        "edition": edition,
        "seal": None,
        "debuff": debuff,
        "cost": 4,
        "sell_cost": 2,
        "stickers": {
            "eternal": False,
            "perishable": False,
            "perish_tally": 0,
            "rental": False,
            "pinned": False,
        },
        "ability": ability,
        "shape": "card",
        "sellable": True,
        "shaking": False,
        "forced": False,
    }


def _make_player_view(
    *,
    back: str = "b_red",
    jokers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "format": PLAYER_VIEW_FORMAT,
        "phase": "selecting_hand",
        "run": {
            "back": back,
            "stake": 1,
            "challenge": None,
            "win_ante": 8,
            "won": False,
        },
        "game": {
            "ante": 1,
            "round": 1,
            "dollars": 4,
            "chips": 0.0,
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
            "probabilities_normal": 1,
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
            "cash_out": 0.0,
        },
        "blind": {
            "key": "bl_small",
            "name": "Small Blind",
            "chips": 300.0,
            "mult": 1.0,
            "dollars": 3,
            "boss": False,
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        },
        "blinds": {
            slot: {
                "key": f"bl_{slot.lower()}",
                "state": "Select",
                "chips": 300.0,
                "tag": None,
                "orbital_hand": None,
            }
            for slot in ("Small", "Big", "Boss")
        },
        "hands": {
            name: {
                "level": 1,
                "chips": 10.0,
                "mult": 10.0,
                "played": 0,
                "played_this_round": 0,
                "visible": True,
            }
            for name in POKER_HAND_NAMES
        },
        "vouchers": [],
        "tags": [],
        "consumable_usage": {},
        "hand": [_make_pv_card(1, "c_base", rank="Ace", suit="Hearts")],
        "play": [],
        "jokers": list(jokers or []),
        "consumables": [],
        "shop": {"jokers": [], "vouchers": [], "boosters": []},
        "pack": None,
        "deck": [],
        "deck_size": 52,
        "discard_size": 0,
        "last_score": None,
        "last_play": None,
    }


class TestBaseballCardParity(unittest.TestCase):
    def test_uncommon_table_matches_vendor_generated_rs(self) -> None:
        gen_path = (
            _REPO_ROOT
            / "vendor"
            / "jackdaw-balatro"
            / "crates"
            / "jackdaw-data"
            / "src"
            / "generated.rs"
        )
        text = gen_path.read_text(encoding="utf-8")
        blocks = re.findall(r"Center\s*\{(.*?)\n\s*\},", text, re.S)
        expected = set()
        for block in blocks:
            if "set: CenterSet::Joker" not in block:
                continue
            mk = re.search(r'key:\s*"([^"]+)"', block)
            mr = re.search(r"rarity:\s*Some\((\d+)\)", block)
            if mk and mr and int(mr.group(1)) == 2:
                expected.add(mk.group(1))
        self.assertEqual(len(expected), 64)
        self.assertEqual(set(_UNCOMMON_JOKER_KEYS), expected)
        self.assertNotIn("j_baseball", _UNCOMMON_JOKER_KEYS)

    def test_baseball_card_0_1_3_uncommons_exact_multipliers(self) -> None:
        hand = [_make_card("Ace", "Hearts")]
        uncommon_keys = ("j_bull", "j_hack", "j_mime")
        base_mult = evaluate_hand_subset(_make_snapshot(hand, []), [0])[4]
        for count, expected_factor in ((0, 1.0), (1, 1.5), (3, 1.5**3)):
            jokers = [_make_joker("j_baseball", extra=1.5)] + [
                _make_joker(k) for k in uncommon_keys[:count]
            ]
            _score, _ht, _cnt, _chips, mult = evaluate_hand_subset(
                _make_snapshot(hand, jokers), [0]
            )
            self.assertAlmostEqual(mult / base_mult, expected_factor, places=9)

    def test_baseball_card_triggers_on_debuffed_uncommon_not_when_self_debuffed(self) -> None:
        hand = [_make_card("Ace", "Hearts")]
        base_mult = evaluate_hand_subset(_make_snapshot(hand, []), [0])[4]

        # Debuffed Uncommon still triggers Baseball Card (+1.5x), without its own +10 mult.
        snap_debuffed_target = _make_snapshot(
            hand,
            [
                _make_joker("j_baseball", extra=1.5),
                _make_joker("j_bull", mult_val=10.0, debuffed=True),
            ],
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_debuffed_target, [0])[4],
            base_mult * 1.5,
            places=9,
        )

        # Debuffed Baseball Card does NOT trigger on active Uncommon.
        snap_debuffed_self = _make_snapshot(
            hand,
            [
                _make_joker("j_baseball", extra=1.5, debuffed=True),
                _make_joker("j_bull", mult_val=10.0),
            ],
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_debuffed_self, [0])[4],
            base_mult + 10.0,
            places=9,
        )

        # Expired perishable Baseball Card does NOT trigger.
        snap_expired_self = _make_snapshot(
            hand,
            [
                _make_joker("j_baseball", extra=1.5, perishable=True, perish_tally=0.0),
                _make_joker("j_bull"),
            ],
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap_expired_self, [0])[4],
            base_mult,
            places=9,
        )

    def test_baseball_card_respects_left_to_right_other_joker_order(self) -> None:
        hand = [_make_card("Ace", "Hearts")]
        base_mult = evaluate_hand_subset(_make_snapshot(hand, []), [0])[4]
        snap = _make_snapshot(
            hand,
            [
                _make_joker("j_baseball", extra=1.5),
                _make_joker("j_bull", mult_val=10.0),
                _make_joker("j_joker", mult_val=20.0),
            ],
        )
        self.assertAlmostEqual(
            evaluate_hand_subset(snap, [0])[4],
            (base_mult + 10.0) * 1.5 + 20.0,
            places=9,
        )

    def test_player_view_adapter_baseball_end_to_end_no_double_count(self) -> None:
        adapter = PlayerViewAdapter(strict=True)
        uncommon_keys = ("j_bull", "j_hack", "j_mime")

        # Direct _joker_functional_stats neutrality check (scalar, mapping, spurious x_mult).
        for overrides in (
            {"extra": 1.5},
            {"extra": {"x_mult": 1.5}},
            {"x_mult": 1.5, "extra": 1.5},
        ):
            card = _make_pv_card(10, "j_baseball", ability_overrides=overrides)
            _c, _m, xm, _sc, _cnt = _joker_functional_stats(card)
            self.assertAlmostEqual(xm, 1.0, places=9)

        # Polychrome edition still multiplies x_mult_val by 1.5 only once here.
        poly_card = _make_pv_card(
            11,
            "j_baseball",
            edition="polychrome",
            ability_overrides={"extra": 1.5},
        )
        self.assertAlmostEqual(_joker_functional_stats(poly_card)[2], 1.5, places=9)

        base_snap = adapter.translate_snapshot(_make_player_view(jokers=[]))
        base_mult = evaluate_hand_subset(base_snap, [0])[4]
        for count, expected_factor in ((0, 1.0), (1, 1.5), (3, 1.5**3)):
            jokers = [
                _make_pv_card(
                    10, "j_baseball", ability_overrides={"extra": 1.5}
                )
            ] + [
                _make_pv_card(20 + i, k) for i, k in enumerate(uncommon_keys[:count])
            ]
            snap = adapter.translate_snapshot(_make_player_view(jokers=jokers))
            self.assertAlmostEqual(snap["jokers"][0]["x_mult_val"], 1.0, places=9)
            mult = evaluate_hand_subset(snap, [0])[4]
            self.assertAlmostEqual(mult / base_mult, expected_factor, places=9)


class TestSmearedJokerFix(unittest.TestCase):
    def test_smeared_key_works_and_legacy_typo_does_not(self) -> None:
        red_hand = [
            _make_card("2", "Hearts"),
            _make_card("4", "Hearts"),
            _make_card("6", "Diamonds"),
            _make_card("8", "Diamonds"),
            _make_card("10", "Hearts"),
        ]
        black_hand = [
            _make_card("2", "Spades"),
            _make_card("4", "Spades"),
            _make_card("6", "Clubs"),
            _make_card("8", "Clubs"),
            _make_card("10", "Spades"),
        ]
        idx = [0, 1, 2, 3, 4]

        for hand in (red_hand, black_hand):
            self.assertEqual(
                evaluate_hand_subset(
                    _make_snapshot(hand, [_make_joker("j_smeared")]), idx
                )[1],
                "Flush",
            )
            self.assertNotEqual(
                evaluate_hand_subset(
                    _make_snapshot(hand, [_make_joker("j_smeared", debuffed=True)]),
                    idx,
                )[1],
                "Flush",
            )
            self.assertNotEqual(
                evaluate_hand_subset(
                    _make_snapshot(hand, [_make_joker("j_smeared_joker")]), idx
                )[1],
                "Flush",
            )


class TestDeckNormalizationAndAdapterHint(unittest.TestCase):
    def test_deck_normalization_green_plasma_ghost(self) -> None:
        self.assertEqual(_normalize_deck_key("b_green"), "b_green")
        self.assertEqual(_normalize_deck_key("  B_GREEN "), "b_green")
        self.assertEqual(_normalize_deck_key("Green Deck"), "b_green")
        self.assertEqual(_normalize_deck_key("  green   deck "), "b_green")
        self.assertEqual(_normalize_deck_key("b_plasma"), "b_plasma")
        self.assertEqual(_normalize_deck_key("Plasma Deck"), "b_plasma")
        self.assertEqual(_normalize_deck_key("b_ghost"), "b_ghost")
        self.assertEqual(_normalize_deck_key("Ghost Deck"), "b_ghost")
        self.assertEqual(_normalize_deck_key("Green Deck 2"), "Green Deck 2")

        adapter = PlayerViewAdapter(strict=True)
        for raw_green in ("b_green", "Green Deck", "  GREEN  deck "):
            snap = adapter.translate_snapshot(_make_player_view(back=raw_green))
            self.assertEqual(snap["back"], "b_green")
            self.assertTrue(snap["no_interest"])
            self.assertEqual(snap["money_per_hand"], 2)
            self.assertEqual(snap["money_per_discard"], 1)
            self.assertEqual(snap["ante_scaling"], 1.0)
            self.assertEqual(snap["spectral_rate"], 0.0)

        for raw_plasma in ("b_plasma", "Plasma Deck", " plasma   DECK "):
            snap = adapter.translate_snapshot(_make_player_view(back=raw_plasma))
            self.assertEqual(snap["back"], "b_plasma")
            self.assertEqual(snap["ante_scaling"], 2.0)
            self.assertFalse(snap["no_interest"])

        for raw_ghost in ("b_ghost", "Ghost Deck", " ghost   DECK "):
            snap = adapter.translate_snapshot(_make_player_view(back=raw_ghost))
            self.assertEqual(snap["back"], "b_ghost")
            self.assertEqual(snap["spectral_rate"], 2.0)
            self.assertFalse(snap["no_interest"])

    def test_balatrobot_adapter_baseball_hint_removed(self) -> None:
        self.assertNotIn("j_baseball", _PUBLIC_JOKER_ARITHMETIC_HINTS)
        res = evaluate_joker_arithmetic({"key": "j_baseball", "x_mult_val": 1.0})
        self.assertAlmostEqual(res["x_mult"], 1.0, places=9)
        self.assertIsNone(res["channel_hint"])


class TestNativeCollectorAllocCleanupParity(unittest.TestCase):
    def test_pointer_collector_step_buffers_and_telemetry_bitwise_exact(self) -> None:
        import torch

        from balatro_fsd.training import native_collector as mod
        from balatro_fsd.training.obs_versions import (
            ENTITY_SLOTS,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
            global_token_dim_for_version,
            group_flat_dim_for_version,
        )
        from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS
        from balatro_fsd.training.token_model import (
            POINTER_ENTITY_SEQ_LEN,
            POINTER_NUM_ACTION_TYPES,
            POINTER_NUM_CARD_ENTITIES,
            PRIV_DIM,
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
        )

        n_envs = 6
        steps = 4
        obs_ver = "v8_physics"
        g_dim = global_token_dim_for_version(obs_ver)
        group_flat = group_flat_dim_for_version(obs_ver)
        entity_slots = int(ENTITY_SLOTS)
        total_slots = int(TOKEN_SEQ_LEN)

        rng = np.random.default_rng(12345)
        ent_masks_per_step = [
            rng.integers(
                0,
                np.uint64(1 << POINTER_ENTITY_SEQ_LEN),
                size=(n_envs, POINTER_NUM_ACTION_TYPES),
                dtype=np.uint64,
            )
            for _ in range(steps)
        ]
        actions_per_step = [
            rng.integers(0, POINTER_NUM_ACTION_TYPES, size=n_envs, dtype=np.int64)
            for _ in range(steps)
        ]
        # Include action 3 (play) and 4 (discard) on step 0 to exercise subset masks.
        actions_per_step[0][0] = 3
        actions_per_step[0][1] = 4
        # Include entity actions and a wrap-around target value for uint32 cast parity.
        slots_per_step = [
            rng.integers(0, POINTER_ENTITY_SEQ_LEN, size=n_envs, dtype=np.int64)
            for _ in range(steps)
        ]
        targets_per_step = [
            rng.integers(0, 0x1_0000, size=n_envs, dtype=np.int64)
            for _ in range(steps)
        ]
        targets_per_step[1][2] = (1 << 32) | 0x00A5

        captured_calls: list[dict[str, Any]] = []

        class _FakeEnv:
            def __init__(self) -> None:
                self._step = 0

            def write_combat_subsets_into(
                self, play_m: Any, play_f: Any, play_c: Any, disc_m: Any, disc_f: Any, disc_c: Any
            ) -> None:
                play_m.fill(0)
                play_m[:, 0] = 0b00101
                play_m[:, 1] = 0b01011
                play_f.fill(0.0)
                play_c.fill(2)
                disc_m.fill(0)
                disc_m[:, 0] = 0b00011
                disc_f.fill(0.0)
                disc_c.fill(1)

            def write_pointer_masks_into(
                self,
                at_buf: Any,
                ent_buf: Any,
                ca: Any,
                cmin: Any,
                cmax: Any,
                calw: Any,
                cfrc: Any,
            ) -> None:
                at_buf.fill((1 << POINTER_NUM_ACTION_TYPES) - 1)
                ent_buf[:] = ent_masks_per_step[0]
                ca.fill(0)
                cmin.fill(0)
                cmax.fill(0)
                calw.fill(0)
                cfrc.fill(0)

            def step_batch_pointer_full_zero_copy(
                self,
                actions_u8: np.ndarray,
                entity_slots_u8: np.ndarray,
                card_masks_u32: np.ndarray,
                card_targets_u32: np.ndarray,
                rewards: np.ndarray,
                dones: np.ndarray,
                global_buf: np.ndarray,
                group_buf: np.ndarray,
                cat_buf: np.ndarray,
                pad_buf: np.ndarray,
                priv_buf: np.ndarray,
                play_m: np.ndarray,
                play_f: np.ndarray,
                play_c: np.ndarray,
                disc_m: np.ndarray,
                disc_f: np.ndarray,
                disc_c: np.ndarray,
                at_buf: np.ndarray,
                ent_buf: np.ndarray,
                ca: np.ndarray,
                cmin: np.ndarray,
                cmax: np.ndarray,
                calw: np.ndarray,
                cfrc: np.ndarray,
                **_kwargs: Any,
            ) -> list[dict[str, Any]]:
                captured_calls.append(
                    {
                        "actions_id": id(actions_u8),
                        "slots_id": id(entity_slots_u8),
                        "masks_id": id(card_masks_u32),
                        "targets_id": id(card_targets_u32),
                        "actions_u8": actions_u8.copy(),
                        "entity_slots_u8": entity_slots_u8.copy(),
                        "card_masks_u32": card_masks_u32.copy(),
                        "card_targets_u32": card_targets_u32.copy(),
                        "actions_dtype": actions_u8.dtype,
                        "slots_dtype": entity_slots_u8.dtype,
                        "masks_dtype": card_masks_u32.dtype,
                        "targets_dtype": card_targets_u32.dtype,
                    }
                )
                rewards.fill(0.0)
                dones.fill(False)
                self._step += 1
                if self._step < steps:
                    ent_buf[:] = ent_masks_per_step[self._step]
                return []

            def token_truncation_totals(self) -> list[int]:
                return [0] * len(TOKEN_GROUPS)

        class _FakeState:
            def __init__(self) -> None:
                self.env = _FakeEnv()
                self.n_envs = n_envs
                self.obs_version = obs_ver
                self.enable_subset_scorer = True
                self.pointer_mode = True
                self.use_physics_skip = False
                self.physics_skip_dim = 0
                self.stop_on_win = False
                self.fdr_mix_ratio = 0.0
                self.episode_counters = np.zeros(n_envs, dtype=np.int64)
                self.env_prefix = "TEST_"
                self.hard_seeds = None
                self.obs = np.zeros((n_envs, 1), dtype=np.float32)
                self.masks = np.ones((n_envs, 1), dtype=np.uint8)
                self.rewards = np.zeros(n_envs, dtype=np.float32)
                self.dones = np.zeros(n_envs, dtype=bool)
                self.global_buf = np.zeros((n_envs, g_dim), dtype=np.float32)
                self.group_buf = np.zeros((n_envs, group_flat), dtype=np.float32)
                self.cat_buf = np.zeros((n_envs, entity_slots, NUM_CAT_FIELDS), dtype=np.int32)
                self.pad_buf = np.zeros((n_envs, total_slots), dtype=bool)
                self.priv_buf = np.zeros((n_envs, PRIV_DIM), dtype=np.float32)
                self.play_masks = np.zeros((n_envs, SUBSET_MAX), dtype=np.uint32)
                self.play_feats = np.zeros((n_envs, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
                self.play_counts = np.zeros(n_envs, dtype=np.int32)
                self.disc_masks = np.zeros((n_envs, SUBSET_MAX), dtype=np.uint32)
                self.disc_feats = np.zeros((n_envs, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
                self.disc_counts = np.zeros(n_envs, dtype=np.int32)
                self.action_type_mask_buf = np.zeros(n_envs, dtype=np.uint32)
                self.entity_mask_buf = np.zeros((n_envs, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
                self.card_active_buf = np.zeros(
                    (n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
                )
                self.card_min_buf = np.zeros(
                    (n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
                )
                self.card_max_buf = np.zeros(
                    (n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint8
                )
                self.card_allowed_buf = np.zeros(
                    (n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32
                )
                self.card_forced_buf = np.zeros(
                    (n_envs, POINTER_NUM_CARD_ENTITIES), dtype=np.uint32
                )

        class _FakeModel:
            policy_head_mode = "pointer_v1"
            use_physics_skip = False
            physics_skip_dim = 0

            def __call__(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
                return {
                    "features": torch.zeros((n_envs, 8), dtype=torch.float32),
                    "hand_out": torch.zeros((n_envs, 8, 8), dtype=torch.float32),
                    "hand_pad_mask": torch.zeros((n_envs, 8), dtype=torch.bool),
                    "value": torch.zeros(n_envs, dtype=torch.float32),
                }

        step_cursor = {"i": 0}

        def _fake_sample_pointer(*_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
            i = step_cursor["i"]
            acts = torch.from_numpy(actions_per_step[i].copy())
            slots = torch.from_numpy(slots_per_step[i].copy())
            targs = torch.from_numpy(targets_per_step[i].copy())
            return {
                "action_types": acts,
                "action_types_cpu": acts,
                "entity_slots": slots,
                "card_targets": targs,
                "type_logp": torch.zeros(n_envs, dtype=torch.float32),
                "entity_logp": torch.zeros(n_envs, dtype=torch.float32),
                "card_logp": torch.zeros(n_envs, dtype=torch.float32),
            }

        def _fake_subset_select(*_args: Any, **_kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
            step_cursor["i"] += 1
            return (
                torch.zeros(n_envs, dtype=torch.int64),
                torch.zeros(n_envs, dtype=torch.float32),
            )

        with (
            mock.patch.object(mod, "sample_pointer_policy", side_effect=_fake_sample_pointer),
            mock.patch.object(
                mod, "_score_and_select_active_subsets", side_effect=_fake_subset_select
            ),
            mock.patch.object(mod, "model_uses_privileged_inputs", return_value=False),
        ):
            buf, _adv, _ret, info = mod.collect_rollout_native(
                model=_FakeModel(),
                teacher_policy=None,
                device=torch.device("cpu"),
                teacher_device=torch.device("cpu"),
                n_envs=n_envs,
                n_threads=1,
                rollout_steps=n_envs * steps,
                cycle_prefix="TEST_",
                stake=1,
                max_steps=100,
                reward_mode="v2",
                reward_cfg={},
                action_mode="argmax",
                generator=torch.Generator().manual_seed(0),
                value_std=1.0,
                gamma=0.99,
                gae_lambda=0.95,
                state=_FakeState(),
                enable_subset_scorer=True,
                pointer_mode=True,
                obs_version=obs_ver,
            )

        self.assertEqual(len(captured_calls), steps)
        # Pre-allocated step buffers are reused across every rollout step.
        self.assertEqual(len({c["actions_id"] for c in captured_calls}), 1)
        self.assertEqual(len({c["slots_id"] for c in captured_calls}), 1)
        self.assertEqual(len({c["masks_id"] for c in captured_calls}), 1)
        self.assertEqual(len({c["targets_id"] for c in captured_calls}), 1)

        ent_shifts = np.arange(POINTER_ENTITY_SEQ_LEN, dtype=np.uint64)
        expected_entity_decisions = 0
        expected_entity_set = np.array([5, 6, 7, 8, 11, 13, 14, 15], dtype=np.int64)
        for s in range(steps):
            c = captured_calls[s]
            acts = actions_per_step[s]
            slots = slots_per_step[s]
            targs = targets_per_step[s]
            self.assertEqual(c["actions_dtype"], np.uint8)
            self.assertEqual(c["slots_dtype"], np.uint8)
            self.assertEqual(c["masks_dtype"], np.uint32)
            self.assertEqual(c["targets_dtype"], np.uint32)
            np.testing.assert_array_equal(c["actions_u8"], acts.astype(np.uint8))
            np.testing.assert_array_equal(c["entity_slots_u8"], slots.astype(np.uint8))
            np.testing.assert_array_equal(
                c["card_targets_u32"], np.ascontiguousarray(targs.astype(np.uint32))
            )
            expected_masks = np.zeros(n_envs, dtype=np.uint32)
            expected_masks[acts == 3] = 0b00101
            expected_masks[acts == 4] = 0b00011
            np.testing.assert_array_equal(c["card_masks_u32"], expected_masks)

            expected_ent_bool = (
                (ent_masks_per_step[s][:, :, None] >> ent_shifts[None, None, :])
                & np.uint64(1)
            ).astype(bool)
            idx = np.arange(n_envs, dtype=np.int64) * steps + s
            np.testing.assert_array_equal(buf.entity_mask[idx], expected_ent_bool)
            expected_entity_decisions += int(np.isin(acts, expected_entity_set).sum())

        self.assertEqual(
            info["pointer_rollout"]["entity_decisions"], expected_entity_decisions
        )


if __name__ == "__main__":
    unittest.main()
