"""v39b Wave 3 Rust FFI zero-trust and H3 physics_summary tests."""

from __future__ import annotations

import copy
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from balatro_fsd.strategy.combat_physics import (
    build_physics_summary_py,
    estimate_boss_impact_py,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_H3_START,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
    PHYSICS_SUMMARY_FIELDS,
)

try:
    from balatro_fsd import _native
except Exception:  # pragma: no cover
    _native = None

HAS_NATIVE = _native is not None and hasattr(_native, "physics_summary_json")
HAS_NUMPY = np is not None
HAS_TORCH = torch is not None
REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _f32_bits(v: float) -> bytes:
    return struct.pack("<f", float(v))


def _joker(
    key: str,
    *,
    index: int = 0,
    rental: bool = False,
    perishable: bool = False,
    perish_tally: float = 0.0,
) -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": index + 1,
        "key": key,
        "name": key,
        "edition": None,
        "sell_cost": 2,
        "eternal": False,
        "perishable": perishable,
        "rental": rental,
        "debuffed": False,
        "chips_val": 0.0,
        "mult_val": 0.0,
        "x_mult_val": 1.0,
        "is_scaling": False,
        "scaling_counter": 0.0,
        "perish_tally": perish_tally,
    }


def _consumable(index: int = 0) -> dict[str, Any]:
    return {
        "index": index,
        "sort_id": 50 + index,
        "key": "c_strength",
        "name": "Strength",
        "set": "Tarot",
        "sell_cost": 1,
    }


@unittest.skipUnless(HAS_NATIVE, "native extension unavailable")
class TestJsonApiStrictValidation(unittest.TestCase):
    def _snap_mask(self) -> tuple[str, str]:
        fx = _fixture("selecting_hand")
        return json.dumps(fx["snapshot"]), json.dumps(fx["mask"])

    def test_num_macro_actions_explicit_range(self) -> None:
        snap, mask = self._snap_mask()
        for bad in (-1, 0, 37):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _native.encode_hybrid_obs_and_mask_json(snap, mask, None, bad)
        for good in (1, 36):
            obs, amask = _native.encode_hybrid_obs_and_mask_json(snap, mask, None, good)
            self.assertEqual(len(amask), good)
            self.assertTrue(obs)

    def test_combat_hint_strict_types_finite_and_string_length(self) -> None:
        snap, mask = self._snap_mask()
        bad_hints: list[str] = [
            "[]",
            "12",
            '"text"',
            "{not-json",
            '{"expected_score": "x"}',
            '{"expected_score": null}',
            '{"clears_blind": 1}',
            '{"hand_type": 7}',
            json.dumps({"hand_type": "x" * 65}),
            '{"best_mult": 1e400}',
        ]
        for hint in bad_hints:
            with self.subTest(hint=hint[:40]), self.assertRaises(ValueError):
                _native.encode_hybrid_obs_and_mask_json(snap, mask, hint, 36)
        # missing/null root and max-length string remain compatible
        self.assertTrue(
            _native.encode_hybrid_obs_and_mask_json(snap, mask, "null", 36)[0]
        )
        self.assertTrue(
            _native.encode_hybrid_obs_and_mask_json(
                snap, mask, json.dumps({"hand_type": "x" * 64}), 36
            )[0]
        )

    def test_hint_json_fuzz_rejects_malformed_payloads(self) -> None:
        snap, _mask = self._snap_mask()
        cases: list[tuple[str, tuple[Any, ...]]] = [
            (
                "expected_score",
                (None, True, "x", [], {}),
            ),
            ("clears_blind", (None, "x", [], {}, 1, 1.5)),
            ("hand_type", (None, True, [], {}, 1, 1.5)),
            ("best_discard_ev", (None, True, "x", [], {})),
            ("discard_upgrade_prob", (None, True, "x", [], {})),
            ("best_chips", (None, True, "x", [], {})),
            ("best_mult", (None, True, "x", [], {})),
        ]
        for key, bad_values in cases:
            for value in bad_values:
                with self.subTest(key=key, value=value), self.assertRaises(
                    ValueError
                ):
                    _native.encode_entity_tokens_json(
                        snap,
                        json.dumps({key: value}),
                        None,
                        "v9_all_deck",
                        None,
                    )
        for key in (
            "joker_drop_delta_score",
            "joker_drop_delta_chips",
            "joker_drop_delta_mult",
            "shop_delta_score",
            "shop_delta_chips",
            "shop_delta_mult",
            "pack_delta_score",
            "pack_delta_chips",
            "pack_delta_mult",
        ):
            for value in (None, True, "x", {}, 1.0):
                with self.subTest(key=key, value=value), self.assertRaises(
                    ValueError
                ):
                    _native.encode_entity_tokens_json(
                        snap,
                        None,
                        None,
                        "v9_all_deck",
                        json.dumps({key: value}),
                    )

    def test_physics_and_boss_hint_strict_arrays_short_zero_pad(self) -> None:
        snap, _mask = self._snap_mask()
        short = {"shop_delta_score": [0.5]}
        full = {
            "shop_delta_score": [0.5] + [0.0] * 7,
        }
        a = _native.encode_entity_tokens_json(
            snap, None, None, "v9_all_deck", json.dumps(short)
        )
        b = _native.encode_entity_tokens_json(
            snap, None, None, "v9_all_deck", json.dumps(full)
        )
        self.assertEqual(a, b)
        for bad_physics in (
            "[]",
            '{"shop_delta_score": "bad"}',
            '{"shop_delta_score": [null]}',
            json.dumps({"shop_delta_score": [0.0] * 9}),
            json.dumps({"joker_drop_delta_score": [float("nan")] + [0.0] * 9}),
            '{"pack_delta_mult": [true]}',
        ):
            with self.subTest(bad=bad_physics[:40]), self.assertRaises(ValueError):
                _native.encode_entity_tokens_json(
                    snap, None, None, "v9_all_deck", bad_physics
                )
        for bad_boss in (
            "[]",
            '{"boss_score_ratio": "x"}',
            '{"boss_expected_hands_ratio": null}',
        ):
            with self.subTest(bad_boss=bad_boss), self.assertRaises(ValueError):
                _native.encode_entity_tokens_json(
                    snap, None, bad_boss, "v9_all_deck", None
                )


@unittest.skipUnless(HAS_NATIVE and HAS_NUMPY, "native+numpy required")
class TestActionDomainAndFfiSafety(unittest.TestCase):
    def _arena(self):
        return _native.NativeEvalArena(
            n_games=1,
            seed_prefix="V39B_FFI_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=200,
            num_macro_actions=36,
            stop_on_win=True,
            optimize_order=False,
            obs_version="v9_all_deck",
            deck="b_red",
            back=None,
        )

    def test_macro_action_domain_negative_out_of_range_and_followup_sentinel(self) -> None:
        arena = self._arena()
        for bad in (-1, 36, 255):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                arena.step_batch([bad], 0.0)
        arena = self._arena()
        k = int(arena.active_count)
        actions = np.asarray([-1], dtype=np.int64)
        with self.assertRaises(ValueError):
            arena.step_batch_i64(actions, 0.0)
        actions[0] = 36
        with self.assertRaises(ValueError):
            arena.step_batch_with_cards_i64(
                actions, np.zeros(k, dtype=np.uint32), 0.0
            )
        for bad_follow in (-2, 36):
            arena = self._arena()
            with self.subTest(followup=bad_follow), self.assertRaises(ValueError):
                arena.step_batch_with_cards_followups_i64(
                    np.asarray([0], dtype=np.int64),
                    np.asarray([0], dtype=np.uint32),
                    np.asarray([bad_follow], dtype=np.int64),
                    0.0,
                )
        # -1 sentinel remains accepted.
        arena = self._arena()
        arena.step_batch_with_cards_followups_i64(
            np.asarray([0], dtype=np.int64),
            np.asarray([0], dtype=np.uint32),
            np.asarray([-1], dtype=np.int64),
            0.0,
        )

    def test_hybrid_vec_env_action_domain_rejects_negative_and_out_of_range(self) -> None:
        env = _native.NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=1,
            seed_prefix="V39B_VEC_",
            max_steps=50,
            reward_mode="v2",
            num_macro_actions=36,
            obs_version="v9_all_deck",
        )
        for bad in (-1, 36):
            with self.subTest(action=bad), self.assertRaises(ValueError):
                env.step_batch([bad])
        n = 1
        obs = np.zeros((n, _native.hybrid_obs_dim()), dtype=np.float32)
        masks = np.zeros((n, 36), dtype=np.uint8)
        for bad in (-1, 36):
            with self.assertRaises(ValueError):
                env.step_batch_into([bad], obs, masks)
        with self.assertRaises(ValueError):
            env.step_batch_with_cards_i64(
                np.asarray([36], dtype=np.int64),
                np.zeros(n, dtype=np.uint32),
                obs,
                masks,
            )

    def _rollout(self):
        arena = self._arena()
        rollout = arena.start_closed_loop_rollout(
            "blind",
            [0],
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            np.asarray([1], dtype=np.uint8),
            1,
            1,
            4,
            16,
            1000.0,
        )
        return rollout

    def _obs_bufs(self, n: int):
        return {
            "status": np.zeros(n, dtype=np.uint8),
            "global_feats": np.zeros((n, 211), dtype=np.float32),
            "group_feats": np.zeros((n, 825), dtype=np.float32),
            "cat_ids": np.zeros((n, 48, 7), dtype=np.int64),
            "pad_mask": np.zeros((n, 49), dtype=np.uint8),
            "physics_summary": np.zeros((n, 64), dtype=np.float32),
            "action_type_mask": np.zeros(n, dtype=np.uint32),
            "entity_mask": np.zeros((n, 17), dtype=np.uint64),
            "card_active": np.zeros((n, 9), dtype=np.uint8),
            "card_min": np.zeros((n, 9), dtype=np.uint8),
            "card_max": np.zeros((n, 9), dtype=np.uint8),
            "card_allowed": np.zeros((n, 9), dtype=np.uint32),
            "card_forced": np.zeros((n, 9), dtype=np.uint32),
            "play_masks": np.zeros((n, 256), dtype=np.uint16),
            "play_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "play_counts": np.zeros(n, dtype=np.int32),
            "disc_masks": np.zeros((n, 256), dtype=np.uint16),
            "disc_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "disc_counts": np.zeros(n, dtype=np.int32),
        }

    @staticmethod
    def _write_args(b: dict[str, Any]) -> tuple[Any, ...]:
        return (
            b["status"],
            b["global_feats"],
            b["group_feats"],
            b["cat_ids"],
            b["pad_mask"],
            b["physics_summary"],
            b["action_type_mask"],
            b["entity_mask"],
            b["card_active"],
            b["card_min"],
            b["card_max"],
            b["card_allowed"],
            b["card_forced"],
            b["play_masks"],
            b["play_feats"],
            b["play_counts"],
            b["disc_masks"],
            b["disc_feats"],
            b["disc_counts"],
        )

    def test_write_obs_overlap_and_noncontiguous_rejected_before_slice(self) -> None:
        rollout = self._rollout()
        n = int(rollout.world_count)
        self.assertGreaterEqual(n, 1)
        bufs = self._obs_bufs(n)
        self.assertGreaterEqual(
            int(rollout.write_obs(*self._write_args(bufs))), n
        )
        # Overlap global_feats (n*211) and group_feats (n*825) on same f32 storage.
        base = np.zeros(n * 825, dtype=np.float32)
        bufs["global_feats"] = base[: n * 211].reshape(n, 211)
        bufs["group_feats"] = base[: n * 825].reshape(n, 825)
        with self.assertRaisesRegex(ValueError, "overlap"):
            rollout.write_obs(*self._write_args(bufs))
        # Non-contiguous output buffer is rejected before any &mut slice creation.
        bufs = self._obs_bufs(n)
        bufs["global_feats"] = np.zeros((n, 422), dtype=np.float32)[:, ::2]
        with self.assertRaises(ValueError):
            rollout.write_obs(*self._write_args(bufs))
        # Undersized buffer rejected.
        bufs = self._obs_bufs(n)
        bufs["status"] = np.zeros(max(0, n - 1), dtype=np.uint8)
        with self.assertRaises(ValueError):
            rollout.write_obs(*self._write_args(bufs))

    def test_closed_loop_pool_bounds_pwin_and_budget_stride(self) -> None:
        for args in (
            (0, "v9_all_deck", 1, 1999),
            (8193, "v9_all_deck", 1, 1999),
            (2, "v9_all_deck", 0, 1999),
            (2, "v9_all_deck", 129, 1999),
            (2, "bad_version", 1, 1999),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                _native.NativeClosedLoopPool(*args)

        arena = self._arena()
        task = arena.create_closed_loop_task(
            0,
            "blind",
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint8),
            np.asarray([0], dtype=np.uint32),
            np.asarray([0], dtype=np.uint32),
            1,
            1,
            4,
            32,
            60000.0,
            0,
            0,
            0,
        )
        pool = _native.NativeClosedLoopPool(2, "v9_all_deck", 1, 1999)
        pool.enqueue_task(task)
        n = 2
        obs = {
            "slot_state": np.zeros(n, dtype=np.uint8),
            "slot_gen": np.zeros(n, dtype=np.uint32),
            "global": np.zeros((n, 211), dtype=np.float32),
            "group": np.zeros((n, 825), dtype=np.float32),
            "cat": np.zeros((n, 48, 7), dtype=np.int64),
            "pad": np.zeros((n, 49), dtype=np.uint8),
            "physics": np.zeros((n, 64), dtype=np.float32),
            "at_mask": np.zeros((n, 17), dtype=np.uint8),
            "entity_mask": np.zeros((n, 17, 49), dtype=np.uint8),
            "card_active": np.zeros((n, 9), dtype=np.int64),
            "card_min": np.zeros((n, 9), dtype=np.int64),
            "card_max": np.zeros((n, 9), dtype=np.int64),
            "card_allowed": np.zeros((n, 9), dtype=np.int64),
            "card_forced": np.zeros((n, 9), dtype=np.int64),
            "play_masks": np.zeros((n, 256), dtype=np.int64),
            "play_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "play_counts": np.zeros(n, dtype=np.int64),
            "disc_masks": np.zeros((n, 256), dtype=np.int64),
            "disc_feats": np.zeros((n, 256, 10), dtype=np.float32),
            "disc_counts": np.zeros(n, dtype=np.int64),
        }
        report = pool.initial_fill(
            obs["slot_state"],
            obs["slot_gen"],
            obs["global"],
            obs["group"],
            obs["cat"],
            obs["pad"],
            obs["physics"],
            obs["at_mask"],
            obs["entity_mask"],
            obs["card_active"],
            obs["card_min"],
            obs["card_max"],
            obs["card_allowed"],
            obs["card_forced"],
            obs["play_masks"],
            obs["play_feats"],
            obs["play_counts"],
            obs["disc_masks"],
            obs["disc_feats"],
            obs["disc_counts"],
        )
        self.assertGreaterEqual(int(report.initialized), 1)
        action_types = np.zeros(n, dtype=np.uint8)
        entity_slots = np.zeros(n, dtype=np.uint8)
        card_masks = np.zeros(n, dtype=np.uint32)
        target_masks = np.zeros(n, dtype=np.uint32)
        action_gen = obs["slot_gen"].copy()
        for bad in (
            np.asarray([np.nan, 0.0], dtype=np.float32),
            np.asarray([1.1, 0.0], dtype=np.float32),
            np.asarray([-0.01, 0.0], dtype=np.float32),
            np.asarray([np.inf, 0.0], dtype=np.float32),
        ):
            with self.subTest(p_win=bad.tolist()), self.assertRaises(ValueError):
                pool.step_and_refill(
                    obs["slot_state"],
                    obs["slot_gen"],
                    obs["global"],
                    obs["group"],
                    obs["cat"],
                    obs["pad"],
                    obs["physics"],
                    obs["at_mask"],
                    obs["entity_mask"],
                    obs["card_active"],
                    obs["card_min"],
                    obs["card_max"],
                    obs["card_allowed"],
                    obs["card_forced"],
                    obs["play_masks"],
                    obs["play_feats"],
                    obs["play_counts"],
                    obs["disc_masks"],
                    obs["disc_feats"],
                    obs["disc_counts"],
                    action_types,
                    entity_slots,
                    card_masks,
                    target_masks,
                    action_gen,
                    bad,
                )

        # budget_ms and stride/offset validation (before base prepare / FFI slices).
        for bad_budget in (float("nan"), -1.0, float("inf")):
            with self.subTest(budget=bad_budget), self.assertRaises(ValueError):
                arena.start_closed_loop_rollout(
                    "blind",
                    [0],
                    np.zeros(1, dtype=np.uint8),
                    np.zeros(1, dtype=np.uint8),
                    np.zeros(1, dtype=np.uint32),
                    np.zeros(1, dtype=np.uint32),
                    np.ones(1, dtype=np.uint8),
                    1,
                    1,
                    4,
                    16,
                    bad_budget,
                )
        for stride, offset in ((0, 0), (1, 1), (1, 2)):
            with self.subTest(stride=stride, offset=offset), self.assertRaises(ValueError):
                arena.start_closed_loop_rollout(
                    "blind",
                    [0],
                    np.zeros(1, dtype=np.uint8),
                    np.zeros(1, dtype=np.uint8),
                    np.zeros(1, dtype=np.uint32),
                    np.zeros(1, dtype=np.uint32),
                    np.ones(1, dtype=np.uint8),
                    1,
                    1,
                    4,
                    16,
                    100.0,
                    stride,
                    offset,
                )
        with self.assertRaises(ValueError):
            arena.create_closed_loop_task(
                0,
                "blind",
                np.asarray([0], dtype=np.uint8),
                np.asarray([0], dtype=np.uint8),
                np.asarray([0], dtype=np.uint32),
                np.asarray([0], dtype=np.uint32),
                1,
                1,
                4,
                32,
                float("nan"),
                0,
                0,
                0,
            )


class TestH3PhysicsSummaryParity(unittest.TestCase):
    @unittest.skipUnless(HAS_NATIVE, "native extension unavailable")
    def test_h3_fields_rust_python_f32_bit_exact_and_defaults(self) -> None:
        snap = copy.deepcopy(_fixture("selecting_hand")["snapshot"])
        snap.update(
            {
                "interest_amount": 2,
                "rental_rate": 4,
                "interest_cap": 25,
                "dollars": 37,
                "no_interest": False,
                "free_rerolls": 2,
                "reroll_cost": 7,
                "shop_free": True,
                "pack_choices_left": 3,
                "hand_size": 10,
                "consumable_limit": 4,
                "consumables": [_consumable(0), _consumable(1)],
                "joker_limit": 5,
                "jokers": [
                    _joker("j_rental_a", index=0, rental=True),
                    _joker(
                        "j_perish_a",
                        index=1,
                        perishable=True,
                        perish_tally=1.0,
                    ),
                    _joker(
                        "j_perish_b",
                        index=2,
                        perishable=True,
                        perish_tally=3.5,
                    ),
                ],
            }
        )
        native = list(_native.physics_summary_json(json.dumps(snap), None))
        _, boss_detail = estimate_boss_impact_py(snap)
        py = build_physics_summary_py(snap, None, None, boss_detail, None)
        self.assertEqual(len(native), PHYSICS_SUMMARY_DIM)
        self.assertTrue(any(v != 0.0 for v in native[PHYSICS_SUMMARY_H3_START:]))
        for idx in range(PHYSICS_SUMMARY_DIM):
            self.assertEqual(
                _f32_bits(native[idx]),
                _f32_bits(py[idx]),
                f"H3 parity slot {idx}: rust={native[idx]} py={py[idx]}",
            )

        # Missing optional snapshot fields use synchronized defaults on both sides.
        legacy = copy.deepcopy(_fixture("selecting_hand")["snapshot"])
        for key in (
            "interest_amount",
            "rental_rate",
            "interest_cap",
            "reroll_cost",
            "hand_size",
            "consumable_limit",
            "joker_limit",
            "free_rerolls",
            "pack_choices_left",
            "shop_free",
            "no_interest",
            "dollars",
        ):
            legacy.pop(key, None)
        native_legacy = list(
            _native.physics_summary_json(json.dumps(legacy), None)
        )
        _, boss_legacy = estimate_boss_impact_py(legacy)
        py_legacy = build_physics_summary_py(
            legacy, None, None, boss_legacy, None
        )
        for idx in range(PHYSICS_SUMMARY_DIM):
            self.assertEqual(
                _f32_bits(native_legacy[idx]),
                _f32_bits(py_legacy[idx]),
                f"legacy default parity slot {idx}",
            )
        self.assertEqual(PHYSICS_SUMMARY_FIELDS[50], "rental_upkeep_10")
        self.assertEqual(PHYSICS_SUMMARY_FIELDS[63], "consumable_slots_free_4")


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestH3CheckpointModelCompatibility(unittest.TestCase):
    def _tiny_cfg(self, **overrides):
        from balatro_fsd.training.ppo_trainer import fresh_token_config

        cfg = fresh_token_config(
            num_layers=1,
            d_model=64,
            nhead=2,
            dim_feedforward=64,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=0.0,
            critic_mode="scalar",
            use_post_readout_queries=True,
            num_readout_queries=2,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            use_physics_skip=True,
            physics_skip_dim=64,
            physics_summary_version=PHYSICS_SUMMARY_VERSION_LEGACY,
            separate_physics_skip_heads=True,
            use_nonlinear_physics_skip=True,
            use_p_win_head=True,
            use_dual_privileged_critic=True,
        )
        cfg.update(overrides)
        return cfg

    def _model(self, **overrides):
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = self._tiny_cfg(**overrides)
        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            **model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
        )
        return model, cfg

    @staticmethod
    def _poison_h3_columns(model) -> None:
        with torch.no_grad():
            base = int(model.base_head_in_dim)
            skip = int(model.physics_skip_dim)
            h3s = PHYSICS_SUMMARY_H3_START
            for name, param in model.named_parameters():
                if param.ndim != 2:
                    continue
                if name in (
                    "pointer_type_skip_combat.weight",
                    "pointer_type_skip_shop.weight",
                    "value_skip_combat.weight",
                    "value_skip_shop.weight",
                    "value_priv_skip_combat.weight",
                    "value_priv_skip_shop.weight",
                    "value_skip_mlp_combat.fc1.weight",
                    "value_skip_mlp_shop.fc1.weight",
                    "pointer_type_skip_mlp_combat.fc1.weight",
                    "pointer_type_skip_mlp_shop.fc1.weight",
                    "value_priv_skip_mlp_combat.fc1.weight",
                    "value_priv_skip_mlp_shop.fc1.weight",
                ):
                    if param.shape[1] == skip:
                        param[:, h3s:] = 1.0
                elif name in (
                    "pointer_type_head_combat.weight",
                    "pointer_type_head_shop.weight",
                    "value_head_combat.weight",
                    "value_head_shop.weight",
                ):
                    if param.shape[1] == base + skip:
                        param[:, base + h3s :] = 1.0
                elif name in (
                    "value_head_priv_combat.weight",
                    "value_head_priv_shop.weight",
                ):
                    if param.shape[1] >= base + skip:
                        param[:, base + h3s : base + skip] = 1.0
                elif name == "p_win_calib_head.1.weight":
                    if param.shape[1] == base + skip:
                        param[:, base + h3s :] = 1.0

    @staticmethod
    def _assert_h3_columns_zero(model) -> None:
        base = int(model.base_head_in_dim)
        skip = int(model.physics_skip_dim)
        h3s = PHYSICS_SUMMARY_H3_START
        checked = 0
        for name, param in model.named_parameters():
            if param.ndim != 2:
                continue
            if name in (
                "pointer_type_skip_combat.weight",
                "pointer_type_skip_shop.weight",
                "value_skip_combat.weight",
                "value_skip_shop.weight",
                "value_priv_skip_combat.weight",
                "value_priv_skip_shop.weight",
                "value_skip_mlp_combat.fc1.weight",
                "value_skip_mlp_shop.fc1.weight",
                "pointer_type_skip_mlp_combat.fc1.weight",
                "pointer_type_skip_mlp_shop.fc1.weight",
                "value_priv_skip_mlp_combat.fc1.weight",
                "value_priv_skip_mlp_shop.fc1.weight",
            ) and param.shape[1] == skip:
                checked += 1
                assert float(param.detach()[:, h3s:].abs().max()) == 0.0, name
            elif name in (
                "pointer_type_head_combat.weight",
                "pointer_type_head_shop.weight",
                "value_head_combat.weight",
                "value_head_shop.weight",
            ) and param.shape[1] == base + skip:
                checked += 1
                assert float(param.detach()[:, base + h3s :].abs().max()) == 0.0, name
            elif name in (
                "value_head_priv_combat.weight",
                "value_head_priv_shop.weight",
            ) and param.shape[1] >= base + skip:
                checked += 1
                assert (
                    float(param.detach()[:, base + h3s : base + skip].abs().max()) == 0.0
                ), name
            elif name == "p_win_calib_head.1.weight" and param.shape[1] == base + skip:
                checked += 1
                assert float(param.detach()[:, base + h3s :].abs().max()) == 0.0, name
        assert checked > 0

    def _forward(self, model, ps: torch.Tensor):
        bsz = int(ps.shape[0])
        g = torch.zeros(bsz, int(model.global_token_dim), dtype=torch.float32)
        g[:, 1] = 1.0
        groups = [
            torch.zeros(
                bsz, int(model.group_max_slots[name]), int(model.group_dims[name])
            )
            for name in model.token_groups
        ]
        cats = torch.zeros(
            bsz,
            int(model.token_seq_len) - 1,
            len(model.cat_fields),
            dtype=torch.long,
        )
        pad = torch.zeros(bsz, int(model.token_seq_len), dtype=torch.bool)
        with torch.no_grad():
            return model(g, groups, cats, pad, physics_summary=ps)

    def test_runtime_v1_masks_h3_and_v2_uses_h3(self) -> None:
        model, cfg = self._model(
            physics_summary_version=PHYSICS_SUMMARY_VERSION_LEGACY
        )
        self._poison_h3_columns(model)
        model.eval()
        zero = torch.zeros(1, 64, dtype=torch.float32)
        h3 = torch.zeros(1, 64, dtype=torch.float32)
        h3[0, 50:64] = 2.5
        outs_zero = self._forward(model, zero)
        outs_h3 = self._forward(model, h3)
        for key in ("policy_logits", "value", "p_win_calib_logit"):
            self.assertTrue(torch.equal(outs_zero[key], outs_h3[key]), key)

        model_v2, _ = self._model(
            physics_summary_version=PHYSICS_SUMMARY_VERSION_H3
        )
        self._poison_h3_columns(model_v2)
        model_v2.eval()
        out2_zero = self._forward(model_v2, zero)
        out2_h3 = self._forward(model_v2, h3)
        self.assertFalse(torch.equal(out2_zero["value"], out2_h3["value"]))

    def test_v2_model_rejects_pre_v39b_native_capability(self) -> None:
        import types

        import balatro_fsd
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = self._tiny_cfg(physics_summary_version=PHYSICS_SUMMARY_VERSION_H3)
        for fake_native in (
            types.SimpleNamespace(),
            types.SimpleNamespace(physics_summary_version=lambda: 1),
        ):
            with mock.patch.object(balatro_fsd, "_native", fake_native):
                with self.assertRaises(RuntimeError):
                    BalatroEntityTokenTransformer(
                        **model_kwargs_from_config(
                            cfg, dropout=0.0, use_bf16_autocast=False
                        )
                    )
        if HAS_NATIVE:
            self.assertGreaterEqual(
                int(balatro_fsd._native.physics_summary_version()),
                PHYSICS_SUMMARY_VERSION_H3,
            )

    def test_save_load_metadata_and_warmstart_v1_v2_rules(self) -> None:
        from balatro_fsd.training.checkpoint import (
            CheckpointFormatError,
            load_token_checkpoint,
            save_token_checkpoint,
        )

        model, cfg = self._model()
        self._poison_h3_columns(model)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            v1_path = tmp / "v1.pt"
            save_token_checkpoint(v1_path, model, cfg, {}, {})
            payload = torch.load(v1_path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["physics_summary_version"], 1)
            self.assertEqual(payload["config"]["physics_summary_version"], 1)

            loaded_v1, cfg1, *_ = load_token_checkpoint(v1_path, device="cpu")
            self.assertEqual(loaded_v1.physics_summary_version, 1)
            self.assertEqual(cfg1["physics_summary_version"], 1)

            # v1 -> v2 requires explicit flag and zeroes H3 skip columns.
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    v1_path,
                    device="cpu",
                    physics_summary_version=PHYSICS_SUMMARY_VERSION_H3,
                )
            loaded_v2, cfg2, _s, _vm, _vs, online2 = load_token_checkpoint(
                v1_path,
                device="cpu",
                physics_summary_version=PHYSICS_SUMMARY_VERSION_H3,
                allow_physics_summary_v1_to_v2_warmstart=True,
            )
            self.assertEqual(loaded_v2.physics_summary_version, 2)
            self.assertEqual(cfg2["physics_summary_version"], 2)
            self.assertIn("physics_summary_warm_start", online2)
            self._assert_h3_columns_zero(loaded_v2)

            # v2 checkpoint persisted and v2->v1 rejected.
            v2_path = tmp / "v2.pt"
            save_token_checkpoint(
                v2_path,
                loaded_v2,
                cfg2,
                {},
                {"physics_summary_warm_start": online2["physics_summary_warm_start"]},
            )
            payload2 = torch.load(v2_path, map_location="cpu", weights_only=False)
            self.assertEqual(payload2["physics_summary_version"], 2)
            self.assertEqual(payload2["config"]["physics_summary_version"], 2)
            loaded_roundtrip, cfg_rt, *_ = load_token_checkpoint(
                v2_path, device="cpu"
            )
            self.assertEqual(loaded_roundtrip.physics_summary_version, 2)
            self.assertEqual(cfg_rt["physics_summary_version"], 2)
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    v2_path,
                    device="cpu",
                    physics_summary_version=PHYSICS_SUMMARY_VERSION_LEGACY,
                )

            # Legacy checkpoint missing version metadata => version 1 runtime mask.
            legacy_path = tmp / "legacy_missing.pt"
            legacy_payload = copy.deepcopy(payload)
            legacy_payload.pop("physics_summary_version", None)
            legacy_payload["config"].pop("physics_summary_version", None)
            torch.save(legacy_payload, legacy_path)
            legacy_model, legacy_cfg, *_ = load_token_checkpoint(
                legacy_path, device="cpu"
            )
            self.assertEqual(legacy_model.physics_summary_version, 1)
            self.assertEqual(legacy_cfg["physics_summary_version"], 1)

            # Config/top-level mismatch and invalid values fail fast.
            mismatch_path = tmp / "mismatch.pt"
            mismatch = copy.deepcopy(payload2)
            mismatch["physics_summary_version"] = 1
            torch.save(mismatch, mismatch_path)
            with self.assertRaises(CheckpointFormatError):
                load_token_checkpoint(mismatch_path, device="cpu")
            bad_path = tmp / "bad.pt"
            bad = copy.deepcopy(payload)
            bad["physics_summary_version"] = 3
            bad["config"]["physics_summary_version"] = 3
            torch.save(bad, bad_path)
            with self.assertRaises(CheckpointFormatError):
                load_token_checkpoint(bad_path, device="cpu")

    def test_fused_warmstart_zeroes_fused_heads_and_mlp(self) -> None:
        from balatro_fsd.training.checkpoint import (
            load_token_checkpoint,
            save_token_checkpoint,
        )

        model, cfg = self._model(
            separate_physics_skip_heads=False,
            use_dual_privileged_critic=False,
        )
        self._poison_h3_columns(model)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fused_v1.pt"
            save_token_checkpoint(path, model, cfg, {}, {})
            loaded, *_ = load_token_checkpoint(
                path,
                device="cpu",
                physics_summary_version=PHYSICS_SUMMARY_VERSION_H3,
                allow_physics_summary_v1_to_v2_warmstart=True,
            )
            self._assert_h3_columns_zero(loaded)


@unittest.skipUnless(HAS_NATIVE and HAS_NUMPY, "native+numpy required")
class TestH3FixturesAndCliDefaults(unittest.TestCase):
    def test_cli_flags_exist_and_default_legacy(self) -> None:
        import importlib.util
        import sys

        path = REPO / "scripts" / "train_token_ppo.py"
        spec = importlib.util.spec_from_file_location("_v39b_train_cli", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        args = mod.build_parser().parse_args([])
        self.assertEqual(args.physics_summary_version, 1)
        self.assertFalse(args.allow_physics_summary_v1_to_v2_warmstart)
        args2 = mod.build_parser().parse_args(
            [
                "--physics-summary-version",
                "2",
                "--allow-physics-summary-v1-to-v2-warmstart",
            ]
        )
        self.assertEqual(args2.physics_summary_version, 2)
        self.assertTrue(args2.allow_physics_summary_v1_to_v2_warmstart)


if __name__ == "__main__":
    unittest.main()
