"""Bit-exact parity tests for the Rust entity-token encoder and native token buffers."""

from __future__ import annotations

import importlib.util
import itertools
import json
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

from balatro_fsd._native import (  # noqa: E402
    NativeEvalArena,
    NativeHybridVecEnv,
    encode_entity_tokens_json,
    estimate_boss_impact_json,
)

from balatro_fsd.training.encoder import (  # noqa: E402
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
)
from balatro_fsd.training.token_encoder import (  # noqa: E402
    ENTITY_SLOTS,
    GLOBAL_TOKEN_DIM,
    GROUP_DIMS,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    encode_entity_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
TEACHER_DATA = REPO_ROOT / "data" / "teacher_token_native_det_part0.jsonl"
SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
GROUP_FLAT_DIM = sum(GROUP_MAX_SLOTS[n] * GROUP_DIMS[n] for n in TOKEN_GROUPS)
CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS


def _py_flat_groups(groups: dict[str, list[list[float]]]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(groups[name], dtype=np.float32).reshape(-1) for name in TOKEN_GROUPS]
    )


def _estimate_boss_impact(snap: dict) -> dict:
    return json.loads(estimate_boss_impact_json(json.dumps(snap)))


def _assert_payload_parity(
    case: unittest.TestCase,
    snap: dict,
    mask: dict | None,
    combat: dict | None = None,
    boss_impact: dict | None | object = ..., 
) -> None:
    if boss_impact is ...:
        boss_impact = _estimate_boss_impact(snap)
    obs_vec, _amask = encode_hybrid_obs_and_mask(snap, mask or {}, combat)
    payload = encode_entity_tokens(
        snap,
        global_feats=np.asarray(obs_vec, dtype=np.float32)[:GLOBAL_DIM],
        solver_feats=np.asarray(obs_vec, dtype=np.float32)[SOLVER_START : SOLVER_START + 4],
        combat=combat,
        boss_impact=boss_impact,
    )
    rs_global, rs_groups, rs_cats, rs_pad, rs_trunc = encode_entity_tokens_json(
        json.dumps(snap),
        json.dumps(combat) if combat is not None else None,
        json.dumps(boss_impact) if boss_impact is not None else None,
    )
    py_global = np.asarray(payload["global"], dtype=np.float32)
    rs_global_np = np.asarray(rs_global, dtype=np.float32)
    case.assertEqual(py_global.shape, (GLOBAL_TOKEN_DIM,))
    case.assertTrue(
        np.array_equal(py_global.view(np.uint32), rs_global_np.view(np.uint32)),
        msg=f"global bit mismatch: max_diff={np.max(np.abs(py_global - rs_global_np))}",
    )
    py_groups = _py_flat_groups(payload["groups"])
    rs_groups_np = np.asarray(rs_groups, dtype=np.float32)
    case.assertEqual(py_groups.shape, (GROUP_FLAT_DIM,))
    case.assertTrue(
        np.array_equal(py_groups.view(np.uint32), rs_groups_np.view(np.uint32)),
        msg=f"group bit mismatch: max_diff={np.max(np.abs(py_groups - rs_groups_np))}",
    )
    py_cats = np.asarray(payload["cat_ids"], dtype=np.int64).reshape(-1)
    rs_cats_np = np.asarray(rs_cats, dtype=np.int64)
    case.assertEqual(rs_cats_np.shape, (CAT_STRIDE,))
    case.assertTrue(np.array_equal(py_cats, rs_cats_np))
    py_pad = np.asarray(payload["pad_mask"], dtype=bool)
    rs_pad_np = np.asarray(rs_pad, dtype=bool)
    case.assertEqual(rs_pad_np.shape, (TOKEN_SEQ_LEN,))
    case.assertTrue(np.array_equal(py_pad, rs_pad_np))
    case.assertEqual(list(rs_trunc), [payload["truncation"]["counts"][n] for n in TOKEN_GROUPS])


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class RustTokenEncoderParityTest(unittest.TestCase):
    def test_all_fixtures_bit_exact(self) -> None:
        files = sorted(FIXTURES_DIR.glob("*.json"))
        self.assertGreater(len(files), 0)
        combats = (
            None,
            {"expected_score": 0.0, "clears_blind": False, "hand_type": "High Card"},
            {"expected_score": 1250.5, "clears_blind": True, "hand_type": "Flush"},
            {
                "expected_score": 1250.5,
                "clears_blind": True,
                "hand_type": "Flush",
                "best_discard_ev": 1234.5,
                "discard_upgrade_prob": 0.42,
            },
        )
        for path in files:
            row = json.loads(path.read_text(encoding="utf-8"))
            for combat in combats:
                _assert_payload_parity(self, row["snapshot"], row.get("mask"), combat)

    def test_context_tokens_bit_exact_with_populated_fields(self) -> None:
        snap = json.loads(
            (FIXTURES_DIR / "selecting_hand.json").read_text(encoding="utf-8")
        )["snapshot"]
        snap = dict(snap)
        snap["phase"] = "selecting_hand"
        snap["blind"] = {
            "key": "bl_needle",
            "name": "The Needle",
            "slot": "Boss",
            "chips_required": 1000.0,
            "is_boss": True,
            "disabled": False,
        }
        snap["blind_on_deck"] = "Boss"
        snap["upcoming_boss_key"] = "bl_wall"
        snap["most_played_hand"] = "Flush"
        snap["round_played_hands"] = [i == 1 for i in range(12)]
        snap["poker_hands"] = [
            {"name": "Flush Five", "level": 1, "chips": 160.0, "mult": 16.0, "played": 0},
            {"name": "Flush House", "level": 1, "chips": 140.0, "mult": 14.0, "played": 0},
            {"name": "Five of a Kind", "level": 1, "chips": 120.0, "mult": 12.0, "played": 0},
            {"name": "Straight Flush", "level": 1, "chips": 100.0, "mult": 8.0, "played": 1},
            {"name": "Four of a Kind", "level": 2, "chips": 60.0, "mult": 7.0, "played": 2},
            {"name": "Full House", "level": 1, "chips": 40.0, "mult": 4.0, "played": 0},
            {"name": "Flush", "level": 3, "chips": 55.0, "mult": 8.0, "played": 5},
            {"name": "Straight", "level": 1, "chips": 30.0, "mult": 4.0, "played": 0},
            {"name": "Three of a Kind", "level": 1, "chips": 30.0, "mult": 3.0, "played": 0},
            {"name": "Two Pair", "level": 1, "chips": 20.0, "mult": 2.0, "played": 0},
            {"name": "Pair", "level": 1, "chips": 10.0, "mult": 2.0, "played": 0},
            {"name": "High Card", "level": 2, "chips": 10.0, "mult": 2.0, "played": 9},
        ]
        snap["deck_summary"] = {
            "suit_counts": [13, 13, 13, 13],
            "face_cards": 12,
            "aces": 4,
            "enhanced_cards": 2,
            "steel_cards": 1,
            "glass_cards": 0,
            "gold_cards": 1,
            "edition_cards": 1,
            "seal_cards": 0,
            "full_deck_rank_counts": [4] * 13,
            "remaining_suit_counts": [6, 7, 6, 7],
            "remaining_rank_counts": [2] * 13,
        }
        snap["deck_total"] = 52
        snap["deck_remaining"] = 26
        snap["hand_size"] = 9
        snap["used_vouchers"] = ["v_telescope", "v_grabber"]
        snap["held_tags"] = ["tag_double", "tag_investment"]
        snap["blind_tags"] = ["tag_skip", None]
        _assert_payload_parity(self, snap, None, None)
        payload = encode_entity_tokens(snap)
        # v5 discard counterfactual columns (64..65): zero without combat, normalized with combat.
        deck64 = payload["groups"]["deck_summary"][0]
        self.assertEqual(deck64[64], 0.0)
        self.assertEqual(deck64[65], 0.0)
        combat_snap = dict(snap, blind_chips=500.0)
        v5_combat = {
            "expected_score": 120.0,
            "clears_blind": False,
            "hand_type": "Pair",
            "best_discard_ev": 1250.0,
            "discard_upgrade_prob": 0.375,
        }
        _assert_payload_parity(self, combat_snap, None, v5_combat)
        v5_deck = np.asarray(
            encode_entity_tokens(combat_snap, combat=v5_combat)["groups"]["deck_summary"][0],
            dtype=np.float32,
        )
        self.assertEqual(v5_deck[64], 2.0)
        self.assertAlmostEqual(float(v5_deck[65]), 0.375, places=6)
        v5_small = dict(v5_combat, best_discard_ev=125.0)
        _assert_payload_parity(self, combat_snap, None, v5_small)
        v5_small_deck = np.asarray(
            encode_entity_tokens(combat_snap, combat=v5_small)["groups"]["deck_summary"][0],
            dtype=np.float32,
        )
        self.assertAlmostEqual(float(v5_small_deck[64]), 0.25, places=6)
        # v6 boss-impact columns (66..67) are zero without a hint and bit-exact with one.
        self.assertEqual(v5_small_deck[66], 0.0)
        self.assertEqual(v5_small_deck[67], 0.0)
        _assert_payload_parity(self, combat_snap, None, v5_combat, boss_impact=None)
        v6_impact = _estimate_boss_impact(combat_snap)
        _assert_payload_parity(self, combat_snap, None, v5_combat, boss_impact=v6_impact)
        explicit = {"boss_score_ratio": 0.25, "boss_expected_hands_ratio": 1.75}
        _assert_payload_parity(self, combat_snap, None, v5_combat, boss_impact=explicit)
        explicit_deck = np.asarray(
            encode_entity_tokens(
                combat_snap, combat=v5_combat, boss_impact=explicit
            )["groups"]["deck_summary"][0],
            dtype=np.float32,
        )
        self.assertEqual(float(explicit_deck[66]), 0.25)
        self.assertEqual(float(explicit_deck[67]), 1.75)
        for name in ("boss", "hand_levels", "deck_summary", "vouchers", "tags"):
            arr = np.asarray(payload["groups"][name], dtype=np.float32)
            self.assertGreater(float(np.abs(arr).sum()), 0.0, f"{name} context token empty")
        self.assertEqual(payload["pad_mask"][-5:], [False, False, False, False, False])

        skewed_snap = dict(snap)
        skewed_snap["deck_summary"] = dict(
            snap["deck_summary"],
            suit_counts=[22, 12, 9, 9],
            remaining_suit_counts=[10, 6, 5, 3],
            remaining_rank_counts=[3, 0, 2, 1, 4, 2, 1, 0, 3, 2, 1, 1, 0],
        )
        skewed_snap["deck_total"] = 52
        skewed_snap["deck_remaining"] = 24
        _assert_payload_parity(self, skewed_snap, None, None)
        skewed_deck = np.asarray(
            encode_entity_tokens(skewed_snap)["groups"]["deck_summary"][0],
            dtype=np.float32,
        )
        self.assertEqual(skewed_deck[48:52].tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertGreater(float(skewed_deck[56]), float(skewed_deck[57]))
        self.assertGreater(float(skewed_deck[58]), 0.0)
        self.assertLess(float(skewed_deck[59]), 1.0)

        empty_snap = dict(snap)
        empty_snap["used_vouchers"] = []
        empty_snap["held_tags"] = []
        empty_snap["blind_tags"] = [None, None]
        _assert_payload_parity(self, empty_snap, None, None)
        empty_payload = encode_entity_tokens(empty_snap)
        self.assertEqual(empty_payload["pad_mask"][-5:], [False, False, False, True, True])
        self.assertEqual(empty_payload["groups"]["vouchers"][0], [0.0] * GROUP_DIMS["vouchers"])
        self.assertEqual(empty_payload["groups"]["tags"][0], [0.0] * GROUP_DIMS["tags"])

        # Only one of vouchers/tags populated masks the other independently (Rust parity).
        v_only = dict(snap)
        v_only["held_tags"] = []
        v_only["blind_tags"] = [None, None]
        _assert_payload_parity(self, v_only, None, None)
        self.assertEqual(encode_entity_tokens(v_only)["pad_mask"][-2:], [False, True])
        t_only = dict(snap)
        t_only["used_vouchers"] = []
        _assert_payload_parity(self, t_only, None, None)
        self.assertEqual(encode_entity_tokens(t_only)["pad_mask"][-2:], [True, False])

    def test_v7_sticker_and_stake_modifier_tokens_bit_exact(self) -> None:
        snap = json.loads(
            (FIXTURES_DIR / "shop.json").read_text(encoding="utf-8")
        )["snapshot"]
        snap = dict(snap)
        snap.update(
            {
                "stake": 8,
                "no_blind_reward_small": True,
                "stake_scaling": 3.0,
                "enable_eternals_in_shop": True,
                "enable_perishables_in_shop": True,
                "enable_rentals_in_shop": True,
                "jokers": [
                    {
                        "index": 0,
                        "sort_id": 1,
                        "key": "j_blueprint",
                        "name": "Blueprint",
                        "edition": None,
                        "sell_cost": 5,
                        "eternal": True,
                        "perishable": True,
                        "rental": False,
                        "debuffed": False,
                        "chips_val": 0.0,
                        "mult_val": 0.0,
                        "x_mult_val": 1.0,
                        "is_scaling": False,
                        "scaling_counter": 0.0,
                        "perish_tally": 2.5,
                    }
                ],
            }
        )
        shop_items = [dict(item) for item in snap["shop_items"]]
        shop_items[1].update(
            {
                "eternal": True,
                "perishable": False,
                "rental": True,
                "perish_tally": 4.0,
            }
        )
        snap["shop_items"] = shop_items
        vouchers = [dict(item) for item in snap["shop_vouchers"]]
        vouchers[0].update(
            {
                "eternal": True,
                "perishable": True,
                "rental": True,
                "perish_tally": 5.0,
            }
        )
        snap["shop_vouchers"] = vouchers
        snap["pack_cards"] = [
            {
                "index": 0,
                "key": "j_blueprint",
                "name": "Blueprint",
                "set": "Joker",
                "cost": 0,
                "edition": None,
                "perishable": True,
                "rental": True,
                "perish_tally": 1.0,
            },
            {
                "index": 1,
                "key": "c_fool",
                "name": "The Fool",
                "set": "Tarot",
                "cost": 0,
                "edition": None,
                "eternal": True,
            },
        ]
        _assert_payload_parity(self, snap, None, None)
        payload = encode_entity_tokens(snap)
        self.assertEqual(payload["groups"]["jokers"][0][7:11], [1.0, 1.0, 0.0, 0.5])
        self.assertEqual(payload["groups"]["shop"][1][8:12], [1.0, 0.0, 1.0, 0.8])
        self.assertEqual(payload["groups"]["shop"][2][8:12], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(payload["groups"]["pack"][0][7:11], [0.0, 1.0, 1.0, 0.2])
        self.assertEqual(payload["groups"]["pack"][1][7:11], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(
            payload["global"][GLOBAL_DIM + 4 :], [1.0, 1.0, 1.0, 1.0, 1.0]
        )

    def test_teacher_rows_bit_exact(self) -> None:
        if not TEACHER_DATA.exists():
            self.skipTest(f"missing teacher data: {TEACHER_DATA}")
        checked = 0
        with TEACHER_DATA.open("r", encoding="utf-8") as fh:
            for line in itertools.islice(fh, 150):
                row = json.loads(line)
                _assert_payload_parity(self, row["snapshot"], row.get("mask"), row.get("combat"))
                checked += 1
        self.assertEqual(checked, 150)

    def test_truncation_overflow_reported(self) -> None:
        shop_snap = json.loads((FIXTURES_DIR / "shop.json").read_text(encoding="utf-8"))[
            "snapshot"
        ]
        pack_snap = json.loads(
            (FIXTURES_DIR / "pack_opening.json").read_text(encoding="utf-8")
        )["snapshot"]
        hand_snap = json.loads(
            (FIXTURES_DIR / "selecting_hand.json").read_text(encoding="utf-8")
        )["snapshot"]
        overflow = dict(shop_snap)
        overflow["hand"] = [dict(hand_snap["hand"][0], index=i) for i in range(18)]
        overflow["jokers"] = [
            dict(pack_snap["jokers"][0], index=i) for i in range(12)
        ]
        overflow["consumables"] = [
            {
                "index": i,
                "sort_id": i,
                "key": "c_hermit",
                "name": "The Hermit",
                "set": "Tarot",
                "sell_cost": 2,
            }
            for i in range(5)
        ]
        overflow["shop_items"] = [
            dict(shop_snap["shop_items"][0], index=i) for i in range(10)
        ]
        overflow["shop_vouchers"] = []
        overflow["shop_boosters"] = []
        overflow["used_vouchers"] = []
        overflow["held_tags"] = []
        overflow["blind_tags"] = [None, None]
        overflow["pack_cards"] = [
            dict(pack_snap["pack_cards"][0], index=i) for i in range(6)
        ]
        _py_g, _py_groups, _py_cats, pad, trunc = encode_entity_tokens_json(
            json.dumps(overflow), None
        )
        self.assertEqual(list(trunc), [2, 2, 1, 2, 1, 0, 0, 0, 0, 0])
        # Only the all-zero [VOUCHERS]/[TAGS] context slots remain padded.
        self.assertEqual(int(np.asarray(pad, dtype=bool).sum()), 2)
        self.assertEqual(list(np.asarray(pad, dtype=bool)[-2:]), [True, True])


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class NativeTokenBufferParityTest(unittest.TestCase):
    def _fresh_buffers(self, n: int, num_actions: int = 36) -> dict[str, np.ndarray]:
        return {
            "obs": np.empty((n, 769), dtype=np.float32),
            "masks": np.empty((n, num_actions), dtype=np.uint8),
            "rewards": np.empty((n,), dtype=np.float32),
            "dones": np.empty((n,), dtype=np.uint8),
            "global": np.empty((n, GLOBAL_TOKEN_DIM), dtype=np.float32),
            "group": np.empty((n, GROUP_FLAT_DIM), dtype=np.float32),
            "cat": np.empty((n, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64),
            "pad": np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8),
        }

    def test_native_vec_env_token_buffers_match_python_rollout(self) -> None:
        from balatro_fsd.env.hybrid_env import BalatroHybridEnv

        rng = np.random.default_rng(20261218)
        prefix = "TOKEN_NATIVE_PARITY_W0_"
        py_env = BalatroHybridEnv(
            seed_prefix=prefix, reward_mode="v2", max_steps=1500
        )
        native = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=1,
            seed_prefix=prefix.removesuffix("W0_"),
            max_steps=1500,
            reward_mode="v2",
            num_macro_actions=36,
        )
        bufs = self._fresh_buffers(1)
        try:
            py_env.reset()
            native.reset_all_tokens_into(
                bufs["obs"],
                bufs["masks"],
                bufs["global"],
                bufs["group"],
                bufs["cat"].reshape(1, -1),
                bufs["pad"],
            )
            for step_i in range(120):
                state = py_env._state
                snap = state["snapshot"]
                py_obs, py_mask = encode_hybrid_obs_and_mask(
                    snap, state["mask"], state.get("combat")
                )
                py_payload = encode_entity_tokens(
                    snap,
                    global_feats=np.asarray(py_obs, dtype=np.float32)[:GLOBAL_DIM],
                    solver_feats=np.asarray(py_obs, dtype=np.float32)[
                        SOLVER_START : SOLVER_START + 4
                    ],
                    combat=state.get("combat"),
                    boss_impact=_estimate_boss_impact(snap),
                )
                self.assertTrue(
                    np.array_equal(
                        bufs["global"][0, :GLOBAL_DIM].view(np.uint32),
                        np.asarray(py_payload["global"], dtype=np.float32)[:GLOBAL_DIM].view(
                            np.uint32
                        ),
                    ),
                    msg=f"global mismatch at step {step_i}",
                )
                self.assertTrue(
                    np.array_equal(
                        bufs["group"][0].view(np.uint32),
                        _py_flat_groups(py_payload["groups"]).view(np.uint32),
                    ),
                    msg=f"group mismatch at step {step_i}",
                )
                self.assertTrue(
                    np.array_equal(
                        bufs["cat"][0],
                        np.asarray(py_payload["cat_ids"], dtype=np.int64),
                    ),
                    msg=f"cat mismatch at step {step_i}",
                )
                self.assertTrue(
                    np.array_equal(
                        bufs["pad"][0].astype(bool),
                        np.asarray(py_payload["pad_mask"], dtype=bool),
                    ),
                    msg=f"pad mismatch at step {step_i}",
                )
                self.assertEqual(
                    bufs["masks"][0].astype(bool).tolist(), list(py_mask)
                )

                legal = np.flatnonzero(np.asarray(py_mask, dtype=bool))
                action = int(rng.choice(legal))
                _obs, _rew, terminated, truncated_flag, _info = py_env.step(action)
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
                self.assertEqual(bool(bufs["dones"][0]), bool(terminated or truncated_flag))
                if terminated or truncated_flag:
                    # Native env auto-resets; advance Python env to the same next seed.
                    py_env.reset()
        finally:
            py_env.close()

    def test_eval_arena_token_buffers_match_obs_and_schema(self) -> None:
        arena = NativeEvalArena(
            n_games=2,
            seed_prefix="TOKEN_ARENA_",
            seed_offset=0,
            stake=1,
            n_slots=2,
            n_threads=1,
            max_steps=2000,
            num_macro_actions=36,
        )
        k = arena.active_count
        self.assertEqual(k, 2)
        obs = np.empty((2, 769), dtype=np.float32)
        masks = np.empty((2, 36), dtype=np.uint8)
        global_f = np.empty((2, GLOBAL_TOKEN_DIM), dtype=np.float32)
        group_f = np.empty((2, GROUP_FLAT_DIM), dtype=np.float32)
        cats = np.empty((2, CAT_STRIDE), dtype=np.int64)
        pad = np.empty((2, TOKEN_SEQ_LEN), dtype=np.uint8)
        written = arena.write_batch_into(obs, masks)
        self.assertEqual(written, k)
        written_tok = arena.write_token_batch_into(global_f, group_f, cats, pad)
        self.assertEqual(written_tok, k)
        self.assertTrue(np.array_equal(global_f[:, :GLOBAL_DIM], obs[:, :GLOBAL_DIM]))
        self.assertTrue(
            np.array_equal(
                global_f[:, GLOBAL_DIM : GLOBAL_DIM + 4],
                obs[:, SOLVER_START : SOLVER_START + 4],
            )
        )
        self.assertEqual(global_f.shape[1], GLOBAL_DIM + 4 + 5)
        self.assertTrue(np.all(pad[:, 0] == 0))
        self.assertTrue(np.all((pad == 0) | (pad == 1)))
        cat_view = cats.reshape(2, ENTITY_SLOTS, NUM_CAT_FIELDS)
        self.assertTrue(np.all(cat_view >= 0))
        self.assertTrue(np.all(cat_view[:, :, 0] < 320))
        self.assertTrue(np.all(cat_view[:, :, 1] < 8))
        self.assertTrue(np.all(cat_view[:, :, 2] < 15))
        self.assertTrue(np.all(cat_view[:, :, 3] < 5))
        self.assertTrue(np.all(cat_view[:, :, 4] < 5))
        self.assertTrue(np.all(cat_view[:, :, 5] < 10))
        self.assertTrue(np.all(cat_view[:, :, 6] < 5))
        # Every env slot has at least one empty padding slot at game start.
        self.assertTrue(np.all(pad.sum(axis=1) >= 1))
        # Step through a couple of decisions to exercise token buffer refresh.
        actions = [int(np.flatnonzero(masks[i]).max()) for i in range(k)]
        arena.step_batch_i64(np.asarray(actions, dtype=np.int64), 0.0)
        k2 = arena.active_count
        if k2 > 0:
            arena.write_batch_into(obs[:k2], masks[:k2])
            arena.write_token_batch_into(
                global_f[:k2], group_f[:k2], cats[:k2], pad[:k2]
            )
            self.assertTrue(
                np.array_equal(global_f[:k2, :GLOBAL_DIM], obs[:k2, :GLOBAL_DIM])
            )

    def test_native_privileged_buffers_zero_copy_deterministic_and_isolated(self) -> None:
        def make_env(prefix: str) -> NativeHybridVecEnv:
            return NativeHybridVecEnv(
                n_envs=2,
                n_threads=2,
                stake=1,
                seed_prefix=prefix,
                max_steps=300,
                reward_mode="v2",
                num_macro_actions=36,
                stop_on_win=True,
            )

        def fresh():
            bufs = self._fresh_buffers(2)
            bufs["priv"] = np.empty((2, 32), dtype=np.float32)
            return bufs

        rng = np.random.default_rng(4242)
        env_a = make_env("TOKEN_PRIV_A_")
        env_b = make_env("TOKEN_PRIV_A_")
        bufs_a, bufs_b = fresh(), fresh()
        try:
            # reset_all_priv_into fills tokens + privileged; token-only reset on a twin env
            # must produce bit-identical tokens while privileged stays finite.
            env_a.reset_all_priv_into(
                bufs_a["obs"],
                bufs_a["masks"],
                bufs_a["global"],
                bufs_a["group"],
                bufs_a["cat"].reshape(2, -1),
                bufs_a["pad"],
                bufs_a["priv"],
            )
            env_b.reset_all_tokens_into(
                bufs_b["obs"],
                bufs_b["masks"],
                bufs_b["global"],
                bufs_b["group"],
                bufs_b["cat"].reshape(2, -1),
                bufs_b["pad"],
            )
            self.assertTrue(
                np.array_equal(bufs_a["global"].view(np.uint32), bufs_b["global"].view(np.uint32))
            )
            self.assertTrue(np.array_equal(bufs_a["cat"], bufs_b["cat"]))
            self.assertTrue(np.array_equal(bufs_a["pad"], bufs_b["pad"]))
            self.assertTrue(np.all(np.isfinite(bufs_a["priv"])))
            self.assertEqual(bufs_a["priv"].shape, (2, 32))
            self.assertGreater(float(bufs_a["priv"][:, 18].max()), 0.0)
            self.assertTrue(np.all(bufs_a["priv"][:, 19] == 0.0))

            # Buffer size and overlap checks reject malformed privileged outputs.
            with self.assertRaises(ValueError):
                env_a.reset_all_priv_into(
                    bufs_a["obs"],
                    bufs_a["masks"],
                    bufs_a["global"],
                    bufs_a["group"],
                    bufs_a["cat"].reshape(2, -1),
                    bufs_a["pad"],
                    np.empty((2, 31), dtype=np.float32),
                )
            with self.assertRaises(ValueError):
                env_a.step_batch_priv_into(
                    np.asarray([0, 0], dtype=np.int64),
                    bufs_a["obs"],
                    bufs_a["masks"],
                    bufs_a["rewards"],
                    bufs_a["dones"],
                    bufs_a["global"],
                    bufs_a["group"],
                    bufs_a["cat"].reshape(2, -1),
                    bufs_a["pad"],
                    bufs_a["obs"],  # overlapping with obs -> rejected
                    full_infos=False,
                )

            # Twin env stepped identically remains bit-exact for tokens + privileged.
            env_c = make_env("TOKEN_PRIV_A_")
            bufs_c = fresh()
            try:
                env_c.reset_all_priv_into(
                    bufs_c["obs"],
                    bufs_c["masks"],
                    bufs_c["global"],
                    bufs_c["group"],
                    bufs_c["cat"].reshape(2, -1),
                    bufs_c["pad"],
                    bufs_c["priv"],
                )
                for _ in range(8):
                    actions = np.asarray(
                        [int(rng.choice(np.flatnonzero(bufs_a["masks"][i]))) for i in range(2)],
                        dtype=np.int64,
                    )
                    env_a.step_batch_priv_into(
                        actions,
                        bufs_a["obs"],
                        bufs_a["masks"],
                        bufs_a["rewards"],
                        bufs_a["dones"],
                        bufs_a["global"],
                        bufs_a["group"],
                        bufs_a["cat"].reshape(2, -1),
                        bufs_a["pad"],
                        bufs_a["priv"],
                        full_infos=False,
                    )
                    env_c.step_batch_priv_into(
                        actions,
                        bufs_c["obs"],
                        bufs_c["masks"],
                        bufs_c["rewards"],
                        bufs_c["dones"],
                        bufs_c["global"],
                        bufs_c["group"],
                        bufs_c["cat"].reshape(2, -1),
                        bufs_c["pad"],
                        bufs_c["priv"],
                        full_infos=False,
                    )
                    self.assertTrue(
                        np.array_equal(
                            bufs_a["priv"].view(np.uint32), bufs_c["priv"].view(np.uint32)
                        )
                    )
                    self.assertTrue(
                        np.array_equal(
                            bufs_a["global"].view(np.uint32),
                            bufs_c["global"].view(np.uint32),
                        )
                    )
                    self.assertTrue(np.all(np.isfinite(bufs_a["priv"])))
            finally:
                del env_c
        finally:
            del env_a
            del env_b

        # Public-state-only contract: NativeEvalArena exposes no privileged accessor.
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="TOKEN_ARENA_PRIV_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=2000,
            num_macro_actions=36,
        )
        self.assertFalse(
            any("priv" in name for name in dir(arena) if not name.startswith("__"))
        )

    def test_stop_on_win_flag_accepted_by_native_constructors(self) -> None:
        native = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            stake=1,
            seed_prefix="TOKEN_STOPWIN_",
            max_steps=1500,
            reward_mode="v2",
            num_macro_actions=36,
            stop_on_win=True,
        )
        bufs = self._fresh_buffers(1)
        native.reset_all_tokens_into(
            bufs["obs"],
            bufs["masks"],
            bufs["global"],
            bufs["group"],
            bufs["cat"].reshape(1, -1),
            bufs["pad"],
        )
        self.assertTrue(np.asarray(bufs["masks"], dtype=bool).any())
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="TOKEN_ARENA_STOPWIN_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=2000,
            num_macro_actions=36,
            stop_on_win=True,
        )
        self.assertGreaterEqual(arena.active_count, 0)
        self.assertEqual(int(arena.active_count), 1)


if __name__ == "__main__":
    unittest.main()
