"""R2 native deck/back support and deterministic shop lookahead contract tests."""

from __future__ import annotations

import importlib.util
import json
import unittest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np
    from balatro_fsd._native import NativeEvalArena, NativeHybridVecEnv, hybrid_obs_dim

    from balatro_fsd.training.token_encoder import (
        ENTITY_SLOTS,
        NUM_CAT_FIELDS,
        TOKEN_SEQ_LEN,
    )
    CAT_STRIDE = ENTITY_SLOTS * NUM_CAT_FIELDS


DECK_KEYS = (
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
)
DET_SHOP_MACROS = tuple(range(6, 16)) + tuple(range(26, 33)) + (34, 35)
BUY_MACROS = (6, 7, 8, 9)
SELL_JOKER_MACROS = (26, 27, 28, 29, 30)
MAX_CANDIDATES = 64
GLOBAL_DIM = 186
GROUP_DIM = 666


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class R2ShopLookaheadAndDecksTest(unittest.TestCase):
    def test_all_fifteen_decks_construct_and_rollout_ten_steps(self) -> None:
        obs_dim = hybrid_obs_dim()
        for key in DECK_KEYS:
            env = NativeHybridVecEnv(
                n_envs=1,
                n_threads=1,
                stake=8,
                seed_prefix=f"R2_DECK_{key}_",
                max_steps=200,
                reward_mode="v2",
                num_macro_actions=36,
                stop_on_win=True,
                deck=key,
            )
            obs = np.empty((1, obs_dim), dtype=np.float32)
            masks = np.empty((1, 36), dtype=np.uint8)
            env.reset_all_into(obs, masks)
            if key == "b_painted":
                self.assertGreater(float(obs[0, 126]), 0.8)
            for step in range(10):
                self.assertTrue(np.isfinite(obs).all(), f"{key} NaN/Inf at step {step}")
                legal = np.nonzero(masks[0])[0]
                action = int(legal[0]) if len(legal) else 19
                env.step_batch_into(
                    np.asarray([action], dtype=np.int64),
                    obs,
                    masks,
                )
            self.assertTrue(np.isfinite(obs).all(), f"{key} NaN/Inf after rollout")
            summary = json.loads(env.steering_metrics_json())
            self.assertIsInstance(summary, dict)

        with self.assertRaises(ValueError):
            NativeHybridVecEnv(n_envs=1, n_threads=1, deck="b_challenge")
        with self.assertRaises(ValueError):
            NativeEvalArena(n_games=1, n_slots=1, n_threads=1, deck="not_a_deck")
        # `back` is accepted as an alias; the default remains b_red.
        alias = NativeHybridVecEnv(
            n_envs=1,
            n_threads=1,
            seed_prefix="R2_DECK_ALIAS_",
            back="b_plasma",
        )
        self.assertEqual(alias.n_envs, 1)
        default = NativeHybridVecEnv(n_envs=1, n_threads=1, seed_prefix="R2_DECK_DEFAULT_")
        self.assertEqual(default.n_envs, 1)

    def test_shop_lookahead_script_contract_flags_and_followups(self) -> None:
        obs_dim = hybrid_obs_dim()
        arena = NativeEvalArena(
            n_games=4,
            seed_prefix="R2_SHOP_CONTRACT_",
            seed_offset=0,
            stake=8,
            n_slots=2,
            n_threads=2,
            max_steps=300,
            num_macro_actions=36,
            stop_on_win=True,
            optimize_order=True,
            obs_version="v7",
        )
        max_slots = arena.max_slots
        obs = np.empty((max_slots, obs_dim), dtype=np.float32)
        masks = np.empty((max_slots, 36), dtype=np.uint8)
        g = np.empty((max_slots, GLOBAL_DIM), dtype=np.float32)
        grp = np.empty((max_slots, GROUP_DIM), dtype=np.float32)
        cat = np.empty((max_slots, CAT_STRIDE), dtype=np.int64)
        pad = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
        nrows = max_slots * MAX_CANDIDATES
        actions = np.full((nrows, 2), -1, dtype=np.int64)
        counts = np.zeros((max_slots,), dtype=np.int64)
        valid = np.empty((nrows,), dtype=np.uint8)
        la_g = np.empty((nrows, GLOBAL_DIM), dtype=np.float32)
        la_grp = np.empty((nrows, GROUP_DIM), dtype=np.float32)
        la_cat = np.empty((nrows, CAT_STRIDE), dtype=np.int64)
        la_pad = np.empty((nrows, TOKEN_SEQ_LEN), dtype=np.uint8)
        flags = np.empty((nrows,), dtype=np.uint8)

        found_shop = False
        for _ in range(80):
            k = int(arena.write_batch_into(obs, masks))
            if k <= 0:
                break
            arena.write_token_batch_into(g, grp, cat, pad)
            phases = g[:k, :6].argmax(axis=1)
            shop_rows = [r for r in range(k) if int(phases[r]) == 3]
            step_actions: list[int] = []
            followups = np.full((k,), -1, dtype=np.int64)
            if shop_rows:
                found_shop = True
                actions.fill(-1)
                counts.fill(0)
                for r in shop_rows:
                    legal = masks[r].astype(bool)
                    det = [m for m in DET_SHOP_MACROS if bool(legal[m])]
                    first = [m for m in (*SELL_JOKER_MACROS, *BUY_MACROS) if bool(legal[m])]
                    plans = [(a, -1) for a in det] + [
                        (a, b) for a in first for b in BUY_MACROS
                    ]
                    plans = plans[:MAX_CANDIDATES]
                    base = r * MAX_CANDIDATES
                    for c, (a1, a2) in enumerate(plans):
                        actions[base + c, 0] = a1
                        actions[base + c, 1] = a2
                    counts[r] = len(plans)
                written = int(
                    arena.write_shop_lookahead_into(
                        actions.reshape(-1),
                        counts,
                        MAX_CANDIDATES,
                        valid,
                        la_g,
                        la_grp,
                        la_cat,
                        la_pad,
                    )
                )
                self.assertEqual(written, k)
                self.assertTrue(np.isfinite(la_g[: k * MAX_CANDIDATES]).all())
                self.assertTrue(np.isfinite(la_grp[: k * MAX_CANDIDATES]).all())
                # Explicit flags variant accepts keyword args; invalid rows are zeroed.
                written = int(
                    arena.write_shop_lookahead_into(
                        actions.reshape(-1),
                        counts,
                        MAX_CANDIDATES,
                        valid,
                        la_g,
                        la_grp,
                        la_cat,
                        la_pad,
                        budget_ms=25.0,
                        flags=flags,
                    )
                )
                self.assertEqual(written, k)
                for r in range(k):
                    if int(counts[r]) == 0:
                        continue
                    base = r * MAX_CANDIDATES
                    n_cand = int(counts[r])
                    invalid_rows = np.nonzero(valid[base : base + n_cand] == 0)[0]
                    self.assertTrue(np.all((flags[base : base + n_cand][invalid_rows] & 4) != 0))
                    for c in invalid_rows:
                        idx = base + int(c)
                        self.assertTrue(np.all(la_g[idx] == 0.0))
                        self.assertTrue(np.all(la_grp[idx] == 0.0))
            for r in range(k):
                if r in shop_rows and int(counts[r]) > 0:
                    base = r * MAX_CANDIDATES
                    idxs = np.nonzero(valid[base : base + int(counts[r])])[0]
                    if len(idxs):
                        c = int(idxs[0])
                        step_actions.append(int(actions[base + c, 0]))
                        followups[r] = int(actions[base + c, 1])
                        continue
                legal = np.nonzero(masks[r])[0]
                step_actions.append(int(legal[0]) if len(legal) else 19)
            arena.step_batch_with_cards_followups_i64(
                np.asarray(step_actions, dtype=np.int64),
                np.zeros((k,), dtype=np.uint32),
                followups,
                batch_latency_ms=0.5,
            )
            if found_shop:
                break
        self.assertTrue(found_shop, "no real shop state reached")


if __name__ == "__main__":
    unittest.main()
