"""Tests for the parallel Rust-native entity-token rollout collector."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_native_test", REPO_ROOT / "scripts" / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch required")
class NativeTokenCollectorTest(unittest.TestCase):
    def _make_model(self):
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
            use_bf16_autocast=False,
        )
        model.eval()
        return model

    def test_hard_seed_outcome_labels_match_native_quarter_mix(self) -> None:
        import tempfile

        mod = _load_train_module()
        hard = ["HARD_A", "HARD_B", "HARD_C", "HARD_D"]
        prefix = "CYCLE_C7_"
        # Rank offsets slot and hard-seed index so concurrent envs are not synchronized.
        self.assertEqual(mod.native_outcome_seed(prefix, 0, 0, hard), "HARD_A")
        self.assertEqual(mod.native_outcome_seed(prefix, 0, 1, hard), f"{prefix}W0_1")
        self.assertEqual(mod.native_outcome_seed(prefix, 0, 4, hard), "HARD_B")
        self.assertEqual(mod.native_outcome_seed(prefix, 1, 0, hard), f"{prefix}W1_0")
        self.assertEqual(mod.native_outcome_seed(prefix, 1, 3, hard), "HARD_C")
        self.assertEqual(mod.native_outcome_seed(prefix, 2, 2, hard), "HARD_D")
        self.assertEqual(mod.native_outcome_seed(prefix, 0, 4, None), f"{prefix}W0_4")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hard.txt"
            path.write_text(" S1 \n\nS2\n", encoding="utf-8")
            self.assertEqual(mod.load_hard_seeds(path), ["S1", "S2"])
        self.assertIsNone(mod.load_hard_seeds(None))

    def test_parse_stake_mixture_stage1_white_mid_gold(self) -> None:
        mod = _load_train_module()
        self.assertIsNone(mod.parse_stake_mixture(None))
        self.assertIsNone(mod.parse_stake_mixture("  "))
        parsed = mod.parse_stake_mixture("1:0.30,2-7:0.50,8:0.20")
        assert parsed is not None
        weights = dict(parsed)
        self.assertEqual(sorted(weights), [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertAlmostEqual(weights[1], 0.30)
        self.assertAlmostEqual(weights[8], 0.20)
        for stake in range(2, 8):
            self.assertAlmostEqual(weights[stake], 0.50 / 6.0)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        for bad in ("1", "0:0.5", "9:0.5", "2-9:0.5", "1:-0.1", "1:0.5,bad"):
            with self.assertRaises(ValueError):
                mod.parse_stake_mixture(bad)

    def test_native_stake_mixture_env_reports_stake_buckets(self) -> None:
        import json

        from balatro_fsd._native import NativeHybridVecEnv

        env = NativeHybridVecEnv(
            n_envs=2,
            n_threads=2,
            stake=1,
            seed_prefix="STAKE_MIX_TEST_",
            max_steps=50,
            reward_mode="v2",
            num_macro_actions=36,
            stop_on_win=True,
            stake_mixture=[(1, 0.30), (2, 0.10), (8, 0.60)],
        )
        steering = json.loads(env.steering_metrics_json())
        self.assertEqual(
            set(steering["by_stake_bucket"]), {"white_1", "mid_2_7", "gold_8"}
        )
        self.assertEqual(steering["by_stake_bucket"]["white_1"]["episodes"], 0)

    def test_rotate_hard_seeds_covers_pool_across_cycles_and_matches_labels(self) -> None:
        mod = _load_train_module()
        pool = [f"S{i}" for i in range(300)]
        self.assertIsNone(mod.rotate_hard_seeds(None, 0, 64))
        self.assertEqual(mod.rotate_hard_seeds(pool, 0, 64), pool)
        c1 = mod.rotate_hard_seeds(pool, 1, 64)
        self.assertEqual(c1[:4], ["S64", "S65", "S66", "S67"])
        # Union of first-window hard seeds over 5 cycles covers all 300 seeds.
        seen: set[str] = set()
        for cycle in range(5):
            rotated = mod.rotate_hard_seeds(pool, cycle, 64)
            for rank in range(64):
                for ep in range(4):
                    hard_pos = ep + rank
                    if hard_pos % 4 == 0:
                        idx = ((hard_pos // 4) + rank) % len(rotated)
                        selected = mod.native_outcome_seed(f"C{cycle}_", rank, ep, rotated)
                        self.assertEqual(selected, rotated[idx])
                        seen.add(selected)
        self.assertGreater(len(seen), 200)

    def test_fill_anchor_logits_replaces_teacher_with_frozen_token_anchor(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            TOKEN_SEQ_LEN,
            NUM_CAT_FIELDS,
            TokenRolloutBuffer,
            fill_anchor_logits,
        )

        anchor = self._make_model()
        anchor.train()
        before = {k: v.detach().clone() for k, v in anchor.state_dict().items()}
        buf = TokenRolloutBuffer(capacity=6)

        def make_batch(n: int):
            global_buf = np.zeros((n, GLOBAL_TOKEN_DIM), dtype=np.float32)
            global_buf[:, 1] = 1.0
            group_buf = np.zeros((n, GROUP_FLAT_DIM), dtype=np.float32)
            cat_buf = np.zeros((n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=np.int64)
            pad_buf = np.ones((n, TOKEN_SEQ_LEN), dtype=bool)
            pad_buf[:, 1:] = False
            amask = np.zeros((n, buf.action_mask.shape[1]), dtype=bool)
            amask[:, 0] = True
            return global_buf, group_buf, cat_buf, pad_buf, amask

        g4, gr4, c4, p4, a4 = make_batch(4)
        buf.write_native_observations_at(
            0,
            global_buf=g4,
            group_buf=gr4,
            cat_buf=c4,
            pad_buf=p4,
            action_mask=a4,
        )
        g2, gr2, c2, p2, a2 = make_batch(2)
        buf.write_native_observations_at(
            np.array([4, 5], dtype=np.int64),
            global_buf=g2,
            group_buf=gr2,
            cat_buf=c2,
            pad_buf=p2,
            action_mask=a2,
        )
        buf.teacher_logits[:] = 123.0
        fill_anchor_logits(anchor, buf, device=torch.device("cpu"), batch_size=2)
        expected = []
        with torch.no_grad():
            for start in range(0, 6, 2):
                idx = np.arange(start, min(6, start + 2))
                batch = buf.batch_tensors(idx, device=torch.device("cpu"))
                out = anchor(
                    batch["global"], batch["groups"], batch["cat_ids"], batch["pad_mask"]
                )
                expected.append(out["policy_logits"].float().numpy())
        expected_np = np.concatenate(expected, axis=0)
        self.assertTrue(np.allclose(buf.teacher_logits[:6], expected_np, atol=1e-5))
        self.assertTrue(np.all(buf.teacher_logits[:6] != 123.0))
        self.assertTrue(anchor.training)
        for k, v in anchor.state_dict().items():
            self.assertTrue(torch.equal(v, before[k]))
            self.assertFalse(v.requires_grad)

    def test_fill_anchor_logits_slices_legacy_44_token_anchor(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_encoder import (
            CAT_FIELDS,
            ENTITY_TOKEN_GROUPS,
            GLOBAL_TOKEN_DIM,
            GROUP_DIMS,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.token_online import (
            GROUP_FLAT_DIM,
            TokenRolloutBuffer,
            fill_anchor_logits,
            flat_group_arrays,
        )

        torch.manual_seed(3)
        legacy_dims = {"hand": 8, "jokers": 10, "consumables": 1, "shop": 8, "pack": 7}
        legacy_cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "policy_head_mode": "phase_multi",
            "token_groups": list(ENTITY_TOKEN_GROUPS),
            "group_dims": dict(legacy_dims),
            "group_max_slots": {name: GROUP_MAX_SLOTS[name] for name in ENTITY_TOKEN_GROUPS},
            "cat_fields": list(CAT_FIELDS),
            "global_token_dim": GLOBAL_TOKEN_DIM - 5,
        }
        anchor = BalatroEntityTokenTransformer(**model_kwargs_from_config(legacy_cfg))
        anchor.eval()

        buf = TokenRolloutBuffer(capacity=2)
        g = np.zeros((2, GLOBAL_TOKEN_DIM), dtype=np.float32)
        g[:, 1] = 1.0
        grp = np.zeros((2, GROUP_FLAT_DIM), dtype=np.float32)
        # First hand feature (slot 0, dim 0) offset = 0 in the legacy flat prefix.
        grp[:, 0] = 0.75
        cat = np.zeros((2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=np.int64)
        cat[:, 0, 0] = 1
        pad = np.ones((2, TOKEN_SEQ_LEN), dtype=bool)
        pad[:, 1] = False
        pad[:, -3:] = False
        amask = np.zeros((2, 36), dtype=bool)
        amask[:, 0] = True
        buf.write_native_observations_at(
            np.array([0, 1], dtype=np.int64),
            global_buf=g,
            group_buf=grp,
            cat_buf=cat,
            pad_buf=pad,
            action_mask=amask,
        )
        fill_anchor_logits(anchor, buf, device=torch.device("cpu"), batch_size=2)
        # Build expected input from the legacy prefix of the 47-token buffers.
        legacy_dims = {"hand": 8, "jokers": 10, "consumables": 1, "shop": 8, "pack": 7}
        flat = [
            torch.from_numpy(a[..., : legacy_dims[name]])
            for name, a in zip(ENTITY_TOKEN_GROUPS, flat_group_arrays(grp))
        ]
        with torch.no_grad():
            expected = anchor(
                torch.from_numpy(g[:, : int(anchor.global_token_dim)]),
                flat,
                torch.from_numpy(cat[:, :43]).long(),
                torch.from_numpy(pad[:, :44]),
            )["policy_logits"].float().numpy()
        self.assertTrue(np.allclose(buf.teacher_logits[:2], expected, atol=1e-5))
        self.assertFalse(np.allclose(buf.teacher_logits[:2], 0.0))

    def test_native_collector_plr_episode_scheduling_and_telemetry(self) -> None:
        import torch

        from balatro_fsd.training.plr import (
            PLRBatchManager,
            PrioritizedLevelReplayBuffer,
        )

        mod = _load_train_module()
        model = self._make_model()
        prefix = "TOKEN_TRAIN_V25_PLR_TEST_"
        buf = PrioritizedLevelReplayBuffer(
            capacity=64,
            staleness_coef=0.30,
            temperature=0.10,
            ready_size=2,
            allowed_prefix=prefix,
        )
        mgr = PLRBatchManager(
            buf,
            seed_prefix=prefix,
            stake_mixture=[(5, 0.5), (8, 0.5)],
            replay_prob=1.0,
            seed=17,
        )
        state = mod.NativeTokenRolloutState(
            n_envs=2,
            n_threads=2,
            stake=1,
            seed_prefix=prefix,
            max_steps=8,
            reward_mode="v2",
            reward_cfg={},
            hard_seeds=None,
            stop_on_win=True,
            stake_mixture=[(5, 0.5), (8, 0.5)],
            enable_subset_scorer=False,
            plr_manager=mgr,
        )
        common = dict(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=2,
            n_threads=2,
            rollout_steps=40,
            cycle_prefix=prefix,
            stake=1,
            max_steps=8,
            reward_mode="v2",
            reward_cfg={},
            action_mode="argmax",
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
            state=state,
            stop_on_win=True,
            stake_mixture=[(5, 0.5), (8, 0.5)],
            enable_subset_scorer=False,
            plr_manager=mgr,
        )
        _b1, _a1, _r1, info1 = mod.collect_rollout_native(
            generator=torch.Generator().manual_seed(1), **common
        )
        self.assertTrue(info1["outcomes"])
        self.assertGreaterEqual(len(buf), 2)
        self.assertEqual(info1["plr"]["plr_buffer_size"], len(buf))
        self.assertTrue(info1["plr"]["plr_buffer_ready"])
        for out in info1["outcomes"]:
            self.assertTrue(out["seed"].startswith(prefix))
            self.assertIn(out["stake"], (5, 8))
            self.assertFalse(out["replay"])
        self.assertEqual(state.env.pending_reset_counts(), [1, 1])

        _b2, _a2, _r2, info2 = mod.collect_rollout_native(
            generator=torch.Generator().manual_seed(2), **common
        )
        self.assertTrue(info2["outcomes"])
        self.assertTrue(any(out["replay"] for out in info2["outcomes"]))
        self.assertGreater(info2["plr"]["plr_total_episodes_replay"], 0)
        self.assertGreater(info2["plr"]["plr_replay_fraction"], 0.0)
        for out in info2["outcomes"]:
            self.assertTrue(out["seed"].startswith(prefix))
            self.assertIn(out["stake"], (5, 8))
        self.assertEqual(state.env.pending_reset_counts(), [1, 1])

    def test_native_collector_deterministic_env_major_buffer(self) -> None:
        import numpy as np
        import torch

        mod = _load_train_module()
        model = self._make_model()
        common = dict(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=2,
            n_threads=2,
            rollout_steps=48,
            cycle_prefix="COLLECT_TEST_C0_",
            stake=1,
            max_steps=2000,
            reward_mode="v2",
            reward_cfg={},
            action_mode="argmax",
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
        )
        b1, a1, r1, info1 = mod.collect_rollout_native(
            generator=torch.Generator().manual_seed(123), **common
        )
        b2, a2, r2, info2 = mod.collect_rollout_native(
            generator=torch.Generator().manual_seed(123), **common
        )
        self.assertEqual(b1.size, 48)
        self.assertEqual(info1["n_envs"], 2)
        self.assertEqual(info1["steps_per_env"], 24)
        self.assertEqual(info1["total_steps"], 48)
        self.assertEqual(info1["token_truncation"]["total"], 0)
        self.assertTrue(info1["throughput_steps_per_s"] > 0.0)
        self.assertTrue(np.all(np.isfinite(a1)))
        self.assertTrue(np.all(np.isfinite(r1)))
        self.assertTrue(np.array_equal(a1, a2))
        self.assertTrue(np.array_equal(r1, r2))
        self.assertTrue(
            np.array_equal(b1.global_feats.view(np.uint32), b2.global_feats.view(np.uint32))
        )
        for name in b1.groups:
            self.assertTrue(np.array_equal(b1.groups[name], b2.groups[name]))
        self.assertTrue(np.array_equal(b1.cat_ids, b2.cat_ids))
        self.assertTrue(np.array_equal(b1.pad_mask, b2.pad_mask))
        self.assertTrue(np.array_equal(b1.action_mask, b2.action_mask))
        self.assertTrue(np.array_equal(b1.actions, b2.actions))
        self.assertTrue(np.array_equal(b1.rewards, b2.rewards))
        self.assertTrue(np.array_equal(b1.dones, b2.dones))
        self.assertEqual(info1["outcomes"], info2["outcomes"])
        for outcome in info1["outcomes"]:
            self.assertRegex(
                str(outcome["seed"]), r"^COLLECT_TEST_C0_W[01]_[0-9]+$"
            )
            self.assertFalse(outcome["truncated"])
        self.assertEqual(info1["refused_actions"], 0)
        self.assertEqual(info1["episodes_completed"], len(info1["outcomes"]))

    def test_native_collector_persistent_state_continues_episodes_across_cycles(self) -> None:
        import torch

        mod = _load_train_module()
        model = self._make_model()
        state = mod.NativeTokenRolloutState(
            n_envs=2,
            n_threads=2,
            stake=1,
            seed_prefix="PERSIST_TEST_C0_",
            max_steps=2000,
            reward_mode="v2",
            reward_cfg={},
            hard_seeds=None,
        )
        all_outcomes = []
        for cycle in range(6):
            _b, _a, _r, info = mod.collect_rollout_native(
                model=model,
                teacher_policy=None,
                device=torch.device("cpu"),
                teacher_device=torch.device("cpu"),
                n_envs=2,
                n_threads=2,
                rollout_steps=32,
                cycle_prefix="PERSIST_TEST_C0_",
                stake=1,
                max_steps=2000,
                reward_mode="v2",
                reward_cfg={},
                action_mode="sample",
                generator=torch.Generator().manual_seed(100 + cycle),
                value_std=1.0,
                gamma=0.99,
                gae_lambda=0.95,
                state=state,
            )
            all_outcomes.extend(info["outcomes"])
        self.assertEqual(int(state.episode_counters.sum()), len(all_outcomes))
        # Persistent envs must finish games that started in earlier 16-step cycles.
        self.assertTrue(any(int(o["steps"]) > 16 for o in all_outcomes))
        for outcome in all_outcomes:
            self.assertRegex(
                str(outcome["seed"]), r"^PERSIST_TEST_C0_W[01]_[0-9]+$"
            )

    def test_native_collector_fills_privileged_buffer_without_actor_leak(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.token_model import PRIV_DIM, BalatroEntityTokenTransformer

        mod = _load_train_module()
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="phase_multi",
            use_bf16_autocast=False,
            use_privileged_critic=True,
        )
        model.eval()
        buffer, _adv, _ret, info = mod.collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=2,
            n_threads=2,
            rollout_steps=24,
            cycle_prefix="PRIV_COLLECT_C0_",
            stake=1,
            max_steps=2000,
            reward_mode="v2",
            reward_cfg={},
            action_mode="argmax",
            generator=torch.Generator().manual_seed(5),
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
            stop_on_win=True,
        )
        self.assertEqual(info["refused_actions"], 0)
        priv = buffer.privileged[: buffer.size]
        self.assertEqual(priv.shape[1], PRIV_DIM)
        self.assertTrue(np.all(np.isfinite(priv)))
        self.assertGreater(float(np.abs(priv).sum()), 0.0)
        # Deck-size slot 18 is populated from the real draw pile for every step.
        self.assertTrue(np.all(priv[:, 18] > 0.0))
        # Actor logits do not depend on the privileged buffer: compare model output
        # with real privileged vs zeros after a critic update (zero-residual init
        # means value is preserved while actor logits stay bit-exact).
        batch = buffer.batch_tensors(device=torch.device("cpu"))
        with torch.no_grad():
            out_real = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                privileged=batch["privileged"],
            )
            out_zero = model(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
                privileged=torch.zeros_like(batch["privileged"]),
            )
        max_logit_diff = (
            out_real["policy_logits"] - out_zero["policy_logits"]
        ).abs().max().item()
        self.assertEqual(max_logit_diff, 0.0)

    def test_collect_rollout_native_reports_stop_on_win_flag(self) -> None:
        import torch

        mod = _load_train_module()
        model = self._make_model()
        _b, _a, _r, info = mod.collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=torch.device("cpu"),
            teacher_device=torch.device("cpu"),
            n_envs=2,
            n_threads=2,
            rollout_steps=16,
            cycle_prefix="STOPWIN_COLLECT_C0_",
            stake=1,
            max_steps=2000,
            reward_mode="v2",
            reward_cfg={},
            action_mode="argmax",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.99,
            gae_lambda=0.95,
            stop_on_win=True,
        )
        self.assertTrue(info["stop_on_win"])
        self.assertEqual(info["refused_actions"], 0)

    def test_native_card_select_batch_pure_win_and_solver_masks(self) -> None:
        import json

        import numpy as np

        from balatro_fsd._native import NativeHybridVecEnv
        from balatro_fsd.training.encoder import HYBRID_OBS_DIM
        from balatro_fsd.training.token_encoder import ENTITY_SLOTS
        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        n = 4
        m = 36
        env = NativeHybridVecEnv(
            n_envs=n,
            n_threads=2,
            stake=1,
            seed_prefix="CARDMASK_TEST_",
            max_steps=100,
            reward_mode="pure_win",
            num_macro_actions=m,
            stop_on_win=True,
        )
        obs = np.empty((n, HYBRID_OBS_DIM), dtype=np.float32)
        masks = np.empty((n, m), dtype=np.uint8)
        g = np.empty((n, GLOBAL_TOKEN_DIM), dtype=np.float32)
        grp = np.empty((n, GROUP_FLAT_DIM), dtype=np.float32)
        cat = np.empty((n, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8)
        rew = np.empty((n,), dtype=np.float32)
        dones = np.empty((n,), dtype=np.uint8)
        play = np.empty((n,), dtype=np.uint32)
        disc = np.empty((n,), dtype=np.uint32)
        env.reset_all_tokens_into(obs, masks, g, grp, cat.reshape(n, -1), pad)

        selected = False
        for _ in range(12):
            env.write_solver_card_masks_into(play, disc)
            if np.any(play | disc):
                selected = True
                break
            acts = masks.argmax(axis=1).astype(np.int64)
            env.step_batch_with_cards_i64(
                acts, np.zeros(n, dtype=np.uint32), obs, masks, full_infos=False
            )
        self.assertTrue(selected)
        # Invalid >5-card masks must fall back to the legacy solver action without refusal.
        actions = np.where(play > 0, 3, np.where(disc > 0, 4, masks.argmax(axis=1))).astype(
            np.int64
        )
        cm = np.where(play > 0, play, np.where(disc > 0, disc, 0)).astype(np.uint32)
        rew_vals, done_vals, _infos = env.step_batch_with_cards_i64(
            actions, cm, obs, masks, full_infos=False
        )
        self.assertTrue(np.all(np.asarray(rew_vals) == 0.0))
        self.assertEqual(env.card_mask_attempts(), int(np.count_nonzero(cm)))
        self.assertEqual(env.card_mask_fallbacks(), 0)
        fallback_seen = False
        for _ in range(30):
            env.write_solver_card_masks_into(play, disc)
            if np.any(play | disc):
                fresh_actions = np.where(
                    play > 0, 3, np.where(disc > 0, 4, masks.argmax(axis=1))
                ).astype(np.int64)
                fresh_cm = np.where(play > 0, 0x3F, 0).astype(np.uint32)
                env.step_batch_with_cards_i64(
                    fresh_actions, fresh_cm, obs, masks, full_infos=False
                )
                fallback_seen = True
                break
            acts = masks.argmax(axis=1).astype(np.int64)
            env.step_batch_with_cards_i64(
                acts, np.zeros(n, dtype=np.uint32), obs, masks, full_infos=False
            )
        self.assertTrue(fallback_seen)
        self.assertGreater(env.card_mask_fallbacks(), 0)
        # Token zero-copy variant with cards is available for BC data collection.
        env.write_solver_card_masks_into(play, disc)
        infos = env.step_batch_zero_copy_tokens_with_cards(
            actions,
            np.zeros(n, dtype=np.uint32),
            obs,
            masks,
            rew,
            dones,
            g,
            grp,
            cat.reshape(n, -1),
            pad,
            full_infos=True,
        )
        self.assertEqual(len(infos), n)
        self.assertIn("refused", infos[0])

    def test_native_write_combat_candidates_vec_and_arena(self) -> None:
        import numpy as np

        from balatro_fsd._native import NativeEvalArena, NativeHybridVecEnv
        from balatro_fsd.training.encoder import HYBRID_OBS_DIM
        from balatro_fsd.training.token_encoder import ENTITY_SLOTS
        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        k_play, k_disc = 8, 4
        play_dim, disc_dim = 12, 8
        m = 36
        n = 4
        env = NativeHybridVecEnv(
            n_envs=n,
            n_threads=2,
            stake=1,
            seed_prefix="CAND_TEST_",
            max_steps=100,
            reward_mode="pure_win",
            num_macro_actions=m,
            stop_on_win=True,
        )
        obs = np.empty((n, HYBRID_OBS_DIM), dtype=np.float32)
        masks = np.empty((n, m), dtype=np.uint8)
        g = np.empty((n, GLOBAL_TOKEN_DIM), dtype=np.float32)
        grp = np.empty((n, GROUP_FLAT_DIM), dtype=np.float32)
        cat = np.empty((n, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8)
        pf = np.empty((n, k_play * play_dim), dtype=np.float32)
        pm = np.empty((n, k_play), dtype=np.uint32)
        pv = np.empty((n, k_play), dtype=np.uint8)
        df = np.empty((n, k_disc * disc_dim), dtype=np.float32)
        dm = np.empty((n, k_disc), dtype=np.uint32)
        dv = np.empty((n, k_disc), dtype=np.uint8)
        play_solver = np.empty((n,), dtype=np.uint32)
        disc_solver = np.empty((n,), dtype=np.uint32)
        env.reset_all_tokens_into(obs, masks, g, grp, cat.reshape(n, -1), pad)

        def write_cands() -> None:
            env.write_combat_candidates_into(pf, pm, pv, df, dm, dv)
            env.write_solver_card_masks_into(play_solver, disc_solver)

        # Fresh runs start in BlindSelect (non-SelectingHand): all candidates are zero.
        write_cands()
        self.assertTrue(np.all(pm == 0) and np.all(pv == 0))
        self.assertTrue(np.all(dm == 0) and np.all(dv == 0))
        self.assertTrue(np.all(pf == 0.0) and np.all(df == 0.0))

        selected = False
        for _ in range(12):
            write_cands()
            if np.any(pm[:, 0]):
                selected = True
                break
            acts = masks.argmax(axis=1).astype(np.int64)
            env.step_batch_with_cards_i64(
                acts, np.zeros(n, dtype=np.uint32), obs, masks, full_infos=False
            )
        self.assertTrue(selected)
        self.assertTrue(np.array_equal(pm[:, 0], play_solver))
        self.assertTrue(np.array_equal(dm[:, 0], disc_solver))
        for row in range(n):
            for k in range(k_play):
                if pv[row, k]:
                    self.assertNotEqual(int(pm[row, k]), 0)
                    self.assertEqual(float(pf[row].reshape(k_play, play_dim)[k, 11]), 1.0)
                    for f in pf[row].reshape(k_play, play_dim)[k, :11]:
                        self.assertTrue(np.isfinite(float(f)))
                else:
                    self.assertEqual(int(pm[row, k]), 0)
                    self.assertTrue(
                        np.all(pf[row].reshape(k_play, play_dim)[k] == 0.0)
                    )
            for k in range(k_disc):
                if dv[row, k]:
                    self.assertNotEqual(int(dm[row, k]), 0)
                    self.assertEqual(float(df[row].reshape(k_disc, disc_dim)[k, 7]), 1.0)
                else:
                    self.assertEqual(int(dm[row, k]), 0)
                    self.assertTrue(
                        np.all(df[row].reshape(k_disc, disc_dim)[k] == 0.0)
                    )
        # Invalid buffer lengths are rejected.
        with self.assertRaises(ValueError):
            env.write_combat_candidates_into(pf[:2], pm, pv, df, dm, dv)

        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="CAND_ARENA_",
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=100,
            num_macro_actions=m,
            stop_on_win=True,
        )
        a_obs = np.empty((1, HYBRID_OBS_DIM), dtype=np.float32)
        a_masks = np.empty((1, m), dtype=np.uint8)
        a_g = np.empty((1, GLOBAL_TOKEN_DIM), dtype=np.float32)
        a_grp = np.empty((1, GROUP_FLAT_DIM), dtype=np.float32)
        a_cat = np.empty((1, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        a_pad = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
        a_pf = np.empty((1, k_play * play_dim), dtype=np.float32)
        a_pm = np.empty((1, k_play), dtype=np.uint32)
        a_pv = np.empty((1, k_play), dtype=np.uint8)
        a_df = np.empty((1, k_disc * disc_dim), dtype=np.float32)
        a_dm = np.empty((1, k_disc), dtype=np.uint32)
        a_dv = np.empty((1, k_disc), dtype=np.uint8)
        a_ps = np.empty((1,), dtype=np.uint32)
        a_ds = np.empty((1,), dtype=np.uint32)
        arena.write_batch_into(a_obs, a_masks)
        # Fresh arena slot starts in BlindSelect (non-SelectingHand).
        arena.write_combat_candidates_into(a_pf, a_pm, a_pv, a_df, a_dm, a_dv)
        self.assertTrue(np.all(a_pm == 0) and np.all(a_pv == 0))
        self.assertTrue(np.all(a_dm == 0) and np.all(a_dv == 0))
        arena.write_token_batch_into(a_g, a_grp, a_cat, a_pad)
        for _ in range(12):
            if int(a_g[0, :6].argmax()) == 1:
                break
            arena.step_batch_with_cards_i64(
                np.asarray([int(a_masks[0].argmax())], dtype=np.int64),
                np.asarray([0], dtype=np.uint32),
            )
            arena.write_batch_into(a_obs, a_masks)
            arena.write_token_batch_into(a_g, a_grp, a_cat, a_pad)
        self.assertEqual(int(a_g[0, :6].argmax()), 1)
        arena.write_combat_candidates_into(a_pf, a_pm, a_pv, a_df, a_dm, a_dv)
        arena.write_solver_card_masks_into(a_ps, a_ds)
        self.assertEqual(int(a_pm[0, 0]), int(a_ps[0]))
        self.assertEqual(int(a_dm[0, 0]), int(a_ds[0]))
        self.assertGreater(int(a_pm[0, 0] | a_dm[0, 0]), 0)

    def test_native_eval_arena_step_batch_with_cards_metrics(self) -> None:
        import json

        import numpy as np

        from balatro_fsd._native import NativeEvalArena
        from balatro_fsd.training.encoder import HYBRID_OBS_DIM
        from balatro_fsd.training.token_encoder import ENTITY_SLOTS
        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        m = 36
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="CARDMASK_ARENA_",
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=100,
            num_macro_actions=m,
            stop_on_win=True,
        )
        obs = np.empty((1, HYBRID_OBS_DIM), dtype=np.float32)
        masks = np.empty((1, m), dtype=np.uint8)
        g = np.empty((1, GLOBAL_TOKEN_DIM), dtype=np.float32)
        grp = np.empty((1, GROUP_FLAT_DIM), dtype=np.float32)
        cat = np.empty((1, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
        play = np.empty((1,), dtype=np.uint32)
        disc = np.empty((1,), dtype=np.uint32)
        arena.write_batch_into(obs, masks)
        for _ in range(12):
            arena.write_token_batch_into(g, grp, cat, pad)
            if int(g[0, :6].argmax()) == 1:
                break
            arena.step_batch_with_cards_i64(
                np.asarray([int(masks[0].argmax())], dtype=np.int64),
                np.asarray([0], dtype=np.uint32),
            )
        arena.write_solver_card_masks_into(play, disc)
        self.assertGreater(int(play[0] | disc[0]), 0)
        macro = 3 if int(play[0]) else 4
        mask = int(play[0] if macro == 3 else disc[0])
        arena.step_batch_with_cards_i64(
            np.asarray([macro], dtype=np.int64), np.asarray([mask], dtype=np.uint32)
        )
        summary = json.loads(arena.summary_json())
        self.assertEqual(summary.get("card_mask_attempts"), 1)
        self.assertEqual(summary.get("card_mask_fallbacks"), 0)

    def test_native_hybrid_vec_env_optimize_order_flag(self) -> None:
        import numpy as np

        from balatro_fsd._native import NativeHybridVecEnv
        from balatro_fsd.training.encoder import HYBRID_OBS_DIM
        from balatro_fsd.training.token_encoder import ENTITY_SLOTS
        from balatro_fsd.training.token_online import (
            GLOBAL_TOKEN_DIM,
            GROUP_FLAT_DIM,
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )

        n, m = 2, 36
        env = NativeHybridVecEnv(
            n_envs=n,
            n_threads=2,
            stake=1,
            seed_prefix="ORDER_OPT_TEST_",
            max_steps=60,
            reward_mode="convex_progress_win",
            num_macro_actions=m,
            stop_on_win=True,
            optimize_order=True,
        )
        obs = np.empty((n, HYBRID_OBS_DIM), dtype=np.float32)
        masks = np.empty((n, m), dtype=np.uint8)
        g = np.empty((n, GLOBAL_TOKEN_DIM), dtype=np.float32)
        grp = np.empty((n, GROUP_FLAT_DIM), dtype=np.float32)
        cat = np.empty((n, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
        pad = np.empty((n, TOKEN_SEQ_LEN), dtype=np.uint8)
        play = np.empty((n,), dtype=np.uint32)
        disc = np.empty((n,), dtype=np.uint32)
        env.reset_all_tokens_into(obs, masks, g, grp, cat.reshape(n, -1), pad)

        refused = 0
        ended = 0
        saw_play = False
        for _ in range(120):
            env.write_solver_card_masks_into(play, disc)
            actions = masks.argmax(axis=1).astype(np.int64)
            card_masks = np.zeros(n, dtype=np.uint32)
            for i in range(n):
                if int(play[i]) != 0:
                    actions[i] = 3
                    card_masks[i] = int(play[i])
                    saw_play = True
                elif int(disc[i]) != 0:
                    actions[i] = 4
                    card_masks[i] = int(disc[i])
            _rews, dones, infos = env.step_batch_with_cards_i64(
                actions, card_masks, obs, masks, full_infos=False
            )
            ended += int(np.count_nonzero(dones))
            for info in infos:
                if bool(info.get("refused", False)):
                    refused += 1
            if ended >= 2 and saw_play:
                break
        self.assertTrue(saw_play)
        self.assertEqual(refused, 0)
        self.assertGreater(ended, 0)
        self.assertEqual(env.card_mask_fallbacks(), 0)

    def test_fresh_token_config_is_4l_v7_macro_only(self) -> None:
        import torch

        mod = _load_train_module()
        cfg = mod.fresh_token_config()
        self.assertEqual(cfg["num_layers"], 4)
        self.assertEqual(cfg["d_model"], 256)
        self.assertFalse(cfg["enable_subset_scorer"])
        torch.manual_seed(0)
        model, cfg2, stats, vm, vs, online = mod.init_fresh_token_model(
            device=torch.device("cpu")
        )
        self.assertEqual(int(cfg2["num_layers"]), 4)
        self.assertEqual(len(model.encoder.layers), 4)
        self.assertFalse(model.enable_subset_scorer)
        self.assertEqual(stats.get("init"), "fresh_random")
        self.assertEqual((vm, vs), (0.0, 1.0))
        self.assertEqual(online, {})


if __name__ == "__main__":
    unittest.main()
