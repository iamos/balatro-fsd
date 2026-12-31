"""Python <-> Rust _native live physics parity, routing, and latency tests.

Tests 1 & 2 automatically skip until `balatro_fsd._native` is rebuilt with
`encode_live_frame_from_player_view_json`. Test 3 runs immediately on CPU and verifies
zero double-computation routing, explicit fallback warnings, and delegation across
`rl_policy.py`, `scripts/run_balatrobot_agent.py`, and `amber_acorn_tracker.py`.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import statistics
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from balatro_fsd.live.amber_acorn_tracker import AmberAcornTracker
from balatro_fsd.schema import OperationMode
from balatro_fsd.strategy import rl_policy
from balatro_fsd.strategy.combat_physics import (
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
    build_discard_subsets_py,
    build_play_subsets_py,
    build_physics_summary_py,
    compute_physics_probe_py,
    estimate_boss_impact_py,
)
from balatro_fsd.training.encoder import GLOBAL_DIM, encode_hybrid_obs_and_mask
from balatro_fsd.training.obs_versions import (
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    global_token_dim_for_version,
    group_flat_offsets_for_version,
)
from balatro_fsd.training.token_encoder import encode_entity_tokens
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
)


def _has_native_live_pv() -> bool:
    try:
        from balatro_fsd import _native
    except Exception:
        return False
    return callable(getattr(_native, "encode_live_frame_from_player_view_json", None))


def _load_agent_module():
    agent_path = (
        Path(__file__).resolve().parents[2] / "scripts" / "run_balatrobot_agent.py"
    )
    spec = importlib.util.spec_from_file_location("_test_live_agent_mod", agent_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_pv_frame(obs_version: str = "v11_zero_drop_p2") -> dict:
    g_dim = global_token_dim_for_version(obs_version)
    grp_dim = group_flat_offsets_for_version(obs_version)[-1]
    n_slots = sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS)
    return {
        "obs_version": obs_version,
        "has_live_game": True,
        "global": [0.1] * g_dim,
        "group_feats": [0.2] * grp_dim,
        "cat_ids": [0] * (n_slots * 7),
        "pad_mask": [False] + [True] * n_slots,
        "truncation": [0] * len(TOKEN_GROUPS),
        "physics_summary": [0.0] * 64,
        "physics_summary_version": 2,
        "boss_impact": {
            "boss_score_ratio": 1.0,
            "boss_expected_hands_ratio": 0.0,
        },
        "action_mask": [i == 3 for i in range(36)],
        "pointer_mask": {
            "action_type_mask": (1 << 3),
            "entity_mask": [0] * POINTER_NUM_ACTION_TYPES,
            "card_active": [0] * 9,
            "card_min": [0] * 9,
            "card_max": [0] * 9,
            "card_allowed_mask": [0] * 9,
            "card_forced_mask": [0] * 9,
        },
        "play_subsets": {
            "masks": [1],
            "feats": [[0.5] * SUBSET_FEAT_DIM],
            "count": 1,
            "summary": {
                "total_subsets": 1,
                "clearing_subsets": 0,
                "best_score": 42.0,
                "best_chips": 21.0,
                "best_mult": 2.0,
                "best_ht_id": 11,
                "best_len": 1,
                "best_scoring_count": 1,
            },
        },
        "disc_subsets": {
            "masks": [1],
            "feats": [[0.1] * SUBSET_FEAT_DIM],
            "count": 1,
        },
        "combat": {
            "expected_score": 42.0,
            "clears_blind": False,
            "hand_type": "High Card",
            "best_discard_ev": 0.0,
            "discard_upgrade_prob": 0.0,
            "best_chips": 21.0,
            "best_mult": 2.0,
        },
        "joker_reorder": None,
        "snapshot": {"phase": "selecting_hand"},
        "mask": {"can_play_hand": True},
    }


class _DummyPointerModel:
    def __init__(self, obs_version: str = "v11_zero_drop_p2") -> None:
        self.obs_version = obs_version
        self.global_token_dim = global_token_dim_for_version(obs_version)
        self.token_groups = TOKEN_GROUPS
        self.token_seq_len = 1 + sum(GROUP_MAX_SLOTS[g] for g in TOKEN_GROUPS)
        offsets = group_flat_offsets_for_version(obs_version)
        self.group_dims = {
            name: (offsets[i + 1] - offsets[i]) // GROUP_MAX_SLOTS[name]
            for i, name in enumerate(TOKEN_GROUPS)
        }
        self.policy_head_mode = "pointer_v1"
        self.enable_subset_scorer = True
        self.use_physics_skip = True
        self.physics_skip_dim = 64
        self.physics_summary_version = 2
        self.last_kwargs: dict = {}

    def __call__(self, g_t, groups_t, cat_t, pad_t, **kwargs):
        self.last_kwargs = dict(kwargs)
        logits = torch.full((1, POINTER_NUM_ACTION_TYPES), -5.0, dtype=torch.float32)
        logits[0, 3] = 2.0
        return {
            "policy_logits": logits,
            "pointer_entity_logits": torch.zeros(
                (1, POINTER_NUM_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
                dtype=torch.float32,
            ),
            "play_subset_logits": torch.ones((1, SUBSET_MAX), dtype=torch.float32),
            "disc_subset_logits": torch.ones((1, SUBSET_MAX), dtype=torch.float32),
            "p_win_logit": torch.zeros((1,), dtype=torch.float32),
            "ante_pred": torch.ones((1,), dtype=torch.float32),
        }


def _make_stub_policy(obs_version: str = "v11_zero_drop_p2") -> rl_policy.TokenTransformerPolicy:
    policy = object.__new__(rl_policy.TokenTransformerPolicy)
    policy.device = torch.device("cpu")
    policy.model = _DummyPointerModel(obs_version)
    policy.config = {"obs_version": obs_version}
    policy.used_ema = False
    policy.use_ema_requested = False
    policy.obs_version = obs_version
    policy.global_token_dim = global_token_dim_for_version(obs_version)
    policy.policy_head_mode = "pointer_v1"
    policy.enable_subset_scorer = True
    policy.critic_mode = ""
    policy.use_physics_skip = True
    policy.physics_skip_dim = 64
    policy.physics_summary_version = 2
    policy.use_nonlinear_physics_skip = False
    policy.use_context_conditioned_physics_skip = False
    policy.use_aux_survival_head = False
    policy.use_p_win_head = False
    policy.use_mean_pool_readout_skip = False
    policy.use_l2_readout_skip = False
    policy.use_dual_privileged_critic = False
    policy.last_card_target_info = {}
    policy.last_reroll_guard_info = {}
    policy.last_timing_info = {}
    policy.use_native_live_frame_json = True
    policy.last_native_live_frame_used = False
    policy.live_physics_backend = "python_fallback"
    policy.live_physics_fallback_reason = ""
    policy.rerolls_this_shop = 0
    policy._last_phase = ""
    policy._last_shop_key = None
    return policy


class TestRustNativeLivePhysicsParity(unittest.TestCase):
    @unittest.skipUnless(
        _has_native_live_pv(),
        "requires rebuilt _native with encode_live_frame_from_player_view_json",
    )
    def test_1_eval_arena_100_snapshots_bit_parity(self) -> None:
        from balatro_fsd import _native

        obs_version = "v11_zero_drop_p2"
        g_dim = global_token_dim_for_version(obs_version)
        grp_dim = group_flat_offsets_for_version(obs_version)[-1]
        n_entity_slots = sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS)
        seq_len = 1 + n_entity_slots
        cat_stride = n_entity_slots * 7
        ps_dim = int(getattr(_native, "PHYSICS_SUMMARY_DIM", 64))
        max_slots = 32
        arena = _native.NativeEvalArena(
            n_games=64,
            seed_prefix="PARITY_LIVE_",
            stake=8,
            n_slots=max_slots,
            n_threads=4,
            obs_version=obs_version,
        )
        global_f = np.empty((max_slots, g_dim), dtype=np.float32)
        group_f = np.empty((max_slots, grp_dim), dtype=np.float32)
        cat_f = np.empty((max_slots, cat_stride), dtype=np.int64)
        pad_f = np.empty((max_slots, seq_len), dtype=np.uint8)
        ps_f = np.empty((max_slots, ps_dim), dtype=np.float32)
        at_mask_f = np.empty((max_slots,), dtype=np.uint32)
        ent_mask_f = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        card_active_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_min_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_max_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_allowed_f = np.empty((max_slots, 9), dtype=np.uint32)
        card_forced_f = np.empty((max_slots, 9), dtype=np.uint32)
        checked = 0
        max_global_diff = 0.0
        max_group_diff = 0.0
        max_ps_diff = 0.0
        max_cat_diff = 0
        try:
            for _step in range(16):
                if arena.is_done:
                    break
                n_active = int(arena.active_count)
                if n_active <= 0:
                    break
                arena.write_token_batch_into(global_f, group_f, cat_f, pad_f)
                arena.write_physics_summary_into(ps_f)
                arena.write_pointer_mask_batch_into(
                    at_mask_f,
                    ent_mask_f,
                    card_active_f,
                    card_min_f,
                    card_max_f,
                    card_allowed_f,
                    card_forced_f,
                )
                for row in range(n_active):
                    if checked >= 120:
                        break
                    pv_json = arena.capture_public_snapshot_json(row)
                    got = json.loads(
                        _native.encode_live_frame_from_player_view_json(
                            pv_json,
                            obs_version=obs_version,
                            include_joker_reorder=False,
                            include_physics_probe=True,
                        )
                    )
                    g_ref = global_f[row]
                    g_got = np.asarray(got["global"], dtype=np.float32)
                    self.assertEqual(g_ref.shape, g_got.shape)
                    max_global_diff = max(
                        max_global_diff, float(np.max(np.abs(g_ref - g_got)))
                    )
                    grp_ref = group_f[row]
                    grp_got = np.asarray(got["group_feats"], dtype=np.float32)
                    self.assertEqual(grp_ref.shape, grp_got.shape)
                    max_group_diff = max(
                        max_group_diff, float(np.max(np.abs(grp_ref - grp_got)))
                    )
                    ps_ref = ps_f[row]
                    ps_got = np.asarray(got["physics_summary"], dtype=np.float32)
                    self.assertEqual(ps_ref.shape, ps_got.shape)
                    max_ps_diff = max(
                        max_ps_diff, float(np.max(np.abs(ps_ref - ps_got)))
                    )
                    cat_ref = cat_f[row]
                    cat_got = np.asarray(got["cat_ids"], dtype=np.int64)
                    self.assertEqual(cat_ref.shape, cat_got.shape)
                    max_cat_diff = max(
                        max_cat_diff, int(np.max(np.abs(cat_ref - cat_got)))
                    )
                    np.testing.assert_array_equal(
                        pad_f[row].astype(bool),
                        np.asarray(got["pad_mask"], dtype=bool),
                    )
                    checked += 1
                if checked >= 120:
                    break
                act_types = np.zeros((n_active,), dtype=np.uint8)
                ent_slots = np.zeros((n_active,), dtype=np.uint8)
                card_masks = np.zeros((n_active,), dtype=np.uint32)
                tgt_masks = np.zeros((n_active,), dtype=np.uint32)
                for row in range(n_active):
                    m = int(at_mask_f[row])
                    at = (m & -m).bit_length() - 1 if m else 0
                    act_types[row] = at
                    em = int(ent_mask_f[row, at]) if 0 <= at < POINTER_NUM_ACTION_TYPES else 0
                    es = (em & -em).bit_length() - 1 if em else 0
                    ent_slots[row] = es
                arena.step_batch_pointer(act_types, ent_slots, card_masks, tgt_masks)
        finally:
            del arena
        print(
            f"[live_physics_parity] checked={checked} "
            f"max_global_diff={max_global_diff} max_group_diff={max_group_diff} "
            f"max_ps_diff={max_ps_diff} max_cat_diff={max_cat_diff}"
        )
        self.assertGreaterEqual(checked, 100)
        # Note: JSON float round-trip in serde_json is shortest-exact; expect 0.0.
        self.assertEqual(max_global_diff, 0.0)
        self.assertEqual(max_group_diff, 0.0)
        self.assertEqual(max_ps_diff, 0.0)
        self.assertEqual(max_cat_diff, 0)

    @unittest.skipUnless(
        _has_native_live_pv(),
        "requires rebuilt _native with encode_live_frame_from_player_view_json",
    )
    def test_2_single_step_latency_python_vs_rust_native(self) -> None:
        from balatro_fsd import _native

        obs_version = "v11_zero_drop_p2"
        max_slots = 4
        arena = _native.NativeEvalArena(
            n_games=8,
            seed_prefix="LAT_LIVE_",
            stake=8,
            n_slots=max_slots,
            n_threads=2,
            obs_version=obs_version,
        )
        at_mask_f = np.empty((max_slots,), dtype=np.uint32)
        ent_mask_f = np.empty((max_slots, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        card_active_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_min_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_max_f = np.empty((max_slots, 9), dtype=np.uint8)
        card_allowed_f = np.empty((max_slots, 9), dtype=np.uint32)
        card_forced_f = np.empty((max_slots, 9), dtype=np.uint32)
        # Advance to SelectingHand.
        pv_json = ""
        sample: dict = {}
        for _ in range(12):
            if arena.is_done:
                break
            n_active = int(arena.active_count)
            pv_json = arena.capture_public_snapshot_json(0)
            sample = json.loads(
                _native.encode_live_frame_from_player_view_json(
                    pv_json, obs_version=obs_version
                )
            )
            if sample.get("snapshot", {}).get("phase") == "selecting_hand":
                break
            arena.write_pointer_mask_batch_into(
                at_mask_f,
                ent_mask_f,
                card_active_f,
                card_min_f,
                card_max_f,
                card_allowed_f,
                card_forced_f,
            )
            act_types = np.zeros((n_active,), dtype=np.uint8)
            ent_slots = np.zeros((n_active,), dtype=np.uint8)
            card_masks = np.zeros((n_active,), dtype=np.uint32)
            tgt_masks = np.zeros((n_active,), dtype=np.uint32)
            for row in range(n_active):
                m = int(at_mask_f[row])
                at = (m & -m).bit_length() - 1 if m else 0
                act_types[row] = at
                em = int(ent_mask_f[row, at]) if 0 <= at < POINTER_NUM_ACTION_TYPES else 0
                es = (em & -em).bit_length() - 1 if em else 0
                ent_slots[row] = es
            arena.step_batch_pointer(act_types, ent_slots, card_masks, tgt_masks)
        snap = sample["snapshot"]
        mask = sample["mask"]

        n_iters = 50
        py_ms: list[float] = []
        rs_ms: list[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            hint, detail = compute_physics_probe_py(snap, mask)
            ps = build_play_subsets_py(snap, mask)
            _ds = build_discard_subsets_py(snap, mask)
            boss, boss_detail = estimate_boss_impact_py(snap)
            obs, _am = encode_hybrid_obs_and_mask(snap, mask, ps.get("combat"))
            _tok = encode_entity_tokens(
                snap,
                global_feats=obs[:GLOBAL_DIM],
                combat=ps.get("combat"),
                boss_impact=boss,
                physics=hint,
                obs_version=obs_version,
            )
            _sum = build_physics_summary_py(
                snap, ps.get("combat"), ps.get("summary"), boss_detail, probe_detail=detail
            )
            py_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            _ = _native.encode_live_frame_from_player_view_json(
                pv_json,
                obs_version=obs_version,
                include_joker_reorder=False,
                include_physics_probe=True,
            )
            rs_ms.append((time.perf_counter() - t1) * 1000.0)

        print(
            f"[live_physics_bench] python mean={statistics.mean(py_ms):.2f}ms "
            f"p50={statistics.median(py_ms):.2f}ms p95={np.percentile(py_ms, 95):.2f}ms | "
            f"rust_native mean={statistics.mean(rs_ms):.2f}ms "
            f"p50={statistics.median(rs_ms):.2f}ms p95={np.percentile(rs_ms, 95):.2f}ms"
        )
        self.assertGreater(len(rs_ms), 0)

    def test_3_routing_defaults_skip_python_and_warn_on_fallback(self) -> None:
        # 1. Defaults flipped to True.
        init_sig = inspect.signature(rl_policy.TokenTransformerPolicy.__init__)
        self.assertIs(init_sig.parameters["use_native_live_frame_json"].default, True)
        fn_sig = inspect.signature(rl_policy.encode_live_frame_json_native)
        self.assertIs(fn_sig.parameters["enabled"].default, True)

        policy = _make_stub_policy("v11_zero_drop_p2")
        fake_frame = _make_fake_pv_frame("v11_zero_drop_p2")
        snap = {
            "phase": "selecting_hand",
            "ante": 1,
            "round": 1,
            "hands_left": 4,
            "discards_left": 3,
            "chips": 0.0,
            "blind_chips": 300.0,
            "hand": [{"index": 0, "sort_id": 1, "rank": "Ace", "suit": "Spades"}],
            "jokers": [],
            "consumables": [],
            "shop_items": [],
            "shop_vouchers": [],
            "shop_boosters": [],
            "pack_cards": [],
        }
        mask = {"can_play_hand": True, "can_discard": True}
        pv = {"format": "jackdaw.player_view/1", "phase": "selecting_hand"}

        # 2. Native success skips ALL Python physics & token encoding.
        with (
            mock.patch.object(
                rl_policy,
                "_resolve_native_encode_live_frame_from_player_view_json",
                return_value=lambda *_a, **_kw: json.dumps(fake_frame),
            ),
            mock.patch.object(rl_policy, "compute_physics_probe_py") as m_probe,
            mock.patch.object(rl_policy, "build_play_subsets_py") as m_play,
            mock.patch.object(rl_policy, "build_discard_subsets_py") as m_disc,
            mock.patch.object(rl_policy, "encode_hybrid_obs_and_mask") as m_obs,
            mock.patch.object(rl_policy, "encode_entity_tokens") as m_tok,
            mock.patch.object(rl_policy, "estimate_boss_impact_py") as m_boss,
            mock.patch.object(rl_policy, "_pointer_legal_masks") as m_pm,
            mock.patch.object(rl_policy, "build_pointer_card_metadata") as m_cm,
        ):
            decision = policy.decide(snap, mask, mode=OperationMode.FSD, player_view=pv)
            self.assertEqual(policy.live_physics_backend, "rust_native")
            self.assertEqual(policy.live_physics_fallback_reason, "")
            self.assertTrue(policy.last_native_live_frame_used)
            self.assertIsNotNone(decision.action)
            m_probe.assert_not_called()
            m_play.assert_not_called()
            m_disc.assert_not_called()
            m_obs.assert_not_called()
            m_tok.assert_not_called()
            m_boss.assert_not_called()
            m_pm.assert_not_called()
            m_cm.assert_not_called()
            self.assertIn("physics_summary", policy.model.last_kwargs)
            self.assertIn("play_masks", policy.model.last_kwargs)
            self.assertIn("disc_masks", policy.model.last_kwargs)

        # 3. Native exception logs explicit WARNING and falls back cleanly.
        def _boom(*_a, **_kw):
            raise RuntimeError("simulated rust failure")

        with (
            self.assertLogs(rl_policy._LOGGER.name, level="WARNING") as cm,
            mock.patch.object(
                rl_policy,
                "_resolve_native_encode_live_frame_from_player_view_json",
                return_value=_boom,
            ),
            mock.patch.object(
                rl_policy, "compute_physics_probe_py", return_value=({}, {})
            ) as m_probe_fb,
            mock.patch.object(
                rl_policy,
                "build_play_subsets_py",
                return_value={
                    "masks": [1],
                    "feats": [[0.0] * SUBSET_FEAT_DIM],
                    "count": 1,
                    "summary": {},
                    "combat": {"expected_score": 1.0, "hand_type": "High Card"},
                },
            ),
            mock.patch.object(
                rl_policy,
                "build_discard_subsets_py",
                return_value={"masks": [], "feats": [], "count": 0},
            ),
        ):
            _ = policy.decide(snap, mask, mode=OperationMode.FSD, player_view=pv)
            self.assertEqual(policy.live_physics_backend, "python_fallback")
            self.assertIn("native_error:RuntimeError", policy.live_physics_fallback_reason)
            m_probe_fb.assert_called_once()
        self.assertTrue(any("simulated rust failure" in msg for msg in cm.output))

        # 4. run_balatrobot_agent.py delegation tests.
        agent_mod = _load_agent_module()
        fake_native = types.SimpleNamespace(
            encode_live_frame_from_player_view_json=lambda *_a, **_kw: "{}",
            build_play_subsets_from_player_view_json=lambda _pv, strip_jokers=False: json.dumps(
                {
                    "combat": {
                        "best_chips": 55.0 if strip_jokers else 99.0,
                        "best_mult": 7.0,
                        "hand_type": "Pair",
                    }
                }
            ),
            score_hand_subset_from_player_view_json=lambda _pv, _idx, strip_jokers=False: json.dumps(
                {
                    "score": 1234.0,
                    "chips": 123.4,
                    "mult": 10.0,
                    "hand_type": "Flush",
                    "scoring_count": 5,
                    "debuffed": False,
                }
            ),
        )
        import balatro_fsd

        with (
            mock.patch.dict(sys.modules, {"balatro_fsd._native": fake_native}),
            mock.patch.object(balatro_fsd, "_native", fake_native, create=True),
        ):
            self.assertTrue(agent_mod._has_native_player_view_live_frame(policy))
            with mock.patch(
                "balatro_fsd.strategy.combat_physics.build_play_subsets_py"
            ) as m_py_ps:
                chips, mult = agent_mod._arithmetic_base_hand_stats(
                    snap, player_view=pv
                )
                self.assertEqual((chips, mult), (55.0, 7.0))
                m_py_ps.assert_not_called()
            with mock.patch.object(agent_mod, "evaluate_hand_subset") as m_py_eval:
                est = agent_mod._chosen_play_hand_estimate(
                    snap, ["PlayHand", [0, 1]], fallback=0.0, player_view=pv
                )
                self.assertEqual(est, 1234.0)
                m_py_eval.assert_not_called()

            # 5. AmberAcornTracker delegation tests.
            with mock.patch(
                "balatro_fsd.strategy.combat_physics.evaluate_hand_subset"
            ) as m_aa_eval:
                res = AmberAcornTracker._base_hand_stats_for_indices(
                    snap, [0, 1], player_view=pv
                )
                self.assertEqual(res, (123.4, 10.0, "Flush", 5))
                m_aa_eval.assert_not_called()
            with mock.patch(
                "balatro_fsd.strategy.combat_physics.build_play_subsets_py"
            ) as m_aa_ps:
                res2 = AmberAcornTracker._base_hand_stats(snap, player_view=pv)
                self.assertEqual(res2, (55.0, 7.0, "Pair", 1))
                m_aa_ps.assert_not_called()


if __name__ == "__main__":
    unittest.main()
