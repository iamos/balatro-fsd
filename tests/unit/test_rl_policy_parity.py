"""CPU-only 0-ULP parity, pure-Python physics, and White Stake rollout tests for rl_policy.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO / "tests" / "fixtures"
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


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


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _make_hand_card(idx: int, rank: str, suit: str, base_chips: float) -> dict[str, Any]:
    return {
        "index": idx,
        "sort_id": idx + 1,
        "rank": rank,
        "suit": suit,
        "enhancement": None,
        "edition": None,
        "seal": None,
        "debuffed": False,
        "forced_selection": False,
        "base_chips": base_chips,
    }


def _make_selecting_snapshot(
    cards: list[tuple[str, str, float]], *, blind_chips: float = 300.0
) -> tuple[dict[str, Any], dict[str, Any]]:
    fx = _load_fixture("selecting_hand")
    snap = copy.deepcopy(fx["snapshot"])
    mask = copy.deepcopy(fx["mask"])
    snap["back"] = "b_red"
    snap["stake"] = 1
    snap["ante"] = 1
    snap["round"] = 1
    snap["chips"] = 0.0
    snap["blind_chips"] = blind_chips
    snap["hands_left"] = 4
    snap["discards_left"] = 4
    snap["hand"] = [_make_hand_card(i, r, s, bc) for i, (r, s, bc) in enumerate(cards)]
    mask["hand_size"] = len(cards)
    mask["can_play_hand"] = True
    mask["can_discard"] = True
    mask["forced_hand_indices"] = []
    return snap, mask


class PurePythonCombatPhysicsTest(unittest.TestCase):
    def test_hand_classification_and_scoring(self) -> None:
        from balatro_fsd.strategy.combat_physics import (
            build_discard_subsets_py,
            build_physics_summary_py,
            build_play_subsets_py,
            estimate_boss_impact_py,
            evaluate_hand_subset,
        )

        # Flush of Clubs (A, K, Q, 10, 9 -> base 35+51=86 chips * 4 mult = 344)
        snap, mask = _make_selecting_snapshot(
            [
                ("Ace", "Clubs", 11.0),
                ("King", "Clubs", 10.0),
                ("Queen", "Clubs", 10.0),
                ("10", "Clubs", 10.0),
                ("9", "Clubs", 9.0),
                ("2", "Hearts", 2.0),
                ("3", "Diamonds", 3.0),
                ("4", "Spades", 4.0),
            ]
        )
        score, htype, scnt, chips, mult = evaluate_hand_subset(snap, [0, 1, 2, 3, 4])
        self.assertEqual(htype, "Flush")
        self.assertEqual(scnt, 5)
        self.assertEqual(chips, 85.0)
        self.assertEqual(mult, 4.0)
        self.assertEqual(score, 340.0)

        # Ace-low Straight (A-2-3-4-5)
        snap_st, _ = _make_selecting_snapshot(
            [
                ("Ace", "Hearts", 11.0),
                ("2", "Clubs", 2.0),
                ("3", "Diamonds", 3.0),
                ("4", "Spades", 4.0),
                ("5", "Hearts", 5.0),
            ]
        )
        score_st, htype_st, scnt_st, _, _ = evaluate_hand_subset(snap_st, [0, 1, 2, 3, 4])
        self.assertEqual(htype_st, "Straight")
        self.assertEqual(scnt_st, 5)
        self.assertEqual(score_st, (30.0 + 25.0) * 4.0)

        ps_out = build_play_subsets_py(snap, mask)
        self.assertEqual(ps_out["count"], 218)  # sum_{k=1..5} C(8, k)
        self.assertEqual(ps_out["combat"]["hand_type"], "Flush")
        self.assertTrue(ps_out["combat"]["clears_blind"])
        self.assertEqual(ps_out["combat"]["expected_score"], 340.0)

        ds_out = build_discard_subsets_py(snap, mask)
        self.assertEqual(ds_out["count"], 218)

        _bi, bd = estimate_boss_impact_py(snap)
        phys = build_physics_summary_py(snap, ps_out["combat"], ps_out["summary"], bd)
        self.assertEqual(len(phys), 64)
        self.assertEqual(phys[0], 1.0)  # any_subset_clears
        self.assertGreater(phys[4], 0.0)  # best_score_log1p_20


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch/numpy required for CPU parity tests")
class RLPolicyParityAndRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ckpt = _artifact_path("entity_token_v36a_seg6.pt")
        if cls.ckpt is None:
            raise unittest.SkipTest("entity_token_v36a_seg6.pt not available")

    def test_zero_ulp_parity_vs_rust_native_and_eval_path(self) -> None:
        import numpy as np
        import torch
        from balatro_fsd._native import (
            NativeEvalArena,
            encode_entity_tokens_json,
            estimate_boss_impact_json,
        )

        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy
        from balatro_fsd.training.encoder import GLOBAL_DIM, encode_hybrid_obs_and_mask
        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            PHYSICS_SUMMARY_DIM,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
            encode_entity_tokens,
        )
        from balatro_fsd.training.token_online import native_token_tensors

        policy = TokenTransformerPolicy(self.ckpt, device="cpu", use_ema=True)
        self.assertEqual(policy.device.type, "cpu")
        self.assertEqual(policy.policy_head_mode, "pointer_v1")
        self.assertTrue(policy.enable_subset_scorer)
        self.assertEqual(policy.critic_mode, "hl_gauss")

        # 1. Encoder & Macro/Subset logit 0-ULP parity on selecting_hand fixture
        fx = _load_fixture("selecting_hand")
        snap = fx["snapshot"]
        mask = fx["mask"]
        boss_impact_json = estimate_boss_impact_json(json.dumps(snap))
        boss_impact = json.loads(boss_impact_json)
        obs_vec, amask = encode_hybrid_obs_and_mask(snap, mask, None)
        py_tok = encode_entity_tokens(
            snap,
            global_feats=obs_vec[:GLOBAL_DIM],
            solver_feats=obs_vec[policy.SOLVER_START : policy.SOLVER_START + 4],
            combat=None,
            boss_impact=boss_impact,
            obs_version=policy.obs_version,
        )
        rs_global, rs_group, rs_cat, rs_pad, _trunc = encode_entity_tokens_json(
            json.dumps(snap),
            None,
            boss_impact_json,
            policy.obs_version,
            None,
        )
        py_g = np.asarray(py_tok["global"], dtype=np.float32)
        rs_g = np.asarray(rs_global, dtype=np.float32)
        py_grp = np.concatenate(
            [np.asarray(py_tok["groups"][n], dtype=np.float32).reshape(-1) for n in TOKEN_GROUPS]
        )
        rs_grp = np.asarray(rs_group, dtype=np.float32)
        py_c = np.asarray(py_tok["cat_ids"], dtype=np.int64).reshape(-1)
        rs_c = np.asarray(rs_cat, dtype=np.int64)
        py_p = np.asarray(py_tok["pad_mask"], dtype=bool)
        rs_p = np.asarray(rs_pad, dtype=bool)
        self.assertTrue(np.array_equal(py_g.view(np.uint32), rs_g.view(np.uint32)))
        self.assertTrue(np.array_equal(py_grp.view(np.uint32), rs_grp.view(np.uint32)))
        self.assertTrue(np.array_equal(py_c, rs_c))
        self.assertTrue(np.array_equal(py_p, rs_p))

        # 2. Exact 0-ULP parity between policy.decide() and eval_token_transformer model call
        #    using the exact NativeEvalArena buffers on a real Red Deck White Stake state.
        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="DIAG_PROBE_W",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=500,
            num_macro_actions=36,
            stop_on_win=True,
            obs_version=policy.obs_version,
            deck="b_red",
        )
        obs_buf = np.empty((1, 769), dtype=np.float32)
        mask_buf = np.empty((1, 36), dtype=np.uint8)
        gf = np.empty((1, policy.global_token_dim), dtype=np.float32)
        grpf_dim = sum(GROUP_MAX_SLOTS[n] * int(GROUP_DIMS_V8[n]) for n in TOKEN_GROUPS)
        grpf = np.empty((1, grpf_dim), dtype=np.float32)
        catf = np.empty((1, ENTITY_SLOTS * NUM_CAT_FIELDS), dtype=np.int64)
        padf = np.empty((1, TOKEN_SEQ_LEN), dtype=np.uint8)
        pm = np.empty((1, 256), dtype=np.uint16)
        pf = np.empty((1, 256, 10), dtype=np.float32)
        pc = np.empty((1,), dtype=np.int32)
        dm = np.empty((1, 256), dtype=np.uint16)
        df = np.empty((1, 256, 10), dtype=np.float32)
        dc = np.empty((1,), dtype=np.int32)
        psf = np.empty((1, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        atm = np.empty((1,), dtype=np.uint32)
        entm = np.empty((1, 17), dtype=np.uint64)
        ca = np.zeros((1, 9), dtype=np.uint8)
        cmin = np.zeros((1, 9), dtype=np.uint8)
        cmax = np.zeros((1, 9), dtype=np.uint8)
        callow = np.zeros((1, 9), dtype=np.uint32)
        cforce = np.zeros((1, 9), dtype=np.uint32)

        # Advance 1 step (SelectBlind) so we hit SelectingHand
        k = int(arena.write_batch_into(obs_buf, mask_buf))
        self.assertEqual(k, 1)
        arena.write_token_batch_into(gf, grpf, catf, padf)
        arena.write_physics_summary_into(psf)
        arena.write_combat_subsets_into(pm, pf, pc, dm, df, dc)
        arena.write_pointer_mask_batch_into(atm, entm, ca, cmin, cmax, callow, cforce)
        arena.step_batch_pointer(
            np.array([0], dtype=np.uint8),
            np.array([0], dtype=np.uint8),
            np.array([0], dtype=np.uint32),
            np.array([0], dtype=np.uint32),
        )
        # Now in SelectingHand
        k = int(arena.write_batch_into(obs_buf, mask_buf))
        self.assertEqual(k, 1)
        arena.write_token_batch_into(gf, grpf, catf, padf)
        arena.write_physics_summary_into(psf)
        arena.write_combat_subsets_into(pm, pf, pc, dm, df, dc)
        arena.write_pointer_mask_batch_into(atm, entm, ca, cmin, cmax, callow, cforce)

        device = torch.device("cpu")
        g_t, grp_t, cat_t, pad_t = native_token_tensors(
            gf, grpf, catf, padf, device=device, obs_version=policy.obs_version
        )
        at_bits = np.arange(17, dtype=np.uint32)
        at_mask_t = torch.from_numpy(((atm[:, None] >> at_bits[None, :]) & 1).astype(bool))
        ent_shifts = np.arange(49, dtype=np.uint64)
        ent_mask_t = torch.from_numpy(
            ((entm[:, :, None] >> ent_shifts[None, None, :]) & 1).astype(bool)
        )
        ps_t = torch.from_numpy(np.ascontiguousarray(psf[:, : policy.physics_skip_dim]))
        pm_t = torch.from_numpy(np.ascontiguousarray(pm, dtype=np.int64))
        pf_t = torch.from_numpy(np.ascontiguousarray(pf, dtype=np.float32))
        pc_t = torch.from_numpy(np.ascontiguousarray(pc, dtype=np.int64))
        dm_t = torch.from_numpy(np.ascontiguousarray(dm, dtype=np.int64))
        df_t = torch.from_numpy(np.ascontiguousarray(df, dtype=np.float32))
        dc_t = torch.from_numpy(np.ascontiguousarray(dc, dtype=np.int64))

        # Reference direct model call (exact eval_token_transformer.py path)
        with torch.no_grad():
            ref_out = policy.model(
                g_t,
                grp_t,
                cat_t,
                pad_t,
                entity_mask=ent_mask_t,
                physics_summary=ps_t,
                play_masks=pm_t,
                play_feats=pf_t,
                play_counts=pc_t,
                disc_masks=dm_t,
                disc_feats=df_t,
                disc_counts=dc_t,
                privileged=None,
            )
        # rl_policy.py forward_pointer_batch path
        pol_out, pol_sample = policy.forward_pointer_batch(
            g_t,
            grp_t,
            cat_t,
            pad_t,
            action_type_mask=at_mask_t,
            entity_mask=ent_mask_t,
            physics_summary=ps_t,
            play_masks=pm_t,
            play_feats=pf_t,
            play_counts=pc_t,
            disc_masks=dm_t,
            disc_feats=df_t,
            disc_counts=dc_t,
        )
        max_macro_diff = float(
            (ref_out["policy_logits"] - pol_out["policy_logits"]).abs().max().item()
        )
        max_play_diff = float(
            (ref_out["play_subset_logits"] - pol_out["play_subset_logits"]).abs().max().item()
        )
        max_disc_diff = float(
            (ref_out["disc_subset_logits"] - pol_out["disc_subset_logits"]).abs().max().item()
        )
        max_val_diff = float((ref_out["value"] - pol_out["value"]).abs().max().item())
        self.assertEqual(max_macro_diff, 0.0)
        self.assertEqual(max_play_diff, 0.0)
        self.assertEqual(max_disc_diff, 0.0)
        self.assertEqual(max_val_diff, 0.0)

        ref_at = int(
            ref_out["policy_logits"].float().masked_fill(~at_mask_t, -1e9).argmax(dim=-1)[0].item()
        )
        pol_at = int(pol_sample["action_types"][0].item())
        self.assertEqual(ref_at, pol_at)
        self.assertEqual(
            policy._p_win_from_out(pol_out),
            float(
                torch.clamp(ref_out.get("value_pub", ref_out["value"])[0].float(), 0.0, 1.0).item()
            ),
        )

    def test_white_stake_real_hands_no_high_card_stuck(self) -> None:
        from balatro_fsd.schema import OperationMode
        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy

        policy = TokenTransformerPolicy(self.ckpt, device="cpu", use_ema=True)
        cases = {
            "flush": [
                ("Ace", "Clubs", 11.0),
                ("King", "Clubs", 10.0),
                ("Queen", "Clubs", 10.0),
                ("10", "Clubs", 10.0),
                ("9", "Clubs", 9.0),
                ("2", "Hearts", 2.0),
                ("3", "Diamonds", 3.0),
                ("4", "Spades", 4.0),
            ],
            "full_house": [
                ("King", "Clubs", 10.0),
                ("King", "Hearts", 10.0),
                ("King", "Spades", 10.0),
                ("Ace", "Diamonds", 11.0),
                ("Ace", "Hearts", 11.0),
                ("2", "Clubs", 2.0),
                ("3", "Diamonds", 3.0),
                ("4", "Spades", 4.0),
            ],
            "two_pair": [
                ("Ace", "Clubs", 11.0),
                ("Ace", "Hearts", 11.0),
                ("King", "Spades", 10.0),
                ("King", "Diamonds", 10.0),
                ("2", "Clubs", 2.0),
                ("4", "Hearts", 4.0),
                ("6", "Diamonds", 6.0),
                ("8", "Spades", 8.0),
            ],
        }
        for name, cards in cases.items():
            snap, mask = _make_selecting_snapshot(cards, blind_chips=300.0)
            decision = policy.decide(snap, mask, mode=OperationMode.FSD, combat=None)
            self.assertIsNotNone(decision.action, f"{name}: action was None")
            self.assertNotEqual(decision.action, ["PlayHand", [0]], f"{name}: stuck PlayHand [0]")
            self.assertNotEqual(
                decision.action, ["Discard", [0, 1, 2, 3, 4]], f"{name}: stuck Discard [0,1,2,3,4]"
            )
            if name in ("flush", "full_house"):
                self.assertEqual(
                    decision.action[0],
                    "PlayHand",
                    f"{name}: expected PlayHand, got {decision.action}",
                )
                self.assertGreaterEqual(
                    len(decision.action[1]),
                    5,
                    f"{name}: expected 5-card hand, got {decision.action}",
                )

    def test_20_game_red_deck_white_stake_cpu_rollout(self) -> None:
        import numpy as np
        import torch
        from balatro_fsd._native import NativeEvalArena

        from balatro_fsd.strategy.rl_policy import TokenTransformerPolicy
        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            GROUP_DIMS_V8,
            GROUP_MAX_SLOTS,
            NUM_CAT_FIELDS,
            PHYSICS_SUMMARY_DIM,
            TOKEN_GROUPS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_online import native_token_tensors

        policy = TokenTransformerPolicy(self.ckpt, device="cpu", use_ema=True)
        n_games = 20
        n_slots = 4
        arena = NativeEvalArena(
            n_games=n_games,
            seed_prefix="DIAG_PROBE_W",
            seed_offset=0,
            stake=1,
            n_slots=n_slots,
            n_threads=4,
            max_steps=1500,
            num_macro_actions=36,
            stop_on_win=True,
            obs_version=policy.obs_version,
            deck="b_red",
        )
        max_slots = int(arena.max_slots)
        obs = np.empty((max_slots, 769), dtype=np.float32)
        masks = np.empty((max_slots, 36), dtype=np.uint8)
        gf = np.empty((max_slots, policy.global_token_dim), dtype=np.float32)
        grpf_dim = sum(GROUP_MAX_SLOTS[n] * int(GROUP_DIMS_V8[n]) for n in TOKEN_GROUPS)
        grpf = np.empty((max_slots, grpf_dim), dtype=np.float32)
        catf = np.empty((max_slots, ENTITY_SLOTS * NUM_CAT_FIELDS), dtype=np.int64)
        padf = np.empty((max_slots, TOKEN_SEQ_LEN), dtype=np.uint8)
        pm = np.empty((max_slots, 256), dtype=np.uint16)
        pf = np.empty((max_slots, 256, 10), dtype=np.float32)
        pc = np.empty((max_slots,), dtype=np.int32)
        dm = np.empty((max_slots, 256), dtype=np.uint16)
        df = np.empty((max_slots, 256, 10), dtype=np.float32)
        dc = np.empty((max_slots,), dtype=np.int32)
        psf = np.empty((max_slots, PHYSICS_SUMMARY_DIM), dtype=np.float32)
        atm = np.empty((max_slots,), dtype=np.uint32)
        entm = np.empty((max_slots, 17), dtype=np.uint64)
        ca = np.zeros((max_slots, 9), dtype=np.uint8)
        cmin = np.zeros((max_slots, 9), dtype=np.uint8)
        cmax = np.zeros((max_slots, 9), dtype=np.uint8)
        callow = np.zeros((max_slots, 9), dtype=np.uint32)
        cforce = np.zeros((max_slots, 9), dtype=np.uint32)

        device = torch.device("cpu")
        at_bits = np.arange(17, dtype=np.uint32)
        ent_shifts = np.arange(49, dtype=np.uint64)

        while not arena.is_done:
            k = int(arena.write_batch_into(obs, masks))
            if k <= 0:
                break
            arena.write_token_batch_into(gf, grpf, catf, padf)
            arena.write_physics_summary_into(psf)
            arena.write_combat_subsets_into(pm, pf, pc, dm, df, dc)
            arena.write_pointer_mask_batch_into(atm, entm, ca, cmin, cmax, callow, cforce)
            g_t, grp_t, cat_t, pad_t = native_token_tensors(
                gf[:k], grpf[:k], catf[:k], padf[:k], device=device, obs_version=policy.obs_version
            )
            at_mask_t = torch.from_numpy(((atm[:k, None] >> at_bits[None, :]) & 1).astype(bool))
            ent_mask_t = torch.from_numpy(
                ((entm[:k, :, None] >> ent_shifts[None, None, :]) & 1).astype(bool)
            )
            out, sample = policy.forward_pointer_batch(
                g_t,
                grp_t,
                cat_t,
                pad_t,
                action_type_mask=at_mask_t,
                entity_mask=ent_mask_t,
                physics_summary=torch.from_numpy(
                    np.ascontiguousarray(psf[:k, : policy.physics_skip_dim])
                ),
                play_masks=torch.from_numpy(np.ascontiguousarray(pm[:k], dtype=np.int64)),
                play_feats=torch.from_numpy(np.ascontiguousarray(pf[:k], dtype=np.float32)),
                play_counts=torch.from_numpy(np.ascontiguousarray(pc[:k], dtype=np.int64)),
                disc_masks=torch.from_numpy(np.ascontiguousarray(dm[:k], dtype=np.int64)),
                disc_feats=torch.from_numpy(np.ascontiguousarray(df[:k], dtype=np.float32)),
                disc_counts=torch.from_numpy(np.ascontiguousarray(dc[:k], dtype=np.int64)),
                card_active=torch.from_numpy(ca[:k].astype(np.int64)),
                card_min=torch.from_numpy(cmin[:k].astype(np.int64)),
                card_max=torch.from_numpy(cmax[:k].astype(np.int64)),
                card_allowed=torch.from_numpy(callow[:k].astype(np.int64)),
                card_forced=torch.from_numpy(cforce[:k].astype(np.int64)),
                action_mode="argmax",
            )
            actions_np = sample["action_types"].cpu().numpy().astype(np.uint8)
            slots_np = sample["entity_slots"].cpu().numpy().astype(np.uint8)
            ctargets_np = sample["card_targets"].cpu().numpy().astype(np.uint32)
            play_logits = out["play_subset_logits"].float().cpu().numpy()
            disc_logits = out["disc_subset_logits"].float().cpu().numpy()
            selecting = gf[:k, :6].argmax(axis=1) == 1
            card_masks = np.zeros(k, dtype=np.uint32)
            for row in np.nonzero(selecting & (actions_np == 3))[0]:
                cnt = int(pc[row])
                if cnt > 0:
                    card_masks[row] = int(pm[row, int(np.argmax(play_logits[row, :cnt]))])
            for row in np.nonzero(selecting & (actions_np == 4))[0]:
                cnt = int(dc[row])
                if cnt > 0:
                    card_masks[row] = int(dm[row, int(np.argmax(disc_logits[row, :cnt]))])
            arena.step_batch_pointer(actions_np, slots_np, card_masks, ctargets_np)

        summary = json.loads(arena.summary_json())
        wins = int(summary["wins"])
        win_rate = float(summary["win_rate"])
        mean_ante = float(summary["mean_ante"])
        print(
            f"[CPU rollout] DIAG_PROBE_W 20g b_red White: {wins}/{n_games} "
            f"({win_rate * 100:.1f}%) mean_ante={mean_ante:.2f}",
            flush=True,
        )
        # True-win semantics no longer count Ante-8 Boss defeats as wins
        # (previously raw gs.won made the stale 0.75 threshold look high).
        # The deterministic DIAG_PROBE_W 20-game rollout yields 9/20 true wins.
        self.assertGreaterEqual(win_rate, 0.40)


if __name__ == "__main__":
    unittest.main()
