"""v35b public-state-only Closed-loop Combat/Shop rollout + ExIt export tests."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

REPO = Path(__file__).resolve().parents[2]


def _load_eval_module():
    path = REPO / "scripts" / "eval_closed_loop_search.py"
    spec = importlib.util.spec_from_file_location("eval_closed_loop_search", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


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


class TestV35BClosedLoopStatic(unittest.TestCase):
    def test_rust_rollout_public_state_only_and_zero_heuristics(self) -> None:
        path = REPO / "crates" / "balatro-infer" / "src" / "closed_loop.rs"
        src = path.read_text(encoding="utf-8")
        # Strip line comments for the heuristic scan.
        code = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
        self.assertNotIn("privileged", code.lower())
        self.assertNotIn("DefaultActionPolicy", code)
        self.assertNotIn("smart_discard_indices", code)
        self.assertNotRegex(code, r'"(j_|c_|v_|bl_)[^"]*"')
        self.assertIn("reseed_and_shuffle_remaining_deck_with_scratch", code)
        self.assertIn("physics_summary", src)
        self.assertIn("compute_physics_hint_cached_with_detail", code)

    def test_python_evaluator_has_no_privileged_actor_input(self) -> None:
        src = (REPO / "scripts" / "eval_closed_loop_search.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("privileged=", src)
        self.assertIn("--combat-rollout-worlds", src)
        self.assertIn("--shop-rollout-worlds", src)
        self.assertIn("--search-budget-ms", src)
        self.assertIn("--export-exit-dataset", src)


class TestV35BExitSchema(unittest.TestCase):
    def test_validate_exit_record_contract(self) -> None:
        if not (HAS_TORCH and HAS_NUMPY):
            self.skipTest("torch+numpy required")
        mod = _load_eval_module()
        g = [0.1, 0.2, 0.3]
        ps = [0.0, 0.5, 0.0]
        rec = {
            "schema": "v35b_exit_v1",
            "kind": "combat",
            "seed": "GOLD_BENCH_0",
            "decision_index": 1,
            "phase": "selecting_hand",
            "public_features": {
                "global_b64": base64.b64encode(
                    __import__("numpy").asarray(g, dtype="float32").tobytes()
                ).decode(),
                "physics_summary_b64": base64.b64encode(
                    __import__("numpy").asarray(ps, dtype="float32").tobytes()
                ).decode(),
                "global_dim": len(g),
                "physics_summary_dim": len(ps),
            },
            "pi_search": [0.8, 0.2],
            "v_search": 0.7,
            "override": True,
            "base_action": {
                "action_type": 4,
                "entity_slot": 0,
                "card_mask": 1,
                "target_mask": 0,
            },
            "chosen_action": {
                "action_type": 3,
                "entity_slot": 0,
                "card_mask": 1,
                "target_mask": 0,
            },
            "candidates": [{"score": 0.6}, {"score": 0.7}],
        }
        self.assertTrue(mod.validate_exit_record(rec))
        bad = dict(rec)
        bad["pi_search"] = [0.8, 0.8]
        self.assertFalse(mod.validate_exit_record(bad))
        bad2 = dict(rec)
        bad2.pop("override")
        self.assertFalse(mod.validate_exit_record(bad2))


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestV35BNativeRolloutAPI(unittest.TestCase):
    def _arena_at_selecting_hand(self):
        import numpy as np
        from balatro_fsd._native import NativeEvalArena, hybrid_obs_dim

        arena = NativeEvalArena(
            n_games=1,
            seed_prefix="V35B_PY_",
            seed_offset=0,
            stake=1,
            n_slots=1,
            n_threads=1,
            max_steps=500,
            num_macro_actions=36,
            stop_on_win=False,
            obs_version="v9_all_deck",
        )
        obs = np.zeros((1, hybrid_obs_dim()), dtype=np.float32)
        masks = np.zeros((1, 36), dtype=np.uint8)
        g = np.zeros((1, 211), dtype=np.float32)
        grp = np.zeros((1, 825), dtype=np.float32)
        cat = np.zeros((1, 336), dtype=np.int64)
        pad = np.zeros((1, 49), dtype=np.uint8)
        for _ in range(200):
            k = int(arena.write_batch_into(obs, masks))
            if k <= 0:
                break
            kt = int(arena.write_token_batch_into(g, grp, cat, pad))
            self.assertEqual(kt, k)
            phase = int(np.argmax(g[0, :6]))
            if phase == 1:
                return arena
            if phase == 0 and masks[0, 0]:
                act = 0
            elif masks[0, 3]:
                act = 3
            elif masks[0, 19]:
                act = 19
            else:
                nz = np.nonzero(masks[0])[0]
                act = int(nz[0]) if nz.size else 0
            arena.step_batch_i64(np.asarray([act], dtype=np.int64), 0.0)
        self.fail("failed to reach SelectingHand phase")

    def _candidates(self, arena):
        import numpy as np

        from balatro_fsd.training.token_model import SUBSET_FEAT_DIM, SUBSET_MAX

        play_m = np.zeros((1, SUBSET_MAX), dtype=np.uint16)
        play_f = np.zeros((1, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        play_c = np.zeros((1,), dtype=np.int32)
        disc_m = np.zeros((1, SUBSET_MAX), dtype=np.uint16)
        disc_f = np.zeros((1, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        disc_c = np.zeros((1,), dtype=np.int32)
        arena.write_combat_subsets_into(play_m, play_f, play_c, disc_m, disc_f, disc_c)
        cands: list[tuple[int, int, int, int]] = []
        if int(disc_c[0]) > 0 and int(disc_m[0, 0]) != 0:
            cands.append((4, 0, int(disc_m[0, 0]), 0))
        if int(play_c[0]) > 0 and int(play_m[0, 0]) != 0:
            cands.append((3, 0, int(play_m[0, 0]), 0))
        if len(cands) < 2:
            at_buf = np.zeros((1,), dtype=np.uint32)
            ent_buf = np.zeros((1, 17), dtype=np.uint64)
            ca = np.zeros((1, 9), dtype=np.uint8)
            cmin = np.zeros((1, 9), dtype=np.uint8)
            cmax = np.zeros((1, 9), dtype=np.uint8)
            call = np.zeros((1, 9), dtype=np.uint32)
            cfor = np.zeros((1, 9), dtype=np.uint32)
            arena.write_pointer_mask_batch_into(at_buf, ent_buf, ca, cmin, cmax, call, cfor)
            bits = int(at_buf[0])
            at = next((t for t in range(17) if (bits >> t) & 1), 0)
            slot = 0
            em = int(ent_buf[0, at])
            if at in (5, 6, 7, 8, 11, 13, 14, 15) and em:
                slot = next((s for s in range(49) if (em >> s) & 1), 0)
            if not any(c[0] == at for c in cands):
                cands.append((at, slot, 0, 0))
        while len(cands) < 2:
            cands.append(cands[0])
        return cands

    def test_fixed_stride_staged_rollout_prefix_matches_full_k(self) -> None:
        import numpy as np

        from balatro_fsd.training.token_model import (
            POINTER_NUM_ACTION_TYPES,
            POINTER_NUM_CARD_ENTITIES,
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
        )

        arena = self._arena_at_selecting_hand()
        cands = self._candidates(arena)[:2]
        m = len(cands)
        at_arr = np.asarray([c[0] for c in cands], dtype=np.uint8)
        slot_arr = np.asarray([c[1] for c in cands], dtype=np.uint8)
        cm_arr = np.asarray([c[2] for c in cands], dtype=np.uint32)
        tm_arr = np.asarray([c[3] for c in cands], dtype=np.uint32)
        counts = np.asarray([m], dtype=np.uint8)
        full_k, n_min = 4, 2
        full = arena.start_closed_loop_rollout(
            "combat", [0], at_arr, slot_arr, cm_arr, tm_arr, counts, m, full_k, 4, 16, 1000.0
        )
        stage0 = arena.start_closed_loop_rollout(
            "combat",
            [0],
            at_arr,
            slot_arr,
            cm_arr,
            tm_arr,
            counts,
            m,
            n_min,
            4,
            16,
            1000.0,
            world_stride=full_k,
            world_k_offset=0,
        )
        stage1 = arena.start_closed_loop_rollout(
            "combat",
            [0],
            at_arr,
            slot_arr,
            cm_arr,
            tm_arr,
            counts,
            m,
            n_min,
            4,
            16,
            1000.0,
            world_stride=full_k,
            world_k_offset=n_min,
        )

        def _alloc(n: int):
            c = POINTER_NUM_CARD_ENTITIES
            return (
                np.zeros((n,), dtype=np.uint8),
                np.zeros((n, 211), dtype=np.float32),
                np.zeros((n, 825), dtype=np.float32),
                np.zeros((n, 336), dtype=np.int64),
                np.zeros((n, 49), dtype=np.uint8),
                np.zeros((n, 64), dtype=np.float32),
                np.zeros((n,), dtype=np.uint32),
                np.zeros((n, POINTER_NUM_ACTION_TYPES), dtype=np.uint64),
                np.zeros((n, c), dtype=np.uint8),
                np.zeros((n, c), dtype=np.uint8),
                np.zeros((n, c), dtype=np.uint8),
                np.zeros((n, c), dtype=np.uint32),
                np.zeros((n, c), dtype=np.uint32),
                np.zeros((n, SUBSET_MAX), dtype=np.uint16),
                np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32),
                np.zeros((n,), dtype=np.int32),
                np.zeros((n, SUBSET_MAX), dtype=np.uint16),
                np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32),
                np.zeros((n,), dtype=np.int32),
            )

        bf = _alloc(m * full_k)
        b0 = _alloc(m * n_min)
        b1 = _alloc(m * n_min)
        full.write_obs(*bf)
        stage0.write_obs(*b0)
        stage1.write_obs(*b1)
        for cand in range(m):
            for r in range(n_min):
                fi0 = cand * full_k + r
                fi1 = cand * full_k + n_min + r
                si = cand * n_min + r
                self.assertEqual(int(bf[0][fi0]), int(b0[0][si]))
                self.assertEqual(int(bf[0][fi1]), int(b1[0][si]))
                np.testing.assert_array_equal(bf[1][fi0], b0[1][si])
                np.testing.assert_array_equal(bf[1][fi1], b1[1][si])
                np.testing.assert_array_equal(bf[2][fi0], b0[2][si])
                np.testing.assert_array_equal(bf[2][fi1], b1[2][si])

    def test_rollout_write_obs_step_and_timeout_guard(self) -> None:
        import numpy as np

        from balatro_fsd.training.token_model import (
            POINTER_NUM_ACTION_TYPES,
            POINTER_NUM_CARD_ENTITIES,
            SUBSET_FEAT_DIM,
            SUBSET_MAX,
        )

        arena = self._arena_at_selecting_hand()
        cands = self._candidates(arena)
        max_c = len(cands)
        at_arr = np.asarray([c[0] for c in cands], dtype=np.uint8)
        slot_arr = np.asarray([c[1] for c in cands], dtype=np.uint8)
        cm_arr = np.asarray([c[2] for c in cands], dtype=np.uint32)
        tm_arr = np.asarray([c[3] for c in cands], dtype=np.uint32)
        counts = np.asarray([max_c], dtype=np.uint8)
        rollout = arena.start_closed_loop_rollout(
            "combat",
            [0],
            at_arr,
            slot_arr,
            cm_arr,
            tm_arr,
            counts,
            max_c,
            2,
            4,
            16,
            100.0,
        )
        n = int(rollout.world_count)
        self.assertEqual(n, max_c * 2)
        status = np.zeros((n,), dtype=np.uint8)
        g = np.zeros((n, 211), dtype=np.float32)
        grp = np.zeros((n, 825), dtype=np.float32)
        cat = np.zeros((n, 336), dtype=np.int64)
        pad = np.zeros((n, 49), dtype=np.uint8)
        ps = np.zeros((n, 64), dtype=np.float32)
        atm = np.zeros((n,), dtype=np.uint32)
        em = np.zeros((n, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        c = POINTER_NUM_CARD_ENTITIES
        ca = np.zeros((n, c), dtype=np.uint8)
        cmin = np.zeros((n, c), dtype=np.uint8)
        cmax = np.zeros((n, c), dtype=np.uint8)
        call = np.zeros((n, c), dtype=np.uint32)
        cfor = np.zeros((n, c), dtype=np.uint32)
        pm = np.zeros((n, SUBSET_MAX), dtype=np.uint16)
        pf = np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        pc = np.zeros((n,), dtype=np.int32)
        dm = np.zeros((n, SUBSET_MAX), dtype=np.uint16)
        df = np.zeros((n, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        dc = np.zeros((n,), dtype=np.int32)
        rollout.write_obs(
            status,
            g,
            grp,
            cat,
            pad,
            ps,
            atm,
            em,
            ca,
            cmin,
            cmax,
            call,
            cfor,
            pm,
            pf,
            pc,
            dm,
            df,
            dc,
        )
        self.assertTrue(np.all(status != 4))
        for w in range(n):
            if int(status[w]) in (0, 1):
                self.assertTrue(np.isfinite(ps[w]).all())
                self.assertTrue(np.isfinite(ps[w, 50:]).all())
        # Step all worlds with a deterministic first-legal action.
        at_step = np.zeros((n,), dtype=np.uint8)
        slot_step = np.zeros((n,), dtype=np.uint8)
        cm_step = np.zeros((n,), dtype=np.uint32)
        tm_step = np.zeros((n,), dtype=np.uint32)
        for w in range(n):
            if int(status[w]) != 0:
                continue
            bits = int(atm[w])
            at = next((t for t in range(POINTER_NUM_ACTION_TYPES) if (bits >> t) & 1), 0)
            at_step[w] = at
            if at in (3, 4):
                cnt = int(pc[w] if at == 3 else dc[w])
                if cnt > 0:
                    cm_step[w] = int(pm[w, 0] if at == 3 else dm[w, 0])
            else:
                ent = int(em[w, at])
                slot_step[w] = next((s for s in range(49) if (ent >> s) & 1), 0)
        rollout.step_pointer(at_step, slot_step, cm_step, tm_step)
        rollout.write_obs(
            status,
            g,
            grp,
            cat,
            pad,
            ps,
            atm,
            em,
            ca,
            cmin,
            cmax,
            call,
            cfor,
            pm,
            pf,
            pc,
            dm,
            df,
            dc,
        )
        self.assertTrue(np.all(status <= 4))

        # Timeout guard: zero budget must abort running worlds safely.
        rt = arena.start_closed_loop_rollout(
            "combat",
            [0],
            at_arr,
            slot_arr,
            cm_arr,
            tm_arr,
            counts,
            max_c,
            2,
            4,
            16,
            0.0,
        )
        n2 = int(rt.world_count)
        status2 = np.zeros((n2,), dtype=np.uint8)
        g2 = np.zeros((n2, 211), dtype=np.float32)
        grp2 = np.zeros((n2, 825), dtype=np.float32)
        cat2 = np.zeros((n2, 336), dtype=np.int64)
        pad2 = np.zeros((n2, 49), dtype=np.uint8)
        ps2 = np.zeros((n2, 64), dtype=np.float32)
        atm2 = np.zeros((n2,), dtype=np.uint32)
        em2 = np.zeros((n2, POINTER_NUM_ACTION_TYPES), dtype=np.uint64)
        ca2 = np.zeros((n2, c), dtype=np.uint8)
        cmin2 = np.zeros((n2, c), dtype=np.uint8)
        cmax2 = np.zeros((n2, c), dtype=np.uint8)
        call2 = np.zeros((n2, c), dtype=np.uint32)
        cfor2 = np.zeros((n2, c), dtype=np.uint32)
        pm2 = np.zeros((n2, SUBSET_MAX), dtype=np.uint16)
        pf2 = np.zeros((n2, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        pc2 = np.zeros((n2,), dtype=np.int32)
        dm2 = np.zeros((n2, SUBSET_MAX), dtype=np.uint16)
        df2 = np.zeros((n2, SUBSET_MAX, SUBSET_FEAT_DIM), dtype=np.float32)
        dc2 = np.zeros((n2,), dtype=np.int32)
        rt.write_obs(
            status2,
            g2,
            grp2,
            cat2,
            pad2,
            ps2,
            atm2,
            em2,
            ca2,
            cmin2,
            cmax2,
            call2,
            cfor2,
            pm2,
            pf2,
            pc2,
            dm2,
            df2,
            dc2,
        )
        self.assertTrue(np.all(status2 != 0))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestV35BEvaluatorEndToEnd(unittest.TestCase):
    def test_closed_loop_eval_cpu_smoke_and_exit_export(self) -> None:
        ckpt = _artifact_path("entity_token_v34_seg6.pt")
        if ckpt is None:
            self.skipTest("v34 seg6 checkpoint unavailable")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out = tmp / "report.json"
            exit_path = tmp / "exit.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts/eval_closed_loop_search.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--games",
                    "1",
                    "--seed-prefix",
                    "GOLD_BENCH_",
                    "--seed-start",
                    "0",
                    "--device",
                    "cpu",
                    "--mode",
                    "all",
                    "--n-slots",
                    "1",
                    "--n-threads",
                    "1",
                    "--torch-threads",
                    "2",
                    "--max-steps",
                    "400",
                    "--search-budget-ms",
                    "60",
                    "--combat-rollout-worlds",
                    "2",
                    "--shop-rollout-worlds",
                    "2",
                    "--out",
                    str(out),
                    "--export-exit-dataset",
                    str(exit_path),
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"evaluator failed:\n{proc.stderr[-3000:]}",
            )
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["config"]["obs_version"], "v9_all_deck")
            self.assertTrue(report["config"]["use_physics_skip"])
            self.assertEqual(report["config"]["runtime_max_logit_diff"], 0.0)
            for name in ("greedy", "combat", "shop_combat"):
                r = report["results"][name]
                self.assertEqual(r["refused_actions"], 0)
                self.assertEqual(r["softlocks"], 0)
                self.assertEqual(r["nan_count"], 0)
                self.assertLessEqual(r["latency_p95_ms"], 500.0)
                self.assertLessEqual(r["search_latency_p95_ms"], 500.0)
                self.assertLessEqual(r["search_latency_max_ms"], 1000.0)
            self.assertTrue(exit_path.exists())
            records = [
                json.loads(line)
                for line in exit_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            mod = _load_eval_module()
            for rec in records:
                self.assertTrue(mod.validate_exit_record(rec))
            self.assertEqual(
                report["exit_export"]["records"], len(records), "export count mismatch"
            )


class TestV35BCombatTriggerGate(unittest.TestCase):
    def test_pinpoint_hands_left_max_and_legacy_fallback(self) -> None:
        if not (HAS_TORCH and HAS_NUMPY):
            self.skipTest("torch+numpy required")
        mod = _load_eval_module()
        fn = mod._should_trigger_combat_rollout

        # Pinpoint gate N=1: strictly hands_left <= 1 (0 rollouts otherwise).
        self.assertFalse(
            fn(
                hands_left=2,
                is_boss=True,
                gap_prob=0.0,
                combat_trigger_hands=2,
                combat_gap_threshold=0.15,
                combat_trigger_hands_left_max=1,
            )
        )
        self.assertFalse(
            fn(
                hands_left=3,
                is_boss=False,
                gap_prob=0.05,
                combat_trigger_hands=2,
                combat_gap_threshold=0.15,
                combat_trigger_hands_left_max=1,
            )
        )
        self.assertTrue(
            fn(
                hands_left=1,
                is_boss=False,
                gap_prob=1.0,
                combat_trigger_hands=2,
                combat_gap_threshold=0.15,
                combat_trigger_hands_left_max=1,
            )
        )
        self.assertTrue(
            fn(
                hands_left=0,
                is_boss=False,
                gap_prob=1.0,
                combat_trigger_hands=2,
                combat_gap_threshold=0.15,
                combat_trigger_hands_left_max=1,
            )
        )

        # Default None and disabled 0 preserve legacy (low_hands or is_boss or gap_small).
        for disabled in (None, 0):
            self.assertTrue(
                fn(
                    hands_left=4,
                    is_boss=True,
                    gap_prob=0.9,
                    combat_trigger_hands=2,
                    combat_gap_threshold=0.15,
                    combat_trigger_hands_left_max=disabled,
                )
            )
            self.assertTrue(
                fn(
                    hands_left=4,
                    is_boss=False,
                    gap_prob=0.10,
                    combat_trigger_hands=2,
                    combat_gap_threshold=0.15,
                    combat_trigger_hands_left_max=disabled,
                )
            )
            self.assertTrue(
                fn(
                    hands_left=2,
                    is_boss=False,
                    gap_prob=0.9,
                    combat_trigger_hands=2,
                    combat_gap_threshold=0.15,
                    combat_trigger_hands_left_max=disabled,
                )
            )
            self.assertFalse(
                fn(
                    hands_left=3,
                    is_boss=False,
                    gap_prob=0.50,
                    combat_trigger_hands=2,
                    combat_gap_threshold=0.15,
                    combat_trigger_hands_left_max=disabled,
                )
            )


if __name__ == "__main__":
    unittest.main()
