"""v34 Method B1 tests: Rust physics_summary K=64 + Python head skip warm-start."""

from __future__ import annotations

import importlib.util
import math
import re
import subprocess
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None

REPO = Path(__file__).resolve().parents[2]


def _strip_line_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def _artifact_path(name: str) -> Path | None:
    candidates = [REPO / "artifacts" / name]
    env_dir = __import__("os").environ.get("BALATRO_FSD_ARTIFACTS_DIR")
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


class TestPhysicsSummaryContract(unittest.TestCase):
    def test_python_rust_field_table_and_reserved_slots_parity(self) -> None:
        from balatro_fsd.training.token_encoder import (
            PHYSICS_SUMMARY_DIM,
            PHYSICS_SUMMARY_FIELDS,
            PHYSICS_SUMMARY_INDEX,
        )

        self.assertEqual(PHYSICS_SUMMARY_DIM, 64)
        self.assertEqual(len(PHYSICS_SUMMARY_FIELDS), 64)
        self.assertEqual(len(set(PHYSICS_SUMMARY_FIELDS)), 64)
        expected_h3 = (
            "rental_upkeep_10",
            "perishable_expiring_1",
            "rental_joker_count_5",
            "perishable_joker_count_5",
            "perishable_min_tally_5",
            "interest_held_10",
            "no_interest_1",
            "interest_cap_100",
            "free_rerolls_3",
            "reroll_cost_15",
            "shop_free_1",
            "pack_choices_left_2",
            "hand_size_12",
            "consumable_slots_free_4",
        )
        for offset, name in enumerate(expected_h3):
            idx = 50 + offset
            self.assertEqual(PHYSICS_SUMMARY_FIELDS[idx], name)
            self.assertEqual(PHYSICS_SUMMARY_INDEX[name], idx)

        rust = (REPO / "crates/balatro-core/src/physics_summary.rs").read_text(
            encoding="utf-8"
        )
        m = re.search(
            r"PHYSICS_SUMMARY_FIELD_NAMES:\s*\[&str;\s*PHYSICS_SUMMARY_DIM\]\s*=\s*\[(.*?)\];",
            rust,
            re.S,
        )
        self.assertIsNotNone(m)
        assert m is not None
        rust_names = tuple(re.findall(r'"([^"]+)"', m.group(1)))
        self.assertEqual(rust_names, PHYSICS_SUMMARY_FIELDS)

        block = re.search(r"pub mod ps_idx \{(.*?)\n\}", rust, re.S)
        self.assertIsNotNone(block)
        assert block is not None
        consts = re.findall(r"pub const (\w+): usize = (\d+);", block.group(1))
        self.assertEqual(len(consts), 64)
        for idx, (name, value) in enumerate(consts):
            self.assertEqual(int(value), idx)
            self.assertEqual(name.lower(), PHYSICS_SUMMARY_FIELDS[idx])
        self.assertIn("PHYSICS_SUMMARY_DIM: usize = 64", rust)

    def test_physics_summary_public_state_and_zero_heuristic_audit(self) -> None:
        forbidden = (
            "privileged",
            "best_discard_ev",
            "discard_upgrade_prob",
            "smart_discard_indices",
            "deck_order",
            "hidden",
            "rng",
            "future",
        )
        core_src = _strip_line_comments(
            (REPO / "crates/balatro-core/src/physics_summary.rs").read_text(
                encoding="utf-8"
            )
        )
        for tok in forbidden:
            self.assertNotIn(tok, core_src.lower(), f"forbidden token in core: {tok}")

        single_src = (REPO / "crates/balatro-infer/src/hybrid_env/single.rs").read_text(
            encoding="utf-8"
        )
        m = re.search(r"pub fn build_physics_summary\(.*?\n\}\n", single_src, re.S)
        self.assertIsNotNone(m)
        assert m is not None
        body = _strip_line_comments(m.group(0)).lower()
        for tok in forbidden:
            self.assertNotIn(tok, body, f"forbidden token in build_physics_summary: {tok}")

        probe_src = (REPO / "crates/balatro-solver/src/physics_probe.rs").read_text(
            encoding="utf-8"
        )
        pm = re.search(r"fn probe_detail_from_hands\(.*?\n\}\n", probe_src, re.S)
        self.assertIsNotNone(pm)
        assert pm is not None
        probe_body = _strip_line_comments(pm.group(0))
        for tok in (
            "eval_saved_play",
            "solve_combat",
            "ProbeGameTemplate",
            "probe_plan_key",
            "privileged",
        ):
            self.assertNotIn(tok, probe_body, f"probe detail must reuse existing data: {tok}")
        self.assertIn("shop_delta_score", probe_body)
        self.assertIn("ProbePhysicsDetail", probe_body)


@unittest.skipUnless(HAS_TORCH, "torch required")
class TestPhysicsSkipModelAndCheckpoint(unittest.TestCase):
    def _tiny_kwargs(self, **overrides):
        kwargs = dict(
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.0,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_post_readout_queries=True,
            num_readout_queries=2,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            play_score_prior_init=0.0,
            use_bf16_autocast=False,
        )
        kwargs.update(overrides)
        return kwargs

    def _synthetic_batch(self, model, bsz: int = 5, *, pad_last: bool = False):
        import torch

        torch.manual_seed(1234)
        g = torch.randn(bsz, int(model.global_token_dim))
        g[:, :6] = 0.0
        for i in range(bsz):
            if i % 2 == 0:
                g[i, 1] = 1.0  # SelectingHand -> combat head
            else:
                g[i, 3] = 1.0  # Shop -> shop head
        groups = [
            torch.randn(bsz, model.group_max_slots[n], model.group_dims[n])
            for n in model.token_groups
        ]
        cats = torch.zeros(
            bsz, model.token_seq_len - 1, len(model.cat_fields), dtype=torch.long
        )
        pad = torch.zeros(bsz, model.token_seq_len, dtype=torch.bool)
        if pad_last and bsz > 0:
            pad[-1, 1:] = True
        return g, groups, cats, pad

    def test_model_validation_and_state_dict_key_compat(self) -> None:
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        base = BalatroEntityTokenTransformer(**self._tiny_kwargs())
        skip = BalatroEntityTokenTransformer(
            **self._tiny_kwargs(use_physics_skip=True, physics_skip_dim=64)
        )
        self.assertEqual(base.head_in_dim, 128)
        self.assertEqual(skip.head_in_dim, 192)
        self.assertEqual(skip.physics_skip_dim, 64)
        self.assertEqual(list(base.state_dict().keys()), list(skip.state_dict().keys()))
        self.assertTrue(base.pointer_type_head_combat.weight.shape == (17, 128))
        self.assertTrue(skip.pointer_type_head_combat.weight.shape == (17, 192))
        self.assertTrue(skip.value_head_combat.weight.shape == (11, 192))
        self.assertEqual(
            int(skip.pointer_type_head_combat.weight[:, 128:].abs().max()), 0
        )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **self._tiny_kwargs(
                    use_physics_skip=True, use_split_phase_heads=False
                )
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **self._tiny_kwargs(
                    policy_head_mode="single",
                    enable_subset_scorer=False,
                    use_split_phase_heads=False,
                    use_post_readout_queries=False,
                    readout_fuse_mode="add",
                    use_physics_skip=True,
                    physics_skip_dim=64,
                )
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **self._tiny_kwargs(use_physics_skip=True, physics_skip_dim=0)
            )
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(
                **self._tiny_kwargs(use_physics_skip=True, physics_skip_dim=65)
            )

    def test_forward_sanitize_clamp_shape_and_head_grad_nonzero(self) -> None:
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            **self._tiny_kwargs(use_physics_skip=True, physics_skip_dim=64)
        )
        model.eval()
        g, groups, cats, pad = self._synthetic_batch(model, bsz=6)
        dirty = torch.zeros((6, 64), dtype=torch.float32)
        dirty[0, 0] = float("nan")
        dirty[0, 1] = float("inf")
        dirty[0, 2] = float("-inf")
        dirty[0, 3] = 99.0
        dirty[0, 4] = -99.0
        dirty[1] = torch.linspace(-5.0, 5.0, 64)
        clean = torch.nan_to_num(dirty, nan=0.0, posinf=10.0, neginf=-10.0).clamp(
            -10.0, 10.0
        )
        with torch.no_grad():
            out_dirty = model(g, groups, cats, pad, physics_summary=dirty)
            out_clean = model(g, groups, cats, pad, physics_summary=clean)
        for key in ("policy_logits", "value", "value_logits", "p_win_logit", "ante_pred"):
            self.assertTrue(torch.equal(out_dirty[key], out_clean[key]), key)
            self.assertTrue(bool(torch.isfinite(out_dirty[key]).all()))
        with self.assertRaises(ValueError), torch.no_grad():
            model(g, groups, cats, pad, physics_summary=torch.zeros((6, 63)))
        with self.assertRaises(ValueError), torch.no_grad():
            model(g, groups, cats, pad)

        model.train()
        model.zero_grad(set_to_none=True)
        ps = torch.linspace(-2.0, 2.0, 6 * 64).reshape(6, 64)
        out = model(g, groups, cats, pad, physics_summary=ps)
        loss = out["policy_logits"].mean() + out["value_logits"].mean()
        loss.backward()
        for name in (
            "pointer_type_head_combat",
            "pointer_type_head_shop",
            "value_head_combat",
            "value_head_shop",
        ):
            head = getattr(model, name)
            self.assertIsNotNone(head.weight.grad, name)
            grad = head.weight.grad
            self.assertTrue(bool(torch.isfinite(grad).all()), name)
            skip_grad = grad[:, 128:]
            self.assertGreater(float(skip_grad.abs().sum()), 0.0, name)
            self.assertGreater(float(grad[:, :128].abs().sum()), 0.0, name)

    def test_checkpoint_warmstart_zero_ulp_v33b_and_v32b(self) -> None:
        import torch

        from balatro_fsd.training.checkpoint import load_token_checkpoint

        v33 = _artifact_path("entity_token_v33b_seg6.pt")
        if v33 is None:
            self.skipTest("v33b seg6 checkpoint not readable")
        ref, ref_cfg, *_ = load_token_checkpoint(v33, device="cpu", dropout=0.0)
        skip, skip_cfg, *_ = load_token_checkpoint(
            v33,
            device="cpu",
            dropout=0.0,
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        self.assertTrue(skip_cfg["use_physics_skip"])
        self.assertEqual(int(skip_cfg["physics_skip_dim"]), 64)
        self.assertTrue(bool(ref_cfg.get("use_split_phase_heads", False)))
        self.assertEqual(len(ref.state_dict()), len(skip.state_dict()))
        self.assertEqual(int(ref.head_in_dim) + 64, int(skip.head_in_dim))
        for name in (
            "pointer_type_head_combat",
            "pointer_type_head_shop",
            "value_head_combat",
            "value_head_shop",
        ):
            rw = getattr(ref, name).weight.detach()
            sw = getattr(skip, name).weight.detach()
            self.assertEqual(tuple(sw.shape), (rw.shape[0], rw.shape[1] + 64), name)
            self.assertTrue(torch.equal(sw[:, : rw.shape[1]], rw), name)
            self.assertEqual(float(sw[:, rw.shape[1] :].abs().max()), 0.0, name)
        g, groups, cats, pad = self._synthetic_batch(ref, bsz=5)
        zero_ps = torch.zeros((5, 64), dtype=torch.float32)
        ref.eval()
        skip.eval()
        ref.use_bf16_autocast = False
        skip.use_bf16_autocast = False
        with torch.no_grad():
            out_ref = ref(g, groups, cats, pad)
            out_skip = skip(g, groups, cats, pad, physics_summary=zero_ps)
        for key in ("policy_logits", "value", "value_logits", "p_win_logit", "ante_pred"):
            self.assertTrue(
                torch.equal(out_ref[key].float(), out_skip[key].float()),
                f"v33b warm-start {key} must be 0-ULP",
            )

        v32 = _artifact_path("entity_token_v32b_seg16.pt")
        if v32 is None:
            self.skipTest("v32b seg16 checkpoint not readable")
        flags = dict(
            device="cpu",
            dropout=0.0,
            policy_head_mode="pointer_v1",
            use_post_readout_queries=True,
            num_readout_queries=4,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
        )
        r32, *_ = load_token_checkpoint(v32, **flags)
        s32, s32_cfg, *_ = load_token_checkpoint(
            v32, **flags, use_physics_skip=True, physics_skip_dim=64
        )
        self.assertTrue(s32_cfg["use_physics_skip"])
        for name in (
            "pointer_type_head_combat",
            "pointer_type_head_shop",
            "value_head_combat",
            "value_head_shop",
        ):
            rw = getattr(r32, name).weight.detach()
            sw = getattr(s32, name).weight.detach()
            self.assertEqual(tuple(sw.shape), (rw.shape[0], rw.shape[1] + 64), name)
            self.assertTrue(torch.equal(sw[:, : rw.shape[1]], rw), name)
            self.assertEqual(float(sw[:, rw.shape[1] :].abs().max()), 0.0, name)
        r32.eval()
        s32.eval()
        r32.use_bf16_autocast = False
        s32.use_bf16_autocast = False
        with torch.no_grad():
            out_r32 = r32(g, groups, cats, pad)
            out_s32 = s32(g, groups, cats, pad, physics_summary=zero_ps)
        for key in ("policy_logits", "value", "value_logits", "p_win_logit", "ante_pred"):
            self.assertTrue(
                torch.equal(out_r32[key].float(), out_s32[key].float()),
                f"v32b warm-start {key} must be 0-ULP",
            )

    def test_repr_health_reports_pol_val_e90_dorm_and_layer_for_skip_model(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.diagnostics.repr_health import ReprHealthCollector
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(19)
        model = BalatroEntityTokenTransformer(
            **self._tiny_kwargs(
                num_layers=2, use_physics_skip=True, physics_skip_dim=64
            )
        )
        model.eval()
        collector = ReprHealthCollector(model, max_blind=32, max_shop=32)
        g, groups, cats, pad = self._synthetic_batch(model, bsz=8, pad_last=True)
        ps = torch.randn(8, 64)
        phases = np.asarray([1, 3, 1, 3, 1, 3, 1, 3], dtype=np.int64)
        with torch.no_grad():
            out = model(g, groups, cats, pad, physics_summary=ps)
        collector.record_batch(out, pad, phases)
        report = collector.finalize()
        for key in (
            "policy_head_in_eff_rank_ctr",
            "policy_head_in_e90",
            "value_head_in_eff_rank_ctr",
            "value_head_in_e90",
            "dormant_pct_mean",
            "dormant_pct_per_layer",
            "layer_eff_ranks",
            "layer_e90",
            "final_cls_e90",
            "mean_pool_e90",
            "query_readout_e90",
        ):
            self.assertIn(key, report, key)
        self.assertGreater(int(report["policy_head_in_e90"]), 0)
        self.assertGreater(int(report["value_head_in_e90"]), 0)
        self.assertLessEqual(int(report["policy_head_in_e90"]), int(model.head_in_dim))
        self.assertLessEqual(int(report["value_head_in_e90"]), int(model.head_in_dim))
        self.assertEqual(len(report["dormant_pct_per_layer"]), 2)
        self.assertEqual(len(report["layer_eff_ranks"]), 2)
        self.assertEqual(len(report["layer_e90"]), 2)
        self.assertTrue(math.isfinite(float(report["dormant_pct_mean"])))
        for val in report["layer_eff_ranks"]:
            self.assertTrue(math.isfinite(float(val)))
        self.assertTrue(all(v >= 0 for v in report["layer_e90"]))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch+numpy required")
class TestRolloutBufferAndNativeSummary(unittest.TestCase):
    def test_rollout_buffer_layout_append_only_and_summary_roundtrip(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            compute_rollout_buffer_layout,
        )
        from balatro_fsd.training.token_encoder import (
            NUM_CAT_FIELDS,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_online import (
            PRIV_DIM,
            global_token_dim_for_version,
            group_flat_dim_for_version,
        )

        base = compute_rollout_buffer_layout(
            8,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        skip = compute_rollout_buffer_layout(
            8,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        for key, spec in base["fields"].items():
            self.assertIn(key, skip["fields"])
            self.assertEqual(skip["fields"][key], spec, key)
        extra = [k for k in skip["fields"] if k not in base["fields"]]
        self.assertEqual(extra, ["physics_summary"])
        ps_spec = skip["fields"]["physics_summary"]
        self.assertEqual(ps_spec["offset"] % 64, 0)
        self.assertEqual(ps_spec["shape"], [8, 64])
        self.assertEqual(ps_spec["dtype"], "float32")
        self.assertEqual(ps_spec["nbytes"], 8 * 64 * 4)
        self.assertEqual(list(skip["fields"].keys())[-1], "physics_summary")

        buf = TokenRolloutBuffer(
            4,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        self.assertEqual(buf.physics_summary.shape, (4, 64))
        gdim = global_token_dim_for_version("v9_all_deck")
        gflat = group_flat_dim_for_version("v9_all_deck")
        gbuf = np.arange(2 * gdim, dtype=np.float32).reshape(2, gdim)
        grpbuf = np.zeros((2, gflat), dtype=np.float32)
        catbuf = np.zeros((2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS), dtype=np.int64)
        padbuf = np.zeros((2, TOKEN_SEQ_LEN), dtype=np.uint8)
        maskbuf = np.ones((2, 36), dtype=np.uint8)
        psbuf = np.arange(2 * 64, dtype=np.float32).reshape(2, 64) / 7.0
        indices = np.asarray([0, 3], dtype=np.int64)
        buf.write_native_observations_at(
            indices,
            global_buf=gbuf,
            group_buf=grpbuf,
            cat_buf=catbuf,
            pad_buf=padbuf,
            action_mask=maskbuf,
            physics_summary_buf=psbuf,
        )
        self.assertTrue(np.array_equal(buf.physics_summary[indices], psbuf))
        batch = buf.batch_tensors(indices, device=torch.device("cpu"))
        self.assertIn("physics_summary", batch)
        self.assertTrue(
            np.array_equal(batch["physics_summary"].numpy(), psbuf)
        )
        buf.zero_in_place()
        self.assertTrue(np.all(buf.physics_summary == 0.0))
        with self.assertRaises(ValueError):
            buf.write_native_observations_at(
                indices,
                global_buf=gbuf,
                group_buf=grpbuf,
                cat_buf=catbuf,
                pad_buf=padbuf,
                action_mask=maskbuf,
                physics_summary_buf=None,
            )

        legacy = TokenRolloutBuffer(
            4,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
        )
        self.assertFalse(hasattr(legacy, "physics_summary"))
        legacy.write_native_observations_at(
            indices,
            global_buf=gbuf,
            group_buf=grpbuf,
            cat_buf=catbuf,
            pad_buf=padbuf,
            action_mask=maskbuf,
        )
        legacy_batch = legacy.batch_tensors(indices, device=torch.device("cpu"))
        self.assertNotIn("physics_summary", legacy_batch)
        # Legacy path ignores unused summary width fields.
        self.assertEqual(PRIV_DIM, 32)

    def test_native_arena_and_env_physics_summary_optional_and_bit_exact_tokens(
        self,
    ) -> None:
        import numpy as np

        from balatro_fsd._native import NativeEvalArena, NativeHybridVecEnv, hybrid_obs_dim
        from balatro_fsd.training.token_encoder import (
            ENTITY_SLOTS,
            NUM_CAT_FIELDS,
            PHYSICS_SUMMARY_DIM,
            TOKEN_SEQ_LEN,
        )
        from balatro_fsd.training.token_online import (
            PRIV_DIM,
            global_token_dim_for_version,
            group_flat_dim_for_version,
        )

        obs_version = "v9_all_deck"
        gdim = global_token_dim_for_version(obs_version)
        gflat = group_flat_dim_for_version(obs_version)
        arena = NativeEvalArena(
            n_games=2,
            seed_prefix="V34_PS_ARENA_",
            seed_offset=0,
            stake=1,
            n_slots=2,
            n_threads=1,
            max_steps=100,
            num_macro_actions=36,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck="b_red",
            back=None,
        )
        obs = np.empty((2, hybrid_obs_dim()), dtype=np.float32)
        masks = np.empty((2, 36), dtype=np.uint8)
        k = int(arena.write_batch_into(obs, masks))
        self.assertEqual(k, 2)
        summary = np.full((k, PHYSICS_SUMMARY_DIM), -7.0, dtype=np.float32)
        self.assertEqual(int(arena.write_physics_summary_into(summary)), k)
        self.assertTrue(np.isfinite(summary).all())
        self.assertTrue(np.isfinite(summary[:, 50:]).all())
        self.assertTrue(bool(np.any(summary[:, 50:] != 0.0)))
        self.assertGreater(float(np.abs(summary).sum()), 0.0)
        with self.assertRaises(ValueError):
            arena.write_physics_summary_into(np.empty((1, PHYSICS_SUMMARY_DIM), dtype=np.float32))
        actions = np.asarray(
            [int(np.argmax(masks[row])) for row in range(k)], dtype=np.int64
        )
        arena.step_batch_i64(actions, 0.0)
        k2 = int(arena.write_batch_into(obs, masks))
        if k2 > 0:
            summary2 = np.zeros((k2, PHYSICS_SUMMARY_DIM), dtype=np.float32)
            self.assertEqual(int(arena.write_physics_summary_into(summary2)), k2)
            self.assertTrue(np.isfinite(summary2).all())
            self.assertTrue(np.isfinite(summary2[:, 50:]).all())

        def make_env(prefix: str) -> NativeHybridVecEnv:
            return NativeHybridVecEnv(
                n_envs=2,
                n_threads=2,
                stake=1,
                seed_prefix=prefix,
                max_steps=100,
                reward_mode="v2",
                num_macro_actions=36,
                stop_on_win=True,
                obs_version=obs_version,
            )

        env_a = make_env("V34_PS_ENV_")
        env_b = make_env("V34_PS_ENV_")

        def make_bufs():
            return {
                "obs": np.zeros((2, hybrid_obs_dim()), dtype=np.float32),
                "masks": np.zeros((2, 36), dtype=np.uint8),
                "g": np.zeros((2, gdim), dtype=np.float32),
                "grp": np.zeros((2, gflat), dtype=np.float32),
                "cat": np.zeros((2, ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64),
                "pad": np.zeros((2, TOKEN_SEQ_LEN), dtype=np.uint8),
                "priv": np.zeros((2, PRIV_DIM), dtype=np.float32),
                "ps": np.zeros((2, PHYSICS_SUMMARY_DIM), dtype=np.float32),
            }

        a = make_bufs()
        b = make_bufs()
        env_a.reset_all_priv_into(
            a["obs"],
            a["masks"],
            a["g"],
            a["grp"],
            a["cat"].reshape(2, -1),
            a["pad"],
            a["priv"],
            physics_summary=a["ps"],
        )
        env_b.reset_all_priv_into(
            b["obs"],
            b["masks"],
            b["g"],
            b["grp"],
            b["cat"].reshape(2, -1),
            b["pad"],
            b["priv"],
        )
        self.assertTrue(
            np.array_equal(a["g"].view(np.uint32), b["g"].view(np.uint32))
        )
        self.assertTrue(np.array_equal(a["grp"].view(np.uint32), b["grp"].view(np.uint32)))
        self.assertTrue(np.array_equal(a["cat"], b["cat"]))
        self.assertTrue(np.array_equal(a["pad"], b["pad"]))
        self.assertTrue(np.array_equal(a["masks"], b["masks"]))
        self.assertTrue(np.isfinite(a["ps"]).all())
        self.assertTrue(np.isfinite(a["ps"][:, 50:]).all())
        self.assertTrue(bool(np.any(a["ps"][:, 50:] != 0.0)))
        self.assertGreater(float(np.abs(a["ps"]).sum()), 0.0)
        with self.assertRaises(ValueError):
            env_a.reset_all_priv_into(
                a["obs"],
                a["masks"],
                a["g"],
                a["grp"],
                a["cat"].reshape(2, -1),
                a["pad"],
                a["priv"],
                physics_summary=np.zeros((2, PHYSICS_SUMMARY_DIM - 1), dtype=np.float32),
            )

    def test_collector_pingpong_rollout_buffer_and_anchor_paths_skip_summary(
        self,
    ) -> None:
        import numpy as np
        import torch

        from balatro_fsd.env.hybrid_env import DEFAULT_REWARD_CONFIG
        from balatro_fsd.training.native_collector import (
            NativePingPongRolloutState,
            NativeTokenRolloutState,
            collect_rollout_native,
            collect_rollout_native_pingpong,
        )
        from balatro_fsd.training.rollout_buffer import (
            evaluate_buffer,
            fill_anchor_logits,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(23)
        model = BalatroEntityTokenTransformer(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            enable_subset_scorer=True,
            policy_head_mode="pointer_v1",
            obs_version="v9_all_deck",
            critic_mode="hl_gauss",
            critic_num_bins=51,
            critic_sigma_ratio=0.75,
            use_post_readout_queries=True,
            num_readout_queries=2,
            use_split_phase_heads=True,
            readout_fuse_mode="concat",
            play_score_prior_init=0.0,
            use_physics_skip=True,
            physics_skip_dim=64,
            use_bf16_autocast=False,
        )
        model.eval()
        device = torch.device("cpu")
        common = dict(
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            hard_seeds=None,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v9_all_deck",
            use_physics_skip=True,
            physics_skip_dim=64,
        )
        state = NativeTokenRolloutState(
            n_envs=2,
            n_threads=2,
            stake=1,
            seed_prefix="V34_COLLECT_",
            max_steps=50,
            **common,
        )
        buf, _adv, _ret, info = collect_rollout_native(
            model=model,
            teacher_policy=None,
            device=device,
            teacher_device=device,
            n_envs=2,
            n_threads=2,
            rollout_steps=4,
            cycle_prefix="V34_COLLECT_",
            stake=1,
            max_steps=50,
            action_mode="argmax",
            generator=torch.Generator().manual_seed(7),
            value_std=1.0,
            gamma=0.996,
            gae_lambda=0.96,
            state=state,
            **common,
        )
        self.assertTrue(buf.use_physics_skip)
        self.assertEqual(buf.size, 4)
        self.assertTrue(np.isfinite(buf.log_probs[:4]).all())
        self.assertTrue(np.isfinite(buf.values[:4]).all())
        ps = buf.physics_summary[:4]
        self.assertTrue(np.isfinite(ps).all())
        self.assertTrue(np.isfinite(ps[:, 50:]).all())
        self.assertTrue(bool(np.any(ps[:, 50:] != 0.0)))
        self.assertGreater(float(np.abs(ps).sum()), 0.0)
        self.assertEqual(int(info.get("refused_actions", 0)), 0)

        # Rollout-buffer evaluator and frozen-anchor teacher path consume the skip summary.
        metrics = evaluate_buffer(
            model,
            buf,
            np.zeros(4, dtype=np.float32),
            value_std=1.0,
            device=device,
            batch_size=4,
        )
        self.assertIsInstance(metrics, dict)
        self.assertIn("value_buckets", metrics)
        fill_anchor_logits(model, buf, device=device, batch_size=4)
        self.assertTrue(np.isfinite(buf.teacher_type_log_probs[:4]).all())
        self.assertIsNotNone(buf.teacher_subset_log_probs)
        self.assertIsNotNone(buf.teacher_pointer_entity_log_probs)

        # Ping-pong collector exercises the disjoint device summary buffers.
        pp_state = NativePingPongRolloutState(
            n_envs=2,
            n_threads=2,
            stake=1,
            seed_prefix="V34_PP_",
            max_steps=50,
            **common,
        )
        pp_buf, _pa, _pr, pp_info = collect_rollout_native_pingpong(
            model=model,
            device=device,
            n_envs=2,
            n_threads=2,
            rollout_steps=4,
            cycle_prefix="V34_PP_",
            stake=1,
            max_steps=50,
            reward_mode="pure_win",
            reward_cfg=DEFAULT_REWARD_CONFIG,
            action_mode="argmax",
            generator=torch.Generator().manual_seed(11),
            value_std=1.0,
            gamma=0.996,
            gae_lambda=0.96,
            state=pp_state,
            obs_version="v9_all_deck",
        )
        self.assertTrue(pp_buf.use_physics_skip)
        self.assertEqual(pp_buf.size, 4)
        pps = pp_buf.physics_summary[:4]
        self.assertTrue(np.isfinite(pps).all())
        self.assertTrue(np.isfinite(pps[:, 50:]).all())
        self.assertTrue(bool(np.any(pps[:, 50:] != 0.0)))
        self.assertGreater(float(np.abs(pps).sum()), 0.0)
        self.assertEqual(int(pp_info.get("refused_actions", 0)), 0)


if __name__ == "__main__":
    unittest.main()
