"""Unit tests for V42 telemetry hardening and Apple Silicon hardware cap prep."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from balatro_fsd.diagnostics.repr_health import v42_readout_branch_norms
from balatro_fsd.diagnostics.telemetry_sanity import telemetry_sanity_check
from balatro_fsd.training.hardware import resolve_auto_hw_profile
from balatro_fsd.training.segment_runner import _summarize_eval_payload
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)


def _ensure_native_stub() -> None:
    try:
        import balatro_fsd._native  # noqa: F401
        return
    except Exception:
        pass
    mod = types.ModuleType("balatro_fsd._native")

    class _Dummy:
        pass

    for name in ("NativeHybridVecEnv", "NativeEvalArena", "NativeClosedLoopRollout"):
        setattr(mod, name, _Dummy)
    for name in (
        "encode_hybrid_obs_and_mask_json",
        "encode_entity_tokens_json",
        "estimate_boss_impact_json",
        "physics_summary_json",
        "load_warmstart_jsonl",
    ):
        setattr(mod, name, lambda *_a, **_k: "{}")
    mod.hybrid_obs_dim = lambda: 1
    mod.num_macro_actions = lambda: 36
    sys.modules["balatro_fsd._native"] = mod


_ensure_native_stub()

from balatro_fsd.training.ppo_trainer import (  # noqa: E402
    _safe_masked_teacher_kl,
    compute_fresh_episode_stats,
)


class TestFreshEpisodeStats(unittest.TestCase):
    def test_normal_split(self) -> None:
        stats = compute_fresh_episode_stats(
            episodes_finished=100, wins=32, fdr_episodes_completed=20, fdr_wins=2
        )
        self.assertEqual(stats["fresh_episodes"], 80)
        self.assertEqual(stats["fresh_wins"], 30)
        self.assertAlmostEqual(stats["fresh_win_rate_pct"], 37.5, places=2)

    def test_all_fdr_and_clamping(self) -> None:
        stats = compute_fresh_episode_stats(
            episodes_finished=10, wins=3, fdr_episodes_completed=12, fdr_wins=5
        )
        self.assertEqual(stats["fresh_episodes"], 0)
        self.assertEqual(stats["fresh_wins"], 0)
        self.assertEqual(stats["fresh_win_rate_pct"], 0.0)

    def test_zero_episodes(self) -> None:
        stats = compute_fresh_episode_stats(0, 0, 0, 0)
        self.assertEqual(
            stats,
            {"fresh_episodes": 0, "fresh_wins": 0, "fresh_win_rate_pct": 0.0},
        )


class TestV42ReadoutBranchNormsIntegration(unittest.TestCase):
    def test_branch_norms_shape_and_empty_batch(self) -> None:
        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "obs_version": "v11_zero_drop_p2",
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "v42_readout_mode": "balance_gate",
        }
        model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg)).eval()
        bsz = 4
        global_f = torch.zeros(bsz, int(model.global_token_dim), dtype=torch.float32)
        group_f = [
            torch.zeros(bsz, model.group_max_slots[g], model.group_dims[g], dtype=torch.float32)
            for g in model.token_groups
        ]
        cat_ids = torch.zeros(
            bsz, int(model.token_seq_len) - 1, len(model.cat_fields), dtype=torch.long
        )
        pad_mask = torch.zeros(bsz, int(model.token_seq_len), dtype=torch.bool)

        stats = v42_readout_branch_norms(model, global_f, group_f, cat_ids, pad_mask)
        self.assertEqual(stats["mode"], "balance_gate")
        for key in ("cls_l3_norm", "pooled_norm", "final_cls_norm", "pooled_to_cls_ratio"):
            self.assertIn(key, stats)
            self.assertGreaterEqual(float(stats[key]), 0.0)

        empty_groups = [g[:0] for g in group_f]
        empty = v42_readout_branch_norms(
            model, global_f[:0], empty_groups, cat_ids[:0], pad_mask[:0]
        )
        self.assertEqual(empty["cls_l3_norm"], 0.0)
        self.assertEqual(empty["pooled_to_cls_ratio"], 0.0)


class TestSafeMaskedTeacherKL(unittest.TestCase):
    def test_extreme_masked_entries_stay_finite_and_exact(self) -> None:
        valid_s = torch.tensor([[1.2, -0.4, 0.7], [0.5, 0.5, 0.0]], dtype=torch.float32)
        valid_t = torch.tensor([[0.9, -0.1, 0.2], [0.5, 0.5, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True, False], [True, True, False]])

        ref_s = F.log_softmax(valid_s[:, :2], dim=-1)
        ref_t = F.log_softmax(valid_t[:, :2], dim=-1)
        expected = (ref_t.exp() * (ref_t - ref_s)).sum(dim=-1)

        s_bad = valid_s.clone()
        t_bad = valid_t.clone()
        s_bad[0, 2] = 1.0e4
        t_bad[0, 2] = -1.0e9
        s_bad[1, 2] = float("nan")
        t_bad[1, 2] = float("inf")
        s_bad.requires_grad_(True)

        kl = _safe_masked_teacher_kl(s_bad, t_bad, mask, temperature=1.0)
        self.assertTrue(torch.isfinite(kl).all())
        self.assertTrue(torch.allclose(kl, expected, atol=1e-6))
        kl.sum().backward()
        self.assertTrue(torch.isfinite(s_bad.grad).all())
        self.assertEqual(float(s_bad.grad[0, 2].item()), 0.0)
        self.assertEqual(float(s_bad.grad[1, 2].item()), 0.0)

    def test_log_probs_sentinel_excluded_and_all_masked_zero(self) -> None:
        s = torch.tensor([[0.2, 1.1, -0.5], [1.0, 2.0, 3.0]], dtype=torch.float32)
        t_lp = torch.tensor([[-0.3, -1.35, -1.0e9], [0.0, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[True, True, True], [False, False, False]])

        kl = _safe_masked_teacher_kl(s, t_lp, mask, temperature=1.0, is_log_probs=True)
        self.assertTrue(torch.isfinite(kl).all())
        self.assertLess(float(kl[0].item()), 5.0)
        self.assertEqual(float(kl[1].item()), 0.0)


class TestTelemetrySanityCheck(unittest.TestCase):
    def test_pass_payload(self) -> None:
        payload = {
            "games": 100,
            "wins": 40,
            "win_rate_pct": 40.0,
            "val_ece_pwin_g": 0.04,
            "val_brier_pwin": 0.19,
            "async_ring_wait_ratio": 0.12,
            "death_ante_buckets": {"D1-3": 20, "D4-5": 25, "D6-7": 10, "A8_death": 5},
            "collect_elapsed_s": 5.0,
            "async_ring": {"overlap_saved_s": 1.2},
            "metrics_post": {"overall": {"kl_t1": 0.25}},
            "repr_health": {"cls_to_pool_ratio": 1.35},
        }
        report = telemetry_sanity_check(payload, kind="eval")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["warnings"], [])
        self.assertGreater(report["checked_fields"], 5)

    def test_warnings_cover_all_checks(self) -> None:
        bad = {
            "games": 100,
            "wins": 40,
            "death_ante_buckets": {"D1-3": 10, "D4-5": 10, "D6-7": 5, "A8_death": 5},
            "nan_metric": float("nan"),
            "bad_rate": 1.5,
            "bad_pct": 120.0,
            "collect_elapsed_s": 2.0,
            "overlap_saved_s": 3.5,
            "metrics_post": {"overall": {"kl_t1": 87_200_000.0}},
        }
        report = telemetry_sanity_check(bad, kind="train_summary")
        self.assertEqual(report["status"], "WARN")
        joined = "\n".join(report["warnings"])
        self.assertIn("non-finite", joined)
        self.assertIn("death_ante_buckets", joined)
        self.assertIn("outside [0, 1]", joined)
        self.assertIn("outside [0, 100]", joined)
        self.assertIn("overlap_saved_s", joined)
        self.assertIn("kl_t1", joined)

    def test_segment_runner_passthrough(self) -> None:
        sanity = {"status": "PASS", "errors": [], "warnings": [], "checked_fields": 4}
        raw = {
            "results": {
                "student": {
                    "win_rate_pct": 40.0,
                    "mean_ante": 5.5,
                    "wins": 40,
                    "games": 100,
                    "refused_actions": 0,
                    "softlocks": 0,
                    "sla": {"passed": True},
                    "telemetry_sanity": sanity,
                }
            }
        }
        summary = _summarize_eval_payload(raw, "eval.json")
        self.assertEqual(summary["telemetry_sanity"], sanity)


class TestHardwareCapRelaxation(unittest.TestCase):
    def _apple_profile(self, ncpu: int) -> dict[str, object]:
        return {
            "system": "darwin",
            "machine": "arm64",
            "cpu_count": ncpu,
            "ncpu": ncpu,
            "mps_available": True,
            "cuda_available": False,
        }

    def test_apple_silicon_caps(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BFSD_APPLE_MAX_THREADS", None)
            self.assertEqual(resolve_auto_hw_profile(self._apple_profile(30))["n_threads"], 24)
            self.assertEqual(resolve_auto_hw_profile(self._apple_profile(16))["n_threads"], 8)
        with mock.patch.dict(os.environ, {"BFSD_APPLE_MAX_THREADS": "28"}, clear=False):
            self.assertEqual(resolve_auto_hw_profile(self._apple_profile(30))["n_threads"], 28)
        with mock.patch.dict(os.environ, {"BFSD_APPLE_MAX_THREADS": "99"}, clear=False):
            self.assertEqual(resolve_auto_hw_profile(self._apple_profile(30))["n_threads"], 30)
        with (
            mock.patch.dict(os.environ, {"BFSD_APPLE_MAX_THREADS": "bad"}, clear=False),
            self.assertRaises(ValueError),
        ):
            resolve_auto_hw_profile(self._apple_profile(30))


if __name__ == "__main__":
    unittest.main()
