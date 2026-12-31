"""CPU-only real-spawn end-to-end test for async lag1 prefetch overlap."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_async_lag1_spawn_test",
        REPO_ROOT / "scripts" / "train_token_ppo.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestAsyncLag1RealSpawn(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        import balatro_fsd.training.ppo_trainer as ppo

        cls.ppo = ppo

    def _make_privileged_checkpoint(self, path: Path) -> None:
        from balatro_fsd.training.checkpoint import save_token_checkpoint
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = self.ppo.fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            enable_subset_scorer=False,
            use_privileged_critic=True,
            obs_version="v7",
            policy_head_mode="phase_multi",
            play_score_prior_init=0.0,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(**kwargs)
        with torch.no_grad():
            model.critic_mlp.residual[-1].weight.normal_(0.0, 1.0)
        save_token_checkpoint(path, model, cfg, {}, {})

    def test_real_spawn_lag1_run_ppo_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = tmp / "init.pt"
            self._make_privileged_checkpoint(ckpt)
            args = self.train.build_parser().parse_args(
                [
                    "--stage",
                    "ppo",
                    "--checkpoint",
                    str(ckpt),
                    "--out",
                    str(tmp / "out.pt"),
                    "--summary-out",
                    str(tmp / "summary.json"),
                    "--steering-log",
                    str(tmp / "steering.jsonl"),
                    "--cycles",
                    "3",
                    "--n-envs",
                    "1",
                    "--rollout-steps",
                    "2",
                    "--minibatch-size",
                    "2",
                    "--n-epochs",
                    "1",
                    "--eval-batch-size",
                    "2",
                    "--post-eval-interval",
                    "2",
                    "--device",
                    "cpu",
                    "--n-threads",
                    "1",
                    "--torch-threads",
                    "1",
                    "--obs-version",
                    "v7",
                    "--policy-head-mode",
                    "phase_multi",
                    "--no-enable-subset-scorer",
                    "--reward-mode",
                    "pure_win",
                    "--kl-beta0",
                    "0.0",
                    "--no-amp-bf16",
                    "--no-pwin-tie-score-ratio",
                    "--max-steps",
                    "4",
                    "--seed-prefix",
                    "ASYNC_LAG1_SPAWN_TEST_",
                    "--async-ring-buffer",
                    "--async-max-policy-lag-cycles",
                    "2",
                    "--async-prefetch-mode",
                    "lag1",
                ]
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.ppo.run_ppo(
                    args,
                    device=torch.device("cpu"),
                    reward_cfg={},
                    ppo_cfg={},
                )
            summary_path = tmp / "summary.json"
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["runtime_config"]["async_prefetch_mode"], "lag1")
            ring = summary["async_ring_buffer"]
            self.assertEqual(ring["prefetch_mode"], "lag1")
            self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1, 1])
            self.assertEqual(ring["policy_lag_cycles_max"], 1)
            self.assertTrue(ring["public_value_bootstrap"])
            cleanup = ring["cleanup"]
            self.assertIsNotNone(cleanup)
            self.assertTrue(cleanup["child_started"])
            self.assertTrue(cleanup["child_joined"])
            self.assertTrue(cleanup["shm_cleaned"])
            self.assertEqual(cleanup["child_exitcode"], 0)
            self.assertFalse(cleanup["child_terminated"])
            self.assertGreater(int(ring["producer_pid"]), 0)
            cycles = summary["cycles"]
            self.assertEqual(len(cycles), 3)
            self.assertEqual(
                [r["async_ring"]["behavior_weight_generation"] for r in cycles],
                [1, 1, 2],
            )
            self.assertEqual(
                [r["async_ring"]["latest_published_generation"] for r in cycles],
                [1, 2, 3],
            )
            self.assertEqual(
                [r["async_ring"]["post_update_weight_generation"] for r in cycles],
                [2, 3, 4],
            )
            self.assertEqual(
                [r["async_ring"]["prefetch_weight_generation"] for r in cycles],
                [1, 2, None],
            )
            self.assertEqual(
                [r["async_ring"]["prefetch_slot"] for r in cycles],
                ["B", "A", None],
            )
            for rec in cycles:
                rollout = rec["rollout"]
                self.assertTrue(rollout["public_value_baseline"])
                self.assertTrue(rollout["public_bootstrap_baseline"])
                self.assertEqual(rollout["public_bootstrap_source"], "producer")
                # Legacy privileged critic (no value_pub head) safely falls back
                # to learner public forward and preserves legacy offset semantics.
                self.assertEqual(rollout["public_baseline_source"], "learner_forward")
                self.assertFalse(rollout["public_baseline_skipped_forward"])
                self.assertEqual(
                    rec["async_ring"]["public_bootstrap_lag_offset_cycles"],
                    rec["async_ring"]["policy_lag_cycles"],
                )
                self.assertNotIn("_bootstrap_values_public", rollout)
                self.assertNotIn("_bootstrap_values", rollout)
                self.assertEqual(rec["async_ring"]["prefetch_mode"], "lag1")
            self.assertEqual(cycles[0]["async_ring"]["overlap_saved_s"], 0.0)
            for rec in cycles[1:]:
                self.assertGreaterEqual(
                    float(rec["async_ring"]["overlap_saved_s"]), 0.0
                )
            steering_path = tmp / "steering.jsonl"
            self.assertTrue(steering_path.exists())
            steering_lines = [
                json.loads(line)
                for line in steering_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(steering_lines), 3)
            self.assertEqual(
                [line["async_ring"]["policy_lag_cycles"] for line in steering_lines],
                [0, 1, 1],
            )
            self.assertEqual(
                [line["async_ring"]["prefetch_mode"] for line in steering_lines],
                ["lag1", "lag1", "lag1"],
            )


if __name__ == "__main__":
    unittest.main()
