"""CPU-only tests for v41 p_win FDR replay masking, eval gating, and truncation."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_v41_test", SCRIPTS / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPwinFdrReplayMasking(unittest.TestCase):
    @staticmethod
    def _make_buffer(n: int = 4):
        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(n, pointer_mode=False, obs_version="v7")
        buf.size = n
        buf.global_feats[:] = 0.0
        buf.global_feats[:, 3] = 1.0  # shop phase
        buf.pad_mask[:] = False
        buf.action_mask[:] = False
        buf.action_mask[:, 0] = True
        buf.action_mask[:, 1] = True
        buf.actions[:] = 0
        buf.log_probs[:] = -math.log(2.0)
        buf.values[:] = 0.2
        buf.rewards[:] = 0.0
        buf.dones[:] = False
        buf.truncated[:] = False
        buf.phase_idx[:] = 3
        return buf

    @staticmethod
    def _make_model():
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(5)
        return BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="phase_multi",
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_p_win_head=True,
            use_bf16_autocast=False,
        )

    @staticmethod
    def _make_args(**overrides):
        defaults = dict(
            n_epochs=1,
            minibatch_size=4,
            microbatch_size=4,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.0,
            subset_ent_coef=0.0,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            kl_temp=1.0,
            max_grad_norm=10.0,
            target_kl=None,
            enable_subset_scorer=False,
            value_clip=0.0,
            shop_kl_mult=1.0,
            n_envs=1,
            use_mc_pwin_advantage=False,
            p_win_coef=1.0,
            eval_batch_size=8,
            p_win_lr_mult=1.0,
            p_win_trunk_grad_scale=0.0,
            pwin_calib_mask_fdr_replay=False,
            fdr_mix_ratio=0.25,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def test_derive_mask_from_outcomes_env_major_done_grid(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            derive_pwin_fdr_first_done_by_env,
            derive_pwin_fdr_replay_mask_from_outcomes,
        )

        # Env-major buffer layout: env0=[F,T,F], env1=[T,F,T].
        dones = np.asarray(
            [[False, True, False], [True, False, True]], dtype=bool
        ).reshape(-1)
        # Outcomes are appended step-major/env-minor:
        # t=0 env1 (False), t=1 env0 (True), t=2 env1 (True).
        outcomes = [
            {"is_fdr_restart": False, "won": False},
            {"is_fdr_restart": True, "won": False},
            {"is_fdr_restart": True, "won": True},
        ]
        mask = derive_pwin_fdr_replay_mask_from_outcomes(outcomes, dones, 2)
        expected = np.asarray(
            [[True, True, False], [False, True, True]], dtype=bool
        ).reshape(-1)
        np.testing.assert_array_equal(mask, expected)
        first = derive_pwin_fdr_first_done_by_env(outcomes, dones, 2)
        self.assertEqual(first, {0: True, 1: False})
        # Missing outcomes conservatively map to non-FDR.
        np.testing.assert_array_equal(
            derive_pwin_fdr_replay_mask_from_outcomes([], dones, 2),
            np.zeros(6, dtype=bool),
        )

    def test_fdr_weights_from_sampling_probability_and_weighted_bce(self) -> None:
        from balatro_fsd.training.ppo_trainer import pwin_calib_fdr_replay_weights

        mask = np.asarray([True, False, False, True], dtype=bool)
        weights = pwin_calib_fdr_replay_weights(mask, fdr_mix_ratio=0.25)
        # Non-replay sampling probability is 1 - q = 0.75 -> inverse weight 4/3;
        # replay rows are excluded with weight 0.
        np.testing.assert_allclose(
            weights, np.asarray([0.0, 4.0 / 3.0, 4.0 / 3.0, 0.0], dtype=np.float32)
        )
        logits = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        targets = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        w_t = torch.from_numpy(weights)
        weighted_bce = float((bce * w_t).sum() / w_t.sum())
        non_fdr_bce = float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits[1:3], targets[1:3]
            )
        )
        self.assertAlmostEqual(weighted_bce, non_fdr_bce, places=6)
        weighted_target_rate = float((targets * w_t).sum() / w_t.sum())
        self.assertAlmostEqual(weighted_target_rate, 1.0, places=6)
        unweighted_target_rate = float(targets.mean())
        self.assertAlmostEqual(unweighted_target_rate, 0.5, places=6)
        # q=0 gives unit weight to non-replay rows and still masks replay rows;
        # q=1 still masks replay safely without non-finite weights.
        np.testing.assert_allclose(
            pwin_calib_fdr_replay_weights(mask, fdr_mix_ratio=0.0),
            np.asarray([0.0, 1.0, 1.0, 0.0], dtype=np.float32),
        )
        self.assertEqual(
            float(
                pwin_calib_fdr_replay_weights(mask, fdr_mix_ratio=1.0)[0]
            ),
            0.0,
        )

    def test_ppo_update_masked_fdr_rows_zero_grad_and_preserves_policy_value(
        self,
    ) -> None:
        from balatro_fsd.training.ppo_trainer import ppo_update

        buf = self._make_buffer(4)
        targets = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float32)
        valid = torch.ones(4, dtype=torch.float32)
        mask = np.asarray([True, False, False, True], dtype=bool)
        device = torch.device("cpu")
        returns = np.zeros(4, dtype=np.float32)
        adv = np.asarray([1.0, 0.5, -0.5, -1.0], dtype=np.float32)

        model = self._make_model()
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        opt.zero_grad(set_to_none=True)
        args_on = self._make_args(pwin_calib_mask_fdr_replay=True)
        st_on = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=args_on,
            device=device,
            has_teacher=False,
            p_win_targets_override=targets,
            p_win_valid_override=valid,
            p_win_fdr_replay_mask=mask,
        )
        # Fresh p_win head has zero final weights/bias => logits=0, p=0.5.
        # Non-FDR rows (1,2) targets are both 1 -> BCE = log(2), bias grad = -0.5.
        self.assertAlmostEqual(float(st_on["p_win_loss"]), math.log(2.0), places=5)
        self.assertEqual(int(st_on["pwin_calib_fdr_replay_rows"]), 2)
        self.assertEqual(int(st_on["pwin_calib_fdr_replay_valid_rows"]), 2)
        bias_grad = model.p_win_calib_head[-1].bias.grad
        self.assertIsNotNone(bias_grad)
        self.assertAlmostEqual(float(bias_grad.item()), -0.5, places=5)

        # All rows FDR replay => zero p_win loss and exactly zero p_win gradient.
        model_zero = self._make_model()
        opt_zero = torch.optim.SGD(model_zero.parameters(), lr=0.0)
        opt_zero.zero_grad(set_to_none=True)
        st_zero = ppo_update(
            model=model_zero,
            optimizer=opt_zero,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=args_on,
            device=device,
            has_teacher=False,
            p_win_targets_override=targets,
            p_win_valid_override=valid,
            p_win_fdr_replay_mask=np.ones(4, dtype=bool),
        )
        self.assertEqual(float(st_zero["p_win_loss"]), 0.0)
        zero_grad = model_zero.p_win_calib_head[-1].bias.grad
        self.assertTrue(zero_grad is None or float(zero_grad.abs().max()) == 0.0)

        # Default OFF includes all rows (bias grad = mean(0.5-y) = 0.0) and leaves
        # policy/value losses bit-identical to the opt-in masked run.
        model_off = self._make_model()
        opt_off = torch.optim.SGD(model_off.parameters(), lr=0.0)
        opt_off.zero_grad(set_to_none=True)
        st_off = ppo_update(
            model=model_off,
            optimizer=opt_off,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=self._make_args(pwin_calib_mask_fdr_replay=False),
            device=device,
            has_teacher=False,
            p_win_targets_override=targets,
            p_win_valid_override=valid,
            p_win_fdr_replay_mask=mask,
        )
        self.assertAlmostEqual(float(st_off["p_win_loss"]), math.log(2.0), places=5)
        self.assertEqual(int(st_off["pwin_calib_fdr_replay_rows"]), 0)
        off_grad = model_off.p_win_calib_head[-1].bias.grad
        self.assertIsNotNone(off_grad)
        self.assertAlmostEqual(float(off_grad.item()), 0.0, places=5)
        self.assertAlmostEqual(
            float(st_on["policy_loss"]), float(st_off["policy_loss"]), places=7
        )
        self.assertAlmostEqual(
            float(st_on["value_loss"]), float(st_off["value_loss"]), places=7
        )

    def test_replay_weights_alignment_and_masked_replay_gradient(self) -> None:
        from balatro_fsd.training.policy_math import PwinReplayCache
        from balatro_fsd.training.ppo_trainer import (
            _prepare_pwin_replay_batch_cpu,
            ppo_update,
            pwin_replay_emitted_weights,
        )

        cache = PwinReplayCache(2, max_pending_per_env=8, max_replay_rows=8)
        cache.append_env(
            0, {"global": np.zeros((2, 3), dtype=np.float32)}
        )
        cache.append_env(
            1, {"global": np.ones((3, 3), dtype=np.float32)}
        )
        # Settled order [1, 0]: env 1 is FDR replay (3 rows -> weight 0), env 0 is
        # natural non-replay (2 rows -> weight 4/3 at q=0.25).
        weights = pwin_replay_emitted_weights(
            cache,
            np.asarray([1, 0], dtype=np.int64),
            {0: False, 1: True},
            fdr_mix_ratio=0.25,
        )
        self.assertIsNotNone(weights)
        np.testing.assert_allclose(
            weights,
            np.asarray(
                [0.0, 0.0, 0.0, 4.0 / 3.0, 4.0 / 3.0], dtype=np.float32
            ),
        )

        model = self._make_model()
        buf = self._make_buffer(2)
        rng = np.random.default_rng(11)
        replay_np = {
            "global": rng.normal(size=(2, model.global_token_dim)).astype(np.float32),
            "cat_ids": np.zeros(
                (2, model.token_seq_len - 1, len(model.cat_fields)), dtype=np.int32
            ),
            "pad_mask": np.zeros((2, model.token_seq_len), dtype=bool),
            "targets": np.asarray([1.0, 0.0], dtype=np.float32),
        }
        for name in model.token_groups:
            replay_np[f"group.{name}"] = np.zeros(
                (
                    2,
                    model.group_max_slots[name],
                    model.group_dims[name],
                ),
                dtype=np.float32,
            )
        replay_batch = _prepare_pwin_replay_batch_cpu(
            replay_np, model, row_weights=np.asarray([4.0 / 3.0, 0.0], dtype=np.float32)
        )
        self.assertIn("weights", replay_batch)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        opt.zero_grad(set_to_none=True)
        st = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=np.zeros(2, dtype=np.float32),
            advantages=np.zeros(2, dtype=np.float32),
            beta=0.0,
            args=self._make_args(
                minibatch_size=2,
                microbatch_size=2,
                n_envs=1,
                pwin_calib_mask_fdr_replay=True,
            ),
            device=torch.device("cpu"),
            has_teacher=False,
            p_win_targets_override=torch.zeros(2, dtype=torch.float32),
            p_win_valid_override=torch.zeros(2, dtype=torch.float32),
            p_win_replay_batch=replay_batch,
        )
        self.assertAlmostEqual(float(st["p_win_loss"]), math.log(2.0), places=5)
        self.assertEqual(int(st["pwin_calib_fdr_replay_zero_weight_rows"]), 1)
        bias_grad = model.p_win_calib_head[-1].bias.grad
        self.assertIsNotNone(bias_grad)
        # Only the unweighted row 0 (target 1) contributes: grad = -0.5.
        self.assertAlmostEqual(float(bias_grad.item()), -0.5, places=5)

    def test_replay_weights_subsample_truncation_and_duplicate_envs(self) -> None:
        from balatro_fsd.training.policy_math import PwinReplayCache
        from balatro_fsd.training.ppo_trainer import (
            _prepare_pwin_replay_batch_cpu,
            pwin_replay_emitted_weights,
        )

        model = self._make_model()
        def _mk_block(n_rows: int) -> dict[str, np.ndarray]:
            blk = {
                "global": np.zeros((n_rows, model.global_token_dim), dtype=np.float32),
                "cat_ids": np.zeros(
                    (n_rows, model.token_seq_len - 1, len(model.cat_fields)),
                    dtype=np.int32,
                ),
                "pad_mask": np.zeros((n_rows, model.token_seq_len), dtype=bool),
            }
            for name in model.token_groups:
                blk[f"group.{name}"] = np.zeros(
                    (n_rows, model.group_max_slots[name], model.group_dims[name]),
                    dtype=np.float32,
                )
            return blk

        # total=10 > max_replay_rows=4, with duplicate env ID 0 in settled_envs.
        cache = PwinReplayCache(2, max_pending_per_env=16, max_replay_rows=4)
        cache.append_env(0, _mk_block(6))
        cache.append_env(1, _mk_block(4))
        settled_envs = np.asarray([0, 0, 1], dtype=np.int64)
        settled_targets = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        weights = pwin_replay_emitted_weights(
            cache,
            settled_envs,
            {0: False, 1: True},
            fdr_mix_ratio=0.25,
        )
        replay_np = cache.consume_chunk(
            settled_envs=settled_envs,
            settled_targets=settled_targets,
            discarded_envs=np.asarray([], dtype=np.int64),
        )
        self.assertIsNotNone(weights)
        self.assertIsNotNone(replay_np)
        assert weights is not None and replay_np is not None
        self.assertEqual(len(weights), len(replay_np["targets"]))
        self.assertEqual(len(weights), 4)
        batch = _prepare_pwin_replay_batch_cpu(
            replay_np, model, row_weights=weights
        )
        self.assertEqual(int(batch["weights"].shape[0]), 4)

    def test_classify_param_module_v41_readout_and_adapters(self) -> None:
        from balatro_fsd.training.ppo_trainer import _classify_param_module

        self.assertEqual(
            _classify_param_module("v41_cls_readout_ln.weight"), "readout"
        )
        self.assertEqual(
            _classify_param_module("v41_cls_readout_proj.weight"), "readout"
        )
        self.assertEqual(
            _classify_param_module("new_feat_group_projs.jokers.weight"), "encoder"
        )
        self.assertEqual(
            _classify_param_module("new_feat_global_proj.weight"), "encoder"
        )

    def test_cli_flag_wiring_default_off(self) -> None:
        from balatro_fsd.cli_presets import effective_config_json
        from balatro_fsd.training.ppo_trainer import validate_wth_cli_args

        train = _load_train_module()
        parser = train.build_parser()
        defaults = parser.parse_args(["--stage", "ppo"])
        self.assertFalse(bool(defaults.pwin_calib_mask_fdr_replay))
        enabled = parser.parse_args(
            ["--stage", "ppo", "--pwin-calib-mask-fdr-replay"]
        )
        self.assertTrue(bool(enabled.pwin_calib_mask_fdr_replay))
        cfg = json.loads(effective_config_json(enabled))
        self.assertTrue(cfg["pwin_calib_mask_fdr_replay"])
        validate_wth_cli_args(defaults)
        validate_wth_cli_args(SimpleNamespace())


class TestEvalGatingAndTruncationTelemetry(unittest.TestCase):
    def test_value_calibration_reliability_and_mean_pwin(self) -> None:
        from balatro_fsd.diagnostics.repr_health import ValueCalibrationTracker

        tracker = ValueCalibrationTracker(num_bins=10)
        tracker.record_batch(
            ["g1", "g1", "g2"],
            np.asarray([0.9, 0.9, 0.5], dtype=np.float32),
        )
        metrics = tracker.finalize_metrics(
            [
                {"seed": "g1", "won": True},
                {"seed": "g2", "won": False},
            ]
        )
        self.assertAlmostEqual(metrics["mean_pred"], (0.9 + 0.9 + 0.5) / 3.0, places=5)
        self.assertAlmostEqual(metrics["mean_target"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(metrics["mean_pred_game_weighted"], 0.7, places=5)
        self.assertAlmostEqual(metrics["mean_target_game_weighted"], 0.5, places=5)
        self.assertEqual(metrics["n_valid"], 3)
        self.assertEqual(metrics["n_games"], 2)
        self.assertEqual(len(metrics["reliability"]), 10)
        self.assertEqual(len(metrics["reliability_game_weighted"]), 10)
        step_rel = {row["bin"]: row for row in metrics["reliability"]}
        game_rel = {row["bin"]: row for row in metrics["reliability_game_weighted"]}
        # float32 0.9 -> int(0.9 * 10) == 8 under legacy bin assignment; bin 8 has
        # two steps from g1 with target 1 -> mean_pred 0.9, target 1.0.
        self.assertEqual(step_rel[8]["count"], 2)
        self.assertAlmostEqual(step_rel[8]["mean_pred"], 0.9, places=6)
        self.assertAlmostEqual(step_rel[8]["mean_target"], 1.0, places=6)
        self.assertAlmostEqual(step_rel[8]["weight"], 2.0 / 3.0, places=6)
        # Game-weighted bin 8 gets 0.5 total weight from g1 (1/2 split over 2 steps).
        self.assertAlmostEqual(game_rel[8]["weight"], 0.5, places=6)
        self.assertAlmostEqual(game_rel[8]["mean_pred"], 0.9, places=6)
        self.assertAlmostEqual(game_rel[8]["abs_gap"], 0.1, places=6)
        self.assertEqual(step_rel[5]["count"], 1)
        self.assertAlmostEqual(step_rel[5]["abs_gap"], 0.5, places=6)

    def test_eval_gating_prefers_game_weighted_pwin_with_legacy_fallback(
        self,
    ) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            compute_eval_diagnostic_flags,
            select_pwin_calib_ece,
        )

        # Legacy step-weighted high, game-weighted low -> no PWIN_CALIB_HIGH.
        flags_good = compute_eval_diagnostic_flags(
            games=500,
            repr_health={
                "val_ece_pwin": 0.12,
                "val_ece_pwin_game_weighted": 0.04,
            },
        )
        self.assertNotIn("PWIN_CALIB_HIGH", flags_good)
        flags_good_alias = compute_eval_diagnostic_flags(
            games=500,
            repr_health={
                "val_ece_pwin": 0.12,
                "val_ece_pwin_g": 0.039,
            },
        )
        self.assertNotIn("PWIN_CALIB_HIGH", flags_good_alias)
        # Game-weighted high, legacy low -> flag (primary metric wins).
        flags_bad = compute_eval_diagnostic_flags(
            games=500,
            repr_health={
                "val_ece_pwin": 0.02,
                "val_ece_pwin_g": 0.12,
            },
        )
        self.assertIn("PWIN_CALIB_HIGH", flags_bad)
        # Old eval JSON with only step-weighted val_ece_pwin still gates.
        flags_legacy = compute_eval_diagnostic_flags(
            games=500,
            repr_health={"val_ece_pwin": 0.12},
        )
        self.assertIn("PWIN_CALIB_HIGH", flags_legacy)
        # Non-finite primary falls back to legacy finite value.
        val, source = select_pwin_calib_ece(
            {"val_ece_pwin_g": float("nan"), "val_ece_pwin": 0.12}
        )
        self.assertAlmostEqual(val, 0.12)
        self.assertEqual(source, "val_ece_pwin")

    def test_extract_gold_diag_metrics_new_and_old_json(self) -> None:
        mod_spec = importlib.util.spec_from_file_location(
            "run_v32a_converge_v41_test", SCRIPTS / "run_v32a_converge.py"
        )
        assert mod_spec is not None and mod_spec.loader is not None
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules[mod_spec.name] = mod
        mod_spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            new_json = td_p / "new.json"
            new_json.write_text(
                json.dumps(
                    {
                        "results": {
                            "student": {
                                "games": 500,
                                "val_ece_pwin_g": 0.031,
                                "repr_health": {
                                    "val_ece_pwin": 0.0872,
                                    "val_ece_pwin_g": 0.031,
                                    "val_pwin_mean_pred_game_weighted": 0.25,
                                    "val_pwin_reliability_game_weighted": [
                                        {"bin": 0, "weight": 0.5}
                                    ],
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            diag_new = mod.extract_gold_diag_metrics(new_json)
            self.assertAlmostEqual(diag_new["val_ece_pwin"], 0.0872)
            self.assertAlmostEqual(diag_new["val_ece_pwin_g"], 0.031)
            self.assertAlmostEqual(diag_new["val_ece_pwin_game_weighted"], 0.031)
            self.assertAlmostEqual(
                diag_new["val_pwin_mean_pred_game_weighted"], 0.25
            )
            self.assertEqual(len(diag_new["val_pwin_reliability_game_weighted"]), 1)

            old_json = td_p / "old.json"
            old_json.write_text(
                json.dumps(
                    {
                        "results": {
                            "student": {
                                "games": 500,
                                "val_ece_pwin": 0.0872,
                                "repr_health": {"val_ece_pwin": 0.0872},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            diag_old = mod.extract_gold_diag_metrics(old_json)
            self.assertAlmostEqual(diag_old["val_ece_pwin"], 0.0872)
            self.assertIsNone(diag_old["val_ece_pwin_g"])
            # Old JSON without repr_health pwin still returns defaults safely.
            self.assertIsNone(diag_old["val_pwin_reliability"])

    def test_token_truncation_delta_warning_and_eval_telemetry(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            build_truncation_eval_telemetry,
            format_token_truncation_warning,
            token_truncation_delta,
            token_truncation_snapshot,
        )

        prev = {"counts": {"hand": 1, "shop": 1}, "total": 2}
        cur = {"counts": {"hand": 2, "shop": 1, "consumables": 3}, "total": 6}
        delta = token_truncation_delta(cur, prev)
        self.assertEqual(delta["counts"]["hand"], 1)
        self.assertEqual(delta["counts"]["shop"], 0)
        self.assertEqual(delta["counts"]["consumables"], 3)
        self.assertEqual(delta["total"], 4)
        # Snapshot recomputes total from groups (ignores/mends stale total).
        snap = token_truncation_snapshot({"counts": {"hand": 2}, "total": 999})
        self.assertEqual(snap["total"], 2)
        # Counter reset (negative delta) clamps to zero instead of double counting.
        reset_delta = token_truncation_delta(
            {"counts": {"hand": 0}}, {"counts": {"hand": 5}}
        )
        self.assertEqual(reset_delta["total"], 0)
        # Zero delta produces no warning.
        self.assertIsNone(
            format_token_truncation_warning(
                token_truncation_delta(cur, cur), cur, context="zero"
            )
        )
        msg = format_token_truncation_warning(delta, cur, context="ppo cycle=7")
        self.assertIsNotNone(msg)
        assert msg is not None
        self.assertIn("[warn][token-truncation]", msg)
        self.assertIn("ppo cycle=7", msg)
        self.assertIn("delta_total=4", msg)
        self.assertIn("cumulative_total=6", msg)
        self.assertIn("'hand': 1", msg)
        self.assertIn("'consumables': 3", msg)

        # Eval helper emits warning only when nonzero and distinguishes delta/cumulative.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cumulative, d, telemetry, warning = build_truncation_eval_telemetry(
                {"counts": {"hand": 0, "shop": 0}, "total": 0},
                context="eval_zero",
            )
        self.assertEqual(buf.getvalue(), "")
        self.assertIsNone(warning)
        self.assertEqual(d["total"], 0)
        self.assertEqual(telemetry["delta_total"], 0)
        self.assertEqual(telemetry["cumulative_total"], 0)
        self.assertFalse(telemetry["warning_emitted"])
        self.assertEqual(cumulative["total"], 0)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cumulative, d, telemetry, warning = build_truncation_eval_telemetry(
                {"counts": {"hand": 2, "shop": 1}, "total": 3},
                context="eval_student",
            )
        self.assertIsNotNone(warning)
        self.assertIn("[warn][token-truncation]", buf.getvalue())
        self.assertIn("eval_student", buf.getvalue())
        self.assertEqual(d["total"], 3)
        self.assertEqual(telemetry["delta_total"], 3)
        self.assertEqual(telemetry["cumulative_total"], 3)
        self.assertTrue(telemetry["warning_emitted"])
        self.assertEqual(cumulative["counts"]["hand"], 2)


if __name__ == "__main__":
    unittest.main()
