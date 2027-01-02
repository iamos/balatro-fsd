"""Unit tests for the 5 Python-only integrity hardening fixes."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from balatro_fsd.training.ppo_trainer import (
    _classify_param_module,
    apply_head_reset_flags,
    fresh_token_config,
    reset_critic_head,
)
from balatro_fsd.training.token_encoder import PHYSICS_SUMMARY_DIM
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)

REPO = Path(__file__).resolve().parents[2]


def _make_split_dual_model(*, seed: int = 41) -> BalatroEntityTokenTransformer:
    torch.manual_seed(seed)
    cfg = fresh_token_config(
        d_model=64,
        nhead=2,
        num_layers=2,
        dim_feedforward=128,
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
        critic_mode="hl_gauss",
        critic_num_bins=11,
        use_post_readout_queries=True,
        num_readout_queries=2,
        readout_fuse_mode="concat",
        use_split_phase_heads=True,
        use_physics_skip=True,
        physics_skip_dim=PHYSICS_SUMMARY_DIM,
        separate_physics_skip_heads=True,
        use_nonlinear_physics_skip=True,
        use_context_conditioned_physics_skip=True,
        use_aux_survival_head=True,
        use_p_win_head=True,
        use_mean_pool_readout_skip=True,
        use_l2_readout_skip=True,
        use_phase_readout_adapter=True,
        use_dual_privileged_critic=True,
        obs_version="v11_zero_drop_p2",
    )
    model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg, dropout=0.0))
    model.eval()
    return model


def _load_verify_solver_signoff_module():
    path = REPO / "scripts" / "verify_solver_signoff.py"
    spec = importlib.util.spec_from_file_location("verify_solver_signoff_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Stub native import only if the .so is absent in this worktree.
    try:
        spec.loader.exec_module(mod)
    except ModuleNotFoundError:
        fake_native = SimpleNamespace(
            NativeEvalArena=object,
            encode_entity_tokens_json=None,
            estimate_boss_impact_json=None,
            hybrid_obs_dim=lambda: 0,
        )
        with patch.dict(sys.modules, {"balatro_fsd._native": fake_native}):
            spec.loader.exec_module(mod)
    return mod


class TestIntegrityHardening(unittest.TestCase):
    def test_fix1_classify_param_module_routing(self) -> None:
        value_names = [
            "p_win_calib_head.weight",
            "p_win_calib_head.bias",
            "aux_survival_head.weight",
            "aux_survival_head.bias",
            "value_head.weight",
            "value_head_combat.weight",
            "value_head_shop.weight",
            "value_head_priv_combat.weight",
            "value_head_priv_shop.weight",
            "value_skip_combat.weight",
            "value_skip_shop.weight",
            "value_skip_mlp_combat.fc1.weight",
            "value_skip_mlp_shop.fc2.weight",
            "value_priv_skip_combat.weight",
            "value_priv_skip_shop.weight",
            "value_priv_extra_combat.weight",
            "value_priv_skip_mlp_combat.ctx_film.weight",
            "critic_mlp.residual.0.weight",
        ]
        for name in value_names:
            self.assertEqual(_classify_param_module(name), "value_head", name)

        readout_names = [
            "mean_pool_ln.weight",
            "mean_pool_pol_skip.weight",
            "mean_pool_val_skip.weight",
            "l2_pool_ln.weight",
            "l2_pool_pol_skip.weight",
            "l2_pool_val_skip.weight",
            "phase_readout_mp_ln.weight",
            "phase_readout_l2_ln.weight",
            "phase_readout_pol_combat.weight",
            "phase_readout_val_shop.weight",
            "readout_queries",
            "readout_attn.in_proj_weight",
            "readout_norm.weight",
            "readout_proj.weight",
            "context_fuse.weight",
            "norm.weight",
        ]
        for name in readout_names:
            self.assertEqual(_classify_param_module(name), "readout", name)

        encoder_names = [
            "encoder.layers.0.self_attn.in_proj_weight",
            "encoder.layers.1.linear1.weight",
            "global_proj.weight",
            "cls_token",
        ]
        for name in encoder_names:
            self.assertEqual(_classify_param_module(name), "encoder", name)

        # Ensure a real model has zero misclassified head/readout params in "encoder".
        model = _make_split_dual_model()
        for p_name, _ in model.named_parameters():
            grp = _classify_param_module(p_name)
            if p_name.startswith(
                (
                    "p_win_calib_head.",
                    "aux_survival_head.",
                    "value_head_priv_",
                    "value_skip_",
                    "value_priv_",
                )
            ):
                self.assertEqual(grp, "value_head", p_name)
            if p_name.startswith(("mean_pool_", "l2_pool_", "phase_readout_")):
                self.assertEqual(grp, "readout", p_name)

    def test_fix2_train_token_ppo_rejects_sealed_holdout(self) -> None:
        script = REPO / "scripts" / "train_token_ppo.py"
        for prefix in ("GOLD_HOLDOUT1_", "SEALED_HOLDOUT2_"):
            proc = subprocess.run(
                [sys.executable, str(script), "--seed-prefix", prefix],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, f"{prefix}: {proc.stderr}")
            self.assertIn("sealed holdout", proc.stderr.lower())

    def test_fix2_eval_token_transformer_rejects_sealed_holdout(self) -> None:
        script = REPO / "scripts" / "eval_token_transformer.py"
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "dummy.pt"
            torch.save({"config": {"policy_head_mode": "pointer_v1"}}, ckpt)
            for prefix in ("GOLD_HOLDOUT1_", "SEALED_HOLDOUT2_"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--checkpoint",
                        str(ckpt),
                        "--seed-prefix",
                        prefix,
                        "--games",
                        "1",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0, f"{prefix}: should fail")
                self.assertIn(
                    "allow-sealed-holdout-stage-d",
                    proc.stderr + proc.stdout,
                )

                # Even with --allow-sealed-holdout-stage-d, --save-postmortem must refuse.
                pm_path = Path(tmp) / "pm.jsonl.gz"
                proc_pm = subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--checkpoint",
                        str(ckpt),
                        "--seed-prefix",
                        prefix,
                        "--games",
                        "1",
                        "--policy-head-mode",
                        "pointer_v1",
                        "--allow-sealed-holdout-stage-d",
                        "--save-postmortem",
                        str(pm_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc_pm.returncode, 0)
                self.assertIn("save-postmortem refused", proc_pm.stderr + proc_pm.stdout)

    def test_fix3_static_gate_expansion_and_tag_regex(self) -> None:
        mod = _load_verify_solver_signoff_module()
        files = {p.relative_to(REPO).as_posix() for p in mod._static_gate_files()}
        for expected in (
            "crates/balatro-infer/src/anytime_pimc.rs",
            "crates/balatro-infer/src/env_common.rs",
            "crates/balatro-infer/src/discard_subsets.rs",
            "crates/balatro-infer/src/engine.rs",
            "crates/balatro-core/src/action_map.rs",
            "crates/balatro-core/src/public_reseed.rs",
            "crates/balatro-infer/src/eval_arena/arena.rs",
            "crates/balatro-infer/src/eval_arena/metrics.rs",
        ):
            self.assertIn(expected, files)
        self.assertIsNotNone(mod.KEY_RE.search('"tag_investment"'))
        ok, report = mod.static_heuristic_gate()
        self.assertTrue(ok, f"STATIC_GATE failed: {report['failures']}")
        self.assertEqual(report["failures"], [])

    def test_fix4_reset_critic_head_split_dual_and_metadata(self) -> None:
        model = _make_split_dual_model()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.123)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}

        args = SimpleNamespace(
            reset_critic_head=True,
            reset_calibration_heads=False,
            freeze_policy_encoder=False,
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            meta = apply_head_reset_flags(model, args)
        reset_names = meta["critic_heads_reset"]
        self.assertTrue(meta["reset_critic_head"])
        self.assertNotIn("value_head", reset_names)
        self.assertNotIn("critic_mlp", reset_names)
        for expected in (
            "value_head_combat",
            "value_head_shop",
            "value_head_priv_combat",
            "value_head_priv_shop",
            "value_skip_mlp_combat",
            "value_skip_mlp_shop",
            "value_priv_skip_mlp_combat",
            "value_priv_skip_mlp_shop",
        ):
            self.assertIn(expected, reset_names)
        self.assertNotIn("[critic-reset] reinitialized value_head ", buf.getvalue())
        self.assertIn("[critic-reset] reinitialized value_head_combat", buf.getvalue())

        after = model.state_dict()
        reset_prefixes = tuple(f"{n}." for n in reset_names)
        for k, v in before.items():
            if k.startswith(reset_prefixes):
                self.assertFalse(torch.equal(v, after[k]), f"not reset: {k}")
            else:
                self.assertTrue(torch.equal(v, after[k]), f"unexpected change: {k}")

        # Empty stub model resets nothing and reports [].
        empty = torch.nn.Linear(4, 2)
        self.assertEqual(reset_critic_head(empty), [])

    def test_fix5_exit_distill_defensive_float_before_log_softmax(self) -> None:
        src = (
            (REPO / "src" / "balatro_fsd" / "training" / "exit_distill.py").read_text(
                encoding="utf-8"
            )
            + "\n"
            + (REPO / "src" / "balatro_fsd" / "training" / "exit_distill_losses.py").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            src.count("F.log_softmax(s_logits.float().masked_fill("),
            2,
        )
        self.assertEqual(
            src.count("F.log_softmax(s_logits.masked_fill("),
            0,
        )


if __name__ == "__main__":
    unittest.main()
