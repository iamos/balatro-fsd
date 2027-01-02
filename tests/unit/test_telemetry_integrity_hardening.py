"""Tests for Telemetry Integrity Hardening in ``ppo_trainer.py``.

Stdlib AST/structural/math tests always run with plain ``python3`` (no torch
required). Behavioral PyTorch tests run automatically when ``torch`` is
available in ``TORCH_PY`` (CPU-only).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
PPO_TRAINER_PATH = REPO_ROOT / "src" / "balatro_fsd" / "training" / "ppo_trainer.py"
_HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("numpy") is not None
)


def _read_ppo_tree() -> tuple[str, ast.Module]:
    src = PPO_TRAINER_PATH.read_text(encoding="utf-8")
    return src, ast.parse(src, filename=str(PPO_TRAINER_PATH))


def _find_func(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    # Functions decomposed out of ppo_trainer.py into cohesive sibling modules.
    for sibling in ("ppo_eval_telemetry.py", "ppo_optim.py", "ppo_gae.py", "ppo_pwin.py"):
        sib_path = Path(__file__).resolve().parents[2] / "src/balatro_fsd/training" / sibling
        if sib_path.exists():
            sib_tree = ast.parse(sib_path.read_text(encoding="utf-8"))
            for node in sib_tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    return node
    raise AssertionError(f"Function {name!r} not found in ppo_trainer.py")


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _kwarg_names(func: ast.FunctionDef) -> set[str]:
    names = {arg.arg for arg in func.args.args}
    names.update(arg.arg for arg in func.args.kwonlyargs)
    return names


def _dict_keys_for_assign(func: ast.FunctionDef, target_name: str) -> set[str]:
    keys: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            if any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets):
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].value, ast.Name)
            and node.targets[0].value.id == target_name
            and isinstance(node.targets[0].slice, ast.Constant)
            and isinstance(node.targets[0].slice.value, str)
        ):
            keys.add(node.targets[0].slice.value)
    return keys


def _kw_is_const(call: ast.Call, kw_name: str, value: object) -> bool:
    for kw in call.keywords:
        if kw.arg == kw_name and isinstance(kw.value, ast.Constant):
            return kw.value.value == value
    return False


def _kw_is_name(call: ast.Call, kw_name: str, name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == kw_name and isinstance(kw.value, ast.Name):
            return kw.value.id == name
    return False


def _simulate_masked_type_kl_scaling(
    s_logits: list[float],
    t_log_probs: list[float],
    mask: list[bool],
    temperature: float,
) -> float:
    """Pure-Python mirror of ``policy_math.masked_type_teacher_kl``."""
    t_m = [tv if m else -1.0e9 for tv, m in zip(t_log_probs, mask, strict=False)]
    s_m = [sv if m else -1.0e9 for sv, m in zip(s_logits, mask, strict=False)]
    inv_t = 1.0 / float(temperature)
    t_sc = [v * inv_t for v in t_m]
    s_sc = [v * inv_t for v in s_m]
    t_max = max(t_sc)
    s_max = max(s_sc)
    t_lse = t_max + math.log(sum(math.exp(v - t_max) for v in t_sc))
    s_lse = s_max + math.log(sum(math.exp(v - s_max) for v in s_sc))
    t_lp = [v - t_lse for v in t_sc]
    s_lp = [v - s_lse for v in s_sc]
    kl = sum(math.exp(tl) * (tl - sl) for tl, sl in zip(t_lp, s_lp, strict=False))
    return kl * (float(temperature) ** 2)


class TestTelemetryIntegrityStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.src, self.tree = _read_ppo_tree()
        self.ppo_update_fn = _find_func(self.tree, "ppo_update")
        self.eval_fn = _find_func(self.tree, "eval_pre_and_staleness")
        self.run_ppo_fn = _find_func(self.tree, "run_ppo")

    def test_task1_sentinel_1p5x_ratio_reproduction(self) -> None:
        # Documents why T=1.5 / T=1.0 equals exact 1.5000 when a -1e9 sentinel
        # dominates a temperature-invariant teacher-supported slot (p_t ~= 1.0)
        # in unsafe masked KL: (1e9 / T) * T^2 = 1e9 * T. Mixing with ordinary
        # finite rows preserves the ~1.5000x ratio while keeping teacher_entropy > 0.
        kl1_spike = _simulate_masked_type_kl_scaling(
            s_logits=[-1.0e9, 0.0, 0.0],
            t_log_probs=[0.0, -50.0, -1.0e9],
            mask=[True, True, False],
            temperature=1.0,
        )
        kl15_spike = _simulate_masked_type_kl_scaling(
            s_logits=[-1.0e9, 0.0, 0.0],
            t_log_probs=[0.0, -50.0, -1.0e9],
            mask=[True, True, False],
            temperature=1.5,
        )
        kl1_norm = _simulate_masked_type_kl_scaling(
            s_logits=[0.5, -0.5, 0.0],
            t_log_probs=[-0.3, -1.35, -1.0e9],
            mask=[True, True, False],
            temperature=1.0,
        )
        kl15_norm = _simulate_masked_type_kl_scaling(
            s_logits=[0.5, -0.5, 0.0],
            t_log_probs=[-0.3, -1.35, -1.0e9],
            mask=[True, True, False],
            temperature=1.5,
        )
        mean_kl1 = 0.0872 * kl1_spike + 0.9128 * kl1_norm
        mean_kl15 = 0.0872 * kl15_spike + 0.9128 * kl15_norm
        self.assertGreater(mean_kl1, 8.0e7)
        self.assertAlmostEqual(mean_kl15 / mean_kl1, 1.5, places=6)

    def test_task1_run_ppo_uses_safe_eval_with_has_teacher_gate(self) -> None:
        # run_ppo must never bypass has_teacher gating via rollout_buffer.evaluate_buffer.
        eval_buf_calls = [
            n for n in ast.walk(self.run_ppo_fn)
            if isinstance(n, ast.Call) and _call_name(n) == "evaluate_buffer"
        ]
        self.assertEqual(eval_buf_calls, [])

        # eval_pre_and_staleness must accept compute_staleness and never call unsafe KL helpers.
        self.assertIn("compute_staleness", _kwarg_names(self.eval_fn))
        unsafe_kl_calls = [
            n for n in ast.walk(self.eval_fn)
            if isinstance(n, ast.Call)
            and _call_name(n) in ("masked_type_teacher_kl", "masked_teacher_kl")
        ]
        self.assertEqual(unsafe_kl_calls, [])

        # Both metrics_pre (non-async) and metrics_post must pass has_teacher=has_teacher_cycle
        # and compute_staleness=False.
        eps_calls = [
            n for n in ast.walk(self.run_ppo_fn)
            if isinstance(n, ast.Call) and _call_name(n) == "eval_pre_and_staleness"
        ]
        self.assertGreaterEqual(len(eps_calls), 3)
        gated_calls = [
            c for c in eps_calls
            if _kw_is_name(c, "has_teacher", "has_teacher_cycle")
        ]
        self.assertEqual(len(gated_calls), len(eps_calls))
        no_stale_calls = [
            c for c in gated_calls
            if _kw_is_const(c, "compute_staleness", False)
        ]
        self.assertEqual(len(no_stale_calls), 2)

        # metrics_post must strip tensor-valued pre_p_win_probs before JSON serialization.
        self.assertIn('metrics_post.pop("pre_p_win_probs", None)', self.src)

    def test_task2_training_dynamics_and_timing_splits_serialized(self) -> None:
        self.assertIn("critic_warmup_updates_done_before", _kwarg_names(self.ppo_update_fn))
        ppo_result_keys = _dict_keys_for_assign(self.ppo_update_fn, "result")
        for key in (
            "value_loss",
            "value_loss_priv",
            "value_loss_pub",
            "critic_warmup_updates_remaining",
            "critic_warmup_updates_done",
        ):
            self.assertIn(key, ppo_result_keys)

        # Single D2H sync preserved: verify packed_np slices indices 22..24 and -2/-1.
        self.assertIn("packed_np[:, 22]", self.src)
        self.assertIn("packed_np[:, 23]", self.src)
        self.assertIn("packed_np[:, 24]", self.src)
        self.assertIn("packed_np[:, -2]", self.src)
        self.assertIn("packed_np[:, -1]", self.src)

        # Cycle telemetry record must expose ppo_update_s, critic warmup done/remaining,
        # and async_ring_wait_ratio directly at top level.
        record_keys = _dict_keys_for_assign(self.run_ppo_fn, "record")
        for key in (
            "ppo_update_s",
            "critic_warmup_updates_done",
            "critic_warmup_updates_remaining",
            "async_ring_wait_ratio",
        ):
            self.assertIn(key, record_keys)

        summary_keys = _dict_keys_for_assign(self.run_ppo_fn, "summary")
        self.assertIn("critic_warmup_updates_done", summary_keys)
        self.assertIn("critic_warmup_updates", summary_keys)

        # Wait ratio uses exact unrounded cycle elapsed time clamped to [0, 1].
        self.assertIn("lws / max(cycle_elapsed_exact_s, 1.0e-9)", self.src)

        # run_ppo passes critic_warmup_updates_done_before and populates ppo_stats field.
        self.assertIn("critic_warmup_updates_done_before=", self.src)
        self.assertIn('ppo_stats["critic_warmup_updates_done"] = critic_warmup_done_now', self.src)

        # Value loss formula unchanged (exact sum of priv + pub).
        self.assertIn("value_loss = vf_loss_priv + vf_loss_pub", self.src)

    def test_task3_pwin_calib_ece_not_gated_solely_on_mc_adv(self) -> None:
        # Must compute calibration telemetry whenever p_win_active OR use_mc_pwin_adv.
        self.assertIn("(p_win_active or use_mc_pwin_adv)", self.src)
        # Must exclude FDR replay rows (weight <= 0) from calibration telemetry mask.
        self.assertIn("pw_valid_tel_np = pw_valid_np & (pw_fdr_w_np > 0.0)", self.src)
        # Must guard MC advantage override strictly behind `if use_mc_pwin_adv:`.
        self.assertIn("if use_mc_pwin_adv:", self.src)
        # Must preserve original pw_valid_np gate mask when FDR masking + mc adv coexist.
        self.assertIn("valid_mask=pw_valid_np", self.src)
        # Must avoid redundant forward pass when no valid telemetry rows exist and mc adv is off.
        self.assertIn("need_pw_probs = bool(use_mc_pwin_adv or pw_valid_tel_np.any())", self.src)

    def test_packed_row_layout_no_index_collision(self) -> None:
        # Mirrors ppo_update's packed_np column contract (25 stat cols + grad_norm + finite).
        row = [float(i) for i in range(25)] + [3.5, 1.0]
        self.assertEqual(len(row), 27)
        stats_slice = row[:19]
        self.assertEqual(len(stats_slice), 19)
        self.assertEqual(row[19], 19.0)  # exit_ce
        self.assertEqual(row[20], 20.0)  # exit_acc
        self.assertEqual(row[21], 21.0)  # exit_present
        self.assertEqual(row[22], 22.0)  # value_priv
        self.assertEqual(row[23], 23.0)  # value_pub
        self.assertEqual(row[24], 24.0)  # has_dual_vf
        self.assertEqual(row[-2], 3.5)   # grad_norm
        self.assertEqual(row[-1], 1.0)   # mb_finite


@unittest.skipUnless(_HAS_TORCH, "torch/numpy not available in this interpreter")
class TestTelemetryIntegrityRuntime(unittest.TestCase):
    def _make_args(self, **overrides: object) -> SimpleNamespace:
        defaults = dict(
            n_envs=2,
            n_epochs=1,
            minibatch_size=4,
            microbatch_size=4,
            max_grad_norm=0.5,
            clip_range=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            subset_ent_coef=0.0,
            kl_temp=1.5,
            target_kl=None,
            shop_ent_mult=1.0,
            combat_ent_mult=1.0,
            shop_kl_mult=1.0,
            value_clip=0.0,
            val_calib_coef=0.0,
            public_private_consistency_coef=0.0,
            aux_survival_coef=0.0,
            p_win_coef=0.25,
            pwin_calib_mask_fdr_replay=True,
            fdr_mix_ratio=0.5,
            use_mc_pwin_advantage=False,
            mc_pwin_adv_max_ece=0.08,
            mc_pwin_adv_min_valid=1,
            enable_subset_scorer=True,
            freeze_policy_encoder=False,
            include_pack_in_shop_ent=False,
            eval_batch_size=4,
        )
        defaults.update(overrides)
        return SimpleNamespace(**defaults)

    def _make_pointer_model(self, *, dual_priv: bool = False):
        import torch

        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(7)
        return BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            use_split_phase_heads=dual_priv,
            use_dual_privileged_critic=dual_priv,
            critic_mode="hl_gauss" if dual_priv else "scalar",
            use_p_win_head=True,
        )

    def _make_buffer(self, n: int = 4):
        import numpy as np

        from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer

        buf = TokenRolloutBuffer(
            capacity=n,
            enable_subset_scorer=True,
            pointer_mode=True,
        )
        buf.size = n
        buf.global_feats[:n, 1] = 1.0  # selecting_hand
        buf.phase_idx[:n] = 1
        buf.actions[:n] = 0
        buf.action_type_mask[:n, 0] = True
        buf.action_type_mask[:n, 1] = True
        buf.entity_mask[:n] = False
        buf.card_active[:n] = False
        buf.log_probs[:n] = np.asarray([-0.4, -0.6, -0.8, -0.5], dtype=np.float32)
        buf.values[:n] = 0.25
        buf.ante[:n] = 1
        buf.dollars[:n] = 10
        buf.dones[:n] = np.asarray([False, True, False, True], dtype=bool)
        buf.rewards[:n] = np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        return buf

    def test_eval_pre_and_staleness_no_teacher_ignores_poisoned_buffer(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.ppo_trainer import eval_pre_and_staleness

        model = self._make_pointer_model(dual_priv=False)
        buf = self._make_buffer(4)
        # Simulate stale/corrupted teacher log-probs from a prior cycle.
        buf.teacher_type_log_probs[:4] = -1.0e9
        buf.teacher_type_log_probs[0, 0] = float("nan")
        buf.teacher_type_log_probs[1, 1] = float("inf")
        returns = np.zeros(4, dtype=np.float32)
        args = self._make_args()

        metrics_no_t, stale_no_t = eval_pre_and_staleness(
            model,
            buf,
            returns,
            value_std=1.0,
            device=torch.device("cpu"),
            args=args,
            batch_size=4,
            has_teacher=False,
            compute_staleness=False,
        )
        self.assertEqual(metrics_no_t["overall"]["kl_t1"], 0.0)
        self.assertEqual(metrics_no_t["overall"]["kl_t15"], 0.0)
        self.assertEqual(metrics_no_t["overall"]["teacher_entropy"], 0.0)
        self.assertEqual(metrics_no_t["overall"]["top1_match"], 0.0)
        self.assertEqual(stale_no_t["staleness_rows"], 0)
        self.assertIn("pre_p_win_probs", metrics_no_t)

        # With has_teacher=True, _safe_masked_teacher_kl still stays finite and small.
        metrics_t, _ = eval_pre_and_staleness(
            model,
            buf,
            returns,
            value_std=1.0,
            device=torch.device("cpu"),
            args=args,
            batch_size=4,
            has_teacher=True,
            compute_staleness=False,
        )
        self.assertTrue(math.isfinite(metrics_t["overall"]["kl_t1"]))
        self.assertTrue(math.isfinite(metrics_t["overall"]["kl_t15"]))
        self.assertLess(metrics_t["overall"]["kl_t1"], 10.0)
        self.assertLess(metrics_t["overall"]["kl_t15"], 15.0)

    def test_ppo_update_populates_pwin_ece_fdr_masked_and_warmup_done(self) -> None:
        import numpy as np
        import torch

        from balatro_fsd.training.ppo_trainer import ppo_update

        model = self._make_pointer_model(dual_priv=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.0)
        buf = self._make_buffer(4)
        returns = np.zeros(4, dtype=np.float32)
        adv = np.asarray([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
        args = self._make_args(
            p_win_coef=0.25,
            use_mc_pwin_advantage=False,
            pwin_calib_mask_fdr_replay=True,
            fdr_mix_ratio=0.5,
        )
        # Rows 0,1 = env 0 (loss, FDR replay -> excluded from ECE).
        # Rows 2,3 = env 1 (win, non-FDR -> included in ECE).
        fdr_mask = np.asarray([True, True, False, False], dtype=bool)
        pre_probs = torch.tensor([0.9, 0.9, 0.75, 0.75], dtype=torch.float32)

        stats = ppo_update(
            model=model,
            optimizer=opt,
            buffer=buf,
            returns=returns,
            advantages=adv,
            beta=0.0,
            args=args,
            device=torch.device("cpu"),
            has_teacher=False,
            pre_p_win_probs=pre_probs,
            p_win_fdr_replay_mask=fdr_mask,
            critic_warmup_updates_remaining=1,
            critic_warmup_updates_done_before=1,
        )
        self.assertFalse(stats["mc_pwin_adv_enabled"])
        self.assertEqual(stats["pwin_calib_valid"], 2)
        # Targets on non-FDR win rows are 1.0, pred=0.75 -> ECE = 0.25.
        self.assertAlmostEqual(float(stats["pwin_calib_ece"]), 0.25, places=5)
        self.assertEqual(stats["critic_warmup_updates_remaining"], 0)
        self.assertEqual(stats["critic_warmup_updates_done"], 2)
        self.assertIsNone(stats["value_loss_priv"])
        self.assertAlmostEqual(float(stats["value_loss_pub"]), float(stats["value_loss"]), places=5)


if __name__ == "__main__":
    unittest.main()
