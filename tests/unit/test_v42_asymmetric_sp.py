"""Unit tests for V42-R2 3-tier asymmetric Shrink-and-Perturb and segment trigger."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

if "balatro_fsd._native" not in sys.modules:
    try:
        import balatro_fsd._native  # type: ignore[import-not-found]  # noqa: F401
    except ModuleNotFoundError:
        _stub_native = types.ModuleType("balatro_fsd._native")
        _stub_native.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = _stub_native

from balatro_fsd.training.ppo_trainer import apply_asymmetric_shrink_perturb
from balatro_fsd.training.segment_runner import (
    SegmentSpec,
    build_train_cmd,
    should_trigger_v42_asymmetric_sp,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str) -> Any:
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeEncoderLayer(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d, num_heads=2, batch_first=True)
        self.linear1 = nn.Linear(d, d * 2)
        self.linear2 = nn.Linear(d * 2, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)


class _DummyV42Model(nn.Module):
    """Lightweight 4-layer CPU model exercising every SP tier and blacklist rule."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        # Embeddings & positional encodings (blacklisted)
        self.type_embedding = nn.Embedding(8, d)
        self.cat_embeddings = nn.ModuleDict({"c": nn.Embedding(8, d)})
        self.pos_embeddings = nn.Parameter(torch.randn(4, d))

        # Input projections (l0_2)
        self.global_proj = nn.Linear(8, d)
        self.new_feat_global_proj = nn.Linear(4, d)

        # 4 Transformer layers (0..2 -> l0_2, 3 -> l3_val)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_FakeEncoderLayer(d) for _ in range(4)])

        # Value readout & head (l3_val)
        self.val_readout_proj = nn.Linear(d, d)
        self.value_head_combat = nn.Linear(d, 51)
        self.value_skip_proj = nn.Linear(8, 51)

        # Policy readout & head (pol)
        self.pol_readout_proj = nn.Linear(d, d)
        self.pointer_entity_query = nn.Linear(d, d)
        self.policy_head = nn.Linear(d, 8)
        self.subset_scorer = nn.Linear(d, 1)

        # Calibration head (blacklisted)
        self.p_win_calib_head = nn.Linear(d, 1)

        # Gates / <2D params (blacklisted)
        self.v42_readout_gate = nn.Parameter(torch.tensor(-2.0))
        self.v42_pol_readout_gate = nn.Parameter(torch.full((d,), -2.0))
        self.v42_val_readout_gate = nn.Parameter(torch.full((d,), -2.0))

        # Custom LayerNorm name (blacklisted)
        self.v41_cls_readout_ln = nn.LayerNorm(d)

        # Unclassified 2D weight (preserved)
        self.misc_adapter = nn.Linear(d, d)

        # Non-float buffer-like parameter check (excluded)
        self.register_buffer("step_counter", torch.zeros(1, dtype=torch.int64))


def _clone_params(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.named_parameters()}


class TestApplyAsymmetricShrinkPerturb(unittest.TestCase):
    def test_invalid_lambdas_raise(self) -> None:
        model = _DummyV42Model()
        for bad in (-0.01, 1.01, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                apply_asymmetric_shrink_perturb(model, l0_2_lambda=bad)
            with self.assertRaises(ValueError):
                apply_asymmetric_shrink_perturb(model, l3_val_lambda=bad)
            with self.assertRaises(ValueError):
                apply_asymmetric_shrink_perturb(model, pol_lambda=bad)

    def test_blacklist_exact_zero_diff_even_when_all_lambdas_zero(self) -> None:
        model = _DummyV42Model()
        before = _clone_params(model)
        summary = apply_asymmetric_shrink_perturb(
            model,
            l0_2_lambda=0.0,
            l3_val_lambda=0.0,
            pol_lambda=0.0,
            seed=42,
        )
        self.assertTrue(summary["triggered"])
        self.assertGreater(summary["blacklist_count"], 0)
        self.assertGreater(summary["preserved_count"], 0)

        norm_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, (nn.LayerNorm, nn.Embedding)):
                for p in mod.parameters(recurse=False):
                    norm_ids.add(id(p))

        for name, p in model.named_parameters():
            is_blacklisted = (
                id(p) in norm_ids
                or "norm" in name.lower()
                or "_ln" in name.lower()
                or ".ln" in name.lower()
                or "embed" in name.lower()
                or name.startswith("p_win_calib_head.")
                or name.endswith(".bias")
                or p.ndim < 2
            )
            if is_blacklisted or name.startswith("misc_adapter."):
                diff = (p.detach() - before[name]).abs().max().item()
                self.assertEqual(diff, 0.0, msg=f"blacklisted/preserved param modified: {name}")

    def test_three_tier_magnitudes_and_json_summary_and_determinism(self) -> None:
        torch.manual_seed(123)
        m1 = _DummyV42Model()
        m2 = _DummyV42Model()
        m2.load_state_dict(m1.state_dict())
        before = _clone_params(m1)

        s1 = apply_asymmetric_shrink_perturb(
            m1, l0_2_lambda=1.0, l3_val_lambda=0.75, pol_lambda=0.95, seed=7
        )
        s2 = apply_asymmetric_shrink_perturb(
            m2, l0_2_lambda=1.0, l3_val_lambda=0.75, pol_lambda=0.95, seed=7
        )
        # Determinism check
        for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
            self.assertEqual((p1.detach() - p2.detach()).abs().max().item(), 0.0, msg=n1)
        self.assertEqual(s1, s2)

        # JSON-serializable check
        encoded = json.dumps(s1)
        self.assertIsInstance(encoded, str)
        self.assertEqual(s1["critic_warmup_min_updates"], 3)
        self.assertEqual(s1["tiers"]["l0_2"]["lambda"], 1.0)
        self.assertEqual(s1["tiers"]["l3_val"]["lambda"], 0.75)
        self.assertEqual(s1["tiers"]["pol"]["lambda"], 0.95)
        self.assertEqual(
            s1["tiers"]["l0_2"]["l2_norm_before"],
            s1["tiers"]["l0_2"]["l2_norm_after"],
        )

        # L0..L2 & input proj untouched (0-ULP)
        for name in (
            "encoder.layers.0.linear1.weight",
            "encoder.layers.1.linear1.weight",
            "encoder.layers.2.linear1.weight",
            "encoder.layers.0.self_attn.in_proj_weight",
            "global_proj.weight",
            "new_feat_global_proj.weight",
        ):
            diff = (dict(m1.named_parameters())[name].detach() - before[name]).abs().max().item()
            self.assertEqual(diff, 0.0, msg=f"l0_2 modified: {name}")

        # Compare relative shift magnitudes: l3_val (0.75) > pol (0.95) > 0
        def _rel_shift(name: str) -> float:
            cur = dict(m1.named_parameters())[name].detach()
            ref = before[name]
            return float((cur - ref).norm().item() / max(ref.norm().item(), 1e-8))

        l3_shift = _rel_shift("encoder.layers.3.linear1.weight")
        val_shift = _rel_shift("value_head_combat.weight")
        pol_shift = _rel_shift("policy_head.weight")
        self.assertGreater(pol_shift, 0.0)
        self.assertGreater(l3_shift, pol_shift)
        self.assertGreater(val_shift, pol_shift)

    def test_partial_adam_state_reset_and_ema_sync(self) -> None:
        model = _DummyV42Model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        # Populate optimizer state for every parameter with a real step
        loss = sum(p.float().pow(2).sum() for p in model.parameters())
        loss.backward()
        opt.step()

        saved_unperturbed: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        perturbed_names = {
            "encoder.layers.3.self_attn.in_proj_weight",
            "encoder.layers.3.self_attn.out_proj.weight",
            "encoder.layers.3.linear1.weight",
            "encoder.layers.3.linear2.weight",
            "val_readout_proj.weight",
            "value_head_combat.weight",
            "value_skip_proj.weight",
            "pol_readout_proj.weight",
            "pointer_entity_query.weight",
            "policy_head.weight",
            "subset_scorer.weight",
        }
        named = dict(model.named_parameters())
        for name, p in named.items():
            self.assertIn(p, opt.state)
            if name not in perturbed_names:
                st = opt.state[p]
                saved_unperturbed[id(p)] = (
                    st["exp_avg"].detach().clone(),
                    st["exp_avg_sq"].detach().clone(),
                )

        # Create intentionally stale EMA state
        ema_sd = {k: torch.full_like(v, 99.0) for k, v in model.state_dict().items()}

        summary = apply_asymmetric_shrink_perturb(
            model,
            optimizer=opt,
            ema_state_dict=ema_sd,
            l0_2_lambda=1.0,
            l3_val_lambda=0.75,
            pol_lambda=0.95,
            seed=99,
        )
        self.assertTrue(summary["triggered"])
        self.assertTrue(summary["ema_synced"])
        self.assertEqual(summary["adam_reset_count"], len(perturbed_names))

        for name, p in named.items():
            if name in perturbed_names:
                self.assertNotIn(p, opt.state, msg=f"Adam state not cleared for {name}")
            else:
                self.assertIn(p, opt.state, msg=f"Adam state wrongly cleared for {name}")
                exp_avg_before, exp_sq_before = saved_unperturbed[id(p)]
                self.assertEqual((opt.state[p]["exp_avg"] - exp_avg_before).abs().max().item(), 0.0)
                self.assertEqual(
                    (opt.state[p]["exp_avg_sq"] - exp_sq_before).abs().max().item(), 0.0
                )

        # EMA sync exact 0-ULP
        for k, v in model.state_dict().items():
            self.assertIn(k, ema_sd)
            self.assertEqual((ema_sd[k] - v).abs().max().item(), 0.0, msg=k)

    def test_all_lambdas_one_is_exact_noop(self) -> None:
        model = _DummyV42Model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = sum(p.float().pow(2).sum() for p in model.parameters())
        loss.backward()
        opt.step()
        ema_sd = {k: torch.full_like(v, 7.0) for k, v in model.state_dict().items()}
        before = _clone_params(model)

        summary = apply_asymmetric_shrink_perturb(
            model,
            optimizer=opt,
            ema_state_dict=ema_sd,
            l0_2_lambda=1.0,
            l3_val_lambda=1.0,
            pol_lambda=1.0,
            seed=0,
        )
        self.assertFalse(summary["triggered"])
        self.assertEqual(summary["applied_count"], 0)
        self.assertEqual(summary["adam_reset_count"], 0)
        self.assertFalse(summary["ema_synced"])
        self.assertEqual(summary["critic_warmup_min_updates"], 0)
        for name, p in model.named_parameters():
            self.assertEqual((p.detach() - before[name]).abs().max().item(), 0.0)
        # EMA untouched when not triggered
        for v in ema_sd.values():
            if v.is_floating_point():
                self.assertTrue(torch.all(v == 7.0))


class TestCriticWarmupAndPersistenceWiring(unittest.TestCase):
    def test_ppo_trainer_triggers_warmup_and_persists_sp_meta(self) -> None:
        src = (ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        self.assertIn("apply_asymmetric_shrink_perturb(", src)
        self.assertIn('online_state["v42_asymmetric_sp_last"]', src)
        self.assertIn("critic_warmup_total = max(int(critic_warmup_total), critic_warmup_min)", src)
        self.assertIn('online_state["critic_warmup_updates_done"] = 0', src)
        self.assertIn('summary["v42_asymmetric_sp"] = dict(v42_sp_summary)', src)

    def test_critic_warmup_updates_done_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.pt"
            payload = {
                "online_state": {
                    "critic_warmup_updates_done": 2,
                    "v42_asymmetric_sp_last": {"triggered": True, "applied_count": 10},
                }
            }
            torch.save(payload, ckpt)
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertEqual(loaded["online_state"]["critic_warmup_updates_done"], 2)
            self.assertTrue(loaded["online_state"]["v42_asymmetric_sp_last"]["triggered"])


class TestShouldTriggerV42AsymmetricSP(unittest.TestCase):
    def test_off_mode_never_triggers(self) -> None:
        triggered, reason = should_trigger_v42_asymmetric_sp(
            "off",
            seg_num=1,
            start_segment=1,
            segments_history={},
            sp_history=[],
        )
        self.assertFalse(triggered)
        self.assertEqual(reason, "mode_off")

    def test_on_start_triggers_once_and_blocks_seg2_and_resume(self) -> None:
        t1, r1 = should_trigger_v42_asymmetric_sp(
            "on_start",
            seg_num=1,
            start_segment=1,
            segments_history={},
            sp_history=[],
        )
        self.assertTrue(t1)
        self.assertEqual(r1, "on_start")

        # Seg2+ blocked
        t2, r2 = should_trigger_v42_asymmetric_sp(
            "on_start",
            seg_num=2,
            start_segment=1,
            segments_history={"seg1": {"segment": 1, "complete": True}},
            sp_history=[{"segment": 1, "mode": "on_start", "reason": "on_start"}],
        )
        self.assertFalse(t2)
        self.assertEqual(r2, "on_start_already_triggered")

        # Resume at start_segment with prior on_start entry blocked
        t_resume, r_resume = should_trigger_v42_asymmetric_sp(
            "on_start",
            seg_num=1,
            start_segment=1,
            segments_history={},
            sp_history=[{"segment": 1, "mode": "on_start", "reason": "on_start"}],
        )
        self.assertFalse(t_resume)
        self.assertEqual(r_resume, "on_start_already_triggered")

    def test_adaptive_triggers_on_val_e90_drop_and_respects_cooldown(self) -> None:
        # 30%+ relative drop
        segs = {
            "seg1": {"segment": 1, "complete": True, "value_head_in_e90": 30.0, "pre_ev": 0.60},
            "seg2": {"segment": 2, "complete": True, "value_head_in_e90": 20.0, "pre_ev": 0.65},
        }
        trig, reason = should_trigger_v42_asymmetric_sp(
            "adaptive", seg_num=3, start_segment=1, segments_history=segs, sp_history=[], cooldown=4
        )
        self.assertTrue(trig)
        self.assertEqual(reason, "adaptive_val_e90_drop")

        # Drop below 12 from higher (even if <30% relative)
        segs_low = {
            "seg1": {"segment": 1, "complete": True, "value_head_in_e90": 14.0, "pre_ev": 0.60},
            "seg2": {"segment": 2, "complete": True, "value_head_in_e90": 11.5, "pre_ev": 0.65},
        }
        trig_low, reason_low = should_trigger_v42_asymmetric_sp(
            "adaptive",
            seg_num=3,
            start_segment=1,
            segments_history=segs_low,
            sp_history=[],
            cooldown=4,
        )
        self.assertTrue(trig_low)
        self.assertEqual(reason_low, "adaptive_val_e90_drop")

        # Cooldown blocks seg 6 (6 - 3 = 3 < 4), allows seg 7 (7 - 3 = 4 >= 4)
        sp_hist = [{"segment": 3, "mode": "adaptive", "reason": "adaptive_val_e90_drop"}]
        trig_cd, reason_cd = should_trigger_v42_asymmetric_sp(
            "adaptive",
            seg_num=6,
            start_segment=1,
            segments_history=segs,
            sp_history=sp_hist,
            cooldown=4,
        )
        self.assertFalse(trig_cd)
        self.assertIn("cooldown_active", reason_cd)

        trig_ok, _ = should_trigger_v42_asymmetric_sp(
            "adaptive",
            seg_num=7,
            start_segment=1,
            segments_history=segs,
            sp_history=sp_hist,
            cooldown=4,
        )
        self.assertTrue(trig_ok)

    def test_adaptive_triggers_on_two_segment_pre_ev_plateau(self) -> None:
        segs = {
            "seg1": {"segment": 1, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.700},
            "seg2": {"segment": 2, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.703},
            "seg3": {"segment": 3, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.704},
        }
        trig, reason = should_trigger_v42_asymmetric_sp(
            "adaptive", seg_num=4, start_segment=1, segments_history=segs, sp_history=[], cooldown=4
        )
        self.assertTrue(trig)
        self.assertEqual(reason, "adaptive_pre_ev_plateau")

        # Larger delta does not trigger
        segs_moving = {
            "seg1": {"segment": 1, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.700},
            "seg2": {"segment": 2, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.703},
            "seg3": {"segment": 3, "complete": True, "value_head_in_e90": 25.0, "pre_ev": 0.715},
        }
        trig2, reason2 = should_trigger_v42_asymmetric_sp(
            "adaptive",
            seg_num=4,
            start_segment=1,
            segments_history=segs_moving,
            sp_history=[],
            cooldown=4,
        )
        self.assertFalse(trig2)
        self.assertEqual(reason2, "adaptive_no_trigger")


class TestCLICommandWiringAndOffNonRegression(unittest.TestCase):
    def _base_spec_kwargs(self) -> dict[str, Any]:
        return {
            "segment_index": 1,
            "checkpoint_in": ROOT / "artifacts/in.pt",
            "checkpoint_out": ROOT / "artifacts/out.pt",
            "summary_out": ROOT / "artifacts/sum.json",
            "steering_out": ROOT / "artifacts/steer.jsonl",
            "train_log": ROOT / "artifacts/train.log",
            "eval_white_out": ROOT / "artifacts/w.json",
            "eval_white_log": ROOT / "artifacts/w.log",
            "eval_gold_out": ROOT / "artifacts/g.json",
            "eval_gold_log": ROOT / "artifacts/g.log",
            "cycles": 100,
            "ppo_total_cycles": 1000,
            "lr": 1.5e-6,
            "lr_min_frac": 1.0,
            "reward_mode": "pure_win",
            "stake_mix": "8:1.0",
            "obs_version": "v11_zero_drop_p2",
            "deck": "b_red",
            "back": None,
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "optimize_order": False,
        }

    def test_build_train_cmd_off_vs_on(self) -> None:
        cmd_off = build_train_cmd(SegmentSpec(**self._base_spec_kwargs()), root=ROOT)
        self.assertNotIn("--v42-apply-asymmetric-sp", cmd_off)
        self.assertNotIn("--v42-sp-l0-2-lambda", cmd_off)

        cmd_on = build_train_cmd(
            SegmentSpec(
                **self._base_spec_kwargs(),
                v42_apply_asymmetric_sp=True,
                v42_sp_l0_2_lambda=1.0,
                v42_sp_l3_val_lambda=0.75,
                v42_sp_pol_lambda=0.95,
                v42_sp_seed=17,
            ),
            root=ROOT,
        )
        self.assertIn("--v42-apply-asymmetric-sp", cmd_on)
        self.assertIn("--v42-sp-l3-val-lambda", cmd_on)
        self.assertIn("0.75", cmd_on)
        self.assertIn("--v42-sp-pol-lambda", cmd_on)
        self.assertIn("0.95", cmd_on)
        self.assertIn("--v42-sp-seed", cmd_on)
        self.assertIn("17", cmd_on)

    def test_train_converge_and_run_v42_cli_forwarding(self) -> None:
        train_mod = _load_script_module("_test_train_sp", "scripts/train_token_ppo.py")
        conv_mod = _load_script_module("_test_conv_sp", "scripts/run_v32a_converge.py")
        v42_mod = _load_script_module("_test_v42_sp", "scripts/run_v42.py")

        t_args = train_mod.build_parser().parse_args(
            [
                "--v42-apply-asymmetric-sp",
                "--v42-sp-l3-val-lambda",
                "0.7",
                "--v42-sp-pol-lambda",
                "0.9",
                "--v42-sp-seed",
                "5",
            ]
        )
        self.assertTrue(t_args.v42_apply_asymmetric_sp)
        self.assertAlmostEqual(t_args.v42_sp_l3_val_lambda, 0.7)
        self.assertAlmostEqual(t_args.v42_sp_pol_lambda, 0.9)
        self.assertEqual(t_args.v42_sp_seed, 5)

        c_args = conv_mod.parse_converge_args(["--v42-sp-mode", "on_start"])
        self.assertEqual(c_args.v42_sp_mode, "on_start")
        self.assertEqual(c_args.v42_sp_cooldown, 4)

        cmd_off, _ = v42_mod.build_main_command(
            resume="artifacts/in.pt",
            out_dir="artifacts/out",
            v42_readout_mode="balance_gate",
            deck_mixture=None,
            segments=2,
            cycles_per_segment=50,
        )
        self.assertNotIn("--v42-sp-mode", cmd_off)

        cmd_on, meta_on = v42_mod.build_main_command(
            resume="artifacts/in.pt",
            out_dir="artifacts/out",
            v42_readout_mode="balance_gate",
            deck_mixture=None,
            segments=2,
            cycles_per_segment=50,
            v42_sp_mode="adaptive",
            v42_sp_l3_val_lambda=0.72,
            v42_sp_pol_lambda=0.93,
            v42_sp_cooldown=5,
            v42_sp_seed=11,
        )
        self.assertIn("--v42-sp-mode", cmd_on)
        self.assertIn("adaptive", cmd_on)
        self.assertIn("--v42-sp-cooldown", cmd_on)
        self.assertIn("5", cmd_on)
        self.assertEqual(meta_on["v42_sp_mode"], "adaptive")


if __name__ == "__main__":
    unittest.main()
