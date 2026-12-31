"""CPU-only unit tests for V41-1 CLI wiring, eval auto-dye, and promotion gates."""

from __future__ import annotations

import importlib.util
import json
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


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV41CliAndSegmentWiring(unittest.TestCase):
    def test_train_cli_v41_flags_default_off(self) -> None:
        train = _load_script("train_token_ppo_v41_wiring_test", "train_token_ppo.py")
        parser = train.build_parser()
        defaults = parser.parse_args(["--stage", "ppo"])
        self.assertFalse(bool(defaults.use_v41_cls_readout))
        self.assertFalse(bool(defaults.use_v41_new_feature_adapter))
        self.assertIsNone(defaults.v41_cls_readout_init_std)
        self.assertIsNone(defaults.v41_new_feature_init_std)
        self.assertEqual(float(defaults.v41_adapter_lr_mult), 1.0)
        self.assertIsNone(defaults.physics_summary_version)

        enabled = parser.parse_args(
            [
                "--stage",
                "ppo",
                "--use-v41-cls-readout",
                "--v41-cls-readout-init-std",
                "0.0",
                "--use-v41-new-feature-adapter",
                "--v41-new-feature-init-std",
                "0.01",
                "--v41-adapter-lr-mult",
                "5.0",
                "--physics-summary-version",
                "2",
            ]
        )
        self.assertTrue(bool(enabled.use_v41_cls_readout))
        self.assertEqual(float(enabled.v41_cls_readout_init_std), 0.0)
        self.assertTrue(bool(enabled.use_v41_new_feature_adapter))
        self.assertEqual(float(enabled.v41_new_feature_init_std), 0.01)
        self.assertEqual(float(enabled.v41_adapter_lr_mult), 5.0)
        self.assertEqual(int(enabled.physics_summary_version), 2)

    def test_segment_runner_cmd_builders_and_eval_summary(self) -> None:
        from balatro_fsd.training.segment_runner import (
            SegmentSpec,
            _summarize_eval_payload,
            build_eval_cmd,
            build_train_cmd,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = SegmentSpec(
                segment_index=1,
                checkpoint_in=root / "in.pt",
                checkpoint_out=root / "out.pt",
                summary_out=root / "sum.json",
                steering_out=root / "steer.jsonl",
                train_log=root / "train.log",
                eval_white_out=root / "w.json",
                eval_white_log=root / "w.log",
                eval_gold_out=root / "g.json",
                eval_gold_log=root / "g.log",
                cycles=2,
                ppo_total_cycles=2,
                lr=1e-4,
                use_v41_cls_readout=True,
                use_v41_new_feature_adapter=True,
                v41_cls_readout_init_std=0.0,
                v41_new_feature_init_std=0.01,
                physics_summary_version=2,
            )
            train_cmd = build_train_cmd(spec, root=root)
            self.assertIn("--use-v41-cls-readout", train_cmd)
            self.assertIn("--use-v41-new-feature-adapter", train_cmd)
            self.assertIn("--v41-cls-readout-init-std", train_cmd)
            self.assertIn("--v41-new-feature-init-std", train_cmd)
            self.assertIn("--physics-summary-version", train_cmd)
            eval_cmd = build_eval_cmd(spec, which="gold", root=root)
            self.assertIn("--use-v41-cls-readout", eval_cmd)
            self.assertIn("--use-v41-new-feature-adapter", eval_cmd)
            self.assertIn("--physics-summary-version", eval_cmd)

            # Legacy payload without V41 keys defaults cleanly to None.
            legacy = _summarize_eval_payload(
                {
                    "results": {
                        "student": {
                            "win_rate_pct": 10.0,
                            "mean_ante": 4.0,
                            "wins": 50,
                            "games": 500,
                            "refused_actions": 0,
                            "softlocks": 0,
                        }
                    }
                },
                "legacy.json",
            )
            self.assertIsNone(legacy["token_truncation_total"])
            self.assertIsNone(legacy["physics_summary_version"])
            self.assertIsNone(legacy["counterfactual_tv"])
            self.assertIsNone(legacy["neural_utilization_gate"])
            self.assertIsNone(legacy["diagnostic_flags"])

            # V41 payload preserves all new fields.
            v41 = _summarize_eval_payload(
                {
                    "results": {
                        "student": {
                            "win_rate_pct": 12.0,
                            "mean_ante": 4.5,
                            "wins": 60,
                            "games": 500,
                            "refused_actions": 0,
                            "softlocks": 0,
                            "token_truncation_total": 3,
                            "token_truncation_delta_total": 2,
                            "token_truncation_telemetry": {"total": 3},
                            "physics_summary_version": 2,
                            "val_ece_pwin_g": 0.05,
                            "val_pwin_mean_pred_game_weighted": 0.14,
                            "val_pwin_mean_target_game_weighted": 0.12,
                            "counterfactual_tv": {"new_features": 0.02, "h3_slots": 0.01},
                            "neural_utilization_gate": {"status": "pass", "flags": []},
                            "diagnostic_flags": ["OK"],
                        }
                    }
                },
                "v41.json",
            )
            self.assertEqual(v41["token_truncation_total"], 3)
            self.assertEqual(v41["token_truncation_delta_total"], 2)
            self.assertEqual(v41["physics_summary_version"], 2)
            self.assertAlmostEqual(float(v41["val_ece_pwin_g"]), 0.05, places=6)
            self.assertAlmostEqual(
                float(v41["val_pwin_mean_pred_game_weighted"]), 0.14, places=6
            )
            self.assertAlmostEqual(
                float(v41["val_pwin_mean_target_game_weighted"]), 0.12, places=6
            )
            self.assertEqual(v41["counterfactual_tv"]["h3_slots"], 0.01)
            self.assertEqual(v41["neural_utilization_gate"]["status"], "pass")
            self.assertEqual(v41["diagnostic_flags"], ["OK"])

    def test_v32a_flags_gate_modes_and_report(self) -> None:
        v32a = _load_script("run_v32a_converge_v41_test", "run_v32a_converge.py")
        parser = v32a.build_parser()
        args = v32a.parse_converge_args(["--use-v41-cls-readout"], parser=parser)
        self.assertEqual(args.neural_gate_mode, "warn")
        self.assertTrue(bool(args.use_v41_cls_readout))
        self.assertFalse(bool(args.use_v41_new_feature_adapter))
        self.assertIsNone(args.physics_summary_version)

        flags = v32a.compute_steering_flags(
            5,
            {
                "new_feature_block_utilization": {"status": "fail"},
                "counterfactual_tv": {"new_features": 0.0, "h3_slots": 0.0},
                "physics_summary_version": 2,
                "token_truncation_delta_total": 4,
                "val_ece_pwin_g": 0.11,
                "dormant_pct_mean": 0.25,
            },
            warmup_segments=1,
            white_guard_pct=50.0,
        )
        for expected in (
            "NEW_FEATURE_BLOCKS_DEAD",
            "COUNTERFACTUAL_TV_ZERO",
            "H3_MASKED_UNEXPECTED",
            "TRUNCATION_SPIKE",
            "PWIN_ECE_HIGH",
            "DORMANT_HIGH",
            "FAKE_CONVERGENCE",
        ):
            self.assertIn(expected, flags)

        # Partial utilization flag.
        partial_flags = v32a.compute_steering_flags(
            5,
            {"new_feature_block_utilization": {"status": "warn"}},
            warmup_segments=1,
            white_guard_pct=50.0,
        )
        self.assertIn("NEW_FEATURE_BLOCKS_PARTIAL", partial_flags)

        # warn mode promotes despite FAIL flags; block mode blocks promotion.
        conv_warn = v32a.initial_v32a_convergence_state(
            SimpleNamespace(
                base_lr=1e-4,
                lr_min_frac=1.0,
                lr_floor=1e-5,
                lr_decay_patience=2,
                stop_patience=4,
                warmup_segments=1,
                white_guard_pct=50.0,
                dignity_guard_mode="warn",
                dignity_guard=None,
                dignity_effort_warn_drop=0.05,
                dignity_effort_fail_drop=0.10,
                dignity_joker_drop_warn_delta=0.2,
                dignity_joker_drop_fail_delta=0.5,
                dignity_csell_warn_delta=0.05,
                dignity_csell_fail_delta=0.10,
                dignity_csell_run_ratio_cap=0.20,
                dignity_csell_events_per_game_cap=0.50,
                dignity_joker_drop_cap=1.0,
                neural_gate_mode="warn",
            )
        )
        res_warn = v32a.advance_v32a_convergence(
            conv_warn,
            seg_num=2,
            checkpoint_rel="artifacts/seg2.pt",
            gold_win_pct=35.0,
            gold_mean_ante=5.5,
            white_win_pct=90.0,
            steering_flags=["NEW_FEATURE_BLOCKS_DEAD"],
        )
        self.assertTrue(res_warn["promoted_to_best"])
        self.assertFalse(res_warn["neural_gate_blocked"])
        self.assertTrue(res_warn["neural_gate_warned"])

        conv_block = dict(conv_warn)
        conv_block["best_gold_win_pct"] = 30.0
        conv_block["best_gold_mean_ante"] = 5.0
        conv_block["events"] = []
        conv_block["warnings"] = []
        conv_block["neural_gate_blocked_candidates"] = []
        conv_block["neural_gate_mode"] = "block"
        res_block = v32a.advance_v32a_convergence(
            conv_block,
            seg_num=2,
            checkpoint_rel="artifacts/seg2.pt",
            gold_win_pct=35.0,
            gold_mean_ante=5.5,
            white_win_pct=90.0,
            steering_flags=["COUNTERFACTUAL_TV_ZERO"],
        )
        self.assertFalse(res_block["promoted_to_best"])
        self.assertTrue(res_block["neural_gate_blocked"])
        self.assertEqual(len(conv_block["neural_gate_blocked_candidates"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            rpt = Path(tmp) / "steering.txt"
            progress = {
                "status": "running",
                "updated": "2026-12-29",
                "convergence": conv_block,
                "segments": {
                    "seg2": {
                        "segment": 2,
                        "white_win_pct": 90.0,
                        "white_mean_ante": 8.0,
                        "gold_win_pct": 35.0,
                        "gold_mean_ante": 5.5,
                        "promoted_to_best": False,
                        "neural_gate_mode": "block",
                        "neural_gate_blocked": True,
                        "steering_flags": ["COUNTERFACTUAL_TV_ZERO"],
                        "health": {
                            "physics_summary_version": 2,
                            "counterfactual_tv": {"new_features": 0.0, "h3_slots": 0.02},
                            "new_feature_block_utilization": {"status": "pass"},
                            "neural_utilization_gate": {"status": "fail"},
                            "token_truncation_total": 1,
                        },
                    }
                },
            }
            v32a.write_steering_report_txt(rpt, progress)
            txt = rpt.read_text(encoding="utf-8")
            self.assertIn("Neural Utilization Gate & V41 Diagnostics", txt)
            self.assertIn("cfTV_nf=0.0000", txt)
            self.assertIn("cfTV_h3=0.0200", txt)

    def test_extract_gold_diag_metrics_preserves_v41_fields(self) -> None:
        v32a = _load_script("run_v32a_converge_v41_diag_test", "run_v32a_converge.py")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval_gold.json"
            p.write_text(
                json.dumps(
                    {
                        "results": {
                            "student": {
                                "games": 500,
                                "token_truncation_total": 2,
                                "token_truncation_delta_total": 1,
                                "physics_summary_version": 2,
                                "counterfactual_tv": {"new_features": 0.05},
                                "neural_utilization_gate": {"status": "pass"},
                                "diagnostic_flags": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            out = v32a.extract_gold_diag_metrics(p)
            self.assertEqual(out["token_truncation_total"], 2)
            self.assertEqual(out["token_truncation_delta_total"], 1)
            self.assertEqual(out["physics_summary_version"], 2)
            self.assertEqual(out["counterfactual_tv"]["new_features"], 0.05)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestEvalCounterfactualDyeProbe(unittest.TestCase):
    def test_no_grad_probe_does_not_false_fail_new_feature_blocks(self) -> None:
        from balatro_fsd.training.token_model import (
            POINTER_NUM_ACTION_TYPES,
            BalatroEntityTokenTransformer,
        )

        eval_mod = _load_script("eval_token_v41_dye_test", "eval_token_transformer.py")
        torch.manual_seed(7)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v11_zero_drop_p2",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_bf16_autocast=False,
        )
        model.eval()
        batch = {
            "global": torch.randn(4, model.global_token_dim),
            "groups": [
                torch.randn(4, model.group_max_slots[g], model.group_dims[g])
                for g in model.token_groups
            ],
            "cat_ids": torch.zeros(
                4, model.token_seq_len - 1, len(model.cat_fields), dtype=torch.long
            ),
            "pad_mask": torch.zeros(4, model.token_seq_len, dtype=torch.bool),
            "action_type_mask": torch.ones(4, POINTER_NUM_ACTION_TYPES, dtype=torch.bool),
            "physics_summary": None,
        }
        cf_tv, gate = eval_mod.run_counterfactual_dye_probe(
            model,
            torch.device("cpu"),
            [batch],
            repr_health=None,
            checkpoint_online_state=None,
        )
        self.assertIsNotNone(cf_tv)
        assert cf_tv is not None
        self.assertIn("new_features", cf_tv)
        self.assertGreater(float(cf_tv["new_features"]), 0.0)
        # In eval no_grad mode without checkpoint utilization_report, blocks must
        # NOT be falsely marked dead.
        self.assertNotIn("NEW_FEATURE_BLOCKS_DEAD", gate["flags"])
        self.assertEqual(
            gate["checks"]["new_feature_blocks"]["status"], "not_evaluated"
        )


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestV41AdapterDifferentialLR(unittest.TestCase):
    def test_build_ppo_optimizer_splits_v41_adapter_params(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            V41_ADAPTER_PARAM_PREFIXES,
            build_ppo_optimizer,
        )
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v11_zero_drop_p2",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            critic_mode="hl_gauss",
            critic_num_bins=11,
            use_bf16_autocast=False,
            use_v41_cls_readout=True,
            v41_cls_readout_init_std=0.0,
            use_v41_new_feature_adapter=True,
            v41_new_feature_init_std=0.01,
        )
        base_lr = 1.5e-6

        # Default LR multiplier stays at 1x; base weight decay now separates
        # decay and no-decay (LayerNorm/bias) buckets.
        opt_legacy = build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            v41_adapter_lr_mult=1.0,
            base_weight_decay=0.01,
        )
        legacy_groups = list(opt_legacy.param_groups)
        self.assertEqual(len(legacy_groups), 2)
        for grp in legacy_groups:
            self.assertAlmostEqual(float(grp["lr"]), base_lr, places=12)
            self.assertAlmostEqual(float(grp["lr_mult"]), 1.0, places=12)
        self.assertEqual(
            {round(float(g["weight_decay"]), 12) for g in legacy_groups},
            {0.0, 0.01},
        )

        # 5.0 splits all V41 adapter params into dedicated 5x LR groups
        # (decay + no-decay), while base params remain at 1x.
        opt_split = build_ppo_optimizer(
            model,
            lr=base_lr,
            device=torch.device("cpu"),
            v41_adapter_lr_mult=5.0,
            base_weight_decay=0.01,
        )
        split_groups = list(opt_split.param_groups)
        base_groups = [
            g for g in split_groups if abs(float(g["lr_mult"]) - 1.0) <= 1e-12
        ]
        adapter_groups = [
            g for g in split_groups if abs(float(g["lr_mult"]) - 5.0) <= 1e-12
        ]
        self.assertEqual(len(base_groups), 2)
        self.assertEqual(len(adapter_groups), 2)
        self.assertEqual(len(split_groups), 4)
        for grp in base_groups:
            self.assertAlmostEqual(float(grp["lr"]), base_lr, places=12)
        for grp in adapter_groups:
            self.assertAlmostEqual(float(grp["lr"]), base_lr * 5.0, places=12)
        self.assertEqual(
            {round(float(g["weight_decay"]), 12) for g in adapter_groups},
            {0.0, 0.01},
        )

        expected_adapter_ids = {
            id(param)
            for name, param in model.named_parameters()
            if param.requires_grad and name.startswith(V41_ADAPTER_PARAM_PREFIXES)
        }
        actual_adapter_ids = {
            id(param) for grp in adapter_groups for param in grp["params"]
        }
        actual_base_ids = {
            id(param) for grp in base_groups for param in grp["params"]
        }
        self.assertGreater(len(expected_adapter_ids), 0)
        self.assertEqual(actual_adapter_ids, expected_adapter_ids)
        self.assertEqual(actual_adapter_ids & actual_base_ids, set())
        all_trainable_ids = {
            id(param) for param in model.parameters() if param.requires_grad
        }
        self.assertEqual(actual_adapter_ids | actual_base_ids, all_trainable_ids)
