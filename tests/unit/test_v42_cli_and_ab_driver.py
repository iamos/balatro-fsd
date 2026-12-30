"""Unit tests for V42 CLI wiring, differential LR optimizer, multi-deck/PLR helpers, and run_v42.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import torch

if "balatro_fsd._native" not in sys.modules:
    try:
        import balatro_fsd._native  # type: ignore[import-not-found]  # noqa: F401
    except ModuleNotFoundError:
        _stub_native = types.ModuleType("balatro_fsd._native")
        _stub_native.NativeHybridVecEnv = object  # type: ignore[attr-defined]
        sys.modules["balatro_fsd._native"] = _stub_native

from balatro_fsd.training.ppo_trainer import (
    _classify_param_module,
    build_ppo_optimizer,
    compute_fdr_deck_priorities,
    parse_deck_mixture,
)
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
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


def _small_v11_model(*, mode: str = "balance_gate") -> BalatroEntityTokenTransformer:
    cfg: dict[str, Any] = {
        "d_model": 64,
        "nhead": 2,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.0,
        "obs_version": "v11_zero_drop_p2",
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "use_split_phase_heads": True,
        "use_v41_new_feature_adapter": True,
        "v42_readout_mode": mode,
        "v42_readout_gate_init": -2.0,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "value_v_min": -0.1,
        "value_v_max": 1.0,
    }
    return BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))


class TestV42DifferentialLrAndClassify(unittest.TestCase):
    def test_classify_v42_readout_gate_maps_to_readout(self) -> None:
        self.assertEqual(_classify_param_module("v42_readout_gate"), "readout")

    def test_single_group_fast_path_when_all_mults_one(self) -> None:
        model = _small_v11_model(mode="balance_gate")
        opt = build_ppo_optimizer(
            model,
            lr=1e-4,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(opt.param_groups), 1)
        total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
        self.assertEqual(len(opt.param_groups[0]["params"]), total_trainable)

    def test_differential_lr_groups_no_duplicates_and_freeze(self) -> None:
        model = _small_v11_model(mode="balance_gate")
        opt = build_ppo_optimizer(
            model,
            lr=1e-4,
            device=torch.device("cpu"),
            v41_adapter_lr_mult=10.0,
            v42_backbone_lr_mult=0.25,
            v42_head_lr_mult=5.0,
            base_weight_decay=1e-4,
        )
        seen: list[int] = []
        mult_by_param: dict[int, float] = {}
        for g in opt.param_groups:
            for p in g["params"]:
                seen.append(id(p))
                mult_by_param[id(p)] = float(g["lr_mult"])

        total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
        self.assertEqual(len(seen), len(set(seen)), "duplicate params in optimizer groups")
        self.assertEqual(len(seen), total_trainable, "missing trainable params in optimizer groups")

        named = dict(model.named_parameters())
        self.assertEqual(mult_by_param[id(named["v42_readout_gate"])], 10.0)
        self.assertEqual(mult_by_param[id(named["v41_cls_readout_proj.weight"])], 10.0)
        self.assertEqual(mult_by_param[id(named["encoder.layers.0.linear1.weight"])], 0.25)
        self.assertEqual(mult_by_param[id(named["global_proj.0.weight"])], 0.25)
        self.assertEqual(mult_by_param[id(named["pointer_entity_query.weight"])], 5.0)
        self.assertEqual(mult_by_param[id(named["value_head_combat.weight"])], 5.0)

        # Freeze backbone (0.0) sets lr=0.0 and wd=0.0 on backbone group.
        opt_frozen = build_ppo_optimizer(
            model,
            lr=1e-4,
            device=torch.device("cpu"),
            v42_backbone_lr_mult=0.0,
            base_weight_decay=1e-4,
        )
        frozen_group = [g for g in opt_frozen.param_groups if float(g["lr_mult"]) == 0.0]
        self.assertEqual(len(frozen_group), 1)
        self.assertEqual(frozen_group[0]["lr"], 0.0)
        self.assertEqual(frozen_group[0]["weight_decay"], 0.0)

    def test_differential_lr_validation_rejects_bad_values(self) -> None:
        model = _small_v11_model(mode="replace")
        for bad in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                build_ppo_optimizer(
                    model, lr=1e-4, device=torch.device("cpu"), v42_backbone_lr_mult=bad  # type: ignore[arg-type]
                )
        for bad in (0.0, -1.0, float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                build_ppo_optimizer(
                    model, lr=1e-4, device=torch.device("cpu"), v42_head_lr_mult=bad  # type: ignore[arg-type]
                )


class TestMultiDeckAndPlrHelpers(unittest.TestCase):
    def test_parse_deck_mixture_valid_and_none(self) -> None:
        self.assertIsNone(parse_deck_mixture(None))
        self.assertIsNone(parse_deck_mixture("   "))
        parsed = parse_deck_mixture("b_red:0.4, b_blue:0.15, b_plasma:0.45")
        self.assertEqual(parsed, [("b_red", 0.4), ("b_blue", 0.15), ("b_plasma", 0.45)])

    def test_parse_deck_mixture_rejects_invalid(self) -> None:
        for bad in (
            "b_red",
            ":0.5",
            "b_red:0",
            "b_red:-1.0",
            "b_red:nan",
            "b_red:inf",
            "b_red:true",
            "b_red:abc",
            True,
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                parse_deck_mixture(bad)  # type: ignore[arg-type]

    def test_compute_fdr_deck_priorities(self) -> None:
        self.assertEqual(compute_fdr_deck_priorities(None), {})
        self.assertEqual(compute_fdr_deck_priorities({}), {})
        prios = compute_fdr_deck_priorities(
            {
                "b_red:s8": {"episodes": 10, "wins": 5},
                "b_red:s1": {"episodes": 10, "wins": 10},
                "b_plasma:s8": {"episodes": 20, "wins": 0},
                "b_empty:s8": {"episodes": 0, "wins": 0},
            }
        )
        # b_red: 15/20 = 0.75 win rate -> 1.25 priority
        # b_plasma: 0/20 = 0.0 win rate -> 2.0 priority
        self.assertAlmostEqual(prios["b_red"], 1.25, places=6)
        self.assertAlmostEqual(prios["b_plasma"], 2.0, places=6)
        self.assertNotIn("b_empty", prios)


class TestRunV42Driver(unittest.TestCase):
    def test_dry_run_commands_accepted_by_converge_and_train_parsers(self) -> None:
        converge_mod = _load_script_module("_test_v32a_converge", "scripts/run_v32a_converge.py")
        train_mod = _load_script_module("_test_train_token_ppo", "scripts/train_token_ppo.py")
        converge_parser = converge_mod.build_parser()
        train_parser = train_mod.build_parser()

        # readout-ab --arm both --dry-run
        proc_ab = subprocess.run(
            [
                sys.executable,
                "scripts/run_v42.py",
                "--mode",
                "readout-ab",
                "--arm",
                "both",
                "--dry-run",
                "--skip-sha-check",
                "--segments",
                "2",
            ],
            cwd=str(ROOT),
            env={"PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            check=True,
        )
        ab_plan = json.loads(proc_ab.stdout)
        self.assertEqual(set(ab_plan["arms"].keys()), {"direct_pool_replace", "balance_gate"})
        for arm_name, meta in ab_plan["arms"].items():
            cmd = meta["command"]
            argv = cmd[3:]  # strip python -u scripts/run_v32a_converge.py
            parsed = converge_parser.parse_args(argv)
            converge_mod._validate_extra_train_flag_tokens(
                train_parser, list(parsed.extra_train_flag or [])
            )
            self.assertEqual(parsed.v42_readout_mode, arm_name)

        # main --dry-run
        proc_main = subprocess.run(
            [
                sys.executable,
                "scripts/run_v42.py",
                "--mode",
                "main",
                "--resume",
                "artifacts/v42_readout_ab/direct_pool_replace/entity_token_v42_direct_pool_replace_seg2.pt",
                "--v42-readout-mode",
                "direct_pool_replace",
                "--deck-mixture",
                "b_red:0.4,b_blue:0.3,b_yellow:0.3",
                "--dry-run",
            ],
            cwd=str(ROOT),
            env={"PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            check=True,
        )
        main_plan = json.loads(proc_main.stdout)
        parsed_main = converge_parser.parse_args(main_plan["command"][3:])
        converge_mod._validate_extra_train_flag_tokens(
            train_parser, list(parsed_main.extra_train_flag or [])
        )
        self.assertEqual(parsed_main.neural_gate_mode, "block")
        self.assertTrue(parsed_main.fdr_weighted_selection)
        self.assertEqual(parsed_main.deck_mixture, "b_red:0.4,b_blue:0.3,b_yellow:0.3")

    def test_compare_renders_table_and_applies_winner_rule(self) -> None:
        v42_mod = _load_script_module("_test_run_v42", "scripts/run_v42.py")

        def _write_eval(
            path: Path,
            *,
            pol_e90: float,
            cls_e90: float,
            ratio: float,
            bcos: float,
            gold_win: float,
            white_win: float = 88.0,
            gate_mean: float | None = None,
            sla_passed: bool = True,
        ) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            student: dict[str, Any] = {
                "win_rate_pct": gold_win if "gold500" in path.name else white_win,
                "mean_ante": 5.1,
                "wins": 140,
                "games": 500 if "gold500" in path.name else 100,
                "refused_actions": 0,
                "softlocks": 0,
                "nan_count": 0,
                "inf_count": 0,
                "val_ece_pwin_g": 0.05,
                "hl1_fatal": 120,
                "discard_over_lethal": 3,
                "death_ante_buckets": {"D1-3": 40},
                "repr_health": {
                    "readout_e90": 32.0,
                    "policy_head_in_e90": pol_e90,
                    "value_head_in_e90": 28.0,
                    "final_cls_e90": cls_e90,
                    "cls_to_pool_ratio": ratio,
                    "blind_shop_cos": bcos,
                },
                "strategic_diversity": {
                    "winning_hands": {"available": True},
                    "spectral_used": 14,
                    "unclassified_keys": 1,
                },
                "sla": {"passed": sla_passed},
            }
            if gate_mean is not None:
                student["v42_readout_gate_stats"] = {
                    "enabled": True,
                    "mode": "balance_gate",
                    "mean": gate_mean,
                }
            path.write_text(
                json.dumps({"results": {"student": student}}),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            for arm, pol, cls_e, ratio, bcos, g1, g2, gate in (
                ("direct_pool_replace", 30.0, 25.0, 0.78, 0.79, 26.0, 28.5, None),
                ("balance_gate", 28.0, 22.0, 0.74, 0.82, 26.2, 27.8, 0.42),
            ):
                arm_dir = out_dir / arm
                for seg, gw in ((1, g1), (2, g2)):
                    _write_eval(
                        arm_dir / f"eval_entity_token_v42_{arm}_seg{seg}_gold500.json",
                        pol_e90=pol,
                        cls_e90=cls_e,
                        ratio=ratio,
                        bcos=bcos,
                        gold_win=gw,
                        gate_mean=gate,
                    )
                    _write_eval(
                        arm_dir / f"eval_entity_token_v42_{arm}_seg{seg}_white100.json",
                        pol_e90=pol,
                        cls_e90=cls_e,
                        ratio=ratio,
                        bcos=bcos,
                        gold_win=gw,
                        white_win=89.0,
                        gate_mean=gate,
                    )
            md, payload = v42_mod.render_comparison_markdown(out_dir, segments=2)
            self.assertIn("readout/pol/val e90", md)
            self.assertIn("v42_readout_gate_mean", md)
            self.assertIn("GOLD_BENCH Win%", md)
            self.assertEqual(payload["decision"]["verdict"], "PROMOTE direct_pool_replace")


if __name__ == "__main__":
    unittest.main()
