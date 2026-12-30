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

    def test_weight_decay_excludes_layernorm_bias_and_embeddings(self) -> None:
        model = _small_v11_model(mode="balance_gate")
        no_wd_module_ids: set[int] = set()
        for mod in model.modules():
            if isinstance(mod, (torch.nn.LayerNorm, torch.nn.Embedding)):
                for p in mod.parameters(recurse=False):
                    no_wd_module_ids.add(id(p))

        for kwargs in (
            {"base_weight_decay": 1e-4},
            {
                "base_weight_decay": 1e-4,
                "v41_adapter_lr_mult": 5.0,
                "v42_backbone_lr_mult": 0.25,
                "v42_head_lr_mult": 2.0,
            },
        ):
            opt = build_ppo_optimizer(
                model,
                lr=1e-4,
                device=torch.device("cpu"),
                **kwargs,
            )
            wd_by_id: dict[int, float] = {}
            seen: list[int] = []
            for g in opt.param_groups:
                for p in g["params"]:
                    seen.append(id(p))
                    wd_by_id[id(p)] = float(g["weight_decay"])
            self.assertEqual(len(seen), len(set(seen)))
            total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
            self.assertEqual(len(seen), total_trainable)
            # First group must stay decay group so existing callers/tests hold.
            self.assertEqual(float(opt.param_groups[0]["weight_decay"]), 1e-4)

            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                lower = name.lower()
                tokens = [tok for part in lower.split(".") for tok in part.split("_")]
                is_excluded = (
                    id(p) in no_wd_module_ids
                    or p.ndim < 2
                    or lower.endswith(".bias")
                    or any(tok in ("norm", "ln", "emb", "embed", "embedding") for tok in tokens)
                )
                expected = 0.0 if is_excluded else 1e-4
                if kwargs.get("v42_backbone_lr_mult", 1.0) == 0.25 and name.startswith(
                    ("encoder.", "global_proj.", "entity_proj.")
                ):
                    expected = 0.0 if is_excluded else 1e-4
                self.assertEqual(
                    wd_by_id[id(p)],
                    expected,
                    msg=f"param={name} ndim={p.ndim} kwargs={kwargs}",
                )

    def test_async_ring_set_fdr_priority_and_producer_dispatch(self) -> None:
        import inspect
        import multiprocessing as mp

        from balatro_fsd.training import shared_ring

        parent_conn, child_conn = mp.Pipe(duplex=True)
        try:
            class _AliveProc:
                def is_alive(self) -> bool:
                    return True

            sess = object.__new__(shared_ring.AsyncRingSession)
            sess._parent_conn = parent_conn
            sess.process = _AliveProc()
            sess.set_fdr_priority(1.75, deck="b_plasma")
            sess.set_fdr_priority(1.25)
            self.assertEqual(
                child_conn.recv(),
                ("set_fdr_priority", 1.75, "b_plasma"),
            )
            self.assertEqual(
                child_conn.recv(),
                ("set_fdr_priority", 1.25, None),
            )
        finally:
            parent_conn.close()
            child_conn.close()

        producer_src = inspect.getsource(shared_ring.async_producer_process)
        self.assertIn('if msg[0] == "set_fdr_priority":', producer_src)
        self.assertIn('set_prio_fn(float(prio_val), deck=deck_key)', producer_src)

        ppo_src = (ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        self.assertIn("else async_session", ppo_src)

    def test_critic_warmup_updates_done_preserved_in_online_state(self) -> None:
        ppo_src = (ROOT / "src/balatro_fsd/training/ppo_trainer.py").read_text(encoding="utf-8")
        idx_build = ppo_src.index('"ppo_last_metrics": ppo_last_metrics,')
        idx_save = ppo_src.index("_save_cycle_checkpoint(", idx_build)
        block = ppo_src[idx_build:idx_save]
        self.assertIn('online_state["critic_warmup_updates_done"]', block)
        self.assertIn("critic_warmup_total - critic_warmup_remaining", block)
        self.assertIn("elif critic_warmup_done > 0:", block)

    def test_segment_runner_reinit_v42_readout_only_on_start_segment(self) -> None:
        from balatro_fsd.training.segment_runner import (
            SegmentSpec,
            build_eval_cmd,
            build_train_cmd,
        )

        converge_mod = _load_script_module("_test_v32a_reinit", "scripts/run_v32a_converge.py")
        train_mod = _load_script_module("_test_train_reinit", "scripts/train_token_ppo.py")
        train_args = train_mod.build_parser().parse_args(["--reinit-v42-readout"])
        self.assertTrue(train_args.reinit_v42_readout)
        train_default = train_mod.build_parser().parse_args([])
        self.assertFalse(train_default.reinit_v42_readout)

        conv_args = converge_mod.build_parser().parse_args(
            [
                "--start-segment",
                "1",
                "--end-segment",
                "2",
                "--reinit-v42-readout",
            ]
        )
        self.assertTrue(conv_args.reinit_v42_readout)
        conv_src = (ROOT / "scripts/run_v32a_converge.py").read_text(encoding="utf-8")
        self.assertIn(
            'bool(getattr(args, "reinit_v42_readout", False))',
            conv_src,
        )
        self.assertIn("and int(seg_num) == int(args.start_segment)", conv_src)

        base_kwargs: dict[str, Any] = {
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
        cmd_seg1 = build_train_cmd(SegmentSpec(**base_kwargs, reinit_v42_readout=True), root=ROOT)
        cmd_seg2 = build_train_cmd(SegmentSpec(**base_kwargs, reinit_v42_readout=False), root=ROOT)
        eval_cmd = build_eval_cmd(
            SegmentSpec(**base_kwargs, reinit_v42_readout=True),
            which="gold",
            root=ROOT,
        )
        self.assertIn("--reinit-v42-readout", cmd_seg1)
        self.assertNotIn("--reinit-v42-readout", cmd_seg2)
        self.assertNotIn("--reinit-v42-readout", eval_cmd)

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
        seed_prefixes: set[str] = set()
        for arm_name, meta in ab_plan["arms"].items():
            cmd = meta["command"]
            argv = cmd[3:]  # strip python -u scripts/run_v32a_converge.py
            parsed = converge_parser.parse_args(argv)
            converge_mod._validate_extra_train_flag_tokens(
                train_parser, list(parsed.extra_train_flag or [])
            )
            self.assertEqual(parsed.v42_readout_mode, arm_name)
            self.assertEqual(parsed.preset, "v39c-mps")
            self.assertAlmostEqual(parsed.base_lr, 1.5e-6)
            self.assertAlmostEqual(parsed.lr_min_frac, 1.0)
            self.assertAlmostEqual(parsed.target_kl, 0.03)
            self.assertTrue(parsed.use_v41_new_feature_adapter)
            self.assertAlmostEqual(parsed.v41_new_feature_init_std, 0.02)
            self.assertTrue(parsed.reinit_v42_readout)
            self.assertEqual(parsed.async_prefetch_mode, "lag1")
            self.assertEqual(parsed.public_baseline_source, "collector")
            self.assertFalse(parsed.start_checkpoint_use_ema)
            extra = list(parsed.extra_train_flag or [])
            self.assertIn("--fdr-mix-ratio", extra)
            self.assertEqual(extra[extra.index("--fdr-mix-ratio") + 1], "0.25")
            self.assertIn("--clip-range", extra)
            self.assertEqual(extra[extra.index("--clip-range") + 1], "0.2")
            self.assertIn("--pwin-calib-mask-fdr-replay", extra)
            seed_prefixes.add(parsed.seed_prefix)
        self.assertEqual(len(seed_prefixes), 1, "A/B arms must share identical seed_prefix")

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
        self.assertEqual(parsed_main.preset, "v39c-mps")
        self.assertAlmostEqual(parsed_main.base_lr, 1.5e-6)
        self.assertAlmostEqual(parsed_main.lr_min_frac, 1.0)
        self.assertAlmostEqual(parsed_main.target_kl, 0.03)
        self.assertEqual(parsed_main.neural_gate_mode, "block")
        self.assertTrue(parsed_main.fdr_weighted_selection)
        self.assertEqual(parsed_main.deck_mixture, "b_red:0.4,b_blue:0.3,b_yellow:0.3")
        self.assertFalse(parsed_main.reinit_v42_readout)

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
            self.assertIn("GOLD_BENCH Win% (95% CI)", md)
            self.assertEqual(payload["decision"]["verdict"], "PROMOTE direct_pool_replace")

    def test_compare_wilson_mcnemar_newcombe_and_holm_stats(self) -> None:
        v42_mod = _load_script_module("_test_run_v42_stats", "scripts/run_v42.py")

        # Holm-Bonferroni monotonicity, bounds, and exact step-down values.
        self.assertEqual(v42_mod.holm_bonferroni_adjust([]), [])
        self.assertEqual(v42_mod.holm_bonferroni_adjust([0.03]), [0.03])
        raw_ps = [0.04, 0.01, 0.03, 0.20]
        adj_ps = v42_mod.holm_bonferroni_adjust(raw_ps)
        self.assertAlmostEqual(adj_ps[1], 0.04, places=12)  # 4 * 0.01
        self.assertAlmostEqual(adj_ps[2], 0.09, places=12)  # 3 * 0.03
        self.assertAlmostEqual(adj_ps[0], 0.09, places=12)  # max(0.09, 2 * 0.04)
        self.assertAlmostEqual(adj_ps[3], 0.20, places=12)  # 1 * 0.20
        for r, a in zip(raw_ps, adj_ps, strict=True):
            self.assertGreaterEqual(a, r)
            self.assertLessEqual(a, 1.0)
        order = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i])
        for i in range(len(order) - 1):
            self.assertLessEqual(adj_ps[order[i]], adj_ps[order[i + 1]])

        def _make_outcomes(prefix: str, n: int, wins: int) -> list[dict[str, Any]]:
            return [
                {"seed": f"{prefix}{i}", "won": i < wins}
                for i in range(n)
            ]

        def _write_eval_with_outcomes(
            path: Path,
            *,
            wins: int,
            games: int,
            seed_prefix: str,
            gate_mean: float | None = None,
        ) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            student: dict[str, Any] = {
                "win_rate_pct": round(100.0 * wins / games, 2),
                "mean_ante": 5.2,
                "wins": wins,
                "games": games,
                "outcomes": _make_outcomes(seed_prefix, games, wins),
                "refused_actions": 0,
                "softlocks": 0,
                "nan_count": 0,
                "inf_count": 0,
                "repr_health": {
                    "readout_e90": 30.0,
                    "policy_head_in_e90": 28.0,
                    "value_head_in_e90": 26.0,
                    "final_cls_e90": 24.0,
                    "cls_to_pool_ratio": 0.78,
                    "blind_shop_cos": 0.80,
                },
                "strategic_diversity": {
                    "winning_hands": {"available": True},
                    "spectral_used": 10,
                    "unclassified_keys": 0,
                },
                "sla": {"passed": True},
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
            for seg, (gw_a, gw_b, ww_a, ww_b) in (
                (1, (10, 22, 16, 18)),
                (2, (12, 15, 17, 17)),
            ):
                _write_eval_with_outcomes(
                    out_dir
                    / "direct_pool_replace"
                    / f"eval_entity_token_v42_direct_pool_replace_seg{seg}_gold500.json",
                    wins=gw_a,
                    games=40,
                    seed_prefix="GOLD_BENCH_",
                )
                _write_eval_with_outcomes(
                    out_dir
                    / "balance_gate"
                    / f"eval_entity_token_v42_balance_gate_seg{seg}_gold500.json",
                    wins=gw_b,
                    games=40,
                    seed_prefix="GOLD_BENCH_",
                    gate_mean=0.45,
                )
                _write_eval_with_outcomes(
                    out_dir
                    / "direct_pool_replace"
                    / f"eval_entity_token_v42_direct_pool_replace_seg{seg}_white100.json",
                    wins=ww_a,
                    games=20,
                    seed_prefix="DIAG_PROBE_W_",
                )
                _write_eval_with_outcomes(
                    out_dir
                    / "balance_gate"
                    / f"eval_entity_token_v42_balance_gate_seg{seg}_white100.json",
                    wins=ww_b,
                    games=20,
                    seed_prefix="DIAG_PROBE_W_",
                    gate_mean=0.45,
                )
            md, payload = v42_mod.render_comparison_markdown(out_dir, segments=2)
            # Wilson 95% CIs computed for both arms on GOLD and WHITE.
            for arm in ("direct_pool_replace", "balance_gate"):
                for row in payload["arms"][arm]:
                    self.assertIsNotNone(row["gold_wilson_95"])
                    self.assertIsNotNone(row["white_wilson_95"])
                    self.assertLessEqual(
                        row["gold_wilson_95"]["low_pct"],
                        row["gold_wilson_95"]["high_pct"],
                    )
            self.assertIn("[", md)
            self.assertIn("mcnemar_p", md)
            self.assertIn("holm_p", md)
            self.assertIn("newcombe_95_ci_pp", md)
            paired = [t for t in payload["paired_tests"] if t["available"]]
            self.assertEqual(len(paired), 4)
            for t in paired:
                self.assertIn("exact_p_value", t["paired_mcnemar"])
                self.assertIn("paired_delta", t["wilson_95"])
                self.assertIsNotNone(t["holm_p_value"])
                self.assertGreaterEqual(
                    t["holm_p_value"], t["paired_mcnemar"]["exact_p_value"]
                )
                self.assertLessEqual(t["holm_p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
