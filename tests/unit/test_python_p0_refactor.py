"""CPU-only regression tests for Python P0/P1 refactoring (Stage B v31c readiness)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HAS_TORCH_STACK = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("torch") is not None
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

if HAS_TORCH_STACK:
    import numpy as np
    import torch
    import torch.nn as nn

    from balatro_fsd.training.segment_runner import (  # noqa: E402
        CommandTimeoutError,
        ConvergenceSpec,
        SegmentSpec,
        advance_convergence,
        atomic_write_json,
        evaluate_white_guard,
        initial_convergence_state,
        run_cmd,
        run_train_segment,
        update_best_checkpoint,
    )
    from balatro_fsd.training.token_encoder import (  # noqa: E402
        ENTITY_SLOTS,
        GLOBAL_TOKEN_DIM,
        GLOBAL_TOKEN_DIM_V10,
        GLOBAL_TOKEN_DIM_V11,
        GROUP_DIMS,
        GROUP_DIMS_V8,
        GROUP_DIMS_V10,
        GROUP_DIMS_V11,
        GROUP_FLAT_DIM_V10,
        GROUP_MAX_SLOTS,
        NUM_CAT_FIELDS,
        TOKEN_GROUPS,
        TOKEN_SEQ_LEN,
    )
    from balatro_fsd.training.token_model import (  # noqa: E402
        SUBSET_FEAT_DIM,
        BalatroEntityTokenTransformer,
        model_kwargs_from_config,
    )
    from balatro_fsd.training.token_online import (  # noqa: E402
        PhaseMetrics,
        TokenRolloutBuffer,
        ValueBucketMetrics,
        actor_hash,
        adapt_v8_state_dict_to_v9,
        adapt_v9_state_dict_to_v10,
        adapt_v10_state_dict_to_v11,
        capture_rng_state,
        critic_hash,
        ensure_obs_version_match,
        evaluate_buffer,
        load_token_checkpoint,
        load_training_resume_state,
        masked_entropy,
        masked_teacher_kl,
        model_weight_hashes,
        prune_milestone_checkpoints,
        restore_rng_state,
        save_token_checkpoint,
    )


def _small_cfg(obs_version: str = "v8_physics") -> dict:
    return {
        "d_model": 64,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 128,
        "dropout": 0.0,
        "policy_head_mode": "phase_multi",
        "obs_version": obs_version,
    }


def _token_payload() -> tuple[dict, np.ndarray]:
    tokens = {
        "global": np.zeros(GLOBAL_TOKEN_DIM, dtype=np.float32),
        "groups": {
            name: np.zeros((GROUP_MAX_SLOTS[name], GROUP_DIMS[name]), dtype=np.float32)
            for name in TOKEN_GROUPS
        },
        "cat_ids": np.zeros((ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64),
        "pad_mask": np.zeros(TOKEN_SEQ_LEN, dtype=bool),
    }
    mask = np.ones(36, dtype=bool)
    return tokens, mask


@unittest.skipUnless(HAS_TORCH_STACK, "torch + numpy required")
class SegmentRunnerTest(unittest.TestCase):
    def test_atomic_write_json_is_atomic_and_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "payload.json"
            atomic_write_json(path, {"a": 1, "b": [2, 3]})
            self.assertEqual(json.loads(path.read_text()), {"a": 1, "b": [2, 3]})
            leftovers = [p.name for p in path.parent.iterdir() if ".tmp" in p.name]
            self.assertEqual(leftovers, [])
            atomic_write_json(path, {"replaced": True})
            self.assertEqual(json.loads(path.read_text()), {"replaced": True})

    def test_run_cmd_timeout_kills_child_process_group_and_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "child.pid"
            script = textwrap.dedent(
                """
                import subprocess, sys, time
                from pathlib import Path
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                Path(sys.argv[1]).write_text(str(child.pid))
                print("started", flush=True)
                time.sleep(60)
                """
            )
            lines: list[str] = []
            result = run_cmd(
                [sys.executable, "-c", script, str(pid_file)],
                timeout=0.6,
                heartbeat_cb=lines.append,
                check=False,
                grace_s=0.3,
            )
            self.assertTrue(result.timed_out)
            self.assertNotEqual(result.returncode, 0)
            deadline = time.monotonic() + 2.0
            child_alive = True
            while time.monotonic() < deadline:
                child_alive = False
                if pid_file.exists():
                    pid = int(pid_file.read_text().strip())
                    try:
                        os.kill(pid, 0)
                        child_alive = True
                    except ProcessLookupError:
                        child_alive = False
                    except PermissionError:
                        child_alive = True
                if not child_alive:
                    break
                time.sleep(0.05)
            self.assertFalse(child_alive, "descendant process survived process-group kill")
            log_path = Path(tmp) / "run.log"
            res2 = run_cmd(
                [sys.executable, "-c", "print('hello-line')"],
                log_path=log_path,
                heartbeat_cb=lines.append,
                check=True,
            )
            self.assertEqual(res2.returncode, 0)
            self.assertIn("hello-line", log_path.read_text())
            self.assertTrue(any("hello-line" in line for line in lines))
            with self.assertRaises(CommandTimeoutError):
                run_cmd(
                    [sys.executable, "-c", "import time; time.sleep(5)"],
                    timeout=0.2,
                    check=True,
                    grace_s=0.1,
                )

    def test_convergence_three_stage_lr_ladder_and_stop(self) -> None:
        spec = ConvergenceSpec()
        state = initial_convergence_state(spec)
        self.assertEqual(state["lr"], 2.5e-5)
        golds = [50.0] * 10  # seg1 baseline, then 3+3+3 non-improving segments
        lrs = []
        statuses = []
        for i, gold in enumerate(golds):
            state = advance_convergence(
                state,
                spec,
                gold_win_pct=gold,
                gold_mean_ante=4.0,
                white_win_pct=90.0,
                segment_label=f"seg{i+1}",
            )
            lrs.append(state["lr"])
            statuses.append(state["status"])
        self.assertEqual(lrs[0], 2.5e-5)
        self.assertEqual(lrs[3], 1.25e-5)
        self.assertEqual(lrs[6], 6.25e-6)
        self.assertEqual(lrs[9], 6.25e-6)
        self.assertEqual(statuses[-1], "converged_stop")
        event_types = [e["type"] for e in state["events"]]
        self.assertGreaterEqual(event_types.count("lr_decay"), 2)
        self.assertIn("converged_stop", event_types)

        # Strict Gold improvement resets the no-improvement streak.
        s2 = initial_convergence_state(spec)
        s2 = advance_convergence(s2, spec, gold_win_pct=10.0, white_win_pct=90.0)
        s2 = advance_convergence(s2, spec, gold_win_pct=10.0, white_win_pct=90.0)
        s2 = advance_convergence(s2, spec, gold_win_pct=10.0, white_win_pct=90.0)
        s2 = advance_convergence(s2, spec, gold_win_pct=10.0, white_win_pct=90.0)
        self.assertEqual(s2["lr"], 1.25e-5)
        s2 = advance_convergence(s2, spec, gold_win_pct=11.0, white_win_pct=90.0)
        self.assertEqual(s2["no_improve_streak"], 0)
        self.assertEqual(s2["lr"], 1.25e-5)

    def test_run_v31c_lr_ladder_parsing_and_dry_run(self) -> None:
        import contextlib
        import io

        import run_v31c_converge as v31c

        self.assertEqual(v31c.parse_lr_ladder(None), v31c.DEFAULT_LR_LADDER)
        self.assertEqual(v31c.parse_lr_ladder(""), v31c.DEFAULT_LR_LADDER)
        self.assertEqual(
            v31c.parse_lr_ladder("1.25e-5, 6.25e-6"), (1.25e-5, 6.25e-6)
        )
        for bad in (",", "0", "-1e-5", "nan", "inf", "abc"):
            with self.assertRaises(ValueError):
                v31c.parse_lr_ladder(bad)

        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = v31c.main(
                    [
                        "--dry-run",
                        "--artifacts-dir",
                        tmp,
                        "--lr-ladder",
                        "1.25e-5,6.25e-6",
                    ]
                )
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["lr"], 1.25e-5)
            self.assertEqual(plan["convergence"]["lr_ladder"], [1.25e-5, 6.25e-6])

    def test_build_eval_cmd_effort_metrics_default_and_opt_out(self) -> None:
        from balatro_fsd.training.segment_runner import build_eval_cmd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_kwargs = dict(
                segment_index=1,
                checkpoint_in=None,
                checkpoint_out=tmp_path / "ckpt.pt",
                summary_out=tmp_path / "summary.json",
                steering_out=tmp_path / "steering.jsonl",
                train_log=tmp_path / "train.log",
                eval_white_out=tmp_path / "white.json",
                eval_white_log=tmp_path / "white.log",
                eval_gold_out=tmp_path / "gold.json",
                eval_gold_log=tmp_path / "gold.log",
                cycles=1,
                ppo_total_cycles=1,
                lr=1e-5,
            )
            spec = SegmentSpec(**base_kwargs)
            self.assertTrue(spec.eval_effort_metrics)
            for which, prefix in (("white", "DIAG_PROBE_W_"), ("gold", "GOLD_BENCH_")):
                cmd = build_eval_cmd(spec, which=which, root=REPO, python="python")
                self.assertIn("scripts/eval_token_transformer.py", cmd)
                self.assertEqual(cmd[cmd.index("--seed-prefix") + 1], prefix)
                self.assertNotIn("--no-effort-metrics", cmd)
                self.assertNotIn("--effort-metrics", cmd)

            opt_out = SegmentSpec(**base_kwargs, eval_effort_metrics=False)
            for which in ("white", "gold"):
                cmd = build_eval_cmd(opt_out, which=which, root=REPO, python="python")
                self.assertIn("--no-effort-metrics", cmd)

    def test_summary_from_eval_json_preserves_effort_metrics(self) -> None:
        from balatro_fsd.training.segment_runner import summary_from_eval_json

        payload = {
            "policy_head_mode": "pointer_v1",
            "config": {"obs_version": "v9_all_deck"},
            "results": {
                "student": {
                    "win_rate_pct": 40.0,
                    "mean_ante": 5.0,
                    "wins": 200,
                    "games": 500,
                    "refused_actions": 0,
                    "softlocks": 0,
                    "nan_count": 0,
                    "inf_count": 0,
                    "effort_metrics": {
                        "final_hand_effort_retained": {
                            "count": 300,
                            "mean": 0.6,
                            "median": 0.62,
                            "lt_0.5_ratio": 0.2,
                        }
                    },
                    "effort_summary": {
                        "enabled": True,
                        "available": True,
                        "lost_records": 300,
                    },
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            summary = summary_from_eval_json(path)
            self.assertEqual(
                summary["effort_metrics"]["final_hand_effort_retained"]["mean"],
                0.6,
            )
            self.assertTrue(summary["effort_summary"]["available"])
            bad = Path(tmp) / "bad_effort.json"
            bad_payload = json.loads(json.dumps(payload))
            bad_payload["results"]["student"]["effort_metrics"] = []
            bad.write_text(json.dumps(bad_payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "effort_metrics"):
                summary_from_eval_json(bad)

    def test_white_guard_blocks_best_promotion(self) -> None:
        spec = ConvergenceSpec()
        progress: dict = {"warnings": []}
        seg_low = {
            "checkpoint": "artifacts/seg1.pt",
            "white_100": {"win_rate_pct": 81.9},
            "gold_bench_500": {"win_rate_pct": 45.0, "mean_ante": 8.0},
        }
        decision = update_best_checkpoint(
            progress, label="seg1", segment=seg_low, spec=spec
        )
        self.assertFalse(decision["promoted"])
        self.assertTrue(decision["blocked_by_white_guard"])
        self.assertTrue(seg_low["white_guard"]["blocked_best"])
        self.assertTrue(progress["recovery_required"])
        self.assertNotIn("best_checkpoint", progress)
        self.assertTrue(progress["warnings"])
        self.assertFalse(evaluate_white_guard(82.0, spec)["blocked_best"])

        seg_ok = {
            "checkpoint": "artifacts/seg2.pt",
            "white_100": {"win_rate_pct": 88.0},
            "gold_bench_500": {"win_rate_pct": 40.0, "mean_ante": 7.5},
        }
        decision2 = update_best_checkpoint(
            progress, label="seg2", segment=seg_ok, spec=spec
        )
        self.assertTrue(decision2["promoted"])
        self.assertEqual(progress["best_checkpoint"]["label"], "seg2")

    def test_run_v31c_driver_converges_and_crash_resume_reevaluates(self) -> None:
        import run_v31c_converge as v31c

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            args = v31c._build_parser().parse_args(
                [
                    "--artifacts-dir",
                    str(tmp_path),
                    "--cycles-per-segment",
                    "1",
                    "--max-segments",
                    "12",
                    "--eval-device",
                    "cpu",
                ]
            )
            spec = ConvergenceSpec()
            gold_plan = [50.0] * 12
            calls = {"train": 0, "white": 0, "gold": 0}
            gold_seq = iter(gold_plan)

            def fake_train(seg_spec, **kwargs):
                calls["train"] += 1
                seg_spec.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
                seg_spec.checkpoint_out.write_bytes(b"fake-checkpoint")
                atomic_write_json(seg_spec.summary_out, {"stage": "ppo", "elapsed_s": 0.01})
                return {"reused": False, "partial_resume": False, "train_wall_s": 0.01}

            def fake_eval(seg_spec, *, which, **kwargs):
                if which == "white":
                    calls["white"] += 1
                    return {"win_rate_pct": 90.0, "mean_ante": 8.0}
                calls["gold"] += 1
                return {"win_rate_pct": next(gold_seq), "mean_ante": 4.0}

            final = v31c.run_driver(
                args,
                progress_path=tmp_path / "progress.json",
                report_path=tmp_path / "report.md",
                segments_dir=tmp_path,
                spec=spec,
                train_fn=fake_train,
                eval_fn=fake_eval,
                log_fn=lambda _m: None,
            )
            self.assertEqual(final["status"], "converged_stop")
            self.assertEqual(final["convergence"]["lr"], 6.25e-6)
            self.assertEqual(calls["train"], 10)
            self.assertEqual(len(final["segments"]), 10)
            self.assertTrue((tmp_path / "report.md").exists())
            self.assertTrue((tmp_path / "progress.json").exists())

            # Crash-safe resume with checkpoint already at target synthesizes summary,
            # without invoking subprocess training.
            ckpt_path = tmp_path / "entity_token_v31c_seg1.pt"
            torch.manual_seed(0)
            model = BalatroEntityTokenTransformer(**_small_cfg("v8_physics"))
            save_token_checkpoint(
                ckpt_path,
                model,
                _small_cfg("v8_physics"),
                {},
                {"stage": "ppo", "ppo_cycle": 5},
                cycle=5,
                global_cycle=5,
                obs_version="v8_physics",
            )
            resume_spec = SegmentSpec(
                segment_index=1,
                checkpoint_in=None,
                checkpoint_out=ckpt_path,
                summary_out=tmp_path / "seg1.summary.json",
                steering_out=tmp_path / "seg1.steering.jsonl",
                train_log=tmp_path / "seg1.log",
                eval_white_out=tmp_path / "white.json",
                eval_white_log=tmp_path / "white.log",
                eval_gold_out=tmp_path / "gold.json",
                eval_gold_log=tmp_path / "gold.log",
                cycles=5,
                ppo_total_cycles=10,
                lr=2.5e-5,
                segment_start_global_cycle=0,
            )
            train_info = run_train_segment(resume_spec, root=REPO)
            self.assertTrue(train_info["partial_resume"])
            self.assertTrue(train_info["summary_synthesized"])
            self.assertTrue((tmp_path / "seg1.summary.json").exists())

            # Partial cycle checkpoint invokes --resume-partial with remaining cycles.
            ckpt_partial = tmp_path / "partial.pt"
            save_token_checkpoint(
                ckpt_partial,
                model,
                _small_cfg("v8_physics"),
                {},
                {"stage": "ppo", "ppo_cycle": 2},
                cycle=2,
                global_cycle=2,
                obs_version="v8_physics",
            )
            partial_summary = tmp_path / "partial.summary.json"
            spec2 = SegmentSpec(
                segment_index=1,
                checkpoint_in=None,
                checkpoint_out=ckpt_partial,
                summary_out=partial_summary,
                steering_out=tmp_path / "p.steering.jsonl",
                train_log=tmp_path / "p.log",
                eval_white_out=tmp_path / "p_white.json",
                eval_white_log=tmp_path / "p_white.log",
                eval_gold_out=tmp_path / "p_gold.json",
                eval_gold_log=tmp_path / "p_gold.log",
                cycles=5,
                ppo_total_cycles=10,
                lr=2.5e-5,
                segment_start_global_cycle=0,
            )
            captured: dict = {}

            def fake_run_cmd(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                atomic_write_json(partial_summary, {"stage": "ppo", "elapsed_s": 0.1})
                return SimpleNamespace(elapsed_s=0.1, returncode=0)

            with mock.patch(
                "balatro_fsd.training.segment_runner.run_cmd", side_effect=fake_run_cmd
            ):
                info2 = run_train_segment(spec2, root=REPO)
            self.assertTrue(info2["partial_resume"])
            cmd = captured["cmd"]
            self.assertIn("--resume-partial", cmd)
            self.assertEqual(cmd[cmd.index("--cycles") + 1], "5")
            self.assertEqual(
                cmd[cmd.index("--checkpoint") + 1],
                str(ckpt_partial),
            )

    def test_v31c_cutoff_parser_and_max_segments(self) -> None:
        import run_v31c_converge as v31c

        now = time.time()
        self.assertGreater(v31c.parse_cutoff_time("23:59", now=now), now)
        self.assertGreater(v31c.parse_cutoff_time("2099-01-01T00:00:00", now=now), now)
        self.assertAlmostEqual(
            v31c.parse_cutoff_time("30", now=now), now + 30.0, places=3
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            args = v31c._build_parser().parse_args(
                [
                    "--artifacts-dir",
                    str(tmp_path),
                    "--cycles-per-segment",
                    "1",
                    "--max-segments",
                    "2",
                    "--eval-device",
                    "cpu",
                ]
            )
            calls = {"train": 0}

            def fake_train(seg_spec, **kwargs):
                calls["train"] += 1
                seg_spec.checkpoint_out.write_bytes(b"fake")
                atomic_write_json(seg_spec.summary_out, {"elapsed_s": 0.01})
                return {"reused": False, "partial_resume": False, "train_wall_s": 0.01}

            def fake_eval(seg_spec, *, which, **kwargs):
                return {
                    "win_rate_pct": 90.0 if which == "white" else 50.0,
                    "mean_ante": 8.0 if which == "white" else 4.0,
                }

            final = v31c.run_driver(
                args,
                progress_path=tmp_path / "p.json",
                report_path=tmp_path / "r.md",
                segments_dir=tmp_path,
                spec=ConvergenceSpec(),
                train_fn=fake_train,
                eval_fn=fake_eval,
                log_fn=lambda _m: None,
            )
            self.assertEqual(calls["train"], 2)
            self.assertEqual(final["status"], "stopped_max_segments")

    def test_v31c_dry_run_plan_defaults_and_no_side_effects(self) -> None:
        import run_v31c_converge as v31c

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            v31c._build_parser().parse_args(
                [
                    "--dry-run",
                    "--artifacts-dir",
                    str(tmp_path),
                    "--obs-version",
                    "v9_all_deck",
                    "--deck",
                    "b_plasma",
                ]
            )
            plan = None
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = v31c.main(
                    [
                        "--dry-run",
                        "--artifacts-dir",
                        str(tmp_path),
                        "--obs-version",
                        "v9_all_deck",
                        "--deck",
                        "b_plasma",
                    ]
                )
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["obs_version"], "v9_all_deck")
            self.assertEqual(plan["deck"], "b_plasma")
            self.assertEqual(plan["reward_mode"], "pure_win")
            self.assertEqual(plan["stake_mix"], "8:0.75,7:0.15,6:0.05,1:0.05")
            self.assertFalse(plan["optimize_order"])
            self.assertIn("--deck", plan["train_cmd"])
            self.assertIn("b_plasma", plan["train_cmd"])
            self.assertFalse((tmp_path / "progress.json").exists())
            self.assertFalse((tmp_path / "report.md").exists())


@unittest.skipUnless(HAS_TORCH_STACK, "torch + numpy required")
class CheckpointWarmstartAndHotPathTest(unittest.TestCase):
    def test_v8_to_v9_zero_init_warmstart_and_strict_default(self) -> None:
        cfg_v8 = {
            "d_model": 256,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 256,
            "dropout": 0.0,
            "policy_head_mode": "phase_multi",
            "obs_version": "v8_physics",
        }
        torch.manual_seed(7)
        model_v8 = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg_v8))
        sd = model_v8.state_dict()
        self.assertEqual(tuple(sd["global_proj.0.weight"].shape), (256, 190))
        n_keys = len(sd)
        v9_sd = adapt_v8_state_dict_to_v9(sd)
        self.assertEqual(len(v9_sd), n_keys)
        self.assertEqual(tuple(v9_sd["global_proj.0.weight"].shape), (256, 211))
        self.assertTrue(torch.equal(v9_sd["global_proj.0.weight"][:, 190:], torch.zeros(256, 21)))
        self.assertTrue(
            torch.equal(v9_sd["global_proj.0.weight"][:, :190], sd["global_proj.0.weight"])
        )
        for key in sd:
            if key != "global_proj.0.weight":
                self.assertTrue(torch.equal(v9_sd[key], sd[key]), msg=key)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v8.pt"
            save_token_checkpoint(path, model_v8, cfg_v8, {}, {})
            with self.assertRaises(ValueError):
                load_token_checkpoint(path, target_obs_version="v9_all_deck")
            with self.assertRaises(RuntimeError):
                load_token_checkpoint(path, target_obs_version="v9_all_deck")
            with self.assertRaises(ValueError):
                ensure_obs_version_match(
                    {"obs_version": "v8_physics"}, "v9_all_deck"
                )
            self.assertEqual(
                ensure_obs_version_match(
                    {"obs_version": "v8_physics"},
                    "v9_all_deck",
                    allow_v8_to_v9_warmstart=True,
                ),
                "v9_all_deck",
            )
            model_v9, cfg9, _, _, _, online9 = load_token_checkpoint(
                path,
                device="cpu",
                target_obs_version="v9_all_deck",
                allow_v8_to_v9_warmstart=True,
            )
            self.assertEqual(cfg9["obs_version"], "v9_all_deck")
            self.assertEqual(cfg9["global_token_dim"], 211)
            self.assertEqual(online9["warm_start"]["from"], "v8_physics")
            self.assertEqual(online9["warm_start"]["to"], "v9_all_deck")
            self.assertTrue(
                torch.equal(
                    model_v9.state_dict()["global_proj.0.weight"][:, 190:],
                    torch.zeros(256, 21),
                )
            )
            g8 = torch.randn(2, 190)
            g9 = torch.cat([g8, torch.randn(2, 21)], dim=1)
            groups = [
                torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name])
                for name in TOKEN_GROUPS
            ]
            cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
            pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
            model_v8.eval()
            model_v9.eval()
            with torch.no_grad():
                out8 = model_v8(g8, groups, cats, pad)
                out9 = model_v9(g9, groups, cats, pad)
            self.assertLessEqual(
                float((out8["policy_logits"] - out9["policy_logits"]).abs().max()),
                1e-6,
            )
            self.assertLessEqual(
                float((out8["value"] - out9["value"]).abs().max()),
                1e-6,
            )

    def test_v9_to_v10_zero_init_warmstart_and_step0_parity(self) -> None:
        cfg_v9 = _small_cfg("v9_all_deck")
        torch.manual_seed(19)
        model_v9 = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg_v9))
        sd_v9 = model_v9.state_dict()
        v10_sd = adapt_v9_state_dict_to_v10(sd_v9)
        self.assertEqual(set(v10_sd), set(sd_v9))
        expanded_groups = {
            name
            for name in TOKEN_GROUPS
            if int(GROUP_DIMS_V10[name]) > int(GROUP_DIMS_V8[name])
        }
        self.assertEqual(expanded_groups, {"jokers", "shop", "pack", "boss"})
        for idx, name in enumerate(TOKEN_GROUPS):
            w_key = f"group_projs.{idx}.0.weight"
            old_w = sd_v9[w_key]
            new_w = v10_sd[w_key]
            old_dim = int(GROUP_DIMS_V8[name])
            new_dim = int(GROUP_DIMS_V10[name])
            self.assertEqual(tuple(new_w.shape), (int(old_w.shape[0]), new_dim))
            self.assertTrue(torch.equal(new_w[:, :old_dim], old_w), msg=name)
            self.assertTrue(
                torch.equal(
                    new_w[:, old_dim:],
                    torch.zeros(int(old_w.shape[0]), new_dim - old_dim),
                ),
                msg=name,
            )
            self.assertTrue(
                torch.equal(
                    v10_sd[f"group_projs.{idx}.0.bias"],
                    sd_v9[f"group_projs.{idx}.0.bias"],
                )
            )
        self.assertTrue(torch.equal(v10_sd["global_proj.0.weight"], sd_v9["global_proj.0.weight"]))
        self.assertEqual(GROUP_FLAT_DIM_V10, 1497)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v9.pt"
            save_token_checkpoint(path, model_v9, cfg_v9, {}, {})
            with self.assertRaises(ValueError):
                load_token_checkpoint(path, target_obs_version="v10_zero_drop")
            with self.assertRaises(ValueError):
                ensure_obs_version_match({"obs_version": "v9_all_deck"}, "v10_zero_drop")
            self.assertEqual(
                ensure_obs_version_match(
                    {"obs_version": "v9_all_deck"},
                    "v10_zero_drop",
                    allow_v9_to_v10_warmstart=True,
                ),
                "v10_zero_drop",
            )
            model_v10, cfg10, _, _, _, online10 = load_token_checkpoint(
                path,
                device="cpu",
                target_obs_version="v10_zero_drop",
                allow_v9_to_v10_warmstart=True,
            )
            self.assertEqual(cfg10["obs_version"], "v10_zero_drop")
            self.assertEqual(cfg10["global_token_dim"], 211)
            self.assertEqual(cfg10["group_dims"], GROUP_DIMS_V10)
            self.assertEqual(online10["warm_start"]["from"], "v9_all_deck")
            self.assertEqual(online10["warm_start"]["to"], "v10_zero_drop")
            self.assertEqual(set(model_v10.state_dict()), set(sd_v9))
            for idx, name in enumerate(TOKEN_GROUPS):
                key = f"group_projs.{idx}.0.weight"
                old_dim = int(GROUP_DIMS_V8[name])
                new_dim = int(GROUP_DIMS_V10[name])
                if new_dim > old_dim:
                    self.assertEqual(
                        float(model_v10.state_dict()[key][:, old_dim:].abs().max()),
                        0.0,
                        name,
                    )
            g = torch.randn(2, 211)
            old_groups = [
                torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name])
                for name in TOKEN_GROUPS
            ]
            new_groups = [
                torch.cat(
                    [
                        grp,
                        torch.randn(
                            2,
                            GROUP_MAX_SLOTS[name],
                            GROUP_DIMS_V10[name] - GROUP_DIMS_V8[name],
                        ),
                    ],
                    dim=-1,
                )
                for name, grp in zip(TOKEN_GROUPS, old_groups, strict=True)
            ]
            cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
            pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
            model_v9.eval()
            model_v10.eval()
            with torch.no_grad():
                out9 = model_v9(g, old_groups, cats, pad)
                out10 = model_v10(g, new_groups, cats, pad)
            self.assertLessEqual(
                float((out9["policy_logits"] - out10["policy_logits"]).abs().max()),
                1e-6,
            )
            self.assertLessEqual(
                float((out9["value"] - out10["value"]).abs().max()),
                1e-6,
            )

    def test_v8_to_v10_zero_init_warmstart_metadata_and_step0_parity(self) -> None:
        cfg_v8 = _small_cfg("v8_physics")
        torch.manual_seed(23)
        model_v8 = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg_v8))
        sd_v8 = model_v8.state_dict()
        self.assertEqual(tuple(sd_v8["global_proj.0.weight"].shape), (64, 190))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v8.pt"
            save_token_checkpoint(path, model_v8, cfg_v8, {}, {})
            with self.assertRaises(ValueError):
                load_token_checkpoint(
                    path,
                    target_obs_version="v10_zero_drop",
                    allow_v9_to_v10_warmstart=True,
                )
            model_v10, cfg10, _, _, _, online10 = load_token_checkpoint(
                path,
                device="cpu",
                target_obs_version="v10_zero_drop",
                allow_v8_to_v9_warmstart=True,
                allow_v9_to_v10_warmstart=True,
            )
            self.assertEqual(cfg10["obs_version"], "v10_zero_drop")
            self.assertEqual(cfg10["group_dims"], GROUP_DIMS_V10)
            ws = online10["warm_start"]
            self.assertEqual(ws["from"], "v8_physics")
            self.assertEqual(ws["to"], "v10_zero_drop")
            self.assertEqual(ws["zero_padded_global_columns"], [190, 211])
            self.assertEqual(ws["group_dims_to"], GROUP_DIMS_V10)
            self.assertEqual(ws["zero_padded_groups"]["jokers"], [15, 43])
            self.assertEqual(ws["zero_padded_groups"]["shop"], [16, 44])
            self.assertEqual(ws["zero_padded_groups"]["pack"], [15, 48])
            self.assertEqual(ws["zero_padded_groups"]["boss"], [75, 78])
            self.assertEqual(
                set(ws["zero_padded_groups"]), {"jokers", "shop", "pack", "boss"}
            )
            self.assertEqual(set(model_v10.state_dict()), set(sd_v8))
            self.assertTrue(
                torch.equal(
                    model_v10.state_dict()["global_proj.0.weight"][:, :190],
                    sd_v8["global_proj.0.weight"],
                )
            )
            self.assertTrue(
                torch.equal(
                    model_v10.state_dict()["global_proj.0.weight"][:, 190:],
                    torch.zeros(64, 21),
                )
            )
            for idx, name in enumerate(TOKEN_GROUPS):
                old_dim = int(GROUP_DIMS_V8[name])
                new_dim = int(GROUP_DIMS_V10[name])
                w = model_v10.state_dict()[f"group_projs.{idx}.0.weight"]
                self.assertTrue(
                    torch.equal(
                        w[:, old_dim:],
                        torch.zeros(int(w.shape[0]), new_dim - old_dim),
                    ),
                    name,
                )
            g8 = torch.randn(2, 190)
            g10 = torch.cat([g8, torch.randn(2, 21)], dim=1)
            old_groups = [
                torch.randn(2, GROUP_MAX_SLOTS[name], GROUP_DIMS_V8[name])
                for name in TOKEN_GROUPS
            ]
            new_groups = [
                torch.cat(
                    [
                        grp,
                        torch.randn(
                            2,
                            GROUP_MAX_SLOTS[name],
                            GROUP_DIMS_V10[name] - GROUP_DIMS_V8[name],
                        ),
                    ],
                    dim=-1,
                )
                for name, grp in zip(TOKEN_GROUPS, old_groups, strict=True)
            ]
            cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
            pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
            model_v8.eval()
            model_v10.eval()
            with torch.no_grad():
                out8 = model_v8(g8, old_groups, cats, pad)
                out10 = model_v10(g10, new_groups, cats, pad)
            self.assertLessEqual(
                float((out8["policy_logits"] - out10["policy_logits"]).abs().max()),
                1e-6,
            )
            self.assertLessEqual(
                float((out8["value"] - out10["value"]).abs().max()),
                1e-6,
            )

    def test_v10_to_v11_and_v9_to_v11_warmstart_step0_parity(self) -> None:
        def rich_cfg(obs_version: str) -> dict:
            return {
                "d_model": 64,
                "nhead": 2,
                "num_layers": 1,
                "dim_feedforward": 128,
                "dropout": 0.0,
                "policy_head_mode": "pointer_v1",
                "enable_subset_scorer": True,
                "use_p_win_head": True,
                "obs_version": obs_version,
            }

        for source_version, flag_name in (
            ("v10_zero_drop", "allow_v10_to_v11_warmstart"),
            ("v9_all_deck", "allow_v9_to_v11_warmstart"),
        ):
            with self.subTest(source_version=source_version):
                cfg_src = rich_cfg(source_version)
                torch.manual_seed(31 if source_version == "v10_zero_drop" else 37)
                model_src = BalatroEntityTokenTransformer(
                    **model_kwargs_from_config(cfg_src)
                )
                sd_src = model_src.state_dict()
                self.assertEqual(
                    tuple(sd_src["global_proj.0.weight"].shape),
                    (64, GLOBAL_TOKEN_DIM_V10),
                )
                if source_version == "v10_zero_drop":
                    n_keys = len(sd_src)
                    sd_adapted = adapt_v10_state_dict_to_v11(sd_src)
                    self.assertEqual(len(sd_adapted), n_keys)
                    self.assertEqual(
                        tuple(sd_adapted["global_proj.0.weight"].shape),
                        (64, GLOBAL_TOKEN_DIM_V11),
                    )
                    self.assertTrue(
                        torch.equal(
                            sd_adapted["global_proj.0.weight"][
                                :, :GLOBAL_TOKEN_DIM_V10
                            ],
                            sd_src["global_proj.0.weight"],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            sd_adapted["global_proj.0.weight"][
                                :, GLOBAL_TOKEN_DIM_V10 :
                            ],
                            torch.zeros(64, GLOBAL_TOKEN_DIM_V11 - GLOBAL_TOKEN_DIM_V10),
                        )
                    )
                    for key in sd_src:
                        if key != "global_proj.0.weight":
                            self.assertTrue(torch.equal(sd_adapted[key], sd_src[key]), key)

                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f"{source_version}.pt"
                    save_token_checkpoint(path, model_src, cfg_src, {}, {})
                    with self.assertRaises(ValueError):
                        load_token_checkpoint(
                            path, target_obs_version="v11_zero_drop_p2"
                        )
                    wrong_flag = (
                        "allow_v9_to_v11_warmstart"
                        if flag_name == "allow_v10_to_v11_warmstart"
                        else "allow_v10_to_v11_warmstart"
                    )
                    with self.assertRaises(ValueError):
                        load_token_checkpoint(
                            path,
                            target_obs_version="v11_zero_drop_p2",
                            **{wrong_flag: True},
                        )
                    with self.assertRaises(ValueError):
                        ensure_obs_version_match(
                            {"obs_version": source_version}, "v11_zero_drop_p2"
                        )
                    self.assertEqual(
                        ensure_obs_version_match(
                            {"obs_version": source_version},
                            "v11_zero_drop_p2",
                            **{flag_name: True},
                        ),
                        "v11_zero_drop_p2",
                    )
                    model_v11, cfg11, _, _, _, online11 = load_token_checkpoint(
                        path,
                        device="cpu",
                        target_obs_version="v11_zero_drop_p2",
                        **{flag_name: True},
                    )
                    self.assertEqual(cfg11["obs_version"], "v11_zero_drop_p2")
                    self.assertEqual(cfg11["global_token_dim"], GLOBAL_TOKEN_DIM_V11)
                    self.assertEqual(cfg11["group_dims"], GROUP_DIMS_V11)
                    ws = online11["warm_start"]
                    self.assertEqual(ws["from"], source_version)
                    self.assertEqual(ws["to"], "v11_zero_drop_p2")
                    self.assertEqual(
                        ws["zero_padded_global_columns"],
                        [GLOBAL_TOKEN_DIM_V10, GLOBAL_TOKEN_DIM_V11],
                    )
                    self.assertTrue(ws["optimizer_reset"])
                    self.assertEqual(ws["group_dims_to"], GROUP_DIMS_V11)
                    old_group_dims = (
                        GROUP_DIMS_V8
                        if source_version == "v9_all_deck"
                        else GROUP_DIMS_V10
                    )
                    expected_zero_groups = {
                        name: [int(old_group_dims[name]), int(GROUP_DIMS_V11[name])]
                        for name in TOKEN_GROUPS
                        if int(GROUP_DIMS_V11[name]) > int(old_group_dims[name])
                    }
                    self.assertEqual(ws["zero_padded_groups"], expected_zero_groups)
                    if source_version == "v10_zero_drop":
                        self.assertEqual(expected_zero_groups, {})
                    else:
                        self.assertEqual(
                            set(expected_zero_groups),
                            {"jokers", "shop", "pack", "boss"},
                        )
                    target_sd = model_v11.state_dict()
                    self.assertEqual(set(target_sd), set(sd_src))
                    self.assertTrue(
                        torch.equal(
                            target_sd["global_proj.0.weight"][:, :GLOBAL_TOKEN_DIM_V10],
                            sd_src["global_proj.0.weight"],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            target_sd["global_proj.0.weight"][:, GLOBAL_TOKEN_DIM_V10:],
                            torch.zeros(
                                64, GLOBAL_TOKEN_DIM_V11 - GLOBAL_TOKEN_DIM_V10
                            ),
                        )
                    )
                    for idx, name in enumerate(TOKEN_GROUPS):
                        key = f"group_projs.{idx}.0.weight"
                        old_dim = int(old_group_dims[name])
                        new_dim = int(GROUP_DIMS_V11[name])
                        w = target_sd[key]
                        self.assertTrue(torch.equal(w[:, :old_dim], sd_src[key][:, :old_dim]), name)
                        if new_dim > old_dim:
                            self.assertTrue(
                                torch.equal(
                                    w[:, old_dim:],
                                    torch.zeros(int(w.shape[0]), new_dim - old_dim),
                                ),
                                name,
                            )
                        else:
                            self.assertTrue(torch.equal(w, sd_src[key]), name)
                        self.assertTrue(
                            torch.equal(
                                target_sd[f"group_projs.{idx}.0.bias"],
                                sd_src[f"group_projs.{idx}.0.bias"],
                            )
                        )

                    torch.manual_seed(41)
                    g_src = torch.randn(2, GLOBAL_TOKEN_DIM_V10)
                    # Arbitrary non-zero F6/F10 appended input must contribute zero.
                    g_new = torch.cat(
                        [
                            g_src,
                            torch.randn(
                                2, GLOBAL_TOKEN_DIM_V11 - GLOBAL_TOKEN_DIM_V10
                            )
                            * 3.0
                            + 1.0,
                        ],
                        dim=1,
                    )
                    old_groups = [
                        torch.randn(
                            2, GROUP_MAX_SLOTS[name], int(old_group_dims[name])
                        )
                        for name in TOKEN_GROUPS
                    ]
                    new_groups = []
                    for name, grp in zip(TOKEN_GROUPS, old_groups, strict=True):
                        old_dim = int(old_group_dims[name])
                        new_dim = int(GROUP_DIMS_V11[name])
                        if new_dim > old_dim:
                            new_groups.append(
                                torch.cat(
                                    [
                                        grp,
                                        torch.randn(
                                            2,
                                            GROUP_MAX_SLOTS[name],
                                            new_dim - old_dim,
                                        )
                                        * 2.0,
                                    ],
                                    dim=-1,
                                )
                            )
                        else:
                            new_groups.append(grp)
                    cats = torch.zeros(2, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS, dtype=torch.long)
                    pad = torch.zeros(2, TOKEN_SEQ_LEN, dtype=torch.bool)
                    play_masks = torch.tensor(
                        [[0b11, 0b101, 0, 0], [0b1, 0b11, 0b111, 0]], dtype=torch.long
                    )
                    disc_masks = torch.tensor(
                        [[0b1, 0b11, 0, 0], [0b101, 0b11, 0b111, 0]], dtype=torch.long
                    )
                    play_feats = torch.randn(2, 4, SUBSET_FEAT_DIM)
                    disc_feats = torch.randn(2, 4, SUBSET_FEAT_DIM)
                    play_counts = torch.tensor([2, 3], dtype=torch.long)
                    disc_counts = torch.tensor([2, 3], dtype=torch.long)
                    subset_kwargs = {
                        "play_masks": play_masks,
                        "play_feats": play_feats,
                        "play_counts": play_counts,
                        "disc_masks": disc_masks,
                        "disc_feats": disc_feats,
                        "disc_counts": disc_counts,
                    }
                    model_src.eval()
                    model_v11.eval()
                    with torch.no_grad():
                        out_src = model_src(
                            g_src, old_groups, cats, pad, **subset_kwargs
                        )
                        out_v11 = model_v11(
                            g_new, new_groups, cats, pad, **subset_kwargs
                        )
                    for key in (
                        "policy_logits",
                        "value",
                        "p_win_prob",
                        "p_win_calib_logit",
                        "p_win_logit",
                        "ante_pred",
                        "pointer_entity_logits",
                        "play_subset_logits",
                        "disc_subset_logits",
                    ):
                        self.assertIn(key, out_src)
                        self.assertIn(key, out_v11)
                        max_diff = float(
                            (out_src[key] - out_v11[key]).abs().max()
                        )
                        self.assertLessEqual(max_diff, 1e-6, f"{source_version}:{key}")

    def test_legacy_checkpoint_load_and_partial_resume_metadata(self) -> None:
        cfg = _small_cfg("v8_physics")
        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy = tmp_path / "legacy.pt"
            # Old v31b-style payload: only config/state_dict/stats/online_state.
            torch.save(
                {
                    "config": cfg,
                    "state_dict": model.state_dict(),
                    "stats": {},
                    "online_state": {"stage": "ppo", "ppo_cycle": 7},
                },
                legacy,
            )
            loaded, loaded_cfg, _, _, _, online = load_token_checkpoint(
                legacy, device="cpu"
            )
            self.assertEqual(loaded_cfg["obs_version"], "v8_physics")
            self.assertEqual(online["ppo_cycle"], 7)
            self.assertEqual(load_training_resume_state(legacy), {})

            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            opt.zero_grad()
            sum(p.float().sum() for p in model.parameters()).backward()
            opt.step()
            rng_state = capture_rng_state()
            new_path = tmp_path / "new.pt"
            save_token_checkpoint(
                new_path,
                model,
                cfg,
                {},
                {"stage": "ppo", "ppo_cycle": 9},
                optimizer_state_dict=opt.state_dict(),
                rng_state=rng_state,
                cycle=2,
                global_cycle=9,
                obs_version="v8_physics",
            )
            meta = load_training_resume_state(new_path)
            self.assertIn("optimizer_state_dict", meta)
            self.assertIn("rng_state", meta)
            self.assertEqual(meta["cycle"], 2)
            self.assertEqual(meta["global_cycle"], 9)
            self.assertEqual(meta["obs_version"], "v8_physics")
            opt2 = torch.optim.AdamW(model.parameters(), lr=1e-4)
            opt2.load_state_dict(meta["optimizer_state_dict"])
            self.assertTrue(restore_rng_state(meta["rng_state"]))
            loaded2, _, _, _, _, online2 = load_token_checkpoint(new_path, device="cpu")
            self.assertEqual(online2["ppo_cycle"], 9)

    def test_milestone_checkpoint_save_and_rolling_prune(self) -> None:
        import train_token_ppo as trainer

        cfg = _small_cfg("v8_physics")
        torch.manual_seed(13)
        model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "run.pt"
            args = SimpleNamespace(
                out=out_path,
                milestone_keep=2,
                milestone_interval_cycles=2,
                milestone_interval_sec=0.0,
            )
            milestone_state = {"last_time": time.monotonic(), "last_cycle": 0}
            saved: list[Path] = []
            for cycle in range(1, 7):
                model_path = trainer._save_cycle_checkpoint(
                    args,
                    model,
                    cfg,
                    {},
                    {"stage": "ppo", "ppo_cycle": cycle},
                    optimizer=optimizer,
                    cycle=cycle,
                    global_cycle=cycle,
                    obs_version="v8_physics",
                    milestone_state=milestone_state,
                )
                if model_path is not None:
                    saved.append(model_path)
            self.assertEqual(
                [p.name for p in saved],
                ["run_milestone_c2.pt", "run_milestone_c4.pt", "run_milestone_c6.pt"],
            )
            remaining = sorted(
                p.name for p in Path(tmp).glob("run_milestone_c*.pt")
            )
            self.assertEqual(remaining, ["run_milestone_c4.pt", "run_milestone_c6.pt"])
            latest = torch.load(out_path, map_location="cpu", weights_only=True)
            self.assertIn("optimizer_state_dict", latest)
            self.assertIn("rng_state", latest)
            self.assertEqual(latest["cycle"], 6)
            self.assertEqual(latest["global_cycle"], 6)
            self.assertEqual(latest["obs_version"], "v8_physics")
            self.assertEqual(
                [p.name for p in prune_milestone_checkpoints(out_path, 1)],
                ["run_milestone_c6.pt"],
            )

    def test_model_weight_hashes_match_standalone_and_evaluate_buffer_vectorized(self) -> None:
        cfg = _small_cfg("v8_physics")
        torch.manual_seed(17)
        model = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))
        hashes = model_weight_hashes(model)
        self.assertEqual(hashes["actor"], actor_hash(model))
        self.assertEqual(hashes["critic"], critic_hash(model))

        # Deterministic stub + small rollout buffer: vectorized evaluate_buffer must
        # match the previous per-row PhaseMetrics/ValueBucketMetrics accumulation.
        class StubModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.use_privileged_critic = False
                self.policy_head_mode = "phase_multi"
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, g, groups, cats, pad, privileged=None):
                logits = g[:, :36]
                value = g[:, 36:37]
                return {"policy_logits": logits, "value": value}

        stub = StubModel()
        buf = TokenRolloutBuffer(5)
        tokens, mask = _token_payload()
        rng = np.random.default_rng(5)
        for i in range(5):
            tok = {
                "global": rng.normal(size=GLOBAL_TOKEN_DIM).astype(np.float32),
                "groups": tokens["groups"],
                "cat_ids": tokens["cat_ids"],
                "pad_mask": tokens["pad_mask"],
            }
            teacher_logits = rng.normal(size=36).astype(np.float32)
            buf.add(
                tok,
                mask,
                action=int(rng.integers(0, 36)),
                log_prob=-1.0,
                value=0.0,
                reward=0.0,
                done=False,
                teacher_logits=teacher_logits,
                teacher_value=0.0,
                phase_idx=int(i % 6),
                ante=float(1 + (i % 10)),
                dollars=float(i * 7.0),
            )
        targets = rng.normal(size=5).astype(np.float32)
        got = evaluate_buffer(
            stub,
            buf,
            targets,
            value_std=2.0,
            device=torch.device("cpu"),
            batch_size=5,
        )
        # Recompute with the legacy per-row loop on the same batch.
        metrics = PhaseMetrics()
        buckets = ValueBucketMetrics()
        batch = buf.batch_tensors(np.arange(5), device=torch.device("cpu"))
        with torch.no_grad():
            out = stub(
                batch["global"],
                batch["groups"],
                batch["cat_ids"],
                batch["pad_mask"],
            )
            logits = out["policy_logits"]
            teacher = torch.from_numpy(buf.teacher_logits[:5]).to(torch.device("cpu"))
            kl1 = masked_teacher_kl(logits, teacher, batch["action_mask"], temperature=1.0)
            kl15 = masked_teacher_kl(logits, teacher, batch["action_mask"], temperature=1.5)
            se = masked_entropy(logits, batch["action_mask"])
            te = masked_entropy(teacher, batch["action_mask"])
            top1 = (
                logits.masked_fill(~batch["action_mask"], -1e9).argmax(dim=-1)
                == teacher.masked_fill(~batch["action_mask"], -1e9).argmax(dim=-1)
            ).float()
            values = out["value"].reshape(-1)
            target_t = torch.from_numpy(targets.astype(np.float32))
        kl1_l, kl15_l, top1_l, se_l, te_l = (
            kl1.numpy(),
            kl15.numpy(),
            top1.numpy(),
            se.numpy(),
            te.numpy(),
        )
        val_l = values.numpy()
        tgt_l = target_t.numpy()
        for j in range(5):
            metrics.update(
                int(buf.phase_idx[j]),
                kl1=float(kl1_l[j]),
                kl15=float(kl15_l[j]),
                top1=float(top1_l[j]),
                teacher_ent=float(te_l[j]),
                student_ent=float(se_l[j]),
                target_value=float(tgt_l[j]),
                pred_value=float(val_l[j]),
                action=int(buf.actions[j]),
            )
            buckets.update(
                float(buf.ante[j]),
                float(buf.dollars[j]),
                target_value=float(tgt_l[j]),
                pred_value=float(val_l[j]),
            )
        expected = metrics.metrics(value_std=2.0)
        expected["value_buckets"] = buckets.metrics(value_std=2.0, min_cell_count=50)
        self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
