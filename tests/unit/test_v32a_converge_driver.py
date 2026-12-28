"""Unit tests for scripts/run_v32a_converge.py."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "run_v32a_converge.py"

try:
    import torch

    HAS_TORCH = True
except ModuleNotFoundError:  # pragma: no cover - lightweight .venv without torch
    HAS_TORCH = False


def _load_driver():
    spec = importlib.util.spec_from_file_location("run_v32a_converge_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _healthy_dignity_metrics() -> dict:
    """v39a_seg4-like healthy dignity metrics for guard-aware convergence tests."""
    return {
        "games": 500,
        "csell_events": 417,
        "csell_runs": 178,
        "csell_run_ratio": 0.356,
        "csell_events_per_game": 0.834,
        "effort_metrics": {
            "final_blind_score_ratio": {
                "count": 300, "mean": 0.9, "median": 0.9, "lt_0.5_ratio": 0.1
            },
            "final_hand_effort_current": {
                "count": 300, "mean": 0.95, "median": 0.95, "lt_0.5_ratio": 0.1
            },
            "final_hand_effort_retained": {
                "count": 300, "mean": 1.245, "median": 1.24, "lt_0.5_ratio": 0.05
            },
            "joker_count_drop": {
                "count": 300, "mean": 0.51, "median": 0.5, "lt_0.5_ratio": 0.4
            },
        },
        "missing_metrics": [],
        "available": True,
    }


class TestV32AConvergeDriver(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_driver()

    def test_command_generation_and_chaining_no_reset(self) -> None:
        from balatro_fsd.training.segment_runner import build_train_cmd

        args = self.mod.build_parser().parse_args([])
        with tempfile.TemporaryDirectory() as tmp:
            seg_dir = Path(tmp)
            lr2, mf2 = self.mod.compute_segment_lr_params(
                args.base_lr, args.lr_min_frac, args.lr_floor, 0
            )
            self.assertAlmostEqual(lr2, 1e-4, places=12)
            self.assertAlmostEqual(mf2, 0.30, places=12)

            spec2 = self.mod.build_v32a_segment_spec(
                args, seg_num=2, lr=lr2, lr_min_frac=mf2, segments_dir=seg_dir
            )
            cmd2 = build_train_cmd(spec2, root=ROOT)
            self.assertNotIn("--reset-online-state", cmd2)
            self.assertIn("--checkpoint", cmd2)
            self.assertEqual(
                cmd2[cmd2.index("--checkpoint") + 1],
                "artifacts/entity_token_v32a_seg1.pt",
            )
            for flag, want in (
                ("--obs-version", "v9_all_deck"),
                ("--policy-head-mode", "pointer_v1"),
                ("--critic-mode", "hl_gauss"),
                ("--critic-num-bins", "51"),
                ("--critic-sigma-ratio", "0.75"),
                ("--kl-anchor-checkpoint", "artifacts/entity_token_v31c_seg2.pt"),
                ("--kl-beta0", "0.05"),
                ("--kl-kickstart-steps", "25000000"),
                ("--play-score-prior-init", "10.0"),
                ("--shop-ent-target", "0.5"),
                ("--shop-ent-mult", "1.0"),
                ("--shop-ent-lr", "0.25"),
                ("--shop-ent-mult-max", "6.0"),
                ("--n-envs", "256"),
                ("--rollout-steps", "32768"),
                ("--gamma", "0.996"),
                ("--gae-lambda", "0.96"),
                ("--reward-mode", "pure_win"),
                ("--lr-min-frac", "0.3"),
            ):
                self.assertIn(flag, cmd2, f"missing flag {flag}")
                self.assertEqual(cmd2[cmd2.index(flag) + 1], want, f"mismatch for {flag}")
            self.assertIn("--async-ring-buffer", cmd2)
            self.assertIn("--auto-hw", cmd2)
            self.assertIn("--enable-subset-scorer", cmd2)

            # Seg 3 chains from seg2.pt.
            spec3 = self.mod.build_v32a_segment_spec(
                args, seg_num=3, lr=lr2, lr_min_frac=mf2, segments_dir=seg_dir
            )
            self.assertEqual(spec3.checkpoint_in, seg_dir / "entity_token_v32a_seg2.pt")

            # Decay count 1 halves LR to 5e-5 (decays to 1.5e-5 floor).
            lr_d1, mf_d1 = self.mod.compute_segment_lr_params(1e-4, 0.30, 1.5e-5, 1)
            self.assertAlmostEqual(lr_d1, 5e-5, places=12)
            self.assertAlmostEqual(mf_d1, 0.30, places=12)
            # High decay count clamps cleanly at floor.
            lr_d5, mf_d5 = self.mod.compute_segment_lr_params(1e-4, 0.30, 1.5e-5, 5)
            self.assertAlmostEqual(lr_d5, 1.5e-5, places=12)
            self.assertAlmostEqual(mf_d5, 1.0, places=12)

    def test_convergence_warmup_lr_decay_and_stop(self) -> None:
        args = self.mod.build_parser().parse_args([])
        conv = self.mod.initial_v32a_convergence_state(args)

        # Seg 2 is warmup: White < 82% does not trigger regression, no BEST, streak stays 0.
        d2 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=2,
            checkpoint_rel="artifacts/entity_token_v32a_seg2.pt",
            gold_win_pct=10.0,
            gold_mean_ante=3.5,
            white_win_pct=70.0,
        )
        self.assertTrue(d2["warmup_deferred"])
        self.assertFalse(d2["promoted_to_best"])
        self.assertEqual(conv["no_improve_streak"], 0)
        self.assertIsNone(conv["best_segment"])

        healthy_dignity = _healthy_dignity_metrics()
        # Seg 3 promotes BEST.
        d3 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=3,
            checkpoint_rel="artifacts/entity_token_v32a_seg3.pt",
            gold_win_pct=15.0,
            gold_mean_ante=4.2,
            white_win_pct=88.0,
            dignity_metrics=healthy_dignity,
        )
        self.assertTrue(d3["promoted_to_best"])
        self.assertEqual(conv["best_segment"], 3)
        self.assertEqual(conv["no_improve_streak"], 0)

        # Seg 4, 5, 6 do not improve -> streak 3 halves LR.
        for seg_n, white_p in ((4, 86.0), (5, 80.0), (6, 87.0)):
            d = self.mod.advance_v32a_convergence(
                conv,
                seg_num=seg_n,
                checkpoint_rel=f"artifacts/entity_token_v32a_seg{seg_n}.pt",
                gold_win_pct=14.0 if seg_n != 5 else 20.0,
                gold_mean_ante=4.0,
                white_win_pct=white_p,
                dignity_metrics=healthy_dignity,
            )
            self.assertFalse(d["promoted_to_best"])
            if seg_n == 5:
                self.assertTrue(d["white_blocked"])
            if seg_n == 6:
                self.assertTrue(d["lr_decayed"])
                self.assertAlmostEqual(conv["lr"], 5e-5, places=12)
                self.assertEqual(conv["lr_decay_count"], 1)
                self.assertEqual(conv["status"], "running")

        # Seg 7 hits streak 4 -> converged_stop.
        d7 = self.mod.advance_v32a_convergence(
            conv,
            seg_num=7,
            checkpoint_rel="artifacts/entity_token_v32a_seg7.pt",
            gold_win_pct=14.5,
            gold_mean_ante=4.1,
            white_win_pct=88.0,
            dignity_metrics=healthy_dignity,
        )
        self.assertTrue(d7["converged_stop"])
        self.assertEqual(conv["status"], "converged_stop")

    def test_steering_flags_all_six_positive_and_negative(self) -> None:
        healthy = {
            "macro_ent": 0.45,
            "sub_ent": 2.10,
            "effective_shop_ent_mult": 1.25,
            "pre_ev": 0.72,
            "kl_beta": 0.0,
            "white_win_pct": 91.0,
            "ante_1_3_death_pct": 38.0,
        }
        self.assertEqual(self.mod.compute_steering_flags(3, healthy), [])

        bad = {
            "macro_ent": 0.15,
            "sub_ent": 0.40,
            "effective_shop_ent_mult": 5.8,
            "pre_ev": 0.35,
            "kl_beta": 0.01,
            "white_win_pct": 79.0,
            "ante_1_3_death_pct": 60.0,
        }
        flags_s3 = self.mod.compute_steering_flags(3, bad)
        self.assertEqual(
            flags_s3,
            [
                "ENTROPY_COLLAPSE",
                "SHOP_FLOOR_SATURATED",
                "CRITIC_STALL",
                "KL_LEAK_AFTER_WARMUP",
                "WHITE_REGRESSION",
                "EARLY_DEATH_SPIKE",
            ],
        )
        # During warmup (seg 2), only entropy/shop-floor flags fire.
        flags_s2 = self.mod.compute_steering_flags(2, bad)
        self.assertEqual(flags_s2, ["ENTROPY_COLLAPSE", "SHOP_FLOOR_SATURATED"])

    def test_parsers_death_breakdown_and_report_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            gold_json = td / "gold.json"
            gold_json.write_text(
                json.dumps(
                    {
                        "results": {
                            "student": {
                                "games": 5,
                                "wins": 1,
                                "outcomes": [
                                    {"won": False, "ante": 2},
                                    {"won": False, "ante": 4},
                                    {"won": False, "ante": 6},
                                    {"won": False, "ante": 7},
                                    {"won": True, "ante": 8},
                                ],
                                "missed_oneshot_audit": {
                                    "combat_sell_joker_count": 1,
                                    "combat_sell_joker_runs": 1,
                                },
                                "effort_metrics": {
                                    "final_blind_score_ratio": {
                                        "count": 4,
                                        "mean": 0.9,
                                        "median": 0.9,
                                        "lt_0.5_ratio": 0.25,
                                    },
                                    "final_hand_effort_current": {
                                        "count": 4,
                                        "mean": 0.95,
                                        "median": 0.95,
                                        "lt_0.5_ratio": 0.25,
                                    },
                                    "final_hand_effort_retained": {
                                        "count": 4,
                                        "mean": 1.245,
                                        "median": 1.24,
                                        "lt_0.5_ratio": 0.0,
                                    },
                                    "joker_count_drop": {
                                        "count": 4,
                                        "mean": 0.51,
                                        "median": 0.5,
                                        "lt_0.5_ratio": 0.5,
                                    },
                                },
                                "effort_summary": {
                                    "enabled": True,
                                    "available": True,
                                    "lost_records": 4,
                                    "csell_events": 1,
                                    "csell_runs": 1,
                                    "csell_run_ratio": 0.2,
                                    "csell_run_pct": 20.0,
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            deaths = self.mod.extract_gold_death_metrics(gold_json)
            self.assertEqual(deaths["ante_1_3_death_pct"], 20.0)
            self.assertEqual(deaths["ante_4_5_death_pct"], 20.0)
            self.assertEqual(deaths["ante_6_7_death_pct"], 40.0)
            self.assertEqual(deaths["ante_7_to_win_pct"], 50.0)

            log_path = td / "train.log"
            log_lines = []
            for c in range(1, 26):
                log_lines.append(
                    f"[ppo] cycle={c}/3056 progress=0.001 beta=0.00000 lr=1.400e-05 "
                    f"decay_started=False prev_approx_kl=0.01 prev_ev=0.9"
                )
                log_lines.append(
                    f"[ppo] cycle={c} beta=0.00000 pre_ev=0.6500 pre_mse=0.0100 "
                    f"val_mean=0.1800 approx_kl=0.0120 clip=0.100 pg=-0.0020 vf=0.4500 "
                    f"kl_t1=0.3000 kl_t15=1.2000 epochs=4 macro_ent=0.4200 ptr_ent=0.0700 "
                    f"card_ent=0.0100 sub_ent=2.5000 gnorm=0.250"
                )
            log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            lt = self.mod.parse_train_log_tail(log_path, tail_cycles=20)
            self.assertEqual(lt["cycles_parsed"], 25)
            self.assertAlmostEqual(lt["macro_ent"], 0.42, places=5)
            self.assertAlmostEqual(lt["sub_ent"], 2.50, places=5)
            self.assertAlmostEqual(lt["ptr_ent"], 0.07, places=5)
            self.assertAlmostEqual(lt["vf_loss"], 0.45, places=5)
            self.assertAlmostEqual(lt["pre_ev"], 0.65, places=5)
            self.assertEqual(lt["kl_beta"], 0.0)
            self.assertAlmostEqual(lt["trainer_lr"], 1.4e-5, places=12)
            self.assertEqual(lt["kl_t1"], 0.0)
            self.assertEqual(lt["kl_t15"], 0.0)
            self.assertEqual(lt["nonfinite_count"], 0)
            self.assertEqual(lt["error_count"], 0)

            pos_log = td / "train_beta_positive.log"
            pos_log.write_text(
                "\n".join(
                    [
                        "[ppo] cycle=1/3056 progress=0.001 beta=0.02500 lr=3.500e-05 "
                        "decay_started=False prev_approx_kl=0.01 prev_ev=0.9",
                        "[ppo] cycle=1 beta=0.02500 pre_ev=0.6500 pre_mse=0.0100 "
                        "val_mean=0.1800 approx_kl=0.0120 clip=0.100 pg=-0.0020 "
                        "vf=0.4500 kl_t1=0.3000 kl_t15=1.2000 epochs=4 macro_ent=0.4200 "
                        "ptr_ent=0.0700 card_ent=0.0100 sub_ent=2.5000 gnorm=0.250",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            lt_pos = self.mod.parse_train_log_tail(pos_log, tail_cycles=20)
            self.assertAlmostEqual(lt_pos["trainer_lr"], 3.5e-5, places=12)
            self.assertAlmostEqual(lt_pos["kl_t1"], 0.3, places=6)
            self.assertAlmostEqual(lt_pos["kl_t15"], 1.2, places=6)

            steer_path = td / "steer.jsonl"
            steer_rows = [
                {"cycle": 1, "elapsed_s": 15.0, "collect_elapsed_s": 7.5, "staleness_kl": 0.001},
                {"cycle": 2, "elapsed_s": 26.0, "collect_elapsed_s": 8.5, "staleness_kl": 0.003},
                {"cycle": 3, "elapsed_s": 37.0, "collect_elapsed_s": 8.0, "staleness_kl": 0.005},
            ]
            steer_path.write_text(
                "\n".join(json.dumps(r) for r in steer_rows) + "\n", encoding="utf-8"
            )
            sm = self.mod.parse_steering_jsonl_metrics(steer_path, tail_cycles=20)
            self.assertAlmostEqual(sm["s_per_cycle"], 11.0, places=3)
            self.assertAlmostEqual(sm["collect_elapsed_s"], 8.0, places=3)
            self.assertAlmostEqual(sm["staleness_kl"], 0.003, places=5)

            # End-to-end mock driver across Seg 2..4 -> completed.
            start_ckpt = td / "entity_token_v32a_seg1.pt"
            start_ckpt.write_bytes(b"ckpt1")
            args = self.mod.build_parser().parse_args(
                [
                    "--start-segment",
                    "2",
                    "--end-segment",
                    "4",
                    "--start-checkpoint",
                    str(start_ckpt),
                    "--segments-dir",
                    str(td),
                ]
            )
            progress_path = td / "progress.json"
            report_path = td / "steering.txt"

            def fake_train(spec, **_kw):
                spec.checkpoint_out.write_bytes(b"ckpt")
                spec.train_log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
                spec.steering_out.write_text(
                    "\n".join(json.dumps(r) for r in steer_rows) + "\n", encoding="utf-8"
                )
                return {"ok": True}

            eval_scores = {
                2: (75.0, 6.5, 11.0, 3.8),
                3: (90.0, 7.2, 18.0, 4.5),
                4: (91.0, 7.3, 19.5, 4.7),
            }

            def fake_eval(spec, *, which, **_kw):
                wp, wa, gp, ga = eval_scores[spec.segment_index]
                if which == "white":
                    return {"win_rate_pct": wp, "mean_ante": wa, "nan_count": 0, "inf_count": 0}
                spec.eval_gold_out.write_text(
                    gold_json.read_text(encoding="utf-8"), encoding="utf-8"
                )
                return {"win_rate_pct": gp, "mean_ante": ga, "nan_count": 0, "inf_count": 0}

            with mock.patch.object(
                self.mod, "read_checkpoint_online_state", return_value={}
            ):
                result = self.mod.run_driver(
                    args,
                    progress_path=progress_path,
                    report_path=report_path,
                    segments_dir=td,
                    train_fn=fake_train,
                    eval_fn=fake_eval,
                    log_fn=lambda _m: None,
                )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["convergence"]["best_segment"], 4)
            self.assertAlmostEqual(result["convergence"]["best_gold_win_pct"], 19.5, places=3)
            txt = report_path.read_text(encoding="utf-8")
            self.assertIn("v32a Convergence Steering Report", txt)
            self.assertIn("19.5%", txt)
            self.assertIn("1.40e-05", txt)
            self.assertNotIn("/Users/", txt)

    def test_dignity_guard_mode_cli_defaults_legacy_and_conflicts(self) -> None:
        parser = self.mod.build_parser()
        cases = [
            ([], "warn", True),
            (["--dignity-guard-mode", "warn"], "warn", True),
            (["--dignity-guard-mode", "block"], "block", True),
            (["--dignity-guard-mode", "off"], "off", False),
            (["--dignity-guard"], "block", True),
            (["--no-dignity-guard"], "off", False),
            (["--dignity-guard", "--dignity-guard-mode", "block"], "block", True),
            (["--no-dignity-guard", "--dignity-guard-mode", "off"], "off", False),
        ]
        for argv, want_mode, want_enabled in cases:
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertEqual(args.dignity_guard_mode, want_mode)
                self.assertIs(args.dignity_guard, want_enabled)
                cfg = self.mod._dignity_guard_config_from_args(args)
                self.assertEqual(cfg["mode"], want_mode)
                self.assertIs(cfg["enabled"], want_enabled)
                conv = self.mod.initial_v32a_convergence_state(args)
                self.assertEqual(conv["dignity_guard_mode"], want_mode)
                self.assertIs(conv["dignity_guard_enabled"], want_enabled)

        # parse_converge_args resolves the same effective mode (legacy preset path).
        parsed = self.mod.parse_converge_args(["--preset", "legacy"])
        self.assertEqual(parsed.dignity_guard_mode, "warn")
        parsed_block = self.mod.parse_converge_args(
            ["--preset", "legacy", "--dignity-guard"]
        )
        self.assertEqual(parsed_block.dignity_guard_mode, "block")

        # Conflicting explicit combinations fail fast with a clear message.
        for argv in (
            ["--dignity-guard", "--dignity-guard-mode", "off"],
            ["--dignity-guard", "--dignity-guard-mode", "warn"],
            ["--no-dignity-guard", "--dignity-guard-mode", "block"],
        ):
            with self.subTest(conflict=argv):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    parser.parse_args(argv)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn("conflicting dignity guard flags", err.getvalue())

    def test_dry_run_cli_smoke(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.mod.main(["--dry-run"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("range=seg2..seg10", out)
        self.assertIn("seg2 train:", out)
        self.assertIn("seg3 train:", out)
        self.assertIn("--critic-mode hl_gauss", out)
        self.assertIn("--play-score-prior-init 10.0", out)
        self.assertIn("--lr-min-frac 0.3", out)
        self.assertIn("dignity_guard_mode=warn", out)
        self.assertNotIn("--reset-online-state", out)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_read_checkpoint_online_state_with_torch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "seg1.pt"
            torch.save(
                {
                    "obs_version": "v9_all_deck",
                    "online_state": {
                        "ppo_cycle": 382,
                        "kl_kickstart_steps_done": 12_517_376,
                        "effective_shop_ent_mult": 2.25,
                        "kl_anchor_checkpoint": "artifacts/entity_token_v31c_seg2.pt",
                        "ppo_last_metrics": {"shop_entropy": 0.48},
                    },
                },
                ckpt,
            )
            info = self.mod.read_checkpoint_online_state(ckpt)
            self.assertEqual(info["ppo_cycle"], 382)
            self.assertEqual(info["kl_kickstart_steps_done"], 12_517_376)
            self.assertAlmostEqual(info["effective_shop_ent_mult"], 2.25, places=6)
            self.assertAlmostEqual(info["shop_entropy"], 0.48, places=6)
            self.assertEqual(info["obs_version"], "v9_all_deck")


if __name__ == "__main__":
    unittest.main()
