"""Unit/integration tests for postmortem sidecar, inspect CLI, and replay verify."""

from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from balatro_fsd.review.postmortem import (
    SCHEMA_POSTMORTEM,
    build_postmortem_record,
    diff_postmortem,
    format_diff_text,
    format_single_record_text,
    format_summary_text,
    load_postmortem_records,
    summarize_postmortem,
    validate_postmortem_seed,
    write_postmortem_record,
)

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_script(name: str):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_postmortem_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _raw_snapshot(
    *,
    ante: int = 5,
    round_num: int = 7,
    blind_name: str = "Big Blind",
    blind_key: str = "bl_big",
    is_boss: bool = False,
    chips: float = 900.0,
    blind_chips: float = 1200.0,
    dollars: int = 12,
    hands_left: int = 0,
    discards_left: int = 1,
) -> dict:
    return {
        "ante": ante,
        "round": round_num,
        "blind": {
            "key": blind_key,
            "name": blind_name,
            "is_boss": is_boss,
            "chips_required": blind_chips,
        },
        "chips": chips,
        "blind_chips": blind_chips,
        "dollars": dollars,
        "hands_left": hands_left,
        "discards_left": discards_left,
        "jokers": [
            {"key": "j_abstract", "name": "Abstract Joker", "sell_cost": 4},
        ],
        "consumables": [
            {"key": "c_aura", "name": "Aura", "set": "Tarot", "sell_cost": 2},
        ],
        "poker_hands": [
            {"name": "Pair", "level": 3},
            {"name": "High Card", "level": 2},
        ],
        "joker_limit": 5,
        "consumable_limit": 2,
        "deck_remaining": 20,
        "deck_total": 52,
    }


def _sample_record(seed: str = "EXIT_TRAIN_30", **kwargs) -> dict:
    trajectory = [
        {"step": 0, "phase": "shop", "round": 2, "p_win": 0.60, "action_type": 10},
        {"step": 1, "phase": "selecting_hand", "round": 5, "p_win": 0.70, "action_type": 3},
        {"step": 2, "phase": "selecting_hand", "round": 5, "p_win": 0.30, "action_type": 4},
        {"step": 3, "phase": "selecting_hand", "round": 5, "p_win": 0.50, "action_type": 3},
        {"step": 4, "phase": "selecting_hand", "round": 5, "p_win": 0.20, "action_type": 3},
    ]
    actions = [
        {"action_type": 10, "entity_slot": 0, "card_mask": 0, "target_mask": 0},
        {"action_type": 3, "entity_slot": 0, "card_mask": 0x5, "target_mask": 0},
        {"action_type": 4, "entity_slot": 0, "card_mask": 0x3, "target_mask": 0},
        {"action_type": 3, "entity_slot": 0, "card_mask": 0x9, "target_mask": 0},
        {"action_type": 3, "entity_slot": 0, "card_mask": 0x11, "target_mask": 0},
    ]
    return build_postmortem_record(
        seed=seed,
        deck="b_red",
        stake=8,
        obs_version="v9_all_deck",
        max_steps=2000,
        stop_on_win=True,
        optimize_order=False,
        action_history=actions,
        trajectory=trajectory,
        raw_snapshot=_raw_snapshot(**kwargs),
        pwin_source="p_win_prob",
    )


class TestPostmortemPure(unittest.TestCase):
    def test_schema_timeline_tags_replay_key_and_roundtrip(self) -> None:
        record = _sample_record()
        self.assertEqual(record["schema"], SCHEMA_POSTMORTEM)
        self.assertEqual(record["seed"], "EXIT_TRAIN_30")
        self.assertEqual(record["replay_key"]["seed"], "EXIT_TRAIN_30")
        self.assertEqual(len(record["replay_key"]["action_history_sha256"]), 64)
        snap = record["snapshot"]
        self.assertEqual(snap["ante"], 5)
        self.assertEqual(snap["round"], 7)
        self.assertEqual(snap["blind_name"], "Big Blind")
        self.assertEqual(snap["score_achieved"], 900.0)
        self.assertEqual(snap["score_required"], 1200.0)
        self.assertAlmostEqual(snap["score_ratio"], 0.75, places=6)
        self.assertEqual(snap["jokers"][0]["key"], "j_abstract")
        self.assertEqual(snap["consumables"][0]["key"], "c_aura")
        self.assertEqual(snap["hand_levels"]["Pair"], 3)
        timeline = record["pwin_drop_timeline"]
        self.assertEqual(len(timeline), 2)
        self.assertEqual(timeline[0]["step"], 1)
        self.assertEqual(timeline[0]["rounds_before_death"], 2)
        self.assertEqual(timeline[0]["action"], "play_hand")
        self.assertAlmostEqual(timeline[0]["delta_p_win"], -0.4, places=6)
        self.assertEqual(record["cause_tags"], ["missed_lethal"])
        self.assertNotIn("unsolvable_blind", record["cause_tags"])
        self.assertEqual(record["solvability"], "unknown")
        scaling = _sample_record(
            seed="EXIT_TRAIN_34",
            chips=400.0,
            blind_chips=1200.0,
            ante=5,
        )
        self.assertIn("scaling_deficit", scaling["cause_tags"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "pm.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as fh:
                write_postmortem_record(fh, record)
            loaded = load_postmortem_records(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["seed"], record["seed"])
            self.assertEqual(loaded[0]["replay_key"], record["replay_key"])

    def test_cause_tags_priority_and_unsolvable_summary(self) -> None:
        near = _sample_record(
            seed="EXIT_TRAIN_31",
            chips=1040.0,
            blind_chips=1200.0,
            ante=4,
            blind_name="The Wall",
            blind_key="bl_wall",
            is_boss=True,
        )
        self.assertIn("missed_lethal", near["cause_tags"])
        self.assertIn("boss_counter", near["cause_tags"])
        early = _sample_record(seed="EXIT_TRAIN_32", ante=1, is_boss=False)
        self.assertEqual(early["primary_cause"], "early_collapse")

        # Explicit unsolvable tag is preserved and summarized.
        unsolvable = _sample_record(seed="EXIT_TRAIN_33")
        probe = {"solvability": "unsolvable_blind", "unsolvable_blind": True}
        raw = _raw_snapshot()
        unsolvable = build_postmortem_record(
            seed="EXIT_TRAIN_33",
            deck="b_red",
            stake=8,
            obs_version="v9_all_deck",
            max_steps=2000,
            stop_on_win=True,
            optimize_order=False,
            action_history=unsolvable["action_history"],
            trajectory=[
                {"step": 0, "phase": "selecting_hand", "round": 7, "p_win": 0.1, "action_type": 3},
                {"step": 1, "phase": "selecting_hand", "round": 7, "p_win": 0.0, "action_type": 3},
            ],
            raw_snapshot=raw,
            solvability_probe=probe,
        )
        self.assertIn("unsolvable_blind", unsolvable["cause_tags"])
        self.assertEqual(unsolvable["solvability"], "unsolvable_blind")
        summary = summarize_postmortem([near, early, unsolvable])
        self.assertEqual(summary["total_lost"], 3)
        self.assertEqual(summary["solvability_distribution"]["unsolvable_blind"]["count"], 1)
        self.assertEqual(summary["solvability_distribution"]["unknown"]["count"], 2)
        self.assertEqual(
            summary["max_drop_round_distance_distribution"]["2-3"]["count"], 2
        )
        self.assertIn("Solvability distribution", format_summary_text(summary))
        self.assertIn("Top-3 p_win drops", format_single_record_text(unsolvable))

    def test_physical_effort_metrics_and_summary(self) -> None:
        blind_entry = {
            "joker_count": 3,
            "jokers": [
                {
                    "key": "j_abstract",
                    "name": "Abstract Joker",
                    "edition": "polychrome",
                    "eternal": True,
                    "perishable": False,
                    "rental": False,
                    "debuffed": False,
                    "chips_val": 0.0,
                    "mult_val": 0.0,
                    "x_mult_val": 1.5,
                    "is_scaling": False,
                    "scaling_counter": 0.0,
                    "perish_tally": 0.0,
                },
                {"key": "j_joker", "name": "Joker", "eternal": False},
            ],
            "poker_hands": [{"name": "Pair", "level": 4, "chips": 20.0, "mult": 8.0}],
        }
        last_hand_entry = {
            "actual_score": 5000.0,
            "max_score_current": 5000.0,
            "max_score_retained": 10000.0,
            "hand": [{"rank": "Ace", "suit": "Spades"}],
            "jokers": [{"key": "j_joker", "name": "Joker"}],
        }
        record = build_postmortem_record(
            seed="EXIT_TRAIN_40",
            deck="b_red",
            stake=8,
            obs_version="v9_all_deck",
            max_steps=2000,
            stop_on_win=True,
            optimize_order=False,
            action_history=[],
            trajectory=[],
            raw_snapshot=_raw_snapshot(chips=1500.0, blind_chips=1200.0),
            blind_entry=blind_entry,
            last_hand_entry=last_hand_entry,
            final_blind_score_ratio=0.999,
            final_hand_effort_current=1.0,
            final_hand_effort_retained=0.5,
            joker_count_drop=1,
        )
        self.assertAlmostEqual(record["final_blind_score_ratio"], 0.999)
        self.assertAlmostEqual(record["final_hand_effort_current"], 1.0)
        self.assertAlmostEqual(record["final_hand_effort_retained"], 0.5)
        self.assertEqual(record["joker_count_drop"], 1)
        self.assertEqual(record["blind_entry"]["joker_count"], 3)
        self.assertEqual(record["blind_entry"]["jokers"][0]["edition"], "polychrome")
        self.assertTrue(record["blind_entry"]["jokers"][0]["eternal"])
        self.assertEqual(record["last_hand_entry"]["actual_score"], 5000.0)
        self.assertIn("hand", record["snapshot"])

        # Fallbacks: score ratio clamps to [0,1] and joker drop derives from blind entry.
        clamped = build_postmortem_record(
            seed="EXIT_TRAIN_41",
            deck="b_red",
            stake=8,
            obs_version="v9_all_deck",
            max_steps=2000,
            stop_on_win=True,
            optimize_order=False,
            action_history=[],
            trajectory=[],
            raw_snapshot=_raw_snapshot(chips=1500.0, blind_chips=1200.0),
            blind_entry=blind_entry,
            last_hand_entry=last_hand_entry,
            final_hand_effort_current=0.25,
            final_hand_effort_retained=0.75,
        )
        self.assertEqual(clamped["final_blind_score_ratio"], 1.0)
        self.assertEqual(clamped["joker_count_drop"], 2)
        summary = summarize_postmortem([record, clamped])
        self.assertEqual(summary["final_blind_score_ratio_distribution"]["count"], 2)
        self.assertEqual(
            summary["final_blind_score_ratio_distribution"]["lt_count"], 0
        )
        self.assertEqual(
            summary["final_hand_effort_current_distribution"]["count"], 2
        )
        self.assertEqual(
            summary["final_hand_effort_current_distribution"]["lt_count"], 1
        )
        self.assertEqual(summary["joker_count_drop_distribution"]["gt_0_count"], 2)
        self.assertEqual(summary["effort_gap_summary"]["paired_count"], 2)
        self.assertEqual(len(summary["effort_gap_cases"]), 2)
        text = format_summary_text(summary)
        self.assertIn("Physical effort metrics", text)
        self.assertIn("final_hand_effort_retained", text)
        self.assertIn("gap_case", text)
        single = format_single_record_text(record)
        self.assertIn("final_hand_effort_retained=0.5", single)

    def test_holdout_seed_namespaces_are_blocked(self) -> None:
        for seed in (
            "SEALED_HOLDOUT2_0",
            "sealed_holdout2_99",
            "GOLD_HOLDOUT1_0",
            "gold_holdout7_3",
        ):
            with self.assertRaises(ValueError):
                validate_postmortem_seed(seed)
            with self.assertRaises(ValueError):
                _sample_record(seed=seed)
            with self.assertRaises(ValueError):
                write_postmortem_record(
                    io.StringIO(), {"schema": SCHEMA_POSTMORTEM, "seed": seed}
                )
        for seed in (
            "FSD_BENCH_0",
            "GOLD_BENCH_0",
            "EXIT_TRAIN_0",
            "TEST_SMOKE_0",
        ):
            self.assertEqual(validate_postmortem_seed(seed), seed)
            record = _sample_record(seed=seed)
            self.assertEqual(record["seed"], seed)
            handle = io.StringIO()
            write_postmortem_record(handle, record)
            self.assertIn(seed, handle.getvalue())

    def test_diff_and_cli_modes(self) -> None:
        old = [_sample_record(seed="EXIT_TRAIN_30")]
        new = [
            _sample_record(
                seed="EXIT_TRAIN_30",
                ante=4,
                blind_name="The Wall",
                blind_key="bl_wall",
                is_boss=True,
            ),
            _sample_record(seed="EXIT_TRAIN_31"),
        ]
        diff = diff_postmortem(old, new)
        self.assertEqual(diff["old_total_lost"], 1)
        self.assertEqual(diff["new_total_lost"], 2)
        self.assertEqual(diff["common_seeds"], 1)
        self.assertEqual(diff["regressed_count"], 1)
        self.assertEqual(diff["lost_after_only_regressed"], ["EXIT_TRAIN_31"])
        self.assertIn("The Wall", diff["boss_delta"])
        self.assertIn("Postmortem Diff", format_diff_text(diff))

        script = _load_script("inspect_postmortem")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p_old = tmp / "old.jsonl.gz"
            p_new = tmp / "new.jsonl.gz"
            with gzip.open(p_old, "wt", encoding="utf-8") as fh:
                for rec in old:
                    write_postmortem_record(fh, rec)
            with gzip.open(p_new, "wt", encoding="utf-8") as fh:
                for rec in new:
                    write_postmortem_record(fh, rec)
            for argv in (
                [str(p_new)],
                [str(p_new), "--json"],
                [str(p_new), "--seed", "EXIT_TRAIN_31"],
                [str(p_new), "--index", "0"],
                ["--diff", str(p_old), str(p_new)],
                ["--diff", str(p_old), str(p_new), "--json"],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = script.main(argv)
                self.assertEqual(rc, 0, (argv, buf.getvalue()))
                self.assertTrue(buf.getvalue().strip())

    def test_verify_replay_mismatch_detection_mocked(self) -> None:
        script = _load_script("inspect_postmortem")
        record = _sample_record()
        replay = dict(record["snapshot"])
        replay["ante"] = 4
        original = script._replay_snapshot
        script._replay_snapshot = lambda _rec, _cache: {
            "ante": replay["ante"],
            "round": replay["round"],
            "chips": replay["score_achieved"],
            "dollars": replay["dollars"],
            "blind": {
                "key": replay["blind_key"],
                "name": replay["blind_name"],
                "is_boss": replay["is_boss"],
            },
        }
        try:
            result = script.verify_records([record])
        finally:
            script._replay_snapshot = original
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["matched"], 0)
        self.assertEqual(result["mismatch"], 1)
        self.assertIn("ante", result["mismatches"][0]["mismatches"])


@unittest.skipUnless(HAS_TORCH, "torch+numpy+native required")
class TestPostmortemEvalIntegration(unittest.TestCase):
    def test_eval_save_postmortem_verify_replay_and_probe(self) -> None:
        from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_tiny_checkpoint(tmp / "tiny.pt")
            pm_path = tmp / "pm.jsonl.gz"
            out_json = tmp / "eval.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get(
                "PYTHONPATH", ""
            )
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "eval_token_transformer.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--obs-version",
                    "v9_all_deck",
                    "--policy-head-mode",
                    "pointer_v1",
                    "--deck",
                    "b_red",
                    "--games",
                    "2",
                    "--seed-prefix",
                    "EXIT_TRAIN_",
                    "--seed-start",
                    "0",
                    "--stake",
                    "8",
                    "--stop-on-win",
                    "--device",
                    "cpu",
                    "--max-steps",
                    "60",
                    "--n-slots",
                    "1",
                    "--n-threads",
                    "1",
                    "--torch-threads",
                    "1",
                    "--no-repr-health",
                    "--save-postmortem",
                    str(pm_path),
                    "--out",
                    str(out_json),
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"eval failed: stdout={proc.stdout[-1500:]} stderr={proc.stderr[-1500:]}",
            )
            self.assertTrue(pm_path.exists())
            records = load_postmortem_records(pm_path)
            self.assertGreaterEqual(len(records), 1)
            for rec in records:
                self.assertIn("final_blind_score_ratio", rec)
                self.assertIn("final_hand_effort_current", rec)
                self.assertIn("final_hand_effort_retained", rec)
                self.assertIn("joker_count_drop", rec)
                self.assertIn("blind_entry", rec)
                self.assertIn("last_hand_entry", rec)
            result = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(
                result["results"]["student"]["postmortem"]["lost_records"],
                len(records),
            )

            inspect = _load_script("inspect_postmortem")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = inspect.main([str(pm_path), "--verify-replay"])
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("mismatch=0", buf.getvalue())

            # Probe enriches records with solvability diagnostics.
            from balatro_fsd.review.postmortem_probe import probe_postmortem_records

            enriched = probe_postmortem_records(
                records,
                checkpoint=str(ckpt),
                rollouts=2,
                candidates_m=2,
                horizon_play_actions=2,
                horizon_steps=8,
                use_ema=False,
                torch_threads=1,
            )
            self.assertEqual(len(enriched), len(records))
            for rec in enriched:
                self.assertIn(
                    rec["solvability"],
                    ("solvable_blind", "unsolvable_blind", "unknown"),
                )
                self.assertIn("solvability_probe", rec)

    def test_eval_default_effort_metrics_and_opt_out(self) -> None:
        from tests.unit.test_v38_postgame_review import _make_tiny_checkpoint

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = _make_tiny_checkpoint(tmp / "tiny.pt")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get(
                "PYTHONPATH", ""
            )
            env["CUDA_VISIBLE_DEVICES"] = ""

            def _run_eval(out_path: Path, extra: list[str]) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS / "eval_token_transformer.py"),
                        "--checkpoint",
                        str(ckpt),
                        "--obs-version",
                        "v9_all_deck",
                        "--policy-head-mode",
                        "pointer_v1",
                        "--deck",
                        "b_red",
                        "--games",
                        "2",
                        "--seed-prefix",
                        "EXIT_TRAIN_",
                        "--seed-start",
                        "0",
                        "--stake",
                        "8",
                        "--stop-on-win",
                        "--device",
                        "cpu",
                        "--max-steps",
                        "60",
                        "--n-slots",
                        "1",
                        "--n-threads",
                        "1",
                        "--torch-threads",
                        "1",
                        "--no-repr-health",
                        *extra,
                        "--out",
                        str(out_path),
                    ],
                    cwd=REPO,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )

            default_out = tmp / "eval_default.json"
            proc = _run_eval(default_out, [])
            self.assertEqual(
                proc.returncode,
                0,
                f"eval failed: stdout={proc.stdout[-1200:]} stderr={proc.stderr[-1200:]}",
            )
            result = json.loads(default_out.read_text(encoding="utf-8"))
            student = result["results"]["student"]
            self.assertNotIn("postmortem", student)
            self.assertIn("effort_metrics", student)
            self.assertIn("effort_summary", student)
            for metric in (
                "final_blind_score_ratio",
                "final_hand_effort_current",
                "final_hand_effort_retained",
                "joker_count_drop",
            ):
                self.assertIn(metric, student["effort_metrics"])
                self.assertIn("mean", student["effort_metrics"][metric])
            summary = student["effort_summary"]
            losses = int(student["games"]) - int(student["wins"])
            self.assertTrue(summary["enabled"])
            self.assertEqual(summary["lost_records"], losses)
            if losses > 0:
                self.assertTrue(summary["available"])
                self.assertEqual(
                    student["effort_metrics"]["final_blind_score_ratio"]["count"],
                    losses,
                )
            for key in (
                "csell_events",
                "csell_runs",
                "csell_run_ratio",
                "csell_run_pct",
            ):
                self.assertIn(key, summary)

            opt_out_out = tmp / "eval_opt_out.json"
            proc2 = _run_eval(opt_out_out, ["--no-effort-metrics"])
            self.assertEqual(
                proc2.returncode,
                0,
                f"opt-out eval failed: stdout={proc2.stdout[-1200:]} "
                f"stderr={proc2.stderr[-1200:]}",
            )
            result2 = json.loads(opt_out_out.read_text(encoding="utf-8"))
            student2 = result2["results"]["student"]
            self.assertFalse(student2["effort_summary"]["enabled"])
            self.assertFalse(student2["effort_summary"]["available"])
            self.assertEqual(student2["effort_summary"]["lost_records"], 0)
            for metric in (
                "final_blind_score_ratio",
                "final_hand_effort_current",
                "final_hand_effort_retained",
                "joker_count_drop",
            ):
                self.assertEqual(student2["effort_metrics"][metric]["count"], 0)

            # Dedicated UNSEEN_ namespace validation is wired into eval path.
            bad_out = tmp / "eval_bad_unseen.json"
            proc3 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "eval_token_transformer.py"),
                    "--checkpoint",
                    str(ckpt),
                    "--obs-version",
                    "v9_all_deck",
                    "--policy-head-mode",
                    "pointer_v1",
                    "--games",
                    "2",
                    "--seed-prefix",
                    "UNSEEN_",
                    "--seed-start",
                    "0",
                    "--device",
                    "cpu",
                    "--out",
                    str(bad_out),
                ],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertNotEqual(proc3.returncode, 0)
            self.assertIn("overlaps", proc3.stderr + proc3.stdout)
            self.assertFalse(bad_out.exists())


if __name__ == "__main__":
    unittest.main()
