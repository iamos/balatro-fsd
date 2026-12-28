"""Unit tests for the CPU-only pre-training ExIt dataset health gate."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

from balatro_fsd.review.exit_dataset_audit import (
    ExitDatasetAuditThresholds,
    audit_exit_dataset,
    audit_exit_datasets,
    format_human_summary,
)

REPO = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_dataset(
    path: Path,
    *,
    n: int = 60,
    phases: list[str] | None = None,
    categories: list[str] | None = None,
    orig_at: list[int] | None = None,
    best_at: list[int] | None = None,
    accepted: list[int] | None = None,
    seed_ids: list[str] | None = None,
    valid_mask: Any | None = None,
    action_types: Any | None = None,
    candidate_count: Any | None = None,
    prior_logp: Any | None = None,
    aborted_frac: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    phases = phases or ["selecting_hand"] * n
    categories = categories or ["boss_blunder"] * (n // 2) + ["shop_decision"] * (n - n // 2)
    cycle_orig = [3, 4, 10, 12, 5]
    cycle_best = [3, 10, 4, 12, 5]
    orig_at = orig_at or [cycle_orig[i % 5] for i in range(n)]
    best_at = best_at or [cycle_best[i % 5] for i in range(n)]
    accepted = accepted or [1 if i % 5 == 0 else 0 for i in range(n)]
    seed_ids = seed_ids or [f"EXIT_TRAIN_{i}" for i in range(n)]
    if action_types is None:
        action_types = np.tile(np.asarray([3, 4], dtype=np.uint8), (n, 1))
    m_tensors = int(np.asarray(action_types).shape[1])
    if candidate_count is None:
        candidate_count = np.full((n,), m_tensors, dtype=np.int32)
    if valid_mask is None:
        valid_mask = np.ones((n, m_tensors), dtype=np.uint8)
    if prior_logp is None:
        prior_logp = np.tile(
            np.asarray([-0.4, -0.9], dtype=np.float32), (n, (m_tensors + 1) // 2)
        )[:, :m_tensors]
    if aborted_frac is None:
        aborted_frac = np.zeros((n, m_tensors), dtype=np.float32)
    m_tensors = max(
        m_tensors,
        int(np.asarray(valid_mask).shape[1]),
        int(np.asarray(prior_logp).shape[1]),
        int(np.asarray(aborted_frac).shape[1]),
    )
    se_base = np.asarray([0.01, 0.02], dtype=np.float32)
    candidate_se = np.tile(se_base, (n, (m_tensors + 1) // 2))[:, :m_tensors]
    payload: dict[str, Any] = {
        "schema": np.asarray("v38_exit_review_dataset_v1"),
        "n_records": np.asarray(n, dtype=np.int64),
        "seed_ids": np.asarray(seed_ids, dtype=str),
        "phases": np.asarray(phases, dtype=str),
        "categories": np.asarray(categories, dtype=str),
        "orig_action_type": np.asarray(orig_at, dtype=np.uint8),
        "best_action_type": np.asarray(best_at, dtype=np.uint8),
        "accepted": np.asarray(accepted, dtype=np.uint8),
        "is_accepted": np.asarray(accepted, dtype=np.uint8),
        "delta_pwin": np.full((n,), 0.05, dtype=np.float64),
        "z_score": np.full((n,), 2.0, dtype=np.float64),
        "orig_se_pwin": np.full((n,), 0.01, dtype=np.float64),
        "best_se_pwin": np.full((n,), 0.02, dtype=np.float64),
        "global_obs": np.zeros((n, 4), dtype=np.float32),
        "candidate_count": np.asarray(candidate_count, dtype=np.int32),
        "candidate_action_types": np.asarray(action_types, dtype=np.uint8),
        "candidate_valid_mask": np.asarray(valid_mask, dtype=np.uint8),
        "candidate_prior_logp": np.asarray(prior_logp, dtype=np.float32),
        "candidate_se_pwin": candidate_se,
        "candidate_aborted_frac": np.asarray(aborted_frac, dtype=np.float32),
    }
    if extra:
        payload.update(extra)
    np.savez_compressed(path, **payload)
    return path


def _write_guard_report(dataset_path: Path, guard_overrides: int = 0) -> Path:
    report_path = dataset_path.with_suffix(".review_report.json")
    report_path.write_text(
        json.dumps(
            {"dataset": {"pool_metrics": {"pool_guard_overrides": guard_overrides}}}
        ),
        encoding="utf-8",
    )
    return report_path


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestExitDatasetAudit(unittest.TestCase):
    def test_clean_dataset_passes_with_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_dataset(Path(td) / "clean.npz")
            _write_guard_report(path, 0)
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "PASS", report)
            self.assertEqual(report["failures"], [])
            self.assertEqual(report["summary"]["n_records"], 60)
            self.assertAlmostEqual(report["summary"]["acceptance_rate"], 12 / 60, places=5)
            self.assertIn("boss_blunder", report["checks"]["categories"])
            self.assertIn("candidate_prior_nats_mean", report["checks"]["entropy"])
            self.assertIn("candidate_se_pwin", report["checks"]["se"])
            self.assertEqual(report["checks"]["valid_mask"]["invalid_active_slots"], 0)
            self.assertEqual(
                report["checks"]["noncombat_sell_joker"]["best_sell_joker_count"], 0
            )
            transitions = report["checks"]["transitions"]
            self.assertEqual(len(transitions["matrix_counts"]), 17)
            self.assertTrue(transitions["top_transitions"])
            self.assertLess(report["elapsed_s"], 5.0)
            self.assertIn("status=PASS", format_human_summary(report))

    def test_padding_nan_ignored_but_active_nan_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 20
            prior = np.tile(np.asarray([-0.4, -0.9, np.nan], dtype=np.float32), (n, 1))
            cc = np.full((n,), 2, dtype=np.int32)
            valid = np.ones((n, 3), dtype=np.uint8)
            action_types = np.tile(np.asarray([3, 4, 3], dtype=np.uint8), (n, 1))
            path = _write_dataset(
                tmp / "pad.npz",
                n=n,
                candidate_count=cc,
                prior_logp=prior,
                action_types=action_types,
                valid_mask=valid,
            )
            _write_guard_report(path, 0)
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "PASS", report)
            prior_bad = prior.copy()
            prior_bad[0, 0] = np.nan
            bad_path = _write_dataset(
                tmp / "bad_nan.npz",
                n=n,
                candidate_count=cc,
                prior_logp=prior_bad,
                action_types=action_types,
                valid_mask=valid,
            )
            bad = audit_exit_dataset(bad_path)
            self.assertEqual(bad["status"], "FAIL")
            codes = [f["code"] for f in bad["failures"]]
            self.assertIn("nonfinite_values", codes)
            details = next(
                f for f in bad["failures"] if f["code"] == "nonfinite_values"
            )
            self.assertEqual(
                details["details"]["nonfinite_by_array"]["candidate_prior_logp"], 1
            )
            # Core observation NaN must also fail fast.
            core_bad = _write_dataset(
                tmp / "bad_core.npz",
                n=n,
                extra={"global_obs": np.full((n, 4), np.nan, dtype=np.float32)},
            )
            core_report = audit_exit_dataset(core_bad)
            self.assertEqual(core_report["status"], "FAIL")
            self.assertTrue(
                any(f["code"] == "nonfinite_values" for f in core_report["failures"])
            )

    def test_use_consumable_invalid_mask_rate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            n = 30
            m = 2
            at = np.tile(np.asarray([15, 4], dtype=np.uint8), (n, 1))
            vm = np.ones((n, m), dtype=np.uint8)
            # 45/60 UseConsumable candidates invalid (75%).
            vm[:23, 0] = 0  # 23 rows + row? use 23 => 76.7% of 30
            path = _write_dataset(
                Path(td) / "bad_mask.npz",
                n=n,
                action_types=at,
                valid_mask=vm,
            )
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "FAIL")
            codes = [f["code"] for f in report["failures"]]
            self.assertIn("valid_mask_invalid_rate_action", codes)
            per_action = report["checks"]["valid_mask"]["per_action"]["15"]
            self.assertEqual(per_action["name"], "use_consumable")
            self.assertGreater(per_action["invalid_rate"], 0.15)
            self.assertEqual(report["checks"]["valid_mask"]["per_action"]["4"]["invalid"], 0)

    def test_noncombat_sell_joker_warning_and_surge_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # 6/300 noncombat SellJoker = 2% -> warning (below 5% fail share, count < 50).
            n = 300
            phases = ["shop"] * n
            best = [13] * 6 + [10] * (n - 6)
            orig = [10] * n
            warn_path = _write_dataset(
                tmp / "sell_warn.npz",
                n=n,
                phases=phases,
                best_at=best,
                orig_at=orig,
                categories=["shop_decision"] * n,
            )
            warn = audit_exit_dataset(warn_path)
            self.assertEqual(warn["status"], "WARN", warn)
            self.assertTrue(
                any(w["code"] == "noncombat_sell_joker_warning" for w in warn["warnings"])
            )
            self.assertFalse(
                any(f["code"] == "noncombat_sell_joker_surge" for f in warn["failures"])
            )
            # 6/100 noncombat SellJoker = 6% -> R2 diagnostic warning only (no fail gate).
            n2 = 100
            fail_path = _write_dataset(
                tmp / "sell_fail.npz",
                n=n2,
                phases=["pack_opening"] * n2,
                best_at=[13] * 6 + [12] * (n2 - 6),
                orig_at=[11] * n2,
                categories=["pack_opening"] * n2,
            )
            fail = audit_exit_dataset(fail_path)
            self.assertEqual(fail["status"], "WARN", fail)
            self.assertFalse(
                any(f["code"] == "noncombat_sell_joker_surge" for f in fail["failures"])
            )
            self.assertTrue(
                any(
                    w["code"] == "noncombat_sell_joker_surge_warning"
                    for w in fail["warnings"]
                )
            )
            # Combat SellJoker is normal and must not trigger non-combat check.
            combat_path = _write_dataset(
                tmp / "combat_sell.npz",
                n=100,
                phases=["selecting_hand"] * 100,
                best_at=[13] * 100,
                orig_at=[13] * 100,
                categories=["combat_panic_sell"] * 100,
            )
            combat = audit_exit_dataset(combat_path)
            self.assertEqual(
                combat["checks"]["noncombat_sell_joker"]["best_sell_joker_count"], 0
            )

    def test_all_rows_vs_is_accepted_metric_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            n = 500
            phases = ["shop"] * n
            orig = [10] * n
            best = [10] * n
            accepted = [0] * n
            # 12 accepted rows, all induced SellJoker; all rows share is only 2.4%.
            for i in range(12):
                accepted[i] = 1
                best[i] = 13
            path = _write_dataset(
                Path(td) / "split.npz",
                n=n,
                phases=phases,
                orig_at=orig,
                best_at=best,
                accepted=accepted,
                categories=["shop_decision"] * n,
            )
            _write_guard_report(path, 0)
            report = audit_exit_dataset(
                path,
                thresholds=ExitDatasetAuditThresholds(balanced_scale_min_seeds=1000),
            )
            self.assertEqual(report["status"], "WARN", report)
            self.assertEqual(report["failures"], [])
            nc = report["checks"]["noncombat_sell_joker"]
            self.assertEqual(nc["scope_default"], "all_rows")
            self.assertEqual(nc["all_rows"]["orig_non_sell_to_best_sell"], 12)
            self.assertEqual(nc["all_rows"]["noncombat_rows"], 500)
            self.assertEqual(nc["accepted_rows"]["orig_non_sell_to_best_sell"], 12)
            self.assertEqual(nc["accepted_rows"]["noncombat_rows"], 12)
            self.assertEqual(nc["accepted_rows"]["orig_non_sell_to_best_sell_share"], 1.0)
            scopes = report["checks"]["row_scopes"]
            self.assertEqual(scopes["all_rows"]["n_rows"], 500)
            self.assertEqual(scopes["accepted_rows"]["n_rows"], 12)
            self.assertEqual(scopes["accepted_rows"]["category_counts"]["shop_decision"], 12)
            warnings = [
                w
                for w in report["warnings"]
                if w["code"] == "noncombat_sell_joker_surge_warning"
            ]
            self.assertTrue(warnings)
            self.assertTrue(
                any(w["details"].get("scope") == "accepted_rows" for w in warnings)
            )
            # Human summary renders both scopes explicitly.
            text = format_human_summary(report)
            self.assertIn("noncombat_sell_joker[all_rows]", text)
            self.assertIn("noncombat_sell_joker[accepted_rows]", text)
            self.assertIn("row_scopes", report["summary"])

    def test_aborted_frac_and_guard_overrides_and_seed_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            aborted = np.zeros((20, 2), dtype=np.float32)
            aborted[0, 0] = 0.5
            ab_path = _write_dataset(
                tmp / "aborted.npz", n=20, aborted_frac=aborted
            )
            ab_report = audit_exit_dataset(ab_path)
            self.assertEqual(ab_report["status"], "FAIL")
            self.assertTrue(
                any(f["code"] == "aborted_frac_exceeded" for f in ab_report["failures"])
            )

            clean = _write_dataset(tmp / "clean_guard.npz", n=20)
            report = {
                "dataset": {
                    "pool_metrics": {
                        "pool_guard_overrides": 2,
                        "pool_total_capacity": 1024,
                    }
                }
            }
            (tmp / "clean_guard.review_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            guard = audit_exit_dataset(clean)
            self.assertEqual(guard["status"], "FAIL")
            self.assertTrue(
                any(f["code"] == "guard_overrides_exceeded" for f in guard["failures"])
            )
            self.assertTrue(guard["checks"]["guard_overrides"]["available"])
            # Zero guard overrides passes without an unavailable warning.
            clean2 = _write_dataset(tmp / "clean_guard2.npz", n=20)
            (tmp / "clean_guard2.review_report.json").write_text(
                json.dumps({"dataset": {"pool_metrics": {"pool_guard_overrides": 0}}}),
                encoding="utf-8",
            )
            guard_ok = audit_exit_dataset(clean2)
            self.assertEqual(guard_ok["status"], "PASS", guard_ok)
            self.assertEqual(guard_ok["checks"]["guard_overrides"]["value"], 0)

            bad_seed = _write_dataset(
                tmp / "bad_seed.npz",
                n=10,
                seed_ids=["GOLD_BENCH_0"] + [f"EXIT_TRAIN_{i}" for i in range(1, 10)],
            )
            seed_report = audit_exit_dataset(bad_seed)
            self.assertEqual(seed_report["status"], "FAIL")
            self.assertTrue(
                any(
                    f["code"] == "seed_namespace_violation"
                    for f in seed_report["failures"]
                )
            )

    def test_action_collapse_warning_and_cli_exit_codes(self) -> None:
        script = _load_script("audit_exit_dataset")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 100
            collapse = _write_dataset(
                tmp / "collapse.npz",
                n=n,
                orig_at=[3] * n,
                best_at=[3] * n,
                categories=["combat_critical"] * n,
                extra={"candidate_valid_mask": np.ones((n, 2), dtype=np.uint8)},
            )
            (tmp / "collapse.review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            report = audit_exit_dataset(collapse)
            self.assertEqual(report["status"], "WARN")
            self.assertTrue(
                any(w["code"] == "action_collapse_warning" for w in report["warnings"])
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_warn = script.main([str(collapse), "--json-only"])
            self.assertEqual(rc_warn, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "WARN")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_strict = script.main([str(collapse), "--fail-on-warn", "--json-only"])
            self.assertEqual(rc_strict, 1)

            clean = _write_dataset(
                tmp / "clean_cli.npz",
                n=20,
                extra={
                    "global_obs": np.zeros((20, 4), dtype=np.float32),
                },
            )
            (tmp / "clean_cli.review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 0}}),
                encoding="utf-8",
            )
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc_ok = script.main([str(clean), "--json-only"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(json.loads(buf3.getvalue())["status"], "PASS")

    def test_multi_dataset_batch_and_pipeline_opt_in_hook(self) -> None:
        script = _load_script("audit_exit_dataset")
        pipeline = _load_script("run_v38_pipeline")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            clean = _write_dataset(tmp / "clean_multi.npz", n=20)
            _write_guard_report(clean, 0)
            bad = _write_dataset(
                tmp / "bad_multi.npz",
                n=20,
                phases=["shop"] * 20,
                best_at=[13] * 20,
                orig_at=[10] * 20,
                categories=["shop_decision"] * 20,
            )
            batch = audit_exit_datasets([clean, bad])
            self.assertEqual(batch["schema"], "v38_exit_dataset_audit_batch_v1")
            self.assertEqual(batch["status"], "WARN")
            self.assertEqual(batch["n_datasets"], 2)
            self.assertFalse(
                any(
                    f["code"] == "noncombat_sell_joker_surge"
                    for f in batch["failures"]
                )
            )
            self.assertTrue(
                any(
                    w["code"] == "noncombat_sell_joker_surge_warning"
                    for w in batch["warnings"]
                )
            )
            # A genuinely invalid dataset still fails the batch gate.
            invalid_mask = _write_dataset(
                tmp / "bad_mask_multi.npz",
                n=20,
                action_types=np.tile(np.asarray([15, 4], dtype=np.uint8), (20, 1)),
                valid_mask=np.tile(np.asarray([0, 1], dtype=np.uint8), (20, 1)),
            )
            bad_batch = audit_exit_datasets([clean, invalid_mask])
            self.assertEqual(bad_batch["status"], "FAIL")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = script.main([str(clean), str(invalid_mask), "--json-only"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "FAIL")

        default_plan = pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v38f",
            preset="v38c-cpu",
        )
        self.assertEqual(
            [s["name"] for s in default_plan["stages"]],
            ["grvc", "reanalyze", "audit_exit_dataset", "train"],
        )
        self.assertIn("exit_audit_report", default_plan["paths"])
        gated_plan = pipeline.build_pipeline_plan(
            checkpoint="artifacts/ckpt.pt",
            run_name="v38f",
            preset="v38c-cpu",
            audit_exit_dataset=True,
        )
        self.assertEqual(
            [s["name"] for s in gated_plan["stages"]],
            ["grvc", "reanalyze", "audit_exit_dataset", "train"],
        )
        audit_stage = gated_plan["stages"][2]
        audit_cmd = audit_stage["commands"][0]["command"]
        self.assertEqual(audit_cmd[1], "scripts/audit_exit_dataset.py")
        self.assertIn("--out", audit_cmd)
        self.assertIn(
            "artifacts/v38f/v38f_exit_audit.json",
            gated_plan["paths"]["exit_audit_report"],
        )

    def _write_gap_dataset(
        self, path: Path, *, saturated_gain: bool = False, saturated_override: bool = False
    ) -> Path:
        n = 30
        accepted = [1] * 20 + [0] * 10
        categories = (
            ["combat_critical"] * 10
            + ["shop_decision"] * 10
            + ["boss_blunder"] * 10
        )
        action_types = np.tile(np.asarray([3, 4], dtype=np.uint8), (n, 1))
        if saturated_override:
            prior = np.tile(np.asarray([-0.9, -0.1], dtype=np.float32), (n, 1))
        else:
            prior = np.tile(np.asarray([-0.1, -0.9], dtype=np.float32), (n, 1))
        mean_pwin = np.zeros((n, 2), dtype=np.float32)
        orig_p = np.zeros((n,), dtype=np.float64)
        best_p = np.zeros((n,), dtype=np.float64)
        clear = np.zeros((n, 2), dtype=np.float32)
        ratio = np.zeros((n, 2), dtype=np.float32)
        # 20 accepted rows: 10 combat + 10 shop.
        if saturated_gain:
            mean_pwin[:20, 0] = 0.20
            mean_pwin[:20, 1] = 0.2005
            orig_p[:20] = 0.20
            best_p[:20] = 0.2005
        else:
            mean_pwin[:20, 0] = 0.20
            mean_pwin[:20, 1] = 0.25
            orig_p[:20] = 0.20
            best_p[:20] = 0.25
        clear[:10, 0] = 0.20
        clear[:10, 1] = 0.40
        ratio[:20, 0] = 0.10
        ratio[:20, 1] = 0.20
        # 10 rejected combat p_win=0 tie rows (Type B).
        mean_pwin[20:, 0] = 0.0
        mean_pwin[20:, 1] = 0.0
        clear[10:20, :] = 0.0
        ratio[20:, 0] = 0.20
        ratio[20:, 1] = 0.50
        extra = {
            "categories": np.asarray(categories, dtype=str),
            "accepted": np.asarray(accepted, dtype=np.uint8),
            "is_accepted": np.asarray(accepted, dtype=np.uint8),
            "orig_mean_pwin": orig_p,
            "best_mean_pwin": best_p,
            "candidate_mean_pwin": mean_pwin,
            "candidate_clear_rate": clear,
            "candidate_final_score_ratio": ratio,
            "best_action_type": np.full((n,), 4, dtype=np.uint8),
            "orig_action_type": np.full((n,), 3, dtype=np.uint8),
        }
        path = _write_dataset(
            path,
            n=n,
            accepted=accepted,
            action_types=action_types,
            prior_logp=prior,
            categories=categories,
            extra=extra,
        )
        _write_guard_report(path, 0)
        return path

    def test_teacher_student_gap_metrics_and_teacher_gap_low_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            thr = ExitDatasetAuditThresholds(
                max_best_action_share_warn=1.01,
                max_top_transition_share_warn=1.01,
                max_category_transition_share_warn=1.01,
            )
            normal_path = self._write_gap_dataset(tmp / "gap_normal.npz")
            normal = audit_exit_dataset(normal_path, thresholds=thr)
            self.assertEqual(normal["status"], "PASS", normal)
            gap = normal["checks"]["teacher_student_gap"]
            self.assertTrue(gap["available"])
            self.assertEqual(gap["accepted_samples"], 20)
            self.assertAlmostEqual(gap["mean_pwin_gain"], 0.05, places=6)
            self.assertAlmostEqual(gap["median_pwin_gain"], 0.05, places=6)
            self.assertEqual(gap["override_samples"], 20)
            self.assertAlmostEqual(gap["non_top1_override_rate"], 1.0, places=6)
            # R2 teacher gap: clear-rate lift covers all phases/actions, not combat only.
            self.assertEqual(gap["accepted_clear_rate_samples"], 20)
            self.assertEqual(gap["combat_accepted_samples"], 20)
            self.assertAlmostEqual(gap["clear_rate_lift"], 0.1, places=6)
            self.assertEqual(gap["tie_score_ratio_samples"], 10)
            self.assertAlmostEqual(gap["tie_score_ratio_lift"], 0.3, places=6)
            self.assertNotIn(
                "TEACHER_GAP_LOW",
                [w["code"] for w in normal["warnings"]],
            )
            text = format_human_summary(normal)
            self.assertIn("teacher_student_gap", text)
            self.assertIn("mean_pwin_gain=0.05", text)

            low_gain_path = self._write_gap_dataset(
                tmp / "gap_low_gain.npz", saturated_gain=True
            )
            low_gain = audit_exit_dataset(low_gain_path, thresholds=thr)
            self.assertEqual(low_gain["status"], "WARN", low_gain)
            low_gap = low_gain["checks"]["teacher_student_gap"]
            self.assertAlmostEqual(low_gap["mean_pwin_gain"], 0.0005, places=6)
            self.assertTrue(
                any(w["code"] == "TEACHER_GAP_LOW" for w in low_gain["warnings"])
            )

            low_override_path = self._write_gap_dataset(
                tmp / "gap_low_override.npz", saturated_override=True
            )
            low_override = audit_exit_dataset(low_override_path, thresholds=thr)
            self.assertEqual(low_override["status"], "WARN", low_override)
            low_ov = low_override["checks"]["teacher_student_gap"]
            self.assertAlmostEqual(low_ov["non_top1_override_rate"], 0.0, places=6)
            self.assertTrue(
                any(w["code"] == "TEACHER_GAP_LOW" for w in low_override["warnings"])
            )
            # CLI threshold override can silence the saturation warning.
            script = _load_script("audit_exit_dataset")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = script.main(
                    [
                        str(low_gain_path),
                        "--min-mean-pwin-gain-warn",
                        "0.0",
                        "--min-non-top1-override-rate-warn",
                        "0.0",
                        "--max-best-action-share-warn",
                        "1.01",
                        "--max-top-transition-share-warn",
                        "1.01",
                        "--max-category-transition-share-warn",
                        "1.01",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertNotIn(
                "TEACHER_GAP_LOW",
                [w["code"] for w in payload["warnings"]],
            )

    def test_noncombat_ante_stratification_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 12
            categories = (
                ["shop_decision"] * 4
                + ["pack_opening"] * 4
                + ["blind_select"] * 4
            )
            early_obs = np.zeros((n, 7), dtype=np.float32)
            early_obs[:, 6] = 1.0 / 8.0  # Ante 1 for all rows
            early_path = _write_dataset(
                tmp / "ante_early.npz",
                n=n,
                categories=categories,
                extra={"global_obs": early_obs},
            )
            _write_guard_report(early_path, 0)
            early = audit_exit_dataset(early_path)
            self.assertEqual(early["status"], "WARN", early)
            codes = [w["code"] for w in early["warnings"]]
            self.assertIn("NONCOMBAT_EARLY_ANTE_ONLY", codes)
            na = early["checks"]["noncombat_ante"]
            self.assertTrue(na["available"])
            self.assertEqual(na["source"], "global_obs[6]")
            shop = na["categories"]["shop_decision"]
            self.assertEqual(shop["count"], 4)
            self.assertEqual(shop["ante_1_2"], 4)
            self.assertEqual(shop["ante_3_5plus"], 0)
            self.assertEqual(shop["share_ante_3_5plus"], 0.0)
            self.assertIn("noncombat_ante:", format_human_summary(early))

            mixed_obs = early_obs.copy()
            mixed_obs[:4, 6] = 3.0 / 8.0  # shop_decision rows at Ante 3
            mixed_path = _write_dataset(
                tmp / "ante_mixed.npz",
                n=n,
                categories=categories,
                extra={"global_obs": mixed_obs},
            )
            _write_guard_report(mixed_path, 0)
            mixed = audit_exit_dataset(mixed_path)
            mixed_codes = [w["code"] for w in mixed["warnings"]]
            self.assertNotIn("NONCOMBAT_EARLY_ANTE_ONLY", mixed_codes)
            mixed_shop = mixed["checks"]["noncombat_ante"]["categories"]["shop_decision"]
            self.assertEqual(mixed_shop["ante_1_2"], 0)
            self.assertEqual(mixed_shop["ante_3_5plus"], 4)
            self.assertEqual(mixed_shop["share_ante_3_5plus"], 1.0)
            self.assertEqual(mixed_shop["buckets"]["ante_3"], 4)
            pack = mixed["checks"]["noncombat_ante"]["categories"]["pack_opening"]
            self.assertEqual(pack["ante_1_2"], 4)
            self.assertEqual(pack["share_ante_3_5plus"], 0.0)

    def test_jsonl_fallback_and_optional_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records = [
                {
                    "seed_id": f"EXIT_TRAIN_{i}",
                    "phase": "selecting_hand",
                    "category": "combat_critical",
                    "orig_action": {"action_type": 3},
                    "best_action": {"action_type": 3},
                    "is_accepted": bool(i % 4 == 0),
                    "candidates": [
                        {
                            "action": {"action_type": 3},
                            "valid": True,
                            "policy_logp": -0.5,
                            "se_pwin": 0.01,
                            "aborted_frac": 0.0,
                        },
                        {
                            "action": {"action_type": 4},
                            "valid": True,
                            "policy_logp": -0.8,
                            "se_pwin": 0.02,
                            "aborted_frac": 0.0,
                        },
                    ],
                }
                for i in range(25)
            ]
            path = tmp / "dataset.jsonl"
            path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
            )
            report = audit_exit_dataset(path)
            self.assertIn(report["status"], ("PASS", "WARN"))
            self.assertEqual(report["summary"]["n_records"], 25)
            self.assertNotIn(
                "valid_mask_invalid_rate_action",
                [f["code"] for f in report["failures"]],
            )
            # Threshold override tightens runtime/records gate.
            tiny = audit_exit_dataset(
                path,
                thresholds=ExitDatasetAuditThresholds(min_records=100),
            )
            self.assertEqual(tiny["status"], "FAIL")
            self.assertTrue(
                any(f["code"] == "insufficient_records" for f in tiny["failures"])
            )


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestV39aBalancedTruncationGate(unittest.TestCase):
    def _write_report(
        self,
        dataset_path: Path,
        *,
        num_seeds: int,
        lost_seeds_total: int,
        seeds_with_selected: int,
    ) -> Path:
        report_path = dataset_path.with_suffix(".review_report.json")
        covered_pct = (
            100.0 * float(seeds_with_selected) / float(lost_seeds_total)
            if lost_seeds_total
            else 100.0
        )
        report_path.write_text(
            json.dumps(
                {
                    "pool_metrics": {"pool_guard_overrides": 0},
                    "config": {
                        "balanced_extraction": True,
                        "num_seeds": int(num_seeds),
                    },
                    "balanced_extraction": {
                        "lost_seeds_total": int(lost_seeds_total),
                        "seeds_with_selected": int(seeds_with_selected),
                        "covered_seed_pct": covered_pct,
                        "selected_rows": int(seeds_with_selected),
                    },
                }
            ),
            encoding="utf-8",
        )
        return report_path

    def test_large_balanced_low_coverage_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_dataset(Path(td) / "low_cov.npz", n=1000)
            self._write_report(
                path,
                num_seeds=2000,
                lost_seeds_total=1200,
                seeds_with_selected=96,  # 8% coverage
            )
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "FAIL", report)
            codes = [f["code"] for f in report["failures"]]
            self.assertIn(
                "balanced_extraction_truncated_lost_seed_coverage", codes
            )
            self.assertNotIn("balanced_extraction_truncated_total_rows", codes)
            trunc = report["checks"]["balanced_extraction_truncation"]
            self.assertTrue(trunc["enforced"])
            self.assertFalse(trunc["passed"])
            self.assertAlmostEqual(trunc["lost_seed_coverage"], 0.08, places=6)

    def test_large_balanced_low_total_rows_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = _write_dataset(Path(td) / "low_rows.npz", n=32)
            self._write_report(
                path,
                num_seeds=2000,
                lost_seeds_total=1200,
                seeds_with_selected=1000,  # high coverage, but only 32 rows
            )
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "FAIL", report)
            codes = [f["code"] for f in report["failures"]]
            self.assertIn("balanced_extraction_truncated_total_rows", codes)
            self.assertNotIn(
                "balanced_extraction_truncated_lost_seed_coverage", codes
            )
            trunc = report["checks"]["balanced_extraction_truncation"]
            self.assertTrue(trunc["enforced"])
            self.assertEqual(trunc["total_rows"], 32)
            self.assertGreaterEqual(trunc["lost_seed_coverage"], 0.80)

    def test_small_smoke_review_compatible_and_options_configurable(self) -> None:
        script = _load_script("audit_exit_dataset")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            path = _write_dataset(tmp / "smoke.npz", n=32)
            self._write_report(
                path,
                num_seeds=100,
                lost_seeds_total=80,
                seeds_with_selected=16,  # 20% coverage, but small-scale smoke
            )
            # Default production thresholds do not reject 100-seed smoke scale.
            report = audit_exit_dataset(path)
            self.assertEqual(report["status"], "PASS", report)
            trunc = report["checks"]["balanced_extraction_truncation"]
            self.assertFalse(trunc["large_scale"])
            self.assertFalse(trunc["enforced"])

            # Explicit stricter scale option catches the same truncated review.
            strict = audit_exit_dataset(
                path,
                thresholds=ExitDatasetAuditThresholds(balanced_scale_min_seeds=50),
            )
            self.assertEqual(strict["status"], "FAIL", strict)
            strict_codes = [f["code"] for f in strict["failures"]]
            self.assertIn(
                "balanced_extraction_truncated_lost_seed_coverage", strict_codes
            )
            self.assertIn(
                "balanced_extraction_truncated_total_rows", strict_codes
            )

            # Explicit smaller thresholds remain compatible for small smoke/unit flows.
            relaxed = audit_exit_dataset(
                path,
                thresholds=ExitDatasetAuditThresholds(
                    balanced_scale_min_seeds=50,
                    min_lost_seed_coverage=0.20,
                    min_balanced_total_rows=32,
                ),
            )
            self.assertEqual(relaxed["status"], "PASS", relaxed)
            self.assertTrue(
                relaxed["checks"]["balanced_extraction_truncation"]["enforced"]
            )

            # CLI exposes the same explicit options.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_strict = script.main(
                    [
                        str(path),
                        "--balanced-scale-min-seeds",
                        "50",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc_strict, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "FAIL")

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_relaxed = script.main(
                    [
                        str(path),
                        "--balanced-scale-min-seeds",
                        "50",
                        "--min-lost-seed-coverage",
                        "0.20",
                        "--min-balanced-total-rows",
                        "32",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc_relaxed, 0)
            self.assertEqual(json.loads(buf2.getvalue())["status"], "PASS")


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestV39aGuardOverrideRateAndShopSkipAnte(unittest.TestCase):
    def test_guard_override_rate_boundary_pass_fail_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Rate exactly 0.05 passes with a nonzero raw count reported.
            pass_path = _write_dataset(
                tmp / "rate_pass.npz",
                extra={
                    "pool_guard_overrides": np.asarray(5.0, dtype=np.float64),
                    "pool_rollout_worlds": np.asarray(100.0, dtype=np.float64),
                },
            )
            passed = audit_exit_dataset(pass_path)
            self.assertEqual(passed["status"], "PASS", passed)
            guard = passed["checks"]["guard_overrides"]
            self.assertEqual(guard["value"], 5)
            self.assertEqual(guard["rollout_worlds"], 100.0)
            self.assertEqual(guard["denominator"], 100.0)
            self.assertEqual(guard["rate"], 0.05)
            self.assertEqual(guard["threshold"], 0.05)
            self.assertEqual(guard["max_guard_override_rate"], 0.05)
            self.assertEqual(guard["criterion"], "rate")
            self.assertTrue(guard["passed"])
            self.assertEqual(guard["source"], "npz:pool_guard_overrides")
            self.assertEqual(
                guard["rollout_worlds_source"], "npz:pool_rollout_worlds"
            )
            self.assertIn("guard_overrides=5", format_human_summary(passed))

            # Rate > 0.05 fails even when a legacy raw-count threshold would pass.
            fail_path = _write_dataset(
                tmp / "rate_fail.npz",
                extra={
                    "pool_guard_overrides": np.asarray(6.0, dtype=np.float64),
                    "pool_rollout_worlds": np.asarray(100.0, dtype=np.float64),
                },
            )
            failed = audit_exit_dataset(
                fail_path,
                thresholds=ExitDatasetAuditThresholds(max_guard_overrides=1000),
            )
            self.assertEqual(failed["status"], "FAIL", failed)
            failures = [
                f
                for f in failed["failures"]
                if f["code"] == "guard_overrides_exceeded"
            ]
            self.assertEqual(len(failures), 1)
            details = failures[0]["details"]
            self.assertEqual(details["guard_overrides"], 6)
            self.assertEqual(details["rollout_worlds"], 100.0)
            self.assertAlmostEqual(details["rate"], 0.06, places=8)
            self.assertEqual(details["max_guard_override_rate"], 0.05)
            self.assertEqual(details["criterion"], "rate")
            guard_fail = failed["checks"]["guard_overrides"]
            self.assertEqual(guard_fail["criterion"], "rate")
            self.assertFalse(guard_fail["passed"])
            self.assertAlmostEqual(guard_fail["rate"], 0.06, places=8)

            # CLI exposes --max-guard-override-rate (default 0.05).
            script = _load_script("audit_exit_dataset")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_default = script.main([str(fail_path), "--json-only"])
            self.assertEqual(rc_default, 1)
            self.assertEqual(json.loads(buf.getvalue())["status"], "FAIL")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc_relaxed = script.main(
                    [
                        str(fail_path),
                        "--max-guard-override-rate",
                        "0.10",
                        "--json-only",
                    ]
                )
            self.assertEqual(rc_relaxed, 0)
            self.assertEqual(json.loads(buf2.getvalue())["status"], "PASS")

    def test_legacy_missing_or_zero_denominator_falls_back_compatibly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            clean = _write_dataset(
                tmp / "legacy_clean.npz",
                extra={"pool_guard_overrides": np.asarray(0.0, dtype=np.float64)},
            )
            clean_report = audit_exit_dataset(clean)
            self.assertEqual(clean_report["status"], "PASS", clean_report)
            guard = clean_report["checks"]["guard_overrides"]
            self.assertEqual(guard["value"], 0)
            self.assertEqual(guard["criterion"], "legacy_count")
            self.assertIsNone(guard["rate"])
            self.assertIsNone(guard["rollout_worlds"])
            self.assertFalse(guard["denominator_available"])
            self.assertTrue(guard["passed"])

            # Zero denominator also falls back without divide-by-zero.
            zero_den = _write_dataset(
                tmp / "legacy_zero_den.npz",
                extra={
                    "pool_guard_overrides": np.asarray(0.0, dtype=np.float64),
                    "pool_rollout_worlds": np.asarray(0.0, dtype=np.float64),
                },
            )
            zreport = audit_exit_dataset(zero_den)
            self.assertEqual(zreport["status"], "PASS", zreport)
            self.assertEqual(
                zreport["checks"]["guard_overrides"]["criterion"], "legacy_count"
            )
            self.assertIsNone(zreport["checks"]["guard_overrides"]["rate"])

            # Legacy report-only nonzero count fails the raw-count fallback.
            bad = _write_dataset(tmp / "legacy_bad.npz")
            (tmp / "legacy_bad.review_report.json").write_text(
                json.dumps({"pool_metrics": {"pool_guard_overrides": 2}}),
                encoding="utf-8",
            )
            breport = audit_exit_dataset(bad)
            self.assertEqual(breport["status"], "FAIL", breport)
            failures = [
                f
                for f in breport["failures"]
                if f["code"] == "guard_overrides_exceeded"
            ]
            self.assertTrue(failures)
            self.assertEqual(failures[0]["details"]["criterion"], "legacy_count")
            self.assertEqual(
                breport["checks"]["guard_overrides"]["criterion"], "legacy_count"
            )

    def test_report_denominator_fallback_and_jsonl_rate_consistency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # NPZ has no scalar metadata; the review report supplies both values.
            npz_path = _write_dataset(tmp / "report_only.npz")
            npz_path.with_suffix(".review_report.json").write_text(
                json.dumps(
                    {
                        "pool_metrics": {
                            "pool_guard_overrides": 6,
                            "pool_rollout_worlds": 100,
                        }
                    }
                ),
                encoding="utf-8",
            )
            report = audit_exit_dataset(npz_path)
            self.assertEqual(report["status"], "FAIL", report)
            guard = report["checks"]["guard_overrides"]
            self.assertEqual(
                guard["source"],
                "report_only.review_report.json:pool_metrics.pool_guard_overrides",
            )
            self.assertEqual(
                guard["rollout_worlds_source"],
                "report_only.review_report.json:pool_metrics.pool_rollout_worlds",
            )
            self.assertEqual(guard["rollout_worlds"], 100.0)
            self.assertEqual(guard["criterion"], "rate")
            self.assertAlmostEqual(guard["rate"], 0.06, places=8)

            # JSONL audit path uses the same rate criterion/report fallback.
            records = [
                {
                    "seed_id": f"EXIT_TRAIN_{i}",
                    "phase": "shop",
                    "category": "shop_skip",
                    "orig_action": {"action_type": 10},
                    "best_action": {"action_type": 10},
                    "is_accepted": bool(i % 4 == 0),
                    "candidates": [
                        {
                            "action": {"action_type": 10},
                            "valid": True,
                            "policy_logp": -0.5,
                            "se_pwin": 0.01,
                            "aborted_frac": 0.0,
                        },
                        {
                            "action": {"action_type": 5},
                            "valid": True,
                            "policy_logp": -0.8,
                            "se_pwin": 0.02,
                            "aborted_frac": 0.0,
                        },
                    ],
                }
                for i in range(25)
            ]
            jsonl_path = tmp / "dataset.jsonl"
            jsonl_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )
            jsonl_path.with_suffix(".review_report.json").write_text(
                json.dumps(
                    {
                        "pool_metrics": {
                            "pool_guard_overrides": 5,
                            "pool_rollout_worlds": 100,
                        }
                    }
                ),
                encoding="utf-8",
            )
            jreport = audit_exit_dataset(jsonl_path)
            jguard = jreport["checks"]["guard_overrides"]
            self.assertEqual(jguard["value"], 5)
            self.assertEqual(jguard["rollout_worlds"], 100.0)
            self.assertEqual(jguard["rate"], 0.05)
            self.assertEqual(jguard["criterion"], "rate")
            self.assertTrue(jguard["passed"])
            self.assertNotIn(
                "guard_overrides_exceeded",
                [f["code"] for f in jreport["failures"]],
            )

    def test_shop_skip_noncombat_ante_populates_buckets_and_early_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            n = 12
            phases = ["shop"] * n
            categories = ["shop_skip"] * n
            obs = np.zeros((n, 7), dtype=np.float32)
            obs[:, 6] = 3.0 / 8.0  # all Ante 3
            mixed_path = _write_dataset(
                tmp / "shop_skip_mixed.npz",
                n=n,
                phases=phases,
                categories=categories,
                extra={"global_obs": obs},
            )
            mixed = audit_exit_dataset(mixed_path)
            self.assertNotIn(
                "NONCOMBAT_EARLY_ANTE_ONLY",
                [w["code"] for w in mixed["warnings"]],
            )
            na = mixed["checks"]["noncombat_ante"]
            self.assertTrue(na["available"])
            self.assertIn("shop_skip", na["categories"])
            shop_skip = na["categories"]["shop_skip"]
            self.assertEqual(shop_skip["count"], 12)
            self.assertEqual(shop_skip["ante_known"], 12)
            self.assertEqual(shop_skip["buckets"]["ante_3"], 12)
            self.assertEqual(shop_skip["ante_3_5plus"], 12)
            self.assertEqual(shop_skip["ante_3_plus_share"], 1.0)
            self.assertIn("shop_skip:ante3+=", format_human_summary(mixed))

            early_obs = np.zeros((n, 7), dtype=np.float32)
            early_obs[:, 6] = 1.0 / 8.0  # all Ante 1
            early_path = _write_dataset(
                tmp / "shop_skip_early.npz",
                n=n,
                phases=phases,
                categories=categories,
                extra={"global_obs": early_obs},
            )
            early = audit_exit_dataset(early_path)
            self.assertEqual(early["status"], "WARN", early)
            early_warnings = [
                w
                for w in early["warnings"]
                if w["code"] == "NONCOMBAT_EARLY_ANTE_ONLY"
            ]
            self.assertTrue(early_warnings)
            self.assertEqual(early_warnings[0]["details"]["category"], "shop_skip")
            early_shop = early["checks"]["noncombat_ante"]["categories"]["shop_skip"]
            self.assertEqual(early_shop["count"], 12)
            self.assertEqual(early_shop["ante_1_2"], 12)
            self.assertEqual(early_shop["ante_3_5plus"], 0)
            self.assertEqual(early_shop["ante_3_plus_share"], 0.0)


class TestPipelineMustPassGate(unittest.TestCase):
    def test_must_pass_gate_requires_pass_report_and_planned_interpreter(self) -> None:
        pipeline = _load_script("run_v38_pipeline")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            grvc_report = tmp / "grvc.json"
            grvc_report.write_text(
                json.dumps(
                    {
                        "val": {"after": {"valECE": 0.05}},
                        "train": {"after": {"valECE": 0.06}},
                        "policy_logits_max_abs_diff": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            audit_report = tmp / "audit.json"
            audit_report.write_text(
                json.dumps({"status": "WARN"}), encoding="utf-8"
            )
            interpreter = pipeline._resolve_python_executable()
            plan = {
                "from_step": "train",
                "paths": {"grvc_report": str(grvc_report)},
                "stages": [
                    {
                        "name": "audit_exit_dataset",
                        "commands": [
                            {
                                "label": "exit_dataset_health_gate",
                                "command": [
                                    interpreter,
                                    "scripts/audit_exit_dataset.py",
                                    "dataset.npz",
                                ],
                                "expected_outputs": [],
                            }
                        ],
                        "gate": {
                            "report": str(audit_report),
                            "must_pass": True,
                        },
                    }
                ],
            }
            with mock.patch.object(
                pipeline.subprocess, "run", return_value=mock.Mock(returncode=0)
            ) as run_mock:
                rc_warn = pipeline.execute_pipeline(plan)
            self.assertEqual(rc_warn, 1)
            self.assertEqual(
                run_mock.call_args.args[0],
                [interpreter, "scripts/audit_exit_dataset.py", "dataset.npz"],
            )
            audit_report.write_text(
                json.dumps({"status": "PASS"}), encoding="utf-8"
            )
            with mock.patch.object(
                pipeline.subprocess, "run", return_value=mock.Mock(returncode=0)
            ):
                rc_pass = pipeline.execute_pipeline(plan)
            self.assertEqual(rc_pass, 0)
            audit_report.unlink()
            with mock.patch.object(
                pipeline.subprocess, "run", return_value=mock.Mock(returncode=0)
            ):
                rc_missing = pipeline.execute_pipeline(plan)
            self.assertEqual(rc_missing, 1)


if __name__ == "__main__":
    unittest.main()
