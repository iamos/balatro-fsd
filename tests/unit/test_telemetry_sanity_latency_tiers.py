"""Unit tests for additive 4-tier latency sanity checks (P0) and gate invariance (P8)."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from balatro_fsd.diagnostics.telemetry_sanity import (  # noqa: E402
    _check_latency_tiers,
    telemetry_sanity_check,
)
from balatro_fsd.eval.promotion_gate import (  # noqa: E402
    evaluate_promotion_gate,
    format_promotion_gate,
)


def _valid_live_tiers(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": "1.0.0",
        "unit": "ms",
        "mode": "live",
        "batch_size_mean": 1.0,
        "t1_rpc_p50_ms": 1.2,
        "t1_rpc_p95_ms": 3.4,
        "t1_rpc_p99_ms": 4.9,
        "t1_rpc_n": 120,
        "t1_rpc_breakdown_p95_ms": {
            "lua_export_ms": 0.4,
            "recv_wait_ms": 1.0,
            "json_parse_ms": 0.2,
            "adapter_translate_ms": 0.5,
            "poll_sleep_excluded_ms": 50.0,
        },
        "t2_policy_p50_ms": 6.8,
        "t2_policy_p95_ms": 13.5,
        "t2_policy_p99_ms": 17.2,
        "t2_policy_n": 120,
        "t2_policy_synced": False,
        "t2_policy_breakdown_p95_ms": {
            "native_encode_ms": 1.1,
            "h2d_ms": None,
            "model_forward_ms": 10.2,
            "mask_decode_ms": 1.3,
            "diag_overhead_excluded_ms": None,
        },
        "t3_pimc_compute_p50_ms": 110.0,
        "t3_pimc_compute_p95_ms": 240.0,
        "t3_pimc_compute_p99_ms": 310.0,
        "t3_pimc_compute_n": 40,
        "t3_pimc_stall_p50_ms": 0.0,
        "t3_pimc_stall_p95_ms": 18.4,
        "t3_pimc_stall_p99_ms": 27.1,
        "t3_pimc_stall_n": 40,
        "t3_pimc_fallback_count": 1,
        "t3_pimc_fallback_rate": 0.025,
        "t3_pimc_deadline_exceeded_count": 1,
        "t3_pimc_lock_wait_p95_ms": 0.2,
        "t3_pimc_dwell_pad_p95_ms": 0.0,
        "t4_action_tempo_normal_p50_ms": 4.2,
        "t4_action_tempo_normal_p95_ms": 11.8,
        "t4_action_tempo_normal_p99_ms": 19.0,
        "t4_action_tempo_normal_n": 100,
        "t4_blind_boundary_p50_ms": 62.0,
        "t4_blind_boundary_p95_ms": 74.5,
        "t4_blind_boundary_p99_ms": 79.8,
        "t4_blind_boundary_n": 20,
        "t4_barrier_breakdown_p95_ms": {
            "pre_dispatch_hold_ms": 0.0,
            "debounce_sleep_ms": 60.0,
            "rpc_ack_ms": 2.0,
            "commit_to_settle_ms": 12.0,
            "ui_retry_wait_ms": 0.0,
        },
    }
    base.update(overrides)
    return base


def _eval_side(
    *,
    wins: int,
    games: int = 500,
    latency_p95_ms: float = 31.0,
    latency_tiers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    outcomes = [{"seed": f"GOLD_BENCH_{i}", "won": i < wins} for i in range(games)]
    side: dict[str, Any] = {
        "games": games,
        "wins": wins,
        "win_rate_pct": round(100.0 * wins / games, 2),
        "mean_ante": 5.2,
        "refused_actions": 0,
        "softlocks": 0,
        "truncated_games": 0,
        "nan_count": 0,
        "inf_count": 0,
        "latency_p95_ms": latency_p95_ms,
        "sla": {
            "passed": latency_p95_ms <= 100.0,
            "observed_ms": latency_p95_ms,
            "budget_ms": 100.0,
        },
        "effort_metrics": {
            "final_blind_score_ratio": {"mean": 0.55},
            "final_hand_effort_current": {"mean": 0.88},
            "final_hand_effort_retained": {"mean": 0.90},
            "joker_count_drop": {"mean": 0.10},
        },
        "csell_run_ratio": 0.02,
        "diversity": {
            "joker_entropy_bits": 4.2,
            "unique_jokers_held": 80,
            "top5_joker_share": 0.30,
        },
        "outcomes": outcomes,
    }
    if latency_tiers is not None:
        side["latency_tiers"] = latency_tiers
    return side


class TestTelemetrySanityLatencyTiers(unittest.TestCase):
    def test_valid_live_tiers_pass(self) -> None:
        report = telemetry_sanity_check({"latency_tiers": _valid_live_tiers()})
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["warnings"], [])
        checks = report["latency_tier_checks"]["budget_checks_warn_only"]
        self.assertEqual(checks["t1_rpc_p95_ms"]["status"], "PASS")
        self.assertEqual(checks["t2_policy_p95_ms"]["status"], "PASS")
        self.assertEqual(checks["t3_pimc_stall_p95_ms"]["status"], "PASS")
        self.assertEqual(checks["t4_blind_boundary_p95_ms"]["status"], "PASS")

    def test_negative_and_non_finite_ms_warn_only(self) -> None:
        tiers = _valid_live_tiers(
            t1_rpc_p50_ms=-0.5,
            t2_policy_p95_ms=float("nan"),
        )
        tiers["t4_barrier_breakdown_p95_ms"]["rpc_ack_ms"] = -2.0
        report = telemetry_sanity_check({"latency_tiers": tiers})
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["errors"], [])
        joined = "\n".join(report["warnings"])
        self.assertIn("t1_rpc_p50_ms", joined)
        self.assertIn("t2_policy_p95_ms", joined)
        self.assertIn("rpc_ack_ms", joined)

    def test_quantile_monotonicity_and_slack(self) -> None:
        # Within 1e-6 slack -> clean PASS.
        ok = _valid_live_tiers(
            t1_rpc_p50_ms=2.0,
            t1_rpc_p95_ms=2.0 - 5e-7,
            t1_rpc_p99_ms=2.0 - 8e-7,
        )
        self.assertEqual(telemetry_sanity_check({"latency_tiers": ok})["status"], "PASS")
        # Violating monotonicity -> WARN.
        bad = _valid_live_tiers(
            t2_policy_p50_ms=15.0,
            t2_policy_p95_ms=10.0,
            t2_policy_p99_ms=9.0,
        )
        warnings: list[str] = []
        _check_latency_tiers({"latency_tiers": bad}, "", warnings)
        joined = "\n".join(warnings)
        self.assertIn("quantile non-monotonic", joined)
        self.assertIn("t2_policy_p50_ms", joined)
        self.assertIn("t2_policy_p95_ms", joined)

    def test_sample_count_and_fallback_consistency(self) -> None:
        tiers = _valid_live_tiers(
            t1_rpc_n=0,
            t3_pimc_fallback_rate=1.5,
            t3_pimc_fallback_count=50,
            t3_pimc_compute_n=10,
            t3_pimc_stall_n=12,
        )
        report = telemetry_sanity_check({"latency_tiers": tiers})
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["errors"], [])
        joined = "\n".join(report["warnings"])
        self.assertIn("t1_rpc_n=0", joined)
        self.assertIn("t3_pimc_fallback_rate", joined)
        self.assertIn("t3_pimc_fallback_count(50)", joined)

    def test_arena_batch_skips_non_batch_t2_budget_warn(self) -> None:
        tiers = _valid_live_tiers(
            mode="arena_batch",
            batch_size_mean=56.0,
            t1_rpc_p50_ms=None,
            t1_rpc_p95_ms=None,
            t1_rpc_p99_ms=None,
            t1_rpc_n=0,
            t2_policy_p50_ms=29.0,
            t2_policy_p95_ms=33.0,
            t2_policy_p99_ms=36.0,
            t2_policy_n=100,
            t3_pimc_compute_p50_ms=None,
            t3_pimc_compute_p95_ms=None,
            t3_pimc_compute_p99_ms=None,
            t3_pimc_compute_n=0,
            t3_pimc_stall_p50_ms=None,
            t3_pimc_stall_p95_ms=None,
            t3_pimc_stall_p99_ms=None,
            t3_pimc_stall_n=0,
            t3_pimc_fallback_count=0,
            t3_pimc_fallback_rate=0.0,
            t4_action_tempo_normal_p50_ms=None,
            t4_action_tempo_normal_p95_ms=None,
            t4_action_tempo_normal_p99_ms=None,
            t4_action_tempo_normal_n=0,
            t4_blind_boundary_p50_ms=None,
            t4_blind_boundary_p95_ms=None,
            t4_blind_boundary_p99_ms=None,
            t4_blind_boundary_n=0,
        )
        report = telemetry_sanity_check({"latency_tiers": tiers})
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["latency_tier_checks"]["arena_batch_note"])
        checks = report["latency_tier_checks"]["budget_checks_warn_only"]
        self.assertEqual(checks["t1_rpc_p95_ms"]["status"], "SKIP")
        self.assertEqual(checks["t2_policy_p95_ms"]["status"], "SKIP")
        self.assertIn("arena_batch", checks["t2_policy_p95_ms"]["note"])
        self.assertEqual(checks["t3_pimc_stall_p95_ms"]["status"], "SKIP")
        self.assertEqual(checks["t4_blind_boundary_p95_ms"]["status"], "SKIP")

    def test_budget_thresholds_warn_only(self) -> None:
        tiers = _valid_live_tiers(
            t1_rpc_p95_ms=8.0,
            t1_rpc_p99_ms=9.0,
            t2_policy_p95_ms=25.0,
            t2_policy_p99_ms=26.0,
            t3_pimc_stall_p95_ms=45.0,
            t3_pimc_stall_p99_ms=46.0,
            t4_blind_boundary_p95_ms=95.0,
            t4_blind_boundary_p99_ms=96.0,
        )
        report = telemetry_sanity_check({"latency_tiers": tiers})
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["errors"], [])
        checks = report["latency_tier_checks"]["budget_checks_warn_only"]
        self.assertEqual(checks["t1_rpc_p95_ms"]["status"], "WARN")
        self.assertEqual(checks["t2_policy_p95_ms"]["status"], "WARN")
        self.assertEqual(checks["t3_pimc_stall_p95_ms"]["status"], "WARN")
        self.assertEqual(checks["t4_blind_boundary_p95_ms"]["status"], "WARN")

    def test_promotion_gate_hard_gate_invariance_with_latency_tiers(self) -> None:
        base_plain = _eval_side(wins=150, latency_p95_ms=31.0)
        cand_plain = _eval_side(wins=160, latency_p95_ms=32.0)
        gate_plain = evaluate_promotion_gate(base_plain, cand_plain)
        self.assertEqual(gate_plain["verdict"], "PROMOTE")
        self.assertNotIn("latency_tiers_advisory", gate_plain)
        self.assertNotIn("Latency tiers", format_promotion_gate(gate_plain))

        warn_tiers = _valid_live_tiers(
            t1_rpc_p95_ms=9.0,
            t1_rpc_p99_ms=10.0,
            t2_policy_p95_ms=28.0,
            t2_policy_p99_ms=30.0,
            budget_checks_warn_only={
                "t1_rpc_p95_ms": {"limit_ms": 5.0, "status": "WARN"},
                "t2_policy_p95_ms": {"limit_ms": 20.0, "hard_limit_ms": 100.0, "status": "WARN"},
            },
        )
        cand_warn = copy.deepcopy(cand_plain)
        cand_warn["latency_tiers"] = warn_tiers
        gate_warn = evaluate_promotion_gate(base_plain, cand_warn)
        # Hard gate verdict is strictly unchanged!
        self.assertEqual(gate_warn["verdict"], "PROMOTE")
        self.assertIn("latency_tiers_advisory", gate_warn)
        rendered = format_promotion_gate(gate_warn)
        self.assertIn("Latency tiers (warn-only, non-blocking)", rendered)
        self.assertIn("warns=t1_rpc_p95_ms,t2_policy_p95_ms", rendered)

        # Hard SLA > 100ms MUST still REJECT.
        cand_sla_fail = _eval_side(
            wins=160, latency_p95_ms=105.0, latency_tiers=_valid_live_tiers()
        )
        gate_fail = evaluate_promotion_gate(base_plain, cand_sla_fail)
        self.assertEqual(gate_fail["verdict"], "REJECT")


if __name__ == "__main__":
    unittest.main()
