"""Unit tests for v33 diagnostics: repr_health, missed_oneshot audit, steering flags."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[2]


def _load_converge_module():
    path = ROOT / "scripts" / "run_v32a_converge.py"
    spec = importlib.util.spec_from_file_location("run_v32a_converge_diag_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestV33SteeringFlagsAndParsers(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_converge_module()

    def test_new_v33_steering_flags_positive_and_negative(self) -> None:
        healthy = {
            "macro_ent": 0.35,
            "sub_ent": 1.15,
            "effective_shop_ent_mult": 1.5,
            "shop_ent": 0.52,
            "pack_ent": 0.61,
            "pre_ev": 0.90,
            "kl_beta": 0.0,
            "white_win_pct": 90.0,
            "ante_1_3_death_pct": 32.0,
            "final_cls_e90": 42,
            "cls_to_pool_ratio": 0.85,
            "missed_oneshot_total": 10,
            "macro_miss_share": 0.50,
            "missed_oneshot_hl1_fatal": 3,
            "eval_games": 500,
        }
        self.assertEqual(self.mod.compute_steering_flags(6, healthy), [])

        bad = {
            **healthy,
            "sub_ent": 0.72,
            "shop_ent": None,
            "final_cls_e90": 11,
            "cls_to_pool_ratio": 0.49,
            "missed_oneshot_total": 50,
            "macro_miss_share": 0.94,
            "missed_oneshot_hl1_fatal": 15,
            "eval_games": 500,
        }
        flags = self.mod.compute_steering_flags(6, bad)
        self.assertEqual(
            flags,
            ["CLS_COLLAPSE", "MACRO_MISS", "HL1_FATAL", "SUB_ENT_LOW", "SHOP_ENT_NULL"],
        )

        # NaN shop_ent also triggers SHOP_ENT_NULL.
        nan_shop = {**healthy, "shop_ent": float("nan")}
        self.assertEqual(self.mod.compute_steering_flags(6, nan_shop), ["SHOP_ENT_NULL"])

        # Seed-count scaling for HL1_FATAL: 20 games -> threshold = max(1, round(15*20/500)) = 1.
        small_eval = {**healthy, "eval_games": 20, "missed_oneshot_hl1_fatal": 1}
        self.assertEqual(self.mod.compute_steering_flags(6, small_eval), ["HL1_FATAL"])
        small_eval_zero = {**healthy, "eval_games": 20, "missed_oneshot_hl1_fatal": 0}
        self.assertEqual(self.mod.compute_steering_flags(6, small_eval_zero), [])

    def test_extract_gold_diag_metrics_and_report_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            gold = td / "gold.json"
            gold.write_text(
                json.dumps(
                    {
                        "results": {
                            "student": {
                                "games": 500,
                                "missed_oneshot_audit": {
                                    "missed_oneshot_total": 40,
                                    "missed_oneshot_macro_discard": 30,
                                    "missed_oneshot_macro_sell_joker": 4,
                                    "missed_oneshot_macro_other": 2,
                                    "missed_oneshot_subset": 4,
                                    "missed_oneshot_hl1_fatal": 16,
                                    "macro_miss_share": 0.9,
                                    "hl1_fatal_rate": 0.4,
                                },
                                "repr_health": {
                                    "final_cls_e90": 11,
                                    "cls_to_pool_ratio": 0.50,
                                    "blind_shop_cos": 0.926,
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            diag = self.mod.extract_gold_diag_metrics(gold)
            self.assertEqual(diag["eval_games"], 500)
            self.assertEqual(diag["final_cls_e90"], 11)
            self.assertEqual(diag["missed_oneshot_hl1_fatal"], 16)
            self.assertAlmostEqual(diag["macro_miss_share"], 0.9)

            rpt = td / "steering.txt"
            progress = {
                "status": "running",
                "updated": "2026-12-25 11:00:00",
                "segments": {
                    "seg1": {
                        "segment": 1,
                        "white_win_pct": 90.0,
                        "white_mean_ante": 8.1,
                        "gold_win_pct": 24.6,
                        "gold_mean_ante": 4.93,
                        "deaths": {
                            "ante_1_3_death_pct": 31.4,
                            "ante_4_5_death_pct": 30.6,
                            "ante_6_7_death_pct": 13.4,
                            "ante_7_to_win_pct": 86.0,
                        },
                        "health": {
                            "macro_ent": 0.27,
                            "sub_ent": 0.78,
                            "ptr_ent": 0.058,
                            "effective_shop_ent_mult": 3.4,
                            "shop_ent": 0.512,
                            "pack_ent": 0.634,
                            **diag,
                        },
                        "speed": {"s_per_cycle": 6.81, "collect_elapsed_s": 6.78},
                        "steering_flags": [
                            "CLS_COLLAPSE",
                            "MACRO_MISS",
                            "HL1_FATAL",
                            "SUB_ENT_LOW",
                        ],
                    }
                },
                "convergence": {"best_segment": 1, "best_gold_win_pct": 24.6},
            }
            self.mod.write_steering_report_txt(rpt, progress)
            text = rpt.read_text(encoding="utf-8")
            for token in (
                "m1sM%",
                "hl1F",
                "clsE90",
                "clsR",
                "bsCos",
                "shopEnt",
                "packEnt",
                "CLS_COLLAPSE",
            ):
                self.assertIn(token, text)


@unittest.skipUnless(HAS_TORCH, "requires torch and numpy")
class TestV33ReprHealthAndOneshot(unittest.TestCase):
    def test_svd_effective_rank_known_rank_matrices(self) -> None:
        from balatro_fsd.diagnostics.repr_health import svd_effective_rank

        torch.manual_seed(0)
        # Rank-1 matrix -> effective rank ~ 1, E90 = 1.
        u = torch.randn(64, 1)
        v = torch.randn(1, 32)
        r1 = svd_effective_rank(u @ v)
        self.assertLessEqual(r1["eff_rank_ctr"], 1.05)
        self.assertEqual(r1["e90"], 1)

        # Isotropic rank-k orthogonal basis (zero-mean rows) -> eff_rank == k.
        k = 8
        z = torch.randn(64, k)
        z = z - z.mean(dim=0, keepdim=True)
        q_n, _ = torch.linalg.qr(z)
        q_d, _ = torch.linalg.qr(torch.randn(32, k))
        rk = q_n @ q_d.T
        res = svd_effective_rank(rk)
        self.assertTrue(math.isclose(res["eff_rank_ctr"], float(k), abs_tol=0.1))
        self.assertEqual(res["e90"], k)

    def test_repr_health_collector_defensive_hooks_and_metrics(self) -> None:
        from balatro_fsd.diagnostics.repr_health import ReprHealthCollector

        class _DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pointer_type_head = torch.nn.Linear(16, 4)
                self.value_head = torch.nn.Linear(16, 1)

            def forward(
                self, cls_feat: torch.Tensor, encoded: torch.Tensor
            ) -> dict[str, torch.Tensor]:
                self.pointer_type_head(cls_feat)
                self.value_head(cls_feat)
                return {"features": cls_feat, "pointer_encoded": encoded}

        torch.manual_seed(3)
        model = _DummyModel()
        col = ReprHealthCollector(model, max_blind=16, max_shop=16)
        cls_feat = torch.randn(24, 16)
        encoded = torch.randn(24, 5, 16)
        pad_mask = torch.zeros(24, 5, dtype=torch.bool)
        phases = np.array([1] * 12 + [3] * 6 + [4] * 6, dtype=np.int64)
        out = model(cls_feat, encoded)
        col.record_batch(out, pad_mask, phases)
        rh = col.finalize()
        self.assertEqual(rh["n_blind"], 12)
        self.assertEqual(rh["n_shop_pack"], 12)
        self.assertIsNotNone(rh["cls_to_pool_ratio"])
        self.assertIsNotNone(rh["blind_shop_cos"])
        self.assertIn("policy_head_in_eff_rank_ctr", rh)
        self.assertIn("value_head_in_eff_rank_ctr", rh)
        self.assertGreaterEqual(rh["probe_elapsed_s"], 0.0)

        # Missing heads must still work cleanly without raising.
        col2 = ReprHealthCollector(torch.nn.Identity(), max_blind=8, max_shop=8)
        col2.record_batch({"features": cls_feat[:8]}, pad_mask[:8], phases[:8])
        rh2 = col2.finalize()
        self.assertEqual(rh2["n_blind"], 8)
        self.assertNotIn("policy_head_in_eff_rank_ctr", rh2)

    def test_missed_oneshot_tracker_lost_run_decomposition(self) -> None:
        from balatro_fsd.diagnostics.repr_health import MissedOneshotTracker

        tracker = MissedOneshotTracker()
        seeds = ["s_win", "s_loss", "s_loss", "s_loss", "s_loss", "s_loss"]
        phases = np.array([1, 1, 1, 1, 1, 1], dtype=np.int64)
        play_counts = np.array([2, 2, 2, 2, 2, 2], dtype=np.int32)
        play_feats = np.zeros((6, 2, 10), dtype=np.float32)
        play_feats[:, 0, 2] = 1.0  # slot 0 clears
        play_feats[:, 1, 2] = 0.0  # slot 1 fails
        # Row 0 (win): discarded (must be excluded from lost-run stats).
        # Row 1 (loss, hl=1): Discard -> macro_discard + hl1_fatal
        # Row 2 (loss, hl=3): SellJoker -> macro_sell_joker
        # Row 3 (loss, hl=2): UseConsumable(15) -> macro_other
        # Row 4 (loss, hl=1): Play slot 1 -> subset + hl1_fatal
        # Row 5 (loss, hl=2): Play slot 0 -> cleared (opp only, not missed)
        actions = np.array([4, 4, 13, 15, 3, 3], dtype=np.int64)
        chosen_play_slot = {4: 1, 5: 0}
        hands_left = np.array([1, 1, 3, 2, 1, 2], dtype=np.int64)
        tracker.record_batch(
            seeds, phases, play_feats, play_counts, actions, chosen_play_slot, hands_left
        )
        res = tracker.finalize([{"seed": "s_win", "won": True}, {"seed": "s_loss", "won": False}])
        self.assertEqual(res["missed_oneshot_opp_turns"], 5)
        self.assertEqual(res["missed_oneshot_total"], 4)
        self.assertEqual(res["missed_oneshot_macro_discard"], 1)
        self.assertEqual(res["missed_oneshot_macro_sell_joker"], 1)
        self.assertEqual(res["missed_oneshot_macro_other"], 1)
        self.assertEqual(res["missed_oneshot_subset"], 1)
        self.assertEqual(res["missed_oneshot_hl1_fatal"], 2)
        self.assertAlmostEqual(res["macro_miss_share"], 0.75)
        self.assertAlmostEqual(res["hl1_fatal_rate"], 0.50)
