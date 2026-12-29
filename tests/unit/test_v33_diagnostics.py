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
            [
                "CLS_COLLAPSE",
                "MACRO_MISS",
                "HL1_FATAL",
                "SUB_ENT_LOW",
                "SHOP_ENT_NULL",
                "FAKE_CONVERGENCE",
            ],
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

    def test_layer_ranks_dormant_ratio_and_value_ece(self) -> None:
        from balatro_fsd.diagnostics.repr_health import (
            ReprHealthCollector,
            ValueCalibrationTracker,
            compute_eval_diagnostic_flags,
        )

        class _FakeEncLayer(torch.nn.Module):
            def __init__(self, d_model: int = 16, d_ff: int = 20) -> None:
                super().__init__()
                self.linear2 = torch.nn.Linear(d_ff, d_model)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, s, _ = x.shape
                h = torch.ones((b, s, 20), dtype=x.dtype, device=x.device)
                # Force 6 / 20 neurons (30%) strictly dead (0.0 < 10% of layer mean).
                h[:, :, :6] = 0.0
                return x + self.linear2(h)

        class _FakeEnc(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([_FakeEncLayer(), _FakeEncLayer()])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for ly in self.layers:
                    x = ly(x)
                return x

        class _DummyEncModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = _FakeEnc()
                self.pointer_type_head = torch.nn.Linear(16, 4)
                self.value_head = torch.nn.Linear(16, 1)

            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                enc = self.encoder(x)
                cls_f = enc[:, 0, :]
                self.pointer_type_head(cls_f)
                self.value_head(cls_f)
                return {"features": cls_f, "pointer_encoded": enc}

        torch.manual_seed(5)
        model = _DummyEncModel()
        col = ReprHealthCollector(model, max_blind=16, max_shop=16)
        x = torch.randn(20, 5, 16)
        pad = torch.zeros(20, 5, dtype=torch.bool)
        phases = np.array([1] * 10 + [3] * 10, dtype=np.int64)
        out = model(x)
        col.record_batch(out, pad, phases)
        rh = col.finalize()
        self.assertEqual(len(rh["layer_eff_ranks"]), 2)
        self.assertEqual(len(rh["layer_e90"]), 2)
        self.assertTrue(all(r > 0.0 for r in rh["layer_eff_ranks"]))
        self.assertEqual(rh["dormant_pct_per_layer"], [0.3, 0.3])
        self.assertEqual(rh["dormant_pct_mean"], 0.3)
        flags = compute_eval_diagnostic_flags(games=500, repr_health=rh)
        self.assertIn("DORMANT_HIGH", flags)

        # ValueCalibrationTracker exact 10-bin ECE check.
        vct = ValueCalibrationTracker(num_bins=10)
        # s1 (win=1): pred 0.85 (bin 8), s2 (loss=0): pred 0.85 (bin 8) -> |0.5 - 0.85| = 0.35
        # s3 (loss=0): pred 0.15 (bin 1) -> |0.0 - 0.15| = 0.15
        # Weighted ECE = (2*0.35 + 1*0.15)/3 = 0.85/3 = 0.2833
        vct.record_batch(["s1", "s2", "s3"], np.array([0.85, 0.85, 0.15], dtype=np.float32))
        ece = vct.finalize(
            [
                {"seed": "s1", "won": True},
                {"seed": "s2", "won": False},
                {"seed": "s3", "won": False},
            ]
        )
        self.assertAlmostEqual(float(ece), 0.2833, places=4)

    def test_module_classify_freeze_warn_and_report_columns(self) -> None:
        from balatro_fsd.training.ppo_trainer import _classify_param_module

        self.assertEqual(_classify_param_module("value_head_combat.weight"), "value_head")
        self.assertEqual(_classify_param_module("play_scorer.out.weight"), "subset_head")
        self.assertEqual(_classify_param_module("readout_proj.weight"), "readout")
        self.assertEqual(_classify_param_module("pointer_type_head_shop.weight"), "macro_head")
        self.assertEqual(_classify_param_module("encoder.layers.0.linear1.weight"), "encoder")

        mod = _load_converge_module()
        flags = mod.compute_steering_flags(
            4,
            {
                "dormant_pct_mean": 0.25,
                "module_update_ratios": {"readout": 1e-6, "macro_head": 1e-3},
            },
        )
        self.assertIn("DORMANT_HIGH", flags)
        self.assertIn("FREEZE_WARN", flags)
        flags_ok = mod.compute_steering_flags(
            4,
            {
                "dormant_pct_mean": 0.04,
                "module_update_ratios": {"readout": 5e-4, "macro_head": 1e-3},
            },
        )
        self.assertNotIn("DORMANT_HIGH", flags_ok)
        self.assertNotIn("FREEZE_WARN", flags_ok)

        with tempfile.TemporaryDirectory() as td:
            rpt = Path(td) / "rpt.txt"
            progress = {
                "status": "running",
                "updated": "2026-12-25 12:30:00",
                "segments": {
                    "1": {
                        "segment": 1,
                        "promoted_to_best": True,
                        "white_win_pct": 88.0,
                        "white_mean_ante": 8.0,
                        "gold_win_pct": 25.0,
                        "gold_mean_ante": 5.0,
                        "deaths": {
                            "ante_1_3_death_pct": 30.0,
                            "ante_4_5_death_pct": 30.0,
                            "ante_6_7_death_pct": 15.0,
                            "ante_7_to_win_pct": 85.0,
                        },
                        "health": {
                            "final_cls_e90": 10,
                            "policy_head_in_e90": 24,
                            "value_head_in_e90": 28,
                            "query_readout_e90": 19,
                            "layer_e90": [20, 25, 22, 10],
                            "module_update_ratios": {
                                "encoder": 1e-3,
                                "readout": 5e-3,
                                "macro_head": 3e-3,
                                "subset_head": 2e-3,
                                "value_head": 4e-3,
                            },
                            "dormant_pct_mean": 0.032,
                            "pre_ev_blind": 0.912,
                            "pre_ev_shop": 0.887,
                            "val_ece": 0.0412,
                            "fdr_ep_total": 120,
                            "fdr_win_rate_pct": 8.3,
                        },
                        "speed": {"s_per_cycle": 7.1, "collect_elapsed_s": 6.8},
                        "steering_flags": [],
                    }
                },
                "convergence": {"best_segment": 1, "best_gold_win_pct": 25.0},
            }
            mod.write_steering_report_txt(rpt, progress)
            text = rpt.read_text(encoding="utf-8")
            for tok in (
                "polE90",
                "valE90",
                "fdrEp",
                "fdrW%",
                "dorm%",
                "evB",
                "evS",
                "valECE",
                "0.912",
                "0.887",
                "0.0412",
                "L0..L3_e90=[20, 25, 22, 10]",
                "qro_e90=19",
                "mod_upd=[",
            ):
                self.assertIn(tok, text)
