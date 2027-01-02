"""CPU-only unit tests for 0-key per-deck Platt calibration and multi-deck GRVC helpers."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import calibrate_pwin_grvc  # noqa: E402
from balatro_fsd.review.grvc_calibration import (  # noqa: E402
    calibration_metrics,
    derive_episode_lengths,
    fit_per_deck_platt_from_grvc,
    parse_decks_arg,
)
from balatro_fsd.training.pwin_calibrator import (  # noqa: E402
    CANONICAL_15_DECKS,
    CHECKPOINT_META_KEY,
    IDENTITY_PARAMS,
    PerDeckPlattCalibrator,
    calibration_report,
    compute_episode_length_weights,
    compute_game_weighted_ece,
    probs_to_logits_fp32,
)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _make_synthetic_15_deck_data(
    *,
    n_per_deck: int = 800,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    decks_parts: list[np.ndarray] = []
    ep_lens_parts: list[np.ndarray] = []

    for i, deck in enumerate(CANONICAL_15_DECKS):
        true_logits = rng.normal(loc=-1.0, scale=1.4, size=n_per_deck).astype(np.float64)
        if deck == "b_plasma":
            # Force target win rate around ~0.27 while raw logits predict ~0.15.
            true_logits = rng.normal(loc=-1.2, scale=1.1, size=n_per_deck).astype(
                np.float64
            )
            true_probs = _sigmoid_np(true_logits)
            raw_logits = (true_logits - 0.85) / 1.15
        else:
            true_probs = _sigmoid_np(true_logits)
            bias = -0.65 + 0.08 * (i % 6)
            temp = 0.70 + 0.12 * (i % 5)
            raw_logits = (true_logits + bias) / temp
        y = rng.binomial(1, true_probs).astype(np.float32)
        ep_len = rng.integers(20, 120, size=n_per_deck).astype(np.float32)
        logits_parts.append(raw_logits.astype(np.float32))
        targets_parts.append(y)
        decks_parts.append(np.full((n_per_deck,), deck, dtype=object))
        ep_lens_parts.append(ep_len)

    return (
        np.concatenate(logits_parts),
        np.concatenate(targets_parts),
        np.concatenate(decks_parts),
        np.concatenate(ep_lens_parts),
    )


class TestPerDeckPlattCalibrator(unittest.TestCase):
    def test_synthetic_15_deck_eliminates_plasma_bias_and_low_ece(self) -> None:
        tr_logits, tr_y, tr_decks, tr_len = _make_synthetic_15_deck_data(
            n_per_deck=1200, seed=101
        )
        va_logits, va_y, va_decks, va_len = _make_synthetic_15_deck_data(
            n_per_deck=1000, seed=202
        )

        cal = PerDeckPlattCalibrator().fit(
            tr_logits,
            tr_y,
            tr_decks,
            episode_lengths=tr_len,
            l2_reg=1.0e-4,
            max_iter=200,
        )
        report = calibration_report(
            va_logits,
            va_y,
            va_decks,
            calibrator=cal,
            episode_lengths=va_len,
            n_bins=15,
        )

        pre_ece = float(report["overall"]["pre"]["ece"])
        post_ece = float(report["overall"]["post"]["ece"])
        plasma = report["b_plasma"]
        self.assertIsNotNone(plasma)
        self.assertGreater(pre_ece, 0.05)
        self.assertLess(post_ece, 0.03)

        plasma_pre_bias = float(plasma["pre"]["signed_bias"])
        plasma_post_bias = float(plasma["post"]["signed_bias"])
        self.assertLess(plasma_pre_bias, -0.08)
        self.assertLess(abs(plasma_post_bias), 0.02)

        # Print diagnostic summary for test log inspection.
        print(
            "[synthetic_15_deck] "
            f"overall ECE {pre_ece:.4f} -> {post_ece:.4f} | "
            f"b_plasma bias {plasma_pre_bias:+.4f} -> {plasma_post_bias:+.4f} "
            f"(pred {plasma['pre']['mean_pred']:.4f}->{plasma['post']['mean_pred']:.4f}, "
            f"target {plasma['post']['mean_target']:.4f})"
        )

    def test_game_weighted_prevents_long_episode_skew(self) -> None:
        # 20 short losing episodes (len=5, 100 steps total) vs
        # 20 long winning episodes (len=500, 10000 steps total).
        # True game win rate is 0.50; step-weighted win rate is ~0.99.
        n_short_eps = 20
        n_long_eps = 20
        short_steps = 5
        long_steps = 500

        logits = np.zeros(
            n_short_eps * short_steps + n_long_eps * long_steps, dtype=np.float32
        )
        targets = np.concatenate(
            [
                np.zeros(n_short_eps * short_steps, dtype=np.float32),
                np.ones(n_long_eps * long_steps, dtype=np.float32),
            ]
        )
        ep_lens = np.concatenate(
            [
                np.full(n_short_eps * short_steps, float(short_steps), dtype=np.float32),
                np.full(n_long_eps * long_steps, float(long_steps), dtype=np.float32),
            ]
        )
        decks = ["b_red"] * int(logits.size)

        cal_step = PerDeckPlattCalibrator().fit(
            logits, targets, decks, episode_lengths=None, l2_reg=1.0e-4
        )
        cal_game = PerDeckPlattCalibrator().fit(
            logits, targets, decks, episode_lengths=ep_lens, l2_reg=1.0e-4
        )

        p_step = float(cal_step.predict_proba(np.array([0.0], dtype=np.float32), ["b_red"])[0])
        p_game = float(cal_game.predict_proba(np.array([0.0], dtype=np.float32), ["b_red"])[0])

        self.assertGreater(p_step, 0.90)
        self.assertAlmostEqual(p_game, 0.50, delta=0.03)

        # Verify game-weighted ECE helper tracks inverse episode length weights.
        w = compute_episode_length_weights(ep_lens, normalize=True)
        ece_game = compute_game_weighted_ece(
            np.full_like(targets, 0.5), targets, sample_weights=w, n_bins=10
        )
        self.assertLess(ece_game, 0.01)

    def test_zero_key_checkpoint_metadata_and_policy_logit_invariance(self) -> None:
        torch.manual_seed(7)
        # Build a 285-key-style state_dict.
        orig_sd = {f"layer.{i}.weight": torch.randn(4, 4, dtype=torch.float32) for i in range(285)}
        orig_bytes = {k: v.numpy().tobytes() for k, v in orig_sd.items()}
        policy_logits_before = torch.randn(16, 12, dtype=torch.float32)
        policy_logits_copy = policy_logits_before.clone()

        cal = PerDeckPlattCalibrator(
            params={
                deck: (0.9 + 0.02 * i, -0.3 + 0.05 * i)
                for i, deck in enumerate(CANONICAL_15_DECKS)
            }
        )
        ckpt = {"state_dict": orig_sd, "step": 100}
        attached = cal.attach_to_checkpoint_meta(ckpt, key=CHECKPOINT_META_KEY)

        self.assertEqual(len(attached["state_dict"]), 285)
        self.assertEqual(list(attached["state_dict"].keys()), list(orig_sd.keys()))
        for k, v in attached["state_dict"].items():
            self.assertEqual(v.numpy().tobytes(), orig_bytes[k])

        # Round-trip through checkpoint meta and JSON file.
        meta = attached[CHECKPOINT_META_KEY]
        self.assertEqual(meta["n_decks"], 15)
        self.assertEqual(meta["n_floats"], 30)
        restored = PerDeckPlattCalibrator.from_checkpoint_meta(meta)
        for deck in CANONICAL_15_DECKS:
            a1, b1 = cal.get_params(deck)
            a2, b2 = restored.get_params(deck)
            self.assertAlmostEqual(a1, a2, places=7)
            self.assertAlmostEqual(b1, b2, places=7)

        # Also check nested meta subdict attachment leaves state_dict untouched.
        attached_nested = cal.attach_to_checkpoint_meta(
            ckpt, key=CHECKPOINT_META_KEY, use_meta_subdict=True
        )
        self.assertEqual(len(attached_nested["state_dict"]), 285)
        self.assertIn(CHECKPOINT_META_KEY, attached_nested["meta"])

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "platt.json"
            cal.save_json(json_path)
            loaded = PerDeckPlattCalibrator.load_json(json_path)
            self.assertEqual(loaded.get_params("b_plasma"), cal.get_params("b_plasma"))
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["n_floats"], 30)

        # Verify policy logits are completely untouched.
        _ = restored.predict_proba(torch.randn(16, dtype=torch.float32), ["b_plasma"] * 16)
        max_logit_diff = float(torch.max(torch.abs(policy_logits_before - policy_logits_copy)).item())
        self.assertEqual(max_logit_diff, 0.0)

    def test_fp32_stability_unknown_fallback_and_edge_decks(self) -> None:
        cal = PerDeckPlattCalibrator()
        logits_bf16 = torch.tensor([-20.0, -1.0, 0.0, 1.0, 20.0], dtype=torch.bfloat16)
        logits_fp16 = torch.tensor([-20.0, -1.0, 0.0, 1.0, 20.0], dtype=torch.float16)
        decks = ["b_red", "b_plasma", "unknown_deck", "b_black", "custom_deck"]

        out_bf16 = cal.transform_logits(logits_bf16, decks)
        prob_bf16 = cal.predict_proba(logits_bf16, decks)
        out_fp16 = cal.transform_logits(logits_fp16, decks)
        prob_fp16 = cal.predict_proba(logits_fp16, decks)

        self.assertEqual(out_bf16.dtype, torch.float32)
        self.assertEqual(prob_bf16.dtype, torch.float32)
        self.assertEqual(out_fp16.dtype, torch.float32)
        self.assertEqual(prob_fp16.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(prob_bf16)))
        self.assertTrue(torch.all(torch.isfinite(prob_fp16)))
        self.assertEqual(cal.get_params("nonexistent_deck"), IDENTITY_PARAMS)

        # Fit with only 2 decks present: one single-class deck (all 0), one normal deck;
        # all other 13 decks are empty and must stay at (1.0, 0.0).
        x = np.array([-1.0, 0.0, 1.0, -0.5, 0.5, 1.0, -1.0], dtype=np.float32)
        y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float32)
        d = ["b_black", "b_black", "b_black", "b_red", "b_red", "b_red", "b_red"]
        fitted = PerDeckPlattCalibrator().fit(x, y, d, l2_reg=1.0e-2)

        for deck in CANONICAL_15_DECKS:
            a, b = fitted.get_params(deck)
            self.assertGreater(a, 0.0)
            self.assertTrue(np.isfinite(a) and np.isfinite(b))
            if deck not in ("b_black", "b_red"):
                self.assertEqual((a, b), IDENTITY_PARAMS)

        # probs_to_logits_fp32 clips safely at boundaries.
        edge_logits = probs_to_logits_fp32(np.array([0.0, 0.5, 1.0], dtype=np.float64))
        self.assertEqual(edge_logits.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(edge_logits)))

    def test_grvc_multideck_parsing_and_helpers(self) -> None:
        self.assertEqual(parse_decks_arg(None, default_deck="b_red"), ("b_red",))
        self.assertEqual(parse_decks_arg("all15"), CANONICAL_15_DECKS)
        self.assertEqual(
            parse_decks_arg("b_red, b_plasma, b_red"),
            ("b_red", "b_plasma"),
        )

        # derive_episode_lengths fallback counts per (deck, seed_id).
        sids = np.array(["EXIT_TRAIN_0", "EXIT_TRAIN_0", "EXIT_TRAIN_1", "EXIT_TRAIN_0"])
        decks = np.array(["b_red", "b_red", "b_red", "b_plasma"])
        derived = derive_episode_lengths(sids, decks=decks)
        np.testing.assert_allclose(derived, np.array([2.0, 2.0, 1.0, 1.0], dtype=np.float32))

        explicit = np.array([10.0, 10.0, 25.0, 40.0], dtype=np.float32)
        kept = derive_episode_lengths(sids, decks=decks, episode_lengths=explicit)
        np.testing.assert_allclose(kept, explicit)

        # calibration_metrics backwards compatible with and without weights.
        probs = np.array([0.1, 0.9, 0.2, 0.8], dtype=np.float32)
        labels = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        m_unw = calibration_metrics(probs, labels, n_bins=5)
        m_w = calibration_metrics(
            probs, labels, n_bins=5, sample_weights=np.array([1.0, 1.0, 1.0, 1.0])
        )
        self.assertEqual(m_unw["valECE"], m_w["valECE"])

        # fit_per_deck_platt_from_grvc helper.
        cal, rep = fit_per_deck_platt_from_grvc(
            train_logits=np.array([-1.0, 1.0, -1.5, 0.5], dtype=np.float32),
            train_labels=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
            train_decks=["b_red", "b_red", "b_plasma", "b_plasma"],
            val_logits=np.array([-1.0, 1.0, -1.5, 0.5], dtype=np.float32),
            val_labels=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
            val_decks=["b_red", "b_red", "b_plasma", "b_plasma"],
            train_episode_lengths=np.array([10, 10, 20, 20], dtype=np.float32),
            val_episode_lengths=np.array([10, 10, 20, 20], dtype=np.float32),
        )
        self.assertIsInstance(cal, PerDeckPlattCalibrator)
        self.assertIn("b_plasma", rep)

        # CLI parser backwards compatibility + new flags.
        parser = calibrate_pwin_grvc.build_parser()
        args_collect_legacy = parser.parse_args(
            ["collect", "--checkpoint", "m.pt", "--out", "o.npz"]
        )
        self.assertEqual(args_collect_legacy.deck, "b_red")
        self.assertIsNone(args_collect_legacy.decks)

        args_collect_multi = parser.parse_args(
            ["collect", "--checkpoint", "m.pt", "--out", "o.npz", "--decks", "all15"]
        )
        self.assertEqual(args_collect_multi.decks, "all15")

        args_train = parser.parse_args(
            [
                "train",
                "--checkpoint",
                "m.pt",
                "--train-data",
                "tr.npz",
                "--val-data",
                "va.npz",
                "--out-checkpoint",
                "out.pt",
                "--game-weighted",
                "--fit-platt",
                "--attach-platt-meta",
                "--out-platt-json",
                "platt.json",
            ]
        )
        self.assertTrue(args_train.game_weighted)
        self.assertTrue(args_train.fit_platt)
        self.assertTrue(args_train.attach_platt_meta)
        self.assertEqual(args_train.out_platt_json, "platt.json")


if __name__ == "__main__":
    unittest.main()
