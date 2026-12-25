"""Unit tests for the Play subset score prior, dynamic value std, and checkpoint fallback."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "torch required")
class PlayScorePriorUnitTest(unittest.TestCase):
    def _make_head(self, *, prior_init: float = 0.0, is_play: bool = True, seed: int = 0):
        import torch

        from balatro_fsd.training.token_model import SubsetScorerHead

        torch.manual_seed(seed)
        return SubsetScorerHead(
            d_model=8,
            hidden_dim=16,
            feat_dim=10,
            is_play=is_play,
            play_score_prior_init=prior_init,
        )

    def _synthetic_inputs(self):
        import torch

        gen = torch.Generator(device="cpu").manual_seed(7)
        b, m, h = 2, 5, 16
        cls_out = torch.randn(b, 8, generator=gen)
        hand_out = torch.randn(b, h, 8, generator=gen)
        hand_valid = torch.ones(b, h, dtype=torch.bool)
        masks = torch.zeros(b, m, dtype=torch.long)
        masks[0, 0] = 0b11
        masks[0, 1] = 0b101
        masks[0, 2] = 0b110
        masks[1, 0] = 0b1
        masks[1, 1] = 0b10
        feats = torch.randn(b, m, 10, generator=gen)
        # feats[..., 0] is ln(1 + score) / 20 (combat.rs); the head multiplies the
        # log-diff by 16, so the effective ratio is ((1+s)/(1+smax)) ** 0.8.
        # Row 0 valid slots (0..2): scores 10, 5, 2 -> ratios 1, (6/11)**0.8, (3/11)**0.8.
        feats[0, 0, 0] = math.log1p(10.0) / 20.0
        feats[0, 1, 0] = math.log1p(5.0) / 20.0
        feats[0, 2, 0] = math.log1p(2.0) / 20.0
        feats[0, 3, 0] = math.log1p(99.0) / 20.0  # invalid slot, must be ignored
        feats[0, 4, 0] = math.log1p(500.0) / 20.0  # invalid slot, must be ignored
        # Row 1 valid slots (0..1): scores 3, 1 -> ratios 1, (2/4)**0.8.
        feats[1, 0, 0] = math.log1p(3.0) / 20.0
        feats[1, 1, 0] = math.log1p(1.0) / 20.0
        counts = torch.tensor([3, 2], dtype=torch.long)
        return cls_out, hand_out, hand_valid, masks, feats, counts

    def test_prior_residual_scaling_and_invalid_slot_masking(self) -> None:
        import torch

        cls_out, hand_out, hand_valid, masks, feats, counts = self._synthetic_inputs()
        base = self._make_head(prior_init=0.0)
        prior = self._make_head(prior_init=2.5)
        missing, unexpected = prior.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(missing, ["play_score_prior"])
        self.assertEqual(unexpected, [])
        base.eval()
        prior.eval()
        with torch.no_grad():
            logits_base = base(cls_out, hand_out, hand_valid, masks, feats, counts)
            logits_prior = prior(cls_out, hand_out, hand_valid, masks, feats, counts)

        expected_ratio = torch.tensor(
            [
                [1.0, (6.0 / 11.0) ** 0.8, (3.0 / 11.0) ** 0.8, 0.0, 0.0],
                [1.0, 0.5 ** 0.8, 0.0, 0.0, 0.0],
            ]
        )
        valid = torch.arange(feats.shape[1]).unsqueeze(0) < counts.unsqueeze(1)
        diff = logits_prior - logits_base
        self.assertTrue(torch.allclose(diff[valid], (2.5 * expected_ratio)[valid], atol=1e-5))
        # Invalid slots (>= counts) must be masked to -1e9 and carry no residual.
        self.assertTrue(torch.all(logits_prior[~valid] == -1.0e9))
        self.assertTrue(torch.all(diff[~valid] == 0.0))
        # The max-score valid slot must strictly dominate the lower-score slots.
        self.assertTrue(bool((logits_prior[0, 0] > logits_prior[0, 1]).item()))
        self.assertTrue(bool((logits_prior[0, 1] > logits_prior[0, 2]).item()))

        # Prior parameter receives a finite gradient.
        cls_out.requires_grad_(False)
        logits = prior(cls_out, hand_out, hand_valid, masks, feats, counts)
        loss = logits[valid].mean()
        loss.backward()
        self.assertIsNotNone(prior.play_score_prior.grad)
        self.assertTrue(bool(torch.isfinite(prior.play_score_prior.grad).item()))
        self.assertNotEqual(float(prior.play_score_prior.grad), 0.0)

    def test_default_zero_prior_is_bit_exact_legacy_compat(self) -> None:
        import torch

        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            SubsetScorerHead,
            model_kwargs_from_config,
        )

        default_head = self._make_head(prior_init=0.0, seed=11)
        explicit_head = self._make_head(prior_init=0.0, seed=11)
        self.assertIsNone(default_head.play_score_prior)
        self.assertNotIn("play_score_prior", default_head.state_dict())
        self.assertNotIn("play_score_prior", explicit_head.state_dict())
        self.assertEqual(
            list(default_head.state_dict().keys()),
            list(explicit_head.state_dict().keys()),
        )
        for key, val in default_head.state_dict().items():
            self.assertTrue(torch.equal(val, explicit_head.state_dict()[key]), msg=key)
        cls_out, hand_out, hand_valid, masks, feats, counts = self._synthetic_inputs()
        default_head.eval()
        explicit_head.eval()
        with torch.no_grad():
            self.assertTrue(
                torch.equal(
                    default_head(cls_out, hand_out, hand_valid, masks, feats, counts),
                    explicit_head(cls_out, hand_out, hand_valid, masks, feats, counts),
                )
            )

        # Discard head never gets a prior parameter even when an init > 0 is passed.
        disc = self._make_head(prior_init=3.0, is_play=False, seed=3)
        self.assertIsNone(disc.play_score_prior)
        self.assertNotIn("play_score_prior", disc.state_dict())

        model_kwargs = dict(
            d_model=64,
            nhead=2,
            num_layers=1,
            dim_feedforward=128,
            dropout=0.0,
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            obs_version="v8_physics",
        )
        torch.manual_seed(5)
        legacy_model = BalatroEntityTokenTransformer(**model_kwargs)
        torch.manual_seed(5)
        explicit_zero = BalatroEntityTokenTransformer(
            **model_kwargs, play_score_prior_init=0.0
        )
        torch.manual_seed(5)
        with_prior = BalatroEntityTokenTransformer(
            **model_kwargs, play_score_prior_init=3.0
        )
        self.assertIsNone(legacy_model.play_scorer.play_score_prior)
        self.assertIsNone(explicit_zero.play_scorer.play_score_prior)
        self.assertNotIn("play_scorer.play_score_prior", legacy_model.state_dict())
        self.assertIn("play_scorer.play_score_prior", with_prior.state_dict())
        self.assertEqual(
            set(legacy_model.state_dict().keys()),
            set(explicit_zero.state_dict().keys()),
        )
        self.assertEqual(
            list(legacy_model.state_dict().keys()),
            list(explicit_zero.state_dict().keys()),
        )
        for key, val in legacy_model.state_dict().items():
            self.assertTrue(torch.equal(val, explicit_zero.state_dict()[key]), msg=key)
        # Config round-trip: legacy config defaults to 0.0, explicit value survives.
        self.assertEqual(
            model_kwargs_from_config({"obs_version": "v8_physics"})[
                "play_score_prior_init"
            ],
            0.0,
        )
        self.assertEqual(
            model_kwargs_from_config(
                {"obs_version": "v8_physics", "play_score_prior_init": 3.0}
            )["play_score_prior_init"],
            3.0,
        )
        # Invalid prior values are rejected.
        with self.assertRaises(ValueError):
            SubsetScorerHead(d_model=8, hidden_dim=16, feat_dim=10, is_play=True, play_score_prior_init=-1.0)
        with self.assertRaises(ValueError):
            BalatroEntityTokenTransformer(**model_kwargs, play_score_prior_init=float("nan"))

    def test_update_running_std_welford_and_floor(self) -> None:
        import numpy as np

        from balatro_fsd.training.token_online import update_running_std

        state: dict[str, float] = {}
        std1 = update_running_std(state, np.asarray([1.0, 2.0, 3.0, 4.0]))
        self.assertAlmostEqual(std1, math.sqrt(1.25), places=9)
        self.assertEqual(state["count"], 4.0)
        self.assertAlmostEqual(state["mean"], 2.5, places=9)
        self.assertAlmostEqual(state["std"], math.sqrt(1.25), places=9)

        std2 = update_running_std(state, np.asarray([10.0, 10.0]))
        values = np.asarray([1.0, 2.0, 3.0, 4.0, 10.0, 10.0])
        self.assertEqual(state["count"], 6.0)
        self.assertAlmostEqual(state["mean"], float(values.mean()), places=9)
        self.assertAlmostEqual(std2, float(values.std()), places=9)
        self.assertAlmostEqual(state["std"], float(values.std()), places=9)
        self.assertAlmostEqual(
            state["var"], float(values.var()), places=9
        )

        # Non-finite values are ignored, and the std is floored at min_std.
        state_floor: dict[str, float] = {}
        std_zero = update_running_std(
            state_floor, np.asarray([0.0, np.nan, 0.0, np.inf]), min_std=1e-3
        )
        self.assertEqual(std_zero, 1e-3)
        self.assertEqual(state_floor["count"], 2.0)
        state_empty: dict[str, float] = {}
        self.assertEqual(update_running_std(state_empty, np.asarray([]), min_std=0.05), 0.05)
        self.assertEqual(update_running_std(state_empty, np.asarray([])), 1e-3)

    def test_load_token_checkpoint_missing_prior_key_handling(self) -> None:
        import torch

        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.token_online import (
            load_token_checkpoint,
            save_token_checkpoint,
        )

        cfg = {
            "d_model": 64,
            "nhead": 2,
            "num_layers": 1,
            "dim_feedforward": 128,
            "dropout": 0.0,
            "policy_head_mode": "pointer_v1",
            "enable_subset_scorer": True,
            "obs_version": "v8_physics",
        }
        torch.manual_seed(13)
        legacy = BalatroEntityTokenTransformer(**model_kwargs_from_config(cfg))
        legacy.eval()
        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = Path(tmp) / "legacy_no_prior.pt"
            save_token_checkpoint(legacy_path, legacy, cfg, {}, {})

            # Legacy checkpoint loads strictly without a prior parameter.
            loaded_legacy, _c, _s, _vm, _vs, _o = load_token_checkpoint(
                legacy_path, device="cpu"
            )
            self.assertIsNone(loaded_legacy.play_scorer.play_score_prior)
            self.assertNotIn(
                "play_scorer.play_score_prior", loaded_legacy.state_dict()
            )

            # Missing prior key is tolerated only when the constructed model has one.
            loaded_prior, _c, _s, _vm, _vs, _o = load_token_checkpoint(
                legacy_path, device="cpu", play_score_prior_init=3.5
            )
            self.assertIsNotNone(loaded_prior.play_scorer.play_score_prior)
            self.assertAlmostEqual(
                float(loaded_prior.play_scorer.play_score_prior.item()), 3.5, places=6
            )
            legacy_sd = legacy.state_dict()
            prior_sd = loaded_prior.state_dict()
            for key, val in legacy_sd.items():
                self.assertTrue(torch.equal(val, prior_sd[key]), msg=key)
            self.assertNotIn("play_scorer.play_score_prior", legacy_sd)

            # Unexpected prior key when the model was built without the parameter
            # must still fail strictly (fallback only covers missing keys).
            bad_path = Path(tmp) / "unexpected_prior.pt"
            payload = {
                "config": cfg,
                "state_dict": {
                    **legacy_sd,
                    "play_scorer.play_score_prior": torch.tensor(1.0),
                },
                "stats": {},
                "online_state": {},
            }
            torch.save(payload, bad_path)
            with self.assertRaises(RuntimeError):
                load_token_checkpoint(bad_path, device="cpu")

            # A checkpoint saved with a prior round-trips its learned value.
            torch.manual_seed(13)
            prior_kwargs = dict(model_kwargs_from_config(cfg))
            prior_kwargs["play_score_prior_init"] = 3.5
            prior_model = BalatroEntityTokenTransformer(**prior_kwargs)
            with torch.no_grad():
                prior_model.play_scorer.play_score_prior.fill_(4.25)
            prior_path = Path(tmp) / "with_prior.pt"
            cfg_with_prior = {**cfg, "play_score_prior_init": 3.5}
            save_token_checkpoint(prior_path, prior_model, cfg_with_prior, {}, {})
            reloaded, _c, _s, _vm, _vs, _o = load_token_checkpoint(
                prior_path, device="cpu"
            )
            self.assertAlmostEqual(
                float(reloaded.play_scorer.play_score_prior.item()), 4.25, places=6
            )


if __name__ == "__main__":
    unittest.main()
