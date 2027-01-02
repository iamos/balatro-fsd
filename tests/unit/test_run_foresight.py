"""CPU-only unit tests for ``balatro_fsd.training.run_foresight``."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from balatro_fsd.training.run_foresight import (
    ALL_TARGET_NAMES,
    RUN_FORESIGHT_SCHEMA_VERSION,
    RunForesightHead,
    RunForesightLossWeights,
    compute_run_foresight_targets,
)


class _DummyBackbone285(nn.Module):
    """Lightweight mock backbone exposing a 285-key ``state_dict`` and features."""

    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.proj = nn.Linear(16, d_model)
        # Pad buffer/param count to exactly 285 keys like production v11+V43.
        self.extras = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(283)]
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"features": self.proj(x)}


class TestRunForesightTargets(unittest.TestCase):
    def test_win_and_death_multi_episode_no_leakage(self) -> None:
        """Episode 1 loss must never leak Episode 2's win/econ/boss outcomes."""
        # T=8, N=1: Ep1 = [0..3] loses at ante 2; Ep2 = [4..7] wins at ante 8.
        antes = np.array([[1], [1], [2], [2], [6], [7], [8], [8]], dtype=np.int32)
        rounds = np.array([[1], [3], [4], [6], [16], [19], [22], [24]], dtype=np.int32)
        dones = np.array([[False], [False], [False], [True], [False], [False], [False], [True]])
        rewards = np.array([[0], [0], [0], [0], [0], [0], [0], [1]], dtype=np.float32)
        is_boss = np.array([[False], [True], [False], [True], [False], [False], [False], [True]])
        money = np.array([[4], [10], [12], [5], [20], [26], [30], [35]], dtype=np.float32)
        hands_left = np.array([[4], [4], [4], [1], [4], [4], [4], [2]], dtype=np.int32)
        in_combat = np.array([[True], [True], [True], [True], [True], [True], [True], [True]])
        req_chips = np.full((8, 1), 300.0, dtype=np.float32)

        out = compute_run_foresight_targets(
            antes=antes,
            rounds=rounds,
            dones=dones,
            rewards=rewards,
            is_boss=is_boss,
            money=money,
            hands_left=hands_left,
            in_combat=in_combat,
            required_chips=req_chips,
            econ_horizon_rounds=3,
            econ_interest_threshold=25.0,
            econ_delta_scale=25.0,
        )

        # Episode 1, t=0 (ante=1): reached ante 2 (surv_1=1), did NOT reach 3 or 4.
        self.assertEqual(out.targets["surv_ante_1"][0, 0], 1.0)
        self.assertEqual(out.valid["surv_ante_1"][0, 0], 1.0)
        self.assertEqual(out.targets["surv_ante_2"][0, 0], 0.0)
        self.assertEqual(out.valid["surv_ante_2"][0, 0], 1.0)
        self.assertEqual(out.targets["surv_ante_3"][0, 0], 0.0)
        self.assertEqual(out.valid["surv_ante_3"][0, 0], 1.0)

        # Episode 1 boss clear: t=1 (ante 1 boss) cleared -> 1.0; t=3 (ante 2 boss) died -> 0.0.
        self.assertEqual(out.valid["boss_clear"][0, 0], 0.0)  # non-boss masked out
        self.assertEqual(out.targets["boss_clear"][1, 0], 1.0)
        self.assertEqual(out.valid["boss_clear"][1, 0], 1.0)
        self.assertEqual(out.targets["boss_clear"][3, 0], 0.0)
        self.assertEqual(out.valid["boss_clear"][3, 0], 1.0)

        # Episode 1 econ at t=0: Ep2 has money>=25, must NOT leak into Ep1.
        self.assertEqual(out.targets["econ_interest_25"][0, 0], 0.0)
        self.assertEqual(out.valid["econ_interest_25"][0, 0], 1.0)
        # t=0 (round 1, $4) -> t=2 (round 4, $12): exact +8 / 25 = 0.32
        self.assertAlmostEqual(
            float(out.targets["econ_delta_norm"][0, 0]), 8.0 / 25.0, places=5
        )
        self.assertEqual(out.valid["econ_delta_norm"][0, 0], 1.0)

        # Episode 1 hl1_fatal_risk: only t=3 has hands_left == 1 and it lost.
        self.assertEqual(out.valid["hl1_fatal_risk"][0, 0], 0.0)
        self.assertEqual(out.targets["hl1_fatal_risk"][3, 0], 1.0)
        self.assertEqual(out.valid["hl1_fatal_risk"][3, 0], 1.0)

        # Episode 2 won: all survival targets valid & 1.0; boss clear at t=7 -> 1.0.
        for name in ("surv_ante_1", "surv_ante_2", "surv_ante_3"):
            self.assertEqual(out.targets[name][4, 0], 1.0)
            self.assertEqual(out.valid[name][4, 0], 1.0)
        self.assertEqual(out.targets["boss_clear"][7, 0], 1.0)
        self.assertEqual(out.valid["boss_clear"][7, 0], 1.0)
        # Episode 2 econ at t=4 ($20) reaches $26 at t=5 (round 19 = 16+3).
        self.assertEqual(out.targets["econ_interest_25"][4, 0], 1.0)
        self.assertEqual(out.valid["econ_interest_25"][4, 0], 1.0)
        self.assertAlmostEqual(
            float(out.targets["econ_delta_norm"][4, 0]), 6.0 / 25.0, places=5
        )

    def test_oneshot_kill_with_discard_vs_two_hands(self) -> None:
        """Discard before 1-hand kill counts as oneshot; 2 played hands does not."""
        antes = np.array([[1], [1], [1], [1], [1], [1]], dtype=np.int32)
        rounds = np.array([[1], [1], [2], [2], [3], [3]], dtype=np.int32)
        dones = np.array([[False], [False], [False], [False], [False], [True]])
        rewards = np.zeros((6, 1), dtype=np.float32)
        hands_left = np.array([[4], [4], [4], [3], [1], [1]], dtype=np.int32)
        in_combat = np.array([[True], [True], [True], [True], [True], [True]])

        out = compute_run_foresight_targets(
            antes=antes,
            rounds=rounds,
            dones=dones,
            rewards=rewards,
            hands_left=hands_left,
            in_combat=in_combat,
        )

        # Round 1: t=0 (discard, hands=4), t=1 (play kill, hands=4) -> oneshot=1
        self.assertEqual(out.targets["oneshot_kill"][0, 0], 1.0)
        self.assertEqual(out.targets["oneshot_kill"][1, 0], 1.0)
        self.assertEqual(out.valid["oneshot_kill"][0, 0], 1.0)

        # Round 2: t=2 (hands=4), t=3 (hands=3) -> oneshot=0
        self.assertEqual(out.targets["oneshot_kill"][2, 0], 0.0)
        self.assertEqual(out.targets["oneshot_kill"][3, 0], 0.0)
        self.assertEqual(out.valid["oneshot_kill"][2, 0], 1.0)

        # Round 3: died with hands_left=1 -> oneshot=0, hl1_fatal_risk=1
        self.assertEqual(out.targets["oneshot_kill"][4, 0], 0.0)
        self.assertEqual(out.targets["hl1_fatal_risk"][4, 0], 1.0)
        self.assertEqual(out.valid["hl1_fatal_risk"][4, 0], 1.0)

    def test_hl1_survival_when_blind_cleared(self) -> None:
        antes = np.array([[1], [1]], dtype=np.int32)
        rounds = np.array([[1], [2]], dtype=np.int32)
        dones = np.array([[False], [False]])
        rewards = np.zeros((2, 1), dtype=np.float32)
        hands_left = np.array([[1], [4]], dtype=np.int32)
        in_combat = np.array([[True], [False]])

        out = compute_run_foresight_targets(
            antes=antes,
            rounds=rounds,
            dones=dones,
            rewards=rewards,
            hands_left=hands_left,
            in_combat=in_combat,
        )
        self.assertEqual(out.valid["hl1_fatal_risk"][0, 0], 1.0)
        self.assertEqual(out.targets["hl1_fatal_risk"][0, 0], 0.0)

    def test_truncated_tail_masking_explicit_and_implicit(self) -> None:
        """Truncated episodes mask unresolved future horizons strictly to 0."""
        # Env 0: explicit truncated=True at t=2 (reached ante 2, never reached ante 3).
        # Env 1: implicit rollout horizon cutoff (dones[T-1, 1] == False).
        antes = np.array([[1, 1], [2, 2], [2, 2]], dtype=np.int32)
        rounds = np.array([[1, 1], [4, 4], [6, 6]], dtype=np.int32)
        dones = np.array([[False, False], [False, False], [True, False]])
        truncated = np.array([[False, False], [False, False], [True, False]])
        rewards = np.zeros((3, 2), dtype=np.float32)
        is_boss = np.array([[False, False], [False, False], [True, True]])
        money = np.array([[4, 4], [10, 10], [12, 12]], dtype=np.float32)
        hands_left = np.array([[4, 4], [4, 4], [1, 1]], dtype=np.int32)
        in_combat = np.ones((3, 2), dtype=bool)

        out = compute_run_foresight_targets(
            antes=antes,
            rounds=rounds,
            dones=dones,
            rewards=rewards,
            truncated=truncated,
            money=money,
            is_boss=is_boss,
            hands_left=hands_left,
            in_combat=in_combat,
            econ_horizon_rounds=3,
        )

        for e in (0, 1):
            # Already observed ante 1 -> ante 2 is valid & 1.0
            self.assertEqual(out.targets["surv_ante_1"][0, e], 1.0)
            self.assertEqual(out.valid["surv_ante_1"][0, e], 1.0)
            # Unresolved future antes must be masked to 0
            self.assertEqual(out.valid["surv_ante_2"][0, e], 0.0)
            self.assertEqual(out.valid["surv_ante_3"][0, e], 0.0)
            self.assertEqual(out.valid["surv_ante_1"][2, e], 0.0)
            # Unresolved boss blind at truncation step must be masked
            self.assertEqual(out.valid["boss_clear"][2, e], 0.0)
            # Unresolved econ at t=2 (horizon past cutoff) must be masked
            self.assertEqual(out.valid["econ_interest_25"][2, e], 0.0)
            self.assertEqual(out.valid["econ_delta_norm"][2, e], 0.0)
            # Unresolved combat blind at truncation step must be masked
            self.assertEqual(out.valid["oneshot_kill"][2, e], 0.0)
            self.assertEqual(out.valid["hl1_fatal_risk"][2, e], 0.0)

    def test_econ_delta_clipped_to_unit_interval(self) -> None:
        antes = np.array([[1], [1]], dtype=np.int32)
        rounds = np.array([[1], [3]], dtype=np.int32)
        dones = np.array([[False], [True]])
        rewards = np.zeros((2, 1), dtype=np.float32)
        money = np.array([[0.0], [100.0]], dtype=np.float32)

        out = compute_run_foresight_targets(
            antes=antes,
            rounds=rounds,
            dones=dones,
            rewards=rewards,
            money=money,
            econ_horizon_rounds=2,
            econ_delta_scale=25.0,
        )
        self.assertEqual(out.targets["econ_interest_25"][0, 0], 1.0)
        self.assertEqual(out.targets["econ_delta_norm"][0, 0], 1.0)

    def test_input_validation_errors(self) -> None:
        z1 = np.zeros((2,), dtype=np.int32)
        z2 = np.zeros((2, 2), dtype=np.int32)
        z2_bad = np.zeros((2, 3), dtype=np.int32)
        with self.assertRaises(ValueError):
            compute_run_foresight_targets(
                antes=z1, rounds=z2, dones=z2, rewards=z2  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            compute_run_foresight_targets(
                antes=z2, rounds=z2_bad, dones=z2, rewards=z2
            )
        with self.assertRaises(ValueError):
            compute_run_foresight_targets(
                antes=z2, rounds=z2, dones=z2, rewards=z2, econ_horizon_rounds=0
            )
        with self.assertRaises(ValueError):
            compute_run_foresight_targets(
                antes=z2, rounds=z2, dones=z2, rewards=z2, econ_delta_scale=0.0
            )


class TestRunForesightHead(unittest.TestCase):
    def test_zero_keys_added_and_sidecar_roundtrip(self) -> None:
        backbone = _DummyBackbone285(d_model=256)
        self.assertEqual(len(backbone.state_dict()), 285)
        keys_before = set(backbone.state_dict().keys())

        aux_head = RunForesightHead(d_model=256, hidden_dim=64, detach_input=True)
        x = torch.randn(4, 16)
        feats = backbone(x)["features"]
        preds = aux_head(feats)

        self.assertEqual(set(preds.keys()), set(ALL_TARGET_NAMES))
        self.assertEqual(set(backbone.state_dict().keys()), keys_before)
        self.assertEqual(len(backbone.state_dict()), 285)

        payload = aux_head.sidecar_state_dict()
        self.assertEqual(payload["schema_version"], RUN_FORESIGHT_SCHEMA_VERSION)

        reloaded = RunForesightHead(d_model=256, hidden_dim=64, detach_input=True)
        reloaded.load_sidecar_state_dict(payload)
        for k, v in aux_head.state_dict().items():
            self.assertTrue(torch.equal(v, reloaded.state_dict()[k]))

        with self.assertRaises(ValueError):
            reloaded.load_sidecar_state_dict({"schema_version": "bad", "state_dict": {}})

    def test_detach_and_trunk_grad_scale(self) -> None:
        torch.manual_seed(0)
        targets = {
            name: torch.ones(8, dtype=torch.float32) * (0.2 if name == "econ_delta_norm" else 1.0)
            for name in ALL_TARGET_NAMES
        }
        masks = {name: torch.ones(8, dtype=torch.float32) for name in ALL_TARGET_NAMES}

        # 1) Default detach_input=True blocks backbone gradients.
        f_det = torch.randn(8, 32, requires_grad=True)
        head_det = RunForesightHead(d_model=32, hidden_dim=16, detach_input=True)
        loss_det, _ = head_det.compute_loss(f_det, targets, masks)
        loss_det.backward()
        self.assertIsNone(f_det.grad)

        # 2) detach_input=False with trunk_grad_scale=0.0 also blocks gradients.
        f_zero = torch.randn(8, 32, requires_grad=True)
        head_zero = RunForesightHead(
            d_model=32, hidden_dim=16, detach_input=False, trunk_grad_scale=0.0
        )
        head_zero.load_state_dict(head_det.state_dict())
        loss_zero, _ = head_zero.compute_loss(f_zero, targets, masks)
        loss_zero.backward()
        self.assertIsNone(f_zero.grad)

        # 3) trunk_grad_scale=0.25 scales backbone gradient by exactly 0.25x.
        base_f = torch.randn(8, 32)
        f_full = base_f.clone().requires_grad_(True)
        head_full = RunForesightHead(
            d_model=32, hidden_dim=16, detach_input=False, trunk_grad_scale=1.0
        )
        head_full.load_state_dict(head_det.state_dict())
        loss_full, _ = head_full.compute_loss(f_full, targets, masks)
        loss_full.backward()

        f_scaled = base_f.clone().requires_grad_(True)
        head_scaled = RunForesightHead(
            d_model=32, hidden_dim=16, detach_input=False, trunk_grad_scale=0.25
        )
        head_scaled.load_state_dict(head_det.state_dict())
        loss_scaled, _ = head_scaled.compute_loss(f_scaled, targets, masks)
        loss_scaled.backward()

        assert f_full.grad is not None and f_scaled.grad is not None
        self.assertTrue(torch.allclose(loss_full, loss_scaled, atol=1e-7))
        self.assertTrue(torch.allclose(f_scaled.grad, f_full.grad * 0.25, atol=1e-6))

    def test_fp32_stability_bf16_fp16_nan_and_empty_masks(self) -> None:
        head = RunForesightHead(d_model=32, hidden_dim=16)

        for dtype in (torch.bfloat16, torch.float16):
            feats = torch.randn(6, 32, dtype=dtype)
            targets = {name: torch.zeros(6, dtype=dtype) for name in ALL_TARGET_NAMES}
            masks = {name: torch.ones(6, dtype=dtype) for name in ALL_TARGET_NAMES}
            loss, metrics = head.compute_loss(feats, targets, masks)
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(loss).item()))
            self.assertTrue(np.isfinite(metrics["aux_total_loss"]))
            loss.backward()
            for p in head.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
            head.zero_grad(set_to_none=True)

        # All-masked batch returns finite 0.0 preserving backward safety.
        feats = torch.randn(4, 32)
        nan_targets = {name: torch.full((4,), float("nan")) for name in ALL_TARGET_NAMES}
        zero_masks = {name: torch.zeros(4) for name in ALL_TARGET_NAMES}
        loss_zero, metrics_zero = head.compute_loss(feats, nan_targets, zero_masks)
        self.assertEqual(loss_zero.dtype, torch.float32)
        self.assertEqual(float(loss_zero.item()), 0.0)
        self.assertEqual(metrics_zero["aux_total_loss"], 0.0)
        loss_zero.backward()

        # Empty batch (B=0) safety.
        empty_feats = torch.zeros((0, 32))
        empty_targets = {name: torch.zeros((0,)) for name in ALL_TARGET_NAMES}
        empty_masks = {name: torch.zeros((0,)) for name in ALL_TARGET_NAMES}
        loss_empty, _ = head.compute_loss(empty_feats, empty_targets, empty_masks)
        self.assertEqual(loss_empty.dtype, torch.float32)
        self.assertEqual(float(loss_empty.item()), 0.0)
        loss_empty.backward()

    def test_concise_trainer_integration_pattern(self) -> None:
        """End-to-end check mirroring the <=30 line docstring snippet."""
        backbone = _DummyBackbone285(d_model=64)
        aux_head = RunForesightHead(d_model=64, hidden_dim=32, detach_input=True)
        aux_opt = torch.optim.AdamW(aux_head.parameters(), lr=3e-4)
        aux_weights = RunForesightLossWeights()

        n_envs, steps = 2, 4
        antes_nt = np.array([[1, 1, 2, 2], [1, 1, 1, 2]], dtype=np.int32)
        rounds_nt = np.array([[1, 2, 4, 5], [1, 2, 3, 4]], dtype=np.int32)
        dones_nt = np.array([[False, False, False, True], [False, False, False, True]])
        rewards_nt = np.array([[0, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
        money_nt = np.array([[4, 10, 15, 18], [4, 20, 27, 35]], dtype=np.float32)
        boss_nt = np.array([[False, False, False, True], [False, False, True, False]])
        hands_nt = np.array([[4, 4, 4, 1], [4, 4, 2, 4]], dtype=np.int32)

        aux_targets = compute_run_foresight_targets(
            antes=antes_nt.T,
            rounds=rounds_nt.T,
            dones=dones_nt.T,
            rewards=rewards_nt.T,
            money=money_nt.T,
            is_boss=boss_nt.T,
            hands_left=hands_nt.T,
        )
        t_flat, v_flat = aux_targets.to_torch_flat()
        obs = torch.randn(n_envs * steps, 16)
        out = backbone(obs)
        aux_opt.zero_grad(set_to_none=True)
        aux_loss, aux_metrics = aux_head.compute_loss(
            out["features"], t_flat, v_flat, weights=aux_weights
        )
        aux_loss.backward()
        aux_opt.step()

        self.assertEqual(aux_loss.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(aux_loss).item()))
        self.assertGreater(aux_metrics["aux_active_weight"], 0.0)
        # Base backbone stayed strictly untouched in detached mode.
        self.assertIsNone(backbone.proj.weight.grad)


if __name__ == "__main__":
    unittest.main()
