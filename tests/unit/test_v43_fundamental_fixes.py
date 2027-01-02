"""Unit tests for v43 structural upgrades and end-to-end TimeLimit.truncated GAE fix."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from balatro_fsd.training.checkpoint import load_token_checkpoint
from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays
from balatro_fsd.training.ppo_trainer import _classify_param_module
from balatro_fsd.training.rollout_buffer import TokenRolloutBuffer
from balatro_fsd.training.token_model import (
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    OBS_VERSION_V11,
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_H3,
    TOKEN_GROUPS,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
    obs_layout_for_version,
)


def _make_dummy_inputs(
    *,
    obs_version: str = OBS_VERSION_V11,
    batch_size: int = 2,
    physics_dim: int = PHYSICS_SUMMARY_DIM,
    seed: int = 7,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    layout = obs_layout_for_version(obs_version)
    global_feats = torch.randn(batch_size, layout.global_token_dim, generator=g)
    # Row 0 = combat (SelectingHand, phase_idx=1), Row 1 = shop (phase_idx=3)
    global_feats[:, :6] = 0.0
    global_feats[0, 1] = 1.0
    if batch_size > 1:
        global_feats[1, 3] = 1.0
    group_feats = [
        torch.randn(batch_size, GROUP_MAX_SLOTS[name], layout.group_dims[name], generator=g)
        for name in TOKEN_GROUPS
    ]
    cat_ids = torch.zeros(
        batch_size,
        sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS),
        NUM_CAT_FIELDS,
        dtype=torch.long,
    )
    pad_mask = torch.zeros(
        batch_size,
        1 + sum(GROUP_MAX_SLOTS[name] for name in TOKEN_GROUPS),
        dtype=torch.bool,
    )
    phys = torch.randn(batch_size, physics_dim, generator=g)
    return global_feats, group_feats, cat_ids, pad_mask, phys


def _build_v42_v43_model(**overrides: object) -> BalatroEntityTokenTransformer:
    kwargs: dict[str, object] = {
        "d_model": 256,
        "nhead": 4,
        "num_layers": 4,
        "dim_feedforward": 1024,
        "dropout": 0.0,
        "obs_version": OBS_VERSION_V11,
        "policy_head_mode": "pointer_v1",
        "use_split_phase_heads": True,
        "use_physics_skip": True,
        "physics_skip_dim": PHYSICS_SUMMARY_DIM,
        "physics_summary_version": PHYSICS_SUMMARY_VERSION_H3,
        "separate_physics_skip_heads": True,
        "use_nonlinear_physics_skip": True,
        "use_context_conditioned_physics_skip": True,
        "use_p_win_head": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "critic_vmin": -0.1,
        "critic_vmax": 1.0,
        "use_v42_layer_fused_pma": True,
        "v42_readout_mode": "replace",
        "v42_pma_pol_queries": 4,
        "v42_pma_val_queries": 4,
        "enable_subset_scorer": True,
    }
    kwargs.update(overrides)
    torch.manual_seed(42)
    return BalatroEntityTokenTransformer(**kwargs)


class TestTimeLimitTruncatedGaeFix(unittest.TestCase):
    def test_finalize_rollout_gae_arrays_uses_truncated_values_not_next_episode(self) -> None:
        # 1 env, 3 steps:
        # t=0: truncated interior step (done=True, truncated=True), pre-reset V=0.77
        # t=1: post-reset episode start with huge V=99.0 (must NEVER leak into t=0)
        # t=2: truncated tail step (done=True, truncated=True), pre-reset V=0.33, boot=88.0
        rewards = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        values = np.array([0.5, 99.0, 0.4], dtype=np.float32)
        dones = np.array([True, False, True], dtype=bool)
        truncated = np.array([True, False, True], dtype=bool)
        truncated_values = np.array([0.77, 0.0, 0.33], dtype=np.float32)
        truncated_values_valid = np.array([True, False, True], dtype=bool)
        gamma = 0.99
        lam = 0.95

        adv, ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=rewards,
            values_baseline=values,
            dones=dones,
            truncated=truncated,
            truncated_values=truncated_values,
            truncated_values_valid=truncated_values_valid,
            n_envs=1,
            steps_per_env=3,
            bootstrap=np.array([88.0], dtype=np.float32),
            gamma=gamma,
            gae_lambda=lam,
        )
        # t=0 cuts episode recursion (done=True), bootstraps with 0.77
        expected_adv0 = (0.1 + gamma * 0.77) - 0.5
        # t=2 cuts episode recursion (tail), bootstraps with 0.33
        expected_adv2 = (0.3 + gamma * 0.33) - 0.4
        self.assertAlmostEqual(float(adv[0]), expected_adv0, places=5)
        self.assertAlmostEqual(float(adv[2]), expected_adv2, places=5)
        self.assertAlmostEqual(float(ret[0]), expected_adv0 + 0.5, places=5)
        self.assertAlmostEqual(float(ret[2]), expected_adv2 + 0.4, places=5)
        # Invalid row falls back safely to tail bootstrap when valid flag is False
        adv_invalid, _, _ = finalize_rollout_gae_arrays(
            rewards_raw=rewards,
            values_baseline=values,
            dones=dones,
            truncated=truncated,
            truncated_values=truncated_values,
            truncated_values_valid=np.array([False, False, False], dtype=bool),
            n_envs=1,
            steps_per_env=3,
            bootstrap=np.array([88.0], dtype=np.float32),
            gamma=gamma,
            gae_lambda=lam,
        )
        self.assertAlmostEqual(float(adv_invalid[0]), (0.1 + gamma * 99.0) - 0.5, places=4)
        self.assertAlmostEqual(float(adv_invalid[2]), (0.3 + gamma * 88.0) - 0.4, places=4)

    def test_rollout_buffer_truncated_values_alloc_and_reset(self) -> None:
        buf = TokenRolloutBuffer(capacity=4, enable_subset_scorer=False)
        self.assertEqual(buf.truncated_values.shape, (4,))
        self.assertEqual(buf.truncated_values_valid.shape, (4,))
        buf.truncated_values[1] = 0.65
        buf.truncated_values_valid[1] = True
        buf.zero_in_place()
        self.assertEqual(float(buf.truncated_values[1]), 0.0)
        self.assertFalse(bool(buf.truncated_values_valid[1]))


class TestV43FundamentalModelUpgrades(unittest.TestCase):
    def test_legacy_scalar_state_dict_key_count_preserved(self) -> None:
        m0 = BalatroEntityTokenTransformer(
            num_layers=4,
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=0.0,
            critic_mode="hl_gauss",
        )
        m1 = BalatroEntityTokenTransformer(
            num_layers=4,
            d_model=256,
            nhead=4,
            dim_feedforward=1024,
            obs_version="v9_all_deck",
            policy_head_mode="pointer_v1",
            enable_subset_scorer=True,
            play_score_prior_init=0.5,
            critic_mode="hl_gauss",
        )
        self.assertEqual(len(m0.state_dict()), 165)
        self.assertEqual(len(m1.state_dict()), 166)

    def test_val_l3_grad_scale_zero_isolates_l3_from_critic_only(self) -> None:
        g, groups, cats, pad, phys = _make_dummy_inputs()
        m_base = _build_v42_v43_model(v43_val_l3_grad_scale=1.0)
        m_iso = _build_v42_v43_model(v43_val_l3_grad_scale=0.0)
        m_iso.load_state_dict(m_base.state_dict(), strict=True)
        m_base.eval()
        m_iso.eval()

        with torch.no_grad():
            out_b = m_base(g, groups, cats, pad, physics_summary=phys)
            out_i = m_iso(g, groups, cats, pad, physics_summary=phys)
        self.assertEqual((out_b["policy_logits"] - out_i["policy_logits"]).abs().max().item(), 0.0)
        self.assertEqual((out_b["value"] - out_i["value"]).abs().max().item(), 0.0)

        # Critic + p_win backward MUST yield exact 0.0 gradient on encoder.layers[3]
        m_iso.zero_grad(set_to_none=True)
        out = m_iso(g, groups, cats, pad, physics_summary=phys)
        critic_loss = out["value"].sum() + out["p_win_calib_logit"].sum()
        critic_loss.backward()
        l3_grads = [
            p.grad.abs().max().item()
            for p in m_iso.encoder.layers[3].parameters()
            if p.grad is not None
        ]
        self.assertEqual(l3_grads, [], "Expected zero gradient on L3 from critic+p_win")
        l2_grad_norm = sum(
            float(p.grad.abs().sum().item())
            for p in m_iso.encoder.layers[2].parameters()
            if p.grad is not None
        )
        self.assertGreater(l2_grad_norm, 0.0)

        # Policy backward MUST still flow into encoder.layers[3]
        m_iso.zero_grad(set_to_none=True)
        out = m_iso(g, groups, cats, pad, physics_summary=phys)
        out["policy_logits"].sum().backward()
        l3_pol_grad = sum(
            float(p.grad.abs().sum().item())
            for p in m_iso.encoder.layers[3].parameters()
            if p.grad is not None
        )
        self.assertGreater(l3_pol_grad, 0.0)

    def test_phase_routed_pma_shop_queries_zero_ulp_on_combat_rows(self) -> None:
        g, groups, cats, pad, phys = _make_dummy_inputs(batch_size=2)
        model = _build_v42_v43_model(use_v43_phase_routed_pma=True)
        model.eval()
        with torch.no_grad():
            out_before = model(g, groups, cats, pad, physics_summary=phys)
            model.v43_pol_pma_queries_shop.add_(0.5)
            out_after = model(g, groups, cats, pad, physics_summary=phys)

        # Row 0 is combat (phase 1) -> must be 0-ULP invariant to shop query change
        combat_diff = (
            (out_after["policy_logits"][0] - out_before["policy_logits"][0]).abs().max().item()
        )
        shop_diff = (
            (out_after["policy_logits"][1] - out_before["policy_logits"][1]).abs().max().item()
        )
        self.assertEqual(combat_diff, 0.0)
        self.assertGreater(shop_diff, 0.0)

    def test_combat_macro_gate_zero_init_and_phase_isolation(self) -> None:
        g, groups, cats, pad, phys = _make_dummy_inputs(batch_size=2)
        m_base = _build_v42_v43_model(use_v43_combat_macro_gate=False)
        m_gate = _build_v42_v43_model(use_v43_combat_macro_gate=True)
        m_gate.load_state_dict(m_base.state_dict(), strict=False)
        m_base.eval()
        m_gate.eval()
        with torch.no_grad():
            out_b = m_base(g, groups, cats, pad, physics_summary=phys)
            out_g0 = m_gate(g, groups, cats, pad, physics_summary=phys)
        self.assertEqual((out_b["policy_logits"] - out_g0["policy_logits"]).abs().max().item(), 0.0)

        with torch.no_grad():
            m_gate.v43_combat_macro_gate[-1].weight.fill_(0.1)
            out_g1 = m_gate(g, groups, cats, pad, physics_summary=phys)
        combat_diff = (out_g1["policy_logits"][0] - out_g0["policy_logits"][0]).abs().max().item()
        shop_diff = (out_g1["policy_logits"][1] - out_g0["policy_logits"][1]).abs().max().item()
        self.assertGreater(combat_diff, 0.0)
        self.assertEqual(shop_diff, 0.0)

        # Param module classification
        self.assertEqual(_classify_param_module("v43_pol_pma_queries_shop"), "readout")
        self.assertEqual(_classify_param_module("v43_combat_macro_gate.3.weight"), "macro_head")
        self.assertEqual(_classify_param_module("v43_combat_macro_gate_scale"), "macro_head")

    def test_checkpoint_roundtrip_and_warmstart_upgrade(self) -> None:
        base = _build_v42_v43_model()
        base_cfg = {
            "d_model": 256,
            "nhead": 4,
            "num_layers": 4,
            "dim_feedforward": 1024,
            "obs_version": OBS_VERSION_V11,
            "policy_head_mode": "pointer_v1",
            "use_split_phase_heads": True,
            "use_physics_skip": True,
            "physics_skip_dim": PHYSICS_SUMMARY_DIM,
            "physics_summary_version": PHYSICS_SUMMARY_VERSION_H3,
            "separate_physics_skip_heads": True,
            "use_nonlinear_physics_skip": True,
            "use_context_conditioned_physics_skip": True,
            "use_p_win_head": True,
            "critic_mode": "hl_gauss",
            "critic_num_bins": 51,
            "critic_vmin": -0.1,
            "critic_vmax": 1.0,
            "use_v42_layer_fused_pma": True,
            "v42_readout_mode": "replace",
            "v42_pma_pol_queries": 4,
            "v42_pma_val_queries": 4,
            "enable_subset_scorer": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            v42_path = Path(tmp) / "v42.pt"
            torch.save({"state_dict": base.state_dict(), "config": base_cfg}, v42_path)
            upgraded, up_cfg, *_ = load_token_checkpoint(
                v42_path,
                device=torch.device("cpu"),
                v43_val_l3_grad_scale=0.0,
                use_v43_phase_routed_pma=True,
                use_v43_combat_macro_gate=True,
            )
            self.assertEqual(upgraded.v43_val_l3_grad_scale, 0.0)
            self.assertTrue(upgraded.use_v43_phase_routed_pma)
            self.assertTrue(upgraded.use_v43_combat_macro_gate)
            kw = model_kwargs_from_config(up_cfg)
            self.assertEqual(kw["v43_val_l3_grad_scale"], 0.0)
            self.assertTrue(kw["use_v43_phase_routed_pma"])
            self.assertTrue(kw["use_v43_combat_macro_gate"])

            v43_path = Path(tmp) / "v43.pt"
            torch.save({"state_dict": upgraded.state_dict(), "config": up_cfg}, v43_path)
            reloaded, _, *_ = load_token_checkpoint(v43_path, device=torch.device("cpu"))
            self.assertEqual(reloaded.v43_val_l3_grad_scale, 0.0)
            self.assertTrue(reloaded.use_v43_phase_routed_pma)
            self.assertTrue(reloaded.use_v43_combat_macro_gate)


if __name__ == "__main__":
    unittest.main()
