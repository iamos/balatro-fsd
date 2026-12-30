"""CPU-only unit tests for TimeLimit.truncated pre-reset entity-token capture and GAE bootstrap."""

from __future__ import annotations

import types
import unittest

import numpy as np
import torch
import torch.nn as nn

from balatro_fsd.training import native_collector as nc
from balatro_fsd.training.obs_versions import (
    ENTITY_SLOTS,
    TOKEN_SEQ_LEN,
    global_token_dim_for_version,
    group_flat_dim_for_version,
)
from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, PHYSICS_SUMMARY_DIM
from balatro_fsd.training.token_model import PRIV_DIM


def _make_fake_buffer(
    *,
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    truncated: np.ndarray | None = None,
    truncated_values: np.ndarray | None = None,
) -> types.SimpleNamespace:
    buf = types.SimpleNamespace(
        size=int(rewards.shape[0]),
        rewards=np.asarray(rewards, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        dones=np.asarray(dones, dtype=bool),
        phase_idx=np.zeros(rewards.shape[0], dtype=np.int64),
    )
    if truncated is not None:
        buf.truncated = np.asarray(truncated, dtype=bool)
    if truncated_values is not None:
        buf.truncated_values = np.asarray(truncated_values, dtype=np.float32)
    return buf


def _make_rust_terminal_token_payload(
    *,
    obs_version: str = "v8_physics",
    seed: int = 0,
    include_privileged: bool = True,
    as_bytearray: bool = True,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Build a raw-byte dict matching ``crates/balatro-py/src/buf.rs`` layout."""
    rng = np.random.default_rng(seed)
    g_dim = global_token_dim_for_version(obs_version)
    grp_dim = group_flat_dim_for_version(obs_version)
    g_arr = rng.standard_normal(g_dim).astype(np.float32)
    grp_arr = rng.standard_normal(grp_dim).astype(np.float32)
    cat_arr = rng.integers(0, 16, size=(ENTITY_SLOTS, NUM_CAT_FIELDS), dtype=np.int64)
    pad_arr = rng.integers(0, 2, size=(TOKEN_SEQ_LEN,), dtype=np.uint8)
    pad_arr[0] = 0
    phys_arr = rng.standard_normal(PHYSICS_SUMMARY_DIM).astype(np.float32)
    priv_arr = rng.standard_normal(PRIV_DIM).astype(np.float32)

    pack = bytearray if as_bytearray else bytes
    payload: dict[str, object] = {
        "obs_version": obs_version,
        "global_dim": g_dim,
        "group_flat_dim": grp_dim,
        "global": pack(g_arr.tobytes()),
        "group_feats": pack(grp_arr.tobytes()),
        "cat_ids": pack(cat_arr.tobytes()),
        "pad_mask": pack(pad_arr.tobytes()),
        "physics_summary": pack(phys_arr.tobytes()),
    }
    raw: dict[str, np.ndarray] = {
        "global": g_arr,
        "group_feats": grp_arr,
        "cat_ids": cat_arr,
        "pad_mask": pad_arr,
        "physics_summary": phys_arr,
    }
    if include_privileged:
        payload["privileged"] = pack(priv_arr.tobytes())
        raw["privileged"] = priv_arr
    return payload, raw


class _StubCriticModel(nn.Module):
    def __init__(self, *, dual: bool = False, policy_head_mode: str = "pointer_v1") -> None:
        super().__init__()
        self.dual = dual
        self.policy_head_mode = policy_head_mode
        self.use_bf16_autocast = True
        self.last_call: dict[str, object] | None = None

    def forward(
        self,
        g: torch.Tensor,
        groups: list[torch.Tensor],
        cats: torch.Tensor,
        pad: torch.Tensor,
        *,
        privileged: torch.Tensor | None = None,
        compute_aux_heads: bool = True,
        compute_pointer_entity: bool = True,
        physics_summary: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        assert not self.training, "critic eval forward must run in eval() mode"
        assert not self.use_bf16_autocast, "critic eval forward must force fp32"
        self.last_call = {
            "g_shape": tuple(g.shape),
            "n_groups": len(groups),
            "cats_shape": tuple(cats.shape),
            "pad_shape": tuple(pad.shape),
            "has_privileged": privileged is not None,
            "compute_aux_heads": compute_aux_heads,
            "compute_pointer_entity": compute_pointer_entity,
            "has_physics_summary": physics_summary is not None,
        }
        base = g[:, 0].float()
        if physics_summary is not None:
            base = base + 0.5 * physics_summary[:, 0].float()
        if privileged is not None:
            priv_val = base + 10.0 + privileged[:, 0].float()
            out: dict[str, torch.Tensor] = {"value": priv_val}
            if self.dual:
                out["value_pub"] = base - 1.0
            return out
        out = {"value": base}
        if self.dual:
            out["value_pub"] = base - 1.0
        return out


class TestTimeLimitTruncatedBootstrap(unittest.TestCase):
    def test_zero_ulp_identical_when_no_truncations(self) -> None:
        rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        values = np.array([0.5, 0.6, 0.7, 0.2, 0.3, 0.4], dtype=np.float32)
        dones = np.array([False, True, False, False, False, True], dtype=bool)
        truncated = np.zeros_like(dones)
        boot = np.array([0.9, 0.8], dtype=np.float32)

        buf_base = _make_fake_buffer(rewards=rewards, values=values, dones=dones, truncated=truncated)
        buf_with_tv = _make_fake_buffer(
            rewards=rewards,
            values=values,
            dones=dones,
            truncated=truncated,
            truncated_values=np.array([99.0, 99.0, 99.0, 99.0, 99.0, 99.0], dtype=np.float32),
        )

        adv0, ret0, _ = nc.finalize_rollout_gae(
            buf_base,
            n_envs=2,
            steps_per_env=3,
            bootstrap=boot,
            gamma=0.99,
            gae_lambda=0.95,
        )
        adv1, ret1, _ = nc.finalize_rollout_gae(
            buf_with_tv,
            n_envs=2,
            steps_per_env=3,
            bootstrap=boot,
            gamma=0.99,
            gae_lambda=0.95,
        )
        self.assertEqual(adv0.tobytes(), adv1.tobytes())
        self.assertEqual(ret0.tobytes(), ret1.tobytes())

    def test_truncated_bootstraps_prerest_value_and_cuts_gae_recursion(self) -> None:
        gamma = 0.9
        lam = 0.8
        # Env 0: t=0 normal, t=1 TimeLimit.truncated (post-reset t=2 has value 10.0,
        # true pre-reset final value is 2.5), t=2 new episode step.
        # Env 1: t=0 normal, t=1 normal, t=2 TimeLimit.truncated at rollout tail
        # (tail boot is 7.0, true pre-reset final value is 3.25).
        rewards = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        values = np.array([1.0, 1.5, 10.0, 0.5, 0.6, 0.7], dtype=np.float32)
        dones = np.array([False, True, False, False, False, True], dtype=bool)
        truncated = np.array([False, True, False, False, False, True], dtype=bool)
        trunc_vals = np.array([np.nan, 2.5, np.nan, np.nan, np.nan, 3.25], dtype=np.float32)
        boot = np.array([5.0, 7.0], dtype=np.float32)

        buf = _make_fake_buffer(
            rewards=rewards,
            values=values,
            dones=dones,
            truncated=truncated,
            truncated_values=trunc_vals,
        )
        adv, ret, _ = nc.finalize_rollout_gae(
            buf,
            n_envs=2,
            steps_per_env=3,
            bootstrap=boot,
            gamma=gamma,
            gae_lambda=lam,
        )

        # Env 0, t=2 (new episode tail): uses boot[0]=5.0
        exp_adv_0_2 = 0.3 + gamma * 5.0 - 10.0
        # Env 0, t=1 (truncated): MUST bootstrap 2.5 (NOT 10.0), and MUST NOT carry t=2 GAE
        exp_adv_0_1 = 0.2 + gamma * 2.5 - 1.5
        # Env 0, t=0: carries t=1 GAE
        exp_adv_0_0 = (0.1 + gamma * 1.5 - 1.0) + gamma * lam * exp_adv_0_1

        # Env 1, t=2 (truncated at tail): MUST bootstrap 3.25 (NOT boot[1]=7.0)
        exp_adv_1_2 = 0.6 + gamma * 3.25 - 0.7
        exp_adv_1_1 = (0.5 + gamma * 0.7 - 0.6) + gamma * lam * exp_adv_1_2
        exp_adv_1_0 = (0.4 + gamma * 0.6 - 0.5) + gamma * lam * exp_adv_1_1

        expected_adv = np.array(
            [exp_adv_0_0, exp_adv_0_1, exp_adv_0_2, exp_adv_1_0, exp_adv_1_1, exp_adv_1_2],
            dtype=np.float32,
        )
        np.testing.assert_allclose(adv, expected_adv, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(ret, expected_adv + values, rtol=0.0, atol=1e-6)

    def test_true_terminal_bootstraps_zero_and_nan_trunc_falls_back(self) -> None:
        gamma = 0.9
        lam = 0.5
        # Env 0: t=0 true terminal (done=True, truncated=False) even with finite trunc_val=99.0
        #        t=1 truncated with NaN trunc_val -> falls back to post-reset t=2 value=4.0
        rewards = np.array([1.0, 0.2, 0.0], dtype=np.float32)
        values = np.array([0.8, 0.5, 4.0], dtype=np.float32)
        dones = np.array([True, True, False], dtype=bool)
        truncated = np.array([False, True, False], dtype=bool)
        trunc_vals = np.array([99.0, np.nan, np.nan], dtype=np.float32)
        boot = np.array([6.0], dtype=np.float32)

        buf = _make_fake_buffer(
            rewards=rewards,
            values=values,
            dones=dones,
            truncated=truncated,
            truncated_values=trunc_vals,
        )
        adv, _, _ = nc.finalize_rollout_gae(
            buf,
            n_envs=1,
            steps_per_env=3,
            bootstrap=boot,
            gamma=gamma,
            gae_lambda=lam,
        )
        exp_0 = 1.0 + gamma * 0.0 - 0.8
        exp_1 = 0.2 + gamma * 4.0 - 0.5
        exp_2 = 0.0 + gamma * 6.0 - 4.0
        np.testing.assert_allclose(
            adv, np.array([exp_0, exp_1, exp_2], dtype=np.float32), rtol=0.0, atol=1e-6
        )

    def test_decode_terminal_token_batch_matches_rust_buf_layout(self) -> None:
        p0, r0 = _make_rust_terminal_token_payload(
            obs_version="v8_physics", seed=1, include_privileged=True, as_bytearray=True
        )
        p1, r1 = _make_rust_terminal_token_payload(
            obs_version="v8_physics", seed=2, include_privileged=True, as_bytearray=False
        )
        g, grp, cat, pad, phys, priv, ver = nc._decode_terminal_token_batch(
            [p0, p1], obs_version="v8_physics"
        )
        self.assertEqual(ver, "v8_physics")
        self.assertEqual(g.dtype, np.float32)
        self.assertEqual(grp.dtype, np.float32)
        self.assertEqual(cat.dtype, np.int64)
        self.assertEqual(pad.dtype, np.uint8)
        self.assertEqual(phys.dtype, np.float32)
        assert priv is not None
        self.assertEqual(priv.dtype, np.float32)

        np.testing.assert_array_equal(g, np.stack([r0["global"], r1["global"]], axis=0))
        np.testing.assert_array_equal(
            grp, np.stack([r0["group_feats"], r1["group_feats"]], axis=0)
        )
        np.testing.assert_array_equal(cat, np.stack([r0["cat_ids"], r1["cat_ids"]], axis=0))
        np.testing.assert_array_equal(pad, np.stack([r0["pad_mask"], r1["pad_mask"]], axis=0))
        np.testing.assert_array_equal(
            phys, np.stack([r0["physics_summary"], r1["physics_summary"]], axis=0)
        )
        np.testing.assert_array_equal(
            priv, np.stack([r0["privileged"], r1["privileged"]], axis=0)
        )

        # Missing privileged on any row drops batch privileged cleanly to None.
        p_nopriv, _ = _make_rust_terminal_token_payload(
            obs_version="v8_physics", seed=3, include_privileged=False
        )
        _, _, _, _, _, priv_none, _ = nc._decode_terminal_token_batch(
            [p0, p_nopriv], obs_version="v8_physics"
        )
        self.assertIsNone(priv_none)

        # Mixed versions or wrong dims must fail loudly.
        p_v7, _ = _make_rust_terminal_token_payload(obs_version="v7", seed=4)
        with self.assertRaises(ValueError):
            nc._decode_terminal_token_batch([p0, p_v7], obs_version="v8_physics")
        bad = dict(p0)
        bad["global_dim"] = 999
        with self.assertRaises(ValueError):
            nc._decode_terminal_token_batch([bad], obs_version="v8_physics")

    def test_evaluate_truncated_token_values_public_vs_priv_and_fp32_restore(self) -> None:
        p0, r0 = _make_rust_terminal_token_payload(
            obs_version="v8_physics", seed=10, include_privileged=True
        )
        p1, r1 = _make_rust_terminal_token_payload(
            obs_version="v8_physics", seed=11, include_privileged=True
        )
        captures = [(1, p0), (4, p1)]

        model = _StubCriticModel(dual=True)
        model.train()
        vals_pub = nc._evaluate_truncated_token_values(
            model=model,
            captures=captures,
            total_steps=6,
            device=torch.device("cpu"),
            obs_version="v8_physics",
            use_priv=True,
            public_value_bootstrap=True,
            model_use_skip=True,
        )
        self.assertTrue(model.training, "training flag must be restored")
        self.assertTrue(model.use_bf16_autocast, "bf16 flag must be restored")
        assert model.last_call is not None
        self.assertFalse(model.last_call["has_privileged"])
        self.assertTrue(model.last_call["has_physics_summary"])
        self.assertFalse(model.last_call["compute_pointer_entity"])
        self.assertTrue(np.isnan(vals_pub[[0, 2, 3, 5]]).all())
        expected_pub = np.array(
            [
                r0["global"][0] + 0.5 * r0["physics_summary"][0] - 1.0,
                r1["global"][0] + 0.5 * r1["physics_summary"][0] - 1.0,
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(vals_pub[[1, 4]], expected_pub, rtol=0.0, atol=1e-6)

        vals_priv = nc._evaluate_truncated_token_values(
            model=model,
            captures=captures,
            total_steps=6,
            device=torch.device("cpu"),
            obs_version="v8_physics",
            use_priv=True,
            public_value_bootstrap=False,
            model_use_skip=False,
        )
        assert model.last_call is not None
        self.assertTrue(model.last_call["has_privileged"])
        self.assertFalse(model.last_call["has_physics_summary"])
        expected_priv = np.array(
            [
                r0["global"][0] + 10.0 + r0["privileged"][0],
                r1["global"][0] + 10.0 + r1["privileged"][0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(vals_priv[[1, 4]], expected_priv, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
