"""CPU-only tests for reusing collector-computed public V_pub as GAE baseline."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from multiprocessing import get_context, shared_memory
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_value_pub_reuse_test",
        REPO_ROOT / "scripts" / "train_token_ppo.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_dual_model(*, seed: int = 7):
    from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

    torch.manual_seed(seed)
    model = BalatroEntityTokenTransformer(
        d_model=32,
        nhead=1,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        obs_version="v7",
        policy_head_mode="pointer_v1",
        enable_subset_scorer=True,
        use_split_phase_heads=True,
        use_dual_privileged_critic=True,
        critic_mode="scalar",
        use_bf16_autocast=False,
    )
    with torch.no_grad():
        model.value_head_priv_combat.weight[:, model.head_in_dim :].fill_(0.5)
        model.value_head_priv_shop.weight[:, model.head_in_dim :].fill_(-0.5)
    model.eval()
    return model


def _make_legacy_privileged_model(*, seed: int = 3):
    from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

    torch.manual_seed(seed)
    model = BalatroEntityTokenTransformer(
        d_model=32,
        nhead=1,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        obs_version="v7",
        policy_head_mode="phase_multi",
        use_bf16_autocast=False,
        use_privileged_critic=True,
    )
    with torch.no_grad():
        model.critic_mlp.residual[-1].weight.normal_(0.0, 1.0)
    model.eval()
    return model


def _collect_native(
    *,
    model,
    dual: bool = True,
    capture_value_pub: bool = True,
    public_value_bootstrap: bool = True,
    seed_prefix: str = "VALUE_PUB_REUSE_TEST_",
    n_envs: int = 1,
    rollout_steps: int = 2,
    max_steps: int = 2,
    generator_seed: int = 13,
):
    from balatro_fsd.training.native_collector import (
        NativeTokenRolloutState,
        collect_rollout_native,
    )

    state = NativeTokenRolloutState(
        n_envs=n_envs,
        n_threads=1,
        stake=1,
        seed_prefix=seed_prefix,
        max_steps=max_steps,
        reward_mode="pure_win",
        reward_cfg={},
        hard_seeds=None,
        enable_subset_scorer=bool(dual),
        pointer_mode=bool(dual),
        obs_version="v7",
    )
    buffer, _adv, _ret, info = collect_rollout_native(
        model=model,
        teacher_policy=None,
        device=torch.device("cpu"),
        teacher_device=torch.device("cpu"),
        n_envs=n_envs,
        n_threads=1,
        rollout_steps=rollout_steps,
        cycle_prefix=seed_prefix,
        stake=1,
        max_steps=max_steps,
        reward_mode="pure_win",
        reward_cfg={},
        action_mode="sample",
        generator=torch.Generator().manual_seed(generator_seed),
        value_std=1.0,
        gamma=0.99,
        gae_lambda=0.95,
        state=state,
        enable_subset_scorer=bool(dual),
        pointer_mode=bool(dual),
        obs_version="v7",
        defer_gae=True,
        public_value_bootstrap=public_value_bootstrap,
        capture_value_pub=capture_value_pub,
    )
    return state, buffer, info


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestCollectorValuePubCapture(unittest.TestCase):
    def test_capture_zero_extra_forward_public_only_and_fp32(self) -> None:
        from balatro_fsd.training.ppo_trainer import collect_public_value_baseline

        model = _make_dual_model(seed=5)
        calls: list[dict[str, object]] = []
        orig_forward = model.forward

        def spy_forward(*args, **kwargs):
            out = orig_forward(*args, **kwargs)
            vp = out.get("value_pub")
            calls.append(
                {
                    "privileged_none": kwargs.get("privileged") is None,
                    "has_value_pub": vp is not None,
                    "value_pub": (
                        vp.detach().reshape(-1).float().clone()
                        if vp is not None
                        else None
                    ),
                    "value": out["value"].detach().reshape(-1).float().clone(),
                }
            )
            return out

        model.forward = spy_forward  # type: ignore[method-assign]
        _state, buffer, info = _collect_native(
            model=model,
            capture_value_pub=True,
            public_value_bootstrap=True,
            seed_prefix="VALUE_PUB_CAP_TRUE_",
            n_envs=1,
            rollout_steps=2,
            max_steps=2,
        )
        calls_capture = len(calls)
        n = int(buffer.size)
        self.assertEqual(n, 2)
        self.assertEqual(info["value_pub_captured_rows"], n)
        self.assertTrue(bool(buffer.value_pub_valid[:n].all()))
        self.assertEqual(buffer.value_pub.dtype, np.float32)
        self.assertTrue(np.isfinite(buffer.value_pub[:n]).all())
        # Action forwards receive privileged features; only the producer public
        # tail forward uses privileged=None, and every dual action output exposes
        # the public value_pub head alongside private value.
        action_calls = calls[:n]
        self.assertTrue(all(not c["privileged_none"] for c in action_calls))
        self.assertTrue(all(c["has_value_pub"] for c in action_calls))
        public_calls = [c for c in calls if c["privileged_none"]]
        # One public forward evaluates truncated-tail values and one evaluates
        # the rollout-tail public bootstrap; both must use the public value path.
        self.assertEqual(len(public_calls), 2)
        self.assertTrue(all(c["has_value_pub"] for c in public_calls))
        # Captured rows are the public action-forward value_pub values, not the
        # private value returned by the same forward.
        expected_action_vp = np.concatenate(
            [c["value_pub"].numpy() for c in action_calls]
        ).astype(np.float32)
        np.testing.assert_array_equal(buffer.value_pub[:n], expected_action_vp)
        private_action_values = np.concatenate(
            [c["value"].numpy() for c in action_calls]
        ).astype(np.float32)
        self.assertGreater(
            float(np.abs(buffer.value_pub[:n] - private_action_values).max()),
            0.0,
        )
        # Captured rows match an independent public-only learner forward.
        expected_public = collect_public_value_baseline(
            model, buffer, device=torch.device("cpu"), batch_size=2
        )
        np.testing.assert_allclose(
            buffer.value_pub[:n], expected_public, atol=1.0e-5, rtol=1.0e-5
        )

        # Same collection without capture must execute the exact same number of
        # model forwards (capture only reads the already-computed output).
        calls.clear()
        _state2, buffer2, info2 = _collect_native(
            model=model,
            capture_value_pub=False,
            public_value_bootstrap=True,
            seed_prefix="VALUE_PUB_CAP_FALSE_",
            n_envs=1,
            rollout_steps=2,
            max_steps=2,
        )
        self.assertEqual(len(calls), calls_capture)
        self.assertFalse(bool(buffer2.value_pub_valid[: int(buffer2.size)].any()))
        self.assertNotIn("value_pub_captured_rows", info2)
        self.assertFalse(info2["capture_value_pub"])

    def test_legacy_privileged_never_captures_private_value_and_public_fallback(
        self,
    ) -> None:
        from balatro_fsd.training import ppo_trainer as ppo
        from balatro_fsd.training.native_collector import finalize_rollout_gae
        from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays

        model = _make_legacy_privileged_model(seed=9)
        _state, buffer, info = _collect_native(
            model=model,
            dual=False,
            capture_value_pub=True,
            public_value_bootstrap=True,
            seed_prefix="VALUE_PUB_LEGACY_PRIV_",
            n_envs=2,
            rollout_steps=4,
            max_steps=2,
        )
        n = int(buffer.size)
        self.assertEqual(n, 4)
        self.assertEqual(info["value_pub_captured_rows"], 0)
        self.assertFalse(bool(buffer.value_pub_valid[:n].any()))
        self.assertTrue(np.isfinite(buffer.values[:n]).all())
        args = SimpleNamespace(
            n_envs=2,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
            public_value_baseline=True,
            public_baseline_source="collector",
        )
        info_reuse = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            wraps=ppo.collect_public_value_baseline,
        ) as spy_forward:
            adv, ret = ppo.finalize_rollout_gae_public(
                buffer,
                info_reuse,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(spy_forward.call_count, 1)
        self.assertEqual(info_reuse["public_baseline_source"], "learner_forward")
        self.assertFalse(info_reuse["public_baseline_skipped_forward"])
        self.assertTrue(info_reuse["public_value_baseline"])
        # Private buffer.values is never used as public baseline: compare with
        # an explicit learner public forward result.
        public_rows = ppo.collect_public_value_baseline(
            model, buffer, device=torch.device("cpu"), batch_size=2
        )
        exp_adv, exp_ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=public_rows,
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=2,
            steps_per_env=2,
            bootstrap=np.asarray(info["_bootstrap_values_public"], dtype=np.float32),
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=None,
        )
        np.testing.assert_array_equal(adv, exp_adv)
        np.testing.assert_array_equal(ret, exp_ret)
        # Legacy private path remains unchanged when public baseline is opted out.
        args_off = SimpleNamespace(**vars(args))
        args_off.public_value_baseline = False
        info_off = dict(info)
        adv_off, ret_off = ppo.finalize_rollout_gae_public(
            buffer,
            info_off,
            model=model,
            args=args_off,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        ref_adv, ref_ret, _ = finalize_rollout_gae(
            buffer,
            n_envs=2,
            steps_per_env=2,
            bootstrap=np.asarray(info["_bootstrap_values"], dtype=np.float32),
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertIsNone(info_off["public_baseline_source"])
        self.assertFalse(info_off["public_baseline_skipped_forward"])
        np.testing.assert_array_equal(adv_off, ref_adv)
        np.testing.assert_array_equal(ret_off, ref_ret)

    def test_public_only_model_captures_value_via_privileged_none_path(self) -> None:
        from balatro_fsd.training.ppo_trainer import collect_public_value_baseline
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(21)
        model = BalatroEntityTokenTransformer(
            d_model=32,
            nhead=1,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="phase_multi",
            use_bf16_autocast=False,
        )
        model.eval()
        calls: list[bool] = []
        orig_forward = model.forward

        def spy_forward(*args, **kwargs):
            calls.append(kwargs.get("privileged") is None)
            return orig_forward(*args, **kwargs)

        model.forward = spy_forward  # type: ignore[method-assign]
        _state, buffer, info = _collect_native(
            model=model,
            dual=False,
            capture_value_pub=True,
            public_value_bootstrap=False,
            seed_prefix="VALUE_PUB_PUBLIC_ONLY_",
            n_envs=1,
            rollout_steps=2,
            max_steps=2,
        )
        n = int(buffer.size)
        self.assertEqual(n, 2)
        self.assertTrue(all(calls))
        self.assertEqual(info["value_pub_captured_rows"], n)
        self.assertTrue(bool(buffer.value_pub_valid[:n].all()))
        expected_public = collect_public_value_baseline(
            model, buffer, device=torch.device("cpu"), batch_size=2
        )
        np.testing.assert_allclose(
            buffer.value_pub[:n], expected_public, atol=1.0e-5, rtol=1.0e-5
        )

    def test_public_value_fallback_only_when_privileged_none(self) -> None:
        from balatro_fsd.training.native_collector import (
            _extract_public_value_for_capture,
        )

        vp = torch.tensor([0.25])
        val = torch.tensor([-0.5])
        self.assertIs(
            _extract_public_value_for_capture(
                {"value_pub": vp, "value": val}, privileged_passed=True
            ),
            vp,
        )
        self.assertIs(
            _extract_public_value_for_capture(
                {"value_pub": vp, "value": val}, privileged_passed=False
            ),
            vp,
        )
        self.assertIs(
            _extract_public_value_for_capture(
                {"value": val}, privileged_passed=False
            ),
            val,
        )
        self.assertIsNone(
            _extract_public_value_for_capture(
                {"value": val}, privileged_passed=True
            )
        )


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestValuePubBufferLayout(unittest.TestCase):
    def test_field_specs_zero_in_place_and_shared_memory_roundtrip(self) -> None:
        from balatro_fsd.training.rollout_buffer import (
            TokenRolloutBuffer,
            compute_rollout_buffer_layout,
            rollout_buffer_field_specs,
        )

        specs = {
            name: (shape, dtype)
            for name, shape, dtype, _torch_dtype in rollout_buffer_field_specs(
                4, enable_subset_scorer=False, pointer_mode=False, obs_version="v7"
            )
        }
        self.assertEqual(specs["value_pub"][0], (4,))
        self.assertEqual(specs["value_pub"][1], np.dtype(np.float32))
        self.assertEqual(specs["value_pub_valid"][0], (4,))
        self.assertEqual(specs["value_pub_valid"][1], np.dtype(np.bool_))
        layout = compute_rollout_buffer_layout(4, obs_version="v7")
        for key in ("value_pub", "value_pub_valid"):
            self.assertEqual(layout["fields"][key]["offset"] % 64, 0)
        backing = bytearray(int(layout["total_bytes"]))
        shm = SimpleNamespace(buf=backing)
        buf_a = TokenRolloutBuffer(4, obs_version="v7", shared_memory=shm)
        buf_b = TokenRolloutBuffer(4, obs_version="v7", shared_memory=shm)
        buf_a.zero_in_place()
        buf_a.value_pub[:] = np.asarray([1.5, -2.0, 0.0, 3.25], dtype=np.float32)
        buf_a.value_pub_valid[:] = np.asarray([True, True, False, True])
        np.testing.assert_array_equal(
            buf_b.value_pub, np.asarray([1.5, -2.0, 0.0, 3.25], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            buf_b.value_pub_valid, np.asarray([True, True, False, True])
        )
        buf_a.zero_in_place()
        self.assertFalse(bool(buf_b.value_pub_valid.any()))
        self.assertEqual(float(np.abs(buf_b.value_pub).max()), 0.0)
        # Legacy add() path records valid capture only when explicitly provided.
        legacy = TokenRolloutBuffer(2, obs_version="v7")
        tokens = {
            "global": np.zeros(legacy.global_feats.shape[1:], dtype=np.float32),
            "groups": {
                name: np.zeros(legacy.groups[name].shape[1:], dtype=np.float32)
                for name in legacy.groups
            },
            "cat_ids": np.zeros(legacy.cat_ids.shape[1:], dtype=np.int64),
            "pad_mask": np.zeros(legacy.pad_mask.shape[1:], dtype=bool),
        }
        mask = np.zeros(legacy.action_mask.shape[1:], dtype=bool)
        legacy.add(
            tokens,
            mask,
            action=0,
            log_prob=-0.1,
            value=0.5,
            reward=0.0,
            done=False,
            teacher_logits=None,
            teacher_value=0.0,
            phase_idx=0,
            value_pub=0.75,
        )
        legacy.add(
            tokens,
            mask,
            action=0,
            log_prob=-0.1,
            value=0.5,
            reward=0.0,
            done=False,
            teacher_logits=None,
            teacher_value=0.0,
            phase_idx=0,
        )
        self.assertTrue(bool(legacy.value_pub_valid[0]))
        self.assertAlmostEqual(float(legacy.value_pub[0]), 0.75, places=6)
        self.assertFalse(bool(legacy.value_pub_valid[1]))
        self.assertEqual(float(legacy.value_pub[1]), 0.0)

    def test_real_spawn_producer_capture_visible_in_shared_learner_buffer(
        self,
    ) -> None:
        from balatro_fsd.training.ppo_trainer import (
            collect_public_value_baseline,
            fresh_token_config,
        )
        from balatro_fsd.training.shared_ring import (
            AsyncRingSession,
            RolloutRingStorage,
            async_producer_process,
            build_weight_layout,
            recv_async_message,
            write_state_dict_to_shared,
        )
        from balatro_fsd.training.token_model import (
            PRIV_DIM,
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )
        from balatro_fsd.training.token_online import (
            TokenRolloutBuffer,
            rollout_buffer_field_specs,
        )

        cfg = fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            enable_subset_scorer=True,
            use_privileged_critic=False,
            obs_version="v7",
            policy_head_mode="pointer_v1",
            play_score_prior_init=0.0,
            use_split_phase_heads=True,
            use_dual_privileged_critic=True,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(17)
        model = BalatroEntityTokenTransformer(**kwargs)
        with torch.no_grad():
            model.value_head_priv_combat.weight[:, model.head_in_dim :].fill_(0.5)
            model.value_head_priv_shop.weight[:, model.head_in_dim :].fill_(-0.5)
        model.eval()
        weight_layout = build_weight_layout(dict(model.state_dict()))
        storage = RolloutRingStorage(
            slot_capacity=2,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v7",
            weight_layout=weight_layout,
            prefix="bfsdv",
        )
        specs = rollout_buffer_field_specs(
            2, enable_subset_scorer=True, pointer_mode=True, obs_version="v7"
        )
        self.assertIn("value_pub", [s[0] for s in specs])
        self.assertIn("value_pub_valid", [s[0] for s in specs])
        self.assertEqual(
            storage.slot_bytes, int(storage.slot_layout["total_bytes"])
        )
        self.assertIn("value_pub", storage.slot_layout["fields"])
        self.assertIn("value_pub_valid", storage.slot_layout["fields"])
        write_state_dict_to_shared(
            storage.weights, weight_layout, dict(model.state_dict()), generation=1
        )
        names = dict(storage.names)
        config = {
            "collector_script": str(
                REPO_ROOT
                / "src"
                / "balatro_fsd"
                / "training"
                / "ppo_trainer.py"
            ),
            "producer_device": "cpu",
            "producer_bf16": False,
            "profile_collector": False,
            "public_value_bootstrap": True,
            "capture_value_pub": True,
            "torch_threads": 1,
            "model_cfg": dict(cfg),
            "model_flags": {
                "enable_subset_scorer": True,
                "use_privileged_critic": False,
                "use_dual_privileged_critic": True,
                "priv_dim": int(PRIV_DIM),
                "critic_hidden_dim": 256,
                "play_score_prior_init": 0.0,
                "policy_head_mode": "pointer_v1",
                "detach_value_trunk": False,
                "use_split_phase_heads": True,
            },
            "weight_name": storage.names["weights"],
            "slot_names": [storage.names["slot_a"], storage.names["slot_b"]],
            "weight_layout": weight_layout,
            "initial_generation": 1,
            "slot_capacity": 2,
            "slot_layout_kwargs": {
                "pin_memory": False,
                "enable_subset_scorer": True,
                "pointer_mode": True,
                "obs_version": "v7",
            },
            "n_envs": 1,
            "env_n_threads": 1,
            "stake": 1,
            "env_prefix": "UNIT_VALUE_PUB_SHARED_",
            "max_steps": 2,
            "reward_mode": "pure_win",
            "reward_cfg": {},
            "hard_seeds": None,
            "stop_on_win": False,
            "stake_mixture": None,
            "enable_subset_scorer": True,
            "pointer_mode": True,
            "optimize_order": False,
            "obs_version": "v7",
            "rollout_steps": 2,
            "gamma": 0.99,
            "gae_lambda": 0.95,
        }
        session = AsyncRingSession(
            storage=storage,
            ctx=get_context("spawn"),
            target=async_producer_process,
            target_args=(config,),
            install_signal_handlers=False,
        )
        try:
            session.start()
            ready = recv_async_message(
                session, expected_type="ready", timeout_s=120.0
            )
            self.assertEqual(ready[0], "ready")
            session.conn.send(("collect", 0, 0, 1, 999))
            msg = recv_async_message(
                session, expected_type="collected", timeout_s=120.0
            )
            info = msg[4]
            self.assertEqual(msg[2], 0)
            self.assertTrue(info["capture_value_pub"])
            self.assertEqual(info["value_pub_captured_rows"], 2)
            self.assertIn("_bootstrap_values_public", info)
            learner_buf = TokenRolloutBuffer(
                2,
                shared_memory=storage.slots[0],
                enable_subset_scorer=True,
                pointer_mode=True,
                obs_version="v7",
            )
            n = int(info["total_steps"])
            self.assertEqual(n, 2)
            learner_buf.size = n
            self.assertTrue(bool(learner_buf.value_pub_valid[:n].all()))
            self.assertEqual(learner_buf.value_pub.dtype, np.float32)
            self.assertTrue(np.isfinite(learner_buf.value_pub[:n]).all())
            expected_public = collect_public_value_baseline(
                model, learner_buf, device=torch.device("cpu"), batch_size=2
            )
            np.testing.assert_allclose(
                learner_buf.value_pub[:n],
                expected_public,
                atol=1.0e-5,
                rtol=1.0e-5,
            )
        finally:
            cleanup = session.graceful_stop(graceful_timeout=10.0)
        self.assertTrue(cleanup["child_joined"])
        self.assertTrue(cleanup["shm_cleaned"])
        self.assertEqual(cleanup["child_exitcode"], 0)
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestLearnerValuePubReuse(unittest.TestCase):
    def _collect_dual(self, seed: int = 23):
        model = _make_dual_model(seed=seed)
        _state, buffer, info = _collect_native(
            model=model,
            capture_value_pub=True,
            public_value_bootstrap=True,
            seed_prefix="VALUE_PUB_LEARNER_",
            n_envs=1,
            rollout_steps=4,
            max_steps=2,
        )
        return model, buffer, info

    def test_lag0_reuse_matches_learner_forward_skips_forward_and_scaling(
        self,
    ) -> None:
        from balatro_fsd.training import ppo_trainer as ppo
        from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays

        model, buffer, info = self._collect_dual(seed=31)
        n = int(buffer.size)
        self.assertEqual(n, 4)
        self.assertTrue(bool(buffer.truncated[:n].any()))
        self.assertTrue(bool(buffer.value_pub_valid[:n].all()))
        public_boot = np.asarray(
            info["_bootstrap_values_public"], dtype=np.float32
        ).copy()
        private_boot = np.asarray(info["_bootstrap_values"], dtype=np.float32).copy()
        self.assertGreater(
            float(np.abs(public_boot - private_boot).max()), 0.0
        )
        value_std = 2.5
        args_reuse = SimpleNamespace(
            n_envs=1,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            public_value_baseline=True,
            public_baseline_source="collector",
        )
        info_reuse = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            side_effect=AssertionError("collector reuse must skip learner forward"),
        ):
            adv_reuse, ret_reuse = ppo.finalize_rollout_gae_public(
                buffer,
                info_reuse,
                model=model,
                args=args_reuse,
                value_std=value_std,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(info_reuse["public_baseline_source"], "collector_reused")
        self.assertTrue(info_reuse["public_baseline_skipped_forward"])
        self.assertTrue(info_reuse["public_bootstrap_baseline"])
        self.assertEqual(info_reuse["public_bootstrap_source"], "producer")
        self.assertNotIn("_bootstrap_values_public", info_reuse)

        # Exact array-level contract: raw captured V_pub rows + raw public tail
        # bootstrap + reward/value_std scaling (no hidden baseline rescale).
        exp_adv, exp_ret, stats = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=np.asarray(buffer.value_pub[:n], dtype=np.float32),
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=1,
            steps_per_env=4,
            bootstrap=public_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=value_std,
            value_std_state=None,
        )
        np.testing.assert_array_equal(adv_reuse, exp_adv)
        np.testing.assert_array_equal(ret_reuse, exp_ret)
        self.assertEqual(info_reuse["value_std_used"], stats["value_std_used"])
        # The public tail bootstrap was needed and differs from private, proving
        # no V_priv mixing occurred.
        mixed_adv, _mixed_ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=np.asarray(buffer.value_pub[:n], dtype=np.float32),
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=1,
            steps_per_env=4,
            bootstrap=private_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=value_std,
            value_std_state=None,
        )
        self.assertGreater(
            float(np.abs(adv_reuse - mixed_adv).max()), 1.0e-6
        )

        # Legacy learner-forward source on the same rollout: numeric parity.
        args_learner = SimpleNamespace(**vars(args_reuse))
        args_learner.public_baseline_source = "learner"
        info_learner = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            wraps=ppo.collect_public_value_baseline,
        ) as spy_forward:
            adv_learner, ret_learner = ppo.finalize_rollout_gae_public(
                buffer,
                info_learner,
                model=model,
                args=args_learner,
                value_std=value_std,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(spy_forward.call_count, 1)
        self.assertEqual(info_learner["public_baseline_source"], "learner_forward")
        self.assertFalse(info_learner["public_baseline_skipped_forward"])
        np.testing.assert_allclose(
            adv_reuse, adv_learner, atol=1.0e-5, rtol=1.0e-5
        )
        np.testing.assert_allclose(
            ret_reuse, ret_learner, atol=1.0e-5, rtol=1.0e-5
        )

    def test_missing_or_invalid_buffer_falls_back_to_learner_forward(self) -> None:
        from balatro_fsd.training import ppo_trainer as ppo

        model, buffer, info = self._collect_dual(seed=37)
        n = int(buffer.size)
        args = SimpleNamespace(
            n_envs=1,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
            public_value_baseline=True,
            public_baseline_source="collector",
        )
        # Helper-level missing fields / shape mismatch returns None.
        self.assertIsNone(
            ppo._collector_value_pub_baseline(
                SimpleNamespace(values=np.zeros(n, dtype=np.float32)), n
            )
        )
        self.assertIsNone(
            ppo._collector_value_pub_baseline(
                SimpleNamespace(
                    value_pub=np.zeros(n - 1, dtype=np.float32),
                    value_pub_valid=np.ones(n - 1, dtype=bool),
                ),
                n,
            )
        )

        # Invalid row flag.
        original_valid = buffer.value_pub_valid[:n].copy()
        original_pub = buffer.value_pub[:n].copy()
        buffer.value_pub_valid[1] = False
        info_invalid = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            wraps=ppo.collect_public_value_baseline,
        ) as spy_invalid:
            adv_invalid, ret_invalid = ppo.finalize_rollout_gae_public(
                buffer,
                info_invalid,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(spy_invalid.call_count, 1)
        self.assertEqual(info_invalid["public_baseline_source"], "learner_forward")
        self.assertFalse(info_invalid["public_baseline_skipped_forward"])
        buffer.value_pub_valid[:n] = original_valid
        args_learner = SimpleNamespace(**vars(args))
        args_learner.public_baseline_source = "learner"
        info_expected = dict(info)
        adv_expected, ret_expected = ppo.finalize_rollout_gae_public(
            buffer,
            info_expected,
            model=model,
            args=args_learner,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        np.testing.assert_array_equal(adv_invalid, adv_expected)
        np.testing.assert_array_equal(ret_invalid, ret_expected)

        # Non-finite value even with valid flags all true.
        buffer.value_pub[0] = np.nan
        info_nan = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            wraps=ppo.collect_public_value_baseline,
        ) as spy_nan:
            _adv_nan, _ret_nan = ppo.finalize_rollout_gae_public(
                buffer,
                info_nan,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(spy_nan.call_count, 1)
        self.assertEqual(info_nan["public_baseline_source"], "learner_forward")
        self.assertFalse(info_nan["public_baseline_skipped_forward"])
        buffer.value_pub[:n] = original_pub

        # Opt-out ignores valid captured rows and keeps legacy private V path.
        args_off = SimpleNamespace(**vars(args))
        args_off.public_value_baseline = False
        info_off = dict(info)
        with mock.patch.object(
            ppo,
            "collect_public_value_baseline",
            side_effect=AssertionError("opt-out must not call public baseline"),
        ):
            adv_off, ret_off = ppo.finalize_rollout_gae_public(
                buffer,
                info_off,
                model=model,
                args=args_off,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertIsNone(info_off["public_baseline_source"])
        self.assertFalse(info_off["public_baseline_skipped_forward"])
        self.assertFalse(info_off["public_value_baseline"])
        exp_off_adv, exp_off_ret, _ = ppo.finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=np.asarray(buffer.values[:n], dtype=np.float32),
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=1,
            steps_per_env=4,
            bootstrap=np.asarray(info["_bootstrap_values"], dtype=np.float32),
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=None,
        )
        np.testing.assert_array_equal(adv_off, exp_off_adv)
        np.testing.assert_array_equal(ret_off, exp_off_ret)

    def test_sync_rollout_state_reuse_skips_row_forward_keeps_tail_public(
        self,
    ) -> None:
        from balatro_fsd.training import ppo_trainer as ppo
        from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays

        model = _make_dual_model(seed=41)
        state, buffer, info = _collect_native(
            model=model,
            capture_value_pub=True,
            public_value_bootstrap=True,
            seed_prefix="VALUE_PUB_SYNC_REUSE_",
            n_envs=1,
            rollout_steps=4,
            max_steps=2,
        )
        n = int(buffer.size)
        self.assertEqual(n, 4)
        args = SimpleNamespace(
            n_envs=1,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            public_value_baseline=True,
            public_baseline_source="collector",
        )
        info_sync = dict(info)
        with (
            mock.patch.object(
                ppo,
                "collect_public_value_baseline",
                side_effect=AssertionError("sync reuse must skip row forward"),
            ),
            mock.patch.object(
                ppo,
                "_collect_public_bootstrap_value",
                wraps=ppo._collect_public_bootstrap_value,
            ) as tail_spy,
        ):
            adv, ret = ppo.finalize_rollout_gae_public(
                buffer,
                info_sync,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=state,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertEqual(tail_spy.call_count, 1)
        self.assertEqual(info_sync["public_baseline_source"], "collector_reused")
        self.assertTrue(info_sync["public_baseline_skipped_forward"])
        self.assertEqual(info_sync["public_bootstrap_source"], "rollout_state")
        self.assertTrue(info_sync["public_bootstrap_baseline"])
        expected_boot = ppo._collect_public_bootstrap_value(
            model, state, device=torch.device("cpu")
        )
        self.assertIsNotNone(expected_boot)
        exp_adv, exp_ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=np.asarray(buffer.value_pub[:n], dtype=np.float32),
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=1,
            steps_per_env=4,
            bootstrap=expected_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=None,
        )
        np.testing.assert_array_equal(adv, exp_adv)
        np.testing.assert_array_equal(ret, exp_ret)

    def test_async_public_baseline_telemetry_helper_lag1_offset(self) -> None:
        from balatro_fsd.training.ppo_trainer import (
            apply_async_public_baseline_telemetry,
        )

        ring = {}
        apply_async_public_baseline_telemetry(
            ring,
            public_baseline_active=True,
            behavior_weight_generation=1,
            latest_published_generation=2,
            policy_lag_cycles=1,
            rollout_info={
                "public_baseline_source": "collector_reused",
                "public_baseline_skipped_forward": True,
            },
        )
        self.assertEqual(ring["public_baseline_source"], "collector_reused")
        self.assertTrue(ring["public_baseline_skipped_forward"])
        self.assertEqual(ring["public_bootstrap_lag_offset_cycles"], 0)
        self.assertEqual(ring["public_baseline_weight_generation"], 1)
        self.assertEqual(ring["public_baseline_learner_weight_generation"], 2)
        self.assertEqual(ring["public_bootstrap_behavior_weight_generation"], 1)

        ring_learner = {}
        apply_async_public_baseline_telemetry(
            ring_learner,
            public_baseline_active=True,
            behavior_weight_generation=1,
            latest_published_generation=2,
            policy_lag_cycles=1,
            rollout_info={
                "public_baseline_source": "learner_forward",
                "public_baseline_skipped_forward": False,
            },
        )
        self.assertEqual(ring_learner["public_baseline_source"], "learner_forward")
        self.assertFalse(ring_learner["public_baseline_skipped_forward"])
        self.assertEqual(
            ring_learner["public_bootstrap_lag_offset_cycles"], 1
        )
        self.assertEqual(ring_learner["public_baseline_weight_generation"], 2)

        ring_off = {}
        apply_async_public_baseline_telemetry(
            ring_off,
            public_baseline_active=False,
            behavior_weight_generation=1,
            latest_published_generation=2,
            policy_lag_cycles=1,
            rollout_info=None,
        )
        self.assertIsNone(ring_off["public_baseline_source"])
        self.assertFalse(ring_off["public_baseline_skipped_forward"])
        self.assertIsNone(ring_off["public_bootstrap_lag_offset_cycles"])
        self.assertIsNone(ring_off["public_baseline_weight_generation"])


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestPublicBaselineSourceCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        cls.parser = cls.train.build_parser()
        import balatro_fsd.training.ppo_trainer as ppo

        cls.ppo = ppo

    def test_parser_defaults_choices_effective_config_and_preset(self) -> None:
        args_default = self.parser.parse_args(["--stage", "ppo"])
        self.assertEqual(args_default.public_baseline_source, "collector")
        args_learner = self.parser.parse_args(
            ["--stage", "ppo", "--public-baseline-source", "learner"]
        )
        self.assertEqual(args_learner.public_baseline_source, "learner")
        self.ppo.validate_wth_cli_args(args_default)
        self.ppo.validate_wth_cli_args(args_learner)
        self.ppo.validate_wth_cli_args(SimpleNamespace())
        self.assertEqual(
            self.ppo.validate_public_baseline_source_args(SimpleNamespace()),
            "collector",
        )
        with self.assertRaises(ValueError) as ctx:
            self.ppo.validate_public_baseline_source_args(
                SimpleNamespace(public_baseline_source="bogus")
            )
        self.assertIn("--public-baseline-source", str(ctx.exception))
        with self.assertRaises(ValueError):
            self.ppo.validate_wth_cli_args(
                SimpleNamespace(public_baseline_source="bogus")
            )
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc_parse:
                self.parser.parse_args(
                    ["--stage", "ppo", "--public-baseline-source", "bogus"]
                )
        self.assertEqual(exc_parse.exception.code, 2)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc_main:
                self.train.main(
                    ["--stage", "ppo", "--public-baseline-source", "bogus"]
                )
        self.assertEqual(exc_main.exception.code, 2)

        for extra, expected in (
            ([], "collector"),
            (["--public-baseline-source", "learner"], "learner"),
            (
                ["--preset", "v38c-cpu", "--public-baseline-source", "learner"],
                "learner",
            ),
            (
                ["--no-public-value-baseline", "--public-baseline-source", "learner"],
                "learner",
            ),
        ):
            with self.subTest(extra=extra):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = self.train.main(
                        ["--stage", "ppo", "--print-effective-config", *extra]
                    )
                self.assertEqual(rc, 0)
                payload = json.loads(buf.getvalue())
                self.assertEqual(payload["public_baseline_source"], expected)
        merged = self.train.parse_args_with_preset(
            self.parser,
            self.train.TRAIN_SCRIPT,
            [
                "--stage",
                "ppo",
                "--preset",
                "v38c-cpu",
                "--public-baseline-source",
                "learner",
            ],
            physical_cores=8,
        )
        self.assertEqual(merged.public_baseline_source, "learner")
        eff = json.loads(self.train.effective_config_json(merged))
        self.assertEqual(eff["public_baseline_source"], "learner")


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestCollectorReuseAsyncRealSpawn(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        import balatro_fsd.training.ppo_trainer as ppo

        cls.ppo = ppo

    def _make_dual_checkpoint(self, path: Path) -> None:
        from balatro_fsd.training.checkpoint import save_token_checkpoint
        from balatro_fsd.training.token_model import (
            BalatroEntityTokenTransformer,
            model_kwargs_from_config,
        )

        cfg = self.ppo.fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            enable_subset_scorer=True,
            use_privileged_critic=False,
            obs_version="v7",
            policy_head_mode="pointer_v1",
            play_score_prior_init=0.0,
            use_split_phase_heads=True,
            use_dual_privileged_critic=True,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(**kwargs)
        with torch.no_grad():
            model.value_head_priv_combat.weight[:, model.head_in_dim :].fill_(0.5)
            model.value_head_priv_shop.weight[:, model.head_in_dim :].fill_(-0.5)
        save_token_checkpoint(path, model, cfg, {}, {})

    def _run_lag1(
        self,
        *,
        source: str,
        cycles: int = 3,
        seed_prefix: str = "VALUE_PUB_LAG1_SPAWN_",
    ) -> dict:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = tmp / "init.pt"
            self._make_dual_checkpoint(ckpt)
            args = self.train.build_parser().parse_args(
                [
                    "--stage",
                    "ppo",
                    "--checkpoint",
                    str(ckpt),
                    "--out",
                    str(tmp / "out.pt"),
                    "--summary-out",
                    str(tmp / "summary.json"),
                    "--steering-log",
                    str(tmp / "steering.jsonl"),
                    "--cycles",
                    str(cycles),
                    "--n-envs",
                    "1",
                    "--rollout-steps",
                    "2",
                    "--minibatch-size",
                    "2",
                    "--n-epochs",
                    "1",
                    "--eval-batch-size",
                    "2",
                    "--post-eval-interval",
                    "2",
                    "--device",
                    "cpu",
                    "--n-threads",
                    "1",
                    "--torch-threads",
                    "1",
                    "--obs-version",
                    "v7",
                    "--policy-head-mode",
                    "pointer_v1",
                    "--use-dual-privileged-critic",
                    "--reward-mode",
                    "pure_win",
                    "--kl-beta0",
                    "0.0",
                    "--no-amp-bf16",
                    "--no-pwin-tie-score-ratio",
                    "--max-steps",
                    "4",
                    "--seed-prefix",
                    seed_prefix,
                    "--async-ring-buffer",
                    "--async-max-policy-lag-cycles",
                    "2",
                    "--async-prefetch-mode",
                    "lag1",
                    "--public-baseline-source",
                    source,
                ]
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.ppo.run_ppo(
                    args,
                    device=torch.device("cpu"),
                    reward_cfg={},
                    ppo_cfg={},
                )
            summary = json.loads(
                (tmp / "summary.json").read_text(encoding="utf-8")
            )
            steering_lines = [
                json.loads(line)
                for line in (tmp / "steering.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            return {"summary": summary, "steering_lines": steering_lines}

    def test_lag1_collector_reuse_same_generation_offset_zero(self) -> None:
        result = self._run_lag1(source="collector", cycles=3)
        summary = result["summary"]
        runtime = summary["runtime_config"]
        self.assertEqual(runtime["async_prefetch_mode"], "lag1")
        self.assertEqual(runtime["public_baseline_source_requested"], "collector")
        self.assertEqual(runtime["public_baseline_source"], "collector_reused")
        self.assertTrue(runtime["collector_capture_value_pub"])
        self.assertTrue(runtime["async_public_value_bootstrap"])
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["prefetch_mode"], "lag1")
        self.assertTrue(ring["public_value_bootstrap"])
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1, 1])
        self.assertEqual(ring["policy_lag_cycles_max"], 1)
        self.assertEqual(
            ring["public_baseline_source_by_cycle"],
            ["collector_reused", "collector_reused", "collector_reused"],
        )
        self.assertEqual(
            ring["public_baseline_skipped_forward_by_cycle"],
            [True, True, True],
        )
        self.assertEqual(
            ring["public_bootstrap_lag_offset_cycles_by_cycle"],
            [0, 0, 0],
        )
        cycles = summary["cycles"]
        self.assertEqual(len(cycles), 3)
        self.assertEqual(
            [r["async_ring"]["behavior_weight_generation"] for r in cycles],
            [1, 1, 2],
        )
        self.assertEqual(
            [r["async_ring"]["latest_published_generation"] for r in cycles],
            [1, 2, 3],
        )
        for rec in cycles:
            rollout = rec["rollout"]
            ar = rec["async_ring"]
            self.assertTrue(rollout["public_value_baseline"])
            self.assertTrue(rollout["public_bootstrap_baseline"])
            self.assertEqual(rollout["public_bootstrap_source"], "producer")
            self.assertEqual(rollout["public_baseline_source"], "collector_reused")
            self.assertTrue(rollout["public_baseline_skipped_forward"])
            self.assertNotIn("_bootstrap_values_public", rollout)
            self.assertNotIn("_bootstrap_values", rollout)
            self.assertEqual(ar["public_baseline_source"], "collector_reused")
            self.assertTrue(ar["public_baseline_skipped_forward"])
            self.assertEqual(ar["public_bootstrap_lag_offset_cycles"], 0)
            # Row baseline and producer tail bootstrap share behavior generation N.
            self.assertEqual(
                ar["public_baseline_weight_generation"],
                ar["behavior_weight_generation"],
            )
            self.assertEqual(
                ar["public_bootstrap_behavior_weight_generation"],
                ar["behavior_weight_generation"],
            )
        # True lag1 cycles have latest published N+1 while row+tail baseline stays N.
        for rec in cycles[1:]:
            ar = rec["async_ring"]
            self.assertEqual(ar["policy_lag_cycles"], 1)
            self.assertEqual(
                ar["public_baseline_learner_weight_generation"],
                ar["behavior_weight_generation"] + 1,
            )
            self.assertEqual(ar["public_bootstrap_lag_offset_cycles"], 0)
        steering = result["steering_lines"]
        self.assertEqual(len(steering), 3)
        self.assertEqual(
            [line["async_ring"]["public_bootstrap_lag_offset_cycles"] for line in steering],
            [0, 0, 0],
        )
        self.assertEqual(
            [line["public_baseline_source"] for line in steering],
            ["collector_reused"] * 3,
        )
        self.assertEqual(
            [line["public_baseline_skipped_forward"] for line in steering],
            [True, True, True],
        )

    def test_lag1_learner_source_fallback_telemetry(self) -> None:
        result = self._run_lag1(
            source="learner",
            cycles=2,
            seed_prefix="VALUE_PUB_LAG1_LEARNER_",
        )
        summary = result["summary"]
        runtime = summary["runtime_config"]
        self.assertEqual(runtime["public_baseline_source_requested"], "learner")
        self.assertEqual(runtime["public_baseline_source"], "learner_forward")
        self.assertFalse(runtime["collector_capture_value_pub"])
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1])
        self.assertEqual(
            ring["public_baseline_source_by_cycle"],
            ["learner_forward", "learner_forward"],
        )
        self.assertEqual(
            ring["public_baseline_skipped_forward_by_cycle"], [False, False]
        )
        self.assertEqual(
            ring["public_bootstrap_lag_offset_cycles_by_cycle"], [0, 1]
        )
        for idx, rec in enumerate(summary["cycles"]):
            rollout = rec["rollout"]
            ar = rec["async_ring"]
            self.assertTrue(rollout["public_value_baseline"])
            self.assertTrue(rollout["public_bootstrap_baseline"])
            self.assertEqual(rollout["public_bootstrap_source"], "producer")
            self.assertEqual(rollout["public_baseline_source"], "learner_forward")
            self.assertFalse(rollout["public_baseline_skipped_forward"])
            self.assertEqual(ar["public_baseline_source"], "learner_forward")
            self.assertFalse(ar["public_baseline_skipped_forward"])
            self.assertEqual(ar["policy_lag_cycles"], idx)
            self.assertEqual(ar["public_bootstrap_lag_offset_cycles"], idx)
            self.assertEqual(
                ar["public_baseline_weight_generation"],
                ar["latest_published_generation"],
            )


if __name__ == "__main__":
    unittest.main()
