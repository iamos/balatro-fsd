"""CPU-only tests for async-ring public V_pub tail bootstrap parity."""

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


def _make_privileged_model(*, dual: bool = False, seed: int = 3):
    from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

    torch.manual_seed(seed)
    if dual:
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
    else:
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
    dual: bool = False,
    public_value_bootstrap: bool = True,
    seed_prefix: str = "ASYNC_PUB_TEST_",
    n_envs: int = 2,
    rollout_steps: int = 4,
    max_steps: int = 2,
    generator_seed: int = 7,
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
    )
    return state, buffer, info


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestAsyncPublicBootstrap(unittest.TestCase):
    def test_producer_public_bootstrap_uses_privileged_none_exact(self) -> None:
        from balatro_fsd.training.token_online import native_token_tensors

        for dual in (False, True):
            with self.subTest(dual=dual):
                model = _make_privileged_model(dual=dual)
                calls: list[dict[str, object]] = []
                orig_forward = model.forward

                def spy_forward(
                    *args, _calls=calls, _orig=orig_forward, **kwargs
                ):
                    _calls.append(
                        {
                            "privileged": kwargs.get("privileged"),
                            "compute_aux_heads": kwargs.get("compute_aux_heads"),
                            "compute_pointer_entity": kwargs.get(
                                "compute_pointer_entity"
                            ),
                        }
                    )
                    return _orig(*args, **kwargs)

                model.forward = spy_forward  # type: ignore[method-assign]
                state, _buffer, info = _collect_native(
                    model=model,
                    dual=dual,
                    public_value_bootstrap=True,
                    n_envs=1 if dual else 2,
                    rollout_steps=2 if dual else 4,
                )
                self.assertIn("_bootstrap_values_public", info)
                self.assertIn("_bootstrap_values", info)
                public_boot = info["_bootstrap_values_public"]
                private_boot = info["_bootstrap_values"]
                self.assertEqual(public_boot.dtype, np.float32)
                expected_len = 1 if dual else 2
                self.assertEqual(public_boot.shape, (expected_len,))
                self.assertTrue(np.isfinite(public_boot).all())
                # At least one bootstrap forward must run with privileged=None and
                # without auxiliary/pointer-entity work.
                public_calls = [c for c in calls if c["privileged"] is None]
                self.assertGreaterEqual(len(public_calls), 1)
                self.assertTrue(
                    all(c["compute_aux_heads"] is False for c in public_calls)
                )
                if dual:
                    self.assertTrue(
                        all(
                            c["compute_pointer_entity"] is False
                            for c in public_calls
                        )
                    )

                g, groups, cats, pad = native_token_tensors(
                    state.global_buf,
                    state.group_buf,
                    state.cat_buf,
                    state.pad_buf,
                    device=torch.device("cpu"),
                    obs_version=state.obs_version,
                )
                common_kwargs = {"compute_aux_heads": False}
                if dual:
                    common_kwargs["compute_pointer_entity"] = False
                with torch.no_grad():
                    out_pub = orig_forward(
                        g, groups, cats, pad, privileged=None, **common_kwargs
                    )
                    priv_t = torch.from_numpy(
                        np.ascontiguousarray(state.priv_buf, dtype=np.float32)
                    )
                    out_priv = orig_forward(
                        g, groups, cats, pad, privileged=priv_t, **common_kwargs
                    )
                expected_public = (
                    out_pub.get("value_pub", out_pub["value"])
                    .reshape(-1)
                    .float()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                expected_private = (
                    out_priv["value"]
                    .reshape(-1)
                    .float()
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                np.testing.assert_array_equal(public_boot, expected_public)
                np.testing.assert_array_equal(private_boot, expected_private)
                self.assertGreater(
                    float(np.abs(public_boot - private_boot).max()), 0.0
                )

    def test_finalize_async_public_bootstrap_matches_sync_and_no_mixing(self) -> None:
        from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays
        from balatro_fsd.training.ppo_trainer import (
            collect_public_value_baseline,
            finalize_rollout_gae_public,
        )

        model = _make_privileged_model(seed=11)
        state, buffer, info = _collect_native(
            model=model,
            public_value_bootstrap=True,
            seed_prefix="ASYNC_PUB_PARITY_",
        )
        n_envs = int(info["n_envs"])
        steps_per_env = int(info["steps_per_env"])
        n = int(buffer.size)
        self.assertEqual(n, n_envs * steps_per_env)
        private_boot = np.asarray(info["_bootstrap_values"], dtype=np.float32).copy()
        public_boot = np.asarray(
            info["_bootstrap_values_public"], dtype=np.float32
        ).copy()
        # Truncated tails must exercise the tail bootstrap path.
        self.assertTrue(bool(buffer.truncated[:n].any()))
        self.assertGreater(float(np.abs(private_boot - public_boot).max()), 0.0)

        args = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            public_value_baseline=True,
        )
        info_async = dict(info)
        adv_async, ret_async = finalize_rollout_gae_public(
            buffer,
            info_async,
            model=model,
            args=args,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        info_sync = dict(info)
        adv_sync, ret_sync = finalize_rollout_gae_public(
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
        self.assertTrue(info_async["public_value_baseline"])
        self.assertTrue(info_async["public_bootstrap_baseline"])
        self.assertEqual(info_async["public_bootstrap_source"], "producer")
        self.assertTrue(info_async["transition_class_lambda"])
        self.assertNotIn("_bootstrap_values", info_async)
        self.assertNotIn("_bootstrap_values_public", info_async)
        self.assertTrue(info_sync["public_bootstrap_baseline"])
        self.assertEqual(info_sync["public_bootstrap_source"], "rollout_state")
        self.assertTrue(
            np.array_equal(adv_async.view(np.uint32), adv_sync.view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_async.view(np.uint32), ret_sync.view(np.uint32))
        )

        public_rows = collect_public_value_baseline(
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
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=public_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertTrue(
            np.array_equal(adv_async.view(np.uint32), exp_adv.reshape(-1).view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_async.view(np.uint32), exp_ret.reshape(-1).view(np.uint32))
        )
        # Forcing the public truncated-value mask invalid falls back to the
        # private tail bootstrap, which must differ from the public path.
        mixed_adv, _mixed_ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=public_rows,
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=np.asarray(buffer.truncated[:n], dtype=bool),
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.zeros(n, dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=private_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertGreater(
            float(np.abs(adv_async - mixed_adv.reshape(-1)).max()), 1.0e-6
        )

    def test_lag1_public_bootstrap_truncated_tail_never_falls_back_to_private(
        self,
    ) -> None:
        from balatro_fsd.training.policy_math import finalize_rollout_gae_arrays
        from balatro_fsd.training.ppo_trainer import (
            collect_public_value_baseline,
            finalize_rollout_gae_public,
        )

        model = _make_privileged_model(seed=29)
        _state, buffer, info = _collect_native(
            model=model,
            public_value_bootstrap=True,
            seed_prefix="ASYNC_PUB_LAG1_TRUNC_",
        )
        n_envs = int(info["n_envs"])
        steps_per_env = int(info["steps_per_env"])
        n = int(buffer.size)
        truncated = np.asarray(buffer.truncated[:n], dtype=bool)
        self.assertTrue(bool(truncated.any()))
        public_boot = np.asarray(
            info["_bootstrap_values_public"], dtype=np.float32
        ).copy()
        private_boot = np.asarray(info["_bootstrap_values"], dtype=np.float32).copy()
        self.assertGreater(float(np.abs(public_boot - private_boot).max()), 0.0)
        args = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            public_value_baseline=True,
        )
        info_ok = dict(info)
        adv, ret = finalize_rollout_gae_public(
            buffer,
            info_ok,
            model=model,
            args=args,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        self.assertEqual(info_ok["public_bootstrap_source"], "producer")
        self.assertTrue(info_ok["public_bootstrap_baseline"])
        self.assertNotIn("_bootstrap_values_public", info_ok)
        public_rows = collect_public_value_baseline(
            model, buffer, device=torch.device("cpu"), batch_size=2
        )
        exp_adv, exp_ret, _ = finalize_rollout_gae_arrays(
            rewards_raw=np.asarray(buffer.rewards[:n], dtype=np.float32),
            values_baseline=public_rows,
            dones=np.asarray(buffer.dones[:n], dtype=bool),
            truncated=truncated,
            truncated_values=np.asarray(buffer.truncated_values[:n], dtype=np.float32),
            truncated_values_valid=np.asarray(buffer.truncated_values_valid[:n], dtype=bool),
            phase_idx=np.asarray(buffer.phase_idx[:n], dtype=np.int64),
            actions=np.asarray(buffer.actions[:n], dtype=np.int64),
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=public_boot,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=0.88,
            gae_lambda_macro=0.975,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertTrue(
            np.array_equal(adv.view(np.uint32), exp_adv.reshape(-1).view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret.view(np.uint32), exp_ret.reshape(-1).view(np.uint32))
        )
        # Missing producer public payload must fail fast, never silently use the
        # private _bootstrap_values tail with a V_pub baseline (lag0 or lag1).
        info_missing = dict(info)
        info_missing.pop("_bootstrap_values_public")
        with self.assertRaises(RuntimeError) as ctx:
            finalize_rollout_gae_public(
                buffer,
                info_missing,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertIn("refusing to mix V_priv", str(ctx.exception))
        self.assertIn("_bootstrap_values_public", str(ctx.exception))

    def test_opt_out_and_non_privileged_keep_legacy_private_behavior(self) -> None:
        from balatro_fsd.training.native_collector import finalize_rollout_gae
        from balatro_fsd.training.ppo_trainer import (
            _public_value_baseline_enabled,
            finalize_rollout_gae_public,
        )

        model = _make_privileged_model(seed=17)
        _state, buffer, info = _collect_native(
            model=model,
            public_value_bootstrap=True,
            seed_prefix="ASYNC_PUB_OPTOUT_",
        )
        n_envs = int(info["n_envs"])
        steps_per_env = int(info["steps_per_env"])
        private_boot = np.asarray(info["_bootstrap_values"], dtype=np.float32).copy()
        args_off = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
            public_value_baseline=False,
        )
        self.assertFalse(_public_value_baseline_enabled(model, args_off))
        info_off = dict(info)
        adv_off, ret_off = finalize_rollout_gae_public(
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
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=private_boot,
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertFalse(info_off["public_value_baseline"])
        self.assertFalse(info_off["public_bootstrap_baseline"])
        self.assertIsNone(info_off["public_bootstrap_source"])
        self.assertNotIn("_bootstrap_values_public", info_off)
        self.assertTrue(
            np.array_equal(adv_off.view(np.uint32), ref_adv.view(np.uint32))
        )
        self.assertTrue(
            np.array_equal(ret_off.view(np.uint32), ref_ret.view(np.uint32))
        )

        # Non-privileged model: public baseline is inert even with default ON.
        from balatro_fsd.training.token_model import BalatroEntityTokenTransformer

        torch.manual_seed(19)
        simple_model = BalatroEntityTokenTransformer(
            d_model=32,
            nhead=1,
            num_layers=1,
            dim_feedforward=64,
            dropout=0.0,
            obs_version="v7",
            policy_head_mode="phase_multi",
            use_bf16_autocast=False,
        )
        simple_model.eval()
        _s, simple_buffer, simple_info = _collect_native(
            model=simple_model,
            public_value_bootstrap=False,
            seed_prefix="ASYNC_PUB_NONPRIV_",
        )
        simple_boot = np.asarray(
            simple_info["_bootstrap_values"], dtype=np.float32
        ).copy()
        args_default = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
            public_value_baseline=True,
        )
        self.assertFalse(_public_value_baseline_enabled(simple_model, args_default))
        # Even an extraneous producer public payload must be ignored/popped.
        simple_info["_bootstrap_values_public"] = np.full(
            n_envs, 123.0, dtype=np.float32
        )
        adv_simple, ret_simple = finalize_rollout_gae_public(
            simple_buffer,
            simple_info,
            model=simple_model,
            args=args_default,
            value_std=1.0,
            value_std_state=None,
            rollout_state=None,
            device=torch.device("cpu"),
            batch_size=2,
        )
        ref_simple_adv, ref_simple_ret, _ = finalize_rollout_gae(
            simple_buffer,
            n_envs=n_envs,
            steps_per_env=steps_per_env,
            bootstrap=simple_boot,
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=None,
        )
        self.assertFalse(simple_info["public_value_baseline"])
        self.assertFalse(simple_info["public_bootstrap_baseline"])
        self.assertIsNone(simple_info["public_bootstrap_source"])
        self.assertNotIn("_bootstrap_values_public", simple_info)
        self.assertTrue(
            np.array_equal(
                adv_simple.view(np.uint32), ref_simple_adv.view(np.uint32)
            )
        )
        self.assertTrue(
            np.array_equal(
                ret_simple.view(np.uint32), ref_simple_ret.view(np.uint32)
            )
        )

    def test_missing_or_wrong_length_public_bootstrap_fail_fast(self) -> None:
        from balatro_fsd.training.ppo_trainer import finalize_rollout_gae_public

        model = _make_privileged_model(seed=23)
        _state, buffer, info = _collect_native(
            model=model,
            public_value_bootstrap=True,
            seed_prefix="ASYNC_PUB_FAIL_",
        )
        n_envs = int(info["n_envs"])
        args = SimpleNamespace(
            n_envs=n_envs,
            gamma=0.99,
            gae_lambda=0.95,
            gae_lambda_combat=None,
            gae_lambda_macro=None,
            public_value_baseline=True,
        )
        info_missing = {"_bootstrap_values": info["_bootstrap_values"]}
        with self.assertRaises(RuntimeError) as ctx:
            finalize_rollout_gae_public(
                buffer,
                info_missing,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertIn("public value baseline", str(ctx.exception))
        info_bad_len = {
            "_bootstrap_values": info["_bootstrap_values"],
            "_bootstrap_values_public": np.zeros(
                n_envs + 1, dtype=np.float32
            ),
        }
        with self.assertRaises(ValueError) as ctx_len:
            finalize_rollout_gae_public(
                buffer,
                info_bad_len,
                model=model,
                args=args,
                value_std=1.0,
                value_std_state=None,
                rollout_state=None,
                device=torch.device("cpu"),
                batch_size=2,
            )
        self.assertIn("public bootstrap length mismatch", str(ctx_len.exception))

    def test_shared_ring_producer_public_bootstrap_plumbing_and_graceful_stop(
        self,
    ) -> None:
        from balatro_fsd.training.ppo_trainer import fresh_token_config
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

        cfg = fresh_token_config(
            num_layers=1,
            d_model=32,
            nhead=1,
            dim_feedforward=64,
            enable_subset_scorer=False,
            use_privileged_critic=True,
            obs_version="v7",
            policy_head_mode="phase_multi",
            play_score_prior_init=0.0,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(11)
        model = BalatroEntityTokenTransformer(**kwargs)
        with torch.no_grad():
            model.critic_mlp.residual[-1].weight.normal_(0.0, 1.0)
        model.eval()
        weight_layout = build_weight_layout(dict(model.state_dict()))
        storage = RolloutRingStorage(
            slot_capacity=2,
            enable_subset_scorer=False,
            pointer_mode=False,
            obs_version="v7",
            weight_layout=weight_layout,
            prefix="bfsdp",
        )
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
            "torch_threads": 1,
            "model_cfg": dict(cfg),
            "model_flags": {
                "enable_subset_scorer": False,
                "use_privileged_critic": True,
                "priv_dim": int(PRIV_DIM),
                "critic_hidden_dim": 256,
                "play_score_prior_init": 0.0,
                "policy_head_mode": "phase_multi",
                "detach_value_trunk": False,
            },
            "weight_name": storage.names["weights"],
            "slot_names": [storage.names["slot_a"], storage.names["slot_b"]],
            "weight_layout": weight_layout,
            "initial_generation": 1,
            "slot_capacity": 2,
            "slot_layout_kwargs": {
                "pin_memory": False,
                "enable_subset_scorer": False,
                "pointer_mode": False,
                "obs_version": "v7",
            },
            "n_envs": 1,
            "env_n_threads": 1,
            "stake": 1,
            "env_prefix": "UNIT_ASYNC_PUB_",
            "max_steps": 2,
            "reward_mode": "pure_win",
            "reward_cfg": {},
            "hard_seeds": None,
            "stop_on_win": False,
            "stake_mixture": None,
            "enable_subset_scorer": False,
            "pointer_mode": False,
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
            session.conn.send(("collect", 0, 0, 1, 777))
            msg = recv_async_message(
                session, expected_type="collected", timeout_s=120.0
            )
            info = msg[4]
            self.assertIn("_bootstrap_values", info)
            self.assertIn("_bootstrap_values_public", info)
            public_boot = np.asarray(
                info["_bootstrap_values_public"], dtype=np.float32
            )
            private_boot = np.asarray(info["_bootstrap_values"], dtype=np.float32)
            self.assertEqual(public_boot.shape, (1,))
            self.assertEqual(private_boot.shape, (1,))
            self.assertTrue(np.isfinite(public_boot).all())
            self.assertGreater(
                float(np.abs(public_boot - private_boot).max()), 0.0
            )
        finally:
            cleanup = session.graceful_stop(graceful_timeout=10.0)
        self.assertTrue(cleanup["child_joined"])
        self.assertTrue(cleanup["shm_cleaned"])
        self.assertEqual(cleanup["child_exitcode"], 0)
        self.assertFalse(cleanup["child_terminated"])
        self.assertTrue(session._closed)
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_async_pub_test",
        REPO_ROOT / "scripts" / "train_token_ppo.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_TORCH, "torch+numpy required")
class TestAsyncPublicBootstrapRunPpo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = _load_train_module()
        import balatro_fsd.training.ppo_trainer as ppo

        cls.ppo = ppo

    def _make_privileged_checkpoint(self, path: Path) -> None:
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
            enable_subset_scorer=False,
            use_privileged_critic=True,
            obs_version="v7",
            policy_head_mode="phase_multi",
            play_score_prior_init=0.0,
        )
        kwargs = model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        torch.manual_seed(0)
        model = BalatroEntityTokenTransformer(**kwargs)
        save_token_checkpoint(path, model, cfg, {}, {})

    def _run_async(
        self,
        *,
        public_value_baseline: bool = True,
        include_public_payload: bool = True,
        capture_error: bool = False,
        prefetch_mode: str = "lag0",
        cycles: int = 1,
    ) -> dict:
        ppo = self.ppo
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt = tmp / "init.pt"
            self._make_privileged_checkpoint(ckpt)
            argv = [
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
                "--device",
                "cpu",
                "--n-threads",
                "1",
                "--torch-threads",
                "1",
                "--obs-version",
                "v7",
                "--policy-head-mode",
                "phase_multi",
                "--no-enable-subset-scorer",
                "--kl-beta0",
                "0.0",
                "--no-amp-bf16",
                "--no-pwin-tie-score-ratio",
                "--max-steps",
                "4",
                "--seed-prefix",
                "ASYNC_PUB_PRIV_TEST_",
                "--async-ring-buffer",
                "--async-max-policy-lag-cycles",
                "2",
                "--async-prefetch-mode",
                str(prefetch_mode),
            ]
            if not public_value_baseline:
                argv.append("--no-public-value-baseline")
            args = self.train.build_parser().parse_args(argv)
            runtime_cfg = {
                "device": "cpu",
                "free_vram_gb": 0.0,
                "total_vram_gb": 0.0,
                "microbatch_size": 2,
                "accum_steps": 1,
                "rollout_buffer": "cpu",
                "non_blocking_staging": False,
                "bf16_autocast": False,
                "cuda_mem_fraction": 0.0,
                "pin_memory": False,
                "probe": None,
            }
            steering = {
                "episodes_finished": 0,
                "losses": 0,
                "near_loss_rate_pct": 0.0,
                "boss_death_share_pct": 0.0,
                "reroll_boss_used_when_available_rate_pct": 0.0,
                "missed_oneshot_clear_on_loss_rate_pct": 0.0,
                "by_stake_bucket": {},
            }
            metrics_stub = {
                "overall": {
                    "value_ev": 0.0,
                    "value_mse_norm": 0.0,
                    "pred_mean_norm": 0.0,
                },
                "value_buckets": {"cell_weighted_ev": 0.0},
                "per_phase": {},
            }
            staleness_stub = {
                "staleness_kl": 0.001,
                "staleness_max_abs_logp_diff": 0.002,
                "staleness_clip_fraction": 0.0,
                "staleness_rows": 2,
            }
            child_configs: list[dict] = []
            sessions: list[object] = []
            events: list[tuple] = []
            collected = [0]
            sent_by_cycle: dict[int, tuple] = {}
            last_sent_generation = [1]
            ack_enabled = prefetch_mode == "lag1"
            outstanding_acks: list[int] = []

            class FakeConn:
                def send(self, msg):
                    if msg[0] == "collect":
                        sent_by_cycle[int(msg[1])] = tuple(msg)
                        last_sent_generation[0] = int(msg[3])
                        events.append(("send", int(msg[1]), int(msg[3])))
                        if ack_enabled:
                            outstanding_acks.append(int(msg[3]))

            class FakeSession:
                def __init__(self, **kwargs):
                    self.storage = kwargs["storage"]
                    self.conn = FakeConn()
                    self.closed = False
                    self.stopped = False
                    self._cleaned = False
                    target_args = kwargs.get("target_args") or ()
                    if target_args:
                        child_configs.append(dict(target_args[0]))
                    sessions.append(self)

                def _cleanup(self):
                    if not self._cleaned:
                        self.storage.cleanup()
                        self._cleaned = True
                    return {
                        "child_started": False,
                        "child_joined": True,
                        "child_terminated": False,
                        "child_killed": False,
                        "child_exitcode": 0,
                        "shm_cleaned": True,
                        "signals_restored": True,
                    }

                def start(self):
                    return self

                def close(self, graceful_timeout=0.2):
                    self.closed = True
                    return self._cleanup()

                def graceful_stop(self, graceful_timeout=5.0):
                    self.stopped = True
                    return self._cleanup()

                def cleanup_report(self):
                    return self._cleanup()

            def fake_recv(session, expected_type="collected", timeout_s=600.0):
                if expected_type == "ready":
                    return ("ready", 12345)
                if expected_type == "weights_applied":
                    if not ack_enabled:
                        raise AssertionError(
                            "unexpected weights_applied wait in lag0 mode"
                        )
                    if not outstanding_acks:
                        raise AssertionError(
                            "weights_applied wait without an outstanding collect"
                        )
                    gen = int(outstanding_acks.pop(0))
                    events.append(("ack", gen))
                    return ("weights_applied", gen)
                if ack_enabled and outstanding_acks:
                    raise AssertionError(
                        "collected received before weights_applied ack consumed: "
                        f"outstanding={outstanding_acks}"
                    )
                idx = collected[0]
                collected[0] += 1
                sent = sent_by_cycle.get(int(idx))
                if sent is not None:
                    cycle_idx = int(sent[1])
                    slot_idx = int(sent[2])
                    gen = int(sent[3])
                else:
                    cycle_idx = idx
                    slot_idx = 0
                    gen = 1
                info = {
                    "_bootstrap_values": np.asarray([0.25], dtype=np.float32),
                    "collect_elapsed_s": 0.01,
                    "outcomes": [],
                    "episodes_completed": 0,
                    "fdr_episodes_completed": 0,
                    "fdr_wins": 0,
                    "fdr_win_rate": 0.0,
                }
                if include_public_payload:
                    info["_bootstrap_values_public"] = np.asarray(
                        [0.75], dtype=np.float32
                    )
                return (
                    "collected",
                    cycle_idx,
                    slot_idx,
                    gen,
                    info,
                    dict(steering),
                )

            def fake_update(**kwargs):
                events.append(("update",))
                with torch.no_grad():
                    first_param = next(kwargs["model"].parameters())
                    first_param.add_(0.001)
                return {
                    "policy_loss": 0.1,
                    "value_loss": 0.1,
                    "entropy_loss": 0.0,
                    "macro_entropy": 0.5,
                    "approx_kl": 0.001,
                    "teacher_kl_temp": 0.0,
                    "teacher_kl_t1": 0.0,
                    "clip_fraction": 0.0,
                    "epochs_run": 1,
                    "subset_entropy": 0.0,
                    "shop_entropy": None,
                    "pack_entropy": None,
                }

            real_write = ppo.write_state_dict_to_shared

            def wrapped_write(*a, **kwargs):
                generation = int(kwargs["generation"])
                if ack_enabled and generation > 1 and outstanding_acks:
                    raise AssertionError(
                        "publish before weights_applied ack consumed: "
                        f"generation={generation} outstanding={outstanding_acks}"
                    )
                events.append(("publish", generation))
                return real_write(*a, **kwargs)

            class FakeSaver:
                def close(self) -> None:
                    pass

            caught_error: BaseException | None = None
            with (
                mock.patch.object(
                    ppo, "resolve_runtime_microbatch", return_value=runtime_cfg
                ),
                mock.patch.object(ppo, "AsyncRingSession", FakeSession),
                mock.patch.object(ppo, "recv_async_message", side_effect=fake_recv),
                mock.patch.object(
                    ppo,
                    "eval_pre_and_staleness",
                    side_effect=lambda *a, **k: (
                        dict(metrics_stub),
                        dict(staleness_stub),
                    ),
                ),
                mock.patch.object(
                    ppo,
                    "evaluate_buffer",
                    side_effect=lambda *a, **k: dict(metrics_stub),
                ),
                mock.patch.object(ppo, "ppo_update", side_effect=fake_update),
                mock.patch.object(
                    ppo, "write_state_dict_to_shared", side_effect=wrapped_write
                ),
                mock.patch.object(ppo, "_save_cycle_checkpoint", return_value=None),
                mock.patch.object(ppo, "AsyncCheckpointSaver", FakeSaver),
            ):
                stdout = io.StringIO()
                try:
                    with contextlib.redirect_stdout(stdout):
                        ppo.run_ppo(
                            args,
                            device=torch.device("cpu"),
                            reward_cfg={},
                            ppo_cfg={},
                        )
                except BaseException as exc:  # noqa: BLE001 - returned to test
                    if not capture_error:
                        raise
                    caught_error = exc
            summary_path = tmp / "summary.json"
            summary = (
                json.loads(summary_path.read_text(encoding="utf-8"))
                if summary_path.exists()
                else None
            )
            return {
                "summary": summary,
                "child_configs": child_configs,
                "sessions": sessions,
                "events": events,
                "caught_error": caught_error,
            }

    def test_run_ppo_privileged_async_plumbs_public_bootstrap_and_telemetry(
        self,
    ) -> None:
        result = self._run_async(public_value_baseline=True)
        self.assertIsNone(result["caught_error"])
        self.assertTrue(result["child_configs"][0]["public_value_bootstrap"])
        self.assertTrue(result["child_configs"][0]["capture_value_pub"])
        summary = result["summary"]
        self.assertIsNotNone(summary)
        self.assertTrue(summary["runtime_config"]["async_public_value_bootstrap"])
        self.assertTrue(summary["runtime_config"]["collector_capture_value_pub"])
        self.assertTrue(summary["async_ring_buffer"]["public_value_bootstrap"])
        rollout = summary["cycles"][0]["rollout"]
        self.assertTrue(rollout["public_value_baseline"])
        self.assertTrue(rollout["public_bootstrap_baseline"])
        self.assertEqual(rollout["public_bootstrap_source"], "producer")
        # Legacy privileged critic has no public value_pub head in the action
        # forward, so collector reuse is invalid and safely falls back.
        self.assertEqual(rollout["public_baseline_source"], "learner_forward")
        self.assertFalse(rollout["public_baseline_skipped_forward"])
        self.assertNotIn("_bootstrap_values_public", rollout)
        self.assertTrue(result["sessions"][0].stopped)

    def test_run_ppo_opt_out_keeps_legacy_private_bootstrap(self) -> None:
        result = self._run_async(
            public_value_baseline=False, include_public_payload=False
        )
        self.assertIsNone(result["caught_error"])
        self.assertFalse(result["child_configs"][0]["public_value_bootstrap"])
        self.assertFalse(result["child_configs"][0]["capture_value_pub"])
        summary = result["summary"]
        self.assertIsNotNone(summary)
        self.assertFalse(summary["runtime_config"]["async_public_value_bootstrap"])
        self.assertFalse(summary["runtime_config"]["collector_capture_value_pub"])
        self.assertFalse(summary["async_ring_buffer"]["public_value_bootstrap"])
        rollout = summary["cycles"][0]["rollout"]
        self.assertFalse(rollout["public_value_baseline"])
        self.assertFalse(rollout["public_bootstrap_baseline"])
        self.assertIsNone(rollout["public_bootstrap_source"])

    def test_run_ppo_async_missing_public_bootstrap_fails_fast(self) -> None:
        result = self._run_async(
            public_value_baseline=True,
            include_public_payload=False,
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, RuntimeError)
        self.assertIn("public bootstrap", str(err))
        self.assertIn("mixing", str(err))
        self.assertIsNone(result["summary"])
        session = result["sessions"][0]
        self.assertTrue(session.closed)
        self.assertTrue(session._cleaned)

    def test_run_ppo_privileged_lag1_public_bootstrap_public_only_offset(
        self,
    ) -> None:
        result = self._run_async(
            public_value_baseline=True,
            prefetch_mode="lag1",
            cycles=2,
        )
        self.assertIsNone(result["caught_error"])
        child_cfg = result["child_configs"][0]
        self.assertEqual(child_cfg["prefetch_mode"], "lag1")
        self.assertTrue(child_cfg["ack_weights_applied"])
        self.assertTrue(child_cfg["public_value_bootstrap"])
        summary = result["summary"]
        self.assertIsNotNone(summary)
        self.assertEqual(summary["runtime_config"]["async_prefetch_mode"], "lag1")
        ring = summary["async_ring_buffer"]
        self.assertEqual(ring["prefetch_mode"], "lag1")
        self.assertTrue(ring["public_value_bootstrap"])
        self.assertEqual(ring["policy_lag_cycles_by_cycle"], [0, 1])
        events = result["events"]
        # Exact lag1 ack protocol for 2 cycles: prime send -> prime ack;
        # prefetch gen1 -> update -> ack1 -> publish gen2; final cycle has no
        # prefetch so it only updates/publishes gen3.
        self.assertEqual(
            events,
            [
                ("publish", 1),
                ("send", 0, 1),
                ("ack", 1),
                ("send", 1, 1),
                ("update",),
                ("ack", 1),
                ("publish", 2),
                ("update",),
                ("publish", 3),
            ],
        )
        for idx, rec in enumerate(summary["cycles"]):
            rollout = rec["rollout"]
            self.assertTrue(rollout["public_value_baseline"])
            self.assertTrue(rollout["public_bootstrap_baseline"])
            # lag1 producer tail bootstrap stays public-only (never V_priv).
            self.assertEqual(rollout["public_bootstrap_source"], "producer")
            # Legacy privileged critic falls back to learner public forward.
            self.assertEqual(rollout["public_baseline_source"], "learner_forward")
            self.assertFalse(rollout["public_baseline_skipped_forward"])
            self.assertNotIn("_bootstrap_values_public", rollout)
            self.assertNotIn("_bootstrap_values", rollout)
            ar = rec["async_ring"]
            self.assertEqual(ar["prefetch_mode"], "lag1")
            self.assertEqual(ar["policy_lag_cycles"], idx)
            self.assertEqual(ar["public_baseline_source"], "learner_forward")
            self.assertFalse(ar["public_baseline_skipped_forward"])
            self.assertEqual(
                ar["public_bootstrap_behavior_weight_generation"], 1
            )
            self.assertEqual(
                ar["public_baseline_learner_weight_generation"], idx + 1
            )
            self.assertEqual(
                ar["public_bootstrap_lag_offset_cycles"],
                ar["policy_lag_cycles"],
            )
        self.assertTrue(result["sessions"][0].stopped)
        self.assertTrue(result["sessions"][0]._cleaned)

    def test_run_ppo_privileged_lag1_missing_public_bootstrap_fails_fast(
        self,
    ) -> None:
        result = self._run_async(
            public_value_baseline=True,
            include_public_payload=False,
            prefetch_mode="lag1",
            cycles=2,
            capture_error=True,
        )
        err = result["caught_error"]
        self.assertIsInstance(err, RuntimeError)
        self.assertIn("public bootstrap", str(err))
        self.assertIn("mixing", str(err))
        self.assertIsNone(result["summary"])
        session = result["sessions"][0]
        self.assertTrue(session.closed)
        self.assertTrue(session._cleaned)


if __name__ == "__main__":
    unittest.main()
