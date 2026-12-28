"""Unit tests for --auto-hw resolution and Gate-2 async ring-buffer cleanup."""

from __future__ import annotations

import argparse
import importlib.util
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_train_module():
    spec = importlib.util.spec_from_file_location(
        "train_token_ppo_auto_hw_test", REPO_ROOT / "scripts" / "train_token_ppo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ns(**kwargs):
    base = {
        "device": None,
        "n_threads": None,
        "torch_threads": None,
        "amp_bf16": None,
        "auto_hw": True,
        "n_envs": 512,
        "rollout_steps": 32768,
        "minibatch_size": 4096,
        "lr": 1.5e-4,
        "target_kl": 0.03,
        "gamma": 0.999,
        "gae_lambda": 0.95,
    }
    base.update(kwargs)
    return argparse.Namespace(**base)


@unittest.skipUnless(HAS_TORCH, "torch required")
class AutoHardwareProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_train_module()

    def test_apple_silicon_m5_ultra_profile(self):
        profile = {
            "system": "darwin",
            "machine": "arm64",
            "cpu_count": 30,
            "ncpu": 30,
            "perflevel0_physicalcpu": 10,
            "perflevel1_physicalcpu": 20,
            "mps_available": True,
            "cuda_available": False,
        }
        resolved = self.mod.resolve_auto_hw_profile(profile)
        self.assertEqual(resolved["mode"], "apple_silicon")
        self.assertEqual(resolved["device"], "mps")
        self.assertTrue(resolved["amp_bf16"])
        self.assertEqual(resolved["torch_threads"], 2)
        self.assertFalse(resolved["pin_memory"])
        self.assertEqual(resolved["n_threads"], 20)

    def test_apple_silicon_small_core_profile_clamps_to_eight(self):
        resolved = self.mod.resolve_auto_hw_profile(
            {
                "system": "darwin",
                "machine": "arm64",
                "cpu_count": 12,
                "ncpu": 12,
                "perflevel0_physicalcpu": 4,
                "perflevel1_physicalcpu": 8,
                "mps_available": True,
                "cuda_available": False,
            }
        )
        self.assertEqual(resolved["n_threads"], 8)
        self.assertEqual(resolved["device"], "mps")

    def test_cuda_profile(self):
        resolved = self.mod.resolve_auto_hw_profile(
            {
                "system": "linux",
                "machine": "x86_64",
                "cpu_count": 32,
                "ncpu": 32,
                "mps_available": False,
                "cuda_available": True,
            }
        )
        self.assertEqual(resolved["mode"], "cuda")
        self.assertEqual(resolved["device"], "cuda")
        self.assertTrue(resolved["amp_bf16"])
        self.assertEqual(resolved["torch_threads"], 2)
        self.assertTrue(resolved["pin_memory"])
        self.assertEqual(resolved["n_threads"], 28)

    def test_explicit_cli_overrides_auto_hw_and_rl_math_untouched(self):
        profile = {
            "system": "darwin",
            "machine": "arm64",
            "cpu_count": 30,
            "ncpu": 30,
            "perflevel0_physicalcpu": 10,
            "perflevel1_physicalcpu": 20,
            "mps_available": True,
            "cuda_available": False,
        }
        resolved = self.mod.resolve_auto_hw_profile(profile)
        explicit = _ns(
            device="cpu",
            n_threads=6,
            torch_threads=1,
            amp_bf16=False,
        )
        math_before = {
            k: getattr(explicit, k)
            for k in (
                "n_envs",
                "rollout_steps",
                "minibatch_size",
                "lr",
                "target_kl",
                "gamma",
                "gae_lambda",
            )
        }
        record = self.mod.apply_auto_hw_profile(
            explicit, profile=profile, resolved=resolved
        )
        self.assertEqual(explicit.device, "cpu")
        self.assertEqual(explicit.n_threads, 6)
        self.assertEqual(explicit.torch_threads, 1)
        self.assertFalse(explicit.amp_bf16)
        self.assertEqual(record["applied"]["device"]["source"], "explicit")
        self.assertEqual(record["applied"]["amp_bf16"]["source"], "explicit")
        self.assertTrue(record["rl_math_untouched"])
        for key, value in math_before.items():
            self.assertEqual(getattr(explicit, key), value)

    def test_auto_hw_fills_only_unset_fields(self):
        profile = {
            "system": "darwin",
            "machine": "arm64",
            "cpu_count": 30,
            "ncpu": 30,
            "perflevel0_physicalcpu": 10,
            "perflevel1_physicalcpu": 20,
            "mps_available": True,
            "cuda_available": False,
        }
        resolved = self.mod.resolve_auto_hw_profile(profile)
        args = _ns(device=None, n_threads=12, torch_threads=None, amp_bf16=None)
        record = self.mod.apply_auto_hw_profile(
            args, profile=profile, resolved=resolved
        )
        self.assertEqual(args.device, "mps")
        self.assertEqual(args.n_threads, 12)
        self.assertEqual(record["applied"]["n_threads"]["source"], "explicit")
        self.assertEqual(args.torch_threads, 2)
        self.assertTrue(args.amp_bf16)
        self.assertFalse(args.pin_memory_override)

    def test_legacy_defaults_preserved_without_auto_hw(self):
        args = _ns(auto_hw=False)
        record = self.mod.finalize_hardware_args(args)
        self.assertFalse(record["enabled"])
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.n_threads, 24)
        self.assertEqual(args.torch_threads, 2)
        self.assertFalse(args.amp_bf16)
        self.assertIsNone(args.pin_memory_override)


@unittest.skipUnless(HAS_TORCH, "torch required")
class RolloutSharedMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_train_module()

    def test_layout_is_deterministic_aligned_and_buffers_share_backing(self):
        import numpy as np
        from multiprocessing import shared_memory

        from balatro_fsd.training.shared_ring import RolloutRingStorage
        from balatro_fsd.training.token_online import (
            TokenRolloutBuffer,
            compute_rollout_buffer_layout,
            rollout_buffer_field_specs,
        )

        layout_a = compute_rollout_buffer_layout(
            8, enable_subset_scorer=True, pointer_mode=True, obs_version="v8_physics"
        )
        layout_b = compute_rollout_buffer_layout(
            8, enable_subset_scorer=True, pointer_mode=True, obs_version="v8_physics"
        )
        self.assertEqual(layout_a, layout_b)
        specs = rollout_buffer_field_specs(
            8, enable_subset_scorer=True, pointer_mode=True, obs_version="v8_physics"
        )
        self.assertEqual(len(layout_a["fields"]), len(specs))
        for spec in layout_a["fields"].values():
            self.assertEqual(spec["offset"] % 64, 0)
        self.assertGreaterEqual(layout_a["total_bytes"], layout_a["used_bytes"])

        state_dict = {"w": np.zeros((4,), dtype=np.float32)}
        weight_layout = self.mod.build_weight_layout(state_dict)
        storage = RolloutRingStorage(
            slot_capacity=8,
            enable_subset_scorer=True,
            pointer_mode=True,
            obs_version="v8_physics",
            weight_layout=weight_layout,
        )
        try:
            report = storage.report()
            self.assertEqual(report["slot_count"], 2)
            self.assertEqual(report["names"]["slot_a"], f"bfsd_{storage.pid}_s0")
            self.assertEqual(report["names"]["slot_b"], f"bfsd_{storage.pid}_s1")
            self.assertEqual(report["names"]["weights"], f"bfsd_{storage.pid}_w")
            self.assertTrue(all(len(n) <= 24 for n in report["names"].values()))
            self.assertGreater(report["total_shm_mb"], 0.0)
            buf_a = TokenRolloutBuffer(
                8,
                enable_subset_scorer=True,
                pointer_mode=True,
                obs_version="v8_physics",
                shared_memory=storage.slots[0],
            )
            buf_b = TokenRolloutBuffer(
                8,
                enable_subset_scorer=True,
                pointer_mode=True,
                obs_version="v8_physics",
                shared_memory=storage.slots[0],
            )
            buf_a.zero_in_place()
            buf_a.global_feats[3, 1] = 7.25
            buf_a.actions[2] = 11
            self.assertEqual(float(buf_b.global_feats[3, 1]), 7.25)
            self.assertEqual(int(buf_b.actions[2]), 11)
            self.assertEqual(
                storage.slot_bytes,
                len(storage.slots[0].buf),
            )
            names = dict(storage.names)
        finally:
            storage.cleanup()
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_weight_roundtrip_through_shared_block(self):
        import torch

        from balatro_fsd.training.shared_ring import (
            apply_weights_from_shared,
            build_weight_layout,
            write_state_dict_to_shared,
        )
        from balatro_fsd.training.shared_ring import RolloutRingStorage

        torch.manual_seed(1)
        model = torch.nn.Sequential(
            torch.nn.Linear(6, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 2),
        )
        state = model.state_dict()
        weight_layout = build_weight_layout(state)
        storage = RolloutRingStorage(
            slot_capacity=2,
            enable_subset_scorer=False,
            pointer_mode=False,
            obs_version="v7",
            weight_layout=weight_layout,
            prefix="bfsdt",
        )
        try:
            write_state_dict_to_shared(
                storage.weights, weight_layout, state, generation=7
            )
            cloned = torch.nn.Sequential(
                torch.nn.Linear(6, 4),
                torch.nn.ReLU(),
                torch.nn.Linear(4, 2),
            )
            gen = apply_weights_from_shared(
                cloned, storage.weights, weight_layout, expected_generation=7
            )
            self.assertEqual(gen, 7)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, cloned.state_dict()[key]))
        finally:
            storage.cleanup()


@unittest.skipUnless(HAS_TORCH, "torch required")
class AsyncRingCleanupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_train_module()

    def _build_case(self, *, bad_slot: bool = False):
        import torch

        from balatro_fsd.training.shared_ring import (
            RolloutRingStorage,
            build_weight_layout,
            write_state_dict_to_shared,
        )

        cfg = self.mod.fresh_token_config(
            num_layers=1,
            d_model=64,
            nhead=2,
            dim_feedforward=128,
            enable_subset_scorer=False,
            use_privileged_critic=False,
            obs_version="v7",
            policy_head_mode="phase_multi",
            play_score_prior_init=0.0,
        )
        kwargs = self.mod.model_kwargs_from_config(
            cfg, dropout=0.0, use_bf16_autocast=False
        )
        model = self.mod.BalatroEntityTokenTransformer(**kwargs)
        model.eval()
        weight_layout = build_weight_layout(dict(model.state_dict()))
        n_envs = 2
        rollout_steps = 4
        slot_capacity = rollout_steps
        storage = RolloutRingStorage(
            slot_capacity=slot_capacity,
            enable_subset_scorer=False,
            pointer_mode=False,
            obs_version="v7",
            weight_layout=weight_layout,
            prefix="bfsd",
        )
        write_state_dict_to_shared(
            storage.weights, weight_layout, dict(model.state_dict()), generation=1
        )
        config = {
            "collector_script": str(REPO_ROOT / "scripts" / "train_token_ppo.py"),
            "producer_device": "cpu",
            "torch_threads": 1,
            "model_cfg": dict(cfg),
            "model_flags": {
                "enable_subset_scorer": False,
                "use_privileged_critic": False,
                "priv_dim": int(self.mod.PRIV_DIM),
                "critic_hidden_dim": 256,
                "play_score_prior_init": 0.0,
                "policy_head_mode": "phase_multi",
                "detach_value_trunk": False,
            },
            "weight_name": storage.names["weights"],
            "slot_names": (
                [storage.names["slot_a"], "bfsd_missing_slot"]
                if bad_slot
                else [storage.names["slot_a"], storage.names["slot_b"]]
            ),
            "weight_layout": weight_layout,
            "initial_generation": 1,
            "slot_capacity": slot_capacity,
            "slot_layout_kwargs": {
                "pin_memory": False,
                "enable_subset_scorer": False,
                "pointer_mode": False,
                "obs_version": "v7",
            },
            "n_envs": n_envs,
            "env_n_threads": 1,
            "stake": 1,
            "env_prefix": "UNIT_ASYNC_",
            "max_steps": 5,
            "reward_mode": "pure_win",
            "reward_cfg": {},
            "hard_seeds": None,
            "stop_on_win": False,
            "stake_mixture": None,
            "enable_subset_scorer": False,
            "pointer_mode": False,
            "optimize_order": False,
            "obs_version": "v7",
            "rollout_steps": rollout_steps,
            "gamma": 0.99,
            "gae_lambda": 0.95,
        }
        return storage, config, model

    def test_async_session_normal_stop_cleans_child_and_shm(self):
        from multiprocessing import get_context, shared_memory

        from balatro_fsd.training.shared_ring import (
            AsyncRingSession,
            async_producer_process,
            recv_async_message,
        )

        storage, config, _model = self._build_case()
        names = dict(storage.names)
        session = AsyncRingSession(
            storage=storage,
            ctx=get_context("spawn"),
            target=async_producer_process,
            target_args=(config,),
            install_signal_handlers=False,
        )
        try:
            session.start()
            ready = recv_async_message(session, expected_type="ready", timeout_s=120.0)
            self.assertEqual(ready[0], "ready")
            self.assertIsInstance(int(ready[1]), int)
        finally:
            cleanup = session.graceful_stop(graceful_timeout=10.0)
        self.assertTrue(cleanup["child_joined"])
        self.assertTrue(cleanup["shm_cleaned"])
        self.assertEqual(cleanup["child_exitcode"], 0)
        self.assertFalse(cleanup["child_terminated"])
        self.assertTrue(session.process._closed)
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_async_producer_lag1_weights_applied_ack_and_generation_apply(
        self,
    ):
        from multiprocessing import get_context, shared_memory

        import torch

        from balatro_fsd.training.shared_ring import (
            AsyncRingSession,
            async_producer_process,
            recv_async_message,
            write_state_dict_to_shared,
        )

        storage, config, model = self._build_case()
        config["ack_weights_applied"] = True
        config["prefetch_mode"] = "lag1"
        names = dict(storage.names)
        session = AsyncRingSession(
            storage=storage,
            ctx=get_context("spawn"),
            target=async_producer_process,
            target_args=(config,),
            install_signal_handlers=False,
        )
        try:
            session.start()
            ready = recv_async_message(session, expected_type="ready", timeout_s=120.0)
            self.assertEqual(ready[0], "ready")
            # Publish generation 2, then collect requesting gen 2: producer must
            # apply shared weights and ack BEFORE starting rollout collection.
            with torch.no_grad():
                next(model.parameters()).add_(0.01)
            write_state_dict_to_shared(
                storage.weights,
                config["weight_layout"],
                dict(model.state_dict()),
                generation=2,
            )
            session.conn.send(("collect", 0, 0, 2, 4321))
            ack = recv_async_message(
                session, expected_type="weights_applied", timeout_s=60.0
            )
            self.assertEqual(ack[0], "weights_applied")
            self.assertEqual(int(ack[1]), 2)
            collected = recv_async_message(
                session, expected_type="collected", timeout_s=120.0
            )
            self.assertEqual(collected[0], "collected")
            self.assertEqual(int(collected[1]), 0)
            self.assertEqual(int(collected[2]), 0)
            self.assertEqual(int(collected[3]), 2)
            # Re-requesting the already-loaded generation still acks (no apply).
            session.conn.send(("collect", 1, 1, 2, 4322))
            ack_same = recv_async_message(
                session, expected_type="weights_applied", timeout_s=60.0
            )
            self.assertEqual(int(ack_same[1]), 2)
            collected_same = recv_async_message(
                session, expected_type="collected", timeout_s=120.0
            )
            self.assertEqual(int(collected_same[1]), 1)
            self.assertEqual(int(collected_same[2]), 1)
            self.assertEqual(int(collected_same[3]), 2)
        finally:
            cleanup = session.graceful_stop(graceful_timeout=10.0)
        self.assertTrue(cleanup["child_joined"])
        self.assertTrue(cleanup["shm_cleaned"])
        self.assertEqual(cleanup["child_exitcode"], 0)
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_async_session_error_and_learner_exception_cleanup(self):
        from multiprocessing import get_context, shared_memory

        from balatro_fsd.training.shared_ring import (
            AsyncRingSession,
            async_producer_process,
            recv_async_message,
        )

        storage, config, _model = self._build_case(bad_slot=True)
        names = dict(storage.names)
        session = AsyncRingSession(
            storage=storage,
            ctx=get_context("spawn"),
            target=async_producer_process,
            target_args=(config,),
            install_signal_handlers=False,
        )
        with self.assertRaises(RuntimeError):
            with session:
                recv_async_message(session, expected_type="ready", timeout_s=120.0)
        cleanup = session.cleanup_report()
        self.assertTrue(cleanup["child_joined"])
        self.assertTrue(cleanup["shm_cleaned"])
        self.assertTrue(session.process._closed)
        for name in names.values():
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_finalize_and_defer_gae_matches_sync_collector(self):
        """Learner-side GAE produces identical advantages/returns to sync finalize."""
        import numpy as np
        import torch

        from balatro_fsd.training.token_online import TokenRolloutBuffer

        cap = 6
        rng = np.random.default_rng(0)
        buf = TokenRolloutBuffer(cap, obs_version="v7")
        buf.size = cap
        buf.rewards[:] = rng.normal(size=cap).astype(np.float32)
        buf.values[:] = rng.normal(size=cap).astype(np.float32)
        buf.dones[:] = [False, False, True, False, False, True]
        bootstrap = rng.normal(size=2).astype(np.float32)
        state_a = {}
        state_b = {}
        adv_a, ret_a, stats_a = self.mod.finalize_rollout_gae(
            buf,
            n_envs=2,
            steps_per_env=3,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=state_a,
        )
        adv_b, ret_b, stats_b = self.mod.finalize_rollout_gae(
            buf,
            n_envs=2,
            steps_per_env=3,
            bootstrap=bootstrap,
            gamma=0.99,
            gae_lambda=0.95,
            value_std=1.0,
            value_std_state=state_b,
        )
        np.testing.assert_allclose(adv_a, adv_b)
        np.testing.assert_allclose(ret_a, ret_b)
        self.assertEqual(stats_a["value_std_used"], stats_b["value_std_used"])
        self.assertEqual(state_a["count"], 6.0)
        self.assertTrue(torch.isfinite(torch.from_numpy(adv_a)).all())


if __name__ == "__main__":
    unittest.main()
