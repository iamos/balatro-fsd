"""Shared-memory ping-pong ring buffer and spawned producer process for Async PPO.

The learner (main process) owns one contiguous POSIX shared-memory block per rollout
slot (``bfsd_<pid>_s0`` / ``bfsd_<pid>_s1``) plus one small weight-sync block
(``bfsd_<pid>_w``).  Every rollout tensor lives at a deterministic 64-byte-aligned byte
offset inside its slot block; only raw transitions are written by the producer.

All cleanup is idempotent and guaranteed via ``try/finally`` plus SIGTERM/SIGINT handlers
in the parent, and child close-only attachment cleanup in the producer process.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import sys
import threading
import traceback
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from balatro_fsd.training.token_online import (
    compute_rollout_buffer_layout,
    rollout_buffer_field_specs,
)

_WEIGHT_HEADER_BYTES = 64
_ALIGN_BYTES = 64


def _align_up(value: int, alignment: int = _ALIGN_BYTES) -> int:
    align = max(1, int(alignment))
    return ((int(value) + align - 1) // align) * align


def shm_block_name(prefix: str, pid: int, suffix: str) -> str:
    """Return a short POSIX shm name (``bfsd_<pid>_s0``: max 15 chars)."""
    name = f"{prefix}_{int(pid)}_{suffix}"
    # POSIX/macOS shm_open names are limited to 31 bytes including the leading slash.
    if len(name) > 30:
        raise ValueError(f"shared-memory name too long: {name!r}")
    return name


def build_weight_layout(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Build a deterministic aligned byte layout for a model state_dict."""
    fields: dict[str, dict[str, Any]] = {}
    offset = _WEIGHT_HEADER_BYTES
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        shape = tuple(int(x) for x in getattr(tensor, "shape", ()))
        if hasattr(tensor, "detach"):
            dtype_str = str(tensor.dtype).replace("torch.", "")
            if dtype_str == "bfloat16":
                raise ValueError("bfloat16 state_dict tensors are unsupported in shared weights")
            np_dtype = np.dtype(dtype_str)
        else:
            np_dtype = np.dtype(np.asarray(tensor).dtype)
        off = _align_up(offset, _ALIGN_BYTES)
        nbytes = int(np.prod(shape, dtype=np.int64)) * int(np_dtype.itemsize)
        fields[str(key)] = {
            "offset": int(off),
            "shape": list(shape),
            "dtype": np_dtype.name,
            "nbytes": int(nbytes),
        }
        offset = off + nbytes
    return {
        "header_bytes": int(_WEIGHT_HEADER_BYTES),
        "alignment": int(_ALIGN_BYTES),
        "fields": fields,
        "used_bytes": int(offset),
        "total_bytes": int(_align_up(offset, 4096)),
    }


def write_state_dict_to_shared(
    shm: Any,
    layout: dict[str, Any],
    state_dict: dict[str, Any],
    *,
    generation: int,
    return_cpu_dict: bool = False,
) -> dict[str, np.ndarray] | None:
    """Copy all state_dict tensors into the shared weight block and publish generation."""
    fields = layout["fields"]
    missing = [k for k in fields if k not in state_dict]
    extra = [k for k in state_dict if k not in fields]
    if missing or extra:
        raise ValueError(
            f"state_dict/weight-layout mismatch: missing={missing[:4]} extra={extra[:4]}"
        )
    cpu_out: dict[str, np.ndarray] | None = {} if return_cpu_dict else None
    # Batch non-CPU tensor D2H transfers by dtype (166 MPS syncs -> 1-2 syncs).
    by_dtype: dict[Any, list[Any]] = {}
    by_dtype_keys: dict[Any, list[tuple[str, int, int, tuple[int, ...]]]] = {}
    offset_by_dtype: dict[Any, int] = {}
    cpu_arrays: dict[str, np.ndarray] = {}
    for key, spec in fields.items():
        src = state_dict[key]
        if hasattr(src, "detach") and hasattr(src, "device") and src.device.type != "cpu":
            dt = src.dtype
            flat = src.detach().reshape(-1)
            lst = by_dtype.setdefault(dt, [])
            meta = by_dtype_keys.setdefault(dt, [])
            start = offset_by_dtype.get(dt, 0)
            n_el = int(flat.numel())
            lst.append(flat)
            meta.append((key, start, n_el, tuple(int(x) for x in spec["shape"])))
            offset_by_dtype[dt] = start + n_el
        else:
            if hasattr(src, "detach"):
                src = src.detach().numpy()
            cpu_arrays[key] = np.ascontiguousarray(np.asarray(src))
    for dt, flats in by_dtype.items():
        if not flats:
            continue
        import torch

        flat_np = torch.cat(flats, dim=0).to("cpu").numpy()
        for key, start, n_el, shp in by_dtype_keys[dt]:
            cpu_arrays[key] = flat_np[start : start + n_el].reshape(shp)
    for key, spec in fields.items():
        src_arr = cpu_arrays[key]
        dst = np.ndarray(
            tuple(int(x) for x in spec["shape"]),
            dtype=np.dtype(spec["dtype"]),
            buffer=shm.buf,
            offset=int(spec["offset"]),
        )
        dst[...] = src_arr.reshape(dst.shape)
        if cpu_out is not None:
            cpu_out[key] = dst
    header = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=0)
    header[0] = int(generation)
    return cpu_out


def model_weight_hashes_from_shared(
    shm: Any,
    layout: dict[str, Any],
    *,
    key_order: list[str] | tuple[str, ...] | None = None,
) -> dict[str, str]:
    """Compute all/actor/critic/macro_trunk/subset SHA-256 digests from shared memory bytes.

    Matches `model_weight_hashes(model)` bit-identically when `key_order` matches
    `model.state_dict().keys()`.
    """
    import hashlib

    from balatro_fsd.training.checkpoint import CRITIC_PARAM_PREFIXES

    hashers = {
        "all": hashlib.sha256(),
        "actor": hashlib.sha256(),
        "critic": hashlib.sha256(),
        "macro_trunk": hashlib.sha256(),
        "subset": hashlib.sha256(),
    }
    subset_prefixes = ("play_scorer.", "disc_scorer.")
    fields = layout["fields"]
    order = key_order if key_order is not None else fields.keys()
    for name in order:
        spec = fields[name]
        arr = np.ndarray(
            tuple(int(x) for x in spec["shape"]),
            dtype=np.dtype(spec["dtype"]),
            buffer=shm.buf,
            offset=int(spec["offset"]),
        )
        name_bytes = name.encode("utf-8")
        # Zero-copy byte view over the shared-memory tensor (no intermediate bytes copy).
        raw = memoryview(arr).cast("B")
        hashers["all"].update(name_bytes)
        hashers["all"].update(raw)
        in_critic = name.startswith(CRITIC_PARAM_PREFIXES)
        in_subset = name.startswith(subset_prefixes)
        if not in_critic:
            hashers["actor"].update(name_bytes)
            hashers["actor"].update(raw)
            if not in_subset:
                hashers["macro_trunk"].update(name_bytes)
                hashers["macro_trunk"].update(raw)
        if in_critic:
            hashers["critic"].update(name_bytes)
            hashers["critic"].update(raw)
        if in_subset:
            hashers["subset"].update(name_bytes)
            hashers["subset"].update(raw)
    return {key: h.hexdigest() for key, h in hashers.items()}


def read_weight_generation(shm: Any) -> int:
    header = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=0)
    return int(header[0])


def apply_weights_from_shared(
    model: Any,
    shm: Any,
    layout: dict[str, Any],
    *,
    expected_generation: int | None = None,
) -> int:
    """Load shared-memory weights into ``model`` (child producer side)."""
    import torch

    generation = read_weight_generation(shm)
    if expected_generation is not None and int(generation) != int(expected_generation):
        raise RuntimeError(
            f"shared weight generation mismatch: expected {expected_generation}, got {generation}"
        )
    fields = layout["fields"]
    model_state = model.state_dict()
    missing = [k for k in fields if k not in model_state]
    extra = [k for k in model_state if k not in fields]
    if missing or extra:
        raise ValueError(
            f"model/weight-layout mismatch: missing={missing[:4]} extra={extra[:4]}"
        )
    with torch.no_grad():
        for key, tensor in model_state.items():
            spec = fields[key]
            arr = np.ndarray(
                tuple(int(x) for x in spec["shape"]),
                dtype=np.dtype(spec["dtype"]),
                buffer=shm.buf,
                offset=int(spec["offset"]),
            )
            tensor.copy_(torch.from_numpy(arr))
    return int(generation)


class RolloutRingStorage:
    """Owns the two contiguous rollout-slot blocks and one weight-sync block."""

    def __init__(
        self,
        *,
        slot_capacity: int,
        enable_subset_scorer: bool,
        pointer_mode: bool,
        obs_version: str,
        weight_layout: dict[str, Any],
        use_physics_skip: bool = False,
        physics_skip_dim: int = 64,
        prefix: str = "bfsd",
        pid: int | None = None,
    ) -> None:
        self.pid = int(pid if pid is not None else os.getpid())
        self.prefix = str(prefix)
        self.slot_capacity = int(slot_capacity)
        self.slot_layout = compute_rollout_buffer_layout(
            slot_capacity,
            enable_subset_scorer=enable_subset_scorer,
            pointer_mode=pointer_mode,
            obs_version=obs_version,
            use_physics_skip=use_physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        self.weight_layout = dict(weight_layout)
        self.slot_bytes = int(self.slot_layout["total_bytes"])
        self.weight_bytes = int(self.weight_layout["total_bytes"])
        self.names: dict[str, str] = {
            "slot_a": shm_block_name(self.prefix, self.pid, "s0"),
            "slot_b": shm_block_name(self.prefix, self.pid, "s1"),
            "weights": shm_block_name(self.prefix, self.pid, "w"),
        }
        self.slots: list[Any] = []
        self.weights: Any | None = None
        self._created: list[Any] = []
        self._cleaned = False
        try:
            for key in ("slot_a", "slot_b"):
                shm = shared_memory.SharedMemory(
                    create=True, size=self.slot_bytes, name=self.names[key]
                )
                self._created.append(shm)
                self.slots.append(shm)
            self.weights = shared_memory.SharedMemory(
                create=True, size=self.weight_bytes, name=self.names["weights"]
            )
            self._created.append(self.weights)
        except BaseException:
            self.cleanup()
            raise

    @property
    def total_shm_bytes(self) -> int:
        return int(2 * self.slot_bytes + self.weight_bytes)

    def report(self) -> dict[str, Any]:
        return {
            "names": dict(self.names),
            "slot_count": 2,
            "slot_capacity": int(self.slot_capacity),
            "slot_size_bytes": int(self.slot_bytes),
            "slot_size_mb": round(self.slot_bytes / (1024.0 * 1024.0), 3),
            "weight_size_bytes": int(self.weight_bytes),
            "weight_size_mb": round(self.weight_bytes / (1024.0 * 1024.0), 3),
            "total_shm_bytes": int(self.total_shm_bytes),
            "total_shm_mb": round(self.total_shm_bytes / (1024.0 * 1024.0), 3),
            "fields_per_slot": len(self.slot_layout["fields"]),
        }

    def cleanup(self) -> None:
        if self._cleaned and not self._created:
            return
        created = list(self._created)
        self._created.clear()
        self.slots.clear()
        self.weights = None
        for shm in created:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            except Exception:
                pass
        self._cleaned = True


class AsyncRingSession:
    """Owns the spawned producer child process and guarantees join/shutdown cleanup."""

    def __init__(
        self,
        *,
        storage: RolloutRingStorage,
        ctx: Any,
        target: Any,
        target_args: tuple[Any, ...] = (),
        install_signal_handlers: bool = True,
    ) -> None:
        self.storage = storage
        self.ctx = ctx
        self.target = target
        self.target_args = tuple(target_args)
        self.install_signal_handlers = bool(install_signal_handlers)
        self._parent_conn, self._child_conn = ctx.Pipe(duplex=True)
        self.process: Any | None = None
        self._prev_handlers: dict[int, Any] = {}
        self._closed = False
        self.cleanup_info: dict[str, Any] = {
            "child_started": False,
            "child_joined": False,
            "child_terminated": False,
            "child_killed": False,
            "child_exitcode": None,
            "shm_cleaned": False,
            "signals_restored": False,
        }

    @property
    def conn(self) -> Any:
        return self._parent_conn

    def _signal_handler(self, signum: int, _frame: Any) -> None:
        raise SystemExit(128 + int(signum))

    def start(self) -> "AsyncRingSession":
        if self.process is not None:
            raise RuntimeError("AsyncRingSession already started")
        proc = self.ctx.Process(
            target=self.target,
            args=(self._child_conn, *self.target_args),
            name="bfsd-async-producer",
            daemon=True,
        )
        proc.start()
        self.process = proc
        self.cleanup_info["child_started"] = True
        try:
            self._child_conn.close()
        except Exception:
            pass
        if self.install_signal_handlers:
            try:
                if threading.current_thread() is threading.main_thread():
                    for sig in (signal.SIGTERM, signal.SIGINT):
                        self._prev_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, self._signal_handler)
            except Exception:
                self._restore_signal_handlers()
        return self

    def _restore_signal_handlers(self) -> None:
        for sig, prev in list(self._prev_handlers.items()):
            try:
                signal.signal(sig, prev)
            except Exception:
                pass
        self._prev_handlers.clear()
        self.cleanup_info["signals_restored"] = True

    def __enter__(self) -> "AsyncRingSession":
        return self.start()

    def close(self, *, graceful_timeout: float = 5.0) -> dict[str, Any]:
        if self._closed:
            return dict(self.cleanup_info)
        self._closed = True
        self._restore_signal_handlers()
        proc = self.process
        if proc is not None:
            if proc.is_alive() and graceful_timeout > 0:
                try:
                    proc.join(timeout=float(graceful_timeout))
                except Exception:
                    pass
            if proc.is_alive():
                try:
                    proc.terminate()
                    self.cleanup_info["child_terminated"] = True
                except Exception:
                    pass
                try:
                    proc.join(timeout=3.0)
                except Exception:
                    pass
            if proc.is_alive():
                try:
                    proc.kill()
                    self.cleanup_info["child_killed"] = True
                except Exception:
                    pass
                try:
                    proc.join(timeout=2.0)
                except Exception:
                    pass
            try:
                self.cleanup_info["child_joined"] = not proc.is_alive()
                self.cleanup_info["child_exitcode"] = proc.exitcode
            finally:
                try:
                    proc.close()
                except Exception:
                    pass
        for conn in (self._parent_conn, self._child_conn):
            try:
                conn.close()
            except Exception:
                pass
        try:
            self.storage.cleanup()
            self.cleanup_info["shm_cleaned"] = True
        except Exception as exc:
            self.cleanup_info["shm_cleaned"] = False
            self.cleanup_info["shm_cleanup_error"] = f"{type(exc).__name__}: {exc}"
        return dict(self.cleanup_info)

    def graceful_stop(self, *, graceful_timeout: float = 5.0) -> dict[str, Any]:
        if self.process is not None and self.process.is_alive():
            try:
                self._parent_conn.send(("stop",))
            except Exception:
                pass
        return self.close(graceful_timeout=graceful_timeout)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close(graceful_timeout=0.2 if exc_type is not None else 5.0)
        return False

    def cleanup_report(self) -> dict[str, Any]:
        return dict(self.cleanup_info)


def recv_async_message(
    session: AsyncRingSession,
    *,
    expected_type: str | None = None,
    timeout_s: float = 600.0,
) -> tuple[Any, ...]:
    """Wait for one producer message, raising on child death/error/timeout."""
    import time

    conn = session.conn
    deadline = time.monotonic() + float(timeout_s)
    msg: tuple[Any, ...] | None = None
    while msg is None:
        if conn.poll(0.25):
            msg = conn.recv()
            break
        proc = session.process
        if proc is not None and not proc.is_alive():
            if conn.poll(0.05):
                msg = conn.recv()
                break
            raise RuntimeError(
                f"async producer exited before sending a message "
                f"(exitcode={proc.exitcode})"
            )
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"timed out after {timeout_s:.1f}s waiting for async producer"
            )
    if not msg:
        raise RuntimeError("empty message from async producer")
    if msg[0] == "error":
        detail = msg[1] if len(msg) > 1 else "unknown error"
        tb = msg[2] if len(msg) > 2 else ""
        raise RuntimeError(f"async producer error: {detail}\n{tb}")
    if expected_type is not None and msg[0] != expected_type:
        raise RuntimeError(
            f"unexpected async producer message {msg[0]!r}; expected {expected_type!r}"
        )
    return msg


def _load_collector_script(script_path: str) -> Any:
    spec = importlib.util.spec_from_file_location("_bfsd_async_collector", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load collector script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def async_producer_process(conn: Any, config: dict[str, Any]) -> None:
    """Spawned rollout-producer entry point (independent GIL + persistent env)."""
    attached: list[Any] = []
    try:
        def _child_signal(signum: int, _frame: Any) -> None:
            raise SystemExit(128 + int(signum))

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _child_signal)
            except Exception:
                pass
        import torch

        torch.set_num_threads(int(config.get("torch_threads", 2)))
        mod = _load_collector_script(str(config["collector_script"]))
        device = torch.device(str(config["producer_device"]))
        model_cfg = dict(config["model_cfg"])
        flags = dict(config["model_flags"])
        producer_bf16 = bool(config.get("producer_bf16", True)) and (
            device.type == "mps"
            or (device.type == "cuda" and torch.cuda.is_bf16_supported())
        )
        kwargs = mod.model_kwargs_from_config(
            model_cfg, dropout=0.0, use_bf16_autocast=producer_bf16
        )
        kwargs["enable_subset_scorer"] = bool(flags["enable_subset_scorer"])
        kwargs["use_privileged_critic"] = bool(flags["use_privileged_critic"])
        kwargs["priv_dim"] = int(flags["priv_dim"])
        kwargs["critic_hidden_dim"] = int(flags["critic_hidden_dim"])
        kwargs["play_score_prior_init"] = float(flags["play_score_prior_init"])
        kwargs["policy_head_mode"] = str(flags["policy_head_mode"])
        kwargs["detach_value_trunk"] = bool(flags["detach_value_trunk"])
        if "use_post_readout_queries" in flags:
            kwargs["use_post_readout_queries"] = bool(flags["use_post_readout_queries"])
        if "num_readout_queries" in flags:
            kwargs["num_readout_queries"] = int(flags["num_readout_queries"])
        if "use_split_phase_heads" in flags:
            kwargs["use_split_phase_heads"] = bool(flags["use_split_phase_heads"])
        if "readout_fuse_mode" in flags:
            kwargs["readout_fuse_mode"] = str(flags["readout_fuse_mode"])
        if "use_physics_skip" in flags:
            kwargs["use_physics_skip"] = bool(flags["use_physics_skip"])
        if "physics_skip_dim" in flags:
            kwargs["physics_skip_dim"] = int(flags["physics_skip_dim"])
        if "separate_physics_skip_heads" in flags:
            kwargs["separate_physics_skip_heads"] = bool(
                flags["separate_physics_skip_heads"]
            )
        if "use_nonlinear_physics_skip" in flags:
            kwargs["use_nonlinear_physics_skip"] = bool(
                flags["use_nonlinear_physics_skip"]
            )
        if "use_context_conditioned_physics_skip" in flags:
            kwargs["use_context_conditioned_physics_skip"] = bool(
                flags["use_context_conditioned_physics_skip"]
            )
        if "use_aux_survival_head" in flags:
            kwargs["use_aux_survival_head"] = bool(flags["use_aux_survival_head"])
        if "use_p_win_head" in flags:
            kwargs["use_p_win_head"] = bool(flags["use_p_win_head"])
        if "p_win_trunk_grad_scale" in flags:
            kwargs["p_win_trunk_grad_scale"] = float(flags["p_win_trunk_grad_scale"])
        if "use_mean_pool_readout_skip" in flags:
            kwargs["use_mean_pool_readout_skip"] = bool(
                flags["use_mean_pool_readout_skip"]
            )
        if "use_l2_readout_skip" in flags:
            kwargs["use_l2_readout_skip"] = bool(flags["use_l2_readout_skip"])
        if "use_dual_privileged_critic" in flags:
            kwargs["use_dual_privileged_critic"] = bool(
                flags["use_dual_privileged_critic"]
            )
        model = mod.BalatroEntityTokenTransformer(**kwargs)
        if hasattr(model, "use_bf16_autocast"):
            model.use_bf16_autocast = producer_bf16
        if hasattr(model, "detach_value_trunk"):
            model.detach_value_trunk = bool(flags["detach_value_trunk"])
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        weight_shm = shared_memory.SharedMemory(
            name=str(config["weight_name"]), create=False
        )
        attached.append(weight_shm)
        slot_shms = []
        for name in config["slot_names"]:
            shm = shared_memory.SharedMemory(name=str(name), create=False)
            attached.append(shm)
            slot_shms.append(shm)
        weight_layout = dict(config["weight_layout"])
        initial_generation = int(config.get("initial_generation", 0))
        apply_weights_from_shared(
            model,
            weight_shm,
            weight_layout,
            expected_generation=initial_generation,
        )

        slot_capacity = int(config["slot_capacity"])
        layout_kwargs = dict(config["slot_layout_kwargs"])
        slot_buffers = [
            mod.TokenRolloutBuffer(
                slot_capacity,
                shared_memory=shm,
                **layout_kwargs,
            )
            for shm in slot_shms
        ]
        use_pingpong = bool(
            config.get("producer_pingpong", False)
            and bool(config["pointer_mode"])
            and bool(config["enable_subset_scorer"])
            and int(config["n_envs"]) >= 2
            and int(config["n_envs"]) % 2 == 0
        )
        use_compile = bool(config.get("producer_compile", False))
        forward_fn = None
        if use_compile:
            try:
                def _infer_fwd(
                    g,
                    groups,
                    cats,
                    pad,
                    privileged=None,
                    entity_mask=None,
                    compute_pointer_entity=False,
                    physics_summary=None,
                    compute_aux_heads=False,
                ):
                    fwd_kwargs = {
                        "privileged": privileged,
                        "entity_mask": entity_mask,
                        "compute_pointer_entity": compute_pointer_entity,
                        "compute_aux_heads": compute_aux_heads,
                    }
                    if physics_summary is not None:
                        fwd_kwargs["physics_summary"] = physics_summary
                    return model(g, groups, cats, pad, **fwd_kwargs)

                forward_fn = torch.compile(_infer_fwd, dynamic=False)
                print("[async-ring] producer torch.compile enabled", flush=True)
            except Exception as _ce:
                print(
                    f"[async-ring] producer torch.compile fallback to eager: {_ce}",
                    flush=True,
                )
                forward_fn = None
        if use_pingpong:
            env_state = mod.NativePingPongRolloutState(
                n_envs=int(config["n_envs"]),
                n_threads=int(config["env_n_threads"]),
                stake=int(config["stake"]),
                seed_prefix=str(config["env_prefix"]),
                max_steps=int(config["max_steps"]),
                reward_mode=str(config["reward_mode"]),
                reward_cfg=dict(config["reward_cfg"]),
                hard_seeds=config.get("hard_seeds"),
                stop_on_win=bool(config["stop_on_win"]),
                stake_mixture=config.get("stake_mixture"),
                enable_subset_scorer=bool(config["enable_subset_scorer"]),
                pointer_mode=bool(config["pointer_mode"]),
                optimize_order=bool(config["optimize_order"]),
                obs_version=str(config["obs_version"]),
                deck=str(config.get("deck", "b_red")),
                back=config.get("back"),
                fdr_mix_ratio=float(config.get("fdr_mix_ratio", 0.0)),
                fdr_min_ante=int(config.get("fdr_min_ante", 2)),
                fdr_max_ante=int(config.get("fdr_max_ante", 5)),
                fdr_ring_cap=int(config.get("fdr_ring_cap", 512)),
                fdr_max_replays=int(config.get("fdr_max_replays", 4)),
                use_physics_skip=bool(config.get("use_physics_skip", False)),
                physics_skip_dim=int(config.get("physics_skip_dim", 64)),
            )
            print(
                f"[async-ring] producer ping-pong enabled (half={env_state.half} x 2)",
                flush=True,
            )
        else:
            env_state = mod.NativeTokenRolloutState(
                n_envs=int(config["n_envs"]),
                n_threads=int(config["env_n_threads"]),
                stake=int(config["stake"]),
                seed_prefix=str(config["env_prefix"]),
                max_steps=int(config["max_steps"]),
                reward_mode=str(config["reward_mode"]),
                reward_cfg=dict(config["reward_cfg"]),
                hard_seeds=config.get("hard_seeds"),
                stop_on_win=bool(config["stop_on_win"]),
                stake_mixture=config.get("stake_mixture"),
                enable_subset_scorer=bool(config["enable_subset_scorer"]),
                pointer_mode=bool(config["pointer_mode"]),
                plr_manager=None,
                optimize_order=bool(config["optimize_order"]),
                obs_version=str(config["obs_version"]),
                deck=str(config.get("deck", "b_red")),
                back=config.get("back"),
                fdr_mix_ratio=float(config.get("fdr_mix_ratio", 0.0)),
                fdr_min_ante=int(config.get("fdr_min_ante", 2)),
                fdr_max_ante=int(config.get("fdr_max_ante", 5)),
                fdr_ring_cap=int(config.get("fdr_ring_cap", 512)),
                fdr_max_replays=int(config.get("fdr_max_replays", 4)),
                use_physics_skip=bool(config.get("use_physics_skip", False)),
                physics_skip_dim=int(config.get("physics_skip_dim", 64)),
            )
        conn.send(("ready", int(os.getpid())))
        current_generation = initial_generation
        while True:
            msg = conn.recv()
            if msg[0] == "stop":
                conn.send(("stopped",))
                break
            if msg[0] != "collect":
                raise ValueError(f"unknown producer command: {msg[0]!r}")
            _, cycle_idx, slot_idx, generation, generator_seed = msg
            generation_i = int(generation)
            if generation_i != current_generation:
                apply_weights_from_shared(
                    model,
                    weight_shm,
                    weight_layout,
                    expected_generation=generation_i,
                )
                current_generation = generation_i
            buf = slot_buffers[int(slot_idx)]
            buf.size = 0
            generator = torch.Generator().manual_seed(int(generator_seed))
            if use_pingpong:
                buffer, _advantages, _returns, info = mod.collect_rollout_native_pingpong(
                    model=model,
                    device=device,
                    n_envs=env_state.n_envs,
                    n_threads=int(config["env_n_threads"]),
                    rollout_steps=int(config["rollout_steps"]),
                    cycle_prefix=env_state.env_prefix,
                    stake=int(config["stake"]),
                    max_steps=int(config["max_steps"]),
                    reward_mode=str(config["reward_mode"]),
                    reward_cfg=dict(config["reward_cfg"]),
                    action_mode="sample",
                    generator=generator,
                    value_std=1.0,
                    gamma=float(config["gamma"]),
                    gae_lambda=float(config["gae_lambda"]),
                    state=env_state,
                    obs_version=str(config["obs_version"]),
                    value_std_state=None,
                    buffer_override=buf,
                    defer_gae=True,
                    profile_collector=bool(config.get("profile_collector", False)),
                    forward_fn=forward_fn,
                    fixed_buckets=True,
                )
            else:
                buffer, _advantages, _returns, info = mod.collect_rollout_native(
                    model=model,
                    teacher_policy=None,
                    device=device,
                    teacher_device=torch.device("cpu"),
                    n_envs=env_state.n_envs,
                    n_threads=int(config["env_n_threads"]),
                    rollout_steps=int(config["rollout_steps"]),
                    cycle_prefix=env_state.env_prefix,
                    stake=int(config["stake"]),
                    max_steps=int(config["max_steps"]),
                    reward_mode=str(config["reward_mode"]),
                    reward_cfg=dict(config["reward_cfg"]),
                    action_mode="sample",
                    generator=generator,
                    value_std=1.0,
                    gamma=float(config["gamma"]),
                    gae_lambda=float(config["gae_lambda"]),
                    hard_seeds=env_state.hard_seeds,
                    state=env_state,
                    stop_on_win=bool(config["stop_on_win"]),
                    stake_mixture=config.get("stake_mixture"),
                    pin_buffer=False,
                    enable_subset_scorer=bool(config["enable_subset_scorer"]),
                    pointer_mode=bool(config["pointer_mode"]),
                    plr_manager=None,
                    optimize_order=bool(config["optimize_order"]),
                    obs_version=str(config["obs_version"]),
                    value_std_state=None,
                    buffer_override=buf,
                    defer_gae=True,
                    profile_collector=bool(config.get("profile_collector", False)),
                    forward_fn=forward_fn,
                )
            if buffer is not buf:
                raise RuntimeError("producer collector did not write into the shared slot")
            steering = json.loads(env_state.env.steering_metrics_json())
            info["steering"] = steering
            if os.environ.get("BFSD_LOG_MEM_STATS") == "1":
                import subprocess as _sp

                try:
                    _rss_out = _sp.check_output(
                        ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
                    ).strip()
                    info["producer_rss_mb"] = float(_rss_out) / 1024.0 if _rss_out else 0.0
                except Exception:
                    info["producer_rss_mb"] = -1.0
                info["producer_mps_drv_mb"] = (
                    torch.mps.driver_allocated_memory() / (1024.0 * 1024.0)
                    if device.type == "mps"
                    else 0.0
                )
            conn.send(
                (
                    "collected",
                    int(cycle_idx),
                    int(slot_idx),
                    generation_i,
                    info,
                    steering,
                )
            )
    except BaseException as exc:
        try:
            conn.send(
                (
                    "error",
                    f"{type(exc).__name__}: {exc}",
                    traceback.format_exc(),
                )
            )
        except Exception:
            pass
        raise
    finally:
        for shm in attached:
            try:
                shm.close()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass
