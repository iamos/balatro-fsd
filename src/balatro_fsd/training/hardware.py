"""Device-neutral hardware detection, thread budgeting, and microbatch sizing."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
from typing import Any

import torch

from balatro_fsd.training.token_encoder import NUM_CAT_FIELDS, PHYSICS_SUMMARY_DIM


def _read_sysctl_int(key: str) -> int | None:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def detect_hardware_profile() -> dict[str, Any]:
    """Measure host hardware facts used by ``--auto-hw`` (never modifies RL math args)."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    cpu_count = int(os.cpu_count() or 1)
    perflevel0 = None
    perflevel1 = None
    if system == "darwin" and machine in ("arm64", "aarch64"):
        perflevel0 = _read_sysctl_int("hw.perflevel0.physicalcpu")
        perflevel1 = _read_sysctl_int("hw.perflevel1.physicalcpu")
    mps_available = False
    try:
        mps_available = bool(
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        )
    except Exception:
        mps_available = False
    cuda_available = False
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False
    return {
        "system": system,
        "machine": machine,
        "cpu_count": cpu_count,
        "ncpu": cpu_count,
        "perflevel0_physicalcpu": perflevel0,
        "perflevel1_physicalcpu": perflevel1,
        "mps_available": mps_available,
        "cuda_available": cuda_available,
    }


def resolve_auto_hw_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Map a detected hardware profile to device/thread/precision settings."""
    system = str(profile.get("system", "")).lower()
    machine = str(profile.get("machine", "")).lower()
    cpu_count = int(profile.get("cpu_count") or profile.get("ncpu") or 1)
    ncpu = int(profile.get("ncpu") or cpu_count)
    mps_available = bool(
        profile.get(
            "mps_available",
            system == "darwin" and machine in ("arm64", "aarch64"),
        )
    )
    cuda_available = bool(profile.get("cuda_available", False))
    if system == "darwin" and machine in ("arm64", "aarch64") and mps_available:
        raw_apple_max = os.environ.get("BFSD_APPLE_MAX_THREADS")
        if raw_apple_max is not None and raw_apple_max.strip() != "":
            try:
                parsed_max = int(raw_apple_max.strip())
            except ValueError as exc:
                raise ValueError(
                    f"BFSD_APPLE_MAX_THREADS must be an integer, got {raw_apple_max!r}"
                ) from exc
            n_threads = int(max(8, min(ncpu, parsed_max)))
            formula = f"clamp(BFSD_APPLE_MAX_THREADS={parsed_max}, 8, {ncpu})"
        elif ncpu >= 24:
            n_threads = int(min(24, max(ncpu - 6, 8)))
            formula = "min(24, max(hw.ncpu - 6, 8))"
        else:
            n_threads = int(min(20, max(ncpu - 10, 8)))
            formula = "min(20, max(hw.ncpu - 10, 8))"
        return {
            "mode": "apple_silicon",
            "device": "mps",
            "amp_bf16": True,
            "torch_threads": 2,
            "pin_memory": False,
            "n_threads": n_threads,
            "formula": formula,
        }
    if cuda_available:
        n_threads = int(min(max(cpu_count - 4, 8), 64))
        return {
            "mode": "cuda",
            "device": "cuda",
            "amp_bf16": True,
            "torch_threads": 2,
            "pin_memory": True,
            "n_threads": n_threads,
            "formula": "min(max(cpu_count - 4, 8), 64)",
        }
    return {
        "mode": "cpu",
        "device": "cpu",
        "amp_bf16": False,
        "torch_threads": 2,
        "pin_memory": False,
        "n_threads": int(min(20, max(ncpu - 10, 8))),
        "formula": "min(20, max(hw.ncpu - 10, 8))",
    }


def apply_auto_hw_profile(
    args: argparse.Namespace,
    *,
    profile: dict[str, Any] | None = None,
    resolved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply ``--auto-hw`` only to fields left unset on the CLI (explicit args win)."""
    detected = detect_hardware_profile() if profile is None else dict(profile)
    resolved_profile = (
        resolve_auto_hw_profile(detected) if resolved is None else dict(resolved)
    )
    applied: dict[str, Any] = {}
    for arg_name in ("device", "n_threads", "torch_threads", "amp_bf16"):
        current = getattr(args, arg_name, None)
        if current is None:
            value = resolved_profile[arg_name]
            source = "auto"
        else:
            value = current
            source = "explicit"
        setattr(args, arg_name, value)
        applied[arg_name] = {"value": value, "source": source}
    args.pin_memory_override = bool(resolved_profile["pin_memory"])
    record = {
        "enabled": True,
        "detected": detected,
        "resolved": resolved_profile,
        "applied": applied,
        "pin_memory": bool(resolved_profile["pin_memory"]),
        "rl_math_untouched": True,
    }
    args._auto_hw_record = record
    return record


def finalize_hardware_args(
    args: argparse.Namespace,
    *,
    profile: dict[str, Any] | None = None,
    resolved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve ``--auto-hw`` or restore legacy hardware defaults (backward compatible)."""
    if bool(getattr(args, "auto_hw", False)):
        return apply_auto_hw_profile(args, profile=profile, resolved=resolved)
    if getattr(args, "device", None) is None:
        args.device = "cpu"
    if getattr(args, "n_threads", None) is None:
        args.n_threads = 24
    if getattr(args, "torch_threads", None) is None:
        args.torch_threads = 2
    if getattr(args, "amp_bf16", None) is None:
        args.amp_bf16 = False
    args.pin_memory_override = None
    record = {
        "enabled": False,
        "resolved": {
            "mode": "legacy_defaults",
            "device": args.device,
            "amp_bf16": bool(args.amp_bf16),
            "torch_threads": int(args.torch_threads),
            "pin_memory": False,
            "n_threads": int(args.n_threads),
        },
        "applied": {
            "source": "legacy_defaults",
        },
        "pin_memory": False,
        "rl_math_untouched": True,
    }
    args._auto_hw_record = record
    return record


def _probe_cuda_microbatch(
    model: Any,
    microbatch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    """Measure one forward+backward peak on CUDA for a candidate microbatch size.

    Uses the model's real token layout and privileged critic width with zero dummy
    activations; weights are not modified (backward only, gradients cleared afterwards).
    """
    was_training = model.training
    batch_size = int(microbatch_size)
    seq_len = int(model.token_seq_len)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        g = torch.zeros(
            (batch_size, int(model.global_token_dim)),
            dtype=torch.float32,
            device=device,
        )
        groups = [
            torch.zeros(
                (
                    batch_size,
                    int(model.group_max_slots[name]),
                    int(model.group_dims[name]),
                ),
                dtype=torch.float32,
                device=device,
            )
            for name in model.token_groups
        ]
        cats = torch.zeros(
            (batch_size, seq_len - 1, NUM_CAT_FIELDS),
            dtype=torch.long,
            device=device,
        )
        pad = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
        from balatro_fsd.training.token_model import model_uses_privileged_inputs

        priv = (
            torch.zeros(
                (batch_size, int(model.priv_dim)), dtype=torch.float32, device=device
            )
            if model_uses_privileged_inputs(model)
            else None
        )
        fwd_kwargs: dict[str, Any] = {"privileged": priv}
        if getattr(model, "use_physics_skip", False):
            skip_dim = int(getattr(model, "physics_skip_dim", PHYSICS_SUMMARY_DIM))
            fwd_kwargs["physics_summary"] = torch.zeros(
                (batch_size, skip_dim), dtype=torch.float32, device=device
            )
        out = model(g, groups, cats, pad, **fwd_kwargs)
        loss = out["policy_logits"].float().pow(2).mean() + out["value"].float().pow(
            2
        ).mean()
        loss.backward()
        torch.cuda.synchronize(device)
        peak_allocated = float(torch.cuda.max_memory_allocated(device))
        peak_reserved = float(torch.cuda.max_memory_reserved(device))
    finally:
        model.zero_grad(set_to_none=True)
        if model.training != was_training:
            model.train(was_training)
        torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def resolve_runtime_microbatch(
    *,
    model: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Resolve device-aware bf16, rollout-buffer placement, and microbatch/accumulation.

    - MPS or CUDA with >=24 GiB free VRAM: existing CPU numpy buffer and full
      minibatch (no accumulation).
    - CUDA with <24 GiB free VRAM: page-locked CPU rollout buffer + non_blocking
      microbatch H2D staging; ``--microbatch-size auto`` probes [4096, 2048, 1024]
      under ``0.80 * free_vram`` (allocated and reserved) and picks the largest that fits.
    """
    minibatch_size = int(args.minibatch_size)
    requested = getattr(args, "microbatch_size", None)
    free_bytes: int | None = None
    total_bytes: int | None = None
    if device.type == "cuda":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    elif device.type == "mps":
        try:
            total_bytes = int(torch.mps.recommended_max_memory())
        except Exception:
            total_bytes = None
    small_cuda = (
        device.type == "cuda"
        and free_bytes is not None
        and int(free_bytes) < 24 * (1024 ** 3)
    )
    requested_str = "" if requested is None else str(requested).strip().lower()
    is_auto = requested_str == "auto"
    probe_log: list[dict[str, Any]] = []

    if is_auto:
        if small_cuda:
            assert free_bytes is not None
            assert total_bytes is not None and total_bytes > 0
            limit = float(free_bytes) * 0.80
            # Keep the rejected oversized probe from transiently touching >9.5 GiB
            # (reserved memory + CUDA context/desktop overhead). This temporary cap is
            # restored to the 0.85 training cap right after selection.
            probe_cap = min(limit, float(free_bytes) * 0.70)
            cuda_index = (
                int(device.index) if device.index is not None else torch.cuda.current_device()
            )
            probe_fraction = min(0.85, float(probe_cap) / float(total_bytes))
            candidates = [mb for mb in (4096, 2048, 1024) if mb <= minibatch_size]
            if not candidates:
                candidates = [minibatch_size]
            chosen: int | None = None
            torch.cuda.set_per_process_memory_fraction(probe_fraction, cuda_index)
            try:
                for cand in candidates:
                    try:
                        peak_alloc, peak_reserved = _probe_cuda_microbatch(
                            model, cand, device
                        )
                    except RuntimeError as exc:
                        torch.cuda.empty_cache()
                        if "out of memory" not in str(exc).lower():
                            raise
                        probe_log.append(
                            {
                                "microbatch_size": cand,
                                "ok": False,
                                "reason": "oom",
                                "probe_cap_mb": round(probe_cap / (1024.0 ** 2), 1),
                            }
                        )
                        continue
                    ok = peak_alloc <= limit and peak_reserved <= limit
                    probe_log.append(
                        {
                            "microbatch_size": cand,
                            "ok": bool(ok),
                            "peak_allocated_mb": round(peak_alloc / (1024.0 ** 2), 1),
                            "peak_reserved_mb": round(peak_reserved / (1024.0 ** 2), 1),
                            "limit_mb": round(limit / (1024.0 ** 2), 1),
                        }
                    )
                    if ok:
                        chosen = int(cand)
                        break
            finally:
                torch.cuda.empty_cache()
                torch.cuda.set_per_process_memory_fraction(0.85, cuda_index)
            if chosen is None:
                raise RuntimeError(
                    "No candidate microbatch size fit within 80% of free CUDA VRAM: "
                    f"{probe_log}"
                )
            microbatch = chosen
        else:
            microbatch = min(minibatch_size, 8192)
    elif requested is None:
        microbatch = minibatch_size
    else:
        microbatch = int(requested)
        if microbatch <= 0 or microbatch > minibatch_size:
            raise ValueError(
                f"microbatch_size must be in 1..minibatch_size, got {microbatch} "
                f"(minibatch_size={minibatch_size})"
            )

    args.microbatch_size = int(microbatch)
    accum_steps = max(1, (minibatch_size + int(microbatch) - 1) // int(microbatch))
    # Explicit training precision switch (`--amp-bf16`). The model-internal
    # autocast flag is disabled in run_ppo so autocast is applied only around
    # PPO minibatch forward/loss and rollout/GAE remain fp32.
    bf16_autocast = bool(getattr(args, "amp_bf16", False)) and (
        device.type == "mps"
        or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    )
    pin_override = getattr(args, "pin_memory_override", None)
    if pin_override is None:
        pin_memory = bool(small_cuda)
        non_blocking_staging = bool(small_cuda)
    else:
        pin_memory = bool(pin_override) and device.type == "cuda"
        non_blocking_staging = bool(pin_memory)
    return {
        "device": device.type,
        "free_vram_gb": (
            round(float(free_bytes) / (1024.0 ** 3), 2)
            if free_bytes is not None
            else None
        ),
        "total_vram_gb": (
            round(float(total_bytes) / (1024.0 ** 3), 2)
            if total_bytes is not None
            else None
        ),
        "microbatch_size": int(microbatch),
        "accum_steps": int(accum_steps),
        "rollout_buffer": "cpu_pinned" if pin_memory else "cpu",
        "non_blocking_staging": bool(non_blocking_staging),
        "pin_memory": bool(pin_memory),
        "bf16_autocast": bool(bf16_autocast),
        "cuda_mem_fraction": 0.85 if device.type == "cuda" else None,
        "probe": probe_log,
    }



