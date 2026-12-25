"""Dynamic CPU/GPU thread budgeting for Rust rollout (Rayon) + PyTorch (OpenMP) + Metal submission.

Reserves a few cores (default 4) so the OS and the Metal command-queue submission thread are never
starved by Rust rollout workers or PyTorch intra-op threads. Values adapt to the host automatically
(e.g. 30 cores -> 26 usable; a 10-core laptop -> 6 usable).
"""

from __future__ import annotations

import contextlib
import os
from typing import Any


def detect_total_cores() -> int:
    return max(1, int(os.cpu_count() or 8))


def resolve_thread_budget(
    n_workers: int = 1,
    reserve_metal_cores: int = 4,
    rust_threads: int = 0,
    torch_threads: int = 0,
    total_cores: int | None = None,
) -> dict[str, int]:
    """Return `{total_cores, usable_cores, per_worker, rust_threads, torch_threads}` for one worker.

    - `usable_cores = total_cores - reserve_metal_cores` (min 1).
    - Usable cores are split evenly across `n_workers` parallel processes (PBT groups).
    - Explicit `rust_threads` / `torch_threads` (> 0) override the automatic split.
    """
    total = int(total_cores) if total_cores else detect_total_cores()
    reserve = max(0, int(reserve_metal_cores))
    usable = max(1, total - reserve)
    workers = max(1, int(n_workers))
    per_worker = max(1, usable // workers)
    r_threads = int(rust_threads) if int(rust_threads) > 0 else per_worker
    # Multi-worker PBT runs Rust rollout, CPU actor inference, and MPS updates concurrently;
    # keeping PyTorch intra-op at 2 avoids spinning cores away from Rust rollout threads.
    default_torch = 8 if workers == 1 else 2
    t_threads = (
        int(torch_threads)
        if int(torch_threads) > 0
        else max(1, min(per_worker, default_torch))
    )
    return {
        "total_cores": total,
        "reserved_cores": reserve,
        "usable_cores": usable,
        "n_workers": workers,
        "per_worker": per_worker,
        "rust_threads": r_threads,
        "torch_threads": t_threads,
    }


def apply_thread_budget(budget: dict[str, Any], torch_module: Any | None = None) -> dict[str, int]:
    """Export `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` and call `torch.set_num_threads` post-init.

    Returns the effective values actually observed from PyTorch after application.
    """
    os.environ["RAYON_NUM_THREADS"] = str(int(budget["rust_threads"]))
    os.environ.setdefault("OMP_NUM_THREADS", str(int(budget["torch_threads"])))
    # Avoid OpenMP spin-wait stealing cores from Rust rollout threads.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    if torch_module is None:
        import torch as torch_module  # noqa: PLC0415
    torch_module.set_num_threads(int(budget["torch_threads"]))
    interop_setter = getattr(torch_module, "set_num_interop_threads", None)
    if callable(interop_setter):
        # Interop pool may already be initialized (e.g. when resuming in-process).
        with contextlib.suppress(RuntimeError):
            interop_setter(1)
    return {
        "rayon_num_threads": int(os.environ["RAYON_NUM_THREADS"]),
        "torch_num_threads": int(torch_module.get_num_threads()),
    }
