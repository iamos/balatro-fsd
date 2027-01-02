"""Lightweight, device-neutral resource monitoring and segment-boundary cleanup.

Pure-Python and safe to import in CPU-only environments (never imports ``torch``
at module import time and treats ``psutil`` as optional with stdlib/OS fallbacks).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import logging
import math
import os
import resource
import signal
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

try:
    import psutil as _psutil
except Exception:
    _psutil = None

_BYTES_PER_GB = float(1024**3)
_BYTES_PER_KB = 1024.0


class _XswUsage(ctypes.Structure):
    """macOS ``struct xsw_usage`` returned by ``sysctlbyname("vm.swapusage")``."""

    _fields_ = [
        ("xsu_total", ctypes.c_uint64),
        ("xsu_avail", ctypes.c_uint64),
        ("xsu_used", ctypes.c_uint64),
        ("xsu_pagesize", ctypes.c_uint32),
        ("xsu_encrypted", ctypes.c_bool),
    ]


_LIBC: Any = None
_LIBC_LOADED = False


def _get_libc() -> Any:
    global _LIBC, _LIBC_LOADED
    if not _LIBC_LOADED:
        _LIBC_LOADED = True
        with contextlib.suppress(Exception):
            _LIBC = ctypes.CDLL(None)
    return _LIBC


def _device_type(device: Any) -> str:
    if device is None:
        return "cpu"
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str) and dev_type:
        return dev_type.lower()
    raw = str(device).strip().lower()
    if not raw:
        return "cpu"
    return raw.split(":", 1)[0]


def _read_linux_proc_meminfo() -> tuple[float, float]:
    """Return ``(host_ram_pct, swap_used_gb)`` from ``/proc/meminfo``."""
    mem_total_kb = 0.0
    mem_avail_kb = 0.0
    mem_free_kb = 0.0
    swap_total_kb = 0.0
    swap_free_kb = 0.0
    saw_avail = False
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            key = parts[0]
            try:
                val = float(parts[1])
            except ValueError:
                continue
            if key == "MemTotal:":
                mem_total_kb = val
            elif key == "MemAvailable:":
                mem_avail_kb = val
                saw_avail = True
            elif key == "MemFree:":
                mem_free_kb = val
            elif key == "SwapTotal:":
                swap_total_kb = val
            elif key == "SwapFree:":
                swap_free_kb = val
    ram_pct = 0.0
    if mem_total_kb > 0.0:
        avail = mem_avail_kb if saw_avail else mem_free_kb
        used = max(0.0, mem_total_kb - avail)
        ram_pct = min(100.0, 100.0 * used / mem_total_kb)
    swap_used_gb = max(0.0, (swap_total_kb - swap_free_kb) * _BYTES_PER_KB / _BYTES_PER_GB)
    return ram_pct, swap_used_gb


def _read_macos_sysctl_u64(name: bytes) -> int | None:
    libc = _get_libc()
    if libc is None:
        return None
    val = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    rc = libc.sysctlbyname(name, ctypes.byref(val), ctypes.byref(size), None, 0)
    if rc != 0:
        return None
    return int(val.value)


def _read_macos_swap_used_gb() -> float:
    libc = _get_libc()
    if libc is None:
        return 0.0
    xsw = _XswUsage()
    size = ctypes.c_size_t(ctypes.sizeof(xsw))
    rc = libc.sysctlbyname(b"vm.swapusage", ctypes.byref(xsw), ctypes.byref(size), None, 0)
    if rc != 0:
        return 0.0
    return max(0.0, float(xsw.xsu_used) / _BYTES_PER_GB)


def _read_macos_host_ram_pct() -> float:
    """Return host RAM usage percent on macOS via libc ``host_statistics64``."""
    libc = _get_libc()
    if libc is None:
        return 0.0
    total_bytes = _read_macos_sysctl_u64(b"hw.memsize")
    if not total_bytes or total_bytes <= 0:
        return 0.0
    try:
        # HOST_VM_INFO64 = 4, HOST_VM_INFO64_COUNT = 38 (uint32 natural_t slots)
        host_vm_info64 = 4
        vm_info_count = 38
        vm_stat = (ctypes.c_uint32 * vm_info_count)()
        count = ctypes.c_uint32(vm_info_count)
        mach_host = libc.mach_host_self()
        rc = libc.host_statistics64(
            mach_host, host_vm_info64, ctypes.byref(vm_stat), ctypes.byref(count)
        )
        if rc != 0:
            return 0.0
        pagesize = _read_macos_sysctl_u64(b"hw.pagesize") or 16384
        # Darwin vm_statistics64 fields:
        #   0: free_count, 1: active_count, 2: inactive_count, 3: wire_count,
        #   11: compressor_page_count (stored in pages)
        active = int(vm_stat[1])
        wire = int(vm_stat[3])
        compressor = int(vm_stat[11]) if vm_info_count > 11 else 0
        used_bytes = max(0, (active + wire + compressor) * int(pagesize))
        return min(100.0, 100.0 * float(used_bytes) / float(total_bytes))
    except Exception:
        return 0.0


def _read_stdlib_rss_gb(pid: int) -> float:
    if pid == os.getpid():
        # Linux /proc/self/statm gives current resident pages in field 1.
        if sys.platform.startswith("linux"):
            with contextlib.suppress(Exception), open("/proc/self/statm", encoding="utf-8") as fh:
                parts = fh.read().split()
                if len(parts) >= 2:
                    pages = int(parts[1])
                    page_size = os.sysconf("SC_PAGE_SIZE")
                    return max(0.0, float(pages * page_size) / _BYTES_PER_GB)
        with contextlib.suppress(Exception):
            usage = resource.getrusage(resource.RUSAGE_SELF)
            rss_raw = float(usage.ru_maxrss)
            if sys.platform == "darwin":
                return max(0.0, rss_raw / _BYTES_PER_GB)
            return max(0.0, (rss_raw * _BYTES_PER_KB) / _BYTES_PER_GB)
    elif sys.platform.startswith("linux"):
        with (
            contextlib.suppress(Exception),
            open(f"/proc/{int(pid)}/statm", encoding="utf-8") as fh,
        ):
            parts = fh.read().split()
            if len(parts) >= 2:
                pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return max(0.0, float(pages * page_size) / _BYTES_PER_GB)
    return 0.0


def _read_stdlib_host_ram_and_swap() -> tuple[float, float]:
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            return _read_linux_proc_meminfo()
    elif sys.platform == "darwin":
        ram_pct = 0.0
        swap_gb = 0.0
        with contextlib.suppress(Exception):
            ram_pct = _read_macos_host_ram_pct()
        with contextlib.suppress(Exception):
            swap_gb = _read_macos_swap_used_gb()
        return ram_pct, swap_gb
    return 0.0, 0.0


def _read_device_mem_gb(device: Any) -> float:
    dev_type = _device_type(device)
    if dev_type == "cpu":
        return 0.0
    try:
        import torch
    except Exception:
        return 0.0
    if dev_type == "mps":
        with contextlib.suppress(Exception):
            if (
                hasattr(torch, "mps")
                and hasattr(torch, "backends")
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                cur_fn = getattr(torch.mps, "current_allocated_memory", None)
                if callable(cur_fn):
                    return max(0.0, float(cur_fn()) / _BYTES_PER_GB)
        return 0.0
    if dev_type == "cuda":
        with contextlib.suppress(Exception):
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                return max(0.0, float(torch.cuda.memory_allocated(device)) / _BYTES_PER_GB)
        return 0.0
    return 0.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


class ResourceMonitor:
    """Stateful lightweight sampler tracking baseline swap and process CPU delta."""

    def __init__(
        self,
        *,
        device: Any = None,
        baseline_swap_gb: float | None = None,
        pid: int | None = None,
    ) -> None:
        self.device = device
        self.pid = int(pid) if pid is not None else os.getpid()
        self._baseline_swap_gb: float | None = (
            float(baseline_swap_gb) if baseline_swap_gb is not None else None
        )
        self._psutil_proc: Any = None
        if _psutil is not None:
            with contextlib.suppress(Exception):
                self._psutil_proc = _psutil.Process(self.pid)
                self._psutil_proc.cpu_percent(interval=None)
        self._last_cpu_time: float | None = None
        self._last_wall_time: float | None = None
        if self._psutil_proc is None and self.pid == os.getpid():
            with contextlib.suppress(Exception):
                t = os.times()
                self._last_cpu_time = float(t.user + t.system)
                self._last_wall_time = time.monotonic()

    @property
    def baseline_swap_gb(self) -> float | None:
        return self._baseline_swap_gb

    def sample(self, *, device: Any = None) -> dict[str, float]:
        target_device = self.device if device is None else device
        cpu_pct = 0.0
        rss_gb = 0.0
        host_ram_pct = 0.0
        swap_used_gb = 0.0
        used_psutil = False

        if _psutil is not None:
            try:
                proc = self._psutil_proc
                if proc is None:
                    proc = _psutil.Process(self.pid)
                    self._psutil_proc = proc
                cpu_pct = max(0.0, _safe_float(proc.cpu_percent(interval=None)))
                rss_gb = max(0.0, _safe_float(proc.memory_info().rss) / _BYTES_PER_GB)
                vm = _psutil.virtual_memory()
                sw = _psutil.swap_memory()
                host_ram_pct = max(0.0, min(100.0, _safe_float(vm.percent)))
                swap_used_gb = max(0.0, _safe_float(sw.used) / _BYTES_PER_GB)
                used_psutil = True
            except Exception:
                used_psutil = False

        if not used_psutil:
            rss_gb = _read_stdlib_rss_gb(self.pid)
            host_ram_pct, swap_used_gb = _read_stdlib_host_ram_and_swap()
            if self.pid == os.getpid():
                with contextlib.suppress(Exception):
                    now_wall = time.monotonic()
                    t = os.times()
                    now_cpu = float(t.user + t.system)
                    if (
                        self._last_cpu_time is not None
                        and self._last_wall_time is not None
                        and now_wall > self._last_wall_time
                    ):
                        dt = now_wall - self._last_wall_time
                        cpu_pct = max(0.0, 100.0 * (now_cpu - self._last_cpu_time) / dt)
                    self._last_cpu_time = now_cpu
                    self._last_wall_time = now_wall

        if self._baseline_swap_gb is None:
            self._baseline_swap_gb = swap_used_gb
        swap_delta_gb = swap_used_gb - self._baseline_swap_gb
        device_mem_gb = _read_device_mem_gb(target_device)

        return {
            "cpu_pct": round(cpu_pct, 2),
            "rss_gb": round(rss_gb, 4),
            "host_ram_pct": round(host_ram_pct, 2),
            "swap_used_gb": round(swap_used_gb, 4),
            "swap_delta_gb": round(swap_delta_gb, 4),
            "device_mem_gb": round(device_mem_gb, 4),
        }

    def check_guard(
        self,
        metrics: Mapping[str, Any] | None = None,
        *,
        max_ram_pct: float = 85.0,
        max_swap_delta_gb: float = 2.0,
    ) -> dict[str, Any]:
        snap = dict(metrics) if metrics is not None else self.sample()
        return check_memory_guard(
            snap,
            max_ram_pct=max_ram_pct,
            max_swap_delta_gb=max_swap_delta_gb,
        )


def sample_resource_metrics(
    *,
    device: Any = None,
    baseline_swap_gb: float | None = None,
    pid: int | None = None,
) -> dict[str, float]:
    """Collect a single lightweight resource snapshot (<1ms overhead)."""
    monitor = ResourceMonitor(
        device=device,
        baseline_swap_gb=baseline_swap_gb,
        pid=pid,
    )
    return monitor.sample(device=device)


def check_memory_guard(
    metrics: Mapping[str, Any] | None = None,
    *,
    max_ram_pct: float = 85.0,
    max_swap_delta_gb: float = 2.0,
    device: Any = None,
    baseline_swap_gb: float | None = None,
) -> dict[str, Any]:
    """Evaluate AGENTS.md §4 RAM/SWAP guard thresholds.

    Triggers when ``host_ram_pct >= max_ram_pct`` or
    ``swap_delta_gb >= max_swap_delta_gb``.
    """
    snap = (
        dict(metrics)
        if metrics is not None
        else sample_resource_metrics(device=device, baseline_swap_gb=baseline_swap_gb)
    )
    ram_pct = _safe_float(snap.get("host_ram_pct", 0.0))
    swap_delta_gb = _safe_float(snap.get("swap_delta_gb", 0.0))
    ram_limit = _safe_float(max_ram_pct, 85.0)
    swap_limit = _safe_float(max_swap_delta_gb, 2.0)

    reasons: list[str] = []
    if ram_pct >= ram_limit:
        reasons.append(f"host_ram_pct={ram_pct:.2f}>={ram_limit:.2f}")
    if swap_delta_gb >= swap_limit:
        reasons.append(f"swap_delta_gb={swap_delta_gb:.4f}>={swap_limit:.4f}")

    triggered = bool(reasons)
    return {
        "ok": not triggered,
        "triggered": triggered,
        "reasons": reasons,
        "action": "stop" if triggered else "ok",
        "max_ram_pct": ram_limit,
        "max_swap_delta_gb": swap_limit,
        "metrics": snap,
    }


def _default_is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _is_direct_child_if_known(pid: int, current_pid: int) -> bool:
    """Best-effort parent check when ``psutil`` is available."""
    if _psutil is None:
        return True
    try:
        proc = _psutil.Process(pid)
        return int(proc.ppid()) == int(current_pid)
    except _psutil.NoSuchProcess:
        return False
    except Exception:
        return False


def _reap_child_nonblocking(pid: int) -> bool:
    """Attempt non-blocking ``waitpid`` for zombie child reaping."""
    try:
        reaped, _status = os.waitpid(pid, os.WNOHANG)
        return reaped == pid
    except ChildProcessError:
        return False
    except OSError:
        return False


def _clear_device_cache(device: Any) -> bool:
    dev_type = _device_type(device)
    if dev_type == "cpu":
        return False
    try:
        import torch
    except Exception:
        return False
    if dev_type == "mps":
        with contextlib.suppress(Exception):
            if (
                hasattr(torch, "mps")
                and hasattr(torch, "backends")
                and hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                empty_fn = getattr(torch.mps, "empty_cache", None)
                if callable(empty_fn):
                    empty_fn()
                    return True
        return False
    if dev_type == "cuda":
        with contextlib.suppress(Exception):
            if hasattr(torch, "cuda") and torch.cuda.is_available():
                empty_fn = getattr(torch.cuda, "empty_cache", None)
                if callable(empty_fn):
                    empty_fn()
                    return True
        return False
    return False


def cleanup_segment_boundary(
    current_pid: int | None = None,
    tracked_child_pids: Iterable[int] | None = None,
    *,
    device: Any = None,
    grace_s: float = 1.0,
    kill_fn: Any = None,
    is_alive_fn: Any = None,
) -> dict[str, Any]:
    """Reclaim ONLY tracked child PIDs and release GC / device allocator cache.

    Never scans or signals untracked system processes so concurrent training
    slots on the same host are never disturbed.
    """
    self_pid = os.getpid()
    cur_pid = int(current_pid) if current_pid is not None else self_pid
    use_real_signals = kill_fn is None and is_alive_fn is None
    _kill = kill_fn if kill_fn is not None else os.kill
    _is_alive = is_alive_fn if is_alive_fn is not None else _default_is_pid_alive

    seen: set[int] = set()
    tracked_list: list[int] = []
    for raw in tracked_child_pids or ():
        if isinstance(raw, bool):
            continue
        try:
            pid = int(raw)
        except TypeError, ValueError:
            continue
        if pid in seen:
            continue
        seen.add(pid)
        tracked_list.append(pid)

    reaped_pids: list[int] = []
    terminated_pids: list[int] = []
    killed_pids: list[int] = []
    skipped_pids: list[int] = []

    for pid in tracked_list:
        if pid <= 1 or pid in (cur_pid, self_pid):
            skipped_pids.append(pid)
            continue

        if use_real_signals and _reap_child_nonblocking(pid):
            reaped_pids.append(pid)
            continue

        if not _is_alive(pid):
            skipped_pids.append(pid)
            continue

        if use_real_signals and not _is_direct_child_if_known(pid, cur_pid):
            skipped_pids.append(pid)
            continue

        sent_term = False
        try:
            _kill(pid, signal.SIGTERM)
            terminated_pids.append(pid)
            sent_term = True
        except ProcessLookupError:
            skipped_pids.append(pid)
            continue
        except OSError:
            skipped_pids.append(pid)
            continue

        if not sent_term:
            continue

        deadline = time.monotonic() + max(0.0, float(grace_s))
        alive = _is_alive(pid)
        while alive and time.monotonic() < deadline:
            if use_real_signals and _reap_child_nonblocking(pid):
                reaped_pids.append(pid)
                alive = False
                break
            time.sleep(0.02)
            alive = _is_alive(pid)

        if alive:
            with contextlib.suppress(ProcessLookupError, OSError):
                _kill(pid, signal.SIGKILL)
                killed_pids.append(pid)
            if use_real_signals:
                kill_deadline = time.monotonic() + 0.5
                while time.monotonic() < kill_deadline:
                    if _reap_child_nonblocking(pid):
                        reaped_pids.append(pid)
                        break
                    if not _is_alive(pid):
                        break
                    time.sleep(0.02)
        elif use_real_signals and pid not in reaped_pids and _reap_child_nonblocking(pid):
            reaped_pids.append(pid)

    gc_collected = int(gc.collect())
    device_cache_cleared = _clear_device_cache(device)

    return {
        "current_pid": cur_pid,
        "tracked_pids": tracked_list,
        "reaped_pids": reaped_pids,
        "terminated_pids": terminated_pids,
        "killed_pids": killed_pids,
        "skipped_pids": skipped_pids,
        "gc_collected": gc_collected,
        "device_cache_cleared": device_cache_cleared,
    }


def format_resource_progress_entry(
    *,
    collect_s: float | None = None,
    update_s: float | None = None,
    metrics: Mapping[str, Any] | None = None,
    guard: Mapping[str, Any] | None = None,
    cleanup: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize resource telemetry for logs, steering JSONL, and progress.json."""
    snap = dict(metrics) if metrics is not None else {}
    entry: dict[str, Any] = {
        "collect_s": round(float(collect_s), 4) if collect_s is not None else None,
        "update_s": round(float(update_s), 4) if update_s is not None else None,
        "rss_gb": round(_safe_float(snap.get("rss_gb", 0.0)), 4),
        "swap_gb": round(_safe_float(snap.get("swap_used_gb", snap.get("swap_gb", 0.0))), 4),
        "swap_delta_gb": round(_safe_float(snap.get("swap_delta_gb", 0.0)), 4),
        "host_ram_pct": round(_safe_float(snap.get("host_ram_pct", 0.0)), 2),
        "device_mem_gb": round(_safe_float(snap.get("device_mem_gb", 0.0)), 4),
        "cpu_pct": round(_safe_float(snap.get("cpu_pct", 0.0)), 2),
    }
    if guard is not None:
        entry["memory_guard"] = dict(guard)
    if cleanup is not None:
        entry["boundary_cleanup"] = dict(cleanup)
    return entry


class LightweightTBLogger:
    """Opt-in TensorBoard scalar logger with JSONL fallback (0-ULP no-op when disabled)."""

    def __init__(self, log_dir: str | Path | None) -> None:
        self.enabled = False
        self.log_dir: Path | None = None
        self._writer: Any = None
        self._jsonl_path: Path | None = None
        self._jsonl_fh: Any = None
        if not log_dir:
            return

        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.enabled = True
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]

            self._writer = SummaryWriter(log_dir=str(self.log_dir))
        except Exception as exc:
            self._jsonl_path = self.log_dir / "metrics.jsonl"
            print(
                f"[tb] tensorboard unavailable ({type(exc).__name__}); "
                f"falling back to {self._jsonl_path}",
                flush=True,
            )
            self._jsonl_fh = self._jsonl_path.open("a", encoding="utf-8")

    def log_scalars(self, scalars: Mapping[str, float | int | None], step: int) -> None:
        if not self.enabled:
            return
        clean: dict[str, float] = {}
        for key, raw in scalars.items():
            if raw is None or isinstance(raw, bool):
                continue
            try:
                val = float(raw)
            except TypeError, ValueError:
                continue
            if math.isfinite(val):
                clean[str(key)] = val
        if not clean:
            return
        try:
            if self._writer is not None:
                for key, val in clean.items():
                    self._writer.add_scalar(key, val, int(step))
            elif self._jsonl_fh is not None:
                import json as _json

                self._jsonl_fh.write(_json.dumps({"step": int(step), "scalars": clean}) + "\n")
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L660: %s", _exc)

    def close(self) -> None:
        if not self.enabled:
            return
        for obj in (self._writer, self._jsonl_fh):
            if obj is not None:
                try:
                    obj.flush()
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L670: %s", _exc)
                try:
                    obj.close()
                except Exception as _exc:
                    _LOG.debug("suppressed non-fatal error at L674: %s", _exc)
        self._writer = None
        self._jsonl_fh = None
        self.enabled = False
