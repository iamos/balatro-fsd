"""Shared segment runner, convergence state machine, and process supervision utilities.

Used by Stage B ``run_v31c_converge.py`` (and available to future thin drivers) to
avoid the 12x duplicated runner/eval/atomic-write code in historical ``run_v*.py`` files.
CPU-only by design; this module never imports torch or touches GPU/MPS APIs.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from balatro_fsd.training.obs_versions import OBS_VERSION_V8
from balatro_fsd.training.resource_monitor import (
    cleanup_segment_boundary,
    format_resource_progress_entry,
)

# ---------------------------------------------------------------------------
# Atomic JSON / process supervision
# ---------------------------------------------------------------------------
def atomic_write_json(path: Path | str, payload: Any, *, indent: int | None = 2) -> None:
    """Atomic JSON write: unique temp file -> flush/fsync -> os.replace -> fsync dir."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=indent)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        with contextlib.suppress(Exception):
            dir_fd = os.open(str(target.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        if tmp.exists():
            with contextlib.suppress(Exception):
                tmp.unlink()


class CommandTimeoutError(RuntimeError):
    """Raised when run_cmd exceeds its timeout and terminates the child process group."""


class CommandFailedError(RuntimeError):
    """Raised when a subprocess exits non-zero."""


class CommandSignalError(RuntimeError):
    """Raised when run_cmd receives SIGINT/SIGTERM while supervising a child."""


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    elapsed_s: float
    timed_out: bool = False
    signal_received: int | None = None
    log_path: str | None = None
    log_tail: str = ""


def terminate_process_group(proc: subprocess.Popen[Any], *, grace_s: float = 2.0) -> None:
    """Terminate a ``start_new_session=True`` child and its entire process group."""
    if proc.poll() is not None:
        return
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except Exception:
        pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        with contextlib.suppress(Exception):
            proc.terminate()
    deadline = time.monotonic() + max(0.05, float(grace_s))
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()
    with contextlib.suppress(Exception):
        proc.wait(timeout=max(1.0, float(grace_s)))


def run_cmd(
    cmd: list[str] | tuple[str, ...],
    *,
    log_path: Path | str | None = None,
    what: str = "",
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    heartbeat_cb: Callable[[str], None] | None = None,
    check: bool = True,
    grace_s: float = 2.0,
    poll_interval: float = 0.05,
) -> CommandResult:
    """Run a command in its own process group with timeout/signal cleanup and heartbeat.

    Child stdout+stderr are drained by a reader thread into ``log_path`` (streamed so
    the log is live) and optionally passed line-by-line to ``heartbeat_cb``.
    ``SIGINT``/``SIGTERM`` sent to the driver, or ``timeout`` expiry, terminate the
    entire child process group (SIGTERM -> grace -> SIGKILL) to prevent orphan/zombie
    descendants.
    """
    cmd_list = [str(c) for c in cmd]
    target_log = Path(log_path) if log_path is not None else None
    if target_log is not None:
        target_log.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {what} =====\n"
        f"{what or ''}: {' '.join(cmd_list)}\n"
    )
    log_fh = target_log.open("a", encoding="utf-8") if target_log is not None else None
    if log_fh is not None:
        log_fh.write(header)
        log_fh.flush()

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd_list,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    tail: collections.deque[str] = collections.deque(maxlen=120)
    reader_done = threading.Event()

    def _reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                tail.append(line)
                if log_fh is not None:
                    log_fh.write(line)
                    log_fh.flush()
                if heartbeat_cb is not None:
                    with contextlib.suppress(Exception):
                        heartbeat_cb(line)
        finally:
            reader_done.set()

    reader = threading.Thread(target=_reader, name=f"cmd-reader-{proc.pid}", daemon=True)
    reader.start()

    received_signal: list[int | None] = [None]
    old_handlers: dict[int, Any] = {}

    def _signal_handler(signum: int, _frame: Any) -> None:
        if received_signal[0] is None:
            received_signal[0] = int(signum)

    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(Exception):
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _signal_handler)

    timed_out = False
    try:
        while proc.poll() is None:
            elapsed = time.monotonic() - t0
            if timeout is not None and elapsed >= float(timeout):
                timed_out = True
                terminate_process_group(proc, grace_s=grace_s)
                break
            if received_signal[0] is not None:
                terminate_process_group(proc, grace_s=grace_s)
                break
            time.sleep(max(0.005, float(poll_interval)))
        try:
            proc.wait(timeout=max(1.0, float(grace_s)))
        except Exception:
            terminate_process_group(proc, grace_s=grace_s)
        reader_done.wait(timeout=5.0)
        reader.join(timeout=1.0)
    finally:
        if is_main:
            for sig, handler in old_handlers.items():
                with contextlib.suppress(Exception):
                    signal.signal(sig, handler)
        if log_fh is not None:
            with contextlib.suppress(Exception):
                log_fh.flush()
                log_fh.close()
        if proc.stdout is not None:
            with contextlib.suppress(Exception):
                proc.stdout.close()

    elapsed_s = time.monotonic() - t0
    tail_text = "".join(tail)[-4000:]
    result = CommandResult(
        command=cmd_list,
        returncode=int(proc.returncode if proc.returncode is not None else -1),
        elapsed_s=float(elapsed_s),
        timed_out=bool(timed_out),
        signal_received=received_signal[0],
        log_path=str(target_log) if target_log is not None else None,
        log_tail=tail_text,
    )
    if not check:
        return result
    if timed_out:
        raise CommandTimeoutError(
            f"{what or cmd_list[0]} timed out after {timeout}s; see {target_log}"
        )
    if received_signal[0] is not None:
        sig = received_signal[0]
        if sig == signal.SIGINT:
            raise KeyboardInterrupt
        raise CommandSignalError(
            f"{what or cmd_list[0]} interrupted by signal {sig}; child group terminated"
        )
    if result.returncode != 0:
        raise CommandFailedError(
            f"{what or cmd_list[0]} failed with exit code {result.returncode}; "
            f"see {target_log} tail={tail_text[-800:]}"
        )
    return result


def env_with_pythonpath(root: Path | str) -> dict[str, str]:
    env = os.environ.copy()
    src = str(Path(root).resolve() / "src")
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src if not old else f"{src}{os.pathsep}{old}"
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def rel_path(path: Path | str, root: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(Path(root).resolve())).replace(os.sep, "/")
    except Exception:
        return str(p).replace(os.sep, "/")


# ---------------------------------------------------------------------------
# Convergence state machine (3-stage LR ladder + White guard)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ConvergenceSpec:
    lr_ladder: tuple[float, ...] = (2.5e-5, 1.25e-5, 6.25e-6)
    no_improve_patience: int = 3
    white_guard_pct: float = 82.0
    improvement_eps: float = 0.0

    def __post_init__(self) -> None:
        if not self.lr_ladder:
            raise ValueError("lr_ladder must not be empty")
        if int(self.no_improve_patience) < 1:
            raise ValueError("no_improve_patience must be >= 1")


def initial_convergence_state(spec: ConvergenceSpec) -> dict[str, Any]:
    return {
        "lr_ladder": [float(v) for v in spec.lr_ladder],
        "no_improve_patience": int(spec.no_improve_patience),
        "white_guard_pct": float(spec.white_guard_pct),
        "lr_level": 0,
        "lr": float(spec.lr_ladder[0]),
        "best_gold_win_pct": None,
        "best_gold_mean_ante": None,
        "no_improve_streak": 0,
        "status": "running",
        "segments_evaluated": 0,
        "warnings": [],
        "events": [],
    }


def evaluate_white_guard(
    white_win_pct: float,
    spec: ConvergenceSpec,
) -> dict[str, Any]:
    """Return the White-100 collapse guard decision for one segment."""
    white = float(white_win_pct)
    blocked = white < float(spec.white_guard_pct)
    return {
        "threshold_pct": float(spec.white_guard_pct),
        "white_win_pct": white,
        "passed": not blocked,
        "blocked_best": bool(blocked),
        "warning": "white_100_below_threshold" if blocked else None,
        "recovery_required": bool(blocked),
    }


def advance_convergence(
    state: dict[str, Any],
    spec: ConvergenceSpec,
    *,
    gold_win_pct: float,
    gold_mean_ante: float | None = None,
    white_win_pct: float,
    segment_label: str = "",
) -> dict[str, Any]:
    """Advance LR ladder / patience / converged status for one evaluated segment.

    ``Gold-500 win rate`` strict improvement resets the no-improve streak. After
    ``no_improve_patience`` consecutive non-improvements the LR moves to the next
    ladder step; exhausting the ladder sets ``status='converged_stop'``.
    White-100 < guard records a warning/recovery flag but does not change LR math.
    """
    new = copy.deepcopy(state)
    if new.get("status") == "converged_stop":
        return new
    spec = spec
    if not new.get("lr_ladder"):
        new["lr_ladder"] = [float(v) for v in spec.lr_ladder]
    ladder = [float(v) for v in new["lr_ladder"]]
    level = int(new.get("lr_level", 0))
    level = min(max(0, level), len(ladder) - 1)
    gold = float(gold_win_pct)
    best = new.get("best_gold_win_pct")
    improved = best is None or gold > float(best) + float(spec.improvement_eps)
    if improved:
        new["best_gold_win_pct"] = gold
        if (
            gold_mean_ante is not None
            and (best is None or gold > float(best) + float(spec.improvement_eps))
        ) or gold_mean_ante is not None and new.get("best_gold_mean_ante") is None:
            new["best_gold_mean_ante"] = float(gold_mean_ante)
        new["no_improve_streak"] = 0
        new.setdefault("events", []).append(
            {
                "type": "gold_improved",
                "segment": segment_label,
                "gold_win_pct": gold,
                "best_gold_win_pct": gold,
                "lr_level": level,
                "lr": ladder[level],
            }
        )
    else:
        new["no_improve_streak"] = int(new.get("no_improve_streak", 0)) + 1
        new.setdefault("events", []).append(
            {
                "type": "gold_no_improvement",
                "segment": segment_label,
                "gold_win_pct": gold,
                "best_gold_win_pct": new.get("best_gold_win_pct"),
                "no_improve_streak": int(new["no_improve_streak"]),
                "lr_level": level,
                "lr": ladder[level],
            }
        )
    guard = evaluate_white_guard(white_win_pct, spec)
    if guard["blocked_best"]:
        warning = {
            **guard,
            "segment": segment_label,
            "type": "white_guard",
        }
        new.setdefault("warnings", []).append(warning)
        new["recovery_required"] = True
    new["segments_evaluated"] = int(new.get("segments_evaluated", 0)) + 1

    patience = max(1, int(spec.no_improve_patience))
    if int(new.get("no_improve_streak", 0)) >= patience:
        if level + 1 < len(ladder):
            new["lr_level"] = level + 1
            new["lr"] = ladder[level + 1]
            new["no_improve_streak"] = 0
            new.setdefault("events", []).append(
                {
                    "type": "lr_decay",
                    "segment": segment_label,
                    "from_lr": ladder[level],
                    "to_lr": ladder[level + 1],
                    "lr_level": level + 1,
                }
            )
        else:
            new["lr_level"] = level
            new["lr"] = ladder[level]
            new["status"] = "converged_stop"
            new.setdefault("events", []).append(
                {
                    "type": "converged_stop",
                    "segment": segment_label,
                    "lr_level": level,
                    "lr": ladder[level],
                }
            )
    else:
        new["lr_level"] = level
        new["lr"] = ladder[level]
    return new


def update_best_checkpoint(
    progress: dict[str, Any],
    *,
    label: str,
    segment: dict[str, Any],
    spec: ConvergenceSpec,
) -> dict[str, Any]:
    """Promote BEST only when White-100 guard passes and Gold-500 improves/tie-ante."""
    white = float((segment.get("white_100") or {}).get("win_rate_pct", 0.0) or 0.0)
    guard = evaluate_white_guard(white, spec)
    segment["white_guard"] = guard
    gold = segment.get("gold_bench_500") or {}
    wr_raw = gold.get("win_rate_pct")
    ante_raw = gold.get("mean_ante")
    wr = float(wr_raw) if wr_raw is not None else -1.0
    ante = float(ante_raw) if ante_raw is not None else -1.0
    if guard["blocked_best"]:
        segment["promoted_to_best"] = False
        segment["best_promotion_blocked"] = True
        segment["recovery_required"] = True
        progress["recovery_required"] = True
        progress.setdefault("warnings", []).append(
            {
                "type": "white_guard",
                "segment": label,
                "white_win_pct": white,
                "threshold_pct": float(spec.white_guard_pct),
            }
        )
        return {"promoted": False, "blocked_by_white_guard": True, "white_guard": guard}
    segment["best_promotion_blocked"] = False
    current = progress.get("best_checkpoint") or {}
    if not current:
        better = True
    else:
        cwr = float(current.get("gold_bench_500_win_rate_pct", -1.0))
        cante = float(current.get("gold_bench_500_mean_ante", -1.0))
        better = wr > cwr or (wr == cwr and ante > cante)
    promoted = bool(better)
    if promoted:
        progress["best_checkpoint"] = {
            "label": label,
            "checkpoint": segment.get("checkpoint"),
            "gold_bench_500_win_rate_pct": wr,
            "gold_bench_500_mean_ante": ante,
            "white_100_win_rate_pct": white,
        }
        segment["promoted"] = label
        segment["promoted_to_best"] = True
    else:
        segment["promoted"] = None
        segment["promoted_to_best"] = False
    return {"promoted": promoted, "blocked_by_white_guard": False, "white_guard": guard}


# ---------------------------------------------------------------------------
# Segment / eval command builders and artifact helpers
# ---------------------------------------------------------------------------
@dataclass
class SegmentSpec:
    segment_index: int
    checkpoint_in: Path | None
    checkpoint_out: Path
    summary_out: Path
    steering_out: Path
    train_log: Path
    eval_white_out: Path
    eval_white_log: Path
    eval_gold_out: Path
    eval_gold_log: Path
    cycles: int
    ppo_total_cycles: int
    lr: float
    lr_min_frac: float = 1.0
    reward_mode: str = "pure_win"
    stake_mix: str = "8:0.75,7:0.15,6:0.05,1:0.05"
    obs_version: str = OBS_VERSION_V8
    deck: str = "b_red"
    back: str | None = None
    policy_head_mode: str = "pointer_v1"
    enable_subset_scorer: bool = True
    optimize_order: bool = False
    async_ring_buffer: bool = True
    auto_hw: bool = True
    seed_prefix: str = "TOKEN_TRAIN_V31C_"
    reward_config: str = "configs/v15_transformer.json"
    n_envs: int = 512
    n_threads: int | None = None
    rollout_steps: int = 32768
    minibatch_size: int = 4096
    n_epochs: int = 4
    target_kl: float = 0.03
    shop_ent_mult: float = 1.0
    kl_beta0: float = 0.0
    gamma: float = 0.999
    gae_lambda: float = 0.95
    reset_online_state: bool = False
    play_score_prior_init: float | None = None
    resume_partial: bool = False
    allow_v8_to_v9_warmstart: bool = False
    allow_v9_to_v10_warmstart: bool = False
    allow_v9_to_v11_warmstart: bool = False
    allow_v10_to_v11_warmstart: bool = False
    use_v41_cls_readout: bool = False
    use_v41_new_feature_adapter: bool = False
    v41_cls_readout_init_std: float | None = None
    v41_new_feature_init_std: float | None = None
    v42_readout_mode: str | None = None
    v42_readout_gate_init: float | None = None
    use_v42_decoupled_readout: bool = False
    use_v42_layer_fused_pma: bool = False
    v42_pma_pol_queries: int | None = None
    v42_pma_val_queries: int | None = None
    v43_val_l3_grad_scale: float | None = None
    use_v43_phase_routed_pma: bool = False
    use_v43_combat_macro_gate: bool = False
    use_deck_stake_film: bool = False
    reinit_v42_readout: bool = False
    v42_backbone_lr_mult: float | None = None
    v42_head_lr_mult: float | None = None
    v42_gate_lr: float | None = None
    v42_apply_asymmetric_sp: bool = False
    v42_sp_l0_2_lambda: float | None = None
    v42_sp_l3_val_lambda: float | None = None
    v42_sp_pol_lambda: float | None = None
    v42_sp_seed: int | None = None
    deck_mixture: str | None = None
    fdr_weighted_selection: bool = False
    physics_summary_version: int | None = None
    device: str | None = None
    torch_threads: int | None = None
    eval_device: str = "cpu"
    eval_n_slots: int = 64
    eval_n_threads: int = 16
    eval_torch_threads: int = 2
    segment_start_global_cycle: int = 0
    eval_effort_metrics: bool = True
    extra_train_flags: list[str] = field(default_factory=list)
    extra_eval_flags: list[str] = field(default_factory=list)


def build_train_cmd(
    spec: SegmentSpec,
    *,
    root: Path | str,
    python: str = sys.executable,
) -> list[str]:
    root_p = Path(root)
    cmd: list[str] = [
        str(python),
        "-u",
        "scripts/train_token_ppo.py",
        "--obs-version",
        str(spec.obs_version),
        "--deck",
        str(spec.deck or "b_red"),
    ]
    if spec.back is not None:
        cmd.extend(["--back", str(spec.back)])
    cmd.extend(
        [
            "--policy-head-mode",
            str(spec.policy_head_mode),
            "--out",
            rel_path(spec.checkpoint_out, root_p),
            "--summary-out",
            rel_path(spec.summary_out, root_p),
            "--steering-log",
            rel_path(spec.steering_out, root_p),
            "--reward-mode",
            str(spec.reward_mode),
            "--reward-config",
            str(spec.reward_config),
            "--stake-mix",
            str(spec.stake_mix),
            "--lr",
            repr(float(spec.lr)),
            "--lr-min-frac",
            repr(float(spec.lr_min_frac)),
            "--kl-beta0",
            repr(float(spec.kl_beta0)),
            "--gamma",
            repr(float(spec.gamma)),
            "--gae-lambda",
            repr(float(spec.gae_lambda)),
            "--shop-ent-mult",
            repr(float(spec.shop_ent_mult)),
            "--n-envs",
            str(int(spec.n_envs)),
            "--rollout-steps",
            str(int(spec.rollout_steps)),
            "--minibatch-size",
            str(int(spec.minibatch_size)),
            "--n-epochs",
            str(int(spec.n_epochs)),
            "--target-kl",
            repr(float(spec.target_kl)),
            "--cycles",
            str(int(spec.cycles)),
            "--ppo-total-cycles",
            str(int(spec.ppo_total_cycles)),
            "--post-eval-interval",
            str(int(spec.cycles)),
            "--seed-prefix",
            str(spec.seed_prefix),
        ]
    )
    if spec.enable_subset_scorer:
        cmd.append("--enable-subset-scorer")
    if spec.optimize_order:
        cmd.append("--optimize-order")
    if spec.physics_summary_version is not None:
        cmd.extend(["--physics-summary-version", str(int(spec.physics_summary_version))])
    if spec.use_v41_cls_readout:
        cmd.append("--use-v41-cls-readout")
    if spec.v41_cls_readout_init_std is not None:
        cmd.extend(
            ["--v41-cls-readout-init-std", repr(float(spec.v41_cls_readout_init_std))]
        )
    if spec.use_v41_new_feature_adapter:
        cmd.append("--use-v41-new-feature-adapter")
    if spec.v41_new_feature_init_std is not None:
        cmd.extend(
            [
                "--v41-new-feature-init-std",
                repr(float(spec.v41_new_feature_init_std)),
            ]
        )
    if spec.async_ring_buffer:
        cmd.append("--async-ring-buffer")
    if spec.auto_hw:
        cmd.append("--auto-hw")
    if spec.n_threads is not None:
        cmd.extend(["--n-threads", str(int(spec.n_threads))])
    if spec.device is not None:
        cmd.extend(["--device", str(spec.device)])
    if spec.torch_threads is not None:
        cmd.extend(["--torch-threads", str(int(spec.torch_threads))])
    if spec.reset_online_state:
        cmd.append("--reset-online-state")
    if spec.resume_partial:
        cmd.append("--resume-partial")
    if spec.allow_v8_to_v9_warmstart:
        cmd.append("--allow-v8-to-v9-warmstart")
    if spec.allow_v9_to_v10_warmstart:
        cmd.append("--allow-v9-to-v10-warmstart")
    if spec.allow_v9_to_v11_warmstart:
        cmd.append("--allow-v9-to-v11-warmstart")
    if spec.allow_v10_to_v11_warmstart:
        cmd.append("--allow-v10-to-v11-warmstart")
    if spec.v42_readout_mode is not None:
        cmd.extend(["--v42-readout-mode", str(spec.v42_readout_mode)])
    if spec.v42_readout_gate_init is not None:
        cmd.extend(
            ["--v42-readout-gate-init", repr(float(spec.v42_readout_gate_init))]
        )
    if spec.use_v42_decoupled_readout:
        cmd.append("--v42-decoupled-readout")
    if spec.use_v42_layer_fused_pma:
        cmd.append("--use-v42-layer-fused-pma")
        if spec.v42_pma_pol_queries is not None:
            cmd.extend(["--v42-pma-pol-queries", str(int(spec.v42_pma_pol_queries))])
        if spec.v42_pma_val_queries is not None:
            cmd.extend(["--v42-pma-val-queries", str(int(spec.v42_pma_val_queries))])
    if spec.v43_val_l3_grad_scale is not None:
        cmd.extend(
            ["--v43-val-l3-grad-scale", repr(float(spec.v43_val_l3_grad_scale))]
        )
    if spec.use_v43_phase_routed_pma:
        cmd.append("--use-v43-phase-routed-pma")
    if spec.use_v43_combat_macro_gate:
        cmd.append("--use-v43-combat-macro-gate")
    if spec.use_deck_stake_film:
        cmd.append("--use-deck-stake-film")
    if spec.reinit_v42_readout:
        cmd.append("--reinit-v42-readout")
    if spec.v42_backbone_lr_mult is not None:
        cmd.extend(
            ["--v42-backbone-lr-mult", repr(float(spec.v42_backbone_lr_mult))]
        )
    if spec.v42_head_lr_mult is not None:
        cmd.extend(["--v42-head-lr-mult", repr(float(spec.v42_head_lr_mult))])
    if spec.v42_gate_lr is not None:
        cmd.extend(["--v42-gate-lr", repr(float(spec.v42_gate_lr))])
    if spec.v42_apply_asymmetric_sp:
        cmd.append("--v42-apply-asymmetric-sp")
        if spec.v42_sp_l0_2_lambda is not None:
            cmd.extend(
                ["--v42-sp-l0-2-lambda", repr(float(spec.v42_sp_l0_2_lambda))]
            )
        if spec.v42_sp_l3_val_lambda is not None:
            cmd.extend(
                ["--v42-sp-l3-val-lambda", repr(float(spec.v42_sp_l3_val_lambda))]
            )
        if spec.v42_sp_pol_lambda is not None:
            cmd.extend(
                ["--v42-sp-pol-lambda", repr(float(spec.v42_sp_pol_lambda))]
            )
        if spec.v42_sp_seed is not None:
            cmd.extend(["--v42-sp-seed", str(int(spec.v42_sp_seed))])
    if spec.deck_mixture:
        cmd.extend(["--deck-mixture", str(spec.deck_mixture)])
    if spec.fdr_weighted_selection:
        cmd.append("--fdr-weighted-selection")
    if spec.play_score_prior_init is not None:
        cmd.extend(["--play-score-prior-init", repr(float(spec.play_score_prior_init))])
    if spec.checkpoint_in is not None:
        cmd.extend(["--checkpoint", rel_path(spec.checkpoint_in, root_p)])
    extra_flags = [str(x) for x in spec.extra_train_flags]
    if (
        str(spec.reward_mode) == "pure_win" or "--use-p-win-head" in extra_flags
    ) and "--stop-on-win" not in extra_flags:
        cmd.append("--stop-on-win")
    cmd.extend(extra_flags)
    return cmd


V42_SP_MODES: tuple[str, ...] = ("off", "on_start", "adaptive", "periodic")


def _extract_finite_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    for key in keys:
        raw = mapping.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        val = float(raw)
        if val == val and abs(val) != float("inf"):
            return val
    return None


def _ordered_completed_segments(
    segments_history: Mapping[str, Any] | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not segments_history:
        return []
    items: list[dict[str, Any]] = []
    if isinstance(segments_history, Mapping):
        for key, value in segments_history.items():
            if not isinstance(value, Mapping):
                continue
            entry = dict(value)
            if "segment" not in entry:
                skey = str(key)
                if skey.startswith("seg") and skey[3:].isdigit():
                    entry["segment"] = int(skey[3:])
            items.append(entry)
    else:
        items = [dict(v) for v in segments_history if isinstance(v, Mapping)]
    completed = [e for e in items if e.get("complete", True)]
    completed.sort(key=lambda e: int(e.get("segment", 0)))
    return completed


def _extract_val_e90(seg_entry: Mapping[str, Any]) -> float | None:
    val = _extract_finite_float(seg_entry, "value_head_in_e90")
    if val is not None:
        return val
    rh = seg_entry.get("repr_health")
    if isinstance(rh, Mapping):
        return _extract_finite_float(rh, "value_head_in_e90")
    return None


def _extract_pre_ev(seg_entry: Mapping[str, Any]) -> float | None:
    val = _extract_finite_float(seg_entry, "pre_ev", "explained_variance")
    if val is not None:
        return val
    tm = seg_entry.get("train_metrics")
    if isinstance(tm, Mapping):
        return _extract_finite_float(tm, "pre_ev", "explained_variance")
    return None


def should_trigger_v42_asymmetric_sp(
    mode: str,
    *,
    seg_num: int,
    start_segment: int,
    segments_history: Mapping[str, Any] | list[dict[str, Any]] | None,
    sp_history: list[dict[str, Any]] | None,
    cooldown: int = 4,
) -> tuple[bool, str]:
    """Pure segment-boundary decision helper for V42-R2 asymmetric S&P.

    Returns ``(should_trigger, reason)``.
    """
    m = str(mode or "off").strip().lower()
    if m not in V42_SP_MODES:
        raise ValueError(
            f"invalid v42_sp_mode {mode!r}; expected one of {V42_SP_MODES}"
        )
    if m == "off":
        return False, "mode_off"

    history = [e for e in (sp_history or []) if isinstance(e, Mapping)]
    if m == "on_start":
        if any(
            str(e.get("mode", "")).lower() == "on_start"
            or str(e.get("reason", "")).lower() == "on_start"
            for e in history
        ):
            return False, "on_start_already_triggered"
        if int(seg_num) == int(start_segment):
            return True, "on_start"
        return False, "not_start_segment"

    if m == "periodic":
        period = max(1, int(cooldown))
        if (int(seg_num) - int(start_segment)) % period == 0:
            return True, "periodic"
        return False, "periodic_wait"

    # adaptive mode
    last_trigger_segs = [
        int(e["segment"])
        for e in history
        if e.get("segment") is not None and not isinstance(e.get("segment"), bool)
    ]
    if last_trigger_segs:
        gap = int(seg_num) - max(last_trigger_segs)
        if gap < int(cooldown):
            return False, f"cooldown_active({gap}<{int(cooldown)})"

    ordered = _ordered_completed_segments(segments_history)
    if len(ordered) >= 2:
        last_val = _extract_val_e90(ordered[-1])
        prev_val = _extract_val_e90(ordered[-2])
        prior_vals = [
            v for v in (_extract_val_e90(e) for e in ordered[:-1]) if v is not None
        ]
        peak_val = max(prior_vals) if prior_vals else None
        if last_val is not None:
            rel_drop_prev = (
                prev_val is not None
                and prev_val > 0.0
                and (prev_val - last_val) / prev_val >= 0.30
            )
            rel_drop_peak = (
                peak_val is not None
                and peak_val > 0.0
                and (peak_val - last_val) / peak_val >= 0.30
            )
            drop_below_12 = last_val < 12.0 and (
                (prev_val is not None and prev_val >= 12.0)
                or (peak_val is not None and peak_val >= 12.0)
            )
            if rel_drop_prev or rel_drop_peak or drop_below_12:
                return True, "adaptive_val_e90_drop"

    if len(ordered) >= 3:
        ev0 = _extract_pre_ev(ordered[-3])
        ev1 = _extract_pre_ev(ordered[-2])
        ev2 = _extract_pre_ev(ordered[-1])
        if (
            ev0 is not None
            and ev1 is not None
            and ev2 is not None
            and abs(ev1 - ev0) < 0.005
            and abs(ev2 - ev1) < 0.005
        ):
            return True, "adaptive_pre_ev_plateau"

    return False, "adaptive_no_trigger"


def build_eval_cmd(
    spec: SegmentSpec,
    *,
    which: str,
    root: Path | str,
    python: str = sys.executable,
) -> list[str]:
    root_p = Path(root)
    if which == "white":
        seed_prefix, games, stake = "DIAG_PROBE_W_", 100, 1
        out_json = spec.eval_white_out
    elif which == "gold":
        seed_prefix, games, stake = "GOLD_BENCH_", 500, 8
        out_json = spec.eval_gold_out
    else:
        raise ValueError(f"unknown eval kind: {which!r}")
    cmd: list[str] = [
        str(python),
        "-u",
        "scripts/eval_token_transformer.py",
        "--checkpoint",
        rel_path(spec.checkpoint_out, root_p),
        "--obs-version",
        str(spec.obs_version),
        "--policy-head-mode",
        str(spec.policy_head_mode),
        "--seed-prefix",
        seed_prefix,
        "--games",
        str(games),
        "--stake",
        str(stake),
        "--stop-on-win",
        "--device",
        str(spec.eval_device),
        "--n-slots",
        str(int(spec.eval_n_slots)),
        "--n-threads",
        str(int(spec.eval_n_threads)),
        "--torch-threads",
        str(int(spec.eval_torch_threads)),
        "--out",
        rel_path(out_json, root_p),
    ]
    if spec.deck and str(spec.deck) != "b_red":
        cmd.extend(["--deck", str(spec.deck)])
    if spec.back is not None:
        cmd.extend(["--back", str(spec.back)])
    if spec.enable_subset_scorer:
        cmd.append("--subset-select-mode")
    if spec.optimize_order:
        cmd.append("--optimize-order")
    if spec.physics_summary_version is not None:
        cmd.extend(["--physics-summary-version", str(int(spec.physics_summary_version))])
    if spec.use_v41_cls_readout:
        cmd.append("--use-v41-cls-readout")
    if spec.v41_cls_readout_init_std is not None:
        cmd.extend(
            ["--v41-cls-readout-init-std", repr(float(spec.v41_cls_readout_init_std))]
        )
    if spec.use_v41_new_feature_adapter:
        cmd.append("--use-v41-new-feature-adapter")
    if spec.v41_new_feature_init_std is not None:
        cmd.extend(
            [
                "--v41-new-feature-init-std",
                repr(float(spec.v41_new_feature_init_std)),
            ]
        )
    if spec.v42_readout_mode is not None:
        cmd.extend(["--v42-readout-mode", str(spec.v42_readout_mode)])
    if spec.v42_readout_gate_init is not None:
        cmd.extend(
            ["--v42-readout-gate-init", repr(float(spec.v42_readout_gate_init))]
        )
    # Eval JSON effort/dignity metrics are ON by default in eval_token_transformer
    # (pointer_v1); only the explicit opt-out needs a child CLI flag.
    if not bool(getattr(spec, "eval_effort_metrics", True)):
        cmd.append("--no-effort-metrics")
    cmd.extend(str(x) for x in spec.extra_eval_flags)
    return cmd


def _eval_summary_error(name: str, message: str) -> ValueError:
    return ValueError(f"eval JSON {name}: {message}")


def _require_eval_float(student: Mapping[str, Any], key: str, name: str) -> float:
    if key not in student:
        raise _eval_summary_error(
            name, f"missing required key 'results.student.{key}'"
        )
    value = student[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _eval_summary_error(
            name,
            f"results.student.{key} must be a finite number, got {value!r} "
            f"({type(value).__name__})",
        )
    if not math.isfinite(float(value)):
        raise _eval_summary_error(
            name, f"results.student.{key} must be finite, got {value!r}"
        )
    return float(value)


def _require_eval_int(
    student: Mapping[str, Any],
    key: str,
    name: str,
    *,
    optional: bool = False,
    default: int = 0,
) -> int:
    if key not in student:
        if optional:
            return int(default)
        raise _eval_summary_error(
            name, f"missing required key 'results.student.{key}'"
        )
    value = student[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise _eval_summary_error(
            name,
            f"results.student.{key} must be a non-negative integer, got {value!r} "
            f"({type(value).__name__})",
        )
    if int(value) < 0:
        raise _eval_summary_error(
            name, f"results.student.{key} must be >= 0, got {value!r}"
        )
    return int(value)


def _summarize_eval_payload(raw: Any, name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise _eval_summary_error(
            name,
            f"root must be a JSON object, got {type(raw).__name__}",
        )
    results = raw.get("results")
    if not isinstance(results, dict):
        raise _eval_summary_error(
            name,
            f"'results' must be a JSON object, got {type(results).__name__}",
        )
    student = results.get("student")
    if not isinstance(student, dict):
        raise _eval_summary_error(
            name,
            f"'results.student' must be a JSON object, got {type(student).__name__}",
        )
    win_rate = _require_eval_float(student, "win_rate_pct", name)
    mean_ante = _require_eval_float(student, "mean_ante", name)
    wins = _require_eval_int(student, "wins", name)
    games = _require_eval_int(student, "games", name)
    refused = _require_eval_int(student, "refused_actions", name)
    softlocks = _require_eval_int(student, "softlocks", name)
    sla_raw = student.get("sla")
    if sla_raw is None:
        sla: dict[str, Any] = {}
    elif isinstance(sla_raw, dict):
        sla = dict(sla_raw)
    else:
        raise _eval_summary_error(
            name,
            f"'results.student.sla' must be a JSON object, got {type(sla_raw).__name__}",
        )
    if "passed" in sla and not isinstance(sla["passed"], bool):
        raise _eval_summary_error(
            name,
            f"'results.student.sla.passed' must be a bool, got {sla['passed']!r}",
        )
    nan_count = _require_eval_int(student, "nan_count", name, optional=True)
    inf_count = _require_eval_int(student, "inf_count", name, optional=True)
    policy_head_mode = raw.get("policy_head_mode")
    if policy_head_mode is not None and not isinstance(policy_head_mode, str):
        raise _eval_summary_error(
            name,
            f"'policy_head_mode' must be a string or null, got "
            f"{type(policy_head_mode).__name__}",
        )
    config_raw = raw.get("config")
    if config_raw is not None and not isinstance(config_raw, dict):
        raise _eval_summary_error(
            name,
            f"'config' must be a JSON object or null, got {type(config_raw).__name__}",
        )
    obs_version = raw.get("obs_version") or (config_raw or {}).get("obs_version")
    if obs_version is not None and not isinstance(obs_version, str):
        raise _eval_summary_error(
            name,
            f"'obs_version' must be a string or null, got {type(obs_version).__name__}",
        )
    effort_metrics = student.get("effort_metrics")
    if effort_metrics is not None and not isinstance(effort_metrics, dict):
        raise _eval_summary_error(
            name,
            f"'results.student.effort_metrics' must be a JSON object or null, got "
            f"{type(effort_metrics).__name__}",
        )
    effort_summary = student.get("effort_summary")
    if effort_summary is not None and not isinstance(effort_summary, dict):
        raise _eval_summary_error(
            name,
            f"'results.student.effort_summary' must be a JSON object or null, got "
            f"{type(effort_summary).__name__}",
        )
    token_trunc_total = student.get("token_truncation_total")
    token_trunc_delta_total = student.get("token_truncation_delta_total")
    token_trunc_telemetry = student.get("token_truncation_telemetry")
    if token_trunc_telemetry is not None and not isinstance(token_trunc_telemetry, dict):
        token_trunc_telemetry = None
    ps_version = student.get("physics_summary_version")
    val_ece_pwin_g = student.get("val_ece_pwin_g")
    if val_ece_pwin_g is None:
        val_ece_pwin_g = student.get("val_ece_pwin_game_weighted")
    val_pwin_mean_pred_g = student.get("val_pwin_mean_pred_game_weighted")
    val_pwin_mean_target_g = student.get("val_pwin_mean_target_game_weighted")
    cf_tv = student.get("counterfactual_tv")
    if cf_tv is not None and not isinstance(cf_tv, dict):
        cf_tv = None
    neural_gate = student.get("neural_utilization_gate")
    if neural_gate is not None and not isinstance(neural_gate, dict):
        neural_gate = None
    diag_flags = student.get("diagnostic_flags")
    if diag_flags is not None and not isinstance(diag_flags, list):
        diag_flags = None
    v42_gate_stats = student.get("v42_readout_gate_stats")
    if v42_gate_stats is not None and not isinstance(v42_gate_stats, dict):
        v42_gate_stats = None
    by_deck_stake = student.get("by_deck_stake")
    if by_deck_stake is not None and not isinstance(by_deck_stake, dict):
        by_deck_stake = None
    telemetry_sanity = student.get("telemetry_sanity")
    if telemetry_sanity is not None and not isinstance(telemetry_sanity, dict):
        telemetry_sanity = None
    return {
        "win_rate_pct": win_rate,
        "mean_ante": mean_ante,
        "wins": wins,
        "games": games,
        "refused_actions": refused,
        "softlocks": softlocks,
        "sla": sla,
        "sla_passed": bool(sla.get("passed", False)),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "policy_head_mode": policy_head_mode,
        "obs_version": obs_version,
        "effort_metrics": effort_metrics,
        "effort_summary": effort_summary,
        "token_truncation_total": token_trunc_total,
        "token_truncation_delta_total": token_trunc_delta_total,
        "token_truncation_telemetry": token_trunc_telemetry,
        "physics_summary_version": ps_version,
        "val_ece_pwin_g": val_ece_pwin_g,
        "val_pwin_mean_pred_game_weighted": val_pwin_mean_pred_g,
        "val_pwin_mean_target_game_weighted": val_pwin_mean_target_g,
        "counterfactual_tv": cf_tv,
        "neural_utilization_gate": neural_gate,
        "diagnostic_flags": diag_flags,
        "v42_readout_gate_stats": v42_gate_stats,
        "by_deck_stake": by_deck_stake,
        "telemetry_sanity": telemetry_sanity,
    }


def summary_from_eval_json(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    name = p.name
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"failed to read eval JSON {name}: {type(exc).__name__}: {exc}"
        ) from exc
    summary = _summarize_eval_payload(raw, name)
    summary["eval_json"] = str(path)
    return {
        "eval_json": summary["eval_json"],
        "win_rate_pct": summary["win_rate_pct"],
        "mean_ante": summary["mean_ante"],
        "wins": summary["wins"],
        "games": summary["games"],
        "refused_actions": summary["refused_actions"],
        "softlocks": summary["softlocks"],
        "sla": summary["sla"],
        "sla_passed": summary["sla_passed"],
        "nan_count": summary["nan_count"],
        "inf_count": summary["inf_count"],
        "policy_head_mode": summary["policy_head_mode"],
        "obs_version": summary["obs_version"],
        "effort_metrics": summary["effort_metrics"],
        "effort_summary": summary["effort_summary"],
        "token_truncation_total": summary["token_truncation_total"],
        "token_truncation_delta_total": summary["token_truncation_delta_total"],
        "token_truncation_telemetry": summary["token_truncation_telemetry"],
        "physics_summary_version": summary["physics_summary_version"],
        "val_ece_pwin_g": summary["val_ece_pwin_g"],
        "val_pwin_mean_pred_game_weighted": summary["val_pwin_mean_pred_game_weighted"],
        "val_pwin_mean_target_game_weighted": summary[
            "val_pwin_mean_target_game_weighted"
        ],
        "counterfactual_tv": summary["counterfactual_tv"],
        "neural_utilization_gate": summary["neural_utilization_gate"],
        "diagnostic_flags": summary["diagnostic_flags"],
        "v42_readout_gate_stats": summary["v42_readout_gate_stats"],
        "by_deck_stake": summary["by_deck_stake"],
        "telemetry_sanity": summary["telemetry_sanity"],
    }


def _valid_summary_json_payload(raw: Any) -> bool:
    if not isinstance(raw, dict):
        return False
    if "stage" not in raw or "elapsed_s" not in raw:
        return False
    if not isinstance(raw["stage"], str):
        return False
    elapsed = raw["elapsed_s"]
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        return False
    return math.isfinite(float(elapsed))


def _valid_json_file(path: Path, *, kind: str | None = None) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if kind == "eval":
        try:
            _summarize_eval_payload(raw, p.name)
            return True
        except ValueError:
            return False
    if kind == "summary":
        return _valid_summary_json_payload(raw)
    if isinstance(raw, dict) and "results" in raw:
        try:
            _summarize_eval_payload(raw, p.name)
            return True
        except ValueError:
            return False
    return _valid_summary_json_payload(raw)


def _log_has_nonfinite(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")[-4000:].lower()
    except Exception:
        return False
    return any(
        marker in text
        for marker in ("non-finite", "nonfinite", "nan detected", "nan_found", "inf detected")
    )


def extract_segment_resource_summary(
    summary_path: Path | str | None,
    steering_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Extract latest normalized resource metrics from steering JSONL / summary JSON."""
    entry: dict[str, Any] | None = None
    if steering_path is not None:
        sp = Path(steering_path)
        if sp.exists():
            try:
                lines = [
                    ln.strip()
                    for ln in sp.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
            except Exception:
                lines = []
            for line in reversed(lines):
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if isinstance(row, Mapping):
                    res = row.get("resource")
                    if isinstance(res, Mapping):
                        entry = format_resource_progress_entry(
                            collect_s=res.get("collect_s", row.get("collect_elapsed_s")),
                            update_s=res.get("update_s", row.get("ppo_update_s")),
                            metrics=res,
                        )
                        break
    if entry is None and summary_path is not None:
        mp = Path(summary_path)
        if mp.exists():
            try:
                raw = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                raw = None
            if isinstance(raw, Mapping):
                cycles = raw.get("cycles")
                if isinstance(cycles, list) and cycles:
                    last = cycles[-1]
                    if isinstance(last, Mapping):
                        res = last.get("resource")
                        if isinstance(res, Mapping):
                            entry = format_resource_progress_entry(
                                collect_s=res.get("collect_s"),
                                update_s=res.get("update_s", last.get("ppo_update_s")),
                                metrics=res,
                            )
    return entry


def record_segment_resource_progress(
    progress: dict[str, Any],
    *,
    segment_key: str,
    resource: Mapping[str, Any] | None = None,
    cleanup: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Record normalized resource telemetry for a segment into ``progress`` dict."""
    if resource is None and cleanup is None:
        return None
    normalized = format_resource_progress_entry(
        collect_s=resource.get("collect_s") if isinstance(resource, Mapping) else None,
        update_s=resource.get("update_s") if isinstance(resource, Mapping) else None,
        metrics=resource if isinstance(resource, Mapping) else None,
        cleanup=cleanup if isinstance(cleanup, Mapping) else None,
    )
    segs = progress.setdefault("segments", {})
    seg_entry = segs.get(segment_key)
    if isinstance(seg_entry, dict):
        seg_entry["resource"] = normalized
    progress["last_resource"] = normalized
    return normalized


def run_train_segment(
    spec: SegmentSpec,
    *,
    root: Path | str,
    log: Callable[[str], None] | None = None,
    heartbeat_cb: Callable[[str], None] | None = None,
    timeout: float | None = None,
    python: str = sys.executable,
) -> dict[str, Any]:
    """Run or crash-safely resume one training segment (summary missing + ckpt exists)."""
    root_p = Path(root)
    spec.summary_out.parent.mkdir(parents=True, exist_ok=True)
    spec.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    log = log or (lambda _m: None)
    if _valid_json_file(spec.summary_out, kind="summary") and spec.checkpoint_out.exists():
        log(f"reusing existing summary/checkpoint {spec.summary_out.name}")
        try:
            raw = json.loads(spec.summary_out.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"failed to read summary JSON {spec.summary_out.name}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ValueError(
                f"summary JSON {spec.summary_out.name} must be an object, "
                f"got {type(raw).__name__}"
            )
        elapsed_s = raw.get("elapsed_s", 0.0)
        if (
            isinstance(elapsed_s, bool)
            or not isinstance(elapsed_s, (int, float))
            or not math.isfinite(float(elapsed_s))
        ):
            raise ValueError(
                f"summary JSON {spec.summary_out.name}: elapsed_s must be a finite "
                f"number, got {elapsed_s!r}"
            )
        return {
            "reused": True,
            "partial_resume": False,
            "train_wall_s": float(elapsed_s or 0.0),
            "summary_json": rel_path(spec.summary_out, root_p),
            "checkpoint": rel_path(spec.checkpoint_out, root_p),
            "nan_found": False,
        }
    partial_resume = False
    if spec.checkpoint_out.exists() and not spec.summary_out.exists():
        partial_resume = True
        log(
            f"crash-safe partial resume: {spec.checkpoint_out.name} exists without summary; "
            "resuming from partial checkpoint"
        )
        spec.resume_partial = True
        # If checkpoint already reports full segment cycles, skip training and synthesize summary.
        completed_local = 0
        try:
            import torch  # local import only for checkpoint metadata inspection

            ckpt = torch.load(spec.checkpoint_out, map_location="cpu", weights_only=True)
            meta_global = int(ckpt.get("global_cycle") or 0)
            meta_cycle = int(ckpt.get("cycle") or 0)
            online = ckpt.get("online_state") or {}
            ppo_cycle = int(online.get("ppo_cycle") or meta_global or 0)
            start_global = int(getattr(spec, "segment_start_global_cycle", 0) or 0)
            if start_global > 0:
                completed_local = max(0, ppo_cycle - start_global)
            else:
                completed_local = max(0, meta_cycle)
        except Exception:
            completed_local = 0
        if completed_local >= int(spec.cycles):
            synth = {
                "stage": "ppo",
                "partial_resume": True,
                "summary_synthesized_from_checkpoint": True,
                "cycles_completed": completed_local,
                "elapsed_s": 0.0,
                "checkpoint_out": rel_path(spec.checkpoint_out, root_p),
            }
            atomic_write_json(spec.summary_out, synth)
            log("partial checkpoint already at segment cycle target; synthesized summary")
            return {
                "reused": False,
                "partial_resume": True,
                "summary_synthesized": True,
                "train_wall_s": 0.0,
                "summary_json": rel_path(spec.summary_out, root_p),
                "checkpoint": rel_path(spec.checkpoint_out, root_p),
                "nan_found": False,
            }
        # Keep the original segment cycle target: train_token_ppo --resume-partial
        # subtracts the checkpoint's restored `cycle` and runs only the remainder.
        # Strip one-shot start-segment flags so partial resume cannot crash or
        # double-apply startup mutations.
        spec.checkpoint_in = spec.checkpoint_out
        spec.reinit_v42_readout = False
        spec.v42_apply_asymmetric_sp = False
        if spec.extra_train_flags:
            spec.extra_train_flags = [
                f
                for f in spec.extra_train_flags
                if str(f) not in ("--init-from-ema", "--reset-exit-schedule")
            ]
    if spec.summary_out.exists() and not spec.checkpoint_out.exists():
        with contextlib.suppress(Exception):
            spec.summary_out.unlink()
    cmd = build_train_cmd(spec, root=root_p, python=python)
    log(f"start {spec.segment_index} train: {' '.join(cmd)}")
    boundary_cleanup: dict[str, Any] | None = None
    try:
        try:
            result = run_cmd(
                cmd,
                log_path=spec.train_log,
                what=f"v31c seg{spec.segment_index} train",
                cwd=root_p,
                env=env_with_pythonpath(root_p),
                timeout=timeout,
                heartbeat_cb=heartbeat_cb,
                check=True,
            )
        except CommandFailedError as exc:
            if _log_has_nonfinite(spec.train_log):
                raise RuntimeError(f"non-finite training failure: {exc}") from exc
            raise
    finally:
        boundary_cleanup = cleanup_segment_boundary(
            os.getpid(),
            tracked_child_pids=[],
            device="cpu",
        )
    if not spec.checkpoint_out.exists():
        raise RuntimeError(f"training did not produce {rel_path(spec.checkpoint_out, root_p)}")
    if not spec.summary_out.exists():
        raise RuntimeError(f"training did not produce {rel_path(spec.summary_out, root_p)}")
    resource_summary = extract_segment_resource_summary(
        spec.summary_out, spec.steering_out
    )
    return {
        "reused": False,
        "partial_resume": partial_resume,
        "train_wall_s": float(result.elapsed_s),
        "summary_json": rel_path(spec.summary_out, root_p),
        "checkpoint": rel_path(spec.checkpoint_out, root_p),
        "nan_found": _log_has_nonfinite(spec.train_log),
        "resource": resource_summary,
        "boundary_cleanup": boundary_cleanup,
    }


def ensure_eval(
    spec: SegmentSpec,
    *,
    which: str,
    root: Path | str,
    log: Callable[[str], None] | None = None,
    timeout: float | None = None,
    python: str = sys.executable,
) -> dict[str, Any]:
    """Run one evaluation (or reuse valid JSON), returning its summary."""
    log = log or (lambda _m: None)
    root_p = Path(root)
    out_json = spec.eval_white_out if which == "white" else spec.eval_gold_out
    log_path = spec.eval_white_log if which == "white" else spec.eval_gold_log
    if not _valid_json_file(out_json, kind="eval"):
        if out_json.exists():
            with contextlib.suppress(Exception):
                out_json.unlink()
        cmd = build_eval_cmd(spec, which=which, root=root_p, python=python)
        log(f"start {spec.segment_index} eval {which}: {' '.join(cmd)}")
        run_cmd(
            cmd,
            log_path=log_path,
            what=f"v31c seg{spec.segment_index} eval {which}",
            cwd=root_p,
            env=env_with_pythonpath(root_p),
            timeout=timeout,
            check=True,
        )
    if not _valid_json_file(out_json, kind="eval"):
        raise RuntimeError(f"eval {which} did not produce valid JSON: {out_json}")
    summary = summary_from_eval_json(out_json)
    summary["log"] = rel_path(log_path, root_p)
    return summary


def write_markdown_report(
    path: Path | str,
    progress: dict[str, Any],
    *,
    title: str = "v31c Convergence Report",
) -> None:
    """Write a compact Markdown summary (no absolute paths or environment secrets)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conv = progress.get("convergence") or {}
    best = progress.get("best_checkpoint") or {}
    lines = [
        f"# {title}",
        "",
        f"- status: `{progress.get('status', 'unknown')}`",
        f"- lr_level: `{conv.get('lr_level')}` / lr: `{conv.get('lr')}`",
        f"- best_gold_win_pct: `{conv.get('best_gold_win_pct')}`",
        f"- no_improve_streak: `{conv.get('no_improve_streak')}`",
        f"- recovery_required: `{progress.get('recovery_required', False)}`",
        "",
        "## Segments",
        "",
        "| segment | lr | White-100 | Gold-500 | best | white_guard |",
        "|---|---:|---:|---:|---|---|",
    ]
    for key, seg in sorted((progress.get("segments") or {}).items()):
        white = (seg.get("white_100") or {}).get("win_rate_pct")
        gold = (seg.get("gold_bench_500") or {}).get("win_rate_pct")
        guard = seg.get("white_guard") or {}
        lines.append(
            f"| {key} | {seg.get('lr')} | {white} | {gold} | "
            f"{seg.get('promoted_to_best', False)} | "
            f"{'BLOCKED' if guard.get('blocked_best') else 'ok'} |"
        )
    if best:
        lines.extend(
            [
                "",
                "## Best checkpoint",
                "",
                f"- label: `{best.get('label')}`",
                f"- checkpoint: `{best.get('checkpoint')}`",
                f"- gold_win_pct: `{best.get('gold_bench_500_win_rate_pct')}`",
                f"- gold_mean_ante: `{best.get('gold_bench_500_mean_ante')}`",
            ]
        )
    warnings = progress.get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- `{w}`" for w in warnings[-20:])
    lines.append("")
    tmp = p.parent / f".{p.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, p)
