"""Single source of truth for CLI presets, auto-device resolution, and 2-pass argparse.

Priority contract:
    legacy argparse defaults < --preset values < explicit CLI flags.
Preset keys are validated against the real parser destinations at runtime and in
unit tests so a preset typo can never be silently ignored.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from balatro_fsd.training.obs_versions import OBS_VERSION_V9, OBS_VERSION_V11
from balatro_fsd.util.json_safe import json_safe_cli as _json_safe

_LOG = logging.getLogger(__name__)

REVIEW_SCRIPT = "review_lost_games.py"
TRAIN_SCRIPT = "train_token_ppo.py"
CALIBRATE_SCRIPT = "calibrate_pwin_grvc.py"

# v39c generation window contract: exact EXIT_TRAIN_18000..19999 only.
V39C_SEED_START = 18000
V39C_SEED_END = 19999
V39C_NUM_SEEDS = V39C_SEED_END - V39C_SEED_START + 1
V39C_EXIT_SEED_MAX_INDEX = V39C_SEED_END
V39C_POSITIVE_MINING = True
V39C_RESET_EXIT_SCHEDULE = True

# v39d Pure-RL VSR generation window contract: exact EXIT_TRAIN_22000..23999.
# Non-overlapping with v39c 18000..19999 and the reserved UNSEEN numeric range
# 20000..21499 (dedicated UNSEEN_ namespace).
V39D_SEED_START = 22000
V39D_SEED_END = 23999
V39D_NUM_SEEDS = V39D_SEED_END - V39D_SEED_START + 1
V39D_EXIT_SEED_MAX_INDEX = V39D_SEED_END
V39C_PRESET_NAMES: tuple[str, ...] = (
    "v39c-auto",
    "v39c-mps",
    "v39c-cuda",
    "v39c-cpu",
)
V43_PRESET_NAMES: tuple[str, ...] = (
    "v43-auto",
    "v43-mps",
    "v43-cuda",
    "v43-cpu",
)
V44_6L_D384_PRESET_NAMES: tuple[str, ...] = (
    "v44-6l-d384",
    "v44-6l-d384-auto",
    "v44-6l-d384-mps",
    "v44-6l-d384-cuda",
    "v44-6l-d384-cpu",
)
# Explicit registry of reserved/used EXIT_TRAIN windows. v39c must never
# overlap any of these prior-generation/evaluation/reserved windows.
V39C_RESERVED_SEED_WINDOWS: tuple[dict[str, Any], ...] = (
    {"name": "legacy_v38c_exit_train", "start": 0, "end": 1999},
    {"name": "reserved_legacy_2000_5999", "start": 2000, "end": 5999},
    {"name": "v39a_exit_train", "start": 6000, "end": 7999},
    {"name": "reserved_8000_9999", "start": 8000, "end": 9999},
    {"name": "reserved_10000_11999", "start": 10000, "end": 11999},
    {"name": "eval_reserved_12000_12499", "start": 12000, "end": 12499},
    {"name": "reserved_12500_13999", "start": 12500, "end": 13999},
    {"name": "v39b_exit_train", "start": 14000, "end": 15999},
    {"name": "eval_v39b_16000_16499", "start": 16000, "end": 16499},
    {"name": "reserved_16500_17999", "start": 16500, "end": 17999},
)
V39D_RESERVED_SEED_WINDOWS: tuple[dict[str, Any], ...] = (
    *V39C_RESERVED_SEED_WINDOWS,
    {"name": "v39c_exit_train", "start": V39C_SEED_START, "end": V39C_SEED_END},
)
V39C_FORBIDDEN_SEALED_MARKERS: tuple[str, ...] = (
    "SEALED_HOLDOUT",
    "GOLD_HOLDOUT",
)
V39C_FORBIDDEN_BENCHMARK_MARKERS: tuple[str, ...] = (
    "GOLD_BENCH_",
    "WHITE_BENCH_",
)

REVIEW_PRESET_NAMES: tuple[str, ...] = (
    "legacy",
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
    *V39C_PRESET_NAMES,
)
TRAIN_PRESET_NAMES: tuple[str, ...] = (
    "legacy",
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
    *V39C_PRESET_NAMES,
    *V43_PRESET_NAMES,
    *V44_6L_D384_PRESET_NAMES,
)
CALIBRATE_PRESET_NAMES: tuple[str, ...] = (
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
    *V39C_PRESET_NAMES,
)

_PRESET_NAMES: dict[str, tuple[str, ...]] = {
    REVIEW_SCRIPT: REVIEW_PRESET_NAMES,
    TRAIN_SCRIPT: TRAIN_PRESET_NAMES,
    CALIBRATE_SCRIPT: CALIBRATE_PRESET_NAMES,
}

AUTO_DEVICE = "auto"

# Single source of truth for Fighting-Spirit CLI defaults.
# Validated by v38h (seg7 PROMOTE over v38g_seg11) and promoted to standard.
FIGHTING_SPIRIT_DEFAULTS: dict[str, Any] = {
    "loss_terminal_score_coef": 0.01,
    "value_v_min": -0.1,
    "critic_warmup_updates": 2,
    "score_ratio_tie_tau": 0.03,
}

# Single source of truth for generation/pipeline standard defaults.
# CLI arguments only override keys explicitly supplied by the caller.
STANDARD_DEFAULTS: dict[str, Any] = {
    "num_layers": 4,
    "d_model": 256,
    "nhead": 4,
    "policy_head_mode": "pointer_v1",
    "enable_subset_scorer": True,
    "amp_bf16": True,
    "gae_lambda_combat": 0.88,
    "gae_lambda_macro": 0.975,
    "fdr_mix_ratio": 0.25,
    "fdr_min_ante": 2,
    "fdr_max_ante": 5,
    "fdr_ring_cap": 512,
    "fdr_max_replays": 4,
    "balanced_extraction": True,
    "ante_stratified_noncombat": True,
    "noncombat_exploration_injection": True,
    "noncombat_candidates_m": 8,
    # Large balanced-extraction review budget; 32 silently truncated v39a Stage 2.
    "max_inflections": 12000,
    "pwin_tie_score_ratio": True,
    "pwin_tie_se_mult": 1.0,
    "pwin_tie_metric": "score_ratio",
    "pwin_tie_clear_rate_min_delta": 0.0625,
    "cps_single_blind_aux": True,
    "audit_exit_dataset": True,
    "audit_exit_dataset_must_pass": True,
    "seeds_start": 0,
    "num_seeds": 2000,
    "exit_seed_max_index": 1999,
    "positive_mining": False,
    "reset_exit_schedule": False,
    **FIGHTING_SPIRIT_DEFAULTS,
}


def validate_v39c_seed_ids(seed_ids: tuple[str, ...] | list[str]) -> None:
    """Reject sealed holdout/benchmark or out-of-window v39c seed IDs."""
    for raw in seed_ids:
        seed = str(raw)
        for marker in V39C_FORBIDDEN_SEALED_MARKERS:
            if marker in seed:
                raise ValueError(
                    f"v39c refusing sealed holdout seed {seed!r}: "
                    f"forbidden prefix marker {marker!r}"
                )
        for marker in V39C_FORBIDDEN_BENCHMARK_MARKERS:
            if marker in seed:
                raise ValueError(
                    f"v39c refusing benchmark seed {seed!r}: "
                    f"forbidden prefix marker {marker!r}"
                )
        if not seed.startswith("EXIT_TRAIN_"):
            raise ValueError(
                f"v39c seed {seed!r} must use EXIT_TRAIN_{V39C_SEED_START}.."
                f"{V39C_SEED_END} namespace"
            )
        suffix = seed[len("EXIT_TRAIN_") :]
        if not suffix or not suffix.isdigit():
            raise ValueError(f"v39c seed {seed!r} has non-numeric EXIT_TRAIN index")
        if len(suffix) > 1 and suffix.startswith("0"):
            raise ValueError(f"v39c seed {seed!r} must use canonical integer formatting")
        idx = int(suffix)
        if not (V39C_SEED_START <= idx <= V39C_SEED_END):
            raise ValueError(
                f"v39c seed {seed!r} index {idx} is outside EXIT_TRAIN_"
                f"{V39C_SEED_START}..{V39C_SEED_END}"
            )


def validate_v39c_seed_window(
    seeds_start: int,
    num_seeds: int,
    exit_seed_max_index: int,
    *,
    seed_ids: tuple[str, ...] | list[str] | None = None,
) -> tuple[int, int]:
    """Validate the exact v39c EXIT_TRAIN_18000..19999 seed window.

    Fail-fast guards cover: fallback to legacy 0..1999 defaults, overlap with
    registered previous-generation/evaluation/reserved windows, forbidden
    SEALED_HOLDOUT*/GOLD_HOLDOUT* prefix seeds, max-index overflow, and any
    wrong window bounds. Legacy non-v39c presets are unaffected.
    """
    try:
        start = int(seeds_start)
        count = int(num_seeds)
        max_idx = int(exit_seed_max_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "v39c seeds_start, num_seeds, and exit_seed_max_index must be integers"
        ) from exc
    if start != seeds_start or count != num_seeds or max_idx != exit_seed_max_index:
        raise ValueError(
            "v39c seeds_start, num_seeds, and exit_seed_max_index must be exact integers"
        )
    if count <= 0:
        raise ValueError(f"v39c num_seeds must be > 0, got {count}")
    if start < 0:
        raise ValueError(f"v39c seeds_start must be >= 0, got {start}")
    end = start + count - 1
    if seed_ids is not None:
        validate_v39c_seed_ids(seed_ids)
    if start == 0 and count == 2000 and end == 1999:
        raise ValueError(
            "v39c path fell back to default EXIT_TRAIN_0..1999; "
            f"requires the fixed v39c window EXIT_TRAIN_{V39C_SEED_START}.."
            f"{V39C_SEED_END} (seeds_start={V39C_SEED_START}, "
            f"num_seeds={V39C_NUM_SEEDS}, exit_seed_max_index="
            f"{V39C_EXIT_SEED_MAX_INDEX})"
        )
    for window in V39C_RESERVED_SEED_WINDOWS:
        w_start = int(window["start"])
        w_end = int(window["end"])
        if start <= w_end and w_start <= end:
            raise ValueError(
                f"v39c seed window EXIT_TRAIN_{start}..{end} overlaps reserved/"
                f"used window {window['name']} EXIT_TRAIN_{w_start}..{w_end}; "
                f"v39c requires EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END}"
            )
    if max_idx > V39C_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39c exit_seed_max_index={max_idx} exceeds max index "
            f"{V39C_EXIT_SEED_MAX_INDEX}"
        )
    if end > V39C_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39c seed range EXIT_TRAIN_{start}..{end} exceeds max index "
            f"{V39C_EXIT_SEED_MAX_INDEX}"
        )
    if (
        start != V39C_SEED_START
        or count != V39C_NUM_SEEDS
        or end != V39C_SEED_END
        or max_idx != V39C_EXIT_SEED_MAX_INDEX
    ):
        raise ValueError(
            f"v39c requires exact EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END} "
            f"window (seeds_start={V39C_SEED_START}, num_seeds={V39C_NUM_SEEDS}, "
            f"exit_seed_max_index={V39C_EXIT_SEED_MAX_INDEX}); got "
            f"seeds_start={start}, num_seeds={count}, range={start}..{end}, "
            f"exit_seed_max_index={max_idx}"
        )
    return start, count


def validate_v39c_grvc_seed_window(
    seeds_start: int,
    num_seeds: int,
    exit_seed_max_index: int,
    *,
    seed_ids: tuple[str, ...] | list[str] | None = None,
) -> tuple[int, int]:
    """Validate a v39c GRVC EXIT_TRAIN sub-window inside 18000..19999.

    GRVC collect/train may split the full v39c window into disjoint train/val
    sub-windows (e.g. 18000..19599 + 19600..19999, 18000..19799 + 19800..19999),
    but each window must be contiguous, non-empty, fully contained in
    EXIT_TRAIN_18000..19999, and bind exit_seed_max_index=19999. Forbidden
    sealed/benchmark prefixes, legacy 0..1999 fallback, and previous-generation
    reserved windows remain rejected exactly as for the full-window contract.
    """
    try:
        start = int(seeds_start)
        count = int(num_seeds)
        max_idx = int(exit_seed_max_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "v39c seeds_start, num_seeds, and exit_seed_max_index must be integers"
        ) from exc
    if start != seeds_start or count != num_seeds or max_idx != exit_seed_max_index:
        raise ValueError(
            "v39c seeds_start, num_seeds, and exit_seed_max_index must be exact integers"
        )
    if count <= 0:
        raise ValueError(f"v39c num_seeds must be > 0, got {count}")
    if start < 0:
        raise ValueError(f"v39c seeds_start must be >= 0, got {start}")
    end = start + count - 1
    if seed_ids is not None:
        validate_v39c_seed_ids(seed_ids)
    if start == 0 and count == 2000 and end == 1999:
        raise ValueError(
            "v39c path fell back to default EXIT_TRAIN_0..1999; "
            f"requires a GRVC sub-window inside EXIT_TRAIN_{V39C_SEED_START}.."
            f"{V39C_SEED_END} (outside the legacy window) with "
            f"exit_seed_max_index={V39C_EXIT_SEED_MAX_INDEX}"
        )
    for window in V39C_RESERVED_SEED_WINDOWS:
        w_start = int(window["start"])
        w_end = int(window["end"])
        if start <= w_end and w_start <= end:
            raise ValueError(
                f"v39c seed window EXIT_TRAIN_{start}..{end} overlaps reserved/"
                f"used window {window['name']} EXIT_TRAIN_{w_start}..{w_end} "
                f"(outside v39c window EXIT_TRAIN_{V39C_SEED_START}.."
                f"{V39C_SEED_END}); v39c GRVC requires a sub-window inside "
                f"EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END}"
            )
    if max_idx > V39C_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39c exit_seed_max_index={max_idx} exceeds max index "
            f"{V39C_EXIT_SEED_MAX_INDEX}"
        )
    if max_idx != V39C_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39c GRVC requires exit_seed_max_index="
            f"{V39C_EXIT_SEED_MAX_INDEX}, got {max_idx} (range "
            f"EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END})"
        )
    if start < V39C_SEED_START or end > V39C_SEED_END:
        raise ValueError(
            f"v39c seed window EXIT_TRAIN_{start}..{end} is outside "
            f"EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END}"
        )
    return start, count


def validate_v39d_seed_ids(seed_ids: tuple[str, ...] | list[str]) -> None:
    """Reject sealed holdout/benchmark or out-of-window v39d seed IDs."""
    for raw in seed_ids:
        seed = str(raw)
        for marker in V39C_FORBIDDEN_SEALED_MARKERS:
            if marker in seed:
                raise ValueError(
                    f"v39d refusing sealed holdout seed {seed!r}: "
                    f"forbidden prefix marker {marker!r}"
                )
        for marker in V39C_FORBIDDEN_BENCHMARK_MARKERS:
            if marker in seed:
                raise ValueError(
                    f"v39d refusing benchmark seed {seed!r}: "
                    f"forbidden prefix marker {marker!r}"
                )
        if not seed.startswith("EXIT_TRAIN_"):
            raise ValueError(
                f"v39d seed {seed!r} must use EXIT_TRAIN_{V39D_SEED_START}.."
                f"{V39D_SEED_END} namespace"
            )
        suffix = seed[len("EXIT_TRAIN_") :]
        if not suffix or not suffix.isdigit():
            raise ValueError(f"v39d seed {seed!r} has non-numeric EXIT_TRAIN index")
        if len(suffix) > 1 and suffix.startswith("0"):
            raise ValueError(f"v39d seed {seed!r} must use canonical integer formatting")
        idx = int(suffix)
        if not (V39D_SEED_START <= idx <= V39D_SEED_END):
            raise ValueError(
                f"v39d seed {seed!r} index {idx} is outside EXIT_TRAIN_"
                f"{V39D_SEED_START}..{V39D_SEED_END}"
            )


def validate_v39d_seed_window(
    seeds_start: int,
    num_seeds: int,
    exit_seed_max_index: int,
    *,
    seed_ids: tuple[str, ...] | list[str] | None = None,
) -> tuple[int, int]:
    """Validate the exact v39d EXIT_TRAIN_22000..23999 seed window.

    Rejects legacy defaults, overlap with prior/reserved windows (including v39c
    18000..19999), forbidden benchmark/holdout markers, and wrong bounds. The
    approved window starts at 22000 so it stays numerically disjoint from
    UNSEEN_20000..21499 as well as the earlier EXIT_TRAIN generations.
    """
    try:
        start = int(seeds_start)
        count = int(num_seeds)
        max_idx = int(exit_seed_max_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "v39d seeds_start, num_seeds, and exit_seed_max_index must be integers"
        ) from exc
    if start != seeds_start or count != num_seeds or max_idx != exit_seed_max_index:
        raise ValueError(
            "v39d seeds_start, num_seeds, and exit_seed_max_index must be exact integers"
        )
    if count <= 0:
        raise ValueError(f"v39d num_seeds must be > 0, got {count}")
    if start < 0:
        raise ValueError(f"v39d seeds_start must be >= 0, got {start}")
    end = start + count - 1
    if seed_ids is not None:
        validate_v39d_seed_ids(seed_ids)
    if start == 0 and count == 2000 and end == 1999:
        raise ValueError(
            "v39d path fell back to default EXIT_TRAIN_0..1999; "
            f"requires the fixed v39d window EXIT_TRAIN_{V39D_SEED_START}.."
            f"{V39D_SEED_END} (seeds_start={V39D_SEED_START}, "
            f"num_seeds={V39D_NUM_SEEDS}, exit_seed_max_index="
            f"{V39D_EXIT_SEED_MAX_INDEX})"
        )
    for window in V39D_RESERVED_SEED_WINDOWS:
        w_start = int(window["start"])
        w_end = int(window["end"])
        if start <= w_end and w_start <= end:
            raise ValueError(
                f"v39d seed window EXIT_TRAIN_{start}..{end} overlaps reserved/"
                f"used window {window['name']} EXIT_TRAIN_{w_start}..{w_end}; "
                f"v39d requires EXIT_TRAIN_{V39D_SEED_START}..{V39D_SEED_END}"
            )
    if max_idx > V39D_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39d exit_seed_max_index={max_idx} exceeds max index "
            f"{V39D_EXIT_SEED_MAX_INDEX}"
        )
    if end > V39D_EXIT_SEED_MAX_INDEX:
        raise ValueError(
            f"v39d seed range EXIT_TRAIN_{start}..{end} exceeds max index "
            f"{V39D_EXIT_SEED_MAX_INDEX}"
        )
    if (
        start != V39D_SEED_START
        or count != V39D_NUM_SEEDS
        or end != V39D_SEED_END
        or max_idx != V39D_EXIT_SEED_MAX_INDEX
    ):
        raise ValueError(
            f"v39d requires exact EXIT_TRAIN_{V39D_SEED_START}..{V39D_SEED_END} "
            f"window (seeds_start={V39D_SEED_START}, num_seeds={V39D_NUM_SEEDS}, "
            f"exit_seed_max_index={V39D_EXIT_SEED_MAX_INDEX}); got "
            f"seeds_start={start}, num_seeds={count}, range={start}..{end}, "
            f"exit_seed_max_index={max_idx}"
        )
    return start, count


def is_v39c_preset(preset_name: str | None) -> bool:
    return str(preset_name or "").strip().lower() in V39C_PRESET_NAMES


def _extract_cli_option(argv: list[str] | tuple[str, ...], option: str) -> str | None:
    """Return the last value supplied for ``--option`` (argparse last-wins)."""
    tokens = [str(t) for t in argv]
    value: str | None = None
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "--":
            break
        if token == option:
            if i + 1 < len(tokens):
                value = tokens[i + 1]
                i += 2
                continue
            break
        if token.startswith(f"{option}="):
            value = token.split("=", 1)[1]
        i += 1
    return value


def preset_device_token(script_name: str, preset_name: str) -> str:
    """Resolve the device token encoded in a validated preset name.

    Returns ``"cpu"`` for legacy/no-device presets, otherwise one of
    ``auto|mps|cuda|cpu``. Raises ValueError for unknown scripts/presets.
    """
    script = Path(str(script_name)).name
    if script not in _PRESET_NAMES and f"{script}.py" in _PRESET_NAMES:
        script = f"{script}.py"
    names = _PRESET_NAMES.get(script)
    if names is None:
        raise ValueError(f"unknown preset script: {script!r}")
    name = str(preset_name).strip()
    if name not in names:
        raise ValueError(
            f"unknown preset {name!r} for {script}; available: {list(names)}"
        )
    if name == "legacy":
        return "cpu"
    token = name.rsplit("-", 1)[-1].strip().lower()
    return _normalize_device(token) if token != "auto" else AUTO_DEVICE


def is_cuda_device_token(device: str | None) -> bool:
    """True for exact CUDA device tokens: ``cuda``, ``cuda:0``, ``cuda:1``, ..."""
    token = str(device or "").strip().lower()
    if token == "cuda":
        return True
    if not token.startswith("cuda:"):
        return False
    suffix = token[len("cuda:") :]
    return bool(suffix) and suffix.isascii() and suffix.isdigit()


def should_force_cpu_only(
    script_name: str,
    argv: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True when argv/preset requires hiding CUDA before imports.

    Shared robust guard for thin CLI drivers (calibrate/review):
    - Explicit ``--device`` overrides preset values (last occurrence wins).
    - ``cuda`` / ``cuda:N`` / ``auto`` devices keep CUDA visibility.
    - Legacy/no-preset, ``cpu``, and ``mps`` presets force CPU-only visibility.
    - Parsing is exact option-token based (no fragile whole-argv substring checks).
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    script = Path(str(script_name)).name
    if script not in _PRESET_NAMES and f"{script}.py" in _PRESET_NAMES:
        script = f"{script}.py"
    device = _extract_cli_option(tokens, "--device")
    if device is not None:
        token = str(device).strip().lower()
        return not (token == AUTO_DEVICE or is_cuda_device_token(token))
    preset = _extract_cli_option(tokens, "--preset")
    if preset is not None:
        try:
            token = preset_device_token(script, preset)
        except ValueError:
            return True
        return not (token == AUTO_DEVICE or is_cuda_device_token(token))
    return True


def configure_cuda_visibility_for_argv(
    script_name: str,
    argv: list[str] | tuple[str, ...] | None = None,
    *,
    environ: Any | None = None,
) -> bool:
    """Apply CPU-only CUDA visibility policy to ``environ`` (default os.environ).

    Sets ``CUDA_VISIBLE_DEVICES=""`` iff :func:`should_force_cpu_only` is True;
    CUDA/auto selections leave the environment untouched. Returns the policy bool.
    Safe to call at module import (before torch/native imports) and from main(argv).
    """
    force_cpu = should_force_cpu_only(script_name, argv)
    if force_cpu:
        target = os.environ if environ is None else environ
        target["CUDA_VISIBLE_DEVICES"] = ""
    return force_cpu


# Validated GRVC acceptance gate: val_ece < 0.08 and abs(train_ece - val_ece) <= 0.025.
GRVC_GATE_VAL_ECE_MAX = 0.08
GRVC_GATE_ABS_TRAIN_VAL_ECE_GAP_MAX = 0.025
GRVC_GATE_POLICY_LOGITS_MAX_ABS_DIFF = 0.0


def _detect_physical_cores() -> int:
    """Best-effort physical core count across macOS/Linux/Windows (no third-party deps)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                text=True,
                timeout=2,
            ).strip()
            value = int(out)
            if value > 0:
                return value
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L586: %s", _exc)
    elif sys.platform.startswith("linux"):
        try:
            cores: set[tuple[str, str]] = set()
            phys_id: str | None = None
            core_id: str | None = None
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        if phys_id is not None and core_id is not None:
                            cores.add((phys_id, core_id))
                        phys_id = None
                        core_id = None
                        continue
                    if line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
            if phys_id is not None and core_id is not None:
                cores.add((phys_id, core_id))
            if cores:
                return len(cores)
        except Exception as _exc:
            _LOG.debug("suppressed non-fatal error at L609: %s", _exc)
    logical = int(os.cpu_count() or 1)
    return max(1, logical)


def detect_safe_rayon_threads(physical_cores: int | None = None) -> int:
    """Return min(8, physical_cores // 2), clamped to at least 1 thread."""
    cores = (
        _detect_physical_cores() if physical_cores is None else int(physical_cores)
    )
    return max(1, min(8, max(1, cores) // 2))


def resolve_auto_device(torch_module: Any | None = None) -> str:
    """Resolve auto device: mps if available, else cuda if available, else cpu.

    ``torch_module`` is injectable for deterministic unit tests without touching
    real accelerators. If torch cannot be imported, CPU is returned safely.
    """
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except Exception:
            return "cpu"
    try:
        mps_backend = getattr(getattr(torch_module, "backends", None), "mps", None)
        mps_fn = getattr(mps_backend, "is_available", None)
        if callable(mps_fn) and bool(mps_fn()):
            return "mps"
    except Exception as _exc:
        _LOG.debug("suppressed non-fatal error at L639: %s", _exc)
    try:
        cuda_fn = getattr(getattr(torch_module, "cuda", None), "is_available", None)
        if callable(cuda_fn) and bool(cuda_fn()):
            return "cuda"
    except Exception as _exc:
        _LOG.debug("suppressed non-fatal error at L645: %s", _exc)
    return "cpu"


def _review_v38c_preset(device: str, *, rayon_threads: int) -> dict[str, Any]:
    if device == "mps":
        # Overnight-validated fast MPS pool/replay configuration.
        pool_subpools, pool_slots, cuda_copy_stream = 2, 1024, False
        replay_slots, n_threads, rayon_threads = 256, 24, 24
    elif device == "cuda":
        pool_subpools, pool_slots, cuda_copy_stream = 3, 512, True
        replay_slots, n_threads = 64, 4
    elif device == "cpu":
        pool_subpools, pool_slots, cuda_copy_stream = 1, 1024, False
        replay_slots, n_threads = 64, 4
    else:
        raise ValueError(f"unsupported v38c review device: {device!r}")
    return {
        "device": device,
        "pool_subpools": int(pool_subpools),
        "pool_slots": int(pool_slots),
        "cuda_copy_stream": bool(cuda_copy_stream),
        "replay_slots": int(replay_slots),
        "n_slots": 128,
        "n_threads": int(n_threads),
        "rayon_threads": int(rayon_threads),
        "candidates_m": 6,
        "rollouts_k": 32,
        "max_inflections_per_seed": 16,
        "sell_multi_round_blinds": 2,
        "save_all_candidates": True,
        "use_ema": True,
    }


def _train_v38c_auto_preset(device: str) -> dict[str, Any]:
    return {
        "device": device,
        "deck": "b_red",
        "obs_version": OBS_VERSION_V9,
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "reward_mode": "pure_win",
        "stake_mixture": "8:0.75,7:0.15,6:0.05,1:0.05",
        "lr": 5.0e-6,
        "kl_beta0": 0.0,
        "gamma": 0.996,
        "gae_lambda": 0.96,
        "gae_lambda_combat": 0.88,
        "gae_lambda_macro": 0.975,
        "shop_ent_mult": 1.0,
        "play_score_prior_init": 10.0,
        "shop_ent_target": 0.5,
        "subset_ent_floor": 0.85,
        "subset_ent_boost": 2.0,
        "subset_ent_coef": 0.0002,
        "sub_ent_target_floor": 0.85,
        "sub_ent_target_ceil": 1.05,
        "include_pack_in_shop_ent": True,
        "fix_trailing_microbatch_weight": True,
        "lr_warmup_cycles": 10,
        "skip_lr_mult": 5.0,
        "skip_weight_decay": 0.0,
        "val_calib_coef": 0.0,
        "use_physics_skip": True,
        "physics_skip_dim": 64,
        "use_nonlinear_physics_skip": True,
        "use_context_conditioned_physics_skip": True,
        "use_aux_survival_head": True,
        "aux_survival_coef": 0.08,
        "use_p_win_head": True,
        "p_win_coef": 1.0,
        "p_win_lr_mult": 20.0,
        "p_win_trunk_grad_scale": 0.15,
        "use_mean_pool_readout_skip": True,
        "use_l2_readout_skip": True,
        "use_post_readout_queries": True,
        "num_readout_queries": 4,
        "readout_fuse_mode": "concat",
        "use_split_phase_heads": True,
        "use_dual_privileged_critic": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "critic_sigma_ratio": 0.75,
        "init_from_ema": True,
        "ema_decay": 0.9985,
        "amp_bf16": True,
        "torch_threads": 2,
        "n_envs": 256,
        "rollout_steps": 32768,
        "minibatch_size": 4096,
        "n_epochs": 4,
        "target_kl": 0.03,
        "cycles": 100,
        "ppo_total_cycles": 3056,
        "post_eval_interval": 100,
        "seed_prefix": "TOKEN_TRAIN_V38C_",
        "async_ring_buffer": True,
        "fdr_mix_ratio": 0.25,
        "fdr_min_ante": 2,
        "fdr_max_ante": 5,
        "fdr_ring_cap": 512,
        "fdr_max_replays": 4,
        "exit_loss_mode": "gise_soft_kl",
        "gise_tau": 0.15,
        "gise_hard_anchor_coef": 0.25,
        "gise_se_weight": True,
        "stop_on_win": True,
        "exit_coef": 0.12,
        "exit_coef_final": 0.03,
        "exit_warmup_cycles": 10,
        "exit_anneal_cycles": 1200,
        "exit_batch_size": 256,
        "warmstart_shrink_alpha": 1.0,
        "warmstart_perturb_std": 0.0,
        "warmstart_perturb_seed": 0,
    }


def _train_v43_pure_rl_preset(device: str) -> dict[str, Any]:
    """Pure-RL v43 standard preset (replaces ~40 repeated --extra-train-flag tokens)."""
    return {
        "device": device,
        "deck": "b_red",
        "obs_version": OBS_VERSION_V11,
        "physics_summary_version": 2,
        "policy_head_mode": "pointer_v1",
        "enable_subset_scorer": True,
        "reward_mode": "pure_win",
        "stop_on_win": True,
        "stake_mixture": "8:0.85,1:0.15",
        "lr": 3.0e-6,
        "weight_decay": 1.0e-4,
        "kl_beta0": 0.0,
        "exit_coef": 0.0,
        "exit_coef_final": 0.0,
        "gamma": 0.996,
        "gae_lambda": 0.96,
        "gae_lambda_combat": 0.88,
        "gae_lambda_macro": 0.975,
        "play_score_prior_init": 10.0,
        "shop_ent_target": 0.5,
        "shop_ent_mult": 1.0,
        "shop_ent_lr": 0.25,
        "shop_ent_mult_max": 6.0,
        "combat_ent_mult": 0.0,
        "subset_ent_floor": 0.85,
        "subset_ent_boost": 2.0,
        "subset_ent_coef": 0.0002,
        "sub_ent_target_floor": 0.85,
        "sub_ent_target_ceil": 1.05,
        "include_pack_in_shop_ent": True,
        "fix_trailing_microbatch_weight": True,
        "lr_warmup_cycles": 10,
        "skip_lr_mult": 5.0,
        "skip_weight_decay": 0.0,
        "val_calib_coef": 0.0,
        "use_physics_skip": True,
        "physics_skip_dim": 64,
        "use_nonlinear_physics_skip": True,
        "use_context_conditioned_physics_skip": True,
        "use_aux_survival_head": True,
        "aux_survival_coef": 0.08,
        "use_p_win_head": True,
        "p_win_coef": 1.0,
        "p_win_lr_mult": 20.0,
        "p_win_trunk_grad_scale": 0.15,
        "pwin_calib_mask_fdr_replay": True,
        "use_mean_pool_readout_skip": True,
        "use_l2_readout_skip": True,
        "use_post_readout_queries": True,
        "num_readout_queries": 4,
        "readout_fuse_mode": "concat",
        "use_split_phase_heads": True,
        "use_dual_privileged_critic": True,
        "v42_readout_mode": "replace",
        "use_v42_layer_fused_pma": True,
        "v42_pma_pol_queries": 4,
        "v42_pma_val_queries": 4,
        "v43_val_l3_grad_scale": 0.0,
        "use_v43_phase_routed_pma": True,
        "use_v43_combat_macro_gate": True,
        "critic_mode": "hl_gauss",
        "critic_num_bins": 51,
        "critic_sigma_ratio": 0.75,
        "init_from_ema": False,
        "ema_decay": 0.9985,
        "amp_bf16": True,
        "torch_threads": 2,
        "n_envs": 256,
        "rollout_steps": 32768,
        "minibatch_size": 4096,
        "n_epochs": 4,
        "target_kl": 0.03,
        "cycles": 100,
        "ppo_total_cycles": 3056,
        "post_eval_interval": 100,
        "seed_prefix": "TOKEN_TRAIN_V43_",
        "async_ring_buffer": True,
        "async_prefetch_mode": "lag1",
        "public_baseline_source": "collector",
        "fdr_mix_ratio": 0.25,
        "fdr_min_ante": 1,
        "fdr_max_ante": 5,
        "fdr_ring_cap": 512,
        "fdr_max_replays": 4,
    }


def _calibrate_v38c_auto_presets(device: str) -> dict[str, dict[str, Any]]:
    return {
        "collect": {
            "device": device,
            "use_ema": True,
            "torch_threads": 2,
            "seeds_start": 0,
            "num_seeds": 1800,
            "stake": 8,
            "max_steps": 2000,
            "n_slots": 128,
            "n_threads": 24 if device == "mps" else 4,
            "max_samples_per_seed": 32,
            "sample_every": 1,
            "deck": "b_red",
        },
        "train": {
            "device": device,
            "use_ema": True,
            "torch_threads": 2,
            "epochs": 20,
            "lr": 1.0e-3,
            "batch_size": 512,
            "weight_decay": 0.0,
            "seed": 0,
        },
    }


def _normalize_device(device: str | None) -> str:
    value = str(device or AUTO_DEVICE).strip().lower()
    if value not in ("auto", "mps", "cuda", "cpu"):
        raise ValueError(f"unsupported preset device: {device!r}")
    return value


def get_preset(
    script_name: str,
    preset_name: str,
    *,
    subcommand: str | None = None,
    torch_module: Any | None = None,
    physical_cores: int | None = None,
) -> dict[str, Any]:
    """Resolve a preset dict (including auto-device/thread detection)."""
    script = Path(str(script_name)).name
    if script not in _PRESET_NAMES and f"{script}.py" in _PRESET_NAMES:
        script = f"{script}.py"
    name = str(preset_name)
    names = _PRESET_NAMES.get(script)
    if names is None:
        raise ValueError(f"unknown preset script: {script!r}")
    if name not in names:
        raise ValueError(
            f"unknown preset {name!r} for {script}; available: {list(names)}"
        )
    if name == "legacy":
        return {}
    is_v44_6l = name in V44_6L_D384_PRESET_NAMES
    is_v43 = name in V43_PRESET_NAMES
    is_v39c = name in V39C_PRESET_NAMES
    if is_v44_6l:
        device_token = (
            "auto"
            if name == "v44-6l-d384"
            else name.split("v44-6l-d384-", 1)[1]
        )
    elif is_v43:
        device_token = name.split("v43-", 1)[1]
    elif is_v39c:
        device_token = name.split("v39c-", 1)[1]
    else:
        device_token = name.split("v38c-", 1)[1]
    device = (
        resolve_auto_device(torch_module)
        if device_token == "auto"
        else device_token
    )
    if script == TRAIN_SCRIPT and is_v44_6l:
        preset = _train_v43_pure_rl_preset(_normalize_device(device))
        preset.update(
            {
                "num_layers": 6,
                "d_model": 384,
                "nhead": 6,
                "dim_feedforward": 1536,
                "checkpoint_schema_version": 2,
            }
        )
        return preset
    if script == TRAIN_SCRIPT and is_v43:
        return _train_v43_pure_rl_preset(_normalize_device(device))
    if script == REVIEW_SCRIPT:
        safe_threads = detect_safe_rayon_threads(physical_cores)
        preset = _review_v38c_preset(
            _normalize_device(device), rayon_threads=safe_threads
        )
        if is_v39c:
            preset.update(
                {
                    "seeds_start": V39C_SEED_START,
                    "num_seeds": V39C_NUM_SEEDS,
                    "exit_seed_max_index": V39C_EXIT_SEED_MAX_INDEX,
                    "positive_mining": bool(V39C_POSITIVE_MINING),
                }
            )
        return preset
    if script == TRAIN_SCRIPT:
        preset = _train_v38c_auto_preset(_normalize_device(device))
        if is_v39c:
            preset.update(
                {
                    "exit_seed_max_index": V39C_EXIT_SEED_MAX_INDEX,
                    "seed_prefix": "TOKEN_TRAIN_V39C_",
                }
            )
        return preset
    if script == CALIBRATE_SCRIPT:
        nested = _calibrate_v38c_auto_presets(_normalize_device(device))
        if is_v39c:
            nested["collect"].update(
                {
                    "seeds_start": V39C_SEED_START,
                    "num_seeds": V39C_NUM_SEEDS,
                    "exit_seed_max_index": V39C_EXIT_SEED_MAX_INDEX,
                }
            )
            nested["train"].update(
                {"exit_seed_max_index": V39C_EXIT_SEED_MAX_INDEX}
            )
        if subcommand is None:
            return nested
        if subcommand not in nested:
            raise ValueError(
                f"unknown subcommand {subcommand!r} for {script} preset {name!r}"
            )
        return dict(nested[subcommand])
    raise ValueError(f"unhandled preset script: {script!r}")


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:  # noqa: SLF001 - argparse public fallback below
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            return dict(action.choices)
    return {}


def parser_dest_set(parser: argparse.ArgumentParser) -> set[str]:
    return {
        str(action.dest)
        for action in parser._actions  # noqa: SLF001
        if action.dest is not argparse.SUPPRESS
    }


def explicit_dest_set(
    parser: argparse.ArgumentParser, argv: list[str] | None
) -> set[str]:
    """Return argparse destinations explicitly supplied in ``argv``.

    Used by thin drivers that layer a preset underneath explicit CLI overrides.
    Handles ``--flag value``, ``--flag=value``, and optional boolean flags.
    """
    if argv is None:
        return set()
    actions_by_option: dict[str, argparse.Action] = {}
    for action in parser._actions:  # noqa: SLF001
        for option in action.option_strings:
            actions_by_option[str(option)] = action
    dests: set[str] = set()
    tokens = [str(t) for t in argv]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "--":
            break
        option, sep, _value = token.partition("=")
        action = actions_by_option.get(option)
        if action is None:
            i += 1
            continue
        dests.add(str(action.dest))
        if not sep and action.nargs != 0:
            # Skip the option value token (append/action may still consume one).
            i += 2
            continue
        i += 1
    return dests


def preset_to_cli_flags(
    parser: argparse.ArgumentParser,
    preset_dict: dict[str, Any],
    *,
    skip_dests: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Render a validated preset dict as explicit CLI flags for ``parser``.

    BooleanOptionalAction keys always render either ``--flag`` or ``--no-flag`` so
    an explicit False override is preserved. ``store_true``/``store_false`` keys
    render only when they differ from the action's implicit default behavior.
    """
    skip = {str(x) for x in (skip_dests or set())}
    actions_by_dest: dict[str, argparse.Action] = {}
    for action in parser._actions:  # noqa: SLF001
        if action.dest is argparse.SUPPRESS:
            continue
        actions_by_dest.setdefault(str(action.dest), action)
    flags: list[str] = []
    for key, value in preset_dict.items():
        dest = str(key)
        if dest in skip:
            continue
        action = actions_by_dest.get(dest)
        if action is None:
            raise ValueError(
                f"preset key {dest!r} does not match any parser destination"
            )
        options = [str(opt) for opt in action.option_strings if str(opt)]
        if not options:
            raise ValueError(f"preset key {dest!r} has no CLI option string")
        if isinstance(action, argparse.BooleanOptionalAction):
            positive = next((o for o in options if not o.startswith("--no-")), options[0])
            negative = next((o for o in options if o.startswith("--no-")), None)
            if negative is None:
                negative = f"--no-{positive.lstrip('-')}"
            flags.append(positive if bool(value) else negative)
            continue
        if action.nargs == 0:
            # store_true / store_false / count-like flags.
            const = getattr(action, "const", True)
            emit = bool(value) if bool(const) else not bool(value)
            if emit:
                flags.append(options[0])
            continue
        if value is None:
            continue
        if isinstance(value, Path):
            rendered = str(value)
        elif isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, float):
            rendered = repr(float(value))
        else:
            rendered = str(value)
        flags.extend([options[0], rendered])
    return flags


def validate_preset_keys(
    script_name: str,
    preset_name: str,
    preset_dict: dict[str, Any],
    parser: argparse.ArgumentParser,
    *,
    subcommand: str | None = None,
) -> None:
    """Validate that every preset key is an exact parser dest for that script."""
    if not isinstance(preset_dict, dict):
        raise ValueError(
            f"preset {script_name}/{preset_name} must be a dict, got {type(preset_dict).__name__}"
        )
    subs = _subparsers(parser)
    if subs:
        if preset_dict and all(
            isinstance(v, dict) for v in preset_dict.values()
        ) and set(preset_dict).issubset(set(subs)):
            for sub_name, sub_preset in preset_dict.items():
                validate_preset_keys(
                    script_name,
                    preset_name,
                    sub_preset,
                    subs[sub_name],
                )
            return
        if subcommand is not None:
            if subcommand not in subs:
                raise ValueError(f"unknown subcommand {subcommand!r} for {script_name}")
            valid = parser_dest_set(subs[subcommand])
        else:
            valid = set().union(*(parser_dest_set(p) for p in subs.values()))
    else:
        valid = parser_dest_set(parser)
    unknown = sorted(str(k) for k in preset_dict if str(k) not in valid)
    if unknown:
        raise ValueError(
            f"unknown preset key(s) for {script_name}/{preset_name}: {unknown}; "
            "every preset key must match an argparse dest exactly"
        )


def apply_preset_to_parser(
    parser: argparse.ArgumentParser,
    script_name: str,
    preset_name: str,
    *,
    subcommand: str | None = None,
    torch_module: Any | None = None,
    physical_cores: int | None = None,
) -> dict[str, Any]:
    """Resolve + validate a preset and install it via parser.set_defaults."""
    preset = get_preset(
        script_name,
        preset_name,
        subcommand=subcommand,
        torch_module=torch_module,
        physical_cores=physical_cores,
    )
    if not isinstance(preset, dict):
        raise ValueError("resolved preset must be a dict")
    subs = _subparsers(parser)
    if subs:
        if (
            preset
            and all(isinstance(v, dict) for v in preset.values())
            and set(preset).issubset(set(subs))
        ):
            for sub_name, sub_preset in preset.items():
                validate_preset_keys(script_name, preset_name, sub_preset, subs[sub_name])
                subs[sub_name].set_defaults(**sub_preset)
            return preset
        target_sub = subcommand
        if target_sub is None:
            raise ValueError(
                f"subcommand is required to apply preset {preset_name!r} for {script_name}"
            )
        if target_sub not in subs:
            raise ValueError(f"unknown subcommand {target_sub!r} for {script_name}")
        validate_preset_keys(
            script_name, preset_name, preset, subs[target_sub], subcommand=target_sub
        )
        subs[target_sub].set_defaults(**preset)
        return preset
    validate_preset_keys(script_name, preset_name, preset, parser, subcommand=subcommand)
    parser.set_defaults(**preset)
    return preset


def _detect_subcommand(
    argv: list[str], parser: argparse.ArgumentParser
) -> str | None:
    subs = _subparsers(parser)
    if not subs:
        return None
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == "--preset":
            skip_next = True
            continue
        if token.startswith("--preset="):
            continue
        if token in subs:
            return token
    return None


def ensure_effective_config_flag(parser: argparse.ArgumentParser) -> None:
    dests = parser_dest_set(parser)
    if "print_effective_config" not in dests:
        parser.add_argument(
            "--print-effective-config",
            action="store_true",
            default=False,
            help="Print final resolved config as sorted JSON and exit 0 without running.",
        )


def parse_args_with_preset(
    parser: argparse.ArgumentParser,
    script_name: str,
    argv: list[str] | None = None,
    *,
    torch_module: Any | None = None,
    physical_cores: int | None = None,
) -> argparse.Namespace:
    """Two-pass argparse: pre-parse --preset, set validated defaults, then parse argv."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    ensure_effective_config_flag(parser)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", default=None)
    known, _ = pre.parse_known_args(argv_list)
    preset_name = known.preset
    if preset_name:
        subcommand = _detect_subcommand(argv_list, parser)
        apply_preset_to_parser(
            parser,
            script_name,
            str(preset_name),
            subcommand=subcommand,
            torch_module=torch_module,
            physical_cores=physical_cores,
        )
    return parser.parse_args(argv_list)


def effective_config_json(args: argparse.Namespace) -> str:
    """Render the final namespace as deterministic sorted-key JSON."""
    payload = _json_safe(dict(vars(args)))
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
