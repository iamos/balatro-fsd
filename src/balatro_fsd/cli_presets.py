"""Single source of truth for CLI presets, auto-device resolution, and 2-pass argparse.

Priority contract:
    legacy argparse defaults < --preset values < explicit CLI flags.
Preset keys are validated against the real parser destinations at runtime and in
unit tests so a preset typo can never be silently ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REVIEW_SCRIPT = "review_lost_games.py"
TRAIN_SCRIPT = "train_token_ppo.py"
CALIBRATE_SCRIPT = "calibrate_pwin_grvc.py"

REVIEW_PRESET_NAMES: tuple[str, ...] = (
    "legacy",
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
)
TRAIN_PRESET_NAMES: tuple[str, ...] = (
    "legacy",
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
)
CALIBRATE_PRESET_NAMES: tuple[str, ...] = (
    "v38c-auto",
    "v38c-mps",
    "v38c-cuda",
    "v38c-cpu",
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
    **FIGHTING_SPIRIT_DEFAULTS,
}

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
        except Exception:
            pass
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
        except Exception:
            pass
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
    except Exception:
        pass
    try:
        cuda_fn = getattr(getattr(torch_module, "cuda", None), "is_available", None)
        if callable(cuda_fn) and bool(cuda_fn()):
            return "cuda"
    except Exception:
        pass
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
        "obs_version": "v9_all_deck",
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
    if script == REVIEW_SCRIPT:
        if name == "legacy":
            return {}
        safe_threads = detect_safe_rayon_threads(physical_cores)
        device = (
            resolve_auto_device(torch_module)
            if name == "v38c-auto"
            else name.split("v38c-", 1)[1]
        )
        return _review_v38c_preset(_normalize_device(device), rayon_threads=safe_threads)
    if script == TRAIN_SCRIPT:
        if name == "legacy":
            return {}
        device = (
            resolve_auto_device(torch_module)
            if name == "v38c-auto"
            else name.split("v38c-", 1)[1]
        )
        return _train_v38c_auto_preset(_normalize_device(device))
    if script == CALIBRATE_SCRIPT:
        device = (
            resolve_auto_device(torch_module)
            if name == "v38c-auto"
            else name.split("v38c-", 1)[1]
        )
        nested = _calibrate_v38c_auto_presets(_normalize_device(device))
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


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def effective_config_json(args: argparse.Namespace) -> str:
    """Render the final namespace as deterministic sorted-key JSON."""
    payload = _json_safe(dict(vars(args)))
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
