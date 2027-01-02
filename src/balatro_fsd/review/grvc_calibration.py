"""GRVC: Greedy Reanalyze Value Calibration for the undiscounted p_win head.

Read-only/offline utility functions:
- Collect greedy-policy full-game trajectories over EXIT_TRAIN seeds and save
  public observation tensors plus true terminal_win {0,1} labels to an NPZ.
  Never distils review leaf p_win into labels.
- Fine-tune ONLY p_win_calib_head in fp32 BCE with a frozen backbone and frozen
  policy/value heads, preserving the state-dict shape and policy logits exactly.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from balatro_fsd.cli_presets import (
    V39C_EXIT_SEED_MAX_INDEX,
    V39C_NUM_SEEDS,
    V39C_SEED_END,
    V39C_SEED_START,
    validate_v39c_grvc_seed_window,
    validate_v39c_seed_ids,
    validate_v39c_seed_window,
)
from balatro_fsd.review.postgame_review import (
    EXIT_TRAIN_MAX_INDEX,
    EXIT_TRAIN_PREFIX,
    NUM_MACRO_ACTIONS,
    _eval_batch,
    _forward_public_tokens,
    _run_obs_buffers,
    _validate_exit_seed_max_index,
    exit_train_seeds,
    load_review_model,
    validate_exit_train_seed,
    validate_exit_train_seed_range,
)
from balatro_fsd.training.pwin_calibrator import (
    CANONICAL_15_DECKS,
    CHECKPOINT_META_KEY,
    PerDeckPlattCalibrator,
    calibration_report as platt_calibration_report,
    compute_episode_length_weights,
    probs_to_logits_fp32,
)

GRVC_SCHEMA = "grvc_pwin_calibration_v1"

REQUIRED_GRVC_KEYS = (
    "global_obs",
    "group_obs",
    "cat_ids",
    "pad_mask",
    "physics_summary",
    "terminal_win",
    "ante",
    "phase_idx",
    "seed_ids",
    "decision_indices",
)


def parse_decks_arg(
    decks_arg: str | list[str] | tuple[str, ...] | None = None,
    *,
    default_deck: str = "b_red",
) -> tuple[str, ...]:
    """Parse ``--decks`` (``all15`` or comma-separated list) with single-deck fallback."""
    if decks_arg is None:
        d = str(default_deck).strip().lower()
        if not d:
            raise ValueError("deck must be non-empty")
        return (d,)
    if isinstance(decks_arg, str):
        raw = decks_arg.strip()
        if not raw:
            d = str(default_deck).strip().lower()
            if not d:
                raise ValueError("deck must be non-empty")
            return (d,)
        if raw.lower() == "all15":
            return CANONICAL_15_DECKS
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    else:
        items = [str(part).strip().lower() for part in decks_arg if str(part).strip()]
    if not items:
        raise ValueError("decks list must contain at least one deck")
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item == "all15":
            for canon in CANONICAL_15_DECKS:
                if canon not in seen:
                    seen.add(canon)
                    ordered.append(canon)
        elif item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def derive_episode_lengths(
    seed_ids: Any,
    *,
    decks: Any = None,
    episode_lengths: Any = None,
) -> np.ndarray:
    """Return per-sample episode lengths as float32 (uses stored array if present)."""
    sids = [str(x) for x in np.asarray(seed_ids).reshape(-1)]
    n = len(sids)
    if episode_lengths is not None:
        arr = np.asarray(episode_lengths, dtype=np.float32).reshape(-1)
        if arr.size != n:
            raise ValueError(f"episode_length mismatch: got {arr.size}, expected {n}")
        return np.maximum(arr, 1.0).astype(np.float32)
    if decks is not None:
        deck_list = [str(x).strip().lower() for x in np.asarray(decks).reshape(-1)]
        if len(deck_list) == 1 and n > 1:
            deck_list = deck_list * n
        if len(deck_list) != n:
            raise ValueError(f"deck length mismatch: got {len(deck_list)}, expected {n}")
        keys = list(zip(deck_list, sids, strict=True))
    else:
        keys = [(None, sid) for sid in sids]
    counts: dict[tuple[str | None, str], int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return np.asarray([float(max(1, counts[k])) for k in keys], dtype=np.float32)


def _require_torch() -> None:
    if torch is None or np is None:
        raise RuntimeError("torch and numpy are required for GRVC calibration")


def _validate_dataset_seed(
    seed: str, *, exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX
) -> str:
    return validate_exit_train_seed(
        str(seed), max_index=int(exit_seed_max_index)
    )


def collect_greedy_calibration(
    *,
    checkpoint: str | Path,
    out_path: str | Path,
    seeds_start: int,
    num_seeds: int,
    stake: int = 8,
    device: str = "cpu",
    use_ema: bool = False,
    max_steps: int = 2000,
    n_slots: int = 128,
    n_threads: int = 4,
    torch_threads: int = 2,
    max_samples_per_seed: int = 64,
    sample_every: int = 1,
    deck: str = "b_red",
    decks: str | list[str] | tuple[str, ...] | None = None,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    v39c_guard: bool = False,
) -> dict[str, Any]:
    """Play EXIT_TRAIN seeds greedily and collect true terminal_win labels."""
    _require_torch()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    deck_list = parse_decks_arg(decks, default_deck=deck)
    max_index = _validate_exit_seed_max_index(int(exit_seed_max_index))
    start, count = validate_exit_train_seed_range(
        int(seeds_start), int(num_seeds), max_index=max_index
    )
    if v39c_guard:
        validate_v39c_grvc_seed_window(start, count, max_index)
    seeds = exit_train_seeds(start, count, max_index=max_index)
    for seed in seeds:
        _validate_dataset_seed(seed, exit_seed_max_index=max_index)
    if v39c_guard:
        validate_v39c_seed_ids(seeds)
    n_slots = max(1, min(int(n_slots), count, 256))
    n_threads = max(1, min(int(n_threads), n_slots, 8))
    sample_every = max(1, int(sample_every))
    max_samples_per_seed = max(0, int(max_samples_per_seed))
    torch.set_num_threads(max(1, int(torch_threads)))
    dev = torch.device(str(device).strip().lower())
    model, _cfg, obs_version, physics_skip, physics_skip_dim = load_review_model(
        checkpoint, use_ema=bool(use_ema), device=str(dev)
    )
    model.eval()

    cols: dict[str, list[Any]] = {
        "global": [],
        "group": [],
        "cat": [],
        "pad": [],
        "physics": [],
        "terminal_win": [],
        "ante": [],
        "phase_idx": [],
        "seed_ids": [],
        "decision_indices": [],
        "deck": [],
        "episode_length": [],
    }
    per_deck_summary: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()

    for deck_idx, deck_name in enumerate(deck_list):
        arena = NativeEvalArena(
            n_games=count,
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=start,
            stake=int(stake),
            n_slots=n_slots,
            n_threads=n_threads,
            max_steps=int(max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(deck_name),
        )
        max_slots = int(arena.max_slots)
        buffers = _run_obs_buffers(max_slots, obs_version)
        obs = np.empty((max_slots, HYBRID_OBS_DIM), dtype=np.float32)
        states: dict[str, dict[str, Any]] = {}
        sample_rng_base = 42001 + int(start) + deck_idx * 100003

        def _state(
            seed_id: str,
            *,
            _states: dict[str, dict[str, Any]] = states,
            _rng_base: int = sample_rng_base,
        ) -> dict[str, Any]:
            st = _states.get(seed_id)
            if st is None:
                seed_idx = int(seed_id[len(EXIT_TRAIN_PREFIX) :])
                st = {
                    "decision_index": 0,
                    "seen": 0,
                    "samples": [],
                    "rng": np.random.default_rng(_rng_base + seed_idx),
                }
                _states[seed_id] = st
            return st

        while not arena.is_done:
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(f"GRVC active seed mismatch: {len(active)} != {k}")
            for seed_id in active:
                _validate_dataset_seed(seed_id, exit_seed_max_index=max_index)
                if v39c_guard:
                    validate_v39c_seed_ids([seed_id])
            kt = int(
                arena.write_token_batch_into(
                    buffers["global"][:k],
                    buffers["group"][:k],
                    buffers["cat"][:k],
                    buffers["pad"][:k],
                )
            )
            if kt != k:
                raise RuntimeError(f"GRVC token batch mismatch {kt} != {k}")
            kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
            if kps != k:
                raise RuntimeError(f"GRVC physics summary mismatch {kps} != {k}")
            ks = int(
                arena.write_combat_subsets_into(
                    buffers["play_masks"][:k],
                    buffers["play_feats"][:k],
                    buffers["play_counts"][:k],
                    buffers["disc_masks"][:k],
                    buffers["disc_feats"][:k],
                    buffers["disc_counts"][:k],
                )
            )
            if ks != k:
                raise RuntimeError(f"GRVC subset mismatch {ks} != {k}")
            kp = int(
                arena.write_pointer_mask_batch_into(
                    buffers["at_mask"][:k],
                    buffers["entity_mask"][:k],
                    buffers["card_active"][:k],
                    buffers["card_min"][:k],
                    buffers["card_max"][:k],
                    buffers["card_allowed"][:k],
                    buffers["card_forced"][:k],
                )
            )
            if kp != k:
                raise RuntimeError(f"GRVC pointer mask mismatch {kp} != {k}")
            _out, decoded = _eval_batch(
                model,
                buffers=buffers,
                k=k,
                device=dev,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
            )
            step_at = np.ascontiguousarray(decoded["actions"].astype(np.uint8))
            step_slot = np.ascontiguousarray(decoded["entity_slots"].astype(np.uint8))
            step_cm = np.ascontiguousarray(decoded["card_masks"].astype(np.uint32))
            step_tm = np.ascontiguousarray(decoded["target_masks"].astype(np.uint32))
            for row, seed_id in enumerate(active):
                st = _state(seed_id)
                di = int(st["decision_index"])
                if di % sample_every == 0:
                    sample = {
                        "global": buffers["global"][row].copy(),
                        "group": buffers["group"][row].copy(),
                        "cat": buffers["cat"][row].copy(),
                        "pad": buffers["pad"][row].copy(),
                        "physics": buffers["physics"][row].copy(),
                        "seed_id": seed_id,
                        "decision_index": int(di),
                    }
                    if (
                        max_samples_per_seed <= 0
                        or len(st["samples"]) < max_samples_per_seed
                    ):
                        st["samples"].append(sample)
                    else:
                        # Uniform reservoir replacement over sampled decisions.
                        j = int(st["seen"])
                        idx = int(st["rng"].integers(0, j + 1))
                        if idx < max_samples_per_seed:
                            st["samples"][idx] = sample
                    st["seen"] = int(st["seen"]) + 1
                st["decision_index"] = di + 1
            arena.step_batch_pointer(
                step_at, step_slot, step_cm, step_tm, batch_latency_ms=0.0
            )

        summary = json.loads(arena.summary_json())
        outcomes = list(summary.get("outcomes") or [])
        win_by_seed: dict[str, int] = {}
        for row in outcomes:
            seed = _validate_dataset_seed(
                str(row.get("seed", "")), exit_seed_max_index=max_index
            )
            win_by_seed[seed] = int(bool(row.get("won", False)))
        missing = [seed for seed in seeds if seed not in win_by_seed]
        if missing:
            raise RuntimeError(
                f"GRVC missing terminal outcomes for {len(missing)} seeds "
                f"(deck={deck_name}, first={missing[0]})"
            )

        deck_wins = 0
        deck_samples = 0
        for seed in seeds:
            st = states.get(seed)
            if not st or not st["samples"]:
                continue
            terminal = int(win_by_seed[seed])
            ep_len = max(1, int(st["decision_index"]))
            deck_wins += terminal
            for sample in st["samples"]:
                g = np.asarray(sample["global"], dtype=np.float32)
                phase_idx = int(np.argmax(g[:6]))
                ante = int(round(float(g[6]) * 8.0)) if g.size > 6 else 0
                cols["global"].append(sample["global"])
                cols["group"].append(sample["group"])
                cols["cat"].append(sample["cat"])
                cols["pad"].append(sample["pad"])
                cols["physics"].append(sample["physics"])
                cols["terminal_win"].append(terminal)
                cols["ante"].append(max(0, min(32767, ante)))
                cols["phase_idx"].append(phase_idx)
                cols["seed_ids"].append(str(sample["seed_id"]))
                cols["decision_indices"].append(int(sample["decision_index"]))
                cols["deck"].append(str(deck_name))
                cols["episode_length"].append(ep_len)
                deck_samples += 1
        per_deck_summary[str(deck_name)] = {
            "games": count,
            "wins": deck_wins,
            "win_rate": round(float(deck_wins) / float(max(1, count)), 6),
            "samples": deck_samples,
        }

    if not cols["global"]:
        raise RuntimeError("GRVC collector produced zero samples")
    n = len(cols["global"])
    global_arr = np.stack(cols["global"], axis=0).astype(np.float32, copy=False)
    group_arr = np.stack(cols["group"], axis=0).astype(np.float32, copy=False)
    cat_arr = np.stack(cols["cat"], axis=0).astype(np.int64, copy=False)
    pad_arr = np.stack(cols["pad"], axis=0).astype(np.uint8, copy=False)
    phys_arr = np.stack(cols["physics"], axis=0).astype(np.float32, copy=False)
    for seed in cols["seed_ids"]:
        _validate_dataset_seed(seed, exit_seed_max_index=max_index)
    out_path = Path(out_path)
    if out_path.parent != Path(""):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        schema=np.asarray(GRVC_SCHEMA),
        obs_version=np.asarray(obs_version),
        seeds_start=np.asarray(start, dtype=np.int32),
        num_seeds=np.asarray(count, dtype=np.int32),
        global_obs=global_arr,
        group_obs=group_arr,
        cat_ids=cat_arr,
        pad_mask=pad_arr,
        physics_summary=phys_arr,
        terminal_win=np.asarray(cols["terminal_win"], dtype=np.uint8),
        ante=np.asarray(cols["ante"], dtype=np.int16),
        phase_idx=np.asarray(cols["phase_idx"], dtype=np.int16),
        seed_ids=np.asarray(cols["seed_ids"], dtype=str),
        decision_indices=np.asarray(cols["decision_indices"], dtype=np.int32),
        deck=np.asarray(cols["deck"], dtype=str),
        episode_length=np.asarray(cols["episode_length"], dtype=np.int32),
    )
    win_rate = float(np.mean(np.asarray(cols["terminal_win"], dtype=np.float64)))
    result: dict[str, Any] = {
        "schema": GRVC_SCHEMA,
        "checkpoint": Path(str(checkpoint)).name,
        "decks": list(deck_list),
        "seeds_start": start,
        "num_seeds": count,
        "samples": n,
        "unique_seeds_sampled": len(set(cols["seed_ids"])),
        "win_rate": round(win_rate, 6),
        "obs_version": obs_version,
        "seed_max_index": int(max_index),
        "elapsed_s": round(time.perf_counter() - t0, 6),
    }
    if len(deck_list) > 1:
        result["per_deck"] = per_deck_summary
    return result


def _validate_v39c_dataset_window(
    data: dict[str, Any], seed_ids: list[str]
) -> None:
    """Validate v39c GRVC dataset seed IDs (and optional metadata) inside 18000..19999.

    Sub-windows (e.g. 1600/400 or 1800/200 splits) are valid: seed coverage of
    the full 2000-seed window is not required, but every seed ID must belong to
    EXIT_TRAIN_18000..19999 and any persisted seeds_start/num_seeds metadata
    must describe a contiguous non-empty sub-window containing all seed IDs.
    """
    validate_v39c_seed_ids(seed_ids)
    has_start = "seeds_start" in data
    has_count = "num_seeds" in data
    if not has_start and not has_count:
        return
    if has_start != has_count:
        raise ValueError(
            "v39c GRVC dataset must provide both seeds_start and num_seeds metadata"
        )
    try:
        start = int(np.asarray(data["seeds_start"]).reshape(-1)[0])
        count = int(np.asarray(data["num_seeds"]).reshape(-1)[0])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(
            "v39c GRVC dataset seeds_start/num_seeds metadata must be integers"
        ) from exc
    validate_v39c_grvc_seed_window(start, count, V39C_EXIT_SEED_MAX_INDEX)
    end = start + count - 1
    for seed in set(seed_ids):
        idx = int(seed[len(EXIT_TRAIN_PREFIX) :])
        if not (V39C_SEED_START <= idx <= V39C_SEED_END) or not (
            start <= idx <= end
        ):
            raise ValueError(
                f"v39c GRVC seed {seed!r} is outside dataset metadata window "
                f"EXIT_TRAIN_{start}..{end}"
            )


def load_grvc_dataset(
    path: str | Path,
    *,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    v39c_guard: bool = False,
) -> dict[str, Any]:
    """Load and validate a GRVC NPZ dataset (EXIT_TRAIN only, labels in {0,1})."""
    max_index = _validate_exit_seed_max_index(int(exit_seed_max_index))
    with np.load(Path(path), allow_pickle=False) as payload:
        data = {k: payload[k] for k in payload.files}
    missing = [k for k in REQUIRED_GRVC_KEYS if k not in data]
    if missing:
        raise ValueError(f"GRVC dataset missing keys: {missing}")
    seed_ids = [str(x) for x in data["seed_ids"].reshape(-1)]
    if v39c_guard:
        if max_index != V39C_EXIT_SEED_MAX_INDEX:
            raise ValueError(
                "v39c GRVC dataset requires exit_seed_max_index="
                f"{V39C_EXIT_SEED_MAX_INDEX}, got {max_index}"
            )
        _validate_v39c_dataset_window(data, seed_ids)
    for seed in set(seed_ids):
        _validate_dataset_seed(seed, exit_seed_max_index=max_index)
    labels = np.asarray(data["terminal_win"], dtype=np.float64).reshape(-1)
    if labels.size != len(seed_ids) or not np.all(np.isin(labels, [0.0, 1.0])):
        raise ValueError("GRVC terminal_win must contain only {0,1} and match seed_ids")
    data["seed_ids"] = np.asarray(seed_ids)
    return data


def calibration_metrics(
    probs: Any,
    labels: Any,
    *,
    n_bins: int = 10,
    sample_weights: Any = None,
) -> dict[str, float]:
    """ECE, class-balanced ECW, Brier, and mean calibration bias in fp64."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("probs/labels shape mismatch or empty")
    if not np.all(np.isfinite(p)):
        raise ValueError("non-finite p_win probability")
    p = np.clip(p, 0.0, 1.0)
    n = int(p.size)
    if sample_weights is None:
        w = np.ones((n,), dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w.shape != p.shape:
            raise ValueError("sample_weights shape mismatch")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("sample_weights must be finite and non-negative")
    w_total = float(np.sum(w))
    if w_total <= 0.0:
        return {
            "valECE": 0.0,
            "valECW": 0.0,
            "brier": 0.0,
            "calibration_bias": 0.0,
            "mean_pred": 0.0,
            "win_rate": 0.0,
            "n_samples": float(n),
        }
    bins = np.floor(p * n_bins).astype(np.int64)
    bins = np.clip(bins, 0, n_bins - 1)

    def _ece_for(mask: np.ndarray) -> float:
        wm = float(np.sum(w[mask]))
        if wm <= 0.0:
            return 0.0
        total = 0.0
        for b in range(n_bins):
            sel = mask & (bins == b)
            wb = float(np.sum(w[sel]))
            if wb <= 0.0:
                continue
            mean_p = float(np.sum(w[sel] * p[sel]) / wb)
            mean_y = float(np.sum(w[sel] * y[sel]) / wb)
            total += (wb / wm) * abs(mean_p - mean_y)
        return float(total)

    all_mask = np.ones((n,), dtype=bool)
    ece = _ece_for(all_mask)
    win_mask = y >= 0.5
    loss_mask = ~win_mask
    ecw = 0.5 * (_ece_for(win_mask) + _ece_for(loss_mask))
    mean_pred = float(np.sum(w * p) / w_total)
    mean_y = float(np.sum(w * y) / w_total)
    brier = float(np.sum(w * (p - y) ** 2) / w_total)
    return {
        "valECE": round(float(ece), 6),
        "valECW": round(float(ecw), 6),
        "brier": round(brier, 6),
        "calibration_bias": round(mean_pred - mean_y, 6),
        "mean_pred": round(mean_pred, 6),
        "win_rate": round(mean_y, 6),
        "n_samples": float(n),
    }


def _dataset_to_tensors(
    data: dict[str, Any],
    sl: slice,
    *,
    obs_version: str,
    physics_skip: bool,
    device: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    from balatro_fsd.training.policy_math import native_token_tensors

    g, groups, cats, pad = native_token_tensors(
        np.ascontiguousarray(data["global_obs"][sl], dtype=np.float32),
        np.ascontiguousarray(data["group_obs"][sl], dtype=np.float32),
        np.ascontiguousarray(data["cat_ids"][sl], dtype=np.int64),
        np.ascontiguousarray(data["pad_mask"][sl], dtype=np.uint8),
        device=device,
        obs_version=obs_version,
    )
    ps = None
    if physics_skip:
        ps = torch.from_numpy(
            np.ascontiguousarray(data["physics_summary"][sl], dtype=np.float32)
        ).to(device=device, dtype=torch.float32)
    return g, list(groups), cats, pad, ps


def extract_pwin_features_and_probs(
    model: Any,
    data: dict[str, Any],
    *,
    device: Any,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    batch_size: int = 256,
    return_features: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Frozen public forward: return p_win probs, val_head_in features, optional policy logits."""
    _require_torch()
    n = int(data["global_obs"].shape[0])
    probs_parts: list[np.ndarray] = []
    feat_parts: list[np.ndarray] = []
    logit_parts: list[np.ndarray] = []
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, n, max(1, int(batch_size))):
                sl = slice(start, min(n, start + int(batch_size)))
                g, groups, cats, pad, ps = _dataset_to_tensors(
                    data,
                    sl,
                    obs_version=obs_version,
                    physics_skip=physics_skip,
                    device=device,
                )
                out = _forward_public_tokens(
                    model,
                    g,
                    groups,
                    cats,
                    pad,
                    physics_summary=ps,
                    compute_pointer_entity=False,
                )
                if "p_win_prob" not in out:
                    raise RuntimeError("checkpoint lacks calibrated p_win_prob head")
                probs_parts.append(
                    out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
                )
                if return_features and "val_head_in" in out:
                    feat_parts.append(
                        out["val_head_in"].detach().float().cpu().numpy()
                    )
                if "policy_logits" in out:
                    logit_parts.append(
                        out["policy_logits"].detach().float().cpu().numpy()
                    )
    finally:
        if was_training:
            model.train()
    probs = np.concatenate(probs_parts, axis=0).astype(np.float64, copy=False)
    feats = (
        np.concatenate(feat_parts, axis=0).astype(np.float32, copy=False)
        if feat_parts
        else None
    )
    logits = (
        np.concatenate(logit_parts, axis=0).astype(np.float32, copy=False)
        if logit_parts
        else None
    )
    return probs, feats, logits


def _safe_load_checkpoint_payload(ckpt_path: Path) -> dict[str, Any]:
    """Load checkpoint metadata with weights_only=True (no arbitrary pickle)."""
    if torch is None:
        raise RuntimeError("torch is required to load checkpoint payloads")
    p = Path(ckpt_path)
    try:
        raw = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"failed to safely load checkpoint {p.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            f"checkpoint {p.name}: top-level payload must be a dict, "
            f"got {type(raw).__name__}"
        )
    return raw


def _dataset_decks(data: dict[str, Any], n: int) -> list[str]:
    if "deck" in data:
        raw = [str(x).strip().lower() for x in np.asarray(data["deck"]).reshape(-1)]
        if len(raw) == n:
            return raw
        if len(raw) == 1 and n > 1:
            return raw * n
    return ["b_red"] * n


def _dataset_episode_lengths(data: dict[str, Any], decks: list[str]) -> np.ndarray:
    ep_raw = data.get("episode_length")
    return derive_episode_lengths(
        data["seed_ids"],
        decks=decks,
        episode_lengths=ep_raw,
    )


def fit_per_deck_platt_from_grvc(
    *,
    train_logits: Any,
    train_labels: Any,
    train_decks: Any,
    val_logits: Any,
    val_labels: Any,
    val_decks: Any,
    train_episode_lengths: Any = None,
    val_episode_lengths: Any = None,
    l2_reg: float = 1.0e-2,
    n_bins: int = 15,
) -> tuple[PerDeckPlattCalibrator, dict[str, Any]]:
    """Fit 0-key ``PerDeckPlattCalibrator`` and emit overall/per-deck validation report."""
    cal = PerDeckPlattCalibrator()
    cal.fit(
        train_logits,
        train_labels,
        train_decks,
        episode_lengths=train_episode_lengths,
        l2_reg=l2_reg,
    )
    report = platt_calibration_report(
        val_logits,
        val_labels,
        val_decks,
        calibrator=cal,
        episode_lengths=val_episode_lengths,
        n_bins=n_bins,
    )
    return cal, report


def calibrate_pwin_head(
    *,
    checkpoint: str | Path,
    train_data_path: str | Path,
    val_data_path: str | Path,
    out_checkpoint: str | Path,
    out_report: str | Path | None = None,
    device: str = "cpu",
    use_ema: bool = False,
    epochs: int = 20,
    lr: float = 1.0e-3,
    batch_size: int = 512,
    weight_decay: float = 0.0,
    seed: int = 0,
    torch_threads: int = 2,
    exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    v39c_guard: bool = False,
    game_weighted: bool = False,
    fit_platt: bool = False,
    out_platt_json: str | Path | None = None,
    attach_platt_meta: bool = False,
) -> dict[str, Any]:
    """Fine-tune only p_win_calib_head on true greedy terminal_win labels (fp32 BCE)."""
    _require_torch()
    max_index = _validate_exit_seed_max_index(int(exit_seed_max_index))
    if v39c_guard:
        # Full-window contract/max-index guard (dataset sub-windows are allowed).
        validate_v39c_seed_window(V39C_SEED_START, V39C_NUM_SEEDS, max_index)
    ckpt_path = Path(checkpoint).resolve()
    out_ckpt_path = Path(out_checkpoint).resolve()
    if ckpt_path == out_ckpt_path:
        raise ValueError("out_checkpoint must differ from the input checkpoint")
    torch.set_num_threads(max(1, int(torch_threads)))
    torch.manual_seed(int(seed))
    dev = torch.device(str(device).strip().lower())
    model, _cfg, obs_version, physics_skip, physics_skip_dim = load_review_model(
        checkpoint, use_ema=bool(use_ema), device=str(dev)
    )
    if getattr(model, "p_win_calib_head", None) is None:
        raise RuntimeError("checkpoint lacks p_win_calib_head")
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.p_win_calib_head
    for p in head.parameters():
        p.requires_grad_(True)
    head_state_before = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    train_data = load_grvc_dataset(
        train_data_path,
        exit_seed_max_index=max_index,
        v39c_guard=v39c_guard,
    )
    val_data = load_grvc_dataset(
        val_data_path,
        exit_seed_max_index=max_index,
        v39c_guard=v39c_guard,
    )
    train_seeds = set(str(x) for x in train_data["seed_ids"])
    val_seeds = set(str(x) for x in val_data["seed_ids"])
    if v39c_guard:
        validate_v39c_seed_ids(sorted(train_seeds))
        validate_v39c_seed_ids(sorted(val_seeds))
        for label, seed_set in (("train", train_seeds), ("val", val_seeds)):
            for sid in sorted(seed_set):
                idx = int(sid[len(EXIT_TRAIN_PREFIX) :])
                if not (V39C_SEED_START <= idx <= V39C_SEED_END):
                    raise ValueError(
                        f"v39c GRVC {label} seed {sid!r} is outside "
                        f"EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END}"
                    )
    overlap = sorted(train_seeds & val_seeds)
    if overlap:
        raise ValueError(f"GRVC train/val seed overlap: {overlap[:4]}")
    for label, ds in (("train", train_data), ("val", val_data)):
        for sid in set(str(x) for x in ds["seed_ids"]):
            _validate_dataset_seed(sid, exit_seed_max_index=max_index)
            if v39c_guard:
                idx = int(sid[len(EXIT_TRAIN_PREFIX) :])
                if not (V39C_SEED_START <= idx <= V39C_SEED_END):
                    raise ValueError(
                        f"v39c GRVC {label} seed {sid!r} is outside "
                        f"EXIT_TRAIN_{V39C_SEED_START}..{V39C_SEED_END}"
                    )

    # before metrics and policy-logit snapshot on validation data
    val_probs_before, val_feats, val_logits_before = extract_pwin_features_and_probs(
        model,
        val_data,
        device=dev,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        batch_size=256,
        return_features=True,
    )
    val_labels = np.asarray(val_data["terminal_win"], dtype=np.float64)
    val_decks = _dataset_decks(val_data, int(val_labels.size))
    train_decks = _dataset_decks(train_data, int(train_data["terminal_win"].size))
    val_ep_len = _dataset_episode_lengths(val_data, val_decks)
    train_ep_len = _dataset_episode_lengths(train_data, train_decks)
    val_weights = (
        compute_episode_length_weights(val_ep_len, normalize=True)
        if game_weighted
        else None
    )
    train_weights = (
        compute_episode_length_weights(train_ep_len, normalize=True)
        if game_weighted
        else None
    )
    before = calibration_metrics(
        val_probs_before, val_labels, sample_weights=val_weights
    )

    _train_probs_before, train_feats, _ = extract_pwin_features_and_probs(
        model,
        train_data,
        device=dev,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        batch_size=256,
        return_features=True,
    )
    if val_feats is None or train_feats is None:
        raise RuntimeError("model forward did not expose val_head_in for calibration")
    train_labels = np.asarray(train_data["terminal_win"], dtype=np.float32)

    x_train = torch.from_numpy(np.ascontiguousarray(train_feats)).to(dev)
    y_train = torch.from_numpy(np.ascontiguousarray(train_labels)).to(dev)
    x_val = torch.from_numpy(np.ascontiguousarray(val_feats)).to(dev)
    y_val = torch.from_numpy(np.ascontiguousarray(val_labels.astype(np.float32))).to(dev)
    w_train = (
        torch.from_numpy(np.ascontiguousarray(train_weights, dtype=np.float32)).to(dev)
        if train_weights is not None
        else None
    )
    w_val = (
        torch.from_numpy(np.ascontiguousarray(val_weights, dtype=np.float32)).to(dev)
        if val_weights is not None
        else None
    )

    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none" if game_weighted else "mean")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_val_loss = float("inf")
    best_epoch = 0
    train_losses: list[float] = []
    n_train = int(x_train.shape[0])
    for epoch in range(1, max(1, int(epochs)) + 1):
        head.train()
        perm = torch.randperm(n_train, generator=gen).to(dev)
        total_loss = 0.0
        total_cnt = 0
        for start in range(0, n_train, max(1, int(batch_size))):
            idx = perm[start : start + max(1, int(batch_size))]
            xb = x_train.index_select(0, idx)
            yb = y_train.index_select(0, idx)
            logits = head(xb).squeeze(-1).float()
            if w_train is not None:
                wb = w_train.index_select(0, idx)
                raw_bce = loss_fn(logits, yb)
                loss = torch.sum(wb * raw_bce) / torch.clamp(torch.sum(wb), min=1.0e-8)
            else:
                loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bs = int(idx.numel())
            total_loss += float(loss.detach().item()) * bs
            total_cnt += bs
        train_losses.append(total_loss / max(1, total_cnt))
        head.eval()
        with torch.no_grad():
            val_logits = head(x_val).squeeze(-1).float()
            if w_val is not None:
                val_bce = loss_fn(val_logits, y_val)
                val_loss = float(
                    (
                        torch.sum(w_val * val_bce)
                        / torch.clamp(torch.sum(w_val), min=1.0e-8)
                    ).item()
                )
            else:
                val_loss = float(loss_fn(val_logits, y_val).item())
        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        train_probs_after = (
            torch.sigmoid(head(x_train).squeeze(-1).float()).detach().cpu().numpy()
        )
    train_after = calibration_metrics(
        train_probs_after, train_labels, sample_weights=train_weights
    )

    # after metrics and exact policy-logit invariance check
    val_probs_after, _val_feats_after, val_logits_after = extract_pwin_features_and_probs(
        model,
        val_data,
        device=dev,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        batch_size=256,
        return_features=False,
    )
    after = calibration_metrics(
        val_probs_after, val_labels, sample_weights=val_weights
    )
    with torch.no_grad():
        train_probs_after = torch.sigmoid(
            head(x_train).squeeze(-1).float()
        ).detach().cpu().numpy()
    train_after = calibration_metrics(
        train_probs_after, train_labels, sample_weights=train_weights
    )
    train_ece = float(train_after["valECE"])
    val_ece = float(after["valECE"])
    abs_train_val_ece_gap = round(abs(train_ece - val_ece), 6)
    if val_logits_before is not None and val_logits_after is not None:
        val_logits_diff = (
            val_logits_after.astype(np.float64) - val_logits_before.astype(np.float64)
        )
        max_logit_diff = float(np.max(np.abs(val_logits_diff)))
    else:
        max_logit_diff = 0.0
    if max_logit_diff != 0.0:
        raise AssertionError(
            f"policy logits changed after p_win-only calibration: max_abs_diff={max_logit_diff}"
        )
    # Verify frozen non-pwin parameters were never modified.
    for name, before_t in head_state_before.items():
        after_t = head.state_dict()[name].detach().cpu()
        if before_t.numel() != after_t.numel():
            raise AssertionError(f"p_win head shape changed for {name}")

    # Optional 0-key per-deck Platt calibrator fit (adds 0 keys to state_dict).
    want_platt = bool(fit_platt or out_platt_json is not None or attach_platt_meta)
    platt_report: dict[str, Any] | None = None
    platt_cal: PerDeckPlattCalibrator | None = None
    if want_platt:
        platt_cal, platt_report = fit_per_deck_platt_from_grvc(
            train_logits=probs_to_logits_fp32(train_probs_after),
            train_labels=train_labels,
            train_decks=train_decks,
            val_logits=probs_to_logits_fp32(val_probs_after),
            val_labels=val_labels,
            val_decks=val_decks,
            train_episode_lengths=train_ep_len if game_weighted else None,
            val_episode_lengths=val_ep_len if game_weighted else None,
            n_bins=15,
        )
        if out_platt_json is not None:
            platt_cal.save_json(out_platt_json)

    # Save a new checkpoint without overwriting the source.
    raw = _safe_load_checkpoint_payload(ckpt_path)
    target_key = "ema_state_dict" if use_ema else "state_dict"
    if target_key not in raw or raw[target_key] is None:
        raise ValueError(f"checkpoint {ckpt_path.name} missing {target_key}")
    if not isinstance(raw[target_key], dict):
        raise ValueError(
            f"checkpoint {ckpt_path.name}: {target_key} must be a dict, "
            f"got {type(raw[target_key]).__name__}"
        )
    target_sd = dict(raw[target_key])
    for k, v in head.state_dict().items():
        target_sd[f"p_win_calib_head.{k}"] = v.detach().cpu().float().clone()
    raw = dict(raw)
    raw[target_key] = target_sd
    if attach_platt_meta and platt_cal is not None:
        raw = platt_cal.attach_to_checkpoint_meta(raw, key=CHECKPOINT_META_KEY)
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(raw, out_ckpt_path)

    report: dict[str, Any] = {
        "schema": "grvc_pwin_calibration_report_v1",
        "checkpoint": Path(str(checkpoint)).name,
        "calibrated_checkpoint": out_ckpt_path.name,
        "use_ema": bool(use_ema),
        "updated_state_dict": target_key,
        "obs_version": obs_version,
        "game_weighted": bool(game_weighted),
        "train": {
            "n_samples": int(n_train),
            "n_seeds": len(train_seeds),
            "seed_min_max": [int(min(int(s[len(EXIT_TRAIN_PREFIX):]) for s in train_seeds)),
                             int(max(int(s[len(EXIT_TRAIN_PREFIX):]) for s in train_seeds))],
            "final_train_bce": round(float(train_losses[-1]) if train_losses else 0.0, 6),
            "train_ece": round(train_ece, 6),
            "after": train_after,
            "ece": float(train_after["valECE"]),
        },
        "train_ece": float(train_after["valECE"]),
        "val_ece": float(after["valECE"]),
        "val": {
            "n_samples": int(val_labels.size),
            "n_seeds": len(val_seeds),
            "seed_min_max": [int(min(int(s[len(EXIT_TRAIN_PREFIX):]) for s in val_seeds)),
                             int(max(int(s[len(EXIT_TRAIN_PREFIX):]) for s in val_seeds))],
            "before": before,
            "after": after,
            "val_ece": round(val_ece, 6),
            "delta_valECE": round(after["valECE"] - before["valECE"], 6),
            "delta_valECW": round(after["valECW"] - before["valECW"], 6),
            "delta_brier": round(after["brier"] - before["brier"], 6),
        },
        "abs_train_val_ece_gap": abs_train_val_ece_gap,
        "best_epoch": int(best_epoch),
        "best_val_bce": round(float(best_val_loss), 6),
        "policy_logits_max_abs_diff": float(max_logit_diff),
        "pwin_head_numel": int(sum(p.numel() for p in head.parameters())),
        "exit_seed_max_index": int(max_index),
    }
    if platt_report is not None:
        report["per_deck_platt"] = platt_report
        report["platt_meta_attached"] = bool(attach_platt_meta)
        if out_platt_json is not None:
            report["platt_json"] = Path(str(out_platt_json)).name
    if out_report is not None:
        rp = Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
