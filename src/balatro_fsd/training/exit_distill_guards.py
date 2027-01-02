"""Extracted exit-distillation module: ``exit_distill_guards`` (re-exported by ``exit_distill``)."""


from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from balatro_fsd.review.postgame_review import (
    POINTER_ENTITY_ACTION_TYPES,
)
from balatro_fsd.training.obs_versions import (
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
)

_ENTITY_ACTION_SET = frozenset(int(x) for x in POINTER_ENTITY_ACTION_TYPES)
_PTR_PLAY = 3
_PTR_DISCARD = 4
_MISSED_LETHAL_DISCARD_CATEGORY = "missed_lethal_discard"




_EXPECTED_GROUP_FLAT_DIMS: tuple[int, ...] = tuple(sorted({GROUP_FLAT_DIM_V8, GROUP_FLAT_DIM_V10}))

_FLOAT_DTYPE_KINDS = frozenset("f")

_INT_DTYPE_KINDS = frozenset("iu")

_MASK_DTYPE_KINDS = frozenset("bui")

_DATASET_REQUIRED_ARRAYS: tuple[str, ...] = (
    "n_records",
    "global_obs",
    "group_obs",
    "cat_ids",
    "pad_mask",
    "action_type_mask",
    "entity_mask",
    "card_active",
    "card_min",
    "card_max",
    "card_allowed",
    "card_forced",
    "play_masks",
    "play_feats",
    "play_counts",
    "disc_masks",
    "disc_feats",
    "disc_counts",
    "best_action_type",
    "best_entity_slot",
    "best_target_mask",
)

_GISE_REQUIRED_KEYS: tuple[str, ...] = (
    "candidate_action_types",
    "candidate_entity_slots",
    "candidate_card_masks",
    "candidate_target_masks",
    "candidate_mean_pwin",
    "candidate_se_pwin",
    "candidate_prior_logp",
    "candidate_valid_mask",
    "candidate_count",
)

_GISE_OPTIONAL_FLOAT_KEYS: tuple[str, ...] = (
    "candidate_aborted_frac",
    "candidate_final_score_ratio",
    "candidate_clear_rate",
    # R2 paired-gate / EB candidate telemetry (optional, backward compatible).
    "candidate_paired_delta_pwin",
    "candidate_paired_se_pwin",
    "candidate_tilde_delta_pwin",
    "candidate_eb_lambda",
    "candidate_fold_a_delta",
    "candidate_fold_b_delta",
    "candidate_lcb_fold_b",
    "candidate_p_holm",
)

_GISE_OPTIONAL_MASK_KEYS: tuple[str, ...] = (
    "candidate_init_guard_override",
    "candidate_confirmed",
)



def is_missed_lethal_hard_anchor(category: str, best_action_type: int) -> bool:
    """H2: MLD hard anchors require PlayHand (3) accepted teacher actions only.

    This is an offline training-target data-quality filter; it never overrides
    inference actions and does not introduce any joker whitelist or forced-play rule.
    """
    if str(category) != _MISSED_LETHAL_DISCARD_CATEGORY:
        return True
    return int(best_action_type) == _PTR_PLAY


def _missed_lethal_noise_mask(
    best_action_type: torch.Tensor,
    categories: Any,
    *,
    bsz: int,
    device: torch.device,
) -> torch.Tensor | None:
    if categories is None:
        return None
    cats = [str(c) for c in list(categories)]
    if len(cats) != bsz:
        return None
    mld_flags = [c == _MISSED_LETHAL_DISCARD_CATEGORY for c in cats]
    if not any(mld_flags):
        return None
    mld_mask = torch.tensor(mld_flags, dtype=torch.bool, device=device)
    return mld_mask & (best_action_type != _PTR_PLAY)


def compute_exit_beta(
    cycle_idx: int,
    *,
    beta_0: float,
    beta_final: float = 0.04,
    warmup_cycles: int = 10,
    anneal_cycles: int = 1200,
    prev_exit_acc: float | None = None,
    prev_sub_ent: float | None = None,
) -> float:
    """Compute ExIt CE coefficient with linear warmup, cosine anneal, and safety halving.

    - Warmup: linear ramp ``0.0 -> beta_0`` for ``cycle_idx < warmup_cycles``.
    - Cosine anneal: ``beta_0 -> beta_final`` over ``anneal_cycles`` after warmup.
    - Guard: halves ``beta`` when ``prev_exit_acc > 0.95`` or ``prev_sub_ent < 0.80``.
    """
    b0 = float(beta_0)
    bf = float(beta_final)
    if b0 <= 0.0:
        return 0.0
    c = max(0, int(cycle_idx))
    wc = max(0, int(warmup_cycles))
    ac = max(1, int(anneal_cycles))
    if wc > 0 and c < wc:
        beta = b0 * (float(c) / float(wc))
    else:
        t = min(1.0, max(0.0, float(c - wc) / float(ac)))
        beta = bf + 0.5 * (b0 - bf) * (1.0 + math.cos(math.pi * t))
    if (
        prev_exit_acc is not None
        and math.isfinite(float(prev_exit_acc))
        and float(prev_exit_acc) > 0.95
    ) or (
        prev_sub_ent is not None
        and math.isfinite(float(prev_sub_ent))
        and float(prev_sub_ent) < 0.80
    ):
        beta *= 0.5
    return float(max(0.0, beta))


def compute_positive_curriculum(
    generation: int,
    cycle_idx: int,
    *,
    gen1_enabled: bool = False,
    warmup_cycles: int = 10,
    ramp_cycles: int = 30,
    rho_target: float = 0.15,
    prev_exit_acc: float | None = None,
    prev_sub_ent: float | None = None,
) -> dict[str, float | int | bool | str | None]:
    """Positive-mining weight-share curriculum: Gen1 OFF, Gen2+ warmup/ramp.

    warmup_cycles=10, ramp_cycles=30 to rho_target=0.15 with beta/entropy
    safety halving (same guards as compute_exit_beta: exit_acc>0.95 or
    sub_ent<0.80).
    """
    gen = max(1, int(generation))
    cycle = max(0, int(cycle_idx))
    target = max(0.0, float(rho_target))
    if gen <= 1 and not bool(gen1_enabled):
        return {
            "generation": gen,
            "cycle_idx": cycle,
            "enabled": False,
            "rho": 0.0,
            "rho_target": target,
            "ramp_frac": 0.0,
            "guard": None,
            "reason": "gen1_positive_mining_off",
        }
    warm = max(0, int(warmup_cycles))
    ramp = max(1, int(ramp_cycles))
    if cycle < warm:
        rho = 0.0
        ramp_frac = 0.0
    else:
        ramp_frac = min(1.0, float(cycle - warm) / float(ramp))
        rho = target * ramp_frac
    guard: str | None = None
    if (
        prev_exit_acc is not None
        and math.isfinite(float(prev_exit_acc))
        and float(prev_exit_acc) > 0.95
    ) or (
        prev_sub_ent is not None
        and math.isfinite(float(prev_sub_ent))
        and float(prev_sub_ent) < 0.80
    ):
        rho *= 0.5
        guard = "halved_exit_acc_or_sub_ent"
    return {
        "generation": gen,
        "cycle_idx": cycle,
        "enabled": True,
        "rho": float(max(0.0, rho)),
        "rho_target": target,
        "ramp_frac": float(ramp_frac),
        "guard": guard,
        "reason": "curriculum_active" if rho > 0.0 else "warmup",
    }


def apply_positive_weight_share(
    weights: Any,
    positive_mask: Any,
    *,
    rho_target: float = 0.15,
    cap: float = 0.25,
) -> tuple[Any, dict[str, float]]:
    """Scale positive weights down to target/cap share (never upscale negatives)."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1).copy()
    pos = np.asarray(positive_mask, dtype=bool).reshape(-1)
    if w.shape != pos.shape:
        raise ValueError("weights/positive_mask shape mismatch")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and >= 0")
    total = float(w.sum())
    pos_sum = float(w[pos].sum()) if bool(pos.any()) else 0.0
    before = pos_sum / total if total > 0 else 0.0
    target = min(float(cap), max(0.0, float(rho_target)))
    scale = 1.0
    if total > 0 and pos_sum > 0 and before > target:
        neg_sum = max(0.0, total - pos_sum)
        if neg_sum > 0 and target < 1.0:
            scale = (target * neg_sum) / ((1.0 - target) * pos_sum)
        else:
            scale = 0.0
        scale = min(1.0, max(0.0, float(scale)))
        w[pos] = w[pos] * scale
    total_after = float(w.sum())
    pos_after = float(w[pos].sum()) if bool(pos.any()) else 0.0
    after = pos_after / total_after if total_after > 0 else 0.0
    return w, {
        "share_before": float(before),
        "share_after": float(after),
        "scale": float(scale),
        "rho_target": float(rho_target),
        "cap": float(cap),
    }


def _resolve_npz_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return p
    if p.suffix.lower() == ".jsonl":
        return p.with_suffix(".npz")
    return Path(str(p) + ".npz")


def _decode_action_type_mask_batch(mask_u32: np.ndarray, num_types: int = 17) -> np.ndarray:
    m = np.asarray(mask_u32, dtype=np.uint32).reshape(-1, 1)
    bits = np.arange(num_types, dtype=np.uint32).reshape(1, -1)
    return ((m >> bits) & np.uint32(1)) != 0


def _decode_entity_mask_batch(
    mask_u64: np.ndarray, seq_len: int = POINTER_ENTITY_SEQ_LEN
) -> np.ndarray:
    m = np.asarray(mask_u64, dtype=np.uint64)
    if m.ndim == 2:
        bits = np.arange(seq_len, dtype=np.uint64).reshape(1, 1, -1)
        return ((m[:, :, None] >> bits) & np.uint64(1)) != 0
    return m.astype(bool, copy=False)


def _match_subset_slot(masks: np.ndarray, counts: np.ndarray, target_mask: int) -> int:
    cnt = int(counts)
    tgt = int(target_mask) & 0xFFFF
    for idx in range(min(cnt, int(masks.shape[0]))):
        if (int(masks[idx]) & 0xFFFF) == tgt:
            return idx
    return -1


def _parse_dataset_weights(weights: Any) -> list[float] | None:
    if weights is None:
        return None
    if isinstance(weights, str):
        raw = [part.strip() for part in weights.split(",") if part.strip()]
        try:
            out = [float(x) for x in raw]
        except ValueError as exc:
            raise ValueError(f"invalid --exit-dataset-weights: {weights!r}") from exc
    elif isinstance(weights, (list, tuple)):
        out = [float(x) for x in weights]
    else:
        raise ValueError(f"invalid exit dataset weights: {weights!r}")
    if not out:
        raise ValueError("exit dataset weights must be non-empty")
    if any((not math.isfinite(x)) or x < 0.0 for x in out):
        raise ValueError("exit dataset weights must be finite and >= 0")
    if sum(out) <= 0.0:
        raise ValueError("exit dataset weights must have a positive sum")
    return out


def _load_exit_npz_data(npz_path: Path) -> dict[str, Any]:
    try:
        with npz_path.open("rb") as fh:
            with np.load(fh, allow_pickle=False) as payload:
                return {k: payload[k] for k in payload.files}
    except Exception as exc:
        raise ValueError(
            f"failed to load ExIt dataset NPZ {npz_path}: {type(exc).__name__}: {exc}"
        ) from exc


def _validate_exit_array(
    data: dict[str, Any],
    key: str,
    *,
    npz_path: Path,
    n: int,
    ndims: int,
    tails: tuple[tuple[int, ...], ...] | None,
    dtype_kinds: frozenset[str],
    finite: bool = False,
    active_mask: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(data[key])
    if arr.ndim != ndims:
        raise ValueError(
            f"ExIt dataset NPZ {npz_path}: array {key!r} has invalid ndim "
            f"{arr.ndim} (expected {ndims}, shape={arr.shape}, dtype={arr.dtype})"
        )
    if arr.shape[0] != n:
        raise ValueError(
            f"ExIt dataset NPZ {npz_path}: array {key!r} row count mismatch: "
            f"shape={arr.shape}, expected n_records={n}"
        )
    if tails is not None and tuple(arr.shape[1:]) not in tails:
        expected = ", ".join(str((n,) + tail) for tail in tails)
        raise ValueError(
            f"ExIt dataset NPZ {npz_path}: array {key!r} trailing shape mismatch: "
            f"got {arr.shape}, expected one of {expected}"
        )
    if arr.dtype.kind not in dtype_kinds:
        raise ValueError(
            f"ExIt dataset NPZ {npz_path}: array {key!r} has invalid dtype "
            f"{arr.dtype} (expected dtype kind in {sorted(dtype_kinds)})"
        )
    if finite:
        bad = ~np.isfinite(arr)
        if active_mask is not None:
            bad = bad & active_mask
        count = int(np.count_nonzero(bad))
        if count:
            bad_rows = np.unique(np.nonzero(bad)[0])[:8].tolist()
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: non-finite values (NaN/Inf) in "
                f"array {key!r} at row(s) {bad_rows} (count={count})"
            )
    return arr

