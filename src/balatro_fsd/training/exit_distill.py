"""v38a Public-State-Only ExIt Auxiliary CE Distillation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.review.postgame_review import (
    EXIT_TRAIN_MAX_INDEX,
    EXIT_TRAIN_PREFIX,
    FORBIDDEN_SEED_MARKERS,
    POINTER_ENTITY_ACTION_TYPES,
    validate_exit_train_seed,
)
from balatro_fsd.training.obs_versions import (
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    GLOBAL_TOKEN_DIM_V10,
    GLOBAL_TOKEN_DIM_V11,
    GROUP_DIMS_V8,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
    GROUP_MAX_SLOTS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
)
from balatro_fsd.training.policy_math import (
    masked_distribution,
    pointer_entity_log_prob_and_entropy,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    SUBSET_FEAT_DIM,
    SUBSET_MAX,
)

_ENTITY_ACTION_SET = frozenset(int(x) for x in POINTER_ENTITY_ACTION_TYPES)
_PTR_PLAY = 3
_PTR_DISCARD = 4
_MISSED_LETHAL_DISCARD_CATEGORY = "missed_lethal_discard"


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
        (prev_exit_acc is not None and math.isfinite(float(prev_exit_acc)) and float(prev_exit_acc) > 0.95)
        or (prev_sub_ent is not None and math.isfinite(float(prev_sub_ent)) and float(prev_sub_ent) < 0.80)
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
        (prev_exit_acc is not None and math.isfinite(float(prev_exit_acc)) and float(prev_exit_acc) > 0.95)
        or (prev_sub_ent is not None and math.isfinite(float(prev_sub_ent)) and float(prev_sub_ent) < 0.80)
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


def _decode_entity_mask_batch(mask_u64: np.ndarray, seq_len: int = POINTER_ENTITY_SEQ_LEN) -> np.ndarray:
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


_EXPECTED_GROUP_FLAT_DIMS: tuple[int, ...] = tuple(
    sorted({GROUP_FLAT_DIM_V8, GROUP_FLAT_DIM_V10})
)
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


def _load_exit_npz_data(npz_path: Path) -> dict[str, Any]:
    try:
        with npz_path.open("rb") as fh:
            with np.load(fh, allow_pickle=False) as payload:
                return {k: payload[k] for k in payload.files}
    except Exception as exc:
        raise ValueError(
            f"failed to load ExIt dataset NPZ {npz_path}: "
            f"{type(exc).__name__}: {exc}"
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


class ExitDistillationDataset:
    """In-memory public-state-only ExIt counterfactual dataset loaded from NPZ.

    Supports a single path (legacy exact behavior), comma-separated paths, or a
    sequence of paths. Multi-generation datasets can be weighted with
    ``weights`` and/or restricted to the most recent ``recent_k`` sources.
    Opt-in ``balanced_sampling`` balances phase/category groups.
    """

    def __init__(
        self,
        path: str | Path | list[str | Path] | tuple[str | Path, ...],
        *,
        weights: str | list[float] | tuple[float, ...] | None = None,
        recent_k: int | None = None,
        balanced_sampling: bool = False,
        exit_seed_max_index: int = EXIT_TRAIN_MAX_INDEX,
    ) -> None:
        if isinstance(path, (list, tuple)):
            raw_paths = [str(p).strip() for p in path if str(p).strip()]
        else:
            text = str(path)
            raw_paths = [p.strip() for p in text.split(",") if p.strip()] if "," in text else [text]
        if not raw_paths:
            raise ValueError("at least one ExIt dataset path is required")
        weights_list = _parse_dataset_weights(weights)
        rk: int | None = None
        if recent_k is not None:
            try:
                rk = int(recent_k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"recent_k must be an integer, got {recent_k!r}") from exc
            if rk <= 0:
                raise ValueError(f"recent_k must be >= 1, got {rk}")
        if weights_list is not None:
            n_full = len(raw_paths)
            n_kept = (
                min(rk, n_full)
                if (rk is not None and rk < n_full)
                else n_full
            )
            if len(weights_list) not in (n_full, n_kept):
                raise ValueError(
                    "exit dataset weights length must match the number of dataset paths "
                    f"({len(weights_list)} not in {{{n_kept}, {n_full}}})"
                )
        if rk is not None and rk < len(raw_paths):
            raw_paths = raw_paths[-rk:]
            if weights_list is not None and len(weights_list) > len(raw_paths):
                weights_list = weights_list[-len(raw_paths) :]
        self.source_paths = list(raw_paths)
        self.balanced_sampling = bool(balanced_sampling)
        self.exit_seed_max_index = int(exit_seed_max_index)
        self.recent_k = None if recent_k is None else int(recent_k)
        self._source_weights = (
            list(weights_list)
            if weights_list is not None
            else [1.0 / float(len(raw_paths))] * len(raw_paths)
        )
        if len(raw_paths) == 1:
            self._init_single(raw_paths[0], exit_seed_max_index=self.exit_seed_max_index)
            self.source_sizes = [int(self.size)]
        else:
            self._init_multi(
                raw_paths,
                self._source_weights,
                exit_seed_max_index=self.exit_seed_max_index,
            )
        self._finish_sampling_weights(
            weights_list=weights_list if len(raw_paths) > 1 else None
        )

    def _init_single(self, path: str | Path, *, exit_seed_max_index: int) -> None:
        npz_path = _resolve_npz_path(path)
        if not npz_path.exists():
            raise FileNotFoundError(f"ExIt dataset NPZ not found: {npz_path}")
        self.npz_path = npz_path
        self.npz_paths = [npz_path]
        data = _load_exit_npz_data(npz_path)
        missing = [k for k in _DATASET_REQUIRED_ARRAYS if k not in data]
        if missing:
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: missing required array(s): "
                f"{', '.join(missing)}"
            )
        n_raw = np.asarray(data["n_records"])
        if (
            n_raw.ndim > 1
            or n_raw.size != 1
            or n_raw.dtype.kind not in _INT_DTYPE_KINDS
        ):
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: n_records must be a scalar integer, "
                f"got shape={n_raw.shape} dtype={n_raw.dtype}"
            )
        n = int(n_raw.reshape(-1)[0])
        if n <= 0:
            raise ValueError(f"ExIt dataset has {n} records: {npz_path}")
        self.size = n

        # Enforce strict EXIT_TRAIN_ isolation on every loaded record.
        if "seed_ids" not in data:
            raise ValueError(
                f"ExIt dataset NPZ is missing required seed_ids array: {npz_path}"
            )
        seed_ids_raw = np.asarray(data["seed_ids"])
        if seed_ids_raw.ndim != 1 or seed_ids_raw.dtype.kind not in ("U", "S"):
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: array 'seed_ids' must be a 1-D string "
                f"array, got shape={seed_ids_raw.shape} dtype={seed_ids_raw.dtype}"
            )
        seed_ids_arr = seed_ids_raw.reshape(-1)
        if int(seed_ids_arr.shape[0]) != int(n):
            raise ValueError(
                f"ExIt dataset seed_ids length mismatch: got {seed_ids_arr.shape[0]}, "
                f"expected n_records={n} ({npz_path})"
            )
        for sid_raw in seed_ids_arr:
            sid = str(sid_raw)
            validate_exit_train_seed(sid, max_index=int(exit_seed_max_index))
            if any(marker in sid for marker in FORBIDDEN_SEED_MARKERS):
                raise ValueError(
                    f"Forbidden benchmark/holdout seed in ExIt dataset: {sid!r}"
                )
            if not sid.startswith(EXIT_TRAIN_PREFIX):
                raise ValueError(
                    f"ExIt dataset seed must start with {EXIT_TRAIN_PREFIX!r}: {sid!r}"
                )

        # Fail-fast schema/shape/dtype/finiteness validation at the NPZ boundary.
        _validate_exit_array(
            data,
            "global_obs",
            npz_path=npz_path,
            n=n,
            ndims=2,
            tails=(
                (GLOBAL_TOKEN_DIM,),
                (GLOBAL_TOKEN_DIM_V8,),
                (GLOBAL_TOKEN_DIM_V9,),
                (GLOBAL_TOKEN_DIM_V10,),
                (GLOBAL_TOKEN_DIM_V11,),
            ),
            dtype_kinds=_FLOAT_DTYPE_KINDS,
            finite=True,
        )
        _validate_exit_array(
            data,
            "group_obs",
            npz_path=npz_path,
            n=n,
            ndims=2,
            tails=tuple((dim,) for dim in _EXPECTED_GROUP_FLAT_DIMS),
            dtype_kinds=_FLOAT_DTYPE_KINDS,
            finite=True,
        )
        cat_arr = np.asarray(data["cat_ids"])
        if cat_arr.dtype.kind not in _INT_DTYPE_KINDS:
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: array 'cat_ids' has invalid dtype "
                f"{cat_arr.dtype} (expected integer dtype)"
            )
        if cat_arr.ndim == 2:
            expected_flat = (TOKEN_SEQ_LEN - 1) * NUM_CAT_FIELDS
            if cat_arr.shape != (n, expected_flat):
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: array 'cat_ids' shape mismatch: "
                    f"got {cat_arr.shape}, expected ({n}, {expected_flat})"
                )
        elif cat_arr.ndim == 3:
            if cat_arr.shape != (n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS):
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: array 'cat_ids' trailing shape "
                    f"mismatch: got {cat_arr.shape}, expected "
                    f"({n}, {TOKEN_SEQ_LEN - 1}, {NUM_CAT_FIELDS})"
                )
        else:
            raise ValueError(
                f"ExIt dataset NPZ {npz_path}: array 'cat_ids' has invalid ndim "
                f"{cat_arr.ndim} (expected 2 or 3, shape={cat_arr.shape})"
            )
        _validate_exit_array(
            data,
            "pad_mask",
            npz_path=npz_path,
            n=n,
            ndims=2,
            tails=((TOKEN_SEQ_LEN,),),
            dtype_kinds=_MASK_DTYPE_KINDS,
        )
        if "physics_summary" in data:
            _validate_exit_array(
                data,
                "physics_summary",
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=((PHYSICS_SUMMARY_DIM,),),
                dtype_kinds=_FLOAT_DTYPE_KINDS,
                finite=True,
            )
        _validate_exit_array(
            data,
            "action_type_mask",
            npz_path=npz_path,
            n=n,
            ndims=1,
            tails=None,
            dtype_kinds=_INT_DTYPE_KINDS,
        )
        _validate_exit_array(
            data,
            "entity_mask",
            npz_path=npz_path,
            n=n,
            ndims=2,
            tails=((POINTER_NUM_ACTION_TYPES,),),
            dtype_kinds=_INT_DTYPE_KINDS,
        )
        for key in (
            "card_active",
            "card_min",
            "card_max",
            "card_allowed",
            "card_forced",
        ):
            _validate_exit_array(
                data,
                key,
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=((POINTER_NUM_CARD_ENTITIES,),),
                dtype_kinds=_INT_DTYPE_KINDS,
            )
        for mask_key in ("play_masks", "disc_masks"):
            _validate_exit_array(
                data,
                mask_key,
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=((SUBSET_MAX,),),
                dtype_kinds=_INT_DTYPE_KINDS,
            )
        for feats_key in ("play_feats", "disc_feats"):
            _validate_exit_array(
                data,
                feats_key,
                npz_path=npz_path,
                n=n,
                ndims=3,
                tails=((SUBSET_MAX, SUBSET_FEAT_DIM),),
                dtype_kinds=_FLOAT_DTYPE_KINDS,
                finite=True,
            )
        for count_key in ("play_counts", "disc_counts"):
            _validate_exit_array(
                data,
                count_key,
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
        for best_key in (
            "best_action_type",
            "best_entity_slot",
            "best_target_mask",
        ):
            _validate_exit_array(
                data,
                best_key,
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
        if "best_card_mask" in data:
            _validate_exit_array(
                data,
                "best_card_mask",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
        for text_key in ("phases", "categories"):
            if text_key not in data:
                continue
            arr = np.asarray(data[text_key])
            if arr.ndim != 1 or arr.shape[0] != n:
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: array {text_key!r} shape/row "
                    f"mismatch: got {arr.shape}, expected ({n},)"
                )
            if arr.dtype.kind not in ("U", "S"):
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: array {text_key!r} has invalid "
                    f"dtype {arr.dtype} (expected string dtype)"
                )

        self.global_obs = np.ascontiguousarray(data["global_obs"], dtype=np.float32)
        self.group_obs = np.ascontiguousarray(data["group_obs"], dtype=np.float32)
        cat_raw = np.ascontiguousarray(data["cat_ids"], dtype=np.int64)
        if cat_raw.ndim == 2:
            cat_raw = cat_raw.reshape(n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS)
        self.cat_ids = np.ascontiguousarray(cat_raw, dtype=np.int64)
        self.pad_mask = np.ascontiguousarray(data["pad_mask"], dtype=bool)
        self.physics_summary = (
            np.ascontiguousarray(data["physics_summary"], dtype=np.float32)
            if "physics_summary" in data
            else None
        )
        self.action_type_mask = _decode_action_type_mask_batch(data["action_type_mask"])
        self.entity_mask = _decode_entity_mask_batch(data["entity_mask"])
        self.card_active = np.ascontiguousarray(data["card_active"], dtype=np.int64)
        self.card_min = np.ascontiguousarray(data["card_min"], dtype=np.int64)
        self.card_max = np.ascontiguousarray(data["card_max"], dtype=np.int64)
        self.card_allowed = np.ascontiguousarray(data["card_allowed"], dtype=np.int64)
        self.card_forced = np.ascontiguousarray(data["card_forced"], dtype=np.int64)
        self.play_masks = np.ascontiguousarray(data["play_masks"], dtype=np.int64)
        self.play_feats = np.ascontiguousarray(data["play_feats"], dtype=np.float32)
        self.play_counts = np.ascontiguousarray(data["play_counts"], dtype=np.int64)
        self.disc_masks = np.ascontiguousarray(data["disc_masks"], dtype=np.int64)
        self.disc_feats = np.ascontiguousarray(data["disc_feats"], dtype=np.float32)
        self.disc_counts = np.ascontiguousarray(data["disc_counts"], dtype=np.int64)

        self.best_action_type = np.ascontiguousarray(data["best_action_type"], dtype=np.int64)
        self.best_entity_slot = np.ascontiguousarray(data["best_entity_slot"], dtype=np.int64)
        self.best_target_mask = np.ascontiguousarray(data["best_target_mask"], dtype=np.int64)
        self.best_card_mask = (
            np.ascontiguousarray(data["best_card_mask"], dtype=np.int64)
            if "best_card_mask" in data
            else np.zeros(n, dtype=np.int64)
        )

        best_play_slot = np.full(n, -1, dtype=np.int64)
        best_disc_slot = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            at = int(self.best_action_type[i])
            if at == _PTR_PLAY:
                best_play_slot[i] = _match_subset_slot(
                    self.play_masks[i], self.play_counts[i], int(self.best_card_mask[i])
                )
            elif at == _PTR_DISCARD:
                best_disc_slot[i] = _match_subset_slot(
                    self.disc_masks[i], self.disc_counts[i], int(self.best_card_mask[i])
                )
        self.best_play_slot = best_play_slot
        self.best_disc_slot = best_disc_slot
        self.seed_ids = [str(c) for c in seed_ids_arr]
        self.phases = [str(c) for c in data["phases"]] if "phases" in data else []
        self.categories = (
            [str(c) for c in data["categories"]] if "categories" in data else []
        )

        # R2 row-level optional arrays (absent in legacy NPZ).
        self.row_weight = None
        self.eb_lambda = None
        self.eb_tau2 = None
        self.eb_fold = None
        self.eb_tilde_delta = None
        self.positive_row = None
        self.gate_best_p_holm = None
        self.gate_best_p_bh = None
        self.w_kind = None
        self.w_gate = None
        self.w_eb = None
        self.w_seed = None
        self.w_source = None
        self.w_positive_cap = None
        for row_float_key in (
            "row_weight",
            "eb_lambda",
            "eb_tau2",
            "gate_best_p_holm",
            "gate_best_p_bh",
            "w_kind",
            "w_gate",
            "w_eb",
            "w_seed",
            "w_source",
            "w_positive_cap",
        ):
            if row_float_key in data:
                arr = _validate_exit_array(
                    data,
                    row_float_key,
                    npz_path=npz_path,
                    n=n,
                    ndims=1,
                    tails=None,
                    dtype_kinds=_FLOAT_DTYPE_KINDS,
                    finite=True,
                )
                if row_float_key == "row_weight":
                    if bool(np.any(np.asarray(arr, dtype=np.float64) < 0.0)):
                        raise ValueError(
                            f"ExIt dataset NPZ {npz_path}: row_weight must be >= 0"
                        )
                setattr(self, row_float_key, np.ascontiguousarray(arr, dtype=np.float32))
        if "eb_fold" in data:
            arr = _validate_exit_array(
                data,
                "eb_fold",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
            self.eb_fold = np.ascontiguousarray(arr, dtype=np.int64)
        if "eb_tilde_delta" in data:
            arr = _validate_exit_array(
                data,
                "eb_tilde_delta",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_FLOAT_DTYPE_KINDS,
                finite=True,
            )
            self.eb_tilde_delta = np.ascontiguousarray(arr, dtype=np.float64)
        if "positive_row" in data:
            arr = _validate_exit_array(
                data,
                "positive_row",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_MASK_DTYPE_KINDS,
            )
            self.positive_row = np.ascontiguousarray(arr, dtype=bool).reshape(-1)
        self.orig_candidate_index = None
        if "orig_candidate_index" in data:
            arr = _validate_exit_array(
                data,
                "orig_candidate_index",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
            self.orig_candidate_index = np.ascontiguousarray(arr, dtype=np.int64)
        for row_text_key in ("positive_kind", "pivot_stratum"):
            if row_text_key in data:
                arr = np.asarray(data[row_text_key])
                if arr.ndim != 1 or arr.shape[0] != n:
                    raise ValueError(
                        f"ExIt dataset NPZ {npz_path}: array {row_text_key!r} "
                        f"shape mismatch: got {arr.shape}, expected ({n},)"
                    )
                setattr(self, row_text_key, [str(x) for x in arr.tolist()])
            else:
                setattr(self, row_text_key, None)

        # Optional GISE candidate arrays (absent in legacy hard-only v38a/v38b NPZ).
        candidate_present = sorted(
            str(k) for k in data if str(k).startswith("candidate_")
        )
        if candidate_present:
            missing_cand = [k for k in _GISE_REQUIRED_KEYS if k not in data]
            if missing_cand:
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: partial GISE candidate schema; "
                    f"missing keys: {missing_cand}; present keys: {candidate_present}"
                )
        self.has_gise_candidates = bool(candidate_present)
        self.candidate_m = 0
        if self.has_gise_candidates:
            cand_at_raw = _validate_exit_array(
                data,
                "candidate_action_types",
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
            cand_m = int(cand_at_raw.shape[1])
            cand_tail = ((cand_m,),)
            for int_key in (
                "candidate_entity_slots",
                "candidate_card_masks",
                "candidate_target_masks",
            ):
                _validate_exit_array(
                    data,
                    int_key,
                    npz_path=npz_path,
                    n=n,
                    ndims=2,
                    tails=cand_tail,
                    dtype_kinds=_INT_DTYPE_KINDS,
                )
            cand_count_raw = _validate_exit_array(
                data,
                "candidate_count",
                npz_path=npz_path,
                n=n,
                ndims=1,
                tails=None,
                dtype_kinds=_INT_DTYPE_KINDS,
            )
            if bool(np.any(cand_count_raw < 0)) or bool(np.any(cand_count_raw > cand_m)):
                raise ValueError(
                    f"ExIt dataset NPZ {npz_path}: candidate_count values must be "
                    f"within 0..{cand_m}"
                )
            _validate_exit_array(
                data,
                "candidate_valid_mask",
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=cand_tail,
                dtype_kinds=_MASK_DTYPE_KINDS,
            )
            for float_key in ("candidate_mean_pwin", "candidate_se_pwin"):
                _validate_exit_array(
                    data,
                    float_key,
                    npz_path=npz_path,
                    n=n,
                    ndims=2,
                    tails=cand_tail,
                    dtype_kinds=_FLOAT_DTYPE_KINDS,
                    finite=True,
                )
            # Inactive padding slots for prior_logp are legitimately NaN; only
            # active candidate slots (slot < candidate_count) must be finite.
            slot_idx = np.arange(cand_m, dtype=np.int64)[None, :]
            active_mask = slot_idx < np.asarray(cand_count_raw, dtype=np.int64).reshape(-1, 1)
            _validate_exit_array(
                data,
                "candidate_prior_logp",
                npz_path=npz_path,
                n=n,
                ndims=2,
                tails=cand_tail,
                dtype_kinds=_FLOAT_DTYPE_KINDS,
                finite=True,
                active_mask=active_mask,
            )
            for opt_key in _GISE_OPTIONAL_FLOAT_KEYS:
                if opt_key in data:
                    _validate_exit_array(
                        data,
                        opt_key,
                        npz_path=npz_path,
                        n=n,
                        ndims=2,
                        tails=cand_tail,
                        dtype_kinds=_FLOAT_DTYPE_KINDS,
                        finite=True,
                    )
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                if opt_mask_key in data:
                    _validate_exit_array(
                        data,
                        opt_mask_key,
                        npz_path=npz_path,
                        n=n,
                        ndims=2,
                        tails=cand_tail,
                        dtype_kinds=_MASK_DTYPE_KINDS,
                    )
            for acc_key in ("is_accepted", "accepted"):
                if acc_key in data:
                    _validate_exit_array(
                        data,
                        acc_key,
                        npz_path=npz_path,
                        n=n,
                        ndims=1,
                        tails=None,
                        dtype_kinds=_MASK_DTYPE_KINDS,
                    )
            if "best_z_score" in data:
                _validate_exit_array(
                    data,
                    "best_z_score",
                    npz_path=npz_path,
                    n=n,
                    ndims=1,
                    tails=None,
                    dtype_kinds=_FLOAT_DTYPE_KINDS,
                    finite=True,
                )
            cand_at = np.ascontiguousarray(data["candidate_action_types"], dtype=np.int64)
            cand_es = np.ascontiguousarray(data["candidate_entity_slots"], dtype=np.int64)
            cand_cm = np.ascontiguousarray(data["candidate_card_masks"], dtype=np.int64)
            cand_tm = np.ascontiguousarray(data["candidate_target_masks"], dtype=np.int64)
            cand_mean = np.ascontiguousarray(data["candidate_mean_pwin"], dtype=np.float32)
            cand_se = np.ascontiguousarray(data["candidate_se_pwin"], dtype=np.float32)
            cand_prior = np.ascontiguousarray(data["candidate_prior_logp"], dtype=np.float32)
            cand_valid = np.ascontiguousarray(data["candidate_valid_mask"], dtype=np.bool_)
            cand_count = np.ascontiguousarray(data["candidate_count"], dtype=np.int64).reshape(-1)
            if cand_at.ndim != 2 or cand_at.shape[0] != n:
                raise ValueError("GISE candidate arrays must have shape [N, M]")
            self.candidate_m = int(cand_at.shape[1])
            expected_shapes = (
                cand_es.shape == cand_at.shape,
                cand_cm.shape == cand_at.shape,
                cand_tm.shape == cand_at.shape,
                cand_mean.shape == cand_at.shape,
                cand_se.shape == cand_at.shape,
                cand_prior.shape == cand_at.shape,
                cand_valid.shape == cand_at.shape,
                cand_count.shape == (n,),
            )
            if not all(expected_shapes):
                raise ValueError("GISE candidate array shape mismatch")
            play_slot = np.full((n, self.candidate_m), -1, dtype=np.int64)
            disc_slot = np.full((n, self.candidate_m), -1, dtype=np.int64)
            for i in range(n):
                for j in range(min(int(cand_count[i]), self.candidate_m)):
                    at = int(cand_at[i, j])
                    if at == _PTR_PLAY:
                        play_slot[i, j] = _match_subset_slot(
                            self.play_masks[i],
                            self.play_counts[i],
                            int(cand_cm[i, j]),
                        )
                    elif at == _PTR_DISCARD:
                        disc_slot[i, j] = _match_subset_slot(
                            self.disc_masks[i],
                            self.disc_counts[i],
                            int(cand_cm[i, j]),
                        )
            self.candidate_action_types = cand_at
            self.candidate_entity_slots = cand_es
            self.candidate_card_masks = cand_cm
            self.candidate_target_masks = cand_tm
            self.candidate_mean_pwin = cand_mean
            self.candidate_se_pwin = cand_se
            self.candidate_prior_logp = cand_prior
            self.candidate_valid_mask = cand_valid
            self.candidate_count = cand_count
            self.candidate_play_slot = play_slot
            self.candidate_disc_slot = disc_slot
            self.is_accepted = np.ascontiguousarray(
                data["is_accepted"] if "is_accepted" in data else data.get("accepted", np.zeros(n)),
                dtype=np.bool_,
            ).reshape(-1)
            self.best_z_score = np.ascontiguousarray(
                data.get("best_z_score", np.zeros(n)), dtype=np.float32
            ).reshape(-1)
            for opt_key in (
                "candidate_final_score_ratio",
                "candidate_clear_rate",
                "candidate_paired_delta_pwin",
                "candidate_paired_se_pwin",
                "candidate_tilde_delta_pwin",
                "candidate_eb_lambda",
                "candidate_fold_a_delta",
                "candidate_fold_b_delta",
                "candidate_lcb_fold_b",
                "candidate_p_holm",
            ):
                if opt_key in data:
                    opt_arr = np.ascontiguousarray(data[opt_key], dtype=np.float32)
                    if opt_arr.shape != cand_at.shape:
                        raise ValueError(
                            f"GISE optional array {opt_key} shape mismatch"
                        )
                    setattr(self, opt_key, opt_arr)
                else:
                    setattr(self, opt_key, None)
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                if opt_mask_key in data:
                    opt_arr = np.ascontiguousarray(data[opt_mask_key], dtype=np.bool_)
                    if opt_arr.shape != cand_at.shape:
                        raise ValueError(
                            f"GISE optional array {opt_mask_key} shape mismatch"
                        )
                    setattr(self, opt_mask_key, opt_arr)
                else:
                    setattr(self, opt_mask_key, None)
        else:
            self.candidate_action_types = None
            self.candidate_entity_slots = None
            self.candidate_card_masks = None
            self.candidate_target_masks = None
            self.candidate_mean_pwin = None
            self.candidate_se_pwin = None
            self.candidate_prior_logp = None
            self.candidate_valid_mask = None
            self.candidate_count = None
            self.candidate_play_slot = None
            self.candidate_disc_slot = None
            self.is_accepted = None
            self.best_z_score = None
            self.candidate_final_score_ratio = None
            self.candidate_clear_rate = None
            self.candidate_paired_delta_pwin = None
            self.candidate_paired_se_pwin = None
            self.candidate_tilde_delta_pwin = None
            self.candidate_eb_lambda = None
            self.candidate_fold_a_delta = None
            self.candidate_fold_b_delta = None
            self.candidate_lcb_fold_b = None
            self.candidate_p_holm = None
            self.candidate_init_guard_override = None
            self.candidate_confirmed = None

    def _init_multi(
        self,
        paths: list[str],
        weights: list[float],
        *,
        exit_seed_max_index: int,
    ) -> None:
        sources = [
            ExitDistillationDataset(p, exit_seed_max_index=exit_seed_max_index)
            for p in paths
        ]
        self.npz_path = sources[0].npz_path
        self.npz_paths = [s.npz_path for s in sources]
        self.source_sizes = [int(s.size) for s in sources]
        self.size = int(sum(self.source_sizes))
        if len(weights) != len(sources):
            raise ValueError("source weight count mismatch")
        self._source_weights = [float(w) for w in weights]

        array_names = (
            "global_obs",
            "group_obs",
            "cat_ids",
            "pad_mask",
            "physics_summary",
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
            "best_card_mask",
            "best_target_mask",
            "best_play_slot",
            "best_disc_slot",
        )
        for name in array_names:
            vals = [getattr(s, name) for s in sources]
            if all(v is None for v in vals):
                setattr(self, name, None)
            elif any(v is None for v in vals):
                raise ValueError(
                    f"Cannot mix ExIt datasets with inconsistent optional array {name!r}"
                )
            else:
                setattr(
                    self,
                    name,
                    np.ascontiguousarray(
                        np.concatenate([np.asarray(v) for v in vals], axis=0)
                    ),
                )

        def _concat_str(name: str) -> list[str]:
            out: list[str] = []
            for s in sources:
                vals_s = getattr(s, name)
                if len(vals_s) == int(s.size):
                    out.extend(str(x) for x in vals_s)
                else:
                    out.extend("" for _ in range(int(s.size)))
            return out

        self.seed_ids = _concat_str("seed_ids")
        self.phases = _concat_str("phases")
        self.categories = _concat_str("categories")
        # R2 row-level optional arrays across mixed generations.
        row_float_attrs = (
            "row_weight",
            "eb_lambda",
            "eb_tau2",
            "gate_best_p_holm",
            "gate_best_p_bh",
            "w_kind",
            "w_gate",
            "w_eb",
            "w_seed",
            "w_source",
            "w_positive_cap",
        )
        row_float_defaults = {
            "row_weight": 1.0,
            "eb_lambda": 1.0,
            "eb_tau2": 0.0,
            "gate_best_p_holm": 1.0,
            "gate_best_p_bh": 1.0,
            "w_kind": 1.0,
            "w_gate": 1.0,
            "w_eb": 1.0,
            "w_seed": 1.0,
            "w_source": 1.0,
            "w_positive_cap": 1.0,
        }
        for attr in row_float_attrs:
            vals = [getattr(s, attr, None) for s in sources]
            if all(v is None for v in vals):
                setattr(self, attr, None)
            else:
                parts = []
                for s, v in zip(sources, vals):
                    if v is None:
                        parts.append(
                            np.full(
                                (int(s.size),),
                                float(row_float_defaults[attr]),
                                dtype=np.float32,
                            )
                        )
                    else:
                        parts.append(np.asarray(v, dtype=np.float32).reshape(-1))
                setattr(self, attr, np.ascontiguousarray(np.concatenate(parts, axis=0)))
        for attr, fill, dtype in (
            ("eb_fold", 0, np.int64),
            ("eb_tilde_delta", 0.0, np.float64),
        ):
            vals = [getattr(s, attr, None) for s in sources]
            if all(v is None for v in vals):
                setattr(self, attr, None)
            else:
                parts = []
                for s, v in zip(sources, vals):
                    if v is None:
                        parts.append(np.full((int(s.size),), fill, dtype=dtype))
                    else:
                        parts.append(np.asarray(v, dtype=dtype).reshape(-1))
                setattr(self, attr, np.ascontiguousarray(np.concatenate(parts, axis=0)))
        vals = [getattr(s, "positive_row", None) for s in sources]
        if all(v is None for v in vals):
            self.positive_row = None
        else:
            self.positive_row = np.ascontiguousarray(
                np.concatenate(
                    [
                        np.zeros((int(s.size),), dtype=bool)
                        if v is None
                        else np.asarray(v, dtype=bool).reshape(-1)
                        for s, v in zip(sources, vals)
                    ],
                    axis=0,
                )
            )
        vals = [getattr(s, "orig_candidate_index", None) for s in sources]
        if all(v is None for v in vals):
            self.orig_candidate_index = None
        else:
            self.orig_candidate_index = np.ascontiguousarray(
                np.concatenate(
                    [
                        np.zeros((int(s.size),), dtype=np.int64)
                        if v is None
                        else np.asarray(v, dtype=np.int64).reshape(-1)
                        for s, v in zip(sources, vals)
                    ],
                    axis=0,
                )
            )
        for attr in ("positive_kind", "pivot_stratum"):
            vals = [getattr(s, attr, None) for s in sources]
            if all(v is None for v in vals):
                setattr(self, attr, None)
            else:
                out_s: list[str] = []
                for s, v in zip(sources, vals):
                    if v is None:
                        out_s.extend("" for _ in range(int(s.size)))
                    else:
                        out_s.extend(str(x) for x in v)
                setattr(self, attr, out_s)

        self.has_gise_candidates = any(bool(s.has_gise_candidates) for s in sources)
        if self.has_gise_candidates:
            m = max(
                (int(s.candidate_m) for s in sources if s.has_gise_candidates),
                default=0,
            )
            self.candidate_m = int(m)

            def _pad_cand(
                attr: str, *, fill: Any, dtype: Any, sources_list: list[Any] = sources
            ) -> np.ndarray:
                rows: list[np.ndarray] = []
                for s in sources_list:
                    n_s = int(s.size)
                    arr = getattr(s, attr) if s.has_gise_candidates else None
                    if arr is None:
                        rows.append(np.full((n_s, m), fill, dtype=dtype))
                    else:
                        a = np.asarray(arr, dtype=dtype)
                        if a.shape[1] == m:
                            rows.append(a)
                        else:
                            pad = np.full((n_s, m), fill, dtype=dtype)
                            pad[:, : min(m, a.shape[1])] = a[:, : min(m, a.shape[1])]
                            rows.append(pad)
                return np.ascontiguousarray(np.concatenate(rows, axis=0))

            self.candidate_action_types = _pad_cand(
                "candidate_action_types", fill=0, dtype=np.int64
            )
            self.candidate_entity_slots = _pad_cand(
                "candidate_entity_slots", fill=0, dtype=np.int64
            )
            self.candidate_card_masks = _pad_cand(
                "candidate_card_masks", fill=0, dtype=np.int64
            )
            self.candidate_target_masks = _pad_cand(
                "candidate_target_masks", fill=0, dtype=np.int64
            )
            self.candidate_mean_pwin = _pad_cand(
                "candidate_mean_pwin", fill=0.0, dtype=np.float32
            )
            self.candidate_se_pwin = _pad_cand(
                "candidate_se_pwin", fill=0.0, dtype=np.float32
            )
            self.candidate_prior_logp = _pad_cand(
                "candidate_prior_logp", fill=0.0, dtype=np.float32
            )
            self.candidate_valid_mask = _pad_cand(
                "candidate_valid_mask", fill=False, dtype=np.bool_
            )
            self.candidate_play_slot = _pad_cand(
                "candidate_play_slot", fill=-1, dtype=np.int64
            )
            self.candidate_disc_slot = _pad_cand(
                "candidate_disc_slot", fill=-1, dtype=np.int64
            )
            for opt_key in (
                "candidate_final_score_ratio",
                "candidate_clear_rate",
                "candidate_paired_delta_pwin",
                "candidate_paired_se_pwin",
                "candidate_tilde_delta_pwin",
                "candidate_eb_lambda",
                "candidate_fold_a_delta",
                "candidate_fold_b_delta",
                "candidate_lcb_fold_b",
                "candidate_p_holm",
            ):
                any_present = any(
                    getattr(s, opt_key, None) is not None for s in sources
                )
                setattr(
                    self,
                    opt_key,
                    _pad_cand(opt_key, fill=0.0, dtype=np.float32)
                    if any_present
                    else None,
                )
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                any_present = any(
                    getattr(s, opt_mask_key, None) is not None for s in sources
                )
                setattr(
                    self,
                    opt_mask_key,
                    _pad_cand(opt_mask_key, fill=False, dtype=np.bool_)
                    if any_present
                    else None,
                )

            def _concat_1d(attr: str, fill: Any, dtype: Any) -> np.ndarray:
                vals: list[np.ndarray] = []
                for s in sources:
                    arr = getattr(s, attr) if s.has_gise_candidates else None
                    if arr is None:
                        vals.append(np.full((int(s.size),), fill, dtype=dtype))
                    else:
                        vals.append(np.asarray(arr, dtype=dtype).reshape(-1))
                return np.ascontiguousarray(np.concatenate(vals, axis=0))

            self.is_accepted = _concat_1d("is_accepted", False, np.bool_)
            self.best_z_score = _concat_1d("best_z_score", 0.0, np.float32)
            counts: list[np.ndarray] = []
            for s in sources:
                if s.has_gise_candidates and s.candidate_count is not None:
                    counts.append(np.asarray(s.candidate_count, dtype=np.int64))
                else:
                    counts.append(np.zeros((int(s.size),), dtype=np.int64))
            self.candidate_count = np.ascontiguousarray(np.concatenate(counts, axis=0))
        else:
            self.candidate_action_types = None
            self.candidate_entity_slots = None
            self.candidate_card_masks = None
            self.candidate_target_masks = None
            self.candidate_mean_pwin = None
            self.candidate_se_pwin = None
            self.candidate_prior_logp = None
            self.candidate_valid_mask = None
            self.candidate_count = None
            self.candidate_play_slot = None
            self.candidate_disc_slot = None
            self.is_accepted = None
            self.best_z_score = None
            self.candidate_final_score_ratio = None
            self.candidate_clear_rate = None
            self.candidate_paired_delta_pwin = None
            self.candidate_paired_se_pwin = None
            self.candidate_tilde_delta_pwin = None
            self.candidate_eb_lambda = None
            self.candidate_fold_a_delta = None
            self.candidate_fold_b_delta = None
            self.candidate_lcb_fold_b = None
            self.candidate_p_holm = None
            self.candidate_init_guard_override = None
            self.candidate_confirmed = None

    def _finish_sampling_weights(self, *, weights_list: list[float] | None) -> None:
        if (
            len(self.source_paths) == 1
            and not self.balanced_sampling
            and weights_list is None
        ):
            self._sampling_weights = None
            self.sample_weights = None
            return
        sw = np.asarray(self._source_weights, dtype=np.float64).reshape(-1)
        if sw.size != len(self.source_sizes) or not bool(np.isfinite(sw).all()):
            raise ValueError("invalid source weights")
        total_w = float(sw.sum())
        if total_w <= 0.0:
            raise ValueError("source weights must have a positive sum")
        sw = sw / total_w
        parts: list[np.ndarray] = []
        for size, w in zip(self.source_sizes, sw, strict=True):
            if int(size) <= 0:
                continue
            parts.append(
                np.full((int(size),), float(w) / float(size), dtype=np.float64)
            )
        row_w = np.concatenate(parts) if parts else np.zeros((self.size,), dtype=np.float64)
        if self.balanced_sampling:
            counts: dict[str, int] = {}
            keys: list[str] = []
            for i in range(self.size):
                ph = self.phases[i] if i < len(self.phases) else ""
                cat = self.categories[i] if i < len(self.categories) else ""
                key = f"{ph}\x1f{cat}"
                keys.append(key)
                counts[key] = counts.get(key, 0) + 1
            inv = np.asarray(
                [1.0 / float(max(1, counts[k])) for k in keys], dtype=np.float64
            )
            row_w = row_w * inv
        denom = float(row_w.sum())
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError("sampling weights must have a positive finite sum")
        row_w = row_w / denom
        self._sampling_weights = row_w
        self.sample_weights = row_w

    def _slice_groups(
        self, idx: np.ndarray, device: torch.device, model: Any
    ) -> list[torch.Tensor]:
        token_groups = tuple(getattr(model, "token_groups", TOKEN_GROUPS))
        group_max_slots = getattr(model, "group_max_slots", GROUP_MAX_SLOTS)
        group_dims = getattr(model, "group_dims", GROUP_DIMS_V8)
        flat = self.group_obs[idx]
        groups: list[torch.Tensor] = []
        offset = 0
        for name in token_groups:
            slots = int(group_max_slots[name])
            dim = int(group_dims[name])
            width = slots * dim
            chunk = flat[:, offset : offset + width].reshape(len(idx), slots, dim)
            groups.append(
                torch.from_numpy(np.ascontiguousarray(chunk)).to(
                    device=device, dtype=torch.float32
                )
            )
            offset += width
        return groups

    def sample_batch(
        self,
        batch_size: int,
        *,
        device: torch.device,
        rng: np.random.Generator,
        model: Any,
    ) -> dict[str, torch.Tensor]:
        bsz = min(max(1, int(batch_size)), self.size)
        if bsz == self.size:
            idx = np.arange(self.size, dtype=np.int64)
        elif self._sampling_weights is not None:
            probs = np.asarray(self._sampling_weights, dtype=np.float64)
            probs = probs / probs.sum()
            idx = rng.choice(
                self.size, size=bsz, replace=False, p=probs
            ).astype(np.int64)
        else:
            idx = rng.choice(self.size, size=bsz, replace=False).astype(np.int64)
        batch: dict[str, torch.Tensor] = {
            "global": torch.from_numpy(np.ascontiguousarray(self.global_obs[idx])).to(
                device=device, dtype=torch.float32
            ),
            "cat_ids": torch.from_numpy(np.ascontiguousarray(self.cat_ids[idx])).to(
                device=device, dtype=torch.long
            ),
            "pad_mask": torch.from_numpy(np.ascontiguousarray(self.pad_mask[idx])).to(
                device=device, dtype=torch.bool
            ),
            "action_type_mask": torch.from_numpy(
                np.ascontiguousarray(self.action_type_mask[idx])
            ).to(device=device, dtype=torch.bool),
            "entity_mask": torch.from_numpy(
                np.ascontiguousarray(self.entity_mask[idx])
            ).to(device=device, dtype=torch.bool),
            "card_active": torch.from_numpy(
                np.ascontiguousarray(self.card_active[idx])
            ).to(device=device, dtype=torch.long),
            "card_min": torch.from_numpy(
                np.ascontiguousarray(self.card_min[idx])
            ).to(device=device, dtype=torch.long),
            "card_max": torch.from_numpy(
                np.ascontiguousarray(self.card_max[idx])
            ).to(device=device, dtype=torch.long),
            "card_allowed": torch.from_numpy(
                np.ascontiguousarray(self.card_allowed[idx])
            ).to(device=device, dtype=torch.long),
            "card_forced": torch.from_numpy(
                np.ascontiguousarray(self.card_forced[idx])
            ).to(device=device, dtype=torch.long),
            "play_masks": torch.from_numpy(
                np.ascontiguousarray(self.play_masks[idx])
            ).to(device=device, dtype=torch.long),
            "play_feats": torch.from_numpy(
                np.ascontiguousarray(self.play_feats[idx])
            ).to(device=device, dtype=torch.float32),
            "play_counts": torch.from_numpy(
                np.ascontiguousarray(self.play_counts[idx])
            ).to(device=device, dtype=torch.long),
            "disc_masks": torch.from_numpy(
                np.ascontiguousarray(self.disc_masks[idx])
            ).to(device=device, dtype=torch.long),
            "disc_feats": torch.from_numpy(
                np.ascontiguousarray(self.disc_feats[idx])
            ).to(device=device, dtype=torch.float32),
            "disc_counts": torch.from_numpy(
                np.ascontiguousarray(self.disc_counts[idx])
            ).to(device=device, dtype=torch.long),
            "best_action_type": torch.from_numpy(
                np.ascontiguousarray(self.best_action_type[idx])
            ).to(device=device, dtype=torch.long),
            "best_entity_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_entity_slot[idx])
            ).to(device=device, dtype=torch.long),
            "best_target_mask": torch.from_numpy(
                np.ascontiguousarray(self.best_target_mask[idx])
            ).to(device=device, dtype=torch.long),
            "best_card_mask": torch.from_numpy(
                np.ascontiguousarray(self.best_card_mask[idx])
            ).to(device=device, dtype=torch.long),
            "best_play_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_play_slot[idx])
            ).to(device=device, dtype=torch.long),
            "best_disc_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_disc_slot[idx])
            ).to(device=device, dtype=torch.long),
        }
        batch["groups"] = self._slice_groups(idx, device, model)  # type: ignore[assignment]
        batch["categories"] = [
            (
                self.categories[int(i)]
                if self.categories and int(i) < len(self.categories)
                else ""
            )
            for i in idx.tolist()
        ]  # type: ignore[assignment]
        if self.physics_summary is not None:
            ps_dim = int(getattr(model, "physics_skip_dim", self.physics_summary.shape[-1]))
            batch["physics_summary"] = torch.from_numpy(
                np.ascontiguousarray(self.physics_summary[idx, :ps_dim])
            ).to(device=device, dtype=torch.float32)
        if self.has_gise_candidates:
            batch.update(
                {
                    "candidate_action_types": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_action_types[idx])
                    ).to(device=device, dtype=torch.long),
                    "candidate_entity_slots": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_entity_slots[idx])
                    ).to(device=device, dtype=torch.long),
                    "candidate_card_masks": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_card_masks[idx])
                    ).to(device=device, dtype=torch.long),
                    "candidate_target_masks": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_target_masks[idx])
                    ).to(device=device, dtype=torch.long),
                    "candidate_mean_pwin": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_mean_pwin[idx])
                    ).to(device=device, dtype=torch.float32),
                    "candidate_se_pwin": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_se_pwin[idx])
                    ).to(device=device, dtype=torch.float32),
                    "candidate_prior_logp": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_prior_logp[idx])
                    ).to(device=device, dtype=torch.float32),
                    "candidate_valid_mask": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_valid_mask[idx])
                    ).to(device=device, dtype=torch.bool),
                    "candidate_count": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_count[idx])
                    ).to(device=device, dtype=torch.long),
                    "is_accepted": torch.from_numpy(
                        np.ascontiguousarray(self.is_accepted[idx])
                    ).to(device=device, dtype=torch.bool),
                    "best_z_score": torch.from_numpy(
                        np.ascontiguousarray(self.best_z_score[idx])
                    ).to(device=device, dtype=torch.float32),
                    "candidate_play_slot": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_play_slot[idx])
                    ).to(device=device, dtype=torch.long),
                    "candidate_disc_slot": torch.from_numpy(
                        np.ascontiguousarray(self.candidate_disc_slot[idx])
                    ).to(device=device, dtype=torch.long),
                }
            )
            if self.candidate_final_score_ratio is not None:
                batch["candidate_final_score_ratio"] = torch.from_numpy(
                    np.ascontiguousarray(
                        self.candidate_final_score_ratio[idx]
                    )
                ).to(device=device, dtype=torch.float32)
            if self.candidate_clear_rate is not None:
                batch["candidate_clear_rate"] = torch.from_numpy(
                    np.ascontiguousarray(self.candidate_clear_rate[idx])
                ).to(device=device, dtype=torch.float32)
            for opt_key in (
                "candidate_paired_delta_pwin",
                "candidate_paired_se_pwin",
                "candidate_tilde_delta_pwin",
                "candidate_eb_lambda",
                "candidate_fold_a_delta",
                "candidate_fold_b_delta",
                "candidate_lcb_fold_b",
                "candidate_p_holm",
            ):
                arr = getattr(self, opt_key, None)
                if arr is not None:
                    batch[opt_key] = torch.from_numpy(
                        np.ascontiguousarray(arr[idx])
                    ).to(device=device, dtype=torch.float32)
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                arr = getattr(self, opt_mask_key, None)
                if arr is not None:
                    batch[opt_mask_key] = torch.from_numpy(
                        np.ascontiguousarray(arr[idx])
                    ).to(device=device, dtype=torch.bool)
        for row_key in (
            "row_weight",
            "eb_lambda",
            "eb_tau2",
            "gate_best_p_holm",
            "gate_best_p_bh",
            "w_kind",
            "w_gate",
            "w_eb",
            "w_seed",
            "w_source",
            "w_positive_cap",
        ):
            arr = getattr(self, row_key, None)
            if arr is not None:
                batch[row_key] = torch.from_numpy(
                    np.ascontiguousarray(arr[idx])
                ).to(device=device, dtype=torch.float32)
        if getattr(self, "eb_fold", None) is not None:
            batch["eb_fold"] = torch.from_numpy(
                np.ascontiguousarray(self.eb_fold[idx])
            ).to(device=device, dtype=torch.long)
        if getattr(self, "orig_candidate_index", None) is not None:
            batch["orig_candidate_index"] = torch.from_numpy(
                np.ascontiguousarray(self.orig_candidate_index[idx])
            ).to(device=device, dtype=torch.long)
        if getattr(self, "eb_tilde_delta", None) is not None:
            batch["eb_tilde_delta"] = torch.from_numpy(
                np.ascontiguousarray(self.eb_tilde_delta[idx])
            ).to(device=device, dtype=torch.float32)
        if getattr(self, "positive_row", None) is not None:
            batch["positive_row"] = torch.from_numpy(
                np.ascontiguousarray(self.positive_row[idx])
            ).to(device=device, dtype=torch.bool)
        return batch


def _gise_candidate_total_logprobs(
    model: Any,
    batch: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fp32 factorized total log π_θ(a_i|s) for all M candidates in a batch.

    Returns (total_logp [B,M], legal_mask [B,M], valid_row_any [B]).
    Uses one dense backbone forward and one teacher-forced card/subset scoring
    pass over flattened candidates; all math is fp32 and Public-State-Only.
    """
    cand_at = batch["candidate_action_types"].to(device=device, dtype=torch.long)
    cand_es = batch["candidate_entity_slots"].to(device=device, dtype=torch.long)
    cand_tm = batch["candidate_target_masks"].to(device=device, dtype=torch.long)
    bsz, m = int(cand_at.shape[0]), int(cand_at.shape[1])
    at_mask = batch["action_type_mask"].to(device=device, dtype=torch.bool)
    ent_mask = batch["entity_mask"].to(device=device, dtype=torch.bool)
    fw_kwargs: dict[str, Any] = {
        "entity_mask": ent_mask,
        "compute_pointer_entity": True,
        "compute_aux_heads": False,
    }
    if bool(getattr(model, "use_physics_skip", False)) and "physics_summary" in batch:
        fw_kwargs["physics_summary"] = batch["physics_summary"]
    out = model(
        batch["global"],
        batch["groups"],
        batch["cat_ids"],
        batch["pad_mask"],
        privileged=None,
        **fw_kwargs,
    )
    policy_logits = out["policy_logits"].float()
    n_types = int(policy_logits.shape[-1])
    safe_at = cand_at.clamp(0, max(0, n_types - 1))
    row_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, m)
    logp_type_all = F.log_softmax(
        policy_logits.masked_fill(~at_mask, -1.0e9), dim=-1
    )
    type_lp = logp_type_all[row_idx, safe_at].float()

    ent_lp = torch.zeros((bsz, m), dtype=torch.float32, device=device)
    ent_logits_in = out.get("pointer_entity_logits")
    if ent_logits_in is None:
        raise RuntimeError("GISE requires dense pointer_entity_logits")
    if ent_logits_in.ndim == 3:
        n_at = int(ent_logits_in.shape[1])
        safe_at_e = cand_at.clamp(0, max(0, n_at - 1))
        ent_sel = ent_logits_in.float()[row_idx, safe_at_e]  # [B,M,49]
        if ent_mask.ndim == 3:
            n_at_m = int(ent_mask.shape[1])
            em_sel = ent_mask[:, :n_at_m, : ent_sel.shape[-1]]
            em_sel = em_sel[row_idx, safe_at_e.clamp(0, n_at_m - 1)]
        else:
            em_sel = ent_mask[:, None, : ent_sel.shape[-1]].expand(bsz, m, -1)
        safe_slot = cand_es.clamp(0, ent_sel.shape[-1] - 1)
        logp_ent_all = F.log_softmax(ent_sel.masked_fill(~em_sel, -1.0e9), dim=-1)
        gathered = logp_ent_all.gather(-1, safe_slot.unsqueeze(-1)).squeeze(-1)
        use_ent = torch.zeros((bsz, m), dtype=torch.bool, device=device)
        for t_id in _ENTITY_ACTION_SET:
            use_ent = use_ent | (cand_at == int(t_id))
        slot_legal = em_sel.gather(-1, safe_slot.unsqueeze(-1)).squeeze(-1)
        ent_lp = torch.where(use_ent & slot_legal, gathered.float(), torch.zeros_like(gathered))
    else:
        raise RuntimeError("GISE requires dense [B,17,49] pointer_entity_logits")

    # Teacher-forced card-target log-prob over flattened candidates.
    card_lp = torch.zeros((bsz, m), dtype=torch.float32, device=device)
    if (
        hasattr(model, "_pointer_card_target_terms")
        and out.get("pointer_encoded") is not None
        and out.get("hand_out") is not None
        and out.get("hand_pad_mask") is not None
        and "card_active" in batch
    ):
        def _rep(x: torch.Tensor, width: int | None = None) -> torch.Tensor:
            t = x.reshape(bsz, width).long() if width is not None else x
            return t.repeat_interleave(m, dim=0)

        encoded_rep = _rep(out["pointer_encoded"])
        hand_rep = _rep(out["hand_out"])
        pad_rep = _rep(batch["pad_mask"])
        card_logp_flat, _ = model._pointer_card_target_terms(
            encoded_rep,
            hand_rep,
            pad_rep,
            cand_at.reshape(-1),
            cand_es.reshape(-1),
            cand_tm.reshape(-1),
            _rep(batch["card_active"]),
            _rep(batch["card_min"]),
            _rep(batch["card_max"]),
            _rep(batch["card_allowed"]),
            _rep(batch["card_forced"]),
        )
        card_lp = card_logp_flat.float().reshape(bsz, m)

    # Subset log-prob over flattened candidates.
    sub_lp = torch.zeros((bsz, m), dtype=torch.float32, device=device)
    if (
        bool(getattr(model, "enable_subset_scorer", False))
        and out.get("hand_out") is not None
        and "candidate_play_slot" in batch
        and "candidate_disc_slot" in batch
    ):
        flat_at = cand_at.reshape(-1)
        hand_valid = ~out["hand_pad_mask"]
        cls_rep = out["features"].repeat_interleave(m, dim=0)
        hand_rep = out["hand_out"].repeat_interleave(m, dim=0)
        hvalid_rep = hand_valid.repeat_interleave(m, dim=0)
        flat_sub = torch.zeros((bsz * m,), dtype=torch.float32, device=device)
        for at_const, scorer, masks_key, feats_key, counts_key, slot_key in (
            (_PTR_PLAY, model.play_scorer, "play_masks", "play_feats", "play_counts", "candidate_play_slot"),
            (_PTR_DISCARD, model.disc_scorer, "disc_masks", "disc_feats", "disc_counts", "candidate_disc_slot"),
        ):
            masks_rep = batch[masks_key].repeat_interleave(m, dim=0)
            feats_rep = batch[feats_key].repeat_interleave(m, dim=0)
            counts_rep = batch[counts_key].repeat_interleave(m, dim=0)
            slots_flat = batch[slot_key].reshape(-1)
            act_mask = (
                (flat_at == at_const)
                & (slots_flat >= 0)
                & (counts_rep > 0)
                & (slots_flat < counts_rep)
                & (slots_flat < int(masks_rep.shape[1]))
            )
            idx_a = torch.nonzero(act_mask, as_tuple=False).squeeze(1)
            if idx_a.numel() == 0:
                continue
            s_logits = scorer(
                cls_rep.index_select(0, idx_a),
                hand_rep.index_select(0, idx_a),
                hvalid_rep.index_select(0, idx_a),
                masks_rep.index_select(0, idx_a),
                feats_rep.index_select(0, idx_a),
                counts_rep.index_select(0, idx_a),
            ).float()
            cnt_a = counts_rep.index_select(0, idx_a)
            tgt_a = slots_flat.index_select(0, idx_a)
            s_valid = (
                torch.arange(s_logits.shape[1], device=device).unsqueeze(0)
                < cnt_a.unsqueeze(1)
            )
            s_logp = F.log_softmax(s_logits.float().masked_fill(~s_valid, -1.0e9), dim=-1)
            chosen_lp = s_logp.gather(1, tgt_a.unsqueeze(1)).squeeze(1)
            flat_sub.index_copy_(0, idx_a, chosen_lp)
        sub_lp = flat_sub.reshape(bsz, m)

    total_lp = (type_lp + ent_lp + card_lp + sub_lp).float()
    legal = batch["candidate_valid_mask"].to(device=device, dtype=torch.bool)
    if "candidate_count" in batch:
        cnt = batch["candidate_count"].to(device=device, dtype=torch.long).reshape(-1)
        cols = torch.arange(m, device=device).unsqueeze(0)
        legal = legal & (cols < cnt.unsqueeze(1))
    at_legal = at_mask[row_idx, safe_at]
    legal = legal & at_legal
    total_lp = torch.where(
        legal, total_lp, torch.full_like(total_lp, -1.0e9)
    )
    return total_lp.float(), legal, legal.any(dim=-1)


def compute_gise_soft_target(
    batch: dict[str, Any],
    *,
    device: torch.device,
    gise_tau: float = 0.15,
    pwin_tie_score_ratio: bool = False,
    pwin_tie_eps: float = 1.0e-4,
    pwin_tie_se_mult: float = 1.0,
    pwin_tie_metric: str = "score_ratio",
    pwin_tie_clear_rate_min_delta: float = 0.0625,
    score_ratio_min_delta: float = 0.02,
    score_ratio_tie_tau: float | None = None,
    gise_paired_eb_center: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fp32 Gumbel-improved candidate target distribution.

    Returns (pi_imp, log_pi_imp, q_values, v_mix):
      pi_prior = softmax(prior_logp over legal candidates)
      V_mix = sum_i pi_prior_i * Q_i
      pi_imp = softmax(prior_logp + clip((Q - V_mix)/tau, -5, 5))

    Opt-in ``pwin_tie_score_ratio=True`` replaces Q on combat-category rows
    whose legal candidate p_win spread is statistically indistinguishable:
    ``spread <= max(pwin_tie_eps, pwin_tie_se_mult * combined_se)``, where
    ``combined_se`` is the extreme-pair candidate SE combination
    ``sqrt(se_max^2 + se_min^2)``. ``pwin_tie_metric`` selects the pure-physics
    tie-breaker: ``score_ratio`` (candidate_final_score_ratio, gain >=
    score_ratio_min_delta) or ``clear_rate`` (candidate_clear_rate, gain >=
    pwin_tie_clear_rate_min_delta). Default OFF is bit-identical to legacy.
    """
    if not float(gise_tau) > 0.0:
        raise ValueError(f"gise_tau must be > 0, got {gise_tau}")
    paired_arrays_present = (
        "candidate_tilde_delta_pwin" in batch
        or "candidate_paired_delta_pwin" in batch
    )
    use_paired_eb = (
        bool(gise_paired_eb_center)
        if gise_paired_eb_center is not None
        else bool(paired_arrays_present)
    )
    if bool(gise_paired_eb_center) and not paired_arrays_present:
        raise ValueError(
            "gise_paired_eb_center=True requires candidate_tilde_delta_pwin "
            "or candidate_paired_delta_pwin in batch"
        )
    if score_ratio_tie_tau is not None:
        if (
            not math.isfinite(float(score_ratio_tie_tau))
            or float(score_ratio_tie_tau) <= 0.0
        ):
            raise ValueError(
                "score_ratio_tie_tau must be finite and > 0, got "
                f"{score_ratio_tie_tau}"
            )
    tie_metric = str(pwin_tie_metric).strip().lower()
    if bool(pwin_tie_score_ratio):
        if not math.isfinite(float(pwin_tie_eps)) or float(pwin_tie_eps) < 0.0:
            raise ValueError(f"pwin_tie_eps must be finite and >= 0, got {pwin_tie_eps}")
        if (
            not math.isfinite(float(pwin_tie_se_mult))
            or float(pwin_tie_se_mult) < 0.0
        ):
            raise ValueError(
                "pwin_tie_se_mult must be finite and >= 0, got "
                f"{pwin_tie_se_mult}"
            )
        if tie_metric not in ("score_ratio", "clear_rate"):
            raise ValueError(
                "pwin_tie_metric must be 'score_ratio' or 'clear_rate', got "
                f"{pwin_tie_metric!r}"
            )
        if (
            not math.isfinite(float(pwin_tie_clear_rate_min_delta))
            or float(pwin_tie_clear_rate_min_delta) < 0.0
        ):
            raise ValueError(
                "pwin_tie_clear_rate_min_delta must be finite and >= 0, got "
                f"{pwin_tie_clear_rate_min_delta}"
            )
        if (
            not math.isfinite(float(score_ratio_min_delta))
            or float(score_ratio_min_delta) < 0.0
        ):
            raise ValueError(
                "score_ratio_min_delta must be finite and >= 0, got "
                f"{score_ratio_min_delta}"
            )
    cand_at = batch["candidate_action_types"].to(device=device, dtype=torch.long)
    bsz, m = int(cand_at.shape[0]), int(cand_at.shape[1])
    at_mask = batch["action_type_mask"].to(device=device, dtype=torch.bool)
    legal = batch["candidate_valid_mask"].to(device=device, dtype=torch.bool)
    if "candidate_count" in batch:
        cnt = batch["candidate_count"].to(device=device, dtype=torch.long).reshape(-1)
        legal = legal & (torch.arange(m, device=device).unsqueeze(0) < cnt.unsqueeze(1))
    n_types = int(at_mask.shape[-1])
    safe_at = cand_at.clamp(0, max(0, n_types - 1))
    row_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, m)
    legal = legal & at_mask[row_idx, safe_at]
    apply: torch.Tensor | None = None
    with torch.no_grad():
        prior = batch["candidate_prior_logp"].to(device=device, dtype=torch.float32)
        finite_legal = torch.isfinite(prior) & legal
        has_finite = finite_legal.any(dim=-1, keepdim=True)
        row_min_prior = torch.where(
            finite_legal, prior, torch.full_like(prior, float("inf"))
        ).amin(dim=-1, keepdim=True)
        fallback_prior = torch.where(
            has_finite, row_min_prior, torch.zeros_like(row_min_prior)
        )
        prior = torch.where(torch.isfinite(prior), prior, fallback_prior)
        prior_masked = prior.masked_fill(~legal, -1.0e9)
        log_prior = F.log_softmax(prior_masked, dim=-1)
        pi_prior = torch.exp(log_prior) * legal.float()
        pi_prior = pi_prior / pi_prior.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        q_vals = batch["candidate_mean_pwin"].to(device=device, dtype=torch.float32)
        q_vals = torch.where(torch.isfinite(q_vals), q_vals, torch.zeros_like(q_vals))
        if use_paired_eb:
            # R2: original-centered paired EB-shrunk advantage target (fp32).
            if "candidate_tilde_delta_pwin" in batch:
                tilde = batch["candidate_tilde_delta_pwin"].to(
                    device=device, dtype=torch.float32
                )
                if tuple(tilde.shape) != tuple(q_vals.shape):
                    raise ValueError(
                        "candidate_tilde_delta_pwin shape mismatch: "
                        f"got {tuple(tilde.shape)}, expected {tuple(q_vals.shape)}"
                    )
            else:
                delta = batch["candidate_paired_delta_pwin"].to(
                    device=device, dtype=torch.float32
                )
                if tuple(delta.shape) != tuple(q_vals.shape):
                    raise ValueError(
                        "candidate_paired_delta_pwin shape mismatch: "
                        f"got {tuple(delta.shape)}, expected {tuple(q_vals.shape)}"
                    )
                lam_raw = batch.get("candidate_eb_lambda")
                if lam_raw is not None:
                    lam = lam_raw.to(device=device, dtype=torch.float32)
                    if tuple(lam.shape) != tuple(q_vals.shape):
                        raise ValueError(
                            "candidate_eb_lambda shape mismatch: "
                            f"got {tuple(lam.shape)}, expected {tuple(q_vals.shape)}"
                        )
                else:
                    lam = torch.ones_like(delta)
                tilde = delta * lam
            tilde = torch.where(
                torch.isfinite(tilde), tilde, torch.zeros_like(tilde)
            )
            occ_raw = batch.get("orig_candidate_index")
            if occ_raw is not None:
                occ = occ_raw.to(device=device, dtype=torch.long).reshape(-1)
                if occ.shape[0] == bsz:
                    occ = occ.clamp(0, max(0, m - 1)).unsqueeze(1)
                    orig_center = tilde.gather(1, occ)
                    q_vals = tilde - orig_center
                else:
                    q_vals = tilde
            else:
                q_vals = tilde
            q_vals = q_vals - q_vals[:, :1] * 0.0
        q_eff = q_vals
        if bool(pwin_tie_score_ratio):
            categories = batch.get("categories")
            if tie_metric == "clear_rate":
                tie_key = "candidate_clear_rate"
                min_delta = float(pwin_tie_clear_rate_min_delta)
            else:
                tie_key = "candidate_final_score_ratio"
                min_delta = float(score_ratio_min_delta)
            if categories is None or isinstance(categories, (str, bytes)):
                raise ValueError(
                    "pwin_tie_score_ratio=True requires batch['categories'] "
                    "(per-row review categories such as 'combat_panic_sell'); "
                    "missing categories would silently disable the tie-break. "
                    "Ensure the ExIt dataset carries phases/categories metadata."
                )
            try:
                cats_list = [str(x) for x in list(categories)]
            except TypeError as exc:
                raise ValueError(
                    "pwin_tie_score_ratio=True requires an iterable batch['categories']"
                ) from exc
            if len(cats_list) != bsz:
                raise ValueError(
                    "pwin_tie_score_ratio=True categories length mismatch: "
                    f"got {len(cats_list)}, expected batch size {bsz}"
                )
            tie_raw = batch.get(tie_key)
            if tie_raw is None:
                raise ValueError(
                    f"pwin_tie_score_ratio=True with pwin_tie_metric={tie_metric!r} "
                    f"requires batch[{tie_key!r}]; missing tie-break array would "
                    "silently disable the score-ratio tie-break. Re-run review with "
                    "--pwin-tie-score-ratio and --save-all-candidates."
                )
            tie_vals = tie_raw.to(device=device, dtype=torch.float32)
            if tuple(tie_vals.shape) != tuple(q_vals.shape):
                raise ValueError(
                    f"pwin_tie_score_ratio=True {tie_key} shape mismatch: "
                    f"got {tuple(tie_vals.shape)}, expected {tuple(q_vals.shape)}"
                )
            tie_vals = torch.where(
                torch.isfinite(tie_vals), tie_vals, torch.zeros_like(tie_vals)
            )
            neg_inf = torch.full_like(q_vals, -1.0e30)
            pos_inf = torch.full_like(q_vals, 1.0e30)
            masked_q_max = torch.where(legal, q_vals, neg_inf)
            masked_q_min = torch.where(legal, q_vals, pos_inf)
            q_max = masked_q_max.max(dim=1).values
            q_min = masked_q_min.min(dim=1).values
            q_max_idx = masked_q_max.argmax(dim=1)
            q_min_idx = masked_q_min.argmin(dim=1)
            has_legal = legal.any(dim=1)
            se_raw = batch.get("candidate_se_pwin")
            if se_raw is not None:
                se_t = se_raw.to(device=device, dtype=torch.float32)
                if tuple(se_t.shape) == tuple(q_vals.shape):
                    se_t = torch.where(
                        torch.isfinite(se_t),
                        se_t.abs(),
                        torch.zeros_like(se_t),
                    )
                    se_max = se_t.gather(
                        1, q_max_idx.unsqueeze(1)
                    ).squeeze(1)
                    se_min = se_t.gather(
                        1, q_min_idx.unsqueeze(1)
                    ).squeeze(1)
                    combined_se = torch.sqrt(
                        (se_max * se_max + se_min * se_min).clamp(min=0.0)
                    )
                else:
                    combined_se = torch.zeros(
                        (bsz,), dtype=torch.float32, device=device
                    )
            else:
                combined_se = torch.zeros(
                    (bsz,), dtype=torch.float32, device=device
                )
            tie_threshold = torch.maximum(
                torch.full_like(combined_se, float(pwin_tie_eps)),
                float(pwin_tie_se_mult) * combined_se,
            )
            pwin_tie = has_legal & ((q_max - q_min) <= tie_threshold)
            # R2 action-agnostic tie-break: no COMBAT_CATEGORIES restriction.
            # Legacy fail-fast validation above still requires categories metadata.
            first_legal = legal.long().argmax(dim=1, keepdim=True)
            orig_cols = torch.zeros(
                (bsz, 1), dtype=torch.long, device=device
            )
            orig_idx = torch.where(
                legal[:, :1], orig_cols, first_legal
            ).squeeze(1)
            orig_tie = tie_vals.gather(1, orig_idx.unsqueeze(1)).squeeze(1)
            best_tie = torch.where(
                legal, tie_vals, neg_inf
            ).max(dim=1).values
            tie_gain = best_tie - orig_tie
            apply_mask = (
                pwin_tie
                & has_legal
                & (tie_gain >= min_delta)
            )
            apply = apply_mask
            # Branchless: when no row applies, torch.where selects q_vals bitwise.
            tie_masked = torch.where(legal, tie_vals, q_vals)
            q_eff = torch.where(apply_mask.unsqueeze(1), tie_masked, q_vals)
        v_mix = (pi_prior * q_eff).sum(dim=-1, keepdim=True)
        if apply is not None and score_ratio_tie_tau is not None:
            has_any_apply = apply.any()
            tie_tau = torch.full_like(q_eff, float(score_ratio_tie_tau))
            gise_tau_t = torch.full_like(q_eff, float(gise_tau))
            tau_eff = torch.where(apply.unsqueeze(1), tie_tau, gise_tau_t)
            adv_apply = ((q_eff - v_mix) / tau_eff).clamp(-5.0, 5.0)
            adv_plain = ((q_eff - v_mix) / float(gise_tau)).clamp(-5.0, 5.0)
            adv = torch.where(has_any_apply, adv_apply, adv_plain)
        else:
            adv = ((q_eff - v_mix) / float(gise_tau)).clamp(-5.0, 5.0)
        imp_logits = torch.where(
            legal, log_prior + adv, torch.full_like(log_prior, -1.0e9)
        )
        log_imp = F.log_softmax(imp_logits, dim=-1)
        pi_imp = torch.exp(log_imp) * legal.float()
        pi_imp = pi_imp / pi_imp.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        log_imp = torch.log(pi_imp.clamp(min=1.0e-12))
    return pi_imp.float(), log_imp.float(), q_eff.float(), v_mix.float()


def _compute_gise_soft_kl_loss_and_acc(
    model: Any,
    batch: dict[str, Any],
    *,
    device: torch.device,
    gise_tau: float = 0.15,
    gise_hard_anchor_coef: float = 0.25,
    gise_se_weight: bool = False,
    pwin_tie_score_ratio: bool = False,
    pwin_tie_eps: float = 1.0e-4,
    pwin_tie_se_mult: float = 1.0,
    pwin_tie_metric: str = "score_ratio",
    pwin_tie_clear_rate_min_delta: float = 0.0625,
    score_ratio_min_delta: float = 0.02,
    score_ratio_tie_tau: float | None = None,
    gise_paired_eb_center: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 Gumbel-improved soft-policy KL + accepted hard-CE anchor."""
    total_lp, legal, row_has_valid = _gise_candidate_total_logprobs(
        model, batch, device=device
    )
    bsz = int(total_lp.shape[0])
    pi_imp, log_imp, _q_vals, _v_mix = compute_gise_soft_target(
        batch,
        device=device,
        gise_tau=float(gise_tau),
        pwin_tie_score_ratio=bool(pwin_tie_score_ratio),
        pwin_tie_eps=float(pwin_tie_eps),
        pwin_tie_se_mult=float(pwin_tie_se_mult),
        pwin_tie_metric=str(pwin_tie_metric),
        pwin_tie_clear_rate_min_delta=float(pwin_tie_clear_rate_min_delta),
        score_ratio_min_delta=float(score_ratio_min_delta),
        score_ratio_tie_tau=score_ratio_tie_tau,
        gise_paired_eb_center=gise_paired_eb_center,
    )

    logp_theta = F.log_softmax(
        total_lp.masked_fill(~legal, -1.0e9), dim=-1
    ).float()
    kl_terms = torch.where(
        legal,
        pi_imp * (log_imp - logp_theta),
        torch.zeros_like(logp_theta),
    )
    kl_rows = kl_terms.sum(dim=-1)
    row_valid = row_has_valid.float()
    # R2 unified row_weight (w_kind*w_gate*w_eb*w_seed*w_source); legacy
    # gise_se_weight fallback remains when row_weight is absent.
    if "row_weight" in batch:
        row_w = batch["row_weight"].to(device=device, dtype=torch.float32).reshape(-1)
        row_w = torch.where(torch.isfinite(row_w), row_w.clamp(min=0.0), torch.zeros_like(row_w))
    elif bool(gise_se_weight):
        se = batch["candidate_se_pwin"].to(device=device, dtype=torch.float32)
        se = torch.where(torch.isfinite(se) & legal, se.abs(), torch.zeros_like(se))
        mean_se = (se * legal.float()).sum(dim=-1) / legal.float().sum(dim=-1).clamp(min=1.0)
        row_w = (1.0 / (1.0 + (mean_se / 0.1) ** 2)).clamp(0.05, 1.0)
    else:
        row_w = torch.ones((bsz,), dtype=torch.float32, device=device)
    denom = (row_w * row_valid).sum().clamp(min=1.0)
    kl_loss = (row_w * row_valid * kl_rows).sum() / denom

    anchor_loss = total_lp.new_zeros(())
    exit_acc = total_lp.new_zeros(())
    if gise_hard_anchor_coef > 0.0 or "is_accepted" in batch:
        cand_at = batch["candidate_action_types"].to(device=device, dtype=torch.long)
        cand_es = batch["candidate_entity_slots"].to(device=device, dtype=torch.long)
        cand_cm = batch["candidate_card_masks"].to(device=device, dtype=torch.long)
        cand_tm = batch["candidate_target_masks"].to(device=device, dtype=torch.long)
        best_at_flat = batch["best_action_type"].to(device=device, dtype=torch.long)
        best_at = best_at_flat.unsqueeze(1)
        best_slot = batch["best_entity_slot"].to(device=device, dtype=torch.long).unsqueeze(1)
        best_cm = batch["best_card_mask"].to(device=device, dtype=torch.long).unsqueeze(1)
        best_tm = batch["best_target_mask"].to(device=device, dtype=torch.long).unsqueeze(1)
        match = (
            legal
            & (cand_at == best_at)
            & (cand_es == best_slot)
            & (cand_cm == best_cm)
            & (cand_tm == best_tm)
        )
        has_match = match.any(dim=-1)
        best_idx = match.float().argmax(dim=-1)
        accepted = batch["is_accepted"].to(device=device, dtype=torch.bool)
        anchor_mask = accepted & has_match & row_has_valid
        mld_noise = _missed_lethal_noise_mask(
            best_at_flat,
            batch.get("categories"),
            bsz=bsz,
            device=device,
        )
        if mld_noise is not None:
            anchor_mask = anchor_mask & ~mld_noise
        hard_rows = -total_lp.gather(1, best_idx.unsqueeze(1)).squeeze(1)
        hard_rows = torch.where(anchor_mask, hard_rows, torch.zeros_like(hard_rows))
        anchor_w = (row_w * anchor_mask.float())
        anchor_loss = (anchor_w * hard_rows).sum() / anchor_w.sum().clamp(min=1.0)
        pred_idx = total_lp.argmax(dim=-1)
        correct = (pred_idx == best_idx) & anchor_mask
        exit_acc = correct.float().sum() / anchor_mask.float().sum().clamp(min=1.0)
    loss = kl_loss + float(gise_hard_anchor_coef) * anchor_loss
    return loss.float(), exit_acc.float()


def compute_exit_ce_loss_and_acc(
    model: Any,
    batch: dict[str, Any],
    *,
    device: torch.device,
    loss_mode: str = "hard_ce",
    gise_tau: float = 0.15,
    gise_hard_anchor_coef: float = 0.25,
    gise_se_weight: bool = False,
    pwin_tie_score_ratio: bool = False,
    pwin_tie_eps: float = 1.0e-4,
    pwin_tie_se_mult: float = 1.0,
    pwin_tie_metric: str = "score_ratio",
    pwin_tie_clear_rate_min_delta: float = 0.0625,
    score_ratio_min_delta: float = 0.02,
    score_ratio_tie_tau: float | None = None,
    gise_paired_eb_center: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Public-State-Only fp32 masked CE loss and greedy accuracy on ExIt batch.

    Strictly passes ``privileged=None`` so privileged critic heads receive zero signal.
    """
    mode = str(loss_mode or "hard_ce").strip().lower()
    if mode not in ("hard_ce", "gise_soft_kl"):
        raise ValueError(f"unknown exit loss_mode: {loss_mode!r}")
    if mode == "gise_soft_kl":
        if "candidate_action_types" not in batch:
            raise ValueError(
                "gise_soft_kl requires a --save-all-candidates ExIt dataset; "
                "legacy hard-only NPZ supports only hard_ce"
            )
        return _compute_gise_soft_kl_loss_and_acc(
            model,
            batch,
            device=device,
            gise_tau=float(gise_tau),
            gise_hard_anchor_coef=float(gise_hard_anchor_coef),
            gise_se_weight=bool(gise_se_weight),
            pwin_tie_score_ratio=bool(pwin_tie_score_ratio),
            pwin_tie_eps=float(pwin_tie_eps),
            pwin_tie_se_mult=float(pwin_tie_se_mult),
            pwin_tie_metric=str(pwin_tie_metric),
            pwin_tie_clear_rate_min_delta=float(pwin_tie_clear_rate_min_delta),
            score_ratio_min_delta=float(score_ratio_min_delta),
            score_ratio_tie_tau=score_ratio_tie_tau,
            gise_paired_eb_center=gise_paired_eb_center,
        )
    best_at = batch["best_action_type"].to(device=device, dtype=torch.long)
    best_slot = batch["best_entity_slot"].to(device=device, dtype=torch.long)
    best_target = batch["best_target_mask"].to(device=device, dtype=torch.long)
    at_mask = batch["action_type_mask"].to(device=device, dtype=torch.bool)
    ent_mask = batch["entity_mask"].to(device=device, dtype=torch.bool)
    bsz = int(best_at.shape[0])

    # Safety clamp so teacher-forced indices stay legal when computing masked CE.
    safe_at_mask = at_mask.clone()
    row_idx = torch.arange(bsz, device=device)
    safe_at = best_at.clamp(0, safe_at_mask.shape[-1] - 1)
    safe_slot = best_slot.clamp(0, POINTER_ENTITY_SEQ_LEN - 1)

    fw_kwargs: dict[str, Any] = {
        "entity_mask": ent_mask,
        "chosen_action_type": safe_at,
        "chosen_entity_slot": safe_slot,
        "target_hand_mask": best_target,
        "card_active": batch["card_active"],
        "card_min": batch["card_min"],
        "card_max": batch["card_max"],
        "card_allowed": batch["card_allowed"],
        "card_forced": batch["card_forced"],
        "compute_pointer_entity": True,
        "compute_aux_heads": False,
    }
    if bool(getattr(model, "use_physics_skip", False)) and "physics_summary" in batch:
        fw_kwargs["physics_summary"] = batch["physics_summary"]

    out = model(
        batch["global"],
        batch["groups"],
        batch["cat_ids"],
        batch["pad_mask"],
        privileged=None,
        **fw_kwargs,
    )

    logits_f = out["policy_logits"].float()
    log_probs, _probs = masked_distribution(logits_f, safe_at_mask)
    type_lp = log_probs.gather(1, safe_at.unsqueeze(1)).squeeze(1)

    # Greedy action-type match.
    pred_at = logits_f.masked_fill(~safe_at_mask, -1e9).argmax(dim=-1)
    correct = pred_at == safe_at

    # Pointer entity log-prob & greedy match (only on legal entity-targeted actions).
    ent_logits_in = out.get("pointer_entity_selected_logits")
    if ent_logits_in is None:
        ent_logits_in = out.get("pointer_entity_logits")
    ent_lp = torch.zeros(bsz, dtype=torch.float32, device=device)
    if ent_logits_in is not None:
        ent_lp_raw, _ent_ent, use_ent = pointer_entity_log_prob_and_entropy(
            ent_logits_in.float(), ent_mask, safe_at, safe_slot
        )
        valid_ent_target = use_ent & ent_mask[row_idx, safe_at, safe_slot]
        ent_lp = torch.where(valid_ent_target, ent_lp_raw.float(), ent_lp)
        if ent_logits_in.ndim == 3:
            el_sel = ent_logits_in[row_idx, safe_at, :POINTER_ENTITY_SEQ_LEN].float()
        else:
            el_sel = ent_logits_in[:, :POINTER_ENTITY_SEQ_LEN].float()
        em_sel = ent_mask[row_idx, safe_at, :POINTER_ENTITY_SEQ_LEN]
        pred_slot = el_sel.masked_fill(~em_sel, -1e9).argmax(dim=-1)
        correct = correct & (~valid_ent_target | (pred_slot == safe_slot))

    # Card-target log-prob (already 0 on inactive rows).
    card_lp_raw = out.get("card_target_log_prob")
    card_lp = (
        card_lp_raw.float().reshape(bsz)
        if card_lp_raw is not None
        else torch.zeros(bsz, dtype=torch.float32, device=device)
    )

    # Combat subset log-prob & greedy match (Play=3, Discard=4) in fp32.
    sub_lp = torch.zeros(bsz, dtype=torch.float32, device=device)
    if bool(getattr(model, "enable_subset_scorer", False)) and "hand_out" in out:
        cls_out = out["features"]
        hand_out = out["hand_out"]
        hand_valid = ~out["hand_pad_mask"]
        best_play_slot = batch["best_play_slot"].to(device=device, dtype=torch.long)
        best_disc_slot = batch["best_disc_slot"].to(device=device, dtype=torch.long)
        play_counts = batch["play_counts"].to(device=device, dtype=torch.long)
        disc_counts = batch["disc_counts"].to(device=device, dtype=torch.long)

        play_active = (
            (safe_at == _PTR_PLAY)
            & (best_play_slot >= 0)
            & (play_counts > 0)
            & (best_play_slot < play_counts)
            & (best_play_slot < int(batch["play_masks"].shape[1]))
        )
        disc_active = (
            (safe_at == _PTR_DISCARD)
            & (best_disc_slot >= 0)
            & (disc_counts > 0)
            & (best_disc_slot < disc_counts)
            & (best_disc_slot < int(batch["disc_masks"].shape[1]))
        )
        for act_mask, scorer, masks_all, feats_all, counts_all, tgt_slot_all in (
            (
                play_active,
                model.play_scorer,
                batch["play_masks"],
                batch["play_feats"],
                play_counts,
                best_play_slot,
            ),
            (
                disc_active,
                model.disc_scorer,
                batch["disc_masks"],
                batch["disc_feats"],
                disc_counts,
                best_disc_slot,
            ),
        ):
            idx_a = torch.nonzero(act_mask, as_tuple=False).squeeze(1)
            if idx_a.numel() == 0:
                continue
            s_logits = scorer(
                cls_out.index_select(0, idx_a),
                hand_out.index_select(0, idx_a),
                hand_valid.index_select(0, idx_a),
                masks_all.index_select(0, idx_a),
                feats_all.index_select(0, idx_a),
                counts_all.index_select(0, idx_a),
            ).float()
            cnt_a = counts_all.index_select(0, idx_a)
            tgt_a = tgt_slot_all.index_select(0, idx_a)
            s_valid = (
                torch.arange(s_logits.shape[1], device=device).unsqueeze(0)
                < cnt_a.unsqueeze(1)
            )
            s_logp = F.log_softmax(s_logits.float().masked_fill(~s_valid, -1e9), dim=-1)
            chosen_lp = s_logp.gather(1, tgt_a.unsqueeze(1)).squeeze(1)
            sub_lp = sub_lp.index_copy(0, idx_a, chosen_lp)
            pred_sub = s_logp.argmax(dim=-1)
            sub_ok = pred_sub == tgt_a
            # Update accuracy strictly for active subset rows.
            updated = correct.clone()
            updated.index_copy_(0, idx_a, correct.index_select(0, idx_a) & sub_ok)
            correct = updated

    total_lp = type_lp + ent_lp + card_lp + sub_lp
    # Guard against any illegal masked rows while keeping gradients intact on valid rows.
    valid_row = safe_at_mask[row_idx, safe_at] & torch.isfinite(total_lp)
    if "is_accepted" in batch:
        valid_row = valid_row & batch["is_accepted"].to(device=device, dtype=torch.bool)
    mld_noise = _missed_lethal_noise_mask(
        best_at,
        batch.get("categories"),
        bsz=bsz,
        device=device,
    )
    if mld_noise is not None:
        valid_row = valid_row & ~mld_noise
    safe_lp = torch.where(valid_row, total_lp, torch.zeros_like(total_lp))
    exit_ce = -safe_lp.sum() / valid_row.float().sum().clamp(min=1.0)
    exit_acc = (correct & valid_row).float().sum() / valid_row.float().sum().clamp(min=1.0)
    return exit_ce, exit_acc
