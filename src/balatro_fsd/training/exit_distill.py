"""v38a Public-State-Only ExIt Auxiliary CE Distillation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401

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
from balatro_fsd.training.policy_math import (  # noqa: F401
    masked_distribution,
    pointer_entity_log_prob_and_entropy,
)
from balatro_fsd.training.token_encoder import (
    NUM_CAT_FIELDS,
    PHYSICS_SUMMARY_DIM,
)
from balatro_fsd.training.token_model import (  # noqa: F401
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



# Extracted cohesive exit-distillation helper modules (facade re-export).
from balatro_fsd.training.exit_distill_guards import (  # noqa: E402,F401
    _decode_action_type_mask_batch,
    _decode_entity_mask_batch,
    _load_exit_npz_data,
    _match_subset_slot,
    _missed_lethal_noise_mask,
    _parse_dataset_weights,
    _resolve_npz_path,
    _validate_exit_array,
    apply_positive_weight_share,
    compute_exit_beta,
    compute_positive_curriculum,
    is_missed_lethal_hard_anchor,
)
from balatro_fsd.training.exit_distill_losses import (  # noqa: E402,F401
    _compute_gise_soft_kl_loss_and_acc,
    _gise_candidate_total_logprobs,
    compute_exit_ce_loss_and_acc,
    compute_gise_soft_target,
)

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
            n_kept = min(rk, n_full) if (rk is not None and rk < n_full) else n_full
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
        self._finish_sampling_weights(weights_list=weights_list if len(raw_paths) > 1 else None)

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
                f"ExIt dataset NPZ {npz_path}: missing required array(s): {', '.join(missing)}"
            )
        n_raw = np.asarray(data["n_records"])
        if n_raw.ndim > 1 or n_raw.size != 1 or n_raw.dtype.kind not in _INT_DTYPE_KINDS:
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
            raise ValueError(f"ExIt dataset NPZ is missing required seed_ids array: {npz_path}")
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
                raise ValueError(f"Forbidden benchmark/holdout seed in ExIt dataset: {sid!r}")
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
        self.categories = [str(c) for c in data["categories"]] if "categories" in data else []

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
                        raise ValueError(f"ExIt dataset NPZ {npz_path}: row_weight must be >= 0")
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
        candidate_present = sorted(str(k) for k in data if str(k).startswith("candidate_"))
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
                        raise ValueError(f"GISE optional array {opt_key} shape mismatch")
                    setattr(self, opt_key, opt_arr)
                else:
                    setattr(self, opt_key, None)
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                if opt_mask_key in data:
                    opt_arr = np.ascontiguousarray(data[opt_mask_key], dtype=np.bool_)
                    if opt_arr.shape != cand_at.shape:
                        raise ValueError(f"GISE optional array {opt_mask_key} shape mismatch")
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
            ExitDistillationDataset(p, exit_seed_max_index=exit_seed_max_index) for p in paths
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
                    np.ascontiguousarray(np.concatenate([np.asarray(v) for v in vals], axis=0)),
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
                for s, v in zip(sources, vals, strict=False):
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
                for s, v in zip(sources, vals, strict=False):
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
                        for s, v in zip(sources, vals, strict=False)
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
                        for s, v in zip(sources, vals, strict=False)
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
                for s, v in zip(sources, vals, strict=False):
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
            self.candidate_card_masks = _pad_cand("candidate_card_masks", fill=0, dtype=np.int64)
            self.candidate_target_masks = _pad_cand(
                "candidate_target_masks", fill=0, dtype=np.int64
            )
            self.candidate_mean_pwin = _pad_cand("candidate_mean_pwin", fill=0.0, dtype=np.float32)
            self.candidate_se_pwin = _pad_cand("candidate_se_pwin", fill=0.0, dtype=np.float32)
            self.candidate_prior_logp = _pad_cand(
                "candidate_prior_logp", fill=0.0, dtype=np.float32
            )
            self.candidate_valid_mask = _pad_cand(
                "candidate_valid_mask", fill=False, dtype=np.bool_
            )
            self.candidate_play_slot = _pad_cand("candidate_play_slot", fill=-1, dtype=np.int64)
            self.candidate_disc_slot = _pad_cand("candidate_disc_slot", fill=-1, dtype=np.int64)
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
                any_present = any(getattr(s, opt_key, None) is not None for s in sources)
                setattr(
                    self,
                    opt_key,
                    _pad_cand(opt_key, fill=0.0, dtype=np.float32) if any_present else None,
                )
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                any_present = any(getattr(s, opt_mask_key, None) is not None for s in sources)
                setattr(
                    self,
                    opt_mask_key,
                    _pad_cand(opt_mask_key, fill=False, dtype=np.bool_) if any_present else None,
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
        if len(self.source_paths) == 1 and not self.balanced_sampling and weights_list is None:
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
            parts.append(np.full((int(size),), float(w) / float(size), dtype=np.float64))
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
            inv = np.asarray([1.0 / float(max(1, counts[k])) for k in keys], dtype=np.float64)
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
                torch.from_numpy(np.ascontiguousarray(chunk)).to(device=device, dtype=torch.float32)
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
            idx = rng.choice(self.size, size=bsz, replace=False, p=probs).astype(np.int64)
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
            "entity_mask": torch.from_numpy(np.ascontiguousarray(self.entity_mask[idx])).to(
                device=device, dtype=torch.bool
            ),
            "card_active": torch.from_numpy(np.ascontiguousarray(self.card_active[idx])).to(
                device=device, dtype=torch.long
            ),
            "card_min": torch.from_numpy(np.ascontiguousarray(self.card_min[idx])).to(
                device=device, dtype=torch.long
            ),
            "card_max": torch.from_numpy(np.ascontiguousarray(self.card_max[idx])).to(
                device=device, dtype=torch.long
            ),
            "card_allowed": torch.from_numpy(np.ascontiguousarray(self.card_allowed[idx])).to(
                device=device, dtype=torch.long
            ),
            "card_forced": torch.from_numpy(np.ascontiguousarray(self.card_forced[idx])).to(
                device=device, dtype=torch.long
            ),
            "play_masks": torch.from_numpy(np.ascontiguousarray(self.play_masks[idx])).to(
                device=device, dtype=torch.long
            ),
            "play_feats": torch.from_numpy(np.ascontiguousarray(self.play_feats[idx])).to(
                device=device, dtype=torch.float32
            ),
            "play_counts": torch.from_numpy(np.ascontiguousarray(self.play_counts[idx])).to(
                device=device, dtype=torch.long
            ),
            "disc_masks": torch.from_numpy(np.ascontiguousarray(self.disc_masks[idx])).to(
                device=device, dtype=torch.long
            ),
            "disc_feats": torch.from_numpy(np.ascontiguousarray(self.disc_feats[idx])).to(
                device=device, dtype=torch.float32
            ),
            "disc_counts": torch.from_numpy(np.ascontiguousarray(self.disc_counts[idx])).to(
                device=device, dtype=torch.long
            ),
            "best_action_type": torch.from_numpy(
                np.ascontiguousarray(self.best_action_type[idx])
            ).to(device=device, dtype=torch.long),
            "best_entity_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_entity_slot[idx])
            ).to(device=device, dtype=torch.long),
            "best_target_mask": torch.from_numpy(
                np.ascontiguousarray(self.best_target_mask[idx])
            ).to(device=device, dtype=torch.long),
            "best_card_mask": torch.from_numpy(np.ascontiguousarray(self.best_card_mask[idx])).to(
                device=device, dtype=torch.long
            ),
            "best_play_slot": torch.from_numpy(np.ascontiguousarray(self.best_play_slot[idx])).to(
                device=device, dtype=torch.long
            ),
            "best_disc_slot": torch.from_numpy(np.ascontiguousarray(self.best_disc_slot[idx])).to(
                device=device, dtype=torch.long
            ),
        }
        batch["groups"] = self._slice_groups(idx, device, model)  # type: ignore[assignment]
        batch["categories"] = [
            (self.categories[int(i)] if self.categories and int(i) < len(self.categories) else "")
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
                    "is_accepted": torch.from_numpy(np.ascontiguousarray(self.is_accepted[idx])).to(
                        device=device, dtype=torch.bool
                    ),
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
                    np.ascontiguousarray(self.candidate_final_score_ratio[idx])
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
                    batch[opt_key] = torch.from_numpy(np.ascontiguousarray(arr[idx])).to(
                        device=device, dtype=torch.float32
                    )
            for opt_mask_key in _GISE_OPTIONAL_MASK_KEYS:
                arr = getattr(self, opt_mask_key, None)
                if arr is not None:
                    batch[opt_mask_key] = torch.from_numpy(np.ascontiguousarray(arr[idx])).to(
                        device=device, dtype=torch.bool
                    )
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
                batch[row_key] = torch.from_numpy(np.ascontiguousarray(arr[idx])).to(
                    device=device, dtype=torch.float32
                )
        if getattr(self, "eb_fold", None) is not None:
            batch["eb_fold"] = torch.from_numpy(np.ascontiguousarray(self.eb_fold[idx])).to(
                device=device, dtype=torch.long
            )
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








