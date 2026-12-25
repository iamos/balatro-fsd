"""Phase-wise and value-bucket telemetry aggregators for online PPO."""

from __future__ import annotations

import hashlib
import math
import os
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.training.encoder import ENTITY_DIM, GLOBAL_DIM, MAX_ENTITIES
from balatro_fsd.training.token_encoder import (
    ENTITY_SLOTS,
    GROUP_DIMS,
    GROUP_DIMS_V8,
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_OFFSETS_V8,
    GROUP_MAX_SLOTS,
    GLOBAL_TOKEN_DIM,
    GLOBAL_TOKEN_DIM_V8,
    GLOBAL_TOKEN_DIM_V9,
    NUM_CAT_FIELDS,
    OBS_VERSION_V8,
    OBS_VERSION_V9,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
    encode_entity_tokens,
    group_dims_for_version,
    normalize_obs_version,
)
from balatro_fsd.training.token_model import (
    POINTER_CARD_ENTITY_SLOTS,
    POINTER_CARD_MAX_STEPS,
    POINTER_CARD_STOP_INDEX,
    POINTER_ENTITY_SEQ_LEN,
    POINTER_NUM_ACTION_TYPES,
    POINTER_NUM_CARD_ENTITIES,
    PRIV_DIM,
    SUBSET_FEAT_DIM,
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)

SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM
NUM_MACRO_ACTIONS = 36
# Flattened group offsets in the native Rust token buffer (`[hand, jokers, consumables, shop, pack]`).
GROUP_FLAT_OFFSETS: tuple[int, ...] = tuple(
    sum(GROUP_MAX_SLOTS[n] * GROUP_DIMS[n] for n in TOKEN_GROUPS[:i])
    for i in range(len(TOKEN_GROUPS) + 1)
)
GROUP_FLAT_DIM = GROUP_FLAT_OFFSETS[-1]


def group_flat_offsets_for_version(version: str = "v7") -> tuple[int, ...]:
    normalized = normalize_obs_version(version)
    return GROUP_FLAT_OFFSETS_V8 if normalized in (OBS_VERSION_V8, OBS_VERSION_V9) else GROUP_FLAT_OFFSETS


def group_flat_dim_for_version(version: str = "v7") -> int:
    normalized = normalize_obs_version(version)
    return GROUP_FLAT_DIM_V8 if normalized in (OBS_VERSION_V8, OBS_VERSION_V9) else GROUP_FLAT_DIM


def global_token_dim_for_version(version: str = "v7") -> int:
    normalized = normalize_obs_version(version)
    if normalized == OBS_VERSION_V9:
        return GLOBAL_TOKEN_DIM_V9
    if normalized == OBS_VERSION_V8:
        return GLOBAL_TOKEN_DIM_V8
    return GLOBAL_TOKEN_DIM

# Canonical phase one-hot order (matches encoder.py / Rust encoder):
# 0=blind_select, 1=selecting_hand, 2=round_eval, 3=shop, 4=pack_opening, 5=game_over.
PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)
# Teacher-head routing used by both the MLP teacher and the token policy heads:
# blind/round_eval -> blind_head, selecting_hand -> combat_head, shop -> shop_head,
# pack_opening -> pack_head, game_over/other -> action_net fallback.
PHASE_HEAD: tuple[str, ...] = (
    "blind",
    "combat",
    "blind",
    "shop",
    "pack",
    "other",
)
CRITIC_PARAM_PREFIXES: tuple[str, ...] = (
    "value_head.",
    "value_head_combat.",
    "value_head_shop.",
    "p_win_head.",
    "ante_head.",
    "critic_mlp.",
)


@dataclass
class _PhaseAgg:
    count: int = 0
    kl1_sum: float = 0.0
    kl15_sum: float = 0.0
    top1_sum: float = 0.0
    teacher_ent_sum: float = 0.0
    student_ent_sum: float = 0.0
    target_sum: float = 0.0
    target_sq_sum: float = 0.0
    pred_sum: float = 0.0
    err_sum: float = 0.0
    err_sq_sum: float = 0.0
    action_counts: dict[int, int] = field(default_factory=dict)

    def add(self, other: "_PhaseAgg") -> None:
        self.count += other.count
        self.kl1_sum += other.kl1_sum
        self.kl15_sum += other.kl15_sum
        self.top1_sum += other.top1_sum
        self.teacher_ent_sum += other.teacher_ent_sum
        self.student_ent_sum += other.student_ent_sum
        self.target_sum += other.target_sum
        self.target_sq_sum += other.target_sq_sum
        self.pred_sum += other.pred_sum
        self.err_sum += other.err_sum
        self.err_sq_sum += other.err_sq_sum
        for k, v in other.action_counts.items():
            self.action_counts[k] = self.action_counts.get(k, 0) + v

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "kl1_sum": self.kl1_sum,
            "kl15_sum": self.kl15_sum,
            "top1_sum": self.top1_sum,
            "teacher_ent_sum": self.teacher_ent_sum,
            "student_ent_sum": self.student_ent_sum,
            "target_sum": self.target_sum,
            "target_sq_sum": self.target_sq_sum,
            "pred_sum": self.pred_sum,
            "err_sum": self.err_sum,
            "err_sq_sum": self.err_sq_sum,
            "action_counts": {str(k): v for k, v in sorted(self.action_counts.items())},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_PhaseAgg":
        agg = cls()
        for key in (
            "count",
            "kl1_sum",
            "kl15_sum",
            "top1_sum",
            "teacher_ent_sum",
            "student_ent_sum",
            "target_sum",
            "target_sq_sum",
            "pred_sum",
            "err_sum",
            "err_sq_sum",
        ):
            if key in d:
                setattr(agg, key, int(d[key]) if key == "count" else float(d[key]))
        for k, v in (d.get("action_counts") or {}).items():
            agg.action_counts[int(k)] = int(v)
        return agg


class PhaseMetrics:
    """Phase-wise masked teacher metrics and critic value metrics.

    All value targets/predictions are accumulated in normalized value units;
    ``metrics(value_std=...)`` also reports raw MSE.
    """

    def __init__(self) -> None:
        self.phases: dict[str, _PhaseAgg] = {}

    def update(
        self,
        phase_idx: int,
        *,
        kl1: float,
        kl15: float,
        top1: float,
        teacher_ent: float,
        student_ent: float,
        target_value: float,
        pred_value: float,
        action: int | None = None,
    ) -> None:
        name = PHASE_NAMES[phase_idx] if 0 <= phase_idx < len(PHASE_NAMES) else f"phase_{phase_idx}"
        agg = self.phases.setdefault(name, _PhaseAgg())
        agg.count += 1
        agg.kl1_sum += float(kl1)
        agg.kl15_sum += float(kl15)
        agg.top1_sum += float(top1)
        agg.teacher_ent_sum += float(teacher_ent)
        agg.student_ent_sum += float(student_ent)
        target = float(target_value)
        pred = float(pred_value)
        err = target - pred
        agg.target_sum += target
        agg.target_sq_sum += target * target
        agg.pred_sum += pred
        agg.err_sum += err
        agg.err_sq_sum += err * err
        if action is not None:
            agg.action_counts[int(action)] = agg.action_counts.get(int(action), 0) + 1

    def update_batch(
        self,
        phase_idx: Any,
        *,
        kl1: Any,
        kl15: Any,
        top1: Any,
        teacher_ent: Any,
        student_ent: Any,
        target_value: Any,
        pred_value: Any,
        actions: Any | None = None,
    ) -> None:
        """Vectorized batch accumulation (numerically equivalent to per-row ``update``)."""
        pi = np.asarray(phase_idx, dtype=np.int64).reshape(-1)
        n = int(pi.shape[0])
        if n == 0:
            return
        kl1_a = np.asarray(kl1, dtype=np.float64).reshape(-1)
        kl15_a = np.asarray(kl15, dtype=np.float64).reshape(-1)
        top1_a = np.asarray(top1, dtype=np.float64).reshape(-1)
        te_a = np.asarray(teacher_ent, dtype=np.float64).reshape(-1)
        se_a = np.asarray(student_ent, dtype=np.float64).reshape(-1)
        tgt_a = np.asarray(target_value, dtype=np.float64).reshape(-1)
        pred_a = np.asarray(pred_value, dtype=np.float64).reshape(-1)
        err_a = tgt_a - pred_a
        tgt_sq = tgt_a * tgt_a
        err_sq = err_a * err_a
        act_a = (
            np.asarray(actions, dtype=np.int64).reshape(-1)
            if actions is not None
            else None
        )
        for p_val in np.unique(pi):
            mask = pi == p_val
            p_int = int(p_val)
            name = PHASE_NAMES[p_int] if 0 <= p_int < len(PHASE_NAMES) else f"phase_{p_int}"
            agg = self.phases.setdefault(name, _PhaseAgg())
            agg.count += int(mask.sum())
            agg.kl1_sum += float(kl1_a[mask].sum(dtype=np.float64))
            agg.kl15_sum += float(kl15_a[mask].sum(dtype=np.float64))
            agg.top1_sum += float(top1_a[mask].sum(dtype=np.float64))
            agg.teacher_ent_sum += float(te_a[mask].sum(dtype=np.float64))
            agg.student_ent_sum += float(se_a[mask].sum(dtype=np.float64))
            agg.target_sum += float(tgt_a[mask].sum(dtype=np.float64))
            agg.target_sq_sum += float(tgt_sq[mask].sum(dtype=np.float64))
            agg.pred_sum += float(pred_a[mask].sum(dtype=np.float64))
            agg.err_sum += float(err_a[mask].sum(dtype=np.float64))
            agg.err_sq_sum += float(err_sq[mask].sum(dtype=np.float64))
            if act_a is not None:
                act_m = act_a[mask]
                if act_m.size:
                    # Actions are small non-negative macro IDs (0..35) in practice;
                    # bincount handles them without Python row loops. Preserve negative
                    # legacy values via a compact unique fallback.
                    if int(act_m.min()) < 0:
                        vals, counts = np.unique(act_m, return_counts=True)
                        pairs = zip(vals.tolist(), counts.tolist())
                    else:
                        bc = np.bincount(act_m)
                        nz = np.nonzero(bc)[0]
                        pairs = ((int(v), int(bc[v])) for v in nz)
                    for a_val, c_val in pairs:
                        key = int(a_val)
                        agg.action_counts[key] = agg.action_counts.get(key, 0) + int(c_val)

    def merge_state(self, state: dict[str, Any]) -> None:
        for name, raw in (state.get("phases") or state).items():
            if name in ("overall", "per_phase", "phase_macro"):
                continue
            if not isinstance(raw, dict) or "count" not in raw:
                continue
            self.phases.setdefault(str(name), _PhaseAgg()).add(_PhaseAgg.from_dict(raw))

    def to_state(self) -> dict[str, Any]:
        return {"phases": {name: agg.to_dict() for name, agg in sorted(self.phases.items())}}

    def from_state(self, state: dict[str, Any]) -> None:
        self.phases.clear()
        self.merge_state(state)

    @classmethod
    def from_state_obj(cls, state: dict[str, Any]) -> "PhaseMetrics":
        obj = cls()
        obj.merge_state(state)
        return obj

    @staticmethod
    def _summarize(
        agg: _PhaseAgg,
        total: int,
        *,
        value_std: float = 1.0,
    ) -> dict[str, Any]:
        n = max(1, agg.count)
        target_mean = agg.target_sum / n
        target_var = max(0.0, agg.target_sq_sum / n - target_mean * target_mean)
        err_mean = agg.err_sum / n
        err_var = max(0.0, agg.err_sq_sum / n - err_mean * err_mean)
        value_mse_norm = agg.err_sq_sum / n
        ev = 1.0 - (err_var / target_var) if target_var > 1e-12 else 0.0
        return {
            "count": agg.count,
            "share": round(agg.count / max(1, total), 6),
            "kl_t1": round(agg.kl1_sum / n, 6),
            "kl_t15": round(agg.kl15_sum / n, 6),
            "top1_match": round(agg.top1_sum / n, 6),
            "teacher_entropy": round(agg.teacher_ent_sum / n, 6),
            "student_entropy": round(agg.student_ent_sum / n, 6),
            "value_mse_norm": round(value_mse_norm, 6),
            "value_mse_raw": round(value_mse_norm * (float(value_std) ** 2), 6),
            "value_mse_rmse_norm": round(math.sqrt(max(0.0, value_mse_norm)), 6),
            "value_ev": round(ev, 6),
            "target_mean_norm": round(target_mean, 6),
            "pred_mean_norm": round(agg.pred_sum / n, 6),
            "action_counts": {str(k): v for k, v in sorted(agg.action_counts.items())},
        }

    def metrics(self, *, value_std: float = 1.0) -> dict[str, Any]:
        overall = _PhaseAgg()
        for agg in self.phases.values():
            overall.add(agg)
        total = overall.count
        per_phase = {
            name: self._summarize(agg, total, value_std=value_std)
            for name, agg in sorted(self.phases.items())
            if agg.count > 0
        }
        macro_keys = (
            "kl_t1",
            "kl_t15",
            "top1_match",
            "teacher_entropy",
            "student_entropy",
            "value_mse_norm",
            "value_mse_raw",
            "value_ev",
        )
        macro: dict[str, Any] = {}
        if per_phase:
            for key in macro_keys:
                macro[key] = round(
                    sum(float(v[key]) for v in per_phase.values()) / len(per_phase), 6
                )
        return {
            "overall": self._summarize(overall, total, value_std=value_std),
            "per_phase": per_phase,
            "phase_macro": macro,
        }


ANTE_BUCKET_ORDER: tuple[str, ...] = tuple(str(a) for a in range(1, 10)) + ("10+",)
MONEY_BUCKET_ORDER: tuple[str, ...] = ("<5", "5-12", "12-25", "25-50", ">=50")


def ante_bucket_label(ante: float) -> str:
    a = int(round(float(ante)))
    return str(a) if a < 10 else "10+"


def money_bucket_label(dollars: float) -> str:
    d = float(dollars)
    if d < 5.0:
        return "<5"
    if d < 12.0:
        return "5-12"
    if d < 25.0:
        return "12-25"
    if d < 50.0:
        return "25-50"
    return ">=50"


@dataclass
class _ValueAgg:
    count: int = 0
    target_sum: float = 0.0
    target_sq_sum: float = 0.0
    pred_sum: float = 0.0
    err_sum: float = 0.0
    err_sq_sum: float = 0.0

    def add(self, target: float, pred: float) -> None:
        target = float(target)
        pred = float(pred)
        err = target - pred
        self.count += 1
        self.target_sum += target
        self.target_sq_sum += target * target
        self.pred_sum += pred
        self.err_sum += err
        self.err_sq_sum += err * err

    def merge(self, other: "_ValueAgg") -> None:
        self.count += other.count
        self.target_sum += other.target_sum
        self.target_sq_sum += other.target_sq_sum
        self.pred_sum += other.pred_sum
        self.err_sum += other.err_sum
        self.err_sq_sum += other.err_sq_sum

    def to_dict(self) -> dict[str, float]:
        return {
            "count": self.count,
            "target_sum": self.target_sum,
            "target_sq_sum": self.target_sq_sum,
            "pred_sum": self.pred_sum,
            "err_sum": self.err_sum,
            "err_sq_sum": self.err_sq_sum,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_ValueAgg":
        agg = cls()
        agg.count = int(d.get("count", 0))
        agg.target_sum = float(d.get("target_sum", 0.0))
        agg.target_sq_sum = float(d.get("target_sq_sum", 0.0))
        agg.pred_sum = float(d.get("pred_sum", 0.0))
        agg.err_sum = float(d.get("err_sum", 0.0))
        agg.err_sq_sum = float(d.get("err_sq_sum", 0.0))
        return agg

    def summarize(self, *, value_std: float = 1.0) -> dict[str, Any]:
        n = max(1, self.count)
        target_mean = self.target_sum / n
        target_var = max(0.0, self.target_sq_sum / n - target_mean * target_mean)
        err_mean = self.err_sum / n
        err_var = max(0.0, self.err_sq_sum / n - err_mean * err_mean)
        mse_norm = self.err_sq_sum / n
        ev = 1.0 - (err_var / target_var) if target_var > 1e-12 else 0.0
        return {
            "count": self.count,
            "value_ev": round(ev, 6),
            "value_mse_norm": round(mse_norm, 6),
            "value_mse_raw": round(mse_norm * (float(value_std) ** 2), 6),
            "target_mean_norm": round(target_mean, 6),
            "pred_mean_norm": round(self.pred_sum / n, 6),
        }


class ValueBucketMetrics:
    """EV by ante, money bucket, and (ante x money) cell for critic diagnostics."""

    def __init__(self) -> None:
        self.by_ante: dict[str, _ValueAgg] = {}
        self.by_money: dict[str, _ValueAgg] = {}
        self.by_cell: dict[str, _ValueAgg] = {}

    def update(self, ante: float, dollars: float, *, target_value: float, pred_value: float) -> None:
        a = ante_bucket_label(ante)
        m = money_bucket_label(dollars)
        cell = f"{a}|{m}"
        for table, key in ((self.by_ante, a), (self.by_money, m), (self.by_cell, cell)):
            table.setdefault(key, _ValueAgg()).add(target_value, pred_value)

    def update_batch(
        self,
        ante: Any,
        dollars: Any,
        *,
        target_value: Any,
        pred_value: Any,
    ) -> None:
        """Vectorized bucket accumulation equivalent to per-row ``update``."""
        ante_a = np.asarray(ante, dtype=np.float64).reshape(-1)
        dollars_a = np.asarray(dollars, dtype=np.float64).reshape(-1)
        tgt_a = np.asarray(target_value, dtype=np.float64).reshape(-1)
        pred_a = np.asarray(pred_value, dtype=np.float64).reshape(-1)
        n = int(tgt_a.shape[0])
        if n == 0:
            return
        # Match Python's built-in round (banker's rounding) via np.rint.
        ante_int = np.rint(ante_a).astype(np.int64)
        if np.any(ante_int < 0):
            # Preserve exact legacy labels for pathological negative antes.
            for i in range(n):
                self.update(
                    float(ante_a[i]),
                    float(dollars_a[i]),
                    target_value=float(tgt_a[i]),
                    pred_value=float(pred_a[i]),
                )
            return
        ante_cat = np.where(ante_int < 10, ante_int, 10).astype(np.int64)
        money_idx = np.searchsorted(
            np.asarray([5.0, 12.0, 25.0, 50.0], dtype=np.float64),
            dollars_a,
            side="right",
        ).astype(np.int64)
        err_a = tgt_a - pred_a
        tgt_sq = tgt_a * tgt_a
        err_sq = err_a * err_a
        ante_labels = [str(i) for i in range(10)] + ["10+"]

        def _accumulate(table: dict[str, _ValueAgg], keys: np.ndarray, labels: list[str]) -> None:
            if keys.size == 0:
                return
            nb = len(labels)
            counts = np.bincount(keys, minlength=nb)
            t_sum = np.bincount(keys, weights=tgt_a, minlength=nb)
            t_sq = np.bincount(keys, weights=tgt_sq, minlength=nb)
            p_sum = np.bincount(keys, weights=pred_a, minlength=nb)
            e_sum = np.bincount(keys, weights=err_a, minlength=nb)
            e_sq = np.bincount(keys, weights=err_sq, minlength=nb)
            for idx in np.nonzero(counts)[0].tolist():
                label = labels[idx]
                agg = table.setdefault(label, _ValueAgg())
                agg.count += int(counts[idx])
                agg.target_sum += float(t_sum[idx])
                agg.target_sq_sum += float(t_sq[idx])
                agg.pred_sum += float(p_sum[idx])
                agg.err_sum += float(e_sum[idx])
                agg.err_sq_sum += float(e_sq[idx])

        _accumulate(self.by_ante, ante_cat, ante_labels)
        _accumulate(self.by_money, money_idx, list(MONEY_BUCKET_ORDER))
        cell_keys = ante_cat * len(MONEY_BUCKET_ORDER) + money_idx
        cell_labels = [
            f"{ante_labels[a]}|{m}"
            for a in range(len(ante_labels))
            for m in MONEY_BUCKET_ORDER
        ]
        _accumulate(self.by_cell, cell_keys, cell_labels)

    def merge_state(self, state: dict[str, Any]) -> None:
        for name, table in (
            ("by_ante", self.by_ante),
            ("by_money", self.by_money),
            ("by_cell", self.by_cell),
        ):
            raw = (state or {}).get(name) or {}
            for key, entry in raw.items():
                if isinstance(entry, dict):
                    table.setdefault(str(key), _ValueAgg()).merge(_ValueAgg.from_dict(entry))

    def to_state(self) -> dict[str, Any]:
        return {
            "by_ante": {k: v.to_dict() for k, v in sorted(self.by_ante.items())},
            "by_money": {k: v.to_dict() for k, v in sorted(self.by_money.items())},
            "by_cell": {k: v.to_dict() for k, v in sorted(self.by_cell.items())},
        }

    def metrics(
        self,
        *,
        value_std: float = 1.0,
        min_cell_count: int = 100,
    ) -> dict[str, Any]:
        by_ante = {
            k: self.by_ante[k].summarize(value_std=value_std)
            for k in ANTE_BUCKET_ORDER
            if k in self.by_ante and self.by_ante[k].count > 0
        }
        by_money = {
            k: self.by_money[k].summarize(value_std=value_std)
            for k in MONEY_BUCKET_ORDER
            if k in self.by_money and self.by_money[k].count > 0
        }
        by_cell = {}
        weighted_sum = 0.0
        weighted_count = 0
        for key in sorted(self.by_cell):
            agg = self.by_cell[key]
            if agg.count <= 0:
                continue
            summary = agg.summarize(value_std=value_std)
            by_cell[key] = summary
            if agg.count >= int(min_cell_count):
                weighted_sum += float(summary["value_ev"]) * agg.count
                weighted_count += agg.count
        return {
            "by_ante": by_ante,
            "by_money": by_money,
            "by_cell": by_cell,
            "cell_weighted_ev": {
                "ev": round(weighted_sum / weighted_count, 6) if weighted_count else 0.0,
                "rows": weighted_count,
                "min_cell_count": int(min_cell_count),
            },
        }

