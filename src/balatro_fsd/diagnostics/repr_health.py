"""Evaluation-time representation/readout health & missed-oneshot audit utilities.

Designed for zero training-loop overhead: run only during segment evaluations.
Handles missing/renamed head modules defensively so future Multi-Query Pooling
or Combat/Shop separated heads remain compatible.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections import defaultdict
from typing import Any

# Pointer action IDs matching crates/balatro-core/src/pointer.rs
_PTR_PLAY = 3
_PTR_DISCARD = 4
_PTR_SELL_JOKER = 13

# Public phase one-hot order: crates/balatro-core/src/encoder.rs `encode_global_feats`
# `g[0..5]` and scripts/eval_token_transformer.py `pm_phase_names`.
SELL_JOKER_PHASE_NAMES: tuple[str, ...] = (
    "blind_select",
    "selecting_hand",
    "round_eval",
    "shop",
    "pack_opening",
    "game_over",
)

# Public global token feature indices (crates/balatro-core/src/encoder.rs):
#   g[6] = min(ante / 8.0, 1.5)          -> decode round(g[6] * 8), capped at 12
#   g[9] = clamp(dollars / 25.0, -0.5, 2.0) -> decode round(g[9] * 25), saturated at 50
# No privileged state is read for cSell telemetry.
GLOBAL_ANTE_FEAT_INDEX = 6
GLOBAL_ANTE_SCALE = 8.0
GLOBAL_ANTE_MAX_DECODABLE = 12
GLOBAL_DOLLARS_FEAT_INDEX = 9
GLOBAL_DOLLARS_SCALE = 25.0
GLOBAL_DOLLARS_MIN_DECODABLE = -12.5
GLOBAL_DOLLARS_MAX_DECODABLE = 50.0
# Boss context token feature indices (src/balatro_fsd/training/token_encoder.py
# `_encode_boss_context`): feats[56] = blind.is_boss, feats[57] = blind.disabled.
BOSS_TOKEN_IS_BOSS_FEAT_INDEX = 56
# Public jokers token group sticker features (src/balatro_fsd/training/token_encoder.py
# `_encode_joker` and crates/balatro-core/src/token_encoder.rs `encode_joker`):
#   feats[7] = eternal, feats[8] = perishable, feats[9] = rental,
#   feats[10] = clamp(perish_tally / 5.0, 0, 1)
# Pointer entity tokens use absolute token indices (crates/balatro-core/src/pointer.rs):
# jokers tokens 17..=26 map 1:1 to jokers group slots 0..=9 (token 0 is GLOBAL and
# hand tokens occupy 1..=16). Public state only; no privileged fields are read.
JOKER_POINTER_TOKEN_START = 17
JOKER_POINTER_MAX_SLOTS = 10
JOKER_ETERNAL_FEAT_INDEX = 7
JOKER_PERISHABLE_FEAT_INDEX = 8
JOKER_RENTAL_FEAT_INDEX = 9
JOKER_PERISH_TALLY_FEAT_INDEX = 10
JOKER_STICKER_FLAG_THRESHOLD = 0.5
JOKER_PERISH_TALLY_SCALE = 5.0
JOKER_PERISH_TALLY_MAX_DECODABLE = 5
# Per-row sold-joker flag column order returned by extract_csell_public_metadata.
SOLD_JOKER_FLAG_ORDER: tuple[str, ...] = ("eternal", "perishable", "rental")
# Mutually exclusive primary class schema for a sold joker:
#   normal / rental / perishable / eternal = exactly 0 or 1 public sticker flag
#   multiple = 2+ sticker flags on the same sold joker (overlap kept explicit)
#   unknown = metadata unavailable / invalid / padded slot (never assumed normal)
SOLD_JOKER_CLASS_NAMES: tuple[str, ...] = (
    "normal",
    "rental",
    "perishable",
    "eternal",
    "multiple",
    "unknown",
)
# Independent per-flag event totals (each flag true counts independently; a joker
# with multiple flags contributes to each matching flag, so totals may overlap).
SOLD_JOKER_FLAG_COUNT_NAMES: tuple[str, ...] = (
    "eternal",
    "perishable",
    "rental",
    "no_sticker",
    "unknown",
)
SOLD_JOKER_PERISH_TALLY_BUCKETS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "unknown",
)

_ANTE_BUCKETS: tuple[str, ...] = ("1-3", "4-5", "6-7", "8+", "unknown")
_BLIND_BUCKETS: tuple[str, ...] = ("normal", "boss", "unknown")
_HANDS_LEFT_BUCKETS: tuple[str, ...] = ("hl1", "hl_gt1", "unknown")
_OUTCOME_BUCKETS: tuple[str, ...] = ("won", "lost", "unknown")
_DOLLAR_BUCKETS: tuple[str, ...] = (
    "<0",
    "0",
    "1-4",
    "5-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50+",
    "unknown",
)


def _optional_row_int(arr: Any, row: int) -> int | None:
    """Return a finite rounded int from an optional per-row array, else None."""
    if arr is None:
        return None
    try:
        if row < 0 or row >= len(arr):
            return None
        val = float(arr[row])
    except (TypeError, ValueError, IndexError):
        return None
    if not math.isfinite(val):
        return None
    return int(round(val))


def _optional_row_bool(arr: Any, row: int) -> bool | None:
    if arr is None:
        return None
    try:
        if row < 0 or row >= len(arr):
            return None
        return bool(arr[row])
    except (TypeError, ValueError, IndexError):
        return None


def _sold_joker_row_metadata(
    valid_arr: Any,
    flags_arr: Any,
    tally_arr: Any,
    row: int,
) -> dict[str, Any]:
    """Extract per-row public sticker metadata for a sold joker event.

    Missing/malformed metadata is never assumed ``normal``: it is recorded as
    invalid so the breakdown classifies the event as ``unknown``.
    """
    out = {
        "sold_joker_valid": False,
        "sold_joker_eternal": False,
        "sold_joker_perishable": False,
        "sold_joker_rental": False,
        "sold_joker_perish_tally": None,
    }
    if flags_arr is None:
        return out
    valid: bool | None = True
    if valid_arr is not None:
        valid = _optional_row_bool(valid_arr, row)
    if valid is not True:
        return out
    try:
        if row < 0 or row >= len(flags_arr):
            return out
        row_flags = flags_arr[row]
        vals = [float(row_flags[i]) for i in range(len(SOLD_JOKER_FLAG_ORDER))]
    except (TypeError, ValueError, IndexError):
        return out
    if not all(math.isfinite(v) for v in vals):
        return out
    tally = _optional_row_int(tally_arr, row)
    out["sold_joker_valid"] = True
    out["sold_joker_eternal"] = vals[0] >= JOKER_STICKER_FLAG_THRESHOLD
    out["sold_joker_perishable"] = vals[1] >= JOKER_STICKER_FLAG_THRESHOLD
    out["sold_joker_rental"] = vals[2] >= JOKER_STICKER_FLAG_THRESHOLD
    out["sold_joker_perish_tally"] = tally if tally is not None and tally >= 0 else None
    return out


def _sold_joker_primary_class(ev: dict[str, Any]) -> str:
    """Mutually exclusive public-sticker class for one sold-joker event."""
    if not bool(ev.get("sold_joker_valid", False)):
        return "unknown"
    et = bool(ev.get("sold_joker_eternal", False))
    pe = bool(ev.get("sold_joker_perishable", False))
    re = bool(ev.get("sold_joker_rental", False))
    n = int(et) + int(pe) + int(re)
    if n == 0:
        return "normal"
    if n == 1:
        if et:
            return "eternal"
        if pe:
            return "perishable"
        return "rental"
    return "multiple"


def _event_run_metrics(
    events: int, runs: int, total_events: int
) -> dict[str, Any]:
    share = round(float(events) / float(total_events), 4) if total_events > 0 else 0.0
    share_pct = (
        round(100.0 * float(events) / float(total_events), 2)
        if total_events > 0
        else 0.0
    )
    return {
        "events": int(events),
        "runs": int(runs),
        "share": share,
        "share_pct": share_pct,
    }


def _dollar_summary_from_values(
    values: list[float],
    total_events: int,
    buckets: dict[str, int],
) -> dict[str, Any]:
    sorted_dollars = sorted(values)
    n_dollars = len(sorted_dollars)
    return {
        "count": int(n_dollars),
        "missing_count": int(int(total_events) - n_dollars),
        "sum": round(sum(sorted_dollars), 6) if n_dollars else 0.0,
        "mean": round(sum(sorted_dollars) / n_dollars, 6) if n_dollars else None,
        "median": (
            round(
                sorted_dollars[n_dollars // 2]
                if n_dollars % 2
                else 0.5
                * (
                    sorted_dollars[n_dollars // 2 - 1]
                    + sorted_dollars[n_dollars // 2]
                ),
                6,
            )
            if n_dollars
            else None
        ),
        "p10": round(_percentile(sorted_dollars, 0.10), 6) if n_dollars else None,
        "p90": round(_percentile(sorted_dollars, 0.90), 6) if n_dollars else None,
        "min": round(sorted_dollars[0], 6) if n_dollars else None,
        "max": round(sorted_dollars[-1], 6) if n_dollars else None,
        "buckets": {k: int(v) for k, v in buckets.items()},
    }


def _ante_bucket(ante: int | None) -> str:
    if ante is None or ante < 1:
        return "unknown"
    if ante <= 3:
        return "1-3"
    if ante <= 5:
        return "4-5"
    if ante <= 7:
        return "6-7"
    return "8+"


def _dollar_bucket(dollars: int | None) -> str:
    if dollars is None:
        return "unknown"
    if dollars < 0:
        return "<0"
    if dollars == 0:
        return "0"
    if dollars <= 4:
        return "1-4"
    if dollars <= 9:
        return "5-9"
    if dollars <= 19:
        return "10-19"
    if dollars <= 29:
        return "20-29"
    if dollars <= 39:
        return "30-39"
    if dollars <= 49:
        return "40-49"
    return "50+"


def _percentile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    return float(sorted_vals[lo]) + (float(sorted_vals[hi]) - float(sorted_vals[lo])) * frac


def _extract_sold_joker_sticker_metadata(
    group_feats_np: Any,
    k: int,
    *,
    jokers_group_offset: int,
    jokers_group_dim: int,
    entity_slots_np: Any,
    token_pad_np: Any,
) -> tuple[Any, Any, Any]:
    """Decode public jokers-group sticker metadata for the sold joker slot.

    Returns ``(valid_np, flags_np, perish_tally_np)`` or ``(None, None, None)``
    when the public jokers layout/entity slots are unavailable or malformed.
    ``flags_np`` columns follow ``SOLD_JOKER_FLAG_ORDER`` (eternal, perishable,
    rental). ``perish_tally_np`` is ``-1`` when unavailable/invalid.
    """
    if (
        k <= 0
        or entity_slots_np is None
        or group_feats_np is None
        or getattr(group_feats_np, "ndim", 0) != 2
        or int(jokers_group_offset) < 0
        or int(jokers_group_dim) <= JOKER_PERISH_TALLY_FEAT_INDEX
    ):
        return None, None, None
    jg_off = int(jokers_group_offset)
    jg_dim = int(jokers_group_dim)
    needed_cols = jg_off + JOKER_POINTER_MAX_SLOTS * jg_dim
    if int(group_feats_np.shape[1]) < needed_cols:
        return None, None, None
    try:
        import numpy as np

        slots_raw = np.asarray(entity_slots_np, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None, None, None
    if slots_raw.shape[0] < k:
        return None, None, None
    raw_slots = slots_raw[:k]
    finite = np.isfinite(raw_slots)
    slots_i = np.where(finite, np.rint(raw_slots), -1.0).astype(np.int64)
    in_range = (
        finite
        & (slots_i >= JOKER_POINTER_TOKEN_START)
        & (slots_i < JOKER_POINTER_TOKEN_START + JOKER_POINTER_MAX_SLOTS)
        & (np.abs(raw_slots - slots_i.astype(np.float64)) < 1e-6)
    )
    valid = in_range.copy()
    if token_pad_np is not None:
        try:
            pad_arr = np.asarray(token_pad_np)
        except (TypeError, ValueError):
            pad_arr = None
        if (
            pad_arr is not None
            and pad_arr.ndim == 2
            and int(pad_arr.shape[0]) >= k
            and int(pad_arr.shape[1]) >= JOKER_POINTER_TOKEN_START + JOKER_POINTER_MAX_SLOTS
        ):
            row_idx = np.arange(k)
            safe_tok = np.where(in_range, slots_i, 0)
            valid &= ~pad_arr[row_idx, safe_tok].astype(bool)
    safe_slots = np.where(in_range, slots_i, JOKER_POINTER_TOKEN_START)
    joker_slot = safe_slots - JOKER_POINTER_TOKEN_START
    base = jg_off + joker_slot * jg_dim
    row_idx = np.arange(k)
    g2 = group_feats_np[:k]
    f_eternal = g2[row_idx, base + JOKER_ETERNAL_FEAT_INDEX].astype(np.float64)
    f_perishable = g2[row_idx, base + JOKER_PERISHABLE_FEAT_INDEX].astype(np.float64)
    f_rental = g2[row_idx, base + JOKER_RENTAL_FEAT_INDEX].astype(np.float64)
    f_tally = g2[row_idx, base + JOKER_PERISH_TALLY_FEAT_INDEX].astype(np.float64)
    valid &= np.isfinite(f_eternal) & np.isfinite(f_perishable) & np.isfinite(f_rental)
    thresh = float(JOKER_STICKER_FLAG_THRESHOLD)
    flags = np.zeros((k, len(SOLD_JOKER_FLAG_ORDER)), dtype=bool)
    flags[:, 0] = valid & (f_eternal >= thresh)
    flags[:, 1] = valid & (f_perishable >= thresh)
    flags[:, 2] = valid & (f_rental >= thresh)
    tally_vals = np.rint(
        np.clip(f_tally, 0.0, 1.0) * float(JOKER_PERISH_TALLY_SCALE)
    ).astype(np.int64)
    tally_vals = np.clip(
        tally_vals, 0, int(JOKER_PERISH_TALLY_MAX_DECODABLE)
    ).astype(np.int64)
    tally = np.where(
        valid & np.isfinite(f_tally),
        tally_vals,
        np.full((k,), -1, dtype=np.int64),
    )
    return valid, flags, tally


def extract_csell_public_metadata(
    global_feats_np: Any,
    group_feats_np: Any,
    n_rows: int,
    *,
    boss_group_offset: int,
    jokers_group_offset: int = -1,
    jokers_group_dim: int = 0,
    entity_slots_np: Any = None,
    token_pad_np: Any = None,
) -> dict[str, Any]:
    """Decode public ante/dollars/boss/sticker flags from token buffers for cSell telemetry.

    Returns numpy arrays (or ``None`` when a feature group is unavailable) suitable
    for ``MissedOneshotTracker.record_batch`` optional keyword arguments. Only public
    token features are decoded (see module-level feature index constants). Sold-joker
    sticker metadata is decoded from the public ``jokers`` token group at the pointer
    entity slot chosen for the SellJoker action; no joker names or privileged state
    are inspected.
    """
    import numpy as np

    k = max(0, int(n_rows))
    g = global_feats_np[:k]
    ante_np = np.rint(
        g[:, GLOBAL_ANTE_FEAT_INDEX].astype(np.float64) * GLOBAL_ANTE_SCALE
    )
    ante_np = np.clip(ante_np, 0.0, float(GLOBAL_ANTE_MAX_DECODABLE)).astype(np.int64)
    dollars_np = np.rint(
        g[:, GLOBAL_DOLLARS_FEAT_INDEX].astype(np.float64) * GLOBAL_DOLLARS_SCALE
    )
    dollars_np = np.clip(
        dollars_np,
        float(GLOBAL_DOLLARS_MIN_DECODABLE),
        float(GLOBAL_DOLLARS_MAX_DECODABLE),
    ).astype(np.int64)
    is_boss_blind_np = None
    if (
        group_feats_np is not None
        and int(boss_group_offset) >= 0
        and k > 0
        and getattr(group_feats_np, "ndim", 0) == 2
    ):
        boss_off = int(boss_group_offset) + BOSS_TOKEN_IS_BOSS_FEAT_INDEX
        if 0 <= boss_off < int(group_feats_np.shape[1]):
            is_boss_blind_np = group_feats_np[:k, boss_off] >= 0.5
    (
        sold_joker_valid_np,
        sold_joker_flags_np,
        sold_joker_perish_tally_np,
    ) = _extract_sold_joker_sticker_metadata(
        group_feats_np,
        k,
        jokers_group_offset=int(jokers_group_offset),
        jokers_group_dim=int(jokers_group_dim),
        entity_slots_np=entity_slots_np,
        token_pad_np=token_pad_np,
    )
    return {
        "ante_np": ante_np,
        "dollars_np": dollars_np,
        "is_boss_blind_np": is_boss_blind_np,
        "sold_joker_valid_np": sold_joker_valid_np,
        "sold_joker_flags_np": sold_joker_flags_np,
        "sold_joker_perish_tally_np": sold_joker_perish_tally_np,
    }


def svd_effective_rank(mat: Any) -> dict[str, Any]:
    """Compute centered/uncentered SVD Effective Rank and 90%/95% energy dims."""
    import torch

    x = mat.detach().float()
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        return {
            "n_samples": 0,
            "dim": int(x.shape[1]) if x.ndim == 2 else 0,
            "eff_rank_ctr": 0.0,
            "eff_rank_unctr": 0.0,
            "e90": 0,
            "e95": 0,
        }
    n, d = int(x.shape[0]), int(x.shape[1])
    if n < 2:
        return {
            "n_samples": n,
            "dim": d,
            "eff_rank_ctr": 0.0,
            "eff_rank_unctr": 1.0,
            "e90": 1,
            "e95": 1,
        }
    # Compute SVD on CPU fp32 to avoid MPS driver stalls and keep exact numerical stability.
    x_cpu = x.cpu()
    xc = x_cpu - x_cpu.mean(dim=0, keepdim=True)
    s_unctr = torch.linalg.svdvals(x_cpu).clamp(min=0.0)
    s_ctr = torch.linalg.svdvals(xc).clamp(min=0.0)
    # Relative floor suppresses float32 centering noise on large-magnitude constant matrices.
    rel_tol = max(1e-12, float(x_cpu.abs().max().item()) * 1e-6)
    s_ctr_tol = rel_tol * max(n, d)

    def _er(s: torch.Tensor, min_total: float = 1e-12) -> float:
        total = s.sum()
        if float(total.item()) <= min_total:
            return 0.0
        p = s / (total + 1e-12)
        ent = -(p * torch.log(p + 1e-12)).sum()
        return float(torch.exp(ent).item())

    def _energy_dims(
        s: torch.Tensor, thresh: float, min_total: float = 1e-12
    ) -> int:
        e = s * s
        total = e.sum()
        if float(total.item()) <= min_total:
            return 0
        cum = torch.cumsum(e, dim=0) / (total + 1e-12)
        return int((cum < thresh).sum().item()) + 1

    return {
        "n_samples": n,
        "dim": d,
        "eff_rank_ctr": round(_er(s_ctr, min_total=s_ctr_tol), 2),
        "eff_rank_unctr": round(_er(s_unctr), 2),
        "e90": _energy_dims(s_ctr, 0.90, min_total=s_ctr_tol * s_ctr_tol),
        "e95": _energy_dims(s_ctr, 0.95, min_total=s_ctr_tol * s_ctr_tol),
    }


def _find_first_module(model: Any, names: tuple[str, ...]) -> Any | None:
    for name in names:
        mod = getattr(model, name, None)
        if mod is not None and hasattr(mod, "register_forward_pre_hook"):
            return mod
    return None


class ReprHealthCollector:
    """Single-pass activation health collector (max 512 Blind + 512 Shop/Pack states)."""

    def __init__(
        self,
        model: Any,
        *,
        max_blind: int = 512,
        max_shop: int = 512,
    ) -> None:
        self.max_blind = max(0, int(max_blind))
        self.max_shop = max(0, int(max_shop))
        self.n_blind = 0
        self.n_shop = 0
        self._blind_cls: list[Any] = []
        self._shop_cls: list[Any] = []
        self._blind_pool: list[Any] = []
        self._shop_pool: list[Any] = []
        self._pol_in: list[Any] = []
        self._val_in: list[Any] = []
        self._query_ro: list[Any] = []
        self._layer_cls: dict[int, list[Any]] = {}
        self._ffn_abs_sum: dict[int, Any] = {}
        self._ffn_tok_cnt: dict[int, int] = {}
        self._tmp_hook: dict[str, Any] = {}
        self._hooks: list[Any] = []
        self._probe_s = 0.0

        encoder = getattr(model, "encoder", None)
        enc_layers = getattr(encoder, "layers", None) if encoder is not None else None
        if enc_layers is not None:
            for li, layer in enumerate(enc_layers):
                self._layer_cls[li] = []
                self._ffn_tok_cnt[li] = 0

                def _make_layer_hook(idx: int) -> Any:
                    def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if hasattr(t, "detach") and t.ndim == 3 and t.shape[1] >= 1:
                            self._tmp_hook[f"layer_{idx}"] = t[:, 0, :].detach().float()

                    return _hk

                if hasattr(layer, "register_forward_hook"):
                    self._hooks.append(layer.register_forward_hook(_make_layer_hook(li)))

                lin2 = getattr(layer, "linear2", None)
                if lin2 is not None and hasattr(lin2, "register_forward_pre_hook"):

                    def _make_ffn_hook(idx: int) -> Any:
                        def _ffn_pre(_mod: Any, inp: Any) -> None:
                            if inp and hasattr(inp[0], "detach") and inp[0].ndim == 3:
                                self._tmp_hook[f"ffn_{idx}"] = inp[0].detach().float()

                        return _ffn_pre

                    self._hooks.append(lin2.register_forward_pre_hook(_make_ffn_hook(li)))

        pol_mod = _find_first_module(
            model,
            ("pointer_type_head", "pointer_type_head_combat", "policy_head", "combat_head"),
        )
        val_mod = _find_first_module(
            model, ("value_head", "value_head_combat", "critic_mlp")
        )
        if pol_mod is not None:
            def _pol_pre(_mod: Any, inp: Any) -> None:
                if inp and hasattr(inp[0], "detach"):
                    self._tmp_hook["policy_head_in"] = inp[0].detach().float()

            self._hooks.append(pol_mod.register_forward_pre_hook(_pol_pre))
        if val_mod is not None:
            def _val_pre(_mod: Any, inp: Any) -> None:
                if inp and hasattr(inp[0], "detach"):
                    self._tmp_hook["value_head_in"] = inp[0].detach().float()

            self._hooks.append(val_mod.register_forward_pre_hook(_val_pre))

    def is_full(self) -> bool:
        return self.n_blind >= self.max_blind and self.n_shop >= self.max_shop

    def close(self) -> None:
        for hk in self._hooks:
            with contextlib.suppress(Exception):
                hk.remove()
        self._hooks.clear()
        self._tmp_hook.clear()

    def record_batch(
        self,
        out: dict[str, Any],
        pad_mask: Any,
        phases_np: Any,
    ) -> None:
        """Capture Blind (phase==1) and Shop/Pack (phase in {3,4}) activations."""
        if self.is_full():
            self._tmp_hook.clear()
            return
        t0 = time.perf_counter()
        try:
            import numpy as np
            import torch

            cls_feat = out.get("features")
            if cls_feat is None:
                return
            cls_f = cls_feat.detach().float()
            encoded = out.get("pointer_encoded")
            if encoded is None:
                encoded = out.get("encoded")
            mean_pool = None
            if encoded is not None and encoded.ndim == 3 and encoded.shape[1] > 1:
                ent = encoded[:, 1:, :].detach().float()
                valid = (
                    (~pad_mask[:, 1:].to(device=ent.device, dtype=torch.bool))
                    .float()
                    .unsqueeze(-1)
                )
                mean_pool = (ent * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

            phases = np.asarray(phases_np).reshape(-1)
            blind_need = max(0, self.max_blind - self.n_blind)
            shop_need = max(0, self.max_shop - self.n_shop)
            blind_rows = (
                np.nonzero(phases == 1)[0][:blind_need]
                if blind_need > 0
                else np.empty(0, dtype=np.int64)
            )
            shop_rows = (
                np.nonzero((phases == 3) | (phases == 4))[0][:shop_need]
                if shop_need > 0
                else np.empty(0, dtype=np.int64)
            )
            pol_t = self._tmp_hook.get("policy_head_in")
            val_t = self._tmp_hook.get("value_head_in")
            pol_fb = out.get("pol_head_in")
            val_fb = out.get("val_head_in")
            head_in_fb = out.get("head_in")
            if pol_t is None:
                cand = pol_fb if pol_fb is not None else head_in_fb
                if cand is not None and hasattr(cand, "detach"):
                    pol_t = cand.detach().float()
            if val_t is None:
                cand = val_fb if val_fb is not None else head_in_fb
                if cand is not None and hasattr(cand, "detach"):
                    val_t = cand.detach().float()
            qro_t = out.get("query_readout")
            qro_f = qro_t.detach().float() if qro_t is not None else None

            if blind_rows.size > 0:
                idx = torch.from_numpy(blind_rows.astype(np.int64, copy=False)).to(
                    device=cls_f.device, dtype=torch.long
                )
                self._blind_cls.append(cls_f.index_select(0, idx).cpu())
                if mean_pool is not None:
                    self._blind_pool.append(mean_pool.index_select(0, idx).cpu())
                if pol_t is not None:
                    self._pol_in.append(pol_t.index_select(0, idx).cpu())
                if val_t is not None:
                    self._val_in.append(val_t.index_select(0, idx).cpu())
                if qro_f is not None:
                    self._query_ro.append(qro_f.index_select(0, idx).cpu())
                self._record_layer_and_ffn(idx, pad_mask)
                self.n_blind += int(blind_rows.size)

            if shop_rows.size > 0:
                idx = torch.from_numpy(shop_rows.astype(np.int64, copy=False)).to(
                    device=cls_f.device, dtype=torch.long
                )
                self._shop_cls.append(cls_f.index_select(0, idx).cpu())
                if mean_pool is not None:
                    self._shop_pool.append(mean_pool.index_select(0, idx).cpu())
                if pol_t is not None:
                    self._pol_in.append(pol_t.index_select(0, idx).cpu())
                if val_t is not None:
                    self._val_in.append(val_t.index_select(0, idx).cpu())
                if qro_f is not None:
                    self._query_ro.append(qro_f.index_select(0, idx).cpu())
                self._record_layer_and_ffn(idx, pad_mask)
                self.n_shop += int(shop_rows.size)
        finally:
            self._tmp_hook.clear()
            self._probe_s += time.perf_counter() - t0

    def _record_layer_and_ffn(self, idx: Any, pad_mask: Any) -> None:
        import torch

        for li in self._layer_cls:
            lt = self._tmp_hook.get(f"layer_{li}")
            if lt is not None:
                self._layer_cls[li].append(lt.index_select(0, idx).cpu())
            ft = self._tmp_hook.get(f"ffn_{li}")
            if ft is not None:
                sub = ft.index_select(0, idx)
                valid_mask = (
                    ~pad_mask.index_select(0, idx).to(device=sub.device, dtype=torch.bool)
                )
                cnt = int(valid_mask.sum().item())
                if cnt > 0:
                    abs_sum = (
                        (sub.abs() * valid_mask.unsqueeze(-1).float())
                        .sum(dim=(0, 1))
                        .cpu()
                        .double()
                    )
                    if li in self._ffn_abs_sum:
                        self._ffn_abs_sum[li] = self._ffn_abs_sum[li] + abs_sum
                    else:
                        self._ffn_abs_sum[li] = abs_sum
                    self._ffn_tok_cnt[li] = self._ffn_tok_cnt.get(li, 0) + cnt

    def finalize(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.close()
        import torch

        cls_parts = self._blind_cls + self._shop_cls
        pool_parts = self._blind_pool + self._shop_pool
        cls_all = torch.cat(cls_parts, dim=0) if cls_parts else torch.empty((0, 0))
        pool_all = torch.cat(pool_parts, dim=0) if pool_parts else torch.empty((0, 0))
        cls_stats = svd_effective_rank(cls_all)
        pool_stats = svd_effective_rank(pool_all)

        cls_er = float(cls_stats["eff_rank_ctr"])
        pool_er = float(pool_stats["eff_rank_ctr"])
        cls_to_pool_ratio = round(cls_er / pool_er, 4) if pool_er > 1e-9 else None

        blind_shop_cos: float | None = None
        if self._blind_cls and self._shop_cls:
            mb = torch.cat(self._blind_cls, dim=0).mean(dim=0, keepdim=True)
            ms = torch.cat(self._shop_cls, dim=0).mean(dim=0, keepdim=True)
            blind_shop_cos = round(
                float(torch.nn.functional.cosine_similarity(mb, ms).item()), 4
            )

        out: dict[str, Any] = {
            "n_blind": int(self.n_blind),
            "n_shop_pack": int(self.n_shop),
            "final_cls_eff_rank_ctr": cls_stats["eff_rank_ctr"],
            "final_cls_eff_rank_unctr": cls_stats["eff_rank_unctr"],
            "final_cls_e90": int(cls_stats["e90"]),
            "final_cls_e95": int(cls_stats["e95"]),
            "mean_pool_eff_rank_ctr": pool_stats["eff_rank_ctr"],
            "mean_pool_eff_rank_unctr": pool_stats["eff_rank_unctr"],
            "mean_pool_e90": int(pool_stats["e90"]),
            "mean_pool_e95": int(pool_stats["e95"]),
            "cls_to_pool_ratio": cls_to_pool_ratio,
            "blind_shop_cos": blind_shop_cos,
        }
        if self._pol_in:
            ps = svd_effective_rank(torch.cat(self._pol_in, dim=0))
            out["policy_head_in_eff_rank_ctr"] = ps["eff_rank_ctr"]
            out["policy_head_in_e90"] = int(ps["e90"])
        if self._val_in:
            vs = svd_effective_rank(torch.cat(self._val_in, dim=0))
            out["value_head_in_eff_rank_ctr"] = vs["eff_rank_ctr"]
            out["value_head_in_e90"] = int(vs["e90"])
        if self._query_ro:
            qs = svd_effective_rank(torch.cat(self._query_ro, dim=0))
            out["query_readout_eff_rank_ctr"] = qs["eff_rank_ctr"]
            out["query_readout_e90"] = int(qs["e90"])
        if self._layer_cls:
            layer_eff_ranks: list[float] = []
            layer_e90: list[int] = []
            for li in sorted(self._layer_cls):
                parts = self._layer_cls[li]
                if not parts:
                    layer_eff_ranks.append(0.0)
                    layer_e90.append(0)
                    continue
                ls = svd_effective_rank(torch.cat(parts, dim=0))
                layer_eff_ranks.append(ls["eff_rank_ctr"])
                layer_e90.append(int(ls["e90"]))
            out["layer_eff_ranks"] = layer_eff_ranks
            out["layer_e90"] = layer_e90
        if self._ffn_abs_sum:
            dormant_per_layer: list[float] = []
            for li in sorted(self._ffn_abs_sum):
                cnt = max(1, int(self._ffn_tok_cnt.get(li, 0)))
                mean_act = self._ffn_abs_sum[li] / float(cnt)
                layer_mean = float(mean_act.mean().item())
                if layer_mean <= 1e-12:
                    dormant_per_layer.append(1.0)
                else:
                    dorm = float((mean_act < 0.10 * layer_mean).float().mean().item())
                    dormant_per_layer.append(round(dorm, 4))
            out["dormant_pct_per_layer"] = dormant_per_layer
            out["dormant_pct_mean"] = round(
                sum(dormant_per_layer) / len(dormant_per_layer), 4
            )
        out["probe_elapsed_s"] = round(self._probe_s + (time.perf_counter() - t0), 4)
        return out


PWIN_CALIB_HIGH_ECE_THRESHOLD = 0.08

# Canonical entity-token truncation group order (kept local so this diagnostics
# module stays import-light for evaluation scripts).
TRUNCATION_GROUP_ORDER: tuple[str, ...] = (
    "hand",
    "jokers",
    "consumables",
    "shop",
    "pack",
    "boss",
    "hand_levels",
    "deck_summary",
    "vouchers",
    "tags",
)


def token_truncation_counts(raw: Any) -> dict[str, int]:
    """Normalize a token-truncation payload into ``{group: count, ..., "total": n}``.

    Accepts either the collector/eval structured payload
    (``{"counts": {...}, "total": n}``), a flat group mapping, or a raw sequence
    in canonical :data:`TRUNCATION_GROUP_ORDER` order. Missing groups default to 0.
    The ``total`` entry is always recomputed from the per-group counts so a
    stale/mismatched total can never be double counted.
    """
    counts: dict[str, int] = {}
    raw_counts: Any = None
    if isinstance(raw, dict):
        raw_counts = raw.get("counts", raw)
    elif isinstance(raw, (list, tuple)):
        raw_counts = {
            name: raw[i] for i, name in enumerate(TRUNCATION_GROUP_ORDER) if i < len(raw)
        }
    if isinstance(raw_counts, dict):
        keys = list(TRUNCATION_GROUP_ORDER)
        for key in raw_counts:
            if key == "total" or key in keys:
                continue
            keys.append(str(key))
        for key in keys:
            if key == "total":
                continue
            value = raw_counts.get(key, 0)
            try:
                counts[str(key)] = max(0, int(value))
            except (TypeError, ValueError):
                counts[str(key)] = 0
    else:
        counts = {name: 0 for name in TRUNCATION_GROUP_ORDER}
    # Keep the canonical groups present even when only a subset was supplied.
    for name in TRUNCATION_GROUP_ORDER:
        counts.setdefault(name, 0)
    ordered = {name: int(counts[name]) for name in TRUNCATION_GROUP_ORDER}
    for name in sorted(counts):
        if name not in ordered:
            ordered[name] = int(counts[name])
    ordered["total"] = int(sum(ordered.values()))
    return ordered


def token_truncation_snapshot(raw: Any) -> dict[str, Any]:
    """Return a normalized cumulative snapshot with explicit ``counts``/``total``."""
    flat = token_truncation_counts(raw)
    counts = {k: int(v) for k, v in flat.items() if k != "total"}
    return {"counts": counts, "total": int(flat["total"])}


def token_truncation_delta(
    current: Any, previous: Any | None = None
) -> dict[str, Any]:
    """Compute per-interval deltas from cumulative token-truncation counters.

    ``current`` and ``previous`` are cumulative counter snapshots (dict/list/None).
    Missing previous values are treated as zero for the first cycle. Negative
    deltas (counter reset/restart) clamp to zero so the delta can never inflate
    or double-count earlier events.
    """
    cur = token_truncation_snapshot(current)
    prev = (
        token_truncation_snapshot(previous)
        if previous is not None
        else {"counts": {}, "total": 0}
    )
    keys = list(TRUNCATION_GROUP_ORDER)
    for source in (cur["counts"], prev["counts"]):
        for key in source:
            if key not in keys:
                keys.append(str(key))
    counts: dict[str, int] = {}
    for key in keys:
        c = int(cur["counts"].get(key, 0))
        p = int(prev["counts"].get(key, 0))
        counts[key] = max(0, c - p)
    return {"counts": counts, "total": int(sum(counts.values()))}


def format_token_truncation_warning(
    delta: Any,
    cumulative: Any,
    *,
    context: str = "",
) -> str | None:
    """Format a clear warning for newly observed truncation events; None on zero."""
    d = token_truncation_snapshot(delta)
    if int(d["total"]) <= 0:
        return None
    c = token_truncation_snapshot(cumulative)
    d_nz = {k: int(v) for k, v in d["counts"].items() if int(v) > 0}
    c_nz = {k: int(v) for k, v in c["counts"].items() if int(v) > 0}
    prefix = f"[warn][token-truncation] {context}: " if context else "[warn][token-truncation] "
    return (
        f"{prefix}delta_total={int(d['total'])} delta={d_nz if d_nz else {}} "
        f"cumulative_total={int(c['total'])} cumulative={c_nz if c_nz else {}}"
    )


def build_truncation_eval_telemetry(
    raw_trunc: Any,
    *,
    context: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str | None]:
    """Build cumulative vs per-run delta truncation telemetry for eval summaries.

    Evaluation arenas are fresh per run, so the reported counter is cumulative for
    the run and the delta from zero is the per-run truncation count. A warning is
    emitted only when ``delta_total > 0`` (zero counts never spam logs).
    """
    cumulative = token_truncation_snapshot(raw_trunc)
    delta = token_truncation_delta(cumulative, None)
    warning = format_token_truncation_warning(delta, cumulative, context=context)
    if warning:
        print(warning, flush=True)
    telemetry = {
        "context": str(context),
        "delta": delta,
        "cumulative": cumulative,
        "delta_total": int(delta["total"]),
        "cumulative_total": int(cumulative["total"]),
        "warning": warning,
        "warning_emitted": warning is not None,
    }
    return cumulative, delta, telemetry, warning


def select_pwin_calib_ece(metrics: dict[str, Any] | None) -> tuple[float | None, str | None]:
    """Select the primary p_win calibration metric for gating.

    Game-weighted ECE (``val_ece_pwin_g`` / ``val_ece_pwin_game_weighted``) is
    primary because it weights every evaluated game equally and avoids
    variable-length trajectory inflation. Older eval JSON that only carries the
    legacy step-weighted ``val_ece_pwin`` remains supported as a fallback.
    """
    if not isinstance(metrics, dict):
        return None, None
    for key in (
        "val_ece_pwin_g",
        "val_ece_pwin_game_weighted",
        "val_ece_pwin",
    ):
        raw = metrics.get(key)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return val, key
    return None, None


def binary_calibration_metrics(
    probs: Any,
    targets: Any,
    *,
    valid_mask: Any | None = None,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute step-weighted 10-bin ECE/Brier/means for binary predictions.

    Matches :class:`ValueCalibrationTracker` bin assignment
    (``min(num_bins - 1, int(p * num_bins))``) but works on flat row arrays
    (used for full-episode p_win labels during training). Returns
    ``ece``/``brier``/means as ``None`` when no valid rows exist.
    """
    import numpy as np

    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError(
            f"probs/targets shape mismatch: {p.shape} vs {y.shape}"
        )
    if valid_mask is not None:
        m = np.asarray(valid_mask).reshape(-1).astype(bool, copy=False)
        if m.shape != p.shape:
            raise ValueError(
                f"valid_mask shape mismatch: {m.shape} vs {p.shape}"
            )
        p = p[m]
        y = y[m]
    finite = np.isfinite(p) & np.isfinite(y)
    p = np.clip(p[finite], 0.0, 1.0)
    y = y[finite]
    n = int(p.shape[0])
    if n <= 0:
        return {
            "ece": None,
            "brier": None,
            "mean_pred": None,
            "mean_target": None,
            "n_valid": 0,
        }
    bins = max(2, int(num_bins))
    bin_idx = np.minimum(bins - 1, np.floor(p * bins).astype(np.int64))
    bin_cnt = np.bincount(bin_idx, minlength=bins).astype(np.float64)
    bin_pred = np.bincount(bin_idx, weights=p, minlength=bins)
    bin_win = np.bincount(bin_idx, weights=y, minlength=bins)
    ece = 0.0
    for bi in range(bins):
        c = bin_cnt[bi]
        if c > 0.0:
            ece += (c / float(n)) * abs(
                (bin_win[bi] / c) - (bin_pred[bi] / c)
            )
    brier = float(np.mean((p - y) ** 2))
    return {
        "ece": float(ece),
        "brier": brier,
        "mean_pred": float(np.mean(p)),
        "mean_target": float(np.mean(y)),
        "n_valid": n,
    }


def pwin_advantage_gate_passed(
    ece: float | None,
    *,
    threshold: float = PWIN_CALIB_HIGH_ECE_THRESHOLD,
    n_valid: int = 0,
    min_valid: int = 1,
) -> bool:
    """Calibration gate for p_win-based advantage: pass only when ECE <= threshold.

    Missing/non-finite ECE, too few valid full-episode labels, or ECE strictly
    above threshold all return False (caller falls back to GAE advantages).
    """
    if int(n_valid) < max(1, int(min_valid)):
        return False
    if ece is None:
        return False
    try:
        val = float(ece)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(val):
        return False
    return bool(val <= float(threshold))


class ValueCalibrationTracker:
    """Computes 10-bin ECE and Brier calibration metrics vs episode win/loss.

    Predictions are recorded per decision step and keyed by game/seed.  Existing
    step-weighted metrics give every recorded step equal weight (``N`` total steps,
    bin ``b`` holding ``n_b`` steps):

        ECE_step = sum_b (n_b / N) * |mean_y_b - mean_p_b|
        Brier_step = (1 / N) * sum_i (p_i - y_i)^2

    ``finalize_metrics`` additionally emits game-weighted metrics in which each
    observed game contributes equal total weight regardless of trajectory length.
    With ``G`` observed games and ``L_g`` recorded steps in game ``g``, each step
    receives weight ``w_i = 1 / (G * L_g)`` and weighted bin means use ``w_i``:

        ECE_game = sum_b (W_b / W_total) * |mean_y_b^w - mean_p_b^w|
        Brier_game = (1 / G) * sum_g (1 / L_g) * sum_{i in g} (p_i - y_i)^2

    Seeds without a reported outcome are excluded from both weightings, matching the
    legacy step-weighted ECE behavior.  ``finalize`` keeps returning only the legacy
    step-weighted ECE for backward compatibility.
    """

    def __init__(self, *, num_bins: int = 10) -> None:
        self.num_bins = max(2, int(num_bins))
        self._preds_by_seed: dict[str, list[float]] = defaultdict(list)

    def record_batch(self, seeds: list[str] | tuple[str, ...], values_np: Any) -> None:
        vals = values_np.reshape(-1)
        for i, seed in enumerate(seeds):
            v = float(vals[i])
            if math.isfinite(v):
                self._preds_by_seed[str(seed)].append(min(1.0, max(0.0, v)))

    def _observed_games(
        self, outcomes: list[dict[str, Any]]
    ) -> list[tuple[float, list[float]]]:
        win_by_seed = {
            str(o["seed"]): (1.0 if bool(o.get("won", False)) else 0.0) for o in outcomes
        }
        games: list[tuple[float, list[float]]] = []
        for seed, y in win_by_seed.items():
            preds = self._preds_by_seed.get(seed)
            if preds:
                games.append((y, preds))
        return games

    def finalize_metrics(
        self, outcomes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        games = self._observed_games(outcomes)
        if not games:
            return {
                "ece": None,
                "ece_game_weighted": None,
                "brier": None,
                "brier_game_weighted": None,
                "mean_pred": None,
                "mean_pred_game_weighted": None,
                "mean_target": None,
                "mean_target_game_weighted": None,
                "reliability": [],
                "reliability_game_weighted": [],
                "n_valid": 0,
                "n_games": 0,
            }
        # Legacy step-weighted 10-bin ECE (exact same computation as before).
        bin_cnt = [0] * self.num_bins
        bin_pred_sum = [0.0] * self.num_bins
        bin_win_sum = [0.0] * self.num_bins
        total = 0
        for y, preds in games:
            for p in preds:
                bi = min(self.num_bins - 1, int(p * self.num_bins))
                bin_cnt[bi] += 1
                bin_pred_sum[bi] += p
                bin_win_sum[bi] += y
                total += 1
        ece = 0.0
        for bi in range(self.num_bins):
            c = bin_cnt[bi]
            if c > 0:
                ece += (float(c) / float(total)) * abs(
                    (bin_win_sum[bi] / float(c)) - (bin_pred_sum[bi] / float(c))
                )

        # Step-weighted Brier: equal per-step weight.
        brier_sum = 0.0
        for y, preds in games:
            for p in preds:
                brier_sum += (p - y) ** 2
        brier_step = brier_sum / float(total)

        # Game-weighted metrics: each game has total weight 1/G, split evenly
        # across that game's recorded steps.
        n_games = float(len(games))
        bin_w = [0.0] * self.num_bins
        bin_w_pred = [0.0] * self.num_bins
        bin_w_win = [0.0] * self.num_bins
        brier_game_sum = 0.0
        for y, preds in games:
            step_w = 1.0 / (n_games * float(len(preds)))
            game_sq = 0.0
            for p in preds:
                bi = min(self.num_bins - 1, int(p * self.num_bins))
                bin_w[bi] += step_w
                bin_w_pred[bi] += step_w * p
                bin_w_win[bi] += step_w * y
                game_sq += (p - y) ** 2
            brier_game_sum += game_sq / float(len(preds))
        total_w = sum(bin_w)
        ece_game = 0.0
        for bi in range(self.num_bins):
            w = bin_w[bi]
            if w > 0.0:
                ece_game += (w / total_w) * abs(
                    (bin_w_win[bi] / w) - (bin_w_pred[bi] / w)
                )
        brier_game = brier_game_sum / n_games
        mean_pred = sum(bin_pred_sum) / float(total)
        mean_target = sum(bin_win_sum) / float(total)
        mean_pred_game = sum(bin_w_pred) / float(total_w)
        mean_target_game = sum(bin_w_win) / float(total_w)

        def _reliability(
            divisor_weights: list[float],
            pred_sums: list[float],
            win_sums: list[float],
            reported_weights: list[float],
        ) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for bi in range(self.num_bins):
                w = float(divisor_weights[bi])
                if w > 0.0:
                    p_mean = pred_sums[bi] / w
                    y_mean = win_sums[bi] / w
                    gap = abs(y_mean - p_mean)
                else:
                    p_mean = None
                    y_mean = None
                    gap = None
                rows.append(
                    {
                        "bin": int(bi),
                        "lo": round(float(bi) / float(self.num_bins), 6),
                        "hi": round(float(bi + 1) / float(self.num_bins), 6),
                        "count": int(bin_cnt[bi]),
                        "weight": round(float(reported_weights[bi]), 6),
                        "mean_pred": round(p_mean, 6) if p_mean is not None else None,
                        "mean_target": round(y_mean, 6) if y_mean is not None else None,
                        "abs_gap": round(gap, 6) if gap is not None else None,
                    }
                )
            return rows

        step_report_weights = [float(c) / float(total) for c in bin_cnt]
        return {
            "ece": round(ece, 4),
            "ece_game_weighted": round(ece_game, 4),
            "brier": round(brier_step, 4),
            "brier_game_weighted": round(brier_game, 4),
            "mean_pred": round(mean_pred, 6),
            "mean_pred_game_weighted": round(mean_pred_game, 6),
            "mean_target": round(mean_target, 6),
            "mean_target_game_weighted": round(mean_target_game, 6),
            "reliability": _reliability(
                [float(c) for c in bin_cnt],
                bin_pred_sum,
                bin_win_sum,
                step_report_weights,
            ),
            "reliability_game_weighted": _reliability(
                bin_w,
                bin_w_pred,
                bin_w_win,
                bin_w,
            ),
            "n_valid": int(total),
            "n_games": int(len(games)),
        }

    def finalize(self, outcomes: list[dict[str, Any]]) -> float | None:
        return self.finalize_metrics(outcomes)["ece"]


class MissedOneshotTracker:
    """Tracks one-shot clearable combat turns and decomposes misses on lost runs."""

    def __init__(self) -> None:
        # Per-seed list of (miss_kind, hl1) where miss_kind is None if cleared.
        self._by_seed: dict[str, list[tuple[str | None, bool]]] = defaultdict(list)
        # Combat panic-sell telemetry: SellJoker during SELECTING_HAND when boss != Verdant Leaf.
        self._combat_sell_joker_count: int = 0
        self._combat_sell_joker_seeds: set[str] = set()
        # Fine-grained default-on cSell breakdown state (public-state metadata only).
        self._combat_sell_events: list[dict[str, Any]] = []
        self._sell_joker_phase_counts: dict[str, int] = {
            name: 0 for name in SELL_JOKER_PHASE_NAMES
        }
        self._sell_joker_phase_counts["unknown"] = 0
        self._sell_joker_total: int = 0
        self._verdant_sell_joker_count: int = 0
        self._verdant_sell_joker_seeds: set[str] = set()

    def record_batch(
        self,
        seeds: list[str] | tuple[str, ...],
        phases_np: Any,
        play_feats_np: Any,
        play_counts_np: Any,
        actions_np: Any,
        chosen_play_slot_by_row: dict[int, int],
        hands_left_np: Any,
        *,
        is_verdant_leaf: Any = None,
        ante_np: Any = None,
        dollars_np: Any = None,
        is_boss_blind: Any = None,
        sold_joker_valid_np: Any = None,
        sold_joker_flags_np: Any = None,
        sold_joker_perish_tally_np: Any = None,
        play_action_id: int = _PTR_PLAY,
        discard_action_id: int = _PTR_DISCARD,
        sell_joker_action_id: int = _PTR_SELL_JOKER,
    ) -> None:
        k = len(seeds)
        for row in range(k):
            phase = int(phases_np[row])
            act = int(actions_np[row])
            if act == sell_joker_action_id:
                phase_name = (
                    SELL_JOKER_PHASE_NAMES[phase]
                    if 0 <= phase < len(SELL_JOKER_PHASE_NAMES)
                    else "unknown"
                )
                self._sell_joker_phase_counts[phase_name] += 1
                self._sell_joker_total += 1
                is_verdant_row = is_verdant_leaf is not None and bool(
                    is_verdant_leaf[row]
                )
                if phase == 1:
                    if is_verdant_row:
                        self._verdant_sell_joker_count += 1
                        self._verdant_sell_joker_seeds.add(str(seeds[row]))
                    else:
                        self._combat_sell_joker_count += 1
                        seed_key = str(seeds[row])
                        self._combat_sell_joker_seeds.add(seed_key)
                        hl1_val = _optional_row_int(hands_left_np, row)
                        event = {
                            "seed": seed_key,
                            "ante": _optional_row_int(ante_np, row),
                            "boss": _optional_row_bool(is_boss_blind, row),
                            "hl1": bool(hl1_val is not None and hl1_val <= 1),
                            "hands_left_missing": hl1_val is None,
                            "dollars": _optional_row_int(dollars_np, row),
                        }
                        event.update(
                            _sold_joker_row_metadata(
                                sold_joker_valid_np,
                                sold_joker_flags_np,
                                sold_joker_perish_tally_np,
                                row,
                            )
                        )
                        self._combat_sell_events.append(event)
            if phase != 1:
                continue
            pc = int(play_counts_np[row])
            if pc <= 0:
                continue
            clears = play_feats_np[row, :pc, 2] >= 0.5
            if not bool(clears.any()):
                continue
            hl1 = int(hands_left_np[row]) <= 1
            miss_kind: str | None
            if act == play_action_id:
                si = chosen_play_slot_by_row.get(row, -1)
                miss_kind = None if 0 <= si < pc and bool(clears[si]) else "subset"
            elif act == discard_action_id:
                miss_kind = "macro_discard"
            elif act == sell_joker_action_id:
                miss_kind = "macro_sell_joker"
            else:
                miss_kind = "macro_other"
            self._by_seed[str(seeds[row])].append((miss_kind, hl1))

    def _build_combat_sell_breakdown(
        self, outcomes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        win_by_seed: dict[str, bool] = {}
        for item in outcomes:
            if isinstance(item, dict) and "seed" in item:
                win_by_seed[str(item["seed"])] = bool(item.get("won", False))

        ante_events = {b: 0 for b in _ANTE_BUCKETS}
        ante_seeds: dict[str, set[str]] = {b: set() for b in _ANTE_BUCKETS}
        blind_events = {b: 0 for b in _BLIND_BUCKETS}
        blind_seeds: dict[str, set[str]] = {b: set() for b in _BLIND_BUCKETS}
        hands_events = {b: 0 for b in _HANDS_LEFT_BUCKETS}
        hands_seeds: dict[str, set[str]] = {b: set() for b in _HANDS_LEFT_BUCKETS}
        outcome_events = {b: 0 for b in _OUTCOME_BUCKETS}
        outcome_seeds: dict[str, set[str]] = {b: set() for b in _OUTCOME_BUCKETS}
        dollar_buckets = {b: 0 for b in _DOLLAR_BUCKETS}
        dollar_values: list[float] = []
        all_combat_seeds: set[str] = set()
        # Public sold-joker sticker/type breakdown state.
        class_events = {c: 0 for c in SOLD_JOKER_CLASS_NAMES}
        class_seeds: dict[str, set[str]] = {
            c: set() for c in SOLD_JOKER_CLASS_NAMES
        }
        class_ante_events = {
            c: {b: 0 for b in _ANTE_BUCKETS} for c in SOLD_JOKER_CLASS_NAMES
        }
        class_ante_seeds: dict[str, dict[str, set[str]]] = {
            c: {b: set() for b in _ANTE_BUCKETS}
            for c in SOLD_JOKER_CLASS_NAMES
        }
        class_dollar_buckets = {
            c: {b: 0 for b in _DOLLAR_BUCKETS} for c in SOLD_JOKER_CLASS_NAMES
        }
        class_dollar_values: dict[str, list[float]] = {
            c: [] for c in SOLD_JOKER_CLASS_NAMES
        }
        flag_events = {f: 0 for f in SOLD_JOKER_FLAG_COUNT_NAMES}
        flag_seeds: dict[str, set[str]] = {
            f: set() for f in SOLD_JOKER_FLAG_COUNT_NAMES
        }
        perishable_flag_events = 0
        perishable_tally_values: list[int] = []
        perishable_tally_buckets = {
            b: 0 for b in SOLD_JOKER_PERISH_TALLY_BUCKETS
        }

        for ev in self._combat_sell_events:
            seed = str(ev["seed"])
            all_combat_seeds.add(seed)
            ab = _ante_bucket(ev.get("ante"))
            ante_events[ab] += 1
            ante_seeds[ab].add(seed)
            boss = ev.get("boss")
            if boss is None:
                bb = "unknown"
            elif bool(boss):
                bb = "boss"
            else:
                bb = "normal"
            blind_events[bb] += 1
            blind_seeds[bb].add(seed)
            if ev.get("hands_left_missing"):
                hb = "unknown"
            else:
                hb = "hl1" if bool(ev.get("hl1")) else "hl_gt1"
            hands_events[hb] += 1
            hands_seeds[hb].add(seed)
            if seed not in win_by_seed:
                ob = "unknown"
            elif win_by_seed[seed]:
                ob = "won"
            else:
                ob = "lost"
            outcome_events[ob] += 1
            outcome_seeds[ob].add(seed)
            dollars = ev.get("dollars")
            dollar_buckets[_dollar_bucket(dollars)] += 1
            if dollars is not None:
                dollar_values.append(float(dollars))

            # Sold-joker public sticker classification + co-occurrence flag counts.
            cls = _sold_joker_primary_class(ev)
            class_events[cls] += 1
            class_seeds[cls].add(seed)
            class_ante_events[cls][ab] += 1
            class_ante_seeds[cls][ab].add(seed)
            db = _dollar_bucket(dollars)
            class_dollar_buckets[cls][db] += 1
            if dollars is not None:
                class_dollar_values[cls].append(float(dollars))
            joker_valid = bool(ev.get("sold_joker_valid", False))
            if not joker_valid:
                flag_events["unknown"] += 1
                flag_seeds["unknown"].add(seed)
            else:
                f_eternal = bool(ev.get("sold_joker_eternal", False))
                f_perishable = bool(ev.get("sold_joker_perishable", False))
                f_rental = bool(ev.get("sold_joker_rental", False))
                if f_eternal:
                    flag_events["eternal"] += 1
                    flag_seeds["eternal"].add(seed)
                if f_perishable:
                    flag_events["perishable"] += 1
                    flag_seeds["perishable"].add(seed)
                if f_rental:
                    flag_events["rental"] += 1
                    flag_seeds["rental"].add(seed)
                if not (f_eternal or f_perishable or f_rental):
                    flag_events["no_sticker"] += 1
                    flag_seeds["no_sticker"].add(seed)
            if joker_valid and bool(ev.get("sold_joker_perishable", False)):
                perishable_flag_events += 1
                tally = ev.get("sold_joker_perish_tally")
                if tally is None:
                    perishable_tally_buckets["unknown"] += 1
                else:
                    tally_i = min(
                        int(JOKER_PERISH_TALLY_MAX_DECODABLE),
                        max(0, int(tally)),
                    )
                    perishable_tally_values.append(tally_i)
                    perishable_tally_buckets[str(tally_i)] += 1

        sorted_dollars = sorted(dollar_values)
        n_dollars = len(sorted_dollars)
        dollar_stats: dict[str, Any] = {
            "count": int(n_dollars),
            "missing_count": int(len(self._combat_sell_events) - n_dollars),
            "sum": round(sum(sorted_dollars), 6) if n_dollars else 0.0,
            "mean": round(sum(sorted_dollars) / n_dollars, 6) if n_dollars else None,
            "median": (
                round(
                    sorted_dollars[n_dollars // 2]
                    if n_dollars % 2
                    else 0.5
                    * (
                        sorted_dollars[n_dollars // 2 - 1]
                        + sorted_dollars[n_dollars // 2]
                    ),
                    6,
                )
                if n_dollars
                else None
            ),
            "p10": (
                round(_percentile(sorted_dollars, 0.10), 6) if n_dollars else None
            ),
            "p90": (
                round(_percentile(sorted_dollars, 0.90), 6) if n_dollars else None
            ),
            "min": round(sorted_dollars[0], 6) if n_dollars else None,
            "max": round(sorted_dollars[-1], 6) if n_dollars else None,
            "buckets": {k: int(v) for k, v in dollar_buckets.items()},
            "feature_index": int(GLOBAL_DOLLARS_FEAT_INDEX),
            "scale": float(GLOBAL_DOLLARS_SCALE),
            "max_decodable": float(GLOBAL_DOLLARS_MAX_DECODABLE),
        }
        total_events = int(len(self._combat_sell_events))
        sold_joker_class_counts = {
            c: _event_run_metrics(
                class_events[c], len(class_seeds[c]), total_events
            )
            for c in SOLD_JOKER_CLASS_NAMES
        }
        by_sold_joker_class_ante = {
            c: {
                b: {
                    "events": int(class_ante_events[c][b]),
                    "runs": int(len(class_ante_seeds[c][b])),
                }
                for b in _ANTE_BUCKETS
            }
            for c in SOLD_JOKER_CLASS_NAMES
        }
        by_sold_joker_class_dollars = {
            c: _dollar_summary_from_values(
                class_dollar_values[c],
                class_events[c],
                class_dollar_buckets[c],
            )
            for c in SOLD_JOKER_CLASS_NAMES
        }
        by_sold_joker_class = {
            c: {
                **sold_joker_class_counts[c],
                "by_ante": by_sold_joker_class_ante[c],
                "dollars_at_sell": by_sold_joker_class_dollars[c],
            }
            for c in SOLD_JOKER_CLASS_NAMES
        }
        sold_joker_flag_counts = {
            f: _event_run_metrics(
                flag_events[f], len(flag_seeds[f]), total_events
            )
            for f in SOLD_JOKER_FLAG_COUNT_NAMES
        }
        tally_count = len(perishable_tally_values)
        perishable_tally = {
            "events_with_perishable_flag": int(perishable_flag_events),
            "known_count": int(tally_count),
            "missing_count": int(perishable_flag_events - tally_count),
            "sum": int(sum(perishable_tally_values)) if tally_count else 0,
            "mean": (
                round(sum(perishable_tally_values) / float(tally_count), 6)
                if tally_count
                else None
            ),
            "min": int(min(perishable_tally_values)) if tally_count else None,
            "max": int(max(perishable_tally_values)) if tally_count else None,
            "buckets": {
                b: int(v) for b, v in perishable_tally_buckets.items()
            },
            "feature_index": int(JOKER_PERISH_TALLY_FEAT_INDEX),
            "scale": float(JOKER_PERISH_TALLY_SCALE),
            "max_decodable": int(JOKER_PERISH_TALLY_MAX_DECODABLE),
        }
        sold_joker_classification = {
            "source": (
                "public jokers token group sticker flags "
                "(eternal, perishable, rental, perish_tally) at pointer entity slot"
            ),
            "classes": list(SOLD_JOKER_CLASS_NAMES),
            "flag_count_names": list(SOLD_JOKER_FLAG_COUNT_NAMES),
            "overlap_policy": (
                "Primary class is mutually exclusive: normal (0 flags), "
                "rental/perishable/eternal (exactly 1 flag), multiple (2+ flags), "
                "unknown (missing/invalid metadata or padded slot). "
                "sold_joker_flag_counts counts each flag independently across all "
                "events, so per-flag totals and shares may overlap and sum >100%."
            ),
            "flag_threshold": float(JOKER_STICKER_FLAG_THRESHOLD),
            "flag_order": list(SOLD_JOKER_FLAG_ORDER),
            "feature_indices": {
                "eternal": int(JOKER_ETERNAL_FEAT_INDEX),
                "perishable": int(JOKER_PERISHABLE_FEAT_INDEX),
                "rental": int(JOKER_RENTAL_FEAT_INDEX),
                "perish_tally": int(JOKER_PERISH_TALLY_FEAT_INDEX),
            },
            "perish_tally_scale": float(JOKER_PERISH_TALLY_SCALE),
            "perish_tally_max_decodable": int(
                JOKER_PERISH_TALLY_MAX_DECODABLE
            ),
            "pointer_joker_token_start": int(JOKER_POINTER_TOKEN_START),
            "pointer_joker_max_slots": int(JOKER_POINTER_MAX_SLOTS),
        }
        return {
            "total_events": int(len(self._combat_sell_events)),
            "total_runs": int(len(all_combat_seeds)),
            "by_ante": {
                b: {"events": int(ante_events[b]), "runs": int(len(ante_seeds[b]))}
                for b in _ANTE_BUCKETS
            },
            "by_blind": {
                b: {"events": int(blind_events[b]), "runs": int(len(blind_seeds[b]))}
                for b in _BLIND_BUCKETS
            },
            "by_hands_left": {
                b: {"events": int(hands_events[b]), "runs": int(len(hands_seeds[b]))}
                for b in _HANDS_LEFT_BUCKETS
            },
            "by_outcome": {
                b: {"events": int(outcome_events[b]), "runs": int(len(outcome_seeds[b]))}
                for b in _OUTCOME_BUCKETS
            },
            "dollars_at_sell": dollar_stats,
            "verdant_leaf_excluded": {
                "events": int(self._verdant_sell_joker_count),
                "runs": int(len(self._verdant_sell_joker_seeds)),
            },
            "ante_feature_index": int(GLOBAL_ANTE_FEAT_INDEX),
            "ante_scale": float(GLOBAL_ANTE_SCALE),
            "blind_feature_index": int(BOSS_TOKEN_IS_BOSS_FEAT_INDEX),
            # Additive public sold-joker sticker/type breakdown (backward-compatible).
            "sold_joker_class_counts": sold_joker_class_counts,
            "sold_joker_flag_counts": sold_joker_flag_counts,
            "by_sold_joker_class": by_sold_joker_class,
            "by_sold_joker_class_ante": by_sold_joker_class_ante,
            "by_sold_joker_class_dollars": by_sold_joker_class_dollars,
            "sold_joker_perish_tally": perishable_tally,
            "sold_joker_classification": sold_joker_classification,
        }

    def _build_sell_joker_by_phase(self) -> dict[str, Any]:
        by_phase = {
            name: int(self._sell_joker_phase_counts.get(name, 0))
            for name in SELL_JOKER_PHASE_NAMES
        }
        by_phase["unknown"] = int(self._sell_joker_phase_counts.get("unknown", 0))
        total = int(self._sell_joker_total)
        combat = int(self._combat_sell_joker_count)
        return {
            **by_phase,
            "total": total,
            "combat_events": combat,
            "noncombat_events": int(total - combat),
            "verdant_leaf_selecting_hand_events": int(self._verdant_sell_joker_count),
        }

    def finalize(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        lost_seeds = {str(o["seed"]) for o in outcomes if not bool(o.get("won", False))}
        opp_turns = 0
        macro_discard = 0
        macro_sell_joker = 0
        macro_other = 0
        subset = 0
        hl1_fatal = 0
        for seed in lost_seeds:
            for miss_kind, hl1 in self._by_seed.get(seed, ()):
                opp_turns += 1
                if miss_kind is None:
                    continue
                if miss_kind == "macro_discard":
                    macro_discard += 1
                elif miss_kind == "macro_sell_joker":
                    macro_sell_joker += 1
                elif miss_kind == "macro_other":
                    macro_other += 1
                else:
                    subset += 1
                if hl1:
                    hl1_fatal += 1
        macro_total = macro_discard + macro_sell_joker + macro_other
        total = macro_total + subset
        return {
            "missed_oneshot_opp_turns": int(opp_turns),
            "missed_oneshot_total": int(total),
            "missed_oneshot_macro_discard": int(macro_discard),
            "missed_oneshot_macro_sell_joker": int(macro_sell_joker),
            "missed_oneshot_macro_other": int(macro_other),
            "missed_oneshot_subset": int(subset),
            "missed_oneshot_hl1_fatal": int(hl1_fatal),
            "macro_miss_share": round(macro_total / total, 4) if total > 0 else 0.0,
            "hl1_fatal_rate": round(hl1_fatal / total, 4) if total > 0 else 0.0,
            "combat_sell_joker_count": int(self._combat_sell_joker_count),
            "combat_sell_joker_runs": int(len(self._combat_sell_joker_seeds)),
            "combat_sell_joker_breakdown": self._build_combat_sell_breakdown(outcomes),
            "sell_joker_by_phase": self._build_sell_joker_by_phase(),
        }


def compute_eval_diagnostic_flags(
    *,
    games: int,
    missed_oneshot_audit: dict[str, Any] | None = None,
    repr_health: dict[str, Any] | None = None,
) -> list[str]:
    """Evaluate eval-time red flags.

    Flags: CLS_COLLAPSE, DORMANT_HIGH, PWIN_CALIB_HIGH, MACRO_MISS, HL1_FATAL.
    """
    flags: list[str] = []
    if repr_health:
        e90 = repr_health.get("final_cls_e90")
        ratio = repr_health.get("cls_to_pool_ratio")
        has_samples = int(repr_health.get("n_blind", 0) or 0) + int(
            repr_health.get("n_shop_pack", 0) or 0
        ) > 0
        if has_samples and (
            (e90 is not None and int(e90) <= 16)
            or (ratio is not None and math.isfinite(float(ratio)) and float(ratio) < 0.60)
        ):
            flags.append("CLS_COLLAPSE")
        dorm = repr_health.get("dormant_pct_mean")
        if dorm is not None and math.isfinite(float(dorm)) and float(dorm) >= 0.20:
            flags.append("DORMANT_HIGH")
        pwin_ece, _pwin_source = select_pwin_calib_ece(repr_health)
        if (
            pwin_ece is not None
            and math.isfinite(float(pwin_ece))
            and float(pwin_ece) > PWIN_CALIB_HIGH_ECE_THRESHOLD
        ):
            flags.append("PWIN_CALIB_HIGH")
    if missed_oneshot_audit:
        total = int(missed_oneshot_audit.get("missed_oneshot_total", 0) or 0)
        share = float(missed_oneshot_audit.get("macro_miss_share", 0.0) or 0.0)
        hl1 = int(missed_oneshot_audit.get("missed_oneshot_hl1_fatal", 0) or 0)
        if total >= 20 and share >= 0.70:
            flags.append("MACRO_MISS")
        g = max(1, int(games))
        hl1_thresh = max(1, round(15.0 * float(g) / 500.0))
        if hl1 >= hl1_thresh:
            flags.append("HL1_FATAL")
    return flags


# ---------------------------------------------------------------------------
# v41 opt-in neural utilization ("dye") gate utilities
# ---------------------------------------------------------------------------
# Pure diagnostics: these helpers never feed training/search and are not called
# by default in training/eval loops. Defaults mirror AGENTS.md red-flag rules.

NEURAL_UTILIZATION_MIN_BLOCK_UTIL: float = 1.0e-8
NEURAL_UTILIZATION_MIN_CLS_TO_POOL_RATIO: float = 0.60
NEURAL_UTILIZATION_MIN_FINAL_CLS_E90: int = 17  # e90 <= 16 is CLS collapse
NEURAL_UTILIZATION_MIN_COUNTERFACTUAL_TV: float = 0.0


def _as_numpy_float64(values: Any) -> Any:
    import numpy as np

    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values, dtype=np.float64)


def compute_new_feature_block_utilization(
    model: Any,
    *,
    min_utilization: float = NEURAL_UTILIZATION_MIN_BLOCK_UTIL,
    include_adapters: bool = True,
) -> dict[str, Any]:
    """Compute per-v10/v11-new-feature-block ``mean(|weight * grad|)`` utilization.

    For every append-only feature block (jokers/shop/pack/boss F2/F3/F8 columns and
    v11 GLOBAL F6/F10 columns), slices the corresponding projection weight columns
    ``[:, start:end]`` (plus the optional v41 direct adapter weight when present) and
    reports:

      - ``weight_l2`` / ``grad_l2``
      - ``weight_grad_mean_abs`` and ``weight_grad_max_abs`` (the utilization score)
      - ``status``: ``active`` when utilization > ``min_utilization`` else ``dead``

    Blocks with no gradient (``grad is None``) report zero gradient/utilization.
    Overall report status: ``pass`` (all active), ``warn`` (mix), ``fail`` (all
    dead), or ``not_applicable`` when the model layout has no v10/v11 new blocks.
    """
    import torch

    from balatro_fsd.training.token_model import v41_new_feature_block_specs

    min_util = float(min_utilization)
    if not math.isfinite(min_util) or min_util < 0.0:
        raise ValueError(
            f"min_utilization must be finite and >= 0, got {min_utilization!r}"
        )
    specs = v41_new_feature_block_specs(model)
    params = dict(model.named_parameters()) if model is not None else {}
    blocks: dict[str, dict[str, Any]] = {}
    active_blocks: list[str] = []
    dead_blocks: list[str] = []
    missing_blocks: list[str] = []
    if not specs:
        return {
            "blocks": blocks,
            "active_blocks": active_blocks,
            "dead_blocks": dead_blocks,
            "missing_blocks": missing_blocks,
            "num_blocks": 0,
            "min_utilization": min_util,
            "status": "not_applicable",
        }
    for spec in specs:
        name = str(spec["name"])
        start = int(spec["start"])
        end = int(spec["end"])
        slices: list[tuple[str, str, torch.Tensor | None, torch.Tensor | None]] = []
        for role, key in (
            ("projection", spec.get("param")),
            (
                "adapter",
                spec.get("adapter_param") if include_adapters else None,
            ),
        ):
            if not isinstance(key, str):
                continue
            param = params.get(key)
            if param is None or param.ndim != 2:
                continue
            if role == "projection":
                if int(param.shape[1]) < end:
                    continue
                w = param[:, start:end].detach().float()
                g = (
                    param.grad[:, start:end].detach().float()
                    if param.grad is not None
                    else None
                )
            else:
                w = param.detach().float()
                g = param.grad.detach().float() if param.grad is not None else None
            slices.append((role, key, w, g))
        if not slices:
            missing_blocks.append(name)
            blocks[name] = {
                "status": "missing",
                "params": [],
                "weight_l2": 0.0,
                "grad_l2": 0.0,
                "weight_grad_mean_abs": 0.0,
                "weight_grad_max_abs": 0.0,
                "nonzero_weight_frac": 0.0,
                "has_grad": False,
            }
            continue
        weight_sq = 0.0
        grad_sq = 0.0
        abs_wg_sum = 0.0
        abs_wg_max = 0.0
        nonzero_w = 0
        numel = 0
        has_grad = False
        for _role, _key, w, g in slices:
            if g is not None:
                has_grad = True
                gv = g
            else:
                gv = torch.zeros_like(w)
            weight_sq += float(torch.sum(w * w).item())
            grad_sq += float(torch.sum(gv * gv).item())
            prod = (w * gv).abs()
            abs_wg_sum += float(torch.sum(prod).item())
            if prod.numel() > 0:
                abs_wg_max = max(abs_wg_max, float(prod.max().item()))
            nonzero_w += int(torch.count_nonzero(w).item())
            numel += int(w.numel())
        utilization = abs_wg_sum / float(numel) if numel > 0 else 0.0
        is_active = utilization > min_util
        status = "active" if is_active else "dead"
        if is_active:
            active_blocks.append(name)
        else:
            dead_blocks.append(name)
        blocks[name] = {
            "status": status,
            "params": [str(s[1]) for s in slices],
            "slice": [start, end],
            "numel": int(numel),
            "weight_l2": float(weight_sq ** 0.5),
            "grad_l2": float(grad_sq ** 0.5),
            "weight_grad_mean_abs": float(utilization),
            "weight_grad_max_abs": float(abs_wg_max),
            "nonzero_weight_frac": (
                float(nonzero_w) / float(numel) if numel > 0 else 0.0
            ),
            "has_grad": bool(has_grad),
        }
    if missing_blocks:
        overall = "warn"
    elif not dead_blocks:
        overall = "pass"
    elif len(dead_blocks) == len(specs):
        overall = "fail"
    else:
        overall = "warn"
    return {
        "blocks": blocks,
        "active_blocks": active_blocks,
        "dead_blocks": dead_blocks,
        "missing_blocks": missing_blocks,
        "num_blocks": len(specs),
        "min_utilization": min_util,
        "status": overall,
    }


def masked_decision_tv(
    logits_a: Any,
    logits_b: Any,
    valid_mask: Any | None = None,
) -> float:
    """Mean total-variation distance between softmax decisions over valid actions.

    Invalid actions are excluded from both softmax distributions (masked decision
    distribution). Rows with no valid action contribute zero; non-finite logits over
    any valid action make the result ``nan`` so a gate fails closed.
    """
    import numpy as np

    a = _as_numpy_float64(logits_a)
    b = _as_numpy_float64(logits_b)
    if a.shape != b.shape:
        raise ValueError(f"logits shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim == 0:
        raise ValueError("logits must have at least one action dimension")
    a2 = a.reshape(-1, a.shape[-1])
    b2 = b.reshape(-1, b.shape[-1])
    if valid_mask is None:
        mask2 = np.ones_like(a2, dtype=bool)
    else:
        m = np.asarray(valid_mask, dtype=bool)
        if m.shape != a.shape:
            try:
                m = np.broadcast_to(m, a.shape)
            except ValueError as exc:
                raise ValueError(
                    f"valid_mask shape {m.shape} incompatible with {a.shape}"
                ) from exc
        mask2 = np.asarray(m, dtype=bool).reshape(-1, a2.shape[1])
    tv_sum = 0.0
    n_rows = 0
    for row in range(a2.shape[0]):
        m = mask2[row]
        if not bool(m.any()):
            continue
        av = a2[row, m]
        bv = b2[row, m]
        if not (np.all(np.isfinite(av)) and np.all(np.isfinite(bv))):
            return float("nan")
        a_shift = av - float(np.max(av))
        b_shift = bv - float(np.max(bv))
        pa = np.exp(a_shift)
        pb = np.exp(b_shift)
        pa = pa / float(np.sum(pa))
        pb = pb / float(np.sum(pb))
        tv_sum += 0.5 * float(np.sum(np.abs(pa - pb)))
        n_rows += 1
    if n_rows == 0:
        return 0.0
    return float(tv_sum) / float(n_rows)


def evaluate_neural_utilization_gate(
    *,
    model: Any | None = None,
    repr_health: dict[str, Any] | None = None,
    utilization_report: dict[str, Any] | None = None,
    counterfactual_tv: float | None = None,
    counterfactual_logits_a: Any | None = None,
    counterfactual_logits_b: Any | None = None,
    counterfactual_mask: Any | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate automatic neural-utilization / dye-gate diagnostics.

    Aggregates three pure-diagnostic checks:
      (a) per-new-feature-block weight x grad utilization (from ``model`` or
          ``utilization_report``),
      (b) ``cls_to_pool_ratio`` / ``final_cls_e90`` collapse check from
          ``repr_health``,
      (c) counterfactual masked-decision TV > threshold (``counterfactual_tv`` or
          computed from ``counterfactual_logits_a``/``_b`` + mask).

    Returns ``status`` in ``{"pass", "warn", "fail"}`` plus ``warnings``,
    ``failures``, ``flags``, ``checks``, and resolved ``thresholds``.
    """
    th = {
        "min_block_utilization": NEURAL_UTILIZATION_MIN_BLOCK_UTIL,
        "min_cls_to_pool_ratio": NEURAL_UTILIZATION_MIN_CLS_TO_POOL_RATIO,
        "min_final_cls_e90": float(NEURAL_UTILIZATION_MIN_FINAL_CLS_E90),
        "min_counterfactual_tv": NEURAL_UTILIZATION_MIN_COUNTERFACTUAL_TV,
    }
    if thresholds:
        for key, value in thresholds.items():
            if key in th and value is not None:
                th[key] = float(value)
    warnings: list[str] = []
    failures: list[str] = []
    flags: list[str] = []
    checks: dict[str, Any] = {}

    if utilization_report is None and model is not None:
        utilization_report = compute_new_feature_block_utilization(
            model,
            min_utilization=float(th["min_block_utilization"]),
        )
    if utilization_report is not None:
        u_status = str(utilization_report.get("status", "not_applicable"))
        dead = list(utilization_report.get("dead_blocks", []) or [])
        missing = list(utilization_report.get("missing_blocks", []) or [])
        checks["new_feature_blocks"] = {
            "status": u_status,
            "dead_blocks": dead,
            "missing_blocks": missing,
            "num_blocks": int(utilization_report.get("num_blocks", 0) or 0),
        }
        if u_status == "fail":
            failures.append(
                "NEW_FEATURE_BLOCKS_DEAD: all new-feature blocks have zero weight*grad"
            )
            flags.append("NEW_FEATURE_BLOCKS_DEAD")
        elif u_status == "warn":
            warnings.append(
                "NEW_FEATURE_BLOCKS_PARTIAL: dead/missing blocks="
                f"{','.join([*dead, *missing]) or 'unknown'}"
            )
            flags.append("NEW_FEATURE_BLOCKS_PARTIAL")
    else:
        checks["new_feature_blocks"] = {"status": "not_evaluated"}

    if repr_health is not None:
        cls_ratio = repr_health.get("cls_to_pool_ratio")
        cls_e90 = repr_health.get("final_cls_e90")
        reasons: list[str] = []
        min_ratio = float(th["min_cls_to_pool_ratio"])
        min_e90 = float(th["min_final_cls_e90"])
        if cls_ratio is not None:
            try:
                ratio_v = float(cls_ratio)
                if math.isfinite(ratio_v) and ratio_v < min_ratio:
                    reasons.append(f"cls_to_pool_ratio={ratio_v:.4f}<{min_ratio:.4f}")
            except (TypeError, ValueError):
                pass
        if cls_e90 is not None:
            try:
                e90_v = int(cls_e90)
                if float(e90_v) < min_e90:
                    reasons.append(f"final_cls_e90={e90_v}<{min_e90:g}")
            except (TypeError, ValueError):
                pass
        if reasons:
            failures.append("CLS_COLLAPSE: " + "; ".join(reasons))
            flags.append("CLS_COLLAPSE")
            checks["cls_readout"] = {
                "status": "fail",
                "cls_to_pool_ratio": cls_ratio,
                "final_cls_e90": cls_e90,
                "reasons": reasons,
            }
        else:
            checks["cls_readout"] = {
                "status": "pass",
                "cls_to_pool_ratio": cls_ratio,
                "final_cls_e90": cls_e90,
            }
    else:
        checks["cls_readout"] = {"status": "not_evaluated"}

    tv = counterfactual_tv
    if tv is None and counterfactual_logits_a is not None and counterfactual_logits_b is not None:
        tv = masked_decision_tv(
            counterfactual_logits_a,
            counterfactual_logits_b,
            counterfactual_mask,
        )
    if tv is not None:
        min_tv = float(th["min_counterfactual_tv"])
        try:
            tv_v = float(tv)
        except (TypeError, ValueError):
            tv_v = float("nan")
        if not math.isfinite(tv_v) or not (tv_v > min_tv):
            failures.append(
                f"COUNTERFACTUAL_TV_ZERO: tv={tv_v:.6g} <= min={min_tv:.6g}"
            )
            flags.append("COUNTERFACTUAL_TV_ZERO")
            checks["counterfactual_tv"] = {
                "status": "fail",
                "tv": tv_v,
                "min_counterfactual_tv": min_tv,
            }
        else:
            checks["counterfactual_tv"] = {
                "status": "pass",
                "tv": tv_v,
                "min_counterfactual_tv": min_tv,
            }
    else:
        checks["counterfactual_tv"] = {"status": "not_evaluated"}

    if failures:
        status = "fail"
    elif warnings:
        status = "warn"
    else:
        status = "pass"
    return {
        "status": status,
        "warnings": warnings,
        "failures": failures,
        "flags": flags,
        "checks": checks,
        "thresholds": th,
    }


def v42_layer_mix_weights(model: Any) -> list[float] | None:
    """Return softmax layer-mixing weights for ``use_v42_layer_fused_pma`` (or ``None``)."""
    if not bool(getattr(model, "use_v42_layer_fused_pma", False)):
        return None
    logits = getattr(model, "v42_layer_mix_logits", None)
    if logits is None:
        return None
    import torch

    w = torch.softmax(logits.detach().float(), dim=0)
    return [round(float(v), 6) for v in w.cpu().tolist()]


def v42_readout_gate_stats(model: Any) -> dict[str, Any]:
    """Return sigmoid gate summary statistics for v42 ``balance_gate`` readout."""
    mode = str(getattr(model, "v42_readout_mode", "legacy"))
    layer_fused = bool(getattr(model, "use_v42_layer_fused_pma", False))
    decoupled = bool(getattr(model, "use_v42_decoupled_readout", False)) or layer_fused
    mix_weights = v42_layer_mix_weights(model) if layer_fused else None
    if decoupled:
        import torch

        pol_gate = getattr(model, "v42_pol_readout_gate", None)
        val_gate = getattr(model, "v42_val_readout_gate", None)
        if pol_gate is None and val_gate is None:
            res: dict[str, Any] = {
                "enabled": False,
                "mode": mode,
                "decoupled": True,
                "mean": None,
                "min": None,
                "max": None,
                "pct_above_50": None,
                "pol_mean": None,
                "pol_min": None,
                "pol_max": None,
                "pol_pct_above_50": None,
                "val_mean": None,
                "val_min": None,
                "val_max": None,
                "val_pct_above_50": None,
            }
            if layer_fused:
                res["layer_mix_weights"] = mix_weights
            return res

        def _summary(gate: Any) -> dict[str, float] | None:
            if gate is None:
                return None
            g = torch.sigmoid(gate.detach().float())
            return {
                "mean": round(float(g.mean().item()), 6),
                "min": round(float(g.min().item()), 6),
                "max": round(float(g.max().item()), 6),
                "pct_above_50": round(
                    float((g > 0.5).float().mean().item() * 100.0), 2
                ),
            }

        pol = _summary(pol_gate)
        val = _summary(val_gate)
        parts = [gate for gate in (pol_gate, val_gate) if gate is not None]
        g_all = torch.sigmoid(torch.cat([g.detach().float().reshape(-1) for g in parts]))
        res = {
            "enabled": True,
            "mode": mode,
            "decoupled": True,
            "mean": round(float(g_all.mean().item()), 6),
            "min": round(float(g_all.min().item()), 6),
            "max": round(float(g_all.max().item()), 6),
            "pct_above_50": round(
                float((g_all > 0.5).float().mean().item() * 100.0), 2
            ),
            "pol_mean": pol["mean"] if pol is not None else None,
            "pol_min": pol["min"] if pol is not None else None,
            "pol_max": pol["max"] if pol is not None else None,
            "pol_pct_above_50": (
                pol["pct_above_50"] if pol is not None else None
            ),
            "val_mean": val["mean"] if val is not None else None,
            "val_min": val["min"] if val is not None else None,
            "val_max": val["max"] if val is not None else None,
            "val_pct_above_50": (
                val["pct_above_50"] if val is not None else None
            ),
        }
        if layer_fused:
            res["layer_mix_weights"] = mix_weights
        return res
    gate = getattr(model, "v42_readout_gate", None)
    if gate is None:
        return {
            "enabled": False,
            "mode": mode,
            "mean": None,
            "min": None,
            "max": None,
            "pct_above_50": None,
        }
    import torch

    g = torch.sigmoid(gate.detach().float())
    return {
        "enabled": True,
        "mode": mode,
        "mean": round(float(g.mean().item()), 6),
        "min": round(float(g.min().item()), 6),
        "max": round(float(g.max().item()), 6),
        "pct_above_50": round(float((g > 0.5).float().mean().item() * 100.0), 2),
    }


def v42_readout_branch_norms_for_batch(
    model: Any,
    global_feats: Any,
    group_feats: Any,
    cat_ids: Any,
    pad_mask: Any,
    *,
    max_batch: int = 32,
) -> dict[str, Any]:
    """Slice batched token tensors (including per-group list) then compute branch norms.

    ``native_token_tensors`` returns ``group_feats`` as a list of per-group
    tensors ``[B, slots, dim]``; every group tensor must be sliced on its
    leading batch dimension instead of slicing the Python list itself.
    """
    n_b = min(max(0, int(max_batch)), int(global_feats.shape[0]))
    slices = list(group_feats)
    return v42_readout_branch_norms(
        model,
        global_feats[:n_b],
        [g[:n_b] for g in slices],
        cat_ids[:n_b],
        pad_mask[:n_b],
    )


def v42_readout_branch_norms(
    model: Any,
    global_feats: Any,
    group_feats: Any,
    cat_ids: Any,
    pad_mask: Any,
) -> dict[str, Any]:
    """Read-only L2 norm diagnostics for v42 readout branches across all modes.

    Safe for ``"legacy"``, ``"replace"``, and ``"balance_gate"``. Uses a
    ``torch.no_grad()`` forward pass and removes temporary hooks unconditionally.
    """
    import torch

    mode = str(getattr(model, "v42_readout_mode", "legacy"))
    layer_fused = bool(getattr(model, "use_v42_layer_fused_pma", False))
    decoupled = bool(getattr(model, "use_v42_decoupled_readout", False)) or layer_fused
    mix_weights = v42_layer_mix_weights(model) if layer_fused else None
    if int(global_feats.shape[0]) == 0:
        out: dict[str, Any] = {
            "mode": mode,
            "cls_l3_norm": 0.0,
            "pooled_norm": 0.0,
            "final_cls_norm": 0.0,
            "pooled_to_cls_ratio": 0.0,
        }
        if decoupled:
            out.update(
                {
                    "decoupled": True,
                    "pol_pooled_norm": 0.0,
                    "val_pooled_norm": 0.0,
                    "pol_final_cls_norm": 0.0,
                    "val_final_cls_norm": 0.0,
                }
            )
        if layer_fused:
            out.update(
                {
                    "pol_pma_norm": 0.0,
                    "val_pma_norm": 0.0,
                    "layer_mix_weights": mix_weights,
                }
            )
        return out
    captured: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []

    readout_proj = getattr(model, "v41_cls_readout_proj", None)
    if readout_proj is not None and hasattr(readout_proj, "register_forward_hook"):

        def _capture_pooled(_mod: Any, _inp: Any, out: Any) -> None:
            if isinstance(out, torch.Tensor):
                captured["pooled"] = out.detach().float()

        hooks.append(readout_proj.register_forward_hook(_capture_pooled))

    if decoupled:
        pairs: tuple[tuple[str, str], ...] = (
            (
                ("pol_pma", "v42_pol_pma_proj"),
                ("val_pma", "v42_val_pma_proj"),
            )
            if layer_fused
            else (
                ("pol_pooled", "pol_readout_proj"),
                ("val_pooled", "val_readout_proj"),
            )
        )
        for key, attr in pairs:
            proj = getattr(model, attr, None)
            if proj is not None and hasattr(proj, "register_forward_hook"):

                def _capture_branch(
                    _mod: Any,
                    _inp: Any,
                    out: Any,
                    *,
                    _key: str = key,
                ) -> None:
                    if isinstance(out, torch.Tensor):
                        captured[_key] = out.detach().float()

                hooks.append(proj.register_forward_hook(_capture_branch))

    try:
        with torch.no_grad():
            if decoupled:
                (
                    pol_out,
                    _hand_out,
                    _hand_pad,
                    encoded,
                    full_pad_mask,
                    _l2_enc,
                    val_out,
                ) = model._encode_sequence_raw_full(
                    global_feats, group_feats, cat_ids, pad_mask
                )
                cls_l3 = encoded[:, 0, :].detach().float()
                final_cls = pol_out.detach().float()
                val_final_cls = val_out.detach().float()
                pol_pooled = (
                    captured.get("pol_pma")
                    if layer_fused
                    else captured.get("pol_pooled")
                )
                val_pooled = (
                    captured.get("val_pma")
                    if layer_fused
                    else captured.get("val_pooled")
                )
                if pol_pooled is None or val_pooled is None:
                    ent = encoded[:, 1:, :].detach().float()
                    valid = (
                        (~full_pad_mask[:, 1:].to(device=ent.device, dtype=torch.bool))
                        .float()
                        .unsqueeze(-1)
                    )
                    fallback_pooled = (ent * valid).sum(dim=1) / valid.sum(
                        dim=1
                    ).clamp(min=1.0)
                    if pol_pooled is None:
                        pol_pooled = fallback_pooled
                    if val_pooled is None:
                        val_pooled = fallback_pooled
                cls_l3_norm = float(cls_l3.norm(dim=-1).mean().item())
                pol_pooled_norm = float(pol_pooled.norm(dim=-1).mean().item())
                val_pooled_norm = float(val_pooled.norm(dim=-1).mean().item())
                pol_final_norm = float(final_cls.norm(dim=-1).mean().item())
                val_final_norm = float(val_final_cls.norm(dim=-1).mean().item())
                pooled_norm = pol_pooled_norm
                final_cls_norm = pol_final_norm
            else:
                cls_out, _hand_out, _hand_pad, encoded, full_pad_mask, _l2_enc = (
                    model._encode_sequence_raw(
                        global_feats, group_feats, cat_ids, pad_mask
                    )
                )
                cls_l3 = encoded[:, 0, :].detach().float()
                final_cls = cls_out.detach().float()
                pooled = captured.get("pooled")
                if pooled is None:
                    ent = encoded[:, 1:, :].detach().float()
                    valid = (
                        (~full_pad_mask[:, 1:].to(device=ent.device, dtype=torch.bool))
                        .float()
                        .unsqueeze(-1)
                    )
                    pooled = (ent * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
                cls_l3_norm = float(cls_l3.norm(dim=-1).mean().item())
                pooled_norm = float(pooled.norm(dim=-1).mean().item())
                final_cls_norm = float(final_cls.norm(dim=-1).mean().item())
    finally:
        for hk in hooks:
            with contextlib.suppress(Exception):
                hk.remove()

    pooled_to_cls_ratio = pooled_norm / max(cls_l3_norm, 1e-12)
    out = {
        "mode": mode,
        "cls_l3_norm": round(cls_l3_norm, 6),
        "pooled_norm": round(pooled_norm, 6),
        "final_cls_norm": round(final_cls_norm, 6),
        "pooled_to_cls_ratio": round(pooled_to_cls_ratio, 6),
    }
    if decoupled:
        out.update(
            {
                "decoupled": True,
                "pol_pooled_norm": round(pol_pooled_norm, 6),
                "val_pooled_norm": round(val_pooled_norm, 6),
                "pol_final_cls_norm": round(pol_final_norm, 6),
                "val_final_cls_norm": round(val_final_norm, 6),
            }
        )
    if layer_fused:
        out.update(
            {
                "pol_pma_norm": round(pol_pooled_norm, 6),
                "val_pma_norm": round(val_pooled_norm, 6),
                "layer_mix_weights": mix_weights,
            }
        )
    return out


# Role-based aliases preserving backward compatibility for legacy callers.
layer_mix_weights = v42_layer_mix_weights
readout_gate_stats = v42_readout_gate_stats
readout_branch_norms = v42_readout_branch_norms
