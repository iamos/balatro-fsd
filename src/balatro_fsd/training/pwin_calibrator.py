"""0-key per-deck Platt calibrator for undiscounted p_win logits.

Stores 30 float parameters ``(a_d, b_d)`` across the 15 canonical decks as
checkpoint metadata (``ckpt["pwin_deck_calibrator"]`` or
``ckpt["meta"]["pwin_deck_calibrator"]``), adding **0 keys** to
``state_dict`` / ``ema_state_dict`` and never touching policy logits
(``max_logit_diff == 0.0``).

All fitting, logit transforms, and probability calculations execute strictly
in ``float32``. Unknown decks fall back to identity ``(1.0, 0.0)``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from balatro_fsd.training.obs_versions import V9_DECK_KEYS

CANONICAL_15_DECKS: tuple[str, ...] = tuple(V9_DECK_KEYS)
DECK_CALIBRATOR_SCHEMA = "per_deck_platt_v1"
CHECKPOINT_META_KEY = "pwin_deck_calibrator"
IDENTITY_PARAMS: tuple[float, float] = (1.0, 0.0)
_PROB_EPS = 1.0e-6


def _require_torch() -> None:
    if torch is None or F is None:
        raise RuntimeError("torch is required for PerDeckPlattCalibrator")


def _normalize_deck_name(deck: Any) -> str:
    return str(deck).strip().lower()


def _normalize_deck_sequence(decks: str | Sequence[Any] | np.ndarray, n: int) -> list[str]:
    if isinstance(decks, str):
        name = _normalize_deck_name(decks)
        return [name] * n
    if isinstance(decks, np.ndarray):
        arr = decks.reshape(-1)
        if arr.size == 1 and n > 1:
            return [_normalize_deck_name(arr[0])] * n
        if arr.size != n:
            raise ValueError(f"decks length mismatch: got {arr.size}, expected {n}")
        return [_normalize_deck_name(x) for x in arr]
    seq = list(decks)
    if len(seq) == 1 and n > 1:
        return [_normalize_deck_name(seq[0])] * n
    if len(seq) != n:
        raise ValueError(f"decks length mismatch: got {len(seq)}, expected {n}")
    return [_normalize_deck_name(x) for x in seq]


def compute_episode_length_weights(
    episode_lengths: Any,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Return inverse episode-length weights ``1 / max(ep_len, 1)`` in float32."""
    lengths = np.asarray(episode_lengths, dtype=np.float64).reshape(-1)
    if lengths.size == 0:
        return np.empty((0,), dtype=np.float32)
    if not np.all(np.isfinite(lengths)):
        raise ValueError("episode_lengths must be finite")
    safe_len = np.maximum(lengths, 1.0)
    w = 1.0 / safe_len
    if normalize:
        mean_w = float(np.mean(w))
        if mean_w > 0.0:
            w = w / mean_w
    return w.astype(np.float32)


def _resolve_weights(
    n: int,
    *,
    episode_lengths: Any = None,
    sample_weights: Any = None,
) -> np.ndarray:
    if sample_weights is not None:
        w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w.size != n:
            raise ValueError(f"sample_weights length mismatch: got {w.size}, expected {n}")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("sample_weights must be finite and non-negative")
        return w.astype(np.float32)
    if episode_lengths is not None:
        lengths = np.asarray(episode_lengths, dtype=np.float64).reshape(-1)
        if lengths.size != n:
            raise ValueError(
                f"episode_lengths length mismatch: got {lengths.size}, expected {n}"
            )
        return compute_episode_length_weights(lengths, normalize=True)
    return np.ones((n,), dtype=np.float32)


def probs_to_logits_fp32(probs: Any, *, eps: float = _PROB_EPS) -> np.ndarray:
    """Safely convert probabilities to fp32 logits with clipping."""
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p = np.clip(p, float(eps), 1.0 - float(eps))
    logits = np.log(p / (1.0 - p))
    return logits.astype(np.float32)


def _sigmoid_fp32_np(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    out = np.empty_like(xf, dtype=np.float32)
    pos = xf >= 0.0
    out[pos] = (1.0 / (1.0 + np.exp(-np.clip(xf[pos], -88.0, 88.0)))).astype(np.float32)
    neg = ~pos
    exp_x = np.exp(np.clip(xf[neg], -88.0, 88.0)).astype(np.float32)
    out[neg] = (exp_x / (1.0 + exp_x)).astype(np.float32)
    return out


def compute_game_weighted_ece(
    probs: Any,
    targets: Any,
    sample_weights: Any = None,
    *,
    n_bins: int = 15,
) -> float:
    """Compute weighted Expected Calibration Error (ECE) over ``n_bins`` uniform bins."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    if p.shape != y.shape or p.size == 0:
        raise ValueError("probs/targets shape mismatch or empty")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(y)):
        raise ValueError("probs/targets must be finite")
    p = np.clip(p, 0.0, 1.0)
    if sample_weights is None:
        w = np.ones((p.size,), dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
        if w.shape != p.shape:
            raise ValueError("sample_weights shape mismatch")
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("sample_weights must be finite and non-negative")
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return 0.0
    bins = np.floor(p * n_bins).astype(np.int64)
    bins = np.clip(bins, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        wb = float(np.sum(w[mask]))
        if wb <= 0.0:
            continue
        mean_p = float(np.sum(w[mask] * p[mask]) / wb)
        mean_y = float(np.sum(w[mask] * y[mask]) / wb)
        ece += (wb / total_w) * abs(mean_p - mean_y)
    return float(ece)


def _weighted_nll(
    probs: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    eps: float = _PROB_EPS,
) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(targets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        return 0.0
    nll = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(np.sum(w * nll) / total_w)


def _default_params() -> dict[str, tuple[float, float]]:
    return {deck: IDENTITY_PARAMS for deck in CANONICAL_15_DECKS}


@dataclass
class PerDeckPlattCalibrator:
    """Per-deck affine Platt scaling ``a_d * logit + b_d`` (30 floats across 15 decks).

    Positive slope ``a_d > 0`` is enforced during fitting via ``exp(log_a)``
    with safe clamping. Unknown decks always fall back to identity ``(1.0, 0.0)``.
    """

    params: dict[str, tuple[float, float]] = field(default_factory=_default_params)
    canonical_decks: tuple[str, ...] = CANONICAL_15_DECKS

    def __post_init__(self) -> None:
        normalized: dict[str, tuple[float, float]] = {}
        for deck in self.canonical_decks:
            key = _normalize_deck_name(deck)
            pair = self.params.get(key, IDENTITY_PARAMS)
            a, b = float(pair[0]), float(pair[1])
            if not (math.isfinite(a) and a > 0.0 and math.isfinite(b)):
                raise ValueError(f"invalid Platt params for {key}: {(a, b)}")
            normalized[key] = (a, b)
        self.params = normalized

    def get_params(self, deck: str) -> tuple[float, float]:
        """Return ``(a_d, b_d)`` for ``deck``, or ``(1.0, 0.0)`` for unknown decks."""
        return self.params.get(_normalize_deck_name(deck), IDENTITY_PARAMS)

    def _ab_arrays_fp32(self, deck_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
        a_arr = np.empty((len(deck_list),), dtype=np.float32)
        b_arr = np.empty((len(deck_list),), dtype=np.float32)
        for i, d in enumerate(deck_list):
            a_val, b_val = self.params.get(d, IDENTITY_PARAMS)
            a_arr[i] = np.float32(a_val)
            b_arr[i] = np.float32(b_val)
        return a_arr, b_arr

    def transform_logits(
        self,
        logits: Any,
        decks: str | Sequence[Any] | np.ndarray,
    ) -> Any:
        """Apply per-deck affine transform strictly in float32.

        Never modifies input tensors in-place and never touches policy logits.
        """
        is_tensor = torch is not None and isinstance(logits, torch.Tensor)
        if is_tensor:
            x = logits.detach().to(dtype=torch.float32)
            flat = x.reshape(-1)
            deck_list = _normalize_deck_sequence(decks, int(flat.numel()))
            a_np, b_np = self._ab_arrays_fp32(deck_list)
            a_t = torch.from_numpy(a_np).to(device=x.device, dtype=torch.float32)
            b_t = torch.from_numpy(b_np).to(device=x.device, dtype=torch.float32)
            out = (a_t * flat + b_t).reshape(x.shape)
            return out.to(dtype=torch.float32)

        x_np = np.asarray(logits, dtype=np.float32)
        flat_np = x_np.reshape(-1)
        deck_list = _normalize_deck_sequence(decks, int(flat_np.size))
        a_np, b_np = self._ab_arrays_fp32(deck_list)
        out_np = (a_np * flat_np + b_np).astype(np.float32, copy=False)
        return out_np.reshape(x_np.shape)

    def predict_proba(
        self,
        logits: Any,
        decks: str | Sequence[Any] | np.ndarray,
    ) -> Any:
        """Return calibrated ``p_win`` probabilities strictly in float32."""
        cal_logits = self.transform_logits(logits, decks)
        if torch is not None and isinstance(cal_logits, torch.Tensor):
            return torch.sigmoid(cal_logits.to(dtype=torch.float32))
        return _sigmoid_fp32_np(np.asarray(cal_logits, dtype=np.float32))

    def fit(
        self,
        logits: Any,
        targets: Any,
        decks: str | Sequence[Any] | np.ndarray,
        *,
        episode_lengths: Any = None,
        sample_weights: Any = None,
        l2_reg: float = 1.0e-2,
        max_iter: int = 200,
        min_samples_per_deck: int = 1,
    ) -> PerDeckPlattCalibrator:
        """Fit ``(a_d, b_d)`` per deck via game-weighted fp32 NLL minimization (L-BFGS).

        Regularizes toward identity ``(1.0, 0.0)`` so empty or single-class decks
        remain numerically well-behaved. ``a_d > 0`` is guaranteed via ``exp(log_a)``.
        """
        _require_torch()
        if isinstance(logits, torch.Tensor):
            x_np = logits.detach().cpu().to(dtype=torch.float32).numpy().reshape(-1)
        else:
            x_np = np.asarray(logits, dtype=np.float32).reshape(-1)
        if isinstance(targets, torch.Tensor):
            y_np = targets.detach().cpu().to(dtype=torch.float32).numpy().reshape(-1)
        else:
            y_np = np.asarray(targets, dtype=np.float32).reshape(-1)
        n = int(x_np.size)
        if n == 0 or y_np.size != n:
            raise ValueError(f"logits/targets mismatch or empty: {n} vs {y_np.size}")
        if not np.all(np.isfinite(x_np)) or not np.all(np.isfinite(y_np)):
            raise ValueError("logits and targets must be finite")
        deck_list = _normalize_deck_sequence(decks, n)
        w_np = _resolve_weights(
            n, episode_lengths=episode_lengths, sample_weights=sample_weights
        )
        reg = max(0.0, float(l2_reg))
        min_n = max(1, int(min_samples_per_deck))

        deck_arr = np.asarray(deck_list, dtype=object)
        new_params: dict[str, tuple[float, float]] = {}
        for deck in self.canonical_decks:
            key = _normalize_deck_name(deck)
            mask = deck_arr == key
            cnt = int(np.sum(mask))
            if cnt < min_n:
                new_params[key] = IDENTITY_PARAMS
                continue
            w_sub = w_np[mask].astype(np.float32)
            w_sum = float(np.sum(w_sub))
            if w_sum <= 0.0:
                new_params[key] = IDENTITY_PARAMS
                continue
            x_t = torch.from_numpy(np.ascontiguousarray(x_np[mask], dtype=np.float32))
            y_t = torch.from_numpy(np.ascontiguousarray(y_np[mask], dtype=np.float32))
            w_t = torch.from_numpy(
                np.ascontiguousarray(w_sub / np.float32(w_sum), dtype=np.float32)
            )

            log_a = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.LBFGS(
                [log_a, b],
                lr=1.0,
                max_iter=max(1, int(max_iter)),
                line_search_fn="strong_wolfe",
            )

            def closure(
                _opt: torch.optim.LBFGS = opt,
                _log_a: torch.Tensor = log_a,
                _b: torch.Tensor = b,
                _x_t: torch.Tensor = x_t,
                _y_t: torch.Tensor = y_t,
                _w_t: torch.Tensor = w_t,
            ) -> torch.Tensor:
                _opt.zero_grad()
                a_pos = torch.exp(torch.clamp(_log_a, min=-6.0, max=4.0))
                z = a_pos * _x_t + _b
                bce = F.binary_cross_entropy_with_logits(z, _y_t, reduction="none")
                nll = torch.sum(_w_t * bce)
                penalty = reg * ((a_pos - 1.0) ** 2 + _b**2).sum()
                loss = nll + penalty
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                a_fit = float(torch.exp(torch.clamp(log_a, min=-6.0, max=4.0)).item())
                b_fit = float(b.item())
            if not (math.isfinite(a_fit) and a_fit > 0.0 and math.isfinite(b_fit)):
                new_params[key] = IDENTITY_PARAMS
            else:
                new_params[key] = (a_fit, b_fit)

        self.params = new_params
        return self

    def to_checkpoint_meta(self) -> dict[str, Any]:
        """Serialize as a compact JSON-safe dict (30 floats across 15 canonical decks)."""
        return {
            "schema": DECK_CALIBRATOR_SCHEMA,
            "decks": list(self.canonical_decks),
            "n_decks": len(self.canonical_decks),
            "n_floats": 2 * len(self.canonical_decks),
            "params": {
                deck: {
                    "a": float(self.params.get(deck, IDENTITY_PARAMS)[0]),
                    "b": float(self.params.get(deck, IDENTITY_PARAMS)[1]),
                }
                for deck in self.canonical_decks
            },
        }

    @classmethod
    def from_checkpoint_meta(cls, meta: Mapping[str, Any]) -> PerDeckPlattCalibrator:
        """Restore calibrator from checkpoint metadata dict."""
        if not isinstance(meta, Mapping):
            raise ValueError(f"calibrator meta must be a mapping, got {type(meta).__name__}")
        schema = meta.get("schema")
        if schema != DECK_CALIBRATOR_SCHEMA:
            raise ValueError(
                f"unsupported calibrator schema: {schema!r} (expected {DECK_CALIBRATOR_SCHEMA!r})"
            )
        raw_params = meta.get("params")
        if not isinstance(raw_params, Mapping):
            raise ValueError("calibrator meta missing 'params' mapping")
        parsed: dict[str, tuple[float, float]] = {}
        for deck in CANONICAL_15_DECKS:
            entry = raw_params.get(deck)
            if entry is None:
                parsed[deck] = IDENTITY_PARAMS
                continue
            if not isinstance(entry, Mapping) or "a" not in entry or "b" not in entry:
                raise ValueError(f"invalid calibrator entry for deck {deck!r}: {entry!r}")
            parsed[deck] = (float(entry["a"]), float(entry["b"]))
        return cls(params=parsed, canonical_decks=CANONICAL_15_DECKS)

    def attach_to_checkpoint_meta(
        self,
        ckpt_dict: Mapping[str, Any],
        *,
        key: str = CHECKPOINT_META_KEY,
        use_meta_subdict: bool = False,
    ) -> dict[str, Any]:
        """Return a shallow copy of ``ckpt_dict`` with 0-key calibrator metadata attached.

        ``state_dict`` and ``ema_state_dict`` are never modified (0 keys added).
        """
        out = dict(ckpt_dict)
        payload = self.to_checkpoint_meta()
        if use_meta_subdict:
            existing_meta = out.get("meta")
            if existing_meta is None:
                new_meta: dict[str, Any] = {}
            elif isinstance(existing_meta, Mapping):
                new_meta = dict(existing_meta)
            else:
                raise ValueError(
                    f"ckpt['meta'] must be a mapping, got {type(existing_meta).__name__}"
                )
            new_meta[key] = payload
            out["meta"] = new_meta
        else:
            out[key] = payload
        return out

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_checkpoint_meta(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> PerDeckPlattCalibrator:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_checkpoint_meta(payload)


def _metric_block(
    probs: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    n_bins: int,
) -> dict[str, float]:
    w_sum = float(np.sum(weights))
    if probs.size == 0 or w_sum <= 0.0:
        return {
            "ece": 0.0,
            "signed_bias": 0.0,
            "nll": 0.0,
            "mean_pred": 0.0,
            "mean_target": 0.0,
            "count": 0.0,
            "weight_sum": 0.0,
        }
    p64 = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y64 = np.asarray(targets, dtype=np.float64)
    w64 = np.asarray(weights, dtype=np.float64)
    mean_pred = float(np.sum(w64 * p64) / w_sum)
    mean_target = float(np.sum(w64 * y64) / w_sum)
    return {
        "ece": round(compute_game_weighted_ece(p64, y64, w64, n_bins=n_bins), 6),
        "signed_bias": round(mean_pred - mean_target, 6),
        "nll": round(_weighted_nll(p64, y64, w64), 6),
        "mean_pred": round(mean_pred, 6),
        "mean_target": round(mean_target, 6),
        "count": float(probs.size),
        "weight_sum": round(w_sum, 6),
    }


def calibration_report(
    raw_logits: Any,
    targets: Any,
    decks: str | Sequence[Any] | np.ndarray,
    *,
    calibrator: PerDeckPlattCalibrator | None = None,
    episode_lengths: Any = None,
    sample_weights: Any = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute overall and per-deck pre/post calibration metrics (including ``b_plasma``)."""
    if torch is not None and isinstance(raw_logits, torch.Tensor):
        logits_np = raw_logits.detach().cpu().to(dtype=torch.float32).numpy().reshape(-1)
    else:
        logits_np = np.asarray(raw_logits, dtype=np.float32).reshape(-1)
    if torch is not None and isinstance(targets, torch.Tensor):
        y_np = targets.detach().cpu().to(dtype=torch.float32).numpy().reshape(-1)
    else:
        y_np = np.asarray(targets, dtype=np.float32).reshape(-1)
    n = int(logits_np.size)
    if n == 0 or y_np.size != n:
        raise ValueError("raw_logits/targets shape mismatch or empty")
    deck_list = _normalize_deck_sequence(decks, n)
    w_np = _resolve_weights(
        n, episode_lengths=episode_lengths, sample_weights=sample_weights
    )
    pre_probs = _sigmoid_fp32_np(logits_np)
    post_probs = (
        np.asarray(calibrator.predict_proba(logits_np, deck_list), dtype=np.float32)
        if calibrator is not None
        else pre_probs
    )
    overall = {
        "pre": _metric_block(pre_probs, y_np, w_np, n_bins=n_bins),
        "post": _metric_block(post_probs, y_np, w_np, n_bins=n_bins),
    }
    deck_arr = np.asarray(deck_list, dtype=object)
    present_decks = sorted(set(deck_list))
    per_deck: dict[str, dict[str, Any]] = {}
    for d in present_decks:
        mask = deck_arr == d
        a_val, b_val = (
            calibrator.get_params(d) if calibrator is not None else IDENTITY_PARAMS
        )
        per_deck[d] = {
            "a": round(float(a_val), 6),
            "b": round(float(b_val), 6),
            "pre": _metric_block(pre_probs[mask], y_np[mask], w_np[mask], n_bins=n_bins),
            "post": _metric_block(post_probs[mask], y_np[mask], w_np[mask], n_bins=n_bins),
        }
    return {
        "schema": DECK_CALIBRATOR_SCHEMA,
        "n_bins": int(n_bins),
        "game_weighted": episode_lengths is not None or sample_weights is not None,
        "overall": overall,
        "per_deck": per_deck,
        "b_plasma": per_deck.get("b_plasma"),
    }
