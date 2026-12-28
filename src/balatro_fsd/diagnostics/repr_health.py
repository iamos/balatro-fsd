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

    def _er(s: torch.Tensor) -> float:
        total = s.sum()
        if float(total.item()) <= 1e-12:
            return 0.0
        p = s / (total + 1e-12)
        ent = -(p * torch.log(p + 1e-12)).sum()
        return float(torch.exp(ent).item())

    def _energy_dims(s: torch.Tensor, thresh: float) -> int:
        e = s * s
        total = e.sum()
        if float(total.item()) <= 1e-12:
            return 0
        cum = torch.cumsum(e, dim=0) / (total + 1e-12)
        return int((cum < thresh).sum().item()) + 1

    return {
        "n_samples": n,
        "dim": d,
        "eff_rank_ctr": round(_er(s_ctr), 2),
        "eff_rank_unctr": round(_er(s_unctr), 2),
        "e90": _energy_dims(s_ctr, 0.90),
        "e95": _energy_dims(s_ctr, 0.95),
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
    ) -> dict[str, float | None]:
        games = self._observed_games(outcomes)
        if not games:
            return {
                "ece": None,
                "ece_game_weighted": None,
                "brier": None,
                "brier_game_weighted": None,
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
        return {
            "ece": round(ece, 4),
            "ece_game_weighted": round(ece_game, 4),
            "brier": round(brier_step, 4),
            "brier_game_weighted": round(brier_game, 4),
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
        play_action_id: int = _PTR_PLAY,
        discard_action_id: int = _PTR_DISCARD,
        sell_joker_action_id: int = _PTR_SELL_JOKER,
    ) -> None:
        k = len(seeds)
        for row in range(k):
            if int(phases_np[row]) != 1:
                continue
            act = int(actions_np[row])
            if act == sell_joker_action_id and not (
                is_verdant_leaf is not None and bool(is_verdant_leaf[row])
            ):
                self._combat_sell_joker_count += 1
                self._combat_sell_joker_seeds.add(str(seeds[row]))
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
        pwin_ece = repr_health.get("val_ece_pwin")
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
