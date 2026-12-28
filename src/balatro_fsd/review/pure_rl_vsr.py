"""Pure-RL Variance-Selected Review (VSR) + Ante 1-3 counterfactual ExIt.

Zero human categories / zero strategy heuristics:
- Review states are selected from failed runs strictly by public calibrated
  ``p_win_prob`` outcome variance ``u = p_win * (1 - p_win)`` top-quantile and
  by failure-run Ante 1-3 ``PublicSnapshotRing<3>`` ante-transition anchors.
- Every selected anchor captures a public-only ``jackdaw.player_view/1``
  snapshot (no raw Game / RNG / hidden deck) and evaluates legal top-M policy
  candidates through public-snapshot closed-loop tasks with explicit
  candidate-independent paired-CRN world seeds.
- Acceptance uses the strict primary paired ``p_win`` gate only (tie-break OFF);
  no ``combat_panic_sell`` / ``shop_skip`` / positive-mining cluster logic is
  called anywhere in this pipeline.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

from balatro_fsd.cli_presets import (
    V39D_EXIT_SEED_MAX_INDEX,
    V39D_NUM_SEEDS,
    V39D_RESERVED_SEED_WINDOWS,
    V39D_SEED_END,
    V39D_SEED_START,
    validate_v39d_seed_ids,
    validate_v39d_seed_window,
)
from balatro_fsd.review.postgame_review import (
    EXIT_TRAIN_PREFIX,
    NUM_MACRO_ACTIONS,
    NUM_POINTER_ACTION_TYPES,
    PHASE_NAMES,
    POINTER_ENTITY_ACTION_TYPES,
    POINTER_ENTITY_SEQ_LEN,
    CandidateSpec,
    DecisionView,
    InflectionClassification,
    InflectionReview,
    PointerAction,
    PooledClosedLoopBackend,
    PublicObs,
    ReviewConfig,
    _card_target_candidates_for_row,
    _decode_action_type_mask,
    _decode_entity_masks,
    _eval_batch,
    _make_public_obs_from_buffers,
    _masked_log_softmax_1d,
    _masked_log_softmax_rows,
    _run_obs_buffers,
    _run_seed_outcomes,
    _select_rollout_mode_and_steps,
    build_policy_candidates,
    decode_global_features,
    exit_train_seeds,
    fresh_world_seed_ids,
    load_review_model,
    public_obs_digest,
    validate_exit_train_seed,
    validate_paired_rollout_seeds,
    write_exit_dataset,
)

VSR_REPORT_SCHEMA = "v39d_pure_rl_vsr_report_v1"
VSR_SELECTION_POLICY = "outcome_variance_top_q"
VSR_SOURCE_VARIANCE = "outcome_variance_top_q"
VSR_SOURCE_RING = "failure_ante_ring"
VSR_ANCHOR_ANTE_MIN = 1
VSR_ANCHOR_ANTE_MAX = 3
VSR_ALLOWED_CATEGORIES = frozenset(PHASE_NAMES)


def _require_torch_numpy() -> None:
    if np is None or torch is None:
        raise RuntimeError("numpy and torch are required for pure-RL VSR")


def _validate_vsr_replay_seed(
    seed: Any, *, exit_seed_max_index: int
) -> tuple[str, int]:
    valid_seed = validate_exit_train_seed(
        str(seed), max_index=int(exit_seed_max_index)
    )
    seed_index = int(valid_seed[len(EXIT_TRAIN_PREFIX) :])
    if not (V39D_SEED_START <= seed_index <= V39D_SEED_END):
        raise ValueError(
            f"v39d seed {valid_seed!r} outside EXIT_TRAIN_{V39D_SEED_START}..{V39D_SEED_END}"
        )
    return valid_seed, seed_index


def _ordered_lost_seed_ids(
    lost_rows: Sequence[Mapping[str, Any]], *, exit_seed_max_index: int
) -> list[str]:
    ordered_rows = sorted(
        lost_rows,
        key=lambda row: int(str(row.get("seed", "")).split("_")[-1]),
    )
    seeds: list[str] = []
    seen: set[str] = set()
    for row in ordered_rows:
        seed, _seed_index = _validate_vsr_replay_seed(
            row.get("seed", ""), exit_seed_max_index=int(exit_seed_max_index)
        )
        if seed in seen:
            raise ValueError(f"duplicate lost seed {seed!r} in pass1 replay")
        seen.add(seed)
        seeds.append(seed)
    return seeds


def _validate_replay_seed_list(
    seeds: Sequence[Any], *, exit_seed_max_index: int
) -> list[str]:
    validated: list[str] = []
    seen: set[str] = set()
    for raw_seed in seeds:
        seed, _seed_index = _validate_vsr_replay_seed(
            raw_seed, exit_seed_max_index=int(exit_seed_max_index)
        )
        if seed in seen:
            raise ValueError(f"duplicate seed {seed!r} in pass2 replay seed list")
        seen.add(seed)
        validated.append(seed)
    return validated


def _replay_seed_chunks(seeds: Sequence[str], replay_slots: int) -> list[list[str]]:
    """Split replay seeds with the exact pass1 chunk size and ordering."""
    if not seeds:
        return []
    chunk_size = max(1, min(int(replay_slots), len(seeds)))
    return [
        list(seeds[start : start + chunk_size])
        for start in range(0, len(seeds), chunk_size)
    ]


def _select_pass2_replay_chunks(
    *,
    anchor_seeds: Sequence[str],
    pass1_lost_seeds: Sequence[str] | None,
    replay_slots: int,
    exit_seed_max_index: int,
) -> tuple[list[list[str]], list[list[str]]]:
    """Return ``(all_chunks, replay_chunks)`` for pass2 hard-seed replay.

    With ``pass1_lost_seeds``, chunking mirrors pass1 exactly and only chunks
    containing at least one selected-anchor seed are replayed. Without it, the
    legacy anchor-seed-only chunking is used for API compatibility.
    """
    ordered_anchor_seeds = sorted(
        set(anchor_seeds),
        key=lambda s: int(s[len(EXIT_TRAIN_PREFIX) :]),
    )
    if pass1_lost_seeds is not None:
        pass1_ordered = _validate_replay_seed_list(
            pass1_lost_seeds, exit_seed_max_index=int(exit_seed_max_index)
        )
        pass1_seed_set = set(pass1_ordered)
        missing_anchor_seeds = [
            seed for seed in ordered_anchor_seeds if seed not in pass1_seed_set
        ]
        if missing_anchor_seeds:
            raise RuntimeError(
                "pass2 anchor seed(s) missing from pass1 lost-seed replay list: "
                f"{missing_anchor_seeds[:5]}"
            )
        all_chunks = _replay_seed_chunks(pass1_ordered, int(replay_slots))
        anchor_seed_set = set(ordered_anchor_seeds)
        replay_chunks = [
            chunk
            for chunk in all_chunks
            if any(seed in anchor_seed_set for seed in chunk)
        ]
        return all_chunks, replay_chunks
    all_chunks = _replay_seed_chunks(ordered_anchor_seeds, int(replay_slots))
    return all_chunks, all_chunks


@dataclass
class VSRConfig:
    """Configuration for pure-RL VSR + Ante 1-3 counterfactual ExIt."""

    seeds_start: int = V39D_SEED_START
    num_seeds: int = V39D_NUM_SEEDS
    stake: int = 8
    exit_seed_max_index: int = V39D_EXIT_SEED_MAX_INDEX
    allow_subwindow: bool = False
    deck: str = "b_red"
    device: str = "cpu"
    use_ema: bool = True
    max_steps: int = 2000
    n_slots: int = 128
    n_threads: int = 16
    torch_threads: int = 2
    replay_slots: int = 128
    pool_slots: int = 1024
    pool_subpools: int = 2
    rayon_threads: int = 24
    pool_obs_check_finite: bool = True
    anchor_quantile: float = 0.90
    failure_only: bool = True
    variance_ante_min: int = 1
    variance_ante_max: int = 3
    ring_max_ante: int = 3
    ring_ante_min: int = 1
    ring_ante_max: int = 3
    max_anchors: int = 1024
    max_anchors_per_seed: int = 4
    max_variance_anchors: int = 512
    max_ring_anchors: int = 512
    max_ring_per_seed: int = 3
    candidates_m: int = 6
    rollouts_k: int = 32
    min_delta_pwin: float = 0.05
    paired_gate_mode: str = "split_half"
    paired_fallback_full_k_holm: bool = False
    paired_alpha: float = 0.05
    paired_holm_alpha: float = 0.05
    paired_min_pairs_fold: int = 8
    paired_min_pairs_total: int = 16
    paired_min_nonzero_pairs: int = 4
    paired_max_invalid_pair_frac: float = 0.05
    max_aborted_frac: float | None = 0.25
    horizon_play_actions: int = 8
    horizon_steps: int = 96
    sell_multi_round_blinds: int = 2
    budget_ms: float = 60000.0

    def validate(self) -> None:
        try:
            start = int(self.seeds_start)
            count = int(self.num_seeds)
            max_idx = int(self.exit_seed_max_index)
        except (TypeError, ValueError) as exc:
            raise ValueError("v39d seed bounds must be integers") from exc
        if (
            start != self.seeds_start
            or count != self.num_seeds
            or max_idx != self.exit_seed_max_index
        ):
            raise ValueError("v39d seed bounds must be exact integers")
        if count <= 0 or start < 0:
            raise ValueError(f"invalid v39d seed range start={start} count={count}")
        end = start + count - 1
        if end > V39D_SEED_END or max_idx > V39D_EXIT_SEED_MAX_INDEX:
            raise ValueError(
                f"v39d seeds must stay inside EXIT_TRAIN_{V39D_SEED_START}.."
                f"{V39D_SEED_END}; got {start}..{end}, max_index={max_idx}"
            )
        if start < V39D_SEED_START:
            raise ValueError(
                f"v39d seeds_start={start} is below approved window "
                f"EXIT_TRAIN_{V39D_SEED_START}..{V39D_SEED_END}"
            )
        seeds = exit_train_seeds(start, count, max_index=max_idx)
        validate_v39d_seed_ids(seeds)
        if max_idx < end:
            raise ValueError(
                f"v39d exit_seed_max_index={max_idx} cannot be below range end {end}"
            )
        if not self.allow_subwindow:
            validate_v39d_seed_window(start, count, max_idx, seed_ids=seeds)
        for window in V39D_RESERVED_SEED_WINDOWS:
            if start <= int(window["end"]) and int(window["start"]) <= end:
                raise ValueError(
                    f"v39d seed window overlaps reserved window {window['name']}"
                )
        if not (1 <= int(self.stake) <= 8):
            raise ValueError(f"stake must be in 1..=8, got {self.stake}")
        if str(self.device).strip().lower() not in ("cpu", "mps", "cuda"):
            raise ValueError(f"unsupported device {self.device!r}")
        if int(self.max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        for name in (
            "n_slots",
            "n_threads",
            "torch_threads",
            "replay_slots",
            "pool_slots",
            "pool_subpools",
            "rayon_threads",
            "candidates_m",
            "rollouts_k",
            "max_anchors",
            "max_anchors_per_seed",
            "max_variance_anchors",
            "max_ring_anchors",
            "max_ring_per_seed",
            "paired_min_pairs_fold",
            "paired_min_pairs_total",
            "paired_min_nonzero_pairs",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if int(self.candidates_m) < 2:
            raise ValueError("candidates_m must be >= 2, got " f"{self.candidates_m}")
        if int(self.rollouts_k) < 2:
            raise ValueError(f"rollouts_k must be >= 2, got {self.rollouts_k}")
        for name in (
            "n_slots",
            "n_threads",
            "torch_threads",
            "replay_slots",
        ):
            if int(getattr(self, name)) > 256:
                raise ValueError(f"{name} must be <= 256, got {getattr(self, name)}")
        if not (0.0 < float(self.anchor_quantile) <= 1.0):
            raise ValueError(
                f"anchor_quantile must be in (0, 1], got {self.anchor_quantile}"
            )
        if not (
            VSR_ANCHOR_ANTE_MIN
            <= int(self.variance_ante_min)
            <= int(self.variance_ante_max)
            <= VSR_ANCHOR_ANTE_MAX
        ):
            raise ValueError(
                "variance_ante_min/max must be in "
                f"{VSR_ANCHOR_ANTE_MIN}..{VSR_ANCHOR_ANTE_MAX} with min <= max"
            )
        if not (
            VSR_ANCHOR_ANTE_MIN
            <= int(self.ring_ante_min)
            <= int(self.ring_ante_max)
            <= VSR_ANCHOR_ANTE_MAX
        ):
            raise ValueError(
                "ring_ante_min/max must be in "
                f"{VSR_ANCHOR_ANTE_MIN}..{VSR_ANCHOR_ANTE_MAX} with min <= max"
            )
        if not (
            VSR_ANCHOR_ANTE_MIN
            <= int(self.ring_max_ante)
            <= VSR_ANCHOR_ANTE_MAX
        ):
            raise ValueError(
                "ring_max_ante must be in "
                f"{VSR_ANCHOR_ANTE_MIN}..={VSR_ANCHOR_ANTE_MAX}"
            )
        if int(self.ring_ante_max) > int(self.ring_max_ante):
            raise ValueError("ring_ante_max must be <= ring_max_ante")
        if int(self.max_anchors) < 1:
            raise ValueError("max_anchors must be >= 1")
        if float(self.min_delta_pwin) < 0.0 or not math.isfinite(float(self.min_delta_pwin)):
            raise ValueError("min_delta_pwin must be finite and >= 0")
        if str(self.paired_gate_mode) not in ("split_half", "full_k_holm"):
            raise ValueError(
                f"paired_gate_mode must be split_half or full_k_holm, got {self.paired_gate_mode!r}"
            )
        for name in ("paired_alpha", "paired_holm_alpha"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or not (0.0 < val < 0.5):
                raise ValueError(f"{name} must be finite in (0, 0.5), got {val}")
        for name in (
            "paired_max_invalid_pair_frac",
            "max_aborted_frac",
        ):
            val = getattr(self, name)
            if val is None and name == "max_aborted_frac":
                continue
            val_f = float(val)
            if not math.isfinite(val_f) or not (0.0 <= val_f <= 1.0):
                raise ValueError(f"{name} must be finite in [0, 1], got {val}")
        if not (1 <= int(self.sell_multi_round_blinds) <= 8):
            raise ValueError("sell_multi_round_blinds must be in 1..=8")
        if int(self.horizon_play_actions) < 1 or int(self.horizon_steps) < 1:
            raise ValueError("horizon bounds must be >= 1")
        if not math.isfinite(float(self.budget_ms)) or float(self.budget_ms) <= 0.0:
            raise ValueError("budget_ms must be finite and > 0")
        if str(self.deck).strip() == "":
            raise ValueError("deck must be non-empty")


@dataclass(frozen=True)
class VSRDecisionRecord:
    seed_id: str
    seed_index: int
    decision_index: int
    ante: int
    phase_idx: int
    phase: str
    p_win: float
    outcome_variance: float
    failure_run: bool = True
    ring_transition: bool = False
    ring_snapshot_digest: str | None = None


@dataclass(frozen=True)
class SelectedAnchor:
    record: VSRDecisionRecord
    sources: tuple[str, ...]
    selection_rank: int


@dataclass
class AnchorSelection:
    anchors: list[SelectedAnchor] = field(default_factory=list)
    tau_q: float | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


def _linear_quantile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        raise ValueError("cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * float(q)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def _finite_unit(value: Any) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and 0.0 <= v <= 1.0


def _outcome_variance(p_win: float) -> float:
    p = float(p_win)
    return float(p * (1.0 - p)) if math.isfinite(p) and 0.0 <= p <= 1.0 else float("nan")


def _canonical_json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _ring_view_ante(view: Mapping[str, Any]) -> int:
    game = view.get("game")
    if not isinstance(game, Mapping):
        return 0
    try:
        return int(round(float(game.get("ante", 0))))
    except (TypeError, ValueError):
        return 0


def _latest_recent_ante_snapshot(
    ring_views: Sequence[Mapping[str, Any]], expected_ante: int
) -> Mapping[str, Any] | None:
    """Return the newest ring snapshot iff it matches ``expected_ante``.

    Ring JSON is emitted oldest-to-newest insertion order. The native ring records every
    observed Ante transition inside its configured window (including Ante decreases and
    returns from an out-of-window Ante), so the newest entry is the unique current-state
    snapshot even when an older entry shares the same Ante label after a rollback.
    Failing closed when the newest entry does not match avoids silently selecting stale
    duplicate-Ante history.
    """
    if not ring_views:
        return None
    newest = ring_views[-1]
    if _ring_view_ante(newest) != int(expected_ante):
        return None
    return newest


def _ring_snapshot_digest(view: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_text(view).encode("utf-8")).hexdigest()


def _verify_recent_ante_ring_snapshot(
    ring_views: Sequence[Mapping[str, Any]],
    *,
    expected_ante: int,
    expected_digest: str | None,
    direct_view: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Validate the newest ring snapshot against pass1 digest and direct capture."""
    match = _latest_recent_ante_snapshot(ring_views, expected_ante)
    if match is None:
        raise LookupError(
            f"recent ante ring missing latest Ante {int(expected_ante)} snapshot"
        )
    if expected_digest is None:
        raise LookupError("recent ante ring anchor missing pass1 snapshot digest")
    match_text = _canonical_json_text(match)
    if match_text != _canonical_json_text(direct_view):
        raise ValueError("recent ante ring snapshot differs from direct capture")
    if _ring_snapshot_digest(match) != str(expected_digest):
        raise ValueError("recent ante ring snapshot digest differs from pass1")
    return match


def select_vsr_anchors(
    records: Sequence[VSRDecisionRecord],
    *,
    quantile: float = 0.90,
    failure_only: bool = True,
    variance_ante_min: int = 1,
    variance_ante_max: int = 3,
    ring_ante_min: int = 1,
    ring_ante_max: int = 3,
    max_anchors: int = 1024,
    max_anchors_per_seed: int = 4,
    max_variance_anchors: int = 512,
    max_ring_anchors: int = 512,
    max_ring_per_seed: int = 3,
) -> AnchorSelection:
    """Deterministically select pure-RL anchors without human categories.

    Two sources are combined:
    1. Top-quantile ``p_win * (1 - p_win)`` decisions from failed runs in the
       configured Ante window.
    2. Failure-run Ante 1-3 ``PublicSnapshotRing<3>`` ante-transition anchors,
       balanced round-robin across Ante buckets.
    Union is capped at ``max_anchors`` by alternating source lists.
    """
    if not (0.0 < float(quantile) <= 1.0):
        raise ValueError(f"quantile must be in (0, 1], got {quantile}")
    recs = list(records)
    eligible: list[VSRDecisionRecord] = []
    for rec in recs:
        if failure_only and not bool(rec.failure_run):
            continue
        if not (int(variance_ante_min) <= int(rec.ante) <= int(variance_ante_max)):
            continue
        if not _finite_unit(rec.p_win):
            continue
        eligible.append(rec)
    telemetry: dict[str, Any] = {
        "selection_policy": VSR_SELECTION_POLICY,
        "quantile": float(quantile),
        "failure_only": bool(failure_only),
        "variance_ante_min": int(variance_ante_min),
        "variance_ante_max": int(variance_ante_max),
        "ring_ante_min": int(ring_ante_min),
        "ring_ante_max": int(ring_ante_max),
        "decision_records_total": len(recs),
        "eligible_decision_count": len(eligible),
    }
    if not eligible:
        telemetry.update(
            {
                "tau_q": None,
                "variance_candidate_count": 0,
                "variance_selected_before_dedup": 0,
                "ring_candidate_count": 0,
                "ring_selected_before_dedup": 0,
                "selected_count": 0,
                "source_counts": {},
                "ante_counts": {},
                "phase_counts": {},
                "seed_count": 0,
                "truncated": False,
            }
        )
        return AnchorSelection(anchors=[], tau_q=None, telemetry=telemetry)

    u_values = sorted(
        _outcome_variance(rec.p_win) for rec in eligible
    )
    tau_q = _linear_quantile(u_values, float(quantile))
    telemetry["tau_q"] = float(tau_q)
    variance_candidates = [
        rec
        for rec in eligible
        if _outcome_variance(rec.p_win) >= float(tau_q) - 1e-12
    ]
    variance_candidates.sort(
        key=lambda r: (
            -_outcome_variance(r.p_win),
            int(r.seed_index),
            int(r.decision_index),
            str(r.seed_id),
        )
    )
    variance_selected: list[VSRDecisionRecord] = []
    per_seed_var: Counter[str] = Counter()
    for rec in variance_candidates:
        if len(variance_selected) >= int(max_variance_anchors):
            break
        if per_seed_var[rec.seed_id] >= int(max_anchors_per_seed):
            continue
        variance_selected.append(rec)
        per_seed_var[rec.seed_id] += 1
    telemetry["variance_candidate_count"] = len(variance_candidates)
    telemetry["variance_selected_before_dedup"] = len(variance_selected)

    ring_candidates = [
        rec
        for rec in recs
        if (not failure_only or bool(rec.failure_run))
        and bool(rec.ring_transition)
        and int(ring_ante_min) <= int(rec.ante) <= int(ring_ante_max)
        and _finite_unit(rec.p_win)
    ]
    buckets: dict[int, list[VSRDecisionRecord]] = {}
    for ante in range(int(ring_ante_min), int(ring_ante_max) + 1):
        bucket = [rec for rec in ring_candidates if int(rec.ante) == int(ante)]
        bucket.sort(
            key=lambda r: (
                -_outcome_variance(r.p_win),
                int(r.seed_index),
                int(r.decision_index),
                str(r.seed_id),
            )
        )
        buckets[ante] = bucket
    ring_selected: list[VSRDecisionRecord] = []
    per_seed_ring: Counter[str] = Counter()
    bucket_pos = {ante: 0 for ante in buckets}
    ring_order = sorted(buckets)
    progress = True
    while progress and len(ring_selected) < int(max_ring_anchors):
        progress = False
        for ante in ring_order:
            if len(ring_selected) >= int(max_ring_anchors):
                break
            bucket = buckets[ante]
            while bucket_pos[ante] < len(bucket):
                rec = bucket[bucket_pos[ante]]
                bucket_pos[ante] += 1
                if per_seed_ring[rec.seed_id] >= int(max_ring_per_seed):
                    continue
                ring_selected.append(rec)
                per_seed_ring[rec.seed_id] += 1
                progress = True
                break
    telemetry["ring_candidate_count"] = len(ring_candidates)
    telemetry["ring_selected_before_dedup"] = len(ring_selected)

    key_to_rec: dict[tuple[str, int], VSRDecisionRecord] = {}
    key_sources: dict[tuple[str, int], set[str]] = defaultdict(set)
    for rec in variance_selected:
        key = (rec.seed_id, int(rec.decision_index))
        key_to_rec[key] = rec
        key_sources[key].add(VSR_SOURCE_VARIANCE)
    for rec in ring_selected:
        key = (rec.seed_id, int(rec.decision_index))
        key_to_rec.setdefault(key, rec)
        key_sources[key].add(VSR_SOURCE_RING)

    ordered_keys: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    iv = 0
    ir = 0
    truncated = False
    while len(ordered_keys) < int(max_anchors) and (
        iv < len(variance_selected) or ir < len(ring_selected)
    ):
        made_progress = False
        if iv < len(variance_selected):
            rec = variance_selected[iv]
            iv += 1
            key = (rec.seed_id, int(rec.decision_index))
            if key not in seen:
                seen.add(key)
                ordered_keys.append(key)
            made_progress = True
            if len(ordered_keys) >= int(max_anchors):
                truncated = iv < len(variance_selected) or ir < len(ring_selected)
                break
        if ir < len(ring_selected):
            rec = ring_selected[ir]
            ir += 1
            key = (rec.seed_id, int(rec.decision_index))
            if key not in seen:
                seen.add(key)
                ordered_keys.append(key)
            made_progress = True
            if len(ordered_keys) >= int(max_anchors):
                truncated = iv < len(variance_selected) or ir < len(ring_selected)
                break
        if not made_progress:
            break
    anchors: list[SelectedAnchor] = []
    for rank, key in enumerate(ordered_keys):
        sources = tuple(sorted(key_sources[key]))
        anchors.append(
            SelectedAnchor(
                record=key_to_rec[key],
                sources=sources,
                selection_rank=int(rank),
            )
        )
    source_counts: Counter[str] = Counter()
    ante_counts: Counter[int] = Counter()
    phase_counts: Counter[str] = Counter()
    pwin_vals: list[float] = []
    u_vals: list[float] = []
    seed_counts: Counter[str] = Counter()
    for anchor in anchors:
        rec = anchor.record
        for src in anchor.sources:
            source_counts[src] += 1
        ante_counts[int(rec.ante)] += 1
        phase_counts[str(rec.phase)] += 1
        pwin_vals.append(float(rec.p_win))
        u_vals.append(_outcome_variance(rec.p_win))
        seed_counts[rec.seed_id] += 1
    def _stats(values: list[float]) -> tuple[float | None, float | None, float | None]:
        if not values or np is None:
            return None, None, None
        return (
            round(float(np.mean(values)), 6),
            round(float(np.min(values)), 6),
            round(float(np.max(values)), 6),
        )

    pwin_mean, pwin_min, pwin_max = _stats(pwin_vals)
    uv_mean, uv_min, uv_max = _stats(u_vals)
    telemetry.update(
        {
            "selected_count": len(anchors),
            "source_counts": dict(sorted(source_counts.items())),
            "ante_counts": {str(k): v for k, v in sorted(ante_counts.items())},
            "phase_counts": dict(sorted(phase_counts.items())),
            "seed_count": len(seed_counts),
            "max_selected_per_seed": max(seed_counts.values()) if seed_counts else 0,
            "pwin_mean": pwin_mean,
            "pwin_min": pwin_min,
            "pwin_max": pwin_max,
            "outcome_variance_mean": uv_mean,
            "outcome_variance_min": uv_min,
            "outcome_variance_max": uv_max,
            "truncated": bool(
                truncated
                or len(variance_selected) + len(ring_selected) > len(anchors)
            ),
        }
    )
    return AnchorSelection(anchors=anchors, tau_q=float(tau_q), telemetry=telemetry)


def _make_review_config(cfg: VSRConfig) -> ReviewConfig:
    return ReviewConfig(
        seeds_start=int(cfg.seeds_start),
        num_seeds=int(cfg.num_seeds),
        stake=int(cfg.stake),
        max_inflections=max(1, int(cfg.max_anchors)),
        max_inflections_per_seed=max(1, int(cfg.max_anchors_per_seed)),
        categories=None,
        candidates_m=int(cfg.candidates_m),
        rollouts_k=int(cfg.rollouts_k),
        min_delta_pwin=float(cfg.min_delta_pwin),
        device=str(cfg.device),
        max_steps=int(cfg.max_steps),
        horizon_play_actions=int(cfg.horizon_play_actions),
        horizon_steps=int(cfg.horizon_steps),
        budget_ms=float(cfg.budget_ms),
        use_ema=bool(cfg.use_ema),
        n_slots=int(cfg.n_slots),
        n_threads=int(cfg.n_threads),
        torch_threads=int(cfg.torch_threads),
        deck=str(cfg.deck),
        rollout_engine="pool",
        replay_slots=int(cfg.replay_slots),
        pool_slots=int(cfg.pool_slots),
        pool_subpools=int(cfg.pool_subpools),
        rayon_threads=int(cfg.rayon_threads),
        pool_obs_check_finite=bool(cfg.pool_obs_check_finite),
        save_all_candidates=True,
        max_aborted_frac=cfg.max_aborted_frac,
        exit_seed_max_index=int(cfg.exit_seed_max_index),
        balanced_extraction=False,
        noncombat_exploration_injection=False,
        pwin_tie_score_ratio=False,
        paired_gate_mode=str(cfg.paired_gate_mode),
        paired_fallback_full_k_holm=bool(cfg.paired_fallback_full_k_holm),
        paired_alpha=float(cfg.paired_alpha),
        paired_holm_alpha=float(cfg.paired_holm_alpha),
        paired_min_pairs_fold=int(cfg.paired_min_pairs_fold),
        paired_min_pairs_total=int(cfg.paired_min_pairs_total),
        paired_min_nonzero_pairs=int(cfg.paired_min_nonzero_pairs),
        paired_max_invalid_pair_frac=float(cfg.paired_max_invalid_pair_frac),
        sell_multi_round_blinds=int(cfg.sell_multi_round_blinds),
        positive_mining=False,
    )


def _write_batch_tokens_physics_masks(
    arena: Any,
    buffers: dict[str, Any],
    k: int,
) -> None:
    kt = int(
        arena.write_token_batch_into(
            buffers["global"][:k],
            buffers["group"][:k],
            buffers["cat"][:k],
            buffers["pad"][:k],
        )
    )
    if kt != k:
        raise RuntimeError(f"token batch mismatch {kt} != {k}")
    kps = int(arena.write_physics_summary_into(buffers["physics"][:k]))
    if kps != k:
        raise RuntimeError(f"physics summary mismatch {kps} != {k}")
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
        raise RuntimeError(f"subset batch mismatch {ks} != {k}")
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
        raise RuntimeError(f"pointer mask mismatch {kp} != {k}")


def _orig_action_from_decoded(decoded: Mapping[str, Any], row: int) -> PointerAction:
    at = int(decoded["actions"][row])
    slot = int(decoded["entity_slots"][row]) if at in POINTER_ENTITY_ACTION_TYPES else 0
    return PointerAction(
        action_type=at,
        entity_slot=slot,
        card_mask=int(decoded["card_masks"][row]),
        target_mask=int(decoded["target_masks"][row]) & 0xFFFF,
    )


def _eval_batch_canonical(
    *,
    model: Any,
    buffers: dict[str, Any],
    active: Sequence[str],
    device: Any,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Any]:
    """Evaluate active rows in canonical seed-index order, then map outputs back.

    ``NativeEvalArena`` assigns hard seeds to slots from a worker-thread race, so
    repeated arena instances see different row permutations for the same seed set.
    CPU transformer batch outputs are not guaranteed row-order invariant, which can
    make pass1 and pass2 replay diverge. Sorting active rows by seed index before
    the forward pass and unpermuting decoded outputs afterwards yields identical
    batched inputs regardless of slot assignment, without extra forwards or syncs.

    Returns ``(out_batch, decoded, canonical_buffers, row_to_canonical)`` where
    ``out_batch`` and ``canonical_buffers`` are in canonical seed order and
    ``decoded`` arrays are mapped back to the arena ``active`` row order.
    """
    k = len(active)
    if k <= 1:
        out_batch, decoded = _eval_batch(
            model,
            buffers=buffers,
            k=k,
            device=device,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        return out_batch, decoded, buffers, np.arange(k, dtype=np.int64)
    order = sorted(
        range(k),
        key=lambda idx: int(active[idx][len(EXIT_TRAIN_PREFIX) :]),
    )
    if all(idx == order[idx] for idx in range(k)):
        out_batch, decoded = _eval_batch(
            model,
            buffers=buffers,
            k=k,
            device=device,
            obs_version=obs_version,
            physics_skip=physics_skip,
            physics_skip_dim=physics_skip_dim,
        )
        return out_batch, decoded, buffers, np.arange(k, dtype=np.int64)
    perm = np.asarray(order, dtype=np.int64)
    row_to_canonical = np.empty(k, dtype=np.int64)
    row_to_canonical[perm] = np.arange(k, dtype=np.int64)
    canonical_buffers = {
        key: np.take(value[:k], perm, axis=0) for key, value in buffers.items()
    }
    out_batch, decoded_canonical = _eval_batch(
        model,
        buffers=canonical_buffers,
        k=k,
        device=device,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
    )
    decoded = {
        key: (
            value[row_to_canonical]
            if isinstance(value, np.ndarray)
            and value.ndim >= 1
            and value.shape[0] == k
            else value
        )
        for key, value in decoded_canonical.items()
    }
    return out_batch, decoded, canonical_buffers, row_to_canonical


def collect_lost_decision_records(
    *,
    model: Any,
    cfg: VSRConfig,
    lost_rows: Sequence[Mapping[str, Any]],
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
) -> tuple[list[VSRDecisionRecord], dict[str, Any]]:
    """Pass 1: replay failed EXIT_TRAIN seeds and record compact public stats.

    Captures no human categories: only public phase/ante, calibrated
    ``p_win_prob``, outcome variance, and the digest of the Ante 1-3 ring
    snapshot at ante transitions.
    """
    _require_torch_numpy()
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    ordered_seeds = _ordered_lost_seed_ids(
        lost_rows, exit_seed_max_index=int(cfg.exit_seed_max_index)
    )
    if not ordered_seeds:
        return [], {"replay_chunks": 0, "replay_decisions": 0, "ring_transitions": 0}
    chunks = _replay_seed_chunks(ordered_seeds, int(cfg.replay_slots))
    records: list[VSRDecisionRecord] = []
    ring_transitions = 0
    ring_missing = 0
    for chunk in chunks:
        hard_seeds: list[str] = list(chunk)
        seed_to_index = {
            seed: int(seed[len(EXIT_TRAIN_PREFIX) :]) for seed in hard_seeds
        }
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(seed_to_index.values()),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        arena.enable_recent_ante_ring(int(cfg.ring_max_ante))
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {"decision_index": 0, "last_ante": None} for seed in hard_seeds
        }
        while not arena.is_done:
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(f"pass1 active seed mismatch {len(active)} != {k}")
            _write_batch_tokens_physics_masks(arena, buffers, k)
            _out_batch, decoded, _canonical_buffers, _row_to_canonical = (
                _eval_batch_canonical(
                    model=model,
                    buffers=buffers,
                    active=active,
                    device=device,
                    obs_version=obs_version,
                    physics_skip=physics_skip,
                    physics_skip_dim=physics_skip_dim,
                )
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                pwin = float(decoded["p_win_prob"][row])
                orig = _orig_action_from_decoded(decoded, row)
                step_at[row] = np.uint8(orig.action_type)
                step_slot[row] = np.uint8(orig.entity_slot)
                step_cm[row] = np.uint32(orig.card_mask)
                step_tm[row] = np.uint32(orig.target_mask)
                decision_index = int(st["decision_index"])
                g_row = buffers["global"][row]
                ante = int(round(float(g_row[6]) * 8.0))
                phase_idx = int(np.argmax(g_row[:6]))
                phase = (
                    PHASE_NAMES[phase_idx]
                    if 0 <= phase_idx < len(PHASE_NAMES)
                    else "unknown"
                )
                ring_transition = bool(st["last_ante"] is None or ante != st["last_ante"])
                ring_digest: str | None = None
                if ring_transition and ante <= int(cfg.ring_max_ante):
                    ring_views = json.loads(arena.recent_ante_snapshots_json(row))
                    match = _latest_recent_ante_snapshot(ring_views, ante)
                    if match is None:
                        ring_missing += 1
                    else:
                        ring_transitions += 1
                        ring_digest = _ring_snapshot_digest(match)
                records.append(
                    VSRDecisionRecord(
                        seed_id=seed_id,
                        seed_index=int(seed_to_index[seed_id]),
                        decision_index=decision_index,
                        ante=int(ante),
                        phase_idx=int(phase_idx),
                        phase=str(phase),
                        p_win=float(pwin),
                        outcome_variance=_outcome_variance(pwin),
                        failure_run=True,
                        ring_transition=bool(ring_transition),
                        ring_snapshot_digest=ring_digest,
                    )
                )
                st["last_ante"] = ante
                st["decision_index"] = decision_index + 1
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
    return records, {
        "replay_chunks": len(chunks),
        "replay_seeds": len(ordered_seeds),
        "replay_decisions": len(records),
        "ring_transitions_captured": int(ring_transitions),
        "ring_transitions_missing": int(ring_missing),
    }


def _build_pure_candidates_for_row(
    *,
    public_obs: PublicObs,
    orig_action: PointerAction,
    decoded: Mapping[str, Any],
    row: int,
    candidates_m: int,
    card_target_lookup: dict[tuple[int, int], tuple[int, float]] | None,
    orig_card_logp: float | None,
) -> list[CandidateSpec]:
    at_mask_bool = _decode_action_type_mask(int(public_obs.action_type_mask))
    ent_mask_bool = _decode_entity_masks(public_obs.entity_mask)
    lp_type = _masked_log_softmax_1d(
        np.asarray(decoded["logits"][row], dtype=np.float64), at_mask_bool
    )
    if decoded.get("entity_logits") is not None:
        lp_ent = _masked_log_softmax_rows(
            np.asarray(decoded["entity_logits"][row], dtype=np.float64),
            ent_mask_bool,
        )
    else:
        lp_ent = np.full(
            (NUM_POINTER_ACTION_TYPES, POINTER_ENTITY_SEQ_LEN),
            -math.inf,
            dtype=np.float64,
        )
    return build_policy_candidates(
        orig_action=orig_action,
        lp_type=lp_type,
        lp_ent=lp_ent,
        play_logits=decoded["play_logits"][row],
        play_masks=public_obs.play_masks,
        play_count=int(public_obs.play_counts),
        disc_logits=decoded["disc_logits"][row],
        disc_masks=public_obs.disc_masks,
        disc_count=int(public_obs.disc_counts),
        action_type_mask=int(public_obs.action_type_mask),
        entity_mask=public_obs.entity_mask,
        candidates_m=int(candidates_m),
        card_target_lookup=card_target_lookup,
        orig_card_logp=orig_card_logp,
        noncombat_category=None,
        noncombat_exploration_injection=False,
        public_obs=public_obs,
        at_legal=at_mask_bool,
        ent_legal=ent_mask_bool,
    )


def evaluate_selected_anchors(
    *,
    model: Any,
    cfg: VSRConfig,
    selection: AnchorSelection,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    device: Any,
    timing: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
    pass1_lost_seeds: Sequence[str] | None = None,
) -> tuple[list[InflectionReview], dict[str, Any]]:
    """Pass 2: materialize selected anchors and run paired-CRN snapshot pool.

    When ``pass1_lost_seeds`` is provided, pass2 replays every hard-seed chunk from
    pass1 that contains at least one selected anchor using the exact same seed
    membership/order (including non-anchor lost seeds). This keeps batched model
    forward composition identical to pass1 so tiny floating-point batch effects
    cannot shift replay trajectories at anchor decisions.
    """
    _require_torch_numpy()
    from balatro_fsd._native import NativeClosedLoopPool, NativeEvalArena
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    stats: dict[str, Any] = {
        "anchors_requested": len(selection.anchors),
        "anchors_materialized": 0,
        "anchors_evaluated": 0,
        "skipped_single_candidate": 0,
        "snapshot_ring_verified": 0,
        "snapshot_capture_failures": 0,
        "world_seed_count": int(cfg.rollouts_k),
        "replay_chunks_total": 0,
        "replay_chunks_replayed": 0,
        "replay_seeds_replayed": 0,
    }
    if not selection.anchors:
        return [], stats
    review_cfg = _make_review_config(cfg)
    anchor_by_seed: dict[str, dict[int, SelectedAnchor]] = {}
    for anchor in selection.anchors:
        anchor_by_seed.setdefault(anchor.record.seed_id, {})[
            int(anchor.record.decision_index)
        ] = anchor
    all_chunks, replay_chunks = _select_pass2_replay_chunks(
        anchor_seeds=list(anchor_by_seed),
        pass1_lost_seeds=pass1_lost_seeds,
        replay_slots=int(cfg.replay_slots),
        exit_seed_max_index=int(cfg.exit_seed_max_index),
    )
    stats["replay_chunks_total"] = len(all_chunks)
    stats["replay_chunks_replayed"] = len(replay_chunks)
    stats["replay_seeds_replayed"] = sum(len(chunk) for chunk in replay_chunks)
    backend = PooledClosedLoopBackend(
        model=model,
        device=device,
        cfg=review_cfg,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        timing=timing,
        metrics=metrics,
    )
    all_reviews: list[InflectionReview] = []
    for chunk in replay_chunks:
        hard_seeds: list[str] = []
        seed_to_index: dict[str, int] = {}
        remaining: dict[str, int] = {}
        for seed in chunk:
            valid_seed, seed_index = _validate_vsr_replay_seed(
                seed, exit_seed_max_index=int(cfg.exit_seed_max_index)
            )
            hard_seeds.append(valid_seed)
            seed_to_index[valid_seed] = seed_index
            remaining[valid_seed] = len(anchor_by_seed.get(valid_seed, {}))
        arena = NativeEvalArena(
            n_games=len(hard_seeds),
            seed_prefix=EXIT_TRAIN_PREFIX,
            seed_offset=min(seed_to_index.values()),
            stake=int(cfg.stake),
            n_slots=len(hard_seeds),
            n_threads=max(1, min(int(cfg.n_threads), len(hard_seeds))),
            max_steps=int(cfg.max_steps),
            num_macro_actions=NUM_MACRO_ACTIONS,
            stop_on_win=True,
            optimize_order=False,
            obs_version=obs_version,
            deck=str(cfg.deck),
            hard_seeds=hard_seeds,
        )
        arena.enable_recent_ante_ring(int(cfg.ring_max_ante))
        buffers = _run_obs_buffers(len(hard_seeds), obs_version)
        obs = np.empty((len(hard_seeds), HYBRID_OBS_DIM), dtype=np.float32)
        states = {
            seed: {"decision_index": 0, "prev_pwin": None} for seed in hard_seeds
        }
        chunk_records: list[dict[str, Any]] = []
        while not arena.is_done and any(v > 0 for v in remaining.values()):
            k = int(arena.write_batch_into(obs, buffers["mask"]))
            if k <= 0:
                break
            active = arena.active_seeds()
            if len(active) != k:
                raise RuntimeError(f"pass2 active seed mismatch {len(active)} != {k}")
            _write_batch_tokens_physics_masks(arena, buffers, k)
            out_batch, decoded, canonical_buffers, row_to_canonical = (
                _eval_batch_canonical(
                    model=model,
                    buffers=buffers,
                    active=active,
                    device=device,
                    obs_version=obs_version,
                    physics_skip=physics_skip,
                    physics_skip_dim=physics_skip_dim,
                )
            )
            step_at = np.zeros((k,), dtype=np.uint8)
            step_slot = np.zeros((k,), dtype=np.uint8)
            step_cm = np.zeros((k,), dtype=np.uint32)
            step_tm = np.zeros((k,), dtype=np.uint32)
            for row, seed_id in enumerate(active):
                st = states[seed_id]
                pwin = float(decoded["p_win_prob"][row])
                orig_action = _orig_action_from_decoded(decoded, row)
                step_at[row] = np.uint8(orig_action.action_type)
                step_slot[row] = np.uint8(orig_action.entity_slot)
                step_cm[row] = np.uint32(orig_action.card_mask)
                step_tm[row] = np.uint32(orig_action.target_mask)
                decision_index = int(st["decision_index"])
                anchor = anchor_by_seed.get(seed_id, {}).get(int(decision_index))
                if anchor is not None and remaining[seed_id] > 0:
                    public_obs = _make_public_obs_from_buffers(
                        buffers, row, obs_version
                    )
                    meta_global = decode_global_features(public_obs.global_obs)
                    phase_idx = int(meta_global["phase_idx"])
                    phase = str(meta_global["phase"])
                    if int(round(float(meta_global["ante"]))) != int(anchor.record.ante):
                        raise RuntimeError(
                            f"anchor ante mismatch for {seed_id}@{decision_index}: "
                            f"{meta_global['ante']} != {anchor.record.ante}"
                        )
                    if abs(pwin - float(anchor.record.p_win)) > 1e-5:
                        raise RuntimeError(
                            f"anchor p_win replay mismatch for {seed_id}@{decision_index}: "
                            f"{pwin} != {anchor.record.p_win}"
                        )
                    direct_json = arena.capture_public_snapshot_json(row, None)
                    snapshot_json = direct_json
                    if VSR_SOURCE_RING in anchor.sources:
                        ring_views = json.loads(
                            arena.recent_ante_snapshots_json(row)
                        )
                        try:
                            match = _verify_recent_ante_ring_snapshot(
                                ring_views,
                                expected_ante=int(anchor.record.ante),
                                expected_digest=anchor.record.ring_snapshot_digest,
                                direct_view=json.loads(direct_json),
                            )
                        except (LookupError, ValueError) as exc:
                            raise RuntimeError(
                                f"{exc} for {seed_id}@{decision_index}"
                            ) from exc
                        stats["snapshot_ring_verified"] += 1
                        snapshot_json = json.dumps(match, separators=(",", ":"))
                    snapshot_digest = hashlib.sha256(
                        snapshot_json.encode("utf-8")
                    ).hexdigest()
                    view = DecisionView(
                        seed_id=seed_id,
                        stake=int(cfg.stake),
                        decision_index=decision_index,
                        phase_idx=phase_idx,
                        phase=phase,
                        orig_action=orig_action,
                        p_win_prob=pwin,
                        prev_p_win_prob=st["prev_pwin"],
                        public_obs=public_obs,
                    )
                    card_target_lookup, orig_card_logp = (
                        _card_target_candidates_for_row(
                            model,
                            out_batch,
                            canonical_buffers,
                            int(row_to_canonical[row]),
                            public_obs,
                            orig_action,
                            device=device,
                        )
                    )
                    candidates = _build_pure_candidates_for_row(
                        public_obs=public_obs,
                        orig_action=orig_action,
                        decoded=decoded,
                        row=row,
                        candidates_m=int(cfg.candidates_m),
                        card_target_lookup=card_target_lookup,
                        orig_card_logp=orig_card_logp,
                    )
                    if len(candidates) >= 2:
                        digest = public_obs_digest(public_obs)
                        world_seeds = fresh_world_seed_ids(
                            digest, int(cfg.rollouts_k)
                        )
                        schedule = [
                            list(world_seeds) for _ in candidates
                        ]
                        validate_paired_rollout_seeds(
                            seed_id, schedule, forbidden_seeds=(digest,)
                        )
                        mode_str, eff_steps = _select_rollout_mode_and_steps(
                            phase_idx, candidates, review_cfg
                        )
                        seed_index = int(seed_to_index[seed_id])
                        native_tasks = []
                        for cand in candidates:
                            task = NativeClosedLoopPool.create_snapshot_task(
                                snapshot_json,
                                mode_str,
                                np.asarray([cand.action.action_type], dtype=np.uint8),
                                np.asarray([cand.action.entity_slot], dtype=np.uint8),
                                np.asarray([cand.action.card_mask], dtype=np.uint32),
                                np.asarray([cand.action.target_mask], dtype=np.uint32),
                                1,
                                int(cfg.rollouts_k),
                                int(cfg.horizon_play_actions),
                                int(eff_steps),
                                float(cfg.budget_ms),
                                int(seed_index),
                                int(decision_index),
                                int(anchor.selection_rank),
                                list(world_seeds),
                            )
                            native_tasks.append(task)
                        classification = InflectionClassification(
                            triggers=tuple(
                                f"{src}_anchor" for src in anchor.sources
                            ),
                            category=str(phase),
                            delta_step_pwin=None,
                            meta={
                                "selection_policy": VSR_SELECTION_POLICY,
                                "anchor_sources": list(anchor.sources),
                                "anchor_ante": int(anchor.record.ante),
                                "anchor_phase": str(phase),
                                "anchor_pwin": float(pwin),
                                "anchor_outcome_variance": float(
                                    _outcome_variance(pwin)
                                ),
                                "anchor_quantile": float(cfg.anchor_quantile),
                                "anchor_tau_q": (
                                    None
                                    if selection.tau_q is None
                                    else float(selection.tau_q)
                                ),
                                "anchor_selection_rank": int(anchor.selection_rank),
                                "anchor_public_digest": digest,
                                "anchor_snapshot_digest": snapshot_digest,
                                "anchor_ring_snapshot_digest": (
                                    anchor.record.ring_snapshot_digest
                                ),
                                "anchor_world_seed_digest": hashlib.sha256(
                                    "\n".join(world_seeds).encode("utf-8")
                                ).hexdigest(),
                                "anchor_world_seed_count": int(len(world_seeds)),
                                "anchor_failure_run": True,
                                "public_state_only": True,
                                "strategy_heuristics": False,
                                "human_categories": False,
                            },
                        )
                        chunk_records.append(
                            {
                                "native_tasks": native_tasks,
                                "repeat_k": 0,
                                "order_key": (
                                    int(seed_index),
                                    int(decision_index),
                                    int(anchor.selection_rank),
                                ),
                                "view": view,
                                "candidates": tuple(candidates),
                                "classification": classification,
                                "schedule": schedule,
                            }
                        )
                        stats["anchors_materialized"] += 1
                    else:
                        stats["skipped_single_candidate"] += 1
                    remaining[seed_id] = max(0, int(remaining[seed_id]) - 1)
                st["prev_pwin"] = pwin
                st["decision_index"] = decision_index + 1
            if not any(v > 0 for v in remaining.values()):
                break
            arena.step_batch_pointer(
                step_at,
                step_slot,
                step_cm,
                step_tm,
                batch_latency_ms=0.0,
            )
        if chunk_records:
            chunk_records.sort(key=lambda rec: rec["order_key"])
            for rec in chunk_records:
                backend.enqueue_record(rec)
            finished = backend.run_until_done()
            for _key, review in finished:
                all_reviews.append(review)
    all_reviews.sort(
        key=lambda reply: (
            int(reply.seed_id[len(EXIT_TRAIN_PREFIX) :]),
            int(reply.decision_index),
        )
    )
    stats["anchors_evaluated"] = len(all_reviews)
    return all_reviews, stats


def build_vsr_extra_npz_arrays(
    reviews: Sequence[InflectionReview],
    *,
    selection: AnchorSelection,
    cfg: VSRConfig,
) -> dict[str, Any]:
    """Build VSR metadata arrays aligned with ``write_exit_dataset`` rows."""
    _require_torch_numpy()
    pwin: list[float] = []
    uv: list[float] = []
    ante: list[int] = []
    rank: list[int] = []
    src_var: list[int] = []
    src_ring: list[int] = []
    failure_run: list[int] = []
    pub_digest: list[str] = []
    snap_digest: list[str] = []
    ring_digest: list[str] = []
    world_digest: list[str] = []
    world_count: list[int] = []
    for reply in reviews:
        meta = reply.meta or {}
        sources = list(meta.get("anchor_sources") or [])
        pwin.append(float(meta.get("anchor_pwin", reply.orig_mean_pwin)))
        uv.append(float(meta.get("anchor_outcome_variance", float("nan"))))
        ante.append(int(meta.get("anchor_ante", 0)))
        rank.append(int(meta.get("anchor_selection_rank", -1)))
        src_var.append(1 if VSR_SOURCE_VARIANCE in sources else 0)
        src_ring.append(1 if VSR_SOURCE_RING in sources else 0)
        failure_run.append(1 if bool(meta.get("anchor_failure_run", False)) else 0)
        pub_digest.append(str(meta.get("anchor_public_digest", "")))
        snap_digest.append(str(meta.get("anchor_snapshot_digest", "")))
        ring_digest.append(str(meta.get("anchor_ring_snapshot_digest") or ""))
        world_digest.append(str(meta.get("anchor_world_seed_digest", "")))
        world_count.append(int(meta.get("anchor_world_seed_count", 0)))
    tau_q = float("nan") if selection.tau_q is None else float(selection.tau_q)
    return {
        "selection_policy": np.asarray(VSR_SELECTION_POLICY),
        "public_state_only": np.asarray(1, dtype=np.uint8),
        "strategy_heuristics": np.asarray(0, dtype=np.uint8),
        "human_categories": np.asarray(0, dtype=np.uint8),
        "anchor_quantile": np.asarray(float(cfg.anchor_quantile), dtype=np.float32),
        "anchor_tau_q": np.asarray(tau_q, dtype=np.float32),
        "failure_only": np.asarray(1 if bool(cfg.failure_only) else 0, dtype=np.uint8),
        "gate_tie_break_enabled": np.asarray(0, dtype=np.uint8),
        "anchor_pwin": np.asarray(pwin, dtype=np.float32),
        "anchor_outcome_variance": np.asarray(uv, dtype=np.float32),
        "anchor_ante": np.asarray(ante, dtype=np.int16),
        "anchor_selection_rank": np.asarray(rank, dtype=np.int32),
        "anchor_source_variance": np.asarray(src_var, dtype=np.uint8),
        "anchor_source_ring": np.asarray(src_ring, dtype=np.uint8),
        "anchor_failure_run": np.asarray(failure_run, dtype=np.uint8),
        "anchor_public_digest": np.asarray(pub_digest),
        "anchor_snapshot_digest": np.asarray(snap_digest),
        "anchor_ring_snapshot_digest": np.asarray(ring_digest),
        "anchor_world_seed_digest": np.asarray(world_digest),
        "anchor_world_seed_count": np.asarray(world_count, dtype=np.int32),
        "anchor_sources": np.asarray(
            [";".join(sorted(reply.meta.get("anchor_sources") or [])) for reply in reviews]
        ),
    }


def run_pure_rl_vsr(
    *,
    config: VSRConfig,
    checkpoint: str | Path,
    out_dataset: str | Path,
    out_report: str | Path,
    timing_out: dict[str, float] | None = None,
    metrics_out: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Execute pure-RL VSR anchor extraction + paired-CRN ExIt evaluation."""
    _require_torch_numpy()
    config.validate()
    if timing_out is not None:
        timing_out.clear()
    if metrics_out is not None:
        metrics_out.clear()
        for key in ("pool_guard_overrides", "pool_rollout_worlds"):
            metrics_out[key] = 0.0
    torch.set_num_threads(max(1, int(config.torch_threads)))
    dev_str = str(config.device).strip().lower()
    device = torch.device(dev_str)
    t_total = time.perf_counter()
    t_load = time.perf_counter()
    model, _cfg, obs_version, physics_skip, physics_skip_dim = load_review_model(
        checkpoint, use_ema=bool(config.use_ema), device=dev_str
    )
    if timing_out is not None:
        timing_out["load_model_s"] = time.perf_counter() - t_load
    review_cfg = _make_review_config(config)
    t_phase1 = time.perf_counter()
    outcomes = _run_seed_outcomes(
        model=model,
        cfg=review_cfg,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
    )
    lost_rows = [row for row in outcomes if not bool(row.get("won", False))]
    lost_rows.sort(key=lambda row: int(str(row.get("seed", "")).split("_")[-1]))
    if timing_out is not None:
        timing_out["phase1_outcomes_s"] = time.perf_counter() - t_phase1
    pass1_lost_seeds = _ordered_lost_seed_ids(
        lost_rows, exit_seed_max_index=int(config.exit_seed_max_index)
    )
    t_pass1 = time.perf_counter()
    decision_records, pass1_stats = collect_lost_decision_records(
        model=model,
        cfg=config,
        lost_rows=lost_rows,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
    )
    if timing_out is not None:
        timing_out["pass1_replay_s"] = time.perf_counter() - t_pass1
    selection = select_vsr_anchors(
        decision_records,
        quantile=float(config.anchor_quantile),
        failure_only=bool(config.failure_only),
        variance_ante_min=int(config.variance_ante_min),
        variance_ante_max=int(config.variance_ante_max),
        ring_ante_min=int(config.ring_ante_min),
        ring_ante_max=int(config.ring_ante_max),
        max_anchors=int(config.max_anchors),
        max_anchors_per_seed=int(config.max_anchors_per_seed),
        max_variance_anchors=int(config.max_variance_anchors),
        max_ring_anchors=int(config.max_ring_anchors),
        max_ring_per_seed=int(config.max_ring_per_seed),
    )
    t_pass2 = time.perf_counter()
    reviews, pass2_stats = evaluate_selected_anchors(
        model=model,
        cfg=config,
        selection=selection,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        device=device,
        timing=timing_out,
        metrics=metrics_out,
        pass1_lost_seeds=pass1_lost_seeds,
    )
    if timing_out is not None:
        timing_out["pass2_snapshot_eval_s"] = time.perf_counter() - t_pass2
    extra_arrays = build_vsr_extra_npz_arrays(
        reviews, selection=selection, cfg=config
    )
    extra_record_fields = {
        "selection_policy": VSR_SELECTION_POLICY,
        "public_state_only": True,
        "strategy_heuristics": False,
        "human_categories": False,
        "selection_anchor_quantile": float(config.anchor_quantile),
        "selection_tau_q": selection.tau_q,
        "anchor_ante_min": int(config.variance_ante_min),
        "anchor_ante_max": int(config.variance_ante_max),
        "ring_ante_min": int(config.ring_ante_min),
        "ring_ante_max": int(config.ring_ante_max),
        "gate_tie_break_enabled": False,
        "failure_only": bool(config.failure_only),
        "world_seed_derivation": "sha256(public_obs_digest:world=w)",
    }
    t_write = time.perf_counter()
    paths = write_exit_dataset(
        reviews,
        out_dataset,
        save_all_candidates=True,
        exit_seed_max_index=int(config.exit_seed_max_index),
        include_progress_metrics=True,
        include_r2_fields=True,
        include_review_meta=True,
        extra_record_fields=extra_record_fields,
        extra_npz_arrays=extra_arrays,
        pool_metrics=metrics_out,
    )
    if timing_out is not None:
        timing_out["dataset_write_s"] = time.perf_counter() - t_write
        timing_out["total_s"] = time.perf_counter() - t_total
    accepted = sum(1 for r in reviews if bool(r.accepted))
    rejected = len(reviews) - accepted
    tie_break_applied = sum(1 for r in reviews if bool(r.tie_break_applied))
    pair_gate_modes = Counter(
        str((r.paired_gate or {}).get("gate_mode", "")) for r in reviews
    )
    report: dict[str, Any] = {
        "schema": VSR_REPORT_SCHEMA,
        "selection_policy": VSR_SELECTION_POLICY,
        "public_state_only": True,
        "strategy_heuristics": False,
        "human_categories": False,
        "gate_tie_break_enabled": False,
        "config": asdict(config),
        "seed_namespace": {
            "seeds_start": int(config.seeds_start),
            "num_seeds": int(config.num_seeds),
            "range": [
                int(config.seeds_start),
                int(config.seeds_start) + int(config.num_seeds) - 1,
            ],
            "exit_seed_max_index": int(config.exit_seed_max_index),
        },
        "episodes": {
            "seeds_requested": int(len(outcomes)),
            "won": int(len(outcomes) - len(lost_rows)),
            "lost": int(len(lost_rows)),
            "failure_only": bool(config.failure_only),
        },
        "anchors": {
            "selection": selection.telemetry,
            "pass1": pass1_stats,
            "pass2": pass2_stats,
            "accepted": int(accepted),
            "rejected": int(rejected),
            "tie_break_applied": int(tie_break_applied),
            "paired_gate_modes": dict(sorted(pair_gate_modes.items())),
            "gate_mode": str(config.paired_gate_mode),
            "rollouts_k": int(config.rollouts_k),
            "candidates_m": int(config.candidates_m),
            "min_delta_pwin": float(config.min_delta_pwin),
        },
        "dataset": {
            "jsonl": str(paths["jsonl"]),
            "npz": str(paths["npz"]),
            "records": int(len(reviews)),
            "accepted_records": int(accepted),
            "all_candidates_saved": True,
        },
        "report": str(out_report),
        "timing_s": dict(timing_out or {}),
        "pool_metrics": dict(metrics_out or {}),
    }
    report_path = Path(out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def audit_vsr_selection(
    *,
    selection_policy: str,
    categories: Sequence[str],
    anchor_ante: Any,
    anchor_pwin: Any,
    anchor_outcome_variance: Any,
    anchor_source_variance: Any,
    anchor_source_ring: Any,
    anchor_failure_run: Any,
    anchor_selection_rank: Any,
    anchor_public_digest: Sequence[str],
    anchor_snapshot_digest: Sequence[str],
    anchor_world_seed_digest: Sequence[str],
    gate_tie_break_applied: Any,
    accepted: Any,
    gate_selected_index: Any,
    candidate_confirmed: Any,
    candidate_count: Any,
    public_state_only: Any,
    strategy_heuristics: Any,
    human_categories: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pure-RL VSR metadata audit gate (returns check summary + failures)."""
    failures: list[dict[str, Any]] = []
    if str(selection_policy) != VSR_SELECTION_POLICY:
        failures.append(
            {
                "code": "vsr_unknown_selection_policy",
                "message": f"unsupported pure-RL selection_policy {selection_policy!r}",
                "details": {"selection_policy": selection_policy},
            }
        )
        return {"available": True, "selection_policy": selection_policy}, failures
    if int(public_state_only) != 1:
        failures.append(
            {
                "code": "vsr_public_state_only_false",
                "message": "pure-RL VSR dataset must declare public_state_only=1",
                "details": {"public_state_only": int(public_state_only)},
            }
        )
    if int(strategy_heuristics) != 0:
        failures.append(
            {
                "code": "vsr_strategy_heuristics_enabled",
                "message": "pure-RL VSR dataset must declare strategy_heuristics=0",
                "details": {"strategy_heuristics": int(strategy_heuristics)},
            }
        )
    if int(human_categories) != 0:
        failures.append(
            {
                "code": "vsr_human_categories_enabled",
                "message": "pure-RL VSR dataset must declare human_categories=0",
                "details": {"human_categories": int(human_categories)},
            }
        )
    n = len(categories)
    bad_categories = [
        str(cat)
        for cat in categories
        if str(cat) not in VSR_ALLOWED_CATEGORIES
    ]
    if bad_categories:
        failures.append(
            {
                "code": "vsr_human_category_detected",
                "message": f"{len(bad_categories)} row(s) use non-public-phase category labels",
                "details": {"bad_examples": sorted(set(bad_categories))[:5]},
            }
        )
    ante_arr = np.asarray(anchor_ante, dtype=np.int64).reshape(-1)
    if ante_arr.size != n:
        failures.append(
            {
                "code": "vsr_anchor_ante_row_mismatch",
                "message": f"anchor_ante has {ante_arr.size} rows, expected {n}",
                "details": {"rows": int(ante_arr.size), "n_records": int(n)},
            }
        )
    elif n and (
        bool(np.any(ante_arr < VSR_ANCHOR_ANTE_MIN))
        or bool(np.any(ante_arr > VSR_ANCHOR_ANTE_MAX))
    ):
        failures.append(
            {
                "code": "vsr_anchor_ante_out_of_range",
                "message": "pure-RL failure-run anchors must be Ante 1-3",
                "details": {
                    "min": int(np.min(ante_arr)),
                    "max": int(np.max(ante_arr)),
                },
            }
        )
    pwin_arr = np.asarray(anchor_pwin, dtype=np.float64).reshape(-1)
    uv_arr = np.asarray(anchor_outcome_variance, dtype=np.float64).reshape(-1)
    if pwin_arr.size != n or uv_arr.size != n:
        failures.append(
            {
                "code": "vsr_anchor_variance_row_mismatch",
                "message": "anchor_pwin/anchor_outcome_variance row count mismatch",
                "details": {
                    "pwin": int(pwin_arr.size),
                    "variance": int(uv_arr.size),
                    "n_records": int(n),
                },
            }
        )
    elif n:
        expected = pwin_arr * (1.0 - pwin_arr)
        bad_unit = int(
            np.sum((~np.isfinite(pwin_arr)) | (pwin_arr < 0.0) | (pwin_arr > 1.0))
        )
        bad_var = int(
            np.sum(
                (~np.isfinite(uv_arr))
                | (np.abs(uv_arr - expected) > 1.0e-4 + 1.0e-4 * np.abs(expected))
            )
        )
        if bad_unit:
            failures.append(
                {
                    "code": "vsr_anchor_pwin_invalid",
                    "message": f"{bad_unit} anchor_pwin value(s) outside [0,1]",
                    "details": {"count": bad_unit},
                }
            )
        if bad_var:
            failures.append(
                {
                    "code": "vsr_anchor_variance_mismatch",
                    "message": f"{bad_var} anchor outcome variance mismatch p*(1-p)",
                    "details": {"count": bad_var},
                }
            )
    src_var = np.asarray(anchor_source_variance, dtype=np.int64).reshape(-1)
    src_ring = np.asarray(anchor_source_ring, dtype=np.int64).reshape(-1)
    failure_arr = np.asarray(anchor_failure_run, dtype=np.int64).reshape(-1)
    rank_arr = np.asarray(anchor_selection_rank, dtype=np.int64).reshape(-1)
    tie_arr = np.asarray(gate_tie_break_applied, dtype=np.int64).reshape(-1)
    acc_arr = np.asarray(accepted, dtype=np.int64).reshape(-1)
    sel_arr = np.asarray(gate_selected_index, dtype=np.int64).reshape(-1)
    row_metadata = (
        ("anchor_source_variance", src_var),
        ("anchor_source_ring", src_ring),
        ("anchor_failure_run", failure_arr),
        ("anchor_selection_rank", rank_arr),
        ("gate_tie_break_applied", tie_arr),
        ("accepted", acc_arr),
        ("gate_selected_index", sel_arr),
    )
    bad_row_metadata = [
        name for name, arr in row_metadata if int(arr.size) != int(n)
    ]
    if bad_row_metadata:
        failures.append(
            {
                "code": "vsr_metadata_row_mismatch",
                "message": "pure-RL VSR per-row metadata missing or size mismatch",
                "details": {"arrays": bad_row_metadata, "n_records": int(n)},
            }
        )
    if src_var.size == n and src_ring.size == n and n:
        bad_src = int(np.sum((src_var + src_ring) == 0))
        if bad_src:
            failures.append(
                {
                    "code": "vsr_anchor_source_missing",
                    "message": f"{bad_src} row(s) have no VSR anchor source flag",
                    "details": {"count": bad_src},
                }
            )
    if failure_arr.size == n and n and bool(np.any(failure_arr != 1)):
        failures.append(
            {
                "code": "vsr_anchor_not_failure_run",
                "message": "pure-RL VSR anchors must come from failed runs",
                "details": {"non_failure_rows": int(np.sum(failure_arr != 1))},
            }
        )
    if rank_arr.size == n and n and bool(np.any(rank_arr < 0)):
        failures.append(
            {
                "code": "vsr_anchor_rank_invalid",
                "message": "anchor_selection_rank contains negative values",
                "details": {"negative": int(np.sum(rank_arr < 0))},
            }
        )
    if (
        len(anchor_public_digest) != n
        or len(anchor_snapshot_digest) != n
        or len(anchor_world_seed_digest) != n
        or any(not str(x) for x in anchor_public_digest)
        or any(not str(x) for x in anchor_snapshot_digest)
        or any(not str(x) for x in anchor_world_seed_digest)
    ):
        failures.append(
            {
                "code": "vsr_anchor_digest_missing",
                "message": "pure-RL rows require public/snapshot/world-seed digests",
                "details": {"n_records": int(n)},
            }
        )
    if tie_arr.size == n and int(np.sum(tie_arr != 0)) > 0:
        failures.append(
            {
                "code": "vsr_tie_break_applied",
                "message": "pure-RL strict primary gate forbids tie-break acceptance",
                "details": {"count": int(np.sum(tie_arr != 0))},
            }
        )
    if acc_arr.size == n and sel_arr.size == n and n:
        acc_idx = np.flatnonzero(acc_arr != 0)
        bad_sel = int(np.sum(sel_arr[acc_idx] < 0)) if acc_idx.size else 0
        if bad_sel:
            failures.append(
                {
                    "code": "vsr_accepted_without_primary_selection",
                    "message": f"{bad_sel} accepted row(s) lack a paired-gate selected candidate",
                    "details": {"count": bad_sel},
                }
            )
        conf = np.asarray(candidate_confirmed, dtype=np.int64)
        cc = np.asarray(candidate_count, dtype=np.int64).reshape(-1)
        if acc_idx.size and (conf.ndim != 2 or cc.size != n):
            failures.append(
                {
                    "code": "vsr_candidate_confirmed_missing",
                    "message": "accepted rows require candidate_confirmed/candidate_count metadata",
                    "details": {
                        "candidate_confirmed_shape": list(conf.shape),
                        "candidate_count_rows": int(cc.size),
                        "n_records": int(n),
                    },
                }
            )
        elif conf.ndim == 2 and cc.size == n:
            bad_conf = 0
            for i in acc_idx.tolist():
                sel = int(sel_arr[i])
                if sel < 0 or sel >= conf.shape[1] or sel >= int(cc[i]):
                    bad_conf += 1
                elif int(conf[i, sel]) == 0:
                    bad_conf += 1
            if bad_conf:
                failures.append(
                    {
                        "code": "vsr_accepted_candidate_not_confirmed",
                        "message": f"{bad_conf} accepted row(s) selected an unconfirmed candidate",
                        "details": {"count": bad_conf},
                    }
                )
    check = {
        "available": True,
        "selection_policy": selection_policy,
        "n_rows": int(n),
        "source_counts": {
            "variance": int(np.sum(src_var != 0)) if src_var.size == n else None,
            "ring": int(np.sum(src_ring != 0)) if src_ring.size == n else None,
        },
        "ante_counts": {
            str(a): int(np.sum(ante_arr == a)) for a in sorted(set(ante_arr.tolist()))
        }
        if ante_arr.size == n
        else {},
        "tie_break_applied": int(np.sum(tie_arr != 0)) if tie_arr.size == n else None,
        "accepted": int(np.sum(acc_arr != 0)) if acc_arr.size == n else None,
        "public_state_only": bool(int(public_state_only) == 1),
        "strategy_heuristics": bool(int(strategy_heuristics) != 0),
        "human_categories": bool(int(human_categories) != 0),
    }
    return check, failures
