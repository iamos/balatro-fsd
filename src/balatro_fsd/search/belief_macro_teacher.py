"""Offline Belief-Aware Macro Value Teacher driver (Phase D Pillar 2).

Uses public-state snapshots (``capture_public_snapshot_json``) and independent
paired-CRN belief reseeding via ``NativeClosedLoopPool.create_snapshot_task``
with ``ClosedLoopMode::MacroAntes(1..=3)`` to produce validated
``BeliefMacroRecord`` teacher targets ``(pi_search, v_search, belief_k)``.

Pure offline teacher tooling only:
- Zero inference-time heuristics or action overrides.
- Zero arbitrary reward shaping.
- Strict seed isolation (``EXIT_TRAIN_`` default; holdout prefixes blocked).
- Mandatory entry calibration gate (``val_ece_pwin < 0.03`` across all decks).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from balatro_fsd.search.belief_macro_spec import (
    DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES,
    FORBIDDEN_SEARCH_SEED_PREFIXES,
    MAX_ENTRY_VAL_ECE_PWIN,
    MIN_BELIEF_SAMPLES,
    BeliefMacroRecord,
    check_entry_calibration_gate,
    classify_macro_branch,
    validate_search_seed_prefix,
)
from balatro_fsd.strategy.native_pool import (
    NUM_POINTER_ACTION_TYPES,
    NativeClosedLoopPoolAdapter,
)
from balatro_fsd.training.obs_versions import OBS_VERSION_V11

# Status values emitted by closed_loop_pool completed tuples (mirrors Rust).
_STATUS_OK_TERMINAL = 1
_STATUS_OK_HORIZON = 2
_EPS = 1.0e-12
_PLATT_CLAMP = 1.0e-6


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class BeliefMacroTeacherConfig:
    """Configuration for offline Belief-Aware Macro Teacher rollouts."""

    horizon_antes: int = 1
    belief_k: int = MIN_BELIEF_SAMPLES
    max_candidates: int = 8
    max_play_actions: int = 24
    max_steps: int = 256
    budget_ms: float = 15000.0
    temperature: float = 0.05
    obs_version: str = OBS_VERSION_V11
    rayon_threads: int = 2
    seed_max_index: int = 1999
    teacher_id: str = "belief_macro_teacher_v1"
    platt_a: float | None = None
    platt_b: float | None = None

    def __post_init__(self) -> None:
        if not _is_exact_int(self.horizon_antes) or not (1 <= self.horizon_antes <= 3):
            raise ValueError(
                f"horizon_antes must be an int in 1..=3, got {self.horizon_antes!r}"
            )
        if not _is_exact_int(self.belief_k) or self.belief_k < MIN_BELIEF_SAMPLES:
            raise ValueError(
                f"belief_k must be an int >= {MIN_BELIEF_SAMPLES}, got {self.belief_k!r}"
            )
        if not _is_exact_int(self.max_candidates) or self.max_candidates < 1:
            raise ValueError(
                f"max_candidates must be an int >= 1, got {self.max_candidates!r}"
            )
        if not _is_exact_int(self.max_play_actions) or self.max_play_actions < 1:
            raise ValueError(
                f"max_play_actions must be an int >= 1, got {self.max_play_actions!r}"
            )
        if not _is_exact_int(self.max_steps) or self.max_steps < 1:
            raise ValueError(f"max_steps must be an int >= 1, got {self.max_steps!r}")
        if not math.isfinite(self.budget_ms) or self.budget_ms <= 0.0:
            raise ValueError(
                f"budget_ms must be finite and > 0, got {self.budget_ms!r}"
            )
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"temperature must be finite and > 0, got {self.temperature!r}"
            )
        if (self.platt_a is None) != (self.platt_b is None):
            raise ValueError("platt_a and platt_b must both be set or both be None")
        if self.platt_a is not None and (
            not math.isfinite(self.platt_a) or not math.isfinite(float(self.platt_b))
        ):
            raise ValueError("platt_a and platt_b must be finite floats")

    @property
    def mode_string(self) -> str:
        """Canonical Rust ClosedLoopMode::MacroAntes string."""
        return f"macro_antes:{self.horizon_antes}"


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def apply_optional_platt_calibration(
    p_win: float,
    platt_a: float | None = None,
    platt_b: float | None = None,
) -> float:
    """Apply optional 0-key Platt calibration metadata to a leaf ``p_win``."""
    val = float(p_win)
    if not math.isfinite(val):
        raise ValueError(f"p_win must be finite, got {p_win!r}")
    if platt_a is None and platt_b is None:
        return min(1.0, max(0.0, val))
    if platt_a is None or platt_b is None:
        raise ValueError("platt_a and platt_b must both be provided or both be None")
    a = float(platt_a)
    b = float(platt_b)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("platt_a and platt_b must be finite floats")
    p_clamped = min(1.0 - _PLATT_CLAMP, max(_PLATT_CLAMP, val))
    logit = math.log(p_clamped / (1.0 - p_clamped))
    return min(1.0, max(0.0, _sigmoid(a * logit + b)))


def generate_paired_belief_seeds(
    seed: str,
    snapshot_digest: str,
    belief_k: int,
    *,
    allowed_prefixes: Sequence[str] = DEFAULT_ALLOWED_SEARCH_SEED_PREFIXES,
    forbidden_prefixes: Sequence[str] = FORBIDDEN_SEARCH_SEED_PREFIXES,
) -> list[str]:
    """Generate ``belief_k`` deterministic paired-CRN belief world seeds.

    Ensures zero oracle illusion by validating the parent seed, enforcing
    ``belief_k >= MIN_BELIEF_SAMPLES``, and hashing independent world IDs that
    never equal the parent run seed.
    """
    clean_seed = validate_search_seed_prefix(
        seed,
        allowed_prefixes=allowed_prefixes,
        forbidden_prefixes=forbidden_prefixes,
    )
    if not _is_exact_int(belief_k) or belief_k < MIN_BELIEF_SAMPLES:
        raise ValueError(
            f"belief_k must be an int >= {MIN_BELIEF_SAMPLES}, got {belief_k!r}"
        )
    digest = str(snapshot_digest or "").strip()
    if not digest:
        raise ValueError("snapshot_digest must be a non-empty string")
    world_seeds: list[str] = []
    seen: set[str] = {clean_seed}
    for idx in range(belief_k):
        raw = f"{digest}:belief_k:{idx}".encode()
        wid = f"BELIEF_WORLD_{hashlib.sha256(raw).hexdigest()[:16]}"
        if wid in seen:
            raise RuntimeError(f"Belief world seed collision at index {idx}: {wid}")
        seen.add(wid)
        world_seeds.append(wid)
    return world_seeds


def _extract_public_field(
    snapshot: Mapping[str, Any],
    keys: Sequence[str],
    default: Any = None,
) -> Any:
    for container in (snapshot, snapshot.get("game"), snapshot.get("state")):
        if not isinstance(container, Mapping):
            continue
        for key in keys:
            if key in container and container[key] is not None:
                return container[key]
    return default


def filter_macro_branch_from_snapshot(
    snapshot: Mapping[str, Any],
    *,
    legal_action_types: Sequence[int] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    """Filter a public snapshot JSON dict for eligible macro teacher branches."""
    phase = str(_extract_public_field(snapshot, ("phase",), "") or "")
    ante = int(_extract_public_field(snapshot, ("ante",), 1) or 1)
    round_num = int(_extract_public_field(snapshot, ("round_num", "round"), 1) or 1)
    dollars_raw = _extract_public_field(snapshot, ("dollars", "money"), None)
    dollars = float(dollars_raw) if dollars_raw is not None else None
    is_boss_blind = bool(_extract_public_field(snapshot, ("is_boss_blind",), False))
    if not is_boss_blind:
        blind_type = str(_extract_public_field(snapshot, ("blind_type",), "") or "")
        is_boss_blind = blind_type.strip().lower() == "boss"

    joker_count = _extract_public_field(snapshot, ("joker_count",), None)
    if joker_count is None:
        jokers = _extract_public_field(snapshot, ("jokers",), None)
        if isinstance(jokers, Sequence) and not isinstance(jokers, (str, bytes)):
            joker_count = len(jokers)
    joker_limit = _extract_public_field(snapshot, ("joker_limit",), None)
    has_joker_slot_pressure = (
        joker_count is not None
        and joker_limit is not None
        and int(joker_limit) > 0
        and int(joker_count) >= int(joker_limit)
    )
    deck = str(_extract_public_field(snapshot, ("deck",), "") or "")
    stake_raw = _extract_public_field(snapshot, ("stake",), None)
    stake = int(stake_raw) if stake_raw is not None else None

    category = classify_macro_branch(
        phase,
        legal_action_types=legal_action_types,
        is_boss_blind=is_boss_blind,
        dollars=dollars,
        has_joker_slot_pressure=has_joker_slot_pressure,
    )
    meta = {
        "phase": phase,
        "ante": max(1, ante),
        "round_num": max(1, round_num),
        "dollars": dollars,
        "is_boss_blind": is_boss_blind,
        "has_joker_slot_pressure": has_joker_slot_pressure,
        "deck": deck,
        "stake": stake,
    }
    return category, meta


def _fp32_masked_softmax(
    values: Sequence[float],
    mask: Sequence[bool],
    *,
    temperature: float,
) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=bool)
    if arr.shape != mask_arr.shape or not mask_arr.any():
        raise ValueError("Cannot compute softmax on empty or mismatched legal mask")
    inv_t = np.float32(1.0 / max(float(temperature), 1.0e-6))
    logits = np.where(mask_arr, arr * inv_t, np.float32(-np.inf))
    max_logit = np.max(logits[mask_arr])
    shifted = np.where(mask_arr, logits - max_logit, np.float32(-np.inf))
    exp_vals = np.where(mask_arr, np.exp(shifted), np.float32(0.0)).astype(np.float32)
    total = float(np.sum(exp_vals, dtype=np.float32))
    if not math.isfinite(total) or total <= 0.0:
        # Uniform fallback over legal support only.
        count = float(np.sum(mask_arr))
        return [1.0 / count if bool(m) else 0.0 for m in mask_arr]
    probs = [
        float(exp_vals[i]) / total if bool(mask_arr[i]) else 0.0
        for i in range(len(mask_arr))
    ]
    return probs


def build_belief_macro_record(
    *,
    seed: str,
    deck: str,
    stake: int,
    ante: int,
    round_num: int,
    phase: str,
    branch_category: str,
    legal_action_types: Sequence[int],
    candidate_values: Mapping[int, float],
    belief_k: int,
    horizon_antes: int,
    snapshot_digest: str,
    teacher_id: str,
    temperature: float = 0.05,
) -> BeliefMacroRecord:
    """Build a validated ``BeliefMacroRecord`` over the 17 pointer action types."""
    legal_mask = [False] * NUM_POINTER_ACTION_TYPES
    for act in legal_action_types:
        idx = int(act)
        if 0 <= idx < NUM_POINTER_ACTION_TYPES:
            legal_mask[idx] = True
    if not any(legal_mask):
        raise ValueError("legal_action_types must contain at least one valid action")

    eval_mask = [False] * NUM_POINTER_ACTION_TYPES
    vals = [0.0] * NUM_POINTER_ACTION_TYPES
    for act_idx, val in candidate_values.items():
        idx = int(act_idx)
        if 0 <= idx < NUM_POINTER_ACTION_TYPES and legal_mask[idx]:
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Candidate value for action {idx} must be finite, got {val!r}"
                )
            vals[idx] = min(1.0, max(0.0, fval))
            eval_mask[idx] = True
    if not any(eval_mask):
        raise ValueError("No legal candidate actions were evaluated")

    pi_list = _fp32_masked_softmax(vals, eval_mask, temperature=temperature)
    # Double-enforce zero probability on illegal actions.
    pi_list = [p if legal_mask[i] else 0.0 for i, p in enumerate(pi_list)]
    v_search = sum(pi_list[i] * vals[i] for i in range(NUM_POINTER_ACTION_TYPES))
    v_search = min(1.0, max(0.0, float(v_search)))
    return BeliefMacroRecord(
        seed=seed,
        deck=deck,
        stake=int(stake),
        ante=int(ante),
        round_num=int(round_num),
        phase=phase,
        branch_category=branch_category,
        horizon_antes=int(horizon_antes),
        belief_k=int(belief_k),
        public_state_only=True,
        pi_search=tuple(pi_list),
        v_search=v_search,
        legal_mask=tuple(legal_mask),
        snapshot_digest=snapshot_digest,
        teacher_id=teacher_id,
    )


def _extract_completed_scores(
    completed: Sequence[Any],
    task_to_action: Mapping[int, int],
    scores_by_action: dict[int, list[float]],
    *,
    platt_a: float | None,
    platt_b: float | None,
) -> None:
    for item in completed:
        if len(item) < 5:
            continue
        task_id = int(item[0])
        if task_id not in task_to_action:
            continue
        status = int(item[3])
        if status not in (_STATUS_OK_TERMINAL, _STATUS_OK_HORIZON, 0):
            continue
        raw_score = float(item[4])
        if not math.isfinite(raw_score):
            continue
        cal_score = apply_optional_platt_calibration(
            raw_score, platt_a=platt_a, platt_b=platt_b
        )
        scores_by_action.setdefault(task_to_action[task_id], []).append(cal_score)


class BeliefMacroTeacherDriver:
    """Offline driver orchestrating public-state belief macro teacher rollouts."""

    def __init__(
        self,
        config: BeliefMacroTeacherConfig,
        *,
        val_ece_by_deck: Mapping[str, float],
        mean_pred_by_deck: Mapping[str, float] | None = None,
        target_rate_by_deck: Mapping[str, float] | None = None,
        pool_adapter: Any | None = None,
        pool_cls: Any | None = None,
    ) -> None:
        passed, reasons = check_entry_calibration_gate(
            val_ece_by_deck,
            mean_pred_by_deck=mean_pred_by_deck,
            target_rate_by_deck=target_rate_by_deck,
            max_ece=MAX_ENTRY_VAL_ECE_PWIN,
        )
        if not passed:
            raise ValueError(
                "BeliefMacroTeacher entry calibration gate failed: "
                + "; ".join(reasons)
            )
        self.config = config
        self.val_ece_by_deck = dict(val_ece_by_deck)
        self.pool_adapter = pool_adapter
        self.pool_cls = pool_cls

    def _ensure_pool(self) -> tuple[Any, Any]:
        if self.pool_cls is None:
            from balatro_fsd._native import NativeClosedLoopPool

            self.pool_cls = NativeClosedLoopPool
        if self.pool_adapter is None:
            capacity = max(
                self.config.belief_k,
                self.config.max_candidates * self.config.belief_k,
            )
            self.pool_adapter = NativeClosedLoopPoolAdapter(
                capacity=capacity,
                obs_version=self.config.obs_version,
                rayon_threads=self.config.rayon_threads,
                seed_max_index=self.config.seed_max_index,
                pool_cls=self.pool_cls,
            )
        return self.pool_adapter, self.pool_cls

    def evaluate_snapshot(
        self,
        *,
        seed: str,
        snapshot_json: str,
        legal_action_types: Sequence[int],
        candidate_actions: Sequence[Mapping[str, int]],
        leaf_evaluator: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        deck: str | None = None,
        stake: int | None = None,
        seed_index: int = 0,
        decision_index: int = 0,
        inflection_idx: int = 0,
    ) -> BeliefMacroRecord | None:
        """Evaluate a public snapshot using paired-CRN MacroAntes rollouts."""
        clean_seed = validate_search_seed_prefix(seed)
        snapshot = json.loads(snapshot_json)
        if not isinstance(snapshot, Mapping):
            raise ValueError("snapshot_json must decode to a JSON object")

        category, meta = filter_macro_branch_from_snapshot(
            snapshot, legal_action_types=legal_action_types
        )
        if category is None:
            return None

        legal_set = {
            int(a) for a in legal_action_types if 0 <= int(a) < NUM_POINTER_ACTION_TYPES
        }
        filtered_candidates = [
            cand
            for cand in candidate_actions
            if int(cand.get("action_type", -1)) in legal_set
        ][: self.config.max_candidates]
        if not filtered_candidates:
            return None

        eff_deck = str(deck or meta["deck"] or "b_red")
        eff_stake = int(stake if stake is not None else (meta["stake"] or 8))
        snapshot_digest = hashlib.sha256(snapshot_json.encode("utf-8")).hexdigest()
        world_seeds = generate_paired_belief_seeds(
            clean_seed, snapshot_digest, self.config.belief_k
        )

        adapter, pool_cls = self._ensure_pool()
        task_to_action: dict[int, int] = {}
        for cand in filtered_candidates:
            act_type = int(cand["action_type"])
            ent_slot = int(cand.get("entity_slot", 0))
            card_mask = int(cand.get("card_mask", 0))
            target_mask = int(cand.get("target_mask", 0))
            task = pool_cls.create_snapshot_task(
                snapshot_json,
                self.config.mode_string,
                np.asarray([act_type], dtype=np.uint8),
                np.asarray([ent_slot], dtype=np.uint8),
                np.asarray([card_mask], dtype=np.uint32),
                np.asarray([target_mask], dtype=np.uint32),
                1,
                int(self.config.belief_k),
                int(self.config.max_play_actions),
                int(self.config.max_steps),
                float(self.config.budget_ms),
                int(seed_index),
                int(decision_index),
                int(inflection_idx),
                list(world_seeds),
            )
            task_id = int(adapter.pool.enqueue_task(task))
            task_to_action[task_id] = act_type

        scores_by_action: dict[int, list[float]] = {}
        report = adapter.initial_fill()
        _extract_completed_scores(
            getattr(report, "completed", ()),
            task_to_action,
            scores_by_action,
            platt_a=self.config.platt_a,
            platt_b=self.config.platt_b,
        )
        step_guard = 0
        max_loop_steps = max(1, int(self.config.max_steps) * len(filtered_candidates) + 16)
        while (
            int(getattr(report, "active_slots", 0)) > 0
            or int(getattr(adapter.pool, "pending_len", 0)) > 0
        ):
            step_guard += 1
            if step_guard > max_loop_steps:
                raise RuntimeError(
                    f"BeliefMacroTeacherDriver exceeded max_loop_steps={max_loop_steps}"
                )
            decoded = leaf_evaluator(adapter.obs_buffers)
            report = adapter.step_and_refill(decoded)
            _extract_completed_scores(
                getattr(report, "completed", ()),
                task_to_action,
                scores_by_action,
                platt_a=self.config.platt_a,
                platt_b=self.config.platt_b,
            )

        candidate_values: dict[int, float] = {}
        for act_type, vals in scores_by_action.items():
            if vals:
                candidate_values[act_type] = float(sum(vals) / len(vals))
        if not candidate_values:
            return None

        return build_belief_macro_record(
            seed=clean_seed,
            deck=eff_deck,
            stake=eff_stake,
            ante=int(meta["ante"]),
            round_num=int(meta["round_num"]),
            phase=str(meta["phase"]),
            branch_category=category,
            legal_action_types=legal_action_types,
            candidate_values=candidate_values,
            belief_k=int(self.config.belief_k),
            horizon_antes=int(self.config.horizon_antes),
            snapshot_digest=snapshot_digest,
            teacher_id=self.config.teacher_id,
            temperature=float(self.config.temperature),
        )


def save_belief_macro_records_jsonl(
    path: str | Path,
    records: Sequence[BeliefMacroRecord],
) -> Path:
    """Write validated ``BeliefMacroRecord`` items as newline-delimited JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            rec.validate()
            fh.write(json.dumps(rec.to_dict(), sort_keys=True) + "\n")
    return out


def save_belief_macro_records_npz(
    path: str | Path,
    records: Sequence[BeliefMacroRecord],
) -> Path:
    """Write validated ``BeliefMacroRecord`` numeric arrays to a compressed NPZ."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(records)
    if n == 0:
        np.savez_compressed(
            out,
            pi_search=np.zeros((0, NUM_POINTER_ACTION_TYPES), dtype=np.float32),
            legal_mask=np.zeros((0, NUM_POINTER_ACTION_TYPES), dtype=np.bool_),
            v_search=np.zeros((0,), dtype=np.float32),
            belief_k=np.zeros((0,), dtype=np.int32),
            ante=np.zeros((0,), dtype=np.int32),
            stake=np.zeros((0,), dtype=np.int32),
            horizon_antes=np.zeros((0,), dtype=np.int32),
            seed=np.asarray([], dtype=str),
            deck=np.asarray([], dtype=str),
            phase=np.asarray([], dtype=str),
            branch_category=np.asarray([], dtype=str),
            snapshot_digest=np.asarray([], dtype=str),
        )
        return out

    width = len(records[0].pi_search)
    pi_arr = np.zeros((n, width), dtype=np.float32)
    mask_arr = np.zeros((n, width), dtype=bool)
    v_arr = np.zeros((n,), dtype=np.float32)
    k_arr = np.zeros((n,), dtype=np.int32)
    ante_arr = np.zeros((n,), dtype=np.int32)
    stake_arr = np.zeros((n,), dtype=np.int32)
    hor_arr = np.zeros((n,), dtype=np.int32)
    for i, rec in enumerate(records):
        rec.validate()
        if len(rec.pi_search) != width:
            raise ValueError(
                f"Inconsistent pi_search width at index {i}: "
                f"{len(rec.pi_search)} != {width}"
            )
        pi_arr[i] = np.asarray(rec.pi_search, dtype=np.float32)
        if rec.legal_mask is not None:
            mask_arr[i] = np.asarray(rec.legal_mask, dtype=bool)
        else:
            mask_arr[i] = True
        v_arr[i] = np.float32(rec.v_search)
        k_arr[i] = np.int32(rec.belief_k)
        ante_arr[i] = np.int32(rec.ante)
        stake_arr[i] = np.int32(rec.stake)
        hor_arr[i] = np.int32(rec.horizon_antes)

    np.savez_compressed(
        out,
        pi_search=pi_arr,
        legal_mask=mask_arr,
        v_search=v_arr,
        belief_k=k_arr,
        ante=ante_arr,
        stake=stake_arr,
        horizon_antes=hor_arr,
        seed=np.asarray([r.seed for r in records], dtype=str),
        deck=np.asarray([r.deck for r in records], dtype=str),
        phase=np.asarray([r.phase for r in records], dtype=str),
        branch_category=np.asarray([r.branch_category for r in records], dtype=str),
        snapshot_digest=np.asarray([r.snapshot_digest for r in records], dtype=str),
    )
    return out
